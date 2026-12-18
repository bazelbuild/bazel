// Copyright 2017 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.rules.platform;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.ActionConflictException;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.FileProvider;
import com.google.devtools.build.lib.analysis.FilesToRunProvider;
import com.google.devtools.build.lib.analysis.RuleConfiguredTargetBuilder;
import com.google.devtools.build.lib.analysis.RuleConfiguredTargetFactory;
import com.google.devtools.build.lib.analysis.RuleContext;
import com.google.devtools.build.lib.analysis.RunfilesProvider;
import com.google.devtools.build.lib.analysis.config.ConfigMatchingProvider;
import com.google.devtools.build.lib.analysis.platform.ConstraintCollection;
import com.google.devtools.build.lib.analysis.platform.ConstraintValueInfo;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.analysis.platform.PlatformProviderUtils;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.packages.Types;
import java.util.List;
import java.util.Map;

/** Defines a platform for execution contexts. */
public class Platform implements RuleConfiguredTargetFactory {
  @Override
  public ConfiguredTarget create(RuleContext ruleContext)
      throws InterruptedException, RuleErrorException, ActionConflictException {

    validateNoConfigurableAliases(ruleContext, PlatformRule.PARENTS_PLATFORM_ATTR);
    validateNoConfigurableAliases(ruleContext, PlatformRule.CONSTRAINT_VALUES_ATTR);

    PlatformInfo.Builder platformBuilder = PlatformInfo.builder().setLabel(ruleContext.getLabel());

    ImmutableList<PlatformInfo> parentPlatforms =
        PlatformProviderUtils.platforms(
            ruleContext.getPrerequisites(PlatformRule.PARENTS_PLATFORM_ATTR));

    if (parentPlatforms.size() > 1) {
      throw ruleContext.throwWithAttributeError(
          PlatformRule.PARENTS_PLATFORM_ATTR,
          PlatformRule.PARENTS_PLATFORM_ATTR + " attribute must have a single value");
    }
    PlatformInfo parentPlatform = Iterables.getFirst(parentPlatforms, null);
    platformBuilder.setParent(parentPlatform);

    // Add the declared constraints. Because setting the host_platform or target_platform attribute
    // to true on a platform automatically includes the detected CPU and OS constraints, if the
    // constraint_values attribute tries to add those, this will throw an error.
    platformBuilder.addConstraints(
        PlatformProviderUtils.constraintValues(
            ruleContext.getPrerequisites(PlatformRule.CONSTRAINT_VALUES_ATTR)));

    Map<String, String> execProperties =
        ruleContext.attributes().get(PlatformRule.EXEC_PROPS_ATTR, Types.STRING_DICT);
    if (execProperties != null && !execProperties.isEmpty()) {
      platformBuilder.setExecProperties(ImmutableMap.copyOf(execProperties));
    }

    List<String> flags = ruleContext.attributes().get(PlatformRule.FLAGS_ATTR, Types.STRING_LIST);
    if (flags != null && !flags.isEmpty()) {
      platformBuilder.addFlags(flags);
    }
    ImmutableList<ConfigMatchingProvider> requiredSettings =
        ruleContext.getPrerequisites(PlatformRule.REQUIRED_SETTINGS_ATTR).stream()
            .map(target -> target.getProvider(ConfigMatchingProvider.class))
            .collect(toImmutableList());
    platformBuilder.addRequiredSettings(requiredSettings);

    if (ruleContext.attributes().get("check_toolchain_types", Type.BOOLEAN)) {
      List<Label> allowedToolchainTypes =
          ruleContext.attributes().get("allowed_toolchain_types", BuildType.NODEP_LABEL_LIST);
      platformBuilder.checkToolchainTypes(true);
      platformBuilder.addAllowedToolchainTypes(allowedToolchainTypes);
    } else {
      platformBuilder.checkToolchainTypes(false);
    }

    String missingToolchainErrorMessage =
        ruleContext.attributes().get(PlatformRule.MISSING_TOOLCHAIN_ERROR_ATTR, Type.STRING);
    platformBuilder.setMissingToolchainErrorMessage(missingToolchainErrorMessage);

    PlatformInfo platformInfo;
    try {
      platformInfo = platformBuilder.build();
    } catch (ConstraintCollection.DuplicateConstraintException e) {
      throw ruleContext.throwWithAttributeError(
          PlatformRule.CONSTRAINT_VALUES_ATTR, e.getMessage());
    } catch (PlatformInfo.ExecPropertiesException e) {
      throw ruleContext.throwWithAttributeError(PlatformRule.EXEC_PROPS_ATTR, e.getMessage());
    }

    validateRefinedConstraintValues(ruleContext, platformInfo);

    return new RuleConfiguredTargetBuilder(ruleContext)
        .addProvider(RunfilesProvider.class, RunfilesProvider.EMPTY)
        .addProvider(FileProvider.class, FileProvider.EMPTY)
        .addProvider(FilesToRunProvider.class, FilesToRunProvider.EMPTY)
        .addNativeDeclaredProvider(platformInfo)
        .build();
  }

  /**
   * Verifies that the given attribute doesn't refer to any target through an {@code alias} that uses
   * {@code select()}.
   */
  private static void validateNoConfigurableAliases(RuleContext ruleContext, String attribute)
      throws RuleErrorException {
    for (var prerequisite : ruleContext.getPrerequisites(attribute)) {
      var target = (ConfiguredTarget) prerequisite;
      while (target.getActualNoFollow() != target) {
        if (!target.getConfigConditions().isEmpty()) {
          // Target platforms are analyzed without a configuration, so the select() would only ever
          // see the default values of flags.
          throw ruleContext.throwWithAttributeError(
              attribute,
              String.format(
                  "alias '%s' uses select(), which is not supported since a platform can't depend on"
                      + " the configuration",
                  target.getOriginalLabel()));
        }
        target = target.getActualNoFollow();
      }
    }
  }

  /**
   * Verifies that whenever a platform declares a non-default {@code constraint_value} for a {@code
   * constraint_setting} that refines another {@code constraint_value}, the refined {@code
   * constraint_value} is also declared on the platform (directly or via a parent).
   *
   * <p>The check is skipped for refining values that equal the {@code default_constraint_value} of
   * their setting, allowing a "no information" default that does not pull in the refined value.
   */
  private static void validateRefinedConstraintValues(
      RuleContext ruleContext, PlatformInfo platformInfo)
      throws RuleErrorException, InterruptedException {
    ConstraintCollection constraints = platformInfo.constraints();
    ImmutableList<ConstraintValueInfo> directConstraints =
        PlatformProviderUtils.constraintValues(
            ruleContext.getPrerequisites(PlatformRule.CONSTRAINT_VALUES_ATTR));
    boolean hasError = false;
    for (ConstraintValueInfo constraintValue : directConstraints) {
      var setting = constraintValue.constraint();
      if (constraintValue.equals(setting.defaultConstraintValue())) {
        // Default values don't carry the refinement implication.
        continue;
      }
      ConstraintValueInfo refinedValue = setting.refinedConstraintValue();
      if (refinedValue == null) {
        continue;
      }
      ConstraintValueInfo actualValue = constraints.get(refinedValue.constraint());
      if (refinedValue.equals(actualValue)) {
        continue;
      }

      hasError = true;
      var mainRepoMapping = ruleContext.getAnalysisEnvironment().getMainRepoMapping();
      if (actualValue == null) {
        ruleContext.attributeError(
            PlatformRule.CONSTRAINT_VALUES_ATTR,
            String.format(
                "constraint_value %s refines %s, but platform %s does not set the latter. "
                    + "Fix with:\n  buildozer 'add %s %s' %s",
                constraintValue.label().getShorthandDisplayForm(mainRepoMapping),
                refinedValue.label().getShorthandDisplayForm(mainRepoMapping),
                ruleContext.getLabel().getShorthandDisplayForm(mainRepoMapping),
                PlatformRule.CONSTRAINT_VALUES_ATTR,
                refinedValue.label().getShorthandDisplayForm(mainRepoMapping),
                ruleContext.getLabel().getShorthandDisplayForm(mainRepoMapping)));
      } else {
        ruleContext.attributeError(
            PlatformRule.CONSTRAINT_VALUES_ATTR,
            String.format(
                "constraint_value %s refines %s, but platform %s sets the conflicting"
                    + " constraint_value %s for %s",
                constraintValue.label().getShorthandDisplayForm(mainRepoMapping),
                refinedValue.label().getShorthandDisplayForm(mainRepoMapping),
                ruleContext.getLabel().getShorthandDisplayForm(mainRepoMapping),
                actualValue.label().getShorthandDisplayForm(mainRepoMapping),
                refinedValue.constraint().label().getShorthandDisplayForm(mainRepoMapping)));
      }
    }
    if (hasError) {
      throw new RuleErrorException();
    }
  }
}
