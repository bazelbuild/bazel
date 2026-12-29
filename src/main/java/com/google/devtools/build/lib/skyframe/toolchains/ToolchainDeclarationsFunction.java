// Copyright 2026 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe.toolchains;

import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.common.collect.ImmutableSet.toImmutableSet;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.devtools.build.lib.analysis.config.transitions.NoConfigTransition;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.cmdline.SignedTargetPattern;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.cmdline.TargetPattern;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NoSuchPackageException;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.pkgcache.FilteringPolicies;
import com.google.devtools.build.lib.rules.platform.ToolchainRule;
import com.google.devtools.build.lib.skyframe.PackageValue;
import com.google.devtools.build.lib.skyframe.RepositoryMappingValue;
import com.google.devtools.build.lib.skyframe.TargetPatternUtil;
import com.google.devtools.build.lib.skyframe.TargetPatternUtil.InvalidTargetPatternException;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.skyframe.toolchains.RegisteredToolchainsFunction.InvalidToolchainLabelException;
import com.google.devtools.build.lib.skyframe.toolchains.RegisteredToolchainsFunction.RegisteredToolchainsFunctionException;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunction.Environment.SkyKeyComputeState;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * {@link SkyFunction} that expands all registered toolchains and analyzes those declarations that
 * don't depend on the target configuration.
 *
 * <p>A native {@code toolchain} target yields the same {@link DeclaredToolchainInfo} in every
 * configuration if it doesn't use {@code select()} and all its dependencies are analyzed without a
 * configuration. This is always the case for {@code toolchain_type} and {@code constraint_value}
 * targets, which can also be referred to through {@code alias} targets that don't depend on the
 * configuration themselves. The {@code target_settings} are not dependencies and are only analyzed,
 * validated and evaluated by {@link RegisteredToolchainsFunction} in each target configuration.
 *
 * <p>Such targets are analyzed once without a configuration, which reduces the number of configured
 * toolchain targets from {@code O(toolchains * configurations)} to {@code O(toolchains)}. All other
 * targets are left to {@link RegisteredToolchainsFunction} to analyze in each target configuration.
 */
public class ToolchainDeclarationsFunction implements SkyFunction {

  private static final String ALIAS_RULE_NAME = "alias";
  private static final String ALIAS_ACTUAL_ATTR = "actual";

  /** The attributes of {@code toolchain} whose dependencies are checked individually. */
  private static final ImmutableSet<String> TOOLCHAIN_DEP_ATTRS =
      ImmutableSet.of(
          ToolchainRule.TOOLCHAIN_TYPE_ATTR,
          ToolchainRule.EXEC_COMPATIBLE_WITH_ATTR,
          ToolchainRule.TARGET_COMPATIBLE_WITH_ATTR);

  @Nullable
  @Override
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws RegisteredToolchainsFunctionException, InterruptedException {
    var key = (ToolchainDeclarationsValue.Key) skyKey;
    var mainRepoMapping =
        (RepositoryMappingValue) env.getValue(RepositoryMappingValue.key(RepositoryName.MAIN));
    if (mainRepoMapping == null) {
      return null;
    }

    var mainRepoParser =
        new TargetPattern.Parser(
            PathFragment.EMPTY_FRAGMENT, RepositoryName.MAIN, mainRepoMapping.repositoryMapping());
    var targetPatternBuilder = ImmutableList.<SignedTargetPattern>builder();

    // Get the toolchains from the configuration.
    // Reverse the list so the last one defined takes precedences.
    try {
      targetPatternBuilder.addAll(
          TargetPatternUtil.parseAllSigned(key.extraToolchains().reverse(), mainRepoParser));
    } catch (InvalidTargetPatternException e) {
      throw new RegisteredToolchainsFunctionException(
          new InvalidToolchainLabelException(e), Transience.PERSISTENT);
    }

    // Get registered toolchains from the external dep graph.
    ImmutableList<TargetPattern> bzlmodToolchains =
        getBzlmodToolchains(env, key.restrictToModule());
    if (bzlmodToolchains == null) {
      return null;
    }
    targetPatternBuilder.addAll(TargetPatternUtil.toSigned(bzlmodToolchains));

    // Expand target patterns.
    ImmutableSet<Label> toolchainLabels;
    try {
      toolchainLabels =
          TargetPatternUtil.expandTargetPatterns(
              env, targetPatternBuilder.build(), FilteringPolicies.ruleTypeExplicit("toolchain"));
      if (env.valuesMissing()) {
        return null;
      }
    } catch (InvalidTargetPatternException e) {
      throw new RegisteredToolchainsFunctionException(
          new InvalidToolchainLabelException(e), Transience.PERSISTENT);
    }

    ImmutableSet<Label> configIndependentLabels =
        findConfigIndependentDeclarations(env, toolchainLabels, env.getState(State::new));
    if (configIndependentLabels == null) {
      return null;
    }

    Map<Label, DeclaredToolchainInfo> infos =
        RegisteredToolchainsFunction.configureRegisteredToolchains(
            env,
            BuildConfigurationKey.create(key.noConfigOptions()),
            configIndependentLabels,
            // Config-independent declarations don't require any flags.
            /* toolchainResolutionFlags= */ ImmutableSetMultimap.builder());
    if (infos == null) {
      return null;
    }

    return new ToolchainDeclarationsValue(toolchainLabels.asList(), ImmutableMap.copyOf(infos));
  }

  @Nullable
  private static ImmutableList<TargetPattern> getBzlmodToolchains(
      Environment env, @Nullable ModuleKey restrictToModule)
      throws InterruptedException, RegisteredToolchainsFunctionException {
    var bazelDepGraphValue = (BazelDepGraphValue) env.getValue(BazelDepGraphValue.KEY);
    if (bazelDepGraphValue == null) {
      return null;
    }
    var repoMappingKeyToModule =
        bazelDepGraphValue.getDepGraph().values().stream()
            .filter(module ->
                !module.getToolchainsToRegister().isEmpty()
                    && (restrictToModule == null
                        || module.getKey().equals(restrictToModule)
                        || bazelDepGraphValue.isRootOrInjected(module.getKey())))
            .collect(
                toImmutableMap(
                    module ->
                        RepositoryMappingValue.key(
                            bazelDepGraphValue
                                .getCanonicalRepoNameLookup()
                                .inverse()
                                .get(module.getKey())),
                    module -> module));
    var moduleRepoMappings = env.getValuesAndExceptions(repoMappingKeyToModule.keySet());
    if (env.valuesMissing()) {
      return null;
    }
    var toolchains = ImmutableList.<TargetPattern>builder();
    for (var repoMappingKeyAndModule : repoMappingKeyToModule.entrySet()) {
      var repoMappingKey = repoMappingKeyAndModule.getKey();
      var module = repoMappingKeyAndModule.getValue();
      var repoMappingValue = (RepositoryMappingValue) moduleRepoMappings.get(repoMappingKey);
      if (repoMappingValue == null) {
        return null;
      }
      var parser =
          new TargetPattern.Parser(
              PathFragment.EMPTY_FRAGMENT,
              repoMappingKey.repoName(),
              repoMappingValue.repositoryMapping());
      for (String pattern : module.getToolchainsToRegister()) {
        try {
          toolchains.add(parser.parse(pattern));
        } catch (TargetParsingException e) {
          throw new RegisteredToolchainsFunctionException(
              new InvalidToolchainLabelException(pattern, e), Transience.PERSISTENT);
        }
      }
    }
    return toolchains.build();
  }

  /** How a dependency of a toolchain affects whether the toolchain depends on the configuration. */
  private sealed interface DepKind {
    /** A target that is analyzed without a configuration. */
    record NoConfig() implements DepKind {}

    /** An alias that doesn't depend on the configuration itself. */
    record ConfigIndependentAlias(Label actual) implements DepKind {}

    /** Any other target, which is analyzed in the configuration of the toolchain. */
    record Configured() implements DepKind {}
  }

  private static final DepKind NO_CONFIG = new DepKind.NoConfig();
  private static final DepKind CONFIGURED = new DepKind.Configured();

  /** The kinds of the dependencies of toolchains classified so far in this evaluation. */
  private static final class State implements SkyKeyComputeState {
    private final Map<Label, DepKind> depKinds = new HashMap<>();
  }

  /**
   * Returns the subset of {@code labels} that can be analyzed without a target configuration, or
   * {@code null} if Skyframe values are missing.
   *
   * <p>Anything unexpected excludes a label so that analysis in the target configuration reports
   * the error. The only exception is a dependency in a package that can't be loaded, which fails
   * the analysis in every configuration and is thus reported right away.
   */
  @Nullable
  private static ImmutableSet<Label> findConfigIndependentDeclarations(
      Environment env, ImmutableSet<Label> labels, State state)
      throws InterruptedException, RegisteredToolchainsFunctionException {
    // These packages have already been loaded during target pattern expansion.
    SkyframeLookupResult toolchainPackages =
        env.getValuesAndExceptions(
            labels.stream().map(Label::getPackageIdentifier).collect(toImmutableSet()));
    if (env.valuesMissing()) {
      return null;
    }

    // Collect the candidates along with their toolchain type and constraints.
    Map<Label, ImmutableSet<Label>> candidates = new LinkedHashMap<>();
    for (Label label : labels) {
      if (getTarget(toolchainPackages, label) instanceof Rule rule
          && isNativeRule(rule, ToolchainRule.RULE_NAME)
          && !dependsOnConfiguration(rule, TOOLCHAIN_DEP_ATTRS)) {
        ImmutableSet.Builder<Label> deps = ImmutableSet.builder();
        RawAttributeMapper attributes = RawAttributeMapper.of(rule);
        for (String attribute : TOOLCHAIN_DEP_ATTRS) {
          attributes.visitLabels(attribute, deps::add);
        }
        candidates.put(label, deps.build());
      }
    }

    // Classify each dependency once, following alias chains one link at a time. Many toolchains
    // typically share the same dependencies. Each dependency is mapped to the first candidate that
    // reaches it, which an error in loading its package is reported for.
    Map<Label, Label> unclassified = new LinkedHashMap<>();
    for (Map.Entry<Label, ImmutableSet<Label>> entry : candidates.entrySet()) {
      for (Label dep : entry.getValue()) {
        if (!state.depKinds.containsKey(dep)) {
          unclassified.putIfAbsent(dep, entry.getKey());
        }
      }
    }
    while (!unclassified.isEmpty()) {
      SkyframeLookupResult depPackages =
          env.getValuesAndExceptions(
              unclassified.keySet().stream()
                  .map(Label::getPackageIdentifier)
                  .collect(toImmutableSet()));
      // Report an error for any toolchain before returning due to missing values so that it is
      // attributed to the toolchain even if the loading of other packages is aborted.
      for (Map.Entry<Label, Label> entry : unclassified.entrySet()) {
        try {
          var unused =
              depPackages.getOrThrow(
                  entry.getKey().getPackageIdentifier(), NoSuchPackageException.class);
        } catch (NoSuchPackageException e) {
          throw new RegisteredToolchainsFunctionException(
              new InvalidToolchainLabelException(entry.getValue(), e), Transience.PERSISTENT);
        }
      }
      if (env.valuesMissing()) {
        return null;
      }

      Map<Label, Label> nextUnclassified = new LinkedHashMap<>();
      for (Map.Entry<Label, Label> entry : unclassified.entrySet()) {
        Target dep = getTarget(depPackages, entry.getKey());
        DepKind depKind;
        if (dep instanceof Rule rule && isConfigIndependentAlias(rule)) {
          Label actual = RawAttributeMapper.of(rule).get(ALIAS_ACTUAL_ATTR, BuildType.LABEL);
          depKind = new DepKind.ConfigIndependentAlias(actual);
          if (!state.depKinds.containsKey(actual) && !unclassified.containsKey(actual)) {
            nextUnclassified.putIfAbsent(actual, entry.getValue());
          }
        } else if (dep instanceof Rule rule
            && NoConfigTransition.isInstance(rule.getRuleClassObject().getTransitionFactory())) {
          depKind = NO_CONFIG;
        } else {
          depKind = CONFIGURED;
        }
        state.depKinds.put(entry.getKey(), depKind);
      }
      unclassified = nextUnclassified;
    }

    return candidates.entrySet().stream()
        .filter(
            entry ->
                entry.getValue().stream()
                    .allMatch(dep -> isAnalyzedWithoutConfiguration(dep, state.depKinds)))
        .map(Map.Entry::getKey)
        .collect(toImmutableSet());
  }

  /**
   * Returns whether the given classified dependency is analyzed without a configuration, following
   * aliases.
   */
  private static boolean isAnalyzedWithoutConfiguration(Label dep, Map<Label, DepKind> depKinds) {
    Set<Label> visited = new HashSet<>();
    while (depKinds.get(dep) instanceof DepKind.ConfigIndependentAlias(Label actual)) {
      if (!visited.add(dep)) {
        // A cycle, which the analysis reports.
        return true;
      }
      dep = actual;
    }
    return depKinds.get(dep) instanceof DepKind.NoConfig;
  }

  /**
   * Returns whether the given rule is an {@code alias} that points at the same target in every
   * configuration and has no other dependencies that are analyzed in its configuration.
   */
  private static boolean isConfigIndependentAlias(Rule rule) {
    return isNativeRule(rule, ALIAS_RULE_NAME)
        && !dependsOnConfiguration(rule, ImmutableSet.of(ALIAS_ACTUAL_ATTR));
  }

  /**
   * Returns whether the analysis of the given rule may depend on its configuration through a {@code
   * select()} or a dependency that is analyzed in its configuration, ignoring the dependencies in
   * the given attributes.
   */
  private static boolean dependsOnConfiguration(Rule rule, ImmutableSet<String> ignoredAttributes) {
    RawAttributeMapper attributes = RawAttributeMapper.of(rule);
    for (Attribute attribute : rule.getRuleClassObject().getAttributeProvider().getAttributes()) {
      if (attributes.isConfigurable(attribute.getName())) {
        return true;
      }
    }
    boolean[] hasConfiguredDep = {false};
    attributes.visitAllLabels(
        (attribute, label) ->
            hasConfiguredDep[0] |=
                !ignoredAttributes.contains(attribute.getName())
                    && !NoConfigTransition.isInstance(attribute.getTransitionFactory()));
    return hasConfiguredDep[0];
  }

  @Nullable
  private static Target getTarget(SkyframeLookupResult packages, Label label) {
    return ((PackageValue) packages.get(label.getPackageIdentifier()))
        .getPackage()
        .getTargetOrNull(label.getName());
  }

  private static boolean isNativeRule(Rule rule, String ruleClassName) {
    return !rule.getRuleClassObject().isStarlark() && rule.getRuleClass().equals(ruleClassName);
  }
}
