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

package com.google.devtools.build.lib.skyframe.toolchains;

import static com.google.common.collect.ImmutableSet.toImmutableSet;

import com.google.common.collect.HashBasedTable;
import com.google.common.collect.HashMultimap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.common.collect.ImmutableTable;
import com.google.common.collect.SetMultimap;
import com.google.common.collect.Table;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.PlatformConfiguration;
import com.google.devtools.build.lib.analysis.RequiredConfigFragmentsProvider;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.analysis.platform.PlatformProviderUtils;
import com.google.devtools.build.lib.bazel.bzlmod.ExternalDepsException;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NoSuchPackageException;
import com.google.devtools.build.lib.packages.NonconfigurableAttributeMapper;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.rules.platform.ToolchainRule;
import com.google.devtools.build.lib.server.FailureDetails.Toolchain.Code;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.ConfiguredValueCreationException;
import com.google.devtools.build.lib.skyframe.PackageValue;
import com.google.devtools.build.lib.skyframe.TargetPatternUtil;
import com.google.devtools.build.lib.util.StringUtil;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import java.util.Collection;
import java.util.Map;
import java.util.function.Consumer;
import javax.annotation.Nullable;

/**
 * {@link SkyFunction} that returns all registered toolchains available for toolchain resolution in
 * a given target configuration.
 */
public class RegisteredToolchainsFunction implements SkyFunction {

  private static final String TOOLCHAIN_TYPE_RULE_NAME = "toolchain_type";
  private static final String ALIAS_RULE_NAME = "alias";
  private static final String ALIAS_ACTUAL_ATTR = "actual";

  @Nullable
  @Override
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws SkyFunctionException, InterruptedException {
    RegisteredToolchainsValue.Key key = (RegisteredToolchainsValue.Key) skyKey;
    BuildConfigurationValue configuration =
        (BuildConfigurationValue) env.getValue(key.getConfigurationKey());
    if (configuration == null) {
      return null;
    }

    // Expand the registered toolchains. This is shared by all configurations with the same
    // --extra_toolchains.
    ToolchainDeclarationsValue declarations;
    try {
      declarations =
          (ToolchainDeclarationsValue)
              env.getValueOrThrow(
                  ToolchainDeclarationsValue.Key.create(
                      configuration.getFragment(PlatformConfiguration.class).getExtraToolchains(),
                      key.restrictToModule()),
                  InvalidToolchainLabelException.class);
    } catch (InvalidToolchainLabelException e) {
      throw new RegisteredToolchainsFunctionException(e, Transience.PERSISTENT);
    }
    if (declarations == null) {
      return null;
    }

    ImmutableList<Label> toolchainLabels =
        filterToolchainTypes(env, declarations.labels(), key.toolchainType());
    if (toolchainLabels == null) {
      return null;
    }

    // Load the configured target for each, and get the declared toolchain providers.
    ImmutableSetMultimap.Builder<Label, Label> toolchainResolutionFlags =
        ImmutableSetMultimap.builder();
    ImmutableList<DeclaredToolchainInfo> registeredToolchains =
        configureRegisteredToolchains(
            env, configuration, toolchainLabels, toolchainResolutionFlags);
    if (env.valuesMissing()) {
      return null;
    }

    // Check which toolchains are valid according to their configuration.
    ImmutableList.Builder<DeclaredToolchainInfo> validToolchains = new ImmutableList.Builder<>();
    // Some toolchains end up with repeated reasons, so use a HashBasedTable to handle duplicates.
    Table<Label, Label, String> rejectedToolchains = key.debug() ? HashBasedTable.create() : null;
    for (DeclaredToolchainInfo toolchain : registeredToolchains) {
      try {
        Consumer<String> errorHandler =
            key.debug()
                ? message ->
                    rejectedToolchains.put(
                        toolchain.toolchainType().typeLabel(), toolchain.targetLabel(), message)
                : null;
        if (ConfigMatchingUtil.validate(
            toolchain.targetLabel(),
            toolchain.targetSettings(),
            errorHandler,
            ToolchainRule.TARGET_SETTING_ATTR)) {
          validToolchains.add(toolchain);
        }
      } catch (InvalidConfigurationException e) {
        throw new RegisteredToolchainsFunctionException(
            new InvalidToolchainLabelException(toolchain.targetLabel(), e), Transience.PERSISTENT);
      }
    }

    return RegisteredToolchainsValue.create(
        validToolchains.build(),
        rejectedToolchains != null ? ImmutableTable.copyOf(rejectedToolchains) : null,
        toolchainResolutionFlags.build());
  }

  /**
   * Skips native declarations for unrelated types before configured target analysis.
   *
   * <p>Each configuration can now have one {@link RegisteredToolchainsValue.Key} per requested
   * type instead of one for all types. When only a subset of registered types is requested, these
   * keys together configure fewer toolchain declarations.
   */
  @Nullable
  private static ImmutableList<Label> filterToolchainTypes(
      Environment env, ImmutableList<Label> labels, Label requestedType)
      throws InterruptedException, RegisteredToolchainsFunctionException {
    SkyframeLookupResult packages =
        env.getValuesAndExceptions(
            labels.stream().map(Label::getPackageIdentifier).collect(toImmutableSet()));

    ImmutableMap.Builder<Label, Label> declaredTypes = ImmutableMap.builder();
    for (Label label : labels) {
      Target target = getTarget(packages, label, label);
      if (target instanceof Rule rule
          && !rule.getRuleClassObject().isStarlark()
          && rule.getRuleClass().equals(ToolchainRule.RULE_NAME)) {
        Label declaredType =
            NonconfigurableAttributeMapper.of(rule)
                .get(ToolchainRule.TOOLCHAIN_TYPE_ATTR, BuildType.LABEL);
        // Configured target analysis reports missing mandatory toolchain_type attributes.
        if (declaredType != null && !declaredType.equals(requestedType)) {
          declaredTypes.put(label, declaredType);
        }
      }
    }
    if (env.valuesMissing()) {
      return null;
    }

    ImmutableMap<Label, Label> resolvedTypes =
        resolveToolchainTypes(env, declaredTypes.buildOrThrow());
    if (resolvedTypes == null) {
      return null;
    }

    ImmutableList.Builder<Label> result = ImmutableList.builder();
    for (Label label : labels) {
      Label resolvedType = resolvedTypes.get(label);
      if (resolvedType == null || resolvedType.equals(requestedType)) {
        result.add(label);
      }
    }
    return result.build();
  }

  /**
   * Maps each toolchain in {@code declaredTypes} to the native {@code toolchain_type} target that
   * its declared type names in every configuration, either directly or through native {@code alias}
   * targets without a {@code select()}.
   *
   * <p>All other toolchains are missing from the result: they need configured target analysis,
   * which resolves a {@code select()} and reports cycles and missing or invalid targets.
   */
  @Nullable
  private static ImmutableMap<Label, Label> resolveToolchainTypes(
      Environment env, ImmutableMap<Label, Label> declaredTypes)
      throws InterruptedException, RegisteredToolchainsFunctionException {
    ImmutableMap.Builder<Label, Label> result = ImmutableMap.builder();
    // Follows one link of every alias chain per round, from each toolchain to its current target.
    SetMultimap<Label, Label> visited = HashMultimap.create();
    ImmutableMap<Label, Label> pending = declaredTypes;
    while (!pending.isEmpty()) {
      SkyframeLookupResult packages =
          env.getValuesAndExceptions(
              pending.values().stream().map(Label::getPackageIdentifier).collect(toImmutableSet()));
      ImmutableMap.Builder<Label, Label> next = ImmutableMap.builder();
      for (Map.Entry<Label, Label> entry : pending.entrySet()) {
        if (!(getTarget(packages, entry.getValue(), entry.getKey()) instanceof Rule rule)
            || rule.getRuleClassObject().isStarlark()) {
          continue;
        }
        if (rule.getRuleClass().equals(TOOLCHAIN_TYPE_RULE_NAME)) {
          result.put(entry.getKey(), rule.getLabel());
        } else if (rule.getRuleClass().equals(ALIAS_RULE_NAME)) {
          RawAttributeMapper attributes = RawAttributeMapper.of(rule);
          if (attributes.isConfigurable(ALIAS_ACTUAL_ATTR)) {
            continue;
          }
          Label actual = attributes.get(ALIAS_ACTUAL_ATTR, BuildType.LABEL);
          if (actual != null && visited.put(entry.getKey(), actual)) {
            next.put(entry.getKey(), actual);
          }
        }
      }
      if (env.valuesMissing()) {
        return null;
      }
      pending = next.buildOrThrow();
    }
    return result.buildOrThrow();
  }

  @Nullable
  private static Target getTarget(SkyframeLookupResult packages, Label label, Label toolchain)
      throws RegisteredToolchainsFunctionException {
    try {
      PackageValue value =
          (PackageValue)
              packages.getOrThrow(label.getPackageIdentifier(), NoSuchPackageException.class);
      return value == null ? null : value.getPackage().getTargetOrNull(label.getName());
    } catch (NoSuchPackageException e) {
      // With --nokeep_going, configured target analysis no longer runs after this error, so nothing
      // else would name the toolchain.
      throw new RegisteredToolchainsFunctionException(
          new InvalidToolchainLabelException(toolchain, e), Transience.PERSISTENT);
    }
  }

  /**
   * Configures the {@code toolchain} targets in {@code labels} and returns their {@link
   * DeclaredToolchainInfo}s.
   *
   * <p>Also adds to {@code toolchainResolutionFlags}, keyed by toolchain type, the Starlark flags
   * each {@code toolchain} target requires. These are the flags its {@code target_settings} read.
   */
  @Nullable
  private static ImmutableList<DeclaredToolchainInfo> configureRegisteredToolchains(
      Environment env,
      BuildConfigurationValue configuration,
      Collection<Label> labels,
      ImmutableSetMultimap.Builder<Label, Label> toolchainResolutionFlags)
      throws InterruptedException, RegisteredToolchainsFunctionException {
    ImmutableSet<ActionLookupKey> keys =
        labels.stream()
            .map(
                label ->
                    ConfiguredTargetKey.builder()
                        .setLabel(label)
                        .setConfiguration(configuration)
                        .build())
            .collect(toImmutableSet());

    SkyframeLookupResult values = env.getValuesAndExceptions(keys);
    ImmutableList.Builder<DeclaredToolchainInfo> toolchains = new ImmutableList.Builder<>();
    boolean valuesMissing = false;
    for (ActionLookupKey key : keys) {
      Label toolchainLabel = key.getLabel();
      try {
        SkyValue value = values.getOrThrow(key, ConfiguredValueCreationException.class);
        if (value == null) {
          valuesMissing = true;
          continue;
        }

        ConfiguredTarget target = ((ConfiguredTargetValue) value).getConfiguredTarget();
        DeclaredToolchainInfo toolchainInfo = PlatformProviderUtils.declaredToolchainInfo(target);
        if (toolchainInfo == null) {
          throw new RegisteredToolchainsFunctionException(
              new InvalidToolchainLabelException(toolchainLabel), Transience.PERSISTENT);
        }
        toolchains.add(toolchainInfo);
        RequiredConfigFragmentsProvider requiredFragments =
            target.getProvider(RequiredConfigFragmentsProvider.class);
        if (requiredFragments != null) {
          toolchainResolutionFlags.putAll(
              toolchainInfo.toolchainType().typeLabel(), requiredFragments.starlarkOptions());
        }
      } catch (ConfiguredValueCreationException e) {
        throw new RegisteredToolchainsFunctionException(
            new InvalidToolchainLabelException(toolchainLabel, e), Transience.PERSISTENT);
      }
    }

    if (valuesMissing) {
      return null;
    }
    return toolchains.build();
  }

  /**
   * Used to indicate that the given {@link Label} represents a {@link ConfiguredTarget} which is
   * not a valid {@link DeclaredToolchainInfo} provider.
   */
  public static final class InvalidToolchainLabelException extends ToolchainException {

    public InvalidToolchainLabelException(Label invalidLabel) {
      super(
          formatMessage(
              invalidLabel.getCanonicalForm(),
              "target does not provide the DeclaredToolchainInfo provider"));
    }

    public InvalidToolchainLabelException(TargetPatternUtil.InvalidTargetPatternException e) {
      this(e.getInvalidPattern(), e.getTpe());
    }

    public InvalidToolchainLabelException(String invalidPattern, TargetParsingException e) {
      super(formatMessage(invalidPattern, e.getMessage()), e);
    }

    public InvalidToolchainLabelException(Label invalidLabel, ConfiguredValueCreationException e) {
      super(formatMessage(invalidLabel.getCanonicalForm(), e.getMessage()), e);
    }

    public InvalidToolchainLabelException(Label invalidLabel, NoSuchPackageException e) {
      super(formatMessage(invalidLabel.getCanonicalForm(), e.getMessage()), e);
    }

    public InvalidToolchainLabelException(Label invalidLabel, InvalidConfigurationException e) {
      super(formatMessage(invalidLabel.getCanonicalForm(), e.getMessage()), e);
    }

    @Override
    protected Code getDetailedCode() {
      return Code.INVALID_TOOLCHAIN;
    }

    private static String formatMessage(String invalidPattern, String reason) {
      return StringUtil.formatNested(
          String.format("invalid registered toolchain '%s'", invalidPattern), reason);
    }
  }

  /**
   * Used to declare all the exception types that can be wrapped in the exception thrown by {@link
   * #compute}.
   */
  public static class RegisteredToolchainsFunctionException extends SkyFunctionException {

    public RegisteredToolchainsFunctionException(
        InvalidToolchainLabelException cause, Transience transience) {
      super(cause, transience);
    }

    public RegisteredToolchainsFunctionException(
        ExternalDepsException cause, Transience transience) {
      super(cause, transience);
    }
  }
}
