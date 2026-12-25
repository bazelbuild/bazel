// Copyright 2020 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.BuildOptionDetails;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.ConfigConditions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions.IncludeConfigFragmentsEnum;
import com.google.devtools.build.lib.analysis.config.Fragment;
import com.google.devtools.build.lib.analysis.config.FragmentClassSet;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.analysis.config.transitions.TransitionFactory;
import com.google.devtools.build.lib.analysis.starlark.StarlarkAttributeTransitionProvider;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.Aspect;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.AttributeTransitionData;
import com.google.devtools.build.lib.packages.ConfigurationFragmentPolicy;
import com.google.devtools.build.lib.packages.ConfiguredAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.RuleClass;
import com.google.devtools.build.lib.packages.RuleTransitionData;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.rules.config.FeatureFlagValue;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetAndData;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;

/**
 * Utility methods for determining what {@link Fragment}s are required to analyze targets.
 *
 * <p>For example if a target reads <code>--copt</code> as part of its analysis logic, it requires
 * the {@code com.google.devtools.build.lib.rules.cpp.CppConfiguration} fragment.
 *
 * <p>Used by {@code
 * com.google.devtools.build.lib.query2.cquery.CqueryOptions#showRequiredConfigFragments}.
 */
public final class RequiredFragmentsUtil {

  private record ReplacedConfigKey(
      BuildConfigurationKey configuration,
      @Nullable BuildOptions fallbackOptions,
      ImmutableSet<Label> requiredStarlarkOptions) {}

  private static volatile ConcurrentHashMap<ReplacedConfigKey, BuildConfigurationKey>
      replacedConfigCache = new ConcurrentHashMap<>();

  public static void clearCaches() {
    replacedConfigCache = new ConcurrentHashMap<>();
  }

  /**
   * Returns {@code configuration} with every Starlark build setting not in {@code
   * requiredStarlarkOptions} removed. Native options are preserved unchanged.
   */
  public static BuildConfigurationKey removeUnrequiredStarlarkOptions(
      BuildConfigurationKey configuration, ImmutableSet<Label> requiredStarlarkOptions) {
    return replaceUnrequiredStarlarkOptions(
        configuration, requiredStarlarkOptions, /* fallbackOptions= */ null);
  }

  /**
   * Returns {@code configuration} with every Starlark build setting not in {@code
   * requiredStarlarkOptions} replaced by its value in {@code fallbackOptions} (or removed if {@code
   * fallbackOptions} is null or does not set it). Native options and {@code config_feature_flag}
   * entries are preserved from {@code configuration} unchanged.
   */
  public static BuildConfigurationKey replaceUnrequiredStarlarkOptions(
      BuildConfigurationKey configuration,
      ImmutableSet<Label> requiredStarlarkOptions,
      @Nullable BuildOptions fallbackOptions) {
    if (fallbackOptions != null && configuration.getOptions().equals(fallbackOptions)) {
      return configuration;
    }
    if (configuration.getOptions().getStarlarkOptions().isEmpty()
        && (fallbackOptions == null || fallbackOptions.getStarlarkOptions().isEmpty())) {
      return configuration;
    }
    return replacedConfigCache.computeIfAbsent(
        new ReplacedConfigKey(configuration, fallbackOptions, requiredStarlarkOptions),
        RequiredFragmentsUtil::computeReplacedStarlarkOptions);
  }

  private static BuildConfigurationKey computeReplacedStarlarkOptions(ReplacedConfigKey key) {
    BuildConfigurationKey configuration = key.configuration();
    ImmutableSet<Label> requiredStarlarkOptions = key.requiredStarlarkOptions();
    BuildOptions keyOptions = configuration.getOptions();
    ImmutableMap<Label, Object> starlarkOptions = keyOptions.getStarlarkOptions();
    ImmutableMap<Label, Object> fallbackStarlarkOptions =
        key.fallbackOptions() == null
            ? ImmutableMap.of()
            : key.fallbackOptions().getStarlarkOptions();
    BuildOptions.Builder options = null;
    for (Label setting : Sets.union(starlarkOptions.keySet(), fallbackStarlarkOptions.keySet())) {
      Object currentValue = starlarkOptions.get(setting);
      Object fallbackValue = fallbackStarlarkOptions.get(setting);
      if (requiredStarlarkOptions.contains(setting)
          || currentValue instanceof FeatureFlagValue
          || fallbackValue instanceof FeatureFlagValue
          || Objects.equals(currentValue, fallbackValue)) {
        continue;
      }
      if (options == null) {
        options = keyOptions.toBuilder();
      }
      if (fallbackValue != null) {
        options.addStarlarkOption(setting, fallbackValue);
      } else {
        options.removeStarlarkOption(setting);
      }
    }
    if (options == null) {
      return configuration;
    }
    return BuildConfigurationKey.create(options.build());
  }

  /**
   * Returns a {@link RequiredConfigFragmentsProvider} identifying all pieces of configuration a
   * target requires, or {@code null} if required config fragments are not enabled (see {@link
   * CoreOptions#includeRequiredConfigFragmentsProvider}).
   *
   * <p>The returned config state includes things that are known to be required at the time when the
   * target's dependencies have already been analyzed but before it's been analyzed itself. See
   * {@link RuleConfiguredTargetBuilder#maybeAddRequiredConfigFragmentsProvider} for the remaining
   * pieces of config state.
   *
   * <p>If {@code configuration} is {@link CoreOptions.IncludeConfigFragmentsEnum#DIRECT}, the
   * result includes only the config state considered to be directly required by this target. If
   * it's {@link CoreOptions.IncludeConfigFragmentsEnum#TRANSITIVE}, it also includes config state
   * needed by transitive dependencies. If it's {@link
   * CoreOptions.IncludeConfigFragmentsEnum#TRANSITIVE_STARLARK_ONLY}, it includes only the Starlark
   * options needed by this target and its transitive dependencies. If it's {@link
   * CoreOptions.IncludeConfigFragmentsEnum#OFF}, this method returns {@code null}.
   *
   * <p>{@code select()}s and toolchain dependencies are considered when looking at what config
   * state is required.
   *
   * @param target the target
   * @param configuration the configuration for this target
   * @param universallyRequiredFragments fragments that are always required even if not explicitly
   *     specified for this target
   * @param configConditions <code>config_settings</code> required by this target's <code>select
   *     </code>s. Used for a) figuring out which options <code>select</code>s read and b) figuring
   *     out which transitions are attached to the target. {@link TransitionFactory}, which
   *     determines the transitions, may read the target's attributes.
   * @param prerequisites all prerequisites of {@code target}
   * @param toolchainContexts the target's toolchain contexts, or {@code null} if it has none. The
   *     build settings read by toolchain resolution are added to the result.
   * @param starlarkExecTransition the Starlark transition implementing the exec transition
   * @return {@link RequiredConfigFragmentsProvider} or {@code null} if not enabled
   */
  @Nullable
  public static RequiredConfigFragmentsProvider getRuleRequiredFragmentsIfEnabled(
      Rule target,
      BuildConfigurationValue configuration,
      FragmentClassSet universallyRequiredFragments,
      ConfigConditions configConditions,
      Iterable<ConfiguredTarget> prerequisites,
      @Nullable ToolchainCollection<?> toolchainContexts,
      @Nullable StarlarkAttributeTransitionProvider starlarkExecTransition) {
    var requiredFragments =
        collectBaseRuleRequirements(
            target,
            configuration,
            universallyRequiredFragments,
            configConditions,
            prerequisites,
            toolchainContexts);
    if (requiredFragments == null) {
      return null;
    }
    RuleClass ruleClass = target.getRuleClassObject();
    ConfiguredAttributeMapper attributes =
        ConfiguredAttributeMapper.of(target, configConditions.asProviders(), configuration);
    if (!ruleClass.isStarlark()) {
      ruleClass
          .getConfiguredTargetFactory(RuleConfiguredTargetFactory.class)
          .addRuleImplSpecificRequiredConfigFragments(requiredFragments, attributes, configuration);
    }
    addRequiredFragmentsFromAttributeTransitions(
        requiredFragments,
        target,
        attributes,
        configuration.getBuildOptionDetails(),
        starlarkExecTransition);

    // We consider build settings (which are both targets and configuration) to require themselves.
    if (target.isBuildSetting()) {
      requiredFragments.addStarlarkOption(target.getLabel());
      if (attributes.has("scope", Type.STRING)) {
        String scope = attributes.get("scope", Type.STRING);
        if (scope != null && scope.startsWith(Scope.CUSTOM_EXEC_SCOPE_PREFIX)) {
          requiredFragments.addStarlarkOption(
              Label.parseCanonicalUnchecked(
                  scope.substring(Scope.CUSTOM_EXEC_SCOPE_PREFIX.length())));
        }
      }
    }

    addCustomExecScopeFlags(requiredFragments, configuration);
    return requiredFragments.build();
  }

  /**
   * Variation of {@link #getRuleRequiredFragmentsIfEnabled} for aspects.
   *
   * @param aspect the aspect
   * @param aspectFactory the corresponding {@link ConfiguredAspectFactory}
   * @param associatedTarget the target this aspect is attached to
   * @param configuration the configuration for this aspect
   * @param universallyRequiredFragments fragments that are always required even if not explicitly
   *     specified for this aspect
   * @param configConditions <code>config_settings</code> required by <code>select</code>s on the
   *     associated target. Used for figuring out which transitions are attached to the target.
   * @param prerequisites all prerequisites of {@code aspect}
   * @param toolchainContexts the aspect's toolchain contexts, or {@code null} if it has none. The
   *     build settings read by toolchain resolution are added to the result.
   * @param starlarkExecTransition the Starlark transition implementing the exec transition
   * @return {@link RequiredConfigFragmentsProvider} or {@code null} if not enabled
   */
  @Nullable
  public static RequiredConfigFragmentsProvider getAspectRequiredFragmentsIfEnabled(
      Aspect aspect,
      ConfiguredAspectFactory aspectFactory,
      Rule associatedTarget,
      BuildConfigurationValue configuration,
      FragmentClassSet universallyRequiredFragments,
      ConfigConditions configConditions,
      Iterable<ConfiguredTarget> prerequisites,
      @Nullable ToolchainCollection<?> toolchainContexts,
      StarlarkAttributeTransitionProvider starlarkExecTransition) {
    IncludeConfigFragmentsEnum mode = getRequiredFragmentsMode(configuration);
    if (mode == IncludeConfigFragmentsEnum.OFF) {
      return null;
    }
    RequiredConfigFragmentsProvider.Builder requiredFragments =
        getRequiredFragments(
            mode,
            configuration,
            universallyRequiredFragments,
            aspect.getDefinition().getConfigurationFragmentPolicy(),
            configConditions,
            prerequisites,
            toolchainContexts);
    if (mode != IncludeConfigFragmentsEnum.TRANSITIVE_STARLARK_ONLY) {
      aspectFactory.addAspectImplSpecificRequiredConfigFragments(requiredFragments);
    }
    addRequiredFragmentsFromAspectTransitions(
        requiredFragments,
        aspect,
        ConfiguredAttributeMapper.of(
            associatedTarget, configConditions.asProviders(), configuration),
        configuration.getBuildOptionDetails(),
        starlarkExecTransition);
    addCustomExecScopeFlags(requiredFragments, configuration);
    return requiredFragments.build();
  }

  /**
   * When a build setting with {@code scope = "exec:--<flag>"} is required, its partner flag is
   * required too: exec transitions copy the partner flag's value into the scoped setting, and
   * {@code FunctionTransitionUtil#getExecPropagatingStarlarkFlags} requires the partner flag to be
   * present in {@code BuildOptions} whenever the scoped setting is.
   */
  private static void addCustomExecScopeFlags(
      RequiredConfigFragmentsProvider.Builder requiredFragments,
      BuildConfigurationValue configuration) {
    for (var entry : configuration.starlarkFlagDetails().customExecScopeValues().values()) {
      if (requiredFragments.requiresStarlarkOption(entry.flag())) {
        requiredFragments.addStarlarkOption(entry.hostFlag());
      }
    }
  }

  /** Internal implementation that handles requirements common to both rules and aspects. */
  private static RequiredConfigFragmentsProvider.Builder getRequiredFragments(
      IncludeConfigFragmentsEnum mode,
      BuildConfigurationValue configuration,
      FragmentClassSet universallyRequiredFragments,
      ConfigurationFragmentPolicy configurationFragmentPolicy,
      ConfigConditions configConditions,
      Iterable<ConfiguredTarget> prerequisites,
      @Nullable ToolchainCollection<?> toolchainContexts) {
    RequiredConfigFragmentsProvider.Builder requiredFragments =
        RequiredConfigFragmentsProvider.builder(
            mode == IncludeConfigFragmentsEnum.TRANSITIVE_STARLARK_ONLY);

    if (mode == IncludeConfigFragmentsEnum.TRANSITIVE
        || mode == IncludeConfigFragmentsEnum.TRANSITIVE_STARLARK_ONLY) {
      // Add transitive requirements first, which results in better performance. See explanation on
      // RequiredConfigFragmentsProvider.Builder.
      addTransitivelyRequiredFragments(requiredFragments, prerequisites);
    } else {
      addStarlarkBuildSettings(requiredFragments, prerequisites);
    }

    if (mode != IncludeConfigFragmentsEnum.TRANSITIVE_STARLARK_ONLY) {
      // Add directly required fragments:
      requiredFragments
          // Fragments explicitly required by the native target/aspect definition API:
          .addFragmentClasses(configurationFragmentPolicy.getRequiredConfigurationFragments())
          // Fragments explicitly required by the Starlark target/aspect definition API (nulls are
          // filtered because the rule definition may reference non-existent fragments):
          .addFragmentClasses(
              Collections2.filter(
                  Collections2.transform(
                      configurationFragmentPolicy.getRequiredStarlarkFragments(),
                      configuration::getStarlarkFragmentByName),
                  Objects::nonNull))
          // Fragments universally required by everything:
          .addFragmentClasses(universallyRequiredFragments);
    }
    // Fragments required by attached select()s. Propagating fragments from the config conditions as
    // configured targets (rather than as providers) is necessary in case of a dependency on an
    // alias that resolves to a config setting. Providers only reflect the resolved settings, which
    // won't include fragments required to resolve a select within the alias rule (b/237534193).
    for (ConfiguredTargetAndData targetAndData : configConditions.asConfiguredTargets().values()) {
      requiredFragments.merge(
          targetAndData.getConfiguredTarget().getProvider(RequiredConfigFragmentsProvider.class));
    }
    // Build settings read by toolchain target_settings for the toolchain types this target
    // requests. They choose which toolchain is selected for those types, even when the selected
    // toolchain itself doesn't read them.
    if (toolchainContexts != null) {
      for (ToolchainContext toolchainContext : toolchainContexts.contextMap().values()) {
        requiredFragments.addStarlarkOptions(toolchainContext.toolchainResolutionFlags());
      }
    }
    return requiredFragments;
  }

  /**
   * Returns the requirements known when analysis stops at the target's compatibility check. Its
   * toolchains and attribute transitions have not been evaluated.
   */
  @Nullable
  public static RequiredConfigFragmentsProvider getDirectIncompatibilityFragmentsIfEnabled(
      Rule target,
      BuildConfigurationValue configuration,
      FragmentClassSet universalFragments,
      ConfigConditions configConditions,
      Iterable<ConfiguredTarget> compatibilityDeps) {
    var fragments =
        collectBaseRuleRequirements(
            target,
            configuration,
            universalFragments,
            configConditions,
            compatibilityDeps,
            /* toolchainContexts= */ null);
    if (fragments == null) {
      return null;
    }
    addCustomExecScopeFlags(fragments, configuration);
    return fragments.build();
  }

  @Nullable
  private static RequiredConfigFragmentsProvider.Builder collectBaseRuleRequirements(
      Rule target,
      BuildConfigurationValue configuration,
      FragmentClassSet universallyRequiredFragments,
      ConfigConditions configConditions,
      Iterable<ConfiguredTarget> prerequisites,
      @Nullable ToolchainCollection<?> toolchainContexts) {
    IncludeConfigFragmentsEnum mode = getRequiredFragmentsMode(configuration);
    if (mode == IncludeConfigFragmentsEnum.OFF) {
      return null;
    }
    RuleClass ruleClass = target.getRuleClassObject();
    RequiredConfigFragmentsProvider.Builder requiredFragments =
        getRequiredFragments(
            mode,
            configuration,
            universallyRequiredFragments,
            ruleClass.getConfigurationFragmentPolicy(),
            configConditions,
            prerequisites,
            toolchainContexts);
    ruleClass
        .getTransitionFactory()
        .create(
            RuleTransitionData.create(
                target, configConditions.asProviders(), configuration.checksum()))
        .addRequiredFragments(requiredFragments, configuration.getBuildOptionDetails());
    return requiredFragments;
  }

  /**
   * Adds the requirements of transitions on this rule's attributes.
   *
   * <p>If an attribute points to a rule whose incoming transition depends on an option, {@link
   * #collectBaseRuleRequirements} includes that option in the required fragments for the child
   * because the child's properties determine that dependency.
   */
  private static void addRequiredFragmentsFromAttributeTransitions(
      RequiredConfigFragmentsProvider.Builder requiredFragments,
      Rule target,
      ConfiguredAttributeMapper attributeMap,
      BuildOptionDetails optionDetails,
      @Nullable StarlarkAttributeTransitionProvider starlarkExecTransition) {
    // We don't set the execution platform in this data because a) that doesn't affect which
    // fragments are required and b) it's one less parameter we have to pass to
    // RequiredFragmenstUtil's public interface.
    AttributeTransitionData attributeTransitionData =
        AttributeTransitionData.builder()
            .attributes(attributeMap)
            .analysisData(starlarkExecTransition)
            .build();
    for (Attribute attribute : target.getRuleClassObject().getAttributeProvider().getAttributes()) {
      if (attribute.getTransitionFactory() != null) {
        attribute
            .getTransitionFactory()
            .create(attributeTransitionData)
            .addRequiredFragments(requiredFragments, optionDetails);
      }
    }
  }

  /**
   * Adds required fragments from transitions "attached" to an aspect.
   *
   * <p>"Attached" means the transition is attached to one of the aspect's attributes. Transitions
   * can't be attached directly to aspects themselves.
   */
  private static void addRequiredFragmentsFromAspectTransitions(
      RequiredConfigFragmentsProvider.Builder requiredFragments,
      Aspect aspect,
      ConfiguredAttributeMapper attributeMap,
      BuildOptionDetails optionDetails,
      StarlarkAttributeTransitionProvider starlarkExecTransition) {
    AttributeTransitionData attributeTransitionData =
        AttributeTransitionData.builder()
            .attributes(attributeMap)
            .analysisData(starlarkExecTransition)
            .build();
    for (Attribute attribute : aspect.getDefinition().getAttributes().values()) {
      if (attribute.getTransitionFactory() != null) {
        attribute
            .getTransitionFactory()
            .create(attributeTransitionData)
            .addRequiredFragments(requiredFragments, optionDetails);
      }
    }
  }

  private static void addTransitivelyRequiredFragments(
      RequiredConfigFragmentsProvider.Builder requiredFragments,
      Iterable<ConfiguredTarget> prerequisites) {
    for (ConfiguredTarget prereq : prerequisites) {
      RequiredConfigFragmentsProvider depProvider =
          prereq.getProvider(RequiredConfigFragmentsProvider.class);
      if (depProvider != null) {
        requiredFragments.merge(depProvider);
      }
    }
  }

  /**
   * Adds dependencies on Starlark build settings.
   *
   * <p>Starlark build settings are considered direct requirements on the rule even though they are
   * technically dependencies. Note that this method only needs to be called in {@link
   * IncludeConfigFragmentsEnum#DIRECT} mode, since {@link IncludeConfigFragmentsEnum#TRANSITIVE}
   * mode will already pick up these requirements from dependencies.
   */
  private static void addStarlarkBuildSettings(
      RequiredConfigFragmentsProvider.Builder requiredFragments,
      Iterable<ConfiguredTarget> prerequisites) {
    for (ConfiguredTarget prereq : prerequisites) {
      BuildSettingProvider buildSettingProvider = prereq.getProvider(BuildSettingProvider.class);
      if (buildSettingProvider != null) {
        requiredFragments.addStarlarkOption(buildSettingProvider.getLabel());
      }
    }
  }

  private static IncludeConfigFragmentsEnum getRequiredFragmentsMode(
      BuildConfigurationValue config) {
    return checkNotNull(
        config.getOptions().get(CoreOptions.class).getIncludeRequiredConfigFragmentsProvider());
  }

  private RequiredFragmentsUtil() {}
}
