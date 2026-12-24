// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis.producers;

import com.google.common.base.Preconditions;
import com.google.common.base.Verify;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.analysis.config.transitions.BaselineOptionsValue;
import com.google.devtools.build.lib.analysis.platform.PlatformValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.TransitionException;
import com.google.devtools.build.lib.analysis.test.TestConfiguration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.rules.config.ConfigFeatureFlagOptions;
import com.google.devtools.build.lib.rules.config.FeatureFlagValue;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.skyframe.config.ParsedFlagsValue;
import com.google.devtools.build.lib.skyframe.config.PlatformMappingException;
import com.google.devtools.build.lib.skyframe.config.PlatformMappingValue;
import com.google.devtools.build.lib.skyframe.toolchains.PlatformLookupUtil.InvalidPlatformException;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.state.StateMachine;
import com.google.devtools.build.skyframe.state.StateMachine.ValueOrExceptionSink;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import javax.annotation.Nullable;

/**
 * Creates the needed {@link BuildConfigurationKey} instance for a single {@link BuildOptions},
 * including merging in any platform-based flags or a platform mapping.
 *
 * <p>Platform-based flags and platform mappings are mutually exclusive: only one will be applied if
 * they are present. Trying to mix and match would be possible but confusing, especially if they try
 * to change the same flag. The logic is:
 *
 * <ul>
 *   <li>If {@link PlatformOptions#platforms} specifies a target platform, look up the {@link
 *       PlatformValue}. If it specifies {@linkplain PlatformValue#parsedFlags flags}, use {@link
 *       ParsedFlagsValue#mergeWith}.
 *   <li>If {@link PlatformOptions#platforms} does not specify a target platform, or if the target
 *       platform does not specify {@linkplain PlatformValue#parsedFlags flags}, look up the {@link
 *       PlatformMappingValue} and use {@link PlatformMappingValue#map}.
 * </ul>
 *
 * <p>A target platform named through an {@code alias} is first replaced by the platform the alias
 * points to, so the flags or mapping of that platform apply and an alias yields the same key as the
 * platform it names. Toolchain resolution and the exec transition already use the actual platform.
 * A mapping entry for the alias still applies if the platform it names has none. When the mapping
 * chooses the target platform, because none is given (usually {@code --host_platform}) or because
 * an entry sets {@code --platforms}, that platform is resolved the same way, but its own flags and
 * mapping entry are still not applied.
 *
 * <p>Scopes for starlark flags also get applied before producing the final BuildConfigurationKey.
 * Scopes are applied after platform-based flags or platform mappings are applied. The logic is:
 *
 * <ul>
 *   <li>The scopes of the starlark flags are taken from the source configuration if it sets all of
 *       them and looked up via {@link StarlarkBuildSettingsDetailsValue} otherwise.
 *   <li>If no starlark flag has ScopeType.PROJECT, no further processing is done.
 *   <li>If the ScopeType for a flag is ScopeType.PROJECT, and the flag is not in the scope of the
 *       current package, the flag is reset to its baseline value if it is present in the baseline.
 *       If the flag is not present in the baseline, it is removed. This is to ensure that we do not
 *       trigger an addition ST-<hash>, which defeats the purpose of scoping.
 *   <li>If the ScopeType for a flag is ScopeType.PROJECT, and the flag is in the scope of the
 *       current package, the flag keeps its current value.
 * </ul>
 *
 * @param <C> The type of the context variable that the producer will pass via the {@link
 *     ResultSink} so that consumers can identify which options are which.
 */
public final class BuildConfigurationKeyProducer<C>
    implements StateMachine,
        ValueOrExceptionSink<PlatformMappingException>,
        PlatformProducer.ResultSink {

  /** Interface for clients to accept results of this computation. */
  public interface ResultSink<C> {

    void acceptOptionsParsingError(OptionsParsingException e);

    void acceptPlatformMappingError(PlatformMappingException e);

    void acceptPlatformFlagsError(InvalidPlatformException error);

    /** Accepts an error resolving the scopes of the options' Starlark flags. */
    void acceptTransitionError(TransitionException e);

    void acceptTransitionedConfiguration(C context, BuildConfigurationKey transitionedOptionKey);
  }

  // -------------------- Input --------------------
  private final ResultSink<C> sink;
  private final StateMachine runAfter;
  private final C context;
  private final BuildOptions options;
  private final boolean forBaseline;
  private final StarlarkBuildSettingsDetailsValue sourceFlagDetails;
  private final Label label;

  // -------------------- Internal State --------------------
  private PlatformValue targetPlatformValue;
  private BuildOptions platformResolvedOptions;
  private PlatformMappingValue platformMappingValue;
  private StarlarkBuildSettingsDetailsValue flagDetails;
  private boolean flagDetailsError;
  private BuildOptions postPlatformProcessedOptions;
  private BuildOptions baselineConfiguration;

  /**
   * @param forBaseline whether {@code options} are the baseline configuration's options, which
   *     aren't scoped since that would create a cycle
   * @param sourceFlagDetails the details of the Starlark flags of the configuration {@code options}
   *     was transitioned from, or {@link StarlarkBuildSettingsDetailsValue#EMPTY} if the caller has
   *     none.
   */
  BuildConfigurationKeyProducer(
      ResultSink<C> sink,
      StateMachine runAfter,
      C context,
      BuildOptions options,
      boolean forBaseline,
      StarlarkBuildSettingsDetailsValue sourceFlagDetails,
      Label label) {
    this.sink = sink;
    this.runAfter = runAfter;
    this.context = context;
    this.options = options;
    this.forBaseline = forBaseline;
    this.sourceFlagDetails = sourceFlagDetails;
    this.label = label;
    this.platformResolvedOptions = options;
  }

  @Override
  public StateMachine step(Tasks tasks) {
    // Requested here so that the lookup, if any, is batched with the platform lookups below.
    // findFlagDetails covers the rare Starlark flags added by platform processing.
    requestFlagDetails(tasks, options);

    // Short-circuit if there are no platform options.
    var platformOptions = options.get(PlatformOptions.class);
    if (platformOptions == null) {
      this.postPlatformProcessedOptions = options;
      return this::findFlagDetails;
    }

    List<Label> targetPlatforms = platformOptions.getPlatforms();
    if (targetPlatforms.size() == 1) {
      // TODO: https://github.com/bazelbuild/bazel/issues/19807 - We define this flag to only use
      //  the first value and ignore any subsequent ones. Remove this check as part of cleanup.
      tasks.enqueue(
          new PlatformProducer(
              targetPlatforms.getFirst(),
              options.get(CoreOptions.class).getCommandLineFlagAliasesMap(),
              this,
              DONE));
      // Not the PlatformProducer's runAfter so that it also waits for the flag details lookup.
      return this::checkTargetPlatformFlags;
    } else {
      Verify.verify(targetPlatforms.isEmpty());
      return this::mergeFromPlatformMapping;
    }
  }

  /**
   * Determine whether to update the BuildOptions with platform-based flags via {@link
   * ParsedFlagsValue#mergeWith} or with platform mappings via {@link PlatformMappingValue#map}
   * based on the presence of {@link ParsedFlagsValue}.
   */
  private StateMachine checkTargetPlatformFlags(Tasks tasks) {
    if (targetPlatformValue == null) {
      return DONE; // Error.
    }
    this.platformResolvedOptions = withResolvedTargetPlatform(options);
    Optional<ParsedFlagsValue> parsedFlags = targetPlatformValue.parsedFlags();
    if (parsedFlags.isPresent()) {
      try {
        this.postPlatformProcessedOptions =
            parsedFlags.get().mergeWith(platformResolvedOptions).getOptions();
      } catch (OptionsParsingException e) {
        sink.acceptOptionsParsingError(e);
        return DONE;
      }
      return this::findFlagDetails;
    } else {
      return this::mergeFromPlatformMapping;
    }
  }

  /**
   * Sets {@link #flagDetails} to details covering {@code buildOptions}' Starlark flags, looking
   * them up in Skyframe if {@link #sourceFlagDetails} doesn't cover them.
   */
  private void requestFlagDetails(Tasks tasks, BuildOptions buildOptions) {
    if (forBaseline) {
      return;
    }
    ImmutableMap<Label, Object> starlarkOptions = buildOptions.getStarlarkOptions();
    if (starlarkOptions.isEmpty()) {
      return;
    }
    // Transitions rarely add Starlark flags, so this usually avoids a Skyframe lookup.
    if (sourceFlagDetails.covers(starlarkOptions)) {
      this.flagDetails = sourceFlagDetails;
      return;
    }
    // Same key as in BuildConfigurationFunction, so the node is shared.
    CoreOptions coreOptions = buildOptions.get(CoreOptions.class);
    tasks.lookUp(
        StarlarkBuildSettingsDetailsValue.keyForStarlarkOptions(
            starlarkOptions,
            coreOptions == null ? ImmutableSet.of() : coreOptions.getHostFlagAliases()),
        TransitionException.class,
        this::acceptFlagDetails);
  }

  private void acceptFlagDetails(@Nullable SkyValue value, @Nullable TransitionException e) {
    if (value != null) {
      this.flagDetails = (StarlarkBuildSettingsDetailsValue) value;
      return;
    }
    this.flagDetailsError = true;
    sink.acceptTransitionError(e);
  }

  /** Requests details for the Starlark flags added by platform processing, if any. */
  private StateMachine findFlagDetails(Tasks tasks) {
    Preconditions.checkNotNull(this.postPlatformProcessedOptions);
    if (flagDetailsError) {
      return DONE;
    }
    if (flagDetails == null
        || !flagDetails.covers(postPlatformProcessedOptions.getStarlarkOptions())) {
      requestFlagDetails(tasks, postPlatformProcessedOptions);
    }
    return this::possiblyApplyScopes;
  }

  /**
   * Performs a lookup for {@link PlatformMappingValue} via {@link PlatformMappingFunction} given
   * {@link options} and will transform the input {@link BuildOptions} with any matching platform
   * mappings.
   */
  private StateMachine mergeFromPlatformMapping(Tasks tasks) {
    tasks.lookUp(
        options.get(PlatformOptions.class).getPlatformMappingKey(),
        PlatformMappingException.class,
        this);
    return this::applyPlatformMapping;
  }

  private StateMachine applyPlatformMapping(Tasks tasks) {
    if (platformMappingValue == null) {
      return DONE; // Error.
    }
    BuildOptions mappingInput = platformResolvedOptions;
    // The options only differ if --platforms names an alias, see checkTargetPlatformFlags.
    if (platformResolvedOptions != options
        && !platformMappingValue.mapsPlatform(targetPlatformValue.platformInfo().label())) {
      // Apply the alias's own entry, if any, when the platform it names has none.
      mappingInput = options;
    }
    try {
      this.postPlatformProcessedOptions = platformMappingValue.map(mappingInput).getOptions();
    } catch (OptionsParsingException e) {
      sink.acceptOptionsParsingError(e);
      return runAfter;
    }
    List<Label> mappedPlatforms =
        postPlatformProcessedOptions.get(PlatformOptions.class).getPlatforms();
    if (mappedPlatforms.isEmpty()) {
      return this::findFlagDetails;
    }
    if (mappedPlatforms.equals(mappingInput.get(PlatformOptions.class).getPlatforms())) {
      this.postPlatformProcessedOptions = withResolvedTargetPlatform(postPlatformProcessedOptions);
      return this::findFlagDetails;
    }
    // The mapping chose another platform: usually --host_platform since --platforms was empty, or
    // the one that the entry of the given platform sets.
    this.targetPlatformValue = null;
    return new PlatformProducer(
        mappedPlatforms.getFirst(),
        postPlatformProcessedOptions.get(CoreOptions.class).getCommandLineFlagAliasesMap(),
        this,
        this::resolveMappedTargetPlatform);
  }

  private StateMachine resolveMappedTargetPlatform(Tasks tasks) {
    if (targetPlatformValue == null) {
      return DONE; // Error.
    }
    this.postPlatformProcessedOptions = withResolvedTargetPlatform(postPlatformProcessedOptions);
    return this::findFlagDetails;
  }

  /**
   * Returns {@code buildOptions} with its target platform replaced by the label of the platform
   * rule that {@link #targetPlatformValue} came from, which differs when the target platform is an
   * alias.
   */
  private BuildOptions withResolvedTargetPlatform(BuildOptions buildOptions) {
    Label resolved = targetPlatformValue.platformInfo().label();
    if (buildOptions.get(PlatformOptions.class).getPlatforms().getFirst().equals(resolved)) {
      return buildOptions;
    }
    BuildOptions result = buildOptions.clone();
    result.get(PlatformOptions.class).setPlatforms(ImmutableList.of(resolved));
    return result;
  }

  // Handles results from the PlatformMappingValueKey lookup.
  @Override
  public void acceptValueOrException(
      @Nullable SkyValue value, @Nullable PlatformMappingException exception) {
    if (value == null && exception == null) {
      throw new IllegalStateException("No value or exception was provided");
    }
    if (value != null && exception != null) {
      throw new IllegalStateException("Both value and exception were provided");
    }

    if (exception != null) {
      sink.acceptPlatformMappingError(exception);
    } else {
      this.platformMappingValue = (PlatformMappingValue) value;
    }
  }

  @Override
  public void acceptPlatformValue(PlatformValue value) {
    this.targetPlatformValue = value;
  }

  @Override
  public void acceptPlatformInfoError(InvalidPlatformException error) {
    sink.acceptPlatformFlagsError(error);
  }

  @Override
  public void acceptOptionsParsingError(OptionsParsingException error) {
    sink.acceptOptionsParsingError(error);
  }

  private StateMachine possiblyApplyScopes(Tasks tasks) {
    if (flagDetailsError) {
      return DONE;
    }
    // Null if these options set no scoped Starlark flags or are the baseline.
    if (flagDetails == null || !flagDetails.hasProjectScopedBuildSettings()) {
      return finishConfigurationKeyProcessing(postPlatformProcessedOptions);
    }

    boolean allFeatureFlagValuesArePresent =
        allFeatureFlagValuesArePresent(postPlatformProcessedOptions);
    // The details may cover more flags than these options set.
    boolean shouldApplyScopes =
        postPlatformProcessedOptions.getStarlarkOptions().entrySet().stream()
            .anyMatch(entry -> {
              Object flagValue = entry.getValue();
              if (flagValue == FeatureFlagValue.UnknownValue.INSTANCE
                  || (!allFeatureFlagValuesArePresent
                      && flagValue == FeatureFlagValue.DefaultValue.INSTANCE)) {
                return false;
              }
              return flagDetails.projectScopeOf(entry.getKey()) != null;
            });
    if (!shouldApplyScopes) {
      return finishConfigurationKeyProcessing(postPlatformProcessedOptions);
    }

    tasks.lookUp(
        BaselineOptionsValue.key(
            postPlatformProcessedOptions.get(CoreOptions.class).getIsExec(),
            !postPlatformProcessedOptions.contains(TestConfiguration.TestOptions.class),
            /* newPlatform= */ null),
        val -> this.baselineConfiguration = ((BaselineOptionsValue) val).toOptions());
    return this::applyScopes;
  }

  private StateMachine applyScopes(Tasks tasks) {
    BuildOptions finalBuildOptions =
        baselineConfiguration
                .getStarlarkOptions()
                .equals(postPlatformProcessedOptions.getStarlarkOptions())
            ? postPlatformProcessedOptions
            : resetFlags(flagDetails, postPlatformProcessedOptions, baselineConfiguration, label);
    return finishConfigurationKeyProcessing(finalBuildOptions);
  }

  private StateMachine finishConfigurationKeyProcessing(BuildOptions finalBuildOptions) {
    sink.acceptTransitionedConfiguration(context, BuildConfigurationKey.create(finalBuildOptions));
    return runAfter;
  }

  private static boolean allFeatureFlagValuesArePresent(BuildOptions options) {
    ConfigFeatureFlagOptions configFeatureFlagOptions = options.get(ConfigFeatureFlagOptions.class);
    return configFeatureFlagOptions == null
        || configFeatureFlagOptions.getAllFeatureFlagValuesArePresent();
  }

  /**
   * If a flag is considered to be out of scope, resetFlags does either of the following:
   *
   * <ul>
   *   <li>If the flag is not present in the baseline configuration, remove the flag from the {@link
   *       BuildOptions} (or reset a {@link FeatureFlagValue} to {@link
   *       FeatureFlagValue.DefaultValue#INSTANCE} when feature flags have been trimmed, where
   *       absence means trimmed rather than defaulted).
   *   <li>If the flag is present in the baseline configuration, set the flag to the baseline value.
   *       <p>This is to ensure that we do not trigger an additional ST-<hash>, which defeats the
   *       <p>purpose of scoping.
   * </ul>
   *
   * This method returns the final {@link BuildOptions} after scoping is applied.
   */
  private static BuildOptions resetFlags(
      StarlarkBuildSettingsDetailsValue flagDetails,
      BuildOptions transitionedOptions,
      BuildOptions baselineConfiguration,
      @Nullable Label label) {
    boolean flagsChanged = false;
    boolean allFeatureFlagValuesArePresent = allFeatureFlagValuesArePresent(transitionedOptions);
    BuildOptions.Builder optionsBuilder = transitionedOptions.toBuilder();
    for (Map.Entry<Label, Object> flagEntry : transitionedOptions.getStarlarkOptions().entrySet()) {
      Object flagValue = flagEntry.getValue();
      if (flagValue == FeatureFlagValue.UnknownValue.INSTANCE) {
        // Preserve UnknownValue sentinels so --enforce_transitive_configs_for_config_feature_flag
        // still reports missing transitive_configs if the flag is accessed.
        continue;
      }
      Label flagLabel = flagEntry.getKey();
      Scope scope = flagDetails.projectScopeOf(flagLabel);
      if (scope != null) {
        Object baselineValue = baselineConfiguration.getStarlarkOptions().get(flagLabel);
        if (baselineValue == null
            && !allFeatureFlagValuesArePresent
            && flagValue instanceof FeatureFlagValue) {
          // In trimmed configurations (allFeatureFlagValuesArePresent == false), removing a
          // feature flag makes it appear trimmed/unknown rather than defaulted; reset to
          // DefaultValue.INSTANCE instead so targets listing it in transitive_configs remain valid
          // and ConfigFeatureFlagTaggedTrimmingTransition stays idempotent.
          baselineValue = FeatureFlagValue.DefaultValue.INSTANCE;
        }
        if (!Objects.equals(flagValue, baselineValue)
            && !isInScope(label, scope.scopeDefinition())) {
          if (baselineValue == null) {
            optionsBuilder.removeStarlarkOption(flagLabel);
          } else {
            optionsBuilder.addStarlarkOption(flagLabel, baselineValue);
          }
          flagsChanged = true;
        }
      }
    }

    if (!flagsChanged) {
      return transitionedOptions;
    }

    BuildOptions scopedBuildOptions = optionsBuilder.build();
    if (scopedBuildOptions.equals(baselineConfiguration)) {
      return baselineConfiguration;
    }

    return scopedBuildOptions;
  }

  private static boolean isInScope(
      @Nullable Label label, @Nullable Scope.ScopeDefinition scopeDefinition) {
    // A null scopeDefinition means the flag's package has no PROJECT.scl file. Treat the target
    // as not in scope so the flag resets to its baseline value.
    // Also, if the label is null, we are evaluating a configuration without a target, so we also
    // treat it as out of scope.
    if (scopeDefinition == null || label == null) {
      return false;
    }
    for (String path : scopeDefinition.ownedCodePaths()) {
      if (label.getCanonicalForm().startsWith(path)) {
        return true;
      }
    }
    return false;
  }
}
