// Copyright 2019 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis.starlark;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.RequiredConfigFragmentsProvider;
import com.google.devtools.build.lib.analysis.config.BuildOptionDetails;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.analysis.config.StarlarkDefinedConfigTransition;
import com.google.devtools.build.lib.analysis.config.StarlarkDefinedConfigTransition.Settings;
import com.google.devtools.build.lib.analysis.config.transitions.ConfigurationTransition;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.packages.Type.ConversionException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.Set;
import net.starlark.java.eval.Starlark;

/** A marker class for configuration transitions that are defined in Starlark. */
public abstract class StarlarkTransition implements ConfigurationTransition {

  private static final Label STAMP_SETTING =
      Label.createUnvalidated(LabelConstants.COMMAND_LINE_OPTION_PACKAGE_IDENTIFIER, "stamp");

  private final StarlarkDefinedConfigTransition starlarkDefinedConfigTransition;

  protected StarlarkTransition(StarlarkDefinedConfigTransition starlarkDefinedConfigTransition) {
    this.starlarkDefinedConfigTransition = starlarkDefinedConfigTransition;
  }

  @Override
  public String getName() {
    return "Starlark transition:" + starlarkDefinedConfigTransition.getLocation();
  }

  /** Whether this transition has {@code //command_line_option:stamp} on its inputs. */
  public boolean readsStampSetting() {
    return getInputs().contains(STAMP_SETTING);
  }

  /** Whether this transition has {@code //command_line_option:stamp} on its outputs. */
  public boolean setsStampSetting() {
    return getOutputs().contains(STAMP_SETTING);
  }

  /** Returns true if the transition is an exec transition. */
  public abstract boolean isExecTransition();

  /**
   * Returns this transition with {@code scopeDetails} added to the details of the Starlark flags in
   * its input that it was created with. Only the exec transition reads them, see {@link
   * com.google.devtools.build.lib.analysis.config.StarlarkExecTransitionLoader}.
   */
  public StarlarkTransition withAdditionalScopeDetails(
      StarlarkBuildSettingsDetailsValue scopeDetails) {
    return this;
  }

  // Get the inputs of the starlark transition as a set of canonicalized Labels.
  private ImmutableSet<Label> getInputs() {
    return starlarkDefinedConfigTransition.getInputsCanonicalizedToGiven().keySet();
  }

  // Get the outputs of the starlark transition as a set of canonicalized Labels.
  private ImmutableSet<Label> getOutputs() {
    return starlarkDefinedConfigTransition.getOutputsCanonicalizedToGiven().keySet();
  }

  @Override
  public void addRequiredFragments(
      RequiredConfigFragmentsProvider.Builder requiredFragments, BuildOptionDetails optionDetails) {
    for (Label option : Iterables.concat(getInputs(), getOutputs())) {
      if (!option
          .getPackageIdentifier()
          .equals(LabelConstants.COMMAND_LINE_OPTION_PACKAGE_IDENTIFIER)) {
        requiredFragments.addStarlarkOption(option);
      } else if (!requiredFragments.isStarlarkOnly()) {
        String optionNativeName = option.getName();
        // A null optionsClass means the flag is invalid. Starlark transitions independently catch
        // and report that (search the code for "do not correspond to valid settings").
        Class<? extends FragmentOptions> optionsClass =
            optionDetails.getOptionClass(optionNativeName);
        if (optionsClass != null) {
          requiredFragments.addOptionsClass(optionsClass);
        }
      }
    }
  }

  /** Exception class for exceptions thrown during application of a starlark-defined transition */
  // TODO(blaze-configurability): add more information to this exception e.g. originating target of
  // transition.
  public static class TransitionException extends Exception {
    public TransitionException(String message) {
      super(message);
    }

    public TransitionException(Throwable cause) {
      super(cause);
    }

    public TransitionException(String message, Throwable cause) {
      super(message, cause);
    }
  }

  /**
   * Method to be called after Starlark-transitions are applied. Checks outputs.
   *
   * <p>We only do validation on Starlark-defined build settings. Native options (designated with
   * {@code COMMAND_LINE_OPTION_PREFIX}) already have their output values checked in {@link
   * FunctionTransitionUtil#applyTransition}.
   *
   * <p>Remove build settings in {@code toOptions} that have been set to their default value. This
   * is how we ensure that an unset build setting and a set-to-default build settings represent the
   * same configuration.
   *
   * @param root transition that was applied. All StarlarkTransitions it consists of are
   *     post-processed.
   * @param details a StarlarkBuildSettingsDetailsValue whose corresponding key was all the input
   *     and output settings of root. Use {@link getAllStarlarkBuildSettings}.
   * @param flagsAliases a list of starlark flag aliases defined via --flag_alias.
   * @param toOptions result of applying {@code root}
   * @return validated toOptions with default values filtered out
   * @throws TransitionException if an error occurred during Starlark transition application.
   */
  public static Map<String, BuildOptions> validate(
      ConfigurationTransition root,
      StarlarkBuildSettingsDetailsValue details,
      ImmutableMap<String, Label> flagsAliases,
      Map<String, BuildOptions> toOptions)
      throws TransitionException {
    // Collect settings that are inputs or outputs of the transition together with their types.
    // Output setting values will be validated and removed if set to their default.
    // Raw means these have not been unaliased.
    ImmutableSet.Builder<Label> rawInputAndOutputSettingsBuilder = ImmutableSet.builder();
    // Collect settings that were only used as inputs to the transition and thus possibly had their
    // default values added to the fromOptions. They will be removed if set to ther default, but
    // should not be validated.
    ImmutableSet.Builder<Label> inputOnlySettingsBuilder = ImmutableSet.builder();
    // Collect settings that are only outputs through a native flag alias. As for the native option,
    // setting them to None resets them to their default.
    ImmutableSet.Builder<Label> flagAliasOutputSettingsBuilder = ImmutableSet.builder();
    root.visit(
        (StarlarkTransitionVisitor)
            transition -> {
              ImmutableSet<Label> inputAndOutputSettings =
                  getRelevantStarlarkSettingsFromTransition(
                      transition, flagsAliases, Settings.INPUTS_AND_OUTPUTS);
              ImmutableSet<Label> outputSettings =
                  getRelevantStarlarkSettingsFromTransition(
                      transition, flagsAliases, Settings.OUTPUTS);
              ImmutableSet<Label> outputSettingsWithoutFlagAliases =
                  getRelevantStarlarkSettingsFromTransition(
                      transition, ImmutableMap.of(), Settings.OUTPUTS);
              for (Label setting : inputAndOutputSettings) {
                rawInputAndOutputSettingsBuilder.add(setting);
                if (!outputSettings.contains(setting)) {
                  inputOnlySettingsBuilder.add(setting);
                } else if (!outputSettingsWithoutFlagAliases.contains(setting)) {
                  flagAliasOutputSettingsBuilder.add(setting);
                }
              }
            });

    ImmutableSet<Label> rawInputAndOutputSettings = rawInputAndOutputSettingsBuilder.build();
    ImmutableSet<Label> inputOnlySettings = inputOnlySettingsBuilder.build();
    ImmutableSet<Label> flagAliasOutputSettings = flagAliasOutputSettingsBuilder.build();

    // Return early if the transition has neither inputs nor outputs (rare).
    if (rawInputAndOutputSettings.isEmpty()) {
      return toOptions;
    }

    // Verify changed settings were changed to something reasonable for their type and filter out
    // default values.
    ImmutableMap.Builder<String, BuildOptions> cleanedOptionMap = ImmutableMap.builder();
    for (Entry<String, BuildOptions> entry : toOptions.entrySet()) {
      // Lazily initialized to optimize for the common case where we don't modify anything.
      BuildOptions.Builder cleanedOptions = null;
      // Clean up aliased values.
      // TODO(blaze-configurability-team): This is actually a quagmire of undefined behavior
      //   if a user asks for both an alias and the unaliased build setting.
      BuildOptions options = unalias(entry.getValue(), details.aliasToActual());
      for (Label maybeAliasSetting : rawInputAndOutputSettings) {
        // Note that if the build setting may be referenced in the transition via an alias
        Label setting = details.aliasToActual().getOrDefault(maybeAliasSetting, maybeAliasSetting);
        // Input-only settings may have had their literal default value added to the BuildOptions
        // so that the transition can read them. We have to remove these explicitly set value here
        // to preserve the invariant that Starlark settings at default values are not explicitly set
        // in the BuildOptions.
        final boolean isInputOnlySettingAtDefault =
            inputOnlySettings.contains(maybeAliasSetting)
                && details
                    .buildSettingToDefault()
                    .get(setting)
                    .equals(options.getStarlarkOptions().get(setting));
        final boolean isResetThroughFlagAlias =
            flagAliasOutputSettings.contains(maybeAliasSetting)
                && options.getStarlarkOptions().get(setting) == Starlark.NONE;
        // For output settings, the raw value returned by the transition first has to be validated
        // and converted to the proper type before it can be compared to the default value.
        if (isInputOnlySettingAtDefault
            || isResetThroughFlagAlias
            || validateAndCheckIfAtDefault(
                details, options, maybeAliasSetting, setting, rawInputAndOutputSettings)) {
          if (cleanedOptions == null) {
            cleanedOptions = options.toBuilder();
          }
          cleanedOptions.removeStarlarkOption(setting);
        }
      }
      // Keep the same instance if we didn't do anything to maintain reference equality later on.
      options = cleanedOptions != null ? cleanedOptions.build() : options;
      cleanedOptionMap.put(entry.getKey(), options);
    }
    return cleanedOptionMap.buildOrThrow();
  }

  /**
   * Resets build settings with {@code scope = "platform"} to their default values when a transition
   * changes {@code --platforms}.
   *
   * <p>A build setting is reset in an entry of {@code toOptions} if that entry's {@code
   * --platforms} differs from {@code fromOptions}' and no Starlark transition in {@code root} has
   * the build setting as an output. The new platform's flags are applied afterwards when the
   * configuration key is created, so a value set by the new platform still wins.
   *
   * <p>Platforms are compared by label, so changing to an alias of the current platform also resets
   * these build settings.
   *
   * @param root transition that was applied
   * @param details a StarlarkBuildSettingsDetailsValue whose corresponding key was all the input
   *     and output settings of root or the composition it is part of. Used to unalias the outputs
   *     of {@code root} and to find the scopes of the build settings set by earlier transitions in
   *     the composition.
   * @param sourceFlagDetails the details of the Starlark flags of the configuration that {@code
   *     root} or the composition it is part of was applied to. Used to find the scopes of these
   *     flags.
   * @param flagsAliases a list of starlark flag aliases defined via --flag_alias.
   * @param fromOptions the options {@code root} was applied to
   * @param toOptions result of applying {@code root}, as returned by {@link #validate}
   * @return {@code toOptions} with platform-scoped build settings reset where needed
   * @throws TransitionException if an error occurred while visiting {@code root}.
   */
  public static Map<String, BuildOptions> resetPlatformScopedSettings(
      ConfigurationTransition root,
      StarlarkBuildSettingsDetailsValue details,
      StarlarkBuildSettingsDetailsValue sourceFlagDetails,
      ImmutableMap<String, Label> flagsAliases,
      BuildOptions fromOptions,
      Map<String, BuildOptions> toOptions)
      throws TransitionException {
    PlatformOptions fromPlatformOptions = fromOptions.get(PlatformOptions.class);
    if (fromPlatformOptions == null) {
      return toOptions;
    }
    List<Label> fromPlatforms = fromPlatformOptions.getPlatforms();
    // Most transitions don't change the platform.
    if (toOptions.values().stream()
        .noneMatch(options -> changesPlatforms(options, fromPlatforms))) {
      return toOptions;
    }

    ImmutableSet<Label> outputSettings = getUnaliasedOutputSettings(root, details, flagsAliases);
    boolean changed = false;
    ImmutableMap.Builder<String, BuildOptions> resetOptionsMap =
        ImmutableMap.builderWithExpectedSize(toOptions.size());
    for (Entry<String, BuildOptions> entry : toOptions.entrySet()) {
      BuildOptions options = entry.getValue();
      BuildOptions resetOptions =
          resetPlatformScopedSettingsIfPlatformsChanged(
              options, fromPlatforms, outputSettings, details, sourceFlagDetails);
      changed |= !resetOptions.equals(options);
      resetOptionsMap.put(entry.getKey(), resetOptions);
    }
    return changed ? resetOptionsMap.buildOrThrow() : toOptions;
  }

  /**
   * Returns {@code options} with all build settings with {@code scope = "platform"} that aren't in
   * {@code outputSettings} reset to their default values if its {@code --platforms} differ from
   * {@code fromPlatforms}.
   *
   * <p>Returns the same instance if no build setting has to be reset.
   */
  private static BuildOptions resetPlatformScopedSettingsIfPlatformsChanged(
      BuildOptions options,
      List<Label> fromPlatforms,
      Set<Label> outputSettings,
      StarlarkBuildSettingsDetailsValue details,
      StarlarkBuildSettingsDetailsValue sourceFlagDetails) {
    if (!changesPlatforms(options, fromPlatforms)) {
      return options;
    }
    BuildOptions.Builder resetOptions = null;
    for (Label setting : options.getStarlarkOptions().keySet()) {
      Label actual = sourceFlagDetails.aliasToActual().getOrDefault(setting, setting);
      // Build settings set by an earlier transition in a composition are only covered by details.
      boolean platformScoped =
          sourceFlagDetails.scopeTypeOf(actual).equals(Scope.ScopeType.PLATFORM)
              || details.scopeTypeOf(actual).equals(Scope.ScopeType.PLATFORM);
      if (!platformScoped || outputSettings.contains(actual)) {
        continue;
      }
      if (resetOptions == null) {
        resetOptions = options.toBuilder();
      }
      resetOptions.removeStarlarkOption(setting);
    }
    return resetOptions != null ? resetOptions.build() : options;
  }

  private static boolean changesPlatforms(BuildOptions options, List<Label> fromPlatforms) {
    PlatformOptions platformOptions = options.get(PlatformOptions.class);
    return platformOptions != null && !platformOptions.getPlatforms().equals(fromPlatforms);
  }

  /** Returns the Starlark build settings output by any Starlark transition in {@code root}. */
  private static ImmutableSet<Label> getUnaliasedOutputSettings(
      ConfigurationTransition root,
      StarlarkBuildSettingsDetailsValue details,
      ImmutableMap<String, Label> flagsAliases)
      throws TransitionException {
    ImmutableSet.Builder<Label> outputSettings = ImmutableSet.builder();
    root.visit(
        (StarlarkTransitionVisitor)
            transition -> {
              for (Label maybeAliasSetting :
                  getRelevantStarlarkSettingsFromTransition(
                      transition, flagsAliases, Settings.OUTPUTS)) {
                outputSettings.add(
                    details.aliasToActual().getOrDefault(maybeAliasSetting, maybeAliasSetting));
              }
            });
    return outputSettings.build();
  }

  /**
   * Validate the value of a particular build setting after a transition has been applied.
   *
   * @param buildSettingRule the build setting to validate.
   * @param options the {@link BuildOptions} reflecting the post-transition configuration.
   * @param maybeAliasSetting the label used to refer to the build setting in the transition,
   *     possibly an alias. This is only used for error messages.
   * @param inputAndOutputSettings the transition input and output settings. This is only used for
   *     error messages.
   * @return {@code true} if and only if the setting is set to its default value after the
   *     transition.
   * @throws TransitionException if the value returned by the transition for this setting has an
   *     invalid type.
   */
  private static boolean validateAndCheckIfAtDefault(
      StarlarkBuildSettingsDetailsValue details,
      BuildOptions options,
      Label maybeAliasSetting,
      Label setting,
      Set<Label> inputAndOutputSettings)
      throws TransitionException {
    Object newValue = options.getStarlarkOptions().get(setting);
    // TODO(b/154132845): fix NPE occasionally observed here.
    Preconditions.checkState(
        newValue != null,
        "Error while attempting to validate new values from starlark"
            + " transition(s) with the inputs and outputs %s. Post-transition configuration should"
            + " include '%s' but only includes starlark options: %s. If you run into this error"
            + " please ping b/154132845 or email blaze-configurability@google.com.",
        inputAndOutputSettings,
        setting,
        options.getStarlarkOptions().keySet());
    boolean allowsMultiple = details.buildSettingIsAllowsMultiple().contains(setting);
    if (allowsMultiple) {
      // if this setting allows multiple settings
      if (!(newValue instanceof List<?> rawNewValueAsList)) {
        throw new TransitionException(
            String.format(
                "'%s' allows multiple values and must be set"
                    + " in transition using a starlark list instead of single value '%s'",
                setting, newValue));
      }
      List<Object> convertedValue = new ArrayList<>();
      Type<?> type = details.buildSettingToType().get(setting);
      for (Object value : rawNewValueAsList) {
        try {
          convertedValue.add(type.convert(value, maybeAliasSetting));
        } catch (ConversionException e) {
          throw new TransitionException(e);
        }
      }
      return convertedValue.equals(ImmutableList.of(details.buildSettingToDefault().get(setting)));
    } else {
      // if this setting does not allow multiple settings
      Object convertedValue;
      try {
        convertedValue =
            details.buildSettingToType().get(setting).convert(newValue, maybeAliasSetting);
      } catch (ConversionException e) {
        throw new TransitionException(e);
      }
      return convertedValue.equals(details.buildSettingToDefault().get(setting));
    }
  }

  /**
   * Resolve aliased build setting issues
   *
   * <p>If a build setting is transitioned upon via an alias, the resulting {@link
   * BuildOptions#getStarlarkOptions()} map will look like this:
   *
   * <p><entry1>alias-label -> new-value <entry2>actual-label -> old-value
   *
   * <p>we need to collapse this to the correct single entry: actual-label -> new-value. By the end
   * of this method, the starlark options map in the returned {@link BuildOptions} contains only
   * keys that are actual build settings, no aliases.
   */
  private static BuildOptions unalias(
      BuildOptions options, ImmutableMap<Label, Label> aliasToActual) {
    if (aliasToActual.isEmpty()) {
      return options;
    }
    Collection<Label> aliases = aliasToActual.keySet();
    Collection<Label> actuals = aliasToActual.values();
    BuildOptions.Builder toReturn = options.toBuilder();
    for (Entry<Label, Object> entry : options.getStarlarkOptions().entrySet()) {
      Label setting = entry.getKey();
      if (actuals.contains(setting)) {
        // if entry is keyed by an actual (e.g. <entry2> in javadoc), don't care about its value
        // it's stale
        continue;
      }
      if (aliases.contains(setting)) {
        // if an entry is keyed by an alias (e.g. <entry1> in javadoc), newly key (overwrite) its
        // actual to its alias' value and remove the alias-keyed entry
        toReturn.addStarlarkOption(
            aliasToActual.get(setting), options.getStarlarkOptions().get(setting));
        toReturn.removeStarlarkOption(setting);
      } else {
        // else - just copy over
        toReturn.addStarlarkOption(entry.getKey(), entry.getValue());
      }
    }
    return toReturn.build();
  }

  public static ImmutableSet<Label> getRelevantStarlarkSettingsFromTransition(
      StarlarkTransition transition, ImmutableMap<String, Label> flagsAliases, Settings settings) {
    if (transition.isExecTransition()) {
      // Ignore flag aliases for exec transitions. Starlark flags will provide their exec
      // transition semantics in the flag definition.
      flagsAliases = ImmutableMap.of();
    }
    ImmutableSet.Builder<Label> result = ImmutableSet.builder();
    switch (settings) {
      case INPUTS -> addLabelIfRelevant(result, flagsAliases, transition.getInputs());
      case OUTPUTS -> addLabelIfRelevant(result, flagsAliases, transition.getOutputs());
      case INPUTS_AND_OUTPUTS -> {
        addLabelIfRelevant(result, flagsAliases, transition.getInputs());
        addLabelIfRelevant(result, flagsAliases, transition.getOutputs());
      }
    }
    return result.build();
  }

  private static void addLabelIfRelevant(
      ImmutableSet.Builder<Label> builder,
      ImmutableMap<String, Label> flagsAliases,
      Iterable<Label> entries) {
    for (Label entry : entries) {
      if (!entry
          .getPackageIdentifier()
          .equals(LabelConstants.COMMAND_LINE_OPTION_PACKAGE_IDENTIFIER)) {
        builder.add(entry);
      } else {
        String flagName = entry.getName();
        Label aliasTarget = flagsAliases.get(flagName);
        if (aliasTarget != null) {
          builder.add(aliasTarget);
        }
      }
    }
  }

  @Override
  public boolean equals(Object object) {
    if (object == this) {
      return true;
    }
    if (object instanceof StarlarkTransition) {
      StarlarkDefinedConfigTransition starlarkDefinedConfigTransition =
          ((StarlarkTransition) object).starlarkDefinedConfigTransition;
      return Objects.equals(starlarkDefinedConfigTransition, this.starlarkDefinedConfigTransition);
    }
    return false;
  }

  @Override
  public int hashCode() {
    return Objects.hashCode(starlarkDefinedConfigTransition);
  }

  @FunctionalInterface
  // This is only used to handle the cast and the exception
  @SuppressWarnings("FunctionalInterfaceMethodChanged")
  public interface StarlarkTransitionVisitor
      extends ConfigurationTransition.Visitor<TransitionException> {
    @Override
    default void accept(ConfigurationTransition transition) throws TransitionException {
      if (transition instanceof StarlarkTransition starlarkTransition) {
        this.accept(starlarkTransition);
      }
    }

    void accept(StarlarkTransition transition) throws TransitionException;
  }
}
