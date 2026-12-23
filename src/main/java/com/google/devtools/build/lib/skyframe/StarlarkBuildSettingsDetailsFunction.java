// Copyright 2022 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.devtools.build.lib.packages.RuleClass.Builder.STARLARK_BUILD_SETTING_DEFAULT_ATTR_NAME;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.ProjectResolutionException;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue.CustomExecScopeValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.TransitionException;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.packages.BuildSetting;
import com.google.devtools.build.lib.packages.BuildType.SelectorList;
import com.google.devtools.build.lib.packages.NoSuchPackageException;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.util.DetailedExitCode.DetailedExitCodeComparator;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/** A builder for {@link StarlarkBuildSettingsDetailsValue} instances. */
final class StarlarkBuildSettingsDetailsFunction implements SkyFunction {

  // Use the plain strings rather than reaching into the Alias / ConfigRuleClasses classes and
  // adding dependency edges.
  private static final String ALIAS_RULE_NAME = "alias";
  private static final String ALIAS_ACTUAL_ATTRIBUTE_NAME = "actual";
  private static final String CONFIG_FEATURE_FLAG_RULE_NAME = "config_feature_flag";

  StarlarkBuildSettingsDetailsFunction() {}

  @Override
  @Nullable
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws InterruptedException, StarlarkBuildSettingsDetailsException {
    StarlarkBuildSettingsDetailsValue.Key key = (StarlarkBuildSettingsDetailsValue.Key) skyKey;

    // Ideally, callers would bypass StarlarkBuildSettingsDetailsFunction entirely when the
    // key is empty but provide a fast escape here just in case.
    if (key.buildSettings().isEmpty()
        && key.featureFlags().isEmpty()
        && key.hostFlags().isEmpty()) {
      return StarlarkBuildSettingsDetailsValue.EMPTY;
    }

    // for each --flag_alias to --host_{flag} alias, we load the starlarkified host flag and get its
    // default value. This information is only needed for flags that declare a scope of
    // exec:--{some_other_flag}. This is necessary because Bazel doesn't know how to find Starlark
    // host flags if they're not set at the command line, and we need to ensure the exec transition
    // correctly sets --foo=--host_foo even for builds that don't reference either flag
    ImmutableMap.Builder<Label, CustomExecScopeValue> customExecScopeValuesBuilder =
        ImmutableMap.builder();
    for (Label hostFlag : key.hostFlags()) {
      Label flag =
          Label.createUnvalidated(
              hostFlag.getPackageIdentifier(), hostFlag.getName().replaceFirst("host_", ""));

      try {
        ImmutableMap<PackageIdentifier, PackageValue> buildSettingPackage =
            getBuildSettingPackages(env, ImmutableSet.of(flag));
        if (buildSettingPackage == null) {
          return null;
        }

        // if --host_foo exists, then look up for --foo.
        Target flagTarget;
        try {
          flagTarget = getTarget(buildSettingPackage, flag);
        } catch (NoSuchTargetException e) {
          // while we might not expect --host_foo to exist when --foo doesn't exist,
          // if that happens the outcome is there's no scoped flag we have to account for.
          // In that case rather than error, we simply break out of this logic since --host_foo
          // doesn't matter here now.
          continue;
        }

        if (flagTarget == null) {
          return null;
        }
        String scopeType = getScopeAttribute(flagTarget.getAssociatedRule());
        if (scopeType.startsWith(Scope.CUSTOM_EXEC_SCOPE_PREFIX)) {
          // load the starlarkified host flag
          Target starlarkifiedHostFlag;
          try {
            starlarkifiedHostFlag = getTarget(buildSettingPackage, hostFlag);
          } catch (NoSuchTargetException e) {
            throw new StarlarkBuildSettingsDetailsException(e);
          }
          customExecScopeValuesBuilder.put(
              flagTarget.getLabel(),
              new CustomExecScopeValue(
                  flagTarget.getLabel(),
                  getDefault(flagTarget.getAssociatedRule()),
                  hostFlag,
                  getDefault(starlarkifiedHostFlag.getAssociatedRule())));
        }
      } catch (TransitionException e) {
        throw new StarlarkBuildSettingsDetailsException(e);
      }
    }

    ImmutableMap<Label, CustomExecScopeValue> implicitCustomExecScopes =
        customExecScopeValuesBuilder.buildOrThrow();
    ImmutableSet<Label> effectiveBuildSettings =
        implicitCustomExecScopes.isEmpty()
            ? key.buildSettings()
            : ImmutableSet.<Label>builder()
                .addAll(key.buildSettings())
                .addAll(implicitCustomExecScopes.keySet())
                .build();

    try {
      ImmutableMap<PackageIdentifier, PackageValue> buildSettingPackages =
          getBuildSettingAndFeatureFlagPackages(env, effectiveBuildSettings, key.featureFlags());
      if (buildSettingPackages == null) {
        return null;
      }

      // Each setting is unique so don't need a merge function.
      ImmutableMap<Label, Rule> rawSettingToActualRule =
          effectiveBuildSettings.stream()
              .collect(
                  toImmutableMap(
                      setting -> setting,
                      setting -> getActual(buildSettingPackages, setting).getAssociatedRule()));
      ImmutableSet<Rule> actualRules = ImmutableSet.copyOf(rawSettingToActualRule.values());
      for (Rule rule : actualRules) {
        if (RawAttributeMapper.of(rule).isAttributeValueExplicitlySpecified("on_leave_scope")
            && getScopeAttribute(rule).equals(Scope.ScopeType.PLATFORM)) {
          throw new TransitionException(
              String.format(
                  "Can't load flag --%s: \"on_leave_scope\" can't be set on a flag with scope"
                      + " \"platform\".",
                  rule.getLabel().getCanonicalForm()));
        }
      }

      Map<Label, Rule> featureFlagToActualRule = new HashMap<>();
      for (Label featureFlag : key.featureFlags()) {
        Rule actualFeatureFlag = getActualFeatureFlag(buildSettingPackages, featureFlag);
        if (actualFeatureFlag != null) {
          featureFlagToActualRule.put(featureFlag, actualFeatureFlag);
        }
      }
      ImmutableSet<Rule> actualFeatureFlagRules =
          ImmutableSet.copyOf(featureFlagToActualRule.values());

      // Calculate info based on the actual rules
      // Different rules have different labels so don't need a merge function
      ImmutableMap<Label, Object> buildSettingToDefault =
          actualRules.stream()
              .collect(
                  toImmutableMap(Rule::getLabel, StarlarkBuildSettingsDetailsFunction::getDefault));
      ImmutableMap<Label, Type<?>> buildSettingToType =
          actualRules.stream()
              .collect(
                  toImmutableMap(
                      Rule::getLabel,
                      rule -> rule.getRuleClassObject().getBuildSetting().getType()));
      ImmutableSet<Label> buildSettingIsAllowsMultiple =
          actualRules.stream()
              .filter(rule -> rule.getRuleClassObject().getBuildSetting().allowsMultiple())
              .map(Rule::getLabel)
              .collect(toImmutableSet());

      // Calculate the alias table (filtering out non-aliases!)
      ImmutableMap.Builder<Label, Label> aliasToActualBuilder = ImmutableMap.builder();
      for (Map.Entry<Label, Rule> entry : rawSettingToActualRule.entrySet()) {
        if (!entry.getKey().equals(entry.getValue().getLabel())) {
          aliasToActualBuilder.put(entry.getKey(), entry.getValue().getLabel());
        }
      }
      for (Map.Entry<Label, Rule> entry : featureFlagToActualRule.entrySet()) {
        if (!entry.getKey().equals(entry.getValue().getLabel())
            && !rawSettingToActualRule.containsKey(entry.getKey())) {
          aliasToActualBuilder.put(entry.getKey(), entry.getValue().getLabel());
        }
      }
      ImmutableMap<Label, Label> aliasToActual = aliasToActualBuilder.buildOrThrow();

      // Calculate scope info based on the actual rules
      ImmutableMap.Builder<Label, Scope.ScopeType> buildSettingToScopeType = ImmutableMap.builder();
      ImmutableMap.Builder<Label, Object> buildSettingToOnLeaveScopeValue = ImmutableMap.builder();
      ImmutableSet.Builder<Label> projectScopedBuildSettings = ImmutableSet.builder();
      Map<Rule, Label> customExecReferences = new HashMap<>();
      for (Rule rule : actualRules) {
        Scope.ScopeType scopeType = getScopeType(rule);
        buildSettingToScopeType.put(rule.getLabel(), scopeType);
        if (scopeType.scopeType().equals(Scope.ScopeType.PROJECT)) {
          projectScopedBuildSettings.add(rule.getLabel());
        } else if (scopeType.scopeType().startsWith(Scope.CUSTOM_EXEC_SCOPE_PREFIX)
            && !implicitCustomExecScopes.containsKey(rule.getLabel())) {
          customExecReferences.put(
              rule,
              Label.parseCanonicalUnchecked(
                  scopeType.scopeType().substring(Scope.CUSTOM_EXEC_SCOPE_PREFIX.length())));
        }
        Object onLeaveScopeValue = getOnLeaveScopeValue(rule);
        if (onLeaveScopeValue != null) {
          buildSettingToOnLeaveScopeValue.put(rule.getLabel(), onLeaveScopeValue);
        }
      }
      for (Rule rule : actualFeatureFlagRules) {
        Scope.ScopeType scopeType = getScopeType(rule);
        if (scopeType.scopeType().startsWith("exec:")) {
          throw new TransitionException(
              String.format(
                  "Invalid \"scope\" attribute value \"%s\" on config_feature_flag %s: custom"
                      + " exec scopes are not supported on config_feature_flag",
                  scopeType.scopeType(), rule.getLabel()));
        }
        // Feature flags are unconditionally stripped in exec transitions, so only project scopes
        // are needed here (omitting buildSettingToScopeType avoids copying them into exec options
        // only to strip them again).
        if (scopeType.scopeType().equals(Scope.ScopeType.PROJECT)) {
          projectScopedBuildSettings.add(rule.getLabel());
        }
      }

      // A flag introduced by a transition may refer to an unset flag with no host_ alias. Resolve
      // those references in a batch.
      if (!customExecReferences.isEmpty()) {
        ImmutableMap<PackageIdentifier, PackageValue> referencedPackages =
            getBuildSettingPackages(env, ImmutableSet.copyOf(customExecReferences.values()));
        if (referencedPackages == null) {
          return null;
        }
        for (Map.Entry<Rule, Label> entry : customExecReferences.entrySet()) {
          Rule flag = entry.getKey();
          Rule referencedFlag = getActual(referencedPackages, entry.getValue()).getAssociatedRule();
          customExecScopeValuesBuilder.put(
              flag.getLabel(),
              new CustomExecScopeValue(
                  flag.getLabel(),
                  buildSettingToDefault.get(flag.getLabel()),
                  referencedFlag.getLabel(),
                  getDefault(referencedFlag)));
        }
      }

      ImmutableMap<Label, Scope> projectScopes =
          resolveProjectScopes(env, projectScopedBuildSettings.build());
      if (projectScopes == null) {
        return null;
      }

      return StarlarkBuildSettingsDetailsValue.create(
          effectiveBuildSettings,
          key.featureFlags(),
          key.hostFlags(),
          buildSettingToDefault,
          buildSettingToType,
          buildSettingIsAllowsMultiple,
          aliasToActual,
          customExecScopeValuesBuilder.buildOrThrow(),
          buildSettingToScopeType.buildOrThrow(),
          buildSettingToOnLeaveScopeValue.buildOrThrow(),
          projectScopes);

    } catch (TransitionException e) {
      throw new StarlarkBuildSettingsDetailsException(e);
    }
  }

  /**
   * Given a {@link ConfigurationTransition} find all build settings read or set by the transition
   * and load their packages.
   *
   * <p>In the case that build settings are referred to by aliases, we do a couple loops of package
   * loading. We generally don't expect build settings to be aliased multiple times so we don't
   * expect this while loop (and relevant null return) to happen more than two or three times (and
   * usually only once).
   *
   * @return the package keys and values of build settings or null if not all packages are
   *     available. if not null, and some build settings are referenced by alias, the returned map
   *     will include both alias and actual packages to allow for alias chain following at a later
   *     state.
   */
  @Nullable
  private static ImmutableMap<PackageIdentifier, PackageValue> getBuildSettingPackages(
      SkyFunction.Environment env, ImmutableSet<Label> buildSettings)
      throws InterruptedException, TransitionException {
    return getBuildSettingAndFeatureFlagPackages(env, buildSettings, ImmutableSet.of());
  }

  @Nullable
  private static ImmutableMap<PackageIdentifier, PackageValue>
      getBuildSettingAndFeatureFlagPackages(
          SkyFunction.Environment env,
          ImmutableSet<Label> buildSettings,
          ImmutableSet<Label> featureFlags)
          throws InterruptedException, TransitionException {
    HashMap<PackageIdentifier, PackageValue> buildSettingPackages = new HashMap<>();
    // This happens before cycle detection so keep track of all seen build settings to ensure
    // we don't get stuck in endless loops (e.g. //alias1->//alias2 && //alias2->alias1)
    Set<Label> allSeenBuildSettings = new HashSet<>();
    Set<Label> allSeenFeatureFlags = new HashSet<>();
    ImmutableSet<Label> unverifiedBuildSettings = buildSettings;
    ImmutableSet<Label> unverifiedFeatureFlags = featureFlags;
    while (!unverifiedBuildSettings.isEmpty() || !unverifiedFeatureFlags.isEmpty()) {
      for (Label buildSetting : unverifiedBuildSettings) {
        if (!allSeenBuildSettings.add(buildSetting)) {
          throw new TransitionException(
              String.format(
                  "Dependency cycle involving '%s' detected in aliased build settings",
                  buildSetting));
        }
      }
      ImmutableSet.Builder<Label> remainingFeatureFlags = ImmutableSet.builder();
      for (Label featureFlag : unverifiedFeatureFlags) {
        if (allSeenFeatureFlags.add(featureFlag)) {
          remainingFeatureFlags.add(featureFlag);
        }
      }
      unverifiedFeatureFlags = remainingFeatureFlags.build();
      if (unverifiedBuildSettings.isEmpty() && unverifiedFeatureFlags.isEmpty()) {
        break;
      }

      ImmutableSet<PackageIdentifier> buildSettingPackageKeys =
          getPackageKeysFromLabels(unverifiedBuildSettings);
      ImmutableSet<PackageIdentifier> featureFlagPackageKeys =
          getPackageKeysFromLabels(unverifiedFeatureFlags);

      // Feature flag labels may originate from non-existent packages in transitive_configs. Check
      // PackageLookupValue first so missing packages don't trigger NoSuchPackageException (which
      // would fail --nokeep_going builds) when requesting PackageValue.
      ImmutableSet<PackageIdentifier> existingFeatureFlagPackageKeys;
      if (featureFlagPackageKeys.isEmpty()) {
        existingFeatureFlagPackageKeys = ImmutableSet.of();
      } else {
        ImmutableMap.Builder<PackageIdentifier, PackageLookupValue.Key> lookupKeysBuilder =
            ImmutableMap.builder();
        for (PackageIdentifier packageKey : featureFlagPackageKeys) {
          if (!buildSettingPackages.containsKey(packageKey)
              && !buildSettingPackageKeys.contains(packageKey)) {
            lookupKeysBuilder.put(packageKey, PackageLookupValue.key(packageKey));
          }
        }
        ImmutableMap<PackageIdentifier, PackageLookupValue.Key> lookupKeys =
            lookupKeysBuilder.buildOrThrow();
        if (lookupKeys.isEmpty()) {
          existingFeatureFlagPackageKeys = ImmutableSet.of();
        } else {
          SkyframeLookupResult lookupResult = env.getValuesAndExceptions(lookupKeys.values());
          if (env.valuesMissing()) {
            return null;
          }
          ImmutableSet.Builder<PackageIdentifier> existingBuilder = ImmutableSet.builder();
          for (Map.Entry<PackageIdentifier, PackageLookupValue.Key> entry : lookupKeys.entrySet()) {
            PackageLookupValue lookupValue =
                (PackageLookupValue) lookupResult.get(entry.getValue());
            if (lookupValue == null) {
              return null;
            }
            if (lookupValue.packageExists()) {
              existingBuilder.add(entry.getKey());
            }
          }
          existingFeatureFlagPackageKeys = existingBuilder.build();
        }
      }

      ImmutableSet<PackageIdentifier> packageKeys =
          existingFeatureFlagPackageKeys.isEmpty()
              ? buildSettingPackageKeys
              : buildSettingPackageKeys.isEmpty()
                  ? existingFeatureFlagPackageKeys
                  : ImmutableSet.<PackageIdentifier>builder()
                      .addAll(buildSettingPackageKeys)
                      .addAll(existingFeatureFlagPackageKeys)
                      .build();
      if (!packageKeys.isEmpty()) {
        SkyframeLookupResult newlyLoaded = env.getValuesAndExceptions(packageKeys);
        if (env.valuesMissing()) {
          return null;
        }
        NoSuchPackageException packageError = null;
        boolean hasMissing = false;
        for (PackageIdentifier packageKey : buildSettingPackageKeys) {
          try {
            SkyValue skyValue = newlyLoaded.getOrThrow(packageKey, NoSuchPackageException.class);
            if (skyValue == null) {
              hasMissing = true;
              continue;
            }
            buildSettingPackages.put(packageKey, (PackageValue) skyValue);
          } catch (NoSuchPackageException e) {
            if (packageError == null
                || DetailedExitCodeComparator.INSTANCE.compare(
                        e.getDetailedExitCode(), packageError.getDetailedExitCode())
                    > 0) {
              packageError = e;
            }
          }
        }
        if (packageError != null) {
          throw new TransitionException(packageError);
        }
        if (hasMissing) {
          return null;
        }
        for (PackageIdentifier packageKey : existingFeatureFlagPackageKeys) {
          try {
            SkyValue skyValue = newlyLoaded.getOrThrow(packageKey, NoSuchPackageException.class);
            if (skyValue == null) {
              return null;
            }
            buildSettingPackages.put(packageKey, (PackageValue) skyValue);
          } catch (NoSuchPackageException e) {
            // In --keep_going mode, treat packages that failed to load as having default scope.
          }
        }
      }
      unverifiedBuildSettings =
          verifyBuildSettingsAndGetAliases(buildSettingPackages, unverifiedBuildSettings);
      unverifiedFeatureFlags = getFeatureFlagAliases(buildSettingPackages, unverifiedFeatureFlags);
    }
    return ImmutableMap.copyOf(buildSettingPackages);
  }

  /** Given a set of labels, return a set of their package {@link PackageIdentifier} keys. */
  private static ImmutableSet<PackageIdentifier> getPackageKeysFromLabels(
      Set<Label> buildSettings) {
    ImmutableSet.Builder<PackageIdentifier> keyBuilder = new ImmutableSet.Builder<>();
    for (Label setting : buildSettings) {
      keyBuilder.add(setting.getPackageIdentifier());
    }
    return keyBuilder.build();
  }

  /**
   * Given a preliminary set of alleged build setting labels and relevant packages, verify that the
   * given {@link Label}s actually correspond to build setting targets.
   *
   * <p>This method is meant to be run in a loop to handle aliased build settings. It also
   * explicitly bans configured 'actual' values for aliased build settings. Since build settings are
   * used to define configuration, there should be better ways to accomplish disparate
   * configurations than configured aliases. Also from a technical standpoint, it's unclear what
   * configuration is correct to use to resolve configured attributes.
   *
   * @param buildSettingPackages packages that include {@code buildSettingsToVerify}'s packages
   * @param buildSettingsToVerify alleged build setting labels
   * @return a set of "actual" labels of any build settings that are referenced by aliases (note -
   *     if the "actual" value of aliasA is aliasB, this method returns aliasB AKA we only follow
   *     one link in the alias chain per call of this method)
   */
  private static ImmutableSet<Label> verifyBuildSettingsAndGetAliases(
      Map<PackageIdentifier, PackageValue> buildSettingPackages, Set<Label> buildSettingsToVerify)
      throws TransitionException {
    ImmutableSet.Builder<Label> actualSettingBuilder = new ImmutableSet.Builder<>();
    for (Label allegedBuildSetting : buildSettingsToVerify) {
      Package buildSettingPackage =
          buildSettingPackages.get(allegedBuildSetting.getPackageIdentifier()).getPackage();
      Preconditions.checkNotNull(
          buildSettingPackage, "Reading build setting for which we don't have a package");
      Target buildSettingTarget;
      try {
        buildSettingTarget = buildSettingPackage.getTarget(allegedBuildSetting.getName());
      } catch (NoSuchTargetException e) {
        throw new TransitionException(e);
      }
      if (buildSettingTarget.getAssociatedRule() == null) {
        throw new TransitionException(
            String.format(
                "attempting to transition on '%s' which is not a build setting",
                allegedBuildSetting));
      }
      if (buildSettingTarget.getAssociatedRule().getRuleClass().equals(ALIAS_RULE_NAME)) {
        Object actualValue =
            buildSettingTarget.getAssociatedRule().getAttr(ALIAS_ACTUAL_ATTRIBUTE_NAME);
        if (actualValue instanceof Label label) {
          actualSettingBuilder.add(label);
          continue;
        } else if (actualValue instanceof SelectorList) {
          // configured "actual" value
          throw new TransitionException(
              String.format(
                  "attempting to transition on aliased build setting '%s', the actual value of"
                      + " which uses select(). Aliased build settings with configured actual values"
                      + " is not supported.",
                  allegedBuildSetting));
        } else {
          throw new IllegalStateException(
              String.format(
                  "Alias target '%s' with 'actual' attr value not equals to "
                      + "a label or a selectorlist",
                  allegedBuildSetting));
        }
      }
      if (!buildSettingTarget.getAssociatedRule().isBuildSetting()) {
        throw new TransitionException(
            String.format(
                "attempting to transition on '%s' which is not a build setting",
                allegedBuildSetting));
      }
    }
    return actualSettingBuilder.build();
  }

  private static ImmutableSet<Label> getFeatureFlagAliases(
      Map<PackageIdentifier, PackageValue> packages, Set<Label> featureFlags) {
    ImmutableSet.Builder<Label> actualFeatureFlagBuilder = ImmutableSet.builder();
    for (Label featureFlag : featureFlags) {
      PackageValue packageValue = packages.get(featureFlag.getPackageIdentifier());
      if (packageValue == null) {
        continue;
      }
      Target target;
      try {
        target = packageValue.getPackage().getTarget(featureFlag.getName());
      } catch (NoSuchTargetException e) {
        continue;
      }
      Rule rule = target.getAssociatedRule();
      if (rule != null && rule.getRuleClass().equals(ALIAS_RULE_NAME)) {
        Object actualValue = rule.getAttr(ALIAS_ACTUAL_ATTRIBUTE_NAME);
        if (actualValue instanceof Label label) {
          actualFeatureFlagBuilder.add(label);
        }
      }
    }
    return actualFeatureFlagBuilder.build();
  }

  @Nullable
  private static Rule getActualFeatureFlag(
      Map<PackageIdentifier, PackageValue> packages, Label featureFlag) {
    Set<Label> seen = null;
    Label current = featureFlag;
    while (true) {
      PackageValue packageValue = packages.get(current.getPackageIdentifier());
      if (packageValue == null) {
        return null;
      }
      Target target;
      try {
        target = packageValue.getPackage().getTarget(current.getName());
      } catch (NoSuchTargetException e) {
        return null;
      }
      Rule rule = target.getAssociatedRule();
      if (rule == null) {
        return null;
      }
      if (rule.getRuleClass().equals(CONFIG_FEATURE_FLAG_RULE_NAME)) {
        return rule;
      }
      if (rule.getRuleClass().equals(ALIAS_RULE_NAME)) {
        Object actualValue = rule.getAttr(ALIAS_ACTUAL_ATTRIBUTE_NAME);
        if (actualValue instanceof Label next) {
          if (seen == null) {
            seen = new HashSet<>();
            seen.add(current);
          }
          if (!seen.add(next)) {
            return null;
          }
          current = next;
          continue;
        }
      }
      return null;
    }
  }

  /**
   * Given a {@link Label} that could be an {@code com.google.devtools.build.lib.rules.Alias} and a
   * set of packages, find the actual target that {@link Label} ultimately points to.
   *
   * <p>This method assumes that the packages of the entire {@code
   * com.google.devtools.build.lib.rules.Alias} chain (if {@code setting} is indeed an alias) are
   * included in {@code buildSettingPackages}
   *
   * <p>This checking is likely done in {@link #verifyBuildSettingsAndGetAliases}.
   */
  private static Target getActual(
      Map<PackageIdentifier, PackageValue> buildSettingPackages, Label setting) {
    Target target;
    try {
      target = getTarget(buildSettingPackages, setting);
    } catch (NoSuchTargetException e) {
      throw new IllegalStateException(e);
    }

    while (target.getAssociatedRule().getRuleClass().equals(ALIAS_RULE_NAME)) {
      try {
        target =
            getTarget(
                buildSettingPackages,
                (Label) target.getAssociatedRule().getAttr(ALIAS_ACTUAL_ATTRIBUTE_NAME));
      } catch (NoSuchTargetException e) {
        throw new IllegalStateException(e);
      }
    }
    return target;
  }

  /**
   * Return a target given its label and a set of package values we know to contain the target.
   *
   * <p>This method is essentially a wrapper around PackageValue.getTarget.
   *
   * @param buildSettingPackages packages that include {@code setting}'s package
   */
  private static Target getTarget(
      Map<PackageIdentifier, PackageValue> buildSettingPackages, Label setting)
      throws NoSuchTargetException {
    Package buildSettingPackage =
        buildSettingPackages.get(setting.getPackageIdentifier()).getPackage();
    Preconditions.checkNotNull(
        buildSettingPackage, "Reading build setting for which we don't have a package");
    Target target;
    target = buildSettingPackage.getTarget(setting.getName());
    return target;
  }

  /**
   * Resolves the {@link Scope} of each project-scoped build setting, reading the {@link
   * Scope.ScopeDefinition} from the PROJECT.scl file governing the setting's package.
   *
   * <p>A setting whose package isn't governed by any PROJECT.scl file, or whose PROJECT.scl file
   * declares no project directories, gets a scope without a definition, which contains no target.
   *
   * @return null if Skyframe deps need loading.
   */
  @Nullable
  private static ImmutableMap<Label, Scope> resolveProjectScopes(
      Environment env, ImmutableSet<Label> projectScopedBuildSettings)
      throws InterruptedException, TransitionException {
    if (projectScopedBuildSettings.isEmpty()) {
      return ImmutableMap.of();
    }
    Scope.ScopeType projectScopeType = new Scope.ScopeType(Scope.ScopeType.PROJECT);

    // Find the PROJECT.scl file governing each setting's package, if any.
    ImmutableMap<Label, ProjectFilesLookupValue.Key> projectFilesKeys =
        projectScopedBuildSettings.stream()
            .collect(
                toImmutableMap(
                    setting -> setting,
                    setting -> ProjectFilesLookupValue.key(setting.getPackageIdentifier())));
    SkyframeLookupResult projectFilesResult = env.getValuesAndExceptions(projectFilesKeys.values());
    Map<Label, ProjectValue.Key> projectKeys = new HashMap<>();
    for (Map.Entry<Label, ProjectFilesLookupValue.Key> entry : projectFilesKeys.entrySet()) {
      ProjectFilesLookupValue projectFiles;
      try {
        projectFiles =
            (ProjectFilesLookupValue)
                projectFilesResult.getOrThrow(entry.getValue(), ProjectResolutionException.class);
      } catch (ProjectResolutionException e) {
        throw new TransitionException(e.getMessage(), e);
      }
      if (projectFiles == null) {
        continue;
      }
      if (!projectFiles.getProjectFiles().isEmpty()) {
        projectKeys.put(
            entry.getKey(), new ProjectValue.Key(projectFiles.getProjectFiles().get(0)));
      }
    }
    if (env.valuesMissing()) {
      return null;
    }

    // Read the project directories out of those files.
    SkyframeLookupResult projectsResult = env.getValuesAndExceptions(projectKeys.values());
    ImmutableMap.Builder<Label, Scope> projectScopes = ImmutableMap.builder();
    for (Label setting : projectScopedBuildSettings) {
      ProjectValue.Key projectKey = projectKeys.get(setting);
      if (projectKey == null) {
        projectScopes.put(setting, new Scope(projectScopeType, /* scopeDefinition= */ null));
        continue;
      }
      ProjectValue project = (ProjectValue) projectsResult.get(projectKey);
      if (project == null) {
        continue;
      }
      projectScopes.put(
          setting,
          new Scope(
              projectScopeType,
              project.getDefaultProjectDirectories().isEmpty()
                  ? null
                  : new Scope.ScopeDefinition(project.getDefaultProjectDirectories())));
    }
    if (env.valuesMissing()) {
      return null;
    }
    return projectScopes.buildOrThrow();
  }

  private static String getScopeAttribute(Rule rule) {
    var attrs = RawAttributeMapper.of(rule);
    if (!attrs.has("scope", Type.STRING)) {
      return Scope.ScopeType.DEFAULT;
    }
    String scope = attrs.get("scope", Type.STRING);
    return scope.equals(Type.STRING.getDefaultValue()) ? Scope.ScopeType.DEFAULT : scope;
  }

  private static Scope.ScopeType getScopeType(Rule rule) throws TransitionException {
    String scope = getScopeAttribute(rule);
    try {
      return new Scope.ScopeType(scope);
    } catch (IllegalArgumentException e) {
      throw new TransitionException(
          String.format("Invalid \"scope\" attribute value \"%s\" on %s", scope, rule.getLabel()),
          e);
    }
  }

  private static Object getDefault(Rule rule) {
    return configuredValue(
        rule.getRuleClassObject().getBuildSetting(),
        rule.getAttr(STARLARK_BUILD_SETTING_DEFAULT_ATTR_NAME));
  }

  @Nullable
  private static Object getOnLeaveScopeValue(Rule rule) {
    var attrs = RawAttributeMapper.of(rule);
    if (!attrs.isAttributeValueExplicitlySpecified("on_leave_scope")) {
      return null;
    }
    BuildSetting buildSetting = rule.getRuleClassObject().getBuildSetting();
    return configuredValue(buildSetting, attrs.get("on_leave_scope", buildSetting.getType()));
  }

  private static Object configuredValue(BuildSetting buildSetting, Object attributeValue) {
    return BuildOptions.canonicalizeStarlarkOption(
        buildSetting.allowsMultiple() ? ImmutableList.of(attributeValue) : attributeValue);
  }

  private static final class StarlarkBuildSettingsDetailsException extends SkyFunctionException {
    StarlarkBuildSettingsDetailsException(Exception e) {
      super(e, Transience.PERSISTENT);
    }

    StarlarkBuildSettingsDetailsException(NoSuchTargetException message) {
      super(message, Transience.PERSISTENT);
    }
  }
}
