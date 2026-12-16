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

package com.google.devtools.build.lib.analysis.starlark;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.analysis.config.Scope;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.ThreadSafety.Immutable;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.rules.config.FeatureFlagValue;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyKey.SkyKeyInterner;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.errorprone.annotations.CheckReturnValue;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * This contains information about a list of given Starlark build options, specifically their
 * defaults, scopes and the (final) actual values of alias {@link Label}.
 *
 * <p>For memory-efficiency reasons, aliasToActual contains only aliases in keys. Other attributes
 * contain only actual build setting as keys.
 *
 * <p>Potentially aliased targets can be unaliased with aliasToActual().getWithDefault(raw, raw);
 *
 * @param buildSettings The (possibly aliased) build settings this value was computed for, including
 *     implicit custom-exec-scoped settings discovered via {@code hostFlags}. Used by {@link
 *     #covers(Set)}, {@link #covers(Set, Set)}, and {@link #covers(ImmutableMap)}.
 * @param featureFlags The (possibly aliased) {@code config_feature_flag} labels in the {@link Key}
 *     this value was computed for. Used by {@link #covers(ImmutableMap)}.
 * @param hostFlags The host flag aliases in the {@link Key} this value was computed for. Used by
 *     {@link #covers(Set, Set)}.
 * @param buildSettingToDefault Map from each build option to its default value. Does not include
 *     aliases.
 * @param buildSettingToType Map from each build option to its type information. Does not include
 *     aliases.
 * @param buildSettingIsAllowsMultiple If build option is in this set, is an allows_multiple option.
 *     Does not include aliases.
 * @param aliasToActual Map from an alias Label to actual Label it points to.
 * @param customExecScopeValues Map from a build setting Label to its custom exec scope value, which
 *     includes the referenced flag's default. Host flag aliases have entries even if neither flag
 *     is set.
 * @param buildSettingToScopeType Map from each Starlark build setting to its scope type. Does not
 *     include aliases or {@code config_feature_flag} targets (which are stripped unconditionally in
 *     exec configurations).
 * @param buildSettingToOnLeaveScopeValue Map from each build option to its on_leave_scope value, if
 *     explicitly set. Does not include aliases.
 * @param projectScopes Map from each build option or {@code config_feature_flag} with {@link
 *     Scope.ScopeType#PROJECT} scope to its {@link Scope}, including the {@link
 *     Scope.ScopeDefinition} from the PROJECT.scl file governing the option's package, if any. Does
 *     not include aliases.
 */
@CheckReturnValue
@Immutable
@ThreadSafe
@AutoCodec
public record StarlarkBuildSettingsDetailsValue(
    ImmutableSet<Label> buildSettings,
    ImmutableSet<Label> featureFlags,
    ImmutableSet<Label> hostFlags,
    ImmutableMap<Label, Object> buildSettingToDefault,
    ImmutableMap<Label, Type<?>> buildSettingToType,
    ImmutableSet<Label> buildSettingIsAllowsMultiple,
    ImmutableMap<Label, Label> aliasToActual,
    ImmutableMap<Label, CustomExecScopeValue> customExecScopeValues,
    ImmutableMap<Label, Scope.ScopeType> buildSettingToScopeType,
    ImmutableMap<Label, Object> buildSettingToOnLeaveScopeValue,
    ImmutableMap<Label, Scope> projectScopes)
    implements SkyValue {
  public StarlarkBuildSettingsDetailsValue {
    requireNonNull(buildSettings, "buildSettings");
    requireNonNull(featureFlags, "featureFlags");
    requireNonNull(hostFlags, "hostFlags");
    requireNonNull(buildSettingToDefault, "buildSettingToDefault");
    requireNonNull(buildSettingToType, "buildSettingToType");
    requireNonNull(buildSettingIsAllowsMultiple, "buildSettingIsAllowsMultiple");
    requireNonNull(aliasToActual, "aliasToActual");
    requireNonNull(customExecScopeValues, "customExecScopeValues");
    requireNonNull(buildSettingToScopeType, "buildSettingToScopeType");
    requireNonNull(buildSettingToOnLeaveScopeValue, "buildSettingToOnLeaveScopeValue");
    requireNonNull(projectScopes, "projectScopes");
  }

  /**
   * Create a single StarlarkBuildSettingsDetailsValue that can be quickly returned for transitions
   * that use no Starlark build settings
   */
  public static final StarlarkBuildSettingsDetailsValue EMPTY =
      create(
          ImmutableSet.of(),
          ImmutableSet.of(),
          ImmutableSet.of(),
          ImmutableMap.of(),
          ImmutableMap.of(),
          ImmutableSet.of(),
          ImmutableMap.of(),
          ImmutableMap.of(),
          ImmutableMap.of(),
          ImmutableMap.of(),
          ImmutableMap.of());

  public static StarlarkBuildSettingsDetailsValue create(
      Set<Label> buildSettings,
      Set<Label> featureFlags,
      Set<Label> hostFlags,
      Map<Label, Object> buildSettingDefaults,
      Map<Label, Type<?>> buildSettingToType,
      Set<Label> buildSettingIsAllowsMultiple,
      Map<Label, Label> aliasToActual,
      Map<Label, CustomExecScopeValue> customExecScopeValues,
      Map<Label, Scope.ScopeType> buildSettingToScopeType,
      Map<Label, Object> buildSettingToOnLeaveScopeValue,
      Map<Label, Scope> projectScopes) {
    return new StarlarkBuildSettingsDetailsValue(
        ImmutableSet.copyOf(buildSettings),
        ImmutableSet.copyOf(featureFlags),
        ImmutableSet.copyOf(hostFlags),
        ImmutableMap.copyOf(buildSettingDefaults),
        ImmutableMap.copyOf(buildSettingToType),
        ImmutableSet.copyOf(buildSettingIsAllowsMultiple),
        ImmutableMap.copyOf(aliasToActual),
        ImmutableMap.copyOf(customExecScopeValues),
        ImmutableMap.copyOf(buildSettingToScopeType),
        ImmutableMap.copyOf(buildSettingToOnLeaveScopeValue),
        ImmutableMap.copyOf(projectScopes));
  }

  /** Returns the details of the build settings of both this value and {@code other}. */
  @SuppressWarnings("ReferenceEquality") // Fast path when both sides share the same flag details.
  public StarlarkBuildSettingsDetailsValue union(StarlarkBuildSettingsDetailsValue other) {
    if (this == other) {
      return this;
    }
    return create(
        Sets.union(buildSettings, other.buildSettings),
        Sets.union(featureFlags, other.featureFlags),
        Sets.union(hostFlags, other.hostFlags),
        union(buildSettingToDefault, other.buildSettingToDefault),
        union(buildSettingToType, other.buildSettingToType),
        Sets.union(buildSettingIsAllowsMultiple, other.buildSettingIsAllowsMultiple),
        union(aliasToActual, other.aliasToActual),
        union(customExecScopeValues, other.customExecScopeValues),
        union(buildSettingToScopeType, other.buildSettingToScopeType),
        union(buildSettingToOnLeaveScopeValue, other.buildSettingToOnLeaveScopeValue),
        union(projectScopes, other.projectScopes));
  }

  private static <K, V> ImmutableMap<K, V> union(ImmutableMap<K, V> a, ImmutableMap<K, V> b) {
    // Both maps describe the same build setting definitions, so they agree on common keys.
    return ImmutableMap.<K, V>builder().putAll(a).putAll(b).buildKeepingLast();
  }

  public static Key key(Set<Label> buildSettings, Set<Label> hostFlags) {
    return Key.create(ImmutableSet.copyOf(buildSettings), ImmutableSet.copyOf(hostFlags));
  }

  /**
   * Returns the key for the details of a configuration's Starlark build settings and host flag
   * aliases, or null if it has neither.
   *
   * @param starlarkOptions the configuration's Starlark options
   * @param hostFlags the Starlark flags that {@code --flag_alias} maps to a {@code host_}-prefixed
   *     name, see {@code CoreOptions#getHostFlagAliases}. Included since a flag scoped {@code
   *     exec:--host_foo} takes the value of {@code --host_foo} in exec configurations, even if
   *     neither is set.
   */
  @Nullable
  public static Key keyForStarlarkOptions(
      ImmutableMap<Label, Object> starlarkOptions, ImmutableSet<Label> hostFlags) {
    if (starlarkOptions.isEmpty()) {
      return hostFlags.isEmpty()
          ? null
          : Key.create(ImmutableSet.of(), ImmutableSet.of(), hostFlags);
    }
    boolean hasBuildSettings = false;
    boolean hasFeatureFlags = false;
    for (Object value : starlarkOptions.values()) {
      if (value instanceof FeatureFlagValue) {
        hasFeatureFlags = true;
      } else {
        hasBuildSettings = true;
      }
      if (hasBuildSettings && hasFeatureFlags) {
        break;
      }
    }
    ImmutableSet<Label> buildSettings;
    ImmutableSet<Label> featureFlags;
    if (!hasFeatureFlags) {
      // The map's own key set avoids an allocation and lets covers and the Key interner compare
      // by reference.
      buildSettings = starlarkOptions.keySet();
      featureFlags = ImmutableSet.of();
    } else if (!hasBuildSettings) {
      buildSettings = ImmutableSet.of();
      featureFlags = starlarkOptions.keySet();
    } else {
      ImmutableSet.Builder<Label> buildSettingsBuilder = ImmutableSet.builder();
      ImmutableSet.Builder<Label> featureFlagsBuilder = ImmutableSet.builder();
      for (Map.Entry<Label, Object> entry : starlarkOptions.entrySet()) {
        if (entry.getValue() instanceof FeatureFlagValue) {
          featureFlagsBuilder.add(entry.getKey());
        } else {
          buildSettingsBuilder.add(entry.getKey());
        }
      }
      buildSettings = buildSettingsBuilder.build();
      featureFlags = featureFlagsBuilder.build();
    }
    return Key.create(buildSettings, featureFlags, hostFlags);
  }

  /**
   * Returns whether this value has details for all of {@code buildSettings}, in which case it can
   * be used instead of a value computed for exactly those settings.
   */
  public boolean covers(Set<Label> buildSettings) {
    return covers(this.buildSettings, buildSettings);
  }

  /**
   * Returns whether this value has details for all of {@code buildSettings} and {@code hostFlags}.
   */
  public boolean covers(Set<Label> buildSettings, Set<Label> hostFlags) {
    return covers(this.buildSettings, buildSettings) && covers(this.hostFlags, hostFlags);
  }

  @SuppressWarnings("ReferenceEquality") // Intentional fast path on hot transition edges.
  private static boolean covers(ImmutableSet<Label> covered, Set<Label> requested) {
    return covered == requested
        || requested.isEmpty()
        || (covered.size() >= requested.size() && covered.containsAll(requested));
  }

  /**
   * Returns whether this value has details for all Starlark build settings and {@code
   * config_feature_flag} options in {@code starlarkOptions}.
   */
  @SuppressWarnings("ReferenceEquality")
  public boolean covers(ImmutableMap<Label, Object> starlarkOptions) {
    if (starlarkOptions.isEmpty()) {
      return true;
    }
    // Fast paths: when all options are build settings or all are feature flags,
    // keyForStarlarkOptions stores starlarkOptions.keySet() directly, so reference equality
    // succeeds in O(1).
    ImmutableSet<Label> keySet = starlarkOptions.keySet();
    if (this.buildSettings == keySet || this.featureFlags == keySet) {
      return true;
    }
    for (Map.Entry<Label, Object> entry : starlarkOptions.entrySet()) {
      ImmutableSet<Label> expected =
          entry.getValue() instanceof FeatureFlagValue ? this.featureFlags : this.buildSettings;
      if (!expected.contains(entry.getKey())) {
        return false;
      }
    }
    return true;
  }

  /** Returns whether any build setting in this value has {@link Scope.ScopeType#PROJECT} scope. */
  public boolean hasProjectScopedBuildSettings() {
    return !projectScopes.isEmpty();
  }

  /**
   * Returns the {@link Scope} of the possibly aliased {@code buildSetting} if it has {@link
   * Scope.ScopeType#PROJECT} scope, or null otherwise.
   */
  @Nullable
  public Scope projectScopeOf(Label buildSetting) {
    return projectScopes.get(aliasToActual.getOrDefault(buildSetting, buildSetting));
  }

  /**
   * Returns the scope type of the build setting with the actual (non-alias) label {@code
   * buildSetting}, or {@link Scope.ScopeType#DEFAULT} if this value has no details for it.
   */
  public String scopeTypeOf(Label buildSetting) {
    Scope.ScopeType scopeType = buildSettingToScopeType.get(buildSetting);
    return scopeType != null ? scopeType.scopeType() : Scope.ScopeType.DEFAULT;
  }

  /**
   * Represents a custom exec scope value for a Starlark build setting.
   *
   * @param flag the label of the build setting, e.g. //:foo
   * @param flagDefault the default value of the build setting
   * @param hostFlag the label of the host flag, e.g. //:host_foo
   * @param hostFlagDefault the default value of the host flag, which is the value that will be used
   *     for the build setting in the exec configuration.
   */
  @AutoCodec
  @Immutable
  @ThreadSafe
  public record CustomExecScopeValue(
      Label flag, Object flagDefault, Label hostFlag, Object hostFlagDefault) {}

  /** {@link SkyKey} implementation used for {@link StarlarkBuildSettingsDetailsValue}. */
  @CheckReturnValue
  @Immutable
  @ThreadSafe
  @AutoCodec
  public record Key(
      ImmutableSet<Label> buildSettings,
      ImmutableSet<Label> featureFlags,
      ImmutableSet<Label> hostFlags)
      implements SkyKey {
    private static final SkyKeyInterner<Key> interner = SkyKey.newInterner();

    public Key {
      requireNonNull(buildSettings, "buildSettings");
      requireNonNull(featureFlags, "featureFlags");
      requireNonNull(hostFlags, "hostFlags");
    }

    @Override
    public SkyFunctionName functionName() {
      return SkyFunctions.STARLARK_BUILD_SETTINGS_DETAILS;
    }

    @AutoCodec.Instantiator
    public static Key create(
        ImmutableSet<Label> buildSettings,
        ImmutableSet<Label> featureFlags,
        ImmutableSet<Label> hostFlags) {
      return interner.intern(new Key(buildSettings, featureFlags, hostFlags));
    }

    public static Key create(ImmutableSet<Label> buildSettings, ImmutableSet<Label> hostFlags) {
      return create(buildSettings, ImmutableSet.of(), hostFlags);
    }

    @Override
    public SkyKeyInterner<Key> getSkyKeyInterner() {
      return interner;
    }
  }
}
