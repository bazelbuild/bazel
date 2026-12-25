// Copyright 2014 The Bazel Authors. All rights reserved.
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

import com.google.common.base.MoreObjects.ToStringHelper;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.BasicActionLookupValue;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.Aspect;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.serialization.DeserializedSkyValue;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import javax.annotation.Nullable;

/** An aspect in the context of the Skyframe graph. */
@AutoCodec(deserializedInterface = DeserializedSkyValue.class)
public class AspectValue extends BasicActionLookupValue
    implements ConfiguredAspect, RuleConfiguredObjectValue {

  public static AspectValue create(
      AspectKey key,
      Aspect aspect,
      ConfiguredAspect configuredAspect,
      @Nullable NestedSet<Package.Metadata> transitivePackages) {
    var actions = configuredAspect.getActions();
    var providers = configuredAspect.getProviders();
    boolean writesToLog =
        aspect.getDefinition().getAttributes().containsKey("$print_to_master_log");
    return transitivePackages == null
        ? new AspectValue(actions, aspect, providers, writesToLog)
        : new AspectValueWithTransitivePackages(
            actions, aspect, providers, writesToLog, checkNotNull(key), transitivePackages);
  }

  /** Returns the underlying real {@link AspectValue}, unwrapping {@link AspectValueForAlias}. */
  public static AspectValue unwrapAlias(AspectValue aspectValue) {
    return aspectValue instanceof AspectValueForAlias alias
        ? alias.getReal()
        : checkNotNull(aspectValue);
  }

  public static AspectValue createForAlias(
      AspectKey key,
      Aspect aspect,
      AspectValue real,
      @Nullable NestedSet<Package.Metadata> transitivePackages) {
    AspectValue unwrappedReal = unwrapAlias(real);
    boolean writesToLog =
        aspect.getDefinition().getAttributes().containsKey("$print_to_master_log");
    return transitivePackages == null
        ? new AspectValueForAlias(aspect, writesToLog, unwrappedReal)
        : new AspectValueWithTransitivePackagesForAlias(
            aspect, writesToLog, unwrappedReal, checkNotNull(key), transitivePackages);
  }

  // These variables are only non-final because they may be clear()ed to save memory. They are null
  // only after they are cleared except for transitivePackagesForPackageRootResolution.
  @Nullable private Aspect aspect;
  @Nullable private TransitiveInfoProviderMap providers;

  // We store this in a boolean because the aspect variable from which it comes may be cleared to
  // save memory.
  private final boolean writesOutputToMasterLog;

  @AutoCodec.Instantiator
  AspectValue(
      ImmutableList<ActionAnalysisMetadata> actions,
      Aspect aspect,
      TransitiveInfoProviderMap providers,
      boolean writesOutputToMasterLog) {
    super(actions);
    this.aspect = aspect;
    this.providers = providers;
    this.writesOutputToMasterLog = writesOutputToMasterLog;
  }

  public AspectKey getKeyForTransitivePackageTracking() {
    throw new UnsupportedOperationException("Only supported if transitive packages are tracked.");
  }

  public final Aspect getAspect() {
    return checkNotNull(aspect);
  }

  @Override
  public TransitiveInfoProviderMap getProviders() {
    return checkNotNull(providers);
  }

  public boolean getWritesOutputToMasterLog() {
    return writesOutputToMasterLog;
  }

  @Override
  public boolean isCleared() {
    return this.aspect == null;
  }

  /**
   * Clears data from this value.
   *
   * <p>Should only be used when user specifies --discard_analysis_cache. Must be called at most
   * once per value, after which this object's other methods cannot be called.
   */
  public void clear(boolean clearEverything) {
    if (clearEverything) {
      aspect = null;
      providers = null;
    }
  }

  @Nullable
  @Override
  public NestedSet<Package.Metadata> getTransitivePackages() {
    return null;
  }

  @Override
  public final ProviderCollection getConfiguredObject() {
    return this;
  }

  @Override
  protected ToStringHelper getStringHelper() {
    return super.getStringHelper().add("aspect", aspect).add("providers", providers);
  }

  @Override
  public String toString() {
    return getStringHelper().toString();
  }

  @AutoCodec(deserializedInterface = DeserializedSkyValue.class)
  @VisibleForSerialization
  static class AspectValueWithTransitivePackages extends AspectValue {
    @Nullable private NestedSet<Package.Metadata> transitivePackages; // Null after clear().

    @Nullable private AspectKey key;

    @AutoCodec.Instantiator
    AspectValueWithTransitivePackages(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog,
        @Nullable AspectKey key,
        @Nullable NestedSet<Package.Metadata> ownedTransitivePackages) {
      super(actions, aspect, providers, writesOutputToMasterLog);
      this.transitivePackages = ownedTransitivePackages;
      this.key = key;
    }

    @Override
    public NestedSet<Package.Metadata> getTransitivePackages() {
      return transitivePackages;
    }

    @Override
    public AspectKey getKeyForTransitivePackageTracking() {
      return checkNotNull(key);
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      transitivePackages = null;
      key = null;
    }

    @Override
    protected ToStringHelper getStringHelper() {
      return super.getStringHelper().add("key", key).add("transitivePackages", transitivePackages);
    }
  }

  /**
   * An {@link AspectValue} for a delegated alias aspect that reuses the inherited {@code providers}
   * field (populated from the unwrapped real {@link AspectValue} so top-level aliased aspects
   * survive {@code real.clear(true)} under {@code --discard_analysis_cache}) and delegates {@link
   * #getActionsForStarlark()} to {@code real.getActions()} while leaving {@link #getActions()}
   * empty to avoid double action ownership.
   */
  @AutoCodec(deserializedInterface = DeserializedSkyValue.class)
  @VisibleForSerialization
  static class AspectValueForAlias extends AspectValue {
    @Nullable private AspectValue real;

    @AutoCodec.Instantiator
    AspectValueForAlias(Aspect aspect, boolean writesOutputToMasterLog, AspectValue real) {
      super(ImmutableList.of(), aspect, real.getProviders(), writesOutputToMasterLog);
      this.real = real;
    }

    final AspectValue getReal() {
      return checkNotNull(real);
    }

    @Override
    public ImmutableList<ActionAnalysisMetadata> getActionsForStarlark() {
      return checkNotNull(real).getActions();
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      if (clearEverything) {
        real = null;
      }
    }

    @Override
    protected ToStringHelper getStringHelper() {
      return super.getStringHelper().add("real", real);
    }
  }

  @AutoCodec(deserializedInterface = DeserializedSkyValue.class)
  @VisibleForSerialization
  static class AspectValueWithTransitivePackagesForAlias extends AspectValueForAlias {
    @Nullable private NestedSet<Package.Metadata> transitivePackages; // Null after clear().

    @Nullable private AspectKey key;

    @AutoCodec.Instantiator
    AspectValueWithTransitivePackagesForAlias(
        Aspect aspect,
        boolean writesOutputToMasterLog,
        AspectValue real,
        @Nullable AspectKey key,
        @Nullable NestedSet<Package.Metadata> ownedTransitivePackages) {
      super(aspect, writesOutputToMasterLog, real);
      this.transitivePackages = ownedTransitivePackages;
      this.key = key;
    }

    @Override
    public NestedSet<Package.Metadata> getTransitivePackages() {
      return transitivePackages;
    }

    @Override
    public AspectKey getKeyForTransitivePackageTracking() {
      return checkNotNull(key);
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      transitivePackages = null;
      key = null;
    }

    @Override
    protected ToStringHelper getStringHelper() {
      return super.getStringHelper().add("key", key).add("transitivePackages", transitivePackages);
    }
  }

  public static boolean isForAliasTarget(AspectValue aspectValue) {
    return aspectValue instanceof AspectValueForAlias;
  }
}
