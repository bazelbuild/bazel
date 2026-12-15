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
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.BasicActionLookupValue;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.UnownedNestedSetCodec;
import com.google.devtools.build.lib.packages.Aspect;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.DeserializedSkyValue;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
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
    return transitivePackages == null
        ? new AspectValue(aspect, configuredAspect)
        : new AspectValueWithTransitivePackages(key, aspect, configuredAspect, transitivePackages);
  }

  public static AspectValue createForAlias(
      AspectKey key,
      Aspect aspect,
      ConfiguredAspect configuredAspect,
      @Nullable NestedSet<Package.Metadata> transitivePackages) {
    return transitivePackages == null
        ? new AspectValueForAlias(aspect, configuredAspect)
        : new AspectValueWithTransitivePackagesForAlias(
            key, aspect, configuredAspect, transitivePackages);
  }

  // These variables are only non-final because they may be clear()ed to save memory. They are null
  // only after they are cleared except for transitivePackagesForPackageRootResolution.
  @Nullable private Aspect aspect;
  @Nullable private TransitiveInfoProviderMap providers;

  // We store this in a boolean because the aspect variable from which it comes may be cleared to
  // save memory.
  private final boolean writesOutputToMasterLog;

  private AspectValue(Aspect aspect, ConfiguredAspect configuredAspect) {
    this(
        configuredAspect.getActions(),
        checkNotNull(aspect),
        configuredAspect.getProviders(),
        aspect.getDefinition().getAttributes().containsKey("$print_to_master_log"));
  }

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

  public static DeferredObjectCodec<? extends AspectValue> withTransitivePackagesCodec() {
    return AspectValueWithTransitivePackagesCodec.INSTANCE;
  }

  private static class AspectValueWithTransitivePackages extends AspectValue {
    @Nullable
    private NestedSet<Package.Metadata> transitivePackages; // Null after clear().

    @Nullable private AspectKey key;

    private AspectValueWithTransitivePackages(
        AspectKey key,
        Aspect aspect,
        ConfiguredAspect configuredAspect,
        NestedSet<Package.Metadata> transitivePackages) {
      super(aspect, configuredAspect);
      this.transitivePackages = checkNotNull(transitivePackages);
      this.key = checkNotNull(key);
    }

    private AspectValueWithTransitivePackages(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog,
        AspectKey key,
        NestedSet<Package.Metadata> transitivePackages) {
      super(actions, aspect, providers, writesOutputToMasterLog);
      this.key = checkNotNull(key);
      this.transitivePackages = checkNotNull(transitivePackages);
    }

    @Override
    public NestedSet<Package.Metadata> getTransitivePackages() {
      return transitivePackages;
    }

    @Override
    public AspectKey getKeyForTransitivePackageTracking() {
      return checkNotNull(key, "tried to access key on cleared AspectValue: %s", this);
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

  private static final class DeserializedAspectValueWithTransitivePackages
      extends AspectValueWithTransitivePackages implements DeserializedSkyValue {
    private DeserializedAspectValueWithTransitivePackages(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog,
        AspectKey key,
        NestedSet<Package.Metadata> transitivePackages) {
      super(actions, aspect, providers, writesOutputToMasterLog, key, transitivePackages);
    }
  }

  @AutoCodec(deserializedInterface = DeserializedSkyValue.class)
  @VisibleForSerialization
  static class AspectValueForAlias extends AspectValue {
    private AspectValueForAlias(Aspect aspect, ConfiguredAspect configuredAspect) {
      super(aspect, configuredAspect);
    }

    @AutoCodec.Instantiator
    AspectValueForAlias(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog) {
      super(actions, aspect, providers, writesOutputToMasterLog);
    }
  }

  private static class AspectValueWithTransitivePackagesForAlias
      extends AspectValueWithTransitivePackages {
    private AspectValueWithTransitivePackagesForAlias(
        AspectKey key,
        Aspect aspect,
        ConfiguredAspect configuredAspect,
        NestedSet<Package.Metadata> transitivePackages) {
      super(key, aspect, configuredAspect, transitivePackages);
    }

    private AspectValueWithTransitivePackagesForAlias(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog,
        AspectKey key,
        NestedSet<Package.Metadata> transitivePackages) {
      super(actions, aspect, providers, writesOutputToMasterLog, key, transitivePackages);
    }
  }

  private static final class DeserializedAspectValueWithTransitivePackagesForAlias
      extends AspectValueWithTransitivePackagesForAlias implements DeserializedSkyValue {
    private DeserializedAspectValueWithTransitivePackagesForAlias(
        ImmutableList<ActionAnalysisMetadata> actions,
        Aspect aspect,
        TransitiveInfoProviderMap providers,
        boolean writesOutputToMasterLog,
        AspectKey key,
        NestedSet<Package.Metadata> transitivePackages) {
      super(actions, aspect, providers, writesOutputToMasterLog, key, transitivePackages);
    }
  }

  private record SharedAspectData(
      boolean isForAlias,
      boolean writesOutputToMasterLog,
      ImmutableList<ActionAnalysisMetadata> actions,
      Aspect aspect,
      TransitiveInfoProviderMap providers,
      AspectKey key,
      NestedSet<Package.Metadata> transitivePackages) {}

  private static final class SharedAspectDataCodec extends DeferredObjectCodec<SharedAspectData> {
    private static final SharedAspectDataCodec INSTANCE = new SharedAspectDataCodec();
    private static final UnownedNestedSetCodec<Package.Metadata> TRANSITIVE_PACKAGES_CODEC =
        UnownedNestedSetCodec.forType(Package.Metadata.class);

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<SharedAspectData> getEncodedClass() {
      return SharedAspectData.class;
    }

    @Override
    public void serialize(
        SerializationContext context, SharedAspectData data, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      codedOut.writeBoolNoTag(data.isForAlias());
      codedOut.writeBoolNoTag(data.writesOutputToMasterLog());
      context.serialize(data.actions(), codedOut);
      context.serialize(data.aspect(), codedOut);
      context.serialize(data.providers(), codedOut);
      context.serialize(data.key(), codedOut);
      TRANSITIVE_PACKAGES_CODEC.serialize(context, data.transitivePackages(), codedOut);
    }

    @Override
    public DeferredValue<SharedAspectData> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      boolean isForAlias = codedIn.readBool();
      boolean writesOutputToMasterLog = codedIn.readBool();
      var builder = new SharedDataBuilder(isForAlias, writesOutputToMasterLog);
      context.deserialize(codedIn, builder, SharedDataBuilder::setActions);
      context.deserialize(codedIn, builder, SharedDataBuilder::setAspect);
      context.deserialize(codedIn, builder, SharedDataBuilder::setProviders);
      context.deserialize(codedIn, builder, SharedDataBuilder::setKey);
      builder.transitivePackagesDeferred =
          TRANSITIVE_PACKAGES_CODEC.deserializeDeferred(context, codedIn);
      return builder;
    }

    private static final class SharedDataBuilder implements DeferredValue<SharedAspectData> {
      private final boolean isForAlias;
      private final boolean writesOutputToMasterLog;
      private ImmutableList<ActionAnalysisMetadata> actions;
      private Aspect aspect;
      private TransitiveInfoProviderMap providers;
      private AspectKey key;
      private DeferredValue<NestedSet<Package.Metadata>> transitivePackagesDeferred;

      private SharedDataBuilder(boolean isForAlias, boolean writesOutputToMasterLog) {
        this.isForAlias = isForAlias;
        this.writesOutputToMasterLog = writesOutputToMasterLog;
      }

      @Override
      public SharedAspectData call() throws SerializationException {
        checkNotNull(actions);
        checkNotNull(aspect);
        checkNotNull(providers);
        checkNotNull(key);
        NestedSet<Package.Metadata> transitivePackages =
            checkNotNull(transitivePackagesDeferred.call());
        return new SharedAspectData(
            isForAlias,
            writesOutputToMasterLog,
            actions,
            aspect,
            providers,
            key,
            transitivePackages);
      }

      @SuppressWarnings("unchecked")
      private static void setActions(SharedDataBuilder builder, Object value) {
        builder.actions = (ImmutableList<ActionAnalysisMetadata>) value;
      }

      private static void setAspect(SharedDataBuilder builder, Object value) {
        builder.aspect = (Aspect) value;
      }

      private static void setProviders(SharedDataBuilder builder, Object value) {
        builder.providers = (TransitiveInfoProviderMap) value;
      }

      private static void setKey(SharedDataBuilder builder, Object value) {
        builder.key = (AspectKey) value;
      }
    }
  }

  /**
   * Value-sharing codec for {@link AspectValueWithTransitivePackages} and its alias/deserialized
   * subclasses. Shares immutable {@link SharedAspectData} via {@code putSharedValue} while
   * returning a fresh mutable {@link AspectValue} on each deserialization so {@link #clear} on one
   * instance cannot corrupt cached shared entries.
   */
  private static final class AspectValueWithTransitivePackagesCodec
      extends DeferredObjectCodec<AspectValueWithTransitivePackages> {
    private static final AspectValueWithTransitivePackagesCodec INSTANCE =
        new AspectValueWithTransitivePackagesCodec();

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<AspectValueWithTransitivePackages> getEncodedClass() {
      return AspectValueWithTransitivePackages.class;
    }

    @Override
    public ImmutableSet<Class<? extends AspectValueWithTransitivePackages>>
        additionalEncodedClasses() {
      return ImmutableSet.of(
          DeserializedAspectValueWithTransitivePackages.class,
          AspectValueWithTransitivePackagesForAlias.class,
          DeserializedAspectValueWithTransitivePackagesForAlias.class);
    }

    @Override
    public void serialize(
        SerializationContext context,
        AspectValueWithTransitivePackages obj,
        CodedOutputStream codedOut)
        throws SerializationException, IOException {
      Aspect aspect =
          checkNotNull(
              ((AspectValue) obj).aspect, "tried to serialize a cleared AspectValue? %s", obj);
      TransitiveInfoProviderMap providers =
          checkNotNull(
              ((AspectValue) obj).providers, "tried to serialize a cleared AspectValue? %s", obj);
      AspectKey key =
          checkNotNull(
              obj.key, "tried to serialize a cleared AspectValue (missing key)? %s", obj);
      NestedSet<Package.Metadata> transitivePackages =
          checkNotNull(
              obj.transitivePackages,
              "tried to serialize a cleared AspectValue (missing transitivePackages)? %s",
              obj);
      SharedAspectData data =
          new SharedAspectData(
              isForAliasTarget(obj),
              obj.getWritesOutputToMasterLog(),
              obj.getActions(),
              aspect,
              providers,
              key,
              transitivePackages);
      context.putSharedValue(data, SharedAspectDataCodec.INSTANCE, codedOut);
    }

    @Override
    public DeferredValue<AspectValueWithTransitivePackages> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      var builder = new DeserializationBuilder();
      context.getSharedValue(
          codedIn, SharedAspectDataCodec.INSTANCE, builder, DeserializationBuilder::setData);
      return builder;
    }

    private static final class DeserializationBuilder
        implements DeferredValue<AspectValueWithTransitivePackages> {
      private SharedAspectData data;

      @Override
      public AspectValueWithTransitivePackages call() {
        checkNotNull(data);
        return data.isForAlias()
            ? new DeserializedAspectValueWithTransitivePackagesForAlias(
                data.actions(),
                data.aspect(),
                data.providers(),
                data.writesOutputToMasterLog(),
                data.key(),
                data.transitivePackages())
            : new DeserializedAspectValueWithTransitivePackages(
                data.actions(),
                data.aspect(),
                data.providers(),
                data.writesOutputToMasterLog(),
                data.key(),
                data.transitivePackages());
      }

      private static void setData(DeserializationBuilder builder, Object value)
          throws SerializationException {
        if (!(value instanceof SharedAspectData sharedData)) {
          throw new SerializationException(
              "Expected SharedAspectData for AspectValueWithTransitivePackages, got "
                  + (value == null ? "null" : value.getClass().getName()));
        }
        builder.data = sharedData;
      }
    }
  }

  public static boolean isForAliasTarget(AspectValue aspectValue) {
    return aspectValue instanceof AspectValueForAlias
        || aspectValue instanceof AspectValueWithTransitivePackagesForAlias;
  }
}
