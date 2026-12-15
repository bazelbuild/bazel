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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.base.MoreObjects.toStringHelper;
import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.UnownedNestedSetCodec;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.packages.TargetData;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.DeserializedSkyValue;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.errorprone.annotations.Keep;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import javax.annotation.Nullable;

/**
 * A {@link ConfiguredTargetValue} fetched from a remote source.
 *
 * <p>This doesn't contain actions, but contains enough information for dependents to perform
 * analysis. In particular, contains {@link TargetData}, allowing the construction of {@link
 * ConfiguredTargetAndData}, containing everything needed by dependents of the {@link
 * ConfiguredTargetValue} in analysis.
 */
public sealed class RemoteConfiguredTargetValue
    implements ConfiguredTargetValue, DeserializedSkyValue {

  @Nullable // Null after clearing.
  private ConfiguredTarget configuredTarget;

  @Nullable // Null after clearing.
  private TargetData targetData;

  private RemoteConfiguredTargetValue(ConfiguredTarget configuredTarget, TargetData targetData) {
    this.configuredTarget = configuredTarget;
    this.targetData = targetData;
  }

  @Nullable // Null after clearing everything.
  @Override
  public final ConfiguredTarget getConfiguredTarget() {
    return configuredTarget;
  }

  @Nullable
  @Override
  public NestedSet<Package.Metadata> getTransitivePackages() {
    return null;
  }

  @Override
  public void clear(boolean clearEverything) {
    if (clearEverything) {
      configuredTarget = null;
      targetData = null;
    }
  }

  @Override
  @Nullable // Null after clearing everything.
  public final TargetData getTargetData() {
    return targetData;
  }

  boolean tracksTransitivePackages() {
    return false;
  }

  @Override
  public final boolean isCleared() {
    return configuredTarget == null;
  }

  @Override
  public final String toString() {
    return toStringHelper(this)
        .add("configuredTarget", configuredTarget)
        .add("targetData", targetData)
        .toString();
  }

  private static final class RemoteConfiguredTargetValueWithTransitivePackages
      extends RemoteConfiguredTargetValue {
    @Nullable private NestedSet<Package.Metadata> transitivePackages;

    RemoteConfiguredTargetValueWithTransitivePackages(
        ConfiguredTarget configuredTarget,
        TargetData targetData,
        NestedSet<Package.Metadata> transitivePackages) {
      super(configuredTarget, targetData);
      this.transitivePackages = checkNotNull(transitivePackages);
    }

    @Nullable
    @Override
    public NestedSet<Package.Metadata> getTransitivePackages() {
      return transitivePackages;
    }

    @Override
    boolean tracksTransitivePackages() {
      return true;
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      transitivePackages = null;
    }
  }

  private static sealed class RemoteRuleConfiguredTargetValue extends RemoteConfiguredTargetValue
      implements ActionLookupValue {
    private final ImmutableList<ActionAnalysisMetadata> actions;

    RemoteRuleConfiguredTargetValue(
        RuleConfiguredTarget ruleConfiguredTarget, TargetData targetData) {
      super(ruleConfiguredTarget, targetData);
      this.actions = ruleConfiguredTarget.getActions();
    }

    @Override
    public ImmutableList<ActionAnalysisMetadata> getActions() {
      return actions;
    }
  }

  private static final class RemoteRuleConfiguredTargetValueWithTransitivePackages
      extends RemoteRuleConfiguredTargetValue {
    @Nullable private NestedSet<Package.Metadata> transitivePackages;

    RemoteRuleConfiguredTargetValueWithTransitivePackages(
        RuleConfiguredTarget ruleConfiguredTarget,
        TargetData targetData,
        NestedSet<Package.Metadata> transitivePackages) {
      super(ruleConfiguredTarget, targetData);
      this.transitivePackages = checkNotNull(transitivePackages);
    }

    @Nullable
    @Override
    public NestedSet<Package.Metadata> getTransitivePackages() {
      return transitivePackages;
    }

    @Override
    boolean tracksTransitivePackages() {
      return true;
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      transitivePackages = null;
    }
  }

  public static ConfiguredTargetValueCodec codec() {
    return ConfiguredTargetValueCodec.INSTANCE;
  }

  /**
   * Codec for {@link ConfiguredTargetValue}s.
   *
   * <p>This codec is crafted to serialize the minimal amount of data needed by its rdeps.
   *
   * <p>The serialized constituents are: the {@link ConfiguredTarget}, followed by its (compact)
   * {@link TargetData} (constructed from the {@link Target} in the {@link Package} dep if not
   * already present), followed by an optional unowned {@code NestedSet<Package.Metadata>} of
   * transitive packages when transitive package tracking is enabled.
   */
  @Keep // Accessed reflectively.
  private static class ConfiguredTargetValueCodec
      extends DeferredObjectCodec<ConfiguredTargetValue> {

    private static final ConfiguredTargetValueCodec INSTANCE = new ConfiguredTargetValueCodec();
    private static final UnownedNestedSetCodec<Package.Metadata> TRANSITIVE_PACKAGES_CODEC =
        UnownedNestedSetCodec.forType(Package.Metadata.class);

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<ConfiguredTargetValue> getEncodedClass() {
      return ConfiguredTargetValue.class;
    }

    @Override
    public ImmutableSet<Class<? extends ConfiguredTargetValue>> additionalEncodedClasses() {
      return ImmutableSet.of(
          RuleConfiguredTargetValue.class,
          NonRuleConfiguredTargetValue.class,
          RemoteConfiguredTargetValue.class,
          RemoteConfiguredTargetValueWithTransitivePackages.class,
          RemoteRuleConfiguredTargetValue.class,
          RemoteRuleConfiguredTargetValueWithTransitivePackages.class);
    }

    @Override
    public void serialize(
        SerializationContext context, ConfiguredTargetValue obj, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      ConfiguredTarget configuredTarget =
          checkNotNull(
              obj.getConfiguredTarget(),
              "tried to serialize a cleared ConfiguredTargetValue? %s",
              obj);
      if ((obj instanceof AbstractConfiguredTargetValue<?> actv
              && actv.hasClearedTransitivePackages())
          || (obj instanceof RemoteConfiguredTargetValue rctv
              && rctv.tracksTransitivePackages()
              && obj.getTransitivePackages() == null)) {
        throw new NullPointerException(
            "tried to serialize a partially cleared ConfiguredTargetValue? " + obj);
      }
      context.serialize(configuredTarget, codedOut);
      TargetData targetData = obj.getTargetData();
      if (targetData != null) {
        context.serialize(targetData, codedOut);
      } else {
        // Looks up the Target and serializes it as TargetData.
        Label label = configuredTarget.getLabel();
        var pkgFunction = context.getDependency(PrerequisitePackageFunction.class);
        Package pkg;
        try {
          pkg = pkgFunction.getExistingPackage(label.getPackageIdentifier());
        } catch (InterruptedException e) {
          throw new SerializationException(
              "serialization of ConfiguredTargetValue "
                  + configuredTarget.getLabel()
                  + " interrupted while looking up its package",
              e);
        }
        if (pkg == null) {
          throw new SerializationException(
              "Missing package "
                  + label.getPackageIdentifier()
                  + " while serializing ConfiguredTargetValue "
                  + label);
        }

        Target target;
        try {
          target = pkg.getTarget(label.getName());
        } catch (NoSuchTargetException e) {
          throw new IllegalStateException(
              "The target associated with " + configuredTarget + " was unexpectedly missing", e);
        }
        context.serialize(target.reduceForSerialization(), codedOut);
      }

      NestedSet<Package.Metadata> transitivePackages = obj.getTransitivePackages();
      if (transitivePackages == null) {
        codedOut.writeBoolNoTag(false);
      } else {
        codedOut.writeBoolNoTag(true);
        TRANSITIVE_PACKAGES_CODEC.serialize(context, transitivePackages, codedOut);
      }
    }

    @Override
    public DeferredValue<RemoteConfiguredTargetValue> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      var value = new DeserializationBuilder();
      context.deserialize(codedIn, value, DeserializationBuilder::setConfiguredTarget);
      context.deserialize(codedIn, value, DeserializationBuilder::setTargetData);
      if (codedIn.readBool()) {
        value.transitivePackagesDeferred =
            TRANSITIVE_PACKAGES_CODEC.deserializeDeferred(context, codedIn);
      }
      return value;
    }

    private static class DeserializationBuilder
        implements DeferredValue<RemoteConfiguredTargetValue> {
      private ConfiguredTarget configuredTarget;
      private TargetData targetData;
      @Nullable private DeferredValue<NestedSet<Package.Metadata>> transitivePackagesDeferred;

      /**
       * Returns a new {@link RemoteConfiguredTargetValue} instance for every retrieval.
       *
       * <p>This is required because Skycache invalidation ({@link
       * SkyframeExecutor#isLocallyDelegated}) relies on reference identity to distinguish locally
       * delegated nodes from independently deserialized ones.
       */
      @Override
      public RemoteConfiguredTargetValue call() throws SerializationException {
        checkNotNull(configuredTarget);
        checkNotNull(targetData);
        NestedSet<Package.Metadata> transitivePackages =
            transitivePackagesDeferred == null ? null : transitivePackagesDeferred.call();
        if (configuredTarget instanceof RuleConfiguredTarget ruleConfiguredTarget) {
          return transitivePackages == null
              ? new RemoteRuleConfiguredTargetValue(ruleConfiguredTarget, targetData)
              : new RemoteRuleConfiguredTargetValueWithTransitivePackages(
                  ruleConfiguredTarget, targetData, transitivePackages);
        }
        return transitivePackages == null
            ? new RemoteConfiguredTargetValue(configuredTarget, targetData)
            : new RemoteConfiguredTargetValueWithTransitivePackages(
                configuredTarget, targetData, transitivePackages);
      }

      private static void setConfiguredTarget(DeserializationBuilder builder, Object value) {
        builder.configuredTarget = (ConfiguredTarget) value;
      }

      private static void setTargetData(DeserializationBuilder builder, Object value) {
        builder.targetData = (TargetData) value;
      }
    }
  }
}
