// Copyright 2015 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.initializeAnalysisCodecRegistryBuilder;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.makeReferenceConstants;
import static com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping.fromBytesWithSkyframe;
import static com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping.roundTripMemoized;
import static com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping.roundTripWithSkyframe;
import static com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping.toBytesMemoizedAndBlocking;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.testing.EqualsTester;
import com.google.devtools.build.lib.actions.Artifact.ArtifactSerializationContext;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.util.AnalysisTestCase;
import com.google.devtools.build.lib.analysis.util.TestAspects;
import com.google.devtools.build.lib.analysis.util.TestAspects.AttributeAspect;
import com.google.devtools.build.lib.analysis.util.TestAspects.ExtraAttributeAspect;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.AspectDescriptor;
import com.google.devtools.build.lib.packages.AspectParameters;
import com.google.devtools.build.lib.packages.NativeAspectClass;
import com.google.devtools.build.lib.packages.RuleClassProvider;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.PrerequisitePackageFunction;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.DeserializedSkyValue;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint;
import com.google.devtools.build.lib.skyframe.serialization.PlatformConfigurationProvider;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.protobuf.ByteString;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link AspectValue}. */
@RunWith(JUnit4.class)
public final class AspectValueTest extends AnalysisTestCase {

  @Test
  public void keyEquality() throws Exception {
    update();
    BuildConfigurationValue c1 = getTargetConfiguration();
    BuildConfigurationValue c2 = getExecConfiguration();
    Label l1 = Label.parseCanonical("//a:l1");
    Label l1b = Label.parseCanonical("//a:l1");
    Label l2 = Label.parseCanonical("//a:l2");
    AspectParameters i1 = new AspectParameters.Builder()
        .addAttribute("foo", "bar")
        .build();
    AspectParameters i1b = new AspectParameters.Builder()
        .addAttribute("foo", "bar")
        .build();
    AspectParameters i2 = new AspectParameters.Builder()
        .addAttribute("foo", "baz")
        .build();
    AttributeAspect a1 = TestAspects.ATTRIBUTE_ASPECT;
    AttributeAspect a1b = TestAspects.ATTRIBUTE_ASPECT;
    ExtraAttributeAspect a2 = TestAspects.EXTRA_ATTRIBUTE_ASPECT;

    // label: //a:l1 or //a:l2
    // baseConfiguration: target or exec
    // aspect: Attribute or ExtraAttribute
    // parameters: bar or baz

    new EqualsTester()
        .addEqualityGroup(
            createKey(l1, c1, a1, i1),
            createKey(l1, c1, a1, i1b),
            createKey(l1, c1, a1b, i1),
            createKey(l1, c1, a1b, i1b),
            createKey(l1b, c1, a1, i1),
            createKey(l1b, c1, a1, i1b),
            createKey(l1b, c1, a1b, i1),
            createKey(l1b, c1, a1b, i1b))
        .addEqualityGroup(
            createKey(l1, c1, a1, i2),
            createKey(l1, c1, a1b, i2),
            createKey(l1b, c1, a1, i2),
            createKey(l1b, c1, a1b, i2))
        .addEqualityGroup(
            createKey(l1, c1, a2, i1),
            createKey(l1, c1, a2, i1b),
            createKey(l1b, c1, a2, i1),
            createKey(l1b, c1, a2, i1b))
        .addEqualityGroup(createKey(l1, c1, a2, i2), createKey(l1b, c1, a2, i2))
        .addEqualityGroup(
            createKey(l1, c2, a1, i1),
            createKey(l1, c2, a1, i1b),
            createKey(l1, c2, a1b, i1),
            createKey(l1, c2, a1b, i1b),
            createKey(l1b, c2, a1, i1),
            createKey(l1b, c2, a1, i1b),
            createKey(l1b, c2, a1b, i1),
            createKey(l1b, c2, a1b, i1b))
        .addEqualityGroup(
            createKey(l1, c2, a1, i2),
            createKey(l1, c2, a1b, i2),
            createKey(l1b, c2, a1, i2),
            createKey(l1b, c2, a1b, i2))
        .addEqualityGroup(
            createKey(l1, c2, a2, i1),
            createKey(l1, c2, a2, i1b),
            createKey(l1b, c2, a2, i1),
            createKey(l1b, c2, a2, i1b))
        .addEqualityGroup(createKey(l1, c2, a2, i2), createKey(l1b, c2, a2, i2))
        .addEqualityGroup(
            createKey(l2, c1, a1, i1),
            createKey(l2, c1, a1, i1b),
            createKey(l2, c1, a1b, i1),
            createKey(l2, c1, a1b, i1b))
        .addEqualityGroup(createKey(l2, c1, a1, i2), createKey(l2, c1, a1b, i2))
        .addEqualityGroup(createKey(l2, c1, a2, i1), createKey(l2, c1, a2, i1b))
        .addEqualityGroup(createKey(l2, c1, a2, i2))
        .addEqualityGroup(
            createKey(l2, c2, a1, i1),
            createKey(l2, c2, a1, i1b),
            createKey(l2, c2, a1b, i1),
            createKey(l2, c2, a1b, i1b))
        .addEqualityGroup(createKey(l2, c2, a1, i2), createKey(l2, c2, a1b, i2))
        .addEqualityGroup(createKey(l2, c2, a2, i1), createKey(l2, c2, a2, i1b))
        .addEqualityGroup(createKey(l2, c2, a2, i2))
        .addEqualityGroup(
            createDerivedKey(l1, c1, a1, i1, a2, i2), createDerivedKey(l1, c1, a1, i1b, a2, i2))
        .addEqualityGroup(
            createDerivedKey(l1, c1, a2, i1, a1, i2), createDerivedKey(l1, c1, a2, i1b, a1, i2))
        .testEquals();
  }

  @Test
  public void roundTrippingEmptyAspectParameters_outputsSingleInstance() throws Exception {
    var subject =
        ImmutableList.of(
            new AspectParameters.Builder().build(), new AspectParameters.Builder().build());
    // Empty parameters has its own singleton serialization constant.
    assertThat(subject.get(0)).isSameInstanceAs(subject.get(1));
    var deserialized = roundTripMemoized(subject, AutoRegistry.get());
    // It's preserved by round tripping.
    assertThat(deserialized.get(0)).isSameInstanceAs(subject.get(0));
    assertThat(deserialized.get(1)).isSameInstanceAs(subject.get(0));
  }

  @Test
  public void roundTripping_mergesEquivalentAspectParameters() throws Exception {
    var subject =
        ImmutableList.of(
            new AspectParameters.Builder().addAttribute("abc", "def").build(),
            new AspectParameters.Builder().addAttribute("abc", "def").build());
    assertThat(subject.get(0)).isNotSameInstanceAs(subject.get(1));
    var deserialized = roundTripMemoized(subject, AutoRegistry.get());
    assertThat(deserialized.get(0)).isSameInstanceAs(deserialized.get(1));
  }

  @Test
  public void aspectValueForAlias_roundTripsWithValueSharingAndUnwrapsAliases() throws Exception {
    scratch.file(
        "a/defs.bzl",
        """
        MyInfo = provider(fields = ["value"])

        def _my_aspect_impl(target, ctx):
            out = ctx.actions.declare_file(target.label.name + ".aspect")
            ctx.actions.write(out, "ok")
            return [MyInfo(value = "from_aspect")]

        my_aspect = aspect(implementation = _my_aspect_impl)
        """);
    scratch.file("a/BUILD", "filegroup(name = 'lib')");
    AnalysisResult result = update(ImmutableList.of("//a:defs.bzl%my_aspect"), "//a:lib");
    AspectKey realKey = Iterables.getOnlyElement(result.getAspectsMap().keySet());
    AspectValue realFromGraph =
        (AspectValue) skyframeExecutor.getEvaluator().getExistingValue(realKey);
    AspectValue real =
        AspectValue.create(
            realKey, realFromGraph.getAspect(), realFromGraph, /* transitivePackages= */ null);
    AspectValue alias =
        AspectValue.createForAlias(realKey, real.getAspect(), real, /* transitivePackages= */ null);
    AspectValue chainedAlias =
        AspectValue.createForAlias(
            realKey, real.getAspect(), alias, /* transitivePackages= */ null);

    assertThat(AspectValue.isForAliasTarget(real)).isFalse();
    assertThat(AspectValue.isForAliasTarget(alias)).isTrue();
    assertThat(AspectValue.isForAliasTarget(chainedAlias)).isTrue();
    assertThat(real.getActions()).hasSize(1);
    assertThat(alias.getActions()).isEmpty();
    assertThat(alias.getActionsForStarlark()).isSameInstanceAs(real.getActions());
    assertThat(alias.getProviders()).isSameInstanceAs(real.getProviders());
    assertThat(chainedAlias.getActions()).isEmpty();
    assertThat(chainedAlias.getActionsForStarlark()).isSameInstanceAs(real.getActions());
    assertThat(chainedAlias.getProviders()).isSameInstanceAs(real.getProviders());

    BuildConfigurationValue targetConfig = getTargetConfiguration();
    BuildConfigurationValue execConfig = getExecConfiguration();
    Label topLevelPlatform =
        targetConfig.getOptions().get(PlatformOptions.class).computeTargetPlatform();
    PlatformConfigurationProvider platformConfigurationProvider =
        new PlatformConfigurationProvider() {
          @Override
          public Label getTopLevelPlatformLabel() {
            return topLevelPlatform;
          }

          @Override
          public BuildOptions getBaseOptionsForPlatform(
              Label platformLabel, boolean isExec, boolean trimTestOptions) {
            return isExec ? execConfig.getOptions() : targetConfig.getOptions();
          }

          @Override
          public BuildOptions getActualBaseOptionsForPlatform(
              Label platformLabel, boolean isExec, boolean trimTestOptions) {
            return isExec ? execConfig.getOptions() : targetConfig.getOptions();
          }
        };
    var codecs =
        new ObjectCodecs(
            initializeAnalysisCodecRegistryBuilder(
                    ruleClassProvider, makeReferenceConstants(directories, ruleClassProvider))
                .build(),
            ImmutableClassToInstanceMap.builder()
                .put(
                    ArtifactSerializationContext.class,
                    skyframeExecutor.getSkyframeBuildView().getArtifactFactory()::getSourceArtifact)
                .put(RuleClassProvider.class, ruleClassProvider)
                .put(Root.RootCodecDependencies.class, new Root.RootCodecDependencies())
                .put(PrerequisitePackageFunction.class, skyframeExecutor::getExistingPackage)
                .put(
                    BuildOptions.class,
                    BuildOptions.getDefaultBuildOptionsForFragments(
                        ImmutableList.of(CoreOptions.class)))
                .put(PlatformConfigurationProvider.class, platformConfigurationProvider)
                .build());

    var store = new InMemoryFingerprintValueStore();
    var writer = FingerprintValueService.createForTesting(store);
    // Populate shared entries for the underlying real aspect first; serialized bytes are unused.
    var _ = toBytesMemoizedAndBlocking(codecs, writer, real);
    int storeSizeAfterReal = store.fingerprintToContents.size();

    ByteString aliasBytes = toBytesMemoizedAndBlocking(codecs, writer, alias);
    PackedFingerprint aliasFingerprint = writer.getCachedFingerprintForTesting(alias);
    assertThat(aliasFingerprint).isNotNull();
    assertThat(store.fingerprintToContents)
        .containsKey(ByteString.copyFrom(aliasFingerprint.toBytes()));
    // AspectValueForAlias itself is stored as a shared value beyond its already-shared target.
    assertThat(store.fingerprintToContents).hasSize(storeSizeAfterReal + 1);
    // Codec tag + 16-byte shared-value fingerprint + trailing memo backreference ID.
    assertThat(aliasBytes.size()).isAtMost(20);

    ByteString chainedAliasBytes = toBytesMemoizedAndBlocking(codecs, writer, chainedAlias);
    assertThat(chainedAliasBytes).isEqualTo(aliasBytes);
    assertThat(store.fingerprintToContents).hasSize(storeSizeAfterReal + 1);

    var reader = FingerprintValueService.createForTesting(store);
    Object standaloneAlias =
        fromBytesWithSkyframe(codecs, reader, this::getExistingValue, aliasBytes);
    Object standaloneChainedAlias =
        fromBytesWithSkyframe(codecs, reader, this::getExistingValue, chainedAliasBytes);
    assertThat(standaloneChainedAlias).isSameInstanceAs(standaloneAlias);

    List<?> deserialized =
        (List<?>)
            roundTripWithSkyframe(
                codecs,
                FingerprintValueService.createForTesting(),
                this::getExistingValue,
                ImmutableList.of(real, alias, chainedAlias));

    AspectValue deserializedReal = (AspectValue) deserialized.get(0);
    AspectValue deserializedAlias = (AspectValue) deserialized.get(1);
    AspectValue deserializedChainedAlias = (AspectValue) deserialized.get(2);
    assertThat(deserializedChainedAlias).isSameInstanceAs(deserializedAlias);
    assertThat(deserializedReal).isInstanceOf(DeserializedSkyValue.class);
    assertThat(deserializedAlias).isInstanceOf(DeserializedSkyValue.class);
    assertThat(deserializedChainedAlias).isInstanceOf(DeserializedSkyValue.class);
    assertThat(AspectValue.isForAliasTarget(deserializedAlias)).isTrue();
    assertThat(AspectValue.isForAliasTarget(deserializedChainedAlias)).isTrue();
    assertThat(deserializedReal.getActions()).hasSize(1);
    assertThat(deserializedAlias.getActions()).isEmpty();
    assertThat(deserializedAlias.getActionsForStarlark())
        .isSameInstanceAs(deserializedReal.getActions());
    assertThat(deserializedAlias.getProviders()).isSameInstanceAs(deserializedReal.getProviders());
    assertThat(deserializedChainedAlias.getActions()).isEmpty();
    assertThat(deserializedChainedAlias.getActionsForStarlark())
        .isSameInstanceAs(deserializedReal.getActions());
    assertThat(deserializedChainedAlias.getProviders())
        .isSameInstanceAs(deserializedReal.getProviders());

    var deserializedProviders = deserializedReal.getProviders();
    var deserializedActions = deserializedReal.getActions();
    deserializedReal.clear(/* clearEverything= */ true);
    deserializedAlias.clear(/* clearEverything= */ false);
    assertThat(deserializedReal.isCleared()).isTrue();
    assertThat(deserializedAlias.isCleared()).isFalse();
    assertThat(deserializedAlias.getProviders()).isSameInstanceAs(deserializedProviders);
    assertThat(deserializedAlias.getActionsForStarlark()).isSameInstanceAs(deserializedActions);

    var expectedProviders = real.getProviders();
    var expectedActions = real.getActions();
    real.clear(/* clearEverything= */ true);
    alias.clear(/* clearEverything= */ false);
    assertThat(real.isCleared()).isTrue();
    assertThat(alias.isCleared()).isFalse();
    assertThat(alias.getProviders()).isSameInstanceAs(expectedProviders);
    assertThat(alias.getActionsForStarlark()).isSameInstanceAs(expectedActions);

    alias.clear(/* clearEverything= */ true);
    assertThat(alias.isCleared()).isTrue();
    assertThrows(NullPointerException.class, alias::getActionsForStarlark);
    assertThrows(NullPointerException.class, alias::getProviders);
  }

  private SkyValue getExistingValue(SkyKey key) {
    try {
      return skyframeExecutor.getEvaluator().getExistingValue(key);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException(e);
    }
  }

  private static AspectKey createKey(
      Label label,
      BuildConfigurationValue baseConfiguration,
      NativeAspectClass aspectClass,
      AspectParameters parameters) {
    return AspectKeyCreator.createAspectKey(
        AspectDescriptor.of(aspectClass, parameters),
        ConfiguredTargetKey.builder().setLabel(label).setConfiguration(baseConfiguration).build());
  }

  private static SkyKey createDerivedKey(
      Label label,
      BuildConfigurationValue baseConfiguration,
      NativeAspectClass aspectClass1,
      AspectParameters parameters1,
      NativeAspectClass aspectClass2,
      AspectParameters parameters2) {
    AspectKey baseKey = createKey(label, baseConfiguration, aspectClass1, parameters1);
    return AspectKeyCreator.createAspectKey(
        AspectDescriptor.of(aspectClass2, parameters2),
        ImmutableList.of(baseKey),
        ConfiguredTargetKey.builder().setLabel(label).setConfiguration(baseConfiguration).build());
  }
}
