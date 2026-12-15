// Copyright 2026 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.initializeAnalysisCodecRegistryBuilder;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.makeReferenceConstants;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.eventbus.EventBus;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.Artifact.ArtifactSerializationContext;
import com.google.devtools.build.lib.analysis.AnalysisResult;
import com.google.devtools.build.lib.analysis.AspectValue;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.TransitiveDependencyState;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.analysis.util.AnalysisTestCase;
import com.google.devtools.build.lib.analysis.util.TestAspects.FileProviderAspect;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetInterner;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.RuleClassProvider;
import com.google.devtools.build.lib.skyframe.serialization.DeserializedSkyValue;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueCache;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.KeyBytesProvider;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.PlatformConfigurationProvider;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SerializationResult;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatus;
import com.google.devtools.build.lib.skyframe.serialization.analysis.DefaultPlatformConfigurationProvider;
import com.google.devtools.build.lib.skyframe.util.SkyframeExecutorTestUtils;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Root.RootCodecDependencies;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Serialization tests verifying transitive package metadata preservation for {@link
 * RemoteConfiguredTargetValue} and {@link AspectValue} when external repositories are enabled.
 */
@RunWith(JUnit4.class)
public final class RemoteTransitivePackagesSerializationTest extends AnalysisTestCase {

  @Override
  protected boolean allowExternalRepositories() {
    return true;
  }

  @Test
  public void ruleConfiguredTargetValue_preservesUnownedInternedTransitivePackages()
      throws Exception {
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'a', srcs = ['a.txt'])");
    scratch.file("a/a.txt", "a");
    scratch.file(
        "b/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'b', deps = ['//a:a'])");
    scratch.file(
        "c/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'c', srcs = ['c.sh'], deps = ['//b:b'])");
    scratch.file("c/c.sh", "#!/bin/sh\nexit 0\n");

    update("//c:c");
    ConfiguredTarget target = getConfiguredTarget("//c:c");
    BuildConfigurationValue config = getConfiguration(target);
    ConfiguredTargetValue ctValue =
        SkyframeExecutorTestUtils.getExistingConfiguredTargetValue(
            skyframeExecutor, Label.parseCanonical("//c:c"), config);
    NestedSet<Package.Metadata> originalPackages = ctValue.getTransitivePackages();
    assertThat(originalPackages).isNotNull();
    assertThat(originalPackages.getApproxDepth()).isGreaterThan(2);

    FingerprintValueStore store = new InMemoryFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs codecs = createAnalysisCodecs(skyframeExecutor::getExistingPackage);
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(writerFvs, ctValue);
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }

    // Two independent decodes using separate FingerprintValueService instances (empty
    // DeserializationCaches) after clearing the interner must return the same canonical NestedSet.
    NestedSetInterner.clear();
    RemoteConfiguredTargetValue first =
        (RemoteConfiguredTargetValue)
            codecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject());
    RemoteConfiguredTargetValue second =
        (RemoteConfiguredTargetValue)
            codecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject());

    NestedSet<Package.Metadata> deserializedPackages = first.getTransitivePackages();
    assertThat(deserializedPackages).isNotNull();
    assertThat(deserializedPackages.getOwner()).isNull();
    assertThat(deserializedPackages.toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();
    assertThat(second.getTransitivePackages()).isSameInstanceAs(deserializedPackages);

    // Re-serializing a RemoteConfiguredTargetValue exercises the targetData != null branch.
    RemoteConfiguredTargetValue reserialized =
        (RemoteConfiguredTargetValue) roundTripWithAnalysisCodecs(first);
    assertThat(reserialized.getTransitivePackages()).isNotNull();
    assertThat(reserialized.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    // Verify a locally evaluated dependent can feed this sole remote dependency into
    // TransitiveDependencyState without crashing on null or owned-set interning.
    TransitiveDependencyState dependentState =
        new TransitiveDependencyState(/* storeTransitivePackages= */ true, p -> null);
    dependentState.updateTransitivePackages(
        ConfiguredTargetKey.fromConfiguredTarget(first.getConfiguredTarget()),
        deserializedPackages);
    assertThat(dependentState.transitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    // Verify clear(false) and clear(true) independently on separate instances, and that
    // partially cleared tracked values fail fast instead of serializing as untracked.
    first.clear(/* clearEverything= */ false);
    assertThat(first.getTransitivePackages()).isNull();
    assertThat(first.isCleared()).isFalse();
    SerializationException partiallyClearedRemoteEx =
        assertThrows(SerializationException.class, () -> roundTripWithAnalysisCodecs(first));
    assertThat(partiallyClearedRemoteEx).hasCauseThat().isInstanceOf(NullPointerException.class);
    assertThat(partiallyClearedRemoteEx)
        .hasCauseThat()
        .hasMessageThat()
        .contains("partially cleared");

    // Local tracked RuleConfiguredTargetValue also fails fast after clear(false).
    RuleConfiguredTargetValue localTracked =
        new RuleConfiguredTargetValue((RuleConfiguredTarget) target, originalPackages);
    localTracked.clear(/* clearEverything= */ false);
    assertThat(localTracked.getTransitivePackages()).isNull();
    assertThat(localTracked.isCleared()).isFalse();
    SerializationException partiallyClearedLocalEx =
        assertThrows(SerializationException.class, () -> roundTripWithAnalysisCodecs(localTracked));
    assertThat(partiallyClearedLocalEx).hasCauseThat().isInstanceOf(NullPointerException.class);
    assertThat(partiallyClearedLocalEx)
        .hasCauseThat()
        .hasMessageThat()
        .contains("partially cleared");

    second.clear(/* clearEverything= */ true);
    assertThat(second.getTransitivePackages()).isNull();
    assertThat(second.isCleared()).isTrue();
  }

  @Test
  public void nonRuleConfiguredTargetValue_preservesUnownedTransitivePackages() throws Exception {
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'a', srcs = ['a.sh'])");
    scratch.file("a/a.sh", "#!/bin/sh\nexit 0\n");

    update("//a:a");
    ConfiguredTarget sourceTarget = getConfiguredTarget("//a:a.sh");
    ConfiguredTargetValue ctValue =
        SkyframeExecutorTestUtils.getExistingConfiguredTargetValue(
            skyframeExecutor, Label.parseCanonical("//a:a.sh"), getConfiguration(sourceTarget));
    assertThat(ctValue).isInstanceOf(NonRuleConfiguredTargetValue.class);
    NestedSet<Package.Metadata> originalPackages = ctValue.getTransitivePackages();
    assertThat(originalPackages).isNotNull();

    RemoteConfiguredTargetValue remoteValue =
        (RemoteConfiguredTargetValue) roundTripWithAnalysisCodecs(ctValue);
    assertThat(remoteValue.getTransitivePackages()).isNotNull();
    assertThat(remoteValue.getTransitivePackages().getOwner()).isNull();
    assertThat(remoteValue.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    remoteValue.clear(/* clearEverything= */ false);
    SerializationException clearedEx =
        assertThrows(SerializationException.class, () -> roundTripWithAnalysisCodecs(remoteValue));
    assertThat(clearedEx).hasCauseThat().isInstanceOf(NullPointerException.class);
    assertThat(clearedEx).hasCauseThat().hasMessageThat().contains("partially cleared");
  }

  @Test
  public void untrackedConfiguredTargetValues_roundTripWithoutTransitivePackages()
      throws Exception {
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'a', srcs = ['a.sh'])");
    scratch.file("a/a.sh", "#!/bin/sh\nexit 0\n");

    update("//a:a");
    RuleConfiguredTarget ruleTarget = (RuleConfiguredTarget) getConfiguredTarget("//a:a");
    ConfiguredTarget sourceTarget = getConfiguredTarget("//a:a.sh");

    RuleConfiguredTargetValue untrackedRule =
        new RuleConfiguredTargetValue(ruleTarget, /* transitivePackages= */ null);
    RemoteConfiguredTargetValue remoteRule =
        (RemoteConfiguredTargetValue) roundTripWithAnalysisCodecs(untrackedRule);
    assertThat(remoteRule.getTransitivePackages()).isNull();
    assertThat(remoteRule.tracksTransitivePackages()).isFalse();
    assertThat(remoteRule.getClass().getSimpleName()).isEqualTo("RemoteRuleConfiguredTargetValue");
    // Re-serializing an untracked remote value stays untracked.
    RemoteConfiguredTargetValue reserializedRule =
        (RemoteConfiguredTargetValue) roundTripWithAnalysisCodecs(remoteRule);
    assertThat(reserializedRule.getTransitivePackages()).isNull();
    assertThat(reserializedRule.tracksTransitivePackages()).isFalse();

    NonRuleConfiguredTargetValue untrackedNonRule =
        new NonRuleConfiguredTargetValue(sourceTarget, /* transitivePackages= */ null);
    RemoteConfiguredTargetValue remoteNonRule =
        (RemoteConfiguredTargetValue) roundTripWithAnalysisCodecs(untrackedNonRule);
    assertThat(remoteNonRule.getTransitivePackages()).isNull();
    assertThat(remoteNonRule.tracksTransitivePackages()).isFalse();
    assertThat(remoteNonRule.getClass().getSimpleName()).isEqualTo("RemoteConfiguredTargetValue");
  }

  @Test
  public void configuredTargetValue_missingOrInterruptedPackageThrowsSerializationException()
      throws Exception {
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'a', srcs = ['a.sh'])");
    scratch.file("a/a.sh", "#!/bin/sh\nexit 0\n");

    update("//a:a");
    ConfiguredTarget target = getConfiguredTarget("//a:a");
    ConfiguredTargetValue ctValue =
        SkyframeExecutorTestUtils.getExistingConfiguredTargetValue(
            skyframeExecutor, Label.parseCanonical("//a:a"), getConfiguration(target));

    FingerprintValueService fvs = FingerprintValueService.createForTesting();
    ObjectCodecs missingPkgCodecs = createAnalysisCodecs(pkgId -> null);
    SerializationException missingEx =
        assertThrows(
            SerializationException.class,
            () -> missingPkgCodecs.serializeMemoizedAndBlocking(fvs, ctValue));
    assertThat(missingEx).hasMessageThat().contains("//a:a");
    assertThat(missingEx).hasMessageThat().contains("Missing package");

    ObjectCodecs interruptedCodecs =
        createAnalysisCodecs(
            pkgId -> {
              throw new InterruptedException("test interrupt");
            });
    SerializationException interruptedEx =
        assertThrows(
            SerializationException.class,
            () -> interruptedCodecs.serializeMemoizedAndBlocking(fvs, ctValue));
    assertThat(interruptedEx).hasMessageThat().contains("//a:a");
    assertThat(interruptedEx).hasCauseThat().isInstanceOf(InterruptedException.class);
  }

  @Test
  public void aspectValueWithTransitivePackages_sharesImmutableDataAndIsolatesClear()
      throws Exception {
    FileProviderAspect aspect = new FileProviderAspect();
    setRulesAndAspectsAvailableInTests(ImmutableList.of(aspect), ImmutableList.of());
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'a', srcs = ['a.sh'])");
    scratch.file("a/a.sh", "#!/bin/sh\nexit 0\n");

    AnalysisResult analysisResult =
        update(new EventBus(), defaultFlags(), ImmutableList.of(aspect.getName()), "//a:a");
    AspectValue aspectValue =
        (AspectValue) Iterables.getOnlyElement(analysisResult.getAspectsMap().values());
    NestedSet<Package.Metadata> originalPackages = aspectValue.getTransitivePackages();
    assertThat(originalPackages).isNotNull();
    assertThat(originalPackages.toList()).isNotEmpty();

    ObjectCodecs codecs = createAnalysisCodecs(skyframeExecutor::getExistingPackage);
    CountingFingerprintValueStore store = new CountingFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(writerFvs, aspectValue);
    assertThat(serialized.getFutureToBlockWritesOn()).isNotNull();
    serialized.getFutureToBlockWritesOn().get();
    // SharedAspectData is stored via putSharedValue, writing at least one entry into the store.
    assertThat(store.putCount()).isGreaterThan(0);

    // Repeated decodes on the same FingerprintValueService return fresh mutable AspectValue
    // wrappers backed by immutable SharedAspectData so clearing one cannot corrupt another.
    FingerprintValueService sharedReaderFvs = FingerprintValueService.createForTesting(store);
    AspectValue first =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(sharedReaderFvs, serialized.getObject());
    assertThat(store.getCount()).isGreaterThan(0);

    assertThat(first).isInstanceOf(DeserializedSkyValue.class);
    assertThat(first.getKeyForTransitivePackageTracking())
        .isEqualTo(aspectValue.getKeyForTransitivePackageTracking());
    NestedSet<Package.Metadata> deserializedPackages = first.getTransitivePackages();
    assertThat(deserializedPackages).isNotNull();
    assertThat(deserializedPackages.getOwner()).isNull();
    assertThat(deserializedPackages.toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    TransitiveDependencyState dependentState =
        new TransitiveDependencyState(/* storeTransitivePackages= */ true, p -> null);
    dependentState.updateTransitivePackages(
        first.getKeyForTransitivePackageTracking(), deserializedPackages);
    assertThat(dependentState.transitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    // Clearing first must NOT corrupt subsequent decodes from the same FingerprintValueService
    // or after cache eviction (fresh FingerprintValueService sharing only the backing store).
    first.clear(/* clearEverything= */ false);
    assertThat(first.getTransitivePackages()).isNull();
    assertThat(first.isCleared()).isFalse();

    AspectValue second =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(sharedReaderFvs, serialized.getObject());
    assertThat(second).isNotSameInstanceAs(first);
    assertThat(second.getKeyForTransitivePackageTracking())
        .isEqualTo(aspectValue.getKeyForTransitivePackageTracking());
    assertThat(second.getTransitivePackages()).isSameInstanceAs(deserializedPackages);

    AspectValue afterEviction =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject());
    assertThat(afterEviction.getKeyForTransitivePackageTracking())
        .isEqualTo(aspectValue.getKeyForTransitivePackageTracking());
    assertThat(afterEviction.getTransitivePackages()).isSameInstanceAs(deserializedPackages);

    // Under SyncMode.LINKED, clearing a deserialized instance must neither corrupt subsequent
    // reads nor allow re-serializing the cleared instance via a serializationCache hit.
    FingerprintValueService linkedFvs =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);
    SerializationResult<ByteString> linkedSerialized =
        codecs.serializeMemoizedAndBlocking(linkedFvs, aspectValue);
    if (linkedSerialized.getFutureToBlockWritesOn() != null) {
      linkedSerialized.getFutureToBlockWritesOn().get();
    }
    AspectValue linkedFirst =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(linkedFvs, linkedSerialized.getObject());
    linkedFirst.clear(/* clearEverything= */ false);

    AspectValue linkedSecond =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(linkedFvs, linkedSerialized.getObject());
    assertThat(linkedSecond.getKeyForTransitivePackageTracking())
        .isEqualTo(aspectValue.getKeyForTransitivePackageTracking());
    assertThat(linkedSecond.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    SerializationException clearedLinkedEx =
        assertThrows(
            SerializationException.class,
            () -> codecs.serializeMemoizedAndBlocking(linkedFvs, linkedFirst));
    assertThat(clearedLinkedEx).hasCauseThat().isInstanceOf(NullPointerException.class);
    assertThat(clearedLinkedEx).hasCauseThat().hasMessageThat().contains("cleared AspectValue");
  }

  @Test
  public void aspectValueWithTransitivePackagesForAlias_sharesImmutableDataAndPreservesAlias()
      throws Exception {
    FileProviderAspect aspect = new FileProviderAspect();
    setRulesAndAspectsAvailableInTests(ImmutableList.of(aspect), ImmutableList.of());
    scratch.file(
        "a/BUILD",
        "load('//test_defs:foo_binary.bzl', 'foo_binary')",
        "foo_binary(name = 'a', srcs = ['a.sh'])",
        "alias(name = 'a_alias', actual = ':a')");
    scratch.file("a/a.sh", "#!/bin/sh\nexit 0\n");

    AnalysisResult analysisResult =
        update(new EventBus(), defaultFlags(), ImmutableList.of(aspect.getName()), "//a:a_alias");
    AspectValue aspectValue =
        (AspectValue) Iterables.getOnlyElement(analysisResult.getAspectsMap().values());
    assertThat(AspectValue.isForAliasTarget(aspectValue)).isTrue();
    NestedSet<Package.Metadata> originalPackages = aspectValue.getTransitivePackages();
    assertThat(originalPackages).isNotNull();

    ObjectCodecs codecs = createAnalysisCodecs(skyframeExecutor::getExistingPackage);
    CountingFingerprintValueStore store = new CountingFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(writerFvs, aspectValue);
    assertThat(serialized.getFutureToBlockWritesOn()).isNotNull();
    serialized.getFutureToBlockWritesOn().get();
    assertThat(store.putCount()).isGreaterThan(0);

    FingerprintValueService readerFvs = FingerprintValueService.createForTesting(store);
    AspectValue deserialized =
        (AspectValue) codecs.deserializeMemoizedAndBlocking(readerFvs, serialized.getObject());
    assertThat(store.getCount()).isGreaterThan(0);
    assertThat(deserialized).isInstanceOf(DeserializedSkyValue.class);
    assertThat(AspectValue.isForAliasTarget(deserialized)).isTrue();
    assertThat(deserialized.getKeyForTransitivePackageTracking())
        .isEqualTo(aspectValue.getKeyForTransitivePackageTracking());
    assertThat(deserialized.getTransitivePackages()).isNotNull();
    assertThat(deserialized.getTransitivePackages().getOwner()).isNull();
    assertThat(deserialized.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    deserialized.clear(/* clearEverything= */ true);
    AspectValue second =
        (AspectValue) codecs.deserializeMemoizedAndBlocking(readerFvs, serialized.getObject());
    assertThat(second).isNotSameInstanceAs(deserialized);
    assertThat(AspectValue.isForAliasTarget(second)).isTrue();
    assertThat(second.isCleared()).isFalse();
    assertThat(second.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();

    AspectValue afterEviction =
        (AspectValue)
            codecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject());
    assertThat(AspectValue.isForAliasTarget(afterEviction)).isTrue();
    assertThat(afterEviction.getTransitivePackages().toList())
        .containsExactlyElementsIn(originalPackages.toList())
        .inOrder();
  }

  private static final class CountingFingerprintValueStore implements FingerprintValueStore {
    private final InMemoryFingerprintValueStore delegate = new InMemoryFingerprintValueStore();
    private final AtomicInteger puts = new AtomicInteger();
    private final AtomicInteger gets = new AtomicInteger();

    @Override
    public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
      puts.incrementAndGet();
      return delegate.put(fingerprint, serializedBytes);
    }

    @Override
    public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
      gets.incrementAndGet();
      return delegate.get(fingerprint);
    }

    private int putCount() {
      return puts.get();
    }

    private int getCount() {
      return gets.get();
    }
  }

  private ObjectCodecRegistry createAnalysisRegistry() {
    return initializeAnalysisCodecRegistryBuilder(
            ruleClassProvider, makeReferenceConstants(directories, ruleClassProvider))
        .build();
  }

  private ObjectCodecs createAnalysisCodecs(PrerequisitePackageFunction pkgFunction)
      throws InterruptedException {
    BuildOptions targetOptions = getTargetConfiguration().getOptions();
    BuildOptions execOptions = getExecConfiguration().getOptions();
    Label topLevelPlatform = targetOptions.get(PlatformOptions.class).computeTargetPlatform();
    return new ObjectCodecs(
        createAnalysisRegistry(),
        ImmutableClassToInstanceMap.builder()
            .put(
                ArtifactSerializationContext.class,
                skyframeExecutor.getSkyframeBuildView().getArtifactFactory()::getSourceArtifact)
            .put(RuleClassProvider.class, ruleClassProvider)
            .put(
                RootCodecDependencies.class,
                new RootCodecDependencies(
                    ImmutableList.of(
                        Root.fromPath(directories.getWorkspace()),
                        Root.fromPath(directories.getExecRoot()))))
            .put(PrerequisitePackageFunction.class, pkgFunction)
            .put(BuildOptions.class, targetOptions)
            .put(
                PlatformConfigurationProvider.class,
                new DefaultPlatformConfigurationProvider(
                    topLevelPlatform, targetOptions, execOptions))
            .build());
  }

  private Object roundTripWithAnalysisCodecs(Object subject) throws Exception {
    ObjectCodecs codecs = createAnalysisCodecs(skyframeExecutor::getExistingPackage);
    FingerprintValueService fingerprintValueService = FingerprintValueService.createForTesting();
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(fingerprintValueService, subject);
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }
    return codecs.deserializeMemoizedAndBlocking(fingerprintValueService, serialized.getObject());
  }
}
