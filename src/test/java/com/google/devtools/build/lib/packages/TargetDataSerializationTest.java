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

package com.google.devtools.build.lib.packages;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.packages.util.TargetDataSubject.assertThat;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.devtools.build.lib.packages.util.PackageLoadingTestCase;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint;
import com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping;
import com.google.protobuf.ByteString;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/// Tests value-sharing serialization of [TargetData] representations.
// @RunWith is required for discovery by Bazel's AllTests / TestSuiteBuilder.isJunit4Test.
@RunWith(TestParameterInjector.class)
public final class TargetDataSerializationTest extends PackageLoadingTestCase {

  private Package pkg;

  @Before
  public void setUpPackage() throws Exception {
    scratch.file(
        "pkg/defs.bzl",
        """
        def _impl(ctx):
            pass

        my_rule = rule(implementation = _impl)
        """);
    scratch.file(
        "pkg/BUILD",
        """
        load(":defs.bzl", "my_rule")

        my_rule(name = "starlark_rule", tags = ["a", "b"])

        genrule(
            name = "gen",
            srcs = ["in.txt"],
            outs = ["out.txt"],
            cmd = "touch $@",
        )

        package_group(
            name = "pg",
            packages = ["//pkg/..."],
        )

        environment(name = "env")

        environment_group(
            name = "eg",
            defaults = [":env"],
            environments = [":env"],
        )
        """);
    pkg = getPackage("pkg");
    assertNoEvents();
  }

  @Test
  public void allTargetDataSubclasses_useValueSharingInAnalysisCaching(
      @TestParameter({"starlark_rule", "gen", "in.txt", "out.txt", "pg", "eg"}) String targetName)
      throws Exception {
    ObjectCodecs codecs = createAnalysisCachingCodecs();
    ObjectCodecs inlineCodecs = createInlineCodecs();
    var store = new InMemoryFingerprintValueStore();
    FingerprintValueService writer = FingerprintValueService.createForTesting(store);
    FingerprintValueService reader = FingerprintValueService.createForTesting(store);

    Target target = pkg.getTarget(targetName);
    TargetData firstData = target.reduceForSerialization();
    ByteString inlineBytes = inlineCodecs.serializeMemoized(firstData);

    ByteString firstBytes = RoundTripping.toBytesMemoizedAndBlocking(codecs, writer, firstData);
    int storeSizeAfterFirst = store.fingerprintToContents.size();
    PackedFingerprint fingerprint = writer.getCachedFingerprintForTesting(firstData);
    assertThat(fingerprint).isNotNull();
    assertThat(store.fingerprintToContents).containsKey(ByteString.copyFrom(fingerprint.toBytes()));
    // Codec tag + 16-byte shared-value fingerprint + trailing memo backreference ID.
    assertThat(firstBytes.size()).isAtMost(20);
    assertThat(firstBytes.size()).isLessThan(inlineBytes.size());

    // Re-serializing a freshly reduced copy must emit the same pointer and add no new entries.
    ByteString secondBytes =
        RoundTripping.toBytesMemoizedAndBlocking(codecs, writer, target.reduceForSerialization());
    assertThat(secondBytes).isEqualTo(firstBytes);
    assertThat(store.fingerprintToContents).hasSize(storeSizeAfterFirst);

    TargetData deserialized =
        (TargetData) codecs.deserializeMemoizedAndBlocking(reader, firstBytes);
    assertTargetDataMatches(target, deserialized);
    assertThat(codecs.deserializeMemoizedAndBlocking(reader, firstBytes))
        .isSameInstanceAs(deserialized);
  }

  @Test
  public void outputFileData_reusesGeneratingRuleDataSharedEntry() throws Exception {
    ObjectCodecs codecs = createAnalysisCachingCodecs();
    var store = new InMemoryFingerprintValueStore();
    FingerprintValueService writer = FingerprintValueService.createForTesting(store);

    TargetData genData = pkg.getTarget("gen").reduceForSerialization();
    var unusedGenBytes = RoundTripping.toBytesMemoizedAndBlocking(codecs, writer, genData);
    int storeSizeAfterGen = store.fingerprintToContents.size();

    TargetData outData = pkg.getTarget("out.txt").reduceForSerialization();
    var unusedOutBytes = RoundTripping.toBytesMemoizedAndBlocking(codecs, writer, outData);
    // Only out.txt's own Label and OutputFileData entries are added; RuleData is reused.
    assertThat(store.fingerprintToContents).hasSize(storeSizeAfterGen + 2);
  }

  @Test
  public void allTargetDataSubclasses_roundTripWithoutValueSharing(
      @TestParameter({"starlark_rule", "gen", "in.txt", "out.txt", "pg", "eg"}) String targetName)
      throws Exception {
    ObjectCodecs codecs = createInlineCodecs();
    Target target = pkg.getTarget(targetName);
    TargetData data = target.reduceForSerialization();

    TargetData deserialized =
        (TargetData) codecs.deserializeMemoized(codecs.serializeMemoized(data));

    assertTargetDataMatches(target, deserialized);
  }

  private ObjectCodecs createAnalysisCachingCodecs() {
    ObjectCodecRegistry.Builder registryBuilder =
        AutoRegistry.get().getBuilder().addReferenceConstant(fileSystem);
    for (ObjectCodec<?> codec : SerializationRegistrySetupHelpers.analysisCachingCodecs()) {
      registryBuilder.add(codec);
    }
    return new ObjectCodecs(
        registryBuilder.build(),
        ImmutableClassToInstanceMap.of(
            RuleClassProvider.class, skyframeExecutor.getRuleClassProviderForTesting()));
  }

  private ObjectCodecs createInlineCodecs() {
    return new ObjectCodecs(
        AutoRegistry.get().getBuilder().addReferenceConstant(fileSystem).build(),
        ImmutableClassToInstanceMap.of(
            RuleClassProvider.class, skyframeExecutor.getRuleClassProviderForTesting()));
  }

  /// Checks fields omitted by [TargetDataSubject#hasSamePropertiesAs] alongside standard fields.
  private static void assertTargetDataMatches(Target expected, TargetData actual) {
    assertThat(expected).hasSamePropertiesAs(actual);
    assertThat(actual.getLocation()).isEqualTo(expected.getLocation());
    assertThat(actual.getRuleTags()).containsExactlyElementsIn(expected.getRuleTags());
    assertThat(actual.getOnlyTagsAttribute()).isEqualTo(expected.getOnlyTagsAttribute());
  }
}
