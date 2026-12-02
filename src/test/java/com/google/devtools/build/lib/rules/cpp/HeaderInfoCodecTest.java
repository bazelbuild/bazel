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

package com.google.devtools.build.lib.rules.cpp;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.rules.cpp.HeaderInfoCodec.headerInfoCodec;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.ArtifactSerializationContext;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.analysis.RuleContext;
import com.google.devtools.build.lib.analysis.config.BuildOptions.MapBackedChecksumCache;
import com.google.devtools.build.lib.analysis.config.BuildOptions.OptionsChecksumCache;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.rules.cpp.CcCompilationContext.HeaderInfo;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.AsyncObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.errorprone.annotations.Keep;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.HashSet;
import java.util.Random;
import net.starlark.java.eval.SymbolGenerator;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestName;
import org.junit.runner.RunWith;

@RunWith(TestParameterInjector.class)
public final class HeaderInfoCodecTest extends BuildViewTestCase {
  @Rule public TestName name = new TestName();

  @TestParameter private boolean exerciseDeserialization;

  private final SymbolGenerator<?> symbolGenerator = SymbolGenerator.create("test");

  private Random rng;

  private ObjectCodecs objectCodecs;

  // The following three fields are all needed to generate fake `DerivedArtifacts`.
  private RuleContext placeholderRuleContext;
  private ConfiguredTargetKey placeholderOwner;
  private ActionLookupData placeholderLookupData;

  @Before
  public void setup() throws Exception {
    // Seeds the random number generator deterministically while making it vary between test runs.
    this.rng = new Random(name.getMethodName().hashCode());

    this.objectCodecs =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .addReferenceConstants(
                    SerializationRegistrySetupHelpers.makeReferenceConstants(
                        skyframeExecutor.getBlazeDirectoriesForTesting(),
                        skyframeExecutor.getRuleClassProviderForTesting()))
                .build(),
            ImmutableClassToInstanceMap.builder()
                .put(
                    ArtifactSerializationContext.class,
                    view.getArtifactFactory()::getSourceArtifact)
                .put(Root.RootCodecDependencies.class, new Root.RootCodecDependencies())
                .put(OptionsChecksumCache.class, new MapBackedChecksumCache())
                .build());

    this.placeholderOwner =
        ConfiguredTargetKey.builder()
            .setLabel(Label.parseCanonical("//hello:hello"))
            .setConfiguration(getTargetConfiguration())
            .build();
    this.placeholderLookupData = ActionLookupData.create(placeholderOwner, /* actionIndex= */ 0);
    this.placeholderRuleContext =
        getRuleContext(
            scratchConfiguredTarget(
                "placeholderRuleContext",
                "placeholderRuleContext",
                "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
                "cc_library(name = 'placeholderRuleContext')"));
  }

  @Test
  public void simpleRoundTrip_succeeds() throws Exception {
    initializeTester(
            createRandomHeaderInfo(/* deps= */ ImmutableList.of()),
            (original, deserialized) -> {
              if (exerciseDeserialization) {
                assertEquals(original, deserialized);
                // Sanity checks that the `exerciseDeserialization` flag works.
                assertThat(original).isNotSameInstanceAs(deserialized);
              } else {
                assertThat(original).isSameInstanceAs(deserialized);
              }
            })
        .runTests();
  }

  @Test
  public void repeatedDeps_areMemoized() throws Exception {
    HeaderInfo leaf = createRandomHeaderInfo(/* deps= */ ImmutableList.of());
    HeaderInfo root = createRandomHeaderInfo(/* deps= */ ImmutableList.of(leaf, leaf));
    initializeTester(
            root,
            (original, deserialized) -> {
              assertEquals(original, deserialized);
              assertThat(deserialized.deps.get(0)).isSameInstanceAs(deserialized.deps.get(1));
            })
        .runTests();
  }

  @Test
  public void serializingDiamond_memoizesLeaf() throws Exception {
    HeaderInfo leaf = createRandomHeaderInfo(/* deps= */ ImmutableList.of());
    HeaderInfo branchA = createRandomHeaderInfo(/* deps= */ ImmutableList.of(leaf));
    HeaderInfo branchB = createRandomHeaderInfo(/* deps= */ ImmutableList.of(leaf));
    HeaderInfo root = createRandomHeaderInfo(/* deps= */ ImmutableList.of(branchA, branchB));

    initializeTester(
            root,
            (original, deserialized) -> {
              assertEquals(original, deserialized);
              assertThat(deserialized.deps.get(0).deps.get(0))
                  .isSameInstanceAs(deserialized.deps.get(1).deps.get(0));
            })
        .runTests();
  }

  private SerializationTester initializeTester(
      HeaderInfo info, SerializationTester.VerificationFunction<HeaderInfo> tester) {
    return new SerializationTester(new Wrapper(info))
        .setObjectCodecs(objectCodecs)
        .makeMemoizingAndAllowFutureBlocking(/* allowFutureBlocking= */ true)
        .setExerciseDeserializationInKeyValueStore(exerciseDeserialization)
        .<Wrapper>setVerificationFunction(
            // VerificationFunction that unwraps Wrapper and delegates to `tester`.
            (wrappedOriginal, wrappedDeserialized) ->
                tester.verifyDeserialized(
                    wrappedOriginal.headerInfo, wrappedDeserialized.headerInfo));
  }

  private static class Wrapper {
    private HeaderInfo headerInfo;

    private Wrapper() {}

    private Wrapper(HeaderInfo headerInfo) {
      this.headerInfo = headerInfo;
    }

    private static void setHeaderInfo(Wrapper wrapper, Object obj) {
      wrapper.headerInfo = (HeaderInfo) obj;
    }
  }

  @Keep // used reflectively
  private static class WrapperCodec extends AsyncObjectCodec<Wrapper> {
    @Override
    public Class<Wrapper> getEncodedClass() {
      return Wrapper.class;
    }

    @Override
    public void serialize(SerializationContext context, Wrapper wrapper, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      context.putSharedValue(
          wrapper.headerInfo, /* distinguisher= */ null, headerInfoCodec(), codedOut);
    }

    @Override
    public Wrapper deserializeAsync(AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      Wrapper value = new Wrapper();
      context.registerInitialValue(value);
      context.getSharedValue(
          codedIn, /* distinguisher= */ null, headerInfoCodec(), value, Wrapper::setHeaderInfo);
      return value;
    }
  }

  private HeaderInfo createRandomHeaderInfo(ImmutableList<HeaderInfo> deps) {
    return new HeaderInfo(
        symbolGenerator.generate(),
        generateDerivedArtifact(),
        generateDerivedArtifact(),
        generateRandomArtifactList(),
        generateRandomArtifactList(),
        generateRandomArtifactList(),
        generateRandomArtifactList(),
        generateDerivedArtifact(),
        generateDerivedArtifact(),
        deps);
  }

  private static final int MAX_ARTIFACTS_LIST_SIZE = 10;

  private ImmutableList<Artifact> generateRandomArtifactList() {
    int length = rng.nextInt(MAX_ARTIFACTS_LIST_SIZE);
    var list = ImmutableList.<Artifact>builderWithExpectedSize(length);
    for (int i = 0; i < length; i++) {
      list.add(generateSourceArtifact());
    }
    return list.build();
  }

  private DerivedArtifact generateDerivedArtifact() {
    var artifact =
        view.getArtifactFactory()
            .getDerivedArtifact(
                PathFragment.create(getRandomUniquePathString()),
                placeholderRuleContext.getBinDirectory(),
                placeholderOwner);
    artifact.setGeneratingActionKey(placeholderLookupData);
    return artifact;
  }

  private Artifact generateSourceArtifact() {
    return getSourceArtifact(getRandomUniquePathString());
  }

  private static final String LEGAL_PATH_CHARACTERS =
      "0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  private static final int PATH_LENGTH = 10;

  private final HashSet<String> alreadyGeneratedPaths = new HashSet<>();

  private String getRandomUniquePathString() {
    while (true) {
      StringBuilder buf = new StringBuilder();
      for (int i = 0; i < PATH_LENGTH; i++) {
        buf.append(LEGAL_PATH_CHARACTERS.charAt(rng.nextInt(LEGAL_PATH_CHARACTERS.length())));
      }
      String generated = buf.toString();
      if (alreadyGeneratedPaths.add(generated)) {
        return generated;
      }
    }
  }

  @SuppressWarnings("ReferenceEquality")
  private static void assertEquals(HeaderInfo h1, HeaderInfo h2) {
    // This method has theoretically exponential complexity and is only suitable for testing.

    if (h1 == h2) {
      return;
    }

    assertThat(h1.identityToken).isEqualTo(h2.identityToken);
    assertThat(h1.headerModule).isEqualTo(h2.headerModule);
    assertThat(h1.picHeaderModule).isEqualTo(h2.picHeaderModule);
    assertThat(h1.modularPublicHeaders).isEqualTo(h2.modularPublicHeaders);
    assertThat(h1.modularPrivateHeaders).isEqualTo(h2.modularPrivateHeaders);
    assertThat(h1.textualHeaders).isEqualTo(h2.textualHeaders);
    assertThat(h1.separateModuleHeaders).isEqualTo(h2.separateModuleHeaders);
    assertThat(h1.separateModule).isEqualTo(h2.separateModule);
    assertThat(h1.separatePicModule).isEqualTo(h2.separatePicModule);

    assertThat(h1.deps).hasSize(h2.deps.size());
    for (int i = 0; i < h1.deps.size(); i++) {
      assertEquals(h1.deps.get(i), h2.deps.get(i));
    }
  }
}
