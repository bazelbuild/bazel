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
package com.google.devtools.build.lib.analysis.test;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.initializeAnalysisCodecRegistryBuilder;
import static com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers.makeReferenceConstants;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.ArtifactSerializationContext;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.PlatformConfigurationProvider;
import com.google.devtools.build.lib.skyframe.serialization.SerializationResult;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Root.RootCodecDependencies;
import com.google.protobuf.ByteString;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Serialization relocation tests for {@link TestTargetExecutionSettings}. */
@RunWith(JUnit4.class)
public final class TestTargetExecutionSettingsSerializationTest extends BuildViewTestCase {

  @Test
  public void runfilesDirRelocatesAcrossDistinctExecRoots() throws Exception {
    scratch.file(
        "tests/BUILD",
        "load('//test_defs:foo_test.bzl', 'foo_test')",
        "foo_test(name = 'sample_test', srcs = ['sample_test.sh'])");
    scratch.file("tests/sample_test.sh", "#!/bin/sh\nexit 0\n");

    ConfiguredTarget testTarget = getConfiguredTarget("//tests:sample_test");
    Artifact testStatus =
        Iterables.getOnlyElement(
            testTarget.getProvider(TestProvider.class).getTestParams().getTestStatusArtifacts());
    TestRunnerAction action = (TestRunnerAction) getGeneratingAction(testStatus);
    TestTargetExecutionSettings original = action.getExecutionSettings();

    Path readerOutputBase = fileSystem.getPath("/reader_output_base");
    BlazeDirectories readerDirectories =
        new BlazeDirectories(
            new ServerDirectories(rootDirectory, readerOutputBase, readerOutputBase),
            rootDirectory,
            analysisMock.getProductName());
    Path writerExecRoot = directories.getExecRoot();
    Path readerExecRoot = readerDirectories.getExecRoot();
    PathFragment expectedRelativeRunfiles = original.getRunfilesDir().relativeTo(writerExecRoot);

    FingerprintValueService fingerprintValueService = FingerprintValueService.createForTesting();
    ObjectCodecs writerCodecs = createCodecs(directories);
    ObjectCodecs readerCodecs = createCodecs(readerDirectories);

    SerializationResult<ByteString> serialized =
        writerCodecs.serializeMemoizedAndBlocking(fingerprintValueService, original);
    serialized.getFutureToBlockWritesOn().get();

    TestTargetExecutionSettings deserialized =
        (TestTargetExecutionSettings)
            readerCodecs.deserializeMemoizedAndBlocking(
                fingerprintValueService, serialized.getObject());

    // Control: executable Artifact relocates to the reader's execRoot via RootCodec / reference
    // constants.
    assertThat(deserialized.getExecutable().getPath())
        .isEqualTo(
            readerExecRoot.getRelative(
                original.getExecutable().getPath().relativeTo(writerExecRoot)));
    // Regression: runfilesDir must relocate to the reader's execRoot rather than retaining the
    // writer's absolute output_base path.
    assertThat(deserialized.getRunfilesDir())
        .isEqualTo(readerExecRoot.getRelative(expectedRelativeRunfiles));
  }

  private ObjectCodecs createCodecs(BlazeDirectories dirs) {
    ObjectCodecRegistry registry =
        initializeAnalysisCodecRegistryBuilder(
                getRuleClassProvider(), makeReferenceConstants(dirs, getRuleClassProvider()))
            .build();
    return new ObjectCodecs(
        registry,
        ImmutableClassToInstanceMap.builder()
            .put(
                ArtifactSerializationContext.class,
                getSkyframeExecutor().getSkyframeBuildView().getArtifactFactory()
                    ::getSourceArtifact)
            .put(
                RootCodecDependencies.class,
                new RootCodecDependencies(
                    ImmutableList.of(
                        Root.fromPath(dirs.getExecRoot()), Root.fromPath(dirs.getWorkspace()))))
            .put(
                BuildOptions.class,
                BuildOptions.getDefaultBuildOptionsForFragments(
                    ImmutableList.of(CoreOptions.class)))
            .put(PlatformConfigurationProvider.class, getPlatformConfigurationProvider())
            .build());
  }
}
