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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for external repository root wiring in {@link RemoteAnalysisCacheFactory}. */
@RunWith(JUnit4.class)
public final class RemoteAnalysisCacheFactoryExternalRootTest extends BuildViewTestCase {

  @Test
  public void bazelFactoryRelocatesExternalRepoArtifactRootAcrossOutputBases() throws Exception {
    BlazeDirectories writerDirs =
        createDirectories("/writer_ws", "/writer_ob", /* productName= */ "bazel");
    BlazeDirectories readerDirs =
        createDirectories("/reader_ws", "/reader_ob", /* productName= */ "bazel");

    ObjectCodecs writerCodecs = createCodecs(writerDirs);
    ObjectCodecs readerCodecs = createCodecs(readerDirs);

    ArtifactRoot writerExternalRoot =
        ArtifactRoot.asExternalSourceRoot(
            Root.fromPath(writerDirs.getOutputBase().getRelative("external/rules_cc+")));

    ArtifactRoot deserialized =
        (ArtifactRoot) readerCodecs.deserialize(writerCodecs.serialize(writerExternalRoot));

    assertThat(deserialized.getRoot().asPath())
        .isEqualTo(readerDirs.getOutputBase().getRelative("external/rules_cc+"));
  }

  @Test
  public void blazeFactoryDoesNotRelocateExternalRepoRoots() throws Exception {
    BlazeDirectories writerDirs =
        createDirectories("/writer_ws", "/writer_ob", /* productName= */ "blaze");
    BlazeDirectories readerDirs =
        createDirectories("/reader_ws", "/reader_ob", /* productName= */ "blaze");

    ObjectCodecs writerCodecs = createCodecs(writerDirs);
    ObjectCodecs readerCodecs = createCodecs(readerDirs);

    Root writerExternalRoot =
        Root.fromPath(writerDirs.getOutputBase().getRelative("external/rules_cc+"));
    Root deserialized = (Root) readerCodecs.deserialize(writerCodecs.serialize(writerExternalRoot));

    assertThat(deserialized).isEqualTo(writerExternalRoot);
  }

  private BlazeDirectories createDirectories(
      String workspacePath, String outputBasePath, String productName) {
    Path workspace = fileSystem.getPath(workspacePath);
    Path outputBase = fileSystem.getPath(outputBasePath);
    return new BlazeDirectories(
        new ServerDirectories(workspace, outputBase, outputBase), workspace, productName);
  }

  private ObjectCodecs createCodecs(BlazeDirectories dirs) {
    ObjectCodecRegistry registry =
        AutoRegistry.get().getBuilder().addReferenceConstant(fileSystem).build();
    return RemoteAnalysisCacheFactory.initAnalysisObjectCodecs(
        registry,
        getRuleClassProvider(),
        getSkyframeExecutor(),
        dirs,
        BuildOptions.getDefaultBuildOptionsForFragments(ImmutableList.of(CoreOptions.class)),
        new SettablePlatformConfigurationProvider());
  }
}
