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

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Root.RootCodecDependencies;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RemoteAnalysisCacheFactory}. */
@RunWith(JUnit4.class)
public final class RemoteAnalysisCacheFactoryTest {

  private FileSystem fs;

  @Before
  public void setUp() {
    fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  }

  @Test
  public void bazelRootCodecDependenciesRelocateDerivedArtifactRootAcrossExecRoots()
      throws Exception {
    BlazeDirectories writerDirs =
        createDirectories("/writer_ws", "/writer_ob", /* productName= */ "bazel");
    BlazeDirectories readerDirs =
        createDirectories("/reader_ws", "/reader_ob", /* productName= */ "bazel");

    ObjectCodecs writerCodecs = createCodecs(writerDirs);
    ObjectCodecs readerCodecs = createCodecs(readerDirs);

    ArtifactRoot writerBinRoot =
        ArtifactRoot.asDerivedRoot(
            writerDirs.getExecRoot(), RootType.OUTPUT, "bazel-out", "darwin_arm64-fastbuild", "bin");

    ArtifactRoot deserialized =
        (ArtifactRoot) readerCodecs.deserialize(writerCodecs.serialize(writerBinRoot));

    assertThat(deserialized.getRoot().asPath())
        .isEqualTo(readerDirs.getExecRoot().getRelative("bazel-out/darwin_arm64-fastbuild/bin"));
  }

  @Test
  public void blazeRootCodecDependenciesRelocateDerivedArtifactRootAcrossMixedWorkspaceNames()
      throws Exception {
    // Writer workspace basename matches LabelConstants.MAIN_REPO_DIR_NAME so getBlazeExecRoot()
    // coincides with getExecRoot(), while reader has a distinct workspace basename.
    BlazeDirectories writerDirs =
        createDirectories("/writer/_main", "/writer_ob", /* productName= */ "blaze");
    BlazeDirectories readerDirs =
        createDirectories("/reader/other", "/reader_ob", /* productName= */ "blaze");

    ObjectCodecs writerCodecs = createCodecs(writerDirs);
    ObjectCodecs readerCodecs = createCodecs(readerDirs);

    assertThat(
            readerCodecs.deserialize(
                writerCodecs.serialize(Root.fromPath(writerDirs.getWorkspace()))))
        .isEqualTo(Root.fromPath(readerDirs.getWorkspace()));

    ArtifactRoot writerBinRoot =
        ArtifactRoot.asDerivedRoot(
            writerDirs.getExecRoot(), RootType.OUTPUT, "blaze-out", "darwin_arm64-fastbuild", "bin");
    ArtifactRoot deserializedBinRoot =
        (ArtifactRoot) readerCodecs.deserialize(writerCodecs.serialize(writerBinRoot));

    assertThat(deserializedBinRoot.getRoot().asPath())
        .isEqualTo(readerDirs.getExecRoot().getRelative("blaze-out/darwin_arm64-fastbuild/bin"));
  }

  private BlazeDirectories createDirectories(
      String workspacePath, String outputBasePath, String productName) {
    Path workspace = fs.getPath(workspacePath);
    Path outputBase = fs.getPath(outputBasePath);
    return new BlazeDirectories(
        new ServerDirectories(workspace, outputBase, outputBase), workspace, productName);
  }

  private ObjectCodecs createCodecs(BlazeDirectories dirs) {
    return new ObjectCodecs(
        AutoRegistry.get().getBuilder().addReferenceConstant(fs).build(),
        ImmutableClassToInstanceMap.of(
            RootCodecDependencies.class,
            RemoteAnalysisCacheFactory.createRootCodecDependencies(dirs)));
  }
}
