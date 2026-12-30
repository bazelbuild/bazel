// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.cmdline.LabelConstants.MAIN_REPO_DIR_NAME;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FilesetOutputSymlink;
import com.google.devtools.build.lib.actions.StaticInputMetadataProvider;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Unit tests for {@link SymlinkTreeHelper}. */
@RunWith(TestParameterInjector.class)
public final class SymlinkTreeHelperTest {

  private enum TreeType {
    RUNFILES,
    FILESET
  }

  private final SymlinkCountingFileSystem fs = new SymlinkCountingFileSystem(true);
  private final Path execRoot = fs.getPath("/execroot");
  private final ArtifactRoot outputRoot =
      ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "out");

  @Before
  public void setUp() throws Exception {
    outputRoot.getRoot().asPath().createDirectoryAndParents();
  }

  @Test
  public void processFilesetLinks() {
    Artifact target1 = ActionsTestUtil.createArtifact(outputRoot, "target1");
    Artifact target2 = ActionsTestUtil.createArtifact(outputRoot, "target2");
    FileArtifactValue metadata =
        FileArtifactValue.createForNormalFile(new byte[] {1, 2, 3, 4}, null, 10);
    FilesetOutputSymlink link1 =
        new FilesetOutputSymlink(PathFragment.create("from1"), target1, metadata);
    FilesetOutputSymlink link2 =
        new FilesetOutputSymlink(PathFragment.create("from2"), target2, metadata);

    Map<PathFragment, PathFragment> symlinks =
        SymlinkTreeHelper.processFilesetLinks(ImmutableList.of(link1, link2));
    assertThat(symlinks)
        .containsExactly(
            PathFragment.create(MAIN_REPO_DIR_NAME + "/from1"),
            target1.getPath().asFragment(),
            PathFragment.create(MAIN_REPO_DIR_NAME + "/from2"),
            target2.getPath().asFragment());
  }

  @Test
  public void createSymlinks(@TestParameter TreeType treeType, @TestParameter boolean replace)
      throws Exception {
    Path treeRoot = execRoot.getRelative("foo.runfiles");
    Path inputManifestPath = execRoot.getRelative("foo.runfiles_manifest");
    Path outputManifestPath = execRoot.getRelative("foo.runfiles/MANIFEST");
    SymlinkTreeHelper helper =
        new SymlinkTreeHelper(inputManifestPath, outputManifestPath, treeRoot);

    Artifact file = ActionsTestUtil.createArtifact(outputRoot, "file");
    Artifact symlink = ActionsTestUtil.createUnresolvedSymlinkArtifact(outputRoot, "symlink");

    FileSystemUtils.writeContent(file.getPath(), UTF_8, "content");
    FileSystemUtils.ensureSymbolicLink(symlink.getPath(), "/path/to/target");

    Path treeWorkspace = treeRoot.getRelative(MAIN_REPO_DIR_NAME);
    Path treeEmpty = treeWorkspace.getRelative("empty");
    Path treeFile = treeWorkspace.getRelative("file");
    Path treeSymlink = treeWorkspace.getRelative("symlink");
    Path treeMissing = treeWorkspace.getRelative("missing");

    if (replace) {
      treeEmpty.createDirectoryAndParents();
      treeFile.createDirectoryAndParents();
      treeSymlink.createDirectoryAndParents();
      treeMissing.createDirectoryAndParents();
      treeWorkspace.chmod(000);
    }

    switch (treeType) {
      case RUNFILES -> {
        HashMap<PathFragment, Artifact> symlinkMap = new HashMap<>();
        symlinkMap.put(PathFragment.create(MAIN_REPO_DIR_NAME + "/empty"), null);
        symlinkMap.put(PathFragment.create(MAIN_REPO_DIR_NAME + "/file"), file);
        symlinkMap.put(PathFragment.create(MAIN_REPO_DIR_NAME + "/symlink"), symlink);

        helper.createRunfilesSymlinks(symlinkMap, StaticInputMetadataProvider.empty());
      }
      case FILESET -> {
        HashMap<PathFragment, PathFragment> symlinkMap = new HashMap<>();
        symlinkMap.put(PathFragment.create(MAIN_REPO_DIR_NAME + "/empty"), null);
        symlinkMap.put(
            PathFragment.create(MAIN_REPO_DIR_NAME + "/file"), file.getPath().asFragment());
        symlinkMap.put(
            PathFragment.create(MAIN_REPO_DIR_NAME + "/symlink"),
            PathFragment.create("/path/to/target"));

        helper.createFilesetSymlinks(symlinkMap);
      }
    }

    assertThat(treeRoot.isDirectory()).isTrue();
    assertThat(treeWorkspace.isDirectory()).isTrue();
    assertThat(treeEmpty.isFile()).isTrue();
    assertThat(FileSystemUtils.readContent(treeEmpty)).isEmpty();
    assertThat(treeFile.isSymbolicLink()).isTrue();
    assertThat(treeFile.readSymbolicLink()).isEqualTo(file.getPath().asFragment());
    assertThat(treeSymlink.isSymbolicLink()).isTrue();
    assertThat(treeSymlink.readSymbolicLink()).isEqualTo(PathFragment.create("/path/to/target"));
    assertThat(treeMissing.exists()).isFalse();
  }

  @Test
  public void createRunfilesSymlinks_passesTargetType(@TestParameter boolean replace)
      throws Exception {
    Path treeRoot = execRoot.getRelative("foo.runfiles");
    SymlinkTreeHelper helper =
        new SymlinkTreeHelper(
            execRoot.getRelative("foo.runfiles_manifest"),
            treeRoot.getRelative("MANIFEST"),
            treeRoot);

    // None of the targets exist, as if they were all remote.
    ArtifactRoot sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(fs.getPath("/src")));
    Artifact sourceFile = ActionsTestUtil.createArtifact(sourceRoot, "file");
    Artifact sourceDirectory = ActionsTestUtil.createArtifact(sourceRoot, "dir");
    Artifact withoutMetadata = ActionsTestUtil.createArtifact(sourceRoot, "unknown");
    Artifact treeArtifact =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(outputRoot, "tree");
    StaticInputMetadataProvider metadataProvider =
        new StaticInputMetadataProvider(
            ImmutableMap.of(
                sourceFile,
                FileArtifactValue.createForRemoteFile(new byte[] {1, 2, 3, 4}, 10, 1),
                sourceDirectory,
                FileArtifactValue.createForDirectoryWithMtime(1)));

    HashMap<PathFragment, Artifact> symlinkMap = new HashMap<>();
    for (Artifact artifact :
        ImmutableList.of(sourceFile, sourceDirectory, withoutMetadata, treeArtifact)) {
      PathFragment path = PathFragment.create(MAIN_REPO_DIR_NAME).getChild(artifact.getFilename());
      symlinkMap.put(path, artifact);
      if (replace) {
        FileSystemUtils.ensureSymbolicLink(treeRoot.getRelative(path), "/path/to/old/target");
      }
    }
    fs.targetTypes.clear();
    helper.createRunfilesSymlinks(symlinkMap, metadataProvider);

    assertThat(fs.targetTypes)
        .containsExactly(
            sourceFile.getPath().asFragment(), SymlinkTargetType.FILE,
            sourceDirectory.getPath().asFragment(), SymlinkTargetType.DIRECTORY,
            withoutMetadata.getPath().asFragment(), SymlinkTargetType.UNSPECIFIED,
            treeArtifact.getPath().asFragment(), SymlinkTargetType.DIRECTORY);
  }

  /** An in-memory file system that records symlink creations and may claim not to support them. */
  private static final class SymlinkCountingFileSystem extends InMemoryFileSystem {
    private final boolean supportsSymlinks;
    private final AtomicInteger symlinksCreated = new AtomicInteger();
    private final Map<PathFragment, SymlinkTargetType> targetTypes = new HashMap<>();

    SymlinkCountingFileSystem(boolean supportsSymlinks) {
      super(DigestHashFunction.SHA256);
      this.supportsSymlinks = supportsSymlinks;
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return supportsSymlinks;
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      symlinksCreated.incrementAndGet();
      targetTypes.put(targetFragment, type);
      super.createSymbolicLink(linkPath, targetFragment, type);
    }
  }

  @Test
  public void createSymlinks_existingFileSymlink(@TestParameter boolean supportsSymlinks)
      throws Exception {
    SymlinkCountingFileSystem fs = new SymlinkCountingFileSystem(supportsSymlinks);
    Path execRoot = fs.getPath("/execroot");
    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "out");
    outputRoot.getRoot().asPath().createDirectoryAndParents();
    Path treeRoot = execRoot.getRelative("foo.runfiles");
    Path inputManifestPath = execRoot.getRelative("foo.runfiles_manifest");
    Path outputManifestPath = execRoot.getRelative("foo.runfiles/MANIFEST");
    SymlinkTreeHelper helper =
        new SymlinkTreeHelper(inputManifestPath, outputManifestPath, treeRoot);
    assertThat(helper.requiresExistingFileTargets()).isEqualTo(!supportsSymlinks);

    Artifact file = ActionsTestUtil.createArtifact(outputRoot, "file");
    FileSystemUtils.writeContent(file.getPath(), UTF_8, "content");
    Path treeFile = treeRoot.getRelative(MAIN_REPO_DIR_NAME + "/file");
    // Simulate a link that was created by a previous build (e.g. a junction to the file created
    // while it didn't exist yet).
    FileSystemUtils.ensureSymbolicLink(treeFile, file.getPath().asFragment());
    fs.symlinksCreated.set(0);

    HashMap<PathFragment, Artifact> symlinkMap = new HashMap<>();
    symlinkMap.put(PathFragment.create(MAIN_REPO_DIR_NAME + "/file"), file);
    helper.createRunfilesSymlinks(symlinkMap, StaticInputMetadataProvider.empty());

    assertThat(treeFile.readSymbolicLink()).isEqualTo(file.getPath().asFragment());
    // With native symlink support, the existing link is kept as-is. Without it, it must be
    // recreated so that the file system can replace it with a copy of the now existing file.
    assertThat(fs.symlinksCreated.get()).isEqualTo(supportsSymlinks ? 0 : 1);
  }

  @Test
  public void filesetChildReplacesConflictingParentLink(
      @TestParameter boolean existing,
      @TestParameter boolean parentFirst,
      @TestParameter boolean directoryTarget)
      throws Exception {
    Path root = execRoot.getRelative("prefix.runfiles");
    Path target = execRoot.getChild("target");
    Path preserved = directoryTarget ? target.getChild("preserved") : target;
    if (directoryTarget) {
      target.createDirectory();
    }
    FileSystemUtils.writeContent(preserved, UTF_8, "preserved");
    if (existing) {
      root.createDirectoryAndParents();
      root.getChild("parent").createSymbolicLink(target.asFragment());
    }
    var helper =
        new SymlinkTreeHelper(execRoot.getChild("manifest"), root.getChild("MANIFEST"), root);
    Map<PathFragment, PathFragment> links = new LinkedHashMap<>();
    if (parentFirst) {
      links.put(PathFragment.create("parent"), target.asFragment());
    }
    links.put(PathFragment.create("parent/child"), preserved.asFragment());
    if (!parentFirst) {
      links.put(PathFragment.create("parent"), target.asFragment());
    }
    fs.symlinksCreated.set(0);
    helper.createFilesetSymlinks(links);

    assertThat(root.getChild("parent").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(root.getRelative("parent/child").readSymbolicLink())
        .isEqualTo(preserved.asFragment());
    assertThat(FileSystemUtils.readContent(preserved, UTF_8)).isEqualTo("preserved");
    assertThat(fs.symlinksCreated.get()).isEqualTo(1);

    fs.symlinksCreated.set(0);
    helper.createFilesetSymlinks(links);
    assertThat(fs.symlinksCreated.get()).isEqualTo(0);
    assertThat(FileSystemUtils.readContent(preserved, UTF_8)).isEqualTo("preserved");
  }

  @Test
  public void replacesRunfilesRootSymlinkWithoutModifyingTarget() throws Exception {
    Path root = execRoot.getRelative("prefix.runfiles");
    Path target = execRoot.getChild("target");
    target.createDirectory();
    Path preserved = target.getChild("preserved");
    FileSystemUtils.writeContent(preserved, UTF_8, "preserved");
    root.createSymbolicLink(target.asFragment());
    var helper =
        new SymlinkTreeHelper(execRoot.getChild("manifest"), root.getChild("MANIFEST"), root);
    helper.createFilesetSymlinks(Map.of(PathFragment.create("link"), preserved.asFragment()));

    assertThat(root.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(root.getChild("link").readSymbolicLink()).isEqualTo(preserved.asFragment());
    assertThat(FileSystemUtils.readContent(preserved, UTF_8)).isEqualTo("preserved");
    assertThat(target.getChild("link").exists(Symlinks.NOFOLLOW)).isFalse();
  }
}
