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

package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.stream.Collectors.joining;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.RunfilesTreeInUseEvent;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue.RunfileSymlinksMode;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.util.TreeMap;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Unit tests for {@link RunfilesTreeUpdater}, in particular for trees with copies in place of
 * symlinks, as created on Windows without {@code --windows_enable_symlinks}.
 */
@RunWith(JUnit4.class)
public final class RunfilesTreeUpdaterTest {

  /**
   * Emulates symlinks like {@code WindowsFileSystem} does without {@code --windows_enable_symlinks}
   * if enabled: files are copied and everything else gets a junction, for which a regular symlink
   * stands in.
   */
  private static class EmulatedSymlinksFileSystem extends InMemoryFileSystem {
    private boolean emulateSymlinks = false;

    /** A path that can't be deleted because it is in use. */
    @Nullable private PathFragment inUse;

    /** Whether files can't be copied because the disk is full. */
    private boolean diskFull = false;

    EmulatedSymlinksFileSystem() {
      super(new JavaClock(), DigestHashFunction.SHA256);
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return !emulateSymlinks;
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      if (diskFull) {
        throw new IOException(linkPath + " (No space left on device)");
      }
      Path target = getPath(linkPath.getParentDirectory().getRelative(targetFragment));
      if (emulateSymlinks && target.isFile()) {
        FileSystemUtils.copyFile(target, getPath(linkPath));
      } else {
        super.createSymbolicLink(linkPath, targetFragment, type);
      }
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      if (path.equals(inUse)) {
        // The same exception as on Windows.
        throw new IOException(
            path + " (Permission denied)", new AccessDeniedException(path.getPathString()));
      }
      return super.delete(path);
    }
  }

  /** Whether an event makes the path in use deletable, as when an idle worker is destroyed. */
  private boolean releaseOnEvent;

  private RunfileSymlinksMode symlinksMode = RunfileSymlinksMode.CREATE;

  private final EmulatedSymlinksFileSystem fs = new EmulatedSymlinksFileSystem();
  private final Path execRoot = fs.getPath("/execroot");
  private final ArtifactRoot outputRoot =
      ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "out");
  private final Path runfilesDir = execRoot.getRelative("out/tool.runfiles");
  private final Path manifest = runfilesDir.getChild("MANIFEST");

  /** Shows that the tree is as SymlinkTreeAction left it. */
  private final Path treeStamp = execRoot.getRelative("out/tool.runfiles_stamp");

  private final TreeMap<PathFragment, Artifact> mapping = new TreeMap<>();
  private final StoredEventHandler eventHandler =
      new StoredEventHandler() {
        @Override
        public synchronized void post(Postable post) {
          super.post(post);
          if (releaseOnEvent) {
            fs.inUse = null;
          }
        }
      };

  @Before
  public void setUp() throws Exception {
    outputRoot.getRoot().asPath().createDirectoryAndParents();
  }

  @After
  public void tearDown() {
    DigestUtils.configureCache(0);
  }

  @Test
  public void copies_unchangedTree_isNotTouched() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "content");
    addArtifact("dir").getPath().createDirectory();
    addArtifact("missing");
    addEmptyFile("empty");
    updateRunfiles();
    ImmutableMap<Path, Long> before = getNodeIds();
    assertThat(before).hasSize(6);
    assertThat(manifest.isFile(Symlinks.NOFOLLOW)).isTrue();

    updateRunfiles();

    assertThat(getNodeIds()).isEqualTo(before);
  }

  @Test
  public void copies_unchangedTree_isOnlyReadOnce() throws Exception {
    fs.emulateSymlinks = true;
    DigestUtils.configureCache(100);
    Artifact file = addFile("file", "content");
    // The digest is known from the execution of the action that created the file.
    var unused = DigestUtils.manuallyComputeDigest(file.getExecPath(), file.getPath(), null);
    assertThat(DigestUtils.getCacheStats().missCount()).isEqualTo(1);
    updateRunfiles();
    assertThat(DigestUtils.getCacheStats().missCount()).isEqualTo(1);

    updateRunfiles();

    // The copy, the output manifest and the input manifest.
    assertThat(DigestUtils.getCacheStats().missCount()).isEqualTo(1 + 3);

    updateRunfiles();

    assertThat(DigestUtils.getCacheStats().missCount()).isEqualTo(1 + 3);
  }

  @Test
  public void copies_editThatKeepsSizeAndModificationTime_isCopied() throws Exception {
    fs.emulateSymlinks = true;
    Artifact edited = addFile("edited", "old");
    addFile("unchanged", "content");
    updateRunfiles();
    ImmutableMap<Path, Long> before = getNodeIds();
    long mtime = edited.getPath().getLastModifiedTimeNanos();

    writeFile(edited, "new");
    edited.getPath().setLastModifiedTimeNanos(mtime);
    updateRunfiles();

    assertCopy("edited", "new");
    assertCopy("unchanged", "content");
    ImmutableMap<Path, Long> after = getNodeIds();
    assertThat(after.get(runfile("edited"))).isNotEqualTo(before.get(runfile("edited")));
    assertThat(after.get(runfile("unchanged"))).isEqualTo(before.get(runfile("unchanged")));
    assertThat(after.get(manifest)).isEqualTo(before.get(manifest));
  }

  @Test
  public void copies_modifiedCopy_isReplaced() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "content");
    updateRunfiles();

    FileSystemUtils.writeContent(runfile("file"), UTF_8, "CONTENT");
    updateRunfiles();

    assertCopy("file", "content");
  }

  @Test
  public void copies_changedTargetPath_isCopied() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "old");
    updateRunfiles();

    Artifact other = ActionsTestUtil.createArtifact(outputRoot, "other");
    writeFile(other, "new");
    mapping.put(PathFragment.create("_main/file"), other);
    updateRunfiles();

    assertCopy("file", "new");
    assertThat(FileSystemUtils.readContent(manifest, UTF_8)).contains("/other\n");
  }

  @Test
  public void copies_fileThatIsNowExpectedToBeEmpty_isReplaced() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "content");
    updateRunfiles();

    addEmptyFile("file");
    updateRunfiles();

    assertCopy("file", "");
  }

  @Test
  public void copies_junctionToFileThatWasMissing_isReplaced() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addArtifact("file");
    updateRunfiles();
    assertThat(runfile("file").isSymbolicLink()).isTrue();

    writeFile(file, "content");
    updateRunfiles();

    assertCopy("file", "content");
  }

  @Test
  public void copies_outdatedCopyInUse_isReplacedAfterRelease() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addFile("file", "old");
    updateRunfiles();
    writeFile(file, "new");
    fs.inUse = runfile("file").asFragment();
    releaseOnEvent = true;

    updateRunfiles();

    assertCopy("file", "new");
    assertThat(eventHandler.getPosts())
        .containsExactly(new RunfilesTreeInUseEvent(runfilesDir.relativeTo(execRoot)));
  }

  @Test
  public void copies_outdatedCopyStillInUse_fails() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addFile("file", "old");
    updateRunfiles();
    writeFile(file, "new");
    fs.inUse = runfile("file").asFragment();

    ExecException e = assertThrows(ExecException.class, this::updateRunfiles);

    assertThat(e).hasCauseThat().hasMessageThat().contains("file (Permission denied)");
    assertThat(e.getSuppressed()).hasLength(1);
    assertThat(e.getSuppressed()[0])
        .hasCauseThat()
        .hasMessageThat()
        .contains("file (Permission denied)");
    assertThat(eventHandler.getPosts()).hasSize(1);
    // The next update must not trust the tree.
    fs.inUse = null;
    updateRunfiles();
    assertCopy("file", "new");
  }

  @Test
  public void copies_failureNotCausedByFileInUse_isNotRetried() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "content");
    fs.diskFull = true;

    ExecException e = assertThrows(ExecException.class, this::updateRunfiles);

    assertThat(e).hasCauseThat().hasMessageThat().contains("No space left on device");
    assertThat(e.getSuppressed()).isEmpty();
    assertThat(eventHandler.getPosts()).isEmpty();
  }

  @Test
  public void copies_missingFile_isCopiedOnceItExistsInTheSameCommand() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addArtifact("file");
    addFile("other", "old");
    var updater = new RunfilesTreeUpdater(execRoot, eventHandler);
    // The spawn doesn't prefetch its inputs.
    updateRunfiles(updater);
    assertThat(runfile("file").isSymbolicLink()).isTrue();

    // The next spawn does.
    writeFile(file, "content");
    updateRunfiles(updater);

    assertCopy("file", "content");
    // The tree is complete now, so it isn't checked again.
    runfile("other").delete();
    updateRunfiles(updater);
    assertThat(runfile("other").exists()).isFalse();
  }

  @Test
  public void copies_missingFile_isCopiedForSpawnThatWaitedForUpdate() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addArtifact("file");
    RunfilesTree tree = createRunfilesTree();
    var updater = new RunfilesTreeUpdater(execRoot, eventHandler);
    var waiter =
        new TestThread(
            () -> {
              updater.updateRunfiles(ImmutableList.of(tree));
              assertCopy("file", "content");
            });
    // The mapping is requested during the first update, before the file is looked at.
    when(tree.getMapping())
        .thenAnswer(
            unused -> {
              if (waiter.getState() == Thread.State.NEW) {
                waiter.start();
                while (waiter.isAlive() && waiter.getState() != Thread.State.WAITING) {
                  Thread.sleep(1);
                }
              } else {
                writeFile(file, "content");
              }
              return mapping;
            });

    updater.updateRunfiles(ImmutableList.of(tree));

    waiter.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
  }

  @Test
  public void copies_missingDirectoryOrUnresolvedSymlink_isOnlyUpdatedOnce() throws Exception {
    fs.emulateSymlinks = true;
    mapping.put(
        PathFragment.create("_main/dir"),
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            outputRoot, outputRoot.getExecPath().getRelative("dir")));
    Artifact symlink = ActionsTestUtil.createUnresolvedSymlinkArtifact(outputRoot, "symlink");
    symlink.getPath().createSymbolicLink(PathFragment.create("/dangling"));
    mapping.put(PathFragment.create("_main/symlink"), symlink);
    addFile("file", "content");
    var updater = new RunfilesTreeUpdater(execRoot, eventHandler);
    updateRunfiles(updater);

    runfile("file").delete();
    updateRunfiles(updater);

    assertThat(runfile("file").exists()).isFalse();
  }

  @Test
  public void copies_unchangedCopyInUse_isKept() throws Exception {
    fs.emulateSymlinks = true;
    addFile("file", "content");
    updateRunfiles();
    fs.inUse = runfile("file").asFragment();

    updateRunfiles();

    assertCopy("file", "content");
    assertThat(eventHandler.getPosts()).isEmpty();
  }

  @Test
  public void switchFromCopiesToSymlinks() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addFile("file", "old");
    Artifact missing = addArtifact("missing");
    addFile("empty", "content");
    updateRunfiles();
    writeFile(file, "new");
    writeFile(missing, "content");
    addEmptyFile("empty");

    fs.emulateSymlinks = false;
    updateRunfiles();

    assertSymlink("file", file);
    assertSymlink("missing", missing);
    assertCopy("empty", "");
    assertThat(manifest.isSymbolicLink()).isTrue();
  }

  @Test
  public void switchFromCopiesToSymlinks_fileInUse_isFinishedByNextUpdate() throws Exception {
    fs.emulateSymlinks = true;
    Artifact missing = addArtifact("a_missing");
    Artifact file = addFile("file", "content");
    Artifact missing2 = addArtifact("missing");
    addFile("z_empty", "content");
    updateRunfiles();
    writeFile(missing, "content");
    writeFile(missing2, "content");
    addEmptyFile("z_empty");
    fs.emulateSymlinks = false;
    fs.inUse = runfile("file").asFragment();
    assertThrows(IOException.class, this::updateRunfiles);

    fs.inUse = null;
    updateRunfiles();

    // A junction to a file has the right target, but can't be used to access the file.
    assertSymlink("file", file);
    assertSymlink("a_missing", missing);
    assertSymlink("missing", missing2);
    assertCopy("z_empty", "");
    assertThat(manifest.isSymbolicLink()).isTrue();
  }

  @Test
  public void switchFromCopiesToSymlinks_directoryInUse_isKept() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addFile("file", "content");
    updateRunfiles();
    fs.emulateSymlinks = false;
    fs.inUse = runfilesDir.getRelative("_main").asFragment();

    updateRunfiles();

    assertSymlink("file", file);
    assertThat(manifest.isSymbolicLink()).isTrue();
  }

  @Test
  public void switchFromSymlinksToCopies() throws Exception {
    Artifact file = addFile("file", "old");
    Artifact dir = addArtifact("dir");
    dir.getPath().createDirectory();
    updateRunfiles();
    assertSymlink("file", file);
    ImmutableMap<Path, Long> before = getNodeIds();

    fs.emulateSymlinks = true;
    updateRunfiles();

    assertCopy("file", "old");
    assertThat(manifest.isFile(Symlinks.NOFOLLOW)).isTrue();
    // The link may be a symlink to a file, which doesn't work for a directory on Windows.
    assertSymlink("dir", dir);
    assertThat(getNodeIds().get(runfile("dir"))).isNotEqualTo(before.get(runfile("dir")));

    writeFile(file, "new");
    updateRunfiles();

    assertCopy("file", "new");
  }

  @Test
  public void treeStamp_isDeletedByUpdate() throws Exception {
    addFile("file", "content");
    for (RunfileSymlinksMode mode : RunfileSymlinksMode.values()) {
      symlinksMode = mode;
      FileSystemUtils.createEmptyFile(treeStamp);

      updateRunfiles();

      assertWithMessage("%s", mode).that(treeStamp.exists()).isFalse();
    }
  }

  @Test
  public void treeStamp_isDeletedByFailedUpdate() throws Exception {
    fs.emulateSymlinks = true;
    Artifact file = addFile("file", "old");
    updateRunfiles();
    FileSystemUtils.createEmptyFile(treeStamp);
    writeFile(file, "new");
    fs.diskFull = true;

    assertThrows(ExecException.class, this::updateRunfiles);

    assertThat(treeStamp.exists()).isFalse();
  }

  @Test
  public void symlinks_unchangedTree_keepsSymlinks() throws Exception {
    Artifact file = addFile("file", "content");
    addEmptyFile("empty");
    updateRunfiles();
    ImmutableMap<Path, Long> before = getNodeIds();

    updateRunfiles();

    assertSymlink("file", file);
    ImmutableMap<Path, Long> after = getNodeIds();
    assertThat(after.get(runfile("file"))).isEqualTo(before.get(runfile("file")));
    assertThat(after.get(runfile("empty"))).isEqualTo(before.get(runfile("empty")));
  }

  private Artifact addArtifact(String name) {
    Artifact artifact = ActionsTestUtil.createArtifact(outputRoot, name);
    mapping.put(PathFragment.create("_main/" + name), artifact);
    return artifact;
  }

  private Artifact addFile(String name, String content) throws IOException {
    Artifact artifact = addArtifact(name);
    writeFile(artifact, content);
    return artifact;
  }

  private void addEmptyFile(String name) {
    mapping.put(PathFragment.create("_main/" + name), null);
  }

  private static void writeFile(Artifact artifact, String content) throws IOException {
    FileSystemUtils.writeContent(artifact.getPath(), UTF_8, content);
  }

  /** Updates the runfiles tree as a new command would. */
  private void updateRunfiles() throws Exception {
    updateRunfiles(new RunfilesTreeUpdater(execRoot, eventHandler));
  }

  private void updateRunfiles(RunfilesTreeUpdater updater) throws Exception {
    updater.updateRunfiles(ImmutableList.of(createRunfilesTree()));
  }

  private RunfilesTree createRunfilesTree() throws IOException {
    String manifestContent =
        mapping.entrySet().stream()
            .map(e -> e.getKey() + " " + (e.getValue() == null ? "" : e.getValue().getPath()))
            .collect(joining("\n", "", "\n"));
    Path inputManifest = execRoot.getRelative("out/tool.runfiles_manifest");
    if (!inputManifest.exists()
        || !FileSystemUtils.readContent(inputManifest, UTF_8).equals(manifestContent)) {
      FileSystemUtils.writeContent(inputManifest, UTF_8, manifestContent);
    }
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(runfilesDir.relativeTo(execRoot));
    when(tree.getMapping()).thenReturn(mapping);
    when(tree.getSymlinksMode()).thenReturn(symlinksMode);
    return tree;
  }

  private Path runfile(String name) {
    return runfilesDir.getRelative("_main").getChild(name);
  }

  /** Returns the node IDs of everything in the runfiles tree, which change on replacement. */
  private ImmutableMap<Path, Long> getNodeIds() throws IOException {
    var nodeIds = ImmutableMap.<Path, Long>builder();
    for (Path path : FileSystemUtils.traverseTree(runfilesDir, unused -> true)) {
      nodeIds.put(path, path.stat(Symlinks.NOFOLLOW).getNodeId());
    }
    return nodeIds.buildOrThrow();
  }

  private void assertCopy(String name, String content) throws IOException {
    assertThat(runfile(name).isFile(Symlinks.NOFOLLOW)).isTrue();
    assertThat(FileSystemUtils.readContent(runfile(name), UTF_8)).isEqualTo(content);
  }

  private void assertSymlink(String name, Artifact target) throws IOException {
    assertThat(runfile(name).readSymbolicLink()).isEqualTo(target.getPath().asFragment());
  }
}
