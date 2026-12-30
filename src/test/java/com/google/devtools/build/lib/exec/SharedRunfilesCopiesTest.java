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
import static com.google.devtools.build.lib.cmdline.LabelConstants.MAIN_REPO_DIR_NAME;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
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
import java.io.InputStream;
import java.util.HashMap;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.FutureTask;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link SharedRunfilesCopies} and its use by {@link SymlinkTreeHelper}. */
@RunWith(TestParameterInjector.class)
public final class SharedRunfilesCopiesTest {

  /** Emulates symlinks to files with copies, as Windows does by default. */
  private static final class CopyingFileSystem extends InMemoryFileSystem {
    private final int maxLinks;
    private final ConcurrentHashMap<Long, Integer> links = new ConcurrentHashMap<>();
    private int copies = 0;
    private int digests = 0;
    @Nullable private Callable<?> duringNextCopy;

    /** The file that a program has open without sharing it, or null. */
    @Nullable private Long openFile;

    private boolean openFileCanBeDeleted;

    CopyingFileSystem(ManualClock clock, int maxLinks) {
      super(clock, DigestHashFunction.SHA256);
      this.maxLinks = maxLinks;
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return false;
    }

    @Override
    public byte[] getDigest(PathFragment path) throws IOException {
      digests++;
      return super.getDigest(path);
    }

    /** Opens a file like a program that doesn't let others read it. */
    void open(Path path, boolean canBeDeleted) throws IOException {
      openFile = path.stat(Symlinks.NOFOLLOW).getNodeId();
      openFileCanBeDeleted = canBeDeleted;
    }

    @Override
    public InputStream getInputStream(PathFragment path) throws IOException {
      if (openFile != null && stat(path, /* followSymlinks= */ true).getNodeId() == openFile) {
        throw new IOException(path + " is in use");
      }
      return super.getInputStream(path);
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      Path target = getPath(targetFragment);
      if (!target.isFile()) {
        super.createSymbolicLink(linkPath, targetFragment, type);
        return;
      }
      // FileSystemUtils#copyFile replaces an existing file, but Windows doesn't.
      assertThat(getPath(linkPath).exists(Symlinks.NOFOLLOW)).isFalse();
      FileSystemUtils.copyFile(target, getPath(linkPath));
      copies++;
      if (duringNextCopy != null) {
        Callable<?> callable = duringNextCopy;
        duringNextCopy = null;
        try {
          callable.call();
        } catch (Exception e) {
          throw new IOException(e);
        }
      }
    }

    @Override
    public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
        throws IOException {
      long id = stat(originalPath, /* followSymlinks= */ false).getNodeId();
      if (links.getOrDefault(id, 1) == maxLinks) {
        throw new IOException("too many links");
      }
      super.createFSDependentHardLink(linkPath, originalPath);
      links.merge(id, 2, (count, unused) -> count + 1);
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      FileStatus stat = statIfFound(path, /* followSymlinks= */ false);
      if (stat != null) {
        if (openFile != null && stat.getNodeId() == openFile && !openFileCanBeDeleted) {
          throw new IOException(path + " is in use");
        }
        links.computeIfPresent(stat.getNodeId(), (unused, count) -> count - 1);
        if (stat.isFile()) {
          // Deleting a hard link changes the ChangeTime of the file.
          getPath(path).chmod(stat.getPermissions());
        }
      }
      return super.delete(path);
    }

    @Override
    public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
      return withHardLinkCount(super.stat(path, followSymlinks));
    }

    @Override
    @Nullable
    public FileStatus statIfFound(PathFragment path, boolean followSymlinks) throws IOException {
      FileStatus stat = super.statIfFound(path, followSymlinks);
      return stat == null ? null : withHardLinkCount(stat);
    }

    private FileStatus withHardLinkCount(FileStatus stat) throws IOException {
      return new StatWithHardLinkCount(stat, links.getOrDefault(stat.getNodeId(), 1));
    }
  }

  private record StatWithHardLinkCount(FileStatus stat, int hardLinkCount) implements FileStatus {
    @Override
    public boolean isFile() {
      return stat.isFile();
    }

    @Override
    public boolean isDirectory() {
      return stat.isDirectory();
    }

    @Override
    public boolean isSymbolicLink() {
      return stat.isSymbolicLink();
    }

    @Override
    public boolean isSpecialFile() {
      return stat.isSpecialFile();
    }

    @Override
    public long getSize() throws IOException {
      return stat.getSize();
    }

    @Override
    public long getLastModifiedTimeNanos() throws IOException {
      return stat.getLastModifiedTimeNanos();
    }

    @Override
    public long getLastChangeTimeNanos() throws IOException {
      return stat.getLastChangeTimeNanos();
    }

    @Override
    public long getNodeId() throws IOException {
      return stat.getNodeId();
    }

    @Override
    public int getHardLinkCount() {
      return hardLinkCount;
    }

    @Override
    public int getPermissions() {
      return stat.getPermissions();
    }
  }

  private enum Kind {
    OUTPUT,
    EXTERNAL_SOURCE,
  }

  private final ManualClock clock = new ManualClock();
  private CopyingFileSystem fs;
  private Path execRoot;
  private Path copiesDirectory;
  private SharedRunfilesCopies sharedCopies;

  @Before
  public void setUp() throws Exception {
    init(/* maxLinks= */ 1024);
    DigestUtils.configureCache(/* maximumSize= */ 100);
  }

  @After
  public void tearDown() {
    DigestUtils.configureCache(/* maximumSize= */ 0);
  }

  private void init(int maxLinks) throws IOException {
    fs = new CopyingFileSystem(clock, maxLinks);
    execRoot = fs.getPath("/output_base/execroot/_main");
    execRoot.createDirectoryAndParents();
    copiesDirectory = execRoot.getRelative("bazel-out/_tmp/runfiles");
    sharedCopies = new SharedRunfilesCopies(copiesDirectory);
  }

  private Artifact createFile(Kind kind) throws IOException {
    return switch (kind) {
      case OUTPUT ->
          createFile(ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "out"), "out/file");
      case EXTERNAL_SOURCE ->
          createFile(
              ArtifactRoot.asExternalSourceRoot(
                  Root.fromPath(fs.getPath("/output_base/external/repo"))),
              "external/repo/file");
    };
  }

  private Artifact createOutput(String name, String content) throws IOException {
    Artifact file =
        createFile(ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "out"), "out/" + name);
    FileSystemUtils.writeContent(file.getPath(), UTF_8, content);
    return file;
  }

  private Artifact createFile(ArtifactRoot root, String execPath) throws IOException {
    Artifact file =
        ActionsTestUtil.createArtifactWithExecPath(root, PathFragment.create(execPath));
    file.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(file.getPath(), UTF_8, "content");
    return file;
  }

  /** Creates or updates a runfiles tree with at most one file and returns the entry for it. */
  private Path updateTree(String name, @Nullable Artifact file) throws Exception {
    // As on a real file system, nothing else happens at the same time as an edit.
    clock.advanceMillis(10);
    Path root = execRoot.getChild(name + ".runfiles");
    HashMap<PathFragment, Artifact> symlinks = new HashMap<>();
    PathFragment entry = PathFragment.create(MAIN_REPO_DIR_NAME + "/file");
    if (file != null) {
      symlinks.put(entry, file);
    }
    new SymlinkTreeHelper(
            execRoot.getChild(name + ".runfiles_manifest"),
            root.getChild("MANIFEST"),
            root,
            sharedCopies)
        .createRunfilesSymlinks(symlinks);
    clock.advanceMillis(10);
    return root.getRelative(entry);
  }

  private static String read(Path path) throws IOException {
    return FileSystemUtils.readContent(path, UTF_8);
  }

  private static boolean isSameFile(Path a, Path b) throws IOException {
    return a.stat(Symlinks.NOFOLLOW).getNodeId() == b.stat(Symlinks.NOFOLLOW).getNodeId();
  }

  @Test
  public void treesShareOneCopy(@TestParameter Kind kind) throws Exception {
    Artifact file = createFile(kind);
    long changeTime = file.getPath().stat().getLastChangeTimeNanos();
    int permissions = file.getPath().stat().getPermissions();

    Path a = updateTree("a", file);
    Path b = updateTree("b", file);
    Path c = updateTree("c", file);

    assertThat(fs.copies).isEqualTo(1);
    assertThat(isSameFile(a, b)).isTrue();
    assertThat(isSameFile(a, c)).isTrue();
    assertThat(read(c)).isEqualTo("content");
    assertThat(c.isWritable()).isFalse();
    // The original has nothing in common with the copies.
    assertThat(isSameFile(a, file.getPath())).isFalse();
    assertThat(file.getPath().stat().getLastChangeTimeNanos()).isEqualTo(changeTime);
    assertThat(file.getPath().stat().getPermissions()).isEqualTo(permissions);
  }

  @Test
  public void sourceFilesOfMainRepoAreNotShared() throws Exception {
    Artifact file =
        createFile(ArtifactRoot.asSourceRoot(Root.fromPath(fs.getPath("/workspace"))), "file");

    Path a = updateTree("a", file);
    Path b = updateTree("b", file);
    FileSystemUtils.writeContent(a, UTF_8, "written by a test");

    assertThat(read(b)).isEqualTo("content");
    assertThat(read(file.getPath())).isEqualTo("content");
  }

  @Test
  public void updatedTreeUsesSameCopy() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);

    updateTree("a", file);
    updateTree("a", file);

    assertThat(fs.copies).isEqualTo(1);
  }

  @Test
  public void copyIsKeptWithoutTree() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    updateTree("a", file).delete();

    assertThat(read(updateTree("b", file))).isEqualTo("content");
    assertThat(fs.copies).isEqualTo(1);
  }

  @Test
  public void copyOfEarlierServerIsUsed() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    Path a = updateTree("a", file);
    sharedCopies = new SharedRunfilesCopies(copiesDirectory);
    DigestUtils.clearCache();

    Path b = updateTree("b", file);

    assertThat(isSameFile(a, b)).isTrue();
    assertThat(fs.copies).isEqualTo(1);
  }

  @Test
  public void differentFilesWithSameContentsShareOneCopy() throws Exception {
    Artifact file = createOutput("file", "content");
    Artifact other = createOutput("other", "content");
    other.getPath().setLastModifiedTimeNanos(file.getPath().getLastModifiedTimeNanos());

    assertThat(isSameFile(updateTree("a", file), updateTree("b", other))).isTrue();
  }

  @Test
  public void copyHasModificationTimeOfOriginal() throws Exception {
    Artifact file = createOutput("file", "content");
    clock.advanceMillis(10);
    Artifact other = createOutput("other", "content");

    Path a = updateTree("a", file);
    Path b = updateTree("b", other);

    assertThat(a.getLastModifiedTimeNanos())
        .isEqualTo(file.getPath().getLastModifiedTimeNanos());
    assertThat(b.getLastModifiedTimeNanos())
        .isEqualTo(other.getPath().getLastModifiedTimeNanos());
    assertThat(isSameFile(a, b)).isFalse();
  }

  @Test
  public void unchangedFilesAreNotReadAgain() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);

    updateTree("a", file);
    updateTree("b", file);
    updateTree("c", file);

    // Only the original, and not even that if Bazel already knows its digest.
    assertThat(fs.digests).isEqualTo(1);
  }

  @Test
  public void originalThatChangesWhileItIsCopied(@TestParameter boolean cacheDigests)
      throws Exception {
    if (!cacheDigests) {
      DigestUtils.configureCache(/* maximumSize= */ 0);
    }
    Artifact file = createFile(Kind.OUTPUT);
    Artifact other = createOutput("other", "content");
    other.getPath().setLastModifiedTimeNanos(file.getPath().getLastModifiedTimeNanos());
    fs.duringNextCopy =
        () -> {
          FileSystemUtils.writeContent(file.getPath(), UTF_8, "CONTENT");
          return null;
        };

    assertThat(read(updateTree("a", file))).isEqualTo("CONTENT");

    assertThat(read(updateTree("b", other))).isEqualTo("content");
    assertThat(read(updateTree("c", file))).isEqualTo("CONTENT");
  }

  @Test
  public void unusedCopiesAreDeleted() throws Exception {
    // Without any copies.
    sharedCopies.deleteUnusedCopies();

    Artifact file = createFile(Kind.OUTPUT);
    updateTree("a", file);
    Path b = updateTree("b", file);
    FileSystemUtils.writeContent(file.getPath(), UTF_8, "new content");
    Path a = updateTree("a", file);
    // Left behind by a server that was killed.
    FileSystemUtils.writeContent(copiesDirectory.getChild("0-0-0.tmp"), UTF_8, "con");

    sharedCopies.deleteUnusedCopies();

    assertThat(getCopies()).containsExactly("content", "new content");
    assertThat(read(b)).isEqualTo("content");

    updateTree("b", file);
    sharedCopies.deleteUnusedCopies();

    assertThat(getCopies()).containsExactly("new content");
    assertThat(isSameFile(a, b)).isTrue();
    assertThat(read(a)).isEqualTo("new content");
  }

  private ImmutableList<String> getCopies() throws IOException {
    ImmutableList.Builder<String> contents = ImmutableList.builder();
    for (Path copy : copiesDirectory.getDirectoryEntries()) {
      contents.add(read(copy));
    }
    return contents.build();
  }

  @Test
  public void changedOriginalIsCopiedAgain(
      @TestParameter Kind kind, @TestParameter boolean inPlace, @TestParameter boolean sameMtime)
      throws Exception {
    Artifact file = createFile(kind);
    long mtime = file.getPath().getLastModifiedTimeNanos();
    Path a = updateTree("a", file);
    Path b = updateTree("b", file);

    // Has the same size as before.
    if (inPlace) {
      FileSystemUtils.writeContent(file.getPath(), UTF_8, "CONTENT");
    } else {
      Path replacement = execRoot.getChild("replacement");
      FileSystemUtils.writeContent(replacement, UTF_8, "CONTENT");
      replacement.renameTo(file.getPath());
    }
    if (sameMtime) {
      file.getPath().setLastModifiedTimeNanos(mtime);
    }
    updateTree("a", file);

    assertThat(read(a)).isEqualTo("CONTENT");
    // As with separate copies, a tree has the old contents until it is updated.
    assertThat(read(b)).isEqualTo("content");
    updateTree("b", file);
    assertThat(isSameFile(a, b)).isTrue();
  }

  @Test
  public void modifiedCopyIsNotUsed(@TestParameter boolean sameMtime) throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    Path a = updateTree("a", file);
    long mtime = a.getLastModifiedTimeNanos();
    a.setWritable(true);
    // Has the same size as before.
    FileSystemUtils.writeContent(a, UTF_8, "CONTENT");
    if (sameMtime) {
      a.setLastModifiedTimeNanos(mtime);
    }

    Path b = updateTree("b", file);

    assertThat(read(b)).isEqualTo("content");
    assertThat(read(file.getPath())).isEqualTo("content");
    updateTree("a", file);
    assertThat(isSameFile(a, b)).isTrue();
  }

  @Test
  public void copyThatCannotBeReadIsNotUsed(@TestParameter boolean canBeDeleted) throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    Path a = updateTree("a", file);
    updateTree("b", file);
    // Deletes a link, so that the copy has to be read again.
    updateTree("b", null);
    fs.open(a, canBeDeleted);

    Path b = updateTree("b", file);
    Path c = updateTree("c", file);

    assertThat(read(b)).isEqualTo("content");
    assertThat(isSameFile(a, b)).isFalse();
    assertThat(isSameFile(b, c)).isTrue();
    fs.openFile = null;
    assertThat(read(a)).isEqualTo("content");
  }

  @Test
  public void entryThatCannotBeReadIsReplaced() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    updateTree("b", file);
    fs.open(updateTree("a", file), /* canBeDeleted= */ true);
    updateTree("b", null);

    assertThat(read(updateTree("a", file))).isEqualTo("content");
  }

  @Test
  public void originalThatCannotBeRead_fails(@TestParameter boolean digestIsCached)
      throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    updateTree("a", file);
    copiesDirectory.deleteTree();
    if (!digestIsCached) {
      DigestUtils.clearCache();
    }
    fs.open(file.getPath(), /* canBeDeleted= */ false);

    assertThrows(ExecException.class, () -> updateTree("b", file));
  }

  @Test
  public void incompleteCopyIsReplaced() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    updateTree("a", file);
    Path copy = Iterables.getOnlyElement(copiesDirectory.getDirectoryEntries());
    copy.delete();
    // Left behind by a server that was killed.
    Path incompleteCopy = copiesDirectory.getChild(copy.getBaseName() + ".tmp");
    FileSystemUtils.writeContent(incompleteCopy, UTF_8, "con");

    Path b = updateTree("b", file);

    assertThat(read(b)).isEqualTo("content");
    assertThat(isSameFile(b, copy)).isTrue();
    assertThat(copiesDirectory.getDirectoryEntries()).containsExactly(copy);
  }

  @Test
  public void concurrentTreesShareOneCopy() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    FutureTask<Path> other = new FutureTask<>(() -> updateTree("b", file));
    Thread thread = new Thread(other);
    fs.duringNextCopy =
        () -> {
          thread.start();
          // It waits for this copy, or has finished without waiting.
          while (thread.getState() != Thread.State.WAITING
              && thread.getState() != Thread.State.TERMINATED) {
            Thread.onSpinWait();
          }
          return null;
        };

    Path a = updateTree("a", file);
    Path b = other.get();

    assertThat(fs.copies).isEqualTo(1);
    assertThat(isSameFile(a, b)).isTrue();
    assertThat(read(b)).isEqualTo("content");
  }

  @Test
  public void writableCopyIsMadeReadOnlyAgain() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    Path a = updateTree("a", file);
    a.setWritable(true);

    Path b = updateTree("b", file);

    assertThat(isSameFile(a, b)).isTrue();
    assertThat(b.isWritable()).isFalse();
  }

  @Test
  public void tooManyLinks_startsNewCopy() throws Exception {
    init(/* maxLinks= */ 3);
    Artifact file = createFile(Kind.OUTPUT);

    Path a = updateTree("a", file);
    Path b = updateTree("b", file);
    Path c = updateTree("c", file);
    Path d = updateTree("d", file);

    assertThat(fs.copies).isEqualTo(2);
    assertThat(isSameFile(a, b)).isTrue();
    assertThat(isSameFile(c, d)).isTrue();
    assertThat(isSameFile(b, c)).isFalse();
    assertThat(read(d)).isEqualTo("content");
  }

  @Test
  public void noHardLinks_copies() throws Exception {
    init(/* maxLinks= */ 1);
    Artifact file = createFile(Kind.OUTPUT);

    updateTree("a", file);

    assertThat(read(updateTree("b", file))).isEqualTo("content");
    assertThat(fs.copies).isEqualTo(2);
  }

  @Test
  public void fileThatOtherTreeDroppedIsKept() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    updateTree("a", file);
    updateTree("b", file);

    updateTree("b", null);
    Path a = updateTree("a", file);

    assertThat(read(a)).isEqualTo("content");
    assertThat(isSameFile(a, updateTree("b", file))).isTrue();
  }

  @Test
  public void entryWithOtherFileOfSameSizeAndTimeIsNotUsed() throws Exception {
    Artifact file = createFile(Kind.OUTPUT);
    Artifact other = createOutput("other", "CONTENT");
    other.getPath().setLastModifiedTimeNanos(file.getPath().getLastModifiedTimeNanos());
    updateTree("a", file);

    updateTree("a", other);

    assertThat(read(updateTree("b", file))).isEqualTo("content");
  }
}
