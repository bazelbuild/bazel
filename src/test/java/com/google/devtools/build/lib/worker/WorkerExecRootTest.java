// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SynchronousTreeDeleter;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link WorkerExecRoot}. */
@RunWith(TestParameterInjector.class)
public class WorkerExecRootTest {

  /** The global execroot directory, where real files live. */
  private Path execRoot;
  /** The {@code workDir} directory of the worker. This is the CWD of the worker process. */
  private Path workDir;

  private WorkerInputStore inputStore;

  @Before
  public final void setupTestDirs() throws IOException {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path testRoot = fileSystem.getPath(TestUtils.tmpDir());
    testRoot.createDirectoryAndParents();

    execRoot = testRoot.getRelative("workspace");
    execRoot.createDirectory();
    workDir = execRoot.getRelative("sandbox/execroot/__main__");
    workDir.createDirectoryAndParents();
    inputStore = new WorkerInputStore(testRoot.getRelative("inputs"));
  }

  @Test
  public void cleanFileSystem() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.sh", "worker.sh", "#!/bin/bash")
            .addOutput("very/output.txt")
            .addWorkerFile("worker.sh");
    Path workerSh = execRoot.getRelative("worker.sh");

    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    // Pretend to do some work inside the execRoot.
    workDir.getRelative("tempdir").createDirectory();
    FileSystemUtils.createEmptyFile(workDir.getRelative("very/output.txt"));
    FileSystemUtils.createEmptyFile(workDir.getRelative("temp.txt"));
    // Modify the worker.sh so that we're able to detect whether it gets rewritten or not.
    FileSystemUtils.writeContentAsLatin1(workerSh, "#!/bin/sh");

    // Reuse the same execRoot.
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(workDir.getRelative("worker.sh").exists()).isTrue();
    assertThat(
            FileSystemUtils.readContent(workDir.getRelative("worker.sh"), Charset.defaultCharset()))
        .isEqualTo("#!/bin/sh");
    assertThat(workDir.getRelative("tempdir").exists()).isFalse();
    assertThat(workDir.getRelative("very/output.txt").exists()).isFalse();
    assertThat(workDir.getRelative("temp.txt").exists()).isFalse();
  }

  @Test
  public void createsAndCleansInputSymlinks() throws Exception {
    // Simulate existing symlinks in the exec root to check that `WorkerExecRoot` correctly deletes
    // the unnecessary ones and updates the ones that don't point to the right target.
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .createSymlink("dir/input_symlink_1", "old_content")
            .createSymlink("dir/input_symlink_2", "unchanged")
            .createSymlink("dir/input_symlink_3", "whatever")
            .addSymlink("dir/input_symlink_1", "new_content")
            .addSymlink("dir/input_symlink_2", "unchanged");

    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);

    // This should update the `input_symlink_{1,2,3}` according to `SandboxInputs`, i.e., update the
    // first/second (alternatively leave the second unchanged) and delete the third.
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(workDir.getRelative("dir/input_symlink_1").readSymbolicLink())
        .isEqualTo(PathFragment.create("new_content"));
    assertThat(workDir.getRelative("dir/input_symlink_2").readSymbolicLink())
        .isEqualTo(PathFragment.create("unchanged"));
    assertThat(workDir.getRelative("dir/input_symlink_3").exists()).isFalse();
  }

  @Test
  public void createsOutputDirs() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addOutput("dir/foo/bar_kt.jar")
            .addOutput("dir/foo/bar_kt.jdeps")
            .addOutput("dir/foo/bar_kt-sources.jar")
            .addOutputDir("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_sourcegenfiles")
            .addOutputDir("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_classes")
            .addOutputDir("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_temp")
            .addOutputDir("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_generated_classes");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(workDir.getRelative("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_sourcegenfiles").exists())
        .isTrue();
    assertThat(workDir.getRelative("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_classes").exists()).isTrue();
    assertThat(workDir.getRelative("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_temp").exists()).isTrue();
    assertThat(workDir.getRelative("dir/foo/_kotlinc/bar_kt_jvm/bar_kt_generated_classes").exists())
        .isTrue();
  }

  @Test
  public void workspaceFilesAreNotDeleted() throws Exception {
    // We want to check that `WorkerExecRoot` deletes pre-existing symlinks if they're not in the
    // `SandboxInputs`, but it does not delete the files that the symlinks point to (i.e., the files
    // in the workspace directory).
    Path neededWorkspaceFile = execRoot.getRelative("needed_file");
    Path otherWorkspaceFile = execRoot.getRelative("other_file");

    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("needed_file", "needed_file")
            .createWorkspaceDirFile("needed_file", "needed workspace content")
            .createWorkspaceDirFile("other_file", "other workspace content")
            .createSymlink("needed_file", neededWorkspaceFile.getPathString())
            .createSymlink("other_file", otherWorkspaceFile.getPathString());

    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(workDir.getRelative("needed_file").readSymbolicLink())
        .isEqualTo(neededWorkspaceFile.asFragment());
    assertThat(workDir.getRelative("other_file").exists()).isFalse();

    assertThat(FileSystemUtils.readContent(neededWorkspaceFile, Charset.defaultCharset()))
        .isEqualTo("needed workspace content");
    assertThat(FileSystemUtils.readContent(otherWorkspaceFile, Charset.defaultCharset()))
        .isEqualTo("other workspace content");
  }

  @Test
  public void recreatesEmptyFiles() throws Exception {
    // Simulate existing non-empty file in the exec root to check that `WorkerExecRoot` will clear
    // the contents as requested by `SandboxInputs`.
    // This is interesting, because the filepath is a key in `SandboxInputs`, but its value is
    // `null`, which means "create an empty file". So after `createFileSystem` the file should be
    // empty.
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .createExecRootFile("some_file", "some content")
            .addInputFile("some_file", null);

    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            sandboxHelper.workDir,
            sandboxHelper.execRoot,
            ImmutableList.of(),
            false,
            inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(
            FileSystemUtils.readContent(workDir.getRelative("some_file"), Charset.defaultCharset()))
        .isEmpty();
  }

  /**
   * A file system that, like Windows without symlink support, stages copies instead of symlinks and
   * cannot delete files that a running process holds open.
   */
  private static final class CopyingFileSystem extends InMemoryFileSystem {
    private int hardLinksCreated = 0;
    private int filesCopied = 0;
    private boolean hardLinksFail = false;
    private final Set<PathFragment> openFiles = new HashSet<>();
    // The node IDs of files that Windows doesn't let anyone else open or delete.
    private final Set<Long> exclusivelyOpen = new HashSet<>();
    private final List<PathFragment> digestedFiles = new ArrayList<>();
    // New contents that a file gets right after it was read for its digest.
    private final Map<PathFragment, String> writesAfterDigest = new HashMap<>();

    CopyingFileSystem() {
      this(new JavaClock());
    }

    CopyingFileSystem(Clock clock) {
      super(clock, DigestHashFunction.SHA256);
    }

    private void checkNotExclusivelyOpen(PathFragment path) throws IOException {
      FileStatus status = super.statIfFound(path, /* followSymlinks= */ false);
      if (status != null && exclusivelyOpen.contains(status.getNodeId())) {
        throw new IOException(path + " (being used by another process)");
      }
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      PathFragment target = linkPath.getParentDirectory().getRelative(targetFragment);
      Path link = getPath(linkPath);
      FileSystemUtils.copyFile(getPath(target), link);
      link.setLastModifiedTimeNanos(getPath(target).getLastModifiedTimeNanos());
      filesCopied++;
    }

    @Override
    public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
        throws IOException {
      if (hardLinksFail) {
        throw new IOException(linkPath + " (Too many links)");
      }
      super.createFSDependentHardLink(linkPath, originalPath);
      // A new link changes the change time of the file, but not its modification time.
      Path link = getPath(linkPath);
      link.setLastModifiedTimeNanos(link.getLastModifiedTimeNanos());
      hardLinksCreated++;
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return false;
    }

    @Override
    public byte[] getDigest(PathFragment path) throws IOException {
      checkNotExclusivelyOpen(path);
      digestedFiles.add(path);
      byte[] digest = super.getDigest(path);
      String newContents = writesAfterDigest.remove(path);
      if (newContents != null) {
        FileSystemUtils.writeContentAsLatin1(getPath(path), newContents);
      }
      return digest;
    }

    @Override
    public FileStatus statIfFound(PathFragment path, boolean followSymlinks) throws IOException {
      FileStatus status = super.statIfFound(path, followSymlinks);
      return status == null ? null : new WindowsLikeFileStatus(status);
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      checkNotExclusivelyOpen(path);
      if (openFiles.contains(path)) {
        throw new IOException(path + " (Permission denied)");
      }
      FileStatus status = super.statIfFound(path, /* followSymlinks= */ false);
      if (status != null && status.isFile()) {
        // This changes the change time of the other links, too.
        setLastModifiedTimeNanos(path, status.getLastModifiedTimeNanos());
      }
      return super.delete(path);
    }
  }

  /** Like on Windows, the change time is looked up when it is first needed, and then kept. */
  private static final class WindowsLikeFileStatus implements FileStatus {
    private final FileStatus status;
    @Nullable private Long lastChangeTimeNanos;

    WindowsLikeFileStatus(FileStatus status) {
      this.status = status;
    }

    @Override
    public boolean isFile() {
      return status.isFile();
    }

    @Override
    public boolean isDirectory() {
      return status.isDirectory();
    }

    @Override
    public boolean isSymbolicLink() {
      return status.isSymbolicLink();
    }

    @Override
    public boolean isSpecialFile() {
      return status.isSpecialFile();
    }

    @Override
    public long getSize() throws IOException {
      return status.getSize();
    }

    @Override
    public long getLastModifiedTimeNanos() throws IOException {
      return status.getLastModifiedTimeNanos();
    }

    @Override
    public long getLastChangeTimeNanos() throws IOException {
      if (lastChangeTimeNanos == null) {
        lastChangeTimeNanos = status.getLastChangeTimeNanos();
      }
      return lastChangeTimeNanos;
    }

    @Override
    public long getNodeId() throws IOException {
      return status.getNodeId();
    }

    @Override
    public int getPermissions() {
      return status.getPermissions();
    }
  }

  /** Sets up {@code execRoot} and {@code workDir} on {@code fileSystem}. */
  private void setupTestDirs(FileSystem fileSystem) throws IOException {
    Path testRoot = fileSystem.getPath(TestUtils.tmpDir());
    execRoot = testRoot.getRelative("workspace");
    execRoot.createDirectoryAndParents();
    workDir = execRoot.getRelative("sandbox/execroot/__main__");
    workDir.createDirectoryAndParents();
    inputStore = new WorkerInputStore(testRoot.getRelative("inputs"));
  }

  @Test
  public void keepsUnchangedCopiesOfWorkerFiles() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.exe", "worker.exe", "worker")
            .addWorkerFile("worker.exe");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
    assertThat(workDir.getRelative("worker.exe").isSymbolicLink()).isFalse();

    // The running worker holds its own executable open.
    fileSystem.openFiles.add(workDir.getRelative("worker.exe").asFragment());

    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

    assertThat(FileSystemUtils.readContent(workDir.getRelative("worker.exe"), ISO_8859_1))
        .isEqualTo("worker");
  }

  @Test
  public void recopiesChangedInputWithSameSizeAndModificationTime() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.exe", "worker.exe", "worker")
            .addWorkerFile("worker.exe")
            .addAndCreateInputFile("input.txt", "input.txt", "old");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    // Change an input without changing its size or modification time, as extracting an archive
    // with fixed timestamps does.
    Path input = execRoot.getRelative("input.txt");
    long modificationTime = input.getLastModifiedTimeNanos();
    FileSystemUtils.writeContentAsLatin1(input, "new");
    input.setLastModifiedTimeNanos(modificationTime);

    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(FileSystemUtils.readContent(workDir.getRelative("input.txt"), ISO_8859_1))
        .isEqualTo("new");
  }

  @Test
  public void keepsUnchangedCopiesOfInputsWithKnownDigest() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.exe", "worker.exe", "worker")
            .addWorkerFile("worker.exe")
            .addAndCreateInputFile("lib.jar", "lib.jar", "lib")
            .addAndCreateInputFile("app.jar", "app.jar", "old");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    // The worker holds a classpath jar of the previous request open, as Scalac does.
    fileSystem.openFiles.add(workDir.getRelative("lib.jar").asFragment());
    // Another input changes without changing its size or modification time.
    Path appJar = execRoot.getRelative("app.jar");
    long modificationTime = appJar.getLastModifiedTimeNanos();
    FileSystemUtils.writeContentAsLatin1(appJar, "new");
    appJar.setLastModifiedTimeNanos(modificationTime);

    // Like the action's input metadata, report the current digests of the inputs.
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper
            .getSandboxInputs()
            .withInputMetadata(
                input -> FileArtifactValue.createForTesting(execRoot.getRelative(input))),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(FileSystemUtils.readContent(workDir.getRelative("lib.jar"), ISO_8859_1))
        .isEqualTo("lib");
    assertThat(FileSystemUtils.readContent(workDir.getRelative("app.jar"), ISO_8859_1))
        .isEqualTo("new");
  }

  @Test
  public void keepsCopiesOfWorkerFilesWithSameContentAndNewModificationTime() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.exe", "worker.exe", "worker")
            .addWorkerFile("worker.exe");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    fileSystem.openFiles.add(workDir.getRelative("worker.exe").asFragment());
    // The tool is extracted again with the same content but a new modification time.
    Path workerExe = execRoot.getRelative("worker.exe");
    workerExe.setLastModifiedTimeNanos(workerExe.getLastModifiedTimeNanos() + 60_000_000_000L);

    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper
            .getSandboxInputs()
            .withInputMetadata(
                input -> FileArtifactValue.createForTesting(execRoot.getRelative(input))),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(FileSystemUtils.readContent(workDir.getRelative("worker.exe"), ISO_8859_1))
        .isEqualTo("worker");
  }

  @Test
  public void readsUnchangedCopiesOfInputsOnce(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    fileSystem.hardLinksFail = true;
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib.jar", "lib.jar", "lib")
            .addAndCreateInputFile("app.jar", "app.jar", "old");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir, execRoot, ImmutableList.of(), useInMemoryTracking, inputStore);
    Path libCopy = workDir.getRelative("lib.jar");
    Path appCopy = workDir.getRelative("app.jar");
    DigestUtils.configureCache(/* maximumSize= */ 100);
    try {
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      FileSystemUtils.writeContentAsLatin1(execRoot.getRelative("app.jar"), "longer");
      clock.advanceMillis(1);

      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

      // The size of the other copy already shows that it is old.
      assertThat(fileSystem.digestedFiles).contains(libCopy.asFragment());
      assertThat(fileSystem.digestedFiles).doesNotContain(appCopy.asFragment());

      clock.advanceMillis(1);
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

      // The source of the changed file is read once for each of its versions.
      assertThat(
              fileSystem.digestedFiles.stream()
                  .filter(file -> file.startsWith(workDir.asFragment())))
          .containsNoDuplicates();
      assertThat(fileSystem.digestedFiles).contains(appCopy.asFragment());
    } finally {
      DigestUtils.configureCache(/* maximumSize= */ 0);
    }
  }

  @Test
  public void replacesCopyWrittenWhileItsDigestIsComputed(
      @TestParameter boolean useInMemoryTracking) throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    fileSystem.hardLinksFail = true;
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "lib");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir, execRoot, ImmutableList.of(), useInMemoryTracking, inputStore);
    Path copy = workDir.getRelative("lib.jar");
    DigestUtils.configureCache(/* maximumSize= */ 100);
    try {
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      clock.advanceMillis(1);
      fileSystem.writesAfterDigest.put(copy.asFragment(), "bad");
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      assertThat(fileSystem.writesAfterDigest).isEmpty();

      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

      assertThat(FileSystemUtils.readContent(copy, ISO_8859_1)).isEqualTo("lib");
    } finally {
      DigestUtils.configureCache(/* maximumSize= */ 0);
    }
  }

  @Test
  public void editWithTheSameSizeAndModificationTimeReachesNoLaterRequest(
      @TestParameter boolean useInMemoryTracking,
      @TestParameter boolean isWorkerFile,
      @TestParameter boolean inTheSameClockTick)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    fileSystem.hardLinksFail = true;
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "old");
    if (isWorkerFile) {
      sandboxHelper.addWorkerFile("lib.jar");
    }
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir, execRoot, ImmutableList.of(), useInMemoryTracking, inputStore);
    Path copy = workDir.getRelative("lib.jar");
    DigestUtils.configureCache(/* maximumSize= */ 100);
    try {
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      // This already checks the copy.
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      if (!inTheSameClockTick) {
        clock.advanceMillis(1);
        createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
        clock.advanceMillis(1);
      }
      long modificationTime = copy.getLastModifiedTimeNanos();
      FileSystemUtils.writeContentAsLatin1(copy, "bad");
      copy.setLastModifiedTimeNanos(modificationTime);

      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

      assertThat(FileSystemUtils.readContent(copy, ISO_8859_1)).isEqualTo("old");
    } finally {
      DigestUtils.configureCache(/* maximumSize= */ 0);
    }
  }

  @Test
  public void keepsExclusivelyOpenCopiesOfWorkerFilesOnly(
      @TestParameter boolean useInMemoryTracking, @TestParameter boolean isWorkerFile)
      throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    fileSystem.hardLinksFail = true;
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("tool.db", "tool.db", "tool");
    if (isWorkerFile) {
      sandboxHelper.addWorkerFile("tool.db");
    }
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir, execRoot, ImmutableList.of(), useInMemoryTracking, inputStore);
    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
    Path copy = workDir.getRelative("tool.db");
    long nodeId = copy.stat().getNodeId();
    fileSystem.exclusivelyOpen.add(nodeId);

    if (!isWorkerFile) {
      // The worker is replaced by one without this file open.
      assertThrows(
          IOException.class, () -> createFileSystemWithMetadata(workerExecRoot, sandboxHelper));
      return;
    }
    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

    assertThat(copy.stat().getNodeId()).isEqualTo(nodeId);
  }

  @Test
  public void keepsCopyStagedInTheSameClockTickAsTheTrackingTimestamp() throws Exception {
    // The clock never advances, so the copy has the same change time as the timestamp.
    CopyingFileSystem fileSystem = new CopyingFileSystem(new ManualClock());
    fileSystem.hardLinksFail = true;
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "lib");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir,
            execRoot,
            ImmutableList.of(),
            /* useInMemoryTracking= */ true,
            inputStore);
    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
    Path copy = workDir.getRelative("lib.jar");
    fileSystem.openFiles.add(copy.asFragment());

    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);

    assertThat(FileSystemUtils.readContent(copy, ISO_8859_1)).isEqualTo("lib");
  }

  /** Like for the inputs of an action, the metadata of the inputs is known. */
  private static void createFileSystemWithMetadata(
      WorkerExecRoot workerExecRoot, SandboxHelper sandboxHelper) throws Exception {
    SandboxInputs inputs = sandboxHelper.getSandboxInputs();
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        inputs.withInputMetadata(
            input ->
                inputs.getFiles().containsKey(input)
                    ? FileArtifactValue.createForTesting(inputs.getFiles().get(input))
                    : null),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());
  }

  @Test
  public void doesNotReuseDirectoryOfEarlierWorker() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("worker.exe", "worker.exe", "worker")
            .addWorkerFile("worker.exe");
    // An earlier worker with the same ID, e.g. of a killed server, left a copy of a different
    // worker.exe with the same size and modification time.
    Path staleCopy = workDir.getRelative("worker.exe");
    FileSystemUtils.writeContentAsLatin1(staleCopy, "stale!");
    staleCopy.setLastModifiedTimeNanos(
        execRoot.getRelative("worker.exe").getLastModifiedTimeNanos());

    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false, inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(FileSystemUtils.readContent(workDir.getRelative("worker.exe"), ISO_8859_1))
        .isEqualTo("worker");
  }

  @Test
  public void keepsUnchangedCopiesWithInMemoryTracking() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib.jar", "lib.jar", "lib")
            .addAndCreateInputFile("app.jar", "app.jar", "old");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir,
            execRoot,
            ImmutableList.of(),
            /* useInMemoryTracking= */ true,
            inputStore);
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    fileSystem.openFiles.add(workDir.getRelative("lib.jar").asFragment());
    Path appJar = execRoot.getRelative("app.jar");
    long modificationTime = appJar.getLastModifiedTimeNanos();
    FileSystemUtils.writeContentAsLatin1(appJar, "new");
    appJar.setLastModifiedTimeNanos(modificationTime);

    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper
            .getSandboxInputs()
            .withInputMetadata(
                input -> FileArtifactValue.createForTesting(execRoot.getRelative(input))),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());

    assertThat(FileSystemUtils.readContent(workDir.getRelative("lib.jar"), ISO_8859_1))
        .isEqualTo("lib");
    assertThat(FileSystemUtils.readContent(workDir.getRelative("app.jar"), ISO_8859_1))
        .isEqualTo("new");
  }

  @Test
  public void copiesInputsOnceForAllWorkers(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    Path otherWorkDir = execRoot.getRelative("sandbox2/execroot/__main__");
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("bin/tool.exe", "bin/tool.exe", "tool")
            .addWorkerFile("bin/tool.exe")
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "library")
            .addAndCreateInputFile("bin/A.jar", "bin/A.jar", "old");
    WorkerExecRoot workerExecRoot = newExecRoot(workDir, useInMemoryTracking);
    WorkerExecRoot otherExecRoot = newExecRoot(otherWorkDir, useInMemoryTracking);

    for (String contents : ImmutableList.of("old", "new")) {
      sandboxHelper.createWorkspaceDirFile("bin/A.jar", contents);
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      createFileSystemWithMetadata(otherExecRoot, sandboxHelper);

      for (String file : ImmutableList.of("bin/tool.exe", "sdk/lib.dll", "bin/A.jar")) {
        assertIsHardLink(file, otherWorkDir.getRelative(file));
        Path source = execRoot.getRelative(file);
        assertThat(FileSystemUtils.readContent(workDir.getRelative(file), ISO_8859_1))
            .isEqualTo(FileSystemUtils.readContent(source, ISO_8859_1));
        assertThat(source.stat().getNodeId())
            .isNotEqualTo(workDir.getRelative(file).stat().getNodeId());
      }
    }
    // Two workers with three files, one of which changed. Nothing was copied to a sandbox.
    assertThat(fileSystem.hardLinksCreated).isEqualTo(8);
    assertThat(fileSystem.filesCopied).isEqualTo(0);
  }

  @Test
  public void copiesAnInputThatChangedAfterItsMetadata(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("A.java", "A.java", "old");
    FileArtifactValue metadata =
        FileArtifactValue.createForTesting(execRoot.getRelative("A.java"));
    sandboxHelper.createWorkspaceDirFile("A.java", "new");

    newExecRoot(workDir, useInMemoryTracking)
        .createFileSystem(
            sandboxHelper.getWorkerFiles(),
            sandboxHelper.getSandboxInputs().withInputMetadata(unused -> metadata),
            sandboxHelper.getSandboxOutputs(),
            new SynchronousTreeDeleter());

    // The contents must not reach other workers under the old digest.
    assertThat(fileSystem.hardLinksCreated).isEqualTo(0);
    assertThat(FileSystemUtils.readContent(workDir.getRelative("A.java"), ISO_8859_1))
        .isEqualTo("new");
  }

  @Test
  public void deletesCopiesThatNoWorkerUses(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    Path storeDir = execRoot.getParentDirectory().getRelative("inputs");
    SandboxHelper both =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("a", "a", "a")
            .addAndCreateInputFile("b", "b", "b")
            .addOutput("out");
    SandboxHelper onlyA =
        new SandboxHelper(execRoot, workDir).addInputFile("a", "a").addOutput("out");
    WorkerExecRoot workerExecRoot = newExecRoot(workDir, useInMemoryTracking);
    WorkerExecRoot otherExecRoot =
        newExecRoot(
            execRoot.getRelative("sandbox2/execroot/__main__"), useInMemoryTracking);
    createFileSystemWithMetadata(workerExecRoot, both);
    createFileSystemWithMetadata(otherExecRoot, both);

    createFileSystemWithMetadata(workerExecRoot, onlyA);
    inputStore.deleteUnusedFiles();
    assertThat(storeDir.getDirectoryEntries()).hasSize(2);

    otherExecRoot.releaseStoredInputs();
    inputStore.deleteUnusedFiles();
    assertThat(storeDir.getDirectoryEntries()).hasSize(1);

    // The remaining file is still good for the worker that uses it.
    createFileSystemWithMetadata(workerExecRoot, onlyA);
    both.createExecRootFile("out", "output");
    workerExecRoot.copyOutputs(execRoot, onlyA.getSandboxOutputs());

    workerExecRoot.releaseStoredInputs();
    inputStore.deleteUnusedFiles();
    assertThat(storeDir.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void deletesCopiesOfAnEarlierServerThatAreNotOpen() throws Exception {
    CopyingFileSystem fileSystem = new CopyingFileSystem();
    setupTestDirs(fileSystem);
    Path storeDir = execRoot.getParentDirectory().getRelative("inputs");
    storeDir.createDirectoryAndParents();
    Path openLeftover = storeDir.getRelative("0");
    FileSystemUtils.writeContentAsLatin1(openLeftover, "earlier");
    fileSystem.openFiles.add(openLeftover.asFragment());
    Path leftover = storeDir.getRelative("1");
    FileSystemUtils.writeContentAsLatin1(leftover, "earlier");
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("a", "a", "a").addOutput("out");

    createFileSystemWithMetadata(
        newExecRoot(workDir, /* useInMemoryTracking= */ true), sandboxHelper);

    // Only the open file and the new copy are left.
    assertThat(storeDir.getDirectoryEntries()).hasSize(2);
    assertThat(FileSystemUtils.readContentAsLatin1(openLeftover)).isEqualTo("earlier");
    assertThat(FileSystemUtils.readContentAsLatin1(workDir.getRelative("a"))).isEqualTo("a");
  }

  @Test
  public void failsIfARequestModifiesAHardLinkedInput(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "old")
            .addOutput("out");
    WorkerExecRoot workerExecRoot = newExecRoot(workDir, useInMemoryTracking);
    // The second request keeps the hard link of the first one.
    for (int request = 0; request < 2; request++) {
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      sandboxHelper.createExecRootFile("out", "output");
      workerExecRoot.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs());
      execRoot.getRelative("out").delete();
    }
    assertThat(fileSystem.hardLinksCreated).isEqualTo(1);
    createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
    sandboxHelper.createExecRootFile("out", "output");
    clock.advanceMillis(1);
    editReadOnlyFile(workDir.getRelative("sdk/lib.dll"), "new");

    IOException e =
        assertThrows(
            IOException.class,
            () -> workerExecRoot.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs()));

    assertThat(e)
        .hasMessageThat()
        .isEqualTo("input dependency sdk/lib.dll was modified during execution.");
    assertThat(execRoot.getRelative("out").exists()).isFalse();
  }

  @Test
  public void acceptsARebuildOfAFileWithTheContentsOfAnInput(
      @TestParameter boolean useInMemoryTracking) throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    // With path mapping, inputs of different configurations have the same path in the sandbox.
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("cfg/x", "a/x", "same");
    SandboxHelper second =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("cfg/x", "b/x", "same")
            .addOutput("out");
    WorkerExecRoot workerExecRoot = newExecRoot(workDir, useInMemoryTracking);
    createFileSystemWithMetadata(workerExecRoot, first);
    createFileSystemWithMetadata(workerExecRoot, second);

    clock.advanceMillis(1);
    execRoot.getRelative("a/x").delete();
    first.createWorkspaceDirFile("a/x", "rebuilt");
    second.createExecRootFile("out", "output");
    workerExecRoot.copyOutputs(execRoot, second.getSandboxOutputs());

    assertThat(FileSystemUtils.readContent(execRoot.getRelative("out"), ISO_8859_1))
        .isEqualTo("output");
  }

  @Test
  public void editOfAnInputReachesNoLaterRequest(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    Path otherWorkDir = execRoot.getRelative("sandbox2/execroot/__main__");
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "old");
    Path source = execRoot.getRelative("sdk/lib.dll");
    FileArtifactValue metadata = FileArtifactValue.createForTesting(source);
    SandboxInputs inputs = sandboxHelper.getSandboxInputs().withInputMetadata(unused -> metadata);
    ImmutableMap<Path, WorkerExecRoot> workers =
        ImmutableMap.of(
            workDir, newExecRoot(workDir, useInMemoryTracking),
            otherWorkDir, newExecRoot(otherWorkDir, useInMemoryTracking));

    for (int request = 0; request < 2; request++) {
      for (Map.Entry<Path, WorkerExecRoot> worker : workers.entrySet()) {
        worker
            .getValue()
            .createFileSystem(
                sandboxHelper.getWorkerFiles(),
                inputs,
                sandboxHelper.getSandboxOutputs(),
                new SynchronousTreeDeleter());
        assertThat(
                FileSystemUtils.readContent(
                    worker.getKey().getRelative("sdk/lib.dll"), ISO_8859_1))
            .isEqualTo("old");
      }
      clock.advanceMillis(1);
      editReadOnlyFile(workDir.getRelative("sdk/lib.dll"), "new");

      // The other request can have read the new contents.
      for (WorkerExecRoot worker : workers.values()) {
        assertThrows(
            IOException.class,
            () -> worker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs()));
      }
      assertThat(FileSystemUtils.readContent(source, ISO_8859_1)).isEqualTo("old");
    }
  }

  @Test
  public void editOfAHardLinkWithTheSameSizeAndModificationTimeReachesNoLaterRequest(
      @TestParameter boolean useInMemoryTracking, @TestParameter boolean inTheSameClockTick)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    Path otherWorkDir = execRoot.getRelative("sandbox2/execroot/__main__");
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "old");
    ImmutableMap<Path, WorkerExecRoot> workers =
        ImmutableMap.of(
            workDir, newExecRoot(workDir, useInMemoryTracking),
            otherWorkDir, newExecRoot(otherWorkDir, useInMemoryTracking));
    // The second request already checks the files of the first one.
    for (int request = 0; request < 2; request++) {
      for (WorkerExecRoot worker : workers.values()) {
        createFileSystemWithMetadata(worker, sandboxHelper);
      }
    }
    if (!inTheSameClockTick) {
      clock.advanceMillis(1);
      for (WorkerExecRoot worker : workers.values()) {
        createFileSystemWithMetadata(worker, sandboxHelper);
      }
      clock.advanceMillis(1);
    }
    Path staged = workDir.getRelative("sdk/lib.dll");
    long modificationTime = staged.getLastModifiedTimeNanos();
    editReadOnlyFile(staged, "bad");
    staged.setLastModifiedTimeNanos(modificationTime);

    for (WorkerExecRoot worker : workers.values()) {
      assertThrows(
          IOException.class,
          () -> worker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs()));
    }
    for (Map.Entry<Path, WorkerExecRoot> worker : workers.entrySet()) {
      createFileSystemWithMetadata(worker.getValue(), sandboxHelper);
      assertThat(
              FileSystemUtils.readContent(worker.getKey().getRelative("sdk/lib.dll"), ISO_8859_1))
          .isEqualTo("old");
    }
  }

  @Test
  public void copiesOutputsThatAreHardLinksToInputs(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("moved", "moved", "moved")
            .addAndCreateInputFile("linked", "linked", "linked")
            .addAndCreateInputFile("linked_in_tree", "linked_in_tree", "linked in tree")
            .addOutput("out/moved")
            .addOutput("out/linked")
            .addOutput("out/other")
            .addOutputDir("out/tree");
    WorkerExecRoot workerExecRoot = newExecRoot(workDir, useInMemoryTracking);

    for (int request = 0; request < 2; request++) {
      createFileSystemWithMetadata(workerExecRoot, sandboxHelper);
      workDir.getRelative("moved").renameTo(workDir.getRelative("out/moved"));
      workDir.getRelative("linked").createHardLink(workDir.getRelative("out/linked"));
      workDir.getRelative("out/tree/dir").createDirectoryAndParents();
      workDir
          .getRelative("linked_in_tree")
          .createHardLink(workDir.getRelative("out/tree/dir/linked"));
      clock.advanceMillis(1);
      sandboxHelper.createExecRootFile("out/other", "other");
      long otherNodeId = workDir.getRelative("out/other").stat().getNodeId();
      long movedNodeId = workDir.getRelative("out/moved").stat().getNodeId();

      workerExecRoot.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs());

      ImmutableMap<String, String> outputsByInput =
          ImmutableMap.of(
              "moved", "out/moved",
              "linked", "out/linked",
              "linked_in_tree", "out/tree/dir/linked");
      outputsByInput.forEach(
          (inputName, outputName) -> {
            Path input = execRoot.getRelative(inputName);
            Path output = execRoot.getRelative(outputName);
            try {
              assertThat(FileSystemUtils.readContent(output, ISO_8859_1))
                  .isEqualTo(FileSystemUtils.readContent(input, ISO_8859_1));
              // Like Bazel does for all outputs.
              output.chmod(0555);
              assertThat(input.isWritable()).isTrue();
              Path staged = workDir.getRelative(inputName);
              if (staged.exists()) {
                assertThat(output.stat().getNodeId()).isNotEqualTo(staged.stat().getNodeId());
              }
            } catch (IOException e) {
              throw new UncheckedIOException(e);
            }
          });
      assertThat(execRoot.getRelative("out/moved").stat().getNodeId()).isNotEqualTo(movedNodeId);
      // Other outputs are still moved.
      assertThat(execRoot.getRelative("out/other").stat().getNodeId()).isEqualTo(otherNodeId);
    }
  }

  @Test
  public void readsHardLinkedInputsOnceForAllWorkers(@TestParameter boolean useInMemoryTracking)
      throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "library");
    SandboxHelper withoutInput = new SandboxHelper(execRoot, workDir).addOutput("out/x");
    Path staged = workDir.getRelative("sdk/lib.dll");
    Path otherWorkDir = execRoot.getRelative("sandbox2/execroot/__main__");
    Path otherStaged = otherWorkDir.getRelative("sdk/lib.dll");
    WorkerExecRoot worker = newExecRoot(workDir, useInMemoryTracking);
    WorkerExecRoot otherWorker = newExecRoot(otherWorkDir, useInMemoryTracking);

    clock.advanceMillis(1);
    runRequests(worker, sandboxHelper);
    assertThat(readsOfCopies(fileSystem, "sdk/lib.dll")).isEqualTo(1);
    // The worker has this file open, so it can't be deleted on Windows.
    fileSystem.openFiles.add(staged.asFragment());

    for (int link = 0; link < 3; link++) {
      clock.advanceMillis(1);
      createFileSystemWithMetadata(otherWorker, sandboxHelper);
      assertIsHardLink("sdk/lib.dll", otherStaged);
      clock.advanceMillis(1);
      runRequests(worker, sandboxHelper);
      runRequests(otherWorker, sandboxHelper);
      createFileSystemWithMetadata(otherWorker, withoutInput);
      assertThat(otherStaged.exists()).isFalse();
      clock.advanceMillis(1);
      runRequests(worker, sandboxHelper);
      assertThat(readsOfCopies(fileSystem, "sdk/lib.dll")).isEqualTo(1);
    }

    // The files of a worker that has ended aren't deleted by the store.
    createFileSystemWithMetadata(otherWorker, sandboxHelper);
    clock.advanceMillis(1);
    otherWorkDir.deleteTree();
    otherWorker.releaseStoredInputs();
    clock.advanceMillis(1);
    runRequests(worker, sandboxHelper);
    assertThat(readsOfCopies(fileSystem, "sdk/lib.dll")).isEqualTo(2);
  }

  private void runRequests(WorkerExecRoot worker, SandboxHelper sandboxHelper) throws Exception {
    for (int request = 0; request < 2; request++) {
      createFileSystemWithMetadata(worker, sandboxHelper);
      worker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs());
    }
  }

  private long readsOfCopies(CopyingFileSystem fileSystem, String input) {
    PathFragment source = execRoot.getRelative(input).asFragment();
    return fileSystem.digestedFiles.stream().filter(file -> !file.equals(source)).count();
  }

  @Test
  public void exclusivelyOpenHardLinkedInputFailsNoRequest(
      @TestParameter boolean useInMemoryTracking) throws Exception {
    ManualClock clock = new ManualClock();
    CopyingFileSystem fileSystem = new CopyingFileSystem(clock);
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("sdk/lib.dll", "sdk/lib.dll", "old");
    Path staged = workDir.getRelative("sdk/lib.dll");
    Path otherWorkDir = execRoot.getRelative("sandbox2/execroot/__main__");
    Path otherStaged = otherWorkDir.getRelative("sdk/lib.dll");
    WorkerExecRoot worker = newExecRoot(workDir, useInMemoryTracking);
    WorkerExecRoot otherWorker = newExecRoot(otherWorkDir, useInMemoryTracking);

    clock.advanceMillis(1);
    createFileSystemWithMetadata(worker, sandboxHelper);
    long nodeId = staged.stat().getNodeId();
    long modificationTime = staged.getLastModifiedTimeNanos();
    clock.advanceMillis(1);
    // This changes the change time, so the file would have to be read again.
    staged.setLastModifiedTimeNanos(modificationTime);
    fileSystem.exclusivelyOpen.add(nodeId);
    worker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs());

    createFileSystemWithMetadata(worker, sandboxHelper);
    assertThat(staged.stat().getNodeId()).isEqualTo(nodeId);

    clock.advanceMillis(1);
    editReadOnlyFile(staged, "bad");
    staged.setLastModifiedTimeNanos(modificationTime);
    createFileSystemWithMetadata(otherWorker, sandboxHelper);
    assertThat(FileSystemUtils.readContent(otherStaged, ISO_8859_1)).isEqualTo("old");
    otherWorker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs());

    fileSystem.exclusivelyOpen.clear();
    assertThrows(
        IOException.class,
        () -> worker.copyOutputs(execRoot, sandboxHelper.getSandboxOutputs()));
    createFileSystemWithMetadata(worker, sandboxHelper);
    assertThat(FileSystemUtils.readContent(staged, ISO_8859_1)).isEqualTo("old");
  }

  private void assertIsHardLink(String stagedFile, Path source) throws IOException {
    assertThat(workDir.getRelative(stagedFile).stat(Symlinks.NOFOLLOW).getNodeId())
        .isEqualTo(source.stat(Symlinks.NOFOLLOW).getNodeId());
  }

  /** Like a tool that clears the read-only attribute to edit a file in place. */
  private static void editReadOnlyFile(Path file, String contents) throws IOException {
    file.setWritable(true);
    FileSystemUtils.writeContentAsLatin1(file, contents);
  }

  private WorkerExecRoot newExecRoot(Path workDir, boolean useInMemoryTracking) {
    return new WorkerExecRoot(
        workDir, execRoot, ImmutableList.of(), useInMemoryTracking, inputStore);
  }
}
