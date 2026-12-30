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
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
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

  @Before
  public final void setupTestDirs() throws IOException {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path testRoot = fileSystem.getPath(TestUtils.tmpDir());
    testRoot.createDirectoryAndParents();

    execRoot = testRoot.getRelative("workspace");
    execRoot.createDirectory();
    workDir = execRoot.getRelative("sandbox/execroot/__main__");
    workDir.createDirectoryAndParents();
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);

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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
            sandboxHelper.workDir, sandboxHelper.execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib.jar", "lib.jar", "lib")
            .addAndCreateInputFile("app.jar", "app.jar", "old");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), useInMemoryTracking);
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

      assertThat(fileSystem.digestedFiles).containsNoDuplicates();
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
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "lib");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), useInMemoryTracking);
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
    setupTestDirs(new CopyingFileSystem(clock));
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "old");
    if (isWorkerFile) {
      sandboxHelper.addWorkerFile("lib.jar");
    }
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), useInMemoryTracking);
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
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("tool.db", "tool.db", "tool");
    if (isWorkerFile) {
      sandboxHelper.addWorkerFile("tool.db");
    }
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), useInMemoryTracking);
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
    setupTestDirs(fileSystem);
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib.jar", "lib.jar", "lib");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(
            workDir, execRoot, ImmutableList.of(), /* useInMemoryTracking= */ true);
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
            input -> FileArtifactValue.createForTesting(inputs.getFiles().get(input))),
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
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), false);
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
            workDir, execRoot, ImmutableList.of(), /* useInMemoryTracking= */ true);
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
}
