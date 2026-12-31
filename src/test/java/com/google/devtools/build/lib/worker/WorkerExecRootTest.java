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
import static com.google.devtools.build.lib.vfs.Dirent.Type.SYMLINK;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static java.util.concurrent.TimeUnit.NANOSECONDS;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.sandbox.SynchronousTreeDeleter;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.CaseInsensitiveFileSystem;
import java.io.IOException;
import java.nio.charset.Charset;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link WorkerExecRoot}. */
@RunWith(JUnit4.class)
public class WorkerExecRootTest {

  private final RecordingFileSystem fileSystem = new RecordingFileSystem();

  /** The global execroot directory, where real files live. */
  private Path execRoot;
  /** The {@code workDir} directory of the worker. This is the CWD of the worker process. */
  private Path workDir;

  @Before
  public final void setupTestDirs() throws IOException {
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
  public void removesWhatARequestLeftBehind() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("replaced/in", "replaced/in", "input")
            .addAndCreateInputFile("deleted/in", "deleted/in", "input")
            .addAndCreateInputFile("moved/dir/in", "moved/dir/in", "input")
            .addAndCreateInputFile("a/b/c/in", "a/b/c/in", "input")
            .addInputFile("empty/in", null);
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);

    // Repeated, since the repairs also change the directories.
    for (int request = 0; request < 3; request++) {
      workDir.getRelative("replaced/in").delete();
      sandboxHelper.createExecRootFile("replaced/in", "bad");
      workDir.getRelative("deleted/in").delete();
      workDir.getRelative("moved/dir").renameTo(workDir.getRelative("moved/away"));
      sandboxHelper.createExecRootFile("a/b/c/undeclared", "bad");
      sandboxHelper.createExecRootFile("a/undeclared/file", "bad");
      FileSystemUtils.writeContentAsLatin1(workDir.getRelative("empty/in"), "bad");

      createFileSystem(workerExecRoot, sandboxHelper);

      for (String input :
          ImmutableList.of("replaced/in", "deleted/in", "moved/dir/in", "a/b/c/in")) {
        assertThat(workDir.getRelative(input).readSymbolicLink())
            .isEqualTo(execRoot.getRelative(input).asFragment());
      }
      assertThat(FileSystemUtils.readContent(workDir.getRelative("empty/in"), ISO_8859_1))
          .isEmpty();
      assertThat(workDir.getRelative("moved").getDirectoryEntries())
          .containsExactly(workDir.getRelative("moved/dir"));
      assertThat(workDir.getRelative("a").getDirectoryEntries())
          .containsExactly(workDir.getRelative("a/b"));
      assertThat(workDir.getRelative("a/b/c").getDirectoryEntries())
          .containsExactly(workDir.getRelative("a/b/c/in"));
    }
  }

  @Test
  public void keepsFilesNextToTheWorkDirWithoutTracking() throws Exception {
    testKeepsFilesNextToTheWorkDir(/* useInMemoryTracking= */ false);
  }

  @Test
  public void keepsFilesNextToTheWorkDirWithTracking() throws Exception {
    testKeepsFilesNextToTheWorkDir(/* useInMemoryTracking= */ true);

    // Neither reads them, nor anything else because of them.
    assertThat(fileSystem.directoriesRead).isEmpty();
    assertThat(fileSystem.symlinksRead).isEmpty();
  }

  /** Leaves in {@code fileSystem} what was read for the last request. */
  private void testKeepsFilesNextToTheWorkDir(boolean useInMemoryTracking) throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("lib/in", "lib/in", "input");
    WorkerExecRoot workerExecRoot =
        new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), useInMemoryTracking);
    createFileSystem(workerExecRoot, sandboxHelper);
    Path sandboxDir = workDir.getParentDirectory();
    Path nested = sandboxDir.getRelative("cache/dir/file");
    Path file = sandboxDir.getRelative("file");
    Path symlink = sandboxDir.getRelative("symlink");
    nested.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(nested, "nested");
    FileSystemUtils.writeContentAsLatin1(file, "file");
    symlink.createSymbolicLink(PathFragment.create("file"));

    for (int request = 0; request < 2; request++) {
      fileSystem.directoriesRead.clear();
      fileSystem.symlinksRead.clear();
      createFileSystem(workerExecRoot, sandboxHelper);

      assertThat(nested.exists()).isTrue();
      assertThat(file.exists()).isTrue();
      assertThat(symlink.isSymbolicLink()).isTrue();
      FileSystemUtils.writeContentAsLatin1(sandboxDir.getRelative("cache/new" + request), "new");
    }
  }

  @Test
  public void removesFileThatTheWorkerWritesWhileTheNextRequestIsPrepared() throws Exception {
    testRemovesLateFile(/* clockStepMillis= */ 0);
  }

  @Test
  public void removesFileWrittenAfterTheClockWasSetBackDuringPreparation() throws Exception {
    testRemovesLateFile(/* clockStepMillis= */ -500_000);
  }

  private void testRemovesLateFile(long clockStepMillis) throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("dir/in", "dir/in", "input")
            .addAndCreateInputFile("first", "first", "input");
    SandboxHelper second =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("dir/in", "dir/in")
            .addAndCreateInputFile("second", "second", "input");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, first);
    Path lateFile = workDir.getRelative("dir/late");
    fileSystem.writesAfterSymlink.put(workDir.getRelative("second").asFragment(), lateFile);
    fileSystem.clockStepBeforeWrite = clockStepMillis;

    createFileSystem(workerExecRoot, second);
    assertThat(lateFile.exists()).isTrue();
    createFileSystem(workerExecRoot, second);

    assertThat(lateFile.exists()).isFalse();
    assertThat(workDir.getRelative("dir/in").isSymbolicLink()).isTrue();
  }

  @Test
  public void removesFileWrittenInTheSameClockTickAsTheLastRead() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("dir/in", "dir/in", "input");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);
    Path input = workDir.getRelative("dir/in");
    Path lateFile = workDir.getRelative("dir/late");
    fileSystem.clock.ticks = false;
    input.delete();
    fileSystem.writesAfterSymlink.put(input.asFragment(), lateFile);

    createFileSystem(workerExecRoot, sandboxHelper);
    assertThat(lateFile.exists()).isTrue();
    fileSystem.clock.ticks = true;
    createFileSystem(workerExecRoot, sandboxHelper);

    assertThat(lateFile.exists()).isFalse();
  }

  @Test
  public void removesFileWrittenAfterTheClockWasSetBack() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("dir/in", "dir/in", "input")
            .addInputFile("dir/empty", null);
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);

    for (int request = 0; request < 3; request++) {
      fileSystem.clock.millis.addAndGet(-100_000);
      sandboxHelper.createExecRootFile("dir/undeclared", "bad");
      FileSystemUtils.writeContentAsLatin1(workDir.getRelative("dir/empty"), "bad");

      createFileSystem(workerExecRoot, sandboxHelper);

      assertThat(workDir.getRelative("dir").getDirectoryEntries())
          .containsExactly(workDir.getRelative("dir/in"), workDir.getRelative("dir/empty"));
      assertThat(workDir.getRelative("dir/empty").getFileSize()).isEqualTo(0);
    }
  }

  @Test
  public void doesNotCheckDirectoriesThatTheNextRequestDoesNotNeed() throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib/shared", "lib/shared", "input")
            .addAndCreateInputFile("lib/first", "lib/first", "input")
            .addAndCreateInputFile("first/in", "first/in", "input");
    SandboxHelper second =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("lib/shared", "lib/shared")
            .addAndCreateInputFile("second/in", "second/in", "input");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, first);
    for (String dir : ImmutableList.of("lib", "first")) {
      FileSystemUtils.writeContentAsLatin1(workDir.getRelative(dir + "/undeclared"), "bad");
    }

    createFileSystem(workerExecRoot, second);

    assertThat(fileSystem.symlinksRead)
        .containsExactly(
            workDir.getRelative("lib/shared").asFragment(),
            workDir.getRelative("lib/first").asFragment());
    assertThat(workDir.getDirectoryEntries())
        .containsExactly(workDir.getRelative("lib"), workDir.getRelative("second"));
    assertThat(workDir.getRelative("lib").getDirectoryEntries())
        .containsExactly(workDir.getRelative("lib/shared"));
  }

  @Test
  public void readsOnlyDirectoriesThatChangedSinceTheLastRequest() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib/a/in", "lib/a/in", "input")
            .addAndCreateInputFile("lib/b/in", "lib/b/in", "input")
            .addOutput("out/result");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);

    for (int request = 0; request < 3; request++) {
      sandboxHelper.createExecRootFile("out/result", "output");
      fileSystem.directoriesRead.clear();

      createFileSystem(workerExecRoot, sandboxHelper);

      assertThat(workDir.getRelative("out/result").exists()).isFalse();
      assertThat(fileSystem.directoriesRead)
          .containsExactly(workDir.getRelative("out").asFragment());
    }
  }

  @Test
  public void removesInputsOfAnotherDirectoryMovedOverOne() throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("dir/a/sub/in", "a", "a")
            .addAndCreateInputFile("dir/b/sub/in", "b", "b")
            .addInputFile("dir/b/sub/extra", "b");
    SandboxHelper second = new SandboxHelper(execRoot, workDir).addInputFile("dir/a/sub/in", "a");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, first);
    Path a = workDir.getRelative("dir/a");
    replaceWithSameChangeTimeOfSub(a, workDir.getRelative("dir/b"));

    createFileSystem(workerExecRoot, second);

    Path input = a.getRelative("sub/in");
    assertThat(a.getRelative("sub").getDirectoryEntries()).containsExactly(input);
    assertThat(input.readSymbolicLink()).isEqualTo(execRoot.getRelative("a").asFragment());
  }

  /** Moves {@code source} over {@code dir}, as if both had a "sub" with the same change time. */
  private void replaceWithSameChangeTimeOfSub(Path dir, Path source) throws IOException {
    Path sub = dir.getRelative("sub");
    long changeTime = sub.stat().getLastChangeTimeNanos();
    dir.deleteTree();
    source.renameTo(dir);
    // Directories that Bazel creates together can have the same change time.
    long now = fileSystem.clock.millis.get();
    fileSystem.clock.millis.addAndGet(NANOSECONDS.toMillis(changeTime) - 1 - now);
    sub.chmod(0755);
    fileSystem.clock.millis.addAndGet(now - NANOSECONDS.toMillis(changeTime));
    assertThat(sub.stat().getLastChangeTimeNanos()).isEqualTo(changeTime);
  }

  @Test
  public void checksMovedDirectoryAfterAnInterruptedRequest() throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("dir/a/sub/in", "a", "a")
            .addAndCreateInputFile("dir/b/sub/in", "b", "b");
    SandboxHelper interrupted = new SandboxHelper(execRoot, workDir).addInputFile("dir/in", "a");
    SandboxHelper last = new SandboxHelper(execRoot, workDir).addInputFile("dir/a/sub/in", "a");
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, first);
    Path a = workDir.getRelative("dir/a");
    Path sub = a.getRelative("sub");
    replaceWithSameChangeTimeOfSub(a, workDir.getRelative("dir/b"));

    assertThrows(
        InterruptedException.class,
        () ->
            workerExecRoot.createFileSystem(
                interrupted.getWorkerFiles(),
                interrupted.getSandboxInputs(),
                interrupted.getSandboxOutputs(),
                new SynchronousTreeDeleter() {
                  @Override
                  public void deleteTree(Path path) {
                    Thread.currentThread().interrupt();
                  }
                }));
    createFileSystem(workerExecRoot, last);

    assertThat(sub.getRelative("in").readSymbolicLink())
        .isEqualTo(execRoot.getRelative("a").asFragment());
  }

  @Test
  public void preparesTheNextRequestAfterOneThatFailedToCreateASymlink() throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("dir/both", "a")
            .addInputFile("dir/first", "a")
            .addInputFile("first/in", "a");
    SandboxHelper second =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("dir/both", "b")
            .addInputFile("dir/second", "b")
            .addInputFile("second/in", "b");
    String a = execRoot.getRelative("a").getPathString();
    String b = execRoot.getRelative("b").getPathString();

    for (String failing : ImmutableList.of("dir/both", "dir/second", "second/in")) {
      for (boolean retry : new boolean[] {false, true}) {
        workDir.deleteTree();
        WorkerExecRoot workerExecRoot =
            new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
        createFileSystem(workerExecRoot, first);
        fileSystem.failingSymlinks.add(workDir.getRelative(failing).asFragment());
        assertThrows(IOException.class, () -> createFileSystem(workerExecRoot, second));

        createFileSystem(workerExecRoot, retry ? second : first);

        assertThat(readSandbox())
            .isEqualTo(
                retry
                    ? ImmutableMap.of(
                        "dir", "", "dir/both", b, "dir/second", b, "second", "", "second/in", b)
                    : ImmutableMap.of(
                        "dir", "", "dir/both", a, "dir/first", a, "first", "", "first/in", a));
      }
    }
  }

  @Test
  public void replacesSourceDirectoryWithTreeArtifactAndBack() throws Exception {
    SandboxHelper sourceDirectory =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("pkg/dir", "source")
            .createWorkspaceDirFile("source/in", "source")
            .createWorkspaceDirFile("source/sub/in", "source");
    SandboxHelper treeArtifact =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("pkg/dir/in", "tree/in")
            .addInputFile("pkg/dir/sub/in", "tree/sub/in");
    Path source = execRoot.getRelative("source");
    long sourceChangeTime = source.stat().getLastChangeTimeNanos();
    long subChangeTime = source.getRelative("sub").stat().getLastChangeTimeNanos();
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);

    for (int round = 0; round < 2; round++) {
      createFileSystem(workerExecRoot, sourceDirectory);
      assertThat(readSandbox()).containsExactly("pkg", "", "pkg/dir", source.getPathString());

      createFileSystem(workerExecRoot, treeArtifact);
      assertThat(readSandbox())
          .containsExactly(
              "pkg", "",
              "pkg/dir", "",
              "pkg/dir/in", execRoot.getRelative("tree/in").getPathString(),
              "pkg/dir/sub", "",
              "pkg/dir/sub/in", execRoot.getRelative("tree/sub/in").getPathString());
    }

    assertThat(source.stat().getLastChangeTimeNanos()).isEqualTo(sourceChangeTime);
    assertThat(source.getRelative("sub").stat().getLastChangeTimeNanos()).isEqualTo(subChangeTime);
    for (String file : ImmutableList.of("in", "sub/in")) {
      assertThat(FileSystemUtils.readContent(source.getRelative(file), ISO_8859_1))
          .isEqualTo("source");
    }
  }

  @Test
  public void keepsEmptyInputsThatAreNewInALaterRequest() throws Exception {
    SandboxHelper first =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("pkg/in", "pkg/in", "input");
    SandboxHelper later =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("pkg/in", "pkg/in")
            .addInputFile("pkg/__init__.py", null);
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, first);
    createFileSystem(workerExecRoot, later);
    createFileSystem(workerExecRoot, later);
    assertThat(fileSystem.deleted).isEmpty();
    fileSystem.directoriesRead.clear();

    for (int request = 0; request < 4; request++) {
      createFileSystem(workerExecRoot, later);
    }

    assertThat(fileSystem.deleted).isEmpty();
    assertThat(fileSystem.directoriesRead).isEmpty();
  }

  @Test
  public void createsEmptyInputsAgainThatTheWorkerChanged() throws Exception {
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("dir/truncated", "dir/truncated", "input")
            .addInputFile("dir/written", null)
            .addInputFile("dir/readonly", null)
            .addInputFile("dir/executable", null)
            .addInputFile("dir/link", null);
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);
    Path truncated = workDir.getRelative("dir/truncated");
    Path written = workDir.getRelative("dir/written");
    Path readonly = workDir.getRelative("dir/readonly");
    Path executable = workDir.getRelative("dir/executable");
    Path link = workDir.getRelative("dir/link");

    for (int request = 0; request < 3; request++) {
      FileSystemUtils.writeContentAsLatin1(written, "bad");
      readonly.chmod(0444);
      executable.chmod(0755);
      if (request == 1) {
        truncated.delete();
        FileSystemUtils.createEmptyFile(truncated);
        link.delete();
        link.createSymbolicLink(execRoot.getRelative("dir/truncated"));
      }

      createFileSystem(workerExecRoot, sandboxHelper);

      assertThat(truncated.isSymbolicLink()).isTrue();
      if (OS.getCurrent() != OS.WINDOWS) {
        assertThat(executable.isExecutable()).isFalse();
      }
      for (Path empty : ImmutableList.of(written, readonly, link)) {
        assertThat(empty.isSymbolicLink()).isFalse();
        assertThat(empty.getFileSize()).isEqualTo(0);
        assertThat(empty.isWritable()).isTrue();
      }
    }
  }

  @Test
  public void copiesInputAgainAfterItsSourceChanged() throws Exception {
    fileSystem.copiesInsteadOfSymlinks = true;
    SandboxHelper sandboxHelper =
        new SandboxHelper(execRoot, workDir)
            .addAndCreateInputFile("lib.h", "lib.h", "old")
            .addAndCreateInputFile("empty.h", "empty.h", "")
            .addAndCreateInputFile("target.h", "target.h", "old")
            .addSymlink("symlink.h", execRoot.getRelative("target.h").getPathString());
    WorkerExecRoot workerExecRoot = new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
    createFileSystem(workerExecRoot, sandboxHelper);

    for (String source : ImmutableList.of("lib.h", "empty.h", "target.h")) {
      FileSystemUtils.writeContentAsLatin1(execRoot.getRelative(source), "new");
    }
    createFileSystem(workerExecRoot, sandboxHelper);

    for (String input : ImmutableList.of("lib.h", "empty.h", "symlink.h")) {
      assertThat(workDir.getRelative(input).isSymbolicLink()).isFalse();
      assertThat(FileSystemUtils.readContent(workDir.getRelative(input), ISO_8859_1))
          .isEqualTo("new");
    }
  }

  @Test
  public void cleansDirectoryWithTwoSpellingsOnCaseInsensitiveFileSystem() throws Exception {
    testCleansDirectoryWithTwoSpellings(/* parentChanges= */ false);
  }

  @Test
  public void cleansDirectoryWithTwoSpellingsWhoseParentChanged() throws Exception {
    testCleansDirectoryWithTwoSpellings(/* parentChanges= */ true);
  }

  private void testCleansDirectoryWithTwoSpellings(boolean parentChanges) throws Exception {
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Path execRoot = caseInsensitiveFs.getPath(this.execRoot.asFragment());
    Path workDir = caseInsensitiveFs.getPath(this.workDir.asFragment());
    SandboxHelper upperCase =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("Dir/sub/a", "a", "input");
    SandboxHelper lowerCase =
        new SandboxHelper(execRoot, workDir).addAndCreateInputFile("dir/sub/b", "b", "input");
    SandboxHelper both =
        new SandboxHelper(execRoot, workDir)
            .addInputFile("Dir/sub/a", "a")
            .addInputFile("dir/sub/b", "b");
    Path sub = workDir.getRelative("Dir/sub");
    Dirent a = new Dirent("a", SYMLINK);
    Dirent b = new Dirent("b", SYMLINK);

    for (var next :
        ImmutableMap.of(both, List.of(a, b), upperCase, List.of(a), lowerCase, List.of(b))
            .entrySet()) {
      workDir.deleteTree();
      WorkerExecRoot workerExecRoot =
          new WorkerExecRoot(workDir, execRoot, ImmutableList.of(), true);
      createFileSystem(workerExecRoot, both);
      if (parentChanges) {
        FileSystemUtils.writeContentAsLatin1(workDir.getRelative("undeclared"), "bad");
      }
      createFileSystem(workerExecRoot, next.getKey());
      assertThat(sub.readdir(Symlinks.NOFOLLOW)).containsExactlyElementsIn(next.getValue());

      createFileSystem(workerExecRoot, both);
      FileSystemUtils.writeContentAsLatin1(sub.getRelative("undeclared"), "bad");
      createFileSystem(workerExecRoot, both);
      assertThat(sub.readdir(Symlinks.NOFOLLOW)).containsExactly(a, b);
    }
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

  private static void createFileSystem(WorkerExecRoot workerExecRoot, SandboxHelper sandboxHelper)
      throws Exception {
    workerExecRoot.createFileSystem(
        sandboxHelper.getWorkerFiles(),
        sandboxHelper.getSandboxInputs(),
        sandboxHelper.getSandboxOutputs(),
        new SynchronousTreeDeleter());
  }

  /** Maps every path in the sandbox to its symlink target, or to "" if it is not a symlink. */
  private Map<String, String> readSandbox() throws IOException {
    Map<String, String> contents = new HashMap<>();
    for (Path path : FileSystemUtils.traverseTree(workDir, ignored -> true)) {
      contents.put(
          path.relativeTo(workDir).getPathString(),
          path.isSymbolicLink() ? path.readSymbolicLink().getPathString() : "");
    }
    return contents;
  }

  /** Advances whenever it is read if {@code ticks}, so that no two changes have the same time. */
  private static final class TickingClock implements Clock {
    private final AtomicLong millis = new AtomicLong(1_000_000);
    private boolean ticks = true;

    @Override
    public long currentTimeMillis() {
      return ticks ? millis.incrementAndGet() : millis.get();
    }

    @Override
    public long nanoTime() {
      return MILLISECONDS.toNanos(currentTimeMillis());
    }
  }

  private static final class RecordingFileSystem extends InMemoryFileSystem {
    private final TickingClock clock;
    // Files to write right after a symlink was created, like a running worker could.
    private final Map<PathFragment, Path> writesAfterSymlink = new HashMap<>();
    private long clockStepBeforeWrite = 0;
    private final Set<PathFragment> failingSymlinks = new HashSet<>();
    private final List<PathFragment> directoriesRead = new ArrayList<>();
    private final List<PathFragment> symlinksRead = new ArrayList<>();
    private final List<PathFragment> deleted = new ArrayList<>();
    // Like Windows without --windows_enable_symlinks.
    private boolean copiesInsteadOfSymlinks = false;

    RecordingFileSystem() {
      this(new TickingClock());
    }

    private RecordingFileSystem(TickingClock clock) {
      super(clock, DigestHashFunction.SHA256);
      this.clock = clock;
    }

    @Override
    public PathFragment readSymbolicLink(PathFragment path) throws IOException {
      symlinksRead.add(path);
      return super.readSymbolicLink(path);
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      boolean wasDeleted = super.delete(path);
      if (wasDeleted) {
        deleted.add(path);
      }
      return wasDeleted;
    }

    @Override
    public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
        throws IOException {
      directoriesRead.add(path);
      return super.readdir(path, followSymlinks);
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return !copiesInsteadOfSymlinks;
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      if (copiesInsteadOfSymlinks) {
        FileSystemUtils.copyFile(getPath(targetFragment), getPath(linkPath));
        return;
      }
      if (failingSymlinks.remove(linkPath)) {
        throw new IOException("cannot create " + linkPath);
      }
      super.createSymbolicLink(linkPath, targetFragment, type);
      Path newFile = writesAfterSymlink.remove(linkPath);
      if (newFile != null) {
        clock.millis.addAndGet(clockStepBeforeWrite);
        FileSystemUtils.writeContentAsLatin1(newFile, "late");
      }
    }
  }
}
