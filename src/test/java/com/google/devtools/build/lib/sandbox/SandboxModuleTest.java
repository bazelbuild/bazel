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

package com.google.devtools.build.lib.sandbox;

import static com.google.common.truth.Truth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assume.assumeTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.FutureTask;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link SandboxModule}. */
@RunWith(TestParameterInjector.class)
public final class SandboxModuleTest {

  private Scratch scratch;
  private Path sandboxBase;

  @Before
  public void setUp() throws Exception {
    scratch = new Scratch();
    sandboxBase = scratch.dir("/sandbox_base");
  }

  @Test
  public void checkSandboxBaseTopOnlyContainsPersistentDirs_persistentDirsSuccess()
      throws Exception {
    scratch.dir("/sandbox_base/_moved_trash_dir");
    scratch.dir("/sandbox_base/sandbox_stash");
    scratch.file("/sandbox_base/.DS_Store");

    SandboxModule.checkSandboxBaseTopOnlyContainsPersistentDirs(sandboxBase);
  }

  @Test
  public void
      checkSandboxBaseTopOnlyContainsPersistentDirs_withUnexpectedDirs_logsWarningWithoutCrashing()
          throws Exception {
    scratch.dir("/sandbox_base/_moved_trash_dir");
    scratch.dir("/sandbox_base/sandbox_stash");
    scratch.dir("/sandbox_base/linux-sandbox");

    // Must not throw IllegalStateException (issue #27892)
    SandboxModule.checkSandboxBaseTopOnlyContainsPersistentDirs(sandboxBase);
  }

  @Test
  public void checkSandboxBaseTopOnlyContainsPersistentDirs_withInaccessibleHelpers_cleansUp()
      throws Exception {
    Path helperDir = sandboxBase.getChild(SandboxHelpers.INACCESSIBLE_HELPER_DIR);
    helperDir.createDirectoryAndParents();
    helperDir.getChild("nested_file").createDirectoryAndParents();

    Path helperFile = sandboxBase.getChild(SandboxHelpers.INACCESSIBLE_HELPER_FILE);
    scratch.file(helperFile.getPathString(), "dummy content");

    SandboxModule.checkSandboxBaseTopOnlyContainsPersistentDirs(sandboxBase);

    assertThat(helperDir.exists()).isFalse();
    assertThat(helperFile.exists()).isFalse();
  }

  @Test
  public void cleanSandboxBaseTopOnlyContainsPersistentDirs_cleansUnexpectedDirsAndFiles()
      throws Exception {
    scratch.dir("/sandbox_base/_moved_trash_dir");
    scratch.dir("/sandbox_base/sandbox_stash");
    scratch.dir("/sandbox_base/linux-sandbox");
    scratch.file("/sandbox_base/stale_file.txt", "stale content");

    SandboxModule.cleanSandboxBaseTopOnlyContainsPersistentDirs(
        sandboxBase, new SynchronousTreeDeleter());

    assertThat(sandboxBase.getChild("_moved_trash_dir").exists()).isTrue();
    assertThat(sandboxBase.getChild("sandbox_stash").exists()).isTrue();
    assertThat(sandboxBase.getChild("linux-sandbox").exists()).isFalse();
    assertThat(sandboxBase.getChild("stale_file.txt").exists()).isFalse();

    SandboxModule.checkSandboxBaseTopOnlyContainsPersistentDirs(sandboxBase);
  }

  @Test
  public void cleanSandboxBaseOnFirstBuild_renameFails_fallsBackToSynchronousDeletion()
      throws Exception {
    FileSystem failingRenameFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            throw new IOException("Simulated overlayfs EXDEV on rename");
          }
        };
    Scratch failingScratch = new Scratch(failingRenameFs);
    Path failingSandboxBase = failingScratch.dir("/sandbox_base");
    Path trashBase = failingScratch.dir("/sandbox_base/_moved_trash_dir");
    failingScratch.file("/sandbox_base/_moved_trash_dir/stale_trash.txt", "stale");
    failingScratch.file("/sandbox_base/stale_sandbox.txt", "stale");

    SandboxModule sandboxModule = new SandboxModule();
    sandboxModule.treeDeleter = new AsynchronousTreeDeleter(trashBase);

    sandboxModule.cleanSandboxBaseOnFirstBuild(failingSandboxBase, trashBase, /* idleThreads= */ 4);

    assertThat(failingSandboxBase.exists()).isFalse();
    assertThat(sandboxModule.treeDeleter).isInstanceOf(AsynchronousTreeDeleter.class);
    sandboxModule.blazeShutdown();
  }

  @Test
  public void beforeCommand_clean_cleansSandboxStash() throws Exception {
    Path stashDir = scratch.dir("/sandbox_base/sandbox_stash/test_stash");
    scratch.file("/sandbox_base/sandbox_stash/test_stash/stale.txt", "stale");
    SandboxModule sandboxModule = new SandboxModule();
    sandboxModule.sandboxBase = sandboxBase;
    CommandEnvironment env = mock(CommandEnvironment.class);
    when(env.getCommandName()).thenReturn("clean");

    sandboxModule.beforeCommand(env);

    assertThat(stashDir.exists()).isFalse();
  }

  /** A file system on which {@link Path#deleteTree} blocks until it is released. */
  private static final class BlockingFileSystem extends JavaIoFileSystem {
    private final CountDownLatch deletionStarted = new CountDownLatch(1);
    private final CountDownLatch deletionsReleased = new CountDownLatch(1);

    BlockingFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public void deleteTree(PathFragment path) throws IOException {
      deletionStarted.countDown();
      // Like a real deletion, this doesn't react to interrupts.
      Uninterruptibles.awaitUninterruptibly(deletionsReleased);
      super.deleteTree(path);
    }
  }

  /** Starts a server with a stash, one running deletion and a full queue of pending ones. */
  private static SandboxModule createModuleWithPendingDeletions(
      BlockingFileSystem fs, Path sandboxBase) throws Exception {
    SandboxModule sandboxModule = new SandboxModule();
    sandboxModule.sandboxBase = sandboxBase;
    sandboxModule.treeDeleter =
        new AsynchronousTreeDeleter(
            sandboxBase.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR),
            /* maxPendingDeletions= */ 1);
    for (String name : new String[] {"linux-sandbox/1", "linux-sandbox/2", "sandbox_stash/a/1"}) {
      Path unreadable = sandboxBase.getRelative(name).getRelative("dir/unreadable");
      unreadable.createDirectoryAndParents();
      FileSystemUtils.writeIsoLatin1(unreadable.getChild("file"), "content");
      unreadable.chmod(0);
      unreadable.getParentDirectory().chmod(0);
    }
    sandboxModule.treeDeleter.deleteTree(sandboxBase.getRelative("linux-sandbox/1"));
    fs.deletionStarted.await();
    sandboxModule.treeDeleter.deleteTree(sandboxBase.getRelative("linux-sandbox/2"));
    assertThat(sandboxBase.getChild("linux-sandbox").delete()).isTrue();
    return sandboxModule;
  }

  // The sandbox base has a different name for each output base, so no later server may clean it up.
  @Test
  public void blazeShutdown_handsPendingDeletionsToAnotherProcess() throws Exception {
    assumeTrue(OS.getCurrent() != OS.WINDOWS);
    BlockingFileSystem fs = new BlockingFileSystem();
    Path tmpDir = TestUtils.createUniqueTmpDir(fs);
    Path ownSandboxBase = tmpDir.getRelative("shared/bazel-sandbox.1");
    SandboxModule sandboxModule = createModuleWithPendingDeletions(fs, ownSandboxBase);
    // Runs the command in the foreground, so that the test can check what it leaves.
    sandboxModule.daemonize = tmpDir.getChild("daemonize");
    FileSystemUtils.writeIsoLatin1(
        sandboxModule.daemonize,
        "#!/bin/sh",
        "while [ \"$1\" != -- ]; do shift; done",
        "shift 2",
        "exec \"$@\"");
    sandboxModule.daemonize.setExecutable(true);

    FutureTask<Void> shutdown = new FutureTask<>(sandboxModule::blazeShutdown, null);
    new Thread(shutdown).start();
    try {
      // Only ends with the timeout if the shutdown waits for a deletion in this process.
      shutdown.get(30, SECONDS);
      Path trashBase = ownSandboxBase.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
      assertThat(ownSandboxBase.getDirectoryEntries()).containsExactly(trashBase);
      assertThat(trashBase.getDirectoryEntries()).isEmpty();
    } finally {
      fs.deletionsReleased.countDown();
    }
  }

  @Test
  public void blazeShutdown_withoutDaemonize_deletesTrash(@TestParameter boolean daemonizeFails)
      throws Exception {
    assumeTrue(OS.getCurrent() != OS.WINDOWS);
    BlockingFileSystem fs = new BlockingFileSystem();
    Path tmpDir = TestUtils.createUniqueTmpDir(fs);
    Path ownSandboxBase = tmpDir.getRelative("shared/bazel-sandbox.1");
    SandboxModule sandboxModule = createModuleWithPendingDeletions(fs, ownSandboxBase);
    if (daemonizeFails) {
      sandboxModule.daemonize = tmpDir.getChild("does-not-exist");
    }
    fs.deletionsReleased.countDown();

    sandboxModule.blazeShutdown();

    Path trashBase = ownSandboxBase.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    assertThat(ownSandboxBase.getDirectoryEntries()).containsExactly(trashBase);
    assertThat(trashBase.getDirectoryEntries()).isEmpty();
  }
}
