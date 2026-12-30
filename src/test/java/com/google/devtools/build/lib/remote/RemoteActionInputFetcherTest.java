// Copyright 2019 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;

import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.SymlinkNode;
import build.bazel.remote.execution.v2.Tree;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Maps;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.ActionInputMap;
import com.google.devtools.build.lib.actions.ActionInputPrefetcher.Priority;
import com.google.devtools.build.lib.actions.ActionInputPrefetcher.Reason;
import com.google.devtools.build.lib.actions.ActionOutputDirectoryHelper;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileContentsProxy;
import com.google.devtools.build.lib.actions.FileStatusWithMetadata;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.options.RemoteOutputsMode;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.InMemoryCacheClient;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.SkyFunction;
import java.io.FileNotFoundException;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RemoteActionInputFetcher}. */
@RunWith(JUnit4.class)
public class RemoteActionInputFetcherTest extends ActionInputPrefetcherTestBase {
  private static final RemoteOutputChecker DUMMY_REMOTE_OUTPUT_CHECKER =
      new RemoteOutputChecker("build", RemoteOutputsMode.MINIMAL, ImmutableList.of());

  private DigestUtil digestUtil;

  @Override
  public void setUp() throws IOException {
    super.setUp();
    Path dev = fs.getPath("/dev");
    dev.createDirectory();
    dev.setWritable(false);
    digestUtil = new DigestUtil(SyscallCache.NO_CACHE, HASH_FUNCTION);
  }

  @Override
  protected AbstractActionInputPrefetcher createPrefetcher(Map<HashCode, byte[]> cas) {
    CombinedCache combinedCache = newCombinedCache(digestUtil, cas);
    return new RemoteActionInputFetcher(
        new Reporter(new EventBusEventHandler(eventBus)),
        "none",
        "none",
        combinedCache,
        execRoot,
        tempPathGenerator,
        DUMMY_REMOTE_OUTPUT_CHECKER,
        ActionOutputDirectoryHelper.createForTesting(),
        OutputPermissions.READONLY);
  }

  @Test
  public void testStagingVirtualActionInput() throws Exception {
    // arrange
    CombinedCache combinedCache = newCombinedCache(digestUtil, new HashMap<>());
    RemoteActionInputFetcher actionInputFetcher =
        new RemoteActionInputFetcher(
            new Reporter(EventBusEventHandler.createWithNewEventBus()),
            "none",
            "none",
            combinedCache,
            execRoot,
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);
    VirtualActionInput a = ActionsTestUtil.createVirtualActionInput("file1", "hello world");

    // act
    wait(
        actionInputFetcher.prefetchFilesInterruptibly(
            action,
            ImmutableList.of(a),
            (ActionInput unused) -> null,
            Priority.MEDIUM,
            Reason.INPUTS));

    // assert
    Path p = execRoot.getRelative(a.getExecPath());
    assertThat(FileSystemUtils.readContent(p, StandardCharsets.UTF_8)).isEqualTo("hello world");
    assertThat(p.isExecutable()).isTrue();
    assertThat(actionInputFetcher.downloadedFiles()).isEmpty();
    assertThat(actionInputFetcher.downloadsInProgress()).isEmpty();
  }

  @Test
  public void testStagingEmptyVirtualActionInput() throws Exception {
    // arrange
    CombinedCache combinedCache = newCombinedCache(digestUtil, new HashMap<>());
    RemoteActionInputFetcher actionInputFetcher =
        new RemoteActionInputFetcher(
            new Reporter(EventBusEventHandler.createWithNewEventBus()),
            "none",
            "none",
            combinedCache,
            execRoot,
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);

    // act
    wait(
        actionInputFetcher.prefetchFilesInterruptibly(
            action,
            ImmutableList.of(VirtualActionInput.EMPTY_MARKER),
            (ActionInput unused) -> null,
            Priority.MEDIUM,
            Reason.INPUTS));

    // assert that nothing happened
    assertThat(actionInputFetcher.downloadedFiles()).isEmpty();
    assertThat(actionInputFetcher.downloadsInProgress()).isEmpty();
  }

  @Test
  public void prefetchFiles_missingFiles_failsWithSpecificMessage() throws Exception {
    Map<ActionInput, FileArtifactValue> metadata = new HashMap<>();
    Artifact a = createRemoteArtifact("file1", "hello world", metadata, /* cas= */ new HashMap<>());
    AbstractActionInputPrefetcher prefetcher = createPrefetcher(new HashMap<>());

    var error =
        assertThrows(
            BulkTransferException.class,
            () ->
                wait(
                    prefetcher.prefetchFilesInterruptibly(
                        action,
                        ImmutableList.of(a),
                        metadata::get,
                        Priority.MEDIUM,
                        Reason.INPUTS)));

    assertThat(prefetcher.downloadedFiles()).isEmpty();
    assertThat(prefetcher.downloadsInProgress()).isEmpty();
    var m = metadata.get(a);
    var digest = DigestUtil.buildDigest(m.getDigest(), m.getSize());
    assertThat(error)
        .hasMessageThat()
        .contains(String.format("%s/%s", digest.getHash(), digest.getSizeBytes()));
  }

  @Test
  public void prefetchFiles_remoteRepository_preservesExecutableBits() throws Exception {
    byte[] contents = "contents".getBytes(StandardCharsets.UTF_8);
    var digest = digestUtil.compute(contents);
    var cache =
        newCombinedCache(
            digestUtil, Map.of(HashCode.fromBytes(DigestUtil.toBinaryDigest(digest)), contents));
    var externalDir = PathFragment.create("/output_base/external");
    var overlayFs = new RemoteExternalOverlayFileSystem(externalDir, fs);
    var reporter = new Reporter(new EventBusEventHandler(eventBus));
    var prefetcher =
        new RemoteActionInputFetcher(
            reporter,
            "none",
            "none",
            cache,
            overlayFs.getPath(execRoot.asFragment()),
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.WRITABLE);
    overlayFs.beforeCommand(
        cache, prefetcher, reporter, "none", "none", () -> null, Duration.ofHours(1));
    try {
      var root = Directory.newBuilder();
      for (String name : ImmutableList.of("plain.txt", "run.sh", "helper.bzl")) {
        root.addFiles(
            FileNode.newBuilder()
                .setName(name)
                .setDigest(digest)
                .setIsExecutable(name.equals("run.sh")));
      }
      var repo = RepositoryName.create("repo");
      assertThat(
              overlayFs.injectRemoteRepo(
                  repo,
                  Tree.newBuilder().setRoot(root).build(),
                  "marker",
                  mock(SkyFunction.Environment.class)))
          .isTrue();
      // helper.bzl is prefetched before the repository's presence marker is installed.
      assertThat(fs.getPath(externalDir.getRelative("repo/helper.bzl")).isExecutable()).isFalse();
      for (var node : root.getFilesList()) {
        var path = externalDir.getRelative("repo").getRelative(node.getName());
        var metadata = ((FileStatusWithMetadata) overlayFs.getPath(path).stat()).getMetadata();
        wait(
            prefetcher.prefetchFilesInterruptibly(
                action,
                ImmutableList.of(ActionInputHelper.fromPath(path)),
                unused -> metadata,
                Priority.MEDIUM,
                Reason.INPUTS));
        var localPath = fs.getPath(path);
        assertThat(localPath.isExecutable()).isEqualTo(node.getIsExecutable());
        assertThat(localPath.isWritable()).isFalse();
        assertThat(metadata.getContentsProxy())
            .isEqualTo(FileContentsProxy.create(localPath.stat()));
      }
      overlayFs.ensureMaterialized(repo, /* requester= */ null);
      assertThat(overlayFs.getPath(externalDir.getRelative("repo/plain.txt")).isExecutable())
          .isFalse();
      assertThat(overlayFs.getPath(externalDir.getRelative("repo/run.sh")).isExecutable()).isTrue();
    } finally {
      overlayFs.afterCommand();
    }
  }

  @Test
  public void readRepoFile_whileMaterializationMovesItIntoPlace_waitsForMove() throws Exception {
    byte[] contents = "contents".getBytes(StandardCharsets.UTF_8);
    var digest = digestUtil.compute(contents);
    var cache =
        newCombinedCache(
            digestUtil, Map.of(HashCode.fromBytes(DigestUtil.toBinaryDigest(digest)), contents));
    var externalDir = PathFragment.create("/output_base/external");
    var overlayFs = new RemoteExternalOverlayFileSystem(externalDir, fs);
    var reporter = new Reporter(new EventBusEventHandler(eventBus));
    var prefetcher =
        new RemoteActionInputFetcher(
            reporter,
            "none",
            "none",
            cache,
            overlayFs.getPath(execRoot.asFragment()),
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.WRITABLE);
    var buildFile = externalDir.getRelative("repo/BUILD.bazel");
    var readContents = new AtomicReference<byte[]>();
    var reader =
        new TestThread(
            () -> readContents.set(FileSystemUtils.readContent(overlayFs.getPath(buildFile))));
    // Windows renames a file through a handle with delete access. The file is visible at its new
    // path before that handle is closed, but can't be opened by java.io in between.
    var renameHandleOpen = new AtomicBoolean();
    doAnswer(
            invocation -> {
              if (!invocation.getArgument(1).equals(buildFile)) {
                return invocation.callRealMethod();
              }
              renameHandleOpen.set(true);
              try {
                var result = invocation.callRealMethod();
                reader.start();
                // Keep the handle open until the reader has either finished or waits for a lock.
                awaitFinishedOrWaitingForLock(reader);
                return result;
              } finally {
                renameHandleOpen.set(false);
              }
            })
        .when(fs)
        .renameTo(any(), any());
    doAnswer(
            invocation -> {
              if (invocation.getArgument(0).equals(buildFile) && renameHandleOpen.get()) {
                throw new FileNotFoundException(
                    buildFile
                        + " (The process cannot access the file because it is being used by"
                        + " another process)");
              }
              return invocation.callRealMethod();
            })
        .when(fs)
        .getInputStream(any());
    overlayFs.beforeCommand(
        cache,
        prefetcher,
        reporter,
        "none",
        "none",
        () -> null,
        Duration.ofHours(1));
    try {
      var repo = RepositoryName.create("repo");
      var root =
          Directory.newBuilder()
              .addFiles(FileNode.newBuilder().setName("BUILD.bazel").setDigest(digest));
      assertThat(
              overlayFs.injectRemoteRepo(
                  repo,
                  Tree.newBuilder().setRoot(root).build(),
                  "marker",
                  mock(SkyFunction.Environment.class)))
          .isTrue();

      overlayFs.ensureMaterialized(repo, /* requester= */ null);

      reader.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
      assertThat(readContents.get()).isEqualTo(contents);
    } finally {
      overlayFs.afterCommand();
    }
  }

  @Test
  public void rewoundActionOutput_execRootOnOverlayFileSystem_redownloaded() throws Exception {
    Map<ActionInput, FileArtifactValue> metadata = new HashMap<>();
    Map<HashCode, byte[]> cas = new HashMap<>();
    Artifact a = createRemoteArtifact("file", "hello world", metadata, cas);
    // When the remote repo contents cache is enabled, the exec root lies on the file system
    // overlaying the host file system that downloads are written to.
    RemoteExternalOverlayFileSystem overlayFs =
        new RemoteExternalOverlayFileSystem(PathFragment.create("/output_base/external"), fs);
    RemoteActionInputFetcher actionInputFetcher =
        new RemoteActionInputFetcher(
            new Reporter(new EventBusEventHandler(eventBus)),
            "none",
            "none",
            newCombinedCache(digestUtil, cas),
            overlayFs.getPath(execRoot.getPathString()),
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);

    wait(
        actionInputFetcher.prefetchFilesInterruptibly(
            action, metadata.keySet(), metadata::get, Priority.MEDIUM, Reason.INPUTS));
    assertThat(FileSystemUtils.readContent(a.getPath(), StandardCharsets.UTF_8))
        .isEqualTo("hello world");

    // Rewinding deletes the output and requires it to be downloaded again.
    a.getPath().delete();
    actionInputFetcher.handleRewoundActionOutputs(ImmutableList.of(a));

    wait(
        actionInputFetcher.prefetchFilesInterruptibly(
            action, metadata.keySet(), metadata::get, Priority.MEDIUM, Reason.INPUTS));
    assertThat(FileSystemUtils.readContent(a.getPath(), StandardCharsets.UTF_8))
        .isEqualTo("hello world");
  }

  @Test
  public void prefetchFiles_execRootOnOverlayFileSystem_replacesParentFile() throws Exception {
    Map<ActionInput, FileArtifactValue> metadata = new HashMap<>();
    Map<HashCode, byte[]> cas = new HashMap<>();
    Artifact a = createRemoteArtifact("dir/file", "hello world", metadata, cas);
    FileSystemUtils.writeContent(a.getPath().getParentDirectory(), StandardCharsets.UTF_8, "stale");
    RemoteExternalOverlayFileSystem overlayFs =
        new RemoteExternalOverlayFileSystem(PathFragment.create("/output_base/external"), fs);
    RemoteActionInputFetcher actionInputFetcher =
        new RemoteActionInputFetcher(
            new Reporter(new EventBusEventHandler(eventBus)),
            "none",
            "none",
            newCombinedCache(digestUtil, cas),
            overlayFs.getPath(execRoot.getPathString()),
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);

    wait(
        actionInputFetcher.prefetchFilesInterruptibly(
            action, metadata.keySet(), metadata::get, Priority.MEDIUM, Reason.INPUTS));

    assertThat(FileSystemUtils.readContent(a.getPath(), StandardCharsets.UTF_8))
        .isEqualTo("hello world");
  }

  @Test
  public void createSymbolicLink_whileTargetIsMovedIntoPlace_waitsForMove() throws Exception {
    assertSymlinkWaitsForPrefetchOfItsTarget("file", /* resolvedPath= */ null);
  }

  @Test
  public void createSymbolicLink_targetBelowSymlinkToDirectory_waitsForMove() throws Exception {
    Path outputRoot = artifactRoot.getRoot().asPath();
    outputRoot.getChild("dirlink").createSymbolicLink(outputRoot);

    assertSymlinkWaitsForPrefetchOfItsTarget("dirlink/file", /* resolvedPath= */ null);
  }

  @Test
  public void createSymbolicLink_whileTargetIsReplacedByCopy_waitsForCopy() throws Exception {
    assertSymlinkWaitsForPrefetchOfItsTarget(
        "file", artifactRoot.getRoot().asPath().getChild("target").asFragment());
  }

  @Test
  public void prefetchFiles_whileSymlinkInChainIsReplacedByCopy_waitsForCopy() throws Exception {
    byte[] contents = "contents".getBytes(StandardCharsets.UTF_8);
    var digest = digestUtil.compute(contents);
    var cache =
        newCombinedCache(
            digestUtil, Map.of(HashCode.fromBytes(DigestUtil.toBinaryDigest(digest)), contents));
    var externalDir = PathFragment.create("/output_base/external");
    var overlayFs = new RemoteExternalOverlayFileSystem(externalDir, fs);
    var reporter = new Reporter(new EventBusEventHandler(eventBus));
    var prefetcher =
        new RemoteActionInputFetcher(
            reporter,
            "none",
            "none",
            cache,
            overlayFs.getPath(execRoot.asFragment()),
            tempPathGenerator,
            DUMMY_REMOTE_OUTPUT_CHECKER,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);
    emulateFileSystemWithoutNativeSymlinks();
    // The repo contains the chain of symlinks link -> dir/link -> file.
    var dir =
        Directory.newBuilder()
            .addSymlinks(SymlinkNode.newBuilder().setName("link").setTarget("../file"))
            .build();
    var tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(FileNode.newBuilder().setName("file").setDigest(digest))
                    .addDirectories(
                        DirectoryNode.newBuilder()
                            .setName("dir")
                            .setDigest(digestUtil.compute(dir)))
                    .addSymlinks(SymlinkNode.newBuilder().setName("link").setTarget("dir/link")))
            .addChildren(dir)
            .build();
    var link = externalDir.getRelative("repo/link");
    var linkInDir = externalDir.getRelative("repo/dir/link");
    // Materializing the directory for another action replaces dir/link even if it exists already.
    var materializingThread =
        new TestThread(() -> overlayFs.ensureSubtreeMaterialized(linkInDir.getParentDirectory()));
    // On Windows, a file can't be opened by others while it is being written. The writer keeps its
    // handle open until the prefetch has tried to open dir/link.
    var openAttempt = new ReentrantReadWriteLock();
    var handleOpen = new AtomicBoolean();
    doAnswer(
            invocation -> {
              if (materializingThread.getState() != Thread.State.NEW) {
                return invocation.callRealMethod();
              }
              openAttempt.writeLock().lock();
              try {
                materializingThread.start();
                awaitFinishedOrWaitingForLock(materializingThread);
                if (handleOpen.get()) {
                  throw new FileNotFoundException(
                      linkInDir
                          + " (The process cannot access the file because it is being used by"
                          + " another process)");
                }
                return invocation.callRealMethod();
              } finally {
                openAttempt.writeLock().unlock();
              }
            })
        .when(fs)
        .getInputStream(linkInDir);
    doAnswer(
            invocation -> {
              var out = (OutputStream) invocation.callRealMethod();
              if (materializingThread.isAlive()) {
                handleOpen.set(true);
                openAttempt.readLock().lock();
                openAttempt.readLock().unlock();
                handleOpen.set(false);
              }
              return out;
            })
        .when(fs)
        .getOutputStream(eq(linkInDir), anyBoolean(), anyBoolean());
    overlayFs.beforeCommand(
        cache, prefetcher, reporter, "none", "none", () -> null, Duration.ofHours(1));
    try {
      assertThat(
              overlayFs.injectRemoteRepo(
                  RepositoryName.create("repo"),
                  tree,
                  "marker",
                  mock(SkyFunction.Environment.class)))
          .isTrue();
      var metadata = ((FileStatusWithMetadata) overlayFs.getPath(link).stat()).getMetadata();

      wait(
          prefetcher.prefetchFilesInterruptibly(
              action,
              ImmutableList.of(ActionInputHelper.fromPath(link)),
              unused -> metadata,
              Priority.MEDIUM,
              Reason.INPUTS));

      materializingThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
      for (var path : ImmutableList.of(link, linkInDir)) {
        assertThat(FileSystemUtils.readContent(fs.getPath(path))).isEqualTo(contents);
      }
    } finally {
      overlayFs.afterCommand();
    }
  }

  /**
   * Creates a symlink to an input in one action while the input is being put in place for another
   * one, on a file system that copies the target of a symlink.
   *
   * @param target the path of the input below the output root, through which it is linked to
   * @param resolvedPath the path of the file that the input is a symlink to, if any
   */
  private void assertSymlinkWaitsForPrefetchOfItsTarget(
      String target, @Nullable PathFragment resolvedPath) throws Exception {
    Map<ActionInput, FileArtifactValue> metadata = new HashMap<>();
    Map<HashCode, byte[]> cas = new HashMap<>();
    Artifact input = createRemoteArtifact("file", "hello world", resolvedPath, metadata, cas);
    PathFragment inputPath = input.getPath().asFragment();
    var prefetcher = (RemoteActionInputFetcher) createPrefetcher(cas);
    emulateFileSystemWithoutNativeSymlinks();
    if (resolvedPath != null) {
      // The action that creates the input doesn't wait for its target to be downloaded.
      input.getPath().createSymbolicLink(resolvedPath);
    }
    var actionFs =
        new RemoteActionFileSystem(
            fs,
            execRoot.asFragment(),
            artifactRoot.getExecPathString(),
            new ActionInputMap(0),
            prefetcher);
    Path outputRoot = artifactRoot.getRoot().asPath();
    actionFs.getPath(outputRoot.asFragment()).createDirectoryAndParents();
    Path link = outputRoot.getChild("link");
    PathFragment targetPath = outputRoot.getRelative(target).asFragment();
    var linkingThread =
        new TestThread(() -> actionFs.getPath(link.asFragment()).createSymbolicLink(targetPath));
    // On Windows, a file that is being renamed or copied is visible at its new path before the
    // handle used for that is closed, but can't be opened by others in between.
    var handleOpen = new AtomicBoolean();
    doAnswer(
            invocation -> {
              handleOpen.set(true);
              var result = invocation.callRealMethod();
              linkingThread.start();
              awaitFinishedOrWaitingForLock(linkingThread);
              handleOpen.set(false);
              return result;
            })
        .when(fs)
        .renameTo(any(), eq(inputPath));
    doAnswer(
            invocation -> {
              handleOpen.set(true);
              return new FilterOutputStream((OutputStream) invocation.callRealMethod()) {
                @Override
                public void close() throws IOException {
                  super.close();
                  linkingThread.start();
                  awaitFinishedOrWaitingForLock(linkingThread);
                  handleOpen.set(false);
                }
              };
            })
        .when(fs)
        .getOutputStream(eq(inputPath), anyBoolean(), anyBoolean());
    doAnswer(
            invocation -> {
              if (handleOpen.get()) {
                throw new FileNotFoundException(
                    targetPath
                        + " (The process cannot access the file because it is being used by"
                        + " another process)");
              }
              return invocation.callRealMethod();
            })
        .when(fs)
        .getInputStream(targetPath);

    wait(
        prefetcher.prefetchFilesInterruptibly(
            action, metadata.keySet(), metadata::get, Priority.MEDIUM, Reason.INPUTS));

    linkingThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    assertThat(link.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContent(link, StandardCharsets.UTF_8)).isEqualTo("hello world");
  }

  /**
   * Makes the file system behave like one without native support for symlinks, such as the one on
   * Windows by default: a symlink to an existing file is created as a copy of it, any other symlink
   * as a junction, which only resolves to a directory.
   */
  private void emulateFileSystemWithoutNativeSymlinks() throws IOException {
    doReturn(false).when(fs).supportsSymbolicLinksNatively(any());
    doAnswer(
            invocation -> {
              Path linkPath = fs.getPath(invocation.<PathFragment>getArgument(0));
              PathFragment target = invocation.getArgument(1);
              Path targetPath = linkPath.getParentDirectory().getRelative(target);
              if (!targetPath.isFile()) {
                return invocation.callRealMethod();
              }
              if (linkPath.exists(Symlinks.NOFOLLOW)) {
                throw new IOException(linkPath + " (File exists)");
              }
              FileSystemUtils.copyFile(targetPath, linkPath);
              return null;
            })
        .when(fs)
        .createSymbolicLink(any(), any(), any());
  }

  private CombinedCache newCombinedCache(DigestUtil digestUtil, Map<HashCode, byte[]> cas) {
    Map<Digest, byte[]> cacheEntries = Maps.newHashMapWithExpectedSize(cas.size());
    for (Map.Entry<HashCode, byte[]> entry : cas.entrySet()) {
      cacheEntries.put(
          DigestUtil.buildDigest(entry.getKey().asBytes(), entry.getValue().length),
          entry.getValue());
    }
    return new CombinedCache(
        new InMemoryCacheClient(cacheEntries),
        /* diskCacheClient= */ null,
        /* symlinkTemplate= */ null,
        digestUtil,
        /* chunkingFunction= */ null,
        new ChunkLocationMap());
  }
}
