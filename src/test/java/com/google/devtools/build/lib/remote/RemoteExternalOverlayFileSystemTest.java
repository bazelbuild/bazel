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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.SymlinkNode;
import build.bazel.remote.execution.v2.Tree;
import com.google.common.collect.ImmutableList;
import com.google.common.util.concurrent.SettableFuture;
import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.ExtendedEventHandler.FetchProgress;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.InMemoryCacheClient;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.MemoizingEvaluator;
import com.google.devtools.build.skyframe.SkyFunction;
import java.io.IOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class RemoteExternalOverlayFileSystemTest {
  private final SkyFunction.Environment env = mock(SkyFunction.Environment.class);

  @Test
  public void injectUploadedRepo_keepsNativeFilesWhenInstallingMetadata() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var nativeFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public byte[] getFastDigest(PathFragment path) {
            return null;
          }
        };
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.isAvailable(any(), any())).thenCallRealMethod();
    overlay.beforeCommand(
        new InMemoryCombinedCache(digestUtil),
        prefetcher,
        new Reporter(),
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      var repo = RepositoryName.create("repo");
      var repoDir = externalRoot.getChild(repo.getName());
      nativeFs.getPath(repoDir).createDirectoryAndParents();
      var digest = digestUtil.compute("contents".getBytes(UTF_8));
      var root = Directory.newBuilder();
      for (var name : ImmutableList.of("defs.bzl", "data")) {
        var file = nativeFs.getPath(repoDir.getChild(name));
        FileSystemUtils.writeContent(file, UTF_8, "contents");
        file.setLastModifiedTimeNanos(123000L);
        root.addFiles(FileNode.newBuilder().setName(name).setDigest(digest));
      }
      overlay.injectUploadedRepo(repo, Tree.newBuilder().setRoot(root).build(), "marker");

      // The cache is empty: both Starlark and ordinary reads must use the existing local files.
      for (var name : ImmutableList.of("defs.bzl", "data")) {
        var path = repoDir.getChild(name);
        assertThat(overlay.getPath(path).getFastDigest())
            .isEqualTo(DigestUtil.toBinaryDigest(digest));
        assertThat(FileSystemUtils.readContent(overlay.getPath(path), UTF_8)).isEqualTo("contents");
        assertThat(nativeFs.getPath(path).getLastModifiedTimeNanos()).isEqualTo(123000L);
      }

      var invalid =
          Tree.newBuilder()
              .setRoot(
                  Directory.newBuilder()
                      .addFiles(FileNode.newBuilder().setName("data").setDigest(digest))
                      .addFiles(FileNode.newBuilder().setName("../escape").setDigest(digest)))
              .build();
      assertThrows(IOException.class, () -> overlay.injectUploadedRepo(repo, invalid, "marker"));
      assertThat(overlay.getPath(repoDir.getChild("data")).getFastDigest()).isNull();
      assertThat(FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("data")), UTF_8))
          .isEqualTo("contents");
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void getInputStream_lostFileDownloadedBefore_readFromDisk() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    when(prefetcher.isAvailable(any(), any())).thenCallRealMethod();
    overlay.beforeCommand(
        new InMemoryCombinedCache(digestUtil),
        prefetcher,
        new Reporter(),
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      // The remote cache doesn't have the contents of the files.
      var repo = RepositoryName.create("repo");
      var root = Directory.newBuilder();
      for (var name : ImmutableList.of("downloaded", "missing", "modified")) {
        root.addFiles(
            FileNode.newBuilder()
                .setName(name)
                .setDigest(digestUtil.compute("contents".getBytes(UTF_8))));
      }
      assertThat(
              overlay.injectRemoteRepo(
                  repo, Tree.newBuilder().setRoot(root).build(), "marker", env))
          .isTrue();
      // The repo is still served from memory, but some of its files have been downloaded, e.g. as
      // inputs of an action.
      var repoDir = externalRoot.getChild(repo.getName());
      nativeFs.getPath(repoDir).createDirectoryAndParents();
      FileSystemUtils.writeContent(
          nativeFs.getPath(repoDir.getChild("downloaded")), UTF_8, "contents");
      FileSystemUtils.writeContent(
          nativeFs.getPath(repoDir.getChild("modified")), UTF_8, "CONTENTS");

      assertThat(
              FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("downloaded")), UTF_8))
          .isEqualTo("contents");
      assertThrows(
          IOException.class,
          () -> FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("missing"))));
      assertThrows(
          IOException.class,
          () -> FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("modified"))));
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void getInputStream_downloadFailsForFileDownloadedBefore_readFromDisk() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var cacheClient = new InMemoryCacheClient();
    // The remote cache has the contents, but fails to serve them.
    cacheClient.addDownloadFailure(
        digestUtil.compute("contents".getBytes(UTF_8)), new IOException("503 Service Unavailable"));
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    when(prefetcher.isAvailable(any(), any())).thenCallRealMethod();
    overlay.beforeCommand(
        new InMemoryCombinedCache(cacheClient, digestUtil),
        prefetcher,
        new Reporter(),
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      var repo = RepositoryName.create("repo");
      var root = Directory.newBuilder();
      for (var name : ImmutableList.of("downloaded", "missing", "modified")) {
        root.addFiles(
            FileNode.newBuilder()
                .setName(name)
                .setDigest(digestUtil.compute("contents".getBytes(UTF_8))));
      }
      assertThat(
              overlay.injectRemoteRepo(
                  repo, Tree.newBuilder().setRoot(root).build(), "marker", env))
          .isTrue();
      // The repo is still served from memory, but some of its files have been downloaded, e.g. as
      // inputs of an action.
      var repoDir = externalRoot.getChild(repo.getName());
      nativeFs.getPath(repoDir).createDirectoryAndParents();
      FileSystemUtils.writeContent(
          nativeFs.getPath(repoDir.getChild("downloaded")), UTF_8, "contents");
      FileSystemUtils.writeContent(
          nativeFs.getPath(repoDir.getChild("modified")), UTF_8, "CONTENTS");

      assertThat(
              FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("downloaded")), UTF_8))
          .isEqualTo("contents");
      assertThrows(
          IOException.class,
          () -> FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("missing"))));
      assertThrows(
          IOException.class,
          () -> FileSystemUtils.readContent(overlay.getPath(repoDir.getChild("modified"))));
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void ensureMaterialized_previousCallerFinishesBeforeTaskSubmission() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var cache = new InMemoryCombinedCache(digestUtil);
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var reporter = new Reporter();
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    overlay.beforeCommand(
        cache,
        prefetcher,
        reporter,
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      var repo = RepositoryName.create("repo");
      assertThat(overlay.injectRemoteRepo(repo, Tree.getDefaultInstance(), "marker", env)).isTrue();
      var delayedRepo = mock(RepositoryName.class);
      when(delayedRepo.getMarkerFileName()).thenReturn(repo.getMarkerFileName());
      var calls = new AtomicInteger();
      when(delayedRepo.getName())
          .thenAnswer(unused -> {
            // Finish another caller after the presence check but before task submission.
            if (calls.incrementAndGet() == 2) {
              overlay.ensureMaterialized(repo, /* requester= */ null);
            }
            return repo.getName();
          });

      overlay.ensureMaterialized(delayedRepo, /* requester= */ null);

      assertThat(
              FileSystemUtils.readContent(
                  nativeFs.getPath(externalRoot.getChild(repo.getMarkerFileName())), UTF_8))
          .isEqualTo("marker");
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void ensureMaterialized_showsRequesterInProgressBar() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var events = new StoredEventHandler();
    var reporter = new Reporter(events);
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    overlay.beforeCommand(
        new InMemoryCombinedCache(digestUtil),
        prefetcher,
        reporter,
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      var repo = RepositoryName.create("repo");
      assertThat(overlay.injectRemoteRepo(repo, Tree.getDefaultInstance(), "marker", env)).isTrue();
      var otherRepo = RepositoryName.create("other_repo");
      assertThat(
              overlay.injectRemoteRepo(otherRepo, Tree.getDefaultInstance(), "other_marker", env))
          .isTrue();

      overlay.ensureMaterialized(repo, "repository @@requester");
      overlay.ensureMaterialized(otherRepo, /* requester= */ null);
      // An already materialized repo is not reported again.
      overlay.ensureMaterialized(repo, "repository @@requester");

      // Materialization is only shown in the progress bar while it is ongoing and doesn't emit any
      // events that would remain in the output.
      assertThat(events.getEvents()).isEmpty();
      assertThat(
              events.getPosts().stream()
                  .filter(FetchProgress.class::isInstance)
                  .map(FetchProgress.class::cast)
                  .map(p ->
                      "%s; %s; finished=%s"
                          .formatted(p.getResourceIdentifier(), p.getProgress(), p.isFinished()))
                  .toList())
          .containsExactly(
              "remote repo @@repo; materializing for repository @@requester; finished=false",
              "remote repo @@repo; materializing for repository @@requester; finished=true",
              "remote repo @@other_repo; materializing; finished=false",
              "remote repo @@other_repo; materializing; finished=true")
          .inOrder();
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void ensureMaterialized_nativeRepoWithSymlinkIntoCachedRepo_materializesTargetRepo()
      throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var cache = new InMemoryCombinedCache(digestUtil);
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var reporter = new Reporter();
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenAnswer(
            invocation -> {
              Iterable<? extends ActionInput> inputs = invocation.getArgument(1);
              for (var input : inputs) {
                var path = nativeFs.getPath(input.getExecPath());
                path.getParentDirectory().createDirectoryAndParents();
                FileSystemUtils.writeContent(path, UTF_8, "binary_contents");
              }
              return immediateVoidFuture();
            });
    overlay.beforeCommand(
        cache,
        prefetcher,
        reporter,
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    try {
      var cachedRepo = RepositoryName.create("cached_repo");
      var binDir =
          Directory.newBuilder()
              .addFiles(
                  FileNode.newBuilder()
                      .setName("python3")
                      .setDigest(digestUtil.compute("binary_contents".getBytes(UTF_8)))
                      .setIsExecutable(true))
              .build();
      var rootDir =
          Directory.newBuilder()
              .addDirectories(
                  DirectoryNode.newBuilder().setName("bin").setDigest(digestUtil.compute(binDir)))
              .build();
      var tree = Tree.newBuilder().setRoot(rootDir).addChildren(binDir).build();
      assertThat(overlay.injectRemoteRepo(cachedRepo, tree, "cached_marker", env)).isTrue();

      var unrelatedCachedRepo = RepositoryName.create("unrelated_cached_repo");
      assertThat(overlay.injectRemoteRepo(unrelatedCachedRepo, tree, "unrelated_marker", env))
          .isTrue();

      // Non-existent repo directory is ignored.
      overlay.ensureMaterialized(RepositoryName.create("nonexistent_repo"), /* requester= */ null);

      var nativeRepo = RepositoryName.create("native_repo");
      var nativeRepoDir = externalRoot.getChild(nativeRepo.getName());
      nativeFs.getPath(nativeRepoDir.getChild("sub")).createDirectoryAndParents();
      FileSystemUtils.writeContent(
          nativeFs.getPath(nativeRepoDir.getChild("regular_file")), UTF_8, "native");
      nativeFs
          .getPath(nativeRepoDir.getChild("link_to_regular_file"))
          .createSymbolicLink(PathFragment.create("regular_file"));
      nativeFs
          .getPath(nativeRepoDir.getChild("dangling_link"))
          .createSymbolicLink(PathFragment.create("does_not_exist"));
      nativeFs
          .getPath(nativeRepoDir.getChild("loop_a"))
          .createSymbolicLink(PathFragment.create("loop_b"));
      nativeFs
          .getPath(nativeRepoDir.getChild("loop_b"))
          .createSymbolicLink(PathFragment.create("loop_a"));
      nativeFs
          .getPath(nativeRepoDir.getRelative("sub/python_target"))
          .createSymbolicLink(PathFragment.create("../../cached_repo/bin/python3"));
      nativeFs
          .getPath(nativeRepoDir.getChild("python"))
          .createSymbolicLink(nativeRepoDir.getRelative("sub/python_target"));

      overlay.ensureMaterialized(nativeRepo, /* requester= */ null);

      assertThat(
              FileSystemUtils.readContent(
                  nativeFs.getPath(externalRoot.getChild(cachedRepo.getMarkerFileName())), UTF_8))
          .isEqualTo("cached_marker");
      assertThat(
              FileSystemUtils.readContent(
                  nativeFs.getPath(nativeRepoDir.getChild("python")).resolveSymbolicLinks(), UTF_8))
          .isEqualTo("binary_contents");
      assertThat(
              nativeFs
                  .getPath(externalRoot.getChild(unrelatedCachedRepo.getMarkerFileName()))
                  .exists())
          .isFalse();

      // Already-materialized repos are not walked for symlinks.
      nativeFs
          .getPath(externalRoot.getChild(cachedRepo.getName()).getChild("extra_link"))
          .createSymbolicLink(PathFragment.create("../unrelated_cached_repo/bin/python3"));
      overlay.ensureMaterialized(cachedRepo, /* requester= */ null);
      assertThat(
              nativeFs
                  .getPath(externalRoot.getChild(unrelatedCachedRepo.getMarkerFileName()))
                  .exists())
          .isFalse();

      // Once the last remaining cached repo is materialized during a directory walk, the walk
      // stops early and subsequent walks return immediately.
      var nativeRepo2 = RepositoryName.create("native_repo2");
      var nativeRepo2Dir = externalRoot.getChild(nativeRepo2.getName());
      nativeFs.getPath(nativeRepo2Dir).createDirectoryAndParents();
      nativeFs
          .getPath(nativeRepo2Dir.getChild("a_link"))
          .createSymbolicLink(PathFragment.create("../unrelated_cached_repo/bin/python3"));
      nativeFs
          .getPath(nativeRepo2Dir.getChild("z_link"))
          .createSymbolicLink(PathFragment.create("../unrelated_cached_repo/bin/python3"));
      overlay.ensureMaterialized(nativeRepo2, /* requester= */ null);
      assertThat(
              FileSystemUtils.readContent(
                  nativeFs.getPath(externalRoot.getChild(unrelatedCachedRepo.getMarkerFileName())),
                  UTF_8))
          .isEqualTo("unrelated_marker");
      overlay.ensureMaterialized(nativeRepo2, /* requester= */ null);
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void injectRemoteRepo_acceptsNamesEndingInDots() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var digest = digestUtil.compute("contents".getBytes(UTF_8));
    var child =
        Directory.newBuilder()
            .addFiles(FileNode.newBuilder().setName("name..").setDigest(digest))
            .build();
    var tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(FileNode.newBuilder().setName("._.").setDigest(digest))
                    .addDirectories(
                        DirectoryNode.newBuilder()
                            .setName("directory.")
                            .setDigest(digestUtil.compute(child)))
                    .addSymlinks(SymlinkNode.newBuilder().setName("link.").setTarget("._.")))
            .addChildren(child)
            .build();
    var overlay = newOverlay(digestUtil);
    try {
      assertThat(
              overlay.injectRemoteRepo(RepositoryName.create("trailing_dots"), tree, "marker", env))
          .isTrue();
      var repo = overlay.getPath("/output/external/trailing_dots");
      assertThat(repo.getRelative("._.").isFile()).isTrue();
      assertThat(repo.getRelative("directory.").isDirectory()).isTrue();
      assertThat(repo.getRelative("directory./name..").isFile()).isTrue();
      assertThat(repo.getRelative("link.").readSymbolicLink().getPathString()).isEqualTo("._.");
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void injectRemoteRepo_usesHostPathSeparators() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var name = "run-kata\\x2dcontainers.mount";
    var file = FileNode.newBuilder().setName(name).setDigest(digestUtil.compute(new byte[0]));
    var tree = Tree.newBuilder().setRoot(Directory.newBuilder().addFiles(file)).build();
    var overlay = newOverlay(digestUtil);
    var repo = RepositoryName.create("systemd_unit");
    try {
      if (OS.getCurrent() == OS.WINDOWS) {
        var error =
            assertThrows(IOException.class, () -> overlay.injectRemoteRepo(repo, tree, "", env));
        assertThat(error).hasMessageThat().contains("invalid remote repo tree node name: " + name);
      } else {
        assertThat(overlay.injectRemoteRepo(repo, tree, "marker", env)).isTrue();
        assertThat(overlay.getPath("/output/external/systemd_unit").getChild(name).isFile())
            .isTrue();
      }
    } finally {
      overlay.afterCommand();
    }
  }

  @Test
  public void injectRemoteRepo_rejectsUnsafeNodeNames() throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var child = Directory.getDefaultInstance();
    var digest = digestUtil.compute(child);
    var overlay = newOverlay(digestUtil);
    try {
      int index = 0;
      for (String name :
          new String[] {
            "",
            ".",
            "..",
            "../outside",
            "/outside",
            "C:/outside",
            "nested/file",
            "../../../../../.bashrc.bzl",
            "/etc/cron.d/evil.bzl"
          }) {
        for (String kind : new String[] {"file", "directory", "symlink"}) {
          var root = Directory.newBuilder();
          switch (kind) {
            case "file" -> root.addFiles(FileNode.newBuilder().setName(name).setDigest(digest));
            case "directory" ->
                root.addDirectories(DirectoryNode.newBuilder().setName(name).setDigest(digest));
            case "symlink" ->
                root.addSymlinks(SymlinkNode.newBuilder().setName(name).setTarget("target"));
            default -> throw new AssertionError(kind);
          }
          var tree = Tree.newBuilder().setRoot(root).addChildren(child).build();
          var repo = RepositoryName.create("unsafe_" + index++);
          var error =
              assertThrows(IOException.class, () -> overlay.injectRemoteRepo(repo, tree, "", env));
          assertThat(error)
              .hasMessageThat()
              .contains("invalid remote repo tree node name: " + name);
        }
      }
    } finally {
      overlay.afterCommand();
    }
  }

  private static RemoteExternalOverlayFileSystem newOverlay(DigestUtil digestUtil)
      throws Exception {
    return newOverlay(digestUtil, new InMemoryFileSystem(DigestHashFunction.SHA256));
  }

  private static RemoteExternalOverlayFileSystem newOverlay(
      DigestUtil digestUtil, InMemoryFileSystem nativeFs) throws Exception {
    var overlay =
        new RemoteExternalOverlayFileSystem(PathFragment.create("/output/external"), nativeFs);
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    overlay.beforeCommand(
        new InMemoryCombinedCache(digestUtil),
        prefetcher,
        new Reporter(),
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    return overlay;
  }

  @Test
  public void deleteTree_waitsForDownloadsOfMaterializationWithInterruptedRequester()
      throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var nativeFs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    var externalRoot = PathFragment.create("/output/external");
    var overlay = new RemoteExternalOverlayFileSystem(externalRoot, nativeFs);
    var reporter = new Reporter();
    var prefetcher = mock(AbstractActionInputPrefetcher.class);
    when(prefetcher.prefetchFilesInterruptibly(isNull(), any(), any(), any(), any()))
        .thenReturn(immediateVoidFuture());
    overlay.beforeCommand(
        new InMemoryCombinedCache(digestUtil),
        prefetcher,
        reporter,
        "build-request",
        "command",
        () -> mock(MemoizingEvaluator.class),
        Duration.ofMinutes(1));
    var downloadStarted = new CountDownLatch(1);
    var downloadMayFinish = new CountDownLatch(1);
    try {
      var repo = RepositoryName.create("repo");
      var root =
          Directory.newBuilder()
              .addFiles(
                  FileNode.newBuilder()
                      .setName("file")
                      .setDigest(digestUtil.compute("contents".getBytes(UTF_8))));
      assertThat(
              overlay.injectRemoteRepo(
                  repo, Tree.newBuilder().setRoot(root).build(), "marker", env))
          .isTrue();
      var repoDir = externalRoot.getChild(repo.getName());
      // A download that is moving the file into the repo when it is cancelled. Like with the real
      // prefetcher, cancellation only returns once the download no longer writes to the repo.
      var downloadLock = new ReentrantLock();
      var downloads = new ArrayList<FutureTask<Void>>();
      doAnswer(
              invocation -> {
                var prefetch = SettableFuture.<Void>create();
                var download =
                    new FutureTask<Void>(
                        () -> {
                          downloadLock.lock();
                          try {
                            downloadStarted.countDown();
                            downloadMayFinish.await();
                            nativeFs.getPath(repoDir).createDirectoryAndParents();
                            FileSystemUtils.writeContent(
                                nativeFs.getPath(repoDir.getChild("file")), UTF_8, "contents");
                            prefetch.set(null);
                          } finally {
                            downloadLock.unlock();
                          }
                          return null;
                        });
                prefetch.addListener(
                    () -> {
                      downloadLock.lock();
                      downloadLock.unlock();
                    },
                    directExecutor());
                downloads.add(download);
                new Thread(download).start();
                return prefetch;
              })
          .when(prefetcher)
          .prefetchFilesInterruptibly(isNull(), any(), any(), any(), any());

      // The only requester of the materialization is interrupted while the download is ongoing.
      var requester =
          new FutureTask<Void>(
              () -> {
                overlay.ensureMaterialized(repo, /* requester= */ null);
                return null;
              });
      var requesterThread = new Thread(requester);
      requesterThread.start();
      downloadStarted.await();
      requesterThread.interrupt();
      var e = assertThrows(ExecutionException.class, requester::get);
      assertThat(e).hasCauseThat().isInstanceOf(InterruptedException.class);

      // The repo is deleted, e.g. to refetch it.
      var deletion =
          new FutureTask<Void>(
              () -> {
                overlay.deleteTree(repoDir);
                return null;
              });
      var deletionThread = new Thread(deletion);
      deletionThread.start();
      while (deletionThread.getState() != Thread.State.WAITING
          && deletionThread.getState() != Thread.State.TERMINATED) {
        Thread.onSpinWait();
      }
      downloadMayFinish.countDown();
      deletion.get();
      for (var download : downloads) {
        download.get();
      }

      assertThat(nativeFs.getPath(repoDir).exists()).isFalse();
      assertThat(overlay.getPath(repoDir).exists()).isFalse();
    } finally {
      downloadMayFinish.countDown();
      overlay.afterCommand();
    }
  }

  @Test
  public void deleteTree_deletesMarkerWrittenByMaterializationWithInterruptedRequester()
      throws Exception {
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var repo = RepositoryName.create("repo");
    var externalRoot = PathFragment.create("/output/external");
    var repoDir = externalRoot.getChild(repo.getName());
    var marker = externalRoot.getChild(repo.getMarkerFileName());
    var markerWriteStarted = new CountDownLatch(1);
    var markerWriteMayFinish = new CountDownLatch(1);
    var nativeFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            if (targetPath.equals(marker)) {
              markerWriteStarted.countDown();
              // Like a real file operation, this isn't affected by an interrupt.
              Uninterruptibles.awaitUninterruptibly(markerWriteMayFinish);
            }
            super.renameTo(sourcePath, targetPath);
          }
        };
    var overlay = newOverlay(digestUtil, nativeFs);
    try {
      assertThat(overlay.injectRemoteRepo(repo, Tree.getDefaultInstance(), "marker", env)).isTrue();

      // The only requester of the materialization is interrupted while the marker is written.
      var requester =
          new FutureTask<Void>(
              () -> {
                overlay.ensureMaterialized(repo, /* requester= */ null);
                return null;
              });
      var requesterThread = new Thread(requester);
      requesterThread.start();
      markerWriteStarted.await();
      requesterThread.interrupt();
      var e = assertThrows(ExecutionException.class, requester::get);
      assertThat(e).hasCauseThat().isInstanceOf(InterruptedException.class);

      // The repo is refetched, which first deletes the marker and then the directory.
      var deletion =
          new FutureTask<Void>(
              () -> {
                var unused = overlay.getPath(marker).delete();
                overlay.deleteTree(repoDir);
                return null;
              });
      var deletionThread = new Thread(deletion);
      deletionThread.start();
      while (deletionThread.getState() != Thread.State.WAITING
          && deletionThread.getState() != Thread.State.TERMINATED) {
        Thread.onSpinWait();
      }
      markerWriteMayFinish.countDown();
      deletion.get();

      // If the fetch is killed from here on, the marker must not vouch for what it left behind.
      assertThat(nativeFs.getPath(repoDir).exists()).isFalse();
      assertThat(nativeFs.getPath(marker).exists()).isFalse();
    } finally {
      markerWriteMayFinish.countDown();
      overlay.afterCommand();
    }
  }
}
