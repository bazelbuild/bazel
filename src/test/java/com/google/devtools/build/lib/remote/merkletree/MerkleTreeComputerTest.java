// Copyright 2025 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote.merkletree;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.util.concurrent.TimeUnit.MILLISECONDS;
import static org.junit.Assert.assertThrows;

import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.RequestMetadata;
import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.DelegatingPairInputMetadataProvider;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FilesetOutputTree;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.LostInputsExecException;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.SimpleSpawn;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.Runfiles;
import com.google.devtools.build.lib.analysis.util.AnalysisTestUtil;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.exec.util.FakeActionInputFileCache;
import com.google.devtools.build.lib.exec.util.FakeOwner;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.remote.ChunkLocationMap;
import com.google.devtools.build.lib.remote.RemoteExecutionCache;
import com.google.devtools.build.lib.remote.Scrubber;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.FakeSpawnExecutionContext;
import com.google.devtools.build.lib.remote.util.InMemoryCacheClient;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.util.DeterministicWriter;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import com.google.testing.junit.testparameterinjector.TestParameterValuesProvider;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Stream;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(TestParameterInjector.class)
public class MerkleTreeComputerTest {
  private Path execRoot;
  private ArtifactRoot artifactRoot;

  @Before
  public void setUp() throws IOException {
    var fs = new InMemoryFileSystem(new JavaClock(), DigestHashFunction.SHA256);
    execRoot = fs.getPath("/execroot/_main");
    execRoot.createDirectoryAndParents();
    artifactRoot = ArtifactRoot.asDerivedRoot(execRoot, ArtifactRoot.RootType.OUTPUT, "outputs");
    checkNotNull(artifactRoot.getRoot().asPath()).createDirectoryAndParents();
  }

  @Test
  public void testSubtreeComputationCancelled_subsequentReusingCallNotAffected() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var treeArtifactInput =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, "dir/subdir/tree_artifact");
    treeArtifactInput.getPath().createDirectoryAndParents();
    var treeArtifactBuilder = TreeArtifactValue.newBuilder(treeArtifactInput);
    var treeFileArtifact = Artifact.TreeFileArtifact.createTreeOutput(treeArtifactInput, "file");
    FileSystemUtils.writeContentAsLatin1(treeFileArtifact.getPath(), "file content");
    treeArtifactBuilder.putChild(
        treeFileArtifact, FileArtifactValue.createForTesting(treeFileArtifact));
    fakeFileCache.putTreeArtifact(treeArtifactInput, treeArtifactBuilder.build());
    var spawn = new SpawnBuilder().withInputs(treeArtifactInput).build();
    var merkleTreeComputer = createMerkleTreeComputer(/* uploader= */ null);

    var treeFileMetadataAccessed = new CountDownLatch(1);
    var delayedMetadataProvider =
        new DelegatingPairInputMetadataProvider(
            new InputMetadataProvider() {
              @Nullable
              @Override
              public FileArtifactValue getInputMetadataChecked(ActionInput input)
                  throws InterruptedException {
                if (input != treeFileArtifact || treeFileMetadataAccessed.getCount() == 0) {
                  return null;
                }
                treeFileMetadataAccessed.countDown();
                Thread.sleep(Long.MAX_VALUE);
                throw new IllegalStateException("not reached");
              }

              @Nullable
              @Override
              public TreeArtifactValue getTreeMetadata(ActionInput input) {
                return null;
              }

              @Nullable
              @Override
              public TreeArtifactValue getEnclosingTreeMetadata(PathFragment execPath) {
                return null;
              }

              @Nullable
              @Override
              public FilesetOutputTree getFileset(ActionInput input) {
                return null;
              }

              @Override
              public ImmutableMap<Artifact, FilesetOutputTree> getFilesets() {
                return ImmutableMap.of();
              }

              @Nullable
              @Override
              public RunfilesArtifactValue getRunfilesMetadata(ActionInput input) {
                return null;
              }

              @Nullable
              @Override
              public ImmutableList<RunfilesTree> getRunfilesTrees() {
                return null;
              }

              @Nullable
              @Override
              public ActionInput getInput(PathFragment execPath) {
                return null;
              }
            },
            fakeFileCache);
    var capturedThrowable = new AtomicReference<Throwable>();
    var buildThread =
        new Thread(
            () -> {
              try {
                var unused =
                    merkleTreeComputer.buildForSpawn(
                        spawn,
                        ImmutableSet.of(),
                        /* scrubber= */ null,
                        createSpawnExecutionContext(spawn, delayedMetadataProvider),
                        MerkleTreeComputer.BlobPolicy.KEEP);
              } catch (Throwable t) {
                if (t instanceof InterruptedException) {
                  Thread.currentThread().interrupt();
                }
                capturedThrowable.set(t);
              }
            });
    buildThread.start();
    // Wait until the Merkle subtree for the tree artifact started to build, then interrupt it.
    treeFileMetadataAccessed.await();
    buildThread.interrupt();
    buildThread.join();
    assertThat(capturedThrowable.get()).isInstanceOf(InterruptedException.class);

    // Expected to succeed despite the subtree computation having been canceled.
    var unused =
        merkleTreeComputer.buildForSpawn(
            spawn,
            ImmutableSet.of(),
            /* scrubber= */ null,
            createSpawnExecutionContext(spawn, fakeFileCache),
            MerkleTreeComputer.BlobPolicy.KEEP);
  }

  @Test
  public void testSubtreeComputationCancelled_concurrentReusingCallNotAffected() throws Throwable {
    var fakeFileCache = new FakeActionInputFileCache();
    var treeArtifactInput =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, "dir/subdir/tree_artifact");
    treeArtifactInput.getPath().createDirectoryAndParents();
    var treeArtifactBuilder = TreeArtifactValue.newBuilder(treeArtifactInput);
    var treeFileArtifact = Artifact.TreeFileArtifact.createTreeOutput(treeArtifactInput, "file");
    FileSystemUtils.writeContentAsLatin1(treeFileArtifact.getPath(), "file content");
    treeArtifactBuilder.putChild(
        treeFileArtifact, FileArtifactValue.createForTesting(treeFileArtifact));
    fakeFileCache.putTreeArtifact(treeArtifactInput, treeArtifactBuilder.build());
    var spawn = new SpawnBuilder().withInputs(treeArtifactInput).build();
    var uploader = new CountingMerkleTreeUploader();
    var merkleTreeComputer = createMerkleTreeComputer(uploader);

    var treeFileMetadataAccessed = new CountDownLatch(1);
    var treeFileMetadataContinue = new CountDownLatch(1);
    var delayedMetadataProvider =
        new DelegatingPairInputMetadataProvider(
            new InputMetadataProvider() {
              @Nullable
              @Override
              public FileArtifactValue getInputMetadataChecked(ActionInput input)
                  throws InterruptedException {
                if (input == treeFileArtifact && treeFileMetadataAccessed.getCount() >= 0) {
                  treeFileMetadataAccessed.countDown();
                  treeFileMetadataContinue.await();
                }
                return null;
              }

              @Nullable
              @Override
              public TreeArtifactValue getTreeMetadata(ActionInput input) {
                return null;
              }

              @Nullable
              @Override
              public TreeArtifactValue getEnclosingTreeMetadata(PathFragment execPath) {
                return null;
              }

              @Nullable
              @Override
              public FilesetOutputTree getFileset(ActionInput input) {
                return null;
              }

              @Override
              public ImmutableMap<Artifact, FilesetOutputTree> getFilesets() {
                return ImmutableMap.of();
              }

              @Nullable
              @Override
              public RunfilesArtifactValue getRunfilesMetadata(ActionInput input) {
                return null;
              }

              @Nullable
              @Override
              public ImmutableList<RunfilesTree> getRunfilesTrees() {
                return null;
              }

              @Nullable
              @Override
              public ActionInput getInput(PathFragment execPath) {
                return null;
              }
            },
            fakeFileCache);
    var interruptedThreadThrowable = new AtomicReference<Throwable>();
    var interruptedThread =
        new Thread(
            () -> {
              try {
                var unused =
                    merkleTreeComputer.buildForSpawn(
                        spawn,
                        ImmutableSet.of(),
                        /* scrubber= */ null,
                        createSpawnExecutionContext(spawn, delayedMetadataProvider),
                        MerkleTreeComputer.BlobPolicy.KEEP);
              } catch (Throwable t) {
                if (t instanceof InterruptedException) {
                  Thread.currentThread().interrupt();
                }
                interruptedThreadThrowable.set(t);
              }
            });
    interruptedThread.start();
    // Wait until the Merkle subtree for the tree artifact started to build.
    treeFileMetadataAccessed.await();

    var unrelatedThreads = new ArrayList<Thread>();
    var unrelatedThreadThrowables = new ArrayList<AtomicReference<Throwable>>();
    for (int i = 0; i < 10; i++) {
      var capturedThrowable = new AtomicReference<Throwable>();
      unrelatedThreadThrowables.add(capturedThrowable);
      var thread =
          new Thread(
              () -> {
                try {
                  var unused =
                      merkleTreeComputer.buildForSpawn(
                          spawn,
                          ImmutableSet.of(),
                          /* scrubber= */ null,
                          createSpawnExecutionContext(spawn, fakeFileCache),
                          MerkleTreeComputer.BlobPolicy.KEEP);
                } catch (Throwable t) {
                  if (t instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                  }
                  capturedThrowable.set(t);
                }
              });
      thread.start();
      unrelatedThreads.add(thread);
      // Wait for the new subtree build to block on the first one.
      while (thread.getState() == Thread.State.RUNNABLE || thread.getState() == Thread.State.NEW) {
        Thread.sleep(Duration.ofMillis(10));
      }
    }

    // Interrupting the first build does not result in its subtree build future being canceled since
    // other threads are also waiting for it.
    interruptedThread.interrupt();
    treeFileMetadataContinue.countDown();
    interruptedThread.join();
    for (var thread : unrelatedThreads) {
      thread.join();
    }

    assertThat(interruptedThreadThrowable.get()).isInstanceOf(InterruptedException.class);
    for (var capturedThrowable : unrelatedThreadThrowables) {
      if (capturedThrowable.get() != null) {
        throw capturedThrowable.get();
      }
    }

    // All threads share a single upload of the subtree.
    assertThat(uploader.ensureInputsPresentCount.get()).isEqualTo(1);
  }

  @Test
  public void treeArtifactSubtree_reusedByLaterBuild() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var treeArtifactInput =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, "dir/subdir/reused_tree_artifact");
    treeArtifactInput.getPath().createDirectoryAndParents();
    var treeArtifactBuilder = TreeArtifactValue.newBuilder(treeArtifactInput);
    var treeFileArtifact = Artifact.TreeFileArtifact.createTreeOutput(treeArtifactInput, "file");
    FileSystemUtils.writeContentAsLatin1(treeFileArtifact.getPath(), "reused file content");
    treeArtifactBuilder.putChild(
        treeFileArtifact, FileArtifactValue.createForTesting(treeFileArtifact));
    fakeFileCache.putTreeArtifact(treeArtifactInput, treeArtifactBuilder.build());
    var spawn = new SpawnBuilder().withInputs(treeArtifactInput).build();
    var uploader = new CountingMerkleTreeUploader();

    for (int i = 0; i < 2; i++) {
      var unused =
          createMerkleTreeComputer(uploader)
              .buildForSpawn(
                  spawn,
                  ImmutableSet.of(),
                  /* scrubber= */ null,
                  createSpawnExecutionContext(spawn, fakeFileCache),
                  MerkleTreeComputer.BlobPolicy.KEEP);
    }

    assertThat(uploader.ensureInputsPresentCount.get()).isEqualTo(1);
  }

  @Test
  public void failedSubtree_remainingSubtreesAwaitedAndAllLostInputsReported() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var firstFile = addTreeArtifactWithFile(fakeFileCache, "first_tree", "first content");
    var secondFile = addTreeArtifactWithFile(fakeFileCache, "second_tree", "second content");
    var spawn =
        new SpawnBuilder().withInputs(firstFile.getParent(), secondFile.getParent()).build();
    var firstUploadFailure = new UploadFailure();
    var secondSubtreeFinished = new CountDownLatch(1);
    var uploader =
        new CountingMerkleTreeUploader() {
          @Override
          public void ensureInputsPresent(
              RemoteActionExecutionContext context, MerkleTree.Uploadable merkleTree, boolean force)
              throws IOException, InterruptedException {
            var blobs = merkleTree.blobs();
            if (blobs.containsValue(firstFile)) {
              firstUploadFailure.failing();
              throw lostInput(blobs, firstFile);
            }
            if (blobs.containsValue(secondFile)) {
              // Only fail after the failure of the first subtree has been reported, so that a
              // caller that doesn't wait for all subtrees wouldn't learn about the second lost
              // input.
              firstUploadFailure.awaitReported();
              try {
                throw lostInput(blobs, secondFile);
              } finally {
                secondSubtreeFinished.countDown();
              }
            }
          }
        };

    var e =
        assertThrows(
            LostInputsExecException.class,
            () ->
                createMerkleTreeComputer(uploader)
                    .buildForSpawn(
                        spawn,
                        ImmutableSet.of(),
                        /* scrubber= */ null,
                        createSpawnExecutionContext(spawn, fakeFileCache),
                        MerkleTreeComputer.BlobPolicy.KEEP));

    // The uploads of all subtrees must have completed by the time the failure is reported as they
    // access the inputs of the spawn, which are no longer protected from being modified after its
    // execution has failed.
    assertThat(secondSubtreeFinished.getCount()).isEqualTo(0);
    assertThat(e.getLostInputs().values()).containsExactly(firstFile, secondFile);
  }

  @Test
  public void failedSubtrees_lostInputAndOtherFailure_rethrowsOtherFailure() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var lostFile = addTreeArtifactWithFile(fakeFileCache, "lost_tree", "lost content");
    var failingFile = addTreeArtifactWithFile(fakeFileCache, "failing_tree", "failing content");
    var spawn =
        new SpawnBuilder().withInputs(lostFile.getParent(), failingFile.getParent()).build();
    var otherFailure = new IOException("upload failed");
    var lostInputUploadFailure = new UploadFailure();
    var uploader =
        new CountingMerkleTreeUploader() {
          @Override
          public void ensureInputsPresent(
              RemoteActionExecutionContext context, MerkleTree.Uploadable merkleTree, boolean force)
              throws IOException, InterruptedException {
            var blobs = merkleTree.blobs();
            if (blobs.containsValue(lostFile)) {
              lostInputUploadFailure.failing();
              throw lostInput(blobs, lostFile);
            }
            if (blobs.containsValue(failingFile)) {
              // Only fail after the lost input has been reported, so that a caller that reports the
              // first failure would report the lost input.
              lostInputUploadFailure.awaitReported();
              throw otherFailure;
            }
          }
        };

    var e =
        assertThrows(
            IOException.class,
            () ->
                createMerkleTreeComputer(uploader)
                    .buildForSpawn(
                        spawn,
                        ImmutableSet.of(),
                        /* scrubber= */ null,
                        createSpawnExecutionContext(spawn, fakeFileCache),
                        MerkleTreeComputer.BlobPolicy.KEEP));

    assertThat(e).isSameInstanceAs(otherFailure);
  }

  @Test
  public void failedSubtreeScheduling_scheduledSubtreesAwaited() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var treeFile = addTreeArtifactWithFile(fakeFileCache, "tree", "content");
    // Sorts after the tree artifact, so looking up its metadata fails after the subtree of the tree
    // artifact has been scheduled.
    var missingSourceDirectory =
        ActionsTestUtil.createArtifactWithExecPath(
            ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)), PathFragment.create("src_dir"));
    fakeFileCache.put(missingSourceDirectory, FileArtifactValue.MISSING_FILE_MARKER);
    var spawn = new SpawnBuilder().withInputs(treeFile.getParent(), missingSourceDirectory).build();
    var treeUploadStarted = new CountDownLatch(1);
    var finishTreeUpload = new CountDownLatch(1);
    var uploader =
        new CountingMerkleTreeUploader() {
          @Override
          public void ensureInputsPresent(
              RemoteActionExecutionContext context, MerkleTree.Uploadable merkleTree, boolean force)
              throws InterruptedException {
            treeUploadStarted.countDown();
            finishTreeUpload.await();
          }
        };
    var merkleTreeComputer = createMerkleTreeComputer(uploader);
    var spawnExecutionContext = createSpawnExecutionContext(spawn, fakeFileCache);

    try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      var merkleTree =
          executor.submit(() ->
              merkleTreeComputer.buildForSpawn(
                  spawn,
                  ImmutableSet.of(),
                  /* scrubber= */ null,
                  spawnExecutionContext,
                  MerkleTreeComputer.BlobPolicy.KEEP));
      treeUploadStarted.await();

      // The upload of the tree artifact still reads its files, so the failure must not be reported
      // yet.
      assertThrows(TimeoutException.class, () -> merkleTree.get(100, MILLISECONDS));

      finishTreeUpload.countDown();
      var e = assertThrows(ExecutionException.class, merkleTree::get);
      assertThat(e).hasCauseThat().isInstanceOf(FileNotFoundException.class);
    }
  }

  @Test
  public void runfilesTreeSubtree_reusedByLaterBuild() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var runfile = ActionsTestUtil.createArtifact(artifactRoot, "pkg/tool");
    runfile.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(runfile.getPath(), "tool content");
    fakeFileCache.put(runfile, FileArtifactValue.createForTesting(runfile));
    var runfilesTreeArtifact =
        ActionsTestUtil.createRunfilesArtifact(
            artifactRoot,
            artifactRoot.getExecPath().getRelative("pkg/tool.runfiles").getPathString());
    fakeFileCache.putRunfilesTree(
        runfilesTreeArtifact,
        AnalysisTestUtil.createRunfilesTree(
            runfilesTreeArtifact.getExecPath(),
            new Runfiles.Builder().addArtifact(runfile).build()));
    var spawn = new SpawnBuilder().withInputs(runfilesTreeArtifact).build();
    var uploader = new CountingMerkleTreeUploader();

    for (int i = 0; i < 2; i++) {
      var unused =
          createMerkleTreeComputer(uploader)
              .buildForSpawn(
                  spawn,
                  ImmutableSet.of(),
                  /* scrubber= */ null,
                  createSpawnExecutionContext(spawn, fakeFileCache),
                  MerkleTreeComputer.BlobPolicy.KEEP);
    }

    assertThat(uploader.ensureInputsPresentCount.get()).isEqualTo(1);
  }

  @Test
  public void sourceDirectorySubtree_reusedByLaterBuild() throws Exception {
    var sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(execRoot));
    var sourceDirectory =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src_dir"));
    var sourceDirectoryPath = sourceDirectory.getPath();
    sourceDirectoryPath.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(
        sourceDirectoryPath.getChild("file"), "source directory file content");
    var fakeFileCache = new FakeActionInputFileCache();
    fakeFileCache.put(sourceDirectory, FileArtifactValue.createForTesting(sourceDirectoryPath));
    var spawn = new SpawnBuilder().withInputs(sourceDirectory).build();
    var uploader = new CountingMerkleTreeUploader();

    for (int i = 0; i < 2; i++) {
      var unused =
          createMerkleTreeComputer(uploader)
              .buildForSpawn(
                  spawn,
                  ImmutableSet.of(),
                  /* scrubber= */ null,
                  createSpawnExecutionContext(spawn, fakeFileCache),
                  MerkleTreeComputer.BlobPolicy.KEEP);
    }

    assertThat(uploader.ensureInputsPresentCount.get()).isEqualTo(1);
  }

  @Test
  public void sourceDirectoryOutsideExecRoot_uploadsMissingChild() throws Exception {
    var sourceRoot =
        ArtifactRoot.asSourceRoot(Root.fromPath(execRoot.getFileSystem().getPath("/repo-cache")));
    var sourceDirectory =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("sysroot"));
    var child = sourceDirectory.getPath().getRelative("include/header.h");
    child.getParentDirectory().createDirectoryAndParents();
    byte[] contents = {1, 2, 3};
    FileSystemUtils.writeContent(child, contents);
    assertThat(execRoot.getRelative(sourceDirectory.getExecPath()).exists()).isFalse();

    var metadata = new FakeActionInputFileCache();
    metadata.put(sourceDirectory, FileArtifactValue.createForTesting(sourceDirectory));
    var spawn = new SpawnBuilder().withInputs(sourceDirectory).build();
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var digest = digestUtil.compute(contents);
    var cacheClient = new InMemoryCacheClient();
    var cache =
        new RemoteExecutionCache(
            cacheClient,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            digestUtil,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());
    try {
      var tree =
          createMerkleTreeComputer(cache)
              .buildForSpawn(
                  spawn,
                  ImmutableSet.of(),
                  /* scrubber= */ null,
                  createSpawnExecutionContext(spawn, metadata),
                  MerkleTreeComputer.BlobPolicy.KEEP);

      assertThat(tree.inputFiles()).isEqualTo(1);
      assertThat(cacheClient.getNumFindMissingDigests()).containsEntry(digest, 1);
      var context = RemoteActionExecutionContext.create(RequestMetadata.getDefaultInstance());
      assertThat(cache.downloadBlob(context, digest).get()).isEqualTo(contents);
    } finally {
      cache.release();
    }
  }

  @Test
  public void duplicateMappedPath_sameDigest_succeeds() throws Exception {
    // Two artifacts from different configurations that map to the same path with identical content.
    var fastbuildRoot =
        ArtifactRoot.asDerivedRoot(
            execRoot, ArtifactRoot.RootType.OUTPUT, "outputs", "k8-fastbuild", "bin");
    checkNotNull(fastbuildRoot.getRoot().asPath()).createDirectoryAndParents();
    var stRoot =
        ArtifactRoot.asDerivedRoot(
            execRoot, ArtifactRoot.RootType.OUTPUT, "outputs", "k8-fastbuild-ST-1234", "bin");
    checkNotNull(stRoot.getRoot().asPath()).createDirectoryAndParents();

    Artifact artifact1 = ActionsTestUtil.createArtifact(fastbuildRoot, "pkg/foo.h");
    Artifact artifact2 = ActionsTestUtil.createArtifact(stRoot, "pkg/foo.h");
    artifact1.getPath().getParentDirectory().createDirectoryAndParents();
    artifact2.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact1.getPath(), "same content");
    FileSystemUtils.writeContentAsLatin1(artifact2.getPath(), "same content");

    FakeActionInputFileCache cache = new FakeActionInputFileCache();
    FileArtifactValue metadata1 = FileArtifactValue.createForTesting(artifact1);
    FileArtifactValue metadata2 = FileArtifactValue.createForTesting(artifact2);
    cache.put(artifact1, metadata1);
    cache.put(artifact2, metadata2);

    // PathMapper that strips the config segment
    PathMapper strippingMapper =
        new PathMapper() {
          @Override
          public PathFragment map(PathFragment execPath) {
            if (execPath.startsWith(PathFragment.create("outputs"))
                && execPath.segmentCount() >= 3) {
              return execPath
                  .subFragment(0, 1)
                  .getRelative("cfg")
                  .getRelative(execPath.subFragment(2));
            }
            return execPath;
          }
        };

    Spawn spawn =
        new SpawnBuilder().withInputs(artifact1, artifact2).setPathMapper(strippingMapper).build();
    var merkleTreeComputer = createMerkleTreeComputer(/* uploader= */ null);

    // Should succeed without error — same digest allows the collision
    var unused =
        merkleTreeComputer.buildForSpawn(
            spawn,
            ImmutableSet.of(),
            /* scrubber= */ null,
            createSpawnExecutionContext(spawn, cache),
            MerkleTreeComputer.BlobPolicy.KEEP);
  }

  @Test
  public void externalSubtree_reusesDirectoryDigestsAndInvalidatesChangedMetadata()
      throws Exception {
    var metadata = new FakeActionInputFileCache();
    var first = createSourceFile(metadata, "external/repo/include/a.h", "first");
    var second = createSourceFile(metadata, "external/repo/include/b.h", "second");
    var spawn = new SpawnBuilder().withInputs(first, second).build();
    var digestUtil = new CountingDigestUtil();
    var computer = new MerkleTreeComputer(digestUtil, null, "request", "command");

    var original = buildDiscarded(computer, spawn, metadata);
    assertThat(digestUtil.directoryHashes.getAndSet(0)).isEqualTo(4);
    var cached =
        buildDiscarded(computer, new SpawnBuilder().withInputs(first, second).build(), metadata);
    assertThat(cached).isEqualTo(original);
    // Only the execroot and external directory need hashing after the repository cache hit.
    assertThat(digestUtil.directoryHashes.getAndSet(0)).isEqualTo(2);

    FileSystemUtils.writeContentAsLatin1(first.getPath(), "other");
    metadata.put(first, FileArtifactValue.createForTesting(first));
    var changed = buildDiscarded(computer, spawn, metadata);
    assertThat(digestUtil.directoryHashes.get()).isEqualTo(4);
    assertThat(changed.digest()).isNotEqualTo(original.digest());
    assertMatchesRetained(computer, spawn, metadata, changed);
  }

  @Test
  public void externalSubtree_differentInputSetsAndRepositories() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var first = createSourceFile(metadata, "external/repo/a", "a");
    var second = createSourceFile(metadata, "external/repo/b", "b");
    var other = createSourceFile(metadata, "external/repository/a", "a");
    var local = createSourceFile(metadata, "local/file", "local");
    var computer = createMerkleTreeComputer(null);

    for (var inputs :
        ImmutableList.of(
            ImmutableList.of(first, second, other, local),
            ImmutableList.of(first, other, local),
            ImmutableList.of(second, local),
            ImmutableList.of(first, second, other, local))) {
      var spawn = new SpawnBuilder().withInputs(inputs).build();
      assertMatchesRetained(computer, spawn, metadata, buildDiscarded(computer, spawn, metadata));
    }
  }

  @Test
  public void externalSubtree_duplicateInputsAreStagedOnce() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var input = createSourceFile(metadata, "external/repo/dir/file", "content");
    var spawn =
        new SimpleSpawn(
            new FakeOwner("Mnemonic", "progress message", "//dummy:label"),
            ImmutableList.of("cmd"),
            ImmutableMap.of(),
            ImmutableMap.of(),
            SpawnInputs.of(
                NestedSetBuilder.<ActionInput>create(Order.STABLE_ORDER, input),
                NestedSetBuilder.<ActionInput>create(Order.STABLE_ORDER, input),
                ImmutableList.of()),
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(),
            /* mandatoryOutputs= */ null,
            ResourceSet.ZERO);
    var computer = createMerkleTreeComputer(null);
    var tree = buildDiscarded(computer, spawn, metadata);

    assertThat(tree.inputFiles()).isEqualTo(1);
    assertMatchesRetained(computer, spawn, metadata, tree);
  }

  @Test
  public void externalSubtree_mixedSourceAndGeneratedFilesAreNotCollapsed() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var source = createSourceFile(metadata, "external/repo/include/source.h", "source");
    var root =
        ArtifactRoot.asDerivedRoot(execRoot, ArtifactRoot.RootType.OUTPUT, "external", "repo");
    var generated = ActionsTestUtil.createArtifact(root, "include/generated.h");
    generated.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(generated.getPath(), "generated");
    metadata.put(generated, FileArtifactValue.createForTesting(generated));
    var spawn = new SpawnBuilder().withInputs(source, generated).build();
    var digestUtil = new CountingDigestUtil();
    var computer = new MerkleTreeComputer(digestUtil, null, "request", "command");

    var first = buildDiscarded(computer, spawn, metadata);
    int hashes = digestUtil.directoryHashes.getAndSet(0);
    assertThat(buildDiscarded(computer, spawn, metadata)).isEqualTo(first);
    assertThat(digestUtil.directoryHashes.get()).isEqualTo(hashes);
    assertMatchesRetained(computer, spawn, metadata, first);
  }

  @Test
  public void externalSubtree_sourceDirectoriesSubsumeExplicitChildren() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var child = createSourceFile(metadata, "external/repo/include/file", "child");
    var directory =
        ActionsTestUtil.createArtifactWithExecPath(
            ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)),
            PathFragment.create("external/repo/include"));
    metadata.put(directory, FileArtifactValue.createForTesting(directory));
    var computer = createMerkleTreeComputer(null);
    var spawn = new SpawnBuilder().withInputs(directory, child).build();
    var tree = buildDiscarded(computer, spawn, metadata);

    assertThat(tree.inputFiles()).isEqualTo(1);
    assertMatchesRetained(computer, spawn, metadata, tree);
  }

  @Test
  public void externalSubtree_respectsToolInputs() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var input = createSourceFile(metadata, "external/repo/include/tool", "tool");
    var spawn = new SpawnBuilder().withInputs(input).build();
    var computer = createMerkleTreeComputer(null);
    var nonTool = buildDiscarded(computer, spawn, metadata);
    var tools = ImmutableSet.of(input.getExecPath());
    var tree =
        computer.buildForSpawn(
            spawn,
            tools,
            null,
            createSpawnExecutionContext(spawn, metadata),
            MerkleTreeComputer.BlobPolicy.DISCARD);
    var retained =
        computer.buildForSpawn(
            spawn,
            tools,
            null,
            createSpawnExecutionContext(spawn, metadata),
            MerkleTreeComputer.BlobPolicy.KEEP);

    assertThat(tree.digest()).isNotEqualTo(nonTool.digest());
    assertThat(tree.digest()).isEqualTo(retained.digest());
    assertThat(tree.inputFiles()).isEqualTo(retained.inputFiles());
    assertThat(tree.inputBytes()).isEqualTo(retained.inputBytes());
  }

  @Test
  public void externalSubtree_respectsPathMapping() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var input = createSourceFile(metadata, "external/repo/include/file", "content");
    PathMapper mapper = path -> PathFragment.create("mapped").getRelative(path);
    var spawn = new SpawnBuilder().withInputs(input).setPathMapper(mapper).build();
    var computer = createMerkleTreeComputer(null);
    assertMatchesRetained(computer, spawn, metadata, buildDiscarded(computer, spawn, metadata));
  }

  @Test
  public void externalSubtree_pathMappedSpawnsReuseDirectoryDigests() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var first = createSourceFile(metadata, "external/repo/include/a.h", "first");
    var second = createSourceFile(metadata, "external/repo/include/b.h", "second");
    var spawn =
        new SpawnBuilder()
            .withInputs(first, second)
            .setPathMapper(MerkleTreeComputerTest::stripConfig)
            .build();
    var digestUtil = new CountingDigestUtil();
    var computer = createCountingMerkleTreeComputer(digestUtil);

    var original = buildDiscarded(computer, spawn, metadata);
    assertThat(digestUtil.directoryHashes.getAndSet(0)).isEqualTo(4);
    assertThat(buildDiscarded(computer, spawn, metadata)).isEqualTo(original);
    // Only the execroot and external directory need hashing after the repository cache hit.
    assertThat(digestUtil.directoryHashes.getAndSet(0)).isEqualTo(2);

    // The subtree is unaffected by path mapping and thus also shared with unmapped spawns.
    var unmappedSpawn = new SpawnBuilder().withInputs(first, second).build();
    assertThat(buildDiscarded(computer, unmappedSpawn, metadata)).isEqualTo(original);
    assertThat(digestUtil.directoryHashes.getAndSet(0)).isEqualTo(2);

    FileSystemUtils.writeContentAsLatin1(first.getPath(), "other");
    metadata.put(first, FileArtifactValue.createForTesting(first));
    var changed = buildDiscarded(computer, spawn, metadata);
    assertThat(digestUtil.directoryHashes.get()).isEqualTo(4);
    assertThat(changed.digest()).isNotEqualTo(original.digest());
    assertMatchesRetained(computer, spawn, metadata, changed);
  }

  @Test
  public void externalSubtree_pathMappedSpawnWithMixedInputs() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var treeFile = addTreeArtifactWithFile(metadata, "tree", "tree");
    var inputs =
        ImmutableList.<ActionInput>of(
            createSourceFile(metadata, "a/local.h", "local"),
            createSourceFile(metadata, "external-sibling/a.h", "sibling"),
            createSourceFile(metadata, "external/repo/include/a.h", "a"),
            createSourceFile(metadata, "external/repo/include/z.h", "z"),
            createSourceFile(metadata, "external/repo-2/a.h", "a"),
            createSourceFile(metadata, "z/local.h", "local"),
            // Mapping reverses the order of these two.
            createGeneratedFile(metadata, "arm", "z.h", "z"),
            createGeneratedFile(metadata, "k8", "a.h", "a"),
            // Mapping makes these two collide.
            createGeneratedFile(metadata, "arm", "external/repo/include/m.h", "m"),
            createGeneratedFile(metadata, "k8", "external/repo/include/m.h", "m"),
            treeFile.getParent(),
            ActionsTestUtil.createVirtualActionInput("outputs/k8/bin/tool.params", "--flag"));
    var output =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            generatedRoot("k8"), "external/repo/output_dir");
    var spawn =
        new SpawnBuilder()
            .withInputs(inputs)
            .withOutput(output)
            .setPathMapper(MerkleTreeComputerTest::stripConfig)
            .build();
    var digestUtil = new CountingDigestUtil();
    var computer = createCountingMerkleTreeComputer(digestUtil);

    var first = buildDiscarded(computer, spawn, metadata);
    int hashes = digestUtil.directoryHashes.getAndSet(0);
    var second = buildDiscarded(computer, spawn, metadata);
    // external/repo, external/repo/include, external/repo-2 and the subtree of the tree artifact.
    assertThat(digestUtil.directoryHashes.get()).isEqualTo(hashes - 4);
    assertMatchesRetained(computer, spawn, metadata, first);
    assertMatchesRetained(computer, spawn, metadata, second);
  }

  @Test
  public void externalSubtree_filesMappedIntoOrOutOfRepositoryAreNotCollapsed() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var before = createSourceFile(metadata, "external/interleaved/a.h", "a");
    var after = createSourceFile(metadata, "external/interleaved/z.h", "z");
    var generated = createGeneratedFile(metadata, "k8", "m.h", "m");
    var stays = createSourceFile(metadata, "external/moved/a.h", "a");
    var moves = createSourceFile(metadata, "external/moved/b.h", "b");
    var renamed = createSourceFile(metadata, "external/renamed/a.h", "a");
    var reused = createSourceFile(metadata, "external/reused/a.h", "a");
    var mapping =
        ImmutableMap.of(
            generated.getExecPath(), PathFragment.create("external/interleaved/m.h"),
            moves.getExecPath(), PathFragment.create("local/b.h"),
            renamed.getExecPath(), PathFragment.create("external/renamed/b.h"));
    var inputs = ImmutableList.of(before, after, generated, stays, moves, renamed, reused);
    var unmappedSpawn = new SpawnBuilder().withInputs(inputs).build();
    var spawn =
        new SpawnBuilder()
            .withInputs(inputs)
            .setPathMapper(path -> mapping.getOrDefault(path, path))
            .build();
    var digestUtil = new CountingDigestUtil();
    var computer = createCountingMerkleTreeComputer(digestUtil);

    // Fill the cache with the unmapped subtrees, none of which may be used for a changed one.
    assertMatchesRetained(
        computer, unmappedSpawn, metadata, buildDiscarded(computer, unmappedSpawn, metadata));
    var first = buildDiscarded(computer, spawn, metadata);
    digestUtil.directoryHashes.set(0);
    var second = buildDiscarded(computer, spawn, metadata);
    // The execroot, local, external, external/interleaved and external/renamed. The remaining
    // files of external/moved and external/reused are reused.
    assertThat(digestUtil.directoryHashes.get()).isEqualTo(5);
    assertMatchesRetained(computer, spawn, metadata, first);
    assertMatchesRetained(computer, spawn, metadata, second);
  }

  @Test
  public void externalSubtree_collapsedDirectoryIsNotMapped() throws Exception {
    var metadata = new FakeActionInputFileCache();
    var input = createSourceFile(metadata, "external/repo/include/file", "content");
    PathMapper mapper =
        path ->
            path.equals(input.getExecPath())
                ? path
                : PathFragment.create("mapped").getRelative(path);
    var spawn = new SpawnBuilder().withInputs(input).setPathMapper(mapper).build();
    var computer = createMerkleTreeComputer(/* uploader= */ null);
    assertMatchesRetained(computer, spawn, metadata, buildDiscarded(computer, spawn, metadata));
  }

  /** Replaces the configuration segment of paths below the output root. */
  private static PathFragment stripConfig(PathFragment path) {
    return path.segmentCount() > 2 && path.getSegment(0).equals("outputs")
        ? PathFragment.create("outputs/cfg").getRelative(path.subFragment(2))
        : path;
  }

  private ArtifactRoot generatedRoot(String config) {
    return ArtifactRoot.asDerivedRoot(
        execRoot, ArtifactRoot.RootType.OUTPUT, "outputs", config, "bin");
  }

  private Artifact createGeneratedFile(
      FakeActionInputFileCache metadata, String config, String path, String content)
      throws IOException {
    var artifact = ActionsTestUtil.createArtifact(generatedRoot(config), path);
    artifact.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), content);
    metadata.put(artifact, FileArtifactValue.createForTesting(artifact));
    return artifact;
  }

  private static MerkleTreeComputer createCountingMerkleTreeComputer(
      CountingDigestUtil digestUtil) {
    var computer =
        new MerkleTreeComputer(
            digestUtil, /* remoteExecutionCache= */ null, "request", "command");
    // Discard the digest of the empty blob computed by the constructor.
    digestUtil.directoryHashes.set(0);
    return computer;
  }

  private Artifact createSourceFile(FakeActionInputFileCache metadata, String path, String content)
      throws IOException {
    var artifact =
        ActionsTestUtil.createArtifactWithExecPath(
            ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)),
            PathFragment.create(unicodeToInternal(path)));
    artifact.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), content);
    metadata.put(artifact, FileArtifactValue.createForTesting(artifact));
    return artifact;
  }

  private MerkleTree buildDiscarded(
      MerkleTreeComputer computer, Spawn spawn, InputMetadataProvider metadata) throws Exception {
    return computer.buildForSpawn(
        spawn,
        ImmutableSet.of(),
        null,
        createSpawnExecutionContext(spawn, metadata),
        MerkleTreeComputer.BlobPolicy.DISCARD);
  }

  private void assertMatchesRetained(
      MerkleTreeComputer computer, Spawn spawn, InputMetadataProvider metadata, MerkleTree tree)
      throws Exception {
    var retained =
        computer.buildForSpawn(
            spawn,
            ImmutableSet.of(),
            null,
            createSpawnExecutionContext(spawn, metadata),
            MerkleTreeComputer.BlobPolicy.KEEP_AND_REUPLOAD);
    assertThat(tree.digest()).isEqualTo(retained.digest());
    assertThat(tree.inputFiles()).isEqualTo(retained.inputFiles());
    assertThat(tree.inputBytes()).isEqualTo(retained.inputBytes());
  }

  private static final class CountingDigestUtil extends DigestUtil {
    final AtomicInteger directoryHashes = new AtomicInteger();

    CountingDigestUtil() {
      super(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    }

    @Override
    public Digest compute(byte[] data, int offset, int length) {
      directoryHashes.incrementAndGet();
      return super.compute(data, offset, length);
    }
  }

  /** Relative paths covering the empty path, nesting, siblings and segments sharing a prefix. */
  private static final class PathProvider extends TestParameterValuesProvider {
    @Override
    public ImmutableList<?> provideValues(Context context) {
      return Stream.of("", "a", "ab", "a/b", "a/bc", "ab/c", "a/b/c", "a/b/d", "b/a")
          .map(PathFragment::create)
          .collect(toImmutableList());
    }
  }

  @Test
  public void isParentDirectory_matchesGetParentDirectory(
      @TestParameter(valuesProvider = PathProvider.class) PathFragment parent,
      @TestParameter(valuesProvider = PathProvider.class) PathFragment path) {
    assertThat(MerkleTreeComputer.isParentDirectory(parent, path))
        .isEqualTo(parent.equals(path.getParentDirectory()));
  }

  private static final class DirectoryProvider extends TestParameterValuesProvider {
    @Override
    public ImmutableList<?> provideValues(Context context) {
      return ImmutableList.of(
          "", "a", "ab", "a/b", "a/bc", "ab/c", "a/b/c", "a/b/d", "z", "a/é", "a/ê");
    }
  }

  @Test
  public void buildForSpawn_directoryTransitions(
      @TestParameter(valuesProvider = DirectoryProvider.class) String firstDirectory,
      @TestParameter(valuesProvider = DirectoryProvider.class) String secondDirectory,
      @TestParameter boolean external)
      throws Exception {
    var sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(execRoot));
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    var fakeFileCache = new FakeActionInputFileCache();
    var spawnBuilder = new SpawnBuilder();
    var prefix = external ? "external/repo/" : "";
    var directories = ImmutableList.of(prefix + firstDirectory, prefix + secondDirectory);
    for (int i = 0; i < directories.size(); i++) {
      var execPath =
          PathFragment.create(unicodeToInternal(directories.get(i))).getRelative("file" + i);
      var artifact = ActionsTestUtil.createArtifactWithExecPath(sourceRoot, execPath);
      artifact.getPath().getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(artifact.getPath(), "content" + i);
      fakeFileCache.put(artifact, FileArtifactValue.createForTesting(artifact));
      spawnBuilder.withInputs(artifact);
    }
    var spawn = spawnBuilder.build();

    var merkleTree =
        (MerkleTree.Uploadable)
            createMerkleTreeComputer(/* uploader= */ null)
                .buildForSpawn(
                    spawn,
                    ImmutableSet.of(),
                    /* scrubber= */ null,
                    createSpawnExecutionContext(spawn, fakeFileCache),
                    MerkleTreeComputer.BlobPolicy.KEEP);

    assertThat(merkleTree.inputFiles()).isEqualTo(2);
    for (int i = 0; i < directories.size(); i++) {
      String directory = directories.get(i);
      Directory dir =
          findDirectory(merkleTree, directory.isEmpty() ? new String[0] : directory.split("/"));
      assertThat(dir.getFilesList())
          .contains(
              FileNode.newBuilder()
                  .setName("file" + i)
                  .setDigest(digestUtil.computeAsUtf8("content" + i))
                  .setIsExecutable(true)
                  .build());
      assertThat(dir.getFilesCount()).isEqualTo(firstDirectory.equals(secondDirectory) ? 2 : 1);
    }

    assertThat(
            createMerkleTreeComputer(/* uploader= */ null)
                .buildForSpawn(
                    spawn,
                    ImmutableSet.of(),
                    /* scrubber= */ null,
                    createSpawnExecutionContext(spawn, fakeFileCache),
                    MerkleTreeComputer.BlobPolicy.DISCARD)
                .digest())
        .isEqualTo(merkleTree.digest());
  }

  @Test
  public void duplicateTreeArtifactInput_stagedOnce() throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var treeArtifact =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(artifactRoot, "pkg/gen_src");
    treeArtifact.getPath().createDirectoryAndParents();
    var treeArtifactBuilder = TreeArtifactValue.newBuilder(treeArtifact);
    var treeFileArtifact = Artifact.TreeFileArtifact.createTreeOutput(treeArtifact, "gen.cc");
    FileSystemUtils.writeContentAsLatin1(treeFileArtifact.getPath(), "int main() {}");
    treeArtifactBuilder.putChild(
        treeFileArtifact, FileArtifactValue.createForTesting(treeFileArtifact));
    fakeFileCache.putTreeArtifact(treeArtifact, treeArtifactBuilder.build());

    // The same input can appear in both the mandatory and the discovered input set of an
    // input-discovering action, which are not deduplicated against each other.
    var spawn =
        new SimpleSpawn(
            new FakeOwner("Mnemonic", "progress message", "//dummy:label"),
            ImmutableList.of("cmd"),
            ImmutableMap.of(),
            ImmutableMap.of(),
            SpawnInputs.of(
                NestedSetBuilder.<ActionInput>create(Order.STABLE_ORDER, treeArtifact),
                NestedSetBuilder.<ActionInput>create(Order.STABLE_ORDER, treeArtifact),
                ImmutableList.of()),
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(),
            /* mandatoryOutputs= */ null,
            ResourceSet.ZERO);
    var merkleTree =
        (MerkleTree.Uploadable)
            createMerkleTreeComputer(/* uploader= */ null)
                .buildForSpawn(
                    spawn,
                    ImmutableSet.of(),
                    /* scrubber= */ null,
                    createSpawnExecutionContext(spawn, fakeFileCache),
                    MerkleTreeComputer.BlobPolicy.KEEP);

    Directory pkgDir = findDirectory(merkleTree, "outputs", "pkg");
    assertThat(pkgDir.getDirectoriesList().stream().map(DirectoryNode::getName))
        .containsExactly("gen_src");
    assertThat(pkgDir.getFilesList()).isEmpty();
  }

  @Test
  public void allInputsScrubbed_producesEmptyTree(@TestParameter boolean external)
      throws Exception {
    var fakeFileCache = new FakeActionInputFileCache();
    var artifact =
        external
            ? ActionsTestUtil.createArtifactWithExecPath(
                ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)),
                PathFragment.create("external/repo/dir/file"))
            : ActionsTestUtil.createArtifact(artifactRoot, "dir/file");
    artifact.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), "content");
    fakeFileCache.put(artifact, FileArtifactValue.createForTesting(artifact));
    var spawn = new SpawnBuilder().withInputs(artifact).build();
    var scrubConfig = Files.createTempFile("scrub", ".cfg");
    Files.writeString(scrubConfig, "rules { transform { omitted_inputs: \".*\" } }");
    var scrubber = Scrubber.parse(scrubConfig.toString());
    Files.deleteIfExists(scrubConfig);
    var digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);

    var merkleTree =
        (MerkleTree.Uploadable)
            createMerkleTreeComputer(/* uploader= */ null)
                .buildForSpawn(
                    spawn,
                    ImmutableSet.of(),
                    scrubber,
                    createSpawnExecutionContext(spawn, fakeFileCache),
                    MerkleTreeComputer.BlobPolicy.KEEP);

    assertThat(merkleTree.digest()).isEqualTo(digestUtil.compute(new byte[0]));
    assertThat(merkleTree.inputFiles()).isEqualTo(0);
    assertThat(merkleTree.inputBytes()).isEqualTo(0);
    assertThat(merkleTree.blobs()).isEmpty();

    var discarded =
        createMerkleTreeComputer(/* uploader= */ null)
            .buildForSpawn(
                spawn,
                ImmutableSet.of(),
                scrubber,
                createSpawnExecutionContext(spawn, fakeFileCache),
                MerkleTreeComputer.BlobPolicy.DISCARD);
    assertThat(discarded).isInstanceOf(MerkleTree.RootOnly.BlobsDiscarded.class);
    assertThat(discarded.digest()).isEqualTo(merkleTree.digest());
    assertThat(discarded.inputFiles()).isEqualTo(0);
    assertThat(discarded.inputBytes()).isEqualTo(0);
  }

  private static Directory findDirectory(MerkleTree.Uploadable merkleTree, String... pathSegments)
      throws Exception {
    var blobs = merkleTree.blobs();
    Directory current = Directory.parseFrom((byte[]) blobs.get(merkleTree.digest()));
    for (String segment : pathSegments) {
      Digest childDigest =
          current.getDirectoriesList().stream()
              .filter(d -> d.getName().equals(segment))
              .collect(onlyElement())
              .getDigest();
      current = Directory.parseFrom((byte[]) blobs.get(childDigest));
    }
    return current;
  }

  private Artifact.TreeFileArtifact addTreeArtifactWithFile(
      FakeActionInputFileCache fakeFileCache, String treeName, String content) throws IOException {
    var treeArtifact =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(artifactRoot, "dir/" + treeName);
    treeArtifact.getPath().createDirectoryAndParents();
    var treeFileArtifact = Artifact.TreeFileArtifact.createTreeOutput(treeArtifact, "file");
    FileSystemUtils.writeContentAsLatin1(treeFileArtifact.getPath(), content);
    fakeFileCache.putTreeArtifact(
        treeArtifact,
        TreeArtifactValue.newBuilder(treeArtifact)
            .putChild(treeFileArtifact, FileArtifactValue.createForTesting(treeFileArtifact))
            .build());
    return treeFileArtifact;
  }

  private static BulkTransferException lostInput(Map<Digest, Object> blobs, ActionInput input) {
    var digest =
        blobs.entrySet().stream()
            .filter(entry -> entry.getValue().equals(input))
            .map(Map.Entry::getKey)
            .collect(onlyElement());
    return new BulkTransferException(new CacheNotFoundException(digest, input.getExecPath()));
  }

  /** Lets a subtree upload fail only once the failure of another one has been reported. */
  private static final class UploadFailure {
    private final CountDownLatch failing = new CountDownLatch(1);
    private volatile Thread thread;

    /** Called by the upload right before it fails. */
    void failing() {
      thread = Thread.currentThread();
      failing.countDown();
    }

    /** Waits until the failure has been reported to all futures that depend on the upload. */
    void awaitReported() throws InterruptedException {
      failing.await();
      // Every upload runs on a thread of its own, which completes the futures that depend on the
      // upload before it terminates.
      thread.join();
    }
  }

  /** A {@link MerkleTreeUploader} that only counts calls to {@link #ensureInputsPresent}. */
  private static class CountingMerkleTreeUploader implements MerkleTreeUploader {
    final AtomicInteger ensureInputsPresentCount = new AtomicInteger();

    @Override
    public ListenableFuture<Void> uploadBlob(
        RemoteActionExecutionContext context, Digest digest, byte[] data, boolean force) {
      return immediateVoidFuture();
    }

    @Override
    public ListenableFuture<Void> uploadFile(
        RemoteActionExecutionContext context,
        Digest digest,
        Path path,
        PathFragment execPath,
        boolean force) {
      return immediateVoidFuture();
    }

    @Override
    public ListenableFuture<Void> uploadDeterministicWriter(
        RemoteActionExecutionContext context,
        Digest digest,
        DeterministicWriter deterministicWriter,
        boolean force) {
      return immediateVoidFuture();
    }

    @Override
    public void ensureInputsPresent(
        RemoteActionExecutionContext context, MerkleTree.Uploadable merkleTree, boolean force)
        throws IOException, InterruptedException {
      ensureInputsPresentCount.incrementAndGet();
    }
  }

  private MerkleTreeComputer createMerkleTreeComputer(MerkleTreeUploader uploader) {
    return new MerkleTreeComputer(
        new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256),
        uploader,
        "buildRequestId",
        "commandId");
  }

  private FakeSpawnExecutionContext createSpawnExecutionContext(
      Spawn spawn, InputMetadataProvider inputMetadataProvider) {
    return new FakeSpawnExecutionContext(
        spawn,
        inputMetadataProvider,
        execRoot,
        new FileOutErr(),
        ImmutableClassToInstanceMap.of(),
        /* actionFileSystem= */ null);
  }
}
