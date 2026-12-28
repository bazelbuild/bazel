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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.base.Predicates.alwaysFalse;
import static com.google.common.base.Predicates.alwaysTrue;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.Futures.transform;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.util.StringEncoding.internalToUnicode;
import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;
import static java.lang.Math.max;
import static java.util.Comparator.comparing;
import static java.util.Map.entry;

import build.bazel.remote.execution.v2.Action;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.NodeProperties;
import build.bazel.remote.execution.v2.NodeProperty;
import build.bazel.remote.execution.v2.SymlinkNode;
import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.base.Throwables;
import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Lists;
import com.google.common.util.concurrent.AsyncCallable;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper.BasicActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.RunfilesArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.UnresolvedSymlinkArtifact;
import com.google.devtools.build.lib.actions.ArtifactPathResolver;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.LostInputsExecException;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.StaticInputMetadataProvider;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.concurrent.TaskDeduplicator;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.remote.Scrubber;
import com.google.devtools.build.lib.remote.Scrubber.SpawnScrubber;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext.CachePolicy;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.util.TestType;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/**
 * Computes a Merkle tree for a set of inputs, as expected by {@link Action#getInputRootDigest()}
 *
 * <p>Remote execution should allow a developer to run up to thousands of actions remotely in
 * parallel on a regular machine. As a result, this class is optimized with the following goals in
 * the order of decreasing importance:
 *
 * <ul>
 *   <li>Above all else, keep peak memory usage as low as possible so that Bazel doesn't OOM when
 *       running many remote execution actions in parallel. Allocations with sizes linear in the
 *       number of spawn inputs should be avoided if possible and kept as small as possible.
 *   <li>Make incremental builds as fast as possible.
 *   <li>Keep the size of caches kept between builds as small as possible.
 */
public final class MerkleTreeComputer {
  // This class achieves its goals via the following observations:
  //
  // * Incremental builds typically have a large number of cache hits and the only information about
  //   a Merkle tree needed to check for a cache hit is the root digest. We can thus avoid
  //   materializing the full tree unless the cache check fails.
  // * Certain artifacts are known to form self-contained Merkle trees that never intersect
  //   with any other Merkle tree. This includes tree artifacts, runfiles directories and source
  //   directories. The Merkle trees for such artifacts can be computed and uploaded to the remote
  //   cache independently. Only their root digest has to be kept around for inclusion in other
  //   Merkle trees.
  // * FileArtifactValue's fully describe their contents and can thus be used as cache keys for
  //   inter-build caches. By using a weak reference for the key, they can be cleaned up
  //   automatically as soon as their contents change or they are no longer relevant.
  // * Instead of basing caching decisions on a particular remote cache TTL, we can optimistically
  //   assume that every blob that has been uploaded is still in the cache if we support a mode in
  //   which all blobs can be forcibly recomputed and re-uploaded on missing digests.
  // * While the inputs of a spawn naturally form a map of paths to contents, this map doesn't have
  //   to be materialized in memory. Instead, it suffices to maintain a list of inputs that is
  //   sorted by lazily computed paths. This drastically reduces peak memory usage.
  // * When visiting the inputs of a spawn in hierarchical order, once a directory is left once,
  //   it will never be entered again. At that point, the proto describing it can be built and
  //   digested and intermediate structures are no longer needed.

  private static final PathFragment EXTERNAL_DIRECTORY = PathFragment.create("external");
  private static final NodeProperties TOOL_NODE_PROPERTIES =
      NodeProperties.newBuilder()
          .addProperties(NodeProperty.newBuilder().setName("bazel_tool_input"))
          .build();
  private static final Comparator<ActionInput> EXEC_PATH_COMPARATOR =
      comparing(ActionInput::getExecPath, HIERARCHICAL_COMPARATOR);

  // Building Merkle trees mostly involves computing hashes of protos and is thus CPU-bound.
  // TODO: Source directories are also visited on this pool in a single-threaded manner.
  private static final ExecutorService MERKLE_TREE_BUILD_POOL =
      Executors.newFixedThreadPool(
          // Run with reduced parallelism in tests to reproduce potential deadlocks more easily.
          Math.min(
              TestType.isInTest() ? 4 : Integer.MAX_VALUE,
              Runtime.getRuntime().availableProcessors()),
          Thread.ofPlatform().name("merkle-tree-build-", 0).factory());

  // Uploading Merkle trees mostly involves waiting on networking futures, for which virtual threads
  // are ideal.

  private static final ExecutorService MERKLE_TREE_UPLOAD_POOL =
      Executors.newThreadPerTaskExecutor(
          Thread.ofVirtual().name("merkle-tree-upload-", 0).factory());

  // Keyed on FileArtifactValue-like object describing the contents of the subtree. Since weak keys
  // imply identity comparison, the key type can't be just FileArtifactValue as not every aggregate
  // input has a FileArtifactValue that is retained alongside its contents.
  private static final Cache<Object, MerkleTree.RootOnly> persistentToolSubTreeCache =
      Caffeine.newBuilder().weakKeys().build();
  private static final Cache<Object, MerkleTree.RootOnly> persistentNonToolSubTreeCache =
      Caffeine.newBuilder().weakKeys().build();

  // @GuardedBy("MerkleTreeComputer.class") for writes, reads use double-checked locking.
  @Nullable private static volatile Scrubber lastScrubber;

  private final DigestUtil digestUtil;
  @Nullable private final MerkleTreeUploader merkleTreeUploader;
  private final String buildRequestId;
  private final String commandId;
  private final Digest emptyDigest;
  private final MerkleTree.Uploadable emptyTree;
  private final TaskDeduplicator<InFlightCacheKey, InFlightAttributes, MerkleTree.RootOnly>
      inFlightComputations = new TaskDeduplicator<>();
  private final AtomicLong inFlightComputationSequence = new AtomicLong();
  // Cache keys retain file metadata, so bound them by input count and the command lifetime.
  private final Cache<ExternalSubtreeKey, MerkleTree.RootOnly> externalSubtreeCache =
      Caffeine.newBuilder()
          .maximumWeight(8_000_000)
          .<ExternalSubtreeKey, MerkleTree.RootOnly>weigher(
              (key, root) -> 1 + key.inputs.length / 2)
          .build();

  public MerkleTreeComputer(
      DigestUtil digestUtil,
      @Nullable MerkleTreeUploader remoteExecutionCache,
      String buildRequestId,
      String commandId) {
    this.digestUtil = digestUtil;
    this.merkleTreeUploader = remoteExecutionCache;
    this.buildRequestId = buildRequestId;
    this.commandId = commandId;
    var emptyBlob = new byte[0];
    this.emptyDigest = digestUtil.compute(emptyBlob);
    this.emptyTree =
        new MerkleTree.Uploadable(
            new MerkleTree.RootOnly.BlobsUploaded(emptyDigest, 0, 0), ImmutableSortedMap.of());
  }

  /**
   * Specifies which blobs should be retained in the Merkle tree.
   *
   * <p>The constants are ordered from the weakest to the strongest policy: the result of a
   * computation performed with a given policy also satisfies every preceding one. Deduplication of
   * ongoing sub-Merkle tree computations relies on this order to decide whether an ongoing
   * computation can be joined.
   */
  public enum BlobPolicy {
    /**
     * No blobs are retained and the returned MerkleTree is a {@link MerkleTree.RootOnly}.
     *
     * <p>This is the most lightweight policy. It always suffices when checking for a remote cache
     * hit and may suffice for remote execution when a cache hit is expected.
     */
    DISCARD,

    /**
     * Retains all blobs in the tree that aren't contained in subtrees that have already been
     * uploaded.
     *
     * <p>Only blobs that have been uploaded to the remote cache during the lifetime of the Bazel
     * server are omitted from this tree. This usually suffices for remote execution unless the
     * remote cache loses entries.
     */
    KEEP,

    /**
     * Retains all blobs in the tree and also forces the reupload of all subtrees.
     *
     * <p>This is only needed in exceptional cases, such as when the remote cache has lost entries
     * while the Bazel server is running.
     */
    KEEP_AND_REUPLOAD,
  }

  /**
   * The key type for the cache used to deduplicate ongoing computations and possibly uploading of
   * sub-Merkle trees.
   *
   * @param cacheKey the value describing the contents of the aggregate {@link ActionInput} that
   *     forms the subtree, compared by value
   * @param isTool whether the subtree consists of tool inputs
   * @param uploadBlobs whether the blobs in this tree will be uploaded
   * @param unmappedExecPath the exec path of the aggregate input, included only when path mapping
   *     is used and reusing an ongoing computation for an identical mapped subtree with a different
   *     unmapped exec path would be incorrect (currently only because the failure case of a lost
   *     input depends on the unmapped path)
   */
  private record InFlightCacheKey(
      Object cacheKey,
      boolean isTool,
      boolean uploadBlobs,
      @Nullable PathFragment unmappedExecPath) {}

  /**
   * Describes what an ongoing sub-Merkle tree computation produces, which determines whether other
   * computations can join it.
   *
   * @param blobPolicy the policy the computation was started with
   * @param sequenceNumber a number assigned before the computation is registered, so that a
   *     computation started before a given call to {@link #computeIfAbsent} has a lower number than
   *     the one that call assigns to itself
   */
  private record InFlightAttributes(BlobPolicy blobPolicy, long sequenceNumber) {}

  /**
   * Whether an ongoing computation with the attributes {@code ongoing} produces a result that also
   * satisfies a call with the attributes {@code requested}.
   */
  private static boolean canJoin(InFlightAttributes ongoing, InFlightAttributes requested) {
    // BlobPolicy constants are ordered from the weakest to the strongest policy, so an ongoing
    // computation is reusable if its policy retains at least as much as the requested one. In
    // particular, a KEEP_AND_REUPLOAD computation never joins a KEEP one, which wouldn't reupload
    // the blobs that the remote cache lost.
    if (ongoing.blobPolicy().compareTo(requested.blobPolicy()) < 0) {
      return false;
    }
    // A KEEP_AND_REUPLOAD computation additionally has to reupload the blobs after the request
    // discovered that they are missing. An ongoing computation that started earlier may already
    // have uploaded them before they were lost, so only a later one will do.
    return requested.blobPolicy() != BlobPolicy.KEEP_AND_REUPLOAD
        || ongoing.sequenceNumber() > requested.sequenceNumber();
  }

  /**
   * Builds a Merkle tree for the inputs of a {@link Spawn}.
   *
   * @param toolInputs the set of paths of inputs that are considered tools. Note that these paths
   *     are not exec paths, but those returned as keys by {@link
   *     com.google.devtools.build.lib.exec.SpawnInputExpander#getInputMapping}, i.e., they have
   *     already been subject to path mapping and runfiles tree as well as tree artifact expansion.
   *     Callers have to ensure that paths within an aggregate artifact are either all tools or all
   *     non-tools.
   * @param scrubber the invocation-global scrubber, or null if no scrubbing should be performed
   * @param blobPolicy used to decide which blobs should be retained in the returned Merkle tree. If
   *     {@code KEEP_AND_REUPLOAD} is used, all blobs in the tree are retained and the resulting
   *     Merkle tree will be a {@link MerkleTree.Uploadable}.
   * @throws LostInputsExecException if inputs to this spawn that are remote-only have been
   *     discovered to be missing from the remote cache. Action or build rewinding may be able to
   *     recover from this.
   */
  public MerkleTree buildForSpawn(
      Spawn spawn,
      Set<PathFragment> toolInputs,
      @Nullable Scrubber scrubber,
      SpawnExecutionContext spawnExecutionContext,
      BlobPolicy blobPolicy)
      throws IOException, InterruptedException, LostInputsExecException {
    try (SilentCloseable c = Profiler.instance().profile("MerkleTreeComputer.buildForSpawn")) {
      return doBuildForSpawn(spawn, toolInputs, scrubber, spawnExecutionContext, blobPolicy);
    }
  }

  private MerkleTree doBuildForSpawn(
      Spawn spawn,
      Set<PathFragment> toolInputs,
      @Nullable Scrubber scrubber,
      SpawnExecutionContext spawnExecutionContext,
      BlobPolicy blobPolicy)
      throws IOException, InterruptedException, LostInputsExecException {
    // The scrubber is a per-invocation setting and invocations do not overlap, so it can be tracked
    // in a static variable.
    if (!Objects.equals(scrubber, lastScrubber)) {
      synchronized (MerkleTreeComputer.class) {
        if (!Objects.equals(scrubber, lastScrubber)) {
          persistentToolSubTreeCache.invalidateAll();
          persistentNonToolSubTreeCache.invalidateAll();
          lastScrubber = scrubber;
        }
      }
    }
    PathMapper pathMapper = spawn.getPathMapper();
    // Add output directories to inputs so that they are created as empty directories by the
    // executor. The spec only requires the executor to create the parent directory of an output
    // directory, which differs from the behavior of both local and sandboxed execution.
    List<ActionInput> outputDirectories = null;
    for (ActionInput output : spawn.getOutputFiles()) {
      if (output instanceof Artifact artifact && artifact.isTreeArtifact()) {
        if (outputDirectories == null) {
          outputDirectories = new ArrayList<>(1);
        }
        outputDirectories.add(new EmptyInputDirectory(artifact));
      }
    }
    SpawnInputs inputFiles =
        outputDirectories != null
            ? spawn.getInputFiles().plus(outputDirectories)
            : spawn.getInputFiles();
    var metadata =
        TracingMetadataUtils.buildMetadata(
            buildRequestId, commandId, "subtree", spawn.getResourceOwner());
    var remoteActionExecutionContext =
        RemoteActionExecutionContext.create(
            spawn,
            spawnExecutionContext,
            metadata,
            CachePolicy.REMOTE_CACHE_ONLY,
            // Inputs missing from the remote cache may be uploaded from the disk cache.
            CachePolicy.DISK_CACHE_ONLY);
    try {
      // Sorting the inputs and building the tree are CPU-bound, so they run on the build pool
      // rather than on the potentially many threads that call this method.
      return getFromFuture(
          Futures.submitAsync(
              () -> {
                // Reduce peak memory usage by avoiding the allocation of intermediate arrays and
                // sorted map, as well as the prolonged retention of mapped paths. All of these can
                // be reconstructed on-the-fly while iterating over the inputs, only the sorted
                // order has to be retained.
                var allInputs =
                    ImmutableList.sortedCopyOf(
                        pathMapper.isNoop()
                            ? EXEC_PATH_COMPARATOR
                            : comparing(
                                input -> pathMapper.map(input.getExecPath()),
                                HIERARCHICAL_COMPARATOR),
                        inputFiles.flatten());
                try {
                  List<ActionInput> inputsToBuild = allInputs;
                  if (blobPolicy == BlobPolicy.DISCARD
                      && toolInputs.isEmpty()
                      && scrubber == null) {
                    inputsToBuild =
                        collapseExternalSubtrees(
                            allInputs,
                            pathMapper,
                            spawnExecutionContext.getInputMetadataProvider(),
                            spawnExecutionContext.getPathResolver());
                  }
                  return build(
                      inputsToBuild,
                      pathMapper.isNoop()
                          ? ActionInput::getExecPath
                          // Collapsed directories are already at their mapped location.
                          : input ->
                              input instanceof PrecomputedDirectory
                                  ? input.getExecPath()
                                  : pathMapper.map(input.getExecPath()),
                      Function.identity(),
                      toolInputs.isEmpty() ? alwaysFalse() : toolInputs::contains,
                      scrubber != null ? scrubber.forSpawn(spawn) : null,
                      spawnExecutionContext.getInputMetadataProvider(),
                      spawnExecutionContext.getPathResolver(),
                      remoteActionExecutionContext,
                      blobPolicy);
                } catch (IOException e) {
                  throw new WrappedException(e);
                } catch (InterruptedException e) {
                  throw new WrappedException(e);
                }
              },
              MERKLE_TREE_BUILD_POOL));
    } catch (BulkTransferException e) {
      e.getLostArtifacts(spawnExecutionContext.getInputMetadataProvider()::getInput)
          .throwIfNotEmpty();
      throw e;
    }
  }

  /** Paths compare by value, while immutable file metadata compares by identity. */
  private static final class ExternalSubtreeKey {
    private final PathFragment directory;
    private final Object[] inputs;
    private final int hash;

    ExternalSubtreeKey(PathFragment directory, Object[] inputs) {
      this.directory = directory;
      this.inputs = inputs;
      int hash = directory.hashCode();
      for (int i = 0; i < inputs.length; i += 2) {
        hash = 31 * (31 * hash + inputs[i].hashCode()) + System.identityHashCode(inputs[i + 1]);
      }
      this.hash = hash;
    }

    @Override
    public int hashCode() {
      return hash;
    }

    @Override
    public boolean equals(Object obj) {
      if (!(obj instanceof ExternalSubtreeKey other)
          || hash != other.hash
          || !directory.equals(other.directory)
          || inputs.length != other.inputs.length) {
        return false;
      }
      for (int i = 0; i < inputs.length; i += 2) {
        if (!inputs[i].equals(other.inputs[i]) || inputs[i + 1] != other.inputs[i + 1]) {
          return false;
        }
      }
      return true;
    }
  }

  /**
   * Reuses repository source trees shared by spawns that only need their input root digest.
   *
   * @param sortedInputs the inputs in the hierarchical order of their mapped paths
   */
  private List<ActionInput> collapseExternalSubtrees(
      List<ActionInput> sortedInputs,
      PathMapper pathMapper,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver pathResolver)
      throws IOException, InterruptedException {
    // Mapping a path can be costly, so only map those needed to find the inputs below external/,
    // which are contiguous.
    var mappedPaths = Lists.transform(sortedInputs, input -> pathMapper.map(input.getExecPath()));
    int start = Collections.binarySearch(mappedPaths, EXTERNAL_DIRECTORY, HIERARCHICAL_COMPARATOR);
    if (start < 0) {
      start = -start - 1;
    }
    List<ActionInput> collapsed = null;
    while (start < sortedInputs.size()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      var path = mappedPaths.get(start);
      if (!path.startsWith(EXTERNAL_DIRECTORY)) {
        break;
      }
      if (path.segmentCount() < 3) {
        if (collapsed != null) {
          collapsed.add(sortedInputs.get(start));
        }
        start++;
        continue;
      }
      var directory = path.subFragment(0, 2);
      int end = start + 1;
      while (end < sortedInputs.size() && mappedPaths.get(end).startsWith(directory)) {
        end++;
      }
      var inputs = sortedInputs.subList(start, end);
      var key =
          externalSubtreeKey(
              directory, inputs, mappedPaths.subList(start, end), metadataProvider);
      if (key == null) {
        if (collapsed != null) {
          collapsed.addAll(inputs);
        }
      } else {
        var root = externalSubtreeCache.getIfPresent(key);
        if (root == null) {
          root =
              buildWithPrecomputedSubTrees(
                      ImmutableMap.of(),
                      inputs,
                      input -> input.getExecPath().relativeTo(directory),
                      Function.identity(),
                      alwaysFalse(),
                      /* spawnScrubber= */ null,
                      metadataProvider,
                      pathResolver,
                      BlobPolicy.DISCARD)
                  .root();
          externalSubtreeCache.put(key, root);
        }
        if (collapsed == null) {
          collapsed = new ArrayList<>(sortedInputs.size());
          collapsed.addAll(sortedInputs.subList(0, start));
        }
        collapsed.add(new PrecomputedDirectory(directory, root));
      }
      start = end;
    }
    if (collapsed == null) {
      return sortedInputs;
    }
    collapsed.addAll(sortedInputs.subList(start, sortedInputs.size()));
    return collapsed;
  }

  /**
   * Returns the cache key for the subtree at {@code directory} or null if it can't be reused.
   *
   * <p>Only subtrees that path mapping leaves alone are reused. They are thus the same for all
   * spawns, no matter whether and how their paths are mapped.
   */
  @Nullable
  private static ExternalSubtreeKey externalSubtreeKey(
      PathFragment directory,
      List<ActionInput> inputs,
      List<PathFragment> mappedPaths,
      InputMetadataProvider metadataProvider)
      throws IOException, InterruptedException {
    var refs = new Object[2 * inputs.size()];
    for (int i = 0; i < inputs.size(); i++) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      if (!(inputs.get(i) instanceof Artifact artifact)
          || !artifact.isSourceArtifact()
          || !mappedPaths.get(i).equals(artifact.getExecPath())) {
        return null;
      }
      FileArtifactValue metadata = metadataProvider.getInputMetadata(artifact);
      if (metadata == null
          || metadata.getType() != FileStateType.REGULAR_FILE
          || metadata.getDigest() == null) {
        return null;
      }
      refs[2 * i] = artifact.getExecPath();
      refs[2 * i + 1] = metadata;
    }
    return new ExternalSubtreeKey(directory, refs);
  }

  private static final class PrecomputedDirectory extends BasicActionInput {
    private final PathFragment path;
    private final MerkleTree.RootOnly root;

    PrecomputedDirectory(PathFragment path, MerkleTree.RootOnly root) {
      this.path = path;
      this.root = root;
    }

    @Override
    public PathFragment getExecPath() {
      return path;
    }

    @Override
    public String getExecPathString() {
      return path.getPathString();
    }
  }

  /**
   * An {@link ActionInput} that is a child of another one at a given relative path.
   *
   * <p>This is used as a memory optimization as it avoids storing full absolute paths for children
   * of a source directory.
   */
  private static class ChildActionInput extends BasicActionInput {
    private final ActionInput parent;
    private final String relativePath;

    ChildActionInput(ActionInput parent, PathFragment relativePath) {
      this.parent = parent;
      // Unwrap the PathFragment to save memory - it is not retained elsewhere.
      this.relativePath = relativePath.getPathString();
    }

    @Override
    public PathFragment getExecPath() {
      return parent.getExecPath().getRelative(relativePath);
    }

    @Override
    public String getExecPathString() {
      return getExecPath().getPathString();
    }
  }

  static Path resolveInputPath(ActionInput input, RemoteActionExecutionContext context) {
    // Trees built by buildForFiles have no spawn. Their inputs carry the file paths directly.
    var spawnContext = context.getSpawnExecutionContext();
    return resolveInputPath(
        input, spawnContext == null ? PATH_ACTION_INPUT_RESOLVER : spawnContext.getPathResolver());
  }

  private static Path resolveInputPath(ActionInput input, ArtifactPathResolver pathResolver) {
    if (input instanceof ChildActionInput child) {
      // Read children from the directory that was enumerated. A cached external repository can
      // be available through the parent artifact without a corresponding execroot symlink.
      return pathResolver.toPath(child.parent).getRelative(child.relativePath);
    }
    return pathResolver.toPath(input);
  }

  /**
   * Adapts a {@link Path} to an {@link ActionInput}.
   *
   * <p>This is only used for remote repository execution and tests and thus its memory usage
   * doesn't matter.
   */
  private static class PathActionInput extends BasicActionInput {
    private final PathFragment execPath;
    private final Path path;

    PathActionInput(PathFragment execPath, Path path) {
      this.execPath = execPath;
      this.path = path;
    }

    @Override
    public PathFragment getExecPath() {
      return execPath;
    }

    @Override
    public String getExecPathString() {
      return execPath.getPathString();
    }

    Path getPath() {
      return path;
    }
  }

  private static final ArtifactPathResolver PATH_ACTION_INPUT_RESOLVER =
      new ArtifactPathResolver() {
        @Override
        public Path toPath(ActionInput actionInput) {
          return ((PathActionInput) actionInput).getPath();
        }

        @Override
        public Path convertPath(Path path) {
          throw new UnsupportedOperationException();
        }

        @Override
        public Root transformRoot(Root root) {
          throw new UnsupportedOperationException();
        }
      };

  /**
   * Builds a Merkle tree for a set of files and their logical paths.
   *
   * <p>The only use outside testing is by repository rules. Use {@link #buildForSpawn} for
   * everything else.
   */
  public MerkleTree.Uploadable buildForFiles(Map<PathFragment, Path> inputs)
      throws IOException, InterruptedException {
    try (SilentCloseable c = Profiler.instance().profile("MerkleTreeComputer.buildForFiles")) {
      // BlobPolicy.KEEP_AND_REUPLOAD always results in a MerkleTree.Uploadable.
      return (MerkleTree.Uploadable)
          getFromFuture(
              build(
                  ImmutableList.sortedCopyOf(
                      comparing(PathActionInput::getExecPath, HIERARCHICAL_COMPARATOR),
                      Collections2.transform(
                          inputs.entrySet(), e -> new PathActionInput(e.getKey(), e.getValue()))),
                  PathActionInput::getExecPath,
                  Function.identity(),
                  alwaysFalse(),
                  /* spawnScrubber= */ null,
                  StaticInputMetadataProvider.empty(),
                  PATH_ACTION_INPUT_RESOLVER,
                  /* remoteActionExecutionContext= */ null,
                  BlobPolicy.KEEP_AND_REUPLOAD));
    }
  }

  private <T> ListenableFuture<MerkleTree> build(
      Collection<T> sortedInputs,
      Function<? super T, PathFragment> getPath,
      Function<? super T, ? extends ActionInput> getInput,
      Predicate<PathFragment> isToolInput,
      @Nullable SpawnScrubber spawnScrubber,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      @Nullable RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy) {
    var subTreesFuture =
        precomputeSubTrees(
            sortedInputs,
            getPath,
            getInput,
            isToolInput,
            metadataProvider,
            artifactPathResolver,
            remoteActionExecutionContext,
            blobPolicy);
    return transform(
        subTreesFuture,
        subTreeRoots -> {
          try {
            return buildWithPrecomputedSubTrees(
                subTreeRoots,
                sortedInputs,
                getPath,
                getInput,
                isToolInput,
                spawnScrubber,
                metadataProvider,
                artifactPathResolver,
                blobPolicy);
          } catch (IOException e) {
            throw new WrappedException(e);
          } catch (InterruptedException e) {
            throw new WrappedException(e);
          }
        },
        subTreesFuture.isDone() ? directExecutor() : MERKLE_TREE_BUILD_POOL);
  }

  private <T> MerkleTree buildWithPrecomputedSubTrees(
      ImmutableMap<T, MerkleTree.RootOnly> subTreeRoots,
      Collection<T> sortedInputs,
      Function<? super T, PathFragment> getPath,
      Function<? super T, ? extends ActionInput> getInput,
      Predicate<PathFragment> isToolInput,
      @Nullable SpawnScrubber spawnScrubber,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      BlobPolicy blobPolicy)
      throws IOException, InterruptedException {
    if (sortedInputs.isEmpty()) {
      return emptyTree;
    }

    long inputFiles = 0;
    long inputBytes = 0;
    var blobs =
        blobPolicy == BlobPolicy.DISCARD
            ? null
            : new TreeMap<
                /* Digest | FileArtifactValue */ Object,
                /* byte[] | ActionInput | DeterministicWriter */ Object>(
                MerkleTree.Uploadable.DIGEST_AND_METADATA_COMPARATOR);
    byte[][] discardScratch = blobPolicy == BlobPolicy.DISCARD ? new byte[1][] : null;
    Deque<Directory.Builder> directoryStack = new ArrayDeque<>();
    directoryStack.push(Directory.newBuilder());

    PathFragment currentParent = PathFragment.EMPTY_FRAGMENT;
    PathFragment lastSourceDirPath = null;
    PathFragment lastPath = null;
    for (T rawInput : sortedInputs) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }

      PathFragment path = getPath.apply(rawInput);
      // The same path may appear multiple times if the inputs are outputs of shared actions,
      // if identical inputs are not deduplicated or if path mapping maps artifacts from
      // different configurations to the same path. Only stage the first one as we assume
      // that the inputs have been validated before.
      if (path.equals(lastPath)) {
        continue;
      }
      lastPath = path;
      if (spawnScrubber != null && spawnScrubber.shouldOmitInput(path)) {
        continue;
      }
      if (lastSourceDirPath != null) {
        if (path.startsWith(lastSourceDirPath)) {
          // The input is part of a source directory that has already been added to the tree.
          continue;
        }
        lastSourceDirPath = null;
      }
      ActionInput input = getInput.apply(rawInput);
      if (!isParentDirectory(currentParent, path)) {
        PathFragment newParent = checkNotNull(path.getParentDirectory());
        String currentParentString = currentParent.getPathString();
        String newParentString = newParent.getPathString();
        int commonPrefixLength = currentParent.getCommonPrefixLength(newParent);
        // Only retain complete common segments, including when one string is a prefix of the
        // other (e.g. "a/b" and "a/bc").
        if ((commonPrefixLength < currentParentString.length()
                && currentParentString.charAt(commonPrefixLength) != PathFragment.SEPARATOR_CHAR)
            || (commonPrefixLength < newParentString.length()
                && newParentString.charAt(commonPrefixLength) != PathFragment.SEPARATOR_CHAR)) {
          commonPrefixLength =
              max(
                  0,
                  currentParentString.lastIndexOf(
                      PathFragment.SEPARATOR_CHAR, commonPrefixLength - 1));
        }
        inputBytes +=
            unwindDirectoryStack(
                directoryStack, currentParentString, commonPrefixLength, discardScratch, blobs);
        for (int end = newParentString.length();
            end > commonPrefixLength;
            end = max(0, newParentString.lastIndexOf(PathFragment.SEPARATOR_CHAR, end - 1))) {
          directoryStack.push(Directory.newBuilder());
        }
        currentParent = newParent;
      }

      Directory.Builder currentDirectory = checkNotNull(directoryStack.peek());
      String name = internalToUnicode(path.getBaseName());
      var nodeProperties = isToolInput.test(path) ? TOOL_NODE_PROPERTIES : null;

      switch (input) {
        case TreeArtifact _, RunfilesArtifact _ -> {
          var subTreeRoot =
              Preconditions.checkNotNull(
                  subTreeRoots.get(rawInput), "missing subtree for %s", input);
          currentDirectory.addDirectories(
              DirectoryNode.newBuilder().setName(name).setDigest(subTreeRoot.digest()).build());
          inputFiles += subTreeRoot.inputFiles();
          inputBytes += subTreeRoot.inputBytes();
        }
        case UnresolvedSymlinkArtifact symlink -> {
          var metadata =
              checkNotNull(
                  metadataProvider.getInputMetadata(symlink), "missing metadata: %s", symlink);
          var builder =
              SymlinkNode.newBuilder()
                  .setName(name)
                  .setTarget(internalToUnicode(metadata.getUnresolvedSymlinkTarget()));
          if (nodeProperties != null) {
            builder.setNodeProperties(nodeProperties);
          }
          currentDirectory.addSymlinks(builder.build());
          inputFiles++;
        }
        case Artifact fileOrSourceDirectory -> {
          var metadata =
              checkNotNull(
                  metadataProvider.getInputMetadata(fileOrSourceDirectory),
                  "missing metadata: %s",
                  fileOrSourceDirectory);
          if (metadata.getType() == FileStateType.DIRECTORY) {
            var subTreeRoot =
                Preconditions.checkNotNull(
                    subTreeRoots.get(rawInput), "missing subtree for %s", input);
            currentDirectory.addDirectories(
                DirectoryNode.newBuilder().setName(name).setDigest(subTreeRoot.digest()).build());
            inputFiles += subTreeRoot.inputFiles();
            inputBytes += subTreeRoot.inputBytes();
            // The source directory subsumes all children paths, which may be staged separately as
            // individual files or subdirectories. We rely on the inputs being sorted such that a
            // path is directly succeeded by all its children.
            // Note that this has subtle implications for the distinction between tool/non-tool
            // inputs:
            // - If a directory is added as a tool, then all files in it will be considered as tools
            //   by the worker logic and are included in the combined worker hash. This applies even
            //   if a file in that directory is also added as a non-tool input and thus skipping
            //   over that file here is correct.
            // - If a directory is added as a non-tool and a file in it is added as a tool, then
            //   the file (but not the rest of the directory) will be considered as a tool and
            //   included in the combined worker hash by the worker logic. However, since the file
            //   is skipped over in the current method, its FileNode is not marked as a tool. Since
            //   the worker hash still tracks the file, this doesn't cause staleness issues.
            //   However, if the RE backend relies on the bazel_tool_input NodeProperty, it may
            //   attempt to replace the file while the worker is still running, which can cause
            //   issues.
            //   TODO: Improve test coverage for remote persistent workers to catch these edge cases
            //    and either fix them or prevent an action from having a directory as well as a file
            //    in it as separate inputs.
            lastSourceDirPath = path;
          } else {
            var digest = DigestUtil.buildDigest(metadata.getDigest(), metadata.getSize());
            addFile(currentDirectory, name, digest, nodeProperties);
            if (blobPolicy != BlobPolicy.DISCARD && digest.getSizeBytes() != 0) {
              // If there is both a Digest and a FileArtifactValue key for the same content, prefer
              // the FileArtifactValue as it is retained anyway.
              blobs.put(metadata, fileOrSourceDirectory);
            }
            inputFiles++;
            inputBytes += digest.getSizeBytes();
          }
        }
        case VirtualActionInput virtualActionInput -> {
          var digest = digestUtil.compute(virtualActionInput);
          addFile(currentDirectory, name, digest, nodeProperties);
          if (blobPolicy != BlobPolicy.DISCARD && digest.getSizeBytes() != 0) {
            blobs.putIfAbsent(digest, virtualActionInput);
          }
          inputFiles++;
          inputBytes += digest.getSizeBytes();
        }
        case PrecomputedDirectory directory -> {
          var root = directory.root;
          currentDirectory.addDirectories(
              DirectoryNode.newBuilder().setName(name).setDigest(root.digest()).build());
          inputFiles += root.inputFiles();
          inputBytes += root.inputBytes();
        }
        case EmptyInputDirectory ignored ->
            currentDirectory.addDirectories(
                DirectoryNode.newBuilder().setName(name).setDigest(emptyDigest).build());
        case null -> {
          // This is a sentinel value for an empty file. This case only occurs when this method is
          // called from computeForRunfilesTreeIfAbsent.
          addFile(currentDirectory, name, emptyDigest, nodeProperties);
          inputFiles++;
        }
        default -> {
          // The input is not represented by a known subtype of ActionInput. Bare ActionInputs
          // arise from exploded source directories, repository rules or tests.
          var inputPath = resolveInputPath(input, artifactPathResolver);
          // The path of a PathActionInput in the input root isn't an exec path.
          var digest =
              input instanceof PathActionInput
                  ? digestUtil.compute(inputPath, inputPath.stat())
                  : digestUtil.compute(input.getExecPath(), inputPath, inputPath.stat());
          addFile(currentDirectory, name, digest, nodeProperties);
          if (blobPolicy != BlobPolicy.DISCARD && digest.getSizeBytes() != 0) {
            blobs.putIfAbsent(digest, input);
          }
          inputFiles++;
          inputBytes += digest.getSizeBytes();
        }
      }
    }

    inputBytes +=
        unwindDirectoryStack(
            directoryStack,
            currentParent.getPathString(),
            /* targetLength= */ 0,
            discardScratch,
            blobs);

    Digest rootDirectoryBlobDigest =
        computeDirectoryDigest(directoryStack.pop().build(), discardScratch, blobs);
    inputBytes += rootDirectoryBlobDigest.getSizeBytes();
    if (blobPolicy == BlobPolicy.DISCARD) {
      // Make sure that we didn't unnecessarily retain any blobs.
      checkState(blobs == null);
      return new MerkleTree.RootOnly.BlobsDiscarded(
          rootDirectoryBlobDigest, inputFiles, inputBytes);
    } else {
      return new MerkleTree.Uploadable(
          new MerkleTree.RootOnly.BlobsUploaded(rootDirectoryBlobDigest, inputFiles, inputBytes),
          blobs);
    }
  }

  private long unwindDirectoryStack(
      Deque<Directory.Builder> directoryStack,
      String currentParentString,
      int targetLength,
      @Nullable byte[][] discardScratch,
      @Nullable Map<Object, Object> blobs) {
    long addedBytes = 0;
    for (int end = currentParentString.length(); end > targetLength; ) {
      Digest directoryBlobDigest =
          computeDirectoryDigest(directoryStack.pop().build(), discardScratch, blobs);
      addedBytes += directoryBlobDigest.getSizeBytes();
      int start = currentParentString.lastIndexOf(PathFragment.SEPARATOR_CHAR, end - 1) + 1;
      checkNotNull(directoryStack.peek())
          .addDirectories(
              DirectoryNode.newBuilder()
                  .setName(internalToUnicode(currentParentString.substring(start, end)))
                  .setDigest(directoryBlobDigest)
                  .build());
      end = max(0, start - 1);
    }
    return addedBytes;
  }

  private Digest computeDirectoryDigest(
      Directory directory, @Nullable byte[][] discardScratch, @Nullable Map<Object, Object> blobs) {
    if (discardScratch == null) {
      byte[] directoryBlob = directory.toByteArray();
      Digest digest = digestUtil.compute(directoryBlob);
      if (digest.getSizeBytes() != 0) {
        blobs.putIfAbsent(digest, directoryBlob);
      }
      return digest;
    }
    int size = directory.getSerializedSize();
    if (size == 0) {
      return emptyDigest;
    }
    if (discardScratch[0] == null || discardScratch[0].length < size) {
      discardScratch[0] = new byte[size];
    }
    byte[] buf = discardScratch[0];
    // Bound the stream to size so that checkNoSpaceLeft ignores spare capacity in buf.
    CodedOutputStream out = CodedOutputStream.newInstance(buf, 0, size);
    try {
      directory.writeTo(out);
    } catch (IOException e) {
      // writeTo throws only when the declared size does not match the bytes written.
      throw new IllegalStateException(e);
    }
    out.checkNoSpaceLeft();
    return digestUtil.compute(buf, 0, size);
  }

  private <T> ListenableFuture<ImmutableMap<T, MerkleTree.RootOnly>> precomputeSubTrees(
      Collection<T> sortedInputs,
      Function<? super T, PathFragment> getPath,
      Function<? super T, ? extends ActionInput> getInput,
      Predicate<PathFragment> isToolInput,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy) {
    List<ListenableFuture<Map.Entry<T, MerkleTree.RootOnly>>> subTreeFutures = null;
    try {
      for (T rawInput : sortedInputs) {
        var future =
            maybeCacheSubtree(
                rawInput,
                getPath,
                getInput,
                isToolInput,
                metadataProvider,
                artifactPathResolver,
                remoteActionExecutionContext,
                blobPolicy);
        if (future != null) {
          if (subTreeFutures == null) {
            subTreeFutures = new ArrayList<>();
          }
          subTreeFutures.add(
              transform(future, subTree -> entry(rawInput, subTree), directExecutor()));
        }
      }
    } catch (IOException e) {
      if (subTreeFutures == null) {
        return immediateFailedFuture(new WrappedException(e));
      }
      // Report the failure once the subtrees scheduled so far have completed.
      subTreeFutures.add(immediateFailedFuture(new WrappedException(e)));
    }
    if (subTreeFutures == null) {
      return immediateFuture(ImmutableMap.of());
    }
    // Subtree computations read the inputs of the spawn, which may change once it has failed, so
    // wait for all of them before reporting a failure.
    var allSubTreeFutures = subTreeFutures;
    return Futures.whenAllComplete(allSubTreeFutures)
        .call(() -> collectSubTrees(allSubTreeFutures), directExecutor());
  }

  /**
   * Collects the results of the given completed subtree futures.
   *
   * <p>If all subtrees that failed did so due to lost inputs, the failures are merged into a single
   * {@link BulkTransferException} that reports all lost inputs. Otherwise, an unexpected failure or
   * the first other failure is rethrown unchanged.
   */
  private static <T> ImmutableMap<T, MerkleTree.RootOnly> collectSubTrees(
      List<ListenableFuture<Map.Entry<T, MerkleTree.RootOnly>>> subTreeFutures) {
    var subTrees =
        ImmutableMap.<T, MerkleTree.RootOnly>builderWithExpectedSize(subTreeFutures.size());
    // Subtree computations are shared, so the same failure may be reported for multiple entries.
    Set<Throwable> failures = null;
    for (var future : subTreeFutures) {
      Throwable failure;
      try {
        subTrees.put(Futures.getDone(future));
        continue;
      } catch (ExecutionException e) {
        failure = e.getCause();
      } catch (CancellationException e) {
        var interruptedException = new InterruptedException();
        interruptedException.initCause(e);
        failure = new WrappedException(interruptedException);
      }
      if (failures == null) {
        failures = new LinkedHashSet<>();
      }
      failures.add(failure);
    }
    if (failures == null) {
      // The same entry may appear multiple times (see SpawnInputs#flatten()).
      return subTrees.buildKeepingLast();
    }

    var lostInputs = new BulkTransferException();
    WrappedException otherFailure = null;
    for (Throwable failure : failures) {
      switch (failure) {
        case WrappedException e
            when e.getCause() instanceof BulkTransferException bulkTransferException
                && bulkTransferException.allCausedByCacheNotFoundException() ->
            lostInputs.add(bulkTransferException);
        case WrappedException e -> {
          if (otherFailure == null) {
            otherFailure = e;
          }
        }
        default -> {
          Throwables.throwIfUnchecked(failure);
          throw new IllegalStateException(failure);
        }
      }
    }
    throw otherFailure != null ? otherFailure : new WrappedException(lostInputs);
  }

  @Nullable
  private <T> ListenableFuture<MerkleTree.RootOnly> maybeCacheSubtree(
      T rawInput,
      Function<? super T, PathFragment> getPath,
      Function<? super T, ? extends ActionInput> getInput,
      Predicate<PathFragment> isToolInput,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      @Nullable RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy)
      throws IOException {
    return switch (getInput.apply(rawInput)) {
      case Artifact artifact when artifact.isTreeArtifact() ->
          computeForTreeArtifactIfAbsent(
              artifact.getExecPath(),
              metadataProvider.getTreeMetadata(artifact),
              getPath.apply(rawInput),
              isToolInput,
              metadataProvider,
              artifactPathResolver,
              remoteActionExecutionContext,
              blobPolicy);
      case Artifact artifact when artifact.isRunfilesTree() ->
          computeForRunfilesTreeIfAbsent(
              metadataProvider.getRunfilesMetadata(artifact),
              getPath.apply(rawInput),
              isToolInput,
              metadataProvider,
              artifactPathResolver,
              remoteActionExecutionContext,
              blobPolicy);
      case Artifact artifact when artifact.isSourceArtifact() -> {
        var metadata =
            checkNotNull(
                metadataProvider.getInputMetadata(artifact), "missing metadata: %s", artifact);
        if (metadata.getType() != FileStateType.DIRECTORY) {
          yield null;
        }
        yield computeIfAbsent(
            metadata,
            // Source artifacts are not path mapped.
            /* unmappedExecPath= */ null,
            () -> explodeDirectory(artifact, artifactPathResolver).entrySet(),
            Map.Entry::getKey,
            Map.Entry::getValue,
            isToolInput.test(getPath.apply(rawInput)),
            metadataProvider,
            artifactPathResolver,
            remoteActionExecutionContext,
            blobPolicy);
      }
      case null, default -> null;
    };
  }

  private ListenableFuture<MerkleTree.RootOnly> computeForRunfilesTreeIfAbsent(
      RunfilesArtifactValue runfilesArtifactValue,
      PathFragment mappedExecPath,
      Predicate<PathFragment> isToolInput,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      @Nullable RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy) {
    // A runfiles tree contains either only tool inputs or only non-tool inputs. It always contains
    // at least one artifact at its canonical location: the executable for which it has been
    // created.
    var artifactAtCanonicalLocation =
        checkNotNull(
            getOneElement(
                runfilesArtifactValue
                    .getRunfilesTree()
                    .getArtifactsAtCanonicalLocationsForLogging()),
            "runfiles tree contains no artifacts at canonical location: %s",
            mappedExecPath);
    var fullPath =
        mappedExecPath
            .getChild(LabelConstants.MAIN_REPO_DIR_NAME)
            .getRelative(artifactAtCanonicalLocation.getRunfilesPath());
    boolean isTool = isToolInput.test(fullPath);
    // mappedExecPath and isToolInput must not be used below as they aren't part of the cache key -
    // use isTool instead.
    return computeIfAbsent(
        // The metadata is a field of the RunfilesArtifactValue and thus just as suitable as a weak
        // key, but hashes and compares in constant time, whereas RunfilesArtifactValue does so in
        // time linear in the size of the runfiles tree.
        runfilesArtifactValue.getMetadata(),
        // Runfiles metadata already encodes the exec path of the root.
        /* unmappedExecPath= */ null,
        () ->
            ImmutableList.sortedCopyOf(
                Map.Entry.comparingByKey(HIERARCHICAL_COMPARATOR),
                // Values in this entry set may be null, which represents an empty runfile.
                runfilesArtifactValue.getRunfilesTree().getMapping().entrySet()),
        Map.Entry::getKey,
        Map.Entry::getValue,
        isTool,
        metadataProvider,
        artifactPathResolver,
        remoteActionExecutionContext,
        blobPolicy);
  }

  private ListenableFuture<MerkleTree.RootOnly> computeForTreeArtifactIfAbsent(
      PathFragment unmappedExecPath,
      TreeArtifactValue treeArtifactValue,
      PathFragment mappedExecPath,
      Predicate<PathFragment> isToolInput,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      @Nullable RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy) {
    // A tree artifact contains either only tool inputs or only non-tool inputs.
    boolean isTool =
        !treeArtifactValue.getChildren().isEmpty()
            && isToolInput.test(
                mappedExecPath.getRelative(
                    treeArtifactValue.getChildren().first().getParentRelativePath()));
    // mappedExecPath and isToolInput must not be used below as they aren't part of the cache key -
    // use isTool instead.
    return computeIfAbsent(
        // This must not be replaced by treeArtifactValue.getMetadata() as the latter returns a new
        // instance on every call and is thus unusable as an identity-compared weak key.
        treeArtifactValue,
        unmappedExecPath,
        () ->
            ImmutableList.sortedCopyOf(
                comparing(
                    Artifact.TreeFileArtifact::getParentRelativePath, HIERARCHICAL_COMPARATOR),
                treeArtifactValue.getChildren()),
        Artifact.TreeFileArtifact::getParentRelativePath,
        Function.identity(),
        isTool,
        metadataProvider,
        artifactPathResolver,
        remoteActionExecutionContext,
        blobPolicy);
  }

  private interface SortedInputsSupplier<T> {
    Collection<T> compute() throws IOException, InterruptedException;
  }

  /**
   * Performs a cached computation of the sub-Merkle tree for the given aggregate input.
   *
   * @param cacheKey a value that fully describes the contents of the aggregate input and is
   *     retained for as long as those contents are current. The persistent caches use it as a weak
   *     and thus identity-compared key, which only works if it is a retained instance. The
   *     in-flight cache compares it by value, so among the eligible values prefer the one with the
   *     cheapest {@link #hashCode} and {@link #equals}.
   * @param unmappedExecPath the exec path of the aggregate input before path mapping to be added to
   *     the cache key, null if this aggregate input is not subject to path mapping or the metadata
   *     already includes the path
   */
  private <T> ListenableFuture<MerkleTree.RootOnly> computeIfAbsent(
      Object cacheKey,
      @Nullable PathFragment unmappedExecPath,
      SortedInputsSupplier<T> sortedInputsSupplier,
      Function<? super T, PathFragment> getPath,
      Function<? super T, ? extends ActionInput> getInput,
      boolean isTool,
      InputMetadataProvider metadataProvider,
      ArtifactPathResolver artifactPathResolver,
      @Nullable RemoteActionExecutionContext remoteActionExecutionContext,
      BlobPolicy blobPolicy) {
    var persistentCache = isTool ? persistentToolSubTreeCache : persistentNonToolSubTreeCache;
    if (blobPolicy == BlobPolicy.KEEP_AND_REUPLOAD) {
      persistentCache.invalidate(cacheKey);
    } else {
      var cachedRoot = persistentCache.getIfPresent(cacheKey);
      if (cachedRoot != null
          && (blobPolicy == BlobPolicy.DISCARD
              || cachedRoot instanceof MerkleTree.RootOnly.BlobsUploaded)) {
        return immediateFuture(cachedRoot);
      }
    }
    // Uploading computations are kept under a separate key so that a DISCARD computation never
    // joins one: its future only completes after the upload, whereas building the tree again only
    // costs local work.
    var uploadBlobs = blobPolicy != BlobPolicy.DISCARD;
    // When the upload of a path mapped tree artifact is shared between two actions that each have
    // that tree artifact as an input under a different unmmapped exec path, CacheNotFoundExceptions
    // triggered by evicted remote cache entries could be reported with the wrong unmapped exec
    // path. We currently avoid this by including the unmapped exec path in the cache key for this
    // case. Surfacing the mapped path in CNFEs and unmapping when calling
    // BulkTransferException.getLostArtifacts has been considered, but is far more complex and only
    // relevant for the uncommon no-DISCARD case.
    var key =
        new InFlightCacheKey(cacheKey, isTool, uploadBlobs, uploadBlobs ? unmappedExecPath : null);
    AsyncCallable<MerkleTree.RootOnly> buildMerkleTreeTask =
        () -> {
          // A concurrent computation may have completed and populated the persistent cache after
          // this one had already passed the check above. Recheck it to avoid unnecessary work.
          var cachedRoot = persistentCache.getIfPresent(cacheKey);
          if (cachedRoot != null
              && (blobPolicy == BlobPolicy.DISCARD
                  || cachedRoot instanceof MerkleTree.RootOnly.BlobsUploaded)) {
            return immediateFuture(cachedRoot);
          }
          ListenableFuture<MerkleTree> merkleTreeFuture;
          try {
            // Subtrees either consist entirely of tool inputs or don't contain any. The same
            // applies to scrubbed inputs.
            merkleTreeFuture =
                build(
                    sortedInputsSupplier.compute(),
                    getPath,
                    getInput,
                    isTool ? alwaysTrue() : alwaysFalse(),
                    /* spawnScrubber= */ null,
                    metadataProvider,
                    artifactPathResolver,
                    remoteActionExecutionContext,
                    blobPolicy);
          } catch (IOException e) {
            throw new WrappedException(e);
          } catch (InterruptedException e) {
            throw new WrappedException(e);
          }
          return transform(
              merkleTreeFuture,
              merkleTree -> {
                if (merkleTree instanceof MerkleTree.Uploadable uploadable) {
                  try {
                    if (merkleTreeUploader != null) {
                      merkleTreeUploader.ensureInputsPresent(
                          remoteActionExecutionContext,
                          uploadable,
                          blobPolicy == BlobPolicy.KEEP_AND_REUPLOAD);
                    }
                  } catch (IOException e) {
                    throw new WrappedException(e);
                  } catch (InterruptedException e) {
                    throw new WrappedException(e);
                  }
                }
                // Move the computed root to the persistent cache so that it can be reused by later
                // builds.
                persistentCache
                    .asMap()
                    .compute(
                        cacheKey,
                        (unused, oldRoot) -> {
                          // Don't downgrade the cached root from one indicating that its blobs have
                          // been uploaded.
                          return oldRoot instanceof MerkleTree.RootOnly.BlobsUploaded
                              ? oldRoot
                              : merkleTree.root();
                        });
                return merkleTree.root();
              },
              uploadBlobs && merkleTreeUploader != null
                  ? MERKLE_TREE_UPLOAD_POOL
                  : directExecutor());
        };
    Supplier<ListenableFuture<MerkleTree.RootOnly>> buildMerkleTreeTaskSupplier =
        () -> Futures.submitAsync(buildMerkleTreeTask, MERKLE_TREE_BUILD_POOL);
    // The sequence number is claimed before the computation is registered, so every computation
    // that is already ongoing at this point has a lower one.
    var attributes =
        new InFlightAttributes(blobPolicy, inFlightComputationSequence.getAndIncrement());
    return inFlightComputations.execute(
        key,
        attributes,
        /* canJoin= */ ongoing -> canJoin(ongoing, attributes),
        buildMerkleTreeTaskSupplier);
  }

  private static <T> T getFromFuture(Future<T> future) throws IOException, InterruptedException {
    try {
      return future.get();
    } catch (InterruptedException e) {
      future.cancel(/* mayInterruptIfRunning= */ true);
      throw e;
    } catch (CancellationException e) {
      // TODO(b/173153395): Drop the cause when the crashes with dynamic execution have been
      // diagnosed.
      var interruptedException = new InterruptedException();
      interruptedException.initCause(e);
      throw interruptedException;
    } catch (ExecutionException e) {
      if (e.getCause() instanceof WrappedException wrappedException) {
        wrappedException.unwrapAndThrow();
        // Not reached.
      }
      Throwables.throwIfUnchecked(e.getCause());
      throw new IllegalStateException(e);
    }
  }

  private static void addFile(
      Directory.Builder directory,
      String name,
      Digest digest,
      @Nullable NodeProperties nodeProperties) {
    var builder =
        FileNode.newBuilder()
            .setName(name)
            .setDigest(digest)
            // We always treat files as executable since Bazel will `chmod 555` on the output
            // files of an action within ActionOutputMetadataStore#getMetadata after action
            // execution if no metadata was injected. We can't use real executable bit of the
            // file until this behavior is changed. See
            // https://github.com/bazelbuild/bazel/issues/13262 for more details.
            .setIsExecutable(true);
    if (nodeProperties != null) {
      builder.setNodeProperties(nodeProperties);
    }
    directory.addFiles(builder.build());
  }

  /** Equivalent to {@code parent.equals(path.getParentDirectory())} for relative paths. */
  @VisibleForTesting
  static boolean isParentDirectory(PathFragment parent, PathFragment path) {
    String pathString = path.getPathString();
    if (pathString.isEmpty()) {
      return false;
    }
    int lastSeparator = pathString.lastIndexOf(PathFragment.SEPARATOR_CHAR);
    int parentLength = max(lastSeparator, 0);
    String parentString = parent.getPathString();
    return parentString.length() == parentLength && pathString.startsWith(parentString);
  }

  private static ImmutableSortedMap<PathFragment, ActionInput> explodeDirectory(
      Artifact dir, ArtifactPathResolver pathResolver) throws IOException, InterruptedException {
    var inputs = ImmutableSortedMap.<PathFragment, ActionInput>orderedBy(HIERARCHICAL_COMPARATOR);
    Path dirPath = pathResolver.toPath(dir);
    explodeDirectory(dir, PathFragment.EMPTY_FRAGMENT, dirPath, inputs);
    return inputs.buildOrThrow();
  }

  private static void explodeDirectory(
      Artifact dir,
      PathFragment relPath,
      Path dirPath,
      ImmutableMap.Builder<PathFragment, ActionInput> inputs)
      throws IOException, InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    Collection<Dirent> entries = dirPath.getRelative(relPath).readdir(Symlinks.FOLLOW);
    for (Dirent entry : entries) {
      String basename = entry.getName();
      PathFragment path = relPath.getChild(basename);
      switch (entry.getType()) {
        case FILE -> inputs.put(path, new ChildActionInput(dir, path));
        case DIRECTORY -> explodeDirectory(dir, path, dirPath, inputs);
        default ->
            throw new IOException(
                "The file type of '%s' is not supported.".formatted(dirPath.getRelative(path)));
      }
    }
  }

  @Nullable
  private static <T> T getOneElement(NestedSet<T> nestedSet) {
    ImmutableList<T> leaves = nestedSet.getLeaves();
    if (!leaves.isEmpty()) {
      return leaves.getFirst();
    }
    ImmutableList<NestedSet<T>> nonLeaves = nestedSet.getNonLeaves();
    for (NestedSet<T> nonLeaf : nonLeaves) {
      T leaf = getOneElement(nonLeaf);
      if (leaf != null) {
        return leaf;
      }
    }
    return null;
  }

  private static class EmptyInputDirectory extends BasicActionInput {
    private final Artifact outputDir;

    EmptyInputDirectory(Artifact outputDir) {
      checkArgument(outputDir.isTreeArtifact());
      this.outputDir = outputDir;
    }

    @Override
    public String getExecPathString() {
      return outputDir.getExecPathString();
    }

    @Override
    public PathFragment getExecPath() {
      return outputDir.getExecPath();
    }
  }

  private static final class WrappedException extends RuntimeException {
    private WrappedException(IOException cause) {
      super(cause);
    }

    private WrappedException(InterruptedException cause) {
      super(cause);
    }

    void unwrapAndThrow() throws IOException, InterruptedException {
      Throwables.throwIfInstanceOf(getCause(), IOException.class);
      Throwables.throwIfInstanceOf(getCause(), InterruptedException.class);
      throw new IllegalStateException(getCause());
    }

    @Override
    public Throwable fillInStackTrace() {
      // Don't fill in the stack trace to avoid unnecessary overhead.
      return this;
    }
  }
}
