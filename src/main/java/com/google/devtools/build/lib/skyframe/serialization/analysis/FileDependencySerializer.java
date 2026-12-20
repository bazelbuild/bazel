// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.actions.FileStateType.SYMLINK;
import static com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.aggregateWriteStatuses;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.FileDependencyKeySupport.DIRECTORY_KEY_DELIMITER;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.FileDependencyKeySupport.FILE_KEY_DELIMITER;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.FileDependencyKeySupport.MAX_KEY_LENGTH;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.FileDependencyKeySupport.computeCacheKey;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantFileData.CONSTANT_FILE;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantListingData.CONSTANT_LISTING;
import static com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantNodeData.CONSTANT_NODE;
import static com.google.devtools.build.lib.util.TestType.isInTest;
import static com.google.devtools.build.lib.vfs.RootedPath.toRootedPath;
import static java.lang.Math.max;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.github.luben.zstd.RecyclingBufferPool;
import com.github.luben.zstd.ZstdOutputStreamNoFinalizer;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Function;
import com.google.common.collect.ImmutableList;
import com.google.common.util.concurrent.AsyncFunction;
import com.google.common.util.concurrent.FutureCallback;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.FileStateValue;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider.BundledFileSystem;
import com.google.devtools.build.lib.concurrent.QuiescingFutureTask;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutor;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeFutures;
import com.google.devtools.build.lib.profiler.CounterSeriesCollector;
import com.google.devtools.build.lib.profiler.CounterSeriesTask;
import com.google.devtools.build.lib.profiler.CounterSeriesTask.Color;
import com.google.devtools.build.lib.skyframe.AbstractNestedFileOpNodes;
import com.google.devtools.build.lib.skyframe.AbstractNestedFileOpNodes.NestedFileOpNodes;
import com.google.devtools.build.lib.skyframe.AbstractNestedFileOpNodes.NestedFileOpNodesWithSource;
import com.google.devtools.build.lib.skyframe.DirectoryListingKey;
import com.google.devtools.build.lib.skyframe.FileKey;
import com.google.devtools.build.lib.skyframe.FileOpNodeOrFuture.FileOpNode;
import com.google.devtools.build.lib.skyframe.FileOpNodeOrFuture.RemoteFileOpNode;
import com.google.devtools.build.lib.skyframe.serialization.EntryPart;
import com.google.devtools.build.lib.skyframe.serialization.KeyBytesProvider;
import com.google.devtools.build.lib.skyframe.serialization.KeyValueWriter;
import com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint;
import com.google.devtools.build.lib.skyframe.serialization.ProfileCollector;
import com.google.devtools.build.lib.skyframe.serialization.ProfileRecorder;
import com.google.devtools.build.lib.skyframe.serialization.StringKey;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatus;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatuses;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.WriteStatusBuilder;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantFileData;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantListingData;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ConstantNodeData;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FileDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FileDataInfoOrFuture;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FileInvalidationDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FutureFileDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FutureListingDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.FutureNodeDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.InvalidationDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ListingDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ListingDataInfoOrFuture;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.ListingInvalidationDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.NodeDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.NodeDataInfoOrFuture;
import com.google.devtools.build.lib.skyframe.serialization.analysis.InvalidationDataInfoOrFuture.NodeInvalidationDataInfo;
import com.google.devtools.build.lib.skyframe.serialization.proto.DirectoryListingInvalidationData;
import com.google.devtools.build.lib.skyframe.serialization.proto.FileInvalidationData;
import com.google.devtools.build.lib.skyframe.serialization.proto.Symlink;
import com.google.devtools.build.lib.versioning.LongVersionGetter;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.skyframe.InMemoryGraph;
import com.google.devtools.build.skyframe.InMemoryNodeEntry;
import com.google.errorprone.annotations.DoNotCall;
import com.google.protobuf.CodedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import javax.annotation.Nullable;
import org.roaringbitmap.RoaringBitmap;

/**
 * Records {@link FileKey}, {@link DirectoryListingKey} or {@link AbstractNestedFileOpNodes}
 * invalidation to a remote {@link KeyValueWriter}.
 */
final class FileDependencySerializer {
  /**
   * Counters for the progress of serialization.
   *
   * <p>Logged in the trace profile.
   */
  static class Counters implements CounterSeriesCollector {
    @VisibleForTesting final AtomicLong nodesWaitingForDeps = new AtomicLong();
    @VisibleForTesting final AtomicLong nodesWaitingForUpload = new AtomicLong();
    @VisibleForTesting final AtomicLong nodesUploaded = new AtomicLong();
    @VisibleForTesting final AtomicLong nodesWithProcessingErrors = new AtomicLong();
    @VisibleForTesting final AtomicLong keyBytesWaitingForUpload = new AtomicLong();
    @VisibleForTesting final AtomicLong valueBytesWaitingForUpload = new AtomicLong();
    @VisibleForTesting final AtomicLong keyBytesUploaded = new AtomicLong();
    @VisibleForTesting final AtomicLong valueBytesUploaded = new AtomicLong();

    private static final CounterSeriesTask NODES_WAITING_FOR_DEPS =
        new CounterSeriesTask(
            "Skycache: Invalidation: Nodes: Pending", "Waiting for deps", Color.RAIL_LOAD);
    private static final CounterSeriesTask NODES_WAITING_FOR_UPLOAD =
        new CounterSeriesTask(
            "Skycache: Invalidation: Nodes: Pending", "Waiting for upload", Color.RAIL_LOAD);
    private static final CounterSeriesTask NODES_UPLOADED =
        new CounterSeriesTask(
            "Skycache: Invalidation: Nodes: Uploaded", "Uploaded", Color.RAIL_RESPONSE);
    private static final CounterSeriesTask NODES_WITH_PROCESSING_ERRORS =
        new CounterSeriesTask(
            "Skycache: Invalidation: Nodes: Processing Errors",
            "Processing Errors",
            Color.RAIL_RESPONSE);

    private static final CounterSeriesTask KEY_BYTES_WAITING_FOR_UPLOAD =
        new CounterSeriesTask("Skycache: Invalidation: Bytes: Pending", "Key", Color.RAIL_LOAD);
    private static final CounterSeriesTask VALUE_BYTES_WAITING_FOR_UPLOAD =
        new CounterSeriesTask("Skycache: Invalidation: Bytes: Pending", "Value", Color.RAIL_LOAD);
    private static final CounterSeriesTask KEY_BYTES_UPLOADED =
        new CounterSeriesTask(
            "Skycache: Invalidation: Bytes: Uploaded", "Key", Color.RAIL_RESPONSE);
    private static final CounterSeriesTask VALUE_BYTES_UPLOADED =
        new CounterSeriesTask(
            "Skycache: Invalidation: Bytes: Uploaded", "Value", Color.RAIL_RESPONSE);

    @Override
    public void collect(double deltaNanos, BiConsumer<CounterSeriesTask, Double> consumer) {
      consumer.accept(NODES_WAITING_FOR_DEPS, (double) nodesWaitingForDeps.get());
      consumer.accept(NODES_WAITING_FOR_UPLOAD, (double) nodesWaitingForUpload.get());
      consumer.accept(NODES_UPLOADED, (double) nodesUploaded.get());
      consumer.accept(NODES_WITH_PROCESSING_ERRORS, (double) nodesWithProcessingErrors.get());
      consumer.accept(KEY_BYTES_WAITING_FOR_UPLOAD, (double) keyBytesWaitingForUpload.get());
      consumer.accept(VALUE_BYTES_WAITING_FOR_UPLOAD, (double) valueBytesWaitingForUpload.get());
      consumer.accept(KEY_BYTES_UPLOADED, (double) keyBytesUploaded.get());
      consumer.accept(VALUE_BYTES_UPLOADED, (double) valueBytesUploaded.get());
    }
  }

  @VisibleForTesting public static final int COMPRESSION_NUM_BYTES_THRESHOLD = 580;

  private static final Comparator<NodeInvalidationDataInfo> NODE_DEPENDENCY_COMPARATOR =
      Comparator.comparingInt(NodeInvalidationDataInfo::cardinality)
          .reversed()
          .thenComparing(NodeInvalidationDataInfo::cacheKey);

  private final LongVersionGetter versionGetter;
  private final InMemoryGraph graph;
  private final KeyValueWriter writer;
  private final SafeExecutor executor;
  private final Counters counters;
  @Nullable private final ProfileCollector profileCollector;

  private final ValueOrFutureMap<FileKey, FileDataInfoOrFuture, FileDataInfo, FutureFileDataInfo>
      fileDataInfo =
          new ValueOrFutureMap<>(
              new ConcurrentHashMap<>(),
              FutureFileDataInfo::new,
              this::populateFutureFileDataInfo,
              FutureFileDataInfo.class);

  private final ValueOrFutureMap<
          DirectoryListingKey, ListingDataInfoOrFuture, ListingDataInfo, FutureListingDataInfo>
      listingDataInfo =
          new ValueOrFutureMap<>(
              new ConcurrentHashMap<>(),
              FutureListingDataInfo::new,
              this::populateFutureListingDataInfo,
              FutureListingDataInfo.class);

  private final LeafIdAssignment leafIds;

  /**
   * Whether a node's bitmap is freed once its last parent has consumed it.
   *
   * <p>Freeing is sound only if a node's in-degree is final by the time the node is serialized,
   * because that in-degree becomes its reference count. {@link SelectedEntrySerializer} guarantees
   * this by materializing the whole node graph first. {@link SkycacheUploadClient} uploads while
   * analysis is still running, so a parent can appear after its child was serialized; the child's
   * count would then reach zero early and a later parent would find the bitmap gone. That path must
   * pass false and keep every bitmap.
   */
  private final boolean releaseBitmaps;

  FileDependencySerializer(
      LongVersionGetter versionGetter,
      InMemoryGraph graph,
      KeyValueWriter writer,
      SafeExecutor executor,
      @Nullable ProfileCollector profileCollector,
      LeafIdAssignment leafIds,
      boolean releaseBitmaps) {
    this.versionGetter = versionGetter;
    this.graph = graph;
    this.writer = writer;
    this.executor = executor;
    this.counters = new Counters();
    this.profileCollector = profileCollector;
    this.leafIds = leafIds;
    this.releaseBitmaps = releaseBitmaps;
  }

  Counters getCounters() {
    return counters;
  }

  /**
   * Stores data about a {@code node} and its transitive dependencies in {@link #writer} to be used
   * for invalidation.
   *
   * <p>The resulting data can be embedded in reverse deps of {@code node} and used to invalidate
   * them by checking against a list of changed files and directory listings.
   *
   * <p>See comments at {@link FileInvalidationData} and {@link DirectoryListingInvalidationData}
   * for more details about the data being persisted.
   */
  InvalidationDataInfoOrFuture registerDependency(FileOpNode node) {
    return switch (node) {
      case FileKey file -> registerDependency(file);
      case DirectoryListingKey listing -> registerDependency(listing);
      case AbstractNestedFileOpNodes nested -> registerDependency(nested);
      case RemoteFileOpNode remote -> registerDependency(remote);
    };
  }

  NodeInvalidationDataInfo registerDependency(RemoteFileOpNode node) {
    var reference = (NodeInvalidationDataInfo) node.getSerializationScratch();
    if (reference != null) {
      return reference;
    }

    synchronized (node) {
      reference = (NodeInvalidationDataInfo) node.getSerializationScratch();
      if (reference != null) {
        return reference;
      }

      // The leaf ID walk does not count edges into remote nodes, so no initial count is correct: a
      // parent that unwraps to a remote node adds its own references, and releases could then pass
      // through zero while other parents still need to merge it. The bitmap is empty, so pinning
      // it costs nothing.
      var info =
          NodeInvalidationDataInfo.pinned(
              PackedFingerprint.fromBytes(node.fingerprint().toByteArray()),
              WriteStatuses.immediateWriteStatus(),
              new RoaringBitmap(),
              /* hasOpaqueDependencies= */ true);
      node.setSerializationScratch(info);
      return info;
    }
  }

  FileDataInfoOrFuture registerDependency(FileKey key) {
    return fileDataInfo.getValueOrFuture(key);
  }

  ListingDataInfoOrFuture registerDependency(DirectoryListingKey key) {
    return listingDataInfo.getValueOrFuture(key);
  }

  /**
   * Registers a dependency on the set of transitive dependencies represented by {@code node}.
   *
   * <p>Uploads the result to the {@link #writer}.
   */
  NodeDataInfoOrFuture registerDependency(AbstractNestedFileOpNodes node) {
    var reference = (NodeDataInfoOrFuture) node.getSerializationScratch();
    if (reference != null) {
      return reference;
    }

    FutureNodeDataInfo future;
    synchronized (node) {
      reference = (NodeDataInfoOrFuture) node.getSerializationScratch();
      if (reference != null) {
        return reference;
      }

      future = new FutureNodeDataInfo(node);
      node.setSerializationScratch(future);
    }

    // If this is reached, this thread owns `future` and must set its value.
    try {
      return populateFutureNodeDataInfo(future);
    } finally {
      future.verifyComplete();
    }
  }

  /**
   * Populates the {@link FileDataInfoOrFuture} for the given {@link FutureFileDataInfo}.
   *
   * <p>This method is responsible for resolving the {@link FileKey} and its dependencies, and
   * uploading the resulting {@link FileInvalidationData} to the {@link #writer}.
   *
   * @param future The {@link FutureFileDataInfo} to populate.
   * @return The populated {@link FileDataInfoOrFuture}.
   */
  FileDataInfoOrFuture populateFutureFileDataInfo(FutureFileDataInfo future) {
    counters.nodesWaitingForDeps.incrementAndGet();

    FileKey key = future.key();
    RootedPath rootedPath = key.argument();
    RootedPath parentRootedPath;
    // Builtin files don't change.
    if ((rootedPath.getRoot().getFileSystem() instanceof BundledFileSystem)
        // Assumes that the root folder doesn't change.
        || (parentRootedPath = rootedPath.getParentDirectory()) == null) {
      counters.nodesWaitingForDeps.decrementAndGet();
      return future.completeWith(CONSTANT_FILE);
    }

    InMemoryNodeEntry nodeEntry = graph.getIfPresent(key);
    if (nodeEntry == null) {
      counters.nodesWaitingForDeps.decrementAndGet();
      counters.nodesWithProcessingErrors.incrementAndGet();
      return future.failWith(new MissingSkyframeEntryException(key));
    }
    var value = (FileValue) nodeEntry.getValue();
    RootedPath realRootedPath = value.realRootedPath(rootedPath);

    long initialMtsv;
    if (value.isDirectory()) {
      // Matches the behavior of PathVersionGetter.getVersionForExistingPathInternal.
      initialMtsv = LongVersionGetter.MINIMAL;
    } else {
      try {
        initialMtsv = getVersion(realRootedPath, value.exists());
      } catch (IOException e) {
        counters.nodesWaitingForDeps.decrementAndGet();
        counters.nodesWithProcessingErrors.incrementAndGet();
        return future.failWith(e);
      }
    }
    var uploader =
        new FileInvalidationDataUploader(
            /* rootedPath= */ rootedPath,
            /* parentRootedPath= */ parentRootedPath,
            /* realRootedPath= */ realRootedPath,
            value.exists(),
            initialMtsv);
    // The following steps are performed to ensure that ancestors and ancestor symlinks are resolved
    // to compute the correct MTSV:
    // 1. Call fullyResolvePath to register all the parents of the current rootedPath as
    //    dependencies first.
    // 2. The transform() method takes the output of the first parameter (a future) and passes it to
    //    the second parameter (a function).
    // 3. The output of fullyResolvePath is Void, so the transform method is only being used as a
    //    stop to not trigger the upload of the current rootedPath till its parents have been
    //    registered.
    // 4. The uploader itself is a Function that directly returns a FileDataInfo but gets wrapped as
    //    a future by the transform method.
    // 5. The upload happens through the put() operation in the writer inside the uploader.
    ListenableFuture<Void> resolutionFuture =
        fullyResolvePath(value.isSymlink() ? value.getUnresolvedLinkTarget() : null, uploader);

    Futures.addCallback(
        resolutionFuture,
        new FutureCallback<Void>() {
          @Override
          public void onSuccess(Void result) {
            // If resolution is successful, `uploader` completes the process via
            // `Futures.transform`. The counters will be handled in the `uploader` later.
          }

          @Override
          public void onFailure(Throwable t) {
            counters.nodesWaitingForDeps.decrementAndGet();
            counters.nodesWithProcessingErrors.incrementAndGet();
          }
        },
        directExecutor());

    return future.completeWith(Futures.transform(resolutionFuture, uploader, directExecutor()));
  }

  /**
   * Performs the upload of the {@link FileInvalidationData} once resolution is complete in the
   * {@link #apply} callback.
   */
  private final class FileInvalidationDataUploader
      implements Function<Void, FileInvalidationDataInfo> {
    private final RootedPath rootedPath;
    private final RootedPath parentRootedPath;
    private final RootedPath realRootedPath;
    private final boolean exists;

    private final FileInvalidationData.Builder data = FileInvalidationData.newBuilder();
    private final ArrayList<WriteStatus> writeStatuses = new ArrayList<>();
    private long mtsv;

    private FileInvalidationDataUploader(
        RootedPath rootedPath,
        RootedPath parentRootedPath,
        RootedPath realRootedPath,
        boolean exists,
        long initialMtsv) {
      this.rootedPath = rootedPath;
      this.parentRootedPath = parentRootedPath;
      this.realRootedPath = realRootedPath;
      this.exists = exists;
      this.mtsv = initialMtsv;
    }

    @Override
    public FileInvalidationDataInfo apply(Void unused) {
      String cacheKey = computeCacheKey(rootedPath.getRootRelativePath(), mtsv, FILE_KEY_DELIMITER);
      KeyBytesProvider keyBytes = getKeyBytes(cacheKey, data::setOverflowKey);
      byte[] dataBytes = data.build().toByteArray();
      long keyByteCount = keyBytes.toBytes().length;
      WriteStatus writeStatus = putEntry(keyBytes, keyByteCount, dataBytes);
      if (profileCollector != null) {
        recordInvalidationProfile(
            profileCollector,
            InvalidationEntryType.FILE,
            keyByteCount,
            dataBytes.length,
            writeStatus);
      }
      writeStatuses.add(writeStatus);
      return new FileInvalidationDataInfo(
          cacheKey, aggregateWriteStatuses(writeStatuses), exists, mtsv, realRootedPath);
    }

    /**
     * Adds information about the invalidation data of {@link #parentRootedPath}.
     *
     * <p>This is called at most once but might not be called at all if {@link #parentRootedPath}
     * refers to a constant path.
     */
    private void addParent(FileInvalidationDataInfo parent) {
      long parentMtsv = parent.mtsv();
      if (parentMtsv != LongVersionGetter.MINIMAL) {
        data.setParentMtsv(parentMtsv);
      }
      updateMtsvIfGreater(parentMtsv);
      writeStatuses.add(parent.writeStatus());
    }

    /**
     * Incorporates information about a symlink parent.
     *
     * <p>If a symlink is present, it's possible that combining the symlink with {@link
     * #parentRootedPath} points to a file who's parent directory hasn't been resolved. Resolution
     * of that parent directory results in {@code parentInfo}.
     *
     * <p>If the symlink points to a symlink, it's possible for that symlink to point to a file
     * having a yet another parent directory that has to be resolved again. In that case this method
     * would be called again.
     */
    private void addSymlinkParentInfo(FileInvalidationDataInfo parentInfo) {
      updateMtsvIfGreater(parentInfo.mtsv());
      writeStatuses.add(parentInfo.writeStatus());
    }

    private void updateMtsvIfGreater(long version) {
      if (version > mtsv) {
        mtsv = version;
      }
    }

    private Symlink.Builder addSymlinksBuilder() {
      return data.addSymlinksBuilder();
    }
  }

  /** Resolves the parent then resolves symlinks if {@code unresolvedLinkTarget} is non-null. */
  private ListenableFuture<Void> fullyResolvePath(
      @Nullable PathFragment unresolvedLinkTarget, FileInvalidationDataUploader uploader) {
    var pathResolver = new PathResolver(unresolvedLinkTarget, uploader);
    return switch (registerDependency(FileValue.key(uploader.parentRootedPath))) {
      case FileDataInfo parentData -> pathResolver.apply(parentData);
      case FutureFileDataInfo futureParentData ->
          Futures.transformAsync(futureParentData, pathResolver, directExecutor());
    };
  }

  /**
   * Waits for {@link FileInvalidationDataUploader#parentRootedPath} to be resolved (signalled
   * through the {@link #apply} callback) and starts symlink resolution if there is a symlink.
   */
  class PathResolver implements AsyncFunction<FileDataInfo, Void> {
    /** Symlink's target path. */
    @Nullable // non-null if there is a symlink
    private final PathFragment unresolvedLinkTarget;

    private final FileInvalidationDataUploader uploader;

    private PathResolver(
        @Nullable PathFragment unresolvedLinkTarget, FileInvalidationDataUploader uploader) {
      this.unresolvedLinkTarget = unresolvedLinkTarget;
      this.uploader = uploader;
    }

    @Override
    public ListenableFuture<Void> apply(FileDataInfo parentData) {
      RootedPath realParentPath =
          switch (parentData) {
            case ConstantFileData _ ->
                // Assumes that BundledFileSystem does not symlink outside of BundledFileSystem.
                uploader.parentRootedPath;
            case FileInvalidationDataInfo parentReference -> {
              uploader.addParent(parentReference);
              // If the parent folder doesn't exist, unresolvedLinkTarget will be null.
              yield parentReference.realPath();
            }
          };

      if (unresolvedLinkTarget == null) {
        return immediateVoidFuture(); // No symlink processing needed.
      }

      Path linkPath; // Real path to the symlink.
      if (realParentPath.equals(uploader.parentRootedPath)) {
        linkPath = uploader.rootedPath.asPath();
      } else {
        linkPath =
            realParentPath
                .asPath()
                .getRelative(uploader.rootedPath.getRootRelativePath().getBaseName());
      }
      return processSymlinks(realParentPath, linkPath, unresolvedLinkTarget, uploader);
    }
  }

  /**
   * Recursively processes symlinks.
   *
   * <p>Requires that there are no symlink cycles (though ancestor references are benign). This is
   * assumed to hold for builds that succeed.
   *
   * @param parentRootedPath the real parent of the symlink
   * @param linkPath the real path to the symlink
   * @param link the target path contents of the symlink
   * @param uploader original uploader instance for the path resolution encountering this symlink
   */
  private ListenableFuture<Void> processSymlinks(
      RootedPath parentRootedPath,
      Path linkPath,
      PathFragment link,
      FileInvalidationDataUploader uploader) {
    if (link.isAbsolute()) {
      if (isInTest()) {
        // Test environments may use absolute symlinks, which aren't allowed in production
        // environments with analysis caching. Skips further dependency resolution for those.
        return immediateVoidFuture();
      }
      throw new IllegalStateException(
          String.format("Absolute symlink not permitted: %s contained %s", linkPath, link));
    }
    // The root-relative directory containing the symlink, e.g. `a/b` for the symlink `a/b/link`.
    PathFragment linkParent = parentRootedPath.getRootRelativePath();
    // The root-relative, normalized target of the symlink. `PathFragment` normalization collapses
    // `x/..` pairs, so any remaining `..` segments can only appear as a prefix, and only when the
    // target climbs above the root.
    PathFragment unresolvedTarget = linkParent.getRelative(link);
    if (unresolvedTarget.containsUplevelReferences()) {
      // Assumes that there are no external symlinks. The only tolerated target above the root is
      // one that immediately re-enters it, which is rewritten to stay within the root.
      PathFragment rewrittenLink = tryRewriteLinkWithinRoot(parentRootedPath, unresolvedTarget);
      if (rewrittenLink == null) {
        throw new IllegalArgumentException(
            String.format(
                "symlink link above root for %s : %s = (%s) + (%s)",
                parentRootedPath, unresolvedTarget, linkParent, link));
      }
      link = rewrittenLink;
      unresolvedTarget = linkParent.getRelative(link); // Now within the root.
    }
    Symlink.Builder symlinkData = uploader.addSymlinksBuilder().setContents(link.getPathString());

    try {
      // Includes the version of the link itself in the MTSV.
      uploader.updateMtsvIfGreater(getVersion(linkPath, /* exists= */ true));
    } catch (IOException e) {
      return immediateFailedFuture(e);
    }

    if (unresolvedTarget.isEmpty()) {
      // It was a symlink to root. It's unclear how this ever useful, but it's not illegal. No
      // resolution required.
      return immediateVoidFuture();
    }

    PathFragment unresolvedTargetParent = unresolvedTarget.getParentDirectory();

    if (linkParent.startsWith(unresolvedTargetParent)) {
      // Any ancestor directories of the fully resolved `linkParent` are already resolved so
      // there's no further ancestor resolution here.
      return processSymlinkTarget(
          toRootedPath(parentRootedPath.getRoot(), unresolvedTarget), uploader);
    }

    var parentProcessor =
        new SymlinkParentProcessor(
            parentRootedPath, unresolvedTarget.getBaseName(), uploader, symlinkData);

    // The parent path was changed by the link so it needs to be newly resolved.
    return switch (checkNotNull(
        registerDependency(
            FileValue.key(toRootedPath(parentRootedPath.getRoot(), unresolvedTargetParent))),
        unresolvedTargetParent)) {
      case FileDataInfo data -> parentProcessor.apply(data);
      case FutureFileDataInfo future ->
          Futures.transformAsync(future, parentProcessor, directExecutor());
    };
  }

  /**
   * Tries to rewrite a symlink whose target climbs above the root so that it stays within the root.
   *
   * <p>Only targets that climb a single level above the workspace root and immediately re-enter it
   * (e.g. {@code ../ROOT_BASE/...}) can be rewritten. The result is the equivalent in-root path,
   * relative to the symlink's parent directory, so that wire invalidation data remains
   * root-relative. It resolves to the same file as the original link, but no longer passes through
   * the root's parent directory or depends on the root's basename.
   *
   * <p>Other targets above the root can't be rewritten. Climbing two or more levels above the root
   * depends on host-specific ancestor directory names, and targets that leave the root without
   * re-entering it are external.
   *
   * <p>Examples, assuming the workspace root is {@code /ws/ROOT_BASE}:
   *
   * <pre>
   *   symlink   link contents                unresolvedTarget       result
   *   --------  ---------------------------  ---------------------  --------------
   *   a/b/link  ../../../ROOT_BASE/c/target  ../ROOT_BASE/c/target  ../../c/target
   *   link      ../ROOT_BASE/c/target        ../ROOT_BASE/c/target  c/target
   *   foo/bar   ../../ROOT_BASE              ../ROOT_BASE           ..
   *   a/link    ../../other/target           ../other/target        null
   *   a/link    ../../../x/ROOT_BASE/t       ../../x/ROOT_BASE/t    null
   * </pre>
   *
   * @param parentRootedPath the real parent of the symlink
   * @param unresolvedTarget the symlink contents, syntactically resolved against {@code
   *     parentRootedPath}. Must be root-relative, normalized and contain uplevel references.
   * @return the rewritten symlink contents, relative to the symlink's parent directory, or null if
   *     the target can't be rewritten to stay within the root
   */
  @Nullable
  private static PathFragment tryRewriteLinkWithinRoot(
      RootedPath parentRootedPath, PathFragment unresolvedTarget) {
    // `asPath()` is non-null here: an absolute root yields absolute root-relative paths, which
    // never contain uplevel references.
    String rootBaseName = parentRootedPath.getRoot().asPath().getBaseName();
    // Assumes the root is never the filesystem root, `/`, which has an empty basename. Otherwise,
    // `uplevelRoot` below would be just `..`, and targets that remain above the root would be
    // silently accepted.
    checkState(
        !rootBaseName.isEmpty(), "unexpected filesystem root as root for %s", parentRootedPath);
    // The path prefix that leaves the root and immediately re-enters it, e.g. `../ROOT_BASE`.
    PathFragment uplevelRoot = PathFragment.create("../" + rootBaseName);
    if (!unresolvedTarget.startsWith(uplevelRoot)) {
      return null;
    }
    // Strips the `../ROOT_BASE` detour, leaving the target relative to the root itself, e.g.
    // `../ROOT_BASE/c/target` becomes `c/target`. Since `unresolvedTarget` is normalized, the
    // remainder cannot start with `..` (`ROOT_BASE/..` would already have been collapsed), so it is
    // guaranteed to be within the root.
    PathFragment rootRelativeTarget = unresolvedTarget.relativeTo(uplevelRoot);
    // Re-expresses the target relative to the symlink's parent directory, which is the form symlink
    // contents must take. Climbing from `linkParent` up to the root takes one `..` per segment of
    // `linkParent`, after which `rootRelativeTarget` is appended. For example:
    //
    //   linkParent  upToRoot  rootRelativeTarget  result
    //   `a/b`       `../..`   `c/target`          `../../c/target`
    //   `foo`       `..`      ``                  `..`
    //   ``          ``        `c/target`          `c/target`
    PathFragment linkParent = parentRootedPath.getRootRelativePath();
    PathFragment upToRoot = PathFragment.create("../".repeat(linkParent.segmentCount()));
    return upToRoot.getRelative(rootRelativeTarget);
  }

  private ListenableFuture<Void> processSymlinkTarget(
      RootedPath resolvedSymlinkPath, FileInvalidationDataUploader uploader) {
    InMemoryNodeEntry nodeEntry = graph.getIfPresent(resolvedSymlinkPath);
    if (nodeEntry == null) {
      return immediateFailedFuture(new MissingSkyframeEntryException(resolvedSymlinkPath));
    }
    var symlinkValue = (FileStateValue) nodeEntry.getValue();
    if (!symlinkValue.getType().equals(SYMLINK)) {
      // We've come full circle back to the initial, fully resolved, FileValue. So there's no
      // additional bookkeeping needed.
      return immediateVoidFuture();
    }
    return processSymlinks(
        resolvedSymlinkPath.getParentDirectory(),
        resolvedSymlinkPath.asPath(),
        symlinkValue.getSymlinkTarget(),
        uploader);
  }

  /**
   * Waits for information about a symlink's real parent, signalled through the {@link #apply}
   * callback.
   *
   * <p>Once the real parent is known, syntactically combines it with the symlink target path. Then,
   * continues resolving the new path, potentially triggering recursion if the target is another
   * symlink.
   */
  private final class SymlinkParentProcessor implements AsyncFunction<FileDataInfo, Void> {
    private final RootedPath parentPath;
    private final String targetBaseName;
    private final FileInvalidationDataUploader uploader;
    private final Symlink.Builder symlinkData;

    private SymlinkParentProcessor(
        RootedPath parentPath,
        String targetBaseName,
        FileInvalidationDataUploader uploader,
        Symlink.Builder symlinkData) {
      this.parentPath = parentPath;
      this.targetBaseName = targetBaseName;
      this.uploader = uploader;
      this.symlinkData = symlinkData;
    }

    @Override
    public ListenableFuture<Void> apply(FileDataInfo realParentData) {
      RootedPath resolvedParentRootedPath;
      switch (realParentData) {
        case ConstantFileData _ ->
            // Assumes that symlinks in BundledFileSystem do not escape.
            resolvedParentRootedPath = parentPath;
        case FileInvalidationDataInfo parentReference -> {
          uploader.addSymlinkParentInfo(parentReference);
          long parentMtsv = parentReference.mtsv();
          if (parentMtsv != LongVersionGetter.MINIMAL) {
            symlinkData.setParentMtsv(parentMtsv);
          }
          if (!parentReference.exists()) {
            // The parent folder doesn't exist so further resolution of the symlink is moot.
            return immediateVoidFuture();
          }
          resolvedParentRootedPath = parentReference.realPath();
        }
      }
      return processSymlinkTarget(
          toRootedPath(
              resolvedParentRootedPath.getRoot(),
              resolvedParentRootedPath.getRootRelativePath().getRelative(targetBaseName)),
          uploader);
    }
  }

  private ListingDataInfoOrFuture populateFutureListingDataInfo(FutureListingDataInfo future) {
    counters.nodesWaitingForDeps.incrementAndGet();

    RootedPath rootedPath = future.key().argument();
    if (rootedPath.getRoot().getFileSystem() instanceof BundledFileSystem) {
      counters.nodesWaitingForDeps.decrementAndGet();
      return future.completeWith(CONSTANT_LISTING); // This listing doesn't change.
    }
    var handler = new ListingFileHandler(rootedPath);
    switch (registerDependency(FileValue.key(rootedPath))) {
      case FileDataInfo info -> {
        return future.completeWith(handler.apply(info));
      }
      case FutureFileDataInfo futureInfo -> {
        return future.completeWith(Futures.transformAsync(futureInfo, handler, directExecutor()));
      }
    }
  }

  private class ListingFileHandler implements AsyncFunction<FileDataInfo, ListingDataInfo> {
    private final RootedPath rootedPath;

    private ListingFileHandler(RootedPath rootedPath) {
      this.rootedPath = rootedPath;
    }

    /**
     * Incorporates information from the file associated with the directory.
     *
     * <p>This code assumes that the directory exists, as does {@link
     * com.google.devtools.build.lib.skyframe.DirectoryListingValue#key}.
     */
    @Override
    public ListenableFuture<ListingDataInfo> apply(FileDataInfo info) {
      DirectoryListingInvalidationData.Builder data = DirectoryListingInvalidationData.newBuilder();
      var writeStatuses = new ArrayList<WriteStatus>();
      long fileMtsv;
      RootedPath realPath;
      switch (info) {
        case ConstantFileData _ -> {
          // reached only for the root directory
          realPath = rootedPath;
          fileMtsv = LongVersionGetter.MINIMAL;
        }
        case FileInvalidationDataInfo fileInfo -> {
          writeStatuses.add(fileInfo.writeStatus());
          fileMtsv = fileInfo.mtsv();
          if (fileMtsv != LongVersionGetter.MINIMAL) {
            data.setFileMtsv(fileMtsv);
          }
          realPath = fileInfo.realPath();
        }
      }

      ListenableFuture<Long> dirMtsvFuture =
          SafeFutures.submit(
              (Callable<Long>)
                  () -> {
                    return versionGetter.getDirectoryListingVersion(realPath.asPath());
                  },
              executor);

      return Futures.transform(
          dirMtsvFuture,
          dirMtsv -> {
            long mtsv = max(dirMtsv, fileMtsv);

            String cacheKey =
                computeCacheKey(rootedPath.getRootRelativePath(), mtsv, DIRECTORY_KEY_DELIMITER);
            KeyBytesProvider keyBytes = getKeyBytes(cacheKey, data::setOverflowKey);
            byte[] dataBytes = data.build().toByteArray();

            long keyByteCount = keyBytes.toBytes().length;
            WriteStatus writeStatus = putEntry(keyBytes, keyByteCount, dataBytes);
            if (profileCollector != null) {
              recordInvalidationProfile(
                  profileCollector,
                  InvalidationEntryType.LISTING,
                  keyByteCount,
                  dataBytes.length,
                  writeStatus);
            }
            writeStatuses.add(writeStatus);
            return new ListingInvalidationDataInfo(cacheKey, aggregateWriteStatuses(writeStatuses));
          },
          directExecutor());
    }
  }

  NodeDataInfoOrFuture populateFutureNodeDataInfo(FutureNodeDataInfo future) {
    counters.nodesWaitingForDeps.incrementAndGet();

    var task = new NodeDependencyHandler(future.key());
    task.run();
    return future.completeWith(task);
  }

  static OutputStream getCompressedOutputStream(OutputStream outputStream) throws IOException {
    // The default level and the fastest level (-7) results in 35% and 19% wall time overhead when
    // not using a threshold to compress, the default level provided a 2x better compression. Since
    // we do use a threshold and there is no wall time regression, we favor the better compression
    // ratio.
    return new ZstdOutputStreamNoFinalizer(outputStream, RecyclingBufferPool.INSTANCE);
  }

  /**
   * Accepts all the dependencies associated with a node, registers their serialization and waits
   * for processing to complete.
   *
   * <p>Once processing is complete and all keys are known, uploads the node value. {@link
   * #computeNodeBytes} defines the wire format of nodes.
   */
  private final class NodeDependencyHandler extends QuiescingFutureTask<NodeDataInfo>
      implements FutureCallback<Object> {
    private final AbstractNestedFileOpNodes node;

    private NodeDependencyHandler(AbstractNestedFileOpNodes node) {
      super(executor);
      this.node = node;
    }

    @Override
    protected void arrangeSubtasks() {
      // Loops through all node dependencies, registering them with this handler. This triggers
      // recursive registration, keeping track of immediate results and any futures.
      for (int i = 0; i < node.analysisDependenciesCount(); i++) {
        switch (registerDependency(node.getAnalysisDependency(i))) {
          case InvalidationDataInfo _ -> {} // Synchronously resolved; no future to track.
          case FutureFileDataInfo future -> trackFuture(future);
          case FutureListingDataInfo future -> trackFuture(future);
          case FutureNodeDataInfo future -> trackFuture(future);
        }
      }

      switch (node) {
        case NestedFileOpNodes _ -> {} // Node has no immediate source file dependency.
        case NestedFileOpNodesWithSource withSource -> {
          switch (registerDependency(withSource.source())) {
            case FileDataInfo _ -> {} // Synchronously resolved; no future to track.
            case FutureFileDataInfo future -> trackFuture(future);
          }
        }
      }
    }

    @Override
    protected NodeDataInfo getValue() {
      List<NodeInvalidationDataInfo> nodeDependencies = collectNodeDependencies();
      ReducedDependencies reduced = reduce(nodeDependencies);
      // Must precede the release below: unwrapping to a delegate boosts its reference count, and
      // releasing first could drop the delegate's bitmap through a transient zero.
      @Nullable NodeDataInfo unwrapped = tryUnwrap(reduced);
      // The only release point, so no exit can strand a child's reference. It precedes publish so
      // that child bitmaps are freed before the CPU-intensive compression and put.
      releaseChildBitmaps(nodeDependencies);
      if (unwrapped != null) {
        counters.nodesWaitingForDeps.decrementAndGet();
        return unwrapped;
      }
      return publish(reduced);
    }

    /**
     * Returns the nested and remote children of {@link #node} that carry invalidation data.
     *
     * <p>These are every child that this handler takes a reference on, so all of them must be
     * passed to {@link #releaseChildBitmaps}.
     */
    private List<NodeInvalidationDataInfo> collectNodeDependencies() {
      var nodeDependencies = new ArrayList<NodeInvalidationDataInfo>();
      for (int i = 0; i < node.analysisDependenciesCount(); i++) {
        switch (node.getAnalysisDependency(i)) {
          case AbstractNestedFileOpNodes nestedKeys -> {
            switch (getSuccessfulNodeDataInfo(nestedKeys)) {
              case ConstantNodeData _ -> {} // Constant nodes have no invalidation dependencies.
              case NodeInvalidationDataInfo nodeInfo -> nodeDependencies.add(nodeInfo);
            }
          }
          case RemoteFileOpNode remoteNode -> nodeDependencies.add(registerDependency(remoteNode));
          // Direct leaf files and listings are evaluated by reduce.
          case FileKey _, DirectoryListingKey _ -> {}
        }
      }
      return nodeDependencies;
    }

    /**
     * The dependencies of a node that survive transitive reduction. See {@code
     * NodeDependencyHandler.reduce}.
     *
     * <p>Not a record: {@link #union} and {@link #writeStatuses} are still mutated by publication,
     * so this does not have value semantics.
     */
    private static final class ReducedDependencies {
      /** The node's leaf closure, final once reduction returns. */
      private final RoaringBitmap union;

      /**
       * The retained nested and remote children, in {@link
       * FileDependencySerializer#NODE_DEPENDENCY_COMPARATOR} order.
       */
      private final List<NodeInvalidationDataInfo> nodeDependencies;

      /** The retained direct file keys, in dependency order. */
      private final List<String> fileKeys;

      /** The retained direct listing keys, in dependency order. */
      private final List<String> listingKeys;

      /** The retained source file key, if any. */
      @Nullable private final String sourceFileKey;

      private final boolean hasOpaqueDependencies;

      /** Write statuses of every retained dependency, to which publication adds the node's own. */
      private final WriteStatusBuilder writeStatuses;

      private ReducedDependencies(
          RoaringBitmap union,
          List<NodeInvalidationDataInfo> nodeDependencies,
          List<String> fileKeys,
          List<String> listingKeys,
          @Nullable String sourceFileKey,
          boolean hasOpaqueDependencies,
          WriteStatusBuilder writeStatuses) {
        this.union = union;
        this.nodeDependencies = nodeDependencies;
        this.fileKeys = fileKeys;
        this.listingKeys = listingKeys;
        this.sourceFileKey = sourceFileKey;
        this.hasOpaqueDependencies = hasOpaqueDependencies;
        this.writeStatuses = writeStatuses;
      }

      /** Whether any direct file, listing or source leaf was retained. */
      private boolean hasLeaves() {
        return !fileKeys.isEmpty() || !listingKeys.isEmpty() || sourceFileKey != null;
      }
    }

    /**
     * Determines which dependencies of {@link #node} survive transitive reduction, and computes its
     * leaf closure.
     *
     * <p>This is the only method that mutates the closure. Once it returns, {@link
     * ReducedDependencies#union} is final.
     *
     * @param nodeDependencies the result of {@link #collectNodeDependencies}. Sorted in place.
     */
    private ReducedDependencies reduce(List<NodeInvalidationDataInfo> nodeDependencies) {
      var writeStatusBuilder = new WriteStatusBuilder();
      var union = new RoaringBitmap();
      var retainedNodeDependencies = new ArrayList<NodeInvalidationDataInfo>();
      boolean hasOpaqueDependencies = false;

      // Phase 1: Total Ordering
      nodeDependencies.sort(NODE_DEPENDENCY_COMPARATOR);

      // Phase 2: Transitive Reduction
      // Evaluate child nodes
      NodeInvalidationDataInfo prev = null;
      for (NodeInvalidationDataInfo child : nodeDependencies) {
        if (prev != null && prev.cacheKey().equals(child.cacheKey())) {
          continue;
        }
        prev = child;
        if (child.mergeInto(union)) {
          retainedNodeDependencies.add(child);
          writeStatusBuilder.add(child.writeStatus());
          hasOpaqueDependencies |= child.hasOpaqueDependencies();
        }
      }

      // Second walk of node.getAnalysisDependency: Evaluate direct FileKey and DirectoryListingKey
      // leaves
      var retainedFileKeys = new ArrayList<String>();
      var retainedListingKeys = new ArrayList<String>();
      for (int i = 0; i < node.analysisDependenciesCount(); i++) {
        switch (node.getAnalysisDependency(i)) {
          case FileKey fileKey -> {
            switch (getSuccessfulFileDataInfo(fileKey)) {
              // Constant files never change; no invalidation data needed.
              case ConstantFileData _ -> {}
              case FileInvalidationDataInfo fileInfo -> {
                int id = leafIds.getAnalysisId(fileKey);
                if (union.checkedAdd(id)) {
                  retainedFileKeys.add(fileInfo.cacheKey());
                  writeStatusBuilder.add(fileInfo.writeStatus());
                }
              }
            }
          }
          case DirectoryListingKey listingKey -> {
            switch (getSuccessfulListingDataInfo(listingKey)) {
              // Constant listings never change; no invalidation data needed.
              case ConstantListingData _ -> {}
              case ListingInvalidationDataInfo listingInfo -> {
                int id = leafIds.getAnalysisId(listingKey);
                if (union.checkedAdd(id)) {
                  retainedListingKeys.add(listingInfo.cacheKey());
                  writeStatusBuilder.add(listingInfo.writeStatus());
                }
              }
            }
          }
          // Composite and remote child nodes were evaluated by collectNodeDependencies.
          case AbstractNestedFileOpNodes _, RemoteFileOpNode _ -> {}
        }
      }

      // Integrate source file.
      @Nullable String sourceFileKey = null;
      switch (node) {
        case NestedFileOpNodes _ -> {} // Node has no immediate source file dependency.
        case NestedFileOpNodesWithSource withSource -> {
          FileKey source = withSource.source();
          switch (getSuccessfulFileDataInfo(source)) {
            case ConstantFileData _ -> {} // Source file is constant; no invalidation data needed.
            case FileInvalidationDataInfo fileInfo -> {
              int sourceLeafId = leafIds.getSourceId(source);
              if (union.checkedAdd(sourceLeafId)) {
                sourceFileKey = fileInfo.cacheKey();
                writeStatusBuilder.add(fileInfo.writeStatus());
              }
            }
          }
        }
      }

      return new ReducedDependencies(
          union,
          retainedNodeDependencies,
          retainedFileKeys,
          retainedListingKeys,
          sourceFileKey,
          hasOpaqueDependencies,
          writeStatusBuilder);
    }

    /**
     * Phase 3: Unary Unwrapping. Returns what {@link #node} reduces to without being serialized
     * itself, or null if it must be published.
     */
    @Nullable
    private NodeDataInfo tryUnwrap(ReducedDependencies reduced) {
      if (reduced.hasLeaves()) {
        return null;
      }
      List<NodeInvalidationDataInfo> retainedNodeDependencies = reduced.nodeDependencies;
      // TODO(b/558805781): investigate whether the empty case is reachable in practice.
      if (retainedNodeDependencies.isEmpty()) {
        return CONSTANT_NODE; // None of the dependencies are relevant to invalidation.
      }
      // There are multiple ways that result could become unary here, even if `node` always has at
      // least 2 children. The following may reduce child count.
      // 1. Deduplication of children with the same fingerprint.
      // 2. Constant references.
      // 3. Transitive reduction, when one child's closure covers its siblings and direct leaves.
      if (retainedNodeDependencies.size() != 1) {
        return null;
      }
      // It ended up as a node wrapping another node. Discards the wrapper.
      //
      // TODO: b/364831651 - consider additional special casing for unary file or listing
      // dependencies.
      NodeInvalidationDataInfo delegate = retainedNodeDependencies.get(0);
      // Boost delegate by this parent's incoming edges before decrements to prevent transient zero.
      delegate.addReferences(this.node.getInDegree());
      return delegate;
    }

    /** Phase 4: Wire Serialization & Publication. */
    private NodeInvalidationDataInfo publish(ReducedDependencies reduced) {
      // File and listing keys were collected in dependency order, so sort them here.
      var sortedFileKeys = reduced.fileKeys.stream().sorted().distinct().toList();
      var sortedListingKeys = reduced.listingKeys.stream().sorted().distinct().toList();
      // Node dependencies are already ordered by NODE_DEPENDENCY_COMPARATOR, and that order alone
      // would be canonical with the Phase 2 key deduplication, except for RemoteFileOpNode. A
      // remote node has the same fingerprint as a local node with the same content, but is opaque,
      // so its cardinality is Integer.MAX_VALUE. When both forms reach this node, they do not sort
      // adjacently and both are retained. Sorting and deduplicating by key restores canonicity.
      var sortedNodeDependencies =
          reduced.nodeDependencies.stream()
              .map(NodeInvalidationDataInfo::cacheKey)
              .sorted()
              .distinct()
              .toList();

      ProfileRecorder recorder =
          profileCollector == null ? null : new ProfileRecorder(profileCollector);
      if (recorder != null) {
        recorder.pushLocation(InvalidationEntryType.NODE);
        // We'll record the full entry size (including key) later once we have the key.
      }

      byte[] nodeBytes =
          computeNodeBytes(
              sortedNodeDependencies,
              sortedFileKeys,
              sortedListingKeys,
              reduced.sourceFileKey,
              recorder);
      byte[] maybeCompressedBytes = nodeBytes;
      if (maybeCompressedBytes.length >= COMPRESSION_NUM_BYTES_THRESHOLD) {
        maybeCompressedBytes = compressBytes(maybeCompressedBytes);
      }
      PackedFingerprint key = writer.fingerprint(maybeCompressedBytes);

      long keyByteCount = key.toBytes().length;
      WriteStatus writeStatus = putEntry(key, keyByteCount, maybeCompressedBytes);

      if (recorder != null) {
        if (maybeCompressedBytes.length != nodeBytes.length) {
          recorder.setByteScale((double) maybeCompressedBytes.length / (double) nodeBytes.length);
        }
        recordKeyAndRegisterStatus(
            recorder, keyByteCount, maybeCompressedBytes.length, writeStatus);
      }

      WriteStatusBuilder writeStatusBuilder = reduced.writeStatuses;
      writeStatusBuilder.add(writeStatus);

      // Canonicalize the closure before it is retained. `union` takes its last mutation in reduce,
      // so it is safe at any point after.
      //
      // Both calls are needed and neither is useful alone. `runOptimize` converts ascending spans
      // into runs, which only pays off because leaf IDs are assigned by a depth-first walk; under
      // scattered IDs it is a net regression. `trim` then releases the slack from RunContainer's
      // doubling growth, which otherwise dominates: the copy constructor clones at full capacity,
      // so the untrimmed form is roughly an order of magnitude larger than the data it holds.
      //
      // Trimming earlier, while the bitmap is still accumulating, would merely restart the doubling
      // sequence and accomplish nothing.
      RoaringBitmap union = reduced.union;
      union.runOptimize();
      union.trim();

      return new NodeInvalidationDataInfo(
          key,
          writeStatusBuilder.build(),
          union,
          reduced.hasOpaqueDependencies,
          /* initialReferences= */ node.getInDegree());
    }

    /**
     * Drops this node's reference to every child in {@code nodeDependencies}, freeing any child
     * bitmap whose last parent has now consumed it.
     *
     * <p>Iterates {@code nodeDependencies}, the complete set of children this handler took a
     * reference on, <b>not</b> the retained subset that survives transitive reduction. A child
     * pruned by reduction was still referenced, so it still has to be released; releasing only the
     * retained subset would leave the pruned children's refcounts permanently above zero and strand
     * their bitmaps.
     */
    private void releaseChildBitmaps(List<NodeInvalidationDataInfo> nodeDependencies) {
      if (releaseBitmaps) {
        for (NodeInvalidationDataInfo child : nodeDependencies) {
          child.decrementReference();
        }
      }
    }

    @Override
    protected void doneWithError(
        @Nullable Throwable primaryCause, ImmutableList<Throwable> secondaryCauses) {
      counters.nodesWaitingForDeps.decrementAndGet();
      counters.nodesWithProcessingErrors.incrementAndGet();
      // Child reference decrements are intentionally omitted here. If any node fails, the overall
      // serialization and cache upload fail fast and abort. The build will fail, and in-memory
      // data structures and bitmaps will be discarded anyway, so leaving reference counts non-zero
      // on error paths is harmless and avoids complex error-handling synchronization.
    }

    private FileDataInfo getSuccessfulFileDataInfo(FileKey fileKey) {
      return switch (registerDependency(fileKey)) {
        case FileDataInfo fileInfo -> fileInfo;
        case FutureFileDataInfo futureInfo -> getDoneUnchecked(futureInfo);
      };
    }

    private ListingDataInfo getSuccessfulListingDataInfo(DirectoryListingKey listingKey) {
      return switch (registerDependency(listingKey)) {
        case ListingDataInfo listingInfo -> listingInfo;
        case FutureListingDataInfo futureInfo -> getDoneUnchecked(futureInfo);
      };
    }

    private NodeDataInfo getSuccessfulNodeDataInfo(AbstractNestedFileOpNodes nestedKeys) {
      return switch (registerDependency(nestedKeys)) {
        case NodeDataInfo nodeInfo -> nodeInfo;
        case FutureNodeDataInfo futureInfo -> getDoneUnchecked(futureInfo);
      };
    }

    /**
     * Returns the completed result of {@code future}.
     *
     * <p>Only called from {@link #getValue}, which is invoked only after quiescence when there were
     * no cancellations or errors across any tracked subtask. Therefore, the future is guaranteed to
     * be completed successfully, and {@link CancellationException} or {@link ExecutionException} is
     * impossible.
     */
    private static <T> T getDoneUnchecked(ListenableFuture<T> future) {
      try {
        return Futures.getDone(future);
      } catch (ExecutionException e) {
        throw new AssertionError("unexpected failure", e);
      }
    }

    private void trackFuture(ListenableFuture<?> future) {
      increment();
      Futures.addCallback(future, this, directExecutor());
    }

    @Override
    @DoNotCall("Only called via trackFuture")
    public void onSuccess(Object ignored) {
      decrement();
    }

    @Override
    @DoNotCall("Only called via trackFuture")
    public void onFailure(Throwable t) {
      notifyException(t);
    }

    private byte[] compressBytes(byte[] nodeBytes) {
      ByteArrayOutputStream outputStream = new ByteArrayOutputStream();
      try {
        MagicBytes.writeMagicBytes(outputStream);
        try (OutputStream compressedBytesStream =
            FileDependencySerializer.getCompressedOutputStream(outputStream)) {
          compressedBytesStream.write(nodeBytes);
        }
      } catch (IOException e) {
        throw new AssertionError("Unexpected IOException during in-memory compression", e);
      }
      return outputStream.toByteArray();
    }
  }

  /**
   * Computes a canonical byte representation of the node.
   *
   * <p>Logically, a node is a set of string file or listing keys, as described at {@link
   * FileInvalidationData} and {@link DirectoryListingInvalidationData}, respectively, and a set of
   * {@link NestedFileOpNodes} fingerprints. Its byte representation is specified as follows.
   *
   * <ol>
   *   <li>The count of nested nodes, as a proto-encoded int.
   *   <li>The count of file keys, as a proto-encoded int.
   *   <li>The count of listing keys, as a proto-encoded int.
   *   <li>A proto-encoded boolean, true if a source file key is present and false otherwise.
   *   <li>Sorted and deduplicated, fingerprints of the {@link NestedFileOpNodes} byte
   *       representations.
   *   <li>Sorted and deduplicated, proto-encoded strings of the file keys.
   *   <li>Sorted and deduplicated, proto-encoded strings of the listing keys.
   *   <li>Proto-encoded string of the source file key, if applicable.
   * </ol>
   *
   * <p>More compact formats are possible, but this reduces the complexity of the deserializer.
   */
  @VisibleForTesting
  static byte[] computeNodeBytes(
      Collection<PackedFingerprint> nodeDependencyFingerprints,
      Collection<String> fileKeys,
      Collection<String> listingKeys,
      @Nullable String sourceFileKey,
      @Nullable ProfileRecorder recorder) {
    try {
      var bytesOut = new ByteArrayOutputStream();
      var codedOut = CodedOutputStream.newInstance(bytesOut);

      if (recorder != null) {
        recorder.pushLocation(EntryPart.VALUE);
      }
      int startValueBytes = codedOut.getTotalBytesWritten();

      codedOut.writeInt32NoTag(nodeDependencyFingerprints.size());
      codedOut.writeInt32NoTag(fileKeys.size());
      codedOut.writeInt32NoTag(listingKeys.size());
      codedOut.writeBoolNoTag(sourceFileKey != null);

      int startNodeDependencyBytes = codedOut.getTotalBytesWritten();
      for (PackedFingerprint fp : nodeDependencyFingerprints) {
        fp.writeTo(codedOut);
      }
      if (recorder != null) {
        recorder.pushLocation(NodeValuePart.NODE_DEPENDENCIES);
        recorder.recordBytesAndPopLocation(startNodeDependencyBytes, codedOut);
      }

      int startFileKeyBytes = codedOut.getTotalBytesWritten();
      for (String key : fileKeys) {
        codedOut.writeStringNoTag(key);
      }
      if (recorder != null) {
        recorder.pushLocation(NodeValuePart.FILE_KEYS);
        recorder.recordBytesAndPopLocation(startFileKeyBytes, codedOut);
      }

      int startListingKeyBytes = codedOut.getTotalBytesWritten();
      for (String key : listingKeys) {
        codedOut.writeStringNoTag(key);
      }
      if (recorder != null) {
        recorder.pushLocation(NodeValuePart.LISTING_KEYS);
        recorder.recordBytesAndPopLocation(startListingKeyBytes, codedOut);
      }

      if (sourceFileKey != null) {
        int startSourceFileBytes = codedOut.getTotalBytesWritten();
        codedOut.writeStringNoTag(sourceFileKey);
        if (recorder != null) {
          recorder.pushLocation(NodeValuePart.SOURCE_FILE);
          recorder.recordBytesAndPopLocation(startSourceFileBytes, codedOut);
        }
      }

      codedOut.flush();
      bytesOut.flush();
      if (recorder != null) {
        // Records bytes and pops the EntryPart.VALUE.
        recorder.recordBytesAndPopLocation(startValueBytes, codedOut);
      }

      return bytesOut.toByteArray();
    } catch (IOException e) {
      throw new AssertionError("Unexpected IOException from ByteArrayOutputStream", e);
    }
  }

  private long getVersion(RootedPath rootedPath, boolean exists) throws IOException {
    return getVersion(rootedPath.asPath(), exists);
  }

  private long getVersion(Path path, boolean exists) throws IOException {
    return exists
        ? versionGetter.getFilePathOrSymlinkVersion(path)
        : versionGetter.getNonexistentPathVersion(path);
  }

  /**
   * Writes an invalidation entry whose dependencies have all resolved.
   *
   * <p>Moves the entry from {@link Counters#nodesWaitingForDeps} to {@link
   * Counters#nodesWaitingForUpload}, and tracks its bytes as waiting until the write completes.
   * Does not hold on to {@code value}.
   */
  private WriteStatus putEntry(KeyBytesProvider key, long keyByteCount, byte[] value) {
    long valueByteCount = value.length; // // Don't hold on to the bytes longer than needed.

    counters.nodesWaitingForDeps.decrementAndGet();
    counters.nodesWaitingForUpload.incrementAndGet();
    counters.keyBytesWaitingForUpload.addAndGet(keyByteCount);
    counters.valueBytesWaitingForUpload.addAndGet(valueByteCount);

    WriteStatus writeStatus = writer.put(key, value);
    writeStatus.addListener(
        () -> {
          counters.nodesWaitingForUpload.decrementAndGet();
          counters.nodesUploaded.incrementAndGet();
          counters.keyBytesWaitingForUpload.addAndGet(-keyByteCount);
          counters.valueBytesWaitingForUpload.addAndGet(-valueByteCount);
          counters.keyBytesUploaded.addAndGet(keyByteCount);
          counters.valueBytesUploaded.addAndGet(valueByteCount);
        },
        directExecutor());
    return writeStatus;
  }

  private KeyBytesProvider getKeyBytes(String cacheKey, Consumer<String> overflowConsumer) {
    if (cacheKey.length() > MAX_KEY_LENGTH) {
      overflowConsumer.accept(cacheKey);
      return writer.fingerprint(cacheKey.getBytes(UTF_8));
    }
    return new StringKey(cacheKey);
  }

  private static void recordInvalidationProfile(
      ProfileCollector profileCollector,
      InvalidationEntryType type,
      long keyByteCount,
      long valueByteCount,
      WriteStatus writeStatus) {
    var recorder = new ProfileRecorder(profileCollector);
    recorder.pushLocation(type);
    recorder.pushLocation(EntryPart.VALUE);
    recorder.recordBytes((int) valueByteCount);
    recorder.popLocation();
    recordKeyAndRegisterStatus(recorder, keyByteCount, valueByteCount, writeStatus);
  }

  private static void recordKeyAndRegisterStatus(
      ProfileRecorder recorder, long keyByteCount, long valueByteCount, WriteStatus writeStatus) {
    recorder.recordBytes((int) (keyByteCount + valueByteCount));
    recorder.pushLocation(EntryPart.KEY);
    recorder.recordBytes((int) keyByteCount);
    recorder.popLocation(); // Pop EntryPart.KEY.
    // EntryPart.VALUE is recorded already (e.g. by computeNodeBytes).
    recorder.popLocation(); // Pop InvalidationType (FILE/LISTING/NODE)
    recorder.registerWriteStatus(writeStatus);
  }
}
