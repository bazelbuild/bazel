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

package com.google.devtools.build.lib.worker;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerIncrementalInputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInlineOutputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerOutputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputSwap;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerProcessIdentity;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerQuiescence;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerSandboxPolicy;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateInputStatus;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.text.Normalizer;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.SynchronousQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import javax.annotation.Nullable;

/** A default-off, single-request clone-private Darwin worker. Never stages a host input symlink. */
final class DarwinCloneSingleplexWorker extends SingleplexWorker {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  // No queue: a busy disposer falls back to synchronous cleanup instead of retaining old trees.
  private static final ThreadPoolExecutor OLD_INPUT_DISPOSER =
      new ThreadPoolExecutor(
          0, 2, 60, TimeUnit.SECONDS, new SynchronousQueue<>(),
          task -> {
            Thread thread = new Thread(task, "bazel-clone-worker-old-inputs");
            thread.setDaemon(true);
            return thread;
          });
  // These are reviewed fixture bytes, not digests supplied by a BUILD file or worker manifest.
  // A separate Sass 1.19 adapter needs its own independently pinned complete closure.
  private static final ImmutableMap<String, String> TRUSTED_SASS_FIXTURE_SHA256 =
      ImmutableMap.<String, String>builder()
          .put("node", "35d4bc736bbe4161f0c074aa140ddb74586e46969bc2ad63d32c838bec4463ff")
          .put("worker_tool.js", "772f79747119b4be96e3d52ff0cd897204db27332388e1b9f5d3d23caf721443")
          .put("sass_tool/sass.node.js", "eb7a01ba57a04a0a421bdef0bf2f43558af4790b540a45501ec83900b07b0625")
          .put("sass_tool/sass.dart.js", "f558f0ddc8031343d8351e61ca0b364fb6143679b17b85cbd9be04b5ed74965f")
          .put("sass_tool/node_modules/immutable/package.json", "662ad133db0b86e4a4f780f01dcd04d850e6ca54780f96b37b518316fc682abf")
          .put("sass_tool/node_modules/immutable/dist/immutable.js", "357518ba2cab55c9990e60550dadddb8c39108bfe44ace61809af254a34d5d54")
          .buildOrThrow();
  private static final Set<String> INLINE_MANY_VALUE_FLAGS = Set.of(
      "--cpus", "--jsx", "--jsx-import-source", "--jsx-pragma", "--jsx-pragma-frag",
      "--target", "--helpers-module", "--module", "--source-root", "--source-root-dir");
  private static final int MAX_CACHED_SPARSE_ACTIONS = 4;
  private static final int MAX_CACHED_SPARSE_KEY_PATHS = 512;
  private static final int MAX_CACHED_SPARSE_KEY_BYTES = 128 * 1024;
  private static final int MAX_SPARSE_READ_PATHS = 32768;
  private static final int MAX_SPARSE_READ_BYTES = 1024 * 1024;
  private static final long MAX_CACHED_SPARSE_TOTAL_BYTES = 3L * MAX_SPARSE_READ_BYTES;
  private static final Map<SparseAction, CachedSparseReads> sparseReadCache =
      new LinkedHashMap<>(MAX_CACHED_SPARSE_ACTIONS, 0.75f, true);
  private static long sparseReadCacheBytes;

  // WorkerKey equality tracks tool source locations, not the exact verified tool bytes.
  private record SparseAction(
      WorkerKey worker, HashCode workerFilesHash,
      Map<PathFragment, ToolBootstrapSnapshot.Tool> tools,
      Map<PathFragment, Integer> modes, List<String> arguments) {}

  private record CachedSparseReads(Set<PathFragment> paths, int bytes) {}

  private final Path workerBase;
  private final Path workerRoot;
  private final Path processWrapper;
  private final ClonePrivateToolProofStore.Receipt receipt;
  private final Path pidFile;
  private final Path policy;
  private final Object oldInputDisposalLock = new Object();

  @Nullable private DarwinCloneWorkerQuiescence.Identity child;
  @Nullable private Subprocess wrapper;
  @Nullable private WorkResponse pendingResponse;
  @Nullable private SandboxOutputs previousDirectOutputs;
  // Diagnostic only after recovery fails: never retry outside the host output lock.
  @Nullable private DarwinCloneWorkerInlineOutputs.PairPublication unresolvedPair;
  @Nullable private SandboxOutputs preparedOutputs;
  @Nullable private DarwinCloneWorkerIncrementalInputs.Manifest manifest;
  @Nullable private Future<?> oldInputDisposal;
  private boolean oldInputDisposalFinished;
  private boolean oldInputDisposalSucceeded;
  private boolean deleteBaseAfterOldInputDisposal;
  @Nullable private PathFragment scriptName;
  @Nullable private DarwinCloneWorkerMappedInputs.SplitInputs preparedSplit;
  @Nullable private Set<PathFragment> stagedSubset;
  private int activeSparseInputCount;
  @Nullable private Set<PathFragment> pendingReadHints;
  private Set<PathFragment> successfulReadHints = Set.of();
  @Nullable private List<String> successfulReadHintArguments;
  private boolean sparseTypecheck;
  private int pendingRequestId;
  private Set<String> mappedInputs = Set.of();
  private Set<String> regularInputs = Set.of();
  private Set<String> regularFiles = Set.of();
  private Set<String> virtualFlagFiles = Set.of();
  private Map<PathFragment, Path> flagSources = Map.of();
  private Map<PathFragment, byte[]> flagDigests = Map.of();
  private Map<PathFragment, byte[]> flagContents = Map.of();
  private boolean prepared;
  private boolean nativeSwc;
  private boolean nativeInlineMany;
  private boolean directOutputs;
  private boolean sassMany;
  private boolean sassPair;
  private boolean swcPair;
  private boolean launched;
  private boolean requestSent;
  private boolean activeSparseSubset;
  private boolean forceFullSparseStage;
  private boolean handoffUncertain;
  private boolean quarantine;
  private boolean destroyed;
  private volatile boolean teardownComplete;
  private boolean ownsPrivateTree;

  DarwinCloneSingleplexWorker(
      WorkerKey key,
      int id,
      Path workerBase,
      Path workerRoot,
      Path logFile,
      WorkerOptions options,
      Path processWrapper,
      ClonePrivateToolProofStore.Receipt receipt,
      @Nullable VirtualCgroupFactory cgroup) {
    super(key, id, workerRoot.getRelative("execroot/_main"), logFile, options, cgroup);
    this.workerBase = workerBase;
    this.workerRoot = workerRoot;
    this.processWrapper = processWrapper;
    this.receipt = receipt;
    this.pidFile = workerBase.getChild("child.pid");
    this.policy = workerRoot.getChild("worker.sb");
  }

  @Override
  public boolean isSandboxed() {
    return true;
  }

  @Override
  public void prepareExecution(
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<PathFragment> workerFiles,
      ImmutableMap<String, String> clientEnv)
      throws IOException {
    throw new IOException("Generic preparation cannot enter the clone-private worker");
  }

  /** Only the runner's exact mapped split may enter this preparation path. */
  @Override
  public synchronized void prepareClonePrivateExecution(
      DarwinCloneWorkerMappedInputs.SplitInputs split,
      SandboxOutputs outputs,
      ImmutableMap<String, String> clientEnv)
      throws IOException, InterruptedException, UserExecException {
    if (destroyed || quarantine || prepared || pendingResponse != null) {
      throw new IOException("Clone-private worker is busy or has been invalidated");
    }
    try {
      awaitOldInputDisposal();
    } catch (IOException | InterruptedException e) {
      quarantine = true;
      destroy();
      throw e;
    }
    try (var ignored = Profiler.instance().profile("clone-private worker validation")) {
      validate(split, outputs, clientEnv);
    }
    try {
      if (!launched) {
        createPrivateTree();
        try (var ignored = Profiler.instance().profile("clone-private initial tool stage")) {
          DarwinCloneWorkerTools.stageBeforeLaunch(
              true, workerBase, workerRoot, workerKey.getExecRoot(),
              workerKey.getClonePrivateTools(), receipt.proof(), receipt.selectionKey());
        }
        DarwinCloneWorkerIncrementalInputs.PreparedStage stage;
        try (var ignored = Profiler.instance().profile("clone-private initial input stage")) {
          Set<PathFragment> subset =
              sparseTypecheck ? predictedSparseSubsetForRequest(split) : null;
          try (var decision = Profiler.instance().profile(
              subset != null ? "clone-private initial sparse stage"
                  : "clone-private initial full stage")) {
            stage = subset != null
                ? DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
                    true, workerBase, workerRoot, workerKey.getExecRoot(), split.regular().inputs(),
                    split.regular().copyDigestsForStager(), split.regular().workspaceSources(), subset)
                : DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
                    true, workerBase, workerRoot, workerKey.getExecRoot(), split.regular().inputs(),
                    split.regular().copyDigestsForStager(), split.regular().workspaceSources());
          }
          activeSparseSubset = subset != null;
          stagedSubset = subset;
          activeSparseInputCount = subset == null ? 0 : subset.size();
        }
        forceFullSparseStage = false;
        publishAndDispose(null, stage);
        Path executable = executable();
        DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
            policy, workerRoot, workerKey.getExecRoot(), null,
            workerRoot.getChild("inputs"), workerRoot.getChild("tools"),
            workerRoot.getChild("out"), workerRoot.getChild("tmp"),
            workerRoot.getChild("logs"), workerRoot.getChild("execroot"),
            executable, workerRoot.getRelative("logs/stdout"), logFile,
            /* denyFork= */ true);
      } else {
        // The runner must issue the receipt only for an explicitly marked synchronous-inline
        // action. Its rule/adapter owns the logical fs.writeSync response contract; this class
        // confines physical effects even when an adapter returns stale or dishonest bytes.
        if (manifest == null || child == null || wrapper == null || !wrapper.isAlive()) {
          throw new IOException("Clone-private reuse has no live verified worker or input manifest");
        }
        try (var ignored = Profiler.instance().profile("clone-private worker stopped exchange")) {
          DarwinCloneWorkerQuiescence.withStoppedOrKillOnFailure(
            true, child,
            () -> {
              if (!wrapper.isAlive()) {
                throw new IOException("Clone-private wrapper exited before input exchange");
              }
              try {
                if (previousDirectOutputs == null) {
                  DarwinCloneWorkerOutputs.clearOut(workerRoot);
                } else {
                  DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, previousDirectOutputs);
                  previousDirectOutputs = null;
                }
                Set<PathFragment> subset =
                    sparseTypecheck ? predictedSparseSubsetForRequest(split) : null;
                if (subset != null) {
                  if (activeSparseSubset) {
                    if (shouldReplaceSparseStage(activeSparseInputCount, subset.size())) {
                      // A large shrink is cheaper to stage and swap than to unlink thousands of
                      // stale leaves and prune their directories in the stopped worker's tree.
                      try (var timing = Profiler.instance().profile(
                          "clone-private sparse replacement stage")) {
                        DarwinCloneWorkerIncrementalInputs.PreparedStage stage =
                            DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
                                true, workerBase, workerRoot, workerKey.getExecRoot(),
                                split.regular().inputs(), split.regular().copyDigestsForStager(),
                                split.regular().workspaceSources(), subset);
                        publishAndDispose(manifest, stage, /* deferDisposal= */ true);
                      }
                    } else {
                      try (var timing = Profiler.instance().profile(
                          "clone-private sparse incremental update")) {
                        manifest = DarwinCloneWorkerIncrementalInputs.updateStoppedSubsetWithTrustedDigests(
                            true, workerBase, workerRoot, workerKey.getExecRoot(), manifest,
                            split.regular().inputs(), split.regular().copyDigestsForStager(),
                            split.regular().workspaceSources(), subset);
                      }
                    }
                  } else {
                    DarwinCloneWorkerIncrementalInputs.PreparedStage stage;
                    try (var timing = Profiler.instance().profile("clone-private sparse first stage")) {
                      stage = DarwinCloneWorkerIncrementalInputs.stageSubsetWithTrustedDigests(
                          true, workerBase, workerRoot, workerKey.getExecRoot(),
                          split.regular().inputs(), split.regular().copyDigestsForStager(),
                          split.regular().workspaceSources(), subset);
                    }
                    publishAndDispose(manifest, stage);
                    activeSparseSubset = true;
                  }
                  stagedSubset = subset;
                  activeSparseInputCount = subset.size();
                } else {
                  try (var timing = Profiler.instance().profile("clone-private full reuse stage")) {
                    manifest = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigestsAndLinks(
                        true, workerBase, workerRoot, workerKey.getExecRoot(), manifest,
                        split.regular().inputs(), split.regular().copyDigestsForStager(),
                        split.regular().workspaceSources());
                  }
                  activeSparseSubset = false;
                  stagedSubset = null;
                  activeSparseInputCount = 0;
                }
                forceFullSparseStage = false;
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while exchanging stopped-worker inputs", e);
              }
              return null;
            });
        }
      }
      preparedOutputs = outputs;
      preparedSplit = split;
      Set<String> allowed = new HashSet<>();
      regularFiles = internalPaths(split.regular().inputs().getFiles().keySet());
      allowed.addAll(wirePaths(split.regular().inputs().getFiles().keySet()));
      allowed.addAll(wirePaths(split.regular().inputs().getSymlinks().keySet()));
      regularInputs = Set.copyOf(allowed);
      allowed.addAll(wirePaths(workerKey.getClonePrivateTools().tools().keySet()));
      mappedInputs = Set.copyOf(allowed);
      virtualFlagFiles = wirePaths(split.requestFlagFiles().getFiles().keySet());
      if (!split.hasCapturedFlagContents()) {
        throw new IOException("Clone-private request flags must be captured without host writes");
      }
      flagSources = Map.copyOf(split.requestFlagFiles().getFiles());
      flagContents = split.capturedFlagContents();
      Map<PathFragment, byte[]> expectedFlags = new HashMap<>();
      for (Map.Entry<VirtualActionInput, byte[]> entry :
          split.requestFlagFiles().getVirtualInputDigests().entrySet()) {
        expectedFlags.put(entry.getKey().getExecPath(), entry.getValue().clone());
      }
      if (!expectedFlags.keySet().equals(flagSources.keySet())) {
        throw new IOException("Incomplete clone-private request flag digests");
      }
      flagDigests = Map.copyOf(expectedFlags);
      prepared = true;
      if (!launched) {
        // SingleplexWorker initializes the bounded protobuf protocol; it stages no inputs here.
        super.prepareExecution(
            new SandboxInputs(Map.of(), Map.of(), Map.of()), outputs, Set.of(), clientEnv);
        launched = true;
      }
      requestSent = false;
    } catch (IOException | InterruptedException | UserExecException | RuntimeException | Error e) {
      quarantine |= handoffUncertain || child != null;
      try {
        destroy();
      } catch (RuntimeException cleanup) {
        e.addSuppressed(cleanup);
      }
      throw e;
    }
  }

  synchronized void enableSparseTypecheckForAction() throws IOException {
    ImmutableList<String> args = workerKey.getArgs();
    if (destroyed || quarantine || prepared || requestSent || pendingResponse != null
        || sparseTypecheck || sassPair || sassMany || swcPair || directOutputs
        || nativeSwcStartup(args)
        || nativeInlineManyStartup(args) || args.size() != 9
        || !safeMappedRequestPath(args.get(2))
        || !args.get(2).endsWith("_clone_worker.js")
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))) {
      throw new IOException("Sparse typecheck requires a direct Node clone adapter and manifest");
    }
    sparseTypecheck = true;
  }

  synchronized void forceFullStageForNextSparseTypecheckRequest() throws IOException {
    if (destroyed || quarantine || !sparseTypecheck || prepared || requestSent
        || pendingResponse != null) {
      throw new IOException("No pending sparse typecheck request to fully stage");
    }
    forceFullSparseStage = true;
  }

  static boolean shouldReplaceSparseStage(int currentSize, int nextSize) {
    return nextSize > 0 && currentSize - nextSize >= 4096 && nextSize * 4 <= currentSize;
  }

  @Nullable
  synchronized Set<PathFragment> predictedSparseSubsetForRequest(
      DarwinCloneWorkerMappedInputs.SplitInputs split) throws IOException {
    if (destroyed || quarantine || !sparseTypecheck || prepared || split == null) {
      throw new IOException("No pending sparse typecheck request to predict");
    }
    if (forceFullSparseStage) {
      return null;
    }
    Set<PathFragment> files = split.regular().inputs().getFiles().keySet();
    List<String> args = split.expandedArguments();
    return selectSparseSubsetForAction(files, args);
  }

  @Nullable
  Set<PathFragment> selectSparseSubsetForAction(Set<PathFragment> files, List<String> args) {
    String manifestArgument = workerKey.getArgs().get(5);
    if (launched && args.equals(successfulReadHintArguments)) {
      return selectSparseInputs(files, args, manifestArgument, successfulReadHints);
    }
    Set<PathFragment> cached = cachedSparseReads(args);
    return cached != null
        ? selectSparseInputs(files, args, manifestArgument, cached)
        : selectInitialSparseInputs(files, args, manifestArgument);
  }

  @Nullable
  private SparseAction sparseAction(List<String> args) {
    ToolBootstrapSnapshot snapshot = workerKey.getClonePrivateTools();
    if (snapshot == null || snapshot.tools().size() > MAX_CACHED_SPARSE_KEY_PATHS
        || workerKey.getWorkerFilesWithDigests().size() > MAX_CACHED_SPARSE_KEY_PATHS
        || args.size() > MAX_CACHED_SPARSE_KEY_PATHS) {
      return null;
    }
    long bytes = 0;
    for (String arg : args) {
      bytes += arg.getBytes(StandardCharsets.UTF_8).length;
    }
    for (String arg : workerKey.getArgs()) {
      bytes += arg.getBytes(StandardCharsets.UTF_8).length;
    }
    for (var env : workerKey.getEnv().entrySet()) {
      bytes += env.getKey().getBytes(StandardCharsets.UTF_8).length
          + env.getValue().getBytes(StandardCharsets.UTF_8).length;
    }
    for (var tool : snapshot.tools().entrySet()) {
      bytes += tool.getKey().getPathString().getBytes(StandardCharsets.UTF_8).length + 96;
      if (tool.getValue().source() != null) {
        bytes += tool.getValue().source().getPathString().getBytes(StandardCharsets.UTF_8).length;
      }
      if (tool.getValue().link() != null) {
        bytes += tool.getValue().link().getPathString().getBytes(StandardCharsets.UTF_8).length;
      }
    }
    for (var file : workerKey.getWorkerFilesWithDigests().entrySet()) {
      bytes += file.getKey().getPathString().getBytes(StandardCharsets.UTF_8).length
          + file.getValue().length;
    }
    bytes += workerKey.getExecRoot().getPathString().getBytes(StandardCharsets.UTF_8).length
        + workerKey.getClonePrivateTarget().toString().getBytes(StandardCharsets.UTF_8).length
        + workerKey.getClonePrivateCohort().getBytes(StandardCharsets.UTF_8).length
        + workerKey.getMnemonic().getBytes(StandardCharsets.UTF_8).length;
    if (bytes > MAX_CACHED_SPARSE_KEY_BYTES) {
      return null;
    }
    return new SparseAction(workerKey, workerKey.getWorkerFilesCombinedHash(),
        snapshot.tools(), snapshot.fileModes(), List.copyOf(args));
  }

  @Nullable
  private Set<PathFragment> cachedSparseReads(List<String> args) {
    SparseAction action = sparseAction(args);
    if (action == null) {
      return null;
    }
    synchronized (sparseReadCache) {
      CachedSparseReads cached = sparseReadCache.get(action);
      return cached == null ? null : cached.paths();
    }
  }

  void rememberValidatedSparseReads(
      List<String> args, WorkResponse response, Set<String> declaredFiles) throws IOException {
    Set<PathFragment> validated = validatedSparseReadHints(response, declaredFiles);
    successfulReadHints = retainSuccessfulSparseReads(null, validated);
    successfulReadHintArguments = List.copyOf(args);
    rememberSparseReads(args, validated);
  }

  private void rememberSparseReads(List<String> args, @Nullable Set<PathFragment> reads) {
    SparseAction action = sparseAction(args);
    if (action == null) {
      return;
    }
    synchronized (sparseReadCache) {
      if (reads == null || reads.isEmpty() || reads.size() > MAX_SPARSE_READ_PATHS) {
        return;
      }
      long bytes = 0;
      for (PathFragment read : reads) {
        bytes += read.getPathString().getBytes(StandardCharsets.UTF_8).length;
      }
      if (bytes > MAX_SPARSE_READ_BYTES) {
        return;
      }
      CachedSparseReads previous = sparseReadCache.remove(action);
      if (previous != null) {
        sparseReadCacheBytes -= previous.bytes();
      }
      sparseReadCache.put(action, new CachedSparseReads(Set.copyOf(reads), (int) bytes));
      sparseReadCacheBytes += bytes;
      while (sparseReadCache.size() > MAX_CACHED_SPARSE_ACTIONS
          || sparseReadCacheBytes > MAX_CACHED_SPARSE_TOTAL_BYTES) {
        var eldest = sparseReadCache.entrySet().iterator();
        sparseReadCacheBytes -= eldest.next().getValue().bytes();
        eldest.remove();
      }
    }
  }

  private static Set<String> internalPaths(Set<PathFragment> paths) {
    Set<String> names = new HashSet<>();
    paths.forEach(path -> names.add(path.getPathString()));
    return Set.copyOf(names);
  }

  static Set<String> wirePaths(Set<PathFragment> paths) {
    Set<String> names = new HashSet<>();
    paths.forEach(path -> names.add(StringEncoding.internalToUnicode(path.getPathString())));
    return Set.copyOf(names);
  }

  @Nullable
  synchronized Set<PathFragment> stagedSubsetForRequest() {
    return prepared && stagedSubset != null ? stagedSubset : null;
  }

  @Nullable
  static Set<PathFragment> selectSparseInputs(
      Set<PathFragment> files, List<String> args, String manifestArgument,
      Set<PathFragment> hints) {
    if (hints.isEmpty()) {
      return null;
    }
    PathFragment manifestPath = PathFragment.create(
        manifestArgument.substring("--manifest=".length()));
    if (!files.contains(manifestPath)) {
      return null;
    }
    Set<PathFragment> selected = new HashSet<>();
    for (PathFragment hint : hints) {
      if (files.contains(hint)) {
        selected.add(hint);
      }
    }
    selected.add(manifestPath);
    for (int i = 0; i < args.size(); i++) {
      String arg = args.get(i);
      String project = null;
      if (arg.equals("--project") && i + 1 < args.size()) {
        project = args.get(++i);
      } else if (arg.startsWith("--project=")) {
        project = arg.substring("--project=".length());
      }
      if (project != null && safeMappedRequestPath(project)) {
        PathFragment path = PathFragment.create(project);
        if (files.contains(path)) {
          selected.add(path);
        }
      }
    }
    return Set.copyOf(selected);
  }

  @Nullable
  static Set<PathFragment> selectInitialSparseInputs(
      Set<PathFragment> files, List<String> args, String manifestArgument) {
    Set<PathFragment> selected = new HashSet<>();
    for (PathFragment file : files) {
      String name = file.getPathString();
      if (name.endsWith(".ts") || name.endsWith(".tsx") || name.endsWith(".mts")
          || name.endsWith(".cts") || name.endsWith(".json")) {
        selected.add(file);
      }
    }
    // The same manifest/project checks used for later sparse stages apply on first launch.
    Set<PathFragment> withRequired = selectSparseInputs(files, args, manifestArgument, selected);
    return withRequired;
  }

  static Set<PathFragment> retainSuccessfulSparseReads(
      @Nullable Set<PathFragment> staged, @Nullable Set<PathFragment> readHints) {
    if (readHints != null && !readHints.isEmpty()) {
      return Set.copyOf(readHints);
    }
    return staged == null ? Set.of() : Set.copyOf(staged);
  }

  synchronized void retryFullStageAfterSparseMiss(
      int requestId, DarwinCloneWorkerMappedInputs.SplitInputs split, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    try {
      awaitOldInputDisposal();
      if (destroyed || quarantine || !prepared || !sparseTypecheck || stagedSubset == null
          || !requestSent || pendingResponse == null || pendingRequestId != requestId
          || !validSparseMiss(true, true, requestId, pendingResponse) || split != preparedSplit
          || !outputs.equals(preparedOutputs) || manifest == null || child == null
          || wrapper == null || !wrapper.isAlive()) {
        throw new IOException("No matching sparse miss to retry with full inputs");
      }
      DarwinCloneWorkerQuiescence.withStoppedOrKillOnFailure(
          true, child,
          () -> {
            if (!wrapper.isAlive()) {
              throw new IOException("Clone-private wrapper exited before full-stage retry");
            }
            try {
              DarwinCloneWorkerIncrementalInputs.PreparedStage stage =
                  DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
                      true, workerBase, workerRoot, workerKey.getExecRoot(),
                      split.regular().inputs(), split.regular().copyDigestsForStager(),
                      split.regular().workspaceSources());
              publishAndDispose(manifest, stage);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
              throw new IOException("Interrupted staging full retry inputs", e);
            }
            return null;
          });
      stagedSubset = null;
      activeSparseSubset = false;
      activeSparseInputCount = 0;
      pendingResponse = null;
      pendingReadHints = null;
      requestSent = false;
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      quarantine = true;
      destroy();
      throw e;
    }
  }

  private void publishAndDispose(
      @Nullable DarwinCloneWorkerIncrementalInputs.Manifest old,
      DarwinCloneWorkerIncrementalInputs.PreparedStage stage) throws IOException {
    publishAndDispose(old, stage, /* deferDisposal= */ false);
  }

  private void publishAndDispose(
      @Nullable DarwinCloneWorkerIncrementalInputs.Manifest old,
      DarwinCloneWorkerIncrementalInputs.PreparedStage stage, boolean deferDisposal)
      throws IOException {
    try {
      try (var ignored = Profiler.instance().profile("clone-private input swap")) {
        DarwinCloneWorkerIncrementalInputs.publishPrepared(
            true, workerBase, workerRoot, old, stage);
      }
      if (deferDisposal) {
        // The old sibling is outside the worker's readable tree. Cleanup failure invalidates
        // future reuse, not the response computed from the already authenticated active tree.
        synchronized (oldInputDisposalLock) {
          oldInputDisposalFinished = false;
          oldInputDisposalSucceeded = false;
          deleteBaseAfterOldInputDisposal = false;
        }
        FutureTask<Void> disposal = new FutureTask<>(() -> {
          try {
            DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage.stagedInputs());
            finishOldInputDisposal();
          } catch (IOException | RuntimeException | Error failure) {
            recordOldInputDisposalFailure(failure);
            throw failure;
          }
          return null;
        });
        try {
          OLD_INPUT_DISPOSER.execute(disposal);
          oldInputDisposal = disposal;
        } catch (RejectedExecutionException busy) {
          // The executor has no queue; preserve the original fail-closed synchronous path.
          disposal.run();
          oldInputDisposal = disposal;
          awaitOldInputDisposal();
        }
      } else {
        try (var ignored = Profiler.instance().profile("clone-private old input disposal")) {
          DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage.stagedInputs());
        }
      }
      manifest = stage.manifest();
    } catch (IOException | InterruptedException failure) {
      // An exchange may already have happened. Never resume or reuse after uncertain disposal.
      quarantine = true;
      if (failure instanceof InterruptedException) {
        Thread.currentThread().interrupt();
        throw new IOException("Interrupted disposing old clone-private worker inputs", failure);
      }
      throw (IOException) failure;
    }
  }

  private void awaitOldInputDisposal() throws IOException, InterruptedException {
    Future<?> pending = oldInputDisposal;
    if (pending == null) {
      return;
    }
    try {
      pending.get();
      oldInputDisposal = null;
    } catch (ExecutionException e) {
      throw new IOException("Old clone-private worker inputs could not be disposed", e);
    }
  }

  private void finishOldInputDisposal() throws IOException {
    boolean deleteBase;
    synchronized (oldInputDisposalLock) {
      oldInputDisposalFinished = true;
      oldInputDisposalSucceeded = true;
      deleteBase = deleteBaseAfterOldInputDisposal;
    }
    if (deleteBase) {
      deletePrivateTree();
    }
  }

  private void recordOldInputDisposalFailure(Throwable failure) {
    synchronized (oldInputDisposalLock) {
      oldInputDisposalFinished = true;
      oldInputDisposalSucceeded = false;
    }
    status.maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_IO_EXCEPTION);
    if (teardownComplete) {
      status.setKilled();
    }
    logger.atWarning().withCause(failure).log("Quarantining failed old-input disposal");
  }

  private void deletePrivateTree() throws IOException {
    if (!workerBase.exists(Symlinks.NOFOLLOW)) {
      return;
    }
    if (!physicalDirectory(workerBase)
        || (workerRoot.exists(Symlinks.NOFOLLOW) && !physicalDirectory(workerRoot))) {
      throw new IOException("Clone-private worker tree changed during teardown");
    }
    workerBase.deleteTree();
  }

  private void validate(
      DarwinCloneWorkerMappedInputs.SplitInputs split,
      SandboxOutputs outputs,
      ImmutableMap<String, String> clientEnv)
      throws IOException {
    if (OS.getCurrent() != OS.DARWIN || !workerKey.isClonePrivate()
        || workerKey.getClonePrivateTools() == null || receipt == null
        || receipt.proof() == null || receipt.selectionKey() == null
        || !receipt.proof().matchesExecRoot(workerKey.getExecRoot())
        || !receipt.proof().snapshot().sameManifest(workerKey.getClonePrivateTools())
        || !receipt.selectionKey().equals(receipt.proof().selectionKey())
        || split == null || outputs == null || clientEnv == null || cgroupFactory != null
        || !workerRoot.getParentDirectory().equals(workerBase)
        || !logFile.equals(workerRoot.getRelative("logs/stderr"))
        || workerKey.getArgs().isEmpty()
        || !split.tools().getFiles().keySet().stream()
            .allMatch(workerKey.getClonePrivateTools().tools()::containsKey)
        || !split.tools().getSymlinks().keySet().stream()
            .allMatch(workerKey.getClonePrivateTools().tools()::containsKey)
        || split.tools().getFiles().size() + split.tools().getSymlinks().size()
            != workerKey.getClonePrivateTools().tools().size()
        || !split.requestFlagFiles().getSymlinks().isEmpty()
        || (nativeInlineManyStartup(workerKey.getArgs()) || sassMany || directOutputs
            ? (outputs.files().isEmpty() && !(directOutputs && outputs.dirs().size() == 1))
                || outputs.files().size() > 256
            : outputs.files().size() != (sassPair || swcPair ? 2 : 1))
        || (!directOutputs && !outputs.dirs().isEmpty())) {
      // Cgroup containment has not been proven for the wrapper's sandbox-exec child.
      throw new IOException("Unsupported clone-private worker split, environment or output");
    }
    if (sparseTypecheck
        && (sassPair || sassMany || swcPair || directOutputs
            || nativeSwcStartup(workerKey.getArgs())
            || nativeInlineManyStartup(workerKey.getArgs())
            || outputs.files().size() != 1
            || !outputs.files().keySet().iterator().next().getPathString().endsWith(".typecheck.ok")
            || !workerKey.getArgs().get(2).endsWith("_clone_worker.js"))) {
      throw new IOException("Sparse typecheck requires one direct Node typecheck output");
    }
    if (directOutputs && !directOutputsStartup(workerKey, outputs)) {
      throw new IOException("Clone-private direct-output worker has unsupported startup or outputs");
    }
    if (sassMany ? !sassManyStartup(workerKey, outputs)
        : nativeInlineManyStartup(workerKey.getArgs())
        ? outputs.files().entrySet().stream().anyMatch(output ->
            !safeMappedRequestPath(output.getKey().getPathString())
                || !output.getKey().equals(output.getValue()))
        : sassPair ? !(sassPairStartup(workerKey, outputs)
            || sassProjectPairStartup(workerKey, outputs))
        : swcPair ? !(swcPairStartup(workerKey, outputs)
            || swcAddonPairStartup(workerKey, outputs))
            : outputs.files().entrySet().stream()
                .anyMatch(output -> !safeRelative(output.getKey())
                    || !output.getKey().equals(output.getValue()))) {
      throw new IOException("Clone-private worker requires verified direct inline outputs");
    }
    Set<String> inputPaths = new HashSet<>();
    split.regular().inputs().getFiles().keySet()
        .forEach(path -> inputPaths.add(path.getPathString()));
    split.regular().inputs().getSymlinks().keySet()
        .forEach(path -> inputPaths.add(path.getPathString()));
    split.requestFlagFiles().getFiles().keySet()
        .forEach(path -> inputPaths.add(path.getPathString()));
    if (!safePrivateOutputPaths(inputPaths, outputs, /* allowTree= */ directOutputs)) {
      throw new IOException("Clone-private outputs alias declared inputs or each other");
    }
    if (!".".equals(workerKey.getEnv().get("BAZEL_BINDIR"))
        || workerKey.getEnv().get("TMPDIR") == null
        || !workerKey.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      throw new IOException("Unverified clone-private worker startup environment");
    }
    ImmutableList<String> args = workerKey.getArgs();
    boolean nativeStartup = nativeSwcStartup(args);
    boolean inlineManyStartup = nativeInlineManyStartup(args);
    if (!nativeStartup && !inlineManyStartup) {
      if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
          || !args.get(3).equals("--imports")
          || (!args.get(4).equals("--cohort=" + workerKey.getClonePrivateTarget())
              && !args.get(4).equals(
                  "--cohort=" + workerKey.getClonePrivateTarget().getUnambiguousCanonicalForm()))
          || !args.get(5).startsWith("--manifest=")
          || !args.get(6).equals(directOutputs ? "--direct-outputs" : "--inline-output")
          || !args.get(7).equals("--private-input-root=../../inputs")
          || !args.get(8).equals("--persistent_worker")) {
        throw new IOException("Unsupported clone-private Node adapter startup arguments");
      }
      PathFragment script = PathFragment.create(args.get(2));
      PathFragment manifestPath = PathFragment.create(args.get(5).substring("--manifest=".length()));
      ToolBootstrapSnapshot.Tool declaredScript = workerKey.getClonePrivateTools().tools().get(script);
      if (!safeRelative(script) || declaredScript == null
          || (declaredScript.kind() != Kind.FILE && declaredScript.kind() != Kind.LINK)
          || !args.get(2).equals(script.getPathString())
          || !safeRelative(manifestPath)
          || !args.get(5).equals("--manifest=" + manifestPath.getPathString())
          || !split.regular().inputs().getFiles().containsKey(manifestPath)) {
        throw new IOException("Node script or manifest is not a direct declared input");
      }
      scriptName = script;
    }
    if (!processWrapper.asFragment().isAbsolute()
        || !processWrapper.isFile(Symlinks.NOFOLLOW)
        || !processWrapper.isExecutable()
        || !processWrapper.equals(processWrapper.resolveSymbolicLinks())
        || processWrapper.startsWith(workerBase)
        || processWrapper.startsWith(workerKey.getExecRoot())) {
      throw new IOException("Unsafe clone-private process wrapper");
    }
    String executableName = executablePath().getBaseName();
    if (nativeStartup ? !nativeSwcExecutableName(executableName)
        : inlineManyStartup ? !inlineManyExecutableName(executableName)
        : !executableName.equals("node")) {
      throw new IOException(nativeStartup
          ? "Clone-private native adapter requires the declared SWC executable"
          : inlineManyStartup
              ? "Clone-private inline multi-file adapter requires the declared transpiler"
              : "Clone-private adapter requires the declared Node executable");
    }
    nativeSwc = nativeStartup;
    nativeInlineMany = inlineManyStartup;
  }

  static boolean nativeInlineManyStartup(ImmutableList<String> args) {
    if (args == null || args.size() != 2 || !"--persistent_worker".equals(args.get(1))) {
      return false;
    }
    PathFragment executable = PathFragment.create(args.get(0));
    return safeRelative(executable) && args.get(0).equals(executable.getPathString())
        && inlineManyExecutableName(executable.getBaseName());
  }

  static boolean directOutputsStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || outputs == null || (outputs.files().isEmpty() && outputs.dirs().size() != 1)
        || outputs.files().size() > 256 || outputs.dirs().size() > 1
        || (!outputs.files().isEmpty() && !outputs.dirs().isEmpty())
        || !safePrivateOutputPaths(Set.of(), outputs, /* allowTree= */ true)) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    boolean nativeEsbuild = nativeEsbuildStartup(args);
    if (!nativeEsbuild && (args.size() != 9 || !args.get(0).endsWith("/node")
        || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || !args.get(6).equals("--direct-outputs")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")
        || !safeMappedRequestPath(args.get(0)) || !safeMappedRequestPath(args.get(2)))) {
      return false;
    }
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    PathFragment node = PathFragment.create(args.get(0));
    return directRegularTool(tools, node, true)
        && (nativeEsbuild || directRegularTool(tools, PathFragment.create(args.get(2)), false))
        && outputs.files().entrySet().stream().allMatch(entry ->
            entry.getKey().equals(entry.getValue())
                && safeMappedRequestPath(entry.getKey().getPathString()))
        && outputs.dirs().entrySet().stream().allMatch(entry ->
            entry.getKey().equals(entry.getValue())
                && safeMappedRequestPath(entry.getKey().getPathString()));
  }

  private static boolean inlineManyExecutableName(String name) {
    return name.equals("transpiler_bin") || name.equals("transpiler")
        || name.equals("esbuild_worker_bin");
  }

  static boolean nativeEsbuildStartup(ImmutableList<String> args) {
    return nativeInlineManyStartup(args)
        && PathFragment.create(args.get(0)).getBaseName().equals("esbuild_worker_bin");
  }

  static boolean nativeSwcStartup(ImmutableList<String> args) {
    if (args == null || args.size() != 3
        || !"--clone-private-inline".equals(args.get(1))
        || !"--persistent_worker".equals(args.get(2))) {
      return false;
    }
    PathFragment executable = PathFragment.create(args.get(0));
    return safeRelative(executable) && args.get(0).equals(executable.getPathString())
        && nativeSwcExecutableName(executable.getBaseName());
  }

  private static boolean nativeSwcExecutableName(String name) {
    return name.equals("swcx-worker") || name.equals("swc-darwin-arm64")
        || name.equals("swc-darwin-x64");
  }

  private PathFragment executablePath() throws IOException {
    String arg = workerKey.getArgs().get(0);
    PathFragment relative = PathFragment.create(arg);
    ToolBootstrapSnapshot.Tool tool = workerKey.getClonePrivateTools().tools().get(relative);
    if (!safeRelative(relative) || tool == null || tool.kind() != Kind.FILE
        || !arg.equals(relative.getPathString())) {
      throw new IOException("Worker executable is not a direct declared regular tool: " + arg);
    }
    return relative;
  }

  private Path executable() throws IOException {
    Path result = workerRoot.getChild("tools").getRelative(executablePath());
    if (!result.isFile(Symlinks.NOFOLLOW)
        || !result.equals(result.resolveSymbolicLinks()) || !result.isExecutable()) {
      throw new IOException("Clone-private worker executable is not a physical private file");
    }
    return result;
  }

  private static boolean safeRelative(PathFragment path) {
    return path != null && !path.isEmpty() && !path.isAbsolute()
        && !path.containsUplevelReferences() && !path.getPathString().contains("//");
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute() && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private void createPrivateTree() throws IOException {
    Path parent = workerBase.getParentDirectory();
    if (!physicalDirectory(parent) || workerBase.exists(Symlinks.NOFOLLOW)
        || workerBase.startsWith(workerKey.getExecRoot())
        || workerKey.getExecRoot().startsWith(workerBase)) {
      throw new IOException("Unsafe clone-private worker base");
    }
    Files.createDirectory(
        workerBase.getPathFile().toPath(),
        PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")));
    ownsPrivateTree = true;
    if (!physicalDirectory(workerBase)
        || (((Number) Files.getAttribute(
                    workerBase.getPathFile().toPath(), "unix:mode", LinkOption.NOFOLLOW_LINKS))
                .intValue() & 0777) != 0700) {
      throw new IOException("Clone-private worker base is not private");
    }
    workerRoot.createDirectory();
    for (String directory : new String[] {"inputs", "out", "tmp", "logs", "execroot"}) {
      workerRoot.getChild(directory).createDirectory();
    }
    workDir.createDirectory();
    if (!physicalDirectory(workerRoot) || !physicalDirectory(workDir)
        || pidFile.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Unsafe clone-private worker layout");
    }
  }

  @Override
  protected Subprocess createProcess(ImmutableMap<String, String> clientEnv)
      throws IOException {
    if (!prepared || wrapper != null || child != null || !physicalDirectory(workerBase)
        || pidFile.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Clone-private worker process cannot be launched");
    }
    ImmutableList.Builder<String> command = ImmutableList.builder();
    command.add(processWrapper.getPathString(), "--child_pid_file=" + pidFile.getPathString(),
        "--", "/usr/bin/sandbox-exec", "-f", policy.getPathString(),
        executable().getPathString());
    if (nativeSwc) {
      command.add("--clone-private-inline", "--persistent_worker");
    } else if (nativeInlineMany) {
      command.add("--private-input-root=../../inputs", "--persistent_worker");
    } else {
      Path privateScript = workerRoot.getChild("tools").getRelative(scriptName);
      Path resolvedScript = privateScript.resolveSymbolicLinks();
      if (!resolvedScript.startsWith(workerRoot.getChild("tools"))
          || !resolvedScript.isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Node adapter script does not resolve to a private tool");
      }
      command.add("--preserve-symlinks-main", privateScript.getPathString(),
          "--persistent_worker", "--imports",
          workerKey.getArgs().get(4), workerKey.getArgs().get(5),
          directOutputs ? "--direct-outputs" : "--inline-output",
          "--private-input-root=" + workerRoot.getChild("inputs").getPathString());
      if (directOutputs) {
        command.add("--private-output-root=" + workerRoot.getChild("out").getPathString());
      }
    }
    ImmutableList<String> args = command.build();
    SubprocessBuilder builder = createProcessBuilder(args, clientEnv);
    builder.setEnv(privateProcessEnv(workerRoot, sparseTypecheck));
    wrapper = builder.start();
    handoffUncertain = true;
    child = DarwinCloneWorkerProcessIdentity.captureSubprocess(
        true, workerBase.getPathFile().toPath(), pidFile.getPathFile().toPath(), wrapper);
    handoffUncertain = false;
    return wrapper;
  }

  static ImmutableMap<String, String> privateProcessEnv(Path workerRoot, boolean sparseTypecheck) {
    ImmutableMap.Builder<String, String> privateEnv = ImmutableMap.builder();
    privateEnv.put("TMPDIR", workerRoot.getChild("tmp").getPathString());
    privateEnv.put("HOME", workerRoot.getChild("tmp").getPathString());
    privateEnv.put("PATH", "/usr/bin:/bin");
    privateEnv.put("BAZEL_BINDIR", ".");
    if (sparseTypecheck) {
      privateEnv.put("CLONE_PRIVATE_TYPECHECK_SEMANTIC_CACHE", "1");
    }
    return privateEnv.buildOrThrow();
  }

  @Override
  void putRequest(WorkRequest request) throws IOException {
    synchronized (this) {
      if (!launched || destroyed || requestSent || request == null || request.getCancel()
          || !request.getSandboxDir().isEmpty()) {
        throw new IOException("Clone-private worker accepts only its first singleplex request");
      }
      if (sparseTypecheck) {
        if (!request.hasClonePrivateInputNamespace()
            || !request.getClonePrivateInputNamespace().getCollectReads()
            || request.getClonePrivateInputNamespace().getSparseStage() != (stagedSubset != null)) {
          throw new IOException("Sparse typecheck request has no matching read grant or stage");
        }
        List<String> staged = request.getClonePrivateInputNamespace().getStagedFilesList();
        Set<String> selected = new HashSet<>();
        if (stagedSubset != null) {
          stagedSubset.forEach(
              path -> selected.add(StringEncoding.internalToUnicode(path.getPathString())));
        }
        if (staged.size() != selected.size() || !selected.equals(new HashSet<>(staged))) {
          throw new IOException("Sparse typecheck request differs from the physical stage");
        }
      } else if (request.hasClonePrivateInputNamespace()
          && (request.getClonePrivateInputNamespace().getCollectReads()
              || request.getClonePrivateInputNamespace().getSparseStage()
              || request.getClonePrivateInputNamespace().getStagedFilesCount() != 0)) {
        throw new IOException("Unmarked clone-private request cannot use sparse inputs");
      }
      for (var input : request.getInputsList()) {
        if (!mappedInputs.contains(input.getPath())
            && !virtualFlagFiles.contains(input.getPath())) {
          throw new IOException("Worker request contains an undeclared private input");
        }
      }
      if (nativeSwc) {
        if (!(swcPair
            ? safeNativeSwcPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)
            : safeNativeSwcRequest(request.getArgumentsList(), regularInputs, preparedOutputs))) {
          throw new IOException("Unsafe clone-private native SWC request");
        }
      } else if (nativeInlineMany) {
        if (!(nativeEsbuildStartup(workerKey.getArgs())
            ? safeEsbuildRequest(request.getArgumentsList(), regularInputs, preparedOutputs)
            : safeInlineManyRequest(request.getArgumentsList(), regularInputs, preparedOutputs))) {
          throw new IOException("Unsafe clone-private inline multi-file request");
        }
      } else if (sassMany) {
        if (!safeSassManyRequest(request.getArgumentsList(), regularInputs, preparedOutputs)) {
          throw new IOException("Unsafe clone-private Sass multi-CSS request");
        }
      } else if (sassPair) {
        if (!(sassProjectPairStartup(workerKey, preparedOutputs)
            ? safeSassProjectPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)
            : safeSassPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs))) {
          throw new IOException("Unsafe clone-private Sass CSS/map request");
        }
      } else if (swcPair) {
        if (!safeSwcAddonPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)) {
          throw new IOException("Unsafe clone-private Node SWC JS/map request");
        }
      } else {
        if (!safeRequestArguments(request.getArgumentsList(), mappedInputs, preparedOutputs)) {
          throw new IOException("Unsafe clone-private worker request arguments");
        }
      }
      checkFlagFiles();
      requestSent = true;
    }
    super.putRequest(request);
  }

  static boolean safeEsbuildRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null) {
      return false;
    }
    boolean treeOutput = !outputs.dirs().isEmpty();
    int offset = treeOutput ? 1 : 0;
    if (args.size() < 3 + offset || args.size() > 5 + offset
        || args.stream().anyMatch(arg -> arg == null || arg.length() > 2048)
        || (treeOutput ? outputs.dirs().size() != 1 || !outputs.files().isEmpty()
            || !args.get(0).startsWith("--tree=")
            : outputs.files().size() < 2 || outputs.files().size() > 3)
        || !args.get(offset).startsWith("--entry=")
        || !args.get(offset + 1).startsWith("--js=")
        || !args.get(offset + 2).startsWith("--map=")) {
      return false;
    }
    int next = offset + 3;
    String metrics = null;
    if (next < args.size() && args.get(next).startsWith("--metrics=")) {
      metrics = args.get(next++).substring("--metrics=".length());
    }
    if (!treeOutput && next < args.size() && args.get(next).equals("--mode=stock")) {
      next++;
    }
    if (next != args.size() || (!treeOutput && outputs.files().size() != (metrics == null ? 2 : 3))) {
      return false;
    }
    String entry = args.get(offset).substring("--entry=".length());
    String js = args.get(offset + 1).substring("--js=".length());
    String map = args.get(offset + 2).substring("--map=".length());
    if (!regularInputs.contains(entry) || !safeMappedRequestPath(entry)
        || !safeMappedRequestPath(js) || !js.endsWith(".js")
        || !safeMappedRequestPath(map) || !map.equals(js + ".map")
        || regularInputs.contains(js) || regularInputs.contains(map)
        || (metrics != null && (!safeMappedRequestPath(metrics)
            || !metrics.equals(PathFragment.create(js).getParentDirectory()
                .getChild("metrics.json").getPathString())
            || regularInputs.contains(metrics)))) {
      return false;
    }
    if (treeOutput) {
      String tree = args.get(0).substring("--tree=".length());
      if (!safeMappedRequestPath(tree)) {
        return false;
      }
      PathFragment declared = PathFragment.create(tree);
      return outputs.dirs().get(declared) != null
          && declared.equals(outputs.dirs().get(declared))
          && safePrivateOutputPaths(regularInputs, outputs, /* allowTree= */ true)
          && js.startsWith(tree + "/");
    }
    Set<String> declared = new HashSet<>();
    for (var output : outputs.files().entrySet()) {
      if (!output.getKey().equals(output.getValue())) {
        return false;
      }
      declared.add(output.getKey().getPathString());
    }
    Set<String> expected = new HashSet<>(Set.of(js, map));
    if (metrics != null) {
      expected.add(metrics);
    }
    return declared.equals(expected);
  }

  static boolean safeInlineManyRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || outputs.files().isEmpty()
        || !outputs.dirs().isEmpty() || !safePrivateOutputPaths(regularInputs, outputs)) {
      return false;
    }
    Set<String> declared = new HashSet<>();
    for (var output : outputs.files().entrySet()) {
      String name = output.getKey().getPathString();
      if (!output.getKey().equals(output.getValue()) || !safeMappedRequestPath(name)
          || !declared.add(name)) {
        return false;
      }
    }
    boolean emitJs = false;
    boolean emitDts = false;
    boolean sourceMaps = false;
    boolean declarationMaps = false;
    int i = 0;
    for (; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || arg.length() > 2048) {
        return false;
      }
      if (arg.equals("--")) {
        i++;
        break;
      }
      if (!arg.startsWith("--")) {
        break;
      }
      if (arg.equals("--manifest") || arg.startsWith("--manifest=")
          || !safeRequestArgument(arg, regularInputs, outputs)) {
        return false;
      }
      if (arg.equals("--emit-js")) {
        emitJs = true;
      } else if (arg.equals("--emit-dts")) {
        emitDts = true;
      } else if (arg.equals("--source-maps")) {
        sourceMaps = true;
      } else if (arg.equals("--declaration-maps")) {
        declarationMaps = true;
      }
      if (INLINE_MANY_VALUE_FLAGS.contains(arg)) {
        if (++i == args.size()) {
          return false;
        }
        String value = args.get(i);
        if (value == null || value.isEmpty() || value.length() > 2048
            || value.indexOf('\0') >= 0 || value.indexOf('\n') >= 0
            || value.indexOf('\r') >= 0
            || (arg.equals("--source-root-dir")
                && !value.equals(".") && !safeMappedRequestPath(value))) {
          return false;
        }
      }
    }
    if (!emitJs && !emitDts) {
      return false;
    }
    int entryWidth = 1 + (emitJs ? 1 : 0) + (emitDts ? 1 : 0);
    int slot = 0;
    boolean source = false;
    Set<String> jsOutputs = new HashSet<>();
    Set<String> dtsOutputs = new HashSet<>();
    Set<String> emittedOutputs = new HashSet<>();
    for (; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || arg.length() > 2048) {
        return false;
      }
      if (slot == 0 ? !regularInputs.contains(arg) || !safeMappedRequestPath(arg)
          : arg.isEmpty()
              ? !emitDts || slot != entryWidth - 1
              : !declared.contains(arg) || !safeMappedRequestPath(arg)) {
        return false;
      }
      if (slot == 0) {
        source = true;
      } else if (!arg.isEmpty()) {
        Set<String> emitted = emitJs && slot == 1 ? jsOutputs : dtsOutputs;
        if (arg.endsWith(".map") || !emittedOutputs.add(arg)) {
          return false;
        }
        emitted.add(arg);
      }
      slot = (slot + 1) % entryWidth;
    }
    if (!source || slot != 0) {
      return false;
    }
    for (String output : declared) {
      if (output.endsWith(".map")) {
        String owner = output.substring(0, output.length() - ".map".length());
        if (!(sourceMaps && jsOutputs.contains(owner)
            || declarationMaps && dtsOutputs.contains(owner))) {
          return false;
        }
      } else if (!emittedOutputs.contains(output)) {
        return false;
      }
    }
    return (!sourceMaps || jsOutputs.stream().allMatch(js -> declared.contains(js + ".map")))
        && (!declarationMaps
            || dtsOutputs.stream().allMatch(dts -> declared.contains(dts + ".map")));
  }

  static boolean safePrivateOutputPaths(Set<String> inputs, SandboxOutputs outputs) {
    return safePrivateOutputPaths(inputs, outputs, /* allowTree= */ false);
  }

  private static boolean safePrivateOutputPaths(
      Set<String> inputs, SandboxOutputs outputs, boolean allowTree) {
    if (inputs == null || outputs == null || (!allowTree && !outputs.dirs().isEmpty())) {
      return false;
    }
    Set<String> foldedOutputs = new HashSet<>();
    Set<PathFragment> outputPaths = new HashSet<>(outputs.files().keySet());
    if (allowTree) {
      outputPaths.addAll(outputs.dirs().keySet());
    }
    for (PathFragment output : outputPaths) {
      String folded = foldedPrivatePath(output.getPathString());
      if (folded == null) {
        return false;
      }
      for (String other : foldedOutputs) {
        if (folded.equals(other) || folded.startsWith(other + "/")
            || other.startsWith(folded + "/")) {
          return false;
        }
      }
      foldedOutputs.add(folded);
    }
    for (String input : inputs) {
      String folded = foldedPrivatePath(input);
      if (folded == null) {
        return false;
      }
      for (String output : foldedOutputs) {
        if (folded.equals(output) || folded.startsWith(output + "/")
            || output.startsWith(folded + "/")) {
          return false;
        }
      }
    }
    return true;
  }

  @Nullable
  private static String foldedPrivatePath(String path) {
    if (path == null) {
      return null;
    }
    String platform = StringEncoding.internalToPlatform(path);
    if (!path.equals(StringEncoding.platformToInternal(platform))) {
      return null;
    }
    // APFS may fold both case and Unicode normalization when resolving a path.
    return Normalizer.normalize(platform, Normalizer.Form.NFD)
        .toUpperCase(Locale.ROOT).toLowerCase(Locale.ROOT);
  }

  private void checkFlagFiles() throws IOException {
    if (!flagSources.keySet().equals(flagContents.keySet())) {
      throw new IOException("Incomplete captured clone-private request flags");
    }
    for (Map.Entry<PathFragment, Path> entry : flagSources.entrySet()) {
      Path source = entry.getValue();
      byte[] expected = flagDigests.get(entry.getKey());
      byte[] bytes = flagContents.get(entry.getKey());
      if (source == null || expected == null || expected.length != 32
          || bytes == null || bytes.length > (1 << 20)
          || !source.equals(workerKey.getExecRoot().getRelative(entry.getKey()))) {
        throw new IOException("Unsafe clone-private virtual request flag file");
      }
      if (!MessageDigest.isEqual(sha256(bytes), expected)) {
        throw new IOException("Clone-private request flag bytes changed after validation");
      }
    }
  }

  private static byte[] sha256(byte[] bytes) throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256").digest(bytes);
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is unavailable", e);
    }
  }

  static boolean safeNativeSwcRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    return safeNativeSwcRequest(args, regularInputs, outputs, false);
  }

  static boolean safeNativeSwcPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    return safeNativeSwcRequest(args, regularInputs, outputs, true);
  }

  private static boolean safeNativeSwcRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs,
      boolean pair) {
    if (args == null || args.isEmpty() || !"compile".equals(args.get(0))
        || regularInputs == null || outputs == null || !outputs.dirs().isEmpty()
        || (pair ? !swcPairOutputs(outputs) : outputs.files().size() != 1)) {
      return false;
    }
    String output = pair
        ? outputs.files().keySet().stream()
            .filter(path -> path.getPathString().endsWith(".js"))
            .findFirst().orElseThrow().getPathString()
        : outputs.files().keySet().iterator().next().getPathString();
    String source = null;
    String sourceFileName = null;
    String config = null;
    boolean outputSeen = false;
    boolean configSeen = false;
    boolean mapsSeen = false;
    for (int i = 1; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || "compile".equals(arg) || arg.length() > 2048
          || (!(pair && arg.startsWith("--source-file-name="))
              && !safeRequestArgument(arg, regularInputs, outputs))) {
        return false;
      }
      if (arg.equals("--out-file=" + output) && !outputSeen) {
        outputSeen = true;
      } else if (arg.startsWith("--config-file=") && !configSeen
          && regularInputs.contains(arg.substring("--config-file=".length()))) {
        configSeen = true;
        config = arg.substring("--config-file=".length());
      } else if (arg.equals("--source-maps=" + pair) && !mapsSeen) {
        mapsSeen = true;
      } else if (pair && arg.startsWith("--source-file-name=") && sourceFileName == null) {
        sourceFileName = arg.substring("--source-file-name=".length());
      } else if (!arg.startsWith("--") && regularInputs.contains(arg) && source == null) {
        source = arg;
      } else {
        return false;
      }
    }
    return source != null && outputSeen && configSeen && mapsSeen
        && (!pair || (!source.equals(config)
            && sourceFileNameFor(output, source).equals(sourceFileName)
            && args.equals(List.of("compile", "--config-file=" + config,
                "--source-maps=true", "--source-file-name=" + sourceFileName,
                "--out-file=" + output, source))));
  }

  private static String sourceFileNameFor(String output, String source) {
    PathFragment outputPath = PathFragment.create(output);
    PathFragment input = PathFragment.create(source);
    if (outputPath.segmentCount() > 3
        && outputPath.getSegment(0).equals("bazel-out")
        && outputPath.getSegment(2).equals("bin")) {
      if (input.segmentCount() > 3
          && input.subFragment(0, 3).equals(outputPath.subFragment(0, 3))) {
        input = input.subFragment(3, input.segmentCount());
      }
      outputPath = outputPath.subFragment(3, outputPath.segmentCount());
    }
    PathFragment parent = outputPath.getParentDirectory();
    int common = 0;
    while (common < parent.segmentCount() && common < input.segmentCount()
        && parent.getSegment(common).equals(input.getSegment(common))) {
      common++;
    }
    StringBuilder relative = new StringBuilder();
    for (int i = common; i < parent.segmentCount(); i++) {
      relative.append("../");
    }
    relative.append(input.subFragment(common, input.segmentCount()).getPathString());
    return relative.toString();
  }

  private static boolean swcPairOutputs(SandboxOutputs outputs) {
    if (outputs.files().size() != 2 || !outputs.dirs().isEmpty()) {
      return false;
    }
    for (PathFragment js : outputs.files().keySet()) {
      String path = js.getPathString();
      if (path.endsWith(".js") && safeMappedRequestPath(path)
          && js.equals(outputs.files().get(js))) {
        PathFragment map = PathFragment.create(path + ".map");
        return map.equals(outputs.files().get(map));
      }
    }
    return false;
  }

  static boolean swcAddonPairStartup(WorkerKey key, SandboxOutputs outputs) {
    return outputs != null && swcPairOutputs(outputs) && swcAddonStartup(key);
  }

  static boolean swcAddonStartup(WorkerKey key) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    PathFragment node = PathFragment.create(args.get(0));
    PathFragment script = PathFragment.create(args.get(2));
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    String nodeName = node.getPathString();
    if (!nodeName.matches(
        "bazel-out/[A-Za-z0-9_+.-]+-exec/bin/(?:[A-Za-z0-9_+.-]+/)*"
            + "[A-Za-z0-9_+.-]+_worker_tools/bin/node")) {
      return false;
    }
    String toolRoot = nodeName.substring(0, nodeName.length() - "/bin/node".length());
    return script.getPathString().equals(toolRoot + "/worker.js")
        && safeMappedRequestPath(args.get(0)) && safeMappedRequestPath(args.get(2))
        && directRegularTool(tools, node, true) && directRegularTool(tools, script, false);
  }

  private static boolean directRegularTool(
      ToolBootstrapSnapshot tools, PathFragment path, boolean executable) {
    ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
    Integer mode = tools.fileModes().get(path);
    return tool != null && tool.kind() == Kind.FILE && path.equals(tool.source())
        && mode != null && (mode & 0170000) == 0100000
        && (!executable || (mode & 0111) != 0);
  }

  /** An owner-scoped Sass adapter may return bounded CSS files, but no maps or directories. */
  static boolean sassManyStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || outputs == null || outputs.files().isEmpty() || outputs.files().size() > 256
        || !outputs.dirs().isEmpty() || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    String nodeName = args.get(0);
    if (!nodeName.matches(
        "bazel-out/[A-Za-z0-9_+.-]+-exec/bin/(?:[A-Za-z0-9_+.-]+/)*"
            + "[A-Za-z0-9_+.-]+_sass_worker_tools/bin/node")) {
      return false;
    }
    String toolRoot = nodeName.substring(0, nodeName.length() - "/bin/node".length());
    String ownerPackage = key.getClonePrivateTarget().getPackageFragment().getPathString();
    String ownerName = key.getClonePrivateTarget().getName();
    String execPrefix = nodeName.substring(0, nodeName.indexOf("/bin/") + 5);
    if (!ownerName.matches("[A-Za-z0-9_+.-]+")
        || !toolRoot.equals(execPrefix + (ownerPackage.isEmpty() ? "" : ownerPackage + "/")
            + ownerName + "_sass_worker_tools")
        || !args.get(2).equals(toolRoot + "/worker.js")) {
      return false;
    }
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    Set<String> expected = Set.of(
        toolRoot + "/bin/node", toolRoot + "/worker.js", toolRoot + "/sass/sass.dart.js");
    Set<String> actual = tools.tools().keySet().stream().map(PathFragment::getPathString)
        .collect(java.util.stream.Collectors.toSet());
    if (!expected.equals(actual) || !tools.tools().keySet().stream().allMatch(path ->
        safeMappedRequestPath(path.getPathString())
            && directRegularTool(tools, path, path.getPathString().equals(nodeName)))) {
      return false;
    }
    String ownerPrefix = (ownerPackage.isEmpty() ? "" : ownerPackage + "/") + ownerName + "/";
    String outputBinPrefix = null;
    for (var output : outputs.files().entrySet()) {
      String path = output.getKey().getPathString();
      if (!output.getKey().equals(output.getValue()) || !safeMappedRequestPath(path)
          || !path.matches("bazel-out/[A-Za-z0-9_+.-]+/bin/"
              + java.util.regex.Pattern.quote(ownerPrefix) + "[A-Za-z0-9_+.-]+\\.css")) {
        return false;
      }
      String binPrefix = path.substring(0, path.indexOf("/bin/") + 5);
      if (binPrefix.substring("bazel-out/".length()).contains("-exec")
          || (outputBinPrefix != null && !outputBinPrefix.equals(binPrefix))) {
        return false;
      }
      outputBinPrefix = binPrefix;
    }
    return true;
  }

  static boolean safeSassManyRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || outputs.files().isEmpty()
        || args.size() != 2 * outputs.files().size() || !outputs.dirs().isEmpty()) {
      return false;
    }
    Set<PathFragment> seenOutputs = new HashSet<>();
    Set<String> seenSources = new HashSet<>();
    for (int i = 0; i < args.size(); i += 2) {
      String input = args.get(i);
      String output = args.get(i + 1);
      if (input == null || output == null || input.length() > 2048 || output.length() > 2048
          || !input.startsWith("--input=") || !output.startsWith("--output=")) {
        return false;
      }
      String source = input.substring("--input=".length());
      String destination = output.substring("--output=".length());
      if (!safeMappedRequestPath(source) || !regularInputs.contains(source)
          || !(source.endsWith(".scss") || source.endsWith(".sass"))
          || !seenSources.add(source) || !safeMappedRequestPath(destination)) {
        return false;
      }
      PathFragment path = PathFragment.create(destination);
      int suffix = source.endsWith(".scss") ? ".scss".length() : ".sass".length();
      String basename = PathFragment.create(source).getBaseName();
      if (!path.equals(outputs.files().get(path)) || !seenOutputs.add(path)
          || !path.getBaseName().equals(basename.substring(0, basename.length() - suffix) + ".css")) {
        return false;
      }
    }
    return seenOutputs.equals(outputs.files().keySet());
  }

  /** A structural grant: workspace-provided Sass tools remain responsible for CSS semantics. */
  static boolean sassProjectPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || outputs == null || outputs.files().size() != 2 || !outputs.dirs().isEmpty()
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    String nodeName = args.get(0);
    if (!nodeName.matches(
        "bazel-out/[A-Za-z0-9_+.-]+-exec/bin/(?:[A-Za-z0-9_+.-]+/)*"
            + "[A-Za-z0-9_+.-]+_sass_worker_tools/bin/node")) {
      return false;
    }
    String toolRoot = nodeName.substring(0, nodeName.length() - "/bin/node".length());
    String ownerPackage = key.getClonePrivateTarget().getPackageFragment().getPathString();
    String ownerName = key.getClonePrivateTarget().getName();
    String execPrefix = nodeName.substring(0, nodeName.indexOf("/bin/") + 5);
    if (!ownerName.matches("[A-Za-z0-9_+.-]+")
        || !toolRoot.equals(execPrefix + (ownerPackage.isEmpty() ? "" : ownerPackage + "/")
            + ownerName + "_sass_worker_tools")) {
      return false;
    }
    if (!safeMappedRequestPath(args.get(2))) {
      return false;
    }
    PathFragment node = PathFragment.create(nodeName);
    PathFragment script = PathFragment.create(args.get(2));
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    Set<String> legacyTools = Set.of(
        toolRoot + "/bin/node", toolRoot + "/worker.js", toolRoot + "/sass/sass.dart.js");
    Set<String> modernTools = Set.of(
        toolRoot + "/bin/node", toolRoot + "/worker.js", toolRoot + "/sass/sass.dart.js",
        toolRoot + "/sass/sass.node.js",
        toolRoot + "/node_modules/immutable/package.json",
        toolRoot + "/node_modules/immutable/dist/immutable.js");
    Set<String> names = tools.tools().keySet().stream().map(PathFragment::getPathString)
        .collect(java.util.stream.Collectors.toSet());
    if (!args.get(2).equals(toolRoot + "/worker.js")
        || !directRegularTool(tools, node, true)
        || !directRegularTool(tools, script, false)
        || !(names.equals(legacyTools) || names.equals(modernTools))
        || !tools.tools().keySet().stream().allMatch(path ->
            safeMappedRequestPath(path.getPathString())
                && directRegularTool(tools, path, path.equals(node)))) {
      return false;
    }
    for (PathFragment css : outputs.files().keySet()) {
      String path = css.getPathString();
      if (!safeMappedRequestPath(path)
          || !path.matches(
              "bazel-out/[A-Za-z0-9_+.-]+/bin/(?:[A-Za-z0-9_+.-]+/)*"
                  + "[A-Za-z0-9_+.-]+\\.css")) {
        continue;
      }
      String prefix = path.substring(0, path.indexOf("/bin/") + 5);
      if (!path.startsWith(prefix + (ownerPackage.isEmpty() ? "" : ownerPackage + "/"))) {
        continue;
      }
      PathFragment map = PathFragment.create(path + ".map");
      return css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map));
    }
    return false;
  }

  static boolean safeSassProjectPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || args.size() < 5 || regularInputs == null || outputs == null
        || outputs.files().size() != 2 || args.subList(0, 5).stream().anyMatch(a -> a == null)) {
      return false;
    }
    String source = args.get(0).startsWith("--input=") ? args.get(0).substring(8) : "";
    String output = args.get(1).startsWith("--output=") ? args.get(1).substring(9) : "";
    if (!safeMappedRequestPath(source) || !regularInputs.contains(source)
        || !(source.endsWith(".scss") || source.endsWith(".sass"))
        || !safeMappedRequestPath(output) || !output.endsWith(".css")
        || args.get(0).length() > 2048 || args.get(1).length() > 2048
        || !PathFragment.create(output).equals(
            outputs.files().get(PathFragment.create(output)))
        || !PathFragment.create(output + ".map")
            .equals(outputs.files().get(PathFragment.create(output + ".map")))
        || !(args.get(2).equals("--style=compressed") || args.get(2).equals("--style=expanded"))
        || !args.get(3).equals("--source-map=true")
        || !(args.get(4).equals("--embed-sources=true")
            || args.get(4).equals("--embed-sources=false"))) {
      return false;
    }
    Set<String> imports = new HashSet<>();
    for (int i = 5; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || !arg.startsWith("--import=") || arg.length() > 2048) {
        return false;
      }
      String imported = arg.substring("--import=".length());
      if (!safeMappedRequestPath(imported) || !regularInputs.contains(imported)
          || !imports.add(imported) || imported.equals(source)) {
        return false;
      }
    }
    return true;
  }

  static boolean safeSwcAddonPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || !swcPairOutputs(outputs)
        || args.size() < 4 || args.get(0) == null || args.get(1) == null
        || args.get(2) == null || args.get(3) == null) {
      return false;
    }
    String source = args.get(0).startsWith("--src=") ? args.get(0).substring(6) : "";
    String output = outputs.files().keySet().stream()
        .filter(path -> path.getPathString().endsWith(".js"))
        .findFirst().orElseThrow().getPathString();
    if (!regularInputs.contains(source) || !safeMappedRequestPath(source)
        || args.get(0).length() > 2048 || args.get(1).length() > 2048
        || !args.get(1).equals("--out-file=" + output)
        || !args.get(2).equals("--source-maps=true")) {
      return false;
    }
    // This is a logical map spelling, not a path used for file access.
    String logicalSource = sourceFileNameFor(output, source);
    if (args.get(3).length() > 2048
        || !args.get(3).equals("--source-file-name=" + logicalSource)) {
      return false;
    }
    Set<String> seen = new HashSet<>();
    for (int i = 4; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || !arg.startsWith("--import=")) {
        return false;
      }
      String imported = arg.substring("--import=".length());
      if (!safeMappedRequestPath(imported) || !regularInputs.contains(imported)
          || !seen.add(imported) || arg.length() > 2048) {
        return false;
      }
    }
    return true;
  }

  static boolean swcPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || !nativeSwcStartup(key.getArgs()) || outputs == null || !swcPairOutputs(outputs)
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    PathFragment executable = PathFragment.create(key.getArgs().get(0));
    ToolBootstrapSnapshot.Tool tool = key.getClonePrivateTools().tools().get(executable);
    Integer mode = key.getClonePrivateTools().fileModes().get(executable);
    return tool != null && tool.kind() == Kind.FILE && executable.equals(tool.source())
        && mode != null && (mode & 0170000) == 0100000 && (mode & 0111) != 0;
  }

  /** Only the fixed generated fixture toolchain is permitted to return a second inline file. */
  static boolean sassPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || outputs == null || key.getClonePrivateTools() == null
        || !outputs.dirs().isEmpty() || outputs.files().size() != 2
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (sass119PairStartup(key, outputs, args)) {
      return true;
    }
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || !(args.get(4).equals("--cohort=//:worker")
            || args.get(4).equals("--cohort=@@//:worker"))
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).equals("--manifest=fixture.json")
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    if (!args.get(0).matches("bazel-out/[A-Za-z0-9_+.-]+-exec/bin/node")
        || !args.get(2).matches("bazel-out/[A-Za-z0-9_+.-]+/bin/worker_tool\\.js")) {
      return false;
    }
    String execPrefix = args.get(0).substring(0, args.get(0).length() - "node".length());
    String targetPrefix =
        args.get(2).substring(0, args.get(2).length() - "worker_tool.js".length());
    if (execPrefix.equals(targetPrefix) || targetPrefix.matches("bazel-out/[^/]+-exec/bin/")) {
      return false;
    }
    Set<String> names = Set.of(
        execPrefix + "node", targetPrefix + "worker_tool.js",
        targetPrefix + "sass_tool/sass.node.js",
        targetPrefix + "sass_tool/sass.dart.js",
        targetPrefix + "sass_tool/node_modules/immutable/package.json",
        targetPrefix + "sass_tool/node_modules/immutable/dist/immutable.js");
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    if (tools.tools().size() != names.size() || tools.fileModes().size() != names.size()
        || !tools.tools().keySet().stream().map(PathFragment::getPathString).collect(
            java.util.stream.Collectors.toSet()).equals(names)) {
      return false;
    }
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
      Integer mode = tools.fileModes().get(path);
      String relativeName = name.substring(name.indexOf("/bin/") + "/bin/".length());
      String expectedHash = TRUSTED_SASS_FIXTURE_SHA256.get(relativeName);
      if (tool == null || tool.kind() != Kind.FILE || !path.equals(tool.source())
          || mode == null || (mode & 0170000) != 0100000
          || expectedHash == null
          || !tool.digest().equals(ByteString.copyFrom(HashCode.fromString(expectedHash).asBytes()))
          || (name.equals(execPrefix + "node") && (mode & 0111) == 0)) {
        return false;
      }
    }
    for (String kind : List.of("selector", "import")) {
      if (hasSassPairOutput(targetPrefix, kind, outputs)) {
        return true;
      }
    }
    for (int i = 0; i < 40; i++) {
      if (hasSassPairOutput(targetPrefix, indexedSassKind(i), outputs)) {
        return true;
      }
    }
    return false;
  }

  private static boolean sass119PairStartup(
      WorkerKey key, SandboxOutputs outputs, ImmutableList<String> args) {
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || !(args.get(4).equals("--cohort=//:sass_project_owner")
            || args.get(4).equals("--cohort=@@//:sass_project_owner"))
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).equals("--manifest=manifest_unregistered.json")
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")
        || !args.get(0).matches("bazel-out/[A-Za-z0-9_+.-]+-exec/bin/node")
        || !args.get(2).matches(
            "bazel-out/[A-Za-z0-9_+.-]+/bin/private_worker_adapter\\.js")) {
      return false;
    }
    String targetPrefix = args.get(2).substring(
        0, args.get(2).length() - "private_worker_adapter.js".length());
    Set<String> names = Set.of(args.get(0), args.get(2),
        targetPrefix + "sass_tool/sass.dart.js");
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    if (tools.tools().size() != names.size() || tools.fileModes().size() != names.size()
        || !tools.tools().keySet().stream().map(PathFragment::getPathString).collect(
            java.util.stream.Collectors.toSet()).equals(names)) {
      return false;
    }
    Map<String, String> reviewed = Map.of(
        args.get(0), TRUSTED_SASS_FIXTURE_SHA256.get("node"),
        args.get(2), "8c47c4ce698f847576cdee5ec92afa4b63f7ccdfb5e4d873823b56c28a8722fb",
        targetPrefix + "sass_tool/sass.dart.js",
            "43723c8e15d2f7b0fa3df4b83cf08a7ae4aa3107d5e8b1062909ff1d6508bda5");
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
      Integer mode = tools.fileModes().get(path);
      if (tool == null || tool.kind() != Kind.FILE || !path.equals(tool.source())
          || mode == null || (mode & 0170000) != 0100000
          || (name.equals(args.get(0)) && (mode & 0111) == 0)
          || !tool.digest().equals(ByteString.copyFrom(
              HashCode.fromString(reviewed.get(name)).asBytes()))) {
        return false;
      }
    }
    for (int i = 1; i <= 40; i++) {
      PathFragment css = PathFragment.create(targetPrefix + "input" + i + ".css");
      PathFragment map = PathFragment.create(css.getPathString() + ".map");
      if (css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map))) {
        return true;
      }
    }
    return false;
  }

  private static String indexedSassKind(int index) {
    return "entry_" + (index < 10 ? "00" : "0") + index;
  }

  private static boolean hasSassPairOutput(
      String targetPrefix, String kind, SandboxOutputs outputs) {
    PathFragment css = PathFragment.create(targetPrefix + "worker/" + kind + ".css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    return css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map));
  }

  static boolean safeSassPairRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || outputs.files().size() != 2) {
      return false;
    }
    PathFragment css = outputs.files().keySet().stream()
        .filter(path -> path.getPathString().endsWith(".css"))
        .findFirst().orElse(null);
    if (css == null) {
      return false;
    }
    if (safeSass119PairRequest(args, regularInputs, outputs, css)) {
      return true;
    }
    String output = "--output=" + css.getPathString();
    String flags = css.getPathString().substring(0, css.getPathString().length() - 4) + ".flags";
    if (css.getPathString().endsWith("/selector.css")) {
      return args.equals(List.of("--input=inputs/selector.scss", output))
          && regularInputs.equals(Set.of("fixture.json", "inputs/selector.scss", flags));
    }
    if (css.getPathString().endsWith("/import.css")) {
      return args.equals(List.of("--input=inputs/entry.scss",
              "--include=inputs/includes/_palette.scss", output))
          && regularInputs.equals(Set.of(
              "fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss", flags));
    }
    for (int i = 0; i < 40; i++) {
      String kind = indexedSassKind(i);
      if (!css.getPathString().matches(
          "bazel-out/[A-Za-z0-9_+.-]+/bin/worker/" + kind + "\\.css")) {
        continue;
      }
      PathFragment map = PathFragment.create(css.getPathString() + ".map");
      return outputs.dirs().isEmpty() && css.equals(outputs.files().get(css))
          && map.equals(outputs.files().get(map))
          && args.equals(List.of("--input=inputs/" + kind + ".scss",
              "--include=inputs/includes/_palette.scss", output))
          && regularInputs.equals(Set.of("fixture.json", "inputs/" + kind + ".scss",
              "inputs/includes/_palette.scss", flags));
    }
    return false;
  }

  private static boolean safeSass119PairRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs, PathFragment css) {
    String path = css.getPathString();
    java.util.regex.Matcher match = java.util.regex.Pattern.compile(
        "bazel-out/([A-Za-z0-9_+.-]+)/bin/input([1-9]|[1-3][0-9]|40)\\.css")
        .matcher(path);
    if (!match.matches() || match.group(1).equals(".") || match.group(1).equals("..")) {
      return false;
    }
    String number = match.group(2);
    String bindir = "bazel-out/" + match.group(1) + "/bin";
    boolean include = number.equals("19");
    List<String> prefixes = List.of(".", bindir, bindir);
    ImmutableList.Builder<String> expectedArgs = ImmutableList.builder();
    expectedArgs.add("--input=input" + number + ".scss", "--output=" + path,
        "--style=compressed", "--source-map=true", "--embed-sources=false");
    for (String prefix : prefixes) {
      expectedArgs.add("--load-path=" + prefix + "/");
      if (include) {
        expectedArgs.add("--load-path=" + prefix + "/includes");
      }
    }
    PathFragment map = PathFragment.create(path + ".map");
    return outputs.dirs().isEmpty() && css.equals(outputs.files().get(css))
        && map.equals(outputs.files().get(map)) && args.equals(expectedArgs.build())
        && regularInputs.equals(include
            ? Set.of("input" + number + ".scss", "includes/_palette.scss",
                "manifest_unregistered.json",
                bindir + "/sass_project_owner.requests/bin" + number + ".flags")
            : Set.of("input" + number + ".scss", "manifest_unregistered.json",
                bindir + "/sass_project_owner.requests/bin" + number + ".flags"));
  }

  synchronized void enableSassPairForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || sassMany
        || swcPair || directOutputs
        || sparseTypecheck) {
      throw new IOException("Clone-private Sass pair worker is busy");
    }
    sassPair = true;
  }

  synchronized void enableSassManyForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || sassMany
        || swcPair || directOutputs || sparseTypecheck) {
      throw new IOException("Clone-private Sass multi-CSS worker is busy");
    }
    sassMany = true;
  }

  synchronized void enableDirectOutputsForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || sassMany
        || swcPair || directOutputs || sparseTypecheck
        || !(nativeEsbuildStartup(workerKey.getArgs())
            || (workerKey.getArgs().size() == 9
                && workerKey.getArgs().get(6).equals("--direct-outputs")))) {
      throw new IOException("Clone-private direct-output worker is busy or has unsupported startup");
    }
    directOutputs = true;
  }

  synchronized void enableSwcPairForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || sassMany
        || swcPair || directOutputs
        || sparseTypecheck
        || !(nativeSwcStartup(workerKey.getArgs()) || swcAddonStartup(workerKey))) {
      throw new IOException("Clone-private SWC pair worker is busy or has unsupported startup");
    }
    swcPair = true;
  }

  static boolean validSassPairResponse(int requestId, WorkResponse response) {
    return response != null && response.getRequestId() == requestId
        && !response.getWasCancelled() && response.getClonePrivateFallbackReasonValue() == 0
        && response.getUnknownFields().asMap().isEmpty()
        && response.hasInlineOutput() == (response.getExitCode() == 0)
        && response.hasInlineSourceMap() == (response.getExitCode() == 0)
        && (response.getExitCode() != 0 || response.getOutput().isEmpty())
        && response.getInlineOutput().size() <= 1024 * 1024
        && response.getInlineSourceMap().size()
            <= 1024 * 1024 - response.getInlineOutput().size();
  }

  static boolean validSwcPairResponse(int requestId, WorkResponse response) {
    return validSassPairResponse(requestId, response);
  }

  static boolean safeRequestArgument(
      String arg, Set<String> mappedInputs, @Nullable SandboxOutputs outputs) {
    if (arg == null || arg.length() > 2048) {
      return false;
    }
    if (mappedInputs.contains(arg) && safeMappedRequestPath(arg)) {
      return true;
    }
    int equals = arg.indexOf('=');
    if (equals > 0 && arg.substring(0, equals).matches("--[A-Za-z][A-Za-z0-9_-]*")) {
      String value = arg.substring(equals + 1);
      return (mappedInputs.contains(value) && safeMappedRequestPath(value))
          || (outputs != null && outputs.files().keySet().stream()
              .anyMatch(path -> path.getPathString().equals(value) && safeMappedRequestPath(value)))
          || (outputs != null && safeMappedRequestPath(value)
              && outputs.dirs().keySet().stream().anyMatch(path ->
                  value.equals(path.getPathString())
                      || value.startsWith(path.getPathString() + "/")))
          || (!value.contains("..") && value.matches("[A-Za-z0-9_.,:+-]+"));
    }
    return arg.matches("--[A-Za-z][A-Za-z0-9_-]*");
  }

  static boolean safeRequestArguments(
      List<String> args, Set<String> mappedInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || mappedInputs == null) {
      return false;
    }
    for (int i = 0; i < args.size(); i++) {
      String arg = args.get(i);
      if (!safeRequestArgument(arg, mappedInputs, outputs)
          && !(i > 0 && safeScopedValue(args.get(i - 1), arg))) {
        return false;
      }
    }
    return true;
  }

  private static boolean safeScopedValue(String option, String value) {
    return option != null && value != null && value.length() <= 2048
        && (option.equals("--helpers-module") || option.equals("--jsx-import-source")
            || option.equals("--source-root"))
        && (value.matches("@[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)+")
            || (option.equals("--helpers-module")
                && value.matches("@/[A-Za-z0-9_-]+")))
        && !value.contains("//") && !value.contains("..");
  }

  private static boolean safeMappedRequestPath(String value) {
    if (value.isEmpty() || value.charAt(0) == '@' || value.indexOf('\0') >= 0
        || value.indexOf('\n') >= 0 || value.indexOf('\r') >= 0) {
      return false;
    }
    try {
      PathFragment path = PathFragment.create(value);
      // Exact spelling prevents normalized traversal or redundant components from matching an alias.
      return safeRelative(path) && value.equals(path.getPathString());
    } catch (IllegalArgumentException e) {
      return false;
    }
  }

  static boolean validSparseMiss(
      boolean enabled, boolean staged, int requestId, WorkResponse response) {
    return enabled && staged && response != null && response.getRequestId() == requestId
        && response.getClonePrivateInputStatus() == ClonePrivateInputStatus.NEED_FULL_STAGE
        && response.getExitCode() == 0 && !response.getWasCancelled()
        && response.getOutput().isEmpty() && !response.hasInlineOutput()
        && !response.hasInlineSourceMap() && !response.getClonePrivateDirectFileOutputs()
        && response.getClonePrivateFallbackReasonValue() == 0
        && response.getObservedPrivateReadsCount() == 0
        && response.getUnknownFields().asMap().isEmpty();
  }

  static Set<PathFragment> validatedSparseReadHints(
      WorkResponse response, Set<String> regularInputs) throws IOException {
    if (response == null || regularInputs == null || response.getExitCode() != 0
        || response.getWasCancelled() || !response.getOutput().isEmpty()
        || !response.hasInlineOutput() || response.hasInlineSourceMap()
        || response.getClonePrivateDirectFileOutputs()
        || response.getClonePrivateInputStatusValue() != 0
        || response.getClonePrivateFallbackReasonValue() != 0
        || !response.getUnknownFields().asMap().isEmpty()
        || response.getObservedPrivateReadsCount() > MAX_SPARSE_READ_PATHS) {
      throw new IOException("Unsupported sparse typecheck read hints");
    }
    Set<PathFragment> paths = new HashSet<>();
    int bytes = 0;
    for (String name : response.getObservedPrivateReadsList()) {
      bytes += name.getBytes(StandardCharsets.UTF_8).length;
      String internal = StringEncoding.unicodeToInternal(name);
      if (bytes > MAX_SPARSE_READ_BYTES || !safeMappedRequestPath(name)
          || !name.equals(StringEncoding.internalToUnicode(internal))
          || !regularInputs.contains(internal) || !paths.add(PathFragment.create(internal))) {
        throw new IOException("Invalid or stale sparse typecheck read hint");
      }
    }
    return Set.copyOf(paths);
  }

  static boolean validNativeEsbuildOutputText(WorkResponse response, boolean nativeEsbuild) {
    return response.getOutput().isEmpty()
        || (nativeEsbuild && response.getOutputBytes().size() <= 64 * 1024);
  }

  @Override
  WorkResponse getResponse(int requestId) throws IOException, InterruptedException {
    synchronized (this) {
      if (!requestSent || pendingResponse != null || preparedOutputs == null) {
        throw new IOException("Clone-private worker response is not expected");
      }
    }
    WorkResponse response;
    try {
      response = super.getResponse(requestId);
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      synchronized (this) {
        quarantine = true;
        destroy();
      }
      throw failure;
    }
    boolean miss = validSparseMiss(sparseTypecheck, stagedSubset != null, requestId, response);
    boolean invalid = response == null || response.getWasCancelled()
        || response.getRequestId() != requestId
        || !response.getUnknownFields().asMap().isEmpty()
        || (response.getClonePrivateDirectFileOutputs()
            && (!(directOutputs
                    || (nativeInlineMany && nativeEsbuildStartup(workerKey.getArgs())))
                || response.getExitCode() != 0 || response.hasInlineOutput()
                || response.hasInlineSourceMap()
                || !validNativeEsbuildOutputText(
                    response, nativeInlineMany && nativeEsbuildStartup(workerKey.getArgs()))
                || response.getClonePrivateFallbackReasonValue() != 0
                || response.getClonePrivateInputStatusValue() != 0
                || response.getObservedPrivateReadsCount() != 0))
        || (directOutputs && response.getExitCode() == 0
            && !response.getClonePrivateDirectFileOutputs())
        || (!miss && (response.getClonePrivateInputStatusValue() != 0
            || (!sparseTypecheck && response.getObservedPrivateReadsCount() != 0)
            || (response.getExitCode() != 0 && response.getObservedPrivateReadsCount() != 0)));
    if (!invalid && !miss) {
      boolean fallbackReply = response.getClonePrivateFallbackReasonValue() != 0
          || ((nativeSwc || isNativeOxcInlineMany()) && response.getExitCode() == 125);
      if (fallbackReply) {
        invalid = !((nativeSwc && validFallbackResponse(requestId, response))
            || (isNativeOxcInlineMany()
                && validOxcInlineManyFallbackResponse(requestId, response)));
      } else if (response.getClonePrivateDirectFileOutputs()) {
        invalid = false;
      } else if (nativeInlineMany || sassMany) {
        invalid = response.hasInlineSourceMap()
            || response.hasInlineOutput() != (response.getExitCode() == 0)
            || (response.hasInlineOutput() && response.getInlineOutput().size() > 1024 * 1024)
            || (response.getExitCode() == 0
                && !validNativeEsbuildOutputText(
                    response, nativeInlineMany && nativeEsbuildStartup(workerKey.getArgs())));
      } else if (sassPair || swcPair) {
        invalid = !(sassPair ? validSassPairResponse(requestId, response)
            : validSwcPairResponse(requestId, response));
      } else {
        invalid = response.hasInlineOutput() != (response.getExitCode() == 0)
            || response.hasInlineSourceMap()
            || (response.hasInlineOutput() && response.getInlineOutput().size() > 1024 * 1024);
      }
    }
    Set<PathFragment> hints = null;
    if (!invalid && !miss && sparseTypecheck && response.getExitCode() == 0) {
      try {
        hints = validatedSparseReadHints(response, regularFiles);
      } catch (IOException e) {
        invalid = true;
      }
    }
    if (invalid) {
      synchronized (this) {
        quarantine = true;
        destroy();
      }
      throw new IOException("Unsupported clone-private worker inline response");
    }
    synchronized (this) {
      if (destroyed || pendingResponse != null) {
        throw new IOException("Clone-private worker was destroyed while reading its response");
      }
      pendingResponse = response;
      pendingRequestId = requestId;
      pendingReadHints = hints;
    }
    return response;
  }

  boolean isNativeSwc() {
    return nativeSwc && prepared;
  }

  boolean isNativeOxcInlineMany() {
    return nativeInlineMany && prepared && !directOutputs && !sassMany && !sassPair && !swcPair
        && !sparseTypecheck && nativeOxcInlineManyStartup(workerKey.getArgs());
  }

  static boolean nativeOxcInlineManyStartup(ImmutableList<String> args) {
    if (!nativeInlineManyStartup(args)) {
      return false;
    }
    String name = PathFragment.create(args.get(0)).getBaseName();
    return name.equals("transpiler_bin") || name.equals("transpiler");
  }

  static boolean validOxcInlineManyFallbackResponse(int requestId, WorkResponse response) {
    return validFallbackResponse(requestId, response);
  }

  static boolean validFallbackResponse(int requestId, WorkResponse response) {
    if (response == null) {
      return false;
    }
    ClonePrivateFallbackReason reason = response.getClonePrivateFallbackReason();
    return response.getRequestId() == requestId
        && response.getExitCode() == 125
        && !response.getWasCancelled()
        && !response.hasInlineOutput()
        && !response.hasInlineSourceMap()
        && !response.getClonePrivateDirectFileOutputs()
        && response.getOutput().isEmpty()
        && response.getClonePrivateInputStatusValue() == 0
        && response.getObservedPrivateReadsCount() == 0
        && response.getUnknownFields().asMap().isEmpty()
        && (reason == ClonePrivateFallbackReason.UNSUPPORTED_CONFIG
            || reason == ClonePrivateFallbackReason.OUTPUT_TOO_LARGE);
  }

  @Override
  public synchronized void finishExecution(Path execRoot, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    WorkResponse response = pendingResponse;
    if (response == null || response.getClonePrivateInputStatusValue() != 0
        || !workerKey.getExecRoot().equals(execRoot)
        || !preparedOutputs.equals(outputs) || child == null || wrapper == null
        || !wrapper.isAlive()) {
      quarantine = true;
      destroy();
      throw new IOException("Clone-private worker output ownership or child identity changed");
    }
    pendingResponse = null;
    if (response.getExitCode() == 0) {
      try {
        if (response.getClonePrivateDirectFileOutputs()) {
          DarwinCloneWorkerQuiescence.withStoppedOrKillOnFailure(
              true, child,
              () -> {
                if (!wrapper.isAlive()) {
                  throw new IOException("Clone-private wrapper exited before output collection");
                }
                DarwinCloneWorkerOutputs.prepareDirectFileModes(workerRoot, execRoot, outputs);
                try {
                  DarwinCloneWorkerOutputs.promoteFromOutRoot(
                      workerRoot, workerRoot.getChild("out"), execRoot,
                      SandboxInputs.getEmptyInputs(), outputs);
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                  throw new IOException("Interrupted promoting clone-private direct output", e);
                }
                return null;
              });
        } else {
          // Detached response bytes need no child stop; only the input exchange touches its tree.
          if (nativeInlineMany || sassMany) {
            if (!DarwinCloneWorkerInlineOutputs.tryPublishMany(
                true, workerRoot, execRoot, outputs,
                DarwinCloneWorkerInlineOutputs.decodeMany(response.getInlineOutput(), outputs))) {
              throw new IOException("Clone-private inline multi-file response is not eligible");
            }
          } else if (sassPair || swcPair) {
            PathFragment primary = outputs.files().keySet().stream()
                .filter(path -> path.getPathString().endsWith(sassPair ? ".css" : ".js"))
                .findFirst().orElseThrow();
            DarwinCloneWorkerInlineOutputs.PairPublication publication =
                DarwinCloneWorkerInlineOutputs.tryPublishPair(
                    true, workerRoot, execRoot, outputs, primary,
                    response.getInlineOutput().toByteArray(),
                    response.getInlineSourceMap().toByteArray());
            if (publication == null) {
              throw new IOException("Clone-private inline pair is not eligible for publication");
            }
            commitPair(publication);
          } else {
            PathFragment output = outputs.files().keySet().iterator().next();
            DarwinCloneWorkerInlineOutputs.Publication publication =
                DarwinCloneWorkerInlineOutputs.tryPublish(
                    true, workerRoot, execRoot, outputs, output,
                    response.getInlineOutput().toByteArray());
            if (publication == null) {
              throw new IOException("Clone-private inline output was not eligible for publication");
            }
            publication.commit();
          }
        }
      } catch (DarwinCloneWorkerInlineOutputs.PairPublication.RecoveryException e) {
        if (!recoverPair(e.publication(), e)) {
          retainUnresolvedPair(e.publication(), e);
        }
        quarantine = true;
        throw e;
      } catch (IOException | InterruptedException | RuntimeException | Error e) {
        quarantine = true;
        throw e;
      }
    }
    // A failed disk write or even an inline reply may leave only declared esbuild files in out/.
    // Remove them during the next stopped exchange, never after successful host publication.
    if (directOutputs || (nativeInlineMany && nativeEsbuildStartup(workerKey.getArgs()))) {
      previousDirectOutputs = outputs;
    }
    try {
      super.finishExecution(execRoot, outputs);
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      quarantine = true;
      destroy();
      throw failure;
    }
    // Preserve the live worker's last successful selection independently of the bounded cache.
    successfulReadHints = sparseTypecheck && response.getExitCode() == 0
        ? retainSuccessfulSparseReads(stagedSubset, pendingReadHints)
        : Set.of();
    successfulReadHintArguments = sparseTypecheck && response.getExitCode() == 0
        ? List.copyOf(preparedSplit.expandedArguments()) : null;
    // Cache only after successful output publication and completion, never on a sparse miss.
    if (sparseTypecheck) {
      rememberSparseReads(preparedSplit.expandedArguments(),
          response.getExitCode() == 0 ? pendingReadHints : null);
    }
    if (sparseTypecheck && response.getExitCode() == 0
        && Profiler.instance().isProfiling(ProfilerTask.INFO)) {
      Profiler.instance().logEvent(
          ProfilerTask.INFO,
          "clone-private sparse staged="
              + (stagedSubset == null ? regularFiles.size() : stagedSubset.size())
              + " hints=" + (pendingReadHints == null ? 0 : pendingReadHints.size())
              + " retained=" + successfulReadHints.size());
    }
    pendingReadHints = null;
    stagedSubset = null;
    preparedSplit = null;
    prepared = false;
    requestSent = false;
    sassPair = false;
    sassMany = false;
    directOutputs = false;
    swcPair = false;
    sparseTypecheck = false;
    forceFullSparseStage = false;
    // The rule's synchronous adapter, explicitly selected by the runner's marker, owns the
    // semantic no-async-work contract. Private trees stay read-only across the next exchange.
  }

  private void commitPair(DarwinCloneWorkerInlineOutputs.PairPublication publication)
      throws IOException {
    try {
      publication.commit();
    } catch (DarwinCloneWorkerInlineOutputs.PairPublication.CommittedCleanupException failure) {
      try {
        publication.commit();
        return;
      } catch (IOException retryFailure) {
        failure.addSuppressed(retryFailure);
      }
      retainUnresolvedPair(publication, failure);
      throw failure;
    } catch (IOException failure) {
      if (!recoverPair(publication, failure)) {
        retainUnresolvedPair(publication, failure);
      }
      throw failure;
    }
  }

  private void retainUnresolvedPair(
      DarwinCloneWorkerInlineOutputs.PairPublication publication, IOException failure) {
    unresolvedPair = publication;
    quarantine = true;
    logger.atWarning().withCause(failure).log(
        "Quarantining clone-private inline pair with unresolved publication handle");
  }

  private static boolean recoverPair(
      DarwinCloneWorkerInlineOutputs.PairPublication publication, IOException failure) {
    try {
      publication.rollback();
    } catch (IOException recoveryFailure) {
      failure.addSuppressed(recoveryFailure);
    }
    // JNI may already have restored the first leaf before its stage-disposal failure.
    try {
      publication.discardRolledBack();
      return true;
    } catch (IOException recoveryFailure) {
      failure.addSuppressed(recoveryFailure);
      return false;
    }
  }

  @Override
  synchronized void destroy() {
    if (destroyed) {
      return;
    }
    destroyed = true;
    if (unresolvedPair != null) {
      quarantine = true;
      logger.atWarning().log(
          "Clone-private inline pair recovery was not completed under the output lock;"
              + " retaining its private tree");
    }
    sassPair = false;
    sassMany = false;
    directOutputs = false;
    swcPair = false;
    sparseTypecheck = false;
    forceFullSparseStage = false;
    stagedSubset = null;
    activeSparseSubset = false;
    successfulReadHints = Set.of();
    successfulReadHintArguments = null;
    pendingReadHints = null;
    preparedSplit = null;
    pendingResponse = null;
    previousDirectOutputs = null;
    if (child != null) {
      try {
        DarwinCloneWorkerQuiescence.terminateAndConfirm(true, child);
      } catch (IOException | RuntimeException e) {
        quarantine = true;
        logger.atWarning().withCause(e).log("Clone-private worker child death unconfirmed");
      }
    } else if (handoffUncertain) {
      quarantine = true;
    }
    try {
      super.destroy();
    } catch (RuntimeException e) {
      quarantine = true;
      logger.atWarning().withCause(e).log("Clone-private wrapper death unconfirmed");
    } finally {
      status.setKilled();
    }
    if (wrapper != null && wrapper.isAlive()) {
      quarantine = true;
      wrapper.destroy();
    }
    if (oldInputDisposal != null) {
      if (!oldInputDisposal.isDone()) {
        // Pool invalidation holds a monitor: transfer base removal rather than waiting for the
        // disposer. Its own lock closes the race between native deletion and future completion.
        boolean deferred = false;
        synchronized (oldInputDisposalLock) {
          if (oldInputDisposalFinished) {
            quarantine |= !oldInputDisposalSucceeded;
          } else if (!quarantine && ownsPrivateTree) {
            deleteBaseAfterOldInputDisposal = true;
            deferred = true;
          } else {
            quarantine = true;
          }
        }
        if (deferred) {
          quarantine = true;
        }
      } else {
        try {
          awaitOldInputDisposal();
        } catch (IOException | InterruptedException e) {
          quarantine = true;
          if (e instanceof InterruptedException) {
            Thread.currentThread().interrupt();
          }
          logger.atWarning().withCause(e).log("Quarantining worker after failed input disposal");
        }
      }
    }
    if (!quarantine && ownsPrivateTree) {
      try {
        deletePrivateTree();
      } catch (IOException e) {
        quarantine = true;
        logger.atWarning().withCause(e).log("Quarantining clone-private worker tree");
      }
    }
    // The disposer may report a failure after the earlier setKilled() in this teardown.
    teardownComplete = true;
    status.setKilled();
  }
}
