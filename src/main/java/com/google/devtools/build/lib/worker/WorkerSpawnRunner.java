// Copyright 2017 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.worker;

import static com.google.common.base.Preconditions.checkNotNull;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Stopwatch;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.ResourceManager;
import com.google.devtools.build.lib.actions.ResourceManager.ResourceHandle;
import com.google.devtools.build.lib.actions.ResourceManager.ResourcePriority;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnMetrics;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.exec.RunfilesTreeUpdater;
import com.google.devtools.build.lib.exec.SpawnExecutingEvent;
import com.google.devtools.build.lib.exec.SpawnRunner;
import com.google.devtools.build.lib.exec.SpawnSchedulingEvent;
import com.google.devtools.build.lib.exec.local.AllowedLocalActions;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.exec.local.LocalExecutionOptions;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.sandbox.SandboxHelpers;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.DarwinSealedWorkerToolCandidate;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Worker.Code;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.ReentrantLock;
import javax.annotation.Nullable;

/**
 * A spawn runner that launches Spawns the first time they are used in a persistent mode and then
 * shards work over all the processes.
 */
final class WorkerSpawnRunner implements SpawnRunner {

  public static final String ERROR_MESSAGE_PREFIX =
      "Worker strategy cannot execute this %s action, ";
  public static final String REASON_NO_TOOLS = "because the action has no tools";

  /**
   * The verbosity level implied by `--worker_verbose`. This value allows for manually setting some
   * only-slightly-verbose levels.
   */
  static final int VERBOSE_LEVEL = 10;

  // A deliberate action-level probe, not a worker strategy option or a launch route.
  private static final String CLONE_PRIVATE_BOOTSTRAP = "supports-darwin-clone-private-worker-bootstrap";
  private static final String CLONE_PRIVATE_SASS_PAIR = "supports-darwin-clone-private-sass-pair";
  private static final String CLONE_PRIVATE_SASS_PROJECT_PAIR =
      "supports-darwin-clone-private-sass-project-pair";
  private static final String CLONE_PRIVATE_SWC_PAIR = "supports-darwin-clone-private-swc-pair";
  private static final String CLONE_PRIVATE_SWC_ADDON_PAIR =
      "supports-darwin-clone-private-swc-addon-pair";

  /**
   * The next work request ID to use. This field is static so we don't reuse work request IDs across
   * Bazel invocations. Although that shouldn't happen under normal circumstances because we wait
   * until a request finishes before exiting, it can happen if dynamic execution is enabled and one
   * branch beats the other in the race.
   */
  private static final AtomicInteger requestIdCounter = new AtomicInteger(1);

  private final Path execRoot;
  private final ExtendedEventHandler reporter;
  private final ResourceManager resourceManager;
  private final RunfilesTreeUpdater runfilesTreeUpdater;
  private final WorkerOptions workerOptions;
  private final LocalExecutionOptions localExecutionOptions;
  private final WorkerParser workerParser;
  private final WorkerProcessMetricsCollector metricsCollector;
  private final VerifiedToolProofs verifiedToolProofs;
  private final boolean clonePrivateBootstrapEnabled;
  @Nullable private final ClonePrivateToolProofStore clonePrivateToolProofs;
  @Nullable private final Path trustedRepoContentsRoot;

  record ClonePrivateProofKey(Label target, String cohort) {}

  /** Server-lifetime, bounded receipts; action mappings and metadata are never retained. */
  static final class VerifiedToolProofs {
    private static final int MAX_ACTIVE_OWNER_GUARDS = 64;
    private static final int MAX_WARM_PROOFS = 32;

    @FunctionalInterface
    interface CheckedCapture<T> {
      T run() throws IOException, InterruptedException;
    }

    private static final class OwnerGuard {
      final ReentrantLock lock = new ReentrantLock();
      int users;
    }

    // Only in-flight owners are held here; all guards are removed after their last waiter exits.
    private final Map<ClonePrivateProofKey, OwnerGuard> activeOwners = new HashMap<>();
    // Synchronize generation changes with publication to prevent an in-flight capture from
    // repopulating the cache after WorkerModule.shutdownPool clears the old server state.
    private long generation;
    private final Map<ClonePrivateProofKey, WarmToolProof> proofs =
        Collections.synchronizedMap(
            new LinkedHashMap<ClonePrivateProofKey, WarmToolProof>(MAX_WARM_PROOFS, 0.75f, true) {
              @Override
              protected boolean removeEldestEntry(
                  Map.Entry<ClonePrivateProofKey, WarmToolProof> entry) {
                return size() > MAX_WARM_PROOFS;
              }
            });

    <T> T singleFlight(
        ClonePrivateProofKey key, CheckedCapture<T> checked, CheckedCapture<T> uncachedCold)
        throws IOException, InterruptedException {
      OwnerGuard guard;
      synchronized (activeOwners) {
        guard = activeOwners.get(key);
        if (guard == null && activeOwners.size() < MAX_ACTIVE_OWNER_GUARDS) {
          guard = new OwnerGuard();
          activeOwners.put(key, guard);
        }
        if (guard != null) {
          guard.users++;
        }
      }
      // Never serialize unrelated owners on a global lock, or cache an overflow capture.
      if (guard == null) {
        return uncachedCold.run();
      }
      try {
        guard.lock.lockInterruptibly();
        try {
          return checked.run();
        } finally {
          guard.lock.unlock();
        }
      } finally {
        synchronized (activeOwners) {
          if (--guard.users == 0) {
            activeOwners.remove(key, guard);
          }
        }
      }
    }

    WarmToolProof get(ClonePrivateProofKey key) {
      return proofs.get(key);
    }

    long generation() {
      synchronized (proofs) {
        return generation;
      }
    }

    void putIfCurrent(ClonePrivateProofKey key, WarmToolProof proof, long capturedGeneration) {
      synchronized (proofs) {
        if (generation == capturedGeneration) {
          proofs.put(key, proof);
        }
      }
    }

    void clear() {
      synchronized (proofs) {
        generation++;
        proofs.clear();
      }
    }

    int activeOwnerCountForTesting() {
      synchronized (activeOwners) {
        return activeOwners.size();
      }
    }
  }

  public WorkerSpawnRunner(
      Path execRoot,
      WorkerPool workers,
      ExtendedEventHandler reporter,
      LocalEnvProvider localEnvProvider,
      BinTools binTools,
      ResourceManager resourceManager,
      RunfilesTreeUpdater runfilesTreeUpdater,
      WorkerOptions workerOptions,
      LocalExecutionOptions localExecutionOptions,
      WorkerProcessMetricsCollector workerProcessMetricsCollector,
      Clock clock) {
    this(
        execRoot, workers, reporter, localEnvProvider, binTools, resourceManager,
        runfilesTreeUpdater, workerOptions, localExecutionOptions, workerProcessMetricsCollector,
        clock, new VerifiedToolProofs(), /* clonePrivateBootstrapEnabled= */ false, null);
  }

  WorkerSpawnRunner(
      Path execRoot,
      WorkerPool workers,
      ExtendedEventHandler reporter,
      LocalEnvProvider localEnvProvider,
      BinTools binTools,
      ResourceManager resourceManager,
      RunfilesTreeUpdater runfilesTreeUpdater,
      WorkerOptions workerOptions,
      LocalExecutionOptions localExecutionOptions,
      WorkerProcessMetricsCollector workerProcessMetricsCollector,
      Clock clock,
      VerifiedToolProofs verifiedToolProofs,
      boolean clonePrivateBootstrapEnabled) {
    this(
        execRoot, workers, reporter, localEnvProvider, binTools, resourceManager,
        runfilesTreeUpdater, workerOptions, localExecutionOptions, workerProcessMetricsCollector,
        clock, verifiedToolProofs, clonePrivateBootstrapEnabled, null);
  }

  WorkerSpawnRunner(
      Path execRoot,
      WorkerPool workers,
      ExtendedEventHandler reporter,
      LocalEnvProvider localEnvProvider,
      BinTools binTools,
      ResourceManager resourceManager,
      RunfilesTreeUpdater runfilesTreeUpdater,
      WorkerOptions workerOptions,
      LocalExecutionOptions localExecutionOptions,
      WorkerProcessMetricsCollector workerProcessMetricsCollector,
      Clock clock,
      VerifiedToolProofs verifiedToolProofs,
      boolean clonePrivateBootstrapEnabled,
      @Nullable ClonePrivateToolProofStore clonePrivateToolProofs) {
    this(
        execRoot, workers, reporter, localEnvProvider, binTools, resourceManager,
        runfilesTreeUpdater, workerOptions, localExecutionOptions, workerProcessMetricsCollector,
        clock, verifiedToolProofs, clonePrivateBootstrapEnabled, clonePrivateToolProofs,
        /* trustedRepoContentsRoot= */ null);
  }

  WorkerSpawnRunner(
      Path execRoot,
      WorkerPool workers,
      ExtendedEventHandler reporter,
      LocalEnvProvider localEnvProvider,
      BinTools binTools,
      ResourceManager resourceManager,
      RunfilesTreeUpdater runfilesTreeUpdater,
      WorkerOptions workerOptions,
      LocalExecutionOptions localExecutionOptions,
      WorkerProcessMetricsCollector workerProcessMetricsCollector,
      Clock clock,
      VerifiedToolProofs verifiedToolProofs,
      boolean clonePrivateBootstrapEnabled,
      @Nullable ClonePrivateToolProofStore clonePrivateToolProofs,
      @Nullable Path trustedRepoContentsRoot) {
    this.execRoot = execRoot;
    this.reporter = reporter;
    this.resourceManager = resourceManager;
    this.runfilesTreeUpdater = runfilesTreeUpdater;
    this.workerParser = new WorkerParser(execRoot, workerOptions, localEnvProvider, binTools);
    this.workerOptions = workerOptions;
    this.localExecutionOptions = localExecutionOptions;
    this.verifiedToolProofs = verifiedToolProofs;
    this.clonePrivateBootstrapEnabled = clonePrivateBootstrapEnabled;
    this.clonePrivateToolProofs = clonePrivateToolProofs;
    this.trustedRepoContentsRoot = trustedRepoContentsRoot;
    this.resourceManager.setWorkerPool(workers);
    this.metricsCollector = workerProcessMetricsCollector;
    this.metricsCollector.setClock(clock);
  }

  @Override
  public String getName() {
    return "worker";
  }

  @Override
  public boolean canExec(Spawn spawn) {
    if (!Spawns.supportsWorkers(spawn) && !Spawns.supportsMultiplexWorkers(spawn)) {
      return false;
    }
    // Note: `allowlist` is sorted, we could binary search.
    if (workerOptions.getAllowlist() != null && !workerOptions.getAllowlist().isEmpty()) {
      String workerKeyMnemonic;
      try {
        workerKeyMnemonic = Spawns.getWorkerKeyMnemonic(spawn);
      } catch (IllegalArgumentException e) {
        return false;
      }
      if (!workerOptions.getAllowlist().contains(workerKeyMnemonic)) {
        return false;
      }
    }
    if (spawn.getToolFiles().isEmpty()) {
      return false;
    }
    return true;
  }

  @Override
  public boolean handlesCaching() {
    return false;
  }

  boolean acceptsClonePrivateBootstrap(Map<String, String> executionInfo) {
    return clonePrivateBootstrapEnabled
        && executionInfo != null
        && "1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP));
  }

  static boolean hasDeclaredClonePrivateBootstrap(Spawn spawn) {
    if (spawn.getResourceOwner() == null) {
      return false;
    }
    Map<String, String> declared = spawn.getResourceOwner().getExecutionInfo();
    return declared != null && "1".equals(declared.get(CLONE_PRIVATE_BOOTSTRAP));
  }

  static boolean hasDeclaredSassPair(Spawn spawn) {
    if (spawn == null || spawn.getResourceOwner() == null) {
      return false;
    }
    Map<String, String> declared = spawn.getResourceOwner().getExecutionInfo();
    return declared != null && "1".equals(declared.get(CLONE_PRIVATE_BOOTSTRAP))
        && "1".equals(declared.get(CLONE_PRIVATE_SASS_PAIR));
  }

  static boolean hasDeclaredSassProjectPair(Spawn spawn) {
    if (spawn == null || spawn.getResourceOwner() == null) {
      return false;
    }
    Map<String, String> declared = spawn.getResourceOwner().getExecutionInfo();
    return declared != null && "1".equals(declared.get(CLONE_PRIVATE_BOOTSTRAP))
        && "1".equals(declared.get(CLONE_PRIVATE_SASS_PROJECT_PAIR));
  }

  static boolean hasDeclaredSwcPair(Spawn spawn) {
    if (spawn == null || spawn.getResourceOwner() == null) {
      return false;
    }
    Map<String, String> declared = spawn.getResourceOwner().getExecutionInfo();
    return declared != null && "1".equals(declared.get(CLONE_PRIVATE_BOOTSTRAP))
        && "1".equals(declared.get(CLONE_PRIVATE_SWC_PAIR));
  }

  static boolean hasDeclaredSwcAddonPair(Spawn spawn) {
    if (spawn == null || spawn.getResourceOwner() == null) {
      return false;
    }
    Map<String, String> declared = spawn.getResourceOwner().getExecutionInfo();
    return declared != null && "1".equals(declared.get(CLONE_PRIVATE_BOOTSTRAP))
        && "1".equals(declared.get(CLONE_PRIVATE_SWC_ADDON_PAIR));
  }

  static boolean checkedSwcAddonPairAction(
      Spawn spawn, WorkerKey key, SandboxOutputs outputs, boolean bootstrapEnabled)
      throws IOException {
    Map<String, String> info = spawn == null ? null : spawn.getExecutionInfo();
    boolean marked = info != null && info.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR);
    if (!marked && info != null && (info.containsKey(CLONE_PRIVATE_SWC_PAIR)
        || info.containsKey(CLONE_PRIVATE_SASS_PAIR)
        || info.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR))) {
      return false;
    }
    if (!marked && (key == null || !key.isClonePrivate()
        || outputs == null || outputs.files().size() != 2)) {
      return false;
    }
    if (!marked || !"1".equals(info.get(CLONE_PRIVATE_SWC_ADDON_PAIR))
        || !bootstrapEnabled || !"1".equals(info.get(CLONE_PRIVATE_BOOTSTRAP))
        || info.containsKey(CLONE_PRIVATE_SWC_PAIR) || info.containsKey(CLONE_PRIVATE_SASS_PAIR)
        || info.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR)
        || !hasDeclaredSwcAddonPair(spawn)
        || !DarwinCloneSingleplexWorker.swcAddonPairStartup(key, outputs)) {
      throw new IOException("Clone-private SWC addon JS/map action has no verified pair grant");
    }
    return true;
  }

  static boolean checkedSwcPairAction(
      Spawn spawn, WorkerKey key, SandboxOutputs outputs, boolean bootstrapEnabled)
      throws IOException {
    Map<String, String> info = spawn == null ? null : spawn.getExecutionInfo();
    boolean marked = info != null && info.containsKey(CLONE_PRIVATE_SWC_PAIR);
    if (info != null && (info.containsKey(CLONE_PRIVATE_SASS_PAIR)
        || info.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR)
        || info.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR))) {
      if (marked) {
        throw new IOException("Conflicting clone-private inline pair markers");
      }
      return false;
    }
    if (!marked && (key == null || !key.isClonePrivate()
        || outputs == null || outputs.files().size() != 2)) {
      return false;
    }
    if (!marked || !"1".equals(info.get(CLONE_PRIVATE_SWC_PAIR))
        || !bootstrapEnabled || !"1".equals(info.get(CLONE_PRIVATE_BOOTSTRAP))
        || !hasDeclaredSwcPair(spawn)
        || !DarwinCloneSingleplexWorker.swcPairStartup(key, outputs)) {
      throw new IOException("Clone-private SWC JS/map action has no verified pair grant");
    }
    return true;
  }

  /** An execution marker alone does not grant permission to publish a second worker file. */
  static boolean checkedSassPairAction(
      Spawn spawn, WorkerKey key, SandboxOutputs outputs, boolean bootstrapEnabled)
      throws IOException {
    Map<String, String> info = spawn == null ? null : spawn.getExecutionInfo();
    boolean marked = info != null && info.containsKey(CLONE_PRIVATE_SASS_PAIR);
    if (!marked && info != null && (info.containsKey(CLONE_PRIVATE_SWC_PAIR)
        || info.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR)
        || info.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR))) {
      return false;
    }
    if (!marked && (key == null || !key.isClonePrivate()
        || outputs == null || outputs.files().size() != 2)) {
      return false;
    }
    if (!marked || !"1".equals(info.get(CLONE_PRIVATE_SASS_PAIR))
        || !bootstrapEnabled || !"1".equals(info.get(CLONE_PRIVATE_BOOTSTRAP))
        || !hasDeclaredSassPair(spawn)) {
      throw new IOException("Clone-private Sass CSS/map action has no declared bootstrap grant");
    }
    if (key == null || !key.isClonePrivate()) {
      throw new IOException("Clone-private Sass CSS/map action has no private worker key");
    }
    if (!DarwinCloneSingleplexWorker.sassPairStartup(key, outputs)) {
      throw new IOException("Clone-private Sass CSS/map startup or output proof failed");
    }
    return true;
  }

  /** A workspace tool's CSS semantics are not authenticated by this structural grant. */
  static boolean checkedSassProjectPairAction(
      Spawn spawn, WorkerKey key, SandboxOutputs outputs, boolean bootstrapEnabled)
      throws IOException {
    Map<String, String> info = spawn == null ? null : spawn.getExecutionInfo();
    boolean marked = info != null && info.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR);
    if (!marked && info != null && (info.containsKey(CLONE_PRIVATE_SASS_PAIR)
        || info.containsKey(CLONE_PRIVATE_SWC_PAIR)
        || info.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR))) {
      return false;
    }
    if (!marked && (key == null || !key.isClonePrivate()
        || outputs == null || outputs.files().size() != 2)) {
      return false;
    }
    if (!marked || !"1".equals(info.get(CLONE_PRIVATE_SASS_PROJECT_PAIR))
        || !bootstrapEnabled || !"1".equals(info.get(CLONE_PRIVATE_BOOTSTRAP))
        || info.containsKey(CLONE_PRIVATE_SASS_PAIR) || info.containsKey(CLONE_PRIVATE_SWC_PAIR)
        || info.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR)
        || !hasDeclaredSassProjectPair(spawn)
        || !DarwinCloneSingleplexWorker.sassProjectPairStartup(key, outputs)) {
      throw new IOException("Clone-private Sass project CSS/map action has no structural pair grant");
    }
    return true;
  }

  @Override
  public SpawnResult exec(Spawn spawn, SpawnExecutionContext context)
      throws ExecException, IOException, InterruptedException {
    SpawnResult denied =
        AllowedLocalActions.denyIfNotAllowed(
            localExecutionOptions, this, spawn.getResourceOwner().getMnemonic(), context);
    if (denied != null) {
      return denied;
    }
    context.report(
        SpawnSchedulingEvent.create(
            WorkerKey.makeWorkerTypeName(
                Spawns.supportsMultiplexWorkers(spawn) && workerOptions.getWorkerMultiplex(),
                context.speculating())));
    if (spawn.getToolFiles().isEmpty()) {
      throw createUserExecException(
          String.format(ERROR_MESSAGE_PREFIX + REASON_NO_TOOLS, spawn.getMnemonic()),
          Code.NO_TOOLS);
    }

    Instant startTime = Instant.now();
    SpawnMetrics.Builder spawnMetrics;
    WorkResponse response;

    try (SilentCloseable c =
        Profiler.instance()
            .profile(
                String.format(
                    "%s worker %s", spawn.getMnemonic(), spawn.getResourceOwner().describe()))) {

      try (var s = Profiler.instance().profile("updateRunfiles")) {
        List<RunfilesTree> runfilesTrees = new ArrayList<>();
        for (ActionInput toolFile : spawn.getToolFiles().toList()) {
          if ((toolFile instanceof Artifact) && ((Artifact) toolFile).isRunfilesTree()) {
            runfilesTrees.add(
                context.getInputMetadataProvider().getRunfilesMetadata(toolFile).getRunfilesTree());
          }
        }
        runfilesTreeUpdater.updateRunfiles(runfilesTrees);
      }

      InputMetadataProvider inputFileCache = context.getInputMetadataProvider();

      SortedMap<PathFragment, ActionInput> inputMapping =
          context.getInputMapping(/* willAccessRepeatedly= */ true);

      SandboxInputs inputFiles;
      try (SilentCloseable c1 =
          Profiler.instance().profile(ProfilerTask.WORKER_SETUP, "Setting up inputs")) {
        inputFiles =
            SandboxHelpers.processInputFiles(inputMapping, execRoot);
      }
      SandboxOutputs outputs = SandboxHelpers.getOutputs(spawn);

      WorkerParser.WorkerConfig workerConfig;
      WarmToolProof checked = null;
      Map<String, String> executionInfo = spawn.getExecutionInfo();
      if (executionInfo.containsKey(CLONE_PRIVATE_BOOTSTRAP)
          && !"1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP))) {
        throw new IOException("Invalid clone-private worker bootstrap marker; expected 1");
      }
      if (executionInfo.containsKey(CLONE_PRIVATE_SASS_PAIR)
          && (!"1".equals(executionInfo.get(CLONE_PRIVATE_SASS_PAIR))
              || !"1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP))
              || !hasDeclaredSassPair(spawn)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR))) {
        throw new IOException("Invalid clone-private Sass pair marker; both markers must be declared");
      }
      if (executionInfo.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR)
          && (!"1".equals(executionInfo.get(CLONE_PRIVATE_SASS_PROJECT_PAIR))
              || !"1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP))
              || !hasDeclaredSassProjectPair(spawn)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SWC_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR))) {
        throw new IOException("Invalid clone-private Sass project pair marker");
      }
      if (executionInfo.containsKey(CLONE_PRIVATE_SWC_PAIR)
          && (!"1".equals(executionInfo.get(CLONE_PRIVATE_SWC_PAIR))
              || !"1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP))
              || !hasDeclaredSwcPair(spawn)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR))) {
        throw new IOException("Invalid clone-private SWC pair marker; both markers must be declared");
      }
      if (executionInfo.containsKey(CLONE_PRIVATE_SWC_ADDON_PAIR)
          && (!"1".equals(executionInfo.get(CLONE_PRIVATE_SWC_ADDON_PAIR))
              || !"1".equals(executionInfo.get(CLONE_PRIVATE_BOOTSTRAP))
              || !hasDeclaredSwcAddonPair(spawn)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SASS_PROJECT_PAIR)
              || executionInfo.containsKey(CLONE_PRIVATE_SWC_PAIR))) {
        throw new IOException("Invalid clone-private SWC addon pair marker; both markers must be declared");
      }
      if (acceptsClonePrivateBootstrap(executionInfo)) {
        if (!hasDeclaredClonePrivateBootstrap(spawn)) {
          throw new IOException("Clone-private worker requires an action-declared bootstrap marker");
        }
        if (OS.getCurrent() != OS.DARWIN) {
          throw new IOException("Clone-private worker bootstrap requires macOS");
        }
        Label target = spawn.getTargetLabel();
        String configuration = spawn.getConfigurationChecksum();
        if (target == null || configuration == null || configuration.isEmpty()
            || configuration.length() > 256) {
          throw new IOException("Clone-private worker bootstrap requires a configured target");
        }
        String cohort = configuration + "/" + spawn.getExecutionPlatformLabel();
        ClonePrivateProofKey proofKey = new ClonePrivateProofKey(target, cohort);
        SortedMap<PathFragment, ActionInput> toolMapping = inputMapping;
        checked = verifiedToolProofs.singleFlight(
            proofKey,
            () -> {
              long generation = verifiedToolProofs.generation();
              WarmToolProof previous = verifiedToolProofs.get(proofKey);
              if (previous != null
                  && !previous.matchesTrustedRepoContentsRoot(trustedRepoContentsRoot)) {
                previous = null;
              }
              WarmToolProof current =
                  captureCheckedTools(spawn, toolMapping, inputFiles, inputFileCache, previous);
              // No failed or interrupted action may replace a valid cached proof.
              if (Thread.currentThread().isInterrupted()) {
                throw new InterruptedException("Interrupted after clone-private tool verification");
              }
              verifiedToolProofs.putIfCurrent(proofKey, current, generation);
              return current;
            },
            () -> captureCheckedTools(spawn, toolMapping, inputFiles, inputFileCache, null));
        workerConfig = workerParser.compute(spawn, context, checked.snapshot(), target, cohort);
      } else {
        workerConfig = workerParser.compute(spawn, context);
      }
      WorkerKey key = workerConfig.getWorkerKey();
      checkedSwcAddonPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);
      checkedSwcPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);
      checkedSassPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);
      checkedSassProjectPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);
      List<String> flagFiles = workerConfig.getFlagFiles();

      DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs = null;
      Duration prefetchedInputsTime = null;
      if (key.isClonePrivate()) {
        // Use the same detached mapping for eligibility and the eventual WorkRequest.
        inputMapping = Collections.unmodifiableSortedMap(new TreeMap<>(inputMapping));
        Set<PathFragment> requestFlags = new HashSet<>();
        for (var entry : inputMapping.entrySet()) {
          if (entry.getValue() instanceof VirtualActionInput
              && !key.getClonePrivateTools().tools().containsKey(entry.getKey())) {
            requestFlags.add(entry.getKey());
          }
        }
        PrefetchedCloneInputs selected;
        try (var ignored = Profiler.instance().profile("clone-private mapped input selection")) {
          selected =
              prefetchAndSplitClonePrivateInputs(
                  context, inputMapping, inputFiles, inputFileCache, execRoot,
                  key.getClonePrivateTools(), requestFlags, flagFiles, trustedRepoContentsRoot);
        }
        prefetchedInputsTime = selected.prefetchTime();
        if (selected.inputs().isEmpty()) {
          throw new IOException("Clone-private worker requires fully declared private inputs");
        }
        cloneInputs = selected.inputs().get();
      }

      spawnMetrics =
          SpawnMetrics.Builder.forWorkerExec()
              .setInputFiles(inputFiles.getFiles().size() + inputFiles.getSymlinks().size());
      ClonePrivateToolProofStore.Registration registration =
          key.isClonePrivate() && clonePrivateToolProofs != null
              ? clonePrivateToolProofs.register(
                  key.getClonePrivateTarget(), key.getClonePrivateCohort(), checked)
              : null;
      try {
        response =
            execInWorker(
                spawn, key, context, inputFiles, outputs, flagFiles, inputFileCache, spawnMetrics,
                cloneInputs, inputMapping, registration, prefetchedInputsTime);
      } finally {
        if (registration != null) {
          registration.close();
        }
      }

      FileOutErr outErr = context.getFileOutErr();
      response.getOutputBytes().writeTo(outErr.getErrorStream());
    }
    Duration wallTime = Duration.between(startTime, Instant.now());

    int exitCode = response.getExitCode();
    SpawnResult.Builder builder =
        getSpawnResultBuilder(context)
            .setExitCode(exitCode)
            .setStatus(exitCode == 0 ? Status.SUCCESS : Status.NON_ZERO_EXIT)
            .setStartTime(startTime)
            .setWallTimeInMs((int) wallTime.toMillis())
            .setSpawnMetrics(spawnMetrics.setTotalTime(wallTime).build());
    if (exitCode != 0) {
      builder.setFailureDetail(
          FailureDetail.newBuilder()
              .setMessage("worker spawn failed for " + spawn.getMnemonic())
              .setSpawn(
                  FailureDetails.Spawn.newBuilder()
                      .setCode(FailureDetails.Spawn.Code.NON_ZERO_EXIT)
                      .setSpawnExitCode(exitCode))
              .build());
    }
    return builder.build();
  }

  record PrefetchedCloneInputs(
      Optional<DarwinCloneWorkerMappedInputs.SplitInputs> inputs, Duration prefetchTime) {}

  static PrefetchedCloneInputs prefetchAndSplitClonePrivateInputs(
      SpawnExecutionContext context,
      SortedMap<PathFragment, ActionInput> mapping,
      SandboxInputs inputs,
      InputMetadataProvider metadata,
      Path execRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlags,
      List<String> flagFiles,
      @Nullable Path trustedRepoContentsRoot)
      throws ExecException, IOException, InterruptedException {
    // Reject declaration-only mismatches without downloading remote regular inputs. The full
    // split still runs after prefetch to validate materialized files and nested @ arguments.
    if (!DarwinCloneWorkerMappedInputs.maySplitBeforePrefetch(
        mapping, inputs, execRoot, tools, requestFlags, flagFiles)) {
      return new PrefetchedCloneInputs(Optional.empty(), Duration.ZERO);
    }
    Stopwatch stopwatch = Stopwatch.createStarted();
    try (SilentCloseable ignored =
        Profiler.instance().profile(ProfilerTask.WORKER_SETUP, "Preparing inputs")) {
      context.prefetchInputsAndWait();
    }
    Duration prefetchTime = stopwatch.elapsed();
    return new PrefetchedCloneInputs(
        DarwinCloneWorkerMappedInputs.split(
            mapping, inputs, metadata, execRoot, tools, requestFlags, flagFiles,
            trustedRepoContentsRoot),
        prefetchTime);
  }

  private WarmToolProof captureCheckedTools(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> mapping,
      SandboxInputs inputs,
      InputMetadataProvider metadata,
      @Nullable WarmToolProof previous)
      throws IOException, InterruptedException {
    try (SilentCloseable ignored =
        Profiler.instance().profile(
            previous == null
                ? "clone-private cold tool capture"
                : "clone-private warm tool capture")) {
      return previous == null
          ? DarwinCloneWorkerTools.captureColdVerified(
              spawn, mapping, inputs, metadata, execRoot, trustedRepoContentsRoot)
          : DarwinSealedWorkerToolCandidate.matches(
              true, spawn, mapping, inputs, metadata, execRoot,
              previous, previous.snapshot())
              ? previous
              : DarwinCloneWorkerTools.verifyWarm(
                  spawn, mapping, inputs, metadata, execRoot,
                  trustedRepoContentsRoot, previous);
    }
  }

  private WorkRequest createWorkRequest(
      Spawn spawn,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      List<String> flagfiles,
      Map<VirtualActionInput, byte[]> virtualInputDigests,
      InputMetadataProvider inputFileCache,
      WorkerKey key,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs,
      @Nullable SortedMap<PathFragment, ActionInput> cloneInputMapping)
      throws IOException, InterruptedException {
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    if (key.isClonePrivate()) {
      if (cloneInputs == null || cloneInputMapping == null) {
        throw new IOException("Clone-private worker has no validated input mapping");
      }
      requestBuilder.addAllArguments(cloneInputs.expandedArguments());
      addClonePrivateRequestInputs(requestBuilder, cloneInputMapping, cloneInputs, inputFileCache);
    } else {
      for (String flagfile : flagfiles) {
        expandArgument(inputFiles, flagfile, requestBuilder);
      }
      List<ActionInput> inputs =
          InputMetadataProvider.expandArtifacts(
              context.getInputMetadataProvider(),
              spawn.getInputFiles().flatten(),
              /* keepEmptyTreeArtifacts= */ false,
              /* keepRunfilesTrees= */ false);

      for (ActionInput input : inputs) {
        byte[] digestBytes;
        if (input instanceof VirtualActionInput) {
          digestBytes =
              checkNotNull(virtualInputDigests.get(input), "missing metadata for virtual input");
        } else {
          FileArtifactValue metadata =
              checkNotNull(inputFileCache.getInputMetadata(input), "missing metadata for input");
          digestBytes = metadata.getDigest();
        }
        requestBuilder
            .addInputsBuilder()
            .setPath(StringEncoding.internalToUnicode(input.getExecPathString()))
            .setDigest(requestDigest(digestBytes));
      }
    }
    if (workerOptions.getWorkerVerbose()) {
      requestBuilder.setVerbosity(VERBOSE_LEVEL);
    }
    if (key.isMultiplex() || key.isClonePrivate()) {
      requestBuilder.setRequestId(requestIdCounter.getAndIncrement());
    }
    return requestBuilder.build();
  }

  private static ByteString requestDigest(@Nullable byte[] digestBytes) {
    return digestBytes == null || digestBytes.length == 0
        ? ByteString.EMPTY
        : DigestUtils.toHexByteString(digestBytes);
  }

  @VisibleForTesting
  static void addClonePrivateRequestInputs(
      WorkRequest.Builder request,
      SortedMap<PathFragment, ActionInput> mapping,
      DarwinCloneWorkerMappedInputs.SplitInputs split,
      InputMetadataProvider metadataProvider)
      throws IOException {
    Map<PathFragment, byte[]> regularDigests = split.regular().copyDigestsForStager();
    Map<PathFragment, Path> toolFiles = split.tools().getFiles();
    Map<PathFragment, PathFragment> toolLinks = split.tools().getSymlinks();
    Map<PathFragment, Path> flags = split.requestFlagFiles().getFiles();
    Map<VirtualActionInput, byte[]> flagDigests =
        split.requestFlagFiles().getVirtualInputDigests();
    Set<PathFragment> declared = new HashSet<>(regularDigests.keySet());
    if (!Collections.disjoint(declared, toolFiles.keySet())
        || !Collections.disjoint(declared, toolLinks.keySet())
        || !Collections.disjoint(declared, flags.keySet())) {
      throw new IOException("Overlapping clone-private input destinations");
    }
    declared.addAll(toolFiles.keySet());
    if (!Collections.disjoint(declared, toolLinks.keySet())
        || !Collections.disjoint(declared, flags.keySet())) {
      throw new IOException("Overlapping clone-private input destinations");
    }
    declared.addAll(toolLinks.keySet());
    if (!Collections.disjoint(declared, flags.keySet())) {
      throw new IOException("Overlapping clone-private input destinations");
    }
    declared.addAll(flags.keySet());
    if (!declared.equals(mapping.keySet())
        || !regularDigests.keySet().equals(split.regular().inputs().getFiles().keySet())) {
      throw new IOException("Clone-private request differs from validated input mapping");
    }
    for (var entry : mapping.entrySet()) {
      PathFragment destination = entry.getKey();
      ActionInput input = entry.getValue();
      byte[] digestBytes;
      if (regularDigests.containsKey(destination)) {
        if (input == null || input instanceof VirtualActionInput
            || !split.regular().inputs().getFiles().containsKey(destination)) {
          throw new IOException("Invalid clone-private regular request input");
        }
        digestBytes = regularDigests.get(destination);
      } else if (flags.containsKey(destination)) {
        if (!(input instanceof VirtualActionInput virtual)
            || !destination.equals(virtual.getExecPath())
            || !flagDigests.containsKey(virtual)) {
          throw new IOException("Invalid clone-private request flag input");
        }
        digestBytes = flagDigests.get(virtual);
      } else if (toolFiles.containsKey(destination) || toolLinks.containsKey(destination)) {
        if (input == null) {
          throw new IOException("Invalid clone-private tool request input");
        }
        if (input instanceof VirtualActionInput virtual) {
          if (!toolFiles.containsKey(destination) || toolFiles.get(destination) != null) {
            throw new IOException("Invalid clone-private virtual tool input");
          }
          digestBytes = new byte[0];
        } else {
          FileArtifactValue metadata = metadataProvider.getInputMetadata(input);
          if (metadata == null) {
            throw new IOException("Missing clone-private tool input metadata");
          }
          digestBytes = metadata.getDigest();
        }
      } else {
        throw new IOException("Undeclared clone-private request input");
      }
      request.addInputsBuilder()
          .setPath(StringEncoding.internalToUnicode(destination.getPathString()))
          .setDigest(requestDigest(digestBytes));
    }
  }

  @VisibleForTesting
  WorkRequest createCancelRequest(int requestId) {
    WorkRequest.Builder cancelRequestBuilder =
        WorkRequest.newBuilder().setRequestId(requestId).setCancel(true);
    if (workerOptions.getWorkerVerbose()) {
      cancelRequestBuilder.setVerbosity(VERBOSE_LEVEL);
    }
    return cancelRequestBuilder.build();
  }

  /**
   * Recursively expands arguments by replacing @filename args with the contents of the referenced
   * files. The @ itself can be escaped with @@. This deliberately does not expand --flagfile= style
   * arguments, because we want to get rid of the expansion entirely at some point in time.
   *
   * <p>Also check that the argument is not an external repository label, because they start with
   * `@` and are not flagfile locations.
   *
   * @param inputs the inputs to locate flag files in.
   * @param arg the argument to expand.
   * @param requestBuilder the WorkRequest to whose arguments the expanded arguments will be added.
   * @throws java.io.IOException if one of the files containing options cannot be read.
   */
  static void expandArgument(SandboxInputs inputs, String arg, WorkRequest.Builder requestBuilder)
      throws IOException, InterruptedException {
    if (arg.startsWith("@") && !arg.startsWith("@@") && !isExternalRepositoryLabel(arg)) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      String argValue = arg.substring(1);
      Path path = inputs.getFiles().get(PathFragment.create(argValue));
      if (path == null) {
        throw new IOException(
            String.format(
                "Failed to read @-argument '%s': file is not a declared input", argValue));
      }
      try {
        for (String line : FileSystemUtils.readLines(path, UTF_8)) {
          expandArgument(inputs, line, requestBuilder);
        }
      } catch (IOException e) {
        throw new IOException(
            String.format(
                "Failed to read @-argument '%s' from file '%s'.", argValue, path.getPathString()),
            e);
      }
    } else {
      requestBuilder.addArguments(arg);
    }
  }

  private static boolean isExternalRepositoryLabel(String arg) {
    return arg.matches("^@.*//.*");
  }

  private static UserExecException createEmptyResponseException(Path logfile) {
    String message =
        ErrorMessage.builder()
            .message("Worker process did not return a WorkResponse:")
            .logFile(logfile)
            .logSizeLimit(8192)
            .build()
            .toString();
    return createUserExecException(message, Code.NO_RESPONSE);
  }

  private static UserExecException createUnparsableResponseException(
      String recordingStreamMessage, Path logfile, Exception e) {
    String message =
        ErrorMessage.builder()
            .message(
                "Worker process returned an unparseable WorkResponse!\n\n"
                    + "Did you try to print something to stdout? Workers aren't allowed to "
                    + "do this, as it breaks the protocol between Bazel and the worker "
                    + "process.\n\n"
                    + "---8<---8<--- Start of response ---8<---8<---\n"
                    + recordingStreamMessage
                    + "---8<---8<--- End of response ---8<---8<---\n\n")
            .logFile(logfile)
            .logSizeLimit(8192)
            .exception(e)
            .build()
            .toString();
    return createUserExecException(message, Code.PARSE_RESPONSE_FAILURE);
  }

  @SuppressWarnings(
      "Finally") // We want to return response only if worker successfully returned to the pool
  WorkResponse execInWorker(
      Spawn spawn,
      WorkerKey key,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      List<String> flagFiles,
      InputMetadataProvider inputFileCache,
      SpawnMetrics.Builder spawnMetrics)
      throws ExecException, IOException, InterruptedException {
    return execInWorker(
        spawn, key, context, inputFiles, outputs, flagFiles, inputFileCache, spawnMetrics, null);
  }

  @VisibleForTesting
  WorkResponse execInWorker(
      Spawn spawn,
      WorkerKey key,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      List<String> flagFiles,
      InputMetadataProvider inputFileCache,
      SpawnMetrics.Builder spawnMetrics,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs)
      throws ExecException, IOException, InterruptedException {
    return execInWorker(
        spawn, key, context, inputFiles, outputs, flagFiles, inputFileCache, spawnMetrics,
        cloneInputs, new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR));
  }

  @VisibleForTesting
  WorkResponse execInWorker(
      Spawn spawn,
      WorkerKey key,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      List<String> flagFiles,
      InputMetadataProvider inputFileCache,
      SpawnMetrics.Builder spawnMetrics,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs,
      SortedMap<PathFragment, ActionInput> inputMapping)
      throws ExecException, IOException, InterruptedException {
    return execInWorker(
        spawn, key, context, inputFiles, outputs, flagFiles, inputFileCache, spawnMetrics,
        cloneInputs, inputMapping, null);
  }

  @VisibleForTesting
  WorkResponse execInWorker(
      Spawn spawn,
      WorkerKey key,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      List<String> flagFiles,
      InputMetadataProvider inputFileCache,
      SpawnMetrics.Builder spawnMetrics,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs,
      SortedMap<PathFragment, ActionInput> inputMapping,
      @Nullable ClonePrivateToolProofStore.Registration registration)
      throws ExecException, IOException, InterruptedException {
    return execInWorker(
        spawn, key, context, inputFiles, outputs, flagFiles, inputFileCache, spawnMetrics,
        cloneInputs, inputMapping, registration, null);
  }

  private WorkResponse execInWorker(
      Spawn spawn,
      WorkerKey key,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      List<String> flagFiles,
      InputMetadataProvider inputFileCache,
      SpawnMetrics.Builder spawnMetrics,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs,
      SortedMap<PathFragment, ActionInput> inputMapping,
      @Nullable ClonePrivateToolProofStore.Registration registration,
      @Nullable Duration prefetchedInputsTime)
      throws ExecException, IOException, InterruptedException {
    WorkerOwner workerOwner = null;
    WorkResponse response;
    WorkRequest request;
    ActionExecutionMetadata owner = spawn.getResourceOwner();
    ImmutableMap<VirtualActionInput, byte[]> virtualInputDigests =
        inputFiles.getVirtualInputDigests();

    Stopwatch setupInputsStopwatch = Stopwatch.createStarted();
    boolean hasOutputFileLock = false;
    ClonePrivateSwcFallbackException fallback = null;
    boolean swcPair = checkedSwcAddonPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled)
        || checkedSwcPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);
    boolean sassPair = checkedSassPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled)
        || checkedSassProjectPairAction(spawn, key, outputs, clonePrivateBootstrapEnabled);

    if (prefetchedInputsTime == null) {
      try (SilentCloseable c =
          Profiler.instance().profile(ProfilerTask.WORKER_SETUP, "Preparing inputs")) {
        context.prefetchInputsAndWait();
      }
    }
    Duration setupInputsTime = setupInputsStopwatch.elapsed();
    if (prefetchedInputsTime != null) {
      setupInputsTime = setupInputsTime.plus(prefetchedInputsTime);
    }
    spawnMetrics.setSetupTime(setupInputsTime);

    Stopwatch queueStopwatch = Stopwatch.createStarted();
    ResourceSet resourceSet =
        ResourceSet.create(
            spawn.getLocalResources().getResources(),
            spawn.getLocalResources().getLocalTestCount(),
            key);

    // Worker doesn't automatically return to pool after closing of the handle.
    ResourceHandle handle = null;
    boolean completed = false;
    try {
      try {
        handle =
            resourceManager.acquireResources(
                owner,
                resourceSet,
                context.speculating() ? ResourcePriority.DYNAMIC_WORKER : ResourcePriority.LOCAL);
      } finally {
        // Borrow may have happened on a different thread; it has completed even on failure.
        if (registration != null) {
          registration.close();
        }
      }
      workerOwner = new WorkerOwner(handle.getWorker());
      workerOwner.getWorker().setReporter(workerOptions.getWorkerVerbose() ? reporter : null);
      request =
          createWorkRequest(
              spawn, context, inputFiles, flagFiles, virtualInputDigests, inputFileCache, key,
              cloneInputs, inputMapping);

      // We acquired a worker and resources -- mark that as queuing time.
      spawnMetrics.setQueueTime(queueStopwatch.elapsed());
      response =
          executeRequest(
              spawn, context, inputFiles, outputs, workerOwner, key, request, spawnMetrics, handle,
              cloneInputs, sassPair, swcPair);

      if (response == null) {
        throw createEmptyResponseException(workerOwner.getWorker().getLogFile());
      }

      if (response.getWasCancelled()) {
        throw createUserExecException(
            "Received cancel response for " + response.getRequestId() + " without having cancelled",
            Code.FINISH_FAILURE);
      }

      boolean fallbackReply =
          response.getClonePrivateFallbackReasonValue() != 0
              || (key.isClonePrivate()
                  && DarwinCloneSingleplexWorker.nativeSwcStartup(key.getArgs())
                  && response.getExitCode() == 125);
      if (fallbackReply) {
        if (!key.isClonePrivate()
            || !(workerOwner.getWorker() instanceof DarwinCloneSingleplexWorker nativeWorker)
            || !nativeWorker.isNativeSwc()
            || !DarwinCloneSingleplexWorker.nativeSwcStartup(key.getArgs())
            || !DarwinCloneSingleplexWorker.validFallbackResponse(
                request.getRequestId(), response)) {
          throw createUserExecException(
              "Invalid clone-private SWC fallback response", Code.FINISH_FAILURE);
        }
        fallback =
            new ClonePrivateSwcFallbackException(ImmutableList.copyOf(request.getArgumentsList()));
      }

      if (response.hasInlineSourceMap() && !sassPair && !swcPair) {
        throw createUserExecException(
            "Unmarked worker returned an inline source map", Code.FINISH_FAILURE);
      }

      if (key.isClonePrivate()
          && !fallbackReply
          && !validClonePrivateResponse(request, response, outputs, sassPair, swcPair)) {
        throw createUserExecException(
            "Clone-private worker returned an unsupported or mismatched inline output",
            Code.FINISH_FAILURE);
      }

      try (SilentCloseable c =
          Profiler.instance()
              .profile(
                  ProfilerTask.WORKER_COPYING_OUTPUTS,
                  String.format(
                      "Worker #%d copying output files", workerOwner.getWorker().getWorkerId()))) {
        if (workerOwner.getWorker() != null) {
          Stopwatch processOutputsStopwatch = Stopwatch.createStarted();
          if (!fallbackReply) {
            context.lockOutputFiles(response.getExitCode(), response.getOutput(), null);
            hasOutputFileLock = true;
          }
          workerOwner.getWorker().finishExecution(execRoot, outputs);
          WorkerProcessMetricsCollector.instance()
              .onWorkerFinishExecution(workerOwner.getWorker().getProcessId());
          spawnMetrics.setProcessOutputsTime(processOutputsStopwatch.elapsed());
        } else {
          throw createUserExecException(
              "The response finished successfully, but worker is taken by finishAsync",
              Code.FINISH_FAILURE);
        }
      } catch (IOException e) {
        restoreInterrupt(e);
        String message =
            ErrorMessage.builder()
                .message("IOException while finishing worker execution:")
                .logFile(workerOwner.getWorker().getLogFile())
                .exception(e)
                .build()
                .toString();
        throw createUserExecException(message, Code.FINISH_FAILURE);
      }
      completed = true;

    } catch (IOException e) {
      restoreInterrupt(e);
      String message = "IOException during worker execution:";
      throw createUserExecException(e, message, Code.BORROW_FAILURE);
    } catch (UserExecException | InterruptedException e) {
      Worker worker = (workerOwner == null) ? null : workerOwner.getWorker();
      if (handle != null && worker != null) {
        try {
          if (e instanceof InterruptedException && context.speculating() && !key.isClonePrivate()) {
            // When interrupted, we don't want to invalidate and kill the worker only to start it up
            // later again (in dynamic execution). Clone-private workers cannot be reused after an
            // uncertain request: its inputs and outputs may still be accessed by that process.
            handle.close();
          } else {
            handle.invalidateAndClose(e);
          }
          if (!hasOutputFileLock && worker.getExitValue().isPresent()) {
            // If the worker has died, we take the lock to a) fail earlier and b) have a chance
            // to let the other dynamic execution branch take over if the error can be ignored.
            context.lockOutputFiles(worker.getExitValue().get(), e.getMessage(), null);
          }
        } catch (IOException e1) {
          // The original exception is more important / helpful, so we'll just ignore this one.
          restoreInterrupt(e1);
        } finally {
          workerOwner.setWorker(null);
        }
      }
      throw e;
    } finally {
      // if worker owner haven't initialized or we still haven't relased worker, than we need to
      // return resources.
      if (handle != null && (workerOwner == null || workerOwner.getWorker() != null)) {
        try {
          if (key.isClonePrivate() && !completed && workerOwner != null) {
            // A failed request or promotion must never return an uncertain private tree to the
            // pool, including failures before executeRequest and unchecked protocol failures.
            handle.invalidateAndClose(null);
          } else {
            handle.close();
          }
        } catch (IOException e) {
          restoreInterrupt(e);
          String message = "IOException while returning a worker from the pool:";
          throw createUserExecException(e, message, Code.BORROW_FAILURE);
        }
      }
    }
    if (fallback != null) {
      throw fallback;
    }
    return response;
  }

  private static boolean validClonePrivateResponse(
      WorkRequest request, WorkResponse response, SandboxOutputs outputs,
      boolean sassPair, boolean swcPair) {
    if (sassPair || swcPair) {
      return (sassPair
              ? DarwinCloneSingleplexWorker.validSassPairResponse(request.getRequestId(), response)
              : DarwinCloneSingleplexWorker.validSwcPairResponse(request.getRequestId(), response))
          && outputs.files().size() == 2 && outputs.dirs().isEmpty();
    }
    if (response.getRequestId() != request.getRequestId()
        || response.hasInlineSourceMap()
        || response.hasInlineOutput() != (response.getExitCode() == 0)) {
      return false;
    }
    if (!response.hasInlineOutput()) {
      return true;
    }
    if (response.getInlineOutput().size() > 1024 * 1024
        || outputs.files().size() != 1
        || !outputs.dirs().isEmpty()) {
      return false;
    }
    Map.Entry<PathFragment, PathFragment> output = outputs.files().entrySet().iterator().next();
    return output.getKey().equals(output.getValue());
  }

  /**
   * Executes worker request in worker, waits until the response is ready. Worker and resources
   * should be allocated before call.
   */
  private WorkResponse executeRequest(
      Spawn spawn,
      SpawnExecutionContext context,
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      WorkerOwner workerOwner,
      WorkerKey key,
      WorkRequest request,
      SpawnMetrics.Builder spawnMetrics,
      ResourceHandle handle,
      @Nullable DarwinCloneWorkerMappedInputs.SplitInputs cloneInputs,
      boolean sassPair, boolean swcPair)
      throws ExecException, InterruptedException {
    WorkResponse response;
    context.report(SpawnExecutingEvent.create(key.getWorkerTypeName()));
    Worker worker = workerOwner.getWorker();

    try (SilentCloseable c =
        Profiler.instance()
            .profile(
                ProfilerTask.WORKER_SETUP,
                String.format("Worker #%d preparing execution", worker.getWorkerId()))) {
      // We consider `prepareExecution` to be also part of setup.
      Stopwatch prepareExecutionStopwatch = Stopwatch.createStarted();
      if (key.isClonePrivate()) {
        if (cloneInputs == null) {
          throw new IOException("Clone-private worker has no validated input split");
        }
        if (sassPair) {
          if (!(worker instanceof DarwinCloneSingleplexWorker privateWorker)) {
            throw new IOException("Sass pair requires a clone-private singleplex worker");
          }
          privateWorker.enableSassPairForAction();
        } else if (swcPair) {
          if (!(worker instanceof DarwinCloneSingleplexWorker privateWorker)) {
            throw new IOException("SWC pair requires a clone-private singleplex worker");
          }
          privateWorker.enableSwcPairForAction();
        }
        worker.prepareClonePrivateExecution(cloneInputs, outputs, context.getClientEnv());
      } else {
        worker.prepareExecution(
            inputFiles, outputs, key.getWorkerFilesWithDigests().keySet(), context.getClientEnv());
      }
      initializeMetrics(key, worker);
      spawnMetrics.addSetupTime(prepareExecutionStopwatch.elapsed());
    } catch (IOException e) {
      restoreInterrupt(e);
      String message =
          ErrorMessage.builder()
              .message("IOException while preparing the execution environment of a worker:")
              .logFile(worker.getLogFile())
              .exception(e)
              .build()
              .toString();
      throw createUserExecException(message, Code.PREPARE_FAILURE);
    }

    Stopwatch executionStopwatch = Stopwatch.createStarted();
    try (SilentCloseable c =
        Profiler.instance().profile(ProfilerTask.WORKER_SETUP, "sending request")) {
      worker.putRequest(request);
    } catch (IOException e) {
      restoreInterrupt(e);
      String message =
          ErrorMessage.builder()
              .message(
                  "Worker process quit or closed its stdin stream when we tried to send a"
                      + " WorkRequest:")
              .logFile(worker.getLogFile())
              .exception(e)
              .build()
              .toString();
      throw createUserExecException(message, Code.REQUEST_FAILURE);
    }

    try (SilentCloseable c =
        Profiler.instance()
            .profile(
                ProfilerTask.WORKER_WORKING,
                String.format("Worker #%d working", worker.getWorkerId()))) {
      response = worker.getResponse(request.getRequestId());
    } catch (InterruptedException e) {
      if (worker.isSandboxed() && !key.isClonePrivate()) {
        // Sandboxed workers can safely finish their work async.
        finishWorkAsync(
            worker,
            request,
            workerOptions.getWorkerCancellation() && Spawns.supportsWorkerCancellation(spawn),
            handle);
        workerOwner.setWorker(null);
        resourceManager.releaseResourceOwnership();
      }
      throw e;
    } catch (IOException e) {
      restoreInterrupt(e);
      // If protobuf or json reader couldn't parse the response, try to print whatever the
      // failing worker wrote to stdout - it's probably a stack trace or some kind of error
      // message that will help the user figure out why the compiler is failing.
      String recordingStreamMessage = worker.getRecordingStreamMessage();
      if (recordingStreamMessage.isEmpty()) {
        throw createEmptyResponseException(worker.getLogFile());
      } else {
        throw createUnparsableResponseException(recordingStreamMessage, worker.getLogFile(), e);
      }
    }

    spawnMetrics.setExecutionWallTime(executionStopwatch.elapsed());

    return response;
  }

  private void initializeMetrics(WorkerKey workerKey, Worker worker) {
    this.metricsCollector.registerWorker(
        worker.getWorkerId(),
        worker.getProcessId(),
        worker.getStatus(),
        workerKey.getMnemonic(),
        workerKey.isMultiplex(),
        workerKey.isSandboxed(),
        workerKey.hashCode(),
        worker.getCgroup());
  }

  /**
   * Starts a thread to collect the response from a worker when it's no longer of interest.
   *
   * <p>This can happen either when we lost the race in dynamic execution or the build got
   * interrupted. This takes ownership of the worker for purposes of returning it to the worker
   * pool.
   */
  private void finishWorkAsync(
      Worker worker, WorkRequest request, boolean canCancel, ResourceHandle resourceHandle) {
    Thread reaper =
        new Thread(
            () -> {
              resourceManager.acquireResourceOwnership();

              Worker w = worker;
              try {
                if (canCancel) {
                  WorkRequest cancelRequest = createCancelRequest(request.getRequestId());
                  w.putRequest(cancelRequest);
                }
                w.getResponse(request.getRequestId());
              } catch (IOException | InterruptedException e1) {
                // If this happens, we either can't trust the output of the worker, or we got
                // interrupted while handling being interrupted. In the latter case, let's stop
                // trying and just destroy the worker. If it's a singleplex worker, there will
                // be a dangling response that we don't want to keep trying to read, so we destroy
                // the worker.
                try {
                  resourceHandle.invalidateAndClose(e1);

                  w = null;

                } catch (IOException | InterruptedException e2) {
                  // The reaper thread can't do anything useful about this.
                }
              } finally {
                if (w != null) {
                  try {
                    resourceHandle.close();
                  } catch (IOException | InterruptedException | IllegalStateException e) {
                    // Error while returning worker to the pool. Could not do anything.
                  }
                }
              }
            },
            "AsyncFinish-Worker-" + worker.workerId);
    reaper.start();
  }

  /**
   * The structure helps to pass the worker's ownership from one function to another. If worker is
   * set to null, then the ownership is taken by another function. E.g. used in finishWorkAsync.
   */
  private static class WorkerOwner {
    Worker worker;

    public WorkerOwner(Worker worker) {
      this.worker = worker;
    }

    public void setWorker(Worker worker) {
      this.worker = worker;
    }

    public Worker getWorker() {
      return worker;
    }
  }

  private static void restoreInterrupt(IOException e) {
    if (e instanceof InterruptedIOException) {
      Thread.currentThread().interrupt();
    }
  }

  private static UserExecException createUserExecException(
      IOException e, String message, Code detailedCode) {
    return createUserExecException(
        ErrorMessage.builder().message(message).exception(e).build().toString(), detailedCode);
  }

  private static UserExecException createUserExecException(String message, Code detailedCode) {
    return new UserExecException(
        FailureDetail.newBuilder()
            .setMessage(message)
            .setWorker(FailureDetails.Worker.newBuilder().setCode(detailedCode))
            .build());
  }
}
