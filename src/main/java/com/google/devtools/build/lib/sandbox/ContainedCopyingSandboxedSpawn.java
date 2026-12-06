// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.sandbox;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.DarwinCloneFiles.Stat;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;

/** Copies Darwin sandbox inputs without creating links back to the host execroot. */
class ContainedCopyingSandboxedSpawn extends CopyingSandboxedSpawn {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final int CLONE_WORKERS = 16;
  private static final int CLONE_CHUNK_SIZE = 64;
  private static final int PARALLEL_OUTPUT_THRESHOLD = 8;
  private static final ExecutorService CLONE_POOL =
      Executors.newFixedThreadPool(
          CLONE_WORKERS, Thread.ofVirtual().name("sandbox-clone-", 0).factory());
  private final List<Path> clonedDirectories = Collections.synchronizedList(new ArrayList<>());
  private final List<Path> stagedSourceLinks = Collections.synchronizedList(new ArrayList<>());
  private final AtomicBoolean sourceLinkSeen = new AtomicBoolean();
  private final Map<PathFragment, SourceStamp> clonedSources =
      Collections.synchronizedMap(new HashMap<>());
  private final Map<PathFragment, SourceStamp> retainedSources = new HashMap<>();
  @Nullable private CloneSnapshot snapshot;
  @Nullable private Set<Path> declaredOutputSourcePaths;
  private final boolean trackForReuse;
  private final boolean restrictOutputLinksToStagedOutputs;
  private final boolean privateInlineSource;
  @Nullable private final Path protectedStageBase;
  private final String mnemonic;
  @Nullable private final Label targetLabel;

  ContainedCopyingSandboxedSpawn(
      Path sandboxPath,
      Path sandboxExecRoot,
      ImmutableList<String> arguments,
      ImmutableMap<String, String> environment,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<Path> writableDirs,
      TreeDeleter treeDeleter,
      @Nullable Path statisticsPath,
      String mnemonic,
      @Nullable Label targetLabel) {
    this(
        sandboxPath, sandboxExecRoot, arguments, environment, inputs, outputs, writableDirs,
        treeDeleter, statisticsPath, mnemonic, targetLabel, /* allowStash= */ true);
  }

  ContainedCopyingSandboxedSpawn(
      Path sandboxPath,
      Path sandboxExecRoot,
      ImmutableList<String> arguments,
      ImmutableMap<String, String> environment,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<Path> writableDirs,
      TreeDeleter treeDeleter,
      @Nullable Path statisticsPath,
      String mnemonic,
      @Nullable Label targetLabel,
      boolean allowStash) {
    this(
        sandboxPath, sandboxExecRoot, arguments, environment, inputs, outputs, writableDirs,
        treeDeleter, statisticsPath, mnemonic, targetLabel, allowStash,
        /* restrictOutputLinksToStagedOutputs= */ false);
  }

  ContainedCopyingSandboxedSpawn(
      Path sandboxPath,
      Path sandboxExecRoot,
      ImmutableList<String> arguments,
      ImmutableMap<String, String> environment,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<Path> writableDirs,
      TreeDeleter treeDeleter,
      @Nullable Path statisticsPath,
      String mnemonic,
      @Nullable Label targetLabel,
      boolean allowStash,
      boolean restrictOutputLinksToStagedOutputs) {
    this(
        sandboxPath, sandboxExecRoot, arguments, environment, inputs, outputs, writableDirs,
        treeDeleter, statisticsPath, mnemonic, targetLabel, allowStash,
        restrictOutputLinksToStagedOutputs, /* protectedStageBase= */ null);
  }

  ContainedCopyingSandboxedSpawn(
      Path sandboxPath,
      Path sandboxExecRoot,
      ImmutableList<String> arguments,
      ImmutableMap<String, String> environment,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<Path> writableDirs,
      TreeDeleter treeDeleter,
      @Nullable Path statisticsPath,
      String mnemonic,
      @Nullable Label targetLabel,
      boolean allowStash,
      boolean restrictOutputLinksToStagedOutputs,
      @Nullable Path protectedStageBase) {
    this(
        sandboxPath, sandboxExecRoot, arguments, environment, inputs, outputs, writableDirs,
        treeDeleter, statisticsPath, mnemonic, targetLabel, allowStash,
        restrictOutputLinksToStagedOutputs, protectedStageBase, /* privateInlineSource= */ false);
  }

  ContainedCopyingSandboxedSpawn(
      Path sandboxPath,
      Path sandboxExecRoot,
      ImmutableList<String> arguments,
      ImmutableMap<String, String> environment,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<Path> writableDirs,
      TreeDeleter treeDeleter,
      @Nullable Path statisticsPath,
      String mnemonic,
      @Nullable Label targetLabel,
      boolean allowStash,
      boolean restrictOutputLinksToStagedOutputs,
      @Nullable Path protectedStageBase,
      boolean privateInlineSource) {
    super(
        sandboxPath,
        sandboxExecRoot,
        arguments,
        environment,
        inputs,
        outputs,
        writableDirs,
        treeDeleter,
        /* sandboxDebugPath= */ null,
        statisticsPath,
        () -> {},
        mnemonic);
    if (privateInlineSource
        && (protectedStageBase == null
            || !restrictOutputLinksToStagedOutputs
            || !sandboxPath.equals(protectedStageBase.getChild("worker"))
            || !sandboxExecRoot.getParentDirectory().equals(protectedStageBase))) {
      throw new IllegalArgumentException("Inline output source must be a private worker sibling");
    }
    this.mnemonic = mnemonic;
    this.targetLabel = targetLabel;
    this.restrictOutputLinksToStagedOutputs = restrictOutputLinksToStagedOutputs;
    this.protectedStageBase = protectedStageBase;
    this.privateInlineSource = privateInlineSource;
    this.trackForReuse =
        allowStash && SandboxStash.gotInstance() && SandboxStash.useInMemoryStashes();
  }

  static void deleteClonePrivateExecroot(Path workerRoot) throws IOException {
    try {
      deleteClonedPath(workerRoot.getPathString(), "execroot");
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private static native void deleteClonedPath(String sandboxRoot, String relative)
      throws NativePosixFilesException;

  private static native boolean moveClonedOutput(
      String sandboxExecRoot, String sourceRelative, String hostExecRoot, String targetRelative)
      throws NativePosixFilesException;

  static native boolean promotePrivateStagedOutput(
      String stageRoot, String sourceRelative, String hostExecRoot, String targetRelative)
      throws NativePosixFilesException;

  static native boolean movePromotedOutput(
      String hostExecRoot, String sourceRelative, String stageRoot, String targetRelative)
      throws NativePosixFilesException;

  @Override
  public void copyOutputs(Path execRoot) throws IOException, InterruptedException {
    copyOutputs(execRoot, /* requireAllOutputs= */ false);
  }

  void copyRequiredOutputs(Path execRoot) throws IOException, InterruptedException {
    copyOutputs(execRoot, /* requireAllOutputs= */ true);
  }

  private void copyOutputs(Path execRoot, boolean requireAllOutputs)
      throws IOException, InterruptedException {
    String sourceRoot = sandboxExecRoot.getPathString();
    Path physicalExecRoot = execRoot.resolveSymbolicLinks();
    Path stageBase = sandboxPath.getParentDirectory();
    if (protectedStageBase != null) {
      if (protectedStageBase.isSymbolicLink()) {
        throw new IOException("Cloned output stage base must not be a symlink: " + protectedStageBase);
      }
      protectedStageBase.createDirectoryAndParents();
      FileStatus stat = protectedStageBase.statIfFound(Symlinks.NOFOLLOW);
      if (stat == null
          || !stat.isDirectory()
          || !protectedStageBase.resolveSymbolicLinks().equals(protectedStageBase)) {
        throw new IOException("Cloned output stage base must be physical: " + protectedStageBase);
      }
      stageBase = protectedStageBase;
    }
    // Only the action's sandbox is writable under the clone policy, not this private sibling.
    Path stageRoot = stageBase.getChild(".bazel-clone-output-stage-" + UUID.randomUUID());
    List<Map.Entry<PathFragment, PathFragment>> staged = new ArrayList<>();
    Map<PathFragment, PathFragment> recoveryPaths = new HashMap<>();
    stageRoot.createDirectory();
    Throwable failure = null;
    boolean retainStage = false;
    try {
      copyStagedOutputs(
          sourceRoot, physicalExecRoot, stageRoot, staged, recoveryPaths, requireAllOutputs);
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      failure = e;
      for (var output : staged) {
        PathFragment recovery = recoveryPaths.getOrDefault(output.getKey(), output.getKey());
        Path stagedPath = stageRoot.getRelative(recovery);
        Path sourcePath = sandboxExecRoot.getRelative(output.getValue());
        try {
          if (!moveClonedOutput(
              stageRoot.getPathString(), recovery.getPathString(), sourceRoot,
              output.getValue().getPathString())) {
            retainStage = true;
            e.addSuppressed(
                new IOException(
                    "Could not restore cloned output from "
                        + stagedPath
                        + " to "
                        + sourcePath
                        + ": staged output missing"));
          }
        } catch (NativePosixFilesException | RuntimeException | Error restoreFailure) {
          retainStage = true;
          e.addSuppressed(
              new IOException(
                  "Could not restore cloned output from " + stagedPath + " to " + sourcePath,
                  restoreFailure));
        }
      }
      if (retainStage) {
        e.addSuppressed(
            new IOException(
                "Cloned output recovery incomplete; private stage retained at " + stageRoot));
      }
      throw e;
    } finally {
      if (!retainStage) {
        try {
          cleanupPublishedStage(stageRoot);
        } catch (NativePosixFilesException e) {
          IOException cleanupFailure = new IOException("Could not clean up staged cloned outputs", e);
          if (failure != null) {
            failure.addSuppressed(cleanupFailure);
          } else {
            logger.atWarning().withCause(cleanupFailure).log(
                "Retaining private cloned output stage after publication: %s", stageRoot);
          }
        }
      }
    }
  }

  private void copyStagedOutputs(
      String sourceRoot,
      Path physicalExecRoot,
      Path stageRoot,
      List<Map.Entry<PathFragment, PathFragment>> staged,
      Map<PathFragment, PathFragment> recoveryPaths,
      boolean requireAllOutputs)
      throws IOException, InterruptedException {
    String targetRoot = physicalExecRoot.getPathString();
    List<Map.Entry<PathFragment, PathFragment>> declared = new ArrayList<>();
    for (var output : Iterables.concat(outputs.files().entrySet(), outputs.dirs().entrySet())) {
      declared.add(output);
    }
    boolean independent =
        declared.size() >= PARALLEL_OUTPUT_THRESHOLD
            && independentOutputPaths(declared, /* source= */ true)
            && independentOutputPaths(declared, /* source= */ false);
    try (var ignored = Profiler.instance().profile("sandbox.cloneOutputStage")) {
      if (independent) {
        stageOutputsInParallel(sourceRoot, stageRoot, declared, staged);
      } else {
        stageOutputsSequentially(sourceRoot, stageRoot, declared, staged);
      }
    }
    if (requireAllOutputs && staged.size() != declared.size()) {
      throw new IOException("Missing declared clone-private worker output during staging");
    }
    Set<PathFragment> stagedOutputs = new HashSet<>();
    for (var output : staged) {
      stagedOutputs.add(output.getKey());
    }
    try (var ignored = Profiler.instance().profile("sandbox.cloneOutputValidate")) {
      for (var output : staged) {
        PathFragment path = output.getKey();
        validateStagedOutput(
            stageRoot.getRelative(path),
            physicalExecRoot.getRelative(path),
            physicalExecRoot,
            stageRoot,
            stagedOutputs);
      }
    }

    boolean[] promoted = new boolean[staged.size()];
    boolean[] previous = new boolean[staged.size()];
    PathFragment backupRoot =
        staged.isEmpty()
            ? null
            : PathFragment.create(".bazel-clone-output-backup-" + UUID.randomUUID());
    try {
      try (var ignored = Profiler.instance().profile("sandbox.cloneOutputPublish")) {
        if (protectedStageBase != null
            && staged.size() >= PARALLEL_OUTPUT_THRESHOLD
            && independent) {
          publishOutputsInParallel(targetRoot, stageRoot, staged, backupRoot, previous, promoted);
        } else {
          for (int i = 0; i < staged.size(); i++) {
            if (Thread.interrupted()) {
              throw new InterruptedException("Interrupted moving cloned sandbox outputs");
            }
            publishOutput(targetRoot, stageRoot, staged.get(i), backupRoot, i, previous, promoted);
          }
        }
      }
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      boolean restored = true;
      Set<PathFragment> notMoved = new HashSet<>();
      for (int i = promoted.length - 1; i >= 0; i--) {
        if (!promoted[i]) {
          continue;
        }
        PathFragment path = staged.get(i).getKey();
        PathFragment recovery = PathFragment.create(".rollback-" + UUID.randomUUID());
        try {
          // Fallback promotion may leave its staged source behind; use an unoccupied name.
          if (!movePromotedOutput(
              targetRoot,
              path.getPathString(),
              stageRoot.getPathString(),
              recovery.getPathString())) {
            failure.addSuppressed(new IOException("Promoted cloned output disappeared: " + path));
            notMoved.add(path);
            restored = false;
          } else {
            recoveryPaths.put(path, recovery);
          }
        } catch (NativePosixFilesException | RuntimeException | Error moveFailure) {
          failure.addSuppressed(moveFailure);
          notMoved.add(path);
          restored = false;
        }
      }
      for (int i = previous.length - 1; i >= 0; i--) {
        if (!previous[i]) {
          continue;
        }
        PathFragment path = staged.get(i).getKey();
        PathFragment backup = backupRoot.getChild(Integer.toString(i));
        if (notMoved.stream().anyMatch(failed -> failed.startsWith(path) || path.startsWith(failed))) {
          // A failed move must not cause restoration to replace the unvalidated output.
          continue;
        }
        try {
          if (!moveClonedOutput(
              targetRoot,
              backup.getPathString(),
              targetRoot,
              path.getPathString())) {
            failure.addSuppressed(
                new IOException("Cloned output backup disappeared: " + backup));
            restored = false;
          }
        } catch (NativePosixFilesException | RuntimeException | Error restoreFailure) {
          failure.addSuppressed(restoreFailure);
          restored = false;
        }
      }
      if (restored && backupRoot != null) {
        try {
          deleteClonedPath(targetRoot, backupRoot.getPathString());
        } catch (NativePosixFilesException cleanupFailure) {
          failure.addSuppressed(cleanupFailure);
        }
      } else if (backupRoot != null) {
        failure.addSuppressed(
            new IOException(
                "Cloned output backups retained at " + physicalExecRoot.getRelative(backupRoot)));
      }
      if (failure instanceof InterruptedException e) {
        throw e;
      }
      if (failure instanceof IOException e) {
        throw e;
      }
      if (failure instanceof Error e) {
        throw e;
      }
      throw (RuntimeException) failure;
    }
    if (backupRoot != null) {
      try {
        cleanupPublishedBackup(targetRoot, backupRoot);
      } catch (NativePosixFilesException e) {
        logger.atWarning().withCause(e).log(
            "Retaining cloned output backups after publication: %s",
            physicalExecRoot.getRelative(backupRoot));
      }
    }
  }

  void cleanupPublishedStage(Path stageRoot) throws NativePosixFilesException {
    deleteClonedPath(stageRoot.getParentDirectory().getPathString(), stageRoot.getBaseName());
  }

  void cleanupPublishedBackup(String targetRoot, PathFragment backupRoot)
      throws NativePosixFilesException {
    deleteClonedPath(targetRoot, backupRoot.getPathString());
  }

  private void publishOutput(
      String targetRoot,
      Path stageRoot,
      Map.Entry<PathFragment, PathFragment> output,
      PathFragment backupRoot,
      int index,
      boolean[] previous,
      boolean[] promoted)
      throws IOException {
    PathFragment path = output.getKey();
    try {
      // The native move creates the backup directory under the denied host root via mkdirat.
      if (moveClonedOutput(
          targetRoot,
          path.getPathString(),
          targetRoot,
          backupRoot.getChild(Integer.toString(index)).getPathString())) {
        previous[index] = true;
      }
      beforeOutputPromotion(path);
      // The private stage has no action-writable aliases, even for a cloned output tree.
      boolean promotedPrivateOutput =
          protectedStageBase != null
              && promotePrivateStagedOutput(
                  stageRoot.getPathString(), path.getPathString(), targetRoot, path.getPathString());
      if (promotedPrivateOutput
          || moveClonedOutput(
              stageRoot.getPathString(), path.getPathString(), targetRoot, path.getPathString())) {
        promoted[index] = true;
        afterOutputPublished(path);
      } else {
        throw new IOException("Staged cloned sandbox output disappeared: " + path);
      }
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  // Test hook, invoked only after the corresponding backup has been recorded.
  void beforeOutputPromotion(PathFragment path) throws IOException {}

  // Test hook, invoked only after the corresponding rollback entry has been recorded.
  void afterOutputPublished(PathFragment path) throws IOException {}

  private void publishOutputsInParallel(
      String targetRoot,
      Path stageRoot,
      List<Map.Entry<PathFragment, PathFragment>> staged,
      PathFragment backupRoot,
      boolean[] previous,
      boolean[] promoted)
      throws IOException, InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException("Interrupted moving cloned sandbox outputs");
    }
    AtomicInteger next = new AtomicInteger();
    AtomicBoolean stop = new AtomicBoolean();
    int workerCount = Math.min(CLONE_WORKERS, staged.size());
    List<Future<?>> workers = new ArrayList<>(workerCount);
    List<Throwable> otherFailures = new ArrayList<>();
    Throwable failure = null;
    try {
      for (int i = 0; i < workerCount; i++) {
        workers.add(
            CLONE_POOL.submit(
                () -> {
                  int index;
                  while (!stop.get() && (index = next.getAndIncrement()) < staged.size()) {
                    try {
                      publishOutput(
                          targetRoot, stageRoot, staged.get(index), backupRoot, index, previous,
                          promoted);
                    } catch (IOException | RuntimeException | Error e) {
                      stop.set(true);
                      throw e;
                    }
                  }
                  return null;
                }));
      }
    } catch (RuntimeException | Error e) {
      stop.set(true);
      failure = e;
    }
    boolean interrupted = false;
    for (Future<?> worker : workers) {
      while (true) {
        try {
          worker.get();
          break;
        } catch (InterruptedException e) {
          stop.set(true);
          interrupted = true;
          Thread.interrupted();
        } catch (ExecutionException e) {
          stop.set(true);
          Throwable cause = e.getCause();
          if (failure == null) {
            failure = cause;
          } else if (failure != cause) {
            otherFailures.add(cause);
          }
          break;
        } catch (RuntimeException | Error e) {
          stop.set(true);
          if (failure == null) {
            failure = e;
          } else if (failure != e) {
            otherFailures.add(e);
          }
          if (worker.isDone()) {
            break;
          }
        }
      }
    }
    if (Thread.interrupted()) {
      interrupted = true;
    }
    for (Throwable other : otherFailures) {
      failure.addSuppressed(other);
    }
    // No publication worker can race rollback or stage cleanup after all futures have finished.
    if (interrupted) {
      Thread.currentThread().interrupt();
      InterruptedException e = new InterruptedException("Interrupted moving cloned sandbox outputs");
      if (failure != null) {
        e.addSuppressed(failure);
      }
      throw e;
    }
    if (failure instanceof IOException e) {
      throw e;
    }
    if (failure instanceof Error e) {
      throw e;
    }
    if (failure instanceof RuntimeException e) {
      throw e;
    }
    if (failure != null) {
      throw new IOException("Could not publish cloned sandbox outputs", failure);
    }
  }

  private static boolean independentOutputPaths(
      List<Map.Entry<PathFragment, PathFragment>> declared, boolean source) {
    Set<String> paths = new HashSet<>();
    for (var output : declared) {
      PathFragment path = source ? output.getValue() : output.getKey();
      String name = path.getPathString();
      // Conservative on volumes with case folding or Unicode normalization.
      if (path.isEmpty()
          || path.isAbsolute()
          || path.containsUplevelReferences()
          || !name.chars().allMatch(c -> c > 0 && c < 128)
          || !paths.add(name.toLowerCase(Locale.ROOT))) {
        return false;
      }
    }
    for (String path : paths) {
      for (int slash = path.indexOf('/'); slash >= 0; slash = path.indexOf('/', slash + 1)) {
        if (paths.contains(path.substring(0, slash))) {
          return false;
        }
      }
    }
    return true;
  }

  private void stageOutputsSequentially(
      String sourceRoot,
      Path stageRoot,
      List<Map.Entry<PathFragment, PathFragment>> declared,
      List<Map.Entry<PathFragment, PathFragment>> staged)
      throws IOException, InterruptedException {
    for (var output : declared) {
      if (Thread.interrupted()) {
        throw new InterruptedException("Interrupted staging cloned sandbox outputs");
      }
      if (stageClonedOutput(sourceRoot, stageRoot, output)) {
        staged.add(output);
      }
    }
  }

  private void stageOutputsInParallel(
      String sourceRoot,
      Path stageRoot,
      List<Map.Entry<PathFragment, PathFragment>> declared,
      List<Map.Entry<PathFragment, PathFragment>> staged)
      throws IOException, InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException("Interrupted staging cloned sandbox outputs");
    }
    AtomicInteger next = new AtomicInteger();
    AtomicBoolean stop = new AtomicBoolean();
    boolean[] completed = new boolean[declared.size()];
    int workerCount = Math.min(CLONE_WORKERS, declared.size());
    List<Future<?>> workers = new ArrayList<>(workerCount);
    Throwable[] otherFailures = new Throwable[workerCount];
    int otherFailureCount = 0;
    Throwable failure = null;
    try {
      for (int i = 0; i < workerCount; i++) {
        workers.add(
            CLONE_POOL.submit(
                () -> {
                  int index;
                  while (!stop.get() && (index = next.getAndIncrement()) < declared.size()) {
                    try {
                      completed[index] =
                          stageClonedOutput(sourceRoot, stageRoot, declared.get(index));
                    } catch (IOException | RuntimeException | Error e) {
                      stop.set(true);
                      throw e;
                    }
                  }
                  return null;
                }));
      }
    } catch (RuntimeException | Error e) {
      stop.set(true);
      failure = e;
    }
    boolean interrupted = false;
    for (Future<?> worker : workers) {
      while (true) {
        try {
          worker.get();
          break;
        } catch (InterruptedException e) {
          stop.set(true);
          interrupted = true;
          Thread.interrupted();
        } catch (ExecutionException e) {
          stop.set(true);
          Throwable cause = e.getCause();
          if (failure == null) {
            failure = cause;
          } else if (failure != cause) {
            otherFailures[otherFailureCount++] = cause;
          }
          break;
        } catch (RuntimeException | Error e) {
          stop.set(true);
          if (failure == null) {
            failure = e;
          } else if (failure != e) {
            otherFailures[otherFailureCount++] = e;
          }
          break;
        }
      }
    }
    for (int i = 0; i < otherFailureCount; i++) {
      failure.addSuppressed(otherFailures[i]);
    }
    // Every worker has finished before the staged ledger can be used for recovery.
    for (int i = 0; i < completed.length; i++) {
      if (completed[i]) {
        staged.add(declared.get(i));
      }
    }
    if (interrupted) {
      Thread.currentThread().interrupt();
      InterruptedException e =
          new InterruptedException("Interrupted staging cloned sandbox outputs");
      if (failure != null) {
        e.addSuppressed(failure);
      }
      throw e;
    }
    if (failure instanceof IOException e) {
      throw e;
    }
    if (failure instanceof Error e) {
      throw e;
    }
    if (failure instanceof RuntimeException e) {
      throw e;
    }
    if (failure != null) {
      throw new IOException("Could not stage cloned sandbox outputs", failure);
    }
  }

  boolean stageClonedOutput(
      String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
      throws IOException {
    // The native helper rejects symlinked parents and unsupported node types.
    try {
      if (privateInlineSource
          && promotePrivateStagedOutput(
              sourceRoot,
              output.getValue().getPathString(),
              stageRoot.getPathString(),
              output.getKey().getPathString())) {
        return true;
      }
      return moveClonedOutput(
          sourceRoot,
          output.getValue().getPathString(),
          stageRoot.getPathString(),
          output.getKey().getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private void validateStagedOutput(
      Path path,
      Path destination,
      Path execRoot,
      Path stageRoot,
      Set<PathFragment> stagedOutputs)
      throws IOException, InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException("Interrupted checking cloned sandbox outputs");
    }
    FileStatus stat = path.statIfFound(Symlinks.NOFOLLOW);
    if (stat == null) {
      throw new IOException("Cloned sandbox output disappeared: " + path);
    }
    if (stat.isSymbolicLink()) {
      if (!isDeclaredOutputLink(path, destination, execRoot, stageRoot, stagedOutputs)) {
        throw new IOException("Cloned sandbox output symlink has undeclared target: " + path);
      }
    } else if (stat.isDirectory()) {
      for (Dirent child : path.readdir(Symlinks.NOFOLLOW)) {
        validateStagedOutput(
            path.getChild(child.getName()),
            destination.getChild(child.getName()),
            execRoot,
            stageRoot,
            stagedOutputs);
      }
    } else if (!stat.isFile()) {
      throw new IOException("Unsupported cloned sandbox output: " + path);
    }
  }

  boolean isDeclaredOutputLink(
      Path link,
      Path destination,
      Path execRoot,
      Path stageRoot,
      Set<PathFragment> stagedOutputs)
      throws IOException {
    String target = readLink(link);
    PathFragment fragment = PathFragment.create(target);
    Path spelled =
        fragment.isAbsolute()
            ? execRoot.getFileSystem().getPath(fragment)
            : destination.getParentDirectory().getRelative(fragment);
    StagedLinkResolution resolution =
        resolveStagedLink(
            target, destination.getParentDirectory(), execRoot, stageRoot, stagedOutputs);
    if (resolution == null) {
      return false;
    }
    if (restrictOutputLinksToStagedOutputs) {
      if (resolution.missing() || !resolution.path().startsWith(execRoot)) {
        return false;
      }
      PathFragment relative = resolution.path().relativeTo(execRoot);
      for (PathFragment stagedOutput : stagedOutputs) {
        if (relative.equals(stagedOutput)
            || (outputs.dirs().containsKey(stagedOutput) && relative.startsWith(stagedOutput))) {
          return true;
        }
      }
      return false;
    }
    if (resolution.missing()) {
      return isDeclaredMissingOutputLink(resolution.path(), execRoot, stagedOutputs);
    }
    Path resolved = resolution.path();
    if (resolved.startsWith(execRoot)) {
      PathFragment relative = resolved.relativeTo(execRoot);
      if (inputs.getFiles().get(relative) != null
          || inputs.getSymlinks().get(relative) != null
          || stagedOutputs.contains(relative)) {
        return true;
      }
      for (PathFragment parent = relative.getParentDirectory();
          parent != null && !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        if (stagedOutputs.contains(parent) && outputs.dirs().containsKey(parent)) {
          return true;
        }
        Path directory = inputs.getFiles().get(parent);
        if (directory != null && directory.isDirectory()) {
          return true;
        }
      }
    }

    if (spelled.startsWith(execRoot)) {
      PathFragment relative = spelled.relativeTo(execRoot);
      Path declaredSource = inputs.getFiles().get(relative);
      if (declaredSource != null && declaredSource.resolveSymbolicLinks().equals(resolved)) {
        return true;
      }
      for (PathFragment parent = relative.getParentDirectory();
          parent != null && !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        Path directory = inputs.getFiles().get(parent);
        if (directory != null
            && directory.isDirectory()
            && resolved.startsWith(directory.resolveSymbolicLinks())) {
          return true;
        }
      }
    }
    if (declaredOutputSourcePaths == null) {
      declaredOutputSourcePaths = new HashSet<>(inputs.getFiles().values());
    }
    Set<Path> declaredSources = declaredOutputSourcePaths;
    if (declaredSources.contains(spelled) && spelled.resolveSymbolicLinks().equals(resolved)) {
      return true;
    }
    for (Path parent = spelled.getParentDirectory();
        parent != null;
        parent = parent.getParentDirectory()) {
      if (declaredSources.contains(parent)
          && parent.isDirectory()
          && resolved.startsWith(parent.resolveSymbolicLinks())) {
        return true;
      }
    }
    return false;
  }

  private boolean isDeclaredMissingOutputLink(
      Path current, Path execRoot, Set<PathFragment> stagedOutputs) {
    if (!current.startsWith(execRoot)) {
      return false;
    }
    PathFragment relative = current.relativeTo(execRoot);
    if (outputs.files().containsKey(relative)) {
      return !stagedOutputs.contains(relative);
    }
    for (PathFragment parent = relative.getParentDirectory();
        parent != null && !parent.isEmpty();
        parent = parent.getParentDirectory()) {
      if (outputs.dirs().containsKey(parent) && stagedOutputs.contains(parent)) {
        return true;
      }
    }
    return false;
  }

  private record StagedLinkResolution(Path path, boolean missing) {}

  @Nullable
  private StagedLinkResolution resolveStagedLink(
      String target,
      Path parent,
      Path execRoot,
      Path stageRoot,
      Set<PathFragment> stagedOutputs)
      throws IOException {
    ArrayDeque<String> remaining = new ArrayDeque<>();
    addSegments(remaining, target);
    Path current =
        target.startsWith("/")
            ? execRoot.getFileSystem().getPath(PathFragment.create("/"))
            : parent;
    int links = 0;
    while (!remaining.isEmpty()) {
      String segment = remaining.removeFirst();
      if (segment.isEmpty() || segment.equals(".")) {
        continue;
      }
      current = segment.equals("..") ? current.getParentDirectory() : current.getChild(segment);
      if (current == null) {
        return null;
      }
      Path actual = current;
      if (current.startsWith(execRoot)) {
        PathFragment relative = current.relativeTo(execRoot);
        for (PathFragment output : stagedOutputs) {
          if (relative.startsWith(output)) {
            actual = stageRoot.getRelative(relative);
            break;
          }
        }
        if (outputs.files().containsKey(relative) && !stagedOutputs.contains(relative)) {
          if (current.statIfFound(Symlinks.NOFOLLOW) != null) {
            return null;
          }
          return remaining.isEmpty() ? new StagedLinkResolution(current, true) : null;
        }
      }
      FileStatus stat = actual.statIfFound(Symlinks.NOFOLLOW);
      if (stat == null) {
        if (current.startsWith(execRoot)) {
          PathFragment relative = current.relativeTo(execRoot);
          boolean outputAncestor =
              stagedOutputs.stream().anyMatch(output -> output.startsWith(relative))
                  || outputs.files().keySet().stream().anyMatch(output -> output.startsWith(relative));
          if (outputAncestor && !remaining.isEmpty()) {
            continue;
          }
        }
        return remaining.isEmpty() ? new StagedLinkResolution(current, true) : null;
      }
      if (stat.isSymbolicLink()) {
        // Only staged output links can be part of a published link's proof. A host link may be
        // retargeted after validation, even if it currently points back into the staged outputs.
        if (restrictOutputLinksToStagedOutputs && !actual.startsWith(stageRoot)) {
          return null;
        }
        if (++links > 40) {
          throw new IOException("Too many cloned output symlinks resolving " + parent);
        }
        String next = readLink(actual);
        ArrayDeque<String> prefix = new ArrayDeque<>();
        addSegments(prefix, next);
        prefix.addAll(remaining);
        remaining = prefix;
        current =
            next.startsWith("/")
                ? execRoot.getFileSystem().getPath(PathFragment.create("/"))
                : current.getParentDirectory();
      } else if (!remaining.isEmpty() && !stat.isDirectory()) {
        return null;
      }
    }
    return new StagedLinkResolution(current, false);
  }

  /** In-memory metadata for the inputs actually cloned into a stash. */
  static final class CloneSnapshot {
    private final Map<PathFragment, Path> files;
    private final Map<PathFragment, PathFragment> symlinks;
    private final Map<PathFragment, SourceStamp> sources;
    private final Map<PathFragment, NodeStamp> staged;

    CloneSnapshot(
        Map<PathFragment, Path> files,
        Map<PathFragment, PathFragment> symlinks,
        Map<PathFragment, SourceStamp> sources,
        Map<PathFragment, NodeStamp> staged) {
      this.files = new HashMap<>(files);
      this.symlinks = new HashMap<>(symlinks);
      this.sources = new HashMap<>(sources);
      this.staged = new HashMap<>(staged);
    }
  }

  record FileStamp(int mode, long mtime, long ctime, long size, long inode, long device) {
    static FileStamp of(Stat stat) {
      return new FileStamp(
          stat.mode(), stat.mtimeNanos(), stat.ctimeNanos(), stat.size(), stat.ino(), stat.dev());
    }

    Stat asNativeStat() {
      return new Stat(mode, mtime, ctime, size, inode, device);
    }
  }

  private record SourceStamp(Path path, FileStamp stamp) {}

  private record NodeStamp(FileStamp stamp, @Nullable String link) {
    boolean matches(NodeStamp current, boolean directory) {
      // Output creation and removal changes ancestor directory times, but not their entries.
      return directory
          ? stamp.mode == current.stamp.mode && stamp.inode == current.stamp.inode
          : equals(current);
    }
  }

  @Override
  protected boolean recordSandboxStashTimestamp() {
    return false;
  }

  @Override
  public void filterInputsAndDirsToCreate(
      Set<PathFragment> inputsToCreate, Set<PathFragment> dirsToCreate)
      throws IOException, InterruptedException {
    if (!trackForReuse) {
      return;
    }
    for (Path source : inputs.getFiles().values()) {
      if (source != null && source.isSymbolicLink()) {
        return;
      }
    }
    CloneSnapshot candidate =
        SandboxStash.takeClonedSandbox(sandboxPath, mnemonic, outputs, targetLabel);
    if (candidate == null) {
      return;
    }
    Set<PathFragment> changedInputs = new HashSet<>();
    Set<PathFragment> dirsToRecreate = new HashSet<>();
    if (matches(candidate, dirsToCreate, changedInputs, dirsToRecreate)) {
      if (changedInputs.isEmpty()) {
        snapshot = candidate;
      } else {
        retainedSources.putAll(candidate.sources);
      }
      inputsToCreate.retainAll(changedInputs);
      dirsToCreate.clear();
      dirsToCreate.addAll(dirsToRecreate);
    } else {
      // Never use a partially validated tree as a base for another action.
      treeDeleter.deleteTree(sandboxExecRoot.getParentDirectory());
    }
  }

  private boolean matches(
      CloneSnapshot candidate,
      Set<PathFragment> requiredDirs,
      Set<PathFragment> changedInputs,
      Set<PathFragment> dirsToRecreate)
      throws InterruptedException {
    if (!candidate.files.equals(inputs.getFiles())
        || !candidate.symlinks.equals(inputs.getSymlinks())) {
      return false;
    }
    try {
      for (var entry : candidate.sources.entrySet()) {
        if (Thread.interrupted()) {
          throw new InterruptedException("Interrupted checking cloned sandbox sources");
        }
        SourceStamp source = entry.getValue();
        if (!source.path.equals(inputs.getFiles().get(entry.getKey()))
            || !source.stamp.equals(stamp(source.path, /* follow= */ true))) {
          changedInputs.add(entry.getKey());
        }
      }
      Map<PathFragment, NodeStamp> actual = new HashMap<>();
      scan(sandboxExecRoot, PathFragment.EMPTY_FRAGMENT, actual);
      for (var entry : candidate.staged.entrySet()) {
        PathFragment path = entry.getKey();
        NodeStamp current = actual.get(path);
        if (current == null) {
          if (outputs.dirs().containsValue(path) && isDirectory(entry.getValue().stamp.mode)) {
            dirsToRecreate.add(path);
          } else if (isInput(path)) {
            changedInputs.add(path);
          } else {
            return false;
          }
          continue;
        }
        boolean directory = isDirectory(entry.getValue().stamp.mode);
        if (!entry.getValue().matches(current, directory)) {
          if (isInput(path) && !directory) {
            changedInputs.add(path);
          } else {
            return false;
          }
        }
      }
      for (PathFragment path : requiredDirs) {
        NodeStamp current = actual.get(path);
        if (current == null || !candidate.staged.containsKey(path)) {
          dirsToRecreate.add(path);
        } else if (!isDirectory(current.stamp.mode)) {
          return false;
        }
      }
      Set<PathFragment> extras = new HashSet<>(actual.keySet());
      extras.removeAll(candidate.staged.keySet());
      for (PathFragment changed : changedInputs) {
        if (actual.containsKey(changed)) {
          deleteStagedPath(sandboxExecRoot.getRelative(changed));
        }
      }
      for (PathFragment extra : extras) {
        if (extra.isEmpty() || extras.contains(extra.getParentDirectory())) {
          continue;
        }
        deleteStagedPath(sandboxExecRoot.getRelative(extra));
      }
      return true;
    } catch (IOException e) {
      return false;
    }
  }

  private boolean isInput(PathFragment path) {
    return inputs.getFiles().containsKey(path) || inputs.getSymlinks().containsKey(path);
  }

  private void deleteStagedPath(Path path) throws IOException {
    // The async tree deleter's existence check follows symlinks, skipping dangling ones.
    if (path.isSymbolicLink()) {
      path.delete();
    } else {
      treeDeleter.deleteTree(path);
    }
  }

  @Override
  public void createFileSystem() throws IOException, InterruptedException {
    try {
      super.createFileSystem();
      if (trackForReuse && !sourceLinkSeen.get() && snapshot == null && clonedDirectories.isEmpty()) {
        Map<PathFragment, NodeStamp> staged = new HashMap<>();
        try {
          scan(sandboxExecRoot, PathFragment.EMPTY_FRAGMENT, staged);
          // An absolute link to the old sandbox would stop resolving after the stash is renamed.
          if (staged.values().stream()
              .noneMatch(node -> node.link != null && node.link.startsWith("/"))) {
            retainedSources.putAll(clonedSources);
            snapshot =
                new CloneSnapshot(inputs.getFiles(), inputs.getSymlinks(), retainedSources, staged);
          }
        } catch (IOException e) {
          // Stash eligibility must not make an otherwise valid action fail.
        }
      }
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      snapshot = null;
      throw e;
    }
  }

  @Override
  public void delete() {
    if (snapshot != null) {
      SandboxStash.stashClonedSandbox(
          sandboxPath,
          mnemonic,
          outputs,
          treeDeleter,
          targetLabel,
          snapshot);
    }
    super.delete();
  }

  private static boolean isDirectory(int mode) {
    return (mode & 0170000) == 0040000;
  }

  private static boolean isSymlink(int mode) {
    return (mode & 0170000) == 0120000;
  }

  private FileStamp stamp(Path path, boolean follow) throws IOException {
    try {
      return FileStamp.of(DarwinCloneFiles.stat(path.getPathString(), follow));
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private void scan(Path directory, PathFragment prefix, Map<PathFragment, NodeStamp> nodes)
      throws IOException, InterruptedException {
    FileStamp directoryStamp = stamp(directory, /* follow= */ false);
    if (!isDirectory(directoryStamp.mode)) {
      throw new IOException("Sandbox directory changed type: " + directory);
    }
    if (prefix.isEmpty()) {
      nodes.put(prefix, new NodeStamp(directoryStamp, null));
    }
    for (Dirent entry : directory.readdir(Symlinks.NOFOLLOW)) {
      if (Thread.interrupted()) {
        throw new InterruptedException("Interrupted checking cloned sandbox");
      }
      Path child = directory.getChild(entry.getName());
      PathFragment relative = prefix.getRelative(entry.getName());
      FileStamp stat = stamp(child, /* follow= */ false);
      if (entry.getType() != Dirent.Type.FILE
          && entry.getType() != Dirent.Type.DIRECTORY
          && entry.getType() != Dirent.Type.SYMLINK) {
        throw new IOException("Unsupported cloned sandbox entry: " + child);
      }
      String link = entry.getType() == Dirent.Type.SYMLINK ? readLink(child) : null;
      nodes.put(relative, new NodeStamp(stat, link));
      if (entry.getType() == Dirent.Type.DIRECTORY && isDirectory(stat.mode)) {
        scan(child, relative, nodes);
      }
    }
  }

  @Override
  void createInputs(Iterable<PathFragment> inputsToCreate, SandboxInputs inputs)
      throws IOException, InterruptedException {
    List<PathFragment> paths = ImmutableList.copyOf(inputsToCreate);
    try (SilentCloseable c = Profiler.instance().profile("sandbox.cloneInputs")) {
      if (paths.size() < 2 * CLONE_CHUNK_SIZE) {
        super.createInputs(paths, inputs);
      } else {
        cloneInputsInParallel(paths, inputs);
      }
    }
    // A declared link can point into a runfiles tree; seal its proven members first.
    try (SilentCloseable c = Profiler.instance().profile("sandbox.cloneValidateTrees")) {
      for (Path directory : clonedDirectories) {
        validateDirectorySymlinks(
            directory, inputs.getFiles().get(directory.relativeTo(sandboxExecRoot)));
      }
    }
    try (SilentCloseable c = Profiler.instance().profile("sandbox.cloneCheckDeclaredLinks")) {
      for (var entry : inputs.getSymlinks().entrySet()) {
        if (entry.getValue() != null) {
          checkContained(sandboxExecRoot.getRelative(entry.getKey()));
        }
      }
      for (Path link : stagedSourceLinks) {
        try {
          checkContained(link);
        } catch (IOException e) {
          throw new IOException(
              e.getMessage() + " (mapped source "
                  + inputs.getFiles().get(link.relativeTo(sandboxExecRoot)) + ")", e);
        }
      }
    }
  }

  private void cloneInputsInParallel(List<PathFragment> paths, SandboxInputs inputs)
      throws IOException, InterruptedException {
    AtomicInteger next = new AtomicInteger();
    AtomicBoolean stop = new AtomicBoolean();
    int workerCount = Math.min(CLONE_WORKERS, (paths.size() - 1) / CLONE_CHUNK_SIZE + 1);
    List<Future<?>> workers = new ArrayList<>(workerCount);
    for (int i = 0; i < workerCount; i++) {
      workers.add(
          CLONE_POOL.submit(
              () -> {
                int start;
                while (!stop.get() && (start = next.getAndAdd(CLONE_CHUNK_SIZE)) < paths.size()) {
                  try {
                    super.createInputs(
                        paths.subList(start, Math.min(start + CLONE_CHUNK_SIZE, paths.size())),
                        inputs);
                  } catch (IOException | InterruptedException e) {
                    stop.set(true);
                    throw new RuntimeException(e);
                  }
                }
              }));
    }
    Throwable failure = null;
    boolean interrupted = false;
    for (Future<?> worker : workers) {
      while (true) {
        try {
          worker.get();
          break;
        } catch (InterruptedException e) {
          stop.set(true);
          interrupted = true;
          Thread.interrupted();
        } catch (ExecutionException e) {
          stop.set(true);
          if (failure == null) {
            Throwable cause = e.getCause();
            failure = cause.getCause() != null ? cause.getCause() : cause;
          }
          break;
        }
      }
    }
    if (interrupted) {
      Thread.currentThread().interrupt();
      throw new InterruptedException("Interrupted cloning sandbox inputs");
    }
    if (failure instanceof IOException e) {
      throw e;
    }
    if (failure instanceof InterruptedException e) {
      throw e;
    }
    if (failure instanceof Error e) {
      throw e;
    }
    if (failure instanceof RuntimeException e) {
      throw e;
    }
    if (failure != null) {
      throw new IOException("Failed to clone sandbox inputs", failure);
    }
  }

  @Override
  protected void copyFile(Path source, Path target) throws IOException {
    FileStamp before = trackForReuse || source.getFileSystem() instanceof UnixFileSystem
        ? stamp(source, /* follow= */ false) : null;
    if (before != null ? isSymlink(before.mode) : source.isSymbolicLink()) {
      sourceLinkSeen.set(true);
      snapshot = null;
      String destination = readSourceLink(source);
      if (destination == null) {
        if (before != null && cloneDeclaredWorkspaceSourceAlias(source, target, before)) {
          return;
        }
        throw new IOException("Sandbox input symlink changed while staging: " + source);
      }
      if (materializeGeneratedToolAlias(source, target, destination, before,
          /* replaceStagedLink= */ false)) {
        return;
      }
      if (target.getFileSystem() instanceof UnixFileSystem) {
        try {
          DarwinCloneFiles.symlinkIntoVerified(
              sandboxExecRoot.getPathString(),
              target.relativeTo(sandboxExecRoot).getPathString(), destination);
        } catch (NativePosixFilesException e) {
          throw new IOException(e.getMessage(), e);
        }
      } else {
        target.createSymbolicLink(PathFragment.create(destination));
      }
      if ((before != null ? !before.equals(stamp(source, /* follow= */ false))
              : !source.isSymbolicLink())
          || !destination.equals(readSourceLink(source))) {
        throw new IOException("Sandbox input symlink changed while staging: " + source);
      }
      stagedSourceLinks.add(target);
      return;
    }
    cloneFile(source, target, before);
    if (before != null) {
      FileStamp after = stamp(source, /* follow= */ false);
      if (!before.equals(after)) {
        throw new IOException("Sandbox input changed while cloning: " + source);
      }
      if (trackForReuse) {
        clonedSources.put(target.relativeTo(sandboxExecRoot), new SourceStamp(source, after));
      }
    }
    // Inspect the clone, not the source: a source symlink can change while clonefile runs.
    if (target.isDirectory(Symlinks.NOFOLLOW)) {
      clonedDirectories.add(target);
    }
  }

  private void validateDirectorySymlinks(Path directory, @Nullable Path sourceDirectory)
      throws IOException {
    for (Dirent entry : directory.readdir(Symlinks.NOFOLLOW)) {
      Path child = directory.getChild(entry.getName());
      Path source = sourceDirectory == null ? null : sourceDirectory.getChild(entry.getName());
      switch (entry.getType()) {
        case FILE -> {}
        case DIRECTORY -> validateDirectorySymlinks(child, source);
        case SYMLINK -> {
          if (source != null && source.getFileSystem() instanceof UnixFileSystem
              && source.isSymbolicLink()) {
            FileStamp before = stamp(source, /* follow= */ false);
            String raw = readRequiredSourceLink(source);
            if (!raw.equals(readLink(child))) {
              throw new IOException("Cloned input tree link changed while staging: " + source);
            }
            if (materializeGeneratedToolAlias(source, child, raw, before,
                /* replaceStagedLink= */ true)) {
              continue;
            }
          }
          try {
            checkContained(child);
          } catch (IOException e) {
            throw new IOException(e.getMessage() + " (tree source " + source + ")", e);
          }
        }
        case UNKNOWN -> throw new IOException("Don't know how to copy " + child);
      }
    }
  }

  protected void cloneFile(Path source, Path target, @Nullable FileStamp expected)
      throws IOException {
    if (expected == null) {
      throw new IOException("Clone source has no captured physical identity: " + source);
    }
    try {
      DarwinCloneFiles.clonefileIntoVerified(
          source.getPathString(),
          sandboxExecRoot.getPathString(),
          target.relativeTo(sandboxExecRoot).getPathString(), expected.asNativeStat());
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  protected String readLink(Path link) throws IOException {
    try {
      // PathFragment.readSymbolicLink() normalizes a/.., which changes symlink semantics.
      String target = DarwinCloneFiles.readlink(link.getPathString());
      if (target == null) {
        throw new IOException("Sandbox input symlink changed while staging: " + link);
      }
      return target;
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  protected String readSourceLink(Path source) throws IOException {
    return readLink(source);
  }

  protected boolean cloneDeclaredWorkspaceSourceAlias(Path source, Path target, FileStamp linkStamp)
      throws IOException {
    return false;
  }

  private String readRequiredSourceLink(Path source) throws IOException {
    String target = readSourceLink(source);
    if (target == null) {
      throw new IOException("Sandbox input symlink changed while staging: " + source);
    }
    return target;
  }

  @Nullable
  protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
    return null;
  }

  protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
    return false;
  }

  protected boolean isDeclaredWorkspaceReferent(Path referent) throws IOException {
    return false;
  }

  private boolean materializeGeneratedToolAlias(
      Path source, Path target, String rawTarget, @Nullable FileStamp linkStamp,
      boolean replaceStagedLink)
      throws IOException {
    if (linkStamp == null || !rawTarget.startsWith("/")) {
      return false;
    }
    PathFragment staged = target.relativeTo(sandboxExecRoot);
    if (staged.segmentCount() < 5 || !staged.getSegment(0).equals("bazel-out")
        || !staged.getSegment(2).equals("bin")) {
      return false;
    }
    String stagedPath = staged.getPathString();
    int runfiles = stagedPath.indexOf(".runfiles/");
    PathFragment mapped = runfiles < 0
        ? staged : PathFragment.create(stagedPath.substring(0, runfiles));
    if (mapped.segmentCount() < 5 || !mapped.getSegment(0).equals("bazel-out")
        || !mapped.getSegment(2).equals("bin")) {
      return false;
    }
    Path hostExecRoot = source;
    for (int i = 0; i < mapped.segmentCount(); i++) {
      hostExecRoot = hostExecRoot.getParentDirectory();
    }
    if (runfiles >= 0 && hostExecRoot != null
        && !hostExecRoot.getRelative(mapped).equals(source)) {
      hostExecRoot = source;
      for (int i = 0; i < staged.segmentCount(); i++) {
        hostExecRoot = hostExecRoot.getParentDirectory();
      }
      mapped = staged;
    }
    if (hostExecRoot == null || !hostExecRoot.getRelative(mapped).equals(source)
        || !hostExecRoot.getParentDirectory().getBaseName().equals("execroot")) {
      return false;
    }
    Path external = hostExecRoot.getParentDirectory().getParentDirectory().getChild("external");
    PathFragment raw = PathFragment.create(rawTarget);
    if (!raw.getPathString().equals(rawTarget)) {
      return false;
    }
    Path declared = source.getFileSystem().getPath(raw);
    Path repository;
    PathFragment withinRepository;
    boolean nestedInDeclaredRunfiles = false;
    if (runfiles >= 0) {
      // Only a link copied from the declared runfiles tree gains this external-source exception.
      PathFragment runfilesRoot =
          PathFragment.create(stagedPath.substring(0, runfiles + ".runfiles".length()));
      Path mappedTree = inputs.getFiles().get(runfilesRoot);
      nestedInDeclaredRunfiles =
          mappedTree != null
              && mappedTree.isDirectory(Symlinks.NOFOLLOW)
              && source.equals(mappedTree.getRelative(staged.relativeTo(runfilesRoot)));
    }
    boolean externalAlias =
        declared.startsWith(external)
            && (staged.getSegment(3).equals("external") || nestedInDeclaredRunfiles);
    if (externalAlias) {
      PathFragment withinExternal = declared.relativeTo(external);
      if (withinExternal.segmentCount() < 2) {
        return false;
      }
      repository = external.getChild(withinExternal.getSegment(0)).resolveSymbolicLinks();
      withinRepository = withinExternal.subFragment(1, withinExternal.segmentCount());
    } else {
      Path workspaceRoot = workspaceRootForGeneratedAlias(staged);
      if (workspaceRoot == null || !workspaceRoot.equals(workspaceRoot.resolveSymbolicLinks())
          || !declared.startsWith(workspaceRoot)) {
        return false;
      }
      repository = workspaceRoot;
      withinRepository = declared.relativeTo(repository);
    }
    if (withinRepository.isEmpty()) {
      return false;
    }
    Path physical = repository.getRelative(withinRepository);
    if (externalAlias) {
      if (!isDeclaredExternalReferent(physical)) {
        return false;
      }
    } else if (!isDeclaredWorkspaceReferent(physical)) {
      return false;
    }
    FileStamp fileStamp = stamp(physical, /* follow= */ false);
    if (replaceStagedLink) {
      if (!target.isSymbolicLink() || !rawTarget.equals(readLink(target))) {
        throw new IOException("Cloned input tree link changed before materialization: " + target);
      }
      target.delete();
    }
    try {
      DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
          repository.getPathString(), withinRepository.getPathString(),
          sandboxExecRoot.getPathString(), staged.getPathString(), fileStamp.asNativeStat());
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
    if (!linkStamp.equals(stamp(source, /* follow= */ false))
        || !rawTarget.equals(readSourceLink(source))
        || !repository.equals(
            externalAlias
                ? external.getChild(declared.relativeTo(external).getSegment(0)).resolveSymbolicLinks()
                : workspaceRootForGeneratedAlias(staged))
        || !fileStamp.equals(stamp(source, /* follow= */ true))) {
      throw new IOException("Sandbox external tool alias changed while staging: " + source);
    }
    return true;
  }

  private void checkContained(Path link) throws IOException {
    String destination = readLink(link);
    ArrayDeque<String> remaining = new ArrayDeque<>();
    Path current = addTarget(remaining, destination, link.getParentDirectory(), link);
    int links = 0;
    while (!remaining.isEmpty()) {
      String segment = remaining.removeFirst();
      if (segment.isEmpty() || segment.equals(".")) {
        continue;
      }
      current = segment.equals("..") ? current.getParentDirectory() : current.getChild(segment);
      if (current == null || !current.startsWith(sandboxExecRoot)) {
        throw new IOException("Sandbox input symlink escapes execroot: " + link + " -> " + destination);
      }
      if (current.isSymbolicLink()) {
        if (++links > 40) {
          throw new IOException("Too many sandbox input symlinks resolving " + link);
        }
        String next = readLink(current);
        ArrayDeque<String> prefix = new ArrayDeque<>();
        Path nextParent = addTarget(prefix, next, current.getParentDirectory(), link);
        prefix.addAll(remaining);
        remaining = prefix;
        current = nextParent;
      }
    }
  }

  private Path addTarget(ArrayDeque<String> segments, String target, Path parent, Path link)
      throws IOException {
    if (target.startsWith("/")) {
      String root = sandboxExecRoot.getPathString();
      if (!target.equals(root) && !target.startsWith(root + "/")) {
        throw new IOException("Sandbox input symlink escapes execroot: " + link + " -> " + target);
      }
      addSegments(segments, target.substring(root.length()));
      return sandboxExecRoot;
    }
    addSegments(segments, target);
    return parent;
  }

  private static void addSegments(ArrayDeque<String> segments, String path) {
    for (String segment : path.split("/")) {
      segments.addLast(segment);
    }
  }
}
