// Copyright 2015 The Bazel Authors. All rights reserved.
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

import com.google.common.flogger.GoogleLogger;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.sandbox.AsynchronousTreeDeleter;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.server.FailureDetails.Worker.Code;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.SandboxedWorker.WorkerSandboxOptions;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.TreeSet;
import java.util.UUID;
import java.util.WeakHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;

/** Factory used by the pool to create / destroy / validate worker processes. */
public class WorkerFactory {

  // It's fine to use an AtomicInteger here (which is 32-bit), because it is only incremented when
  // spawning a new worker, thus even under worst-case circumstances and buggy workers quitting
  // after each action, this should never overflow.
  // This starts at 1 to avoid hiding latent problems of multiplex workers not returning a
  // request_id (which is indistinguishable from 0 in proto3).
  private static final AtomicInteger pidCounter = new AtomicInteger(1);

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  protected final WorkerOptions workerOptions;

  private final Path workerBaseDir;
  private final AsynchronousTreeDeleter treeDeleter;
  private final VirtualCgroupFactory cgroupFactory;
  private record PrivateConfiguration(
      @Nullable ClonePrivateToolProofStore proofs, @Nullable Path wrapper, long generation) {}

  private volatile PrivateConfiguration privateConfiguration;
  // Only marked workers need a generation. Weak keys don't retain workers destroyed by the pool.
  @Nullable private Map<Worker, Long> privateWorkerGenerations;
  private Reporter reporter;

  /**
   * Options specific to hardened sandbox. Null if {@code --experimental_worker_sandbox_hardening}
   * is not set.
   */
  @Nullable private final WorkerSandboxOptions hardenedSandboxOptions;

  public WorkerFactory(Path workerBaseDir, WorkerOptions workerOptions) {
    this(workerBaseDir, workerOptions, null, null, null);
  }

  public WorkerFactory(
      Path workerBaseDir,
      WorkerOptions workerOptions,
      @Nullable WorkerSandboxOptions hardenedSandboxOptions,
      @Nullable AsynchronousTreeDeleter treeDeleter,
      @Nullable VirtualCgroupFactory cgroupFactory) {
    this(workerBaseDir, workerOptions, hardenedSandboxOptions, treeDeleter, cgroupFactory, null);
  }

  public WorkerFactory(
      Path workerBaseDir,
      WorkerOptions workerOptions,
      @Nullable WorkerSandboxOptions hardenedSandboxOptions,
      @Nullable AsynchronousTreeDeleter treeDeleter,
      @Nullable VirtualCgroupFactory cgroupFactory,
      @Nullable ClonePrivateToolProofStore clonePrivateToolProofs) {
    this(workerBaseDir, workerOptions, hardenedSandboxOptions, treeDeleter, cgroupFactory,
        clonePrivateToolProofs, null);
  }

  public WorkerFactory(
      Path workerBaseDir,
      WorkerOptions workerOptions,
      @Nullable WorkerSandboxOptions hardenedSandboxOptions,
      @Nullable AsynchronousTreeDeleter treeDeleter,
      @Nullable VirtualCgroupFactory cgroupFactory,
      @Nullable ClonePrivateToolProofStore clonePrivateToolProofs,
      @Nullable Path clonePrivateProcessWrapper) {
    this.workerBaseDir = workerBaseDir;
    this.workerOptions = workerOptions;
    this.hardenedSandboxOptions = hardenedSandboxOptions;
    this.treeDeleter = treeDeleter;
    this.cgroupFactory = cgroupFactory;
    this.privateConfiguration =
        new PrivateConfiguration(clonePrivateToolProofs, clonePrivateProcessWrapper, 0);
  }

  /** Refreshes only the marked-worker capability while retaining ordinary pooled workers. */
  boolean updatePrivateConfiguration(WorkerFactory next) {
    PrivateConfiguration old = privateConfiguration;
    PrivateConfiguration requested = next.privateConfiguration;
    if (old.proofs() != requested.proofs()
        || !Objects.equals(old.wrapper(), requested.wrapper())) {
      privateConfiguration =
          new PrivateConfiguration(requested.proofs(), requested.wrapper(), old.generation() + 1);
      return true;
    }
    return false;
  }

  private synchronized void rememberPrivateWorker(Worker worker, long generation) {
    if (privateWorkerGenerations == null) {
      privateWorkerGenerations = new WeakHashMap<>();
    }
    privateWorkerGenerations.put(worker, generation);
  }

  private synchronized boolean isCurrentPrivateWorker(Worker worker, long generation) {
    return privateWorkerGenerations != null
        && Objects.equals(privateWorkerGenerations.get(worker), generation);
  }

  private synchronized void forgetPrivateWorker(Worker worker) {
    if (privateWorkerGenerations != null) {
      privateWorkerGenerations.remove(worker);
    }
  }

  public void setReporter(Reporter reporter) {
    this.reporter = reporter;
  }

  public Worker create(WorkerKey key) throws IOException {
    PrivateConfiguration configuration = privateConfiguration;
    ClonePrivateToolProofStore.Receipt receipt = null;
    if (key.isClonePrivate()) {
      if (configuration.proofs() == null
          || (receipt = configuration.proofs().resolve(key)) == null) {
        throw new IOException("Clone-private worker requires a matching factory-owned tool receipt");
      }
      if (configuration.wrapper() == null) {
        throw new IOException("Clone-private worker requires an installed process wrapper");
      }
    }
    int workerId = pidCounter.getAndIncrement();
    String workTypeName = key.getWorkerTypeName();
    if (!workerBaseDir.isDirectory()) {
      workerBaseDir.createDirectoryAndParents();
      Path deleterTrashBase = treeDeleter == null ? null : treeDeleter.getTrashBase();
      if (deleterTrashBase != null) {
        deleterTrashBase.createDirectory();
      }
    }
    // A crashed server can leave private trees behind; IDs restart on the next server.
    Path privateBase =
        workerBaseDir.getChild(
            key.isClonePrivate()
                ? "clone-private-" + workerId + "-" + UUID.randomUUID()
                : "clone-private-" + workerId);
    Path privateRoot = privateBase.getChild("worker");
    Path logFile =
        key.isClonePrivate()
            ? privateRoot.getRelative("logs/stderr")
            : workerBaseDir.getChild(workTypeName + "-" + workerId + "-" + key.getMnemonic() + ".log");

    Worker worker;
    if (key.isClonePrivate()) {
      worker =
          new DarwinCloneSingleplexWorker(
              key, workerId, privateBase, privateRoot, logFile, workerOptions,
              configuration.wrapper(), receipt, cgroupFactory);
    } else if (key.isSandboxed()) {
      if (key.isMultiplex()) {
        WorkerMultiplexer workerMultiplexer = WorkerMultiplexerManager.getInstance(key, logFile);
        int multiplexerId = workerMultiplexer.getMultiplexerId();
        Path workDir = getMultiplexSandboxedWorkerPath(key, multiplexerId);
        worker =
            new SandboxedWorkerProxy(
                key,
                workerId,
                workerMultiplexer.getLogFile(),
                workerMultiplexer,
                workDir,
                treeDeleter);
        workerMultiplexer.setWorkDir(workDir);
      } else {
        Path workDir = getSandboxedWorkerPath(key, workerId);
        worker =
            new SandboxedWorker(
                key,
                workerId,
                workDir,
                logFile,
                workerOptions,
                hardenedSandboxOptions,
                treeDeleter,
                key.useInMemoryTracking(),
                cgroupFactory);
      }
    } else if (key.isMultiplex()) {
      WorkerMultiplexer workerMultiplexer = WorkerMultiplexerManager.getInstance(key, logFile);
      worker =
          new WorkerProxy(
              key, workerId, workerMultiplexer.getLogFile(), workerMultiplexer, key.getExecRoot());
    } else {
      worker =
          new SingleplexWorker(
              key, workerId, key.getExecRoot(), logFile, workerOptions, cgroupFactory);
    }

    String msg =
        String.format(
            "Created new %s %s %s %s (id %d, key hash %d), logging to %s",
            key.isSandboxed() ? "sandboxed" : "non-sandboxed",
            key.isMultiplex() ? "multiplex" : "singleplex",
            key.getMnemonic(),
            workTypeName,
            workerId,
            key.hashCode(),
            worker.getLogFile());
    WorkerLoggingHelper.logMessage(reporter, WorkerLoggingHelper.LogLevel.INFO, msg);
    if (key.isClonePrivate()) {
      rememberPrivateWorker(worker, configuration.generation());
    }
    return worker;
  }

  Path getSandboxedWorkerPath(WorkerKey key, int workerId) {
    String workspaceName = key.getExecRoot().getBaseName();
    Path workerDir =
        workerBaseDir.getChild(key.getWorkerTypeName() + "-" + workerId + "-" + key.getMnemonic());
    return workspaceName.isEmpty() ? workerDir : workerDir.getChild(workspaceName);
  }

  Path getMultiplexSandboxedWorkerPath(WorkerKey key, int multiplexerId) {
    String workspaceName = key.getExecRoot().getBaseName();
    Path workerDir =
        workerBaseDir.getChild(
            key.getMnemonic() + "-" + key.getWorkerTypeName() + "-" + multiplexerId + "-workdir");
    return workspaceName.isEmpty() ? workerDir : workerDir.getChild(workspaceName);
  }

  public void destroyWorker(WorkerKey key, Worker worker) {
    if (key.isClonePrivate()) {
      forgetPrivateWorker(worker);
    }
    int workerId = worker.getWorkerId();
    String workerFailureCode = "";
    Optional<Code> code = worker.getStatus().getWorkerCode();
    if (code.isPresent()) {
      workerFailureCode = String.format("(code: %s)", code.get());
    }
    String msg =
        String.format(
            "Destroying %s %s (id %d, key hash %d) with cause: %s %s\n",
            key.getMnemonic(),
            key.getWorkerTypeName(),
            workerId,
            key.hashCode(),
            worker.getStatus().get(),
            workerFailureCode);
    WorkerLoggingHelper.logMessage(reporter, WorkerLoggingHelper.LogLevel.INFO, msg);
    worker.destroy();
  }

  public boolean validateWorker(WorkerKey key, Worker worker) {
    if (key.isClonePrivate()) {
      PrivateConfiguration configuration = privateConfiguration;
      if (configuration.proofs() == null
          || configuration.wrapper() == null
          || !isCurrentPrivateWorker(worker, configuration.generation())) {
        return false;
      }
      ToolBootstrapSnapshot current = key.getClonePrivateTools();
      ToolBootstrapSnapshot launched = worker.getWorkerKey().getClonePrivateTools();
      if (!key.equals(worker.getWorkerKey()) || current == null || !current.sameManifest(launched)) {
        return false;
      }
    }
    Optional<Integer> exitValue = worker.getExitValue();
    if (exitValue.isPresent()) {
      // At this point, the worker factory has no idea what caused the process to be killed - so we
      // set the status to be KILLED_UNKNOWN.
      worker.getStatus().maybeUpdateStatus(Status.KILLED_UNKNOWN);
      if (worker.diedUnexpectedly()) {
        String msg =
            String.format(
                "%s %s (id %d) has unexpectedly died with exit code %d.",
                key.getMnemonic(), key.getWorkerTypeName(), worker.getWorkerId(), exitValue.get());
        ErrorMessage errorMessage =
            ErrorMessage.builder()
                .message(msg)
                .logFile(worker.getLogFile())
                .logSizeLimit(4096)
                .build();
        WorkerLoggingHelper.logMessage(
            reporter, WorkerLoggingHelper.LogLevel.WARNING, errorMessage.toString());
      }
      return false;
    }
    // Status is invalid if the status is either killed or pending killed.
    if (!worker.getStatus().isValid()) {
      return false;
    }
    boolean filesChanged =
        !key.getWorkerFilesCombinedHash().equals(worker.getWorkerFilesCombinedHash());

    if (filesChanged) {
      StringBuilder msg = new StringBuilder();
      msg.append(
          String.format(
              "%s %s (id %d) can no longer be used, because its files have changed on disk:",
              key.getMnemonic(), key.getWorkerTypeName(), worker.getWorkerId()));
      TreeSet<PathFragment> files = new TreeSet<>();
      files.addAll(key.getWorkerFilesWithDigests().keySet());
      files.addAll(worker.getWorkerFilesWithDigests().keySet());
      for (PathFragment file : files) {
        byte[] oldDigest = worker.getWorkerFilesWithDigests().get(file);
        byte[] newDigest = key.getWorkerFilesWithDigests().get(file);
        if (!Arrays.equals(oldDigest, newDigest)) {
          msg.append("\n")
              .append(file.getPathString())
              .append(": ")
              .append(hexStringForDebugging(oldDigest))
              .append(" -> ")
              .append(hexStringForDebugging(newDigest));
        }
      }

      WorkerLoggingHelper.logMessage(
          reporter, WorkerLoggingHelper.LogLevel.WARNING, msg.toString());
    }

    return !filesChanged;
  }

  private static String hexStringForDebugging(@Nullable byte[] bytes) {
    return bytes != null ? BaseEncoding.base16().encode(bytes).toLowerCase(Locale.ROOT) : "<none>";
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (!(o instanceof WorkerFactory that)) {
      return false;
    }
    return workerBaseDir.equals(that.workerBaseDir)
        && workerOptions.getUseCgroupsOnLinux() == that.workerOptions.getUseCgroupsOnLinux()
        && Objects.equals(this.hardenedSandboxOptions, that.hardenedSandboxOptions);
  }

  @Override
  public int hashCode() {
    return Objects.hash(workerBaseDir, hardenedSandboxOptions);
  }

  /** This class simultaneously sends messages to a logger and an event reporter. */
  private static final class WorkerLoggingHelper {
    private WorkerLoggingHelper() {}

    public static void logMessage(@Nullable Reporter reporter, LogLevel level, String message) {
      switch (level) {
        case INFO:
          logger.atInfo().log("%s", message);
          if (reporter != null) {
            reporter.handle(Event.info(message));
          }
          return;
        case WARNING:
          logger.atWarning().log("%s", message);
          if (reporter != null) {
            reporter.handle(Event.warn(message));
          }
          return;
      }
      throw new IllegalStateException(String.format("illegal logging level %s", level));
    }

    public static enum LogLevel {
      INFO("INFO"),
      WARNING("WARNING");

      private final String level;

      LogLevel(final String level) {
        this.level = level;
      }

      @Override
      public String toString() {
        return level;
      }
    }
  }
}
