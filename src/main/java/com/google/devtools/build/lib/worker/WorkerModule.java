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

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.buildtool.BuildRequest;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.SpawnStrategyRegistry;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.exec.local.LocalExecutionOptions;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeWorkspace;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.AsynchronousTreeDeleter;
import com.google.devtools.build.lib.sandbox.LinuxSandboxUtil;
import com.google.devtools.build.lib.sandbox.SandboxOptions;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroup;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.SandboxedWorker.WorkerSandboxOptions;
import com.google.devtools.common.options.OptionsBase;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import javax.annotation.Nullable;

/** A module that adds the WorkerActionContextProvider to the available action context providers. */
public class WorkerModule extends BlazeModule {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private CommandEnvironment env;

  @VisibleForTesting WorkerFactory workerFactory;
  @VisibleForTesting AsynchronousTreeDeleter treeDeleter;

  WorkerPoolConfig config;
  @VisibleForTesting WorkerPool workerPool;
  @VisibleForTesting @Nullable WorkerLifecycleManager workerLifecycleManager;

  @Override
  public Iterable<Class<? extends OptionsBase>> getCommandOptions(String commandName) {
    return commandName.equals("build") ? ImmutableList.of(WorkerOptions.class) : ImmutableList.of();
  }

  @Override
  public void beforeCommand(CommandEnvironment env) {
    this.env = env;
    env.getEventBus().register(this);
    WorkerProcessMetricsCollector.instance().beforeCommand();
    WorkerMultiplexerManager.beforeCommand(env.getReporter());
    if (Objects.equals(env.getCommandName(), "clean") && workerPool != null) {
      WorkerOptions options = env.getOptions().getOptions(WorkerOptions.class);
      boolean workerVerbose = options != null && options.getWorkerVerbose();
      workerFactory.setReporter(workerVerbose ? env.getReporter() : null);
      shutdownPool(
          "Clean command is running, shutting down worker pool...",
          /* alwaysLog= */ false,
          workerVerbose);
    }
  }

  /**
   * Handles updating worker factories and pools when a build starts. If either the workerDir or the
   * sandboxing flag has changed, we need to recreate the factory, and we clear out logs at the same
   * time. If options affecting the pools have changed, we just change the pools.
   */
  @Override
  public void buildStarting(BuildRequest request) {
    WorkerOptions options = checkNotNull(request.getOptions(WorkerOptions.class));
    if (workerFactory != null) {
      workerFactory.setReporter(options.getWorkerVerbose() ? env.getReporter() : null);
    }
    Path workerDir =
        env.getOutputBase().getRelative(env.getRuntime().getProductName() + "-workers");
    BlazeWorkspace workspace = env.getBlazeWorkspace();
    WorkerSandboxOptions workerSandboxOptions;
    SandboxOptions sandboxOptions = request.getOptions(SandboxOptions.class);
    if (options.getSandboxHardening()) {
      workerSandboxOptions =
          new WorkerSandboxOptions(
              LinuxSandboxUtil.getLinuxSandbox(workspace),
              sandboxOptions.getSandboxFakeHostname(),
              sandboxOptions.getSandboxFakeUsername(),
              sandboxOptions.getSandboxDebug(),
              ImmutableSet.copyOf(sandboxOptions.getSandboxTmpfsPath()),
              ImmutableSet.copyOf(sandboxOptions.getSandboxWritablePath()),
              sandboxOptions.getMemoryLimitMb(),
              sandboxOptions.getInaccessiblePaths(env.getRuntime().getFileSystem()),
              ImmutableMap.<String, String>builder()
                  .putAll(sandboxOptions.getSandboxAdditionalMounts())
                  .buildKeepingLast());
    } else {
      workerSandboxOptions = null;
    }
    if (treeDeleter == null) {
      treeDeleter = createTreeDeleter(workerDir);
    }
    VirtualCgroupFactory cgroupFactory =
        OS.getCurrent() != OS.LINUX || sandboxOptions == null
            ? null
            : new VirtualCgroupFactory(
                "worker_",
                VirtualCgroup.getInstance(),
                options.getSandboxHardening() ? sandboxOptions.getLimitsMap() : ImmutableMap.of(),
                options.getUseCgroupsOnLinux());

    WorkerFactory newWorkerFactory =
        new WorkerFactory(workerDir, options, workerSandboxOptions, treeDeleter, cgroupFactory);
    if (!newWorkerFactory.equals(workerFactory)) {
      try {
        if (workerDir.exists()) {
          // Clean out old log files.
          for (Path logFile : workerDir.getDirectoryEntries()) {
            if (logFile.getBaseName().endsWith(".log")) {
              try {
                logFile.delete();
              } catch (IOException e) {
                env.getReporter()
                    .handle(
                        Event.warn(
                            String.format(
                                "Could not delete old worker log '%s': %s",
                                logFile, e.getMessage())));
              }
            }
          }
        }
      } catch (IOException e) {
        env.getReporter()
            .handle(
                Event.warn(
                    String.format(
                        "Could not delete old worker logs in '%s': %s",
                        workerDir, e.getMessage())));
      }

      shutdownPool(
          "Worker factory configuration has changed, restarting worker pool...",
          /* alwaysLog= */ true,
          options.getWorkerVerbose());
      workerFactory = newWorkerFactory;
      workerFactory.setReporter(options.getWorkerVerbose() ? env.getReporter() : null);
    }

    WorkerPoolConfig newConfig =
        new WorkerPoolConfig(
            options.getWorkerMaxInstances(), options.getWorkerMaxMultiplexInstances());

    // If the config changed compared to the last run, we have to create a new pool.
    if (!newConfig.equals(config)) {
      shutdownPool(
          "Worker pool configuration has changed, restarting worker pool...",
          /* alwaysLog= */ true,
          options.getWorkerVerbose());
    }

    if (workerPool == null) {
      workerPool = new WorkerPoolImpl(workerFactory, newConfig);
      config = newConfig;
      // If workerPool is restarted then we should recreate metrics.
      WorkerProcessMetricsCollector.instance().clear();
    }

    // Override the flag value if we can't actually use cgroups so that we at least fallback to ps.
    boolean useCgroupsOnLinux =
        OS.getCurrent() == OS.LINUX
            && options.getUseCgroupsOnLinux()
            && VirtualCgroup.getInstance().memory() != null;
    WorkerProcessMetricsCollector.instance().setUseCgroupsOnLinux(useCgroupsOnLinux);

    // Start collecting after a pool is defined
    workerLifecycleManager = new WorkerLifecycleManager(workerPool, options, env.getReporter());
    workerLifecycleManager.setDaemon(true);
    workerLifecycleManager.start();

    // Reset the pool at the beginning of each build.
    workerPool.reset();
  }

  /**
   * Returns a deleter that is already deleting the directories that earlier servers left in {@code
   * workerDir}: the sandboxes of workers whose server crashed or was killed, and trash that wasn't
   * deleted yet. Must be called before this server creates a worker.
   */
  private AsynchronousTreeDeleter createTreeDeleter(Path workerDir) {
    Path trashBase = workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    // Each directory is deleted on its own, so that one that can't be deleted (on Windows, because
    // a file in it is open) doesn't keep the others. The next server tries it again.
    List<Path> leftovers = new ArrayList<>();
    try {
      // The AsynchronousTreeDeleter names the directories in its trash with a counter that starts
      // at 0, so it can't use the trash of an earlier server. Renaming that would fail on Windows
      // if a file in it is open.
      for (int i = 1; trashBase.exists(); i++) {
        trashBase = workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR + "-" + i);
      }
      if (workerDir.isDirectory()) {
        for (Path entry : workerDir.getDirectoryEntries()) {
          if (!entry.isDirectory(Symlinks.NOFOLLOW)) {
            continue;
          }
          if (entry.getBaseName().startsWith(AsynchronousTreeDeleter.MOVED_TRASH_DIR)) {
            leftovers.addAll(entry.getDirectoryEntries());
          }
          leftovers.add(entry);
        }
      }
    } catch (IOException e) {
      env.getReporter()
          .handle(
              Event.error(
                  String.format("Could not trash dir in '%s': %s", workerDir, e.getMessage())));
    }
    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(trashBase);
    ImmutableMap<Path, IOException> failures = deleter.deleteTrees(leftovers);
    failures.forEach(
        (leftover, e) ->
            logger.atWarning().withCause(e).log(
                "Could not delete %s of an earlier server", leftover));
    // An old trash directory stays if one of its entries does, so only the entry counts.
    ImmutableList<Path> undeletable =
        failures.keySet().stream()
            .filter(
                dir ->
                    failures.keySet().stream()
                        .noneMatch(other -> !other.equals(dir) && other.startsWith(dir)))
            .collect(toImmutableList());
    if (!undeletable.isEmpty()) {
      env.getReporter()
          .handle(
              Event.warn(
                  String.format(
                      "Could not delete old worker directories (%d), the first is '%s': %s",
                      undeletable.size(),
                      undeletable.getFirst(),
                      failures.get(undeletable.getFirst()).getMessage())));
    }
    return deleter;
  }

  @Override
  public void registerSpawnStrategies(
      SpawnStrategyRegistry.Builder registryBuilder, CommandEnvironment env) {
    checkNotNull(workerPool);
    LocalEnvProvider localEnvProvider = LocalEnvProvider.forCurrentOs(env.getClientEnv());
    WorkerSpawnRunner spawnRunner =
        new WorkerSpawnRunner(
            env.getExecRoot(),
            workerPool,
            env.getReporter(),
            localEnvProvider,
            env.getBlazeWorkspace().getBinTools(),
            env.getLocalResourceManager(),
            env.getRunfilesTreeUpdater(),
            env.getOptions().getOptions(WorkerOptions.class),
            env.getOptions().getOptions(LocalExecutionOptions.class),
            WorkerProcessMetricsCollector.instance(),
            env.getClock());
    ExecutionOptions executionOptions =
        checkNotNull(env.getOptions().getOptions(ExecutionOptions.class));
    registryBuilder.registerStrategy(
        new WorkerSpawnStrategy(spawnRunner, executionOptions), "worker");
  }

  @Override
  public void buildComplete(BuildResult result) {
    WorkerOptions options = env != null ? env.getOptions().getOptions(WorkerOptions.class) : null;
    if (options != null && options.getWorkerQuitAfterBuild()) {
      shutdownPool(
          "Build completed, shutting down worker pool...",
          /* alwaysLog= */ false,
          options.getWorkerVerbose());
    }
    if (workerLifecycleManager != null) {
      workerLifecycleManager.stopProcessing();
      workerLifecycleManager.interrupt();
      workerLifecycleManager = null;
    }
    WorkerProcessMetricsCollector.instance().clearKilledWorkerProcessMetrics();
  }

  /** Shuts down the worker pool and sets {#code workerPool} to null. */
  private void shutdownPool(String reason, boolean alwaysLog, boolean workerVerbose) {
    Preconditions.checkArgument(!reason.isEmpty());

    if (workerPool != null) {
      if ((workerVerbose || alwaysLog) && env != null) {
        env.getReporter().handle(Event.info(reason));
      }
      workerPool.close();
      workerPool = null;
    }
  }

  @Override
  public void afterCommand() {
    this.env = null;

    if (this.workerFactory != null) {
      this.workerFactory.setReporter(null);
    }
    WorkerMultiplexerManager.afterCommand();
  }

  @Override
  public void blazeShutdown() {
    shutdownPool(
        "Blaze server shutting down, shutting down worker pool...",
        /* alwaysLog= */ false,
        /* workerVerbose= */ false);
  }

  public WorkerPoolConfig getWorkerPoolConfig() {
    return config;
  }
}
