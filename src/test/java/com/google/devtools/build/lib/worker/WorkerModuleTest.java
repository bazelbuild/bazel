// Copyright 2021 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat.JSON;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import com.google.common.eventbus.EventBus;
import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.buildtool.BuildRequest;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase.RecordingExceptionHandler;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.BlazeWorkspace;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.AsynchronousTreeDeleter;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.mockito.Mock;
import org.mockito.junit.MockitoJUnit;
import org.mockito.junit.MockitoRule;

/** Tests for WorkerModule. I bet you didn't see that coming, eh? */
@RunWith(TestParameterInjector.class)
public class WorkerModuleTest {
  @Rule public final MockitoRule mockito = MockitoJUnit.rule();
  @Mock CommandEnvironment env;
  @Mock BuildRequest request;
  @Mock OptionsParsingResult startupOptionsProvider;

  private final LockableFileSystem fs = new LockableFileSystem();
  private StoredEventHandler storedEventHandler;

  @Test
  public void buildStarting_createsPools()
      throws AbruptExitException, IOException, InterruptedException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    module.buildStarting(request);

    assertThat(storedEventHandler.getEvents()).isEmpty();
    assertThat(fs.getPath("/outputRoot/outputBase/bazel-workers").exists()).isFalse();
    assertThat(module.workerPool).isNotNull();

    WorkerKey workerKey = WorkerTestUtils.createWorkerKey(JSON, fs);
    Worker worker = module.workerPool.borrowWorker(workerKey);

    assertThat(worker.workerKey).isEqualTo(workerKey);
    assertThat(fs.getPath("/outputRoot/outputBase/bazel-workers").exists()).isTrue();
  }

  @Test
  public void buildStarting_noRestartOnSandboxChange() throws IOException, AbruptExitException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();

    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    Path aLog = workerDir.getRelative("f.log");
    workerDir.createDirectoryAndParents();
    aLog.createSymbolicLink(PathFragment.EMPTY_FRAGMENT);
    WorkerPool oldPool = module.workerPool;
    options.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("", true)));
    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();
    assertThat(module.workerPool).isSameInstanceAs(oldPool);
    assertThat(aLog.exists()).isTrue();
  }

  @Test
  public void buildStarting_restartsOnOutputbaseChanges() throws IOException, AbruptExitException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();

    // Log file from old root, doesn't get cleaned
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    Path oldLog = workerDir.getRelative("f.log");
    workerDir.createDirectoryAndParents();
    oldLog.createSymbolicLink(PathFragment.EMPTY_FRAGMENT);

    WorkerPool oldPool = module.workerPool;
    setupEnvironment("/otherRootDir");
    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(storedEventHandler.getEvents().get(0).getMessage())
        .contains("Worker factory configuration has changed");
    assertThat(module.workerPool).isNotSameInstanceAs(oldPool);
    WorkerKey workerKey = WorkerTestUtils.createWorkerKey(fs, "mnemonic", false);
    module.workerFactory.create(workerKey);
    assertThat(fs.getPath("/otherRootDir/outputBase/bazel-workers").exists()).isTrue();
    assertThat(oldLog.exists()).isTrue();
  }

  @Test
  public void buildStarting_restartsOnUseCgroupsOnLinuxChanges()
      throws IOException, AbruptExitException, OptionsParsingException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options =
        Options.parse(WorkerOptions.class, "--noexperimental_worker_use_cgroups_on_linux")
            .getOptions();
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    // Check that new pools/factories are made with default options
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();

    WorkerPool oldPool = module.workerPool;
    WorkerOptions newOptions =
        Options.parse(WorkerOptions.class, "--experimental_worker_use_cgroups_on_linux")
            .getOptions();
    when(request.getOptions(WorkerOptions.class)).thenReturn(newOptions);

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(storedEventHandler.getEvents().get(0).getMessage())
        .contains("Worker factory configuration has changed");
    assertThat(module.workerPool).isNotSameInstanceAs(oldPool);
  }

  @Test
  public void buildStarting_clearsLogsOnFactoryCreation() throws IOException, AbruptExitException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    workerDir.createDirectoryAndParents();
    Path oldLog = workerDir.getRelative("f.log");
    oldLog.createSymbolicLink(PathFragment.EMPTY_FRAGMENT);

    module.beforeCommand(env);
    module.buildStarting(request);

    assertThat(storedEventHandler.getEvents()).isEmpty();
    assertThat(fs.getPath("/outputRoot/outputBase/bazel-workers").exists()).isTrue();
    assertThat(oldLog.exists()).isFalse();
  }

  @Test
  public void buildStarting_restartsOnNumMultiplexWorkersChanges()
      throws IOException, AbruptExitException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    // Check that new pools/factories are made with default options
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();

    WorkerPool oldPool = module.workerPool;
    options.setWorkerMaxMultiplexInstances(Lists.newArrayList(Maps.immutableEntry("foo", 42)));
    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(storedEventHandler.getEvents().get(0).getMessage())
        .contains("Worker pool configuration has changed");
    assertThat(module.workerPool).isNotSameInstanceAs(oldPool);
  }

  @Test
  public void buildStarting_restartsOnNumWorkersChanges() throws IOException, AbruptExitException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;

    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    // Check that new pools/factories are made with default options
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).isEmpty();

    WorkerPool oldPool = module.workerPool;
    options.setWorkerMaxInstances(Lists.newArrayList(Maps.immutableEntry("bar", 3)));
    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(storedEventHandler.getEvents().get(0).getMessage())
        .contains("Worker pool configuration has changed");
    assertThat(module.workerPool).isNotSameInstanceAs(oldPool);
  }

  @Test
  public void buildStarting_survivesNoWorkerDir() throws Exception {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;

    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");

    // Check that new pools/factories can be created without a worker dir.
    module.buildStarting(request);

    // But once we try to get a worker, it should fail. This forces a situation where we can't
    // have a workerDir.
    assertThat(workerDir.exists()).isFalse();
    workerDir.getParentDirectory().createDirectoryAndParents();
    workerDir.getParentDirectory().setWritable(false);

    // But an actual worker cannot be created.
    WorkerKey key = WorkerTestUtils.createWorkerKey(fs, "Work", /* proxied= */ false);
    assertThrows(IOException.class, () -> module.workerPool.borrowWorker(key));
  }

  @Test
  public void buildStarting_cleansStaleTrashDirCleanedOnFirstBuild() throws Exception {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;

    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    Path trashBase = workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    trashBase.createDirectoryAndParents();

    Path staleTrash = trashBase.getChild("random-trash");

    staleTrash.createDirectoryAndParents();
    module.buildStarting(request);
    // Trash is cleaned upon first build.
    assertThat(staleTrash.exists()).isFalse();

    staleTrash.createDirectoryAndParents();
    module.buildStarting(request);
    // Trash is not cleaned upon subsequent builds.
    assertThat(staleTrash.exists()).isTrue();
  }

  @Test
  public void buildStarting_deletesWorkerDirsOfEarlierServerOnFirstBuild() throws Exception {
    WorkerModule module = new WorkerModule();
    when(request.getOptions(WorkerOptions.class)).thenReturn(WorkerOptions.DEFAULTS);
    setupEnvironment("/outputRoot");
    module.beforeCommand(env);
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    Path singleplex = workerDir.getRelative("worker-1-Javac");
    Path multiplex = workerDir.getRelative("Javac-multiplex-worker-1-workdir");
    singleplex.getRelative("_main/external").createDirectoryAndParents();
    multiplex.getRelative("_main/__sandbox/2/_main").createDirectoryAndParents();

    module.buildStarting(request);

    assertThat(singleplex.exists()).isFalse();
    assertThat(multiplex.exists()).isFalse();

    // A worker of this server.
    singleplex.getRelative("_main/external").createDirectoryAndParents();
    module.buildStarting(request);

    assertThat(singleplex.getRelative("_main/external").exists()).isTrue();
    module.treeDeleter.shutdown();
    assertThat(workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR).getDirectoryEntries())
        .isEmpty();
    assertThat(storedEventHandler.getEvents()).isEmpty();
  }

  @Test
  public void buildStarting_leftoverThatCannotBeDeletedDoesNotKeepOthers() throws Exception {
    when(request.getOptions(WorkerOptions.class)).thenReturn(WorkerOptions.DEFAULTS);
    setupEnvironment("/outputRoot");
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    Path trashBase = workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    for (String dir : ImmutableList.of("worker-1-Javac", "worker-2-Javac", "worker-3-Javac")) {
      workerDir.getRelative(dir).createDirectoryAndParents();
    }
    for (String dir : ImmutableList.of("0", "1", "2")) {
      trashBase.getRelative(dir).createDirectoryAndParents();
    }
    FileSystemUtils.writeContentAsLatin1(workerDir.getRelative("worker-2-Javac/locked"), "");
    FileSystemUtils.writeContentAsLatin1(trashBase.getRelative("1/locked"), "");
    fs.lockedFile = "locked";

    WorkerModule module = new WorkerModule();
    module.beforeCommand(env);
    module.buildStarting(request);
    module.treeDeleter.shutdown();

    // One warning for both, and none for the old trash directory that one of them is in.
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    Event warning = storedEventHandler.getEvents().get(0);
    assertThat(warning.getKind()).isEqualTo(EventKind.WARNING);
    assertThat(warning.getMessage())
        .matches(
            "Could not delete old worker directories \\(2\\), the first is"
                + " '(.*/worker-2-Javac|.*/_moved_trash_dir/1)':"
                + " \\1/locked \\(Permission denied\\)");
    assertThat(getFilesAndEmptyDirs(workerDir))
        .containsExactly(
            workerDir.getRelative("worker-2-Javac/locked"),
            trashBase.getRelative("1/locked"),
            workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR + "-1"));

    fs.lockedFile = null;
    module = new WorkerModule();
    module.beforeCommand(env);
    module.buildStarting(request);
    module.treeDeleter.shutdown();

    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(getFilesAndEmptyDirs(workerDir))
        .containsExactly(workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR + "-2"));
  }

  @Test
  public void buildStarting_manyLeftovers_areNotDeletedByCaller() throws Exception {
    when(request.getOptions(WorkerOptions.class)).thenReturn(WorkerOptions.DEFAULTS);
    setupEnvironment("/outputRoot");
    Path workerDir = fs.getPath("/outputRoot/outputBase/bazel-workers");
    // More than the tree deleter queues.
    for (int i = 0; i < 600; i++) {
      workerDir.getRelative("worker-" + i + "-Javac/_main").createDirectoryAndParents();
    }
    // The deletions in the background can't go on until the build has started.
    fs.foregroundThread = Thread.currentThread();

    WorkerModule module = new WorkerModule();
    module.beforeCommand(env);
    module.buildStarting(request);

    Path trashBase = workerDir.getChild(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    assertThat(workerDir.getDirectoryEntries()).containsExactly(trashBase);
    assertThat(fs.treesDeletedInForeground.get()).isEqualTo(0);

    fs.backgroundDeletionsMayStart.countDown();
    module.treeDeleter.shutdown();
    assertThat(trashBase.getDirectoryEntries()).isEmpty();
    assertThat(storedEventHandler.getEvents()).isEmpty();
  }

  @Test
  public void buildStarting_workerDoesNotGetLeftoverThatCannotBeDeleted() throws Exception {
    when(request.getOptions(WorkerOptions.class)).thenReturn(WorkerOptions.DEFAULTS);
    setupEnvironment("/outputRoot");
    WorkerKey key =
        WorkerTestUtils.createWorkerKey("Javac", fs, /* multiplex= */ false, /* sandboxed= */ true);
    WorkerModule module = new WorkerModule();
    module.beforeCommand(env);
    module.buildStarting(request);
    int lastId = module.workerPool.borrowWorker(key).getWorkerId();
    // The IDs go on in this process, so this is what the next worker would get.
    Path leftover = module.workerFactory.getSandboxedWorkerPath(key, lastId + 1);
    leftover.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(leftover.getChild("locked"), "");
    fs.lockedFile = "locked";

    module = new WorkerModule();
    module.beforeCommand(env);
    module.buildStarting(request);
    Worker worker = module.workerPool.borrowWorker(key);

    assertThat(leftover.getChild("locked").exists()).isTrue();
    assertThat(worker.getWorkerId()).isEqualTo(lastId + 2);
    Path workDir = module.workerFactory.getSandboxedWorkerPath(key, worker.getWorkerId());
    assertThat(workDir.getParentDirectory().exists()).isFalse();
  }

  private static ImmutableList<Path> getFilesAndEmptyDirs(Path dir) throws IOException {
    ImmutableList.Builder<Path> result = ImmutableList.builder();
    if (dir.isDirectory() && !dir.getDirectoryEntries().isEmpty()) {
      for (Path entry : dir.getDirectoryEntries()) {
        result.addAll(getFilesAndEmptyDirs(entry));
      }
    } else {
      result.add(dir);
    }
    return result.build();
  }

  @Test
  public void buildComplete_respectsWorkerQuitAfterBuild(
      @TestParameter boolean workerQuitAfterBuild)
      throws IOException, AbruptExitException, OptionsParsingException {
    WorkerModule module = new WorkerModule();
    WorkerOptions options =
        Options.parse(
                WorkerOptions.class,
                "--experimental_total_worker_memory_limit_mb=100",
                workerQuitAfterBuild ? "--worker_quit_after_build" : "--noworker_quit_after_build")
            .getOptions();
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");
    when(startupOptionsProvider.getOptions(WorkerOptions.class)).thenReturn(options);
    when(env.getOptions()).thenReturn(startupOptionsProvider);

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(module.workerPool).isNotNull();
    assertThat(module.workerLifecycleManager).isNotNull();

    module.buildComplete(new BuildResult(/* startTimeMillis= */ 1));
    module.afterCommand();

    if (workerQuitAfterBuild) {
      assertThat(module.workerPool).isNull();
    } else {
      assertThat(module.workerPool).isNotNull();
    }
    assertThat(module.workerLifecycleManager).isNull();
  }

  private void setupEnvironment(String rootDir) throws IOException, AbruptExitException {
    storedEventHandler = new StoredEventHandler();
    Path root = fs.getPath(rootDir);
    Path outputBase = root.getRelative("outputBase");
    outputBase.createDirectoryAndParents();
    when(env.getOutputBase()).thenReturn(outputBase);
    Path workspace = fs.getPath("/workspace");
    when(env.getWorkingDirectory()).thenReturn(workspace);
    ServerDirectories serverDirectories =
        new ServerDirectories(
            root.getRelative("userroot/install"), outputBase, root.getRelative("userroot"));
    BlazeRuntime blazeRuntime =
        new BlazeRuntime.Builder()
            .setProductName("bazel")
            .setServerDirectories(serverDirectories)
            .setStartupOptionsProvider(startupOptionsProvider)
            .build();
    when(env.getRuntime()).thenReturn(blazeRuntime);
    BlazeDirectories blazeDirectories = new BlazeDirectories(serverDirectories, null, "blaze");
    BlazeWorkspace blazeWorkspace =
        new BlazeWorkspace(
            blazeRuntime,
            blazeDirectories,
            /* skyframeExecutor= */ null,
            new RecordingExceptionHandler(),
            /* workspaceStatusActionFactory= */ null,
            BinTools.forUnitTesting(fs.getPath("/execroot"), ImmutableList.of()),
            /* allocationTracker= */ null,
            /* syscallCache= */ null,
            /* analysisCodecRegistrySupplier= */ null,
            /* remoteAnalysisCachingServicesSupplier= */ null,
            /* fingerprinterForAnalysisCaching= */ null,
            /* allowExternalRepositories= */ true);
    when(env.getBlazeWorkspace()).thenReturn(blazeWorkspace);
    when(env.getDirectories()).thenReturn(blazeDirectories);
    EventBus eventBus = new EventBus();
    when(env.getEventBus()).thenReturn(eventBus);
    when(env.getReporter())
        .thenReturn(new Reporter(new EventBusEventHandler(eventBus), storedEventHandler));
  }
  @Test
  public void beforeCommand_clean_shutsDownWorkerPool() throws Exception {
    WorkerModule module = new WorkerModule();
    WorkerOptions options = WorkerOptions.DEFAULTS;
    when(request.getOptions(WorkerOptions.class)).thenReturn(options);
    setupEnvironment("/outputRoot");

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(module.workerPool).isNotNull();

    OptionsParser parser = OptionsParser.builder().optionsClasses(WorkerOptions.class).build();
    parser.parse("--worker_verbose");
    when(env.getCommandName()).thenReturn("clean");
    when(env.getOptions()).thenReturn(parser);
    module.beforeCommand(env);

    assertThat(module.workerPool).isNull();
    assertThat(storedEventHandler.getEvents()).hasSize(1);
    assertThat(storedEventHandler.getEvents().get(0).getMessage())
        .contains("Clean command is running, shutting down worker pool...");
  }

  /**
   * Doesn't delete files with a given name, and doesn't rename the directories above them, like
   * Windows if a process has these files open.
   */
  private static final class LockableFileSystem extends InMemoryFileSystem {
    @Nullable private volatile String lockedFile;

    /** If set, other threads delete trees only after {@link #backgroundDeletionsMayStart}. */
    @Nullable private volatile Thread foregroundThread;

    private final CountDownLatch backgroundDeletionsMayStart = new CountDownLatch(1);
    private final AtomicInteger treesDeletedInForeground = new AtomicInteger();

    LockableFileSystem() {
      super(BlazeClock.instance(), DigestHashFunction.SHA256);
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      if (path.getBaseName().equals(lockedFile)) {
        throw new IOException(path + " (Permission denied)");
      }
      return super.delete(path);
    }

    @Override
    public void deleteTree(PathFragment path) throws IOException {
      if (Thread.currentThread().equals(foregroundThread)) {
        treesDeletedInForeground.incrementAndGet();
      } else if (foregroundThread != null) {
        Uninterruptibles.awaitUninterruptibly(backgroundDeletionsMayStart);
      }
      super.deleteTree(path);
    }

    @Override
    public void renameTo(PathFragment sourcePath, PathFragment targetPath) throws IOException {
      for (Path path : getFilesAndEmptyDirs(getPath(sourcePath))) {
        if (path.getBaseName().equals(lockedFile)) {
          throw new IOException(sourcePath + " (Permission denied)");
        }
      }
      super.renameTo(sourcePath, targetPath);
    }
  }
}
