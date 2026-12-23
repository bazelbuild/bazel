// Copyright 2020 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.worker.WorkerTestUtils.createWorkerKey;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.startsWith;
import static org.mockito.Mockito.doNothing;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceManager;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.SpawnMetrics;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.exec.SpawnExecutingEvent;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.exec.local.LocalExecutionOptions;
import com.google.devtools.build.lib.exec.util.FakeOwner;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.SynchronousTreeDeleter;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.common.options.Converters.RegexPatternConverter;
import com.google.devtools.common.options.Options;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.Semaphore;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.ArgumentCaptor;
import org.mockito.ArgumentMatchers;
import org.mockito.Mock;
import org.mockito.junit.MockitoJUnit;
import org.mockito.junit.MockitoRule;
import org.mockito.stubbing.Answer;

/** Unit tests for the WorkerSpawnRunner. */
@RunWith(JUnit4.class)
public class WorkerSpawnRunnerTest {
  final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  @Rule public final MockitoRule mockito = MockitoJUnit.rule();
  @Mock ExtendedEventHandler reporter;
  @Mock LocalEnvProvider localEnvProvider;
  @Mock ResourceManager resourceManager;
  @Mock SpawnMetrics.Builder spawnMetrics;
  @Mock Spawn spawn;
  @Mock SpawnExecutionContext context;
  @Mock InputMetadataProvider inputFileCache;
  @Mock Worker worker;
  @Mock WorkerOptions options;
  @Mock WorkerProcessMetricsCollector metricsCollector;
  @Mock ResourceManager.ResourceHandle resourceHandle;

  @Before
  public void setUp() throws Exception {
    when(spawn.getInputFiles()).thenReturn(SpawnInputs.empty());
    doNothing()
        .when(metricsCollector)
        .registerWorker(
            anyInt(), anyLong(), any(), anyString(), anyBoolean(), anyBoolean(), anyInt(), any());
    when(spawn.getLocalResources()).thenReturn(ResourceSet.createWithRamCpu(100, 1));
    when(spawn.getPathMapper()).thenReturn(PathMapper.NOOP);
    when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    when(resourceHandle.getWorker()).thenReturn(worker);
  }

  @Test
  public void testExecInWorker_happyPath() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    when(worker.getResponse(0))
        .thenReturn(WorkResponse.newBuilder().setExitCode(0).setOutput("out").build());
    WorkResponse response =
        runner.execInWorker(
            spawn,
            key,
            context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            ImmutableList.of(),
            inputFileCache,
            spawnMetrics);

    assertThat(response).isNotNull();
    assertThat(response.getExitCode()).isEqualTo(0);
    assertThat(response.getRequestId()).isEqualTo(0);
    assertThat(response.getOutput()).isEqualTo("out");
    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    verify(resourceHandle).close();
    verify(resourceHandle, times(0)).invalidateAndClose(any());
    verify(context).lockOutputFiles(eq(0), eq("out"), ArgumentMatchers.isNull());
  }

  private WorkResponse execInWorker(WorkerSpawnRunner runner, WorkerKey key) throws Exception {
    return execInWorker(
        runner, key, new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()));
  }

  private WorkResponse execInWorker(WorkerSpawnRunner runner, WorkerKey key, SandboxInputs inputs)
      throws Exception {
    return runner.execInWorker(
        spawn,
        key,
        context,
        inputs,
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
        ImmutableList.of(),
        inputFileCache,
        spawnMetrics);
  }

  /**
   * Like Windows without --windows_enable_symlinks, a file system that copies files instead of
   * creating symlinks, and that refuses to delete files that were opened without FILE_SHARE_DELETE.
   */
  private static final class NoDeleteWhileOpenFileSystem extends InMemoryFileSystem {
    private final Set<PathFragment> openFiles = new HashSet<>();
    private boolean hardLinksFail = false;

    NoDeleteWhileOpenFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public boolean delete(PathFragment path) throws IOException {
      if (openFiles.contains(path)) {
        throw new IOException(path + " (Permission denied)");
      }
      return super.delete(path);
    }

    @Override
    public boolean supportsSymbolicLinksNatively(PathFragment path) {
      return false;
    }

    @Override
    public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
        throws IOException {
      if (hardLinksFail) {
        throw new IOException(linkPath + " (Too many links)");
      }
      super.createFSDependentHardLink(linkPath, originalPath);
    }

    @Override
    public void createSymbolicLink(
        PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
        throws IOException {
      FileSystemUtils.copyFile(getPath(targetFragment), getPath(linkPath));
    }
  }

  private static final PathFragment JRT_FS = PathFragment.create("external/jdk/lib/jrt-fs.jar");

  /** A sandboxed worker that opens the jrt-fs.jar of a request and never closes it. */
  private static final class JrtFsWorker extends SingleplexWorker {
    private final NoDeleteWhileOpenFileSystem fileSystem;
    private final WorkerExecRoot workerExecRoot;
    private final boolean canPrepare;

    JrtFsWorker(
        NoDeleteWhileOpenFileSystem fileSystem, WorkerKey key, int workerId, boolean canPrepare) {
      super(
          key,
          workerId,
          fileSystem.getPath("/bazel-workers/worker-" + workerId + "/main"),
          fileSystem.getPath("/bazel-workers/worker-" + workerId + ".log"),
          Options.getDefaults(WorkerOptions.class),
          /* cgroupFactory= */ null);
      this.fileSystem = fileSystem;
      this.workerExecRoot =
          new WorkerExecRoot(
              workDir,
              key.getExecRoot(),
              /* extraDirs= */ ImmutableList.of(),
              /* useInMemoryTracking= */ false,
              new WorkerInputStore(fileSystem.getPath("/bazel-workers/_inputs")));
      this.canPrepare = canPrepare;
    }

    Path getJrtFs() {
      return workDir.getRelative(JRT_FS);
    }

    @Override
    public boolean isSandboxed() {
      return true;
    }

    @Override
    public void prepareExecution(
        SandboxInputs inputFiles,
        SandboxOutputs outputs,
        Set<PathFragment> workerFiles,
        ImmutableMap<String, String> clientEnv)
        throws IOException, InterruptedException, UserExecException {
      workerExecRoot.createFileSystem(
          workerFiles, inputFiles, outputs, new SynchronousTreeDeleter());
      super.prepareExecution(inputFiles, outputs, workerFiles, clientEnv);
    }

    @Override
    synchronized void destroy() {
      super.destroy();
      try {
        workDir.getParentDirectory().deleteTree();
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
    }

    @Override
    protected Subprocess createProcess(ImmutableMap<String, String> clientEnv) throws IOException {
      if (!canPrepare) {
        throw new IOException("cannot start");
      }
      return new WorkerTestUtils.FakeSubprocess(new byte[0]) {
        @Override
        public synchronized boolean destroy() {
          fileSystem.openFiles.remove(getJrtFs().asFragment());
          return super.destroy();
        }
      };
    }

    @Override
    synchronized void putRequest(WorkRequest request) throws IOException {
      if (getJrtFs().exists()) {
        fileSystem.openFiles.add(getJrtFs().asFragment());
      }
    }

    @Override
    WorkResponse getResponse(int requestId) {
      return WorkResponse.newBuilder().setOutput("worker " + workerId).build();
    }
  }

  /**
   * Two idle workers that both hold the jrt-fs.jar of an earlier request open, with the real pool
   * and resource manager.
   */
  private final class StaleWorkers {
    final NoDeleteWhileOpenFileSystem fileSystem = new NoDeleteWhileOpenFileSystem();
    final WorkerKey key = createWorkerKey("mnem", fileSystem, /* sandboxed= */ true);
    final List<JrtFsWorker> created = new ArrayList<>();
    final ResourceManager realResourceManager = new ResourceManager();
    final WorkerPool pool;
    final WorkerSpawnRunner runner;
    final Path jrtFs = fileSystem.getPath("/jdk/lib/jrt-fs.jar");
    final SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(JRT_FS, jrtFs), ImmutableMap.of(), ImmutableMap.of())
            .withInputMetadata(input -> FileArtifactValue.createForTesting(jrtFs));
    boolean canPrepareNewWorkers = true;

    StaleWorkers() throws Exception {
      this(/* hardLinksFail= */ false);
    }

    StaleWorkers(boolean hardLinksFail) throws Exception {
      fileSystem.hardLinksFail = hardLinksFail;
      when(spawn.getResourceOwner()).thenReturn(new FakeOwner("mnem", "message", "//foo:bar"));
      pool =
          new WorkerPoolImpl(
              new WorkerFactory(
                  fileSystem.getPath("/bazel-workers"), Options.getDefaults(WorkerOptions.class)) {
                @Override
                public Worker create(WorkerKey key) {
                  JrtFsWorker newWorker =
                      new JrtFsWorker(fileSystem, key, created.size() + 1, canPrepareNewWorkers);
                  created.add(newWorker);
                  return newWorker;
                }
              },
              new WorkerPoolConfig(
                  /* workerMaxInstances= */ ImmutableList.of(Maps.immutableEntry("mnem", 2)),
                  /* workerMaxMultiplexInstances= */ ImmutableList.of()));
      realResourceManager.setAvailableResources(ResourceSet.createWithRamCpu(1000, 2));
      realResourceManager.setWorkerPool(pool);
      runner =
          new WorkerSpawnRunner(
              fileSystem.getPath("/execRoot"),
              pool,
              reporter,
              localEnvProvider,
              /* binTools= */ null,
              realResourceManager,
              /* runfilesTreeUpdater= */ null,
              Options.getDefaults(WorkerOptions.class),
              Options.getDefaults(LocalExecutionOptions.class),
              metricsCollector,
              new JavaClock());

      jrtFs.getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(jrtFs, "jar");
      // Hold the first worker back, so that the first request runs in the second worker. The pool
      // hands out the worker that was returned last.
      Worker first = pool.borrowWorker(key);
      assertThat(execInWorker(runner, key, inputs).getOutput()).isEqualTo("worker 2");
      pool.returnWorker(key, first);
      assertThat(execInWorker(runner, key, inputs).getOutput()).isEqualTo("worker 1");
      assertThat(fileSystem.openFiles)
          .containsExactly(
              created.get(0).getJrtFs().asFragment(), created.get(1).getJrtFs().asFragment());
    }
  }

  @Test
  public void testExecInWorker_allIdleWorkersHoldStaleInputOpen_runsInNewWorker()
      throws Exception {
    StaleWorkers workers = new StaleWorkers();

    WorkResponse response = execInWorker(workers.runner, workers.key);

    assertThat(response.getOutput()).isEqualTo("worker 3");
    // The request can't see the file, which isn't one of its inputs.
    assertThat(workers.created.get(2).getJrtFs().exists()).isFalse();
    // Only the worker that was in the way is gone, together with its sandbox.
    assertThat(workers.created.get(0).getExitValue()).isPresent();
    assertThat(workers.created.get(0).getJrtFs().exists()).isFalse();
    assertThat(workers.created.get(1).getExitValue()).isEmpty();
    assertThat(workers.pool.getIdleWorkers()).containsExactly(2, 3);
    assertThat(workers.pool.getNumActive(workers.key)).isEqualTo(0);
    assertThat(workers.pool.getMaxTotalPerKey(workers.key)).isEqualTo(2);
    assertThat(workers.realResourceManager.inUse()).isFalse();
    // The replaced worker must not take the output lock, which would cancel a remote branch.
    verify(context, times(3)).lockOutputFiles(eq(0), any(), any());
    verify(context, times(3)).lockOutputFiles(anyInt(), any(), any());
  }

  @Test
  public void testExecInWorker_unchangedInputHeldOpen_startsNoWorker() throws Exception {
    assertOnlyAChangedInputStartsAWorker(new StaleWorkers());
  }

  @Test
  public void testExecInWorker_unchangedCopyHeldOpen_startsNoWorker() throws Exception {
    assertOnlyAChangedInputStartsAWorker(new StaleWorkers(/* hardLinksFail= */ true));
  }

  private void assertOnlyAChangedInputStartsAWorker(StaleWorkers workers) throws Exception {
    for (int i = 0; i < 5; i++) {
      assertThat(execInWorker(workers.runner, workers.key, workers.inputs).getOutput())
          .isEqualTo("worker 1");
    }

    assertThat(workers.created).hasSize(2);

    // Only a change of the file takes a new worker, and only one.
    FileSystemUtils.writeContentAsLatin1(workers.jrtFs, "new");
    for (int i = 0; i < 5; i++) {
      assertThat(execInWorker(workers.runner, workers.key, workers.inputs).getOutput())
          .isEqualTo("worker 3");
    }
    assertThat(workers.created).hasSize(3);
    assertThat(FileSystemUtils.readContent(workers.created.get(2).getJrtFs(), ISO_8859_1))
        .isEqualTo("new");
  }

  @Test
  public void testExecInWorker_usedWorkerFailsToPrepareForAnotherReason_fails() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    when(worker.isSandboxed()).thenReturn(true);
    when(worker.getExitValue()).thenReturn(Optional.empty());
    when(worker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
    when(worker.hasPreparedExecution()).thenReturn(true);
    doThrow(new IOException("disk full")).when(worker).prepareExecution(any(), any(), any(), any());

    UserExecException e = assertThrows(UserExecException.class, () -> execInWorker(runner, key));

    assertThat(e).hasMessageThat().contains("disk full");
    verify(resourceHandle, never()).replaceWorker(any());
    verify(resourceHandle).invalidateAndClose(e);
  }

  @Test
  public void testExecInWorker_replacementWorkerFailsToPrepare_fails() throws Exception {
    StaleWorkers workers = new StaleWorkers();
    workers.canPrepareNewWorkers = false;

    UserExecException e =
        assertThrows(UserExecException.class, () -> execInWorker(workers.runner, workers.key));

    assertThat(e)
        .hasMessageThat()
        .contains("IOException while preparing the execution environment of a worker");
    assertThat(e).hasMessageThat().contains("cannot start");
    // The reason for the replacement is part of the message.
    assertThat(e).hasMessageThat().contains("jrt-fs.jar (Permission denied)");
    // A failure that isn't caused by the sandbox of a worker doesn't end every idle worker.
    assertThat(workers.created).hasSize(3);
    assertThat(workers.pool.getIdleWorkers()).containsExactly(2);
    assertThat(workers.pool.getNumActive(workers.key)).isEqualTo(0);
    assertThat(workers.realResourceManager.inUse()).isFalse();
  }

  @Test
  public void testExecInWorker_newSandboxedWorkerFailsToPrepare_fails() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    when(worker.isSandboxed()).thenReturn(true);
    when(worker.getExitValue()).thenReturn(Optional.empty());
    when(worker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
    when(worker.hasPreparedExecution()).thenCallRealMethod();
    doThrow(new StaleSandboxException(new IOException("Permission denied")))
        .when(worker)
        .prepareExecution(any(), any(), any(), any());

    UserExecException e = assertThrows(UserExecException.class, () -> execInWorker(runner, key));

    assertThat(e)
        .hasMessageThat()
        .contains("IOException while preparing the execution environment of a worker");
    verify(resourceHandle, never()).replaceWorker(any());
    verify(resourceHandle).invalidateAndClose(e);
  }

  @Test
  public void testExec_deniesActionsNotAllowedLocally() throws Exception {
    LocalExecutionOptions localExecutionOptions = Options.getDefaults(LocalExecutionOptions.class);
    localExecutionOptions.setAllowedLocalAction(new RegexPatternConverter().convert("none"));
    WorkerSpawnRunner runner =
        createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class), localExecutionOptions);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(owner.getMnemonic()).thenReturn("Javac");
    when(spawn.getResourceOwner()).thenReturn(owner);
    FileOutErr fileOutErr = new FileOutErr(fs.getPath("/stdout"), fs.getPath("/stderr"));
    when(context.getFileOutErr()).thenReturn(fileOutErr);

    SpawnResult result = runner.exec(spawn, context);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.EXECUTION_DENIED);
    assertThat(fileOutErr.errAsLatin1())
        .isEqualTo("Action type Javac is not allowed to run locally due to regex filter: none\n");
    verify(context, never()).prefetchInputsAndWait();
    verify(resourceManager, never()).acquireResources(any(), any(), any());
  }

  @Test
  public void testExecInWorker_virtualInputs_doesntQueryInputFileCache() throws Exception {
    Path execRoot = fs.getPath("/execRoot");
    Path workDir = execRoot.getRelative("workdir");

    WorkerSpawnRunner runner =
        new WorkerSpawnRunner(
            execRoot,
            WorkerTestUtils.createTestWorkerPool(worker),
            reporter,
            localEnvProvider,
            /* binTools= */ null,
            resourceManager,
            /* runfilesTreeUpdater= */ null,
            Options.getDefaults(WorkerOptions.class),
            Options.getDefaults(LocalExecutionOptions.class),
            metricsCollector,
            new JavaClock());
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");

    SandboxHelper sandboxHelper = new SandboxHelper(execRoot, workDir);
    sandboxHelper.addAndCreateVirtualInput("input", "content");

    VirtualActionInput virtualActionInput =
        Iterables.getOnlyElement(
            sandboxHelper.getSandboxInputs().getVirtualInputDigests().keySet());

    when(worker.getResponse(0))
        .thenReturn(WorkResponse.newBuilder().setExitCode(0).setOutput("out").build());
    when(spawn.getInputFiles())
        .thenAnswer(
            invocation ->
                SpawnInputs.of(
                    NestedSetBuilder.create(
                        Order.COMPILE_ORDER, (ActionInput) virtualActionInput)));

    WorkResponse response =
        runner.execInWorker(
            spawn,
            key,
            context,
            sandboxHelper.getSandboxInputs(),
            sandboxHelper.getSandboxOutputs(),
            ImmutableList.of(),
            inputFileCache,
            spawnMetrics);

    assertThat(response).isNotNull();
    assertThat(response.getExitCode()).isEqualTo(0);
    assertThat(response.getRequestId()).isEqualTo(0);
    assertThat(response.getOutput()).isEqualTo("out");
    assertThat(logFile.exists()).isFalse();
    verify(inputFileCache, never()).getInputMetadata(virtualActionInput);
    verify(resourceHandle).close();
    verify(resourceHandle, times(0)).invalidateAndClose(any());
    verify(context).lockOutputFiles(eq(0), startsWith("out"), ArgumentMatchers.isNull());
  }

  @Test
  public void testExecInWorker_finishesAsyncOnInterrupt() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    InterruptedException interruptedException = new InterruptedException();
    when(worker.getResponse(anyInt()))
        .thenThrow(interruptedException)
        .thenReturn(WorkResponse.newBuilder().setRequestId(2).build());
    assertThrows(
        InterruptedException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics));
    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    verify(worker).putRequest(WorkRequest.newBuilder().setRequestId(0).build());
    verify(resourceHandle, times(0)).close();
    verify(resourceHandle).invalidateAndClose(interruptedException);
  }

  @Test
  public void testExecInWorker_sendsCancelMessageOnInterrupt() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    workerOptions.setWorkerCancellation(true);
    workerOptions.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("", true)));
    when(spawn.getExecutionInfo())
        .thenReturn(ImmutableMap.of(ExecutionRequirements.SUPPORTS_WORKER_CANCELLATION, "1"));
    when(worker.isSandboxed()).thenReturn(true);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    Semaphore secondResponseRequested = new Semaphore(0);
    // Fake that the getting the regular response gets interrupted and we then answer the cancel.
    when(worker.getResponse(anyInt()))
        .thenThrow(new InterruptedException())
        .thenAnswer(
            invocation -> {
              secondResponseRequested.release();
              return WorkResponse.newBuilder()
                  .setRequestId(invocation.getArgument(0))
                  .setWasCancelled(true)
                  .build();
            });
    assertThrows(
        InterruptedException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics));
    secondResponseRequested.acquire();
    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    ArgumentCaptor<WorkRequest> argumentCaptor = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker, times(2)).putRequest(argumentCaptor.capture());
    assertThat(argumentCaptor.getAllValues().get(0))
        .isEqualTo(WorkRequest.newBuilder().setRequestId(0).build());
    assertThat(argumentCaptor.getAllValues().get(1))
        .isEqualTo(WorkRequest.newBuilder().setRequestId(0).setCancel(true).build());
    // Wait until thread produced by WorkerSpawnRunner.finishWorkAsync is finshed and returned
    // resources via resourceHandle.
    Thread.sleep(50);
    verify(resourceHandle).close();
    verify(resourceHandle, times(0)).invalidateAndClose(any());
  }

  @Test
  public void testCreateCancelRequest_default() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkRequest request = runner.createCancelRequest(1);
    assertThat(request).isEqualTo(WorkRequest.newBuilder().setRequestId(1).setCancel(true).build());
  }

  @Test
  public void testCreateCancelRequest_verbose() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    workerOptions.setWorkerVerbose(true);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkRequest request = runner.createCancelRequest(1);
    assertThat(request)
        .isEqualTo(
            WorkRequest.newBuilder()
                .setRequestId(1)
                .setCancel(true)
                .setVerbosity(WorkerSpawnRunner.VERBOSE_LEVEL)
                .build());
  }

  @Test
  public void testExecInWorker_sendsCancelMessageOnInterrupt_verbose() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    workerOptions.setWorkerCancellation(true);
    workerOptions.setWorkerVerbose(true);
    workerOptions.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("", true)));
    when(spawn.getExecutionInfo())
        .thenReturn(ImmutableMap.of(ExecutionRequirements.SUPPORTS_WORKER_CANCELLATION, "1"));
    when(worker.isSandboxed()).thenReturn(true);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    Semaphore secondResponseRequested = new Semaphore(0);
    // Fake that the getting the regular response gets interrupted and we then answer the cancel.
    when(worker.getResponse(anyInt()))
        .thenThrow(new InterruptedException())
        .thenAnswer(
            invocation -> {
              secondResponseRequested.release();
              return WorkResponse.newBuilder()
                  .setRequestId(invocation.getArgument(0))
                  .setWasCancelled(true)
                  .build();
            });
    assertThrows(
        InterruptedException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics));
    secondResponseRequested.acquire();
    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    ArgumentCaptor<WorkRequest> argumentCaptor = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker, times(2)).putRequest(argumentCaptor.capture());
    assertThat(argumentCaptor.getAllValues().get(0))
        .isEqualTo(
            WorkRequest.newBuilder()
                .setRequestId(0)
                .setVerbosity(WorkerSpawnRunner.VERBOSE_LEVEL)
                .build());
    assertThat(argumentCaptor.getAllValues().get(1))
        .isEqualTo(
            WorkRequest.newBuilder()
                .setRequestId(0)
                .setCancel(true)
                .setVerbosity(WorkerSpawnRunner.VERBOSE_LEVEL)
                .build());
    // Wait until thread produced by WorkerSpawnRunner.finishWorkAsync is finshed and returned
    // resources via resourceHandle.
    Thread.sleep(Duration.ofMillis(50));
    verify(resourceHandle).close();
    verify(resourceHandle, never()).invalidateAndClose(any());
  }

  @Test
  public void testExecInWorker_unsandboxedDiesOnInterrupt() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    workerOptions.setWorkerCancellation(true);
    workerOptions.setWorkerSandboxing(ImmutableList.of(Maps.immutableEntry("", false)));
    when(spawn.getExecutionInfo())
        .thenReturn(ImmutableMap.of(ExecutionRequirements.SUPPORTS_WORKER_CANCELLATION, "1"));
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    InterruptedException interruptedException = new InterruptedException();
    when(worker.getResponse(anyInt())).thenThrow(interruptedException);
    // Since this worker is not sandboxed, it will just get killed on interrupt.
    assertThrows(
        InterruptedException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics));

    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    ArgumentCaptor<WorkRequest> argumentCaptor = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker).putRequest(argumentCaptor.capture());
    assertThat(argumentCaptor.getAllValues().get(0))
        .isEqualTo(WorkRequest.newBuilder().setRequestId(0).build());
    verify(resourceHandle, times(0)).close();
    verify(resourceHandle).invalidateAndClose(interruptedException);
  }

  @Test
  public void testExecInWorker_noMultiplexWithDynamic() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    workerOptions.setWorkerMultiplex(true);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    // This worker key just so happens to be multiplex and require sandboxing.
    WorkerKey key = createWorkerKey(WorkerProtocolFormat.JSON, fs, true);
    Path logFile = fs.getPath("/worker.log");
    when(worker.getResponse(0))
        .thenReturn(
            WorkResponse.newBuilder().setExitCode(0).setRequestId(0).setOutput("out").build());
    WorkResponse response =
        runner.execInWorker(
            spawn,
            key,
            context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            ImmutableList.of(),
            inputFileCache,
            spawnMetrics);

    assertThat(response).isNotNull();
    assertThat(response.getExitCode()).isEqualTo(0);
    assertThat(response.getRequestId()).isEqualTo(0);
    assertThat(response.getOutput()).isEqualTo("out");
    assertThat(logFile.exists()).isFalse();
    verify(context).report(SpawnExecutingEvent.create("worker"));
    verify(resourceHandle).close();
    verify(resourceHandle, times(0)).invalidateAndClose(any());
    verify(context).lockOutputFiles(eq(0), startsWith("out"), ArgumentMatchers.isNull());
  }

  private void assertRecordedResponsethrowsException(String recordedResponse, String exceptionText)
      throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    Path logFile = fs.getPath("/worker.log");
    when(worker.getLogFile()).thenReturn(logFile);
    when(worker.getResponse(0)).thenThrow(new IOException("Bad protobuf"));
    when(worker.getRecordingStreamMessage()).thenReturn(recordedResponse);
    when(worker.getExitValue()).thenReturn(Optional.of(2));
    String workerLog = "Log from worker\n";
    FileSystemUtils.writeIsoLatin1(logFile, workerLog);
    UserExecException execException =
        assertThrows(
            UserExecException.class,
            () ->
                runner.execInWorker(
                    spawn,
                    key,
                    context,
                    new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                    SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                    ImmutableList.of(),
                    inputFileCache,
                    spawnMetrics));

    assertThat(execException).hasMessageThat().contains(exceptionText);
    if (!recordedResponse.isEmpty()) {
      assertThat(execException)
          .hasMessageThat()
          .contains(logMarker("Exception details") + "java.io.IOException: Bad protobuf");

      assertThat(execException)
          .hasMessageThat()
          .contains(
              logMarker("Start of response") + recordedResponse + logMarker("End of response"));
    }
    assertThat(execException)
        .hasMessageThat()
        .contains(logMarker("Start of log, file at " + logFile.getPathString()) + workerLog);
    verify(context)
        .lockOutputFiles(
            eq(2), ArgumentMatchers.contains(exceptionText), ArgumentMatchers.isNull());
    verify(resourceHandle).invalidateAndClose(execException);
  }

  @Test
  public void testExecInWorker_showsLogFileInException() throws Exception {
    assertRecordedResponsethrowsException("Some text", "unparseable WorkResponse!\n");
  }

  @Test
  public void testExecInWorker_throwsWithEmptyResponse() throws Exception {
    assertRecordedResponsethrowsException("", "did not return a WorkResponse");
  }

  @Test
  public void testExpandArgument_expandsArgumentsRecursively() throws Exception {
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    FileSystemUtils.writeIsoLatin1(fs.getPath("/file"), "arg1\n@file2\nmulti arg\n");
    FileSystemUtils.writeIsoLatin1(fs.getPath("/file2"), "arg2\narg3");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(
                PathFragment.create("file"),
                fs.getPath("/file"),
                PathFragment.create("file2"),
                fs.getPath("/file2")),
            ImmutableMap.of(),
            ImmutableMap.of());
    WorkerSpawnRunner.expandArgument(inputs, "@file", requestBuilder);
    assertThat(requestBuilder.getArgumentsList())
        .containsExactly("arg1", "arg2", "arg3", "multi arg", "");
  }

  @Test
  public void testExpandArgument_expandsOnlyProperArguments() throws Exception {
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    FileSystemUtils.writeIsoLatin1(fs.getPath("/file"), "arg1\n@@nonfile\n@foo//bar\narg2");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("file"), fs.getPath("/file")),
            ImmutableMap.of(),
            ImmutableMap.of());
    WorkerSpawnRunner.expandArgument(inputs, "@file", requestBuilder);
    assertThat(requestBuilder.getArgumentsList())
        .containsExactly("arg1", "@@nonfile", "@foo//bar", "arg2");
  }

  @Test
  public void testExpandArgument_failsOnMissingFile() {
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("file"), fs.getPath("/dir/file")),
            ImmutableMap.of(),
            ImmutableMap.of());
    IOException e =
        assertThrows(
            IOException.class,
            () -> WorkerSpawnRunner.expandArgument(inputs, "@file", requestBuilder));
    assertThat(e).hasMessageThat().contains("file");
    assertThat(e).hasMessageThat().contains("/dir/file");
  }

  @Test
  public void testCanExec_checksRequirements() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    when(spawn.getMnemonic()).thenReturn("Mnemonic");

    // Missing "supports-workers"
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(runner.canExec(spawn)).isFalse();

    // Missing toolFiles
    when(spawn.getExecutionInfo())
        .thenReturn(ImmutableMap.of(ExecutionRequirements.SUPPORTS_WORKERS, "1"));
    when(spawn.getToolFiles())
        .thenAnswer(
            (Answer<NestedSet<ActionInput>>)
                invocation -> NestedSetBuilder.emptySet(Order.STABLE_ORDER));
    assertThat(runner.canExec(spawn)).isFalse();

    // Minimum requirements met
    NestedSet<ActionInput> toolFiles =
        NestedSetBuilder.create(
            Order.STABLE_ORDER,
            ActionInputHelper.fromPath("myTools/tool1"),
            ActionInputHelper.fromPath("myTools/tool2"));
    // Using `thenAnswer` to work around Mockito type capture issues.
    when(spawn.getToolFiles()).thenAnswer((Answer<NestedSet<ActionInput>>) invocation -> toolFiles);
    assertThat(runner.canExec(spawn)).isTrue();
  }

  @Test
  public void testCanExec_obeysAllowlist() throws Exception {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    WorkerSpawnRunner runner = createWorkerSpawnRunner(workerOptions);
    when(spawn.getMnemonic()).thenReturn("Mnemonic");
    NestedSet<ActionInput> toolFiles =
        NestedSetBuilder.create(
            Order.STABLE_ORDER,
            ActionInputHelper.fromPath("myTools/tool1"),
            ActionInputHelper.fromPath("myTools/tool2"));
    // Using `thenAnswer` to work around Mockito type capture issues.
    when(spawn.getToolFiles()).thenAnswer((Answer<NestedSet<ActionInput>>) invocation -> toolFiles);

    // Allowed due to no allowlist
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS,
                "1",
                ExecutionRequirements.WORKER_KEY_MNEMONIC,
                "WKM2"));
    assertThat(runner.canExec(spawn)).isTrue();

    workerOptions.setAllowlist(ImmutableList.of("WKM1", "Mnemonic"));

    // Blocked by allowlist
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS,
                "1",
                ExecutionRequirements.WORKER_KEY_MNEMONIC,
                "WKM2"));
    assertThat(runner.canExec(spawn)).isFalse();

    // On allowlist
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS,
                "1",
                ExecutionRequirements.WORKER_KEY_MNEMONIC,
                "WKM1"));
    assertThat(runner.canExec(spawn)).isTrue();

    // On allowlist
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS,
                "1",
                ExecutionRequirements.WORKER_KEY_MNEMONIC,
                "WKM1"));
    assertThat(runner.canExec(spawn)).isTrue();

    // Invalid mnemonic rejected cleanly instead of throwing
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of(
                ExecutionRequirements.SUPPORTS_WORKERS,
                "1",
                ExecutionRequirements.WORKER_KEY_MNEMONIC,
                "../InvalidMnemonic"));
    assertThat(runner.canExec(spawn)).isFalse();
  }

  private WorkerSpawnRunner createWorkerSpawnRunner(WorkerOptions workerOptions) {
    return createWorkerSpawnRunner(workerOptions, Options.getDefaults(LocalExecutionOptions.class));
  }

  private WorkerSpawnRunner createWorkerSpawnRunner(
      WorkerOptions workerOptions, LocalExecutionOptions localExecutionOptions) {
    return new WorkerSpawnRunner(
        fs.getPath("/execRoot"),
        WorkerTestUtils.createTestWorkerPool(worker),
        reporter,
        localEnvProvider,
        /* binTools= */ null,
        resourceManager,
        /* runfilesTreeUpdater= */ null,
        workerOptions,
        localExecutionOptions,
        metricsCollector,
        new JavaClock());
  }

  @Test
  public void testExpandArgument_failsOnUndeclaredInput() {
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of());
    IOException e =
        assertThrows(
            IOException.class,
            () -> WorkerSpawnRunner.expandArgument(inputs, "@file", requestBuilder));
    assertThat(e).hasMessageThat().contains("file");
    assertThat(e).hasMessageThat().contains("declared input");
  }

  private static String logMarker(String text) {
    return "---8<---8<--- " + text + " ---8<---8<---\n";
  }
}
