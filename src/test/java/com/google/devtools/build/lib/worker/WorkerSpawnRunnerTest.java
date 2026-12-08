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
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.startsWith;
import static org.mockito.Mockito.doNothing;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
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
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.exec.SpawnExecutingEvent;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.exec.local.LocalExecutionOptions;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.devtools.common.options.Converters.RegexPatternConverter;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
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

  @Test
  public void testExecInWorker_closesPendingProofAfterReusedBorrow() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    ClonePrivateToolProofStore.Registration registration =
        mock(ClonePrivateToolProofStore.Registration.class);
    when(worker.getResponse(0)).thenReturn(WorkResponse.newBuilder().setExitCode(0).build());

    runner.execInWorker(
        spawn, createWorkerKey(fs, "mnem", false), context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableList.of(),
        inputFileCache, spawnMetrics, null, new java.util.TreeMap<>(), registration);

    verify(registration).close();
  }

  @Test
  public void testExecInWorker_closesPendingProofWhenAcquisitionIsInterrupted() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    ClonePrivateToolProofStore.Registration registration =
        mock(ClonePrivateToolProofStore.Registration.class);
    when(resourceManager.acquireResources(any(), any(), any()))
        .thenThrow(new InterruptedException("borrow interrupted"));

    assertThrows(
        InterruptedException.class,
        () -> runner.execInWorker(
            spawn, createWorkerKey(fs, "mnem", false), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableList.of(),
            inputFileCache, spawnMetrics, null, new java.util.TreeMap<>(), registration));

    verify(registration).close();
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
  public void testExecInWorker_nonCloneRequestRetainsSourcePathAndMetadataDigest()
      throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key = createWorkerKey(fs, "mnem", false);
    ActionInput source = ActionInputHelper.fromPath("pkg/source");
    when(spawn.getInputFiles())
        .thenReturn(SpawnInputs.of(NestedSetBuilder.create(Order.COMPILE_ORDER, source)));
    FileArtifactValue metadata = mock(FileArtifactValue.class);
    when(metadata.getDigest()).thenReturn(new byte[] {0x42});
    when(inputFileCache.getInputMetadata(source)).thenReturn(metadata);
    when(worker.getResponse(0)).thenReturn(WorkResponse.getDefaultInstance());

    runner.execInWorker(
        spawn,
        key,
        context,
        new SandboxInputs(Map.of(), Map.of(), Map.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
        ImmutableList.of(),
        inputFileCache,
        spawnMetrics);

    ArgumentCaptor<WorkRequest> requests = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker).putRequest(requests.capture());
    assertThat(requests.getValue().getInputs(0).getPath()).isEqualTo("pkg/source");
    assertThat(requests.getValue().getInputs(0).getDigest())
        .isEqualTo(ByteString.copyFromUtf8("42"));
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
  public void testExecInWorker_clonePrivateInvalidatedOnInterrupt() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    InterruptedException interrupted = new InterruptedException();
    when(worker.isSandboxed()).thenReturn(true);
    when(worker.getResponse(anyInt())).thenThrow(interrupted);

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
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(interrupted);
    verify(resourceHandle, never()).close();
    verify(worker, times(1)).getResponse(anyInt());
  }

  private static DarwinCloneWorkerMappedInputs.SplitInputs emptyCloneInputs() {
    DarwinCloneWorkerMappedInputs.SplitInputs split =
        mock(DarwinCloneWorkerMappedInputs.SplitInputs.class);
    DarwinCloneWorkerMappedInputs.EligibleInputs regular =
        mock(DarwinCloneWorkerMappedInputs.EligibleInputs.class);
    SandboxInputs empty = new SandboxInputs(Map.of(), Map.of(), Map.of());
    when(split.tools()).thenReturn(empty);
    when(split.requestFlagFiles()).thenReturn(empty);
    when(split.expandedArguments()).thenReturn(List.of());
    when(split.regular()).thenReturn(regular);
    when(regular.inputs()).thenReturn(empty);
    when(regular.copyDigestsForStager()).thenReturn(Map.of());
    when(regular.copyLinkDigestsForRequest()).thenReturn(Map.of());
    return split;
  }

  private WorkerKey nativeSwcKey() {
    return createWorkerKey(
            WorkerProtocolFormat.PROTO,
            fs,
            "SWCCompile",
            /* multiplex= */ false,
            /* sandboxed= */ true,
            /* dynamic= */ false,
            "swcx-worker",
            "--clone-private-inline",
            "--persistent_worker")
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
  }

  private WorkerKey nativeOxcKey(String executable) {
    return createWorkerKey(
            WorkerProtocolFormat.PROTO, fs, "OxcTranspile", false, true, false,
            "tools/" + executable, "--persistent_worker")
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
  }

  private void markInlineMany() {
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1");
    when(spawn.getResourceOwner()).thenReturn(owner);
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(markers);
  }

  private static SandboxOutputs oxcOutputs() {
    PathFragment js = PathFragment.create("dist/a.js");
    PathFragment map = PathFragment.create("dist/a.js.map");
    return SandboxOutputs.create(ImmutableMap.of(js, js, map, map), ImmutableMap.of());
  }

  @Test
  public void resolvedSourceLinkCliFallbackRequiresExactMarkedOxcStartup() throws Exception {
    markInlineMany();
    when(spawn.getMnemonic()).thenReturn("OxcTranspile");
    assertThat(WorkerSpawnRunner.checkedOxcResolvedSourceLinkFallback(
        spawn, nativeOxcKey("transpiler_bin"), oxcOutputs(), true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedOxcResolvedSourceLinkFallback(
        spawn, nativeOxcKey("esbuild_worker_bin"), oxcOutputs(), true)).isFalse();
    when(spawn.getMnemonic()).thenReturn("OXCTranspile");
    assertThat(WorkerSpawnRunner.checkedOxcResolvedSourceLinkFallback(
        spawn, nativeOxcKey("transpiler_bin"), oxcOutputs(), true)).isFalse();
    when(spawn.getMnemonic()).thenReturn("OxcTranspile");
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedOxcResolvedSourceLinkFallback(
        spawn, nativeSwcKey(), oxcOutputs(), true));
    assertThrows(IOException.class, () -> WorkerSpawnRunner.checkedOxcResolvedSourceLinkFallback(
        spawn, nativeOxcKey("transpiler_bin"), oxcOutputs(), false));
  }

  private WorkerSpawnRunner bootstrapRunner() {
    return new WorkerSpawnRunner(
        fs.getPath("/execRoot"), WorkerTestUtils.createTestWorkerPool(worker), reporter,
        localEnvProvider, /* binTools= */ null, resourceManager,
        /* runfilesTreeUpdater= */ null, Options.getDefaults(WorkerOptions.class),
        Options.getDefaults(LocalExecutionOptions.class), metricsCollector, new JavaClock(),
        new WorkerSpawnRunner.VerifiedToolProofs(), /* clonePrivateBootstrapEnabled= */ true);
  }

  private WorkerKey nativeSwcPairKey() {
    PathFragment executable = PathFragment.create("bin/swcx-worker");
    return new WorkerKey(
        ImmutableList.of("bin/swcx-worker", "--clone-private-inline", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execRoot"), "SWCCompile", com.google.common.hash.HashCode.fromInt(1),
        com.google.common.collect.ImmutableSortedMap.of(), true, false, false, false,
        WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a",
            new ToolBootstrapSnapshot(
                Map.of(executable, new Tool(Kind.FILE, executable, null,
                    ByteString.copyFrom(new byte[32]))), Map.of(executable, 0100755)));
  }

  private WorkerKey swcAddonPairKey() {
    String root = "bazel-out/darwin_arm64-opt-exec/bin/pkg/addon_worker_tools";
    PathFragment node = PathFragment.create(root + "/bin/node");
    PathFragment script = PathFragment.create(root + "/worker.js");
    return new WorkerKey(
        ImmutableList.of(node.getPathString(), "--preserve-symlinks-main", script.getPathString(),
            "--imports", "--cohort=//pkg:target", "--manifest=pkg/manifest.json",
            "--inline-output", "--private-input-root=../../inputs", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execRoot"), "SWCWorkerCompile", com.google.common.hash.HashCode.fromInt(1),
        com.google.common.collect.ImmutableSortedMap.of(), true, false, false, false,
        WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a",
            new ToolBootstrapSnapshot(
                Map.of(node, new Tool(Kind.FILE, node, null, ByteString.copyFrom(new byte[32])),
                    script, new Tool(Kind.FILE, script, null, ByteString.copyFrom(new byte[32]))),
                Map.of(node, 0100755, script, 0100644)));
  }

  private WorkerKey directOutputsKey() {
    String root = "bazel-out/darwin_arm64-opt-exec/bin/pkg/node_worker_tools";
    PathFragment node = PathFragment.create(root + "/bin/node");
    PathFragment script = PathFragment.create(root + "/worker.js");
    return new WorkerKey(
        ImmutableList.of(node.getPathString(), "--preserve-symlinks-main", script.getPathString(),
            "--imports", "--cohort=//pkg:target", "--manifest=pkg/manifest.json",
            "--direct-outputs", "--private-input-root=../../inputs", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execRoot"), "NodeCompile", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a",
            new ToolBootstrapSnapshot(
                Map.of(node, new Tool(Kind.FILE, node, null, ByteString.copyFrom(new byte[32])),
                    script, new Tool(Kind.FILE, script, null, ByteString.copyFrom(new byte[32]))),
                Map.of(node, 0100755, script, 0100644)));
  }

  private WorkerKey nativeEsbuildDirectKey() {
    PathFragment binary = PathFragment.create(
        "bazel-out/darwin_arm64-opt-exec/bin/tools/esbuild_worker_bin");
    return new WorkerKey(
        ImmutableList.of(binary.getPathString(), "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
        fs.getPath("/execRoot"), "EsbuildBundle", HashCode.fromInt(1),
        ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a",
            new ToolBootstrapSnapshot(
                Map.of(binary, new Tool(Kind.FILE, binary, null,
                    ByteString.copyFrom(new byte[32]))),
                Map.of(binary, 0100755)));
  }

  private static SandboxOutputs directOutputs() {
    PathFragment js = PathFragment.create("dist/app.js");
    PathFragment css = PathFragment.create("dist/app.css");
    return SandboxOutputs.create(ImmutableMap.of(js, js, css, css), ImmutableMap.of());
  }

  private void markDirectOutputs() {
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-direct-outputs", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
  }

  @Test
  public void directOutputsGrantRequiresBothMarkersAndBoundedFiles() throws Exception {
    WorkerKey key = directOutputsKey();
    SandboxOutputs outputs = directOutputs();
    markDirectOutputs();
    ActionExecutionMetadata owner = spawn.getResourceOwner();
    ImmutableMap<String, String> markers = spawn.getExecutionInfo();

    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true)).isTrue();
    PathFragment file = PathFragment.create("dist/app.js");
    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
        SandboxOutputs.create(ImmutableMap.of(file, file), ImmutableMap.of()), true)).isTrue();
    PathFragment tree = PathFragment.create("dist/bundle");
    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(tree, tree)), true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(file, file), ImmutableMap.of(tree, tree)), true));
    PathFragment secondTree = PathFragment.create("dist/second");
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(),
                ImmutableMap.of(tree, tree, secondTree, secondTree)), true));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, false));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-direct-outputs", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-direct-outputs", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-direct-outputs", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(markers);

    for (String conflict : List.of("supports-darwin-clone-private-sass-pair",
        "supports-darwin-clone-private-sass-project-pair",
        "supports-darwin-clone-private-sass-multi",
        "supports-darwin-clone-private-swc-pair",
        "supports-darwin-clone-private-swc-addon-pair",
        "supports-darwin-clone-private-inline-multi",
        "supports-darwin-clone-private-sparse-typecheck")) {
      when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.<String, String>builder()
          .putAll(markers).put(conflict, "1").buildOrThrow());
      assertThrows(IOException.class,
          () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
      when(spawn.getExecutionInfo()).thenReturn(markers);
      when(owner.getExecutionInfo()).thenReturn(ImmutableMap.<String, String>builder()
          .putAll(markers).put(conflict, "1").buildOrThrow());
      assertThrows(IOException.class,
          () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, outputs, true));
      when(owner.getExecutionInfo()).thenReturn(markers);
    }

    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, swcAddonPairKey(), outputs, true));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()), true));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(file, file), ImmutableMap.of(file, file)), true));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(
                ImmutableMap.of(file, PathFragment.create("dist/other.js")), ImmutableMap.of()),
            true));
    ImmutableMap.Builder<PathFragment, PathFragment> many = ImmutableMap.builder();
    for (int i = 0; i < 257; i++) {
      PathFragment path = PathFragment.create("dist/file" + i + ".js");
      many.put(path, path);
    }
    ImmutableMap<PathFragment, PathFragment> all = many.buildOrThrow();
    ImmutableMap.Builder<PathFragment, PathFragment> max = ImmutableMap.builder();
    all.entrySet().stream().limit(256).forEach(entry -> max.put(entry.getKey(), entry.getValue()));
    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
        SandboxOutputs.create(max.buildOrThrow(), ImmutableMap.of()), true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key,
            SandboxOutputs.create(all, ImmutableMap.of()), true));
  }

  @Test
  public void nativeEsbuildTreeRequiresDirectOutputGrantWithoutInlineManyGrant() throws Exception {
    WorkerKey key = nativeEsbuildDirectKey();
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs output = SandboxOutputs.create(
        ImmutableMap.of(), ImmutableMap.of(tree, tree));
    markDirectOutputs();

    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, output, true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedInlineManyAction(spawn, key, output, true)).isFalse();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, output, false));
    when(spawn.getResourceOwner().getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, output, true));
  }

  @Test
  public void nativeEsbuildInlineFilesDoNotRequireDirectOutputGrant() throws Exception {
    WorkerKey key = nativeEsbuildDirectKey();
    PathFragment js = PathFragment.create("dist/app.js");
    PathFragment map = PathFragment.create("dist/app.js.map");
    SandboxOutputs files = SandboxOutputs.create(
        ImmutableMap.of(js, js, map, map), ImmutableMap.of());
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs treeOutput = SandboxOutputs.create(
        ImmutableMap.of(), ImmutableMap.of(tree, tree));
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);

    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, files, true)).isFalse();
    assertThat(WorkerSpawnRunner.checkedInlineManyAction(spawn, key, files, true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedDirectOutputsAction(spawn, key, treeOutput, true)).isFalse();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key, treeOutput, true));
  }

  @Test
  public void markedDirectOutputsEnableWorkerBeforePrepareAndPublish() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker privateWorker = mockNativeSwcWorker();
    markDirectOutputs();
    SandboxOutputs outputs = directOutputs();
    when(privateWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setClonePrivateDirectFileOutputs(true).build());

    runner.execInWorker(spawn, directOutputsKey(), context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        outputs, ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs());

    org.mockito.InOrder order = org.mockito.Mockito.inOrder(privateWorker);
    order.verify(privateWorker).enableDirectOutputsForAction();
    order.verify(privateWorker).prepareClonePrivateExecution(any(), eq(outputs), any());
    verify(context).lockOutputFiles(eq(0), eq(""), ArgumentMatchers.isNull());
    verify(privateWorker).finishExecution(any(), eq(outputs));
    verify(resourceHandle).close();
  }

  @Test
  public void unmarkedDirectOutputsCannotStartWorker() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker privateWorker = mockNativeSwcWorker();
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());

    assertThrows(IOException.class, () -> runner.execInWorker(spawn, directOutputsKey(), context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        directOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));

    verify(privateWorker, never()).enableDirectOutputsForAction();
    verify(privateWorker, never()).prepareClonePrivateExecution(any(), any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
  }

  @Test
  public void mismatchedDirectOutputReplyNeverLocksOrPublishes() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker privateWorker = mockNativeSwcWorker();
    markDirectOutputs();
    when(privateWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId((int) invocation.getArgument(0) + 1)
            .setClonePrivateDirectFileOutputs(true).build());

    assertThrows(UserExecException.class, () -> runner.execInWorker(spawn, directOutputsKey(),
        context, new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        directOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));

    verify(privateWorker).enableDirectOutputsForAction();
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(privateWorker, never()).finishExecution(any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void sparseTypecheckRequiresDeclaredGrantAndDirectMarkerOutput() throws Exception {
    WorkerKey key = createWorkerKey(fs, false, true, false)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    PathFragment marker = PathFragment.create("pkg/check.typecheck.ok");
    SandboxOutputs outputs = SandboxOutputs.create(
        ImmutableMap.of(marker, marker), ImmutableMap.of());
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    when(spawn.getMnemonic()).thenReturn("TsProjectCheck");
    ImmutableMap<String, String> declared = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-input-namespace", "1",
        "supports-darwin-clone-private-sparse-typecheck", "1");
    when(spawn.getExecutionInfo()).thenReturn(declared);
    when(owner.getExecutionInfo()).thenReturn(declared);
    assertThat(WorkerSpawnRunner.checkedSparseTypecheckAction(spawn, key, outputs, true)).isTrue();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSparseTypecheckAction(spawn, key, outputs, false));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSparseTypecheckAction(spawn, key, outputs, true));
    when(owner.getExecutionInfo()).thenReturn(declared);
    PathFragment other = PathFragment.create("pkg/out.js");
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSparseTypecheckAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(other, other), ImmutableMap.of()), true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(WorkerSpawnRunner.checkedSparseTypecheckAction(spawn, key, outputs, true)).isFalse();
  }

  @Test
  public void swcAddonPairRequiresActionAndOwnerGrantAndRejectsConflicts() throws Exception {
    WorkerKey key = swcAddonPairKey();
    SandboxOutputs outputs = swcPairOutputs();
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-addon-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    assertThat(WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true)).isFalse();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, false));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, nativeSwcPairKey(), outputs, true));
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true));
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-addon-pair", "0"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-addon-pair", "1",
        "supports-darwin-clone-private-swc-pair", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true));
  }

  @Test
  public void markedSwcAddonPairUsesPairValidationAndOutputLock() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker nodeWorker = mockNativeSwcWorker();
    when(nodeWorker.isNativeSwc()).thenReturn(false);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-addon-pair", "1");
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(nodeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.copyFromUtf8("map")).build());
    runner.execInWorker(spawn, swcAddonPairKey(), context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        swcPairOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs());
    verify(nodeWorker).enableSwcPairForAction();
    verify(context).lockOutputFiles(eq(0), eq(""), ArgumentMatchers.isNull());
    verify(nodeWorker).finishExecution(any(), any());

    org.mockito.Mockito.reset(context, resourceHandle, nodeWorker);
    when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    when(resourceHandle.getWorker()).thenReturn(nodeWorker);
    when(nodeWorker.getExitValue()).thenReturn(Optional.empty());
    when(nodeWorker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
    when(nodeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(ByteString.copyFromUtf8("js")).build());
    assertThrows(UserExecException.class,
        () -> runner.execInWorker(spawn, swcAddonPairKey(), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            swcPairOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
            emptyCloneInputs()));
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(nodeWorker, never()).finishExecution(any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void unmarkedNodeStaysSingleOutputAndRejectsMap() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker nodeWorker = mockNativeSwcWorker();
    when(nodeWorker.isNativeSwc()).thenReturn(false);
    PathFragment js = PathFragment.create("dist/conversion/convert.js");
    SandboxOutputs single = SandboxOutputs.create(ImmutableMap.of(js, js), ImmutableMap.of());
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(WorkerSpawnRunner.checkedSwcAddonPairAction(
        spawn, swcAddonPairKey(), single, true)).isFalse();
    when(nodeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.EMPTY).build());
    assertThrows(UserExecException.class,
        () -> runner.execInWorker(spawn, swcAddonPairKey(), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            single, ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));
    verify(nodeWorker, never()).enableSwcPairForAction();
    verify(nodeWorker, never()).finishExecution(any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
  }

  private static SandboxOutputs swcPairOutputs() {
    PathFragment js = PathFragment.create("dist/conversion/convert.js");
    PathFragment map = PathFragment.create(js.getPathString() + ".map");
    return SandboxOutputs.create(ImmutableMap.of(js, js, map, map), ImmutableMap.of());
  }

  private void markSwcPair() {
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(spawn.getResourceOwner()).thenReturn(owner);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-pair", "1");
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(markers);
  }

  private WorkerSpawnRunner swcPairRunner() {
    return new WorkerSpawnRunner(
        fs.getPath("/execRoot"), WorkerTestUtils.createTestWorkerPool(worker), reporter,
        localEnvProvider, null, resourceManager, null,
        Options.getDefaults(WorkerOptions.class),
        Options.getDefaults(LocalExecutionOptions.class), metricsCollector, new JavaClock(),
        new WorkerSpawnRunner.VerifiedToolProofs(), true);
  }

  private static final String SASS_MANY_ROOT =
      "bazel-out/darwin_arm64-opt-exec/bin/pkg/owner_sass_worker_tools";
  private static final String SASS_MANY_OUTPUT =
      "bazel-out/darwin_arm64-fastbuild/bin/pkg/owner/";

  private WorkerKey sassManyKey() {
    ImmutableMap.Builder<PathFragment, Tool> tools = ImmutableMap.builder();
    ImmutableMap.Builder<PathFragment, Integer> modes = ImmutableMap.builder();
    for (String name : List.of("bin/node", "worker.js", "sass/sass.dart.js")) {
      PathFragment path = PathFragment.create(SASS_MANY_ROOT + "/" + name);
      tools.put(path, new Tool(Kind.FILE, path, null, ByteString.copyFrom(new byte[32])));
      modes.put(path, name.equals("bin/node") ? 0100755 : 0100644);
    }
    return new WorkerKey(
        ImmutableList.of(SASS_MANY_ROOT + "/bin/node", "--preserve-symlinks-main",
            SASS_MANY_ROOT + "/worker.js", "--imports", "--cohort=//pkg:owner",
            "--manifest=bazel-out/darwin_arm64-fastbuild/bin/pkg/owner.manifest",
            "--inline-output", "--private-input-root=../../inputs", "--persistent_worker"),
        ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"), fs.getPath("/execRoot"),
        "SassMapPrivateWorker", HashCode.fromInt(1), ImmutableSortedMap.of(),
        true, false, false, false, WorkerProtocolFormat.PROTO)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:owner"), "cfg",
            new ToolBootstrapSnapshot(tools.buildOrThrow(), modes.buildOrThrow()));
  }

  private static SandboxOutputs sassManyOutputs() {
    PathFragment first = PathFragment.create(SASS_MANY_OUTPUT + "first.css");
    PathFragment second = PathFragment.create(SASS_MANY_OUTPUT + "second.css");
    return SandboxOutputs.create(ImmutableMap.of(first, first, second, second), ImmutableMap.of());
  }

  @Test
  public void inlineManyGrantIsStructuralAcrossConfiguredToolLocations() throws Exception {
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1");
    when(spawn.getResourceOwner()).thenReturn(owner);
    when(spawn.getExecutionInfo()).thenReturn(markers);
    when(owner.getExecutionInfo()).thenReturn(markers);

    for (String executable : List.of(
        "bazel-out/darwin_arm64-opt-exec/bin/external/aspect_rules_oxc+/oxc/private/transpiler_bin",
        "bazel-out/darwin_arm64-opt-exec/bin/tools/esbuild_worker_bin",
        "bazel-out/darwin_arm64-opt-exec/bin/another_rule/transpiler_bin")) {
      PathFragment path = PathFragment.create(executable);
      WorkerKey key = new WorkerKey(
          ImmutableList.of(executable, "--persistent_worker"),
          ImmutableMap.of("BAZEL_BINDIR", ".", "TMPDIR", "/tmp"),
          fs.getPath("/execroot"), "NativeTranspile", HashCode.fromInt(1),
          ImmutableSortedMap.of(), true, false, false, false, WorkerProtocolFormat.PROTO)
          .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:owner"), "cfg",
              new ToolBootstrapSnapshot(
                  Map.of(path, new Tool(Kind.FILE, path, null,
                      ByteString.copyFrom(new byte[32]))),
                  Map.of(path, 0100755)));
      PathFragment js = PathFragment.create("dist/a.js");
      PathFragment map = PathFragment.create("dist/a.js.map");
      SandboxOutputs outputs = SandboxOutputs.create(
          ImmutableMap.of(js, js, map, map), ImmutableMap.of());

      assertThat(WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true)).isTrue();
      assertThat(WorkerSpawnRunner.checkedSwcAddonPairAction(spawn, key, outputs, true)).isFalse();
      assertThat(WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true)).isFalse();
      assertThat(WorkerSpawnRunner.checkedSassPairAction(spawn, key, outputs, true)).isFalse();
      assertThat(WorkerSpawnRunner.checkedSassProjectPairAction(spawn, key, outputs, true)).isFalse();
      when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
      assertThrows(IOException.class,
          () -> WorkerSpawnRunner.checkedInlineManyAction(spawn, key, outputs, true));
      when(owner.getExecutionInfo()).thenReturn(markers);
    }
  }

  private static ByteString sassManyResponseBytes(String... entries) throws IOException {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    CodedOutputStream output = CodedOutputStream.newInstance(bytes);
    for (int i = 0; i < entries.length; i += 2) {
      ByteArrayOutputStream entryBytes = new ByteArrayOutputStream();
      CodedOutputStream entry = CodedOutputStream.newInstance(entryBytes);
      entry.writeString(1, entries[i]);
      entry.writeString(2, entries[i + 1]);
      entry.flush();
      output.writeByteArray(1, entryBytes.toByteArray());
    }
    output.flush();
    return ByteString.copyFrom(bytes.toByteArray());
  }

  private void markSassMany() {
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    ImmutableMap<String, String> markers = ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-sass-multi", "1");
    when(spawn.getResourceOwner()).thenReturn(owner);
    when(owner.getExecutionInfo()).thenReturn(markers);
    when(spawn.getExecutionInfo()).thenReturn(markers);
  }

  @Test
  public void sassManyResponseRequiresExactDeclaredCssSetBeforePublication() throws Exception {
    String first = SASS_MANY_OUTPUT + "first.css";
    String second = SASS_MANY_OUTPUT + "second.css";
    ByteString valid = sassManyResponseBytes(first, "css1", second, "css2");
    WorkerKey key = sassManyKey();
    SandboxOutputs outputs = sassManyOutputs();
    markSassMany();
    assertThat(WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true)).isTrue();
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker privateWorker = mockNativeSwcWorker();
    when(privateWorker.isNativeSwc()).thenReturn(false);
    when(privateWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(valid).build());
    runner.execInWorker(spawn, key, context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        outputs, ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs());
    verify(privateWorker).enableSassManyForAction();
    verify(context).lockOutputFiles(eq(0), eq(""), ArgumentMatchers.isNull());
    verify(privateWorker).finishExecution(any(), any());

    for (WorkResponse bad : List.of(
        WorkResponse.newBuilder().setInlineOutput(sassManyResponseBytes(first, "css1")).build(),
        WorkResponse.newBuilder().setInlineOutput(sassManyResponseBytes(
            first, "css1", first, "css2")).build(),
        WorkResponse.newBuilder().setInlineOutput(sassManyResponseBytes(
            first, "css1", SASS_MANY_OUTPUT + "other.css", "css2")).build(),
        WorkResponse.newBuilder().setInlineOutput(valid).setInlineSourceMap(ByteString.EMPTY).build(),
        WorkResponse.newBuilder().setInlineOutput(valid).setOutput("unexpected").build(),
        WorkResponse.newBuilder().setExitCode(1).setInlineOutput(valid).build(),
        WorkResponse.newBuilder().setInlineOutput(ByteString.copyFrom(new byte[1024 * 1024 + 1]))
            .build())) {
      org.mockito.Mockito.reset(context, resourceHandle, privateWorker);
      when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
      when(resourceHandle.getWorker()).thenReturn(privateWorker);
      when(privateWorker.getExitValue()).thenReturn(Optional.empty());
      when(privateWorker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
      when(privateWorker.getResponse(anyInt())).thenAnswer(invocation ->
          bad.toBuilder().setRequestId(invocation.getArgument(0)).build());
      assertThrows(UserExecException.class, () -> runner.execInWorker(spawn, key, context,
          new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
          outputs, ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));
      verify(privateWorker).enableSassManyForAction();
      verify(context, never()).lockOutputFiles(anyInt(), any(), any());
      verify(privateWorker, never()).finishExecution(any(), any());
      verify(resourceHandle).invalidateAndClose(any());
    }
  }

  @Test
  public void unmarkedSassManyResponseCannotPublishTwoCssFiles() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    WorkerKey key = sassManyKey();
    SandboxOutputs outputs = sassManyOutputs();
    DarwinCloneSingleplexWorker privateWorker = mockNativeSwcWorker();
    when(privateWorker.isNativeSwc()).thenReturn(false);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(WorkerSpawnRunner.checkedSassManyAction(spawn, key, outputs, true)).isFalse();
    when(privateWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(sassManyResponseBytes(SASS_MANY_OUTPUT + "first.css", "css1",
                SASS_MANY_OUTPUT + "second.css", "css2")).build());
    assertThrows(IOException.class, () -> runner.execInWorker(spawn, key, context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        outputs, ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));
    verify(privateWorker, never()).enableSassManyForAction();
    verify(privateWorker, never()).getResponse(anyInt());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(privateWorker, never()).finishExecution(any(), any());
  }

  @Test
  public void swcPairNeedsBothDeclaredMarkersAndExactNativeOutputs() throws Exception {
    WorkerKey key = nativeSwcPairKey();
    SandboxOutputs outputs = swcPairOutputs();
    markSwcPair();
    assertThat(WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true)).isTrue();
    assertThat(WorkerSpawnRunner.checkedSassPairAction(spawn, key, outputs, true)).isFalse();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, false));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, nativeSwcKey(), outputs, true));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(
                PathFragment.create("dist/conversion/convert.js"),
                PathFragment.create("dist/conversion/convert.js")), ImmutableMap.of()), true));
    PathFragment js = PathFragment.create("dist/conversion/convert.js");
    PathFragment wrongMap = PathFragment.create("dist/conversion/other.js.map");
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key,
            SandboxOutputs.create(ImmutableMap.of(js, js, wrongMap, wrongMap), ImmutableMap.of()),
            true));
    ActionExecutionMetadata owner = spawn.getResourceOwner();
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true));
    ImmutableMap<String, String> declaredMarkers = spawn.getExecutionInfo();
    when(owner.getExecutionInfo()).thenReturn(declaredMarkers);
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true));
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-swc-pair", "1",
        "supports-darwin-clone-private-sass-pair", "1"));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSwcPairAction(spawn, key, outputs, true));
  }

  @Test
  public void markedSwcPairEnablesPairModeAndLocksBeforePublication() throws Exception {
    WorkerSpawnRunner runner = swcPairRunner();
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    markSwcPair();
    when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.copyFromUtf8("map")).build());
    WorkResponse response = runner.execInWorker(spawn, nativeSwcPairKey(), context,
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        swcPairOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs());
    assertThat(response.getInlineSourceMap().toStringUtf8()).isEqualTo("map");
    verify(nativeWorker).enableSwcPairForAction();
    verify(context).lockOutputFiles(eq(0), eq(""), ArgumentMatchers.isNull());
    verify(nativeWorker).finishExecution(any(), any());
    verify(resourceHandle).close();
  }

  @Test
  public void swcPairMalformedMapResponseNeverLocksOrPublishes() throws Exception {
    for (WorkResponse bad : List.of(
        WorkResponse.newBuilder().setInlineOutput(ByteString.copyFromUtf8("js")).build(),
        WorkResponse.newBuilder().setInlineSourceMap(ByteString.copyFromUtf8("map")).build(),
        WorkResponse.newBuilder().setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.copyFrom(new byte[1024 * 1024])).build(),
        WorkResponse.newBuilder().setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.EMPTY).setOutput("unexpected").build())) {
      WorkerSpawnRunner runner = swcPairRunner();
      DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
      markSwcPair();
      when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
          bad.toBuilder().setRequestId(invocation.getArgument(0)).build());
      assertThrows(UserExecException.class,
          () -> runner.execInWorker(spawn, nativeSwcPairKey(), context,
              new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
              swcPairOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
              emptyCloneInputs()));
      verify(nativeWorker, never()).finishExecution(any(), any());
      verify(context, never()).lockOutputFiles(anyInt(), any(), any());
      verify(resourceHandle).invalidateAndClose(any());
      org.mockito.Mockito.reset(context, resourceHandle);
      when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    }
  }

  @Test
  public void unmarkedSwcSingleOutputStillRejectsInlineMap() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0))
            .setInlineOutput(ByteString.copyFromUtf8("js"))
            .setInlineSourceMap(ByteString.copyFromUtf8("map")).build());
    PathFragment js = PathFragment.create("out.js");
    assertThrows(UserExecException.class,
        () -> runner.execInWorker(spawn, nativeSwcKey(), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableMap.of(js, js), ImmutableMap.of()),
            ImmutableList.of(), inputFileCache, spawnMetrics, emptyCloneInputs()));
    verify(nativeWorker, never()).finishExecution(any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  private DarwinCloneSingleplexWorker mockNativeSwcWorker() {
    DarwinCloneSingleplexWorker nativeWorker = mock(DarwinCloneSingleplexWorker.class);
    when(resourceHandle.getWorker()).thenReturn(nativeWorker);
    when(nativeWorker.isNativeSwc()).thenReturn(true);
    when(nativeWorker.getExitValue()).thenReturn(Optional.empty());
    when(nativeWorker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
    return nativeWorker;
  }

  @Test
  public void testExecInWorker_nativeSwcFallbackReturnsValidatedRequestArgs() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    ImmutableList<String> arguments =
        ImmutableList.of("compile", "pkg/source.ts", "--out-file=out.js", "--source-maps=false");
    when(nativeWorker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setExitCode(125)
                    .setClonePrivateFallbackReason(ClonePrivateFallbackReason.UNSUPPORTED_CONFIG)
                    .build());
    PathFragment output = PathFragment.create("out.js");
    DarwinCloneWorkerMappedInputs.SplitInputs validated = emptyCloneInputs();
    when(validated.expandedArguments()).thenReturn(arguments);

    ClonePrivateCliFallbackException fallback =
        assertThrows(
            ClonePrivateCliFallbackException.class,
            () ->
                runner.execInWorker(
                    spawn,
                    nativeSwcKey(),
                    context,
                    new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                    SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
                    arguments,
                    inputFileCache,
                    spawnMetrics,
                    validated));

    ArgumentCaptor<WorkRequest> requests = ArgumentCaptor.forClass(WorkRequest.class);
    verify(nativeWorker).putRequest(requests.capture());
    assertThat(fallback.cliArguments()).containsExactlyElementsIn(requests.getValue().getArgumentsList())
        .inOrder();
    assertThat(fallback.cliArguments()).containsExactlyElementsIn(arguments).inOrder();
    verify(nativeWorker).finishExecution(any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(resourceHandle).close();
    verify(resourceHandle, never()).invalidateAndClose(any());
  }

  @Test
  public void oxcInlineManyOutputTooLargeHandsOffExactRequestArguments() throws Exception {
    markInlineMany();
    for (String name : List.of("transpiler_bin", "transpiler")) {
      WorkerSpawnRunner runner = bootstrapRunner();
      DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
      when(nativeWorker.isNativeSwc()).thenReturn(false);
      when(nativeWorker.isNativeOxcInlineMany()).thenReturn(true);
      when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
          WorkResponse.newBuilder().setRequestId(invocation.getArgument(0)).setExitCode(125)
              .setClonePrivateFallbackReason(name.equals("transpiler_bin")
                  ? ClonePrivateFallbackReason.OUTPUT_TOO_LARGE
                  : ClonePrivateFallbackReason.UNSUPPORTED_CONFIG).build());
      ImmutableList<String> arguments = ImmutableList.of(
          "--input=src/a.ts", "--output=dist/a.js", "--source-maps=true");
      DarwinCloneWorkerMappedInputs.SplitInputs validated = emptyCloneInputs();
      when(validated.expandedArguments()).thenReturn(arguments);

      ClonePrivateCliFallbackException fallback = assertThrows(
          ClonePrivateCliFallbackException.class,
          () -> runner.execInWorker(spawn, nativeOxcKey(name), context,
              new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
              oxcOutputs(), arguments, inputFileCache, spawnMetrics, validated));

      ArgumentCaptor<WorkRequest> requests = ArgumentCaptor.forClass(WorkRequest.class);
      verify(nativeWorker).putRequest(requests.capture());
      assertThat(fallback.cliArguments())
          .containsExactlyElementsIn(requests.getValue().getArgumentsList()).inOrder();
      assertThat(fallback.cliArguments()).containsExactlyElementsIn(arguments).inOrder();
      verify(nativeWorker).finishExecution(any(), any());
      verify(context, never()).lockOutputFiles(anyInt(), any(), any());
      verify(resourceHandle).close();
      verify(resourceHandle, never()).invalidateAndClose(any());
      org.mockito.Mockito.reset(context, resourceHandle);
      when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    }
  }

  @Test
  public void oxcFallbackRejectsOtherReasonsCodesAndMalformedReplies() throws Exception {
    WorkResponse valid = WorkResponse.newBuilder().setExitCode(125)
        .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build();
    for (WorkResponse bad : List.of(
        valid.toBuilder().setExitCode(0).build(),
        valid.toBuilder().setExitCode(124).build(),
        valid.toBuilder().clearClonePrivateFallbackReason().build(),
        valid.toBuilder().setClonePrivateFallbackReasonValue(99).build(),
        valid.toBuilder().setRequestId(-1).build(),
        valid.toBuilder().setInlineOutput(ByteString.EMPTY).build(),
        valid.toBuilder().setClonePrivateDirectFileOutputs(true).build(),
        valid.toBuilder().addObservedPrivateReads("src/a.ts").build())) {
      markInlineMany();
      WorkerSpawnRunner runner = bootstrapRunner();
      DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
      when(nativeWorker.isNativeSwc()).thenReturn(false);
      when(nativeWorker.isNativeOxcInlineMany()).thenReturn(true);
      when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
          bad.getRequestId() == -1 ? bad
              : bad.toBuilder().setRequestId(invocation.getArgument(0)).build());

      assertThrows(UserExecException.class,
          () -> runner.execInWorker(spawn, nativeOxcKey("transpiler_bin"), context,
              new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
              oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
              emptyCloneInputs()));
      verify(context, never()).lockOutputFiles(anyInt(), any(), any());
      verify(nativeWorker, never()).finishExecution(any(), any());
      verify(resourceHandle).invalidateAndClose(any());
      org.mockito.Mockito.reset(context, resourceHandle);
      when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    }
  }

  @Test
  public void oxcFallbackRequiresDeclaredGrantAndExactPreparedNativeWorker() throws Exception {
    WorkerSpawnRunner runner = bootstrapRunner();
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    when(nativeWorker.isNativeSwc()).thenReturn(false);
    when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0)).setExitCode(125)
            .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build());
    assertThrows(IOException.class,
        () -> runner.execInWorker(spawn, nativeOxcKey("transpiler_bin"), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
            emptyCloneInputs()));
    verify(nativeWorker, never()).getResponse(anyInt());

    markInlineMany();
    ActionExecutionMetadata owner = spawn.getResourceOwner();
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThrows(IOException.class,
        () -> runner.execInWorker(spawn, nativeOxcKey("transpiler_bin"), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
            emptyCloneInputs()));
    ImmutableMap<String, String> executionInfo = ImmutableMap.copyOf(spawn.getExecutionInfo());
    when(owner.getExecutionInfo()).thenReturn(executionInfo);
    assertThrows(IOException.class,
        () -> createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class))
            .execInWorker(spawn, nativeOxcKey("transpiler_bin"), context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
                emptyCloneInputs()));
    verify(nativeWorker, never()).getResponse(anyInt());
    when(nativeWorker.isNativeOxcInlineMany()).thenReturn(false);
    assertThrows(UserExecException.class,
        () -> runner.execInWorker(spawn, nativeOxcKey("transpiler_bin"), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
            emptyCloneInputs()));
    verify(nativeWorker, never()).finishExecution(any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void esbuildInlineManyCannotRequestOxcCliFallback() throws Exception {
    markInlineMany();
    WorkerSpawnRunner runner = bootstrapRunner();
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    when(nativeWorker.isNativeSwc()).thenReturn(false);
    when(nativeWorker.isNativeOxcInlineMany()).thenReturn(true);
    when(nativeWorker.getResponse(anyInt())).thenAnswer(invocation ->
        WorkResponse.newBuilder().setRequestId(invocation.getArgument(0)).setExitCode(125)
            .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build());
    assertThrows(UserExecException.class,
        () -> runner.execInWorker(spawn, nativeOxcKey("esbuild_worker_bin"), context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            oxcOutputs(), ImmutableList.of(), inputFileCache, spawnMetrics,
            emptyCloneInputs()));
    verify(nativeWorker, never()).finishExecution(any(), any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void testExecInWorker_nativeSwcFallbackRequiresExactReply() throws Exception {
    WorkResponse[] invalid = {
      WorkResponse.newBuilder().setExitCode(125).build(),
      WorkResponse.newBuilder()
          .setExitCode(0)
          .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
          .build(),
      WorkResponse.newBuilder()
          .setExitCode(125)
          .setClonePrivateFallbackReasonValue(99)
          .build(),
      WorkResponse.newBuilder()
          .setExitCode(125)
          .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
          .setInlineOutput(ByteString.EMPTY)
          .build(),
      WorkResponse.newBuilder()
          .setExitCode(125)
          .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
          .setOutput("worker text")
          .build(),
      WorkResponse.newBuilder()
          .setRequestId(-1)
          .setExitCode(125)
          .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
          .build(),
    };
    for (WorkResponse bad : invalid) {
      WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
      DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
      when(nativeWorker.getResponse(anyInt()))
          .thenAnswer(
              invocation ->
                  bad.getRequestId() == -1
                      ? bad
                      : bad.toBuilder().setRequestId(invocation.getArgument(0)).build());

      assertThrows(
          UserExecException.class,
          () ->
              runner.execInWorker(
                  spawn,
                  nativeSwcKey(),
                  context,
                  new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                  SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                  ImmutableList.of(),
                  inputFileCache,
                  spawnMetrics,
                  emptyCloneInputs()));

      verify(nativeWorker, never()).finishExecution(any(), any());
      verify(context, never()).lockOutputFiles(anyInt(), any(), any());
      verify(resourceHandle).invalidateAndClose(any());
      org.mockito.Mockito.reset(context, resourceHandle);
      when(resourceManager.acquireResources(any(), any(), any())).thenReturn(resourceHandle);
    }
  }

  @Test
  public void testExecInWorker_nativeSwcFallbackRejectedForNonNativeWorker() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    when(worker.getExitValue()).thenReturn(Optional.empty());
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setExitCode(125)
                    .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
                    .build());

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                createWorkerKey(fs, "mnem", false),
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics));
    verify(worker, never()).finishExecution(any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void testExecInWorker_nodeClonePrivateExit125RemainsOrdinaryFailure() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey nodeKey =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setExitCode(125)
                    .build());
    PathFragment output = PathFragment.create("out.js");

    WorkResponse response =
        runner.execInWorker(
            spawn,
            nodeKey,
            context,
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
            ImmutableList.of(),
            inputFileCache,
            spawnMetrics,
            emptyCloneInputs());

    assertThat(response.getExitCode()).isEqualTo(125);
    verify(context).lockOutputFiles(eq(125), eq(""), ArgumentMatchers.isNull());
    verify(worker).finishExecution(any(), any());
    verify(resourceHandle).close();
    verify(resourceHandle, never()).invalidateAndClose(any());
  }

  @Test
  public void testExecInWorker_nodeClonePrivateRejectsTypedFallback() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey nodeKey =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getExitValue()).thenReturn(Optional.empty());
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setExitCode(125)
                    .setClonePrivateFallbackReason(ClonePrivateFallbackReason.UNSUPPORTED_CONFIG)
                    .build());

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                nodeKey,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                emptyCloneInputs()));
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(worker, never()).finishExecution(any(), any());
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void testExecInWorker_nativeSwcFallbackFinishFailureInvalidatesWorker() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    DarwinCloneSingleplexWorker nativeWorker = mockNativeSwcWorker();
    when(nativeWorker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setExitCode(125)
                    .setClonePrivateFallbackReason(ClonePrivateFallbackReason.OUTPUT_TOO_LARGE)
                    .build());
    org.mockito.Mockito.doThrow(new IOException("worker cleanup failed"))
        .when(nativeWorker)
        .finishExecution(any(), any());

    UserExecException failure =
        assertThrows(
            UserExecException.class,
            () ->
                runner.execInWorker(
                    spawn,
                    nativeSwcKey(),
                    context,
                    new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                    SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                    ImmutableList.of("compile", "pkg/source.ts"),
                    inputFileCache,
                    spawnMetrics,
                    emptyCloneInputs()));

    assertThat(failure).isNotInstanceOf(ClonePrivateCliFallbackException.class);
    verify(resourceHandle).invalidateAndClose(any());
    verify(resourceHandle, never()).close();
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
  }

  @Test
  public void testExecInWorker_clonePrivateRequestUsesMappedDestinationsAndSelectedDigests()
      throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    when(spawn.getExecutionInfo())
        .thenReturn(
            ImmutableMap.of("supports-darwin-clone-private-input-namespace", "1"));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    Path root = fs.getPath("/execRoot");
    ActionInput source = ActionInputHelper.fromPath("pkg/source");
    ActionInput tool = ActionInputHelper.fromPath("pkg/tool");
    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(root, RootType.OUTPUT, "bazel-out");
    TreeArtifact tree =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            outputRoot, PathFragment.create("bazel-out/tree"));
    TreeFileArtifact treeChild = TreeFileArtifact.createTreeOutput(tree, "nested/child");
    when(spawn.getInputFiles())
        .thenReturn(SpawnInputs.of(NestedSetBuilder.create(Order.COMPILE_ORDER, tree)));
    Path sourceFile = root.getRelative(source.getExecPath());
    sourceFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeIsoLatin1(sourceFile, "source bytes");
    Path toolFile = root.getRelative(tool.getExecPath());
    FileSystemUtils.writeIsoLatin1(toolFile, "tool bytes");
    Path treeChildFile = root.getRelative(treeChild.getExecPath());
    treeChildFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeIsoLatin1(treeChildFile, "tree child bytes");
    PathFragment first = PathFragment.create("mapped/first");
    PathFragment second = PathFragment.create("mapped/second");
    PathFragment childName = PathFragment.create("mapped/tree/child");
    PathFragment toolName = PathFragment.create("mapped/tool");
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(first, source);
    mapping.put(second, source);
    mapping.put(childName, treeChild);
    mapping.put(toolName, tool);
    byte[] selectedDigest = new byte[32];
    java.util.Arrays.fill(selectedDigest, (byte) 0x12);
    FileArtifactValue selectedMetadata = mock(FileArtifactValue.class);
    when(selectedMetadata.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(selectedMetadata.getDigest()).thenReturn(selectedDigest);
    when(inputFileCache.getInputMetadataChecked(source)).thenReturn(selectedMetadata);
    byte[] treeDigest = new byte[32];
    java.util.Arrays.fill(treeDigest, (byte) 0x78);
    FileArtifactValue treeMetadata = mock(FileArtifactValue.class);
    when(treeMetadata.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(treeMetadata.getDigest()).thenReturn(treeDigest);
    when(inputFileCache.getInputMetadataChecked(treeChild)).thenReturn(treeMetadata);
    SortedMap<PathFragment, ActionInput> regularMapping =
        mappingForRegular(source, first, second);
    regularMapping.put(childName, treeChild);
    DarwinCloneWorkerMappedInputs.EligibleInputs regular =
        DarwinCloneWorkerMappedInputs.select(
                regularMapping,
                new SandboxInputs(
                    Map.of(first, sourceFile, second, sourceFile, childName, treeChildFile),
                    Map.of(),
                    Map.of()),
                inputFileCache,
                root)
            .orElseThrow();
    java.util.Arrays.fill(selectedDigest, (byte) 0x55);
    FileArtifactValue toolMetadata = mock(FileArtifactValue.class);
    when(toolMetadata.getDigest()).thenReturn(new byte[] {0x34});
    when(inputFileCache.getInputMetadata(tool)).thenReturn(toolMetadata);
    DarwinCloneWorkerMappedInputs.SplitInputs split =
        mock(DarwinCloneWorkerMappedInputs.SplitInputs.class);
    when(split.regular()).thenReturn(regular);
    when(split.tools())
        .thenReturn(new SandboxInputs(Map.of(toolName, toolFile), Map.of(), Map.of()));
    when(split.requestFlagFiles()).thenReturn(new SandboxInputs(Map.of(), Map.of(), Map.of()));
    when(split.expandedArguments()).thenReturn(List.of());
    when(worker.getResponse(anyInt())).thenThrow(new InterruptedException());

    assertThrows(
        InterruptedException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(Map.of(), Map.of(), Map.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                split,
                mapping));

    ArgumentCaptor<WorkRequest> requests = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker).putRequest(requests.capture());
    WorkRequest request = requests.getValue();
    assertThat(request.getInputsList().stream().map(WorkerProtocol.Input::getPath).toList())
        .containsExactly("mapped/first", "mapped/second", "mapped/tool", "mapped/tree/child")
        .inOrder();
    assertThat(request.hasClonePrivateInputNamespace()).isTrue();
    assertThat(request.getClonePrivateInputNamespace().getFilesList())
        .containsExactly("mapped/first", "mapped/second", "mapped/tree/child");
    assertThat(request.getClonePrivateInputNamespace().getLinksCount()).isEqualTo(0);
    assertThat(request.getInputs(0).getDigest()).isEqualTo(ByteString.copyFromUtf8("12".repeat(32)));
    assertThat(request.getInputs(1).getDigest()).isEqualTo(ByteString.copyFromUtf8("12".repeat(32)));
    assertThat(request.getInputs(2).getDigest()).isEqualTo(ByteString.copyFromUtf8("34"));
    assertThat(request.getInputs(3).getDigest()).isEqualTo(ByteString.copyFromUtf8("78".repeat(32)));
    verify(inputFileCache, never()).getInputMetadata(source);
    verify(inputFileCache, never()).getInputMetadata(treeChild);
    verify(resourceHandle).invalidateAndClose(any());
  }

  private static SortedMap<PathFragment, ActionInput> mappingForRegular(
      ActionInput source, PathFragment... destinations) {
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    for (PathFragment destination : destinations) {
      mapping.put(destination, source);
    }
    return mapping;
  }

  @Test
  public void testClonePrivateRequestUsesValidatedNestedFlagsAfterHostRewrite() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    Path root = fs.getPath("/execRoot");
    Path toolSource = root.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeIsoLatin1(toolSource, "tool");
    Path outerSource = root.getRelative("pkg/outer.params");
    outerSource.getParentDirectory().createDirectoryAndParents();
    String outerText = "@pkg/nested.params\n";
    String nestedText = "--validated=value\n";
    FileSystemUtils.writeIsoLatin1(outerSource, outerText);
    Path nestedSource = root.getRelative("pkg/nested.params");
    FileSystemUtils.writeIsoLatin1(nestedSource, nestedText);
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment outerPath = PathFragment.create("pkg/outer.params");
    PathFragment nestedPath = PathFragment.create("pkg/nested.params");
    ActionInput toolInput = ActionInputHelper.fromPath("bin/node");
    VirtualActionInput outer = mock(VirtualActionInput.class);
    VirtualActionInput nested = mock(VirtualActionInput.class);
    when(outer.getExecPath()).thenReturn(outerPath);
    when(nested.getExecPath()).thenReturn(nestedPath);
    MessageDigest sha256 = MessageDigest.getInstance("SHA-256");
    SandboxInputs inputs =
        new SandboxInputs(
            Map.of(toolPath, toolSource, outerPath, outerSource, nestedPath, nestedSource),
            Map.of(
                outer, sha256.digest(outerText.getBytes(StandardCharsets.UTF_8)),
                nested, sha256.digest(nestedText.getBytes(StandardCharsets.UTF_8))),
            Map.of());
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(toolPath, toolInput);
    mapping.put(outerPath, outer);
    mapping.put(nestedPath, nested);
    Tool tool = mock(Tool.class);
    when(tool.kind()).thenReturn(Kind.FILE);
    when(tool.source()).thenReturn(PathFragment.create("bin/node"));
    ToolBootstrapSnapshot tools = mock(ToolBootstrapSnapshot.class);
    when(tools.tools()).thenReturn(ImmutableMap.of(toolPath, tool));
    DarwinCloneWorkerMappedInputs.SplitInputs split = mock(DarwinCloneWorkerMappedInputs.SplitInputs.class);
    DarwinCloneWorkerMappedInputs.EligibleInputs regular =
        mock(DarwinCloneWorkerMappedInputs.EligibleInputs.class);
    SandboxInputs empty = new SandboxInputs(Map.of(), Map.of(), Map.of());
    when(split.tools()).thenReturn(new SandboxInputs(Map.of(toolPath, toolSource), Map.of(), Map.of()));
    when(split.requestFlagFiles()).thenReturn(
        new SandboxInputs(Map.of(outerPath, outerSource, nestedPath, nestedSource),
            Map.of(outer, sha256.digest(outerText.getBytes(StandardCharsets.UTF_8)),
                nested, sha256.digest(nestedText.getBytes(StandardCharsets.UTF_8))), Map.of()));
    when(split.regular()).thenReturn(regular);
    when(regular.inputs()).thenReturn(empty);
    when(regular.copyDigestsForStager()).thenReturn(Map.of());
    when(regular.copyLinkDigestsForRequest()).thenReturn(Map.of());
    when(split.expandedArguments()).thenReturn(List.of("--validated=value"));

    FileSystemUtils.writeIsoLatin1(nestedSource, "--changed=value\n");
    FileArtifactValue toolMetadata = mock(FileArtifactValue.class);
    when(toolMetadata.getDigest()).thenReturn(new byte[] {0x34});
    when(inputFileCache.getInputMetadata(toolInput)).thenReturn(toolMetadata);
    when(worker.getResponse(anyInt())).thenThrow(new InterruptedException());

    assertThrows(
        InterruptedException.class,
        () -> runner.execInWorker(
            spawn, key, context, inputs,
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            List.of("@pkg/outer.params"), inputFileCache, spawnMetrics, split, mapping));

    ArgumentCaptor<WorkRequest> requests = ArgumentCaptor.forClass(WorkRequest.class);
    verify(worker).putRequest(requests.capture());
    assertThat(requests.getValue().getArgumentsList()).containsExactly("--validated=value");
    verify(resourceHandle).invalidateAndClose(any());
  }

  @Test
  public void testClonePrivateRequestRejectsUndeclaredOrMissingDestinations() throws Exception {
    DarwinCloneWorkerMappedInputs.SplitInputs split = emptyCloneInputs();
    PathFragment extra = PathFragment.create("undeclared/file");
    assertThrows(
        IOException.class,
        () ->
            WorkerSpawnRunner.addClonePrivateRequestInputs(
                WorkRequest.newBuilder(),
                mappingForRegular(ActionInputHelper.fromPath("pkg/source"), extra),
                split,
                inputFileCache));

    DarwinCloneWorkerMappedInputs.SplitInputs withTool =
        mock(DarwinCloneWorkerMappedInputs.SplitInputs.class);
    DarwinCloneWorkerMappedInputs.EligibleInputs regular = split.regular();
    SandboxInputs flags = split.requestFlagFiles();
    when(withTool.regular()).thenReturn(regular);
    when(withTool.tools())
        .thenReturn(new SandboxInputs(Map.of(extra, fs.getPath("/pkg/tool")), Map.of(), Map.of()));
    when(withTool.requestFlagFiles()).thenReturn(flags);
    assertThrows(
        IOException.class,
        () ->
            WorkerSpawnRunner.addClonePrivateRequestInputs(
                WorkRequest.newBuilder(),
                new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR),
                withTool,
                inputFileCache));
  }

  @Test
  public void testClonePrivateRequestIncludesValidatedVirtualFlagDigest() throws Exception {
    PathFragment destination = PathFragment.create("flags/request.params");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(destination);
    DarwinCloneWorkerMappedInputs.SplitInputs split = emptyCloneInputs();
    byte[] digest = new byte[32];
    java.util.Arrays.fill(digest, (byte) 0x5a);
    when(split.requestFlagFiles())
        .thenReturn(
            new SandboxInputs(
                Map.of(destination, fs.getPath("/execRoot/flags/request.params")),
                Map.of(flag, digest),
                Map.of()));
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(destination, flag);

    WorkRequest.Builder request = WorkRequest.newBuilder();
    WorkerSpawnRunner.addClonePrivateRequestInputs(request, mapping, split, inputFileCache);

    assertThat(request.getInputsCount()).isEqualTo(1);
    assertThat(request.getInputs(0).getPath()).isEqualTo("flags/request.params");
    assertThat(request.getInputs(0).getDigest())
        .isEqualTo(ByteString.copyFromUtf8("5a".repeat(32)));
    verify(inputFileCache, never()).getInputMetadata(flag);
  }

  @Test
  public void testClonePrivateRequestIncludesCapturedLinkDigest() throws Exception {
    PathFragment destination = PathFragment.create("node_modules/pkg");
    ActionInput link = ActionInputHelper.fromPath(destination);
    assertThat(link.isSymlink()).isFalse();
    DarwinCloneWorkerMappedInputs.SplitInputs split = emptyCloneInputs();
    DarwinCloneWorkerMappedInputs.EligibleInputs regular = split.regular();
    byte[] digest = new byte[32];
    java.util.Arrays.fill(digest, (byte) 0x42);
    when(regular.inputs()).thenReturn(new SandboxInputs(
        Map.of(), Map.of(), Map.of(destination, PathFragment.create("../packages/pkg"))));
    when(regular.copyLinkDigestsForRequest()).thenReturn(Map.of(destination, digest));
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(destination, link);

    WorkRequest.Builder request = WorkRequest.newBuilder();
    WorkerSpawnRunner.addClonePrivateRequestInputs(request, mapping, split, inputFileCache);

    assertThat(request.getInputsCount()).isEqualTo(1);
    assertThat(request.getInputs(0).getPath()).isEqualTo("node_modules/pkg");
    assertThat(request.getInputs(0).getDigest())
        .isEqualTo(ByteString.copyFromUtf8("42".repeat(32)));
    WorkerSpawnRunner.addClonePrivateInputNamespace(request, split);
    assertThat(request.getClonePrivateInputNamespace().getFilesCount()).isEqualTo(0);
    assertThat(request.getClonePrivateInputNamespace().getLinks(0).getPath())
        .isEqualTo("node_modules/pkg");
    assertThat(request.getClonePrivateInputNamespace().getLinks(0).getTarget())
        .isEqualTo("../packages/pkg");
    verify(inputFileCache, never()).getInputMetadata(link);

    mapping.put(destination, mock(VirtualActionInput.class));
    assertThrows(
        IOException.class,
        () -> WorkerSpawnRunner.addClonePrivateRequestInputs(
            WorkRequest.newBuilder(), mapping, split, inputFileCache));
  }

  @Test
  public void clonePrivateNamespaceAcceptsLargeActionWithinLimit() throws Exception {
    DarwinCloneWorkerMappedInputs.SplitInputs split = emptyCloneInputs();
    Map<PathFragment, Path> files = new java.util.HashMap<>();
    for (int i = 0; i < 93562; i++) {
      files.put(PathFragment.create("src/file" + i + ".ts"), fs.getPath("/source.ts"));
    }
    when(split.regular().inputs()).thenReturn(new SandboxInputs(files, Map.of(), Map.of()));

    WorkRequest.Builder request = WorkRequest.newBuilder();
    WorkerSpawnRunner.addClonePrivateInputNamespace(request, split);

    assertThat(request.getClonePrivateInputNamespace().getFilesCount()).isEqualTo(93562);
    assertThat(request.build().getSerializedSize()).isLessThan(16 * 1024 * 1024);
    for (int i = 93562; i <= 131072; i++) {
      files.put(PathFragment.create("src/file" + i + ".ts"), fs.getPath("/source.ts"));
    }
    when(split.regular().inputs()).thenReturn(new SandboxInputs(files, Map.of(), Map.of()));
    assertThrows(
        IOException.class,
        () -> WorkerSpawnRunner.addClonePrivateInputNamespace(WorkRequest.newBuilder(), split));
  }

  @Test
  public void testExecInWorker_clonePrivateInvalidatedWhenRequestSetupFails() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                ImmutableList.of("@missing"),
                inputFileCache,
                spawnMetrics));

    verify(resourceHandle).invalidateAndClose(null);
    verify(resourceHandle, never()).close();
    verify(worker, never()).prepareExecution(any(), any(), any(), any());
  }

  @Test
  public void testExecInWorker_clonePrivateInvalidatedOnRuntimeFailure() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    IllegalStateException failure = new IllegalStateException("bad worker response");
    when(worker.getResponse(anyInt())).thenThrow(failure);

    assertThat(
            assertThrows(
                IllegalStateException.class,
                () ->
                    runner.execInWorker(
                        spawn,
                        key,
                        context,
                        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                        ImmutableList.of(),
                        inputFileCache,
                        spawnMetrics,
                        emptyCloneInputs())))
        .isSameInstanceAs(failure);

    verify(resourceHandle).invalidateAndClose(null);
    verify(resourceHandle, never()).close();
  }

  @Test
  public void testExecInWorker_clonePrivateRejectsWrongInlineResponseId() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getResponse(anyInt()))
        .thenReturn(
            WorkResponse.newBuilder()
                .setRequestId(0)
                .setInlineOutput(com.google.protobuf.ByteString.copyFromUtf8("stale"))
                .build());
    PathFragment output = PathFragment.create("out.js");

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(worker, never()).finishExecution(any(), any());
  }

  @Test
  public void testExecInWorker_clonePrivateRejectsAbsentInlineOutput() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder().setRequestId(invocation.getArgument(0)).build());
    PathFragment output = PathFragment.create("out.js");

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(worker, never()).finishExecution(any(), any());
  }

  @Test
  public void testExecInWorker_clonePrivateRejectsUnnegotiatedFullStageRequest() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    when(worker.getLogFile()).thenReturn(fs.getPath("/worker.log"));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setClonePrivateInputStatus(WorkerProtocol.ClonePrivateInputStatus.NEED_FULL_STAGE)
                    .build());
    PathFragment output = PathFragment.create("out.js");

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(worker, never()).finishExecution(any(), any());
  }

  @Test
  public void directFileReplyIsExclusiveToSuccessfulEsbuildAndDeclaredFiles() {
    WorkRequest request = WorkRequest.newBuilder().setRequestId(37).build();
    PathFragment js = PathFragment.create("dist/app.js");
    SandboxOutputs outputs =
        SandboxOutputs.create(ImmutableMap.of(js, js), ImmutableMap.of());
    WorkResponse reply = WorkResponse.newBuilder().setRequestId(37)
        .setClonePrivateDirectFileOutputs(true).build();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, true, false, true)).isTrue();
    WorkResponse warning = reply.toBuilder()
        .setOutput("\u25b2 [WARNING] This import is unused\n").build();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, warning, outputs, false, false, true, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, warning, outputs, false, false, true, false, false)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, warning.toBuilder().setOutput("w".repeat(64 * 1024)).build(),
        outputs, false, false, true, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, warning.toBuilder().setOutput("w".repeat(64 * 1024 + 1)).build(),
        outputs, false, false, true, false, true)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, true, false, false)).isFalse();
    for (WorkResponse invalid : List.of(
        reply.toBuilder().setRequestId(38).build(),
        reply.toBuilder().setExitCode(1).build(),
        reply.toBuilder().setInlineOutput(ByteString.EMPTY).build(),
        reply.toBuilder().setInlineSourceMap(ByteString.EMPTY).build(),
        reply.toBuilder().addObservedPrivateReads("src/file.js").build(),
        reply.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build())) {
      assertThat(WorkerSpawnRunner.validClonePrivateResponse(
          request, invalid, outputs, false, false, true, false, true)).isFalse();
    }
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()),
        false, false, true, false, true)).isFalse();
  }

  @Test
  public void directFileReplyRequiresCheckedNodeGrantAndNoOtherFields() {
    WorkRequest request = WorkRequest.newBuilder().setRequestId(37).build();
    SandboxOutputs outputs = directOutputs();
    WorkResponse reply = WorkResponse.newBuilder().setRequestId(37)
        .setClonePrivateDirectFileOutputs(true).build();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, false, false, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply.toBuilder().setOutput("\u25b2 [WARNING] unexpected").build(),
        outputs, false, false, false, false, false, true)).isFalse();
    PathFragment tree = PathFragment.create("dist/bundle");
    SandboxOutputs treeOutput =
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(tree, tree));
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, treeOutput, false, false, false, false, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, treeOutput, false, false, true, false, true, false)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, false, false, false, false)).isFalse();
    for (WorkResponse invalid : List.of(
        reply.toBuilder().setRequestId(38).build(),
        reply.toBuilder().setExitCode(1).build(),
        reply.toBuilder().setWasCancelled(true).build(),
        reply.toBuilder().setOutput("unexpected").build(),
        reply.toBuilder().setInlineOutput(ByteString.EMPTY).build(),
        reply.toBuilder().setInlineSourceMap(ByteString.EMPTY).build(),
        reply.toBuilder().setClonePrivateFallbackReason(
            ClonePrivateFallbackReason.OUTPUT_TOO_LARGE).build(),
        reply.toBuilder().setClonePrivateInputStatus(
            WorkerProtocol.ClonePrivateInputStatus.NEED_FULL_STAGE).build(),
        reply.toBuilder().addObservedPrivateReads("src/file.js").build())) {
      assertThat(WorkerSpawnRunner.validClonePrivateResponse(
          request, invalid, outputs, false, false, false, false, false, true)).isFalse();
    }
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, true, false, false, false, false, true)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, true, false, false, true)).isFalse();
  }

  @Test
  public void nativeEsbuildInlineManyAcceptsOnlyBoundedWarningText() throws Exception {
    WorkRequest request = WorkRequest.newBuilder().setRequestId(37).build();
    PathFragment js = PathFragment.create("dist/app.js");
    SandboxOutputs outputs = SandboxOutputs.create(ImmutableMap.of(js, js), ImmutableMap.of());
    WorkResponse reply = WorkResponse.newBuilder().setRequestId(37)
        .setInlineOutput(sassManyResponseBytes("dist/app.js", "js"))
        .setOutput("\u25b2 [WARNING] This import is unused\n").build();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, true, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply, outputs, false, false, true, false, false)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply.toBuilder().setOutput("w".repeat(64 * 1024)).build(),
        outputs, false, false, true, false, true)).isTrue();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply.toBuilder().setOutput("w".repeat(64 * 1024 + 1)).build(),
        outputs, false, false, true, false, true)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply.toBuilder().setOutput("\u00e9".repeat(32 * 1024 + 1)).build(),
        outputs, false, false, true, false, true)).isFalse();
    assertThat(WorkerSpawnRunner.validClonePrivateResponse(
        request, reply.toBuilder().clearOutput().build(),
        outputs, false, false, true, false, false)).isTrue();
  }

  @Test
  public void sparseMissRequiresMatchingIdAndNoOutputOrHints() {
    WorkRequest request = WorkRequest.newBuilder().setRequestId(37)
        .setClonePrivateInputNamespace(
            WorkerProtocol.ClonePrivateInputNamespace.newBuilder().setSparseStage(true))
        .build();
    WorkResponse miss = WorkResponse.newBuilder().setRequestId(37)
        .setClonePrivateInputStatus(WorkerProtocol.ClonePrivateInputStatus.NEED_FULL_STAGE)
        .build();
    assertThat(WorkerSpawnRunner.validSparseMiss(request, miss)).isTrue();
    assertThat(WorkerSpawnRunner.validSparseMiss(request, miss.toBuilder().setRequestId(38).build()))
        .isFalse();
    assertThat(WorkerSpawnRunner.validSparseMiss(
        request, miss.toBuilder().setInlineOutput(ByteString.EMPTY).build())).isFalse();
    assertThat(WorkerSpawnRunner.validSparseMiss(
        request, miss.toBuilder().setClonePrivateDirectFileOutputs(true).build())).isFalse();
    assertThat(WorkerSpawnRunner.validSparseMiss(
        request, miss.toBuilder().addObservedPrivateReads("pkg/file.ts").build())).isFalse();
    assertThat(WorkerSpawnRunner.validSparseMiss(
        request, miss.toBuilder().setOutput("diagnostics").build())).isFalse();
    WorkRequest full = request.toBuilder().setClonePrivateInputNamespace(
        WorkerProtocol.ClonePrivateInputNamespace.getDefaultInstance()).build();
    assertThat(WorkerSpawnRunner.validSparseMiss(full, miss)).isFalse();
  }

  @Test
  public void sparseStagedFilesUseUnicodeNamespaceSpelling() throws Exception {
    String name = "src/caf\u00e9.ts";
    PathFragment internal = PathFragment.create(StringEncoding.unicodeToInternal(name));
    WorkRequest full = WorkRequest.newBuilder()
        .setClonePrivateInputNamespace(WorkerProtocol.ClonePrivateInputNamespace.newBuilder()
            .addFiles(name).addFiles("src/other.ts").setCollectReads(true))
        .build();

    WorkRequest sparse = WorkerSpawnRunner.withSparseStagedFiles(full, Set.of(internal));

    assertThat(sparse.getClonePrivateInputNamespace().getFilesList())
        .containsExactly(name, "src/other.ts").inOrder();
    assertThat(sparse.getClonePrivateInputNamespace().getStagedFilesList())
        .containsExactly(name);
    assertThat(sparse.getClonePrivateInputNamespace().getCollectReads()).isTrue();
    assertThat(sparse.getClonePrivateInputNamespace().getSparseStage()).isTrue();
    assertThat(full.getClonePrivateInputNamespace().getStagedFilesCount()).isEqualTo(0);
  }

  @Test
  public void sparseRequestLimitForcesFullStageBeforePrepareAndRejectsOversizedBase()
      throws Exception {
    int maxFrameBytes = 64 * 1024 * 1024;
    PathFragment source = PathFragment.create("src/source.ts");
    String padding = "x".repeat(maxFrameBytes - 256);
    WorkRequest.Builder builder = WorkRequest.newBuilder()
        .addArguments(padding)
        .setClonePrivateInputNamespace(WorkerProtocol.ClonePrivateInputNamespace.newBuilder()
            .addFiles("src/source.ts").setCollectReads(true));
    int remaining = maxFrameBytes
        - WorkerSpawnRunner.withSparseStagedFiles(builder.build(), Set.of(source))
            .getSerializedSize();
    assertThat(remaining).isGreaterThan(0);
    padding += "x".repeat(remaining);
    WorkRequest exactlyAtLimit = builder.setArguments(0, padding).build();
    assertThat(WorkerSpawnRunner.withSparseStagedFiles(exactlyAtLimit, Set.of(source))
        .getSerializedSize()).isEqualTo(maxFrameBytes);
    assertThat(WorkerSpawnRunner.checkedSparseRequest(exactlyAtLimit, Set.of(source))
        .getSerializedSize()).isEqualTo(maxFrameBytes);

    DarwinCloneSingleplexWorker worker = mock(DarwinCloneSingleplexWorker.class);
    WorkerSpawnRunner.guardSparseRequestBeforePrepare(worker, exactlyAtLimit, Set.of(source));
    verify(worker, never()).forceFullStageForNextSparseTypecheckRequest();

    WorkRequest oversizedSparse = builder.setArguments(0, padding + "x").build();
    assertThat(oversizedSparse.getSerializedSize()).isLessThan(maxFrameBytes);
    assertThat(WorkerSpawnRunner.sparseRequestFits(oversizedSparse, Set.of(source))).isFalse();
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.checkedSparseRequest(oversizedSparse, Set.of(source)));
    WorkerSpawnRunner.guardSparseRequestBeforePrepare(worker, oversizedSparse, Set.of(source));
    verify(worker).forceFullStageForNextSparseTypecheckRequest();

    WorkRequest oversizedFull = builder.setArguments(0, padding + "x".repeat(64)).build();
    assertThat(oversizedFull.getSerializedSize()).isGreaterThan(maxFrameBytes);
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.guardSparseRequestBeforePrepare(worker, oversizedFull,
            Set.of(source)));
    assertThrows(IOException.class,
        () -> WorkerSpawnRunner.guardSparseRequestBeforePrepare(worker, oversizedFull, null));
    WorkerSpawnRunner.guardSparseRequestBeforePrepare(worker, oversizedSparse, null);
    verify(worker, times(1)).forceFullStageForNextSparseTypecheckRequest();
  }

  @Test
  public void testExecInWorker_clonePrivateRejectsUnnegotiatedReadHints() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    when(worker.getResponse(anyInt()))
        .thenAnswer(
            invocation ->
                WorkResponse.newBuilder()
                    .setRequestId(invocation.getArgument(0))
                    .setInlineOutput(ByteString.copyFromUtf8("typecheck ok\n"))
                    .addObservedPrivateReads("pkg/claimed.ts")
                    .build());
    PathFragment output = PathFragment.create("out.js");

    assertThrows(
        UserExecException.class,
        () ->
            runner.execInWorker(
                spawn,
                key,
                context,
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableMap.of(output, output), ImmutableMap.of()),
                ImmutableList.of(),
                inputFileCache,
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(any());
    verify(context, never()).lockOutputFiles(anyInt(), any(), any());
    verify(worker, never()).finishExecution(any(), any());
  }

  @Test
  public void testClonePrivateBootstrapRequiresFlagAndActionMarker() {
    WorkerOptions workerOptions = Options.getDefaults(WorkerOptions.class);
    WorkerSpawnRunner disabled = createWorkerSpawnRunner(workerOptions);
    WorkerSpawnRunner enabled =
        new WorkerSpawnRunner(
            fs.getPath("/execRoot"),
            WorkerTestUtils.createTestWorkerPool(worker),
            reporter,
            localEnvProvider,
            /* binTools= */ null,
            resourceManager,
            /* runfilesTreeUpdater= */ null,
            workerOptions,
            Options.getDefaults(LocalExecutionOptions.class),
            metricsCollector,
            new JavaClock(),
            new WorkerSpawnRunner.VerifiedToolProofs(),
            /* clonePrivateBootstrapEnabled= */ true);
    ImmutableMap<String, String> marker =
        ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1");

    assertThat(disabled.acceptsClonePrivateBootstrap(marker)).isFalse();
    assertThat(enabled.acceptsClonePrivateBootstrap(ImmutableMap.of())).isFalse();
    assertThat(enabled.acceptsClonePrivateBootstrap(null)).isFalse();
    assertThat(enabled.acceptsClonePrivateBootstrap(marker)).isTrue();

    Spawn declared = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(declared.getResourceOwner()).thenReturn(owner);
    when(owner.getExecutionInfo()).thenReturn(marker);
    assertThat(WorkerSpawnRunner.hasDeclaredClonePrivateBootstrap(declared)).isTrue();
    when(owner.getExecutionInfo()).thenReturn(ImmutableMap.of());
    assertThat(WorkerSpawnRunner.hasDeclaredClonePrivateBootstrap(declared)).isFalse();
    when(owner.getExecutionInfo()).thenReturn(null);
    assertThat(WorkerSpawnRunner.hasDeclaredClonePrivateBootstrap(declared)).isFalse();
    when(declared.getResourceOwner()).thenReturn(null);
    assertThat(WorkerSpawnRunner.hasDeclaredClonePrivateBootstrap(declared)).isFalse();
  }

  @Test
  public void coldCaptureIsSingleFlightButEachActionRechecksChangedTools() throws Exception {
    var proofs = new WorkerSpawnRunner.VerifiedToolProofs();
    var key = new WorkerSpawnRunner.ClonePrivateProofKey(
        Label.parseCanonicalUnchecked("//pkg:owner"), "configuration/platform");
    AtomicInteger currentToolStamp = new AtomicInteger(1);
    AtomicInteger cachedToolStamp = new AtomicInteger();
    AtomicInteger cold = new AtomicInteger();
    AtomicInteger warm = new AtomicInteger();
    AtomicInteger changed = new AtomicInteger();
    CountDownLatch coldEntered = new CountDownLatch(1);
    CountDownLatch releaseCold = new CountDownLatch(1);
    var executor = Executors.newFixedThreadPool(2);
    try {
      var first = executor.submit(() -> proofs.singleFlight(key, () -> {
        cold.incrementAndGet();
        coldEntered.countDown();
        releaseCold.await();
        cachedToolStamp.set(currentToolStamp.get());
        return cachedToolStamp.get();
      }, () -> { throw new AssertionError("unexpected overflow"); }));
      assertThat(coldEntered.await(3, TimeUnit.SECONDS)).isTrue();
      var second = executor.submit(() -> proofs.singleFlight(key, () -> {
        warm.incrementAndGet();
        return cachedToolStamp.get();
      }, () -> { throw new AssertionError("unexpected overflow"); }));
      releaseCold.countDown();
      assertThat(first.get(3, TimeUnit.SECONDS)).isEqualTo(1);
      assertThat(second.get(3, TimeUnit.SECONDS)).isEqualTo(1);
      assertThat(cold.get()).isEqualTo(1);
      assertThat(warm.get()).isEqualTo(1);

      currentToolStamp.set(2);
      assertThat(proofs.singleFlight(key, () -> {
        warm.incrementAndGet();
        if (cachedToolStamp.get() != currentToolStamp.get()) {
          changed.incrementAndGet();
          cachedToolStamp.set(currentToolStamp.get());
        }
        return cachedToolStamp.get();
      }, () -> { throw new AssertionError("unexpected overflow"); })).isEqualTo(2);
      assertThat(warm.get()).isEqualTo(2);
      assertThat(changed.get()).isEqualTo(1);
      assertThat(proofs.activeOwnerCountForTesting()).isEqualTo(0);
    } finally {
      releaseCold.countDown();
      executor.shutdownNow();
    }
  }

  @Test
  public void warmProofsRetainSeventeenInterleavedOwnersButEvictAtThirtyThree() {
    var proofs = new WorkerSpawnRunner.VerifiedToolProofs();
    WarmToolProof proof = mock(WarmToolProof.class);
    var owners = new ArrayList<WorkerSpawnRunner.ClonePrivateProofKey>();
    for (int i = 0; i < 33; i++) {
      owners.add(
          new WorkerSpawnRunner.ClonePrivateProofKey(
              Label.parseCanonicalUnchecked("//pkg:owner" + i), "cfg/platform"));
    }

    int cold = 0;
    int warm = 0;
    for (int pass = 0; pass < 2; pass++) {
      for (int i = 0; i < 17; i++) {
        var key = owners.get(i);
        if (proofs.get(key) == null) {
          cold++;
          proofs.putIfCurrent(key, proof, proofs.generation());
        } else {
          warm++;
        }
      }
    }
    assertThat(cold).isEqualTo(17);
    assertThat(warm).isEqualTo(17);

    for (int i = 17; i < 33; i++) {
      proofs.putIfCurrent(owners.get(i), proof, proofs.generation());
    }
    assertThat(proofs.get(owners.get(0))).isNull();
    assertThat(proofs.get(owners.get(16))).isSameInstanceAs(proof);
    long generation = proofs.generation();
    proofs.clear();
    assertThat(proofs.get(owners.get(16))).isNull();
    proofs.putIfCurrent(owners.get(0), proof, generation);
    assertThat(proofs.get(owners.get(0))).isNull();
  }

  @Test
  public void unrelatedOwnersCaptureConcurrentlyAndFailedOwnerCanRetry() throws Exception {
    var proofs = new WorkerSpawnRunner.VerifiedToolProofs();
    var firstKey = new WorkerSpawnRunner.ClonePrivateProofKey(
        Label.parseCanonicalUnchecked("//pkg:first"), "cfg/platform");
    var otherKey = new WorkerSpawnRunner.ClonePrivateProofKey(
        Label.parseCanonicalUnchecked("//pkg:other"), "cfg/platform");
    CountDownLatch bothEntered = new CountDownLatch(2);
    CountDownLatch release = new CountDownLatch(1);
    var executor = Executors.newFixedThreadPool(2);
    try {
      var failure = executor.submit(() -> proofs.singleFlight(firstKey, () -> {
        bothEntered.countDown();
        release.await();
        throw new IOException("cold capture failed");
      }, () -> { throw new AssertionError("unexpected overflow"); }));
      var independent = executor.submit(() -> proofs.singleFlight(otherKey, () -> {
        bothEntered.countDown();
        release.await();
        return 2;
      }, () -> { throw new AssertionError("unexpected overflow"); }));
      assertThat(bothEntered.await(3, TimeUnit.SECONDS)).isTrue();
      release.countDown();
      assertThat(assertThrows(ExecutionException.class, () -> failure.get(3, TimeUnit.SECONDS)))
          .hasCauseThat().isInstanceOf(IOException.class);
      assertThat(independent.get(3, TimeUnit.SECONDS)).isEqualTo(2);
      assertThrows(InterruptedException.class, () -> proofs.singleFlight(firstKey,
          () -> { throw new InterruptedException("capture interrupted"); },
          () -> { throw new AssertionError("unexpected overflow"); }));
      assertThat(proofs.singleFlight(firstKey, () -> 3,
          () -> { throw new AssertionError("unexpected overflow"); })).isEqualTo(3);
      assertThat(proofs.activeOwnerCountForTesting()).isEqualTo(0);
    } finally {
      release.countDown();
      executor.shutdownNow();
    }
  }

  @Test
  public void interruptedWaiterDoesNotRetainOwnerGuard() throws Exception {
    var proofs = new WorkerSpawnRunner.VerifiedToolProofs();
    var key = new WorkerSpawnRunner.ClonePrivateProofKey(
        Label.parseCanonicalUnchecked("//pkg:owner"), "cfg/platform");
    CountDownLatch entered = new CountDownLatch(1);
    CountDownLatch release = new CountDownLatch(1);
    CountDownLatch waiterStarted = new CountDownLatch(1);
    var executor = Executors.newFixedThreadPool(2);
    try {
      var owner = executor.submit(() -> proofs.singleFlight(key, () -> {
        entered.countDown();
        release.await();
        return 1;
      }, () -> { throw new AssertionError("unexpected overflow"); }));
      assertThat(entered.await(3, TimeUnit.SECONDS)).isTrue();
      var waiter = executor.submit(() -> {
        waiterStarted.countDown();
        return proofs.singleFlight(key, () -> 2,
            () -> { throw new AssertionError("unexpected overflow"); });
      });
      assertThat(waiterStarted.await(3, TimeUnit.SECONDS)).isTrue();
      assertThat(waiter.cancel(true)).isTrue();
      release.countDown();
      assertThat(owner.get(3, TimeUnit.SECONDS)).isEqualTo(1);
      executor.shutdown();
      assertThat(executor.awaitTermination(3, TimeUnit.SECONDS)).isTrue();
      assertThat(proofs.activeOwnerCountForTesting()).isEqualTo(0);
    } finally {
      release.countDown();
      executor.shutdownNow();
    }
  }

  @Test
  public void ownerGuardTableIsBoundedAndClearInvalidatesInFlightCaptures() throws Exception {
    var proofs = new WorkerSpawnRunner.VerifiedToolProofs();
    CountDownLatch entered = new CountDownLatch(64);
    CountDownLatch release = new CountDownLatch(1);
    var executor = Executors.newVirtualThreadPerTaskExecutor();
    try {
      var captures = new java.util.ArrayList<java.util.concurrent.Future<Integer>>();
      for (int i = 0; i < 64; i++) {
        var key = new WorkerSpawnRunner.ClonePrivateProofKey(
            Label.parseCanonicalUnchecked("//pkg:owner" + i), "cfg/platform");
        captures.add(executor.submit(() -> proofs.singleFlight(key, () -> {
          entered.countDown();
          release.await();
          return 1;
        }, () -> { throw new AssertionError("unexpected overflow"); })));
      }
      assertThat(entered.await(3, TimeUnit.SECONDS)).isTrue();
      assertThat(proofs.activeOwnerCountForTesting()).isEqualTo(64);
      var overflowKey = new WorkerSpawnRunner.ClonePrivateProofKey(
          Label.parseCanonicalUnchecked("//pkg:overflow"), "cfg/platform");
      assertThat(proofs.singleFlight(overflowKey,
          () -> { throw new AssertionError("overflow was cached"); }, () -> 2)).isEqualTo(2);
      long generation = proofs.generation();
      proofs.clear();
      assertThat(proofs.generation()).isEqualTo(generation + 1);
      release.countDown();
      for (var capture : captures) {
        assertThat(capture.get(3, TimeUnit.SECONDS)).isEqualTo(1);
      }
      assertThat(proofs.activeOwnerCountForTesting()).isEqualTo(0);
    } finally {
      release.countDown();
      executor.shutdownNow();
    }
  }

  @Test
  public void testExecInWorker_speculativeClonePrivateInvalidatedOnInterrupt() throws Exception {
    WorkerSpawnRunner runner = createWorkerSpawnRunner(Options.getDefaults(WorkerOptions.class));
    WorkerKey key =
        createWorkerKey(fs, false, true, false)
            .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a");
    InterruptedException interrupted = new InterruptedException();
    when(context.speculating()).thenReturn(true);
    when(worker.isSandboxed()).thenReturn(true);
    when(worker.getResponse(anyInt())).thenThrow(interrupted);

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
                spawnMetrics,
                emptyCloneInputs()));

    verify(resourceHandle).invalidateAndClose(interrupted);
    verify(resourceHandle, never()).close();
    verify(worker, times(1)).getResponse(anyInt());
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
