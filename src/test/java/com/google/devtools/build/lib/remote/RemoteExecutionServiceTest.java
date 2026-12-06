// Copyright 2021 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package com.google.devtools.build.lib.remote;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableSortedMap.toImmutableSortedMap;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.actions.ExecutionRequirements.REMOTE_EXECUTION_INLINE_OUTPUTS;
import static com.google.devtools.build.lib.remote.util.DigestUtil.toBinaryDigest;
import static com.google.devtools.build.lib.remote.util.Futures.getFromFuture;
import static com.google.devtools.build.lib.testutil.TestUtils.WAIT_TIMEOUT_MILLISECONDS;
import static com.google.devtools.build.lib.testutil.TestUtils.WAIT_TIMEOUT_SECONDS;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static com.google.devtools.build.lib.vfs.FileSystemUtils.readContent;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.Comparator.naturalOrder;
import static java.util.concurrent.TimeUnit.SECONDS;
import static java.util.function.Function.identity;
import static org.junit.Assert.assertThrows;
import static org.mockito.AdditionalAnswers.delegatesTo;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.notNull;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ActionCacheUpdateCapabilities;
import build.bazel.remote.execution.v2.ActionResult;
import build.bazel.remote.execution.v2.CacheCapabilities;
import build.bazel.remote.execution.v2.Command;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.ExecuteOperationMetadata;
import build.bazel.remote.execution.v2.ExecuteResponse;
import build.bazel.remote.execution.v2.ExecutionCapabilities;
import build.bazel.remote.execution.v2.ExecutionStage;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.LogFile;
import build.bazel.remote.execution.v2.NodeProperties;
import build.bazel.remote.execution.v2.NodeProperty;
import build.bazel.remote.execution.v2.OutputDirectory;
import build.bazel.remote.execution.v2.OutputFile;
import build.bazel.remote.execution.v2.OutputSymlink;
import build.bazel.remote.execution.v2.RequestMetadata;
import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.remote.execution.v2.SymlinkAbsolutePathStrategy;
import build.bazel.remote.execution.v2.SymlinkNode;
import build.bazel.remote.execution.v2.Tree;
import com.google.common.base.Throwables;
import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Sets;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.ActionInputMap;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionOutputDirectoryHelper;
import com.google.devtools.build.lib.actions.ActionUploadFinishedEvent;
import com.google.devtools.build.lib.actions.ActionUploadStartedEvent;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.SimpleSpawn;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.SymlinkEntry;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue.RunfileSymlinksMode;
import com.google.devtools.build.lib.analysis.constraints.ConstraintConstants;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.ExecutionOptions.TestOutputFormat;
import com.google.devtools.build.lib.exec.SpawnProgressEvent;
import com.google.devtools.build.lib.exec.util.FakeOwner;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.remote.CombinedCache.CachedActionResult;
import com.google.devtools.build.lib.remote.RemoteExecutionService.RemoteActionResult;
import com.google.devtools.build.lib.remote.RemoteScrubbing.Config;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.common.OperationObserver;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext.CachePolicy;
import com.google.devtools.build.lib.remote.common.RemoteExecutionClient;
import com.google.devtools.build.lib.remote.common.RemotePathResolver;
import com.google.devtools.build.lib.remote.common.RemotePathResolver.DefaultRemotePathResolver;
import com.google.devtools.build.lib.remote.merkletree.MerkleTree;
import com.google.devtools.build.lib.remote.merkletree.MerkleTreeComputer;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.options.RemoteOptions.ConcurrentChangesCheckLevel;
import com.google.devtools.build.lib.remote.salt.CacheSalt;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.FakeSpawnExecutionContext;
import com.google.devtools.build.lib.remote.util.InMemoryCacheClient;
import com.google.devtools.build.lib.remote.util.RxNoGlobalErrorsRule;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.remote.util.Utils.InMemoryOutput;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.TempPathGenerator;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.OutputService;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.WalkableGraph;
import com.google.devtools.common.options.Options;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.longrunning.Operation;
import com.google.protobuf.Any;
import com.google.protobuf.ByteString;
import com.google.protobuf.ExtensionRegistry;
import com.google.protobuf.Message;
import com.google.rpc.Code;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Random;
import java.util.SortedMap;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.random.RandomGeneratorFactory;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.mockito.ArgumentMatchers;
import org.mockito.Mock;
import org.mockito.junit.MockitoJUnit;
import org.mockito.junit.MockitoRule;
import org.openjdk.jol.info.GraphLayout;

/** Tests for {@link RemoteExecutionService}. */
@RunWith(TestParameterInjector.class)
public class RemoteExecutionServiceTest {
  @Rule public final MockitoRule mockito = MockitoJUnit.rule();
  @Rule public final RxNoGlobalErrorsRule rxNoGlobalErrorsRule = new RxNoGlobalErrorsRule();

  private static final ImmutableList<String> INVALID_PATH_COMPONENTS =
      ImmutableList.of("..", ".", "/", "a/b", "");

  @Mock private RemoteOutputChecker remoteOutputChecker; // download nothing by default.

  @Mock private OutputService outputService;

  private final DigestUtil digestUtil =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
  private final Reporter reporter = new Reporter(EventBusEventHandler.createWithNewEventBus());
  private final StoredEventHandler eventHandler = new StoredEventHandler();

  private final CacheCapabilities cacheCapabilities =
      CacheCapabilities.newBuilder()
          .setActionCacheUpdateCapabilities(
              ActionCacheUpdateCapabilities.newBuilder().setUpdateEnabled(true).build())
          .setSymlinkAbsolutePathStrategy(SymlinkAbsolutePathStrategy.Value.ALLOWED)
          .build();
  // In the past, Bazel only supports RemoteApi version 2.0.
  // Use this to ensure we are backward compatible with Servers that only support 2.0.
  private final ServerCapabilities legacyRemoteExecutorCapabilities =
      ServerCapabilities.newBuilder()
          .setCacheCapabilities(cacheCapabilities)
          .setLowApiVersion(ApiVersion.twoPointZero.toSemVer())
          .setHighApiVersion(ApiVersion.twoPointZero.toSemVer())
          .setExecutionCapabilities(ExecutionCapabilities.newBuilder().setExecEnabled(true).build())
          .build();

  private final ServerCapabilities remoteExecutorCapabilities =
      ServerCapabilities.newBuilder()
          .setCacheCapabilities(cacheCapabilities)
          .setLowApiVersion(ApiVersion.low.toSemVer())
          .setHighApiVersion(ApiVersion.high.toSemVer())
          .setExecutionCapabilities(ExecutionCapabilities.newBuilder().setExecEnabled(true).build())
          .build();

  RemoteOptions remoteOptions;
  private ExecutionOptions executionOptions;
  private FileSystem fs;
  private Path execRoot;
  private ArtifactRoot sourceRoot;
  private ArtifactRoot artifactRoot;
  private TempPathGenerator tempPathGenerator;
  private FakeActionInputFileCache fakeFileCache;
  private RemotePathResolver remotePathResolver;
  private FileOutErr outErr;
  private InMemoryCombinedCache cache;
  private RemoteExecutionClient executor;
  private RemoteActionExecutionContext remoteActionExecutionContext;

  @Before
  public final void setUp() throws Exception {
    reporter.addHandler(eventHandler);

    remoteOptions = Options.getDefaults(RemoteOptions.class);
    executionOptions = Options.getDefaults(ExecutionOptions.class);

    fs = new InMemoryFileSystem(new JavaClock(), DigestHashFunction.SHA256);

    execRoot = fs.getPath("/execroot/_main");
    execRoot.createDirectoryAndParents();

    artifactRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "outputs");
    sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(execRoot));

    checkNotNull(artifactRoot.getRoot().asPath()).createDirectoryAndParents();

    tempPathGenerator = new TempPathGenerator(fs.getPath("/execroot/_tmp/actions/remote"));

    fakeFileCache = new FakeActionInputFileCache(execRoot);

    remotePathResolver = new DefaultRemotePathResolver(execRoot);

    Path stdout = fs.getPath("/tmp/stdout");
    Path stderr = fs.getPath("/tmp/stderr");
    checkNotNull(stdout.getParentDirectory()).createDirectoryAndParents();
    checkNotNull(stderr.getParentDirectory()).createDirectoryAndParents();
    outErr = new FileOutErr(stdout, stderr);

    cache = spy(new InMemoryCombinedCache(spy(new InMemoryCacheClient()), digestUtil));
    doReturn(remoteExecutorCapabilities).when(cache).getRemoteServerCapabilities();
    executor = mock(RemoteExecutionClient.class);
    // Live output streams that a test doesn't care about are read without ever producing output.
    when(executor.readOutputStream(any(), any(), any())).thenAnswer(i -> SettableFuture.create());
    when(executor.getServerCapabilities()).thenReturn(remoteExecutorCapabilities);

    RequestMetadata metadata = TracingMetadataUtils.buildMetadata("none", "none", "action-id");
    remoteActionExecutionContext = RemoteActionExecutionContext.create(metadata);
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_withRemoteExecutor_returnsTrue() {
    RemoteExecutionService service = newRemoteExecutionService();

    assertThat(service.forceExclusiveIfLocalTestsInParallel()).isTrue();
  }

  @Test
  public void forceExclusiveIfLocalTestsInParallel_withoutRemoteExecutor_returnsFalse() {
    executor = null;
    RemoteExecutionService service = newRemoteExecutionService();

    assertThat(service.forceExclusiveIfLocalTestsInParallel()).isFalse();
  }

  @Test
  public void buildRemoteAction_withRegularFileAsOutput() throws Exception {
    PathFragment execPath = execRoot.getRelative("path/to/tree").asFragment();
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, execPath))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).containsExactly(execPath.toString());
  }

  @Test
  public void legacy_buildRemoteAction_withRegularFileAsOutput() throws Exception {
    doReturn(legacyRemoteExecutorCapabilities).when(cache).getRemoteServerCapabilities();
    when(executor.getServerCapabilities()).thenReturn(legacyRemoteExecutorCapabilities);
    PathFragment execPath = execRoot.getRelative("path/to/tree").asFragment();
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, execPath))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).containsExactly(execPath.toString());
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).isEmpty();
  }

  @Test
  public void buildRemoteAction_withTreeArtifactAsOutput() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(
                ActionsTestUtil.createTreeArtifactWithGeneratingAction(
                    artifactRoot, PathFragment.create("path/to/dir")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).containsExactly("path/to/dir");
  }

  @Test
  public void legacy_buildRemoteAction_withTreeArtifactAsOutput() throws Exception {
    doReturn(legacyRemoteExecutorCapabilities).when(cache).getRemoteServerCapabilities();
    when(executor.getServerCapabilities()).thenReturn(legacyRemoteExecutorCapabilities);
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(
                ActionsTestUtil.createTreeArtifactWithGeneratingAction(
                    artifactRoot, PathFragment.create("path/to/dir")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).containsExactly("path/to/dir");
    assertThat(remoteAction.getCommand().getOutputPathsList()).isEmpty();
  }

  @Test
  public void buildRemoteAction_withUnresolvedSymlinkAsOutput() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(
                ActionsTestUtil.createUnresolvedSymlinkArtifactWithExecPath(
                    artifactRoot, PathFragment.create("path/to/link")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).containsExactly("path/to/link");
  }

  @Test
  public void legacy_buildRemoteAction_withUnresolvedSymlinkAsOutput() throws Exception {
    doReturn(legacyRemoteExecutorCapabilities).when(cache).getRemoteServerCapabilities();
    when(executor.getServerCapabilities()).thenReturn(legacyRemoteExecutorCapabilities);
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(
                ActionsTestUtil.createUnresolvedSymlinkArtifactWithExecPath(
                    artifactRoot, PathFragment.create("path/to/link")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).containsExactly("path/to/link");
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).isEmpty();
  }

  @Test
  public void buildRemoteAction_withActionInputAsOutput() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionInputHelper.fromPath(PathFragment.create("path/to/file")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).containsExactly("path/to/file");
  }

  @Test
  public void legacy_buildRemoteAction_withActionInputFileAsOutput() throws Exception {
    doReturn(legacyRemoteExecutorCapabilities).when(cache).getRemoteServerCapabilities();
    when(executor.getServerCapabilities()).thenReturn(legacyRemoteExecutorCapabilities);
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionInputHelper.fromPath(PathFragment.create("path/to/file")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).containsExactly("path/to/file");
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).isEmpty();
  }

  @Test
  public void buildRemoteAction_withActionInputDirectoryAsOutput() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionInputHelper.fromPath(PathFragment.create("path/to/dir")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList()).containsExactly("path/to/dir");
  }

  @Test
  public void buildRemoteAction_generateActionSalt_differentiateWorkspaceCache() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo(ExecutionRequirements.DIFFERENTIATE_WORKSPACE_CACHE, "aa")
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    CacheSalt expected =
        CacheSalt.newBuilder().setMayBeExecutedRemotely(true).setWorkspace("aa").build();
    assertThat(remoteAction.getAction().getSalt()).isEqualTo(expected.toByteString());
  }

  @Test
  public void buildRemoteAction_cloneInputsPartitionsCacheKeyWithoutChangingDefaultSalt()
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo(ExecutionRequirements.DIFFERENTIATE_WORKSPACE_CACHE, "aa")
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);

    RemoteAction defaultAction = newRemoteExecutionService().buildRemoteAction(spawn, context);
    RemoteAction cloneAction =
        newRemoteExecutionService(remoteOptions, /* darwinSandboxCloneInputs= */ true)
            .buildRemoteAction(spawn, context);

    CacheSalt legacySalt =
        CacheSalt.newBuilder().setMayBeExecutedRemotely(true).setWorkspace("aa").build();
    assertThat(defaultAction.getAction().getSalt()).isEqualTo(legacySalt.toByteString());
    assertThat(CacheSalt.parseFrom(defaultAction.getAction().getSalt()).hasDarwinSandboxCloneInputs())
        .isFalse();
    assertThat(cloneAction.getAction().getSalt())
        .isEqualTo(legacySalt.toBuilder().setDarwinSandboxCloneInputs(true).build().toByteString());
    assertThat(cloneAction.getActionKey().digest())
        .isNotEqualTo(defaultAction.getActionKey().digest());
  }

  @Test
  public void buildRemoteAction_privateWorkersPartitionOnlyMarkedActions() throws Exception {
    Spawn unmarked =
        new SpawnBuilder("dummy")
            .withExecutionInfo(ExecutionRequirements.DIFFERENTIATE_WORKSPACE_CACHE, "aa")
            .build();
    Spawn marked =
        new SpawnBuilder("dummy")
            .withExecutionInfo(ExecutionRequirements.DIFFERENTIATE_WORKSPACE_CACHE, "aa")
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
            .build();
    RemoteExecutionService off = newRemoteExecutionService();
    RemoteExecutionService workersOnly =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteExecutionService bothFlags =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ true,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction legacy = off.buildRemoteAction(unmarked, newSpawnExecutionContext(unmarked));
    RemoteAction unmarkedWorkerMode =
        workersOnly.buildRemoteAction(unmarked, newSpawnExecutionContext(unmarked));
    RemoteAction markedOff = off.buildRemoteAction(marked, newSpawnExecutionContext(marked));
    RemoteAction markedWorkerMode =
        workersOnly.buildRemoteAction(marked, newSpawnExecutionContext(marked));
    RemoteAction markedBoth =
        bothFlags.buildRemoteAction(marked, newSpawnExecutionContext(marked));

    CacheSalt legacySalt =
        CacheSalt.newBuilder().setMayBeExecutedRemotely(true).setWorkspace("aa").build();
    assertThat(legacy.getAction().getSalt()).isEqualTo(legacySalt.toByteString());
    assertThat(unmarkedWorkerMode.getAction().getSalt()).isEqualTo(legacySalt.toByteString());
    assertThat(markedOff.getAction().getSalt()).isEqualTo(legacySalt.toByteString());
    assertThat(markedWorkerMode.getAction().getSalt())
        .isEqualTo(
            legacySalt.toBuilder().setDarwinSandboxClonePrivateWorkers(true).build().toByteString());
    assertThat(markedBoth.getAction().getSalt())
        .isEqualTo(
            legacySalt.toBuilder()
                .setDarwinSandboxCloneInputs(true)
                .setDarwinSandboxClonePrivateWorkers(true)
                .build()
                .toByteString());
    assertThat(unmarkedWorkerMode.getActionKey().digest())
        .isEqualTo(legacy.getActionKey().digest());
    assertThat(markedWorkerMode.getActionKey().digest())
        .isNotEqualTo(markedOff.getActionKey().digest());
    assertThat(markedBoth.getActionKey().digest())
        .isNotEqualTo(markedWorkerMode.getActionKey().digest());
  }

  @Test
  public void buildRemoteAction_stagingMarkerUsesDistinctSaltInEveryMode() throws Exception {
    Spawn staged =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .build();
    Spawn bothMarkers =
        new SpawnBuilder("dummy")
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
            .build();
    Spawn worker =
        new SpawnBuilder("dummy")
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
            .build();
    Spawn unmarked = new SpawnBuilder("dummy").build();
    RemoteExecutionService off = newRemoteExecutionService();
    RemoteExecutionService cloneInputs =
        newRemoteExecutionService(remoteOptions, /* darwinSandboxCloneInputs= */ true);
    RemoteExecutionService workersOnly =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteExecutionService bothFlags =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ true,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction offAction = off.buildRemoteAction(staged, newSpawnExecutionContext(staged));
    RemoteAction cloneAction =
        cloneInputs.buildRemoteAction(staged, newSpawnExecutionContext(staged));
    RemoteAction workerAction =
        workersOnly.buildRemoteAction(staged, newSpawnExecutionContext(staged));
    RemoteAction bothAction =
        bothFlags.buildRemoteAction(staged, newSpawnExecutionContext(staged));
    RemoteAction bothMarkersAction =
        workersOnly.buildRemoteAction(bothMarkers, newSpawnExecutionContext(bothMarkers));
    RemoteAction markedAction =
        workersOnly.buildRemoteAction(worker, newSpawnExecutionContext(worker));
    RemoteAction legacy = off.buildRemoteAction(unmarked, newSpawnExecutionContext(unmarked));

    CacheSalt baseSalt = CacheSalt.newBuilder().setMayBeExecutedRemotely(true).build();
    assertThat(offAction.getAction().getSalt())
        .isEqualTo(
            baseSalt.toBuilder()
                .setDarwinSandboxCloneInputs(false)
                .setDarwinSandboxClonePrivateWorkers(false)
                .build()
                .toByteString());
    assertThat(cloneAction.getAction().getSalt()).isEqualTo(offAction.getAction().getSalt());
    assertThat(workerAction.getAction().getSalt())
        .isEqualTo(
            baseSalt.toBuilder()
                .setDarwinSandboxCloneInputs(false)
                .setDarwinSandboxClonePrivateWorkers(true)
                .build()
                .toByteString());
    assertThat(bothAction.getAction().getSalt()).isEqualTo(workerAction.getAction().getSalt());
    assertThat(bothMarkersAction.getAction().getSalt())
        .isEqualTo(workerAction.getAction().getSalt());
    assertThat(legacy.getAction().getSalt()).isNotEqualTo(offAction.getAction().getSalt());
    assertThat(markedAction.getAction().getSalt()).isNotEqualTo(workerAction.getAction().getSalt());
    assertThat(offAction.getActionKey().digest()).isNotEqualTo(workerAction.getActionKey().digest());
    assertThat(legacy.getActionKey().digest()).isNotEqualTo(offAction.getActionKey().digest());
  }

  @Test
  public void buildRemoteAction_rejectsMalformedStagingBeforeCacheKeyConstruction() throws Exception {
    RemoteExecutionService off = newRemoteExecutionService();
    RemoteExecutionService workersOnly =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteExecutionService bothFlags =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ true,
            /* darwinSandboxClonePrivateWorkers= */ true);
    for (String value : ImmutableList.of("true", "0", "")) {
      Spawn invalid =
          new SpawnBuilder("dummy")
              .withExecutionInfo("requires-darwin-clone-private-staging", value)
              .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
              .build();
      for (RemoteExecutionService service : ImmutableList.of(off, workersOnly, bothFlags)) {
        IOException failure =
            assertThrows(
                IOException.class,
                () -> service.buildRemoteAction(invalid, newSpawnExecutionContext(invalid)));
        assertThat(failure).hasMessageThat().contains("expected 1");
      }
    }
  }

  @Test
  public void buildRemoteAction_rejectsMalformedBootstrapBeforeRemoteCacheHit() throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    Spawn unmarked = new SpawnBuilder("dummy").build();
    RemoteExecutionService off = newRemoteExecutionService();
    RemoteAction legacy = off.buildRemoteAction(unmarked, newSpawnExecutionContext(unmarked));
    getFromFuture(
        cache.remoteCacheClient.uploadActionResult(
            legacy.getRemoteActionExecutionContext(),
            legacy.getActionKey(),
            ActionResult.newBuilder().setExitCode(0).build()));
    assertThat(off.lookupCache(legacy)).isNotNull();

    for (boolean cloneInputs : ImmutableList.of(false, true)) {
      for (boolean clonePrivateWorkers : ImmutableList.of(false, true)) {
        RemoteExecutionService service =
            newRemoteExecutionService(remoteOptions, cloneInputs, clonePrivateWorkers);
        RemoteSpawnCache spawnCache =
            new RemoteSpawnCache(remoteOptions, /* verboseFailures= */ true, service, digestUtil);
        for (String value : ImmutableList.of("true", "0", "")) {
          for (boolean staged : ImmutableList.of(false, true)) {
            SpawnBuilder invalidBuilder =
                new SpawnBuilder("dummy")
                    .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", value);
            if (staged) {
              invalidBuilder.withExecutionInfo("requires-darwin-clone-private-staging", "1");
            }
            Spawn invalid = invalidBuilder.build();
            IOException failure =
                assertThrows(
                    IOException.class,
                    () -> spawnCache.lookup(invalid, newSpawnExecutionContext(invalid)));
            assertThat(failure).hasMessageThat().contains("bootstrap value; expected 1");
          }
        }
      }
    }
    verify(cache, times(1)).downloadActionResult(any(), any(), anyBoolean(), any());
  }

  @Test
  public void buildRemoteAction_markedSourceLinkBypassesActionCachesButRegularSourceDoesNot()
      throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    remoteOptions.setRemoteUploadLocalResults(true);
    Artifact source =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src/input.txt"));
    fakeFileCache.createScratchInput(source, "same contents");
    Spawn marked =
        new SpawnBuilder("dummy")
            .withInputs(source)
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .build();
    RemoteExecutionService service =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction regular = service.buildRemoteAction(marked, newSpawnExecutionContext(marked));
    assertThat(regular.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.REMOTE_CACHE_ONLY);
    assertThat(regular.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.REMOTE_CACHE_ONLY);
    getFromFuture(
        cache.remoteCacheClient.uploadActionResult(
            regular.getRemoteActionExecutionContext(),
            regular.getActionKey(),
            ActionResult.newBuilder().setExitCode(0).build()));
    assertThat(service.lookupCache(regular)).isNotNull();

    fakeFileCache.createScratchInput(ActionInputHelper.fromPath("src/target.txt"), "same contents");
    source.getPath().delete();
    source.getPath().createSymbolicLink(PathFragment.create("target.txt"));
    FakeSpawnExecutionContext linkedContext =
        newSpawnExecutionContextWithSourceProvenance(marked, source);
    RemoteAction linked = service.buildRemoteAction(marked, linkedContext);

    assertThat(linked.getMerkleTree().digest()).isEqualTo(regular.getMerkleTree().digest());
    assertThat(linked.getAction().getDoNotCache()).isTrue();
    assertThat(linked.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(linked.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(service.lookupCache(linked)).isNull();
    verify(cache, times(1)).downloadActionResult(any(), any(), anyBoolean(), any());

    RemoteAction disabledMode =
        newRemoteExecutionService().buildRemoteAction(marked, linkedContext);
    assertThat(disabledMode.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.REMOTE_CACHE_ONLY);
    assertThat(disabledMode.getAction().getDoNotCache()).isFalse();

    Spawn unmarked = new SpawnBuilder("dummy").withInputs(source).build();
    RemoteAction ordinary = service.buildRemoteAction(unmarked, newSpawnExecutionContext(unmarked));
    assertThat(ordinary.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.REMOTE_CACHE_ONLY);
    assertThat(ordinary.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.REMOTE_CACHE_ONLY);
    assertThat(ordinary.getAction().getDoNotCache()).isFalse();

    RemoteExecutionService cloneInputsOnly =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ true,
            /* darwinSandboxClonePrivateWorkers= */ false);
    RemoteAction unmarkedClone =
        cloneInputsOnly.buildRemoteAction(
            unmarked, newSpawnExecutionContextWithSourceProvenance(unmarked, source));
    assertThat(unmarkedClone.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(unmarkedClone.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(unmarkedClone.getAction().getDoNotCache()).isTrue();
    assertThat(cloneInputsOnly.lookupCache(unmarkedClone)).isNull();
  }

  @Test
  public void buildRemoteAction_markedRunfilesFailClosedWithoutExpansion() throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    Artifact source =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src/tool.txt"));
    fakeFileCache.createScratchInput(source, "tool");
    Artifact runfiles = ActionsTestUtil.createRunfilesArtifact(artifactRoot, "outputs/tool.runfiles");
    fakeFileCache.addRunfilesTree(
        runfiles, createRunfilesTree("outputs/tool.runfiles", ImmutableList.of(source)));
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withInputs(runfiles)
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
            .build();
    RemoteExecutionService service =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction regular = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));
    assertThat(regular.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    fakeFileCache.createScratchInput(ActionInputHelper.fromPath("src/target.txt"), "tool");
    source.getPath().delete();
    source.getPath().createSymbolicLink(PathFragment.create("target.txt"));

    RemoteAction action =
        service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    assertThat(action.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(action.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
  }

  @Test
  public void buildRemoteAction_markedSourceDirectoryWithNestedLinkBypassesCache() throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    Artifact dir =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src/dir"));
    fakeFileCache.createScratchInputDirectory(dir, Tree.getDefaultInstance());
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withInputs(dir)
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .build();
    RemoteExecutionService service =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction regular = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));
    assertThat(regular.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    Path child = dir.getPath().getRelative("nested/link.txt");
    child.getParentDirectory().createDirectoryAndParents();
    child.createSymbolicLink(PathFragment.create("../target.txt"));
    fakeFileCache.createScratchInput(ActionInputHelper.fromPath("src/dir/target.txt"), "target");

    RemoteAction action =
        service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    assertThat(action.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(action.getAction().getDoNotCache()).isTrue();
  }

  @Test
  public void executeRemotely_markedSourceLinkSkipsServerCacheAndDiskMirror() throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    doReturn(true).when(cache).hasDiskCache();
    Artifact source =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src/link.txt"));
    fakeFileCache.createScratchInput(source, "content");
    fakeFileCache.createScratchInput(ActionInputHelper.fromPath("src/target.txt"), "content");
    source.getPath().delete();
    source.getPath().createSymbolicLink(PathFragment.create("target.txt"));
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withInputs(source)
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .build();
    RemoteExecutionService service =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);
    RemoteAction action =
        service.buildRemoteAction(spawn, newSpawnExecutionContextWithSourceProvenance(spawn, source));
    when(executor.executeRemotely(any(), any(), any()))
        .thenReturn(
            ExecuteResponse.newBuilder().setResult(ActionResult.getDefaultInstance()).build());

    RemoteActionResult result =
        service.executeRemotely(action, /* acceptCachedResult= */ true, OperationObserver.NO_OP);
    service.downloadOutputs(action, result);
    AtomicInteger uploadsCompleted = new AtomicInteger();
    service.uploadOutputs(
        action,
        new SpawnResult.Builder()
            .setStatus(Status.SUCCESS)
            .setExitCode(0)
            .setRunnerName("test")
            .build(),
        uploadsCompleted::incrementAndGet,
        ConcurrentChangesCheckLevel.OFF);

    verify(executor)
        .executeRemotely(
            any(), ArgumentMatchers.argThat(request -> request.getSkipCacheLookup()), any());
    verify(cache, never()).uploadActionResult(any(), any(), any());
    assertThat(uploadsCompleted.get()).isEqualTo(1);
  }

  @Test
  public void buildRemoteAction_missingSourceMetadataFailsCacheClosed() throws Exception {
    remoteOptions.setRemoteAcceptCached(true);
    Artifact source =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src/file.txt"));
    fakeFileCache.createScratchInput(source, "content");
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withInputs(source)
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .build();
    InputMetadataProvider provider = spy(fakeFileCache);
    doReturn(null).when(provider).getInputMetadataChecked(source);
    doReturn(fakeFileCache.getInputMetadata(source)).when(provider).getInputMetadata(source);
    FakeSpawnExecutionContext context = spy(newSpawnExecutionContext(spawn));
    doReturn(provider).when(context).getInputMetadataProvider();
    RemoteExecutionService service =
        newRemoteExecutionService(
            remoteOptions,
            /* darwinSandboxCloneInputs= */ false,
            /* darwinSandboxClonePrivateWorkers= */ true);

    RemoteAction action = service.buildRemoteAction(spawn, context);

    assertThat(action.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);
    assertThat(action.getRemoteActionExecutionContext().getWriteCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);

    doThrow(new IOException("metadata unavailable")).when(provider).getInputMetadataChecked(source);
    RemoteAction lookupFailed = service.buildRemoteAction(spawn, context);
    assertThat(lookupFailed.getRemoteActionExecutionContext().getReadCachePolicy())
        .isEqualTo(CachePolicy.NO_CACHE);

    doThrow(new InterruptedException("interrupted"))
        .when(provider)
        .getInputMetadataChecked(source);
    assertThrows(InterruptedException.class, () -> service.buildRemoteAction(spawn, context));
  }

  @Test
  public void buildRemoteAction_generateActionSalt_noRemoteExec() throws Exception {
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withExecutionInfo(ExecutionRequirements.NO_REMOTE_EXEC, "")
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    CacheSalt expected = CacheSalt.newBuilder().setMayBeExecutedRemotely(false).build();
    assertThat(remoteAction.getAction().getSalt()).isEqualTo(expected.toByteString());
  }

  @Test
  public void buildRemoteAction_goldenTest(@TestParameter({"1", "2", "3"}) int seed)
      throws Exception {
    var inputs = new ArrayList<Artifact>();

    var files =
        ImmutableList.of(
            "root_file1",
            "root_file2",
            "root_file3",
            "dir/subdir/file1",
            "dir/subdir/file2",
            "dir/subdir/file3",
            "dir/subdir/subdir2/file1",
            "dir/subdir/subdir2/file2",
            "dir/subdir/subdir2/file3",
            "dir/file1",
            "dir/file2",
            "dir/file3",
            // These paths sort differently depending on whether they are sorted as Java Unicode
            // or Bazel internal strings.
            unicodeToInternal("path/ﾐ"),
            unicodeToInternal("path/🔥"),
            // These paths sort differently depending on whether they are sorted as Strings or as
            // PathFragments.
            "srcs/system/foo.txt",
            "srcs/system-root/bar.txt");
    for (var file : files) {
      var input = ActionsTestUtil.createArtifact(artifactRoot, file);
      fakeFileCache.createScratchInput(input, "content of " + file);
      inputs.add(input);
    }

    var treeArtifactInput =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, "dir/subdir/tree_artifact");
    var treeArtifactBuilder = TreeArtifactValue.newBuilder(treeArtifactInput);
    for (var file : files) {
      var treeFileArtifact = TreeFileArtifact.createTreeOutput(treeArtifactInput, file);
      var digest =
          fakeFileCache.createScratchInput(treeFileArtifact, "content of tree file " + file);
      treeArtifactBuilder.putChild(
          treeFileArtifact,
          FileArtifactValue.createForNormalFile(
              digest.getHashBytes().toByteArray(), null, digest.getSizeBytes()));
    }
    fakeFileCache.addTreeArtifact(treeArtifactInput, treeArtifactBuilder.build());
    inputs.add(treeArtifactInput);

    var emptyDir =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(artifactRoot, "empty_dir");
    fakeFileCache.addTreeArtifact(emptyDir, TreeArtifactValue.newBuilder(emptyDir).build());
    inputs.add(emptyDir);
    // Add an artifact with the same path but different owner to verify that the directory isn't
    // duplicated in the Merkle tree.
    PathFragment execPath = artifactRoot.getExecPath().getRelative("empty_dir");
    var emptyDirWithDifferentOwner =
        TreeArtifact.create(
            artifactRoot, execPath, ActionsTestUtil.YET_ANOTHER_NULL_ARTIFACT_OWNER);
    emptyDirWithDifferentOwner.setGeneratingActionKey(
        ActionsTestUtil.YET_ANOTHER_NULL_ACTION_LOOKUP_DATA);
    fakeFileCache.addTreeArtifact(
        emptyDirWithDifferentOwner,
        TreeArtifactValue.newBuilder(emptyDirWithDifferentOwner).build());
    inputs.add(emptyDirWithDifferentOwner);

    var unresolvedSymlink =
        ActionsTestUtil.createUnresolvedSymlinkArtifact(artifactRoot, "dir/some_link");
    fakeFileCache.createScratchInputSymlink(unresolvedSymlink, "some/target");
    inputs.add(unresolvedSymlink);

    var runfilesTreeRoot = artifactRoot.getExecPath().getRelative("dir/my_tool.runfiles");
    var runfilesTree =
        ActionsTestUtil.createRunfilesArtifact(artifactRoot, runfilesTreeRoot.getPathString());
    fakeFileCache.addRunfilesTree(
        runfilesTree,
        createRunfilesTree(runfilesTreeRoot.getPathString(), ImmutableList.copyOf(inputs)));
    inputs.add(runfilesTree);

    var outputDir =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(artifactRoot, "dir/output_dir");

    var srcDir =
        ActionsTestUtil.createArtifactWithExecPath(sourceRoot, PathFragment.create("src_dir"));
    var unused =
        fakeFileCache.createScratchInputDirectory(
            srcDir,
            Tree.newBuilder()
                .setRoot(
                    dir(
                        ImmutableList.of(
                            file("file1", "content of src_dir/file1"),
                            file("file2", "content of src_dir/file2"),
                            file("file3", "content of src_dir/file3")),
                        ImmutableMap.of()))
                .build());
    inputs.add(srcDir);
    var srcFile1 =
        ActionsTestUtil.createArtifactWithExecPath(
            sourceRoot, srcDir.getExecPath().getChild("file1"));
    fakeFileCache.createScratchInput(srcFile1, "content of src_dir/file1");
    inputs.add(srcFile1);
    var srcFile2 =
        ActionsTestUtil.createArtifactWithExecPath(
            sourceRoot, srcDir.getExecPath().getChild("file2"));
    fakeFileCache.createScratchInput(srcFile2, "content of src_dir/file2");
    inputs.add(srcFile2);
    var srcFile3 =
        ActionsTestUtil.createArtifactWithExecPath(
            sourceRoot, srcDir.getExecPath().getChild("file3"));
    fakeFileCache.createScratchInput(srcFile3, "content of src_dir/file3");
    // Explicitly don't add srcFile3 to inputs so that srcDir overlaps non-trivially with input
    // files.

    // Verify that the order of inputs does not affect the result.
    Collections.shuffle(inputs, RandomGeneratorFactory.getDefault().create(seed));
    var spawn = new SpawnBuilder("my", "args").withInputs(inputs).withOutput(outputDir).build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    remoteOptions.setRemoteDiscardMerkleTrees(false);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);

    var emptyDirectory = dir(ImmutableList.of(), ImmutableMap.of());
    var treeArtifactDirectory =
        dir(
            ImmutableList.of(
                file("root_file1", "content of tree file root_file1"),
                file("root_file2", "content of tree file root_file2"),
                file("root_file3", "content of tree file root_file3")),
            ImmutableMap.of(
                "dir",
                dir(
                    ImmutableList.of(
                        file("file1", "content of tree file dir/file1"),
                        file("file2", "content of tree file dir/file2"),
                        file("file3", "content of tree file dir/file3")),
                    ImmutableMap.of(
                        "subdir",
                        dir(
                            ImmutableList.of(
                                file("file1", "content of tree file dir/subdir/file1"),
                                file("file2", "content of tree file dir/subdir/file2"),
                                file("file3", "content of tree file dir/subdir/file3")),
                            ImmutableMap.of(
                                "subdir2",
                                dir(
                                    ImmutableList.of(
                                        file(
                                            "file1",
                                            "content of tree file dir/subdir/subdir2/file1"),
                                        file(
                                            "file2",
                                            "content of tree file dir/subdir/subdir2/file2"),
                                        file(
                                            "file3",
                                            "content of tree file dir/subdir/subdir2/file3")),
                                    ImmutableMap.of()))))),
                "path",
                dir(
                    ImmutableList.of(
                        file("ﾐ", "content of tree file path/ﾐ"),
                        file("🔥", "content of tree file path/🔥")),
                    ImmutableMap.of()),
                "srcs",
                dir(
                    ImmutableList.of(),
                    ImmutableMap.of(
                        "system",
                        dir(
                            ImmutableList.of(
                                file("foo.txt", "content of tree file srcs/system/foo.txt")),
                            ImmutableMap.of()),
                        "system-root",
                        dir(
                            ImmutableList.of(
                                file("bar.txt", "content of tree file srcs/system-root/bar.txt")),
                            ImmutableMap.of())))));
    var runfilesDirectory =
        dir(
            ImmutableList.of(),
            ImmutableMap.of(
                LabelConstants.MAIN_REPO_DIR_NAME,
                dir(
                    ImmutableList.of(
                        file("root_file1", "content of root_file1"),
                        file("root_file2", "content of root_file2"),
                        file("root_file3", "content of root_file3")),
                    ImmutableMap.of(
                        "dir",
                        dir(
                            ImmutableList.of(
                                file("file1", "content of dir/file1"),
                                file("file2", "content of dir/file2"),
                                file("file3", "content of dir/file3"),
                                symlink("some_link", "some/target")),
                            ImmutableMap.of(
                                "subdir",
                                dir(
                                    ImmutableList.of(
                                        file("file1", "content of dir/subdir/file1"),
                                        file("file2", "content of dir/subdir/file2"),
                                        file("file3", "content of dir/subdir/file3")),
                                    ImmutableMap.of(
                                        "subdir2",
                                        dir(
                                            ImmutableList.of(
                                                file(
                                                    "file1", "content of dir/subdir/subdir2/file1"),
                                                file(
                                                    "file2", "content of dir/subdir/subdir2/file2"),
                                                file(
                                                    "file3",
                                                    "content of dir/subdir/subdir2/file3")),
                                            ImmutableMap.of()),
                                        "tree_artifact",
                                        treeArtifactDirectory)))),
                        "empty_dir",
                        emptyDirectory,
                        "path",
                        dir(
                            ImmutableList.of(
                                file("ﾐ", "content of path/ﾐ"), file("🔥", "content of path/🔥")),
                            ImmutableMap.of()),
                        "srcs",
                        dir(
                            ImmutableList.of(),
                            ImmutableMap.of(
                                "system",
                                dir(
                                    ImmutableList.of(
                                        file("foo.txt", "content of srcs/system/foo.txt")),
                                    ImmutableMap.of()),
                                "system-root",
                                dir(
                                    ImmutableList.of(
                                        file("bar.txt", "content of srcs/system-root/bar.txt")),
                                    ImmutableMap.of())))))));
    var dirDirectory =
        dir(
            ImmutableList.of(
                file("file1", "content of dir/file1"),
                file("file2", "content of dir/file2"),
                file("file3", "content of dir/file3"),
                symlink("some_link", "some/target")),
            ImmutableMap.of(
                "my_tool.runfiles",
                runfilesDirectory,
                "output_dir",
                emptyDirectory,
                "subdir",
                dir(
                    ImmutableList.of(
                        file("file1", "content of dir/subdir/file1"),
                        file("file2", "content of dir/subdir/file2"),
                        file("file3", "content of dir/subdir/file3")),
                    ImmutableMap.of(
                        "subdir2",
                        dir(
                            ImmutableList.of(
                                file("file1", "content of dir/subdir/subdir2/file1"),
                                file("file2", "content of dir/subdir/subdir2/file2"),
                                file("file3", "content of dir/subdir/subdir2/file3")),
                            ImmutableMap.of()),
                        "tree_artifact",
                        treeArtifactDirectory))));
    var rootDirectory =
        dir(
            ImmutableList.of(),
            ImmutableMap.of(
                "outputs",
                dir(
                    ImmutableList.of(
                        file("root_file1", "content of root_file1"),
                        file("root_file2", "content of root_file2"),
                        file("root_file3", "content of root_file3")),
                    ImmutableMap.of(
                        "dir",
                        dirDirectory,
                        "empty_dir",
                        emptyDirectory,
                        "path",
                        dir(
                            ImmutableList.of(
                                file("ﾐ", "content of path/ﾐ"), file("🔥", "content of path/🔥")),
                            ImmutableMap.of()),
                        "srcs",
                        dir(
                            ImmutableList.of(),
                            ImmutableMap.of(
                                "system",
                                dir(
                                    ImmutableList.of(
                                        file("foo.txt", "content of srcs/system/foo.txt")),
                                    ImmutableMap.of()),
                                "system-root",
                                dir(
                                    ImmutableList.of(
                                        file("bar.txt", "content of srcs/system-root/bar.txt")),
                                    ImmutableMap.of()))))),
                "src_dir",
                dir(
                    ImmutableList.of(
                        file("file1", "content of src_dir/file1"),
                        file("file2", "content of src_dir/file2"),
                        file("file3", "content of src_dir/file3")),
                    ImmutableMap.of())));

    var expectedDigest =
        DigestUtil.fromString(
            switch (TestConstants.PRODUCT_NAME) {
              // The product name and the main workspace name differ between Bazel and Blaze,
              // both of them making their way into paths.
              case "bazel" ->
                  "ff6cfaefd3fe05996e6e06e818ff462b7e5632a730e48111a8643bbf58d6e01f/164";
              case "blaze" ->
                  "53a0d960028fceda7b7f7108721f0d5fae190710c4e78fd7385851648958f220/164";
              default ->
                  throw new IllegalArgumentException(
                      "Unknown product name " + TestConstants.PRODUCT_NAME);
            });

    assertThat(digestUtil.compute(rootDirectory)).isEqualTo(expectedDigest);

    // Verify that multiple concurrent Merkle tree builds all produce the same result and don't
    // interfere with each other.
    var exceptions = new ConcurrentLinkedDeque<Throwable>();
    try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      for (int i = 0; i < 16; i++) {
        executor.execute(
            () -> {
              try {
                assertThat(service.buildRemoteAction(spawn, context).getMerkleTree().digest())
                    .isEqualTo(expectedDigest);
              } catch (Throwable e) {
                exceptions.add(e);
              }
            });
      }
    }
    if (!exceptions.isEmpty()) {
      var combinedException = new AssertionError("Exceptions in golden test runs:");
      for (var e : exceptions) {
        combinedException.addSuppressed(e);
      }
      throw combinedException;
    }

    // Use JOL to assert on the retained size of an uploadable Merkle tree. These should use as
    // little memory as possible since they are kept in memory during the whole remote execution.
    // Memory usage isn't expected to differ by seed, so only check for one of them.
    if (seed == 1) {
      // JOL tracks objects by their native address, so run GC to minimize noise from moved objects.
      System.gc();
      // Keep building a Merkle tree and compute its retained size relative to all previous trees
      // until the size stabilizes. The goal is to compute the size of the objects that are uniquely
      // retained by the tree, as this is the effective overhead at runtime when building many trees
      // in parallel. This is more delicate than it seems:
      // 1. This has to be done in a loop since objects retain their respective Class and JOL's use
      //    of reflection mutates the various caches in the Class objects in non-deterministic ways.
      // 2. Subtracting previous trees is only correct under the assumption that the objects shared
      //    with such trees would also be retained elsewhere (e.g. Artifact objects). If MerkleTree
      //    ever uses techniques such as interning or weak caches, this strategy would have to be
      //    revisited.
      GraphLayout merkleTreeUniqueRetention;
      var previousRoots = new ArrayList<>();
      long stableRetainedSize = -1;
      while (true) {
        var merkleTree =
            service
                .buildRemoteAction(spawn, context, MerkleTreeComputer.BlobPolicy.KEEP)
                .getMerkleTree();
        assertThat(merkleTree).isInstanceOf(MerkleTree.Uploadable.class);
        merkleTreeUniqueRetention =
            GraphLayout.parseInstance(merkleTree)
                .subtract(GraphLayout.parseInstance(previousRoots));
        if (merkleTreeUniqueRetention.totalSize() == stableRetainedSize) {
          break;
        }
        stableRetainedSize = merkleTreeUniqueRetention.totalSize();
        previousRoots.add(merkleTree);
      }
      var footprintOut =
          Paths.get(System.getenv("TEST_UNDECLARED_OUTPUTS_DIR"), "merkle_tree_footprint.txt");
      Files.writeString(footprintOut, merkleTreeUniqueRetention.toFootprint());
      // Detailed footprint:
      //     COUNT       AVG       SUM   DESCRIPTION
      //        18       181      3264   [B
      //         9        32       288   b.b.r.e.v2.Digest
      //         2       112       224   [Ljava.lang.Object;
      //         9        16       144   c.g.p.ByteString$LiteralByteString
      //         1        24        24   c.g.c.c.ImmutableSortedMap
      //         2        16        32   c.g.c.c.RegularImmutableList
      //         1        32        32   c.g.d.b.l.r.m.MerkleTree$RootOnly$BlobsUploaded
      //         1        24        24   c.g.c.c.RegularImmutableSortedSet
      //         1        16        16   c.g.d.b.l.r.m.MerkleTree$Uploadable
      //        44                4048   (total)
      //
      // Ignoring objects with constant count, the footprint is made up of:
      // * the two Object arrays backing the ImmutableSortedMap that tracks a map from digest-like
      //   object to their backing blob. Assuming that most of these objects are naturally retained
      //   elsehwere, as is the case for regular files (which are represented as their
      //   FileArtifactValue mapping to their Artifact), this representation is already optimal at
      //   8 bytes per blob.
      // * the Digest objects for non-regular file blobs, in particular Directory protos. These
      //   could be represented more efficiently by storing their raw hash bytes and the size in a
      //   a flat byte array, but savings aren't expected to be significant.
      // * most importantly, the serialized Directory protos, which contain inlined Digest protos
      //   as well as filenames for all files. This is where the largest gains can be made by
      //   introducing a custom representation that is serialized on demand when actually uploading
      //   to the remote. Such a representation could consist of a flat Object array containing
      //   FileArtifactValues (to replace Digest protos), Artifacts (to retrieve the
      //   basename for file nodes), and Integers (referencing intermediate segments of Artifact
      //   exec paths for most directory nodes).
      // TODO: Get this number down.
      // NOTE: Don't just increase this number if the test fails, it directly corresponds to the
      // memory usage of Bazel's (but not Blaze's) remote execution implementation.
      assertThat(stableRetainedSize).isEqualTo(4048);
    }
  }

  private FileNode file(String name, String content) {
    return FileNode.newBuilder()
        .setName(name)
        .setDigest(digestUtil.computeAsUtf8(content))
        .setIsExecutable(true)
        .build();
  }

  private SymlinkNode symlink(String name, String target) {
    return SymlinkNode.newBuilder().setName(name).setTarget(target).build();
  }

  private Directory dir(
      ImmutableList<Message> filesAndSymlinks, ImmutableMap<String, Directory> dirs) {
    var builder = Directory.newBuilder();
    for (var entry : filesAndSymlinks) {
      switch (entry) {
        case FileNode fileNode -> builder.addFiles(fileNode);
        case SymlinkNode symlinkNode -> builder.addSymlinks(symlinkNode);
        default ->
            throw new IllegalArgumentException("Unsupported entry type: " + entry.getClass());
      }
    }
    dirs.forEach(
        (name, dir) ->
            builder.addDirectories(
                DirectoryNode.newBuilder().setName(name).setDigest(digestUtil.compute(dir))));
    return builder.build();
  }

  @Test
  public void downloadOutputs_executableBitIgnored() throws Exception {
    // Test that executable bit of downloaded output files are ignored since it will be chmod 555
    // after action execution.

    // arrange
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    Digest barDigest = cache.addContents(remoteActionExecutionContext, "bar-contents");
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("bar")
                            .setDigest(barDigest)
                            .setIsExecutable(true)))
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFilesBuilder().setPath("outputs/foo").setDigest(fooDigest);
    builder.addOutputDirectoriesBuilder().setPath("outputs/dir").setTreeDigest(treeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(execRoot.getRelative("outputs/foo").isExecutable()).isFalse();
    assertThat(execRoot.getRelative("outputs/dir/bar").isExecutable()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputFiles() throws Exception {
    // arrange
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(d1))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(readContent(execRoot.getRelative("outputs/file1"), UTF_8)).isEqualTo("content1");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectories() throws Exception {
    // Test that downloading an output directory works.

    // arrange
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    Digest barDigest = cache.addContents(remoteActionExecutionContext, "bar-contents");
    Directory subdir =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder().setName("bar").setDigest(barDigest).setIsExecutable(true))
            .build();
    Digest subdirDigest = digestUtil.compute(subdir);
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("foo")
                            .setDigest(fooDigest)
                            .setIsExecutable(true))
                    .addDirectories(
                        DirectoryNode.newBuilder().setName("subdir").setDigest(subdirDigest)))
            .addChildren(subdir)
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/a/dir").setTreeDigest(treeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/a/dir/foo")))
        .isEqualTo(toBinaryDigest(fooDigest));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/a/dir/subdir/bar")))
        .isEqualTo(toBinaryDigest(barDigest));
    assertThat(readContent(execRoot.getRelative("outputs/a/dir/foo"), UTF_8))
        .isEqualTo("foo-contents");
    assertThat(readContent(execRoot.getRelative("outputs/a/dir/subdir/bar"), UTF_8))
        .isEqualTo("bar-contents");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_emptyOutputDirectories_works() throws Exception {
    // Test that downloading an empty output directory works.

    // arrange
    Tree barTreeMessage = Tree.newBuilder().setRoot(Directory.getDefaultInstance()).build();
    // Don't add barTreeMessage to the cache, the Tree proto for an empty output directory is
    // recognized by its digest.
    Digest barTreeDigest = digestUtil.compute(barTreeMessage);
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/a/bar").setTreeDigest(barTreeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(execRoot.getRelative("outputs/a/bar").isDirectory()).isTrue();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_nestedOutputDirectories_works() throws Exception {
    // Test that downloading a nested output directory works.

    // arrange
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    Digest quxDigest = cache.addContents(remoteActionExecutionContext, "qux-contents");
    Directory wobbleDirMessage =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder().setName("qux").setDigest(quxDigest).setIsExecutable(true))
            .build();
    Digest wobbleDirDigest =
        cache.addContents(remoteActionExecutionContext, wobbleDirMessage.toByteArray());
    Tree barTreeMessage =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("qux")
                            .setDigest(quxDigest)
                            .setIsExecutable(true))
                    .addDirectories(
                        DirectoryNode.newBuilder().setName("wobble").setDigest(wobbleDirDigest)))
            .addChildren(wobbleDirMessage)
            .build();
    Digest barTreeDigest =
        cache.addContents(remoteActionExecutionContext, barTreeMessage.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFilesBuilder().setPath("outputs/a/foo").setDigest(fooDigest);
    builder.addOutputDirectoriesBuilder().setPath("outputs/a/bar").setTreeDigest(barTreeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(readContent(execRoot.getRelative("outputs/a/foo"), UTF_8)).isEqualTo("foo-contents");
    assertThat(readContent(execRoot.getRelative("outputs/a/bar/wobble/qux"), UTF_8))
        .isEqualTo("qux-contents");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectoriesWithNestedFile_works() throws Exception {
    // Test that downloading an output directory containing a named output file works.

    // arrange
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    Digest barDigest = cache.addContents(remoteActionExecutionContext, "bar-contents");
    Tree subdirTreeMessage =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("foo")
                            .setDigest(fooDigest)
                            .setIsExecutable(true))
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("bar")
                            .setDigest(barDigest)
                            .setIsExecutable(true)))
            .build();
    Digest subdirTreeDigest =
        cache.addContents(remoteActionExecutionContext, subdirTreeMessage.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFilesBuilder().setPath("outputs/subdir/foo").setDigest(fooDigest);
    builder.addOutputDirectoriesBuilder().setPath("outputs/subdir").setTreeDigest(subdirTreeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(readContent(execRoot.getRelative("outputs/subdir/foo"), UTF_8))
        .isEqualTo("foo-contents");
    assertThat(readContent(execRoot.getRelative("outputs/subdir/bar"), UTF_8))
        .isEqualTo("bar-contents");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectoriesWithSameHash_works() throws Exception {
    // Test that downloading an output directory works when two Directory
    // protos have the same hash i.e. because they have the same name and contents or are empty.

    /*
     * /bar/foo/file
     * /foo/file
     */

    // arrange
    Digest fileDigest = cache.addContents(remoteActionExecutionContext, "file");
    FileNode file =
        FileNode.newBuilder().setName("file").setDigest(fileDigest).setIsExecutable(true).build();
    Directory fooDir = Directory.newBuilder().addFiles(file).build();
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, fooDir.toByteArray());
    DirectoryNode fooDirNode =
        DirectoryNode.newBuilder().setName("foo").setDigest(fooDigest).build();
    Directory barDir = Directory.newBuilder().addDirectories(fooDirNode).build();
    Digest barDigest = cache.addContents(remoteActionExecutionContext, barDir.toByteArray());
    DirectoryNode barDirNode =
        DirectoryNode.newBuilder().setName("bar").setDigest(barDigest).build();
    Directory rootDir =
        Directory.newBuilder().addDirectories(fooDirNode).addDirectories(barDirNode).build();
    Tree tree =
        Tree.newBuilder()
            .setRoot(rootDir)
            .addChildren(barDir)
            .addChildren(fooDir)
            .addChildren(fooDir)
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/a").setTreeDigest(treeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(readContent(execRoot.getRelative("outputs/a/bar/foo/file"), UTF_8))
        .isEqualTo("file");
    assertThat(readContent(execRoot.getRelative("outputs/a/foo/file"), UTF_8)).isEqualTo("file");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectoriesWithUnicodeFilenames_works() throws Exception {
    // arrange
    String unicodeFilename = "Iñtërnâtiônàlizætiøn＊";
    String internalPath = unicodeToInternal("outputs/dir/" + unicodeFilename);
    Digest internationalizationDigest = cache.addContents(remoteActionExecutionContext, "hello");
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName(unicodeFilename)
                            .setDigest(internationalizationDigest))
                    .addSymlinks(SymlinkNode.newBuilder().setName("東京都").setTarget("京都市")))
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/dir").setTreeDigest(treeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = spy(newSpawnExecutionContext(spawn));
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(readContent(execRoot.getRelative(internalPath), UTF_8)).isEqualTo("hello");
    verify(context)
        .report(SpawnProgressEvent.create(internalPath, "Downloading " + internalPath, false));
    assertThat(execRoot.getRelative(unicodeToInternal("outputs/dir/東京都")).readSymbolicLink())
        .isEqualTo(PathFragment.create(unicodeToInternal("京都市")));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_relativeFileSymlink_success() throws Exception {
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFileSymlinksBuilder().setPath("outputs/a/b/link").setTarget("../../foo");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);

    // Doesn't check for dangling links, hence download succeeds.
    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/a/b/link");
    assertThat(path.isSymbolicLink()).isTrue();
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("../../foo"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_relativeDirectorySymlink_success() throws Exception {
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectorySymlinksBuilder().setPath("outputs/a/b/link").setTarget("foo");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // Doesn't check for dangling links, hence download succeeds.
    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/a/b/link");
    assertThat(path.isSymbolicLink()).isTrue();
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("foo"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_relativeOutputSymlinks_success() throws Exception {
    // Test that download outputs works when the action result only contains output_symlinks
    // and not output_file_symlinks or output_directory_symlinks, which are deprecated.
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputSymlinksBuilder().setPath("outputs/a/b/link").setTarget("../../foo");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // Doesn't check for dangling links, hence download succeeds.
    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/a/b/link");
    assertThat(path.isSymbolicLink()).isTrue();
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("../../foo"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputSymlinkEscapingExecRoot_isRejected() throws Exception {
    // An output symlink whose resolved local path is outside the exec root must be rejected,
    // mirroring
    // the containment enforced for output files (file.path.relativeTo(execRoot) throws in
    // downloadOutputs). The escaping symlink is present only in the result passed to
    // downloadOutputs;
    // building the spawn from it would otherwise attempt to create a test artifact for the escaping
    // path.
    Spawn spawn =
        newSpawnFromResult(
            RemoteActionResult.createFromCache(
                CachedActionResult.remote(ActionResult.getDefaultInstance())));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    ActionResult.Builder poisoned = ActionResult.newBuilder();
    poisoned.addOutputSymlinksBuilder().setPath("outputs/../../../escape/link").setTarget("foo");
    RemoteActionResult poisonedResult =
        RemoteActionResult.createFromCache(CachedActionResult.remote(poisoned.build()));

    assertThrows(IOException.class, () -> service.downloadOutputs(action, poisonedResult));
  }

  @Test
  public void downloadOutputs_outputSymlinksCompatibility_success() throws Exception {
    // Test that download outputs works when the action result contains both output_symlinks
    // and output_file_symlinks (or output_directory_symlinks).
    //
    // Remote Execution Server may set both fields to ensure backward compatibility with
    // clients that don't support output_symlinks.
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFileSymlinksBuilder().setPath("outputs/a/b/link").setTarget("foo");
    builder.addOutputSymlinksBuilder().setPath("outputs/a/b/link").setTarget("foo");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // Doesn't check for dangling links, hence download succeeds.
    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/a/b/link");
    assertThat(path.isSymbolicLink()).isTrue();
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("foo"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_symlinksInDirectory_success() throws Exception {
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addSymlinks(SymlinkNode.newBuilder().setName("rel").setTarget("foo"))
                    .addSymlinks(SymlinkNode.newBuilder().setName("abs").setTarget("/bar")))
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/dir").setTreeDigest(treeDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // Doesn't check for dangling links, hence download succeeds.
    service.downloadOutputs(action, result);

    Path relPath = execRoot.getRelative("outputs/dir/rel");
    assertThat(relPath.isSymbolicLink()).isTrue();
    assertThat(relPath.readSymbolicLink()).isEqualTo(PathFragment.create("foo"));
    Path absPath = execRoot.getRelative("outputs/dir/abs");
    assertThat(absPath.isSymbolicLink()).isTrue();
    assertThat(absPath.readSymbolicLink()).isEqualTo(PathFragment.create("/bar"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_absoluteFileSymlink_success() throws Exception {
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFileSymlinksBuilder().setPath("outputs/foo").setTarget("/abs/link");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/foo");
    assertThat(path.isSymbolicLink()).isTrue();
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("/abs/link"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_absoluteDirectorySymlink_success() throws Exception {
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectorySymlinksBuilder().setPath("outputs/foo").setTarget("/abs/link");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    service.downloadOutputs(action, result);

    Path path = execRoot.getRelative("outputs/foo");
    assertThat(path.readSymbolicLink()).isEqualTo(PathFragment.create("/abs/link"));
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_symlinkCollision_error() throws Exception {
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectorySymlinksBuilder().setPath("outputs/foo").setTarget("foo1");
    builder.addOutputSymlinksBuilder().setPath("outputs/foo").setTarget("foo2");
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn =
        new SpawnBuilder("dummy")
            .withOutput(
                ActionsTestUtil.createArtifactWithRootRelativePath(
                    artifactRoot, PathFragment.create("foo")))
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    IOException expected =
        assertThrows(IOException.class, () -> service.downloadOutputs(action, result));

    assertThat(expected.getSuppressed()).isEmpty();
    assertThat(expected).hasMessageThat().contains("Symlink path collision");
    assertThat(expected).hasMessageThat().contains("outputs/foo");
    assertThat(expected).hasMessageThat().contains("foo1");
    assertThat(expected).hasMessageThat().contains("foo2");
  }

  @Test
  public void downloadOutputs_onActionFailure_downloadEverything() throws Exception {
    // Test that all outputs are downloaded for a failed action, even if the outputs mode says
    // otherwise.

    // arrange
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    Digest barDigest = cache.addContents(remoteActionExecutionContext, "bar-contents");
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("bar")
                            .setDigest(barDigest)
                            .setIsExecutable(true)))
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFilesBuilder().setPath("outputs/foo").setDigest(fooDigest);
    builder.addOutputDirectoriesBuilder().setPath("outputs/dir").setTreeDigest(treeDigest);
    builder.setExitCode(1);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    service.downloadOutputs(action, result);

    // assert
    assertThat(readContent(execRoot.getRelative("outputs/foo"), UTF_8)).isEqualTo("foo-contents");
    assertThat(readContent(execRoot.getRelative("outputs/dir/bar"), UTF_8))
        .isEqualTo("bar-contents");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_onDownloadFailure_maintainDirectories() throws Exception {
    // Test that output directories created prior to spawn execution are not deleted on failure.
    Digest treeFileDigest =
        cache.addException("outputs/outputdir/outputfile", new IOException("download failed"));
    Tree tree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("outputfile")
                            .setDigest(treeFileDigest)
                            .setIsExecutable(true)))
            .build();
    Digest treeDigest = cache.addContents(remoteActionExecutionContext, tree.toByteArray());
    Digest otherFileDigest =
        cache.addException("outputs/otherdir/otherfile", new IOException("download failed"));
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputDirectoriesBuilder().setPath("outputs/outputdir").setTreeDigest(treeDigest);
    builder.addOutputFiles(
        OutputFile.newBuilder().setPath("outputs/otherdir/otherfile").setDigest(otherFileDigest));
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    assertThat(cache.getNumFailedDownloads()).isEqualTo(2);
    assertThat(execRoot.getRelative("outputs/outputdir").exists()).isTrue();
    assertThat(execRoot.getRelative("outputs/outputdir/outputfile").exists()).isFalse();
    assertThat(execRoot.getRelative("outputs/otherdir").exists()).isTrue();
    assertThat(execRoot.getRelative("outputs/otherdir/otherfile").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isFalse();
  }

  @Test
  public void downloadOutputs_onError_waitForRemainingDownloadsToComplete() throws Exception {
    // If one or more downloads of output files / directories fail then the code should
    // wait for all downloads to have been completed before it tries to clean up partially
    // downloaded files.
    Digest digest1 = cache.addContents(remoteActionExecutionContext, "file1");
    Digest digest2 = cache.addException("file2", new IOException("download failed"));
    Digest digest3 = cache.addContents(remoteActionExecutionContext, "file3");
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(digest1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(digest2))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file3").setDigest(digest3))
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    BulkTransferException downloadException =
        assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    assertThat(downloadException.getSuppressed()).hasLength(1);
    assertThat(cache.getNumSuccessfulDownloads()).isEqualTo(2);
    assertThat(cache.getNumFailedDownloads()).isEqualTo(1);
    assertThat(downloadException.getSuppressed()[0]).isInstanceOf(IOException.class);
    IOException e = (IOException) downloadException.getSuppressed()[0];
    assertThat(Throwables.getRootCause(e)).hasMessageThat().isEqualTo("download failed");
    assertThat(context.isLockOutputFilesCalled()).isFalse();
  }

  @Test
  public void downloadOutputs_withMultipleErrors_addsThemAsSuppressed() throws Exception {
    Digest digest1 = cache.addContents(remoteActionExecutionContext, "file1");
    Digest digest2 = cache.addException("file2", new IOException("file2 failed"));
    Digest digest3 = cache.addException("file3", new IOException("file3 failed"));
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(digest1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(digest2))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file3").setDigest(digest3))
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    BulkTransferException e =
        assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    assertThat(e.getSuppressed()).hasLength(2);
    assertThat(e.getSuppressed()[0]).isInstanceOf(IOException.class);
    assertThat(e.getSuppressed()[0]).hasMessageThat().isAnyOf("file2 failed", "file3 failed");
    assertThat(e.getSuppressed()[1]).isInstanceOf(IOException.class);
    assertThat(e.getSuppressed()[1]).hasMessageThat().isAnyOf("file2 failed", "file3 failed");
  }

  @Test
  public void downloadOutputs_withDuplicateIOErrors_doesNotSuppress() throws Exception {
    Digest digest1 = cache.addContents(remoteActionExecutionContext, "file1");
    IOException reusedException = new IOException("reused io exception");
    Digest digest2 = cache.addException("file2", reusedException);
    Digest digest3 = cache.addException("file3", reusedException);
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(digest1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(digest2))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file3").setDigest(digest3))
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    BulkTransferException downloadException =
        assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    for (Throwable t : downloadException.getSuppressed()) {
      assertThat(t).isInstanceOf(IOException.class);
      IOException e = (IOException) t;
      assertThat(Throwables.getRootCause(e)).hasMessageThat().isEqualTo("reused io exception");
    }
  }

  @Test
  public void downloadOutputs_withDuplicateInterruptions_doesNotSuppress() throws Exception {
    Digest digest1 = cache.addContents(remoteActionExecutionContext, "file1");
    InterruptedException reusedInterruption = new InterruptedException("reused interruption");
    Digest digest2 = cache.addException("file2", reusedInterruption);
    Digest digest3 = cache.addException("file3", reusedInterruption);
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(digest1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(digest2))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file3").setDigest(digest3))
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    InterruptedException e =
        assertThrows(InterruptedException.class, () -> service.downloadOutputs(action, result));

    assertThat(e.getSuppressed()).isEmpty();
    assertThat(Throwables.getRootCause(e)).hasMessageThat().isEqualTo("reused interruption");
  }

  @Test
  public void downloadOutputs_withStdoutStderrOnSuccess_writable() throws Exception {
    // Tests that fetching stdout/stderr as a digest works and that OutErr is still
    // writable afterwards.
    FileOutErr childOutErr = outErr.childOutErr();
    FileOutErr spyOutErr = spy(outErr);
    FileOutErr spyChildOutErr = spy(childOutErr);
    when(spyOutErr.childOutErr()).thenReturn(spyChildOutErr);
    Digest digestStdout = cache.addContents(remoteActionExecutionContext, "stdout");
    Digest digestStderr = cache.addContents(remoteActionExecutionContext, "stderr");
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .setStdoutDigest(digestStdout)
            .setStderrDigest(digestStderr)
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn, spyOutErr);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    service.downloadOutputs(action, result);

    verify(spyOutErr, times(2)).childOutErr();
    verify(spyChildOutErr).clearOut();
    verify(spyChildOutErr).clearErr();
    assertThat(outErr.getOutputPath().exists()).isTrue();
    assertThat(outErr.getErrorPath().exists()).isTrue();
    try {
      outErr.getOutputStream().write(0);
      outErr.getErrorStream().write(0);
    } catch (IOException err) {
      throw new AssertionError("outErr should still be writable after download finished.", err);
    }
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_withStdoutStderrOnFailure_writableAndEmpty() throws Exception {
    // Test that when downloading stdout/stderr fails the OutErr is still writable
    // and empty.
    FileOutErr childOutErr = outErr.childOutErr();
    FileOutErr spyOutErr = spy(outErr);
    FileOutErr spyChildOutErr = spy(childOutErr);
    when(spyOutErr.childOutErr()).thenReturn(spyChildOutErr);
    // Don't add stdout/stderr as a known blob to the remote cache so that downloading it will fail
    Digest digestStdout = digestUtil.computeAsUtf8("stdout");
    Digest digestStderr = digestUtil.computeAsUtf8("stderr");
    ActionResult actionResult =
        ActionResult.newBuilder()
            .setExitCode(0)
            .setStdoutDigest(digestStdout)
            .setStderrDigest(digestStderr)
            .build();
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn, spyOutErr);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    verify(spyOutErr, times(2)).childOutErr();
    verify(spyChildOutErr).clearOut();
    verify(spyChildOutErr).clearErr();
    assertThat(outErr.getOutputPath().exists()).isFalse();
    assertThat(outErr.getErrorPath().exists()).isFalse();
    try {
      outErr.getOutputStream().write(0);
      outErr.getErrorStream().write(0);
    } catch (IOException err) {
      throw new AssertionError("outErr should still be writable after download failed.", err);
    }
    assertThat(context.isLockOutputFilesCalled()).isFalse();
  }

  @Test
  public void downloadOutputs_stdoutOutput_downloadedAsOutputFile() throws Exception {
    // arrange
    Digest dOut = cache.addContents(remoteActionExecutionContext, "hello stdout");
    ActionResult r = ActionResult.newBuilder().setExitCode(0).setStdoutDigest(dOut).build();
    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Path path = execRoot.getRelative("outputs/stdout.txt");
    Artifact stdoutArtifact = ActionsTestUtil.createArtifact(artifactRoot, path);
    Spawn spawn =
        withStdout(newSpawn(ImmutableMap.of(), ImmutableSet.of(stdoutArtifact)), stdoutArtifact);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    // act
    service.downloadOutputs(action, result);

    // assert: the captured stdout is materialized as the output file instead of being reported
    // as regular action stdout.
    assertThat(readContent(path, UTF_8)).isEqualTo("hello stdout");
    assertThat(outErr.getOutputPath().exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputNameClashesWithTempName_success() throws Exception {
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/foo.tmp").setDigest(d1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/foo").setDigest(d2))
            .build();
    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(ArgumentMatchers.<PathFragment>any(), any()))
        .thenReturn(true);

    service.downloadOutputs(action, result);

    assertThat(readContent(execRoot.getRelative("outputs/foo.tmp"), UTF_8)).isEqualTo("content1");
    assertThat(readContent(execRoot.getRelative("outputs/foo"), UTF_8)).isEqualTo("content2");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputFiles_partialDownload() throws Exception {
    // arrange
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(d1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(d2))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(
            PathFragment.create("outputs/file1"), /* treeRootExecPath= */ null))
        .thenReturn(true);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file2")))
        .isEqualTo(toBinaryDigest(d2));
    assertThat(execRoot.getRelative("outputs/file1").exists()).isTrue();
    assertThat(execRoot.getRelative("outputs/file2").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputFiles_noDownload() throws Exception {
    // arrange
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(d1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(d2))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file2")))
        .isEqualTo(toBinaryDigest(d2));
    assertThat(execRoot.getRelative("outputs/file1").exists()).isFalse();
    assertThat(execRoot.getRelative("outputs/file2").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectories_partialDownload() throws Exception {
    // arrange

    // Output Directory:
    // dir/file1
    // dir/a/file2
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    FileNode file1 =
        FileNode.newBuilder().setName("file1").setDigest(d1).setIsExecutable(true).build();
    FileNode file2 =
        FileNode.newBuilder().setName("file2").setDigest(d2).setIsExecutable(true).build();
    Directory a = Directory.newBuilder().addFiles(file2).build();
    Digest da = cache.addContents(remoteActionExecutionContext, a);
    Directory root =
        Directory.newBuilder()
            .addFiles(file1)
            .addDirectories(DirectoryNode.newBuilder().setName("a").setDigest(da))
            .build();
    Tree t = Tree.newBuilder().setRoot(root).addChildren(a).build();
    Digest dt = cache.addContents(remoteActionExecutionContext, t);
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputDirectories(
                OutputDirectory.newBuilder().setPath("outputs/dir").setTreeDigest(dt))
            .build();
    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(
            PathFragment.create("outputs/dir/file1"), PathFragment.create("outputs/dir")))
        .thenReturn(true);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/dir/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/dir/a/file2")))
        .isEqualTo(toBinaryDigest(d2));
    assertThat(execRoot.getRelative("outputs/dir/file1").exists()).isTrue();
    assertThat(execRoot.getRelative("outputs/dir/a").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectories_noDownload() throws Exception {
    // arrange

    // Output Directory:
    // dir/file1
    // dir/a/file2
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    FileNode file1 =
        FileNode.newBuilder().setName("file1").setDigest(d1).setIsExecutable(true).build();
    FileNode file2 =
        FileNode.newBuilder().setName("file2").setDigest(d2).setIsExecutable(true).build();
    Directory a = Directory.newBuilder().addFiles(file2).build();
    Digest da = cache.addContents(remoteActionExecutionContext, a);
    Directory root =
        Directory.newBuilder()
            .addFiles(file1)
            .addDirectories(DirectoryNode.newBuilder().setName("a").setDigest(da))
            .build();
    Tree t = Tree.newBuilder().setRoot(root).addChildren(a).build();
    Digest dt = cache.addContents(remoteActionExecutionContext, t);
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputDirectories(
                OutputDirectory.newBuilder().setPath("outputs/dir").setTreeDigest(dt))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/dir/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/dir/a/file2")))
        .isEqualTo(toBinaryDigest(d2));
    assertThat(execRoot.getRelative("outputs/dir/file1").exists()).isFalse();
    assertThat(execRoot.getRelative("outputs/dir/a").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_outputDirectories_doNotDownload_failProperly() throws Exception {
    // Test that we properly fail when downloading the metadata of an output
    // directory fails

    // arrange

    // Output Directory:
    // dir/file1
    // dir/a/file2
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    FileNode file1 =
        FileNode.newBuilder().setName("file1").setDigest(d1).setIsExecutable(true).build();
    FileNode file2 =
        FileNode.newBuilder().setName("file2").setDigest(d2).setIsExecutable(true).build();
    Directory a = Directory.newBuilder().addFiles(file2).build();
    Digest da = cache.addContents(remoteActionExecutionContext, a);
    Directory root =
        Directory.newBuilder()
            .addFiles(file1)
            .addDirectories(DirectoryNode.newBuilder().setName("a").setDigest(da))
            .build();
    Tree t = Tree.newBuilder().setRoot(root).addChildren(a).build();
    // Downloading the tree will fail
    IOException downloadTreeException = new IOException("entry not found");
    Digest dt = cache.addException(t, downloadTreeException);
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputDirectories(
                OutputDirectory.newBuilder().setPath("outputs/dir").setTreeDigest(dt))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    BulkTransferException e =
        assertThrows(BulkTransferException.class, () -> service.downloadOutputs(action, result));

    // assert
    assertThat(e.getSuppressed()).hasLength(1);
    assertThat(e.getSuppressed()[0]).isEqualTo(downloadTreeException);
    assertThat(context.isLockOutputFilesCalled()).isFalse();
  }

  @Test
  public void downloadOutputs_nonInlinedStdoutAndStderr_alwaysDownload() throws Exception {
    // arrange
    Digest dOut = cache.addContents(remoteActionExecutionContext, "stdout");
    Digest dErr = cache.addContents(remoteActionExecutionContext, "stderr");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .setStdoutDigest(dOut)
            .setStderrDigest(dErr)
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(outErr.getOutputPathFragment())).isEqualTo(toBinaryDigest(dOut));
    assertThat(actionFs.getDigest(outErr.getErrorPathFragment())).isEqualTo(toBinaryDigest(dErr));
    assertThat(outErr.outAsLatin1()).isEqualTo("stdout");
    assertThat(outErr.errAsLatin1()).isEqualTo("stderr");
    Path outputBase = checkNotNull(artifactRoot.getRoot().asPath());
    assertThat(outputBase.readdir(Symlinks.NOFOLLOW)).isEmpty();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_inlinedStdoutAndStderr_alwaysDownload() throws Exception {
    // arrange
    Digest dOut = digestUtil.compute("stdout".getBytes(UTF_8));
    Digest dErr = digestUtil.compute("stderr".getBytes(UTF_8));
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .setStdoutRaw(ByteString.copyFromUtf8("stdout"))
            .setStderrRaw(ByteString.copyFromUtf8("stderr"))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Spawn spawn = newSpawnFromResult(result);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(outErr.getOutputPathFragment())).isEqualTo(toBinaryDigest(dOut));
    assertThat(actionFs.getDigest(outErr.getErrorPathFragment())).isEqualTo(toBinaryDigest(dErr));
    assertThat(inMemoryOutput).isNull();
    assertThat(outErr.outAsLatin1()).isEqualTo("stdout");
    assertThat(outErr.errAsLatin1()).isEqualTo("stderr");
    Path outputBase = checkNotNull(artifactRoot.getRoot().asPath());
    assertThat(outputBase.readdir(Symlinks.NOFOLLOW)).isEmpty();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_inMemoryOutput_doNotDownload() throws Exception {
    // Test that downloading an in memory output works

    // arrange
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file1").setDigest(d1))
            .addOutputFiles(OutputFile.newBuilder().setPath("outputs/file2").setDigest(d2))
            .build();

    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    // a1 should be provided as an InMemoryOutput
    PathFragment inMemoryOutputPathFragment = PathFragment.create("outputs/file1");
    Spawn spawn = newSpawnFromResultWithInMemoryOutput(result, inMemoryOutputPathFragment);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNotNull();
    ByteString expectedContents = ByteString.copyFrom("content1", UTF_8);
    assertThat(inMemoryOutput.getContents()).isEqualTo(expectedContents);
    assertThat(inMemoryOutput.getOutput())
        .isEqualTo(ActionsTestUtil.createArtifact(artifactRoot, "file1"));
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file1")))
        .isEqualTo(toBinaryDigest(d1));
    assertThat(actionFs.getDigest(execRoot.asFragment().getRelative("outputs/file2")))
        .isEqualTo(toBinaryDigest(d2));
    assertThat(execRoot.getRelative("outputs/file1").exists()).isFalse();
    assertThat(execRoot.getRelative("outputs/file2").exists()).isFalse();
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void downloadOutputs_missingInMemoryOutput_returnsNull() throws Exception {
    // Test that downloadOutputs returns null if a declared in-memory output is missing from action
    // result.

    // arrange
    ActionResult r = ActionResult.newBuilder().setExitCode(0).build();
    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    Artifact a1 = ActionsTestUtil.createArtifact(artifactRoot, "file1");
    // set file1 as declared output but not mandatory output
    Spawn spawn =
        new SimpleSpawn(
            new FakeOwner("foo", "bar", "//dummy:label"),
            /* arguments= */ ImmutableList.of(),
            /* environment= */ ImmutableMap.of(),
            /* executionInfo= */ ImmutableMap.of(REMOTE_EXECUTION_INLINE_OUTPUTS, "outputs/file1"),
            SpawnInputs.empty(),
            /* tools= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            /* outputs= */ ImmutableSet.of(a1),
            /* mandatoryOutputs= */ ImmutableSet.of(),
            ResourceSet.ZERO);

    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    // act
    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    // assert
    assertThat(inMemoryOutput).isNull();
    // The in memory file metadata also should not have been injected.
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.exists(execRoot.asFragment().getRelative(a1.getExecPath()))).isFalse();
  }

  @Test
  public void downloadOutputs_missingMandatoryOutputs_reportError() throws Exception {
    // Test that an AC which misses mandatory outputs is correctly ignored.
    Digest fooDigest = cache.addContents(remoteActionExecutionContext, "foo-contents");
    ActionResult.Builder builder = ActionResult.newBuilder();
    builder.addOutputFilesBuilder().setPath("outputs/foo").setDigest(fooDigest);
    RemoteActionResult result =
        RemoteActionResult.createFromCache(CachedActionResult.remote(builder.build()));
    ImmutableSet.Builder<Artifact> outputs = ImmutableSet.builder();
    ImmutableList<String> expectedOutputFiles = ImmutableList.of("outputs/foo", "outputs/bar");
    for (String outputFile : expectedOutputFiles) {
      Path path = remotePathResolver.outputPathToLocalPath(unicodeToInternal(outputFile));
      Artifact output = ActionsTestUtil.createArtifact(artifactRoot, path);
      outputs.add(output);
    }
    Spawn spawn = newSpawn(ImmutableMap.of(), outputs.build());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    createOutputDirectories(spawn);

    IOException error =
        assertThrows(IOException.class, () -> service.downloadOutputs(action, result));

    assertThat(error).hasMessageThat().containsMatch("mandatory output .+ was not created");
  }

  @Test
  public void downloadOutputs_pathUnmapped() throws Exception {
    // Test that the output of a remote action with path mapping applied is downloaded into the
    // correct unmapped local path.
    Digest d1 = cache.addContents(remoteActionExecutionContext, "content1");
    Digest d2 = cache.addContents(remoteActionExecutionContext, "content2");
    Artifact output1 = ActionsTestUtil.createArtifact(artifactRoot, "bin/config/dir/output1");
    Artifact output2 = ActionsTestUtil.createArtifact(artifactRoot, "bin/other_dir/output2");
    ActionResult r =
        ActionResult.newBuilder()
            .setExitCode(0)
            // The action result includes the mapped paths.
            .addOutputFiles(
                OutputFile.newBuilder().setPath("outputs/bin/dir/output1").setDigest(d1))
            .addOutputFiles(
                OutputFile.newBuilder().setPath("outputs/bin/other_dir/output2").setDigest(d2))
            .build();
    PathMapper pathMapper =
        execPath -> PathFragment.create(execPath.getPathString().replaceAll("config/", ""));
    Spawn spawn =
        new SpawnBuilder("unused")
            .withOutput(output1)
            .withOutput(output2)
            .setPathMapper(pathMapper)
            .build();
    RemoteActionResult result = RemoteActionResult.createFromCache(CachedActionResult.remote(r));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    when(remoteOutputChecker.shouldDownloadOutput(
            output1.getExecPath(), /* treeRootExecPath= */ null))
        .thenReturn(true);
    when(remoteOutputChecker.shouldDownloadOutput(
            output2.getExecPath(), /* treeRootExecPath= */ null))
        .thenReturn(true);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);

    InMemoryOutput inMemoryOutput = service.downloadOutputs(action, result);

    assertThat(inMemoryOutput).isNull();
    RemoteActionFileSystem actionFs = context.getActionFileSystem();
    assertThat(actionFs.getDigest(output1.getPath().asFragment())).isEqualTo(toBinaryDigest(d1));
    assertThat(readContent(output1.getPath(), UTF_8)).isEqualTo("content1");
    assertThat(actionFs.getDigest(output2.getPath().asFragment())).isEqualTo(toBinaryDigest(d2));
    assertThat(readContent(output2.getPath(), UTF_8)).isEqualTo("content2");
    assertThat(context.isLockOutputFilesCalled()).isTrue();
  }

  @Test
  public void uploadOutputs_uploadDirectory_works() throws Exception {
    // Test that uploading a directory works.

    // arrange
    Digest fooDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("outputs/a/foo"), "xyz");
    Digest quxDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("outputs/bar/qux"), "abc");
    Digest barDigest =
        fakeFileCache.createScratchInputDirectory(
            ActionInputHelper.fromPath("outputs/bar"),
            Tree.newBuilder()
                .setRoot(
                    Directory.newBuilder()
                        .addFiles(
                            FileNode.newBuilder()
                                .setName("qux")
                                .setDigest(quxDigest)
                                .setIsExecutable(true)
                                .build())
                        .build())
                .build());
    Path fooFile = execRoot.getRelative("outputs/a/foo");
    Path quxFile = execRoot.getRelative("outputs/bar/qux");
    quxFile.setExecutable(true);
    Path barDir = execRoot.getRelative("outputs/bar");
    Artifact outputFile = ActionsTestUtil.createArtifact(artifactRoot, fooFile);
    Artifact outputDirectory =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, barDir.relativeTo(execRoot));
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputFile, outputDirectory));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    UploadManifest manifest = service.buildUploadManifest(action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputFilesBuilder()
        .setPath("outputs/a/foo")
        .setDigest(fooDigest)
        .setIsExecutable(true);
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("outputs/bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(manifest.getActionResult()).isEqualTo(expectedResult.build());

    ImmutableList<Digest> toQuery = ImmutableList.of(fooDigest, quxDigest, barDigest);
    assertThat(getFromFuture(cache.findMissingDigests(remoteActionExecutionContext, toQuery)))
        .isEmpty();
  }

  @Test
  public void uploadOutputs_uploadEmptyDirectory_works() throws Exception {
    // Test that uploading an empty directory works.

    // arrange
    Digest barDigest =
        fakeFileCache.createScratchInputDirectory(
            ActionInputHelper.fromPath("outputs/bar"),
            Tree.newBuilder().setRoot(Directory.getDefaultInstance()).build());
    Path barDir = execRoot.getRelative("outputs/bar");
    Artifact outputDirectory =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, barDir.relativeTo(execRoot));
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputDirectory));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    UploadManifest manifest = service.buildUploadManifest(action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("outputs/bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(manifest.getActionResult()).isEqualTo(expectedResult.build());
    assertThat(
            getFromFuture(
                cache.findMissingDigests(
                    remoteActionExecutionContext, ImmutableList.of(barDigest))))
        .isEmpty();
  }

  @Test
  public void uploadOutputs_uploadNestedDirectory_works() throws Exception {
    // Test that uploading a nested directory works.

    // arrange
    final Digest wobbleDigest =
        fakeFileCache.createScratchInput(
            ActionInputHelper.fromPath("outputs/bar/test/wobble"), "xyz");
    final Digest quxDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("outputs/bar/qux"), "abc");
    final Directory testDirMessage =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder()
                    .setName("wobble")
                    .setDigest(wobbleDigest)
                    .setIsExecutable(true)
                    .build())
            .build();
    final Digest testDigest = digestUtil.compute(testDirMessage);
    final Tree barTree =
        Tree.newBuilder()
            .setRoot(
                Directory.newBuilder()
                    .addFiles(
                        FileNode.newBuilder()
                            .setName("qux")
                            .setDigest(quxDigest)
                            .setIsExecutable(true))
                    .addDirectories(
                        DirectoryNode.newBuilder().setName("test").setDigest(testDigest)))
            .addChildren(testDirMessage)
            .build();
    final Digest barDigest =
        fakeFileCache.createScratchInputDirectory(
            ActionInputHelper.fromPath("outputs/bar"), barTree);

    final Path quxFile = execRoot.getRelative("outputs/bar/qux");
    quxFile.setExecutable(true);
    final Path barDir = execRoot.getRelative("outputs/bar");

    Artifact outputDirectory =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, barDir.relativeTo(execRoot));
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputDirectory));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    UploadManifest manifest = service.buildUploadManifest(action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("outputs/bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(manifest.getActionResult()).isEqualTo(expectedResult.build());

    ImmutableList<Digest> toQuery = ImmutableList.of(wobbleDigest, quxDigest, barDigest);
    assertThat(getFromFuture(cache.findMissingDigests(remoteActionExecutionContext, toQuery)))
        .isEmpty();
  }

  private void doUploadDanglingSymlink(PathFragment targetPath) throws Exception {
    // arrange
    Path linkPath = execRoot.getRelative("outputs/link");
    linkPath.createSymbolicLink(targetPath);
    Artifact outputSymlink =
        ActionsTestUtil.createUnresolvedSymlinkArtifactWithExecPath(
            artifactRoot, linkPath.relativeTo(execRoot));
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputSymlink));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    UploadManifest manifest = service.buildUploadManifest(action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputFileSymlinksBuilder()
        .setPath("outputs/link")
        .setTarget(targetPath.toString());
    expectedResult
        .addOutputSymlinksBuilder()
        .setPath("outputs/link")
        .setTarget(targetPath.toString());
    assertThat(manifest.getActionResult()).isEqualTo(expectedResult.build());
  }

  @Test
  public void uploadOutputs_uploadRelativeDanglingSymlink() throws Exception {
    doUploadDanglingSymlink(PathFragment.create("some/path"));
  }

  @Test
  public void uploadOutputs_uploadAbsoluteDanglingSymlink() throws Exception {
    doUploadDanglingSymlink(PathFragment.create("/some/path"));
  }

  @Test
  public void uploadOutputs_emptyOutputs_doNotPerformUpload() throws Exception {
    // Test that uploading an empty output does not try to perform an upload.

    // arrange
    Digest emptyDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("outputs/bar/test/wobble"), "");
    Path file = execRoot.getRelative("outputs/bar/test/wobble");
    Artifact outputFile = ActionsTestUtil.createArtifact(artifactRoot, file);
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputFile));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    assertThat(
            getFromFuture(
                cache.findMissingDigests(
                    remoteActionExecutionContext, ImmutableSet.of(emptyDigest))))
        .containsExactly(emptyDigest);
  }

  @Test
  public void uploadOutputs_backgroundExecutorRejects_runsCompletionCallback() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    service.shutdownBackgroundTaskExecutorForTesting();
    AtomicInteger completionCalls = new AtomicInteger();

    assertThrows(
        RejectedExecutionException.class,
        () ->
            service.uploadOutputs(
                action,
                spawnResult,
                completionCalls::incrementAndGet,
                ConcurrentChangesCheckLevel.OFF));

    assertThat(completionCalls.get()).isEqualTo(1);
  }

  @Test
  public void outputUploadTask_backgroundExecutorRejects_awaitsConcurrentCompletion()
      throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    var completionStarted = new Semaphore(0);
    var completionMayFinish = new Semaphore(0);
    var task =
        service
        .new OutputUploadTask(
            action,
            spawnResult,
            /* force= */ false,
            () -> {
              completionStarted.release();
              completionMayFinish.acquireUninterruptibly();
            });
    var canceller = new TestThread(task::requestCancellation);
    canceller.start();
    assertThat(completionStarted.tryAcquire(WAIT_TIMEOUT_SECONDS, SECONDS)).isTrue();
    service.shutdownBackgroundTaskExecutorForTesting();

    var startAttempted = new Semaphore(0);
    var starter =
        new TestThread(
            () -> {
              startAttempted.release();
              assertThrows(RejectedExecutionException.class, task::start);
            });
    starter.start();
    assertThat(startAttempted.tryAcquire(WAIT_TIMEOUT_SECONDS, SECONDS)).isTrue();
    try {
      assertThat(starter.isAlive()).isTrue();
    } finally {
      completionMayFinish.release();
    }

    canceller.joinAndAssertState(WAIT_TIMEOUT_MILLISECONDS);
    starter.joinAndAssertState(WAIT_TIMEOUT_MILLISECONDS);
  }

  @Test
  public void outputUploadTask_completes_unregistersItself() throws Exception {
    var synchronizer =
        new RemoteRewoundActionSynchronizer(
            mock(RemoteActionInputFetcher.class), mock(WalkableGraph.class));
    RemoteOutputService remoteOutputService = mock(RemoteOutputService.class);
    when(remoteOutputService.getRewoundActionSynchronizer()).thenReturn(synchronizer);
    outputService = remoteOutputService;
    RemoteExecutionService service = newRemoteExecutionService();
    // The synchronizer keys registrations by the generating action key of the owner's primary
    // output, which the FakeOwner used by newSpawn does not have.
    DerivedArtifact primaryOutput =
        (DerivedArtifact) ActionsTestUtil.createArtifact(artifactRoot, "primary_output");
    primaryOutput.setGeneratingActionKey(ActionsTestUtil.NULL_ACTION_LOOKUP_DATA);
    Spawn spawn =
        new SimpleSpawn(
            new FakeOwner("foo", "bar", "//dummy:label") {
              @Override
              public Artifact getPrimaryOutput() {
                return primaryOutput;
              }
            },
            /* arguments= */ ImmutableList.of(),
            /* environment= */ ImmutableMap.of(),
            /* executionInfo= */ ImmutableMap.of(),
            /* inputs= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            /* outputs= */ ImmutableSet.of(),
            ResourceSet.ZERO);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    var uploadComplete = new CountDownLatch(1);
    var task =
        service
        .new OutputUploadTask(action, spawnResult, /* force= */ false, uploadComplete::countDown);
    var spawnOwner = action.getRemoteActionExecutionContext().getSpawnOwner();

    task.start();

    assertThat(uploadComplete.await(WAIT_TIMEOUT_SECONDS, SECONDS)).isTrue();
    // The completion callback runs from within the upload, which only unregisters itself once its
    // body has returned, so poll rather than assert immediately.
    long startNanos = System.nanoTime();
    while (synchronizer.hasRegisteredOutputUploadTasks(spawnOwner)
        && System.nanoTime() - startNanos < SECONDS.toNanos(WAIT_TIMEOUT_SECONDS)) {
      Thread.sleep(1);
    }
    // The upload no longer needs to be cancelled on rewinding, so it must not stay registered (and
    // thus retained) for the rest of the build.
    assertThat(synchronizer.hasRegisteredOutputUploadTasks(spawnOwner)).isFalse();
  }

  @Test
  public void outputUploadTask_cancelBeforeStart_runsCompletionCallbackOnce() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    AtomicInteger completionCalls = new AtomicInteger();
    var task =
        service
        .new OutputUploadTask(
            action, spawnResult, /* force= */ false, completionCalls::incrementAndGet);

    task.requestCancellation();
    task.awaitCompletion();
    task.requestCancellation();
    task.awaitCompletion();
    service.shutdownBackgroundTaskExecutorForTesting();

    assertThrows(RejectedExecutionException.class, task::start);

    assertThat(completionCalls.get()).isEqualTo(1);
  }

  @Test
  public void uploadOutputs_uploadFails_printWarning() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    doReturn(Futures.immediateFailedFuture(new IOException("cache down")))
        .when(cache)
        .uploadActionResult(any(), any(), any());

    uploadOutputsAndWait(service, action, spawnResult);

    assertThat(eventHandler.getEvents()).hasSize(1);
    Event evt = eventHandler.getEvents().get(0);
    assertThat(evt.getKind()).isEqualTo(EventKind.WARNING);
    assertThat(evt.getMessage()).contains("cache down");
  }

  @Test
  public void uploadOutputs_uploadFails_deduplicatesWarnings() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of());
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    doReturn(Futures.immediateFailedFuture(new IOException("cache down")))
        .when(cache)
        .uploadActionResult(any(), any(), any());

    uploadOutputsAndWait(service, action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    assertThat(eventHandler.getEvents()).hasSize(1);
    Event evt = eventHandler.getEvents().get(0);
    assertThat(evt.getKind()).isEqualTo(EventKind.WARNING);
    assertThat(evt.getMessage()).contains("cache down");
  }

  @Test
  public void uploadOutputs_firesUploadEvents() throws Exception {
    Digest digest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("outputs/file"), "content");
    Path file = execRoot.getRelative("outputs/file");
    Artifact outputFile = ActionsTestUtil.createArtifact(artifactRoot, file);
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputFile));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    uploadOutputsAndWait(service, action, spawnResult);

    assertThat(eventHandler.getPosts())
        .containsAtLeast(
            ActionUploadStartedEvent.create(spawn.getResourceOwner(), Store.CAS, digest),
            ActionUploadFinishedEvent.create(spawn.getResourceOwner(), Store.CAS, digest),
            ActionUploadStartedEvent.create(
                spawn.getResourceOwner(), Store.AC, action.getActionKey().digest()),
            ActionUploadFinishedEvent.create(
                spawn.getResourceOwner(), Store.AC, action.getActionKey().digest()));
  }

  @Test
  public void uploadOutputs_missingMandatoryOutputs_dontUpload() throws Exception {
    Path file = execRoot.getRelative("outputs/file");
    Artifact outputFile = ActionsTestUtil.createArtifact(artifactRoot, file);
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputFile));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    uploadOutputsAndWait(service, action, spawnResult);

    // assert
    assertThat(cache.getNumFindMissingDigests()).isEmpty();
  }

  @Test
  public void uploadOutputs_stdoutOutput_uploadedAsStdoutDigest() throws Exception {
    // arrange
    Digest stdoutDigest =
        fakeFileCache.createScratchInput(
            ActionInputHelper.fromPath("outputs/stdout.txt"), "hello stdout");
    Path path = execRoot.getRelative("outputs/stdout.txt");
    Artifact stdoutArtifact = ActionsTestUtil.createArtifact(artifactRoot, path);
    Spawn spawn =
        withStdout(newSpawn(ImmutableMap.of(), ImmutableSet.of(stdoutArtifact)), stdoutArtifact);
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, context);
    SpawnResult spawnResult =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(SpawnResult.Status.SUCCESS)
            .setRunnerName("test")
            .build();

    // act
    UploadManifest manifest = service.buildUploadManifest(action, spawnResult);
    uploadOutputsAndWait(service, action, spawnResult);

    // assert: the captured stdout is stored as the action result's stdout digest rather than as
    // an output file, consistent with the result of a remotely executed action.
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult.setStdoutDigest(stdoutDigest);
    assertThat(manifest.getActionResult()).isEqualTo(expectedResult.build());
    assertThat(
            getFromFuture(
                cache.findMissingDigests(
                    remoteActionExecutionContext, ImmutableList.of(stdoutDigest))))
        .isEmpty();
  }

  @Test
  public void uploadInputsIfNotPresent_deduplicateFindMissingBlobCalls() throws Exception {
    int taskCount = 100;
    ExecutorService executorService = Executors.newFixedThreadPool(taskCount);
    AtomicReference<Throwable> error = new AtomicReference<>(null);
    Semaphore semaphore = new Semaphore(0);
    ActionInput input = ActionInputHelper.fromPath("inputs/foo");
    Digest inputDigest = fakeFileCache.createScratchInput(input, "input-foo");
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn =
        newSpawn(
            ImmutableMap.of(),
            ImmutableSet.of(),
            NestedSetBuilder.create(Order.STABLE_ORDER, input));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);

    for (int i = 0; i < taskCount; ++i) {
      executorService.execute(
          () -> {
            try {
              service.uploadInputsIfNotPresent(action, /* force= */ false);
            } catch (Throwable e) {
              if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
              }
              error.set(e);
            } finally {
              semaphore.release();
            }
          });
    }
    semaphore.acquire(taskCount);

    assertThat(error.get()).isNull();
    assertThat(cache.getNumFindMissingDigests()).containsEntry(inputDigest, 1);
    for (Integer num : cache.getNumFindMissingDigests().values()) {
      assertThat(num).isEqualTo(1);
    }
  }

  @Test
  public void uploadInputsIfNotPresent_sameInputs_interruptOne_keepOthers() throws Exception {
    int taskCount = 100;
    ExecutorService executorService = Executors.newFixedThreadPool(taskCount);
    AtomicReference<Throwable> error = new AtomicReference<>(null);
    Semaphore semaphore = new Semaphore(0);
    ActionInput input = ActionInputHelper.fromPath("inputs/foo");
    fakeFileCache.createScratchInput(input, "input-foo");
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn =
        newSpawn(
            ImmutableMap.of(),
            ImmutableSet.of(),
            NestedSetBuilder.create(Order.STABLE_ORDER, input));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    Random random = new Random();

    for (int i = 0; i < taskCount; ++i) {
      boolean shouldInterrupt = random.nextBoolean();
      executorService.execute(
          () -> {
            try {
              if (shouldInterrupt) {
                Thread.currentThread().interrupt();
              }
              service.uploadInputsIfNotPresent(action, /* force= */ false);
            } catch (Throwable e) {
              if (!(shouldInterrupt && e instanceof InterruptedException)) {
                error.set(e);
              }
            } finally {
              semaphore.release();
            }
          });
    }
    semaphore.acquire(taskCount);

    assertThat(error.get()).isNull();
  }

  @Test
  public void uploadInputsIfNotPresent_interrupted_requestCancelled() throws Exception {
    CountDownLatch uploadBlobCalled = new CountDownLatch(1);
    CountDownLatch interrupted = new CountDownLatch(1);
    CountDownLatch futureDone = new CountDownLatch(1);
    SettableFuture<ImmutableSet<Digest>> future = SettableFuture.create();
    future.addListener(futureDone::countDown, directExecutor());
    doAnswer(
            invocationOnMock -> {
              uploadBlobCalled.countDown();
              return future;
            })
        .when(cache.remoteCacheClient)
        .uploadBlobImpl(any(), any(), any());
    ActionInput input = ActionInputHelper.fromPath("inputs/foo");
    fakeFileCache.createScratchInput(input, "input-foo");
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn =
        newSpawn(
            ImmutableMap.of(),
            ImmutableSet.of(),
            NestedSetBuilder.create(Order.STABLE_ORDER, input));
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteAction action = service.buildRemoteAction(spawn, context);
    Thread thread =
        new Thread(
            () -> {
              try {
                service.uploadInputsIfNotPresent(action, /* force= */ false);
              } catch (InterruptedException ignored) {
                interrupted.countDown();
              } catch (Exception ignored) {
                // intentionally ignored
              }
            });

    thread.start();
    uploadBlobCalled.await();
    thread.interrupt();
    interrupted.await();
    futureDone.await();

    assertThat(future.isCancelled()).isTrue();
  }

  @Test
  public void buildRemoteActionForRemotePersistentWorkers(@TestParameter boolean enablePathMapping)
      throws Exception {
    var input = ActionsTestUtil.createArtifact(artifactRoot, "input");
    fakeFileCache.createScratchInput(input, "value");
    var toolInput = ActionsTestUtil.createArtifact(artifactRoot, "worker_input");
    fakeFileCache.createScratchInput(toolInput, "worker value");

    Artifact toolDat = ActionsTestUtil.createArtifact(artifactRoot, "tool.dat");
    fakeFileCache.createScratchInput(toolDat, "tool.dat");
    RunfilesTree runfilesTree =
        createRunfilesTree("outputs/worker_input.runfiles", ImmutableList.of(toolDat));
    ActionInput runfilesArtifact =
        ActionsTestUtil.createRunfilesArtifact(artifactRoot, "outputs/worker_input.runfiles");
    fakeFileCache.addRunfilesTree(runfilesArtifact, runfilesTree);

    Spawn spawn =
        new SpawnBuilder("@flagfile")
            .withExecutionInfo(ExecutionRequirements.SUPPORTS_WORKERS, "1")
            .withExecutionInfo(ExecutionRequirements.REQUIRES_WORKER_PROTOCOL, "json")
            .withInputs(input, toolInput, runfilesArtifact)
            .withTools(toolInput, runfilesArtifact)
            .setPathMapper(
                enablePathMapping ? path -> PathFragment.create("mapped_" + path) : PathMapper.NOOP)
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    remoteOptions.setMarkToolInputs(true);
    remoteOptions.setRemoteDiscardMerkleTrees(false);
    remotePathResolver = new DefaultRemotePathResolver(execRoot);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);

    // Check that worker files are properly marked in the merkle tree.
    var runfilesSubDirectory =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder()
                    .setName("tool.dat")
                    .setDigest(digestUtil.computeAsUtf8("tool.dat"))
                    .setIsExecutable(true)
                    .setNodeProperties(
                        NodeProperties.newBuilder()
                            .addProperties(NodeProperty.newBuilder().setName("bazel_tool_input")))
                    .build())
            .build();

    var runfilesDirectory =
        Directory.newBuilder()
            .addDirectories(
                DirectoryNode.newBuilder()
                    .setName(LabelConstants.MAIN_REPO_DIR_NAME)
                    .setDigest(digestUtil.compute(runfilesSubDirectory))
                    .build())
            .build();

    var inputFile =
        FileNode.newBuilder()
            .setName("input")
            .setDigest(digestUtil.computeAsUtf8("value"))
            .setIsExecutable(true)
            .build();
    var toolFile =
        FileNode.newBuilder()
            .setName("worker_input")
            .setDigest(digestUtil.computeAsUtf8("worker value"))
            .setIsExecutable(true)
            .setNodeProperties(
                NodeProperties.newBuilder()
                    .addProperties(NodeProperty.newBuilder().setName("bazel_tool_input")))
            .build();
    var outputsDirectory =
        Directory.newBuilder()
            .addFiles(inputFile)
            .addFiles(toolFile)
            .addDirectories(
                DirectoryNode.newBuilder()
                    .setName("worker_input.runfiles")
                    .setDigest(digestUtil.compute(runfilesDirectory))
                    .build())
            .build();

    var rootDirectory =
        Directory.newBuilder()
            .addDirectories(
                DirectoryNode.newBuilder()
                    .setName(enablePathMapping ? "mapped_outputs" : "outputs")
                    .setDigest(digestUtil.compute(outputsDirectory))
                    .build())
            .build();

    var remoteAction1 = service.buildRemoteAction(spawn, context);
    var merkleTree = (MerkleTree.Uploadable) remoteAction1.getMerkleTree();
    assertThat(
            Directory.parseFrom(
                (byte[]) merkleTree.blobs().get(merkleTree.digest()),
                ExtensionRegistry.getEmptyRegistry()))
        .isEqualTo(rootDirectory);
    assertThat(remoteAction1.getAction().getPlatform().getPropertiesList()).hasSize(2);
    assertThat(remoteAction1.getAction().getPlatform().getProperties(0).getName())
        .isEqualTo("persistentWorkerKey");

    // Ensure the worker protocol is communicated.
    assertThat(remoteAction1.getAction().getPlatform().getProperties(1).getName())
        .isEqualTo("persistentWorkerProtocol");
    assertThat(remoteAction1.getAction().getPlatform().getProperties(1).getValue())
        .isEqualTo("json");

    // Check that if a non-tool input changes, the persistent worker key does not change.
    fakeFileCache.createScratchInput(input, "value2");
    var remoteAction2 = service.buildRemoteAction(spawn, context);
    assertThat(remoteAction2.getAction().getPlatform())
        .isEqualTo(remoteAction1.getAction().getPlatform());

    // Check that if a tool input changes, the persistent worker key changes.
    fakeFileCache.createScratchInput(toolInput, "worker value2");
    var remoteAction3 = service.buildRemoteAction(spawn, context);
    assertThat(remoteAction3.getAction().getPlatform().getPropertiesList()).hasSize(2);
    assertThat(remoteAction3.getAction().getPlatform().getProperties(0).getName())
        .isEqualTo("persistentWorkerKey");
    assertThat(remoteAction3.getAction().getPlatform().getProperties(0).getValue())
        .isNotEqualTo(remoteAction1.getAction().getPlatform().getProperties(0).getValue());
  }

  @Test
  public void workerPropertiesNotAddedUnlessMarkToolInputsSet() throws Exception {
    Spawn spawn =
        new SpawnBuilder("some/path/cmd")
            .withExecutionInfo(ExecutionRequirements.SUPPORTS_WORKERS, "1")
            .withExecutionInfo(ExecutionRequirements.REQUIRES_WORKER_PROTOCOL, "json")
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getAction().getPlatform().getPropertiesList()).isEmpty();
  }

  @Test
  public void buildRemoteActionWithScrubbing() throws Exception {
    var keptInput = ActionsTestUtil.createArtifact(artifactRoot, "kept_input");
    fakeFileCache.createScratchInput(keptInput, "kept");
    var scrubbedInput = ActionsTestUtil.createArtifact(artifactRoot, "scrubbed_input");
    fakeFileCache.createScratchInput(scrubbedInput, "scrubbed");

    Spawn spawn =
        new SpawnBuilder("some/path/cmd")
            .withInputs(keptInput, scrubbedInput)
            .withExecutionInfo(ExecutionRequirements.NO_REMOTE_EXEC, "")
            .build();

    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    remoteOptions.setScrubber(
        new Scrubber(
            Config.newBuilder()
                .addRules(
                    Config.Rule.newBuilder()
                        .setTransform(
                            Config.Transform.newBuilder()
                                .setSalt("NaCl")
                                .addOmittedInputs(".*scrubbed.*")
                                .addArgReplacements(
                                    Config.Replacement.newBuilder()
                                        .setSource("some/path")
                                        .setTarget("another/dir"))))
                .build()));
    remoteOptions.setRemoteDiscardMerkleTrees(false);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    var merkleTree = (MerkleTree.Uploadable) remoteAction.getMerkleTree();
    var rootProto =
        Directory.parseFrom(
            (byte[]) merkleTree.blobs().get(merkleTree.digest()),
            ExtensionRegistry.getEmptyRegistry());
    var actualRootDir =
        Directory.parseFrom(
            (byte[]) merkleTree.blobs().get(rootProto.getDirectories(0).getDigest()),
            ExtensionRegistry.getEmptyRegistry());

    Directory expectedRootDir =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder()
                    .setName("kept_input")
                    .setDigest(
                        Digest.newBuilder()
                            .setHash(
                                "79f076abdd19a752db7267bfff2f9022161d120dea919fdaca2ffdfc24ca8c96")
                            .setSizeBytes(4))
                    .setIsExecutable(true))
            .build();

    assertThat(actualRootDir).isEqualTo(expectedRootDir);

    assertThat(remoteAction.getCommand().getArgumentsList()).containsExactly("another/dir/cmd");

    assertThat(remoteAction.getAction().getSalt())
        .isEqualTo(
            CacheSalt.newBuilder()
                .setScrubSalt(CacheSalt.ScrubSalt.newBuilder().setSalt("NaCl"))
                .build()
                .toByteString());
  }

  @Test
  public void buildRemoteActionWithPathMapping() throws Exception {
    var mappedInput = ActionsTestUtil.createArtifact(artifactRoot, "bin/config/input1");
    fakeFileCache.createScratchInput(mappedInput, "value1");
    var unmappedInput = ActionsTestUtil.createArtifact(artifactRoot, "bin/input2");
    fakeFileCache.createScratchInput(unmappedInput, "value2");
    var outputDir =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, "bin/config/output_dir");
    PathMapper pathMapper =
        execPath -> PathFragment.create(execPath.getPathString().replaceAll("config/", ""));
    Spawn spawn =
        new SpawnBuilder("unused")
            .withInputs(mappedInput, unmappedInput)
            .withOutputs("outputs/bin/config/dir/output1", "outputs/bin/other_dir/output2")
            .withOutputs(outputDir)
            .setPathMapper(pathMapper)
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    remoteOptions.setRemoteDiscardMerkleTrees(false);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);

    // Check that inputs and outputs of the remote action are mapped correctly.
    var remoteAction = service.buildRemoteAction(spawn, context);
    assertThat(remoteAction.getInputMap(false))
        .containsExactly(
            PathFragment.create("outputs/bin/input1"), mappedInput,
            PathFragment.create("outputs/bin/input2"), unmappedInput);
    assertThat(remoteAction.getCommand().getOutputFilesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputDirectoriesList()).isEmpty();
    assertThat(remoteAction.getCommand().getOutputPathsList())
        .containsExactly(
            "outputs/bin/dir/output1", "outputs/bin/other_dir/output2", "outputs/bin/output_dir");

    // Check that the Merkle tree nodes are mapped correctly, including the output directory.
    var merkleTree = (MerkleTree.Uploadable) remoteAction.getMerkleTree();
    var rootProto = Directory.parseFrom((byte[]) merkleTree.blobs().get(merkleTree.digest()));
    var outputsDirectory =
        Directory.parseFrom(
            (byte[]) merkleTree.blobs().get(rootProto.getDirectories(0).getDigest()));
    assertThat(outputsDirectory.getDirectoriesCount()).isEqualTo(1);
    var binDirectory =
        Directory.parseFrom(
            (byte[]) merkleTree.blobs().get(outputsDirectory.getDirectories(0).getDigest()));
    assertThat(
            binDirectory.getFilesList().stream().map(FileNode::getName).collect(toImmutableList()))
        .containsExactly("input1", "input2");
    assertThat(
            binDirectory.getDirectoriesList().stream()
                .map(DirectoryNode::getName)
                .collect(toImmutableList()))
        .containsExactly("output_dir");
  }

  @Test
  public void buildRemoteAction_executablePathConformsToPlatform(@TestParameter OS executionOs)
      throws Exception {
    Spawn spawn =
        new SpawnBuilder("path/to/pkg/script.bat", "some/other/arg")
            .withOutputs("out")
            .withPlatform(
                PlatformInfo.builder()
                    .addConstraint(
                        ConstraintConstants.OS_TO_DEFAULT_CONSTRAINT_VALUE.get(executionOs))
                    .build())
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService(remoteOptions);

    var remoteAction = service.buildRemoteAction(spawn, context);

    String expectedFirstArg =
        executionOs == OS.WINDOWS ? "path\\to\\pkg\\script.bat" : "path/to/pkg/script.bat";
    assertThat(remoteAction.getCommand().getArgumentsList())
        .containsExactly(expectedFirstArg, "some/other/arg")
        .inOrder();
  }

  @Test
  public void buildRemoteAction_codePointSorting() throws Exception {
    var one = "path/ﾐ";
    var oneF = execRoot.getRelative(unicodeToInternal(one)).asFragment();
    var two = "path/🔥";
    var twoF = execRoot.getRelative(unicodeToInternal(two)).asFragment();
    var three = "sort/system-foo";
    var threeF = execRoot.getRelative(unicodeToInternal(three)).asFragment();
    var four = "sort/system/foo";
    var fourF = execRoot.getRelative(unicodeToInternal(four)).asFragment();
    var spawn =
        new SpawnBuilder("dummy")
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, oneF))
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, twoF))
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, threeF))
            .withOutput(ActionsTestUtil.createArtifactWithExecPath(artifactRoot, fourF))
            .withEnvironment(unicodeToInternal(one), "value1")
            .withEnvironment(unicodeToInternal(two), "value2")
            .withEnvironment(unicodeToInternal(three), "value3")
            .withEnvironment(unicodeToInternal(four), "value4")
            .build();
    FakeSpawnExecutionContext context = newSpawnExecutionContext(spawn);
    RemoteExecutionService service = newRemoteExecutionService();

    RemoteAction remoteAction = service.buildRemoteAction(spawn, context);

    assertThat(remoteAction.getCommand().getOutputPathsList())
        .containsExactly(
            execRoot.getRelative(one).getPathString(),
            execRoot.getRelative(two).getPathString(),
            execRoot.getRelative(three).getPathString(),
            execRoot.getRelative(four).getPathString())
        .inOrder();
    assertThat(remoteAction.getCommand().getEnvironmentVariablesList())
        .containsExactly(
            Command.EnvironmentVariable.newBuilder().setName(one).setValue("value1").build(),
            Command.EnvironmentVariable.newBuilder().setName(two).setValue("value2").build(),
            Command.EnvironmentVariable.newBuilder().setName(three).setValue("value3").build(),
            Command.EnvironmentVariable.newBuilder().setName(four).setValue("value4").build())
        .inOrder();
  }

  private Spawn newSpawnFromResult(RemoteActionResult result) {
    return newSpawnFromResult(ImmutableMap.of(), result);
  }

  private Spawn newSpawnFromResult(
      ImmutableMap<String, String> executionInfo, RemoteActionResult result) {
    ImmutableSet.Builder<Artifact> outputs = ImmutableSet.builder();
    for (OutputFile file : result.getOutputFiles()) {
      Path path = remotePathResolver.outputPathToLocalPath(unicodeToInternal(file.getPath()));
      Artifact output = ActionsTestUtil.createArtifact(artifactRoot, path);
      outputs.add(output);
    }

    for (OutputDirectory directory : result.getOutputDirectories()) {
      Path path = remotePathResolver.outputPathToLocalPath(unicodeToInternal(directory.getPath()));
      Artifact output =
          ActionsTestUtil.createTreeArtifactWithGeneratingAction(
              artifactRoot, path.relativeTo(execRoot));
      outputs.add(output);
    }

    for (OutputSymlink fileSymlink : result.getOutputFileSymlinks()) {
      Path path =
          remotePathResolver.outputPathToLocalPath(unicodeToInternal(fileSymlink.getPath()));
      Artifact output = ActionsTestUtil.createArtifact(artifactRoot, path);
      outputs.add(output);
    }

    for (OutputSymlink directorySymlink : result.getOutputDirectorySymlinks()) {
      Path path =
          remotePathResolver.outputPathToLocalPath(unicodeToInternal(directorySymlink.getPath()));
      Artifact output =
          ActionsTestUtil.createTreeArtifactWithGeneratingAction(
              artifactRoot, path.relativeTo(execRoot));
      outputs.add(output);
    }

    for (OutputSymlink symlink : result.getOutputSymlinks()) {
      Path path = remotePathResolver.outputPathToLocalPath(unicodeToInternal(symlink.getPath()));
      Artifact output = ActionsTestUtil.createArtifact(artifactRoot, path);
      outputs.add(output);
    }

    return newSpawn(executionInfo, outputs.build());
  }

  private Spawn newSpawnFromResultWithInMemoryOutput(
      RemoteActionResult result, PathFragment inMemoryOutput) {
    return newSpawnFromResult(
        ImmutableMap.of(REMOTE_EXECUTION_INLINE_OUTPUTS, inMemoryOutput.getPathString()), result);
  }

  private Spawn newSpawn(
      ImmutableMap<String, String> executionInfo, ImmutableSet<Artifact> outputs) {
    return newSpawn(executionInfo, outputs, NestedSetBuilder.emptySet(Order.STABLE_ORDER));
  }

  private Spawn newSpawn(
      ImmutableMap<String, String> executionInfo,
      ImmutableSet<Artifact> outputs,
      NestedSet<? extends ActionInput> inputs) {
    return new SimpleSpawn(
        new FakeOwner("foo", "bar", "//dummy:label"),
        /* arguments= */ ImmutableList.of(),
        /* environment= */ ImmutableMap.of(),
        /* executionInfo= */ executionInfo,
        /* inputs= */ inputs,
        /* outputs= */ outputs,
        ResourceSet.ZERO);
  }

  /** Returns a spawn that redirects its stdout into the given output. */
  private static Spawn withStdout(Spawn spawn, Artifact stdout) {
    Spawn spawnWithStdout = mock(Spawn.class, delegatesTo(spawn));
    doReturn(stdout).when(spawnWithStdout).getStdout();
    return spawnWithStdout;
  }

  private static final String STDOUT_STREAM = "operation/streams/stdout";
  private static final String STDERR_STREAM = "operation/streams/stderr";

  private static Operation executingOperationWithLiveOutput() {
    return Operation.newBuilder()
        .setName("operation")
        .setMetadata(
            Any.pack(
                ExecuteOperationMetadata.newBuilder()
                    .setStage(ExecutionStage.Value.EXECUTING)
                    .setStdoutStreamName(STDOUT_STREAM)
                    .setStderrStreamName(STDERR_STREAM)
                    .build()))
        .build();
  }

  /** Makes reads of the given live output stream write the given output and then stay open. */
  private void whenLiveOutputStreamIsRead(String streamName, String output) {
    when(executor.readOutputStream(any(), eq(streamName), any()))
        .thenAnswer(invocation -> {
          OutputStream out = invocation.getArgument(2);
          out.write(output.getBytes(UTF_8));
          // The stream is still open when the execution completes.
          return SettableFuture.create();
        });
  }

  /**
   * Executes the spawn with an executor that advertises live output streams and returns the given
   * stdout, then downloads its outputs.
   *
   * @return the content of the stdout file while the spawn was executing
   */
  @CanIgnoreReturnValue
  private String executeWithLiveOutput(
      RemoteExecutionService service, Spawn spawn, String finalStdout) throws Exception {
    StringBuilder stdoutDuringExecution = new StringBuilder();
    when(executor.executeRemotely(any(), any(), notNull()))
        .thenAnswer(invocation -> {
          OperationObserver observer = invocation.getArgument(2);
          observer.onNext(executingOperationWithLiveOutput());
          if (outErr.getOutputPath().exists()) {
            stdoutDuringExecution.append(readContent(outErr.getOutputPath(), UTF_8));
          }
          return ExecuteResponse.newBuilder()
              .setResult(
                  ActionResult.newBuilder().setStdoutRaw(ByteString.copyFromUtf8(finalStdout)))
              .build();
        });
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    RemoteActionResult result =
        service.executeRemotely(action, /* acceptCachedResult= */ false, OperationObserver.NO_OP);
    service.downloadOutputs(action, result);

    return stdoutDuringExecution.toString();
  }

  @Test
  public void executeRemotely_streamedTestOutput_writesLiveOutputUntilFinalOutputIsDownloaded()
      throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    whenLiveOutputStreamIsRead(STDOUT_STREAM, "live output\n");
    whenLiveOutputStreamIsRead(STDERR_STREAM, "live error\n");
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();

    String stdoutDuringExecution =
        executeWithLiveOutput(newRemoteExecutionService(), spawn, "live output\nfinal output\n");

    assertThat(stdoutDuringExecution).isEqualTo("live output\n");
    assertThat(readContent(outErr.getOutputPath(), UTF_8)).isEqualTo("live output\nfinal output\n");
    // The final result has no stderr, so the live stderr was discarded.
    assertThat(readContent(outErr.getErrorPath(), UTF_8)).isEmpty();
  }

  @Test
  public void executeRemotely_streamedTestOutput_doesNotStreamOtherSpawns() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    Spawn spawn = new SpawnBuilder("dummy").build();

    executeWithLiveOutput(newRemoteExecutionService(), spawn, "final output\n");

    verify(executor, never()).readOutputStream(any(), any(), any());
  }

  @Test
  public void executeRemotely_testOutputNotStreamed_doesNotStreamTests() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.ALL);
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();

    executeWithLiveOutput(newRemoteExecutionService(), spawn, "final output\n");

    verify(executor, never()).readOutputStream(any(), any(), any());
  }

  @Test
  public void executeRemotely_unreadableStdoutStream_warnsOncePerBuild() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    when(executor.readOutputStream(any(), eq(STDOUT_STREAM), any()))
        .thenReturn(
            Futures.immediateFailedFuture(
                io.grpc.Status.INVALID_ARGUMENT
                    .withDescription("Url path not recognized")
                    .asException()),
            Futures.immediateFailedFuture(io.grpc.Status.NOT_FOUND.asException()));
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();

    executeWithLiveOutput(service, spawn, "final output\n");
    outErr.clearOut();
    executeWithLiveOutput(service, spawn, "final output\n");

    assertThat(readContent(outErr.getOutputPath(), UTF_8)).isEqualTo("final output\n");
    assertThat(eventHandler.getEvents()).hasSize(1);
    assertThat(eventHandler.getEvents().get(0).getKind()).isEqualTo(EventKind.WARNING);
    assertThat(eventHandler.getEvents().get(0).getMessage()).contains("Url path not recognized");
  }

  @Test
  public void executeRemotely_executionFailsWithoutResult_keepsLiveOutput() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    whenLiveOutputStreamIsRead(STDOUT_STREAM, "partial output\n");
    whenLiveOutputStreamIsRead(STDERR_STREAM, "partial error\n");
    when(executor.executeRemotely(any(), any(), notNull()))
        .thenAnswer(invocation -> {
          OperationObserver observer = invocation.getArgument(2);
          observer.onNext(executingOperationWithLiveOutput());
          throw new IOException("connection lost");
        });
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    IOException e =
        assertThrows(
            IOException.class,
            () ->
                service.executeRemotely(
                    action, /* acceptCachedResult= */ false, OperationObserver.NO_OP));

    assertThat(e).hasMessageThat().isEqualTo("connection lost");
    // There is no final output to download, so the live output is all the output there is.
    assertThat(readContent(outErr.getOutputPath(), UTF_8)).isEqualTo("partial output\n");
    assertThat(readContent(outErr.getErrorPath(), UTF_8)).isEqualTo("partial error\n");
  }

  @Test
  public void executeRemotely_retryAfterFailureWithoutResult_keepsStreaming() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    whenLiveOutputStreamIsRead(STDOUT_STREAM, "live output\n");
    when(executor.executeRemotely(any(), any(), notNull()))
        .thenAnswer(invocation -> {
          OperationObserver observer = invocation.getArgument(2);
          observer.onNext(executingOperationWithLiveOutput());
          throw new IOException("connection lost");
        });
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));
    assertThrows(
        IOException.class,
        () ->
            service.executeRemotely(
                action, /* acceptCachedResult= */ false, OperationObserver.NO_OP));

    // Like RemoteSpawnRunner retrying the execution.
    String stdoutDuringRetry = executeWithLiveOutput(service, spawn, "live output\nfinal output\n");

    assertThat(stdoutDuringRetry).isEqualTo("live output\nlive output\n");
    assertThat(readContent(outErr.getOutputPath(), UTF_8)).isEqualTo("live output\nfinal output\n");
    verify(executor, times(2)).readOutputStream(any(), eq(STDOUT_STREAM), any());
  }

  @Test
  public void executeRemotely_executionFailsWithResult_discardsLiveOutput() throws Exception {
    executionOptions.setTestOutput(TestOutputFormat.STREAMED);
    whenLiveOutputStreamIsRead(STDOUT_STREAM, "partial output\n");
    ExecuteResponse timedOutResponse =
        ExecuteResponse.newBuilder()
            .setStatus(
                com.google.rpc.Status.newBuilder().setCode(Code.DEADLINE_EXCEEDED.getNumber()))
            .setResult(
                ActionResult.newBuilder().setStdoutRaw(ByteString.copyFromUtf8("partial output\n")))
            .build();
    when(executor.executeRemotely(any(), any(), notNull()))
        .thenAnswer(invocation -> {
          OperationObserver observer = invocation.getArgument(2);
          observer.onNext(executingOperationWithLiveOutput());
          throw new IOException(
              new ExecutionStatusException(timedOutResponse.getStatus(), timedOutResponse));
        });
    RemoteExecutionService service = newRemoteExecutionService();
    Spawn spawn = new SpawnBuilder("dummy").withMnemonic("TestRunner").build();
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    assertThrows(
        IOException.class,
        () ->
            service.executeRemotely(
                action, /* acceptCachedResult= */ false, OperationObserver.NO_OP));

    // The outputs of the result are downloaded by the caller, replacing the live output.
    assertThat(readContent(outErr.getOutputPath(), UTF_8)).isEmpty();
  }

  private FakeSpawnExecutionContext newSpawnExecutionContext(Spawn spawn) {
    return newSpawnExecutionContext(spawn, outErr);
  }

  private FakeSpawnExecutionContext newSpawnExecutionContextWithSourceProvenance(
      Spawn spawn, Artifact source) throws Exception {
    FileArtifactValue metadata = spy(checkNotNull(fakeFileCache.getInputMetadata(source)));
    doReturn(new byte[] {1}).when(metadata).getSourceSymlinkProvenance();
    InputMetadataProvider provider = spy(fakeFileCache);
    doReturn(metadata).when(provider).getInputMetadataChecked(source);
    doReturn(metadata).when(provider).getInputMetadata(source);
    FakeSpawnExecutionContext context = spy(newSpawnExecutionContext(spawn));
    doReturn(provider).when(context).getInputMetadataProvider();
    return context;
  }

  private FakeSpawnExecutionContext newSpawnExecutionContext(Spawn spawn, FileOutErr outErr) {
    var actionInputFetcher =
        new RemoteActionInputFetcher(
            new Reporter(EventBusEventHandler.createWithNewEventBus()),
            "none",
            "none",
            cache,
            execRoot,
            tempPathGenerator,
            remoteOutputChecker,
            ActionOutputDirectoryHelper.createForTesting(),
            OutputPermissions.READONLY);

    var actionFileSystem =
        new RemoteActionFileSystem(
            fs,
            execRoot.asFragment(),
            artifactRoot.getRoot().asPath().relativeTo(execRoot).getPathString(),
            new ActionInputMap(0),
            actionInputFetcher);

    return new FakeSpawnExecutionContext(
        spawn, fakeFileCache, execRoot, outErr, ImmutableClassToInstanceMap.of(), actionFileSystem);
  }

  private RemoteExecutionService newRemoteExecutionService() {
    return newRemoteExecutionService(remoteOptions);
  }

  private RemoteExecutionService newRemoteExecutionService(RemoteOptions remoteOptions) {
    return newRemoteExecutionService(remoteOptions, /* darwinSandboxCloneInputs= */ false);
  }

  private RemoteExecutionService newRemoteExecutionService(
      RemoteOptions remoteOptions, boolean darwinSandboxCloneInputs) {
    return newRemoteExecutionService(
        remoteOptions, darwinSandboxCloneInputs, /* darwinSandboxClonePrivateWorkers= */ false);
  }

  private RemoteExecutionService newRemoteExecutionService(
      RemoteOptions remoteOptions,
      boolean darwinSandboxCloneInputs,
      boolean darwinSandboxClonePrivateWorkers) {
    return new RemoteExecutionService(
        reporter,
        /* verboseFailures= */ true,
        execRoot,
        remotePathResolver,
        "none",
        "none",
        digestUtil,
        remoteOptions,
        executionOptions,
        cache,
        executor,
        tempPathGenerator,
        null,
        remoteOutputChecker,
        outputService,
        Sets.newConcurrentHashSet(),
        /* wasRewound= */ action -> false,
        darwinSandboxCloneInputs,
        darwinSandboxClonePrivateWorkers);
  }

  private RunfilesTree createRunfilesTree(String root, Collection<Artifact> artifacts) {
    return new RunfilesTree() {
      @Override
      public PathFragment getExecPath() {
        return PathFragment.create(root);
      }

      @Override
      public SortedMap<PathFragment, Artifact> getMapping() {
        return artifacts.stream()
            .collect(
                toImmutableSortedMap(
                    naturalOrder(),
                    artifact ->
                        PathFragment.create(LabelConstants.MAIN_REPO_DIR_NAME)
                            .getRelative(artifact.getRunfilesPath()),
                    identity(),
                    (a, b) -> b));
      }

      @Override
      public NestedSet<Artifact> getArtifacts() {
        return NestedSetBuilder.wrap(Order.STABLE_ORDER, artifacts);
      }

      @Override
      public RunfileSymlinksMode getSymlinksMode() {
        return RunfileSymlinksMode.SKIP;
      }

      @Override
      public boolean isBuildRunfileLinks() {
        return false;
      }

      @Override
      public NestedSet<Artifact> getArtifactsAtCanonicalLocationsForLogging() {
        return NestedSetBuilder.wrap(Order.STABLE_ORDER, artifacts);
      }

      @Override
      public ImmutableList<PathFragment> getEmptyFilenamesForLogging() {
        return ImmutableList.of();
      }

      @Override
      public NestedSet<SymlinkEntry> getSymlinksForLogging() {
        return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
      }

      @Override
      public NestedSet<SymlinkEntry> getRootSymlinksForLogging() {
        return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
      }

      @Nullable
      @Override
      public Artifact getRepoMappingManifestForLogging() {
        return null;
      }

      @Override
      public boolean isMappingCached() {
        return false;
      }

      @Override
      public void fingerprint(
          ActionKeyContext actionKeyContext, Fingerprint fp, boolean digestAbsolutePaths) {
        throw new UnsupportedOperationException();
      }
    };
  }

  private void createOutputDirectories(Spawn spawn) throws IOException {
    for (ActionInput input : spawn.getOutputFiles()) {
      Path dir = execRoot.getRelative(input.getExecPath());
      if (!input.isDirectory()) {
        dir = dir.getParentDirectory();
      }
      dir.createDirectoryAndParents();
    }
  }

  private static void uploadOutputsAndWait(
      RemoteExecutionService service, RemoteAction action, SpawnResult result) throws Exception {
    SettableFuture<Void> future = SettableFuture.create();
    service.uploadOutputs(action, result, () -> future.set(null), ConcurrentChangesCheckLevel.OFF);
    future.get();
  }

  @Test
  public void maybeDownloadServerLogs_relativeTraversalKey_throwsIOException() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction remoteAction = mock(RemoteAction.class);
    when(remoteAction.getActionId()).thenReturn("action-id");
    when(remoteAction.getRemoteActionExecutionContext()).thenReturn(remoteActionExecutionContext);
    Path logDir = fs.getPath("/logs");
    logDir.createDirectoryAndParents();

    ExecuteResponse resp =
        ExecuteResponse.newBuilder()
            .setResult(ActionResult.newBuilder().setExitCode(1).build())
            .putServerLogs(
                "../../evil.log",
                LogFile.newBuilder()
                    .setHumanReadable(true)
                    .setDigest(Digest.getDefaultInstance())
                    .build())
            .build();

    IOException e =
        assertThrows(
            IOException.class, () -> service.maybeDownloadServerLogs(remoteAction, resp, logDir));
    assertThat(e).hasMessageThat().contains("Path traversal detected in server log key");
  }

  @Test
  public void maybeDownloadServerLogs_absoluteTraversalKey_throwsIOException() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction remoteAction = mock(RemoteAction.class);
    when(remoteAction.getActionId()).thenReturn("action-id");
    when(remoteAction.getRemoteActionExecutionContext()).thenReturn(remoteActionExecutionContext);
    Path logDir = fs.getPath("/logs");
    logDir.createDirectoryAndParents();

    ExecuteResponse resp =
        ExecuteResponse.newBuilder()
            .setResult(ActionResult.newBuilder().setExitCode(1).build())
            .putServerLogs(
                "/etc/evil.log",
                LogFile.newBuilder()
                    .setHumanReadable(true)
                    .setDigest(Digest.getDefaultInstance())
                    .build())
            .build();

    IOException e =
        assertThrows(
            IOException.class, () -> service.maybeDownloadServerLogs(remoteAction, resp, logDir));
    assertThat(e).hasMessageThat().contains("Path traversal detected in server log key");
  }

  @Test
  public void maybeDownloadServerLogs_validKey_downloadsLog() throws Exception {
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction remoteAction = mock(RemoteAction.class);
    when(remoteAction.getActionId()).thenReturn("action-id");
    when(remoteAction.getRemoteActionExecutionContext()).thenReturn(remoteActionExecutionContext);
    Path logDir = fs.getPath("/logs");
    logDir.createDirectoryAndParents();

    Digest logDigest = cache.addContents(remoteActionExecutionContext, "server log content");
    ExecuteResponse resp =
        ExecuteResponse.newBuilder()
            .setResult(ActionResult.newBuilder().setExitCode(1).build())
            .putServerLogs(
                "valid.log",
                LogFile.newBuilder().setHumanReadable(true).setDigest(logDigest).build())
            .build();

    RemoteExecutionService.ServerLogs serverLogs =
        service.maybeDownloadServerLogs(remoteAction, resp, logDir);

    assertThat(serverLogs.logCount).isEqualTo(1);
    assertThat(serverLogs.directory).isEqualTo(logDir.getRelative("action-id"));
    assertThat(serverLogs.lastLogPath).isEqualTo(logDir.getRelative("action-id/valid.log"));
    assertThat(readContent(serverLogs.lastLogPath, UTF_8)).isEqualTo("server log content");
  }

  @Test
  public void parseActionResultMetadata_invalidDirectoryNames_rejected() throws Exception {
    for (String invalidName : INVALID_PATH_COMPONENTS) {
      Directory child = Directory.getDefaultInstance();
      Digest childDigest = digestUtil.compute(child);
      Tree tree =
          Tree.newBuilder()
              .setRoot(
                  Directory.newBuilder()
                      .addDirectories(
                          DirectoryNode.newBuilder().setName(invalidName).setDigest(childDigest)))
              .addChildren(child)
              .build();
      assertTreeRejected(tree, invalidName);
    }
  }

  @Test
  public void parseActionResultMetadata_invalidFileNames_rejected() throws Exception {
    for (String invalidName : INVALID_PATH_COMPONENTS) {
      Tree tree =
          Tree.newBuilder()
              .setRoot(
                  Directory.newBuilder()
                      .addFiles(
                          FileNode.newBuilder()
                              .setName(invalidName)
                              .setDigest(digestUtil.compute("content".getBytes(UTF_8)))
                              .setIsExecutable(false)))
              .build();
      assertTreeRejected(tree, invalidName);
    }
  }

  @Test
  public void parseActionResultMetadata_invalidSymlinkNames_rejected() throws Exception {
    for (String invalidName : INVALID_PATH_COMPONENTS) {
      Tree tree =
          Tree.newBuilder()
              .setRoot(
                  Directory.newBuilder()
                      .addSymlinks(
                          SymlinkNode.newBuilder().setName(invalidName).setTarget("target")))
              .build();
      assertTreeRejected(tree, invalidName);
    }
  }

  private void assertTreeRejected(Tree tree, String expectedName) throws Exception {
    String treeOut = "outputs/pkg/out.tree";
    Artifact outputDirectory =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, PathFragment.create(treeOut));
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(outputDirectory));
    RemoteActionExecutionContext context =
        RemoteActionExecutionContext.create(
            spawn,
            /* spawnExecutionContext= */ null,
            remoteActionExecutionContext.getRequestMetadata());
    ActionResult ar =
        ActionResult.newBuilder()
            .addOutputDirectories(
                OutputDirectory.newBuilder()
                    .setPath(treeOut)
                    .setTreeDigest(cache.addContents(remoteActionExecutionContext, tree)))
            .build();

    IOException e =
        assertThrows(
            IOException.class,
            () ->
                RemoteExecutionService.parseActionResultMetadata(
                    cache, digestUtil, context, ar, remotePathResolver));
    assertThat(e).hasMessageThat().contains("Malformed path component: " + expectedName);
  }

  @Test
  public void downloadOutputs_undeclaredOutputs_rejected() throws Exception {
    Spawn spawn = new SpawnBuilder("dummy").withOutput("outputs/declared.out").build();
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));

    ImmutableList<ActionResult> undeclaredResults =
        ImmutableList.of(
            ActionResult.newBuilder()
                .addOutputFiles(OutputFile.newBuilder().setPath("outputs/undeclared"))
                .build(),
            ActionResult.newBuilder()
                .addOutputDirectories(OutputDirectory.newBuilder().setPath("outputs/undeclared"))
                .build(),
            ActionResult.newBuilder()
                .addOutputSymlinks(
                    OutputSymlink.newBuilder().setPath("outputs/undeclared").setTarget("target"))
                .build());

    for (ActionResult result : undeclaredResults) {
      RemoteActionResult remoteResult =
          RemoteActionResult.createFromCache(CachedActionResult.remote(result));
      IOException e =
          assertThrows(IOException.class, () -> service.downloadOutputs(action, remoteResult));
      assertThat(e).hasMessageThat().contains("undeclared or colliding output path");
    }
    assertThat(execRoot.getRelative("outputs/undeclared").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void downloadOutputs_symlinkAndDirectoryCollisions_rejected() throws Exception {
    Path outsideDir = fs.getPath("/outside");
    outsideDir.createDirectoryAndParents();
    Artifact declaredDir =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            artifactRoot, PathFragment.create("outputs/dir"));
    Spawn spawn = newSpawn(ImmutableMap.of(), ImmutableSet.of(declaredDir));
    RemoteExecutionService service = newRemoteExecutionService();
    RemoteAction action = service.buildRemoteAction(spawn, newSpawnExecutionContext(spawn));
    createOutputDirectories(spawn);

    Directory childDir =
        Directory.newBuilder()
            .addSymlinks(SymlinkNode.newBuilder().setName("pwned").setTarget("/etc/passwd"))
            .build();

    // OutputDirectory and OutputSymlink with the same declared path in ActionResult.
    RemoteActionResult topLevelCollision =
        RemoteActionResult.createFromCache(
            CachedActionResult.remote(
                ActionResult.newBuilder()
                    .addOutputDirectories(
                        OutputDirectory.newBuilder()
                            .setPath("outputs/dir")
                            .setTreeDigest(
                                cache.addContents(
                                    remoteActionExecutionContext,
                                    Tree.newBuilder().setRoot(childDir).build())))
                    .addOutputSymlinks(
                        OutputSymlink.newBuilder()
                            .setPath("outputs/dir")
                            .setTarget(outsideDir.getPathString()))
                    .build()));
    IOException e2 =
        assertThrows(IOException.class, () -> service.downloadOutputs(action, topLevelCollision));
    assertThat(e2).hasMessageThat().contains("undeclared or colliding output path");
    assertThat(outsideDir.getChild("pwned").exists(Symlinks.NOFOLLOW)).isFalse();
  }
}
