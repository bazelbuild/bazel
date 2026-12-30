// Copyright 2017 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.AdditionalAnswers.delegatesTo;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doNothing;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoMoreInteractions;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ActionResult;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.OutputFile;
import build.bazel.remote.execution.v2.RequestMetadata;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Sets;
import com.google.common.io.ByteStreams;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionContext;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactPathResolver;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.ParamFileActionInput;
import com.google.devtools.build.lib.actions.ParameterFile;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.SimpleSpawn;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperException;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.SpawnCache;
import com.google.devtools.build.lib.exec.SpawnCache.CacheHandle;
import com.google.devtools.build.lib.exec.SpawnInputExpander;
import com.google.devtools.build.lib.exec.SpawnRunner.ProgressStatus;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.util.FakeOwner;
import com.google.devtools.build.lib.remote.CombinedCache.CachedActionResult;
import com.google.devtools.build.lib.remote.RemoteExecutionService.RemoteActionResult;
import com.google.devtools.build.lib.remote.common.ActionKey;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteCacheClient;
import com.google.devtools.build.lib.remote.common.RemoteExecutionCapabilitiesException;
import com.google.devtools.build.lib.remote.common.RemotePathResolver;
import com.google.devtools.build.lib.remote.disk.DiskCacheClient;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.options.RemoteOutputsMode;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Spawn.Code;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.TempPathGenerator;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.OutputService;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.util.EmulatedSymlinksFileSystem;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Set;
import java.util.SortedMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Predicate;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.ArgumentCaptor;
import org.mockito.ArgumentMatchers;
import org.mockito.Mock;
import org.mockito.Mockito;
import org.mockito.MockitoAnnotations;
import org.mockito.invocation.InvocationOnMock;
import org.mockito.stubbing.Answer;

/** Tests for {@link RemoteSpawnCache}. */
@RunWith(JUnit4.class)
public class RemoteSpawnCacheTest {

  private static final RemoteOutputChecker DUMMY_REMOTE_OUTPUT_CHECKER =
      new RemoteOutputChecker("build", RemoteOutputsMode.MINIMAL, ImmutableList.of());

  private static final String BUILD_REQUEST_ID = "build-req-id";
  private static final String COMMAND_ID = "command-id";

  @Mock private Predicate<ActionAnalysisMetadata> wasRewound;

  private EmulatedSymlinksFileSystem fs;
  private boolean renameReplacesDirectories = true;
  private DigestUtil digestUtil;
  private Path execRoot;
  private TempPathGenerator tempPathGenerator;
  private SimpleSpawn simpleSpawn;
  private SpawnExecutionContext simplePolicy;
  private ActionResult successfulResult;
  @Mock private CombinedCache combinedCache;
  private FileOutErr outErr;

  private StoredEventHandler eventHandler = new StoredEventHandler();

  private Reporter reporter;
  private RemotePathResolver remotePathResolver;

  private static SpawnExecutionContext createSpawnExecutionContext(
      Spawn spawn, Path execRoot, FakeActionInputFileCache fakeFileCache, FileOutErr outErr) {
    return createSpawnExecutionContext(
        spawn, execRoot, fakeFileCache, outErr, /* bustCaches= */ false);
  }

  private static SpawnExecutionContext createSpawnExecutionContext(
      Spawn spawn,
      Path execRoot,
      FakeActionInputFileCache fakeFileCache,
      FileOutErr outErr,
      boolean bustCaches) {
    return new SpawnExecutionContext() {
      @Nullable private com.google.devtools.build.lib.exec.Protos.Digest digest;

      @Override
      public int getId() {
        return 0;
      }

      @Override
      public void setDigest(com.google.devtools.build.lib.exec.Protos.Digest digest) {
        checkState(this.digest == null);
        this.digest = digest;
      }

      @Override
      @Nullable
      public com.google.devtools.build.lib.exec.Protos.Digest getDigest() {
        return digest;
      }

      @Override
      public ListenableFuture<Void> prefetchInputs() {
        return immediateVoidFuture();
      }

      @Override
      public void lockOutputFiles(int exitCode, String errorMessage, FileOutErr outErr) {}

      @Override
      public boolean speculating() {
        return false;
      }

      @Override
      public InputMetadataProvider getInputMetadataProvider() {
        return fakeFileCache;
      }

      @Override
      public ArtifactPathResolver getPathResolver() {
        return ArtifactPathResolver.forExecRoot(execRoot);
      }

      @Override
      public Duration getTimeout() {
        return Duration.ZERO;
      }

      @Override
      public FileOutErr getFileOutErr() {
        return outErr;
      }

      @Override
      public SortedMap<PathFragment, ActionInput> getInputMapping(boolean willAccessRepeatedly) {
        return new SpawnInputExpander().getInputMapping(spawn, fakeFileCache);
      }

      @Override
      public void report(ProgressStatus progress) {}

      @Override
      public boolean isRewindingEnabled() {
        return false;
      }

      @Override
      public void checkForLostInputs() {}

      @Override
      public <T extends ActionContext> T getContext(Class<T> identifyingType) {
        throw new UnsupportedOperationException();
      }

      @Nullable
      @Override
      public FileSystem getActionFileSystem() {
        return null;
      }

      @Override
      public ImmutableMap<String, String> getClientEnv() {
        return ImmutableMap.of();
      }

      @Override
      public boolean bustCaches() {
        return bustCaches;
      }
    };
  }

  private static SimpleSpawn simpleSpawnWithExecutionInfo(
      ImmutableMap<String, String> executionInfo) {
    return new SimpleSpawn(
        new FakeOwner("Mnemonic", "Progress Message", "//dummy:label"),
        ImmutableList.of("/bin/echo", "Hi!"),
        ImmutableMap.of("VARIABLE", "value"),
        executionInfo,
        /* inputs= */ NestedSetBuilder.create(
            Order.STABLE_ORDER, ActionInputHelper.fromPath("input")),
        /* outputs= */ ImmutableSet.of(ActionInputHelper.fromPath("/random/file")),
        ResourceSet.ZERO);
  }

  private static SimpleSpawn simplePathMappedSpawn(String configSegment) {
    return simplePathMappedSpawn(
        configSegment, new FakeOwner("Mnemonic", "Progress Message", "//dummy:label"));
  }

  private static SimpleSpawn simplePathMappedSpawn(
      String configSegment, ActionExecutionMetadata owner) {
    String inputPath = "bazel-bin/%s/bin/input";
    String outputPath = "bazel-bin/%s/bin/output";
    return new SimpleSpawn(
        owner,
        ImmutableList.of("cp", inputPath.formatted("cfg"), outputPath.formatted("cfg")),
        ImmutableMap.of("VARIABLE", "value"),
        ImmutableMap.of(ExecutionRequirements.SUPPORTS_PATH_MAPPING, ""),
        SpawnInputs.of(
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableList.of(ActionInputHelper.fromPath(inputPath.formatted(configSegment)))),
        /* tools= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER),
        /* outputs= */ ImmutableSet.of(
            ActionInputHelper.fromPath(outputPath.formatted(configSegment))),
        /* mandatoryOutputs= */ null,
        ResourceSet.ZERO,
        execPath ->
            execPath.subFragment(0, 1).getRelative("cfg").getRelative(execPath.subFragment(2)));
  }

  /**
   * Returns a path mapped spawn whose only output is the given artifact, into which its standard
   * output stream is redirected.
   */
  private static Spawn pathMappedSpawnWithStdout(String configSegment, Artifact stdoutOutput) {
    SimpleSpawn spawn =
        new SimpleSpawn(
            new FakeOwner("Mnemonic", "Progress Message", "//dummy:label"),
            ImmutableList.of("tool"),
            ImmutableMap.of("VARIABLE", "value"),
            ImmutableMap.of(ExecutionRequirements.SUPPORTS_PATH_MAPPING, ""),
            SpawnInputs.of(
                NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                ImmutableList.of(
                    ActionInputHelper.fromPath("bazel-bin/%s/bin/input".formatted(configSegment)))),
            /* tools= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            /* outputs= */ ImmutableSet.of(stdoutOutput),
            /* mandatoryOutputs= */ null,
            ResourceSet.ZERO,
            execPath ->
                execPath.subFragment(0, 1).getRelative("cfg").getRelative(execPath.subFragment(2)));
    Spawn spawnWithStdout = mock(Spawn.class, delegatesTo(spawn));
    doReturn(stdoutOutput).when(spawnWithStdout).getStdout();
    return spawnWithStdout;
  }

  private static Spawn pathMappedSpawnWithTreeOutput(String configSegment, ArtifactRoot root) {
    return pathMappedSpawnWithOutput(
        configSegment,
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            root, "%s/bin/dir".formatted(configSegment)));
  }

  private static Spawn pathMappedSpawnWithOutput(String configSegment, Artifact output) {
    return new SimpleSpawn(
        new FakeOwner("Mnemonic", "Progress Message", "//dummy:label"),
        ImmutableList.of("tool"),
        ImmutableMap.of("VARIABLE", "value"),
        ImmutableMap.of(ExecutionRequirements.SUPPORTS_PATH_MAPPING, ""),
        SpawnInputs.of(
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableList.of(
                ActionInputHelper.fromPath("bazel-bin/%s/bin/input".formatted(configSegment)))),
        /* tools= */ NestedSetBuilder.emptySet(Order.STABLE_ORDER),
        /* outputs= */ ImmutableSet.of(output),
        /* mandatoryOutputs= */ null,
        ResourceSet.ZERO,
        execPath ->
            execPath.subFragment(0, 1).getRelative("cfg").getRelative(execPath.subFragment(2)));
  }

  private ActionResult createSuccessfulResult(Spawn spawn) {
    var result = ActionResult.newBuilder().setExitCode(0);
    for (var output : spawn.getOutputFiles()) {
      if (spawn.isMandatoryOutput(output)) {
        result.addOutputFiles(
            OutputFile.newBuilder()
                .setPath(spawn.getPathMapper().getMappedExecPathString(output))
                .setDigest(digestUtil.computeAsUtf8("content")));
      }
    }
    return result.build();
  }

  private RemoteSpawnCache createRemoteSpawnCache() {
    return remoteSpawnCacheWithOptions(Options.getDefaults(RemoteOptions.class));
  }

  private RemoteSpawnCache remoteSpawnCacheWithOptions(RemoteOptions options) {
    return remoteSpawnCacheWithOptions(options, Options.getDefaults(ExecutionOptions.class));
  }

  private RemoteSpawnCache remoteSpawnCacheWithOptions(
      RemoteOptions options, ExecutionOptions executionOptions) {
    RemoteExecutionService service =
        spy(
            new RemoteExecutionService(
                reporter,
                /* verboseFailures= */ true,
                execRoot,
                remotePathResolver,
                BUILD_REQUEST_ID,
                COMMAND_ID,
                digestUtil,
                options,
                executionOptions,
                combinedCache,
                null,
                tempPathGenerator,
                /* captureCorruptedOutputsDir= */ null,
                DUMMY_REMOTE_OUTPUT_CHECKER,
                mock(OutputService.class),
                Sets.newConcurrentHashSet(),
                wasRewound));
    return new RemoteSpawnCache(options, /* verboseFailures= */ true, service, digestUtil);
  }

  @Before
  public final void setUp() throws Exception {
    MockitoAnnotations.initMocks(this);
    fs =
        new EmulatedSymlinksFileSystem() {
          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            if (!renameReplacesDirectories
                && isDirectory(targetPath, /* followSymlinks= */ false)) {
              throw new IOException(targetPath + " (Access is denied)");
            }
            super.renameTo(sourcePath, targetPath);
          }
        };
    fs.setEmulateSymlinks(false);
    digestUtil = new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);
    execRoot = fs.getPath("/exec/root");
    execRoot.createDirectoryAndParents();
    tempPathGenerator = new TempPathGenerator(fs.getPath("/execroot/_tmp/actions/remote"));
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    simpleSpawn = simpleSpawnWithExecutionInfo(ImmutableMap.of());
    successfulResult = createSuccessfulResult(simpleSpawn);

    Path stdout = fs.getPath("/tmp/stdout");
    Path stderr = fs.getPath("/tmp/stderr");
    stdout.getParentDirectory().createDirectoryAndParents();
    stderr.getParentDirectory().createDirectoryAndParents();
    outErr = new FileOutErr(stdout, stderr);
    reporter = new Reporter(EventBusEventHandler.createWithNewEventBus());
    eventHandler = new StoredEventHandler();
    reporter.addHandler(eventHandler);

    remotePathResolver = RemotePathResolver.createDefault(execRoot);
    simplePolicy = createSpawnExecutionContext(simpleSpawn, execRoot, fakeFileCache, outErr);

    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(simpleSpawn.getInputFiles().flatten()), "xyz");

    when(combinedCache.hasRemoteCache()).thenReturn(true);
    when(combinedCache.remoteActionCacheSupportsUpdate()).thenReturn(true);
  }

  @Test
  public void cacheHit() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();
    RemoteExecutionService service = cache.getRemoteExecutionService();
    ArgumentCaptor<ActionKey> actionKeyCaptor = ArgumentCaptor.forClass(ActionKey.class);
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            actionKeyCaptor.capture(),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenAnswer(
            new Answer<CachedActionResult>() {
              @Override
              public CachedActionResult answer(InvocationOnMock invocation) {
                RemoteActionExecutionContext context = invocation.getArgument(0);
                RequestMetadata meta = context.getRequestMetadata();
                assertThat(meta.getCorrelatedInvocationsId()).isEqualTo(BUILD_REQUEST_ID);
                assertThat(meta.getToolInvocationId()).isEqualTo(COMMAND_ID);
                return CachedActionResult.remote(successfulResult);
              }
            });
    doAnswer(
            (Answer<Void>)
                invocation -> {
                  RemoteAction action = invocation.getArgument(0);
                  RemoteActionExecutionContext context = action.getRemoteActionExecutionContext();
                  RequestMetadata meta = context.getRequestMetadata();
                  assertThat(meta.getCorrelatedInvocationsId()).isEqualTo(BUILD_REQUEST_ID);
                  assertThat(meta.getToolInvocationId()).isEqualTo(COMMAND_ID);
                  return null;
                })
        .when(service)
        .downloadOutputs(
            any(),
            eq(RemoteActionResult.createFromCache(CachedActionResult.remote(successfulResult))));

    // act
    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);
    assertThat(entry.hasResult()).isTrue();
    SpawnResult result = entry.getResult();

    // assert
    // All other methods on RemoteActionCache have side effects, so we verify all of them.
    assertThat(simplePolicy.getDigest())
        .isEqualTo(digestUtil.asSpawnLogProto(actionKeyCaptor.getValue()));
    verify(service)
        .downloadOutputs(
            any(),
            eq(RemoteActionResult.createFromCache(CachedActionResult.remote(successfulResult))));
    verify(service, never()).uploadOutputs(any(), any(), any(), any());
    assertThat(result.getDigest())
        .isEqualTo(digestUtil.asSpawnLogProto(actionKeyCaptor.getValue()));
    assertThat(result.setupSuccess()).isTrue();
    assertThat(result.exitCode()).isEqualTo(0);
    assertThat(result.isCacheHit()).isTrue();
    // We expect the CachedLocalSpawnRunner to _not_ write to outErr at all.
    assertThat(outErr.hasRecordedOutput()).isFalse();
    assertThat(outErr.hasRecordedStderr()).isFalse();
  }

  @Test
  public void cacheMiss() throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    RemoteExecutionService service = cache.getRemoteExecutionService();
    ArgumentCaptor<ActionKey> actionKeyCaptor = ArgumentCaptor.forClass(ActionKey.class);
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            actionKeyCaptor.capture(),
            anyBoolean(),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(null);

    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);

    assertThat(simplePolicy.getDigest())
        .isEqualTo(digestUtil.asSpawnLogProto(actionKeyCaptor.getValue()));
    assertThat(entry.hasResult()).isFalse();
    SpawnResult result =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    doNothing().when(service).uploadOutputs(any(), any(), any(), any());
    entry.store(result);
    verify(service).uploadOutputs(any(), any(), any(), any());
  }

  @Test
  public void noCacheSpawns() throws Exception {
    // Checks that spawns satisfying Spawns.mayBeCached=false are not looked up in the cache
    // (even if it is a local cache) and that the results/artifacts are not uploaded to the cache.

    RemoteOptions withLocalCache = Options.getDefaults(RemoteOptions.class);
    withLocalCache.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    for (var remoteOptions :
        ImmutableList.of(Options.getDefaults(RemoteOptions.class), withLocalCache)) {

      DiskCacheClient diskCacheClient = null;
      RemoteCacheClient remoteCacheClient = null;
      if (remoteOptions == withLocalCache) {
        diskCacheClient = mock(DiskCacheClient.class);
      } else {
        remoteCacheClient = mock(RemoteCacheClient.class);
      }

      var remoteSpawnCache = remoteSpawnCacheWithOptions(remoteOptions);
      for (String requirement :
          ImmutableList.of(ExecutionRequirements.NO_CACHE, ExecutionRequirements.LOCAL)) {
        SimpleSpawn uncacheableSpawn =
            simpleSpawnWithExecutionInfo(ImmutableMap.of(requirement, ""));
        CacheHandle entry = remoteSpawnCache.lookup(uncacheableSpawn, simplePolicy);
        verify(remoteSpawnCache.getRemoteExecutionService(), never()).lookupCache(any());
        assertThat(simplePolicy.getDigest()).isNull();
        assertThat(entry.hasResult()).isFalse();
        SpawnResult result =
            new SpawnResult.Builder()
                .setExitCode(0)
                .setStatus(Status.SUCCESS)
                .setRunnerName("test")
                .build();
        entry.store(result);
        if (remoteOptions == withLocalCache) {
          verifyNoMoreInteractions(diskCacheClient);
        } else {
          verifyNoMoreInteractions(remoteCacheClient);
        }
      }
    }
  }

  @Test
  public void noRemoteCacheSpawns_remoteCache() throws Exception {
    // Checks that spawns satisfying Spawns.mayBeCachedRemotely=false are not looked up in the
    // remote cache, and that the results/artifacts are not uploaded to the remote cache.

    RemoteOptions remoteCacheOptions = Options.getDefaults(RemoteOptions.class);
    remoteCacheOptions.setRemoteCache("https://somecache.com");
    RemoteCacheClient remoteCacheClient = mock(RemoteCacheClient.class);
    RemoteSpawnCache remoteSpawnCache = remoteSpawnCacheWithOptions(remoteCacheOptions);
    for (String requirement :
        ImmutableList.of(
            ExecutionRequirements.NO_CACHE,
            ExecutionRequirements.LOCAL,
            ExecutionRequirements.NO_REMOTE_CACHE,
            ExecutionRequirements.NO_REMOTE)) {
      SimpleSpawn uncacheableSpawn = simpleSpawnWithExecutionInfo(ImmutableMap.of(requirement, ""));
      CacheHandle entry = remoteSpawnCache.lookup(uncacheableSpawn, simplePolicy);
      verify(combinedCache, never())
          .downloadActionResult(
              any(RemoteActionExecutionContext.class),
              any(ActionKey.class),
              anyBoolean(),
              ArgumentMatchers.<Set<String>>any());
      assertThat(simplePolicy.getDigest()).isNull();
      assertThat(entry.hasResult()).isFalse();
      SpawnResult result =
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build();
      entry.store(result);
      verifyNoMoreInteractions(remoteCacheClient);
    }
  }

  @Test
  public void noRemoteCacheSpawns_combinedCache() throws Exception {
    // Checks that spawns satisfying Spawns.mayBeCachedRemotely=false are not looked up in the
    // remote cache, and that the results/artifacts are not uploaded to the remote cache.
    // The disk cache part of a combined cache is considered as a local cache hence spawns tagged
    // with NO_REMOTE can sill hit it.
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteCache("https://somecache.com");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    RemoteSpawnCache remoteSpawnCache = remoteSpawnCacheWithOptions(remoteOptions);
    RemoteCacheClient remoteCacheClient = mock(RemoteCacheClient.class);

    for (String requirement :
        ImmutableList.of(ExecutionRequirements.NO_CACHE, ExecutionRequirements.LOCAL)) {
      SimpleSpawn uncacheableSpawn = simpleSpawnWithExecutionInfo(ImmutableMap.of(requirement, ""));
      CacheHandle entry = remoteSpawnCache.lookup(uncacheableSpawn, simplePolicy);
      verify(combinedCache, never())
          .downloadActionResult(
              any(RemoteActionExecutionContext.class),
              any(ActionKey.class),
              /* inlineOutErr= */ eq(false),
              /* inlineOutputFiles= */ eq(ImmutableSet.of()));
      assertThat(simplePolicy.getDigest()).isNull();
      assertThat(entry.hasResult()).isFalse();
      SpawnResult result =
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build();
      entry.store(result);
      verifyNoMoreInteractions(remoteCacheClient);
    }
  }

  @Test
  public void noRemoteCacheStillUsesLocalCache() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    when(combinedCache.hasRemoteCache()).thenReturn(false);
    when(combinedCache.hasDiskCache()).thenReturn(true);
    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);
    ArgumentCaptor<ActionKey> actionKeyCaptor = ArgumentCaptor.forClass(ActionKey.class);
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            actionKeyCaptor.capture(),
            anyBoolean(),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(null);
    SimpleSpawn cacheableSpawn =
        simpleSpawnWithExecutionInfo(ImmutableMap.of(ExecutionRequirements.NO_REMOTE_CACHE, ""));

    cache.lookup(cacheableSpawn, simplePolicy);

    assertThat(simplePolicy.getDigest())
        .isEqualTo(digestUtil.asSpawnLogProto(actionKeyCaptor.getValue()));
    verify(combinedCache)
        .downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of()));
  }

  @Test
  public void noRemoteExecStillUsesCache() throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    SimpleSpawn cacheableSpawn =
        simpleSpawnWithExecutionInfo(ImmutableMap.of(ExecutionRequirements.NO_REMOTE_EXEC, ""));
    ArgumentCaptor<ActionKey> actionKeyCaptor = ArgumentCaptor.forClass(ActionKey.class);
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            actionKeyCaptor.capture(),
            anyBoolean(),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(null);

    cache.lookup(cacheableSpawn, simplePolicy);

    assertThat(simplePolicy.getDigest())
        .isEqualTo(digestUtil.asSpawnLogProto(actionKeyCaptor.getValue()));
    verify(combinedCache)
        .downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of()));
  }

  @Test
  public void bustCaches_skipsLookupButStillUploads() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteCache("https://somecache.com");
    remoteOptions.setDiskCache(PathFragment.create("/etc/something/cache/here"));
    when(combinedCache.hasDiskCache()).thenReturn(true);
    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);
    RemoteExecutionService service = cache.getRemoteExecutionService();
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(simpleSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext policy =
        createSpawnExecutionContext(
            simpleSpawn, execRoot, fakeFileCache, outErr, /* bustCaches= */ true);

    CacheHandle entry = cache.lookup(simpleSpawn, policy);

    verify(service, never()).lookupCache(any());
    verify(combinedCache, never())
        .downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            anyBoolean(),
            ArgumentMatchers.<Set<String>>any());
    assertThat(policy.getDigest()).isNotNull();
    assertThat(entry.hasResult()).isFalse();
    assertThat(entry.willStore()).isTrue();
    SpawnResult result =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();
    doNothing().when(service).uploadOutputs(any(), any(), any(), any());
    entry.store(result);
    verify(service).uploadOutputs(any(), any(), any(), any());
  }

  @Test
  public void failedActionsAreNotUploaded() throws Exception {
    // Only successful action results are uploaded to the remote cache.
    RemoteSpawnCache cache = createRemoteSpawnCache();
    RemoteExecutionService service = cache.getRemoteExecutionService();
    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);
    verify(combinedCache)
        .downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of()));
    assertThat(entry.hasResult()).isFalse();
    SpawnResult result =
        new SpawnResult.Builder()
            .setExitCode(1)
            .setStatus(Status.NON_ZERO_EXIT)
            .setFailureDetail(
                FailureDetail.newBuilder()
                    .setSpawn(FailureDetails.Spawn.newBuilder().setCode(Code.NON_ZERO_EXIT))
                    .build())
            .setRunnerName("test")
            .build();
    entry.store(result);
    verify(service, never()).uploadOutputs(any(), any(), any(), any());
  }

  @Test
  public void printWarningIfDownloadFails() throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    RemoteExecutionService service = cache.getRemoteExecutionService();
    doThrow(new IOException(io.grpc.Status.UNAVAILABLE.asRuntimeException()))
        .when(combinedCache)
        .downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of()));

    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);
    assertThat(entry.hasResult()).isFalse();
    SpawnResult result =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();

    doNothing().when(service).uploadOutputs(any(), any(), any(), any());
    entry.store(result);
    verify(service).uploadOutputs(any(), eq(result), any(), any());

    assertThat(eventHandler.getEvents()).hasSize(1);
    Event evt = eventHandler.getEvents().get(0);
    assertThat(evt.getKind()).isEqualTo(EventKind.WARNING);
    assertThat(evt.getMessage()).contains("UNAVAILABLE");
  }

  @Test
  public void orphanedCachedResultIgnored() throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    RemoteExecutionService service = cache.getRemoteExecutionService();
    Digest digest = digestUtil.computeAsUtf8("bla");
    ActionResult actionResult =
        ActionResult.newBuilder()
            .addOutputFiles(OutputFile.newBuilder().setPath("/random/file").setDigest(digest))
            .build();
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenAnswer(
            new Answer<CachedActionResult>() {
              @Override
              public CachedActionResult answer(InvocationOnMock invocation) {
                RemoteActionExecutionContext context = invocation.getArgument(0);
                RequestMetadata meta = context.getRequestMetadata();
                assertThat(meta.getCorrelatedInvocationsId()).isEqualTo(BUILD_REQUEST_ID);
                assertThat(meta.getToolInvocationId()).isEqualTo(COMMAND_ID);
                return CachedActionResult.remote(actionResult);
              }
            });
    doThrow(new CacheNotFoundException(digest))
        .when(service)
        .downloadOutputs(
            any(), eq(RemoteActionResult.createFromCache(CachedActionResult.remote(actionResult))));

    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);
    assertThat(entry.hasResult()).isFalse();
    SpawnResult result =
        new SpawnResult.Builder()
            .setExitCode(0)
            .setStatus(Status.SUCCESS)
            .setRunnerName("test")
            .build();

    doNothing().when(service).uploadOutputs(any(), any(), any(), any());
    entry.store(result);
    verify(service).uploadOutputs(any(), eq(result), any(), any());
    assertThat(eventHandler.getEvents()).isEmpty(); // no warning is printed.
  }

  @Test
  public void failedCacheActionAsCacheMiss() throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    ActionResult actionResult = ActionResult.newBuilder().setExitCode(1).build();
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(ActionKey.class),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(CachedActionResult.remote(actionResult));

    CacheHandle entry = cache.lookup(simpleSpawn, simplePolicy);

    assertThat(entry.hasResult()).isFalse();
  }

  @Test
  public void testDownloadMinimal() throws Exception {
    // arrange
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteOutputsMode(RemoteOutputsMode.MINIMAL);
    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);

    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(CachedActionResult.remote(successfulResult));
    doReturn(null).when(cache.getRemoteExecutionService()).downloadOutputs(any(), any());

    // act
    CacheHandle cacheHandle = cache.lookup(simpleSpawn, simplePolicy);

    // assert
    assertThat(cacheHandle.hasResult()).isTrue();
    assertThat(cacheHandle.getResult().exitCode()).isEqualTo(0);
    verify(cache.getRemoteExecutionService())
        .downloadOutputs(
            any(),
            eq(RemoteActionResult.createFromCache(CachedActionResult.remote(successfulResult))));
  }

  @Test
  public void testDownloadMinimalIoError() throws Exception {
    // arrange
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteOutputsMode(RemoteOutputsMode.MINIMAL);
    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);

    IOException downloadFailure = new IOException("downloadMinimal failed");

    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(CachedActionResult.remote(successfulResult));
    doThrow(downloadFailure)
        .when(cache.getRemoteExecutionService())
        .downloadOutputs(
            any(),
            eq(RemoteActionResult.createFromCache(CachedActionResult.remote(successfulResult))));

    // act
    CacheHandle cacheHandle = cache.lookup(simpleSpawn, simplePolicy);

    // assert
    assertThat(cacheHandle.hasResult()).isFalse();
    verify(cache.getRemoteExecutionService())
        .downloadOutputs(
            any(),
            eq(RemoteActionResult.createFromCache(CachedActionResult.remote(successfulResult))));
    assertThat(eventHandler.getEvents().size()).isEqualTo(1);
    Event evt = eventHandler.getEvents().get(0);
    assertThat(evt.getKind()).isEqualTo(EventKind.WARNING);
    assertThat(evt.getMessage()).contains(downloadFailure.getMessage());
  }

  @Test
  public void pathMappedActionIsDeduplicated() throws Exception {
    pathMappedActionIsDeduplicated(/* rewound= */ false);
  }

  @Test
  public void rewoundPathMappedActionIsDeduplicated() throws Exception {
    pathMappedActionIsDeduplicated(/* rewound= */ true);
  }

  private void pathMappedActionIsDeduplicated(boolean rewound) throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn firstSpawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    SimpleSpawn secondSpawn = simplePathMappedSpawn("k8-opt");
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    when(wasRewound.test(firstSpawn.getResourceOwner())).thenReturn(rewound);
    when(wasRewound.test(secondSpawn.getResourceOwner())).thenReturn(rewound);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    // Simulate a very slow upload to the remote cache to ensure that the second spawn is
    // deduplicated rather than a cache hit. This is a slight hack, but also avoid introducing
    // concurrency to this test.
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(
            invocationOnMock -> {
              onUploadComplete.set(invocationOnMock.getArgument(2));
              return null;
            })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      FileSystemUtils.writeContent(
          fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/output"), UTF_8, "hello");
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build());
    }
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert
    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
    assertThat(
            FileSystemUtils.readContent(
                fs.getPath("/exec/root/bazel-bin/k8-opt/bin/output"), UTF_8))
        .isEqualTo("hello");
    assertThat(secondCacheHandle.willStore()).isFalse();
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
    if (rewound) {
      verify(combinedCache, never()).downloadActionResult(any(), any(), anyBoolean(), any());
    }
  }

  @Test
  public void pathMappedActionWithTreeOutputIsDeduplicated() throws Exception {
    // arrange
    // Like Windows, refuse to rename onto an existing directory when running on Windows.
    renameReplacesDirectories = OS.getCurrent() != OS.WINDOWS;
    RemoteSpawnCache cache = createRemoteSpawnCache();

    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bazel-bin");
    Spawn firstSpawn = pathMappedSpawnWithTreeOutput("k8-fastbuild", outputRoot);
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    Spawn secondSpawn = pathMappedSpawnWithTreeOutput("k8-opt", outputRoot);
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(invocationOnMock -> {
          onUploadComplete.set(invocationOnMock.getArgument(2));
          return null;
        })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      Path firstDir = fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/dir");
      firstDir.createDirectoryAndParents();
      FileSystemUtils.writeContent(firstDir.getRelative("file"), UTF_8, "hello");
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build());
    }
    fs.getPath("/exec/root/bazel-bin/k8-opt/bin/dir").createDirectoryAndParents();
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert
    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
    assertThat(
            FileSystemUtils.readContent(
                fs.getPath("/exec/root/bazel-bin/k8-opt/bin/dir/file"), UTF_8))
        .isEqualTo("hello");
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionWithSymlinkToExistingFileIsDeduplicatedWithEmulatedSymlinks()
      throws Exception {
    Path target = execRoot.getRelative("target");
    assertSymlinkIsDeduplicatedWithEmulatedSymlinks(target.asFragment(), target);
  }

  @Test
  public void pathMappedActionWithRelativeSymlinkIsDeduplicatedWithEmulatedSymlinks()
      throws Exception {
    assertSymlinkIsDeduplicatedWithEmulatedSymlinks(
        PathFragment.create("target"), execRoot.getRelative("bazel-bin/k8-opt/bin/target"));
  }

  private void assertSymlinkIsDeduplicatedWithEmulatedSymlinks(
      PathFragment firstTarget, Path expectedSecondTarget) throws Exception {
    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bazel-bin");
    Artifact firstLink =
        ActionsTestUtil.createUnresolvedSymlinkArtifact(outputRoot, "k8-fastbuild/bin/link");
    Artifact secondLink =
        ActionsTestUtil.createUnresolvedSymlinkArtifact(outputRoot, "k8-opt/bin/link");
    firstLink.getPath().getParentDirectory().createDirectoryAndParents();
    firstLink.getPath().createSymbolicLink(firstTarget);
    expectedSecondTarget.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(expectedSecondTarget, UTF_8, "hello");

    deduplicateWithEmulatedSymlinks(
        pathMappedSpawnWithOutput("k8-fastbuild", firstLink),
        pathMappedSpawnWithOutput("k8-opt", secondLink));

    assertThat(secondLink.getPath().readSymbolicLink())
        .isEqualTo(expectedSecondTarget.asFragment());
  }

  @Test
  public void pathMappedActionWithSymlinksInTreeOutputIsDeduplicatedWithEmulatedSymlinks()
      throws Exception {
    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bazel-bin");
    Path firstDir = execRoot.getRelative("bazel-bin/k8-fastbuild/bin/dir");
    Path secondDir = execRoot.getRelative("bazel-bin/k8-opt/bin/dir");
    firstDir.getRelative("subdir").createDirectoryAndParents();
    FileSystemUtils.writeContent(firstDir.getRelative("file"), UTF_8, "hello");
    // Sorted before the target, so that the link can't rely on the order of the directory entries.
    firstDir.getRelative("a_file_link").createSymbolicLink(PathFragment.create("file"));
    firstDir.getRelative("a_dir_link").createSymbolicLink(PathFragment.create("subdir"));
    firstDir.getRelative("subdir/link").createSymbolicLink(PathFragment.create("../file"));
    secondDir.createDirectoryAndParents();

    deduplicateWithEmulatedSymlinks(
        pathMappedSpawnWithTreeOutput("k8-fastbuild", outputRoot),
        pathMappedSpawnWithTreeOutput("k8-opt", outputRoot));

    assertThat(FileSystemUtils.readContent(secondDir.getRelative("a_file_link"), UTF_8))
        .isEqualTo("hello");
    assertThat(secondDir.getRelative("a_dir_link").readSymbolicLink())
        .isEqualTo(secondDir.getRelative("subdir").asFragment());
    assertThat(FileSystemUtils.readContent(secondDir.getRelative("subdir/link"), UTF_8))
        .isEqualTo("hello");
  }

  /**
   * Deduplicates the second spawn against the first one, whose outputs must already exist. Only
   * Bazel emulates symlinks, so the first spawn's outputs can contain native ones.
   */
  private void deduplicateWithEmulatedSymlinks(Spawn firstSpawn, Spawn secondSpawn)
      throws Exception {
    RemoteSpawnCache cache = createRemoteSpawnCache();
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    Mockito.doNothing().when(remoteExecutionService).uploadOutputs(any(), any(), any(), any());

    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build());
    }
    fs.setEmulateSymlinks(true);
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
  }

  @Test
  public void pathMappedActionWithStdoutIsDeduplicated() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    ArtifactRoot outputRoot = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bazel-bin");
    Artifact firstStdout =
        ActionsTestUtil.createArtifact(
            outputRoot, execRoot.getRelative("bazel-bin/k8-fastbuild/bin/stdout"));
    Spawn firstSpawn = pathMappedSpawnWithStdout("k8-fastbuild", firstStdout);
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    Artifact secondStdout =
        ActionsTestUtil.createArtifact(
            outputRoot, execRoot.getRelative("bazel-bin/k8-opt/bin/stdout"));
    Spawn secondSpawn = pathMappedSpawnWithStdout("k8-opt", secondStdout);
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    // Simulate a very slow upload to the remote cache to ensure that the second spawn is
    // deduplicated rather than a cache hit. This is a slight hack, but also avoid introducing
    // concurrency to this test.
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(
            invocationOnMock -> {
              onUploadComplete.set(invocationOnMock.getArgument(2));
              return null;
            })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      FileSystemUtils.writeContent(
          fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/stdout"), UTF_8, "hello stdout");
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build());
    }
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert: the deduplicated spawn's stdout output is populated from the winner's captured
    // stdout even though it is not part of the command's output paths.
    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
    assertThat(
            FileSystemUtils.readContent(
                fs.getPath("/exec/root/bazel-bin/k8-opt/bin/stdout"), UTF_8))
        .isEqualTo("hello stdout");
    assertThat(secondCacheHandle.willStore()).isFalse();
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionIsDeduplicatedWithSpawnOutputModification() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    ActionExecutionMetadata firstExecutionOwner =
        new FakeOwner("Mnemonic", "Progress Message", "//dummy:label") {
          @Override
          public boolean mayModifySpawnOutputsAfterExecution() {
            return true;
          }
        };
    SimpleSpawn firstSpawn = simplePathMappedSpawn("k8-fastbuild", firstExecutionOwner);
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    SimpleSpawn secondSpawn = simplePathMappedSpawn("k8-opt");
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    CountDownLatch enteredWaitForAndReuseOutputs = new CountDownLatch(1);
    CountDownLatch completeWaitForAndReuseOutputs = new CountDownLatch(1);
    CountDownLatch enteredUploadOutputs = new CountDownLatch(1);
    Set<Spawn> spawnsThatWaitedForOutputReuse = ConcurrentHashMap.newKeySet();
    Mockito.doAnswer(
            (Answer<SpawnResult>)
                invocation -> {
                  spawnsThatWaitedForOutputReuse.add(
                      ((RemoteAction) invocation.getArgument(0)).getSpawn());
                  enteredWaitForAndReuseOutputs.countDown();
                  completeWaitForAndReuseOutputs.await();
                  return (SpawnResult) invocation.callRealMethod();
                })
        .when(remoteExecutionService)
        .waitForAndReuseOutputs(any(), any());
    // Simulate a very slow upload to the remote cache to ensure that the second spawn is
    // deduplicated rather than a cache hit. This is a slight hack, but also avoids introducing
    // more concurrency to this test.
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(
            (Answer<Void>)
                invocation -> {
                  enteredUploadOutputs.countDown();
                  onUploadComplete.set(invocation.getArgument(2));
                  return null;
                })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    // Simulate the first spawn writing to the output, but delay its completion.
    CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy);
    FileSystemUtils.writeContent(
        fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/output"), UTF_8, "hello");

    // Start the second spawn and wait for it to deduplicate against the first one.
    AtomicReference<CacheHandle> secondCacheHandleRef = new AtomicReference<>();
    Thread lookupSecondSpawn =
        new Thread(
            () -> {
              try {
                secondCacheHandleRef.set(cache.lookup(secondSpawn, secondPolicy));
              } catch (InterruptedException | IOException | ExecException e) {
                throw new IllegalStateException(e);
              }
            });
    lookupSecondSpawn.start();
    enteredWaitForAndReuseOutputs.await();

    // Complete the first spawn and immediately corrupt its outputs.
    Thread completeFirstSpawn =
        new Thread(
            () -> {
              try {
                firstCacheHandle.store(
                    new SpawnResult.Builder()
                        .setExitCode(0)
                        .setStatus(Status.SUCCESS)
                        .setRunnerName("test")
                        .build());
                FileSystemUtils.writeContent(
                    fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/output"), UTF_8, "corrupted");
              } catch (IOException | ExecException | InterruptedException e) {
                throw new IllegalStateException(e);
              }
            });
    completeFirstSpawn.start();
    // Make it more likely to detect races by waiting for the first spawn to (fake) upload its
    // outputs.
    enteredUploadOutputs.await();

    // Let the second spawn complete its output reuse.
    completeWaitForAndReuseOutputs.countDown();
    lookupSecondSpawn.join();
    CacheHandle secondCacheHandle = secondCacheHandleRef.get();

    completeFirstSpawn.join();

    // assert
    assertThat(spawnsThatWaitedForOutputReuse).containsExactly(secondSpawn);
    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
    assertThat(
            FileSystemUtils.readContent(
                fs.getPath("/exec/root/bazel-bin/k8-opt/bin/output"), UTF_8))
        .isEqualTo("hello");
    assertThat(secondCacheHandle.willStore()).isFalse();
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionWithInMemoryOutputIsDeduplicated() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn firstSpawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    SimpleSpawn secondSpawn = simplePathMappedSpawn("k8-opt");
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    // Simulate a very slow upload to the remote cache to ensure that the second spawn is
    // deduplicated rather than a cache hit. This is a slight hack, but also avoid introducing
    // concurrency to this test.
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(
            invocationOnMock -> {
              onUploadComplete.set(invocationOnMock.getArgument(2));
              return null;
            })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .setInMemoryOutput(
                  firstSpawn.getOutputFiles().getFirst(), ByteString.copyFromUtf8("in-memory"))
              .build());
    }
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert
    ActionInput inMemoryOutput = secondSpawn.getOutputFiles().getFirst();
    assertThat(secondCacheHandle.hasResult()).isTrue();
    assertThat(secondCacheHandle.getResult().getRunnerName()).isEqualTo("deduplicated");
    assertThat(secondCacheHandle.getResult().getInMemoryOutput(inMemoryOutput).toStringUtf8())
        .isEqualTo("in-memory");
    assertThat(execRoot.getRelative(inMemoryOutput.getExecPath()).exists()).isFalse();
    assertThat(secondCacheHandle.willStore()).isFalse();
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void deduplicatedActionWithNonZeroExitCodeIsACacheMiss() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn firstSpawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    SimpleSpawn secondSpawn = simplePathMappedSpawn("k8-opt");
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      FileSystemUtils.writeContent(
          fs.getPath("/exec/root/bazel-bin/k8-fastbuild/bin/output"), UTF_8, "hello");
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(1)
              .setStatus(Status.NON_ZERO_EXIT)
              .setFailureDetail(
                  FailureDetail.newBuilder()
                      .setMessage("test spawn failed")
                      .setSpawn(
                          FailureDetails.Spawn.newBuilder()
                              .setCode(FailureDetails.Spawn.Code.NON_ZERO_EXIT))
                      .build())
              .setRunnerName("test")
              .build());
    }
    Mockito.verify(remoteExecutionService, never()).uploadOutputs(any(), any(), any(), any());
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert
    assertThat(secondCacheHandle.hasResult()).isFalse();
    assertThat(secondCacheHandle.willStore()).isTrue();
    secondCacheHandle.close();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void deduplicatedActionWithMissingOutputIsACacheMiss() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn firstSpawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache firstFakeFileCache = new FakeActionInputFileCache(execRoot);
    firstFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(firstSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext firstPolicy =
        createSpawnExecutionContext(firstSpawn, execRoot, firstFakeFileCache, outErr);

    SimpleSpawn secondSpawn = simplePathMappedSpawn("k8-opt");
    FakeActionInputFileCache secondFakeFileCache = new FakeActionInputFileCache(execRoot);
    secondFakeFileCache.createScratchInput(
        Iterables.getOnlyElement(secondSpawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext secondPolicy =
        createSpawnExecutionContext(secondSpawn, execRoot, secondFakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod().when(remoteExecutionService).waitForAndReuseOutputs(any(), any());
    // Simulate a very slow upload to the remote cache to ensure that the second spawn is
    // deduplicated rather than a cache hit. This is a slight hack, but also avoid introducing
    // concurrency to this test.
    AtomicReference<Runnable> onUploadComplete = new AtomicReference<>();
    Mockito.doAnswer(
            invocationOnMock -> {
              onUploadComplete.set(invocationOnMock.getArgument(2));
              return null;
            })
        .when(remoteExecutionService)
        .uploadOutputs(any(), any(), any(), any());

    // act
    try (CacheHandle firstCacheHandle = cache.lookup(firstSpawn, firstPolicy)) {
      // Do not create the output.
      firstCacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(0)
              .setStatus(Status.SUCCESS)
              .setRunnerName("test")
              .build());
    }
    CacheHandle secondCacheHandle = cache.lookup(secondSpawn, secondPolicy);

    // assert
    assertThat(secondCacheHandle.hasResult()).isFalse();
    assertThat(secondCacheHandle.willStore()).isTrue();
    onUploadComplete.get().run();
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionWithCacheHitRemovesInFlightExecution() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn spawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(spawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext policy =
        createSpawnExecutionContext(spawn, execRoot, fakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doReturn(
            RemoteActionResult.createFromCache(
                CachedActionResult.remote(createSuccessfulResult(spawn))))
        .when(remoteExecutionService)
        .lookupCache(any());
    Mockito.doReturn(null).when(remoteExecutionService).downloadOutputs(any(), any());

    // act
    try (CacheHandle cacheHandle = cache.lookup(spawn, policy)) {
      checkState(cacheHandle.hasResult());
    }

    // assert
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionNotUploadedRemovesInFlightExecution() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn spawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(spawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext policy =
        createSpawnExecutionContext(spawn, execRoot, fakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doCallRealMethod()
        .when(remoteExecutionService)
        .commitResultAndDecideWhetherToUpload(any(), any());

    // act
    try (CacheHandle cacheHandle = cache.lookup(spawn, policy)) {
      cacheHandle.store(
          new SpawnResult.Builder()
              .setExitCode(1)
              .setStatus(Status.NON_ZERO_EXIT)
              .setFailureDetail(
                  FailureDetail.newBuilder()
                      .setMessage("test spawn failed")
                      .setSpawn(
                          FailureDetails.Spawn.newBuilder()
                              .setCode(FailureDetails.Spawn.Code.NON_ZERO_EXIT))
                      .build())
              .setRunnerName("test")
              .build());
    }

    // assert
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionWithCacheIoExceptionRemovesInFlightExecution() throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn spawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(spawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext policy =
        createSpawnExecutionContext(spawn, execRoot, fakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doReturn(
            RemoteActionResult.createFromCache(
                CachedActionResult.remote(ActionResult.getDefaultInstance())))
        .when(remoteExecutionService)
        .lookupCache(any());
    Mockito.doThrow(new IOException()).when(remoteExecutionService).downloadOutputs(any(), any());

    // act
    try (CacheHandle cacheHandle = cache.lookup(spawn, policy)) {
      checkState(!cacheHandle.hasResult());
    }

    // assert
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void pathMappedActionWithCacheCredentialHelperExceptionRemovesInFlightExecution()
      throws Exception {
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();

    SimpleSpawn spawn = simplePathMappedSpawn("k8-fastbuild");
    FakeActionInputFileCache fakeFileCache = new FakeActionInputFileCache(execRoot);
    fakeFileCache.createScratchInput(
        Iterables.getOnlyElement(spawn.getInputFiles().flatten()), "xyz");
    SpawnExecutionContext policy =
        createSpawnExecutionContext(spawn, execRoot, fakeFileCache, outErr);

    RemoteExecutionService remoteExecutionService = cache.getRemoteExecutionService();
    Mockito.doReturn(
            RemoteActionResult.createFromCache(
                CachedActionResult.remote(createSuccessfulResult(spawn))))
        .when(remoteExecutionService)
        .lookupCache(any());
    Mockito.doThrow(new CredentialHelperException("credential helper failed"))
        .when(remoteExecutionService)
        .downloadOutputs(any(), any());

    // act
    assertThrows(ExecException.class, () -> cache.lookup(spawn, policy).close());

    // assert
    assertThat(cache.getInFlightExecutionsSize()).isEqualTo(0);
  }

  @Test
  public void testMaterializeParamFiles() throws Exception {
    testParamFilesAreMaterializedForFlag("--materialize_param_files");
  }

  @Test
  public void testMaterializeParamFilesIsImpliedBySubcommands() throws Exception {
    testParamFilesAreMaterializedForFlag("--subcommands");
  }

  private void testParamFilesAreMaterializedForFlag(String flag) throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    ExecutionOptions executionOptions = Options.parse(ExecutionOptions.class, flag).getOptions();
    var cache = remoteSpawnCacheWithOptions(remoteOptions, executionOptions);

    ImmutableList<String> args = ImmutableList.of("--foo", "--bar");
    ParamFileActionInput input =
        new ParamFileActionInput(
            PathFragment.create("out/param_file"), args, ParameterFile.ParameterFileType.UNQUOTED);
    Spawn spawn =
        new SimpleSpawn(
            new FakeOwner("foo", "bar", "//dummy:label"),
            /* arguments= */ ImmutableList.of(),
            /* environment= */ ImmutableMap.of(),
            /* executionInfo= */ ImmutableMap.of(),
            /* inputs= */ NestedSetBuilder.create(Order.STABLE_ORDER, input),
            /* outputs= */ ImmutableSet.of(),
            ResourceSet.ZERO);
    Path paramFile = execRoot.getRelative("out/param_file");

    ActionResult success = ActionResult.newBuilder().setExitCode(0).build();
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(CachedActionResult.remote(success));
    doReturn(null).when(cache.getRemoteExecutionService()).downloadOutputs(any(), any());

    var policy =
        createSpawnExecutionContext(
            spawn, execRoot, new FakeActionInputFileCache(execRoot), outErr);
    try (CacheHandle secondCacheHandle = cache.lookup(spawn, policy)) {
      assertThat(secondCacheHandle.hasResult()).isTrue();
      assertThat(paramFile.exists()).isTrue();
      try (InputStream inputStream = paramFile.getInputStream()) {
        assertThat(
                new String(ByteStreams.toByteArray(inputStream), StandardCharsets.UTF_8)
                    .split("\n"))
            .asList()
            .containsExactly("--foo", "--bar");
      }
    }
  }

  @Test
  public void missingMandatoryOutputs_noCacheHit() throws Exception {
    // Test that an AC which misses mandatory outputs is correctly ignored.
    // arrange
    RemoteSpawnCache cache = createRemoteSpawnCache();
    when(combinedCache.downloadActionResult(
            any(RemoteActionExecutionContext.class),
            any(),
            /* inlineOutErr= */ eq(false),
            /* inlineOutputFiles= */ eq(ImmutableSet.of())))
        .thenReturn(CachedActionResult.remote(ActionResult.getDefaultInstance()));

    // act
    var cacheHandle = cache.lookup(simpleSpawn, simplePolicy);

    // assert
    assertThat(cacheHandle.hasResult()).isFalse();
    assertThat(cacheHandle.willStore()).isTrue();
  }

  @Test
  public void buildRemoteActionFailure_localFallback() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteLocalFallback(true);
    remoteOptions.setRemoteLocalFallbackForRemoteCache(true);
    remoteOptions.setRemoteAcceptCached(true);

    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);
    RemoteExecutionService service = cache.getRemoteExecutionService();
    doThrow(new RemoteExecutionCapabilitiesException(new IOException("capabilities failed")))
        .when(service)
        .buildRemoteAction(any(), any(), any());

    CacheHandle handle = cache.lookup(simpleSpawn, simplePolicy);

    assertThat(handle.hasResult()).isFalse();
    assertThat(handle.willStore()).isFalse();
    assertThat(handle).isEqualTo(SpawnCache.NO_RESULT_NO_STORE);
  }

  @Test
  public void buildRemoteActionFailure_noLocalFallback_shouldThrow() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteLocalFallback(false);
    remoteOptions.setRemoteAcceptCached(true);

    RemoteSpawnCache cache = remoteSpawnCacheWithOptions(remoteOptions);
    RemoteExecutionService service = cache.getRemoteExecutionService();
    doThrow(new RemoteExecutionCapabilitiesException(new IOException("capabilities failed")))
        .when(service)
        .buildRemoteAction(any(), any(), any());

    assertThrows(ExecException.class, () -> cache.lookup(simpleSpawn, simplePolicy));
  }
}
