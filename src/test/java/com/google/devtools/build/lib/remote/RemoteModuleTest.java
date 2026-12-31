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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static com.google.devtools.build.lib.util.io.CommandExtensionReporter.NO_OP_COMMAND_EXTENSION_REPORTER;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import build.bazel.remote.asset.v1.FetchBlobRequest;
import build.bazel.remote.asset.v1.FetchBlobResponse;
import build.bazel.remote.asset.v1.FetchGrpc.FetchImplBase;
import build.bazel.remote.execution.v2.ActionCacheUpdateCapabilities;
import build.bazel.remote.execution.v2.CacheCapabilities;
import build.bazel.remote.execution.v2.CapabilitiesGrpc.CapabilitiesImplBase;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.DigestFunction.Value;
import build.bazel.remote.execution.v2.ExecutionCapabilities;
import build.bazel.remote.execution.v2.GetCapabilitiesRequest;
import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.remote.execution.v2.SymlinkAbsolutePathStrategy;
import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.auth.Credentials;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.truth.extensions.proto.ProtoTruth;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.authandtls.StaticCredentials;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperEnvironment;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialModule;
import com.google.devtools.build.lib.authandtls.credentialhelper.GetCredentialsResponse;
import com.google.devtools.build.lib.buildtool.BuildRequest;
import com.google.devtools.build.lib.buildtool.BuildRequestOptions;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.ExecutorBuilder;
import com.google.devtools.build.lib.exec.ModuleActionContextRegistry;
import com.google.devtools.build.lib.pkgcache.PackageOptions;
import com.google.devtools.build.lib.remote.RemoteServerCapabilities.ServerCapabilitiesRequirement;
import com.google.devtools.build.lib.remote.circuitbreaker.FailureCircuitBreaker;
import com.google.devtools.build.lib.remote.common.RemoteExecutionCapabilitiesException;
import com.google.devtools.build.lib.remote.disk.DiskCacheGarbageCollector.CollectionPolicy;
import com.google.devtools.build.lib.remote.disk.DiskCacheGarbageCollectorIdleTask;
import com.google.devtools.build.lib.remote.downloader.GrpcRemoteDownloader;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.runtime.BlazeCommand;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.BlazeServerStartupOptions;
import com.google.devtools.build.lib.runtime.BlazeWorkspace;
import com.google.devtools.build.lib.runtime.BlockWaitingModule;
import com.google.devtools.build.lib.runtime.ClientOptions;
import com.google.devtools.build.lib.runtime.Command;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.CommandLinePathFactory;
import com.google.devtools.build.lib.runtime.CommonCommandOptions;
import com.google.devtools.build.lib.runtime.ConfigFlagDefinitions;
import com.google.devtools.build.lib.runtime.commands.BuildCommand;
import com.google.devtools.build.lib.runtime.commands.InfoCommand;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import io.grpc.BindableService;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.ServerInterceptors;
import io.grpc.Status;
import io.grpc.inprocess.InProcessChannelBuilder;
import io.grpc.inprocess.InProcessServerBuilder;
import io.grpc.stub.StreamObserver;
import io.grpc.util.MutableHandlerRegistry;
import io.reactivex.rxjava3.observers.TestObserver;
import java.io.IOException;
import java.net.URI;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.Assert;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RemoteModule}. */
@RunWith(JUnit4.class)
public final class RemoteModuleTest {
  private static final ServerCapabilities CACHE_ONLY_CAPS =
      ServerCapabilities.newBuilder()
          .setLowApiVersion(ApiVersion.low.toSemVer())
          .setHighApiVersion(ApiVersion.high.toSemVer())
          .setCacheCapabilities(
              CacheCapabilities.newBuilder()
                  .addDigestFunctions(Value.SHA256)
                  .setActionCacheUpdateCapabilities(
                      ActionCacheUpdateCapabilities.newBuilder().setUpdateEnabled(true).build())
                  .setSymlinkAbsolutePathStrategy(SymlinkAbsolutePathStrategy.Value.ALLOWED)
                  .build())
          .build();

  private static final ServerCapabilities EXEC_AND_CACHE_CAPS =
      ServerCapabilities.newBuilder()
          .setLowApiVersion(ApiVersion.low.toSemVer())
          .setHighApiVersion(ApiVersion.high.toSemVer())
          .setExecutionCapabilities(
              ExecutionCapabilities.newBuilder()
                  .setExecEnabled(true)
                  .setDigestFunction(Value.SHA256)
                  .build())
          .setCacheCapabilities(
              CacheCapabilities.newBuilder().addDigestFunctions(Value.SHA256).build())
          .build();

  private static final ServerCapabilities EXEC_ONLY_CAPS =
      ServerCapabilities.newBuilder()
          .setLowApiVersion(ApiVersion.low.toSemVer())
          .setHighApiVersion(ApiVersion.high.toSemVer())
          .setExecutionCapabilities(
              ExecutionCapabilities.newBuilder()
                  .setExecEnabled(true)
                  .setDigestFunction(Value.SHA256)
                  .build())
          .build();

  @FunctionalInterface
  private interface WorkspaceInitializer {
    void initialize(Scratch scratch) throws IOException;
  }

  private static BlazeWorkspace createTestWorkspace(
      RemoteModule remoteModule, WorkspaceInitializer workspaceInitializer)
      throws IOException, AbruptExitException {
    String productName = "bazel";
    Scratch scratch = new Scratch(new InMemoryFileSystem(DigestHashFunction.SHA256));
    ServerDirectories serverDirectories =
        new ServerDirectories(
            scratch.dir("install"), scratch.dir("output"), scratch.dir("user_root"));
    Path workspacePath = scratch.dir("/workspace");
    workspaceInitializer.initialize(scratch);

    BlazeRuntime runtime =
        new BlazeRuntime.Builder()
            .setProductName(productName)
            .setFileSystem(scratch.getFileSystem())
            .setServerDirectories(serverDirectories)
            .setStartupOptionsProvider(
                OptionsParser.builder().optionsClasses(BlazeServerStartupOptions.class).build())
            .addBlazeModule(new CredentialModule())
            .addBlazeModule(remoteModule)
            .addBlazeModule(new BlockWaitingModule())
            .build();

    BlazeDirectories directories =
        new BlazeDirectories(serverDirectories, workspacePath, productName);
    return runtime.initWorkspace(directories, BinTools.empty(directories));
  }

  private static CommandEnvironment initCommand(
      BlazeWorkspace workspace, RemoteOptions remoteOptions) throws AbruptExitException {
    return initCommand(workspace, remoteOptions, BuildCommand.class);
  }

  private static CommandEnvironment initCommand(
      BlazeWorkspace workspace,
      RemoteOptions remoteOptions,
      Class<? extends BlazeCommand> commandClass)
      throws AbruptExitException {
    CoreOptions coreOptions = Options.getDefaults(CoreOptions.class);
    CommonCommandOptions commonCommandOptions = Options.getDefaults(CommonCommandOptions.class);
    PackageOptions packageOptions = Options.getDefaults(PackageOptions.class);
    ClientOptions clientOptions = Options.getDefaults(ClientOptions.class);
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestOptions testOptions = Options.getDefaults(TestOptions.class);

    AuthAndTLSOptions authAndTLSOptions = Options.getDefaults(AuthAndTLSOptions.class);

    OptionsParsingResult options = mock(OptionsParsingResult.class);
    when(options.getOptions(CoreOptions.class)).thenReturn(coreOptions);
    when(options.getOptions(CommonCommandOptions.class)).thenReturn(commonCommandOptions);
    when(options.getOptions(PackageOptions.class)).thenReturn(packageOptions);
    when(options.getOptions(ClientOptions.class)).thenReturn(clientOptions);
    when(options.getOptions(RemoteOptions.class)).thenReturn(remoteOptions);
    when(options.getOptions(AuthAndTLSOptions.class)).thenReturn(authAndTLSOptions);
    when(options.getOptions(ExecutionOptions.class)).thenReturn(executionOptions);
    when(options.getOptions(TestOptions.class)).thenReturn(testOptions);

    Command command = commandClass.getAnnotation(Command.class);
    return workspace.initCommand(
        command,
        options,
        InvocationPolicy.getDefaultInstance(),
        /* warnings= */ new ArrayList<>(),
        /* waitTimeInMs= */ 0,
        /* commandStartTime= */ 0,
        /* idleTaskResultsFromPreviousIdlePeriod= */ ImmutableList.of(),
        /* shutdownReasonConsumer= */ s -> {},
        /* commandExtensions= */ ImmutableList.of(),
        NO_OP_COMMAND_EXTENSION_REPORTER,
        /* attemptNumber= */ 1,
        /* buildRequestIdOverride= */ null,
        ConfigFlagDefinitions.NONE);
  }

  static class CapabilitiesImpl extends CapabilitiesImplBase {

    private int requestCount;
    private final ServerCapabilities caps;

    CapabilitiesImpl(ServerCapabilities caps) {
      this.caps = caps;
    }

    @Override
    public void getCapabilities(
        GetCapabilitiesRequest request, StreamObserver<ServerCapabilities> responseObserver) {
      ++requestCount;
      responseObserver.onNext(caps);
      responseObserver.onCompleted();
    }

    int getRequestCount() {
      return requestCount;
    }
  }

  private static Server createFakeServer(String serverName, BindableService... services) {
    MutableHandlerRegistry executionServerRegistry = new MutableHandlerRegistry();
    for (BindableService service : services) {
      executionServerRegistry.addService(ServerInterceptors.intercept(service));
    }
    return InProcessServerBuilder.forName(serverName)
        .fallbackHandlerRegistry(executionServerRegistry)
        .directExecutor()
        .build();
  }

  private static String uniqueServerName(String prefix) {
    return prefix + "-" + InProcessServerBuilder.generateName();
  }

  private static RemoteOptions parseRemoteOptions(String... args) throws Exception {
    OptionsParser parser = OptionsParser.builder().optionsClasses(RemoteOptions.class).build();
    parser.parse(args);
    return parser.getOptions(RemoteOptions.class);
  }

  // Each test case uses its own in-process server names. RemoteModule connects to its endpoints
  // in the background and retries failed GetCapabilities calls. Such a retry can outlive its test
  // case, and it must not reach a server that a later test case starts.
  private final String executionServerName = uniqueServerName("execution-server");
  private final String cacheServerName = uniqueServerName("cache-server");
  private final String downloaderServerName = uniqueServerName("downloader-server");
  private final String outputServiceServerName = uniqueServerName("output-service");

  private RemoteModule remoteModule;
  private ChannelFactory channelFactory;
  private RemoteOptions remoteOptions;
  private Map<String, Map<String, ?>> serviceConfigsByTarget;
  private List<ManagedChannel> createdChannels;

  @Before
  public void initialize() {
    serviceConfigsByTarget = Collections.synchronizedMap(new HashMap<>());
    createdChannels = new CopyOnWriteArrayList<>();
    remoteModule = new RemoteModule();
    channelFactory =
        (target, proxy, options, interceptors, serviceConfig) -> {
          serviceConfigsByTarget.put(target, serviceConfig);
          ManagedChannel channel = InProcessChannelBuilder.forName(target).directExecutor().build();
          createdChannels.add(channel);
          return channel;
        };
    remoteModule.setChannelFactory(channelFactory);
    remoteOptions = Options.getDefaults(RemoteOptions.class);
  }

  private GoogleChannelConnectionFactory connectionFactory(
      ChannelFactory channels, ListenableFuture<ServerCapabilities> reply) {
    var client = mock(RemoteServerCapabilities.class);
    when(client.get(any())).thenReturn(reply);
    return new GoogleChannelConnectionFactory(
        channels,
        cacheServerName,
        /* proxy= */ null,
        remoteOptions,
        ImmutableMap.of(),
        Options.getDefaults(AuthAndTLSOptions.class),
        ImmutableList.of(),
        /* maxConcurrency= */ 1,
        mock(Reporter.class),
        client,
        Value.SHA256,
        ServerCapabilitiesRequirement.CACHE);
  }

  @Test
  public void disposingConnectionCreationCancelsPendingCapabilitiesRpc() {
    var reply = SettableFuture.<ServerCapabilities>create();
    var connection = connectionFactory(channelFactory, reply).create().test().assertEmpty();

    connection.dispose();

    assertThat(reply.isCancelled()).isTrue();
    assertThat(createdChannels.getFirst().isShutdown()).isTrue();
  }

  @Test
  public void successfulSetupLeavesChannelOpenForSubscriber() {
    var reply = SettableFuture.<ServerCapabilities>create();
    var subscriber = connectionFactory(channelFactory, reply).create().test().assertEmpty();

    reply.set(CACHE_ONLY_CAPS);
    var channel = subscriber.assertValueCount(1).values().getFirst().getChannel();
    try {
      subscriber.dispose();
      assertThat(channel.isShutdown()).isFalse();
    } finally {
      channel.shutdownNow();
    }
  }

  @Test
  public void failedCapabilitiesCheckReleasesChannel() {
    var reply = SettableFuture.<ServerCapabilities>create();
    var connection = connectionFactory(channelFactory, reply).create().test().assertEmpty();

    reply.setException(new IOException("unavailable"));

    connection.assertError(RemoteExecutionCapabilitiesException.class);
    assertThat(createdChannels.getFirst().isShutdown()).isTrue();
  }

  @Test
  public void cancellationDuringNewChannelReleasesChannel() {
    var subscriber = new TestObserver<>();
    ChannelFactory cancelBeforeReturn =
        (target, proxy, options, interceptors, serviceConfig) -> {
          var channel =
              channelFactory.newChannel(target, proxy, options, interceptors, serviceConfig);
          subscriber.dispose();
          return channel;
        };

    connectionFactory(cancelBeforeReturn, SettableFuture.create()).create().subscribe(subscriber);

    subscriber.assertEmpty();
    assertThat(createdChannels.getFirst().isShutdown()).isTrue();
  }

  @Test
  public void capabilitiesHandshakeRemainsInFlightAfterSubscriberReturns() throws Exception {
    var reply = SettableFuture.<ServerCapabilities>create();
    var factory = connectionFactory(channelFactory, reply);
    var trace =
        RemoteTrace.record(
            profiler -> {
              var connection = factory.create().test().assertEmpty();
              try (var scope = profiler.profile("other work")) {
                reply.set(CACHE_ONLY_CAPS);
              }
              connection.assertComplete().assertNoErrors();
              connection.values().getFirst().getChannel().shutdownNow();
            });

    assertThat(trace.laneOf("getAndVerifyServerCapabilities"))
        .isNotEqualTo(trace.laneOf("other work"));
  }

  @Test
  public void remoteGrpcServiceConfig_passesRemoteTimeoutConfigToChannelFactory() throws Exception {
    CapabilitiesImpl cacheCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions =
          parseRemoteOptions("--remote_cache=" + cacheServerName, "--remote_timeout=123s");

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
      assertThat(serviceConfigsByTarget.get(cacheServerName))
          .isEqualTo(RemoteGrpcServiceConfig.create(Duration.ofSeconds(123)));
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void remoteGrpcServiceConfig_passesUserSuppliedJsonFileToChannelFactory()
      throws Exception {
    CapabilitiesImpl cacheCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions =
          parseRemoteOptions(
              "--remote_cache=" + cacheServerName,
              "--remote_grpc_service_config=service_config.json");

      beforeCommand(
          scratch ->
              scratch.file(
                  "/workspace/service_config.json",
                  """
                  {
                    "methodConfig": [
                      {
                        "name": [{"service": "google.bytestream.ByteStream"}],
                        "timeout": "3.500s"
                      }
                    ]
                  }
                  """));

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
      assertThat(serviceConfigsByTarget.get(cacheServerName))
          .containsExactly(
              "methodConfig",
              ImmutableList.of(
                  ImmutableMap.of(
                      "name",
                      ImmutableList.of(ImmutableMap.of("service", "google.bytestream.ByteStream")),
                      "timeout",
                      "3.500s")));
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_none() throws Exception {
    // Test that Bazel doesn't issue GetCapabilities calls if the requirement is NONE.
    // Regression test for https://github.com/bazelbuild/bazel/issues/20342.
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    CapabilitiesImpl cacheCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);
      remoteOptions.setRemoteDownloader(cacheServerName);

      beforeCommand();

      // Wait for the channel to be connected.
      var downloader = (GrpcRemoteDownloader) remoteModule.getRemoteDownloader();
      var unused = downloader.getChannel().withChannelBlocking(ch -> new Object());

      // Remote downloader uses Remote Asset API, and Bazel doesn't have any capability requirement
      // on the endpoint. Expecting the request count is 0.
      assertThat(cacheCapabilitiesImpl.getRequestCount()).isEqualTo(0);

      // Retrieve the execution capabilities so that the asynchronous task that eagerly requests
      // them doesn't leak and accidentally interfere with other test cases.
      ProtoTruth.assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS.getCacheCapabilities());

      assertCircuitBreakerInstance();
    } finally {
      executionServer.shutdownNow();
      cacheServer.shutdownNow();

      executionServer.awaitTermination();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_executionAndCacheForSingleEndpoint() throws Exception {
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS.getCacheCapabilities());
      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getRemoteExecutionClient()
                  .getServerCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS);
      assertThat(Thread.interrupted()).isFalse();
      assertThat(executionServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      executionServer.shutdownNow();
      executionServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_cacheOnlyEndpoint() throws Exception {
    CapabilitiesImpl cacheServerCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheServerCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteCache(cacheServerName);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
      assertThat(Thread.interrupted()).isFalse();
      assertThat(cacheServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_executionAndCacheForDifferentEndpoints() throws Exception {
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    CapabilitiesImpl cacheServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheServerCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);
      remoteOptions.setRemoteCache(cacheServerName);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS.getCacheCapabilities());
      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getRemoteExecutionClient()
                  .getServerCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS);
      assertThat(Thread.interrupted()).isFalse();
      assertThat(executionServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertThat(cacheServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      executionServer.shutdownNow();
      cacheServer.shutdownNow();

      executionServer.awaitTermination();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_executionOnlyAndCacheOnlyEndpoints() throws Exception {
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_ONLY_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    CapabilitiesImpl cacheServerCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheServerCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);
      remoteOptions.setRemoteCache(cacheServerName);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getRemoteExecutionClient()
                  .getServerCapabilities())
          .isEqualTo(EXEC_ONLY_CAPS);
      assertThat(Thread.interrupted()).isFalse();
      assertThat(executionServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertThat(cacheServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      executionServer.shutdownNow();
      cacheServer.shutdownNow();

      executionServer.awaitTermination();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testNetrc_netrcWithoutRemoteCache() throws Exception {
    String netrc = "/.netrc";
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Scratch scratch = new Scratch(fileSystem);
    scratch.file(netrc, "machine foo.example.org login baruser password barpass");
    AuthAndTLSOptions authAndTLSOptions = Options.getDefaults(AuthAndTLSOptions.class);
    Cache<URI, GetCredentialsResponse> credentialCache = Caffeine.newBuilder().build();

    Credentials credentials =
        RemoteModule.createCredentials(
            CredentialHelperEnvironment.newBuilder()
                .setEventReporter(new Reporter(EventBusEventHandler.createWithNewEventBus()))
                .setWorkspacePath(fileSystem.getPath("/workspace"))
                .setClientEnvironment(() -> ImmutableMap.of("NETRC", netrc))
                .setHelperExecutionTimeout(Duration.ZERO)
                .build(),
            credentialCache,
            new CommandLinePathFactory(fileSystem, ImmutableMap.of()),
            fileSystem,
            authAndTLSOptions,
            remoteOptions);

    assertThat(credentials).isNotNull();
    assertThat(credentials.getRequestMetadata(URI.create("https://foo.example.org"))).isNotEmpty();
    assertThat(credentials.getRequestMetadata(URI.create("https://bar.example.org"))).isEmpty();
  }

  @Test
  public void testCacheCapabilities_propagatedToRemoteCache() throws Exception {
    CapabilitiesImpl cacheServerCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheServerCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteCache(cacheServerName);

      beforeCommand();

      assertThat(Thread.interrupted()).isFalse();
      RemoteActionContextProvider actionContextProvider = remoteModule.getActionContextProvider();
      assertThat(actionContextProvider).isNotNull();
      assertThat(actionContextProvider.getCombinedCache()).isNotNull();
      assertThat(actionContextProvider.getCombinedCache().getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void testCacheCapabilities_propagatedToRemoteExecutionCache() throws Exception {
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);

      beforeCommand();

      assertThat(Thread.interrupted()).isFalse();
      RemoteActionContextProvider actionContextProvider = remoteModule.getActionContextProvider();
      assertThat(actionContextProvider).isNotNull();
      assertThat(actionContextProvider.getCombinedCache()).isNotNull();
      assertThat(actionContextProvider.getCombinedCache().getRemoteCacheCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS.getCacheCapabilities());
    } finally {
      executionServer.shutdownNow();
      executionServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_executionAndCacheForSingleEndpointWithCircuitBreaker()
      throws Exception {
    CapabilitiesImpl executionServerCapabilitiesImpl = new CapabilitiesImpl(EXEC_AND_CACHE_CAPS);
    Server executionServer = createFakeServer(executionServerName, executionServerCapabilitiesImpl);
    executionServer.start();

    try {
      remoteOptions.setRemoteExecutor(executionServerName);
      remoteOptions.setCircuitBreakerStrategy(RemoteOptions.CircuitBreakerStrategy.FAILURE);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getRemoteExecutionClient()
                  .getServerCapabilities())
          .isEqualTo(EXEC_AND_CACHE_CAPS);
      assertThat(Thread.interrupted()).isFalse();
      assertThat(executionServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      executionServer.shutdownNow();
      executionServer.awaitTermination();
    }
  }

  @Test
  public void testVerifyCapabilities_cacheOnlyEndpointWithCircuitBreaker() throws Exception {
    CapabilitiesImpl cacheServerCapabilitiesImpl = new CapabilitiesImpl(CACHE_ONLY_CAPS);
    Server cacheServer = createFakeServer(cacheServerName, cacheServerCapabilitiesImpl);
    cacheServer.start();

    try {
      remoteOptions.setRemoteCache(cacheServerName);
      remoteOptions.setCircuitBreakerStrategy(RemoteOptions.CircuitBreakerStrategy.FAILURE);

      beforeCommand();

      assertThat(
              remoteModule
                  .getActionContextProvider()
                  .getCombinedCache()
                  .getRemoteCacheCapabilities())
          .isEqualTo(CACHE_ONLY_CAPS.getCacheCapabilities());
      assertThat(Thread.interrupted()).isFalse();
      assertThat(cacheServerCapabilitiesImpl.getRequestCount()).isEqualTo(1);
      assertCircuitBreakerInstance();
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void remoteDownloaderFailures_doNotTripRemoteCacheCircuitBreaker() throws Exception {
    Server cacheServer = createFakeServer(cacheServerName, new CapabilitiesImpl(CACHE_ONLY_CAPS));
    cacheServer.start();
    Server downloaderServer =
        createFakeServer(
            downloaderServerName,
            new FetchImplBase() {
              @Override
              public void fetchBlob(
                  FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
                responseObserver.onError(Status.UNAVAILABLE.asRuntimeException());
              }
            });
    downloaderServer.start();

    try {
      remoteOptions =
          parseRemoteOptions(
              "--remote_cache=" + cacheServerName,
              "--experimental_remote_downloader=" + downloaderServerName,
              "--experimental_circuit_breaker_strategy=failure",
              "--remote_retries=0");

      CommandEnvironment env = beforeCommand();
      awaitChannelsConnected();

      var downloader = (GrpcRemoteDownloader) remoteModule.getRemoteDownloader();
      Path destination = env.getWorkingDirectory().getRelative("downloaded");
      // Enough failures to trip a breaker at the default threshold.
      int downloads = 2 * remoteOptions.getRemoteMinFailCountToComputeFailureRate();
      for (int i = 0; i < downloads; i++) {
        Assert.assertThrows(
            IOException.class,
            () ->
                downloader.download(
                    ImmutableList.of(URI.create("https://example.com/archive.tar.gz")),
                    ImmutableMap.of(),
                    StaticCredentials.EMPTY,
                    Optional.empty(),
                    /* canonicalId= */ "",
                    destination,
                    env.getReporter(),
                    ImmutableMap.of(),
                    Optional.empty(),
                    "context"));
      }

      Retrier.CircuitBreaker cacheCircuitBreaker =
          ((GrpcCacheClient)
                  remoteModule.getActionContextProvider().getCombinedCache().remoteCacheClient)
              .getRetrier()
              .getCircuitBreaker();
      assertThat(cacheCircuitBreaker.state()).isEqualTo(Retrier.CircuitBreaker.State.ACCEPT_CALLS);

      afterCommand(env);
    } finally {
      cacheServer.shutdownNow();
      downloaderServer.shutdownNow();
      cacheServer.awaitTermination();
      downloaderServer.awaitTermination();
    }
  }

  @Test
  public void bazelOutputService_noRemoteCache_exit() throws Exception {
    Server outputServiceService = createFakeServer(outputServiceServerName);
    try {
      remoteOptions.setRemoteOutputService(outputServiceServerName);

      var exception = Assert.assertThrows(AbruptExitException.class, this::beforeCommand);

      assertThat(exception).hasMessageThat().contains("--experimental_remote_output_service");
    } finally {
      outputServiceService.shutdownNow();
      outputServiceService.awaitTermination();
    }
  }

  @Test
  public void diskCacheGarbageCollectionIdleTask_disabled() throws Exception {
    var diskCacheDir = TestUtils.createUniqueTmpDir(null);
    remoteOptions.setDiskCache(diskCacheDir.asFragment());

    var env = beforeCommand();

    assertThat(env.getIdleTasks()).isEmpty();
  }

  @Test
  public void diskCacheGarbageCollectionIdleTask_enabled() throws Exception {
    var diskCacheDir = TestUtils.createUniqueTmpDir(null);
    remoteOptions.setDiskCache(diskCacheDir.asFragment());
    remoteOptions.setDiskCacheGcIdleDelay(Duration.ofMinutes(2));
    remoteOptions.setDiskCacheGcMaxSize(1234567890L);
    remoteOptions.setDiskCacheGcMaxAge(Duration.ofDays(7));

    var env = beforeCommand();

    assertThat(env.getIdleTasks()).hasSize(1);
    assertThat(env.getIdleTasks().get(0)).isInstanceOf(DiskCacheGarbageCollectorIdleTask.class);
    var idleTask = (DiskCacheGarbageCollectorIdleTask) env.getIdleTasks().get(0);
    assertThat(idleTask.delay()).isEqualTo(Duration.ofMinutes(2));
    assertThat(idleTask.getGarbageCollector().getRoot().getPathString())
        .isEqualTo(diskCacheDir.getPathString());
    assertThat(idleTask.getGarbageCollector().getPolicy())
        .isEqualTo(new CollectionPolicy(Optional.of(1234567890L), Optional.of(Duration.ofDays(7))));
  }

  @Test
  public void repositoryRemoteHelpersFactory_initializedForDiskCacheOnlyPath() throws Exception {
    // Regression test: non-gRPC caches must still register the
    // RepositoryRemoteHelpersFactory delegate so repo rules can use the remote
    // contents cache.
    var diskCacheDir = TestUtils.createUniqueTmpDir(null);
    remoteOptions.setDiskCache(diskCacheDir.asFragment());

    beforeCommand();

    assertThat(remoteModule.getRepositoryRemoteHelpersFactoryDelegate().createRepoContentsCache())
        .isNotNull();
  }

  @CanIgnoreReturnValue
  private CommandEnvironment beforeCommand() throws IOException, AbruptExitException {
    return beforeCommand(scratch -> {});
  }

  @CanIgnoreReturnValue
  private CommandEnvironment beforeCommand(WorkspaceInitializer workspaceInitializer)
      throws IOException, AbruptExitException {
    return beforeCommand(createTestWorkspace(remoteModule, workspaceInitializer));
  }

  @CanIgnoreReturnValue
  private CommandEnvironment beforeCommand(BlazeWorkspace workspace) throws AbruptExitException {
    return beforeCommand(workspace, BuildCommand.class);
  }

  @CanIgnoreReturnValue
  private CommandEnvironment beforeCommand(
      BlazeWorkspace workspace, Class<? extends BlazeCommand> commandClass)
      throws AbruptExitException {
    CommandEnvironment env = initCommand(workspace, remoteOptions, commandClass);
    env.getRuntime().getBlazeModule(BlockWaitingModule.class).beforeCommand(env);
    remoteModule.beforeCommand(env);
    env.throwPendingException();
    return env;
  }

  /** Runs the remote module's after-command cleanup and waits for it to complete. */
  private void afterCommand(CommandEnvironment env) throws AbruptExitException {
    remoteModule.afterCommand();
    env.getRuntime().getBlazeModule(BlockWaitingModule.class).afterCommand();
  }

  @Test
  public void successiveCommands_keepOnlyPreviousOutputChecker() throws Exception {
    Server cacheServer = createFakeServer(cacheServerName, new CapabilitiesImpl(CACHE_ONLY_CAPS));
    cacheServer.start();

    try {
      BlazeWorkspace workspace = createTestWorkspace(remoteModule, scratch -> {});
      remoteOptions =
          parseRemoteOptions(
              "--remote_cache=" + cacheServerName, "--remote_download_outputs=toplevel");
      var execRoot =
          ArtifactRoot.asDerivedRoot(
              new InMemoryFileSystem(DigestHashFunction.SHA256).getPath("/execroot"),
              ArtifactRoot.RootType.OUTPUT,
              "out");
      var firstOutput = ActionsTestUtil.createArtifact(execRoot, "first");
      var secondOutput = ActionsTestUtil.createArtifact(execRoot, "second");
      var metadata =
          FileArtifactValue.createForRemoteFile(
              new byte[] {1, 2, 3}, /* size= */ 3, /* locationIndex= */ 1);

      var firstEnv = beforeCommand(workspace);
      var firstChecker = remoteModule.getRemoteOutputChecker();
      firstChecker.addOutputToDownload(firstOutput);
      afterCommand(firstEnv);

      var secondEnv = beforeCommand(workspace);
      var secondChecker = remoteModule.getRemoteOutputChecker();
      assertThat(secondChecker.getLastRemoteOutputChecker()).isSameInstanceAs(firstChecker);
      assertThat(secondChecker.shouldTrustMetadata(firstOutput, metadata)).isFalse();
      secondChecker.addOutputToDownload(secondOutput);
      afterCommand(secondEnv);

      var thirdEnv = beforeCommand(workspace);
      var thirdChecker = remoteModule.getRemoteOutputChecker();
      assertThat(thirdChecker.getLastRemoteOutputChecker()).isSameInstanceAs(secondChecker);
      assertThat(secondChecker.getLastRemoteOutputChecker()).isNull();
      assertThat(thirdChecker.shouldTrustMetadata(secondOutput, metadata)).isFalse();
      assertThat(thirdChecker.shouldTrustMetadata(firstOutput, metadata)).isTrue();
      afterCommand(thirdEnv);
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void nonBuildingCommand_keepsOutputCheckerOfPreviousBuild() throws Exception {
    // A command that executes no actions (e.g. info) neither completes targets nor downloads
    // outputs, so it must not be compared against the previous build nor stand in for it when the
    // next build runs. See https://github.com/bazelbuild/bazel/issues/32363.
    Server cacheServer = createFakeServer(cacheServerName, new CapabilitiesImpl(CACHE_ONLY_CAPS));
    cacheServer.start();

    try {
      BlazeWorkspace workspace = createTestWorkspace(remoteModule, scratch -> {});
      remoteOptions =
          parseRemoteOptions(
              "--remote_cache=" + cacheServerName, "--remote_download_outputs=toplevel");
      var execRoot =
          ArtifactRoot.asDerivedRoot(
              new InMemoryFileSystem(DigestHashFunction.SHA256).getPath("/execroot"),
              ArtifactRoot.RootType.OUTPUT,
              "out");
      var output = ActionsTestUtil.createArtifact(execRoot, "output");
      var metadata =
          FileArtifactValue.createForRemoteFile(
              new byte[] {1, 2, 3}, /* size= */ 3, /* locationIndex= */ 1);

      var buildEnv = beforeCommand(workspace, BuildCommand.class);
      var buildChecker = remoteModule.getRemoteOutputChecker();
      buildChecker.addOutputToDownload(output);
      afterCommand(buildEnv);

      var infoEnv = beforeCommand(workspace, InfoCommand.class);
      var infoChecker = remoteModule.getRemoteOutputChecker();
      assertThat(infoChecker).isNotNull();
      assertThat(infoChecker.getLastRemoteOutputChecker()).isNull();
      afterCommand(infoEnv);

      var nextBuildEnv = beforeCommand(workspace, BuildCommand.class);
      var nextBuildChecker = remoteModule.getRemoteOutputChecker();
      assertThat(nextBuildChecker.getLastRemoteOutputChecker()).isSameInstanceAs(buildChecker);
      assertThat(nextBuildChecker.shouldTrustMetadata(output, metadata)).isFalse();
      afterCommand(nextBuildEnv);
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  /** Waits for the eagerly created channels of the current command to be connected. */
  private void awaitChannelsConnected() throws Exception {
    var combinedCache = remoteModule.getActionContextProvider().getCombinedCache();
    if (combinedCache != null) {
      var _ = combinedCache.getRemoteCacheCapabilities();
    }
    if (remoteModule.getRemoteDownloader() instanceof GrpcRemoteDownloader downloader) {
      var _ = downloader.getChannel().withChannelBlocking(ch -> new Object());
    }
  }

  @Test
  public void remoteDownloader_separateEndpoint_channelsAreClosedAfterCommand() throws Exception {
    Server cacheServer = createFakeServer(cacheServerName, new CapabilitiesImpl(CACHE_ONLY_CAPS));
    cacheServer.start();
    Server downloaderServer = createFakeServer(downloaderServerName);
    downloaderServer.start();

    try {
      remoteOptions.setRemoteCache(cacheServerName);
      remoteOptions.setRemoteDownloader(downloaderServerName);

      var env = beforeCommand();
      awaitChannelsConnected();
      assertThat(createdChannels).hasSize(2);

      afterCommand(env);

      for (ManagedChannel channel : createdChannels) {
        assertThat(channel.isTerminated()).isTrue();
      }
    } finally {
      cacheServer.shutdownNow();
      downloaderServer.shutdownNow();
      cacheServer.awaitTermination();
      downloaderServer.awaitTermination();
    }
  }

  @Test
  public void remoteDownloader_sharedEndpoint_channelIsClosedOnceCacheIsReleased()
      throws Exception {
    Server cacheServer = createFakeServer(cacheServerName, new CapabilitiesImpl(CACHE_ONLY_CAPS));
    cacheServer.start();

    try {
      remoteOptions.setRemoteCache(cacheServerName);
      remoteOptions.setRemoteDownloader(cacheServerName);

      var env = beforeCommand();
      awaitChannelsConnected();
      assertThat(createdChannels).hasSize(1);
      ManagedChannel channel = createdChannels.get(0);

      // Retain the cache beyond the end of the command, as e.g. the artifact uploader of an
      // asynchronous BES upload does.
      var combinedCache = remoteModule.getActionContextProvider().getCombinedCache();
      combinedCache.retain();
      afterCommand(env);

      // Closing the downloader must not shut down the channel it shares with the cache.
      assertThat(channel.isShutdown()).isFalse();

      combinedCache.release();

      assertThat(channel.isTerminated()).isTrue();
    } finally {
      cacheServer.shutdownNow();
      cacheServer.awaitTermination();
    }
  }

  @Test
  public void executorService_withoutBuildRequestOptions_preservesPoolSize() throws Exception {
    var executor = remoteModule.getExecutorService();
    int jobs = executor.getCorePoolSize() + 1;
    executor.setMaximumPoolSize(jobs);
    executor.setCorePoolSize(jobs);
    remoteOptions.setDiskCache(PathFragment.EMPTY_FRAGMENT);

    // The test command's options do not include BuildRequestOptions.
    beforeCommand();

    assertThat(executor.getCorePoolSize()).isEqualTo(jobs);
    assertThat(executor.getMaximumPoolSize()).isEqualTo(jobs);
  }

  @Test
  public void diskCache_defaultLocation_resolvesToOutputUserRoot() throws Exception {
    remoteOptions.setDiskCache(PathFragment.EMPTY_FRAGMENT);

    var env = beforeCommand();

    // The disk cache should be resolved to <outputUserRoot>/cache/disk.
    Path outputUserRoot = env.getDirectories().getServerDirectories().getOutputUserRoot();
    PathFragment resolved = remoteOptions.getDiskCachePath(outputUserRoot);
    assertThat(resolved).isNotNull();
    assertThat(resolved.getPathString())
        .isEqualTo(outputUserRoot.getRelative("cache/disk").getPathString());
    assertThat(resolved.isAbsolute()).isTrue();
  }

  @Test
  public void diskCache_defaultLocation_withGarbageCollection() throws Exception {
    remoteOptions.setDiskCache(PathFragment.EMPTY_FRAGMENT);
    remoteOptions.setDiskCacheGcIdleDelay(Duration.ofMinutes(2));
    remoteOptions.setDiskCacheGcMaxSize(1234567890L);

    var env = beforeCommand();

    Path outputUserRoot = env.getDirectories().getServerDirectories().getOutputUserRoot();
    Path expectedPath = outputUserRoot.getRelative("cache/disk");
    assertThat(env.getIdleTasks()).hasSize(1);
    assertThat(env.getIdleTasks().get(0)).isInstanceOf(DiskCacheGarbageCollectorIdleTask.class);
    var idleTask = (DiskCacheGarbageCollectorIdleTask) env.getIdleTasks().get(0);
    assertThat(idleTask.getGarbageCollector().getRoot().getPathString())
        .isEqualTo(expectedPath.getPathString());
  }

  @Test
  public void diskCacheUnset_disablesDiskCache() throws Exception {
    remoteOptions.setDiskCache(null);

    var env = beforeCommand();

    assertThat(remoteOptions.getDiskCache()).isNull();
    assertThat(env.getIdleTasks()).isEmpty();
  }

  private void assertCircuitBreakerInstance() {
    RemoteActionContextProvider actionContextProvider = remoteModule.getActionContextProvider();
    assertThat(actionContextProvider).isNotNull();

    Retrier.CircuitBreaker circuitBreaker;
    if (actionContextProvider.getCombinedCache() != null) {
      circuitBreaker =
          ((GrpcCacheClient) actionContextProvider.getCombinedCache().remoteCacheClient)
              .getRetrier()
              .getCircuitBreaker();
    } else if (actionContextProvider.getRemoteExecutionClient() != null) {
      circuitBreaker =
          ((GrpcRemoteExecutor) actionContextProvider.getRemoteExecutionClient())
              .getRetrier()
              .getCircuitBreaker();
    } else {
      // no remote cache or execution configured, circuitBreaker is null
      return;
    }

    if (remoteOptions.getCircuitBreakerStrategy() == RemoteOptions.CircuitBreakerStrategy.FAILURE) {
      assertThat(circuitBreaker).isInstanceOf(FailureCircuitBreaker.class);
    }
    if (remoteOptions.getCircuitBreakerStrategy() == null) {
      assertThat(circuitBreaker).isEqualTo(Retrier.ALLOW_ALL_CALLS);
    }
  }

  @Test
  public void openRpcLogFile_firstAttempt_doesNotRenameExistingFile() throws Exception {
    Scratch scratch = new Scratch(new InMemoryFileSystem(DigestHashFunction.SHA256));
    Path log = scratch.file("/workspace/grpc.log", "stale contents");

    RemoteModule.openRpcLogFile(log, /* attemptNumber= */ 1).close();

    // Attempt 1 is a fresh build: the log is (re)created at the base path and nothing is preserved.
    assertThat(log.exists()).isTrue();
    assertThat(scratch.resolve("/workspace/grpc.log.1").exists()).isFalse();
  }

  @Test
  public void openRpcLogFile_retry_preservesPreviousAttemptLog() throws Exception {
    Scratch scratch = new Scratch(new InMemoryFileSystem(DigestHashFunction.SHA256));
    Path log = scratch.file("/workspace/grpc.log", "attempt 1 contents");

    RemoteModule.openRpcLogFile(log, /* attemptNumber= */ 2).close();

    // The retry must not clobber the previous attempt's log: it is renamed aside, and a fresh log
    // is opened at the base path for the new attempt.
    Path preserved = scratch.resolve("/workspace/grpc.log.1");
    assertThat(preserved.exists()).isTrue();
    assertThat(preserved.getFileSize()).isGreaterThan(0L);
    assertThat(log.exists()).isTrue();
  }

  @Test
  public void openRpcLogFile_retry_keepsSpecialFileAtOriginalPath() throws Exception {
    PathFragment logPath = PathFragment.create("/workspace/grpc.log");
    Scratch scratch =
        new Scratch(
            new InMemoryFileSystem(DigestHashFunction.SHA256) {
              @Override
              public boolean isSpecialFile(PathFragment path, boolean followSymlinks) {
                return path.equals(logPath);
              }
            });
    Path log = scratch.file(logPath.getPathString());

    RemoteModule.openRpcLogFile(log, /* attemptNumber= */ 2).close();

    assertThat(log.exists()).isTrue();
    assertThat(scratch.resolve("/workspace/grpc.log.1").exists()).isFalse();
  }

  @Test
  public void computeActionExecutionSalt_remoteEndpointOrInstanceChanges_doesNotChange()
      throws Exception {
    RemoteOptions baseOptions =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance1");
    String baseSalt = RemoteModule.computeActionExecutionSalt(baseOptions);
    assertThat(RemoteModule.computeActionExecutionSalt(null)).isNotEqualTo(baseSalt);
    assertThat(RemoteModule.computeActionExecutionSalt(parseRemoteOptions()))
        .isNotEqualTo(baseSalt);
    assertThat(
            RemoteModule.computeActionExecutionSalt(
                parseRemoteOptions(
                    "--remote_cache=grpc://cache1",
                    "--remote_default_exec_properties=OSFamily=linux")))
        .isNotEqualTo(baseSalt);

    RemoteOptions changedInstanceName =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance2");
    assertThat(RemoteModule.computeActionExecutionSalt(changedInstanceName)).isEqualTo(baseSalt);

    RemoteOptions changedRemoteCache =
        parseRemoteOptions(
            "--remote_cache=grpc://cache2",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance1");
    assertThat(RemoteModule.computeActionExecutionSalt(changedRemoteCache)).isEqualTo(baseSalt);

    RemoteOptions changedRemoteExecutor =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec2",
            "--remote_instance_name=instance1");
    assertThat(RemoteModule.computeActionExecutionSalt(changedRemoteExecutor)).isEqualTo(baseSalt);

    RemoteOptions changedRemoteDownloader =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance1",
            "--remote_downloader=grpc://downloader1");
    assertThat(RemoteModule.computeActionExecutionSalt(changedRemoteDownloader))
        .isEqualTo(baseSalt);

    RemoteOptions changedBytestreamPrefix =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance1",
            "--remote_bytestream_uri_prefix=host/instance2");
    assertThat(RemoteModule.computeActionExecutionSalt(changedBytestreamPrefix))
        .isEqualTo(baseSalt);

    RemoteOptions changedRemoteProxy =
        parseRemoteOptions(
            "--remote_cache=grpc://cache1",
            "--remote_executor=grpc://exec1",
            "--remote_instance_name=instance1",
            "--remote_proxy=unix:/socket2");
    assertThat(RemoteModule.computeActionExecutionSalt(changedRemoteProxy)).isEqualTo(baseSalt);
  }

  @Test
  public void buildComplete_clearsKnownMissingCasDigestsAndForwardsInterruption() throws Exception {
    remoteOptions.setDiskCache(PathFragment.EMPTY_FRAGMENT);
    var env = beforeCommand();
    try {
      Digest missingDigest = Digest.newBuilder().setHash("abc").setSizeBytes(3).build();
      remoteModule.getKnownMissingCasDigests().add(missingDigest);

      BuildResult successResult = new BuildResult(/* startTimeMillis= */ 0);
      successResult.setDetailedExitCode(DetailedExitCode.success());
      BuildResult interruptedResult = new BuildResult(/* startTimeMillis= */ 0);
      interruptedResult.setInterrupted();

      // Without analysis or execution, knownMissingCasDigests is preserved even on success.
      for (String flag : ImmutableList.of("--nobuild", "--noanalyze")) {
        OptionsParser optionsParser =
            OptionsParser.builder().optionsClasses(BuildRequestOptions.class).build();
        optionsParser.parse(flag);
        when(env.getOptions().getOptions(BuildRequestOptions.class))
            .thenReturn(optionsParser.getOptions(BuildRequestOptions.class));
        remoteModule.buildComplete(successResult);
        assertThat(remoteModule.getKnownMissingCasDigests()).containsExactly(missingDigest);
      }

      // Before RemoteExecutionService is lazily created, interruption does not instantiate it.
      remoteModule.buildComplete(interruptedResult);
      assertThat(remoteModule.getActionContextProvider().isBuildInterrupted()).isFalse();

      // With the execution phase enabled, knownMissingCasDigests is cleared only on success.
      when(env.getOptions().getOptions(BuildRequestOptions.class))
          .thenReturn(Options.getDefaults(BuildRequestOptions.class));
      remoteModule.buildComplete(new BuildResult(/* startTimeMillis= */ 0));
      assertThat(remoteModule.getKnownMissingCasDigests()).containsExactly(missingDigest);

      remoteModule.buildComplete(successResult);
      assertThat(remoteModule.getKnownMissingCasDigests()).isEmpty();

      BuildRequest request = mock(BuildRequest.class);
      remoteModule.executorInit(env, request, new ExecutorBuilder());
      remoteModule.registerActionContexts(ModuleActionContextRegistry.builder(), env, request);

      remoteModule.buildComplete(interruptedResult);
      assertThat(remoteModule.getActionContextProvider().isBuildInterrupted()).isTrue();
    } finally {
      afterCommand(env);
    }
  }
}
