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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.remote.util.Futures.getFromFuture;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.NANOSECONDS;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;
import static org.mockito.AdditionalAnswers.answerVoid;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.Action;
import build.bazel.remote.execution.v2.ActionCacheGrpc.ActionCacheImplBase;
import build.bazel.remote.execution.v2.ActionResult;
import build.bazel.remote.execution.v2.ChunkingFunction;
import build.bazel.remote.execution.v2.Command;
import build.bazel.remote.execution.v2.ContentAddressableStorageGrpc.ContentAddressableStorageImplBase;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.DigestFunction;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.DirectoryNode;
import build.bazel.remote.execution.v2.FileNode;
import build.bazel.remote.execution.v2.FindMissingBlobsRequest;
import build.bazel.remote.execution.v2.FindMissingBlobsResponse;
import build.bazel.remote.execution.v2.GetActionResultRequest;
import build.bazel.remote.execution.v2.RequestMetadata;
import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.remote.execution.v2.SplitBlobRequest;
import build.bazel.remote.execution.v2.SplitBlobResponse;
import build.bazel.remote.execution.v2.Tree;
import build.bazel.remote.execution.v2.UpdateActionResultRequest;
import com.github.luben.zstd.Zstd;
import com.github.luben.zstd.ZstdOutputStream;
import com.google.bytestream.ByteStreamGrpc.ByteStreamImplBase;
import com.google.bytestream.ByteStreamProto.QueryWriteStatusRequest;
import com.google.bytestream.ByteStreamProto.QueryWriteStatusResponse;
import com.google.bytestream.ByteStreamProto.ReadRequest;
import com.google.bytestream.ByteStreamProto.ReadResponse;
import com.google.bytestream.ByteStreamProto.WriteRequest;
import com.google.bytestream.ByteStreamProto.WriteResponse;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.common.io.CountingOutputStream;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.ListeningScheduledExecutorService;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.authandtls.CallCredentialsProvider;
import com.google.devtools.build.lib.authandtls.GoogleAuthUtils;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.remote.RemoteRetrier.ExponentialBackoff;
import com.google.devtools.build.lib.remote.Retrier.Backoff;
import com.google.devtools.build.lib.remote.common.ActionKey;
import com.google.devtools.build.lib.remote.common.BlobNotSplittableException;
import com.google.devtools.build.lib.remote.common.OutputDigestMismatchException;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemotePathResolver;
import com.google.devtools.build.lib.remote.merkletree.MerkleTree;
import com.google.devtools.build.lib.remote.merkletree.MerkleTreeComputer;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.util.DigestOutputStream;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TestUtils;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.gson.JsonObject;
import com.google.protobuf.ByteString;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import io.grpc.BindableService;
import io.grpc.CallCredentials;
import io.grpc.CallOptions;
import io.grpc.Channel;
import io.grpc.ClientCall;
import io.grpc.ClientInterceptor;
import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.Status;
import io.grpc.inprocess.InProcessChannelBuilder;
import io.grpc.inprocess.InProcessServerBuilder;
import io.grpc.stub.ServerCallStreamObserver;
import io.grpc.stub.StreamObserver;
import io.grpc.util.MutableHandlerRegistry;
import io.reactivex.rxjava3.core.Single;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.mockito.ArgumentMatchers;
import org.mockito.Mockito;
import org.mockito.invocation.InvocationOnMock;
import org.mockito.stubbing.Answer;

/** Tests for {@link GrpcCacheClient}. */
@RunWith(TestParameterInjector.class)
public class GrpcCacheClientTest {
  private static final DigestUtil DIGEST_UTIL =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);

  private FileSystem fs;
  private Path execRoot;
  private FileOutErr outErr;
  private FakeActionInputFileCache fakeFileCache;
  private final MutableHandlerRegistry serviceRegistry = new MutableHandlerRegistry();
  private final String fakeServerName = "fake server for " + getClass();
  private Server fakeServer;
  private RemoteActionExecutionContext context;
  private RemotePathResolver remotePathResolver;
  private ListeningScheduledExecutorService retryService;
  private final ArrayList<ReferenceCountedChannel> channels = new ArrayList<>();

  private GrpcCacheClient newClient() throws IOException {
    return newClient(Options.getDefaults(RemoteOptions.class));
  }

  private GrpcCacheClient newClient(RemoteOptions remoteOptions) throws IOException {
    return newClient(remoteOptions, () -> new ExponentialBackoff(remoteOptions));
  }

  private GrpcCacheClient newClient(RemoteOptions remoteOptions, Supplier<Backoff> backoffSupplier)
      throws IOException {
    return newClient(remoteOptions, backoffSupplier, ImmutableList.of());
  }

  private GrpcCacheClient newClient(
      RemoteOptions remoteOptions,
      Supplier<Backoff> backoffSupplier,
      ImmutableList<ClientInterceptor> extraInterceptors)
      throws IOException {
    return newClient(
        remoteOptions,
        TestUtils.newRemoteRetrier(
            backoffSupplier, RemoteRetrier.EXPERIMENTAL_GRPC_RESULT_CLASSIFIER, retryService),
        extraInterceptors,
        /* maxConcurrency= */ 100,
        /* maxConnections= */ 0);
  }

  private GrpcCacheClient newClient(
      RemoteOptions remoteOptions,
      RemoteRetrier retrier,
      ImmutableList<ClientInterceptor> extraInterceptors,
      int maxConcurrency,
      int maxConnections)
      throws IOException {
    AuthAndTLSOptions authTlsOptions = Options.getDefaults(AuthAndTLSOptions.class);
    authTlsOptions.setUseGoogleDefaultCredentials(true);
    authTlsOptions.setGoogleCredentials("/execroot/main/creds.json");
    authTlsOptions.setGoogleAuthScopes(ImmutableList.of("dummy.scope"));

    JsonObject json = new JsonObject();
    json.addProperty("type", "authorized_user");
    json.addProperty("client_id", "some_client");
    json.addProperty("client_secret", "foo");
    json.addProperty("refresh_token", "bar");
    Scratch scratch = new Scratch();
    scratch.file(authTlsOptions.getGoogleCredentials(), json.toString());

    CallCredentialsProvider callCredentialsProvider;
    try (InputStream in = scratch.resolve(authTlsOptions.getGoogleCredentials()).getInputStream()) {
      callCredentialsProvider =
          GoogleAuthUtils.newCallCredentialsProvider(
              GoogleAuthUtils.newGoogleCredentialsFromFile(
                  in, authTlsOptions.getGoogleAuthScopes()));
    }
    CallCredentials creds = callCredentialsProvider.getCallCredentials();

    ReferenceCountedChannel channel =
        new ReferenceCountedChannel(
            new ChannelConnectionWithServerCapabilitiesFactory() {
              @Override
              public Single<ChannelConnectionWithServerCapabilities> create() {
                InProcessChannelBuilder channelBuilder =
                    InProcessChannelBuilder.forName(fakeServerName)
                        .directExecutor()
                        .intercept(new CallCredentialsInterceptor(creds))
                        .intercept(TracingMetadataUtils.newCacheHeadersInterceptor(remoteOptions));
                extraInterceptors.forEach(channelBuilder::intercept);
                ManagedChannel ch = channelBuilder.build();
                return Single.just(
                    new ChannelConnectionWithServerCapabilities(
                        ch, Single.just(ServerCapabilities.getDefaultInstance())));
              }

              @Override
              public int maxConcurrency() {
                return maxConcurrency;
              }
            },
            maxConnections);
    channels.add(channel);
    return new GrpcCacheClient(
        channel, callCredentialsProvider, remoteOptions, retrier, DIGEST_UTIL);
  }

  private static byte[] downloadBlob(
      RemoteActionExecutionContext context, GrpcCacheClient cacheClient, Digest digest)
      throws IOException, InterruptedException {
    try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
      getFromFuture(cacheClient.downloadBlob(context, digest, out));
      return out.toByteArray();
    }
  }

  private static class CallCredentialsInterceptor implements ClientInterceptor {
    private final CallCredentials credentials;

    public CallCredentialsInterceptor(CallCredentials credentials) {
      this.credentials = credentials;
    }

    @Override
    public <RequestT, ResponseT> ClientCall<RequestT, ResponseT> interceptCall(
        MethodDescriptor<RequestT, ResponseT> method, CallOptions callOptions, Channel next) {
      assertThat(callOptions.getCredentials()).isEqualTo(credentials);
      // Remove the call credentials to allow testing with dummy ones.
      return next.newCall(method, callOptions.withCallCredentials(null));
    }
  }

  @Before
  public final void setUp() throws Exception {
    // Use a mutable service registry for later registering the service impl for each test case.
    fakeServer =
        InProcessServerBuilder.forName(fakeServerName)
            .fallbackHandlerRegistry(serviceRegistry)
            .directExecutor()
            .build()
            .start();
    Chunker.setDefaultChunkSizeForTesting(1000); // Enough for everything to be one chunk.
    fs = new InMemoryFileSystem(new JavaClock(), DigestHashFunction.SHA256);
    execRoot = fs.getPath("/execroot/main");
    execRoot.createDirectoryAndParents();
    fakeFileCache = new FakeActionInputFileCache(execRoot);
    remotePathResolver = RemotePathResolver.createDefault(execRoot);

    Path stdout = fs.getPath("/tmp/stdout");
    Path stderr = fs.getPath("/tmp/stderr");
    stdout.getParentDirectory().createDirectoryAndParents();
    stderr.getParentDirectory().createDirectoryAndParents();
    outErr = new FileOutErr(stdout, stderr);
    RequestMetadata metadata =
        TracingMetadataUtils.buildMetadata("none", "none", Digest.getDefaultInstance().getHash());
    context =
        RemoteActionExecutionContext.create(
            mock(Spawn.class), mock(SpawnExecutionContext.class), metadata);
    retryService = MoreExecutors.listeningDecorator(Executors.newScheduledThreadPool(1));
  }

  @After
  public void tearDown() throws Exception {
    channels.forEach(ReferenceCountedChannel::release);
    retryService.shutdownNow();
    retryService.awaitTermination(
        com.google.devtools.build.lib.testutil.TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS);

    fakeServer.shutdownNow();
    fakeServer.awaitTermination();
  }

  @Test
  public void testVirtualActionInputSupport() throws Exception {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    RemoteExecutionCache client =
        new RemoteExecutionCache(
            newClient(options),
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());
    PathFragment execPath = PathFragment.create("my/exec/path");
    var virtualActionInput =
        new VirtualActionInput() {
          @Override
          public String getExecPathString() {
            return execPath.getPathString();
          }

          @Override
          public PathFragment getExecPath() {
            return execPath;
          }

          @Override
          public void writeTo(OutputStream out) throws IOException {
            // Use a fixed seed to ensure deterministic content across multiple calls.
            var random = new Random(123456);
            // Use primes to exercise chunking logic. Keeping the full output in memory requires at
            // least 64MB of heap.
            for (int i = 0; i < 1031; i++) {
              byte[] bytes = new byte[65537];
              random.nextBytes(bytes);
              out.write(bytes);
            }
          }
        };
    var merkleTreeComputer =
        new MerkleTreeComputer(DIGEST_UTIL, client, "buildRequestId", "commandId");
    var spawn = new SpawnBuilder().withInput(virtualActionInput).build();
    var merkleTree =
        (MerkleTree.Uploadable)
            merkleTreeComputer.buildForSpawn(
                spawn,
                ImmutableSet.of(),
                /* scrubber= */ null,
                context.getSpawnExecutionContext(),
                MerkleTreeComputer.BlobPolicy.KEEP);
    Digest digest = DIGEST_UTIL.compute(virtualActionInput);

    // Add a fake CAS that responds saying that the above virtual action input is missing
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            responseObserver.onNext(
                FindMissingBlobsResponse.newBuilder().addMissingBlobDigests(digest).build());
            responseObserver.onCompleted();
          }
        });

    var serviceError = new AtomicReference<Throwable>();
    var countingOut = new CountingOutputStream(OutputStream.nullOutputStream());
    var digestOut =
        new DigestOutputStream(DigestHashFunction.SHA256.getHashFunction(), countingOut);
    var sawFinalChunk = new CountDownLatch(1);
    var delayFinalChunk = new CountDownLatch(1);
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public StreamObserver<WriteRequest> write(
              final StreamObserver<WriteResponse> responseObserver) {
            return new StreamObserver<>() {
              final AtomicBoolean firstRequest = new AtomicBoolean(true);

              @Override
              public void onNext(WriteRequest request) {
                try {
                  if (firstRequest.getAndSet(false)) {
                    assertThat(request.getResourceName()).contains(digest.getHash());
                  }
                  assertThat(request.getWriteOffset()).isEqualTo(countingOut.getCount());
                  try {
                    request.getData().newInput().transferTo(digestOut);
                  } catch (IOException e) {
                    throw new IllegalStateException(e);
                  }
                  if (countingOut.getCount() == digest.getSizeBytes()) {
                    sawFinalChunk.countDown();
                    delayFinalChunk.await();
                    assertThat(request.getFinishWrite()).isTrue();
                  } else {
                    assertThat(request.getFinishWrite()).isFalse();
                  }
                } catch (Throwable t) {
                  if (t instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                  }
                  serviceError.set(t);
                  responseObserver.onError(Status.INTERNAL.withCause(t).asRuntimeException());
                }
              }

              @Override
              public void onCompleted() {
                responseObserver.onNext(
                    WriteResponse.newBuilder().setCommittedSize(digest.getSizeBytes()).build());
                responseObserver.onCompleted();
              }

              @Override
              public void onError(Throwable t) {
                serviceError.set(t);
              }
            };
          }
        });

    System.gc();
    var usedMemoryBefore = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();

    var uploadError = new AtomicReference<Throwable>();
    var uploadThread =
        Thread.ofPlatform()
            .start(
                () -> {
                  try {
                    client.ensureInputsPresent(
                        context, merkleTree, ImmutableMap.of(), /* force= */ true);
                  } catch (Throwable e) {
                    if (e instanceof InterruptedException) {
                      Thread.currentThread().interrupt();
                    }
                    uploadError.set(e);
                  }
                });

    sawFinalChunk.await();
    System.gc();
    var usedMemoryAfter = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();

    delayFinalChunk.countDown();
    uploadThread.join();

    if (uploadError.get() != null) {
      throw new AssertionError(uploadError.get());
    }
    if (serviceError.get() != null) {
      throw new AssertionError(serviceError.get());
    }
    assertThat(digestOut.digest()).isEqualTo(digest);
    // Ensure that memory usage didn't spike by the size of the virtual input (about 64MB).
    assertThat(usedMemoryAfter - usedMemoryBefore).isLessThan(10 * 1024 * 1024);
  }

  @Test
  public void downloadBlob_cancelled_cancelRequest() throws IOException {
    // Test that if the download future is cancelled, the download itself is also cancelled.

    // arrange
    Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    AtomicBoolean cancelled = new AtomicBoolean();
    // Mock a byte stream whose read method never finish.
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            ((ServerCallStreamObserver<ReadResponse>) responseObserver)
                .setOnCancelHandler(() -> cancelled.set(true));
          }
        });
    GrpcCacheClient cacheClient = newClient();

    // act
    try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
      ListenableFuture<Void> download = cacheClient.downloadBlob(context, digest, out);
      download.cancel(/* mayInterruptIfRunning= */ true);
    }

    // assert
    assertThat(cancelled.get()).isTrue();
  }

  @Test
  public void testChunkerResetAfterError() throws Exception {
    // arrange
    GrpcCacheClient client = newClient();
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public StreamObserver<WriteRequest> write(
              StreamObserver<WriteResponse> responseObserver) {
            return new StreamObserver<WriteRequest>() {
              @Override
              public void onNext(WriteRequest request) {
                responseObserver.onError(Status.DATA_LOSS.asRuntimeException());
              }

              @Override
              public void onCompleted() {}

              @Override
              public void onError(Throwable t) {}
            };
          }
        });
    byte[] data = new byte[20];
    Digest digest = DIGEST_UTIL.compute(data);
    CountDownLatch latch = new CountDownLatch(1);
    Chunker chunker =
        new Chunker(
            () ->
                new ByteArrayInputStream(data) {

                  @Override
                  public void close() throws IOException {
                    super.close();
                    latch.countDown();
                  }
                },
            data.length,
            2,
            false);

    // act
    Throwable t =
        assertThrows(ExecutionException.class, client.uploadChunker(context, digest, chunker)::get);

    // assert
    assertThat(Status.fromThrowable(t.getCause()).getCode()).isEqualTo(Status.Code.DATA_LOSS);
    latch.await();
  }

  @Test
  public void testDownloadEmptyBlob() throws Exception {
    GrpcCacheClient client = newClient();
    Digest emptyDigest = DIGEST_UTIL.compute(new byte[0]);
    // Will not call the mock Bytestream interface at all.
    assertThat(downloadBlob(context, client, emptyDigest)).isEmpty();
  }

  @Test
  public void testDownloadBlobSingleChunk() throws Exception {
    GrpcCacheClient client = newClient();
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName().contains(digest.getHash())).isTrue();
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("abcdefg")).build());
            responseObserver.onCompleted();
          }
        });
    assertThat(new String(downloadBlob(context, client, digest), UTF_8)).isEqualTo("abcdefg");
  }

  @Test
  public void testDownloadBlobMultipleChunks() throws Exception {
    GrpcCacheClient client = newClient();
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName().contains(digest.getHash())).isTrue();
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("abc")).build());
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("def")).build());
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("g")).build());
            responseObserver.onCompleted();
          }
        });
    assertThat(new String(downloadBlob(context, client, digest), UTF_8)).isEqualTo("abcdefg");
  }

  @Test
  public void testDownloadAllResults() throws Exception {
    // arrange
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    Digest fooDigest = DIGEST_UTIL.computeAsUtf8("foo-contents");
    Digest barDigest = DIGEST_UTIL.computeAsUtf8("bar-contents");
    Digest emptyDigest = DIGEST_UTIL.compute(new byte[0]);
    serviceRegistry.addService(
        new FakeImmutableCacheByteStreamImpl(fooDigest, "foo-contents", barDigest, "bar-contents"));

    // act
    getFromFuture(combinedCache.downloadFile(context, execRoot.getRelative("a/foo"), fooDigest));
    getFromFuture(
        combinedCache.downloadFile(context, execRoot.getRelative("b/empty"), emptyDigest));
    getFromFuture(combinedCache.downloadFile(context, execRoot.getRelative("a/bar"), barDigest));

    // assert
    Path path2 = execRoot.getRelative("a/foo");
    assertThat(DIGEST_UTIL.compute(path2, path2.stat())).isEqualTo(fooDigest);
    Path path1 = execRoot.getRelative("b/empty");
    assertThat(DIGEST_UTIL.compute(path1, path1.stat())).isEqualTo(emptyDigest);
    Path path = execRoot.getRelative("a/bar");
    assertThat(DIGEST_UTIL.compute(path, path.stat())).isEqualTo(barDigest);
  }

  @Test
  public void testUploadDirectory() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest fooDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("a/foo"), "xyz");
    final Digest quxDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar/qux"), "abc");
    final Digest barDigest =
        fakeFileCache.createScratchInputDirectory(
            ActionInputHelper.fromPath("bar"),
            Tree.newBuilder()
                .setRoot(
                    Directory.newBuilder()
                        .addFiles(
                            FileNode.newBuilder()
                                .setIsExecutable(true)
                                .setName("qux")
                                .setDigest(quxDigest)
                                .build())
                        .build())
                .build());
    final Path fooFile = execRoot.getRelative("a/foo");
    final Path quxFile = execRoot.getRelative("bar/qux");
    quxFile.setExecutable(true);
    final Path barDir = execRoot.getRelative("bar");
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            assertThat(request.getBlobDigestsList())
                .containsAtLeast(fooDigest, quxDigest, barDigest);
            // Nothing is missing.
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        });
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(request.getActionResult());
            responseObserver.onCompleted();
          }
        });

    ActionResult result = uploadDirectory(combinedCache, ImmutableList.<Path>of(fooFile, barDir));
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    // output files will have permission 0555 after action execution regardless the current
    // permission
    expectedResult
        .addOutputFilesBuilder()
        .setPath("a/foo")
        .setDigest(fooDigest)
        .setIsExecutable(true);
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(result).isEqualTo(expectedResult.build());
  }

  @Test
  public void testUploadDirectoryEmpty() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest barDigest =
        fakeFileCache.createScratchInputDirectory(
            ActionInputHelper.fromPath("bar"),
            Tree.newBuilder().setRoot(Directory.newBuilder().build()).build());
    final Path barDir = execRoot.getRelative("bar");
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            assertThat(request.getBlobDigestsList()).contains(barDigest);
            // Nothing is missing.
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        });
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(request.getActionResult());
            responseObserver.onCompleted();
          }
        });

    ActionResult result = uploadDirectory(combinedCache, ImmutableList.<Path>of(barDir));
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(result).isEqualTo(expectedResult.build());
  }

  @Test
  public void testUploadDirectoryNested() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest wobbleDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar/test/wobble"), "xyz");
    final Digest quxDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar/qux"), "abc");
    final Directory testDirMessage =
        Directory.newBuilder()
            .addFiles(
                FileNode.newBuilder()
                    .setName("wobble")
                    .setDigest(wobbleDigest)
                    .setIsExecutable(true)
                    .build())
            .build();
    final Digest testDigest = DIGEST_UTIL.compute(testDirMessage);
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
        fakeFileCache.createScratchInputDirectory(ActionInputHelper.fromPath("bar"), barTree);
    final Path quxFile = execRoot.getRelative("bar/qux");
    quxFile.setExecutable(true);
    final Path barDir = execRoot.getRelative("bar");
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            assertThat(request.getBlobDigestsList())
                .containsAtLeast(quxDigest, barDigest, wobbleDigest);
            // Nothing is missing.
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        });
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(request.getActionResult());
            responseObserver.onCompleted();
          }
        });

    ActionResult result = uploadDirectory(combinedCache, ImmutableList.of(barDir));
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult
        .addOutputDirectoriesBuilder()
        .setPath("bar")
        .setTreeDigest(barDigest)
        .setIsTopologicallySorted(true);
    assertThat(result).isEqualTo(expectedResult.build());
  }

  private ActionResult upload(
      CombinedCache combinedCache,
      ActionKey actionKey,
      Action action,
      Command command,
      List<Path> outputs)
      throws Exception {
    UploadManifest uploadManifest =
        UploadManifest.create(
            combinedCache.getRemoteCacheCapabilities(),
            combinedCache.digestUtil(),
            remotePathResolver,
            actionKey,
            action,
            command,
            outputs,
            outErr,
            /* exitCode= */ 0,
            /* startTime= */ null,
            /* wallTimeInMs= */ 0,
            /* preserveExecutableBit= */ false);
    return uploadManifest.upload(
        context, combinedCache, NullEventHandler.INSTANCE, /* force= */ false);
  }

  private ActionResult uploadDirectory(CombinedCache combinedCache, List<Path> outputs)
      throws Exception {
    Action action = Action.getDefaultInstance();
    ActionKey actionKey = DIGEST_UTIL.computeActionKey(action);
    Command cmd = Command.getDefaultInstance();
    return upload(combinedCache, actionKey, action, cmd, outputs);
  }

  @Test
  public void extraHeaders() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteHeaders(
        ImmutableList.of(
            Maps.immutableEntry("CommonKey1", "CommonValue1"),
            Maps.immutableEntry("CommonKey2", "CommonValue2")));
    remoteOptions.setRemoteExecHeaders(
        ImmutableList.of(
            Maps.immutableEntry("ExecKey1", "ExecValue1"),
            Maps.immutableEntry("ExecKey2", "ExecValue2")));
    remoteOptions.setRemoteCacheHeaders(
        ImmutableList.of(
            Maps.immutableEntry("CacheKey1", "CacheValue1"),
            Maps.immutableEntry("CacheKey2", "CacheValue2")));

    ServerInterceptor interceptor =
        new ServerInterceptor() {
          @Override
          public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
              ServerCall<ReqT, RespT> call,
              Metadata metadata,
              ServerCallHandler<ReqT, RespT> next) {
            assertThat(
                    metadata.get(Metadata.Key.of("CommonKey1", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo("CommonValue1");
            assertThat(
                    metadata.get(Metadata.Key.of("CommonKey2", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo("CommonValue2");
            assertThat(metadata.get(Metadata.Key.of("CacheKey1", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo("CacheValue1");
            assertThat(metadata.get(Metadata.Key.of("CacheKey2", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo("CacheValue2");
            assertThat(metadata.get(Metadata.Key.of("ExecKey1", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo(null);
            assertThat(metadata.get(Metadata.Key.of("ExecKey2", Metadata.ASCII_STRING_MARSHALLER)))
                .isEqualTo(null);
            return next.startCall(call, metadata);
          }
        };

    BindableService cas =
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        };
    serviceRegistry.addService(cas);
    BindableService actionCache =
        new ActionCacheImplBase() {
          @Override
          public void getActionResult(
              GetActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(ActionResult.getDefaultInstance());
            responseObserver.onCompleted();
          }
        };
    serviceRegistry.addService(ServerInterceptors.intercept(actionCache, interceptor));

    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());
    var unused =
        combinedCache.downloadActionResult(
            context,
            DIGEST_UTIL.asActionKey(DIGEST_UTIL.computeAsUtf8("key")),
            /* inlineOutErr= */ false,
            /* inlineOutputFiles= */ ImmutableSet.of());
  }

  @Test
  public void testUpload() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest fooDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("a/foo"), "xyz");
    final Digest barDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar"), "x");
    final Path fooFile = execRoot.getRelative("a/foo");
    final Path barFile = execRoot.getRelative("bar");
    barFile.setExecutable(true);
    Command command = Command.newBuilder().addOutputFiles("a/foo").build();
    final Digest cmdDigest = DIGEST_UTIL.compute(command.toByteArray());
    Action action = Action.newBuilder().setCommandDigest(cmdDigest).build();
    final Digest actionDigest = DIGEST_UTIL.compute(action.toByteArray());

    outErr.getOutputStream().write("foo out".getBytes(UTF_8));
    outErr.getOutputStream().close();
    outErr.getErrorStream().write("foo err".getBytes(UTF_8));
    outErr.getOutputStream().close();

    Path path1 = outErr.getOutputPath();
    final Digest stdoutDigest = DIGEST_UTIL.compute(path1, path1.stat());
    Path path = outErr.getErrorPath();
    final Digest stderrDigest = DIGEST_UTIL.compute(path, path.stat());

    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            assertThat(request.getBlobDigestsList())
                .containsExactly(
                    cmdDigest, actionDigest, fooDigest, barDigest, stdoutDigest, stderrDigest);
            // Nothing is missing.
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        });
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(request.getActionResult());
            responseObserver.onCompleted();
          }
        });

    ActionResult result =
        upload(
            combinedCache,
            DIGEST_UTIL.asActionKey(actionDigest),
            action,
            command,
            ImmutableList.of(fooFile, barFile));
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    expectedResult.setStdoutDigest(stdoutDigest);
    expectedResult.setStderrDigest(stderrDigest);
    // output files will have permission 0555 after action execution regardless the current
    // permission
    expectedResult
        .addOutputFilesBuilder()
        .setPath("a/foo")
        .setDigest(fooDigest)
        .setIsExecutable(true);
    expectedResult
        .addOutputFilesBuilder()
        .setPath("bar")
        .setDigest(barDigest)
        .setIsExecutable(true);
    assertThat(result).isEqualTo(expectedResult.build());
  }

  @Test
  public void testUploadSplitMissingDigestsCall() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setMaxOutboundMessageSize(80); // Enough for one digest, but not two.
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest fooDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("a/foo"), "xyz");
    final Digest barDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar"), "x");
    final Path fooFile = execRoot.getRelative("a/foo");
    final Path barFile = execRoot.getRelative("bar");
    barFile.setExecutable(true);
    Command command = Command.newBuilder().addOutputFiles("a/foo").build();
    final Digest cmdDigest = DIGEST_UTIL.compute(command.toByteArray());
    Action action = Action.newBuilder().setCommandDigest(cmdDigest).build();
    final Digest actionDigest = DIGEST_UTIL.compute(action.toByteArray());
    AtomicInteger numGetMissingCalls = new AtomicInteger();
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            numGetMissingCalls.incrementAndGet();
            assertThat(request.getBlobDigestsCount()).isEqualTo(1);
            // Nothing is missing.
            responseObserver.onNext(FindMissingBlobsResponse.getDefaultInstance());
            responseObserver.onCompleted();
          }
        });
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onNext(request.getActionResult());
            responseObserver.onCompleted();
          }
        });

    ActionResult result =
        upload(
            combinedCache,
            DIGEST_UTIL.asActionKey(actionDigest),
            action,
            command,
            ImmutableList.of(fooFile, barFile));
    ActionResult.Builder expectedResult = ActionResult.newBuilder();
    // output files will have permission 0555 after action execution regardless the current
    // permission
    expectedResult
        .addOutputFilesBuilder()
        .setPath("a/foo")
        .setDigest(fooDigest)
        .setIsExecutable(true);
    expectedResult
        .addOutputFilesBuilder()
        .setPath("bar")
        .setDigest(barDigest)
        .setIsExecutable(true);
    assertThat(result).isEqualTo(expectedResult.build());
    assertThat(numGetMissingCalls.get()).isEqualTo(4);
  }

  @Test
  public void testUploadCacheMissesWithRetries() throws Exception {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    GrpcCacheClient client = newClient(remoteOptions);
    CombinedCache combinedCache =
        new CombinedCache(
            client,
            /* diskCacheClient= */ null,
            /* symlinkTemplate= */ null,
            DIGEST_UTIL,
            /* chunkingFunction= */ null,
            new ChunkLocationMap());

    final Digest fooDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("a/foo"), "xyz");
    final Digest barDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("bar"), "x");
    final Digest bazDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("baz"), "z");
    final Digest foobarDigest =
        fakeFileCache.createScratchInput(ActionInputHelper.fromPath("foobar"), "foobar");
    final Path fooFile = execRoot.getRelative("a/foo");
    final Path barFile = execRoot.getRelative("bar");
    final Path bazFile = execRoot.getRelative("baz");
    final Path foobarFile = execRoot.getRelative("foobar");
    ActionKey actionKey = DIGEST_UTIL.asActionKey(fooDigest); // Could be any key.
    barFile.setExecutable(true);
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          private int numErrors = 4;

          @Override
          public void findMissingBlobs(
              FindMissingBlobsRequest request,
              StreamObserver<FindMissingBlobsResponse> responseObserver) {
            if (numErrors-- <= 0) {
              // All outputs are missing.
              responseObserver.onNext(
                  FindMissingBlobsResponse.newBuilder()
                      .addMissingBlobDigests(fooDigest)
                      .addMissingBlobDigests(barDigest)
                      .addMissingBlobDigests(bazDigest)
                      .addMissingBlobDigests(foobarDigest)
                      .build());
              responseObserver.onCompleted();
            } else {
              responseObserver.onError(Status.UNAVAILABLE.asRuntimeException());
            }
          }
        });
    ActionResult.Builder rb = ActionResult.newBuilder();
    // output files will have permission 0555 after action execution regardless the current
    // permission
    rb.addOutputFilesBuilder().setPath("a/foo").setDigest(fooDigest).setIsExecutable(true);
    rb.addOutputFilesBuilder().setPath("bar").setDigest(barDigest).setIsExecutable(true);
    rb.addOutputFilesBuilder().setPath("baz").setDigest(bazDigest).setIsExecutable(true);
    rb.addOutputFilesBuilder().setPath("foobar").setDigest(foobarDigest).setIsExecutable(true);
    ActionResult result = rb.build();
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          private int numErrors = 4;

          @Override
          public void updateActionResult(
              UpdateActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            assertThat(request)
                .isEqualTo(
                    UpdateActionResultRequest.newBuilder()
                        .setDigestFunction(DigestFunction.Value.SHA256)
                        .setActionDigest(fooDigest)
                        .setActionResult(result)
                        .build());
            if (numErrors-- <= 0) {
              responseObserver.onNext(result);
              responseObserver.onCompleted();
            } else {
              responseObserver.onError(Status.UNAVAILABLE.asRuntimeException());
            }
          }
        });
    ByteStreamImplBase mockByteStreamImpl = spy(ByteStreamImplBase.class);
    serviceRegistry.addService(mockByteStreamImpl);
    doAnswer(
            new Answer<StreamObserver<WriteRequest>>() {
              private int numErrors = 4;

              @Override
              @SuppressWarnings("unchecked")
              public StreamObserver<WriteRequest> answer(InvocationOnMock invocation) {
                StreamObserver<WriteResponse> responseObserver =
                    (StreamObserver<WriteResponse>) invocation.getArguments()[0];
                return new StreamObserver<WriteRequest>() {
                  @Override
                  public void onNext(WriteRequest request) {
                    numErrors--;
                    if (numErrors >= 0) {
                      responseObserver.onError(Status.UNAVAILABLE.asRuntimeException());
                      return;
                    }
                    assertThat(request.getFinishWrite()).isTrue();
                    String resourceName = request.getResourceName();
                    String dataStr = request.getData().toStringUtf8();
                    int size = 0;
                    if (resourceName.contains(fooDigest.getHash())) {
                      assertThat(dataStr).isEqualTo("xyz");
                      size = 3;
                    } else if (resourceName.contains(barDigest.getHash())) {
                      assertThat(dataStr).isEqualTo("x");
                      size = 1;
                    } else if (resourceName.contains(bazDigest.getHash())) {
                      assertThat(dataStr).isEqualTo("z");
                      size = 1;
                    } else if (resourceName.contains(foobarDigest.getHash())) {
                      responseObserver.onError(Status.ALREADY_EXISTS.asRuntimeException());
                      return;
                    } else {
                      fail("Unexpected resource name in upload: " + resourceName);
                    }
                    responseObserver.onNext(
                        WriteResponse.newBuilder().setCommittedSize(size).build());
                  }

                  @Override
                  public void onCompleted() {
                    responseObserver.onCompleted();
                  }

                  @Override
                  public void onError(Throwable t) {
                    fail("An error occurred: " + t);
                  }
                };
              }
            })
        .when(mockByteStreamImpl)
        .write(any());
    doAnswer(
            answerVoid(
                (QueryWriteStatusRequest request,
                    StreamObserver<QueryWriteStatusResponse> responseObserver) -> {
                  responseObserver.onNext(
                      QueryWriteStatusResponse.newBuilder()
                          .setCommittedSize(0)
                          .setComplete(false)
                          .build());
                  responseObserver.onCompleted();
                }))
        .when(mockByteStreamImpl)
        .queryWriteStatus(any(), any());
    var unused =
        upload(
            combinedCache,
            actionKey,
            Action.getDefaultInstance(),
            Command.getDefaultInstance(),
            ImmutableList.<Path>of(fooFile, barFile, bazFile, foobarFile));
    // 4 times for the errors, 4 times for the successful uploads.
    Mockito.verify(mockByteStreamImpl, Mockito.times(8))
        .write(ArgumentMatchers.<StreamObserver<WriteResponse>>any());
  }

  @Test
  public void testGetCachedActionResultWithRetries() throws Exception {
    GrpcCacheClient client = newClient();
    ActionKey actionKey = DIGEST_UTIL.asActionKey(DIGEST_UTIL.computeAsUtf8("key"));
    serviceRegistry.addService(
        new ActionCacheImplBase() {
          private int numErrors = 4;

          @Override
          public void getActionResult(
              GetActionResultRequest request, StreamObserver<ActionResult> responseObserver) {
            responseObserver.onError(
                (numErrors-- <= 0 ? Status.NOT_FOUND : Status.UNAVAILABLE).asRuntimeException());
          }
        });
    assertThat(
            getFromFuture(
                client.downloadActionResult(
                    context,
                    actionKey,
                    /* inlineOutErr= */ false,
                    /* inlineOutputFiles= */ ImmutableSet.of())))
        .isNull();
  }

  @Test
  public void downloadBlobIsRetriedWithProgress() throws IOException, InterruptedException {
    Backoff mockBackoff = Mockito.mock(Backoff.class);
    GrpcCacheClient client = newClient(Options.getDefaults(RemoteOptions.class), () -> mockBackoff);
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName().contains(digest.getHash())).isTrue();
            ByteString data = ByteString.copyFromUtf8("abcdefg");
            int off = (int) request.getReadOffset();
            if (off == 0) {
              data = data.substring(0, 1);
            } else {
              data = data.substring(off);
            }
            responseObserver.onNext(ReadResponse.newBuilder().setData(data).build());
            if (off == 0) {
              responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
            } else {
              responseObserver.onCompleted();
            }
          }
        });
    assertThat(new String(downloadBlob(context, client, digest), UTF_8)).isEqualTo("abcdefg");
    Mockito.verify(mockBackoff, Mockito.never()).nextDelayMillis(any(Exception.class));
  }

  @Test
  public void downloadBlobIdleTimeoutIsRetriedWithProgress()
      throws IOException, InterruptedException {
    // Unexpected failures without progress should stop immediately. The idle-timeout retry below
    // is allowed only because receiving the prefix resets ProgressiveBackoff.
    Backoff mockBackoff = Mockito.mock(Backoff.class);
    when(mockBackoff.nextDelayMillis(any(Exception.class))).thenReturn(-1L);
    // Capture the interceptor's timer task so the test controls exactly when the stream becomes
    // idle, without involving a real scheduler or wall-clock delay.
    ScheduledExecutorService scheduler = mock(ScheduledExecutorService.class);
    AtomicReference<Runnable> timeoutTask = new AtomicReference<>();
    when(scheduler.schedule(any(Runnable.class), anyLong(), eq(NANOSECONDS)))
        .thenAnswer(
            invocation -> {
              timeoutTask.set(invocation.getArgument(0));
              return mock(ScheduledFuture.class);
            });
    AtomicLong nanoTime = new AtomicLong();
    Duration idleTimeout = Duration.ofSeconds(60);
    RemoteDownloadIdleTimeoutInterceptor idleTimeoutInterceptor =
        new RemoteDownloadIdleTimeoutInterceptor(idleTimeout, scheduler, nanoTime::get);
    GrpcCacheClient client =
        newClient(
            Options.getDefaults(RemoteOptions.class),
            () -> mockBackoff,
            ImmutableList.of(idleTimeoutInterceptor));
    Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    AtomicInteger readCalls = new AtomicInteger();
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName()).contains(digest.getHash());
            ByteString data = ByteString.copyFromUtf8("abcdefg");
            int offset = (int) request.getReadOffset();
            int readCall = readCalls.getAndIncrement();
            if (readCall == 0) {
              // Send a prefix without closing the stream. Only the idle-timeout interceptor can
              // terminate this attempt and cause GrpcCacheClient to retry.
              assertThat(offset).isEqualTo(0);
              responseObserver.onNext(
                  ReadResponse.newBuilder().setData(data.substring(0, 1)).build());
              return;
            }
            // GrpcCacheClient must resume after the byte already written to the output stream.
            assertThat(readCall).isEqualTo(1);
            assertThat(offset).isEqualTo(1);
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(data.substring(offset)).build());
            responseObserver.onCompleted();
          }
        });

    ByteArrayOutputStream out = new ByteArrayOutputStream();
    ListenableFuture<Void> download = client.downloadBlob(context, digest, out);
    assertThat(timeoutTask.get()).isNotNull();

    // Fire the timeout deterministically rather than sleeping for the 60-second production value.
    nanoTime.set(idleTimeout.toNanos());
    timeoutTask.get().run();

    getFromFuture(download);
    assertThat(new String(out.toByteArray(), UTF_8)).isEqualTo("abcdefg");
    assertThat(readCalls.get()).isEqualTo(2);
    Mockito.verify(mockBackoff, Mockito.never()).nextDelayMillis(any(Exception.class));
  }

  @Test
  public void downloadBlobDoesNotRetryZeroLengthRequests()
      throws IOException, InterruptedException {
    Backoff mockBackoff = Mockito.mock(Backoff.class);
    GrpcCacheClient client = newClient(Options.getDefaults(RemoteOptions.class), () -> mockBackoff);
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName()).contains(digest.getHash());
            assertThat(request.getReadOffset()).isEqualTo(0);
            ByteString data = ByteString.copyFromUtf8("abcdefg");
            responseObserver.onNext(ReadResponse.newBuilder().setData(data).build());
            responseObserver.onError(Status.INTERNAL.asException());
          }
        });
    assertThat(new String(downloadBlob(context, client, digest), UTF_8)).isEqualTo("abcdefg");
    Mockito.verify(mockBackoff, Mockito.never()).nextDelayMillis(any(Exception.class));
  }

  @Test
  public void downloadBlobPassesThroughDeadlineExceededWithoutProgress() throws IOException {
    Backoff mockBackoff = Mockito.mock(Backoff.class);
    Mockito.when(mockBackoff.nextDelayMillis(any(Exception.class))).thenReturn(-1L);
    GrpcCacheClient client = newClient(Options.getDefaults(RemoteOptions.class), () -> mockBackoff);
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName().contains(digest.getHash())).isTrue();
            ByteString data = ByteString.copyFromUtf8("abcdefg");
            if (request.getReadOffset() == 0) {
              responseObserver.onNext(
                  ReadResponse.newBuilder().setData(data.substring(0, 2)).build());
            }
            responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
          }
        });
    IOException e = assertThrows(IOException.class, () -> downloadBlob(context, client, digest));
    Status st = Status.fromThrowable(e);
    assertThat(st.getCode()).isEqualTo(Status.Code.DEADLINE_EXCEEDED);
    Mockito.verify(mockBackoff, Mockito.times(1)).nextDelayMillis(any(Exception.class));
  }

  @Test
  public void testDownloadFailsOnDigestMismatch() throws Exception {
    // Test that the download fails when a blob/file has a different content hash than expected.

    GrpcCacheClient client = newClient();
    Digest digest = DIGEST_UTIL.computeAsUtf8("foo");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            ByteString data = ByteString.copyFromUtf8("bar");
            responseObserver.onNext(ReadResponse.newBuilder().setData(data).build());
            responseObserver.onCompleted();
          }
        });
    IOException e = assertThrows(IOException.class, () -> downloadBlob(context, client, digest));
    assertThat(e).hasMessageThat().contains(digest.getHash());
    assertThat(e).hasMessageThat().contains(DIGEST_UTIL.computeAsUtf8("bar").getHash());
  }

  @Test
  public void testDisablingDigestVerification() throws Exception {
    // Test that when digest verification is disabled a corrupted download works.

    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteVerifyDownloads(false);

    GrpcCacheClient client = newClient(remoteOptions);
    Digest digest = DIGEST_UTIL.computeAsUtf8("foo");
    ByteString downloadContents = ByteString.copyFromUtf8("bar");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            responseObserver.onNext(ReadResponse.newBuilder().setData(downloadContents).build());
            responseObserver.onCompleted();
          }
        });

    assertThat(downloadBlob(context, client, digest)).isEqualTo(downloadContents.toByteArray());
  }

  @Test
  public void downloadBlobFailsWhenServerCompletesBeforeExpectedSize() throws IOException {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setRemoteVerifyDownloads(false);
    GrpcCacheClient client = newClient(remoteOptions);
    Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            responseObserver.onNext(
                ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("abc")).build());
            responseObserver.onCompleted();
          }
        });

    OutputDigestMismatchException e =
        assertThrows(
            OutputDigestMismatchException.class, () -> downloadBlob(context, client, digest));
    assertThat(e).hasMessageThat().contains(digest.getHash());
    assertThat(e).hasMessageThat().contains("received 3 bytes");
  }

  @Test
  public void compressedDownloadBlobIsRetriedWithProgress()
      throws IOException, InterruptedException {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setCacheCompression(true);
    options.setCacheCompressionThreshold(0);
    final GrpcCacheClient client = newClient(options);
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    ByteString chunk1 = ByteString.copyFrom(Zstd.compress("abc".getBytes(UTF_8)));
    ByteString chunk2 = ByteString.copyFrom(Zstd.compress("def".getBytes(UTF_8)));
    ByteString chunk3 = ByteString.copyFrom(Zstd.compress("g".getBytes(UTF_8)));
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          private boolean first = true;

          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName()).contains(digest.getHash());
            if (first) {
              first = false;
              responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
              return;
            }
            switch (Math.toIntExact(request.getReadOffset())) {
              case 0:
                responseObserver.onNext(ReadResponse.newBuilder().setData(chunk1).build());
                break;
              case 3:
                responseObserver.onNext(ReadResponse.newBuilder().setData(chunk2).build());
                break;
              case 6:
                responseObserver.onNext(ReadResponse.newBuilder().setData(chunk3).build());
                responseObserver.onCompleted();
                return;
              default:
                throw new IllegalStateException("unexpected offset " + request.getReadOffset());
            }
            responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
          }
        });
    assertThat(new String(downloadBlob(context, client, digest), UTF_8)).isEqualTo("abcdefg");
  }

  @Test
  public void compressedDownloadFailsWhenServerIgnoresReadOffset() throws IOException {
    RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
    remoteOptions.setCacheCompression(true);
    remoteOptions.setCacheCompressionThreshold(0);
    remoteOptions.setRemoteVerifyDownloads(false);
    GrpcCacheClient client = newClient(remoteOptions);
    Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    ByteString compressedPrefix = ByteString.copyFrom(Zstd.compress("abcd".getBytes(UTF_8)));
    ByteString compressedBlob = ByteString.copyFrom(Zstd.compress("abcdefg".getBytes(UTF_8)));
    AtomicInteger readCalls = new AtomicInteger();
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            int readCall = readCalls.getAndIncrement();
            if (readCall == 0) {
              assertThat(request.getReadOffset()).isEqualTo(0);
              responseObserver.onNext(ReadResponse.newBuilder().setData(compressedPrefix).build());
              responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
              return;
            }
            // Simulate a noncompliant compressed ByteStream server that ignores the uncompressed
            // read offset and replays the blob from the beginning.
            assertThat(readCall).isEqualTo(1);
            assertThat(request.getReadOffset()).isEqualTo(4);
            responseObserver.onNext(ReadResponse.newBuilder().setData(compressedBlob).build());
            responseObserver.onCompleted();
          }
        });

    ByteArrayOutputStream out = new ByteArrayOutputStream();
    IOException e =
        assertThrows(
            IOException.class, () -> getFromFuture(client.downloadBlob(context, digest, out)));
    assertThat(e).hasMessageThat().contains("Received more bytes than expected");
    assertThat(out.size()).isAtMost(Math.toIntExact(digest.getSizeBytes()));
    assertThat(readCalls.get()).isEqualTo(2);
  }

  @Test
  public void testCompressedDownload(@TestParameter boolean overThreshold)
      throws IOException, InterruptedException {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setCacheCompression(true);
    options.setCacheCompressionThreshold(100);
    final GrpcCacheClient client = newClient(options);
    final byte[] data =
        overThreshold ? "0123456789".repeat(10).getBytes(UTF_8) : "0123456789".getBytes(UTF_8);
    final Digest digest = DIGEST_UTIL.compute(data);
    final byte[] bytes = overThreshold ? Zstd.compress(data) : data;

    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            assertThat(request.getResourceName()).contains(digest.getHash());
            if (overThreshold) {
              assertThat(request.getResourceName()).contains("compressed-blobs/zstd");
            } else {
              assertThat(request.getResourceName()).doesNotContain("compressed-blobs/zstd");
            }
            responseObserver.onNext(
                ReadResponse.newBuilder()
                    .setData(ByteString.copyFrom(Arrays.copyOf(bytes, bytes.length / 3)))
                    .build());
            responseObserver.onNext(
                ReadResponse.newBuilder()
                    .setData(
                        ByteString.copyFrom(
                            Arrays.copyOfRange(bytes, bytes.length / 3, bytes.length / 3 * 2)))
                    .build());
            responseObserver.onNext(
                ReadResponse.newBuilder()
                    .setData(
                        ByteString.copyFrom(
                            Arrays.copyOfRange(bytes, bytes.length / 3 * 2, bytes.length)))
                    .build());
            responseObserver.onCompleted();
          }
        });
    assertThat(downloadBlob(context, client, digest)).isEqualTo(data);
  }

  @Test
  public void isRemoteCacheOptionsWhenGrpcEnabled() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("grpc://some-host.com");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenGrpcEnabledUpperCase() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("GRPC://some-host.com");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenDefaultRemoteCacheEnabledForLocalhost() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("localhost:1234");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenDefaultRemoteCacheEnabled() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("some-host.com:1234");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenHttpEnabled() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("http://some-host.com");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isFalse();
  }

  @Test
  public void isRemoteCacheOptionsWhenHttpEnabledWithUpperCase() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("HTTP://some-host.com");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isFalse();
  }

  @Test
  public void isRemoteCacheOptionsWhenHttpsEnabled() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("https://some-host.com");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isFalse();
  }

  @Test
  public void isRemoteCacheOptionsWhenUnknownScheme() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("grp://some-host.com");

    // TODO(ishikhman): add proper vaildation and flip to false
    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenUnknownSchemeStartsAsGrpc() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("grpcsss://some-host.com");

    // TODO(ishikhman): add proper vaildation and flip to false
    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isTrue();
  }

  @Test
  public void isRemoteCacheOptionsWhenEmptyCacheProvided() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);
    options.setRemoteCache("");

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isFalse();
  }

  @Test
  public void isRemoteCacheOptionsWhenRemoteCacheDisabled() {
    RemoteOptions options = Options.getDefaults(RemoteOptions.class);

    assertThat(GrpcCacheClient.isRemoteCacheOptions(options)).isFalse();
  }

  @Test
  public void splitBlob_serverCannotSplit_failsWithBlobNotSplittable(
      @TestParameter({"NOT_FOUND", "UNIMPLEMENTED"}) Status.Code code) throws Exception {
    RemoteOptions options =
        Options.parse(RemoteOptions.class, "--experimental_remote_cache_chunking").getOptions();
    GrpcCacheClient client = newClient(options);
    Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ContentAddressableStorageImplBase() {
          @Override
          public void splitBlob(
              SplitBlobRequest request, StreamObserver<SplitBlobResponse> responseObserver) {
            responseObserver.onError(code.toStatus().asRuntimeException());
          }
        });

    assertThrows(
        BlobNotSplittableException.class,
        () ->
            getFromFuture(client.splitBlob(context, digest, ChunkingFunction.Value.FAST_CDC_2020)));
  }

  @Test
  public void testDownloadFailsWhenServerIgnoresReadOffset() throws Exception {
    Backoff mockBackoff = Mockito.mock(Backoff.class);
    Mockito.when(mockBackoff.nextDelayMillis(any(Exception.class))).thenReturn(-1L);
    GrpcCacheClient client = newClient(Options.getDefaults(RemoteOptions.class), () -> mockBackoff);
    final Digest digest = DIGEST_UTIL.computeAsUtf8("abcdefg");
    serviceRegistry.addService(
        new ByteStreamImplBase() {
          @Override
          public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
            if (request.getReadOffset() == 0) {
              // First attempt: send partial data and fail
              responseObserver.onNext(
                  ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("abcd")).build());
              responseObserver.onError(Status.DEADLINE_EXCEEDED.asException());
            } else {
              // Retry attempt: server ignores read_offset and sends full 7 bytes from offset 0
              responseObserver.onNext(
                  ReadResponse.newBuilder().setData(ByteString.copyFromUtf8("abcdefg")).build());
              responseObserver.onCompleted();
            }
          }
        });
    IOException e = assertThrows(IOException.class, () -> downloadBlob(context, client, digest));
    assertThat(e).hasMessageThat().contains("Received more bytes than expected");
  }

  /**
   * A server whose read calls are advanced by the test, and a client that can only make one call at
   * a time and whose scheduler records its tasks.
   */
  private final class ManualReads extends ByteStreamImplBase {
    private final List<ServerCallStreamObserver<ReadResponse>> calls = new ArrayList<>();
    private int cancelledCalls;
    private final List<Runnable> tasks = new ArrayList<>();
    private final Retrier.CircuitBreaker circuitBreaker = mock(Retrier.CircuitBreaker.class);
    private final GrpcCacheClient client;

    ManualReads(boolean compressed, boolean verify) throws IOException {
      serviceRegistry.addService(this);
      ScheduledExecutorService scheduler = mock(ScheduledExecutorService.class);
      when(scheduler.schedule(any(Runnable.class), anyLong(), any()))
          .thenAnswer(
              invocation -> {
                tasks.add(invocation.getArgument(0));
                return mock(ScheduledFuture.class);
              });
      when(circuitBreaker.state()).thenReturn(Retrier.CircuitBreaker.State.ACCEPT_CALLS);
      RemoteOptions options = Options.getDefaults(RemoteOptions.class);
      options.setCacheCompression(compressed);
      options.setCacheCompressionThreshold(0);
      options.setRemoteVerifyDownloads(verify);
      client =
          newClient(
              options,
              new RemoteRetrier(
                  () -> new ExponentialBackoff(options),
                  RemoteRetrier.EXPERIMENTAL_GRPC_RESULT_CLASSIFIER,
                  MoreExecutors.listeningDecorator(scheduler),
                  circuitBreaker),
              ImmutableList.of(),
              /* maxConcurrency= */ 1,
              /* maxConnections= */ 1);
    }

    @Override
    public void read(ReadRequest request, StreamObserver<ReadResponse> responseObserver) {
      var call = (ServerCallStreamObserver<ReadResponse>) responseObserver;
      call.setOnCancelHandler(() -> cancelledCalls++);
      calls.add(call);
    }

    ListenableFuture<Void> download(String content, OutputStream out) {
      return client.downloadBlob(context, DIGEST_UTIL.computeAsUtf8(content), out);
    }

    void send(byte[] data) {
      Iterables.getLast(calls)
          .onNext(ReadResponse.newBuilder().setData(ByteString.copyFrom(data)).build());
    }
  }

  @Test
  public void downloadBlob_completesBeforeEndOfCall(@TestParameter boolean compressed)
      throws Exception {
    byte[] blob = "abcdefg".getBytes(UTF_8);
    byte[] data = compressed ? Zstd.compress(blob) : blob;
    ManualReads reads = new ManualReads(compressed, /* verify= */ true);
    ByteArrayOutputStream out = new ByteArrayOutputStream();

    ListenableFuture<Void> download = reads.download("abcdefg", out);
    reads.send(Arrays.copyOf(data, data.length - 1));
    assertThat(download.isDone()).isFalse();
    reads.send(Arrays.copyOfRange(data, data.length - 1, data.length));

    assertThat(download.isDone()).isTrue();
    getFromFuture(download);
    assertThat(out.toByteArray()).isEqualTo(blob);
    assertThat(reads.cancelledCalls).isEqualTo(0);

    assertThat(reads.tasks).isEmpty();
  }

  @Test
  public void downloadBlob_callHasNotEnded_isCancelledForNewCall() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    // The server never ends a call, and each one occupies the only permit.
    for (int i = 1; i <= 3; i++) {
      ListenableFuture<Void> download =
          reads.download("abcdefg", OutputStream.nullOutputStream());
      assertThat(reads.calls).hasSize(i);
      assertThat(reads.cancelledCalls).isEqualTo(i - 1);
      reads.send("abcdefg".getBytes(UTF_8));
      assertThat(download.isDone()).isTrue();
      getFromFuture(download);
      assertThat(reads.cancelledCalls).isEqualTo(i - 1);
    }

    // The cancellations are neither retried nor counted as failures.
    assertThat(reads.tasks).isEmpty();
    verify(reads.circuitBreaker, times(3)).recordSuccess(any());
    verify(reads.circuitBreaker, never()).recordFailure(any());
  }

  @Test
  public void downloadBlob_newCallWaitsForConnection_startsWithoutEndOfCall() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    ListenableFuture<Void> nextDownload =
        reads.download("hijklmn", OutputStream.nullOutputStream());
    reads.send("abcdef".getBytes(UTF_8));
    assertThat(reads.calls).hasSize(1);
    assertThat(reads.cancelledCalls).isEqualTo(0);
    reads.send("g".getBytes(UTF_8));

    assertThat(download.isDone()).isTrue();
    getFromFuture(download);
    assertThat(reads.cancelledCalls).isEqualTo(1);
    assertThat(reads.calls).hasSize(2);
    reads.send("hijklmn".getBytes(UTF_8));
    assertThat(nextDownload.isDone()).isTrue();
    getFromFuture(nextDownload);
    assertThat(reads.cancelledCalls).isEqualTo(1);
  }

  @Test
  public void downloadBlob_completesBeforeWaitingCallStarts() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    // The waiting call may block the thread that hands over the permit.
    ListenableFuture<Boolean> downloadWasDone =
        reads
            .client
            .getChannel()
            .withChannelFuture(channel -> Futures.immediateFuture(download.isDone()));
    assertThat(downloadWasDone.isDone()).isFalse();
    reads.send("abcdefg".getBytes(UTF_8));

    assertThat(downloadWasDone.isDone()).isTrue();
    assertThat(getFromFuture(downloadWasDone)).isTrue();
    getFromFuture(download);
  }

  @Test
  public void downloadBlob_callEndsAfterBlob_isNotCancelled(@TestParameter boolean error)
      throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send("abcdefg".getBytes(UTF_8));
    assertThat(download.isDone()).isTrue();
    if (error) {
      reads.calls.get(0).onError(Status.UNAVAILABLE.asException());
    } else {
      reads.calls.get(0).onCompleted();
    }
    getFromFuture(download);

    // The connection is free again, but only for one call.
    var unused = reads.download("hijklmn", OutputStream.nullOutputStream());
    var unused2 = reads.download("opqrstu", OutputStream.nullOutputStream());
    assertThat(reads.calls).hasSize(2);
    assertThat(reads.cancelledCalls).isEqualTo(0);
    assertThat(reads.tasks).isEmpty();
    verify(reads.circuitBreaker, never()).recordFailure(any());
  }

  @Test
  public void downloadBlob_messageAfterBlob_doesNotReachOutput(
      @TestParameter boolean compressed, @TestParameter({"", "h"}) String content)
      throws Exception {
    byte[] blob = "abcdefg".getBytes(UTF_8);
    byte[] extra = content.getBytes(UTF_8);
    ManualReads reads = new ManualReads(compressed, /* verify= */ true);
    ByteArrayOutputStream out = new ByteArrayOutputStream();

    ListenableFuture<Void> download = reads.download("abcdefg", out);
    reads.send(compressed ? Zstd.compress(blob) : blob);
    assertThat(download.isDone()).isTrue();
    reads.send(compressed && extra.length > 0 ? Zstd.compress(extra) : extra);

    getFromFuture(download);
    assertThat(out.toByteArray()).isEqualTo(blob);
    // There is no reason to wait for the end of a call that sends too much.
    assertThat(reads.cancelledCalls).isEqualTo(extra.length > 0 ? 1 : 0);
  }

  @Test
  public void downloadBlob_clientClosedBeforeEndOfCall_cancelsCall() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send("abcdefg".getBytes(UTF_8));
    assertThat(download.isDone()).isTrue();
    channels.remove(reads.client.getChannel());
    reads.client.getChannel().release();

    getFromFuture(download);
    assertThat(reads.cancelledCalls).isEqualTo(1);
    assertThat(reads.tasks).isEmpty();
  }

  @Test
  public void downloadBlob_compressedFrameNotEnded_waits() throws Exception {
    ByteArrayOutputStream compressed = new ByteArrayOutputStream();
    int contentEnd;
    try (ZstdOutputStream zstd = new ZstdOutputStream(compressed)) {
      zstd.write("abcdefg".getBytes(UTF_8));
      zstd.flush();
      contentEnd = compressed.size();
    }
    byte[] data = compressed.toByteArray();
    ManualReads reads = new ManualReads(/* compressed= */ true, /* verify= */ true);
    ByteArrayOutputStream out = new ByteArrayOutputStream();

    ListenableFuture<Void> download = reads.download("abcdefg", out);
    reads.send(Arrays.copyOf(data, contentEnd));
    assertThat(out.toString(UTF_8)).isEqualTo("abcdefg");
    assertThat(download.isDone()).isFalse();
    reads.send(Arrays.copyOfRange(data, contentEnd, data.length));

    assertThat(download.isDone()).isTrue();
    getFromFuture(download);
  }

  @Test
  public void downloadBlob_withoutVerification_waitsForEndOfCall() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ false);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send("abcdefg".getBytes(UTF_8));
    assertThat(download.isDone()).isFalse();
    reads.calls.get(0).onCompleted();

    assertThat(download.isDone()).isTrue();
    getFromFuture(download);
  }

  @Test
  public void downloadBlob_wrongOrIncompleteContent_waitsForEndOfCallAndFails(
      @TestParameter({"abcdef", "gfedcba"}) String content) throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send(content.getBytes(UTF_8));
    reads.send(new byte[0]);
    assertThat(download.isDone()).isFalse();
    reads.calls.get(0).onCompleted();

    assertThat(download.isDone()).isTrue();
    assertThrows(OutputDigestMismatchException.class, () -> getFromFuture(download));
  }

  @Test
  public void downloadBlob_errorBeforeLastByte_fails(@TestParameter boolean compressed)
      throws Exception {
    byte[] blob = "abcdefg".getBytes(UTF_8);
    byte[] data = compressed ? Zstd.compress(blob) : blob;
    ManualReads reads = new ManualReads(compressed, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send(Arrays.copyOf(data, data.length - 1));
    reads.calls.get(0).onError(Status.FAILED_PRECONDITION.asException());

    assertThat(download.isDone()).isTrue();
    IOException e = assertThrows(IOException.class, () -> getFromFuture(download));
    assertThat(Status.fromThrowable(e).getCode()).isEqualTo(Status.Code.FAILED_PRECONDITION);
  }

  @Test
  public void downloadBlob_tooManyBytes_fails(@TestParameter boolean compressed) throws Exception {
    byte[] data = "abcdefgh".getBytes(UTF_8);
    ManualReads reads = new ManualReads(compressed, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send(compressed ? Zstd.compress(data) : data);

    assertThat(download.isDone()).isTrue();
    IOException e = assertThrows(IOException.class, () -> getFromFuture(download));
    assertThat(e).hasMessageThat().contains("Received more bytes than expected");
    assertThat(reads.cancelledCalls).isEqualTo(1);
  }

  @Test
  public void downloadBlob_interrupted_cancelsCall() throws Exception {
    ManualReads reads = new ManualReads(/* compressed= */ false, /* verify= */ true);

    ListenableFuture<Void> download = reads.download("abcdefg", OutputStream.nullOutputStream());
    reads.send("abcdef".getBytes(UTF_8));
    Thread.currentThread().interrupt();

    assertThrows(InterruptedException.class, () -> getFromFuture(download));
    assertThat(download.isCancelled()).isTrue();
    assertThat(reads.cancelledCalls).isEqualTo(1);
    assertThat(reads.tasks).isEmpty();
  }
}
