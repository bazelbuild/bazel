// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.remote.downloader;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.remote.util.Futures.getFromFuture;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.Collections.singletonList;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import build.bazel.remote.asset.v1.FetchBlobRequest;
import build.bazel.remote.asset.v1.FetchBlobResponse;
import build.bazel.remote.asset.v1.FetchGrpc.FetchImplBase;
import build.bazel.remote.asset.v1.Qualifier;
import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.RequestMetadata;
import build.bazel.remote.execution.v2.ServerCapabilities;
import com.google.auth.Credentials;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.ByteStreams;
import com.google.common.util.concurrent.ListeningScheduledExecutorService;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.devtools.build.lib.authandtls.StaticCredentials;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.bazel.repository.downloader.Checksum;
import com.google.devtools.build.lib.bazel.repository.downloader.Downloader;
import com.google.devtools.build.lib.bazel.repository.downloader.UnrecoverableHttpException;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId.FetchId;
import com.google.devtools.build.lib.buildeventstream.FetchEvent;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.remote.ChannelConnectionWithServerCapabilitiesFactory;
import com.google.devtools.build.lib.remote.ReferenceCountedChannel;
import com.google.devtools.build.lib.remote.RemoteRetrier;
import com.google.devtools.build.lib.remote.RemoteRetrier.ExponentialBackoff;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.common.RemoteCacheClient;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.InMemoryCacheClient;
import com.google.devtools.build.lib.remote.util.TestUtils;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import com.google.protobuf.util.Timestamps;
import com.google.rpc.Code;
import com.google.rpc.Status;
import io.grpc.CallCredentials;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.inprocess.InProcessChannelBuilder;
import io.grpc.inprocess.InProcessServerBuilder;
import io.grpc.stub.StreamObserver;
import io.grpc.util.MutableHandlerRegistry;
import io.reactivex.rxjava3.core.Single;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.time.Duration;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link GrpcRemoteDownloader}. */
@RunWith(JUnit4.class)
public class GrpcRemoteDownloaderTest {

  private static final ManualClock clock = new ManualClock();

  private static final DigestUtil DIGEST_UTIL =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);

  private final MutableHandlerRegistry serviceRegistry = new MutableHandlerRegistry();
  private final String fakeServerName = "fake server for " + getClass();
  private final StoredEventHandler eventHandler = new StoredEventHandler();
  private final RemoteOptions remoteOptions = Options.getDefaults(RemoteOptions.class);
  private Server fakeServer;
  private RemoteActionExecutionContext context;
  private ListeningScheduledExecutorService retryService;

  @Before
  public final void setUp() throws Exception {
    // Use a mutable service registry for later registering the service impl for each test case.
    fakeServer =
        InProcessServerBuilder.forName(fakeServerName)
            .fallbackHandlerRegistry(serviceRegistry)
            .directExecutor()
            .build()
            .start();
    RequestMetadata metadata =
        TracingMetadataUtils.buildMetadata(
            "none",
            "none",
            DIGEST_UTIL.asActionKey(Digest.getDefaultInstance()).digest().getHash());
    context = RemoteActionExecutionContext.create(metadata);

    retryService = MoreExecutors.listeningDecorator(Executors.newScheduledThreadPool(1));

    BlazeClock.setClock(clock);
  }

  @After
  public void tearDown() throws Exception {
    retryService.shutdownNow();
    retryService.awaitTermination(
        com.google.devtools.build.lib.testutil.TestUtils.WAIT_TIMEOUT_SECONDS, TimeUnit.SECONDS);

    fakeServer.shutdownNow();
    fakeServer.awaitTermination();
  }

  private GrpcRemoteDownloader newDownloader(RemoteCacheClient cacheClient) throws IOException {
    return newDownloader(cacheClient, mock(Downloader.class));
  }

  private GrpcRemoteDownloader newDownloader(
      RemoteCacheClient cacheClient, Downloader httpDownloader) throws IOException {
    final RemoteRetrier retrier =
        TestUtils.newRemoteRetrier(
            () -> new ExponentialBackoff(remoteOptions),
            RemoteRetrier.EXPERIMENTAL_GRPC_RESULT_CLASSIFIER,
            retryService);
    final ReferenceCountedChannel channel =
        new ReferenceCountedChannel(
            new ChannelConnectionWithServerCapabilitiesFactory() {
              @Override
              public Single<ChannelConnectionWithServerCapabilities> create() {
                ManagedChannel ch =
                    InProcessChannelBuilder.forName(fakeServerName).directExecutor().build();
                return Single.just(
                    new ChannelConnectionWithServerCapabilities(
                        ch, Single.just(ServerCapabilities.getDefaultInstance())));
              }

              @Override
              public int maxConcurrency() {
                return 100;
              }
            });
    return new GrpcRemoteDownloader(
        "none",
        "none",
        channel.retain(),
        Optional.<CallCredentials>empty(),
        retrier,
        cacheClient,
        DIGEST_UTIL.getDigestFunction(),
        remoteOptions,
        /* verboseFailures= */ false,
        httpDownloader,
        remoteOptions.getRemoteDownloaderLocalFallback());
  }

  private byte[] downloadBlob(GrpcRemoteDownloader downloader, URI url, Optional<Checksum> checksum)
      throws IOException, InterruptedException {
    Scratch scratch = new Scratch();
    final Path destination = scratch.resolve("output file path");
    downloadTo(downloader, url, checksum, destination);

    try (InputStream in = destination.getInputStream()) {
      return ByteStreams.toByteArray(in);
    }
  }

  private void downloadTo(
      GrpcRemoteDownloader downloader, URI url, Optional<Checksum> checksum, Path destination)
      throws IOException, InterruptedException {
    downloader.download(
        ImmutableList.of(url),
        ImmutableMap.of(),
        StaticCredentials.EMPTY,
        checksum,
        "",
        destination,
        eventHandler,
        ImmutableMap.of(),
        Optional.<String>empty(),
        "context");
  }

  private GrpcRemoteDownloader newSingleBlobDownloader(byte[] content) throws Exception {
    Digest contentDigest = DIGEST_UTIL.compute(content);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    RemoteCacheClient cacheClient = new InMemoryCacheClient();
    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    return newDownloader(cacheClient);
  }

  @Test
  public void testDownload() throws Exception {
    final byte[] content = "example content".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request)
                .isEqualTo(
                    FetchBlobRequest.newBuilder()
                        .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                        .setOldestContentAccepted(
                            Timestamps.fromMillis(clock.advance(Duration.ofHours(1))))
                        .addUris("http://example.com/content.txt")
                        .build());
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    final byte[] downloaded =
        downloadBlob(
            downloader, URI.create("http://example.com/content.txt"), Optional.<Checksum>empty());

    assertThat(downloaded).isEqualTo(content);
    assertThat(eventHandler.getPosts())
        .contains(
            new FetchEvent(
                "http://example.com/content.txt", FetchId.Downloader.GRPC, /* success= */ true));
  }

  @Test
  public void testDownloadFallback() throws Exception {
    remoteOptions.setRemoteDownloaderLocalFallback(true);
    final byte[] content = "example content".getBytes(UTF_8);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onError(new IOException("io error"));
          }
        });
    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    Downloader fallbackDownloader = mock(Downloader.class);
    doAnswer(
            invocation -> {
              List<URI> urls = invocation.getArgument(0);
              if (urls.equals(ImmutableList.of(URI.create("http://example.com/content.txt")))) {
                Path output = invocation.getArgument(5);
                FileSystemUtils.writeContent(output, content);
              }
              return null;
            })
        .when(fallbackDownloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("context"));
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient, fallbackDownloader);

    final byte[] downloaded =
        downloadBlob(
            downloader, URI.create("http://example.com/content.txt"), Optional.<Checksum>empty());

    assertThat(downloaded).isEqualTo(content);
    assertThat(eventHandler.getPosts())
        .containsExactly(
            new FetchEvent(
                "http://example.com/content.txt", FetchId.Downloader.GRPC, /* success= */ false));
  }

  @Test
  public void testFileUrl() throws Exception {
    assertFileUrlDelegatesToFallback(URI.create("file:///my/local/file"));
  }

  @Test
  public void testFileUrl_caseInsensitive_delegatesToFallback() throws Exception {
    assertFileUrlDelegatesToFallback(URI.create("FILE://remote.example/share/file"));
  }

  private void assertFileUrlDelegatesToFallback(URI fileUrl) throws Exception {
    byte[] content = "example content".getBytes(UTF_8);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onError(new IOException("io error"));
          }
        });
    var cacheClient = new InMemoryCacheClient();
    var fallbackDownloader = mock(Downloader.class);
    doAnswer(
            invocation -> {
              List<URI> urls = invocation.getArgument(0);
              if (urls.equals(ImmutableList.of(fileUrl))) {
                Path output = invocation.getArgument(5);
                FileSystemUtils.writeContent(output, content);
              }
              return null;
            })
        .when(fallbackDownloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("context"));
    GrpcRemoteDownloader downloader = newDownloader(cacheClient, fallbackDownloader);

    byte[] downloaded = downloadBlob(downloader, fileUrl, Optional.empty());

    assertThat(downloaded).isEqualTo(content);
    assertThat(eventHandler.getPosts()).isEmpty();
  }

  @Test
  public void testStatusHandling() throws Exception {
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request)
                .isEqualTo(
                    FetchBlobRequest.newBuilder()
                        .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                        .setOldestContentAccepted(
                            Timestamps.fromMillis(clock.advance(Duration.ofHours(1))))
                        .addUris("http://example.com/content.txt")
                        .build());
            responseObserver.onNext(
                FetchBlobResponse.newBuilder()
                    .setStatus(
                        Status.newBuilder()
                            .setCode(Code.PERMISSION_DENIED_VALUE)
                            .setMessage("permission denied")
                            .build())
                    .setUri("http://example.com/other.txt")
                    .build());
            responseObserver.onCompleted();
          }
        });
    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient, /* httpDownloader= */ null);
    // Add a cache entry for the empty Digest to verify that the implementation checks the status
    // before fetching the digest.
    getFromFuture(
        cacheClient.uploadBlob(
            context, Digest.getDefaultInstance(), ByteString.EMPTY, /* force= */ false));

    var exception =
        assertThrows(
            IOException.class,
            () ->
                downloadBlob(
                    downloader, URI.create("http://example.com/content.txt"), Optional.empty()));
    assertThat(exception).hasMessageThat().contains("permission denied");
    assertThat(eventHandler.getPosts())
        .containsExactly(
            new FetchEvent(
                "http://example.com/other.txt", FetchId.Downloader.GRPC, /* success= */ false));
  }

  @Test
  public void testPropagateChecksum() throws Exception {
    final byte[] content = "example content".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request)
                .isEqualTo(
                    FetchBlobRequest.newBuilder()
                        .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                        .addUris("http://example.com/content.txt")
                        .addQualifiers(
                            Qualifier.newBuilder()
                                .setName("checksum.sri")
                                .setValue("sha256-ot7ke6YmiSXal3UKt0K69n8C4vtUziPUmftmpbAiKQM="))
                        .build());
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    final byte[] downloaded =
        downloadBlob(
            downloader,
            URI.create("http://example.com/content.txt"),
            Optional.of(Checksum.fromString(KeyType.SHA256, contentDigest.getHash())));

    assertThat(downloaded).isEqualTo(content);
  }

  @Test
  public void testRejectChecksumMismatch() throws Exception {
    final byte[] content = "example content".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request)
                .isEqualTo(
                    FetchBlobRequest.newBuilder()
                        .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                        .addUris("http://example.com/content.txt")
                        .addQualifiers(
                            Qualifier.newBuilder()
                                .setName("checksum.sri")
                                .setValue("sha256-ot7ke6YmiSXal3UKt0K69n8C4vtUziPUmftmpbAiKQM="))
                        .build());
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFromUtf8("wrong content"), /* force= */ false));

    IOException e =
        assertThrows(
            UnrecoverableHttpException.class,
            () ->
                downloadBlob(
                    downloader,
                    URI.create("http://example.com/content.txt"),
                    Optional.of(Checksum.fromString(KeyType.SHA256, contentDigest.getHash()))));

    assertThat(e).hasMessageThat().contains(contentDigest.getHash());
    assertThat(e).hasMessageThat().contains(DIGEST_UTIL.computeAsUtf8("wrong content").getHash());
  }

  @Test
  public void testFetchBlobRequest_withHeadersPropagation() throws Exception {
    FetchBlobRequest request =
        GrpcRemoteDownloader.newFetchBlobRequest(
            "instance name",
            true,
            ImmutableList.of(
                URI.create("http://example.com/a"),
                URI.create("http://example.com/b"),
                URI.create("file:/not/limited/to/http")),
            Optional.<Checksum>of(
                Checksum.fromSubresourceIntegrity(
                    "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")),
            "canonical ID",
            DIGEST_UTIL.getDigestFunction(),
            ImmutableMap.of(
                "Authorization", ImmutableList.of("Basic Zm9vOmJhcg=="),
                "X-Custom-Token", ImmutableList.of("foo", "bar")),
            StaticCredentials.EMPTY);

    assertThat(request)
        .isEqualTo(
            FetchBlobRequest.newBuilder()
                .setInstanceName("instance name")
                .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                .addUris("http://example.com/a")
                .addUris("http://example.com/b")
                .addUris("file:/not/limited/to/http")
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("checksum.sri")
                        .setValue("sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="))
                .addQualifiers(
                    Qualifier.newBuilder().setName("bazel.canonical_id").setValue("canonical ID"))
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("http_header:Authorization")
                        .setValue("Basic Zm9vOmJhcg=="))
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("http_header:X-Custom-Token")
                        .setValue("foo,bar"))
                .build());
  }

  @Test
  public void testFetchBlobRequest_withoutHeadersPropagation() throws Exception {
    FetchBlobRequest request =
        GrpcRemoteDownloader.newFetchBlobRequest(
            "instance name",
            false,
            ImmutableList.of(
                URI.create("http://example.com/a"),
                URI.create("http://example.com/b"),
                URI.create("file:/not/limited/to/http")),
            Optional.<Checksum>of(
                Checksum.fromSubresourceIntegrity(
                    "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")),
            "canonical ID",
            DIGEST_UTIL.getDigestFunction(),
            ImmutableMap.of(
                "Authorization", ImmutableList.of("Basic Zm9vOmJhcg=="),
                "Proxy-Authorization", ImmutableList.of("Basic cHJveHk6c2VjcmV0"),
                "Cookie", ImmutableList.of("session=xyz"),
                "X-Custom-Token", ImmutableList.of("foo", "bar")),
            StaticCredentials.EMPTY);

    assertThat(request)
        .isEqualTo(
            FetchBlobRequest.newBuilder()
                .setInstanceName("instance name")
                .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                .addUris("http://example.com/a")
                .addUris("http://example.com/b")
                .addUris("file:/not/limited/to/http")
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("checksum.sri")
                        .setValue("sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="))
                .addQualifiers(
                    Qualifier.newBuilder().setName("bazel.canonical_id").setValue("canonical ID"))
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("http_header:X-Custom-Token")
                        .setValue("foo,bar"))
                .build());
  }

  @Test
  public void testFetchBlobRequest_withCredentialsPropagation() throws Exception {
    var shouldPropagateCredentials = true;
    var url = URI.create("http://example.com/a");

    Credentials credentials = mock(Credentials.class);
    when(credentials.hasRequestMetadata()).thenReturn(true);
    Map<String, List<String>> headers = new HashMap<>();
    headers.put("CredKey", singletonList("CredValue"));
    when(credentials.getRequestMetadata(url)).thenReturn(headers);

    FetchBlobRequest request =
        GrpcRemoteDownloader.newFetchBlobRequest(
            "instance name",
            shouldPropagateCredentials,
            ImmutableList.of(url),
            Optional.<Checksum>of(
                Checksum.fromSubresourceIntegrity(
                    "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")),
            "canonical ID",
            DIGEST_UTIL.getDigestFunction(),
            ImmutableMap.of(),
            credentials);

    assertThat(request)
        .isEqualTo(
            FetchBlobRequest.newBuilder()
                .setInstanceName("instance name")
                .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                .addUris("http://example.com/a")
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("http_header_url:0:CredKey")
                        .setValue("CredValue"))
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("checksum.sri")
                        .setValue("sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="))
                .addQualifiers(
                    Qualifier.newBuilder().setName("bazel.canonical_id").setValue("canonical ID"))
                .build());
  }

  @Test
  public void testFetchBlobRequest_withoutCredentialsPropagation() throws Exception {
    var shouldPropagateCredentials = false;
    var url = URI.create("http://example.com/a");

    Credentials credentials = mock(Credentials.class);
    when(credentials.hasRequestMetadata()).thenReturn(true);
    Map<String, List<String>> headers = new HashMap<>();
    headers.put("CredKey", ImmutableList.of("CredValue"));
    when(credentials.getRequestMetadata(url)).thenReturn(headers);

    FetchBlobRequest request =
        GrpcRemoteDownloader.newFetchBlobRequest(
            "instance name",
            shouldPropagateCredentials,
            ImmutableList.of(url),
            Optional.<Checksum>of(
                Checksum.fromSubresourceIntegrity(
                    "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")),
            "canonical ID",
            DIGEST_UTIL.getDigestFunction(),
            ImmutableMap.of(),
            credentials);

    assertThat(request)
        .isEqualTo(
            FetchBlobRequest.newBuilder()
                .setInstanceName("instance name")
                .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                .addUris("http://example.com/a")
                .addQualifiers(
                    Qualifier.newBuilder()
                        .setName("checksum.sri")
                        .setValue("sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="))
                .addQualifiers(
                    Qualifier.newBuilder().setName("bazel.canonical_id").setValue("canonical ID"))
                .build());
  }

  @Test
  public void testFetchBlobRequest_withoutChecksum() throws Exception {
    FetchBlobRequest request =
        GrpcRemoteDownloader.newFetchBlobRequest(
            "instance name",
            false,
            ImmutableList.of(URI.create("http://example.com/")),
            Optional.<Checksum>empty(),
            "canonical ID",
            DIGEST_UTIL.getDigestFunction(),
            ImmutableMap.of(),
            StaticCredentials.EMPTY);

    assertThat(request)
        .isEqualTo(
            FetchBlobRequest.newBuilder()
                .setInstanceName("instance name")
                .setDigestFunction(DIGEST_UTIL.getDigestFunction())
                .setOldestContentAccepted(Timestamps.fromMillis(clock.advance(Duration.ofHours(1))))
                .addUris("http://example.com/")
                .addQualifiers(
                    Qualifier.newBuilder().setName("bazel.canonical_id").setValue("canonical ID"))
                .build());
  }

  @Test
  public void testDownloadChecksumMismatchLeavesDestinationUntouched() throws Exception {
    GrpcRemoteDownloader downloader = newSingleBlobDownloader("wrong content".getBytes(UTF_8));

    Scratch scratch = new Scratch();
    Path dir = scratch.dir("/dir");
    Path destination = dir.getChild("out.txt");
    FileSystemUtils.writeContent(destination, UTF_8, "original");
    Checksum expectedChecksum =
        Checksum.fromSubresourceIntegrity("sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=");

    assertThrows(
        IOException.class,
        () ->
            downloadTo(
                downloader,
                URI.create("http://example.com/out.txt"),
                Optional.of(expectedChecksum),
                destination));

    assertThat(new String(FileSystemUtils.readContent(destination), UTF_8)).isEqualTo("original");
    assertThat(dir.getDirectoryEntries()).containsExactly(destination);
  }

  @Test
  public void testDownloadToSymlinkReplacesSymlinkWithoutModifyingTarget() throws Exception {
    GrpcRemoteDownloader downloader = newSingleBlobDownloader("new content".getBytes(UTF_8));

    Scratch scratch = new Scratch();
    Path outsideFile = scratch.file("/outside/protected.txt", "protected");
    Path destination = scratch.dir("/dir").getChild("link");
    destination.createSymbolicLink(outsideFile);

    downloadTo(downloader, URI.create("http://example.com/link"), Optional.empty(), destination);

    assertThat(destination.isSymbolicLink()).isFalse();
    assertThat(new String(FileSystemUtils.readContent(destination), UTF_8))
        .isEqualTo("new content");
    assertThat(new String(FileSystemUtils.readContent(outsideFile), UTF_8))
        .isEqualTo("protected\n");
  }

  @Test
  public void testDownloadAndRead_disabledByDefaultBypassesGrpc() throws Exception {
    assertThat(remoteOptions.getIncompatibleRemoteDownloaderForRegistries()).isFalse();
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onError(
                new AssertionError(
                    "gRPC downloader should not be called when"
                        + " --incompatible_remote_downloader_for_registries is false"));
          }
        });
    byte[] httpBytes = "module(name = \"foo\")".getBytes(UTF_8);
    Downloader fallbackDownloader = mock(Downloader.class);
    when(fallbackDownloader.downloadAndRead(any(), any(), any(), any(), any()))
        .thenReturn(httpBytes);

    final GrpcRemoteDownloader downloader =
        newDownloader(new InMemoryCacheClient(), fallbackDownloader);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel")),
            StaticCredentials.EMPTY,
            Optional.empty(),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(httpBytes);
    assertThat(eventHandler.getPosts()).isEmpty();
  }

  @Test
  public void testDownloadAndRead_ok() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    final byte[] content = "module(name = \"foo\")".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);
    final Checksum checksum = Checksum.fromString(KeyType.SHA256, contentDigest.getHash());

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request.getUrisList())
                .containsExactly("https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel");
            assertThat(request.getQualifiersList())
                .contains(
                    Qualifier.newBuilder()
                        .setName("checksum.sri")
                        .setValue(checksum.toSubresourceIntegrity())
                        .build());
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel")),
            StaticCredentials.EMPTY,
            Optional.of(checksum),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(content);
    assertThat(eventHandler.getPosts())
        .contains(
            new FetchEvent(
                "https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel",
                FetchId.Downloader.GRPC,
                /* success= */ true));
  }

  @Test
  public void testDownloadAndRead_notFoundThrowsFileNotFoundException() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(false);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder()
                    .setStatus(
                        Status.newBuilder()
                            .setCode(Code.NOT_FOUND_VALUE)
                            .setMessage("not found"))
                    .build());
            responseObserver.onCompleted();
          }
        });

    final GrpcRemoteDownloader downloader = newDownloader(new InMemoryCacheClient());

    assertThrows(
        FileNotFoundException.class,
        () ->
            downloader.downloadAndRead(
                ImmutableList.of(URI.create("https://bcr.bazel.build/bazel_registry.json")),
                StaticCredentials.EMPTY,
                Optional.empty(),
                eventHandler,
                ImmutableMap.of()));
  }

  @Test
  public void testDownloadAndRead_withoutChecksumSetsOldestContentAccepted() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    final byte[] content = "{\"mirrors\": []}".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            assertThat(request.getUrisList())
                .containsExactly("https://bcr.bazel.build/bazel_registry.json");
            assertThat(request.hasOldestContentAccepted()).isTrue();
            assertThat(
                    request.getQualifiersList().stream()
                        .map(Qualifier::getName)
                        .toList())
                .doesNotContain("checksum.sri");
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("https://bcr.bazel.build/bazel_registry.json")),
            StaticCredentials.EMPTY,
            Optional.empty(),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(content);
  }

  @Test
  public void testDownloadAndRead_rpcNotFoundThrowsFileNotFoundException() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(false);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onError(io.grpc.Status.NOT_FOUND.asRuntimeException());
          }
        });

    final GrpcRemoteDownloader downloader = newDownloader(new InMemoryCacheClient());

    assertThrows(
        FileNotFoundException.class,
        () ->
            downloader.downloadAndRead(
                ImmutableList.of(URI.create("https://bcr.bazel.build/bazel_registry.json")),
                StaticCredentials.EMPTY,
                Optional.empty(),
                eventHandler,
                ImmutableMap.of()));
  }

  @Test
  public void testDownloadAndRead_nonNotFoundStatusThrowsIOException() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(false);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder()
                    .setStatus(
                        Status.newBuilder()
                            .setCode(Code.PERMISSION_DENIED_VALUE)
                            .setMessage("denied"))
                    .build());
            responseObserver.onCompleted();
          }
        });

    final GrpcRemoteDownloader downloader = newDownloader(new InMemoryCacheClient());

    IOException e =
        assertThrows(
            IOException.class,
            () ->
                downloader.downloadAndRead(
                    ImmutableList.of(URI.create("https://bcr.bazel.build/bazel_registry.json")),
                    StaticCredentials.EMPTY,
                    Optional.empty(),
                    eventHandler,
                    ImmutableMap.of()));
    assertThat(e).isNotInstanceOf(FileNotFoundException.class);
  }

  @Test
  public void testDownloadAndRead_checksumMismatchThrows() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(false);
    final byte[] content = "wrong content".getBytes(UTF_8);
    final Digest contentDigest = DIGEST_UTIL.compute(content);
    final Checksum expectedChecksum =
        Checksum.fromString(
            KeyType.SHA256, DIGEST_UTIL.compute("expected content".getBytes(UTF_8)).getHash());

    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder().setBlobDigest(contentDigest).build());
            responseObserver.onCompleted();
          }
        });

    final RemoteCacheClient cacheClient = new InMemoryCacheClient();
    getFromFuture(
        cacheClient.uploadBlob(
            context, contentDigest, ByteString.copyFrom(content), /* force= */ false));
    final GrpcRemoteDownloader downloader = newDownloader(cacheClient);

    assertThrows(
        UnrecoverableHttpException.class,
        () ->
            downloader.downloadAndRead(
                ImmutableList.of(URI.create("https://bcr.bazel.build/modules/foo/1.0/source.json")),
                StaticCredentials.EMPTY,
                Optional.of(expectedChecksum),
                eventHandler,
                ImmutableMap.of()));
    assertThat(eventHandler.getPosts())
        .containsExactly(
            new FetchEvent(
                "https://bcr.bazel.build/modules/foo/1.0/source.json",
                FetchId.Downloader.GRPC,
                /* success= */ false));
  }

  @Test
  public void testDownloadAndRead_localFallback() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(true);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder()
                    .setStatus(Status.newBuilder().setCode(Code.NOT_FOUND_VALUE))
                    .build());
            responseObserver.onCompleted();
          }
        });

    byte[] fallbackBytes = "fallback".getBytes(UTF_8);
    Downloader fallbackDownloader = mock(Downloader.class);
    when(fallbackDownloader.downloadAndRead(any(), any(), any(), any(), any()))
        .thenReturn(fallbackBytes);

    final GrpcRemoteDownloader downloader =
        newDownloader(new InMemoryCacheClient(), fallbackDownloader);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel")),
            StaticCredentials.EMPTY,
            Optional.empty(),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(fallbackBytes);
    assertThat(eventHandler.getEvents()).isEmpty();
  }

  @Test
  public void testDownloadAndRead_localFallbackWarnsOnNonNotFound() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(true);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onNext(
                FetchBlobResponse.newBuilder()
                    .setStatus(Status.newBuilder().setCode(Code.INTERNAL_VALUE))
                    .build());
            responseObserver.onCompleted();
          }
        });

    byte[] fallbackBytes = "fallback".getBytes(UTF_8);
    Downloader fallbackDownloader = mock(Downloader.class);
    when(fallbackDownloader.downloadAndRead(any(), any(), any(), any(), any()))
        .thenReturn(fallbackBytes);

    final GrpcRemoteDownloader downloader =
        newDownloader(new InMemoryCacheClient(), fallbackDownloader);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("https://bcr.bazel.build/modules/foo/1.0/MODULE.bazel")),
            StaticCredentials.EMPTY,
            Optional.empty(),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(fallbackBytes);
    assertThat(eventHandler.getEvents()).hasSize(1);
    assertThat(eventHandler.getEvents().iterator().next().getMessage()).contains("Remote Cache:");
  }

  @Test
  public void testDownloadAndRead_fileUriBypassesGrpc() throws Exception {
    remoteOptions.setIncompatibleRemoteDownloaderForRegistries(true);
    remoteOptions.setRemoteDownloaderLocalFallback(false);
    serviceRegistry.addService(
        new FetchImplBase() {
          @Override
          public void fetchBlob(
              FetchBlobRequest request, StreamObserver<FetchBlobResponse> responseObserver) {
            responseObserver.onError(
                new AssertionError("gRPC downloader should not be called for file: URLs"));
          }
        });
    byte[] fileBytes = "local registry file".getBytes(UTF_8);
    Downloader fallbackDownloader = mock(Downloader.class);
    when(fallbackDownloader.downloadAndRead(any(), any(), any(), any(), any()))
        .thenReturn(fileBytes);

    final GrpcRemoteDownloader downloader =
        newDownloader(new InMemoryCacheClient(), fallbackDownloader);

    byte[] downloaded =
        downloader.downloadAndRead(
            ImmutableList.of(URI.create("file:///tmp/registry/modules/foo/1.0/MODULE.bazel")),
            StaticCredentials.EMPTY,
            Optional.empty(),
            eventHandler,
            ImmutableMap.of());

    assertThat(downloaded).isEqualTo(fileBytes);
    assertThat(eventHandler.getPosts()).isEmpty();
  }
}
