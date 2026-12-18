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
package com.google.devtools.build.lib.bazel.repository.downloader;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.bazel.repository.downloader.DownloaderTestUtils.sendLines;
import static com.google.devtools.build.lib.bazel.repository.downloader.HttpParser.readHttpRequest;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.Hashing;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.authandtls.StaticCredentials;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import java.io.ByteArrayInputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.OutputStream;
import java.io.StringReader;
import java.net.ConnectException;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketException;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.After;
import org.junit.Ignore;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.rules.Timeout;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.stubbing.Answer;

/** Tests for {@link HttpDownloader} */
@RunWith(JUnit4.class)
public class HttpDownloaderTest {

  @Rule public final TemporaryFolder workingDir = new TemporaryFolder();

  @Rule public final Timeout timeout = new Timeout(30, SECONDS);

  private final ExtendedEventHandler eventHandler = mock(ExtendedEventHandler.class);
  private final DownloadCache downloadCache = mock(DownloadCache.class);
  // Scale timeouts down to make test fast.
  private final HttpDownloader httpDownloader = new HttpDownloader(0, Duration.ZERO, 8, .1f);
  private final DownloadManager downloadManager =
      new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);

  private final ExecutorService executor = Executors.newFixedThreadPool(2);
  private final JavaIoFileSystem fs;

  public HttpDownloaderTest() {
    fs = new JavaIoFileSystem(DigestHashFunction.SHA256);
  }

  @After
  public void after() {
    executor.shutdown();
  }

  private record BlockingServer(
      ServerSocket socket,
      AtomicInteger requestCount,
      CountDownLatch requestReceived,
      CountDownLatch releaseResponse)
      implements AutoCloseable {
    @Override
    public void close() throws IOException {
      socket.close();
    }
  }

  /**
   * Starts a server that serves "hello" to every request. The first response is held until {@code
   * releaseResponse} is counted down so that tests can overlap concurrent downloads.
   */
  private BlockingServer startBlockingServer() throws IOException {
    return startBlockingServer("HTTP/1.1 200 OK", "hello");
  }

  private BlockingServer startBlockingServer(String statusLine, String body) throws IOException {
    ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null));
    AtomicInteger requestCount = new AtomicInteger();
    CountDownLatch requestReceived = new CountDownLatch(1);
    CountDownLatch releaseResponse = new CountDownLatch(1);
    @SuppressWarnings("unused")
    Future<?> possiblyIgnoredError =
        executor.submit(
            () -> {
              try {
                while (true) {
                  Socket socket = server.accept();
                  requestCount.incrementAndGet();
                  readHttpRequest(socket.getInputStream());
                  requestReceived.countDown();
                  releaseResponse.await();
                  sendLines(
                      socket,
                      statusLine,
                      "Connection: close",
                      "Content-Length: " + body.length(),
                      "",
                      body);
                  socket.close();
                }
              } catch (SocketException | InterruptedException e) {
                // server closed
              }
              return null;
            });
    return new BlockingServer(server, requestCount, requestReceived, releaseResponse);
  }

  private static Optional<Checksum> helloChecksum() throws Checksum.InvalidChecksumException {
    return Optional.of(
        Checksum.fromString(
            DownloadCache.KeyType.SHA256,
            Hashing.sha256().hashBytes("hello".getBytes(UTF_8)).toString()));
  }

  @Test
  public void downloadFrom1UrlOk() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "hello");
                }
                return null;
              });

      Path resultingFile =
          download(
              downloadManager,
              Collections.singletonList(
                  URI.create(String.format("http://localhost:%d/foo", server.getLocalPort()))),
              Collections.emptyMap(),
              Collections.emptyMap(),
              Optional.empty(),
              "testCanonicalId",
              Optional.empty(),
              fs.getPath(workingDir.newFile().getAbsolutePath()),
              Collections.emptyMap(),
              "testRepo");

      assertThat(new String(FileSystemUtils.readContent(resultingFile), UTF_8)).isEqualTo("hello");
    }
  }

  @Test
  public void concurrentDownloadsOfSameUrl_areCoalesced() throws Exception {
    try (BlockingServer server = startBlockingServer()) {
      Path cacheDir = fs.getPath(workingDir.newFolder().getAbsolutePath());
      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(cacheDir);
      downloadCache.setHardlink(true);
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI url =
          URI.create(String.format("http://localhost:%d/foo", server.socket().getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(server.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      server.releaseResponse().countDown();

      Path result1 = downloadManager.finalizeDownload(download1);
      Path result2 = downloadManager.finalizeDownload(download2);
      downloadExecutor.shutdown();

      assertThat(new String(FileSystemUtils.readContent(result1), UTF_8)).isEqualTo("hello");
      assertThat(new String(FileSystemUtils.readContent(result2), UTF_8)).isEqualTo("hello");
      assertThat(server.requestCount().get()).isEqualTo(1);

      // The caller that joined the download gets a hardlink to the repository cache entry.
      Path cacheValue =
          DownloadCache.KeyType.SHA256.getCachePath(cacheDir)
              .getChild(helloChecksum().get().toString())
              .getChild(DownloadCache.DEFAULT_CACHE_FILENAME);
      assertThat(
              Files.isSameFile(
                  Paths.get(result2.getPathString()), Paths.get(cacheValue.getPathString())))
          .isTrue();
    }
  }

  @Test
  public void concurrentDownloadsWithoutChecksum_areNotCoalesced() throws Exception {
    try (BlockingServer server = startBlockingServer()) {
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI url =
          URI.create(String.format("http://localhost:%d/foo", server.socket().getLocalPort()));
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              Optional.empty(),
              "testCanonicalId",
              Optional.empty(),
              fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1"),
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(server.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              Optional.empty(),
              "testCanonicalId",
              Optional.empty(),
              fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2"),
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      server.releaseResponse().countDown();

      downloadManager.finalizeDownload(download1);
      downloadManager.finalizeDownload(download2);
      downloadExecutor.shutdown();

      assertThat(server.requestCount().get()).isEqualTo(2);
    }
  }

  @Test
  public void concurrentDownloadsWithDifferentCanonicalId_areNotCoalesced() throws Exception {
    try (BlockingServer server = startBlockingServer()) {
      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(fs.getPath(workingDir.newFolder().getAbsolutePath()));
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI url =
          URI.create(String.format("http://localhost:%d/foo", server.socket().getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(server.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "otherCanonicalId",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      server.releaseResponse().countDown();

      Path result1 = downloadManager.finalizeDownload(download1);
      Path result2 = downloadManager.finalizeDownload(download2);
      downloadExecutor.shutdown();

      assertThat(new String(FileSystemUtils.readContent(result1), UTF_8)).isEqualTo("hello");
      assertThat(new String(FileSystemUtils.readContent(result2), UTF_8)).isEqualTo("hello");
      // The repository cache restricts hits to entries with a matching canonicalId, so downloads
      // with different canonicalIds are not deduplicated.
      assertThat(server.requestCount().get()).isEqualTo(2);
    }
  }

  @Test
  public void failedSharedDownload_fallsBackToOwnDownload() throws Exception {
    try (BlockingServer server = startBlockingServer("HTTP/1.1 404 Not Found", "")) {
      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(fs.getPath(workingDir.newFolder().getAbsolutePath()));
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI url =
          URI.create(String.format("http://localhost:%d/foo", server.socket().getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(server.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      server.releaseResponse().countDown();

      // Both fail because the URL returns 404.
      assertThrows(IOException.class, () -> downloadManager.finalizeDownload(download1));
      assertThrows(IOException.class, () -> downloadManager.finalizeDownload(download2));
      downloadExecutor.shutdown();
      assertThat(server.requestCount().get()).isEqualTo(2);
    }
  }

  @Test
  public void failedSharedDownload_joinerSucceedsViaOwnMirror() throws Exception {
    try (BlockingServer badServer = startBlockingServer("HTTP/1.1 404 Not Found", "");
        BlockingServer goodServer = startBlockingServer()) {
      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(fs.getPath(workingDir.newFolder().getAbsolutePath()));
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI badUrl =
          URI.create(String.format("http://localhost:%d/foo", badServer.socket().getLocalPort()));
      URI goodUrl =
          URI.create(String.format("http://localhost:%d/foo", goodServer.socket().getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(badUrl),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(badServer.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(badUrl, goodUrl),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      badServer.releaseResponse().countDown();
      goodServer.releaseResponse().countDown();

      // The caller holding a working mirror URL retries on its own and succeeds.
      assertThrows(IOException.class, () -> downloadManager.finalizeDownload(download1));
      Path result2 = downloadManager.finalizeDownload(download2);
      downloadExecutor.shutdown();

      assertThat(new String(FileSystemUtils.readContent(result2), UTF_8)).isEqualTo("hello");
      assertThat(badServer.requestCount().get()).isEqualTo(2);
      assertThat(goodServer.requestCount().get()).isEqualTo(1);
    }
  }

  @Test
  public void concurrentDownloadsWithEmptyCanonicalId_areCoalesced() throws Exception {
    try (BlockingServer server = startBlockingServer()) {
      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(fs.getPath(workingDir.newFolder().getAbsolutePath()));
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      ExecutorService downloadExecutor = Executors.newFixedThreadPool(2);
      URI url =
          URI.create(String.format("http://localhost:%d/foo", server.socket().getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              /* canonicalId= */ "",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      assertThat(server.requestReceived().await(10, SECONDS)).isTrue();
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              /* canonicalId= */ "",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      server.releaseResponse().countDown();

      Path result1 = downloadManager.finalizeDownload(download1);
      Path result2 = downloadManager.finalizeDownload(download2);
      downloadExecutor.shutdown();

      assertThat(new String(FileSystemUtils.readContent(result1), UTF_8)).isEqualTo("hello");
      assertThat(new String(FileSystemUtils.readContent(result2), UTF_8)).isEqualTo("hello");
      assertThat(server.requestCount().get()).isEqualTo(1);
    }
  }

  @Test
  public void canceledDownload_canBeRetried() throws Exception {
    AtomicInteger requestCount = new AtomicInteger();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null));
        ExecutorService downloadExecutor = Executors.newSingleThreadExecutor()) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try {
                  while (true) {
                    Socket socket = server.accept();
                    requestCount.incrementAndGet();
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Connection: close",
                        "Content-Length: 5",
                        "",
                        "hello");
                    socket.close();
                  }
                } catch (SocketException e) {
                  // server closed
                }
                return null;
              });

      CountDownLatch blockExecutor = new CountDownLatch(1);
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          downloadExecutor.submit(
              () -> {
                blockExecutor.await();
                return null;
              });

      DownloadCache downloadCache = new DownloadCache();
      downloadCache.setPath(fs.getPath(workingDir.newFolder().getAbsolutePath()));
      DownloadManager downloadManager =
          new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
      URI url = URI.create(String.format("http://localhost:%d/foo", server.getLocalPort()));
      Path destination1 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file1");
      Path destination2 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file2");
      Path destination3 = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("file3");
      Future<Path> download1 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination1,
              ImmutableMap.of(),
              "testRepo1",
              /* mayHardlink= */ true);
      Future<Path> download2 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination2,
              ImmutableMap.of(),
              "testRepo2",
              /* mayHardlink= */ true);

      // Both downloads are canceled while the download task is still queued behind the blocker.
      assertThat(download1.cancel(false)).isTrue();
      assertThat(download2.cancel(false)).isTrue();
      blockExecutor.countDown();

      Future<Path> download3 =
          downloadManager.startDownload(
              downloadExecutor,
              ImmutableList.of(url),
              ImmutableMap.of(),
              ImmutableMap.of(),
              helloChecksum(),
              "testCanonicalId",
              Optional.empty(),
              destination3,
              ImmutableMap.of(),
              "testRepo3",
              /* mayHardlink= */ true);
      Path result = downloadManager.finalizeDownload(download3);

      assertThat(new String(FileSystemUtils.readContent(result), UTF_8)).isEqualTo("hello");
      assertThat(requestCount.get()).isEqualTo(1);
    }
  }

  @Test
  public void downloadFrom1UrlOk_specialCharInBasename() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "hello");
                }
                return null;
              });

      Path resultingFile =
          download(
              downloadManager,
              Collections.singletonList(
                  URI.create(
                      String.format("http://localhost:%d/arch:ve.zip", server.getLocalPort()))),
              Collections.emptyMap(),
              Collections.emptyMap(),
              Optional.empty(),
              "testCanonicalId",
              Optional.of("zip"),
              fs.getPath(workingDir.newFolder().getAbsolutePath()),
              Collections.emptyMap(),
              "testRepo");

      assertThat(new String(FileSystemUtils.readContent(resultingFile), UTF_8)).isEqualTo("hello");
      assertThat(resultingFile.asFragment().getFileExtension()).isEqualTo("zip");
      assertThat(resultingFile.asFragment().getBaseName()).doesNotContain(":");
    }
  }

  @Test
  public void downloadFromOpaqueFileUrl_withExplicitOutput() throws Exception {
    Downloader downloader = mock(Downloader.class);
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }
                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("file:../vendored_lodash-4.17.21.tgz")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            fs.getPath(workingDir.newFile().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8))
        .isEqualTo("content");
  }

  @Test
  public void downloadFromOpaqueFileUrl_withType() throws Exception {
    Downloader downloader = mock(Downloader.class);
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }
                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("file:../vendored_lodash-4.17.21.tgz")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.of("tgz"),
            fs.getPath(workingDir.newFolder().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(result.getBaseName()).isEqualTo("vendored_lodash-4.17.21.tgz");
    assertThat(new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8))
        .isEqualTo("content");
  }

  @Test
  public void downloadFromOpaqueFileUrl_withEscapedQuestionMarkAndType() throws Exception {
    Downloader downloader = mock(Downloader.class);
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }
                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("file:../foo%3Fbar.tgz")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.of("tgz"),
            fs.getPath(workingDir.newFolder().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(result.getBaseName()).isEqualTo("foo_bar.tgz");
    assertThat(new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8))
        .isEqualTo("content");
  }

  @Test
  public void getCandidateFileNames_opaqueFileUrlWithEscapedQuestionMark() {
    assertThat(
            DownloadManager.getCandidateFileNames(
                URI.create("file:../foo%3Fbar.tgz"), fs.getPath("/tmp/foo_bar.tgz")))
        .containsExactly("foo?bar.tgz", "foo_bar.tgz");
  }

  @Test
  public void rewriterBlocksAllUrls_cacheHitPreservesUrlFileName() throws Exception {
    // When an all-blocking --downloader_config removes every URL, the request can only be served
    // from the repository cache by checksum. The resulting file name must still be derived from the
    // original URL so that its extension is preserved: download_and_extract infers the archive type
    // from the file suffix, so a name like "cacheprobe" (with no suffix) breaks extraction.
    UrlRewriter blockAll =
        new UrlRewriter(
            ImmutableList.of("/dev/null"), ImmutableList.of(new StringReader("block *")));
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, httpDownloader, httpDownloader, eventHandler);
    downloadManager.setUrlRewriter(blockAll);

    byte[] data = "content".getBytes(UTF_8);
    when(downloadCache.isEnabled()).thenReturn(true);
    when(downloadCache.get(any(), any(), any(), any(), anyBoolean()))
        .thenAnswer(
            (Answer<Path>)
                invocationOnMock -> {
                  Path targetPath = invocationOnMock.getArgument(1, Path.class);
                  try (OutputStream outputStream = targetPath.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }
                  return targetPath;
                });
    Checksum checksum =
        Checksum.fromString(
            DownloadCache.KeyType.SHA256, Hashing.sha256().hashBytes(data).toString());

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("http://mirror.example/archive.tar.gz")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.of(checksum),
            "testCanonicalId",
            // download_and_extract passes an (often empty) type and relies on the file extension.
            Optional.of(""),
            fs.getPath(workingDir.newFolder().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(result.getBaseName()).isEqualTo("archive.tar.gz");
  }

  @Test
  public void downloadFrom2UrlsFirstOk() throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = server1.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content1");
                  }
                }
                return null;
              });

      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = server2.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content2");
                  }
                }
                return null;
              });

      final List<URI> urls = new ArrayList<>(2);
      urls.add(URI.create(String.format("http://localhost:%d/foo", server1.getLocalPort())));
      urls.add(URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      Path resultingFile =
          download(
              downloadManager,
              urls,
              Collections.emptyMap(),
              Collections.emptyMap(),
              Optional.empty(),
              "testCanonicalId",
              Optional.empty(),
              fs.getPath(workingDir.newFile().getAbsolutePath()),
              Collections.emptyMap(),
              "testRepo");

      assertThat(new String(FileSystemUtils.readContent(resultingFile), UTF_8))
          .isEqualTo("content1");
    }
  }

  @Ignore("b/182150157")
  @Test
  public void downloadFrom2UrlsFirstSocketTimeoutOnBodyReadSecondOk()
      throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                Socket socket = server1.accept();
                readHttpRequest(socket.getInputStream());

                sendLines(
                    socket,
                    "HTTP/1.1 200 OK",
                    "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                    "Connection: close",
                    "Content-Type: text/plain",
                    "",
                    "content1");

                // Never close the socket to cause SocketTimeoutException during body read on client
                // side.
                return null;
              });

      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = server2.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content2");
                  }
                }
                return null;
              });

      final List<URI> urls = new ArrayList<>(2);
      urls.add(URI.create(String.format("http://localhost:%d/foo", server1.getLocalPort())));
      urls.add(URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      Path resultingFile =
          download(
              downloadManager,
              urls,
              Collections.emptyMap(),
              Collections.emptyMap(),
              Optional.empty(),
              "testCanonicalId",
              Optional.empty(),
              fs.getPath(workingDir.newFile().getAbsolutePath()),
              Collections.emptyMap(),
              "testRepo");

      assertThat(new String(FileSystemUtils.readContent(resultingFile), UTF_8))
          .isEqualTo("content2");
    }
  }

  @Ignore("b/182150157")
  @Test
  public void downloadFrom2UrlsBothSocketTimeoutDuringBodyRead()
      throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                Socket socket = server1.accept();
                readHttpRequest(socket.getInputStream());

                sendLines(
                    socket,
                    "HTTP/1.1 200 OK",
                    "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                    "Connection: close",
                    "Content-Type: text/plain",
                    "",
                    "content1");

                // Never close the socket to cause SocketTimeoutException during body read on client
                // side.
                return null;
              });

      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                Socket socket = server1.accept();
                readHttpRequest(socket.getInputStream());

                sendLines(
                    socket,
                    "HTTP/1.1 200 OK",
                    "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                    "Connection: close",
                    "Content-Type: text/plain",
                    "",
                    "content2");

                // Never close the socket to cause SocketTimeoutException during body read on client
                // side.
                return null;
              });

      final List<URI> urls = new ArrayList<>(2);
      urls.add(URI.create(String.format("http://localhost:%d/foo", server1.getLocalPort())));
      urls.add(URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      Path outputFile = fs.getPath(workingDir.newFile().getAbsolutePath());
      try {
        download(
            downloadManager,
            urls,
            Collections.emptyMap(),
            Collections.emptyMap(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            outputFile,
            Collections.emptyMap(),
            "testRepo");
        fail("Should have thrown");
      } catch (IOException expected) {
        assertThat(expected.getSuppressed()).hasLength(2);

        for (Throwable suppressed : expected.getSuppressed()) {
          assertThat(suppressed).isInstanceOf(IOException.class);
          assertThat(suppressed).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
        }
      }
    }
  }

  @Test
  public void downloadFrom2UrlsFirstTlsErrorSecondOk() throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      Future<?> server1Future =
          executor.submit(
              () -> {
                // Determine which port was assigned
                try (Socket socket = server1.accept()) {
                  // Write garbage to trigger SSL handshake failure on client
                  socket.getOutputStream().write("Not SSL".getBytes(UTF_8));
                }
                return null;
              });

      Future<?> server2Future =
          executor.submit(
              () -> {
                try (Socket socket = server2.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "",
                      "content2");
                }
                return null;
              });

      final List<URI> urls = new ArrayList<>(2);
      // Use https for the first one to trigger SSL handshake
      urls.add(URI.create(String.format("https://localhost:%d/foo", server1.getLocalPort())));
      urls.add(URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      Path resultingFile = fs.getPath(workingDir.newFile().getAbsolutePath());

      httpDownloader.download(
          urls,
          ImmutableMap.of(),
          StaticCredentials.EMPTY,
          Optional.empty(),
          "testCanonicalId",
          resultingFile,
          eventHandler,
          ImmutableMap.of(),
          Optional.empty(),
          "testRepo");

      try {
        server1Future.get();
        server2Future.get();
      } catch (ExecutionException e) {
        throw new IOException(e.getCause());
      }

      assertThat(new String(FileSystemUtils.readContent(resultingFile), UTF_8))
          .isEqualTo("content2");
    }
  }

  @Test
  public void downloadOneUrl_ok() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "hello");
                }
                return null;
              });
      Path destination = fs.getPath(workingDir.newFile().getAbsolutePath());
      httpDownloader.download(
          Collections.singletonList(
              URI.create(String.format("http://localhost:%d/foo", server.getLocalPort()))),
          Collections.emptyMap(),
          StaticCredentials.EMPTY,
          Optional.empty(),
          "testCanonicalId",
          destination,
          eventHandler,
          Collections.emptyMap(),
          Optional.empty(),
          "context");

      assertThat(new String(FileSystemUtils.readContent(destination), UTF_8)).isEqualTo("hello");
    }
  }

  @Test
  public void downloadOneUrl_notFound() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 404 Not Found",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "");
                }
                return null;
              });
      assertThrows(
          IOException.class,
          () ->
              httpDownloader.download(
                  Collections.singletonList(
                      URI.create(String.format("http://localhost:%d/foo", server.getLocalPort()))),
                  Collections.emptyMap(),
                  StaticCredentials.EMPTY,
                  Optional.empty(),
                  "testCanonicalId",
                  fs.getPath(workingDir.newFile().getAbsolutePath()),
                  eventHandler,
                  Collections.emptyMap(),
                  Optional.empty(),
                  "context"));
    }
  }

  @Test
  public void downloadTwoUrls_firstNotFoundAndSecondOk() throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server1.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 404 Not Found",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "");
                }
                return null;
              });

      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = server2.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content2");
                  }
                }
                return null;
              });

      final List<URI> urls = new ArrayList<>(2);
      urls.add(URI.create(String.format("http://localhost:%d/foo", server1.getLocalPort())));
      urls.add(URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      Path destination = fs.getPath(workingDir.newFile().getAbsolutePath());
      httpDownloader.download(
          urls,
          Collections.emptyMap(),
          StaticCredentials.EMPTY,
          Optional.empty(),
          "testCanonicalId",
          destination,
          eventHandler,
          Collections.emptyMap(),
          Optional.empty(),
          "context");

      assertThat(new String(FileSystemUtils.readContent(destination), UTF_8)).isEqualTo("content2");
    }
  }

  @Test
  public void downloadAndRead_ok() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "hello");
                }
                return null;
              });

      assertThat(
              new String(
                  httpDownloader.downloadAndRead(
                      ImmutableList.of(
                          URI.create(
                              String.format("http://localhost:%d/foo", server.getLocalPort()))),
                      StaticCredentials.EMPTY,
                      Optional.empty(),
                      eventHandler,
                      Collections.emptyMap()),
                  UTF_8))
          .isEqualTo("hello");
    }
  }

  @Test
  public void downloadAndRead_notFound() throws IOException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 404 Not Found",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "");
                }
                return null;
              });

      assertThrows(
          IOException.class,
          () ->
              httpDownloader.downloadAndRead(
                  ImmutableList.of(
                      URI.create(String.format("http://localhost:%d/foo", server.getLocalPort()))),
                  StaticCredentials.EMPTY,
                  Optional.empty(),
                  eventHandler,
                  Collections.emptyMap()));
    }
  }

  @Test
  public void downloadAndRead_checksumProvided()
      throws IOException, Checksum.InvalidChecksumException, InterruptedException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 5",
                      "",
                      "hello");
                }
                return null;
              });

      assertThat(
              new String(
                  httpDownloader.downloadAndRead(
                      ImmutableList.of(
                          URI.create(
                              String.format("http://localhost:%d/foo", server.getLocalPort()))),
                      StaticCredentials.EMPTY,
                      Optional.of(
                          Checksum.fromString(
                              DownloadCache.KeyType.SHA256,
                              Hashing.sha256()
                                  .hashBytes(StringUnsafe.getInternalStringBytes("hello"))
                                  .toString())),
                      eventHandler,
                      ImmutableMap.of()),
                  UTF_8))
          .isEqualTo("hello");
    }
  }

  @Test
  public void downloadAndRead_checksumMismatch() throws IOException {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 9",
                      "",
                      "malicious");
                }
                return null;
              });

      var e =
          assertThrows(
              IOException.class,
              () ->
                  httpDownloader.downloadAndRead(
                      ImmutableList.of(
                          URI.create(
                              String.format("http://localhost:%d/foo", server.getLocalPort()))),
                      StaticCredentials.EMPTY,
                      Optional.of(
                          Checksum.fromString(
                              DownloadCache.KeyType.SHA256,
                              Hashing.sha256().hashUnencodedChars("hello").toString())),
                      eventHandler,
                      ImmutableMap.of()));
      assertThat(e).hasMessageThat().contains("Checksum was");
      assertThat(e.getSuppressed()).hasLength(1);
      assertThat(e.getSuppressed()[0]).isInstanceOf(UnrecoverableHttpException.class);
    }
  }

  @Test
  public void downloadAndRead_twoUrlsNotFound_suppressesEachFailure() throws IOException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      for (ServerSocket server : ImmutableList.of(server1, server2)) {
        @SuppressWarnings("unused")
        Future<?> possiblyIgnoredError =
            executor.submit(() -> {
              try (Socket socket = server.accept()) {
                readHttpRequest(socket.getInputStream());
                sendLines(
                    socket,
                    "HTTP/1.1 404 Not Found",
                    "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                    "Connection: close",
                    "Content-Type: text/plain",
                    "Content-Length: 0",
                    "",
                    "");
              }
              return null;
            });
      }

      var e =
          assertThrows(
              FileNotFoundException.class,
              () ->
                  httpDownloader.downloadAndRead(
                      ImmutableList.of(
                          URI.create(
                              String.format("http://localhost:%d/foo", server1.getLocalPort())),
                          URI.create(
                              String.format("http://localhost:%d/foo", server2.getLocalPort()))),
                      StaticCredentials.EMPTY,
                      Optional.empty(),
                      eventHandler,
                      ImmutableMap.of()));
      // As with download(), every per-URL failure is attached to the thrown exception, so that
      // DownloadManager sees the same structure for both when deciding whether to retry.
      assertThat(e.getSuppressed()).hasLength(2);
      for (Throwable suppressed : e.getSuppressed()) {
        assertThat(suppressed).isInstanceOf(FileNotFoundException.class);
      }
    }
  }

  @Test
  public void downloadAndRead_twoUrlsFirstNotFoundAndSecondOk()
      throws IOException, InterruptedException {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server1.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 404 Not Found",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 0",
                      "",
                      "");
                }
                return null;
              });

      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = server2.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content2");
                  }
                }
                return null;
              });

      ImmutableList<URI> urls =
          ImmutableList.of(
              URI.create(String.format("http://localhost:%d/foo", server1.getLocalPort())),
              URI.create(String.format("http://localhost:%d/foo", server2.getLocalPort())));

      byte[] content =
          httpDownloader.downloadAndRead(
              urls,
              StaticCredentials.EMPTY,
              Optional.empty(),
              eventHandler,
              Collections.emptyMap());

      assertThat(new String(content, UTF_8)).isEqualTo("content2");
    }
  }

  @Test
  public void downloadAndReadOneUrlForBzlmod_fallsBackToNextRewrittenUrl()
      throws IOException, InterruptedException {
    try (ServerSocket primary = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket fallback = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      // The first (e.g. proxy/mirror) URL fails ...
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = primary.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 404 Not Found",
                      "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 0",
                      "",
                      "");
                }
                return null;
              });

      // ... so the read must fall back to the second (e.g. direct) URL.
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(
              () -> {
                while (!executor.isShutdown()) {
                  try (Socket socket = fallback.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "",
                        "content2");
                  }
                }
                return null;
              });

      URI originalUrl = URI.create("https://example.com/foo");
      URI primaryUrl = URI.create(String.format("http://localhost:%d/foo", primary.getLocalPort()));
      URI fallbackUrl =
          URI.create(String.format("http://localhost:%d/foo", fallback.getLocalPort()));

      // A rewriter that expands the single registry URL into an ordered [primary, fallback] list,
      // like e.g. a proxy/mirror rewrite with a direct-URL fallback.
      UrlRewriter rewriter = mock(UrlRewriter.class);
      when(rewriter.amend(any()))
          .thenReturn(
              ImmutableList.of(
                  UrlRewriter.RewrittenURL.create(primaryUrl, true),
                  UrlRewriter.RewrittenURL.create(fallbackUrl, true)));
      when(rewriter.updateAuthHeaders(any(), any(), any())).thenReturn(ImmutableMap.of());
      downloadManager.setUrlRewriter(rewriter);

      byte[] content =
          downloadManager.downloadAndReadOneUrlForBzlmod(
              originalUrl, Collections.emptyMap(), Optional.empty());

      assertThat(new String(content, UTF_8)).isEqualTo("content2");
    }
  }

  @Test
  public void download_contentLengthMismatch_propagateErrorIfNotRetry() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    // do not retry
    downloadManager.setRetries(0);
    AtomicInteger times = new AtomicInteger(0);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  times.getAndIncrement();
                  throw new ContentLengthMismatchException(0, data.length);
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    assertThrows(
        ContentLengthMismatchException.class,
        () ->
            download(
                downloadManager,
                ImmutableList.of(URI.create("http://localhost")),
                Collections.emptyMap(),
                ImmutableMap.of(),
                Optional.empty(),
                "testCanonicalId",
                Optional.empty(),
                fs.getPath(workingDir.newFile().getAbsolutePath()),
                ImmutableMap.of(),
                "testRepo"));

    assertThat(times.get()).isEqualTo(1);
  }

  @Test
  public void download_contentLengthMismatch_retries() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    int retries = 5;
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    downloadManager.setRetries(retries);
    AtomicInteger times = new AtomicInteger(0);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  if (times.getAndIncrement() < 3) {
                    throw new ContentLengthMismatchException(0, data.length);
                  }
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }

                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("http://localhost")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            fs.getPath(workingDir.newFile().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(times.get()).isEqualTo(4);
    String content = new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8);
    assertThat(content).isEqualTo("content");
  }

  @Test
  public void download_contentLengthMismatchWithOtherErrors_retries() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    int retries = 5;
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    downloadManager.setRetries(retries);
    AtomicInteger times = new AtomicInteger(0);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  if (times.getAndIncrement() < 3) {
                    IOException e = new IOException();
                    e.addSuppressed(new ContentLengthMismatchException(0, data.length));
                    e.addSuppressed(new IOException());
                    throw e;
                  }
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }

                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("http://localhost")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            fs.getPath(workingDir.newFile().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(times.get()).isEqualTo(4);
    String content = new String(result.getInputStream().readAllBytes(), UTF_8);
    assertThat(content).isEqualTo("content");
  }

  @Test
  public void download_connectException_doesNotRetry() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    downloadManager.setRetries(5);
    AtomicInteger times = new AtomicInteger(0);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  times.getAndIncrement();
                  IOException e = new IOException();
                  e.addSuppressed(new ConnectException("Connection refused"));
                  throw e;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    assertThrows(
        IOException.class,
        () ->
            download(
                downloadManager,
                ImmutableList.of(URI.create("http://localhost")),
                ImmutableMap.of(),
                ImmutableMap.of(),
                Optional.empty(),
                "testCanonicalId",
                Optional.empty(),
                fs.getPath(workingDir.newFile().getAbsolutePath()),
                ImmutableMap.of(),
                "testRepo"));

    assertThat(times.get()).isEqualTo(1);
  }

  @Test
  public void download_socketException_retries() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    int retries = 5;
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    downloadManager.setRetries(retries);
    AtomicInteger times = new AtomicInteger(0);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  if (times.getAndIncrement() < 3) {
                    throw new SocketException("Connection reset");
                  }
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }

                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("http://localhost")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            fs.getPath(workingDir.newFile().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(times.get()).isEqualTo(4);
    String content = new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8);
    assertThat(content).isEqualTo("content");
  }

  @Test
  public void download_socketExceptionWithOtherErrors_retries() throws Exception {
    Downloader downloader = mock(Downloader.class);
    HttpDownloader httpDownloader = mock(HttpDownloader.class);
    int retries = 5;
    DownloadManager downloadManager =
        new DownloadManager(downloadCache, downloader, httpDownloader, eventHandler);
    downloadManager.setRetries(retries);
    AtomicInteger times = new AtomicInteger(0);
    byte[] data = "content".getBytes(UTF_8);
    doAnswer(
            (Answer<Void>)
                invocationOnMock -> {
                  if (times.getAndIncrement() < 3) {
                    IOException e = new IOException();
                    e.addSuppressed(new SocketException("Connection reset"));
                    e.addSuppressed(new IOException());
                    throw e;
                  }
                  Path output = invocationOnMock.getArgument(5, Path.class);
                  try (OutputStream outputStream = output.getOutputStream()) {
                    ByteStreams.copy(new ByteArrayInputStream(data), outputStream);
                  }

                  return null;
                })
        .when(downloader)
        .download(any(), any(), any(), any(), any(), any(), any(), any(), any(), eq("testRepo"));

    Path result =
        download(
            downloadManager,
            ImmutableList.of(URI.create("http://localhost")),
            ImmutableMap.of(),
            ImmutableMap.of(),
            Optional.empty(),
            "testCanonicalId",
            Optional.empty(),
            fs.getPath(workingDir.newFile().getAbsolutePath()),
            ImmutableMap.of(),
            "testRepo");

    assertThat(times.get()).isEqualTo(4);
    String content = new String(ByteStreams.toByteArray(result.getInputStream()), UTF_8);
    assertThat(content).isEqualTo("content");
  }

  @Test
  public void download_crossOriginRedirect_stripsSensitiveHeaders() throws Exception {
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      Map<String, List<String>> server2Headers = new HashMap<>();

      Future<?> server1Future =
          executor.submit(
              () -> {
                try (Socket socket = server1.accept()) {
                  readHttpRequest(socket.getInputStream());
                  sendLines(
                      socket,
                      "HTTP/1.1 302 Found",
                      "Location: http://localhost:" + server2.getLocalPort() + "/redirected",
                      "Connection: close",
                      "");
                }
                return null;
              });

      Future<?> server2Future =
          executor.submit(
              () -> {
                try (Socket socket = server2.accept()) {
                  readHttpRequest(socket.getInputStream(), server2Headers);
                  sendLines(
                      socket,
                      "HTTP/1.1 200 OK",
                      "Connection: close",
                      "Content-Type: text/plain",
                      "Content-Length: 15",
                      "",
                      "redirected-data");
                }
                return null;
              });

      Path destination = fs.getPath(workingDir.newFile().getAbsolutePath());
      ImmutableMap<String, List<String>> headers =
          ImmutableMap.of(
              "Authorization", ImmutableList.of("Bearer secret"),
              "Proxy-Authorization", ImmutableList.of("Basic proxysecret"),
              "Cookie", ImmutableList.of("session=123"),
              "Cookie2", ImmutableList.of("$Version=1"),
              "Custom-Header", ImmutableList.of("custom-value"));

      httpDownloader.download(
          Collections.singletonList(
              URI.create(String.format("http://localhost:%d/original", server1.getLocalPort()))),
          headers,
          StaticCredentials.EMPTY,
          Optional.empty(),
          "testCanonicalId",
          destination,
          eventHandler,
          ImmutableMap.of(),
          Optional.empty(),
          "testRepo");

      server1Future.get();
      server2Future.get();

      assertThat(new String(FileSystemUtils.readContent(destination), UTF_8))
          .isEqualTo("redirected-data");
      assertThat(server2Headers).doesNotContainKey("authorization");
      assertThat(server2Headers).doesNotContainKey("proxy-authorization");
      assertThat(server2Headers).doesNotContainKey("cookie");
      assertThat(server2Headers).doesNotContainKey("cookie2");
      assertThat(server2Headers).containsKey("custom-header");
      assertThat(server2Headers.get("custom-header")).containsExactly("custom-value");
    }
  }

  @Test
  public void download_limitAppliesPerHost() throws Exception {
    HttpDownloader limitedDownloader = new HttpDownloader(0, Duration.ZERO, 1, .1f);
    CountDownLatch blockedRequestReceived = new CountDownLatch(1);
    CountDownLatch otherDownloadDone = new CountDownLatch(1);
    try (ServerSocket blockedServer = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket otherServer = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(() -> {
            try (Socket socket = blockedServer.accept()) {
              readHttpRequest(socket.getInputStream());
              blockedRequestReceived.countDown();
              otherDownloadDone.await();
              sendLines(
                  socket,
                  "HTTP/1.1 200 OK",
                  "Connection: close",
                  "Content-Length: 7",
                  "",
                  "blocked");
            }
            return null;
          });
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError2 =
          executor.submit(() -> {
            try (Socket socket = otherServer.accept()) {
              readHttpRequest(socket.getInputStream());
              sendLines(
                  socket, "HTTP/1.1 200 OK", "Connection: close", "Content-Length: 5", "", "other");
            }
            return null;
          });

      Path blockedDestination = fs.getPath(workingDir.newFile().getAbsolutePath());
      FutureTask<Void> blockedDownload =
          new FutureTask<>(() -> {
            limitedDownloader.download(
                ImmutableList.of(
                    URI.create(
                        String.format(
                            "http://localhost:%d/blocked", blockedServer.getLocalPort()))),
                ImmutableMap.of(),
                StaticCredentials.EMPTY,
                Optional.empty(),
                "testCanonicalId",
                blockedDestination,
                eventHandler,
                ImmutableMap.of(),
                Optional.empty(),
                "testRepo");
            return null;
          });
      new Thread(blockedDownload).start();
      blockedRequestReceived.await();

      String otherHost =
          otherServer.getInetAddress() instanceof Inet6Address ? "[::1]" : "127.0.0.1";
      Path otherDestination = fs.getPath(workingDir.newFile().getAbsolutePath());
      limitedDownloader.download(
          ImmutableList.of(
              URI.create(
                  String.format("http://%s:%d/other", otherHost, otherServer.getLocalPort()))),
          ImmutableMap.of(),
          StaticCredentials.EMPTY,
          Optional.empty(),
          "testCanonicalId",
          otherDestination,
          eventHandler,
          ImmutableMap.of(),
          Optional.empty(),
          "testRepo");
      otherDownloadDone.countDown();
      blockedDownload.get();

      assertThat(new String(FileSystemUtils.readContent(otherDestination), UTF_8))
          .isEqualTo("other");
      assertThat(new String(FileSystemUtils.readContent(blockedDestination), UTF_8))
          .isEqualTo("blocked");
    }
  }

  private ServerSocket startSingleResponseServer(byte[] body) throws IOException {
    ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null));
    @SuppressWarnings("unused")
    Future<?> possiblyIgnoredError =
        executor.submit(() -> {
          try (Socket socket = server.accept()) {
            readHttpRequest(socket.getInputStream());
            sendLines(
                socket,
                "HTTP/1.1 200 OK",
                "Connection: close",
                "Content-Length: " + body.length,
                "",
                new String(body, UTF_8));
          }
          return null;
        });
    return server;
  }

  private void httpDownload(int port, Path destination, Optional<Checksum> checksum)
      throws IOException, InterruptedException {
    httpDownloader.download(
        ImmutableList.of(URI.create(String.format("http://localhost:%d/payload", port))),
        ImmutableMap.of(),
        StaticCredentials.EMPTY,
        checksum,
        "testCanonicalId",
        destination,
        eventHandler,
        ImmutableMap.of(),
        Optional.empty(),
        "testRepo");
  }

  @Test
  public void downloadChecksumMismatch_largePayload_leavesDestinationUntouched()
      throws IOException, InterruptedException, Checksum.InvalidChecksumException {
    byte[] payload = "a".repeat(HttpStream.PRECHECK_BYTES + 1024).getBytes(UTF_8);
    Checksum wrongChecksum =
        Checksum.fromString(
            DownloadCache.KeyType.SHA256,
            "0000000000000000000000000000000000000000000000000000000000000000");

    try (ServerSocket server = startSingleResponseServer(payload)) {
      Path dir = fs.getPath(workingDir.newFolder().getAbsolutePath());
      Path destination = dir.getChild("out.txt");
      FileSystemUtils.writeContent(destination, UTF_8, "original");

      IOException thrown =
          assertThrows(
              IOException.class,
              () -> httpDownload(server.getLocalPort(), destination, Optional.of(wrongChecksum)));
      assertThat(thrown).hasMessageThat().contains("Checksum was");
      assertThat(new String(FileSystemUtils.readContent(destination), UTF_8)).isEqualTo("original");
      assertThat(dir.getDirectoryEntries()).containsExactly(destination);
    }
  }

  @Test
  public void downloadToSymlink_replacesSymlinkWithoutModifyingTarget()
      throws IOException, InterruptedException {
    try (ServerSocket server = startSingleResponseServer("newbody".getBytes(UTF_8))) {
      Path outsideFile = fs.getPath(workingDir.newFile().getAbsolutePath());
      FileSystemUtils.writeContent(outsideFile, UTF_8, "protected");
      Path destination = fs.getPath(workingDir.newFolder().getAbsolutePath()).getChild("link");
      destination.createSymbolicLink(outsideFile);

      httpDownload(server.getLocalPort(), destination, Optional.empty());

      assertThat(destination.isSymbolicLink()).isFalse();
      assertThat(new String(FileSystemUtils.readContent(destination), UTF_8)).isEqualTo("newbody");
      assertThat(new String(FileSystemUtils.readContent(outsideFile), UTF_8))
          .isEqualTo("protected");
    }
  }

  public Path download(
      DownloadManager downloadManager,
      List<URI> originalUrls,
      Map<String, List<String>> headers,
      Map<URI, Map<String, List<String>>> authHeaders,
      Optional<Checksum> checksum,
      String canonicalId,
      Optional<String> type,
      Path output,
      Map<String, String> clientEnv,
      String context)
      throws IOException, InterruptedException {
    try (ExecutorService executorService = Executors.newVirtualThreadPerTaskExecutor()) {
      Future<Path> future =
          downloadManager.startDownload(
              executorService,
              originalUrls,
              headers,
              authHeaders,
              checksum,
              canonicalId,
              type,
              output,
              clientEnv,
              context,
              /* mayHardlink= */ true);
      return downloadManager.finalizeDownload(future);
    }
  }
}
