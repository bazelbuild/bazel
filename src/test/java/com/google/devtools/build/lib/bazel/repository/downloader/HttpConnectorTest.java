// Copyright 2016 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.bazel.repository.downloader.DownloaderTestUtils.sendLines;
import static com.google.devtools.build.lib.bazel.repository.downloader.HttpParser.readHttpRequest;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.nio.charset.StandardCharsets.US_ASCII;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.matches;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.ByteStreams;
import com.google.common.io.CharStreams;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.ManualSleeper;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.MalformedURLException;
import java.net.Proxy;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URLConnection;
import java.net.UnknownHostException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.After;
import org.junit.Before;
import org.junit.Ignore;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.ExpectedException;
import org.junit.rules.TemporaryFolder;
import org.junit.rules.Timeout;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link HttpConnector}. */
@RunWith(JUnit4.class)
public class HttpConnectorTest {

  /** The Proxy-Authorization value for the user "user" with the password "pass". */
  private static final String BASIC_USER_PASS = "Basic dXNlcjpwYXNz";

  @Rule
  public final ExpectedException thrown = ExpectedException.none();

  @Rule
  public final TemporaryFolder testFolder = new TemporaryFolder();

  @Rule public final Timeout globalTimeout = Timeout.seconds(10);

  private final ExecutorService executor = Executors.newFixedThreadPool(2);
  private final ManualClock clock = new ManualClock();
  private final ManualSleeper sleeper = new ManualSleeper(clock);
  /** Scale timeouts down to make tests fast. */
  private final float timeoutScaling = 0.05f;

  private final EventHandler eventHandler = mock(EventHandler.class);
  private final ProxyHelper proxyHelper = mock(ProxyHelper.class);
  private final HttpConnector connector =
      new HttpConnector(Locale.US, eventHandler, proxyHelper, sleeper, timeoutScaling);

  /** Connections handed out by {@link #stubConnector}, keyed by the URL they are opened for. */
  private final Map<URI, HttpURLConnection> stubConnections = new HashMap<>();

  /** Proxies passed to {@link #stubConnector}'s {@code openConnection}, keyed by URL. */
  private final Map<URI, Proxy> openedProxies = new HashMap<>();

  /** A connector that hands out {@link #stubConnections} instead of opening sockets. */
  private final HttpConnector stubConnector =
      new HttpConnector(Locale.US, eventHandler, proxyHelper, sleeper, timeoutScaling) {
        @Override
        HttpURLConnection openConnection(URI url, Proxy proxy) {
          openedProxies.put(url, proxy);
          return checkNotNull(stubConnections.get(url), "no stub connection for %s", url);
        }
      };

  /** The URLs that {@link #recordingCredentials} was asked for, in order. */
  private final List<URI> credentialRequests = new ArrayList<>();

  /** Stands in for a credential helper, which is asked for each URL before it is requested. */
  private final HttpConnector.RequestHeadersProvider recordingCredentials =
      url -> {
        credentialRequests.add(url);
        return ImmutableMap.of();
      };

  @Before
  public void before() throws Exception {
    when(proxyHelper.createProxyIfNeeded(any(URI.class))).thenReturn(ProxyInfo.NO_PROXY);
  }

  @After
  public void after() throws Exception {
    executor.shutdown();
  }

  @Test
  public void localFileDownload() throws Exception {
    byte[] fileContents = "this is a test".getBytes(UTF_8);
    assertThat(
            ByteStreams.toByteArray(
                connector
                    .connect(createTempFile(fileContents).toURI(), url -> ImmutableMap.of())
                    .getInputStream()))
        .isEqualTo(fileContents);
  }

  @Test
  public void localhostFileDownload() throws Exception {
    byte[] fileContents = "this is a test".getBytes(UTF_8);
    URI fileUri = createTempFile(fileContents).toURI();
    URI localhostUri = new URI("file", "localhost", fileUri.getPath(), null);
    assertThat(
            connector
                .connect(localhostUri, url -> ImmutableMap.of())
                .getInputStream()
                .readAllBytes())
        .isEqualTo(fileContents);
  }

  @Test
  public void remoteFileUrl_throwsIOException() {
    ImmutableList<String> rejectedUrls =
        ImmutableList.of(
            "file://remote.example/share/archive.tar.gz",
            "file://remote_host/share/archive.tar.gz",
            "FILE://remote.example/share/archive.tar.gz");
    for (String url : rejectedUrls) {
      URI uri = URI.create(url);
      IOException e =
          assertThrows(
              IOException.class, () -> connector.connect(uri, ignored -> ImmutableMap.of()));
      assertThat(e).isNotInstanceOf(MalformedURLException.class);
      assertThat(e).hasMessageThat().contains("Non-local file URLs are not supported");
    }
    verifyNoInteractions(proxyHelper);
  }

  @Test
  public void badHost_failsWithoutWaiting() throws Exception {
    URI url = URI.create("http://bad.example");
    UnknownHostException unknownHost = new UnknownHostException(url.getHost());
    when(proxyHelper.createProxyIfNeeded(url)).thenThrow(unknownHost);

    UnrecoverableHttpException failure =
        assertThrows(
            UnrecoverableHttpException.class, () -> connector.connect(url, u -> ImmutableMap.of()));

    assertThat(failure).hasMessageThat().isEqualTo("Unknown host: bad.example");
    assertThat(failure.getSuppressed()).asList().containsExactly(unknownHost);
    verify(proxyHelper).createProxyIfNeeded(url);
    assertThat(clock.currentTimeMillis()).isEqualTo(0);
  }

  @Test
  public void requestHeadersFailure_doesNotConnectOrRetry() throws Exception {
    IOException headerFailure = new IOException("credential helper failed");
    AtomicInteger calls = new AtomicInteger();

    IOException thrown =
        assertThrows(
            IOException.class,
            () ->
                connector.connect(
                    URI.create("http://test.example"),
                    url -> {
                      calls.incrementAndGet();
                      throw headerFailure;
                    }));

    assertThat(thrown).isSameInstanceAs(headerFailure);
    assertThat(calls.get()).isEqualTo(1);
    verifyNoInteractions(proxyHelper);
  }

  @Test
  public void normalRequest() throws Exception {
    final Map<String, List<String>> headers = new ConcurrentHashMap<>();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream(), headers);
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
                }
              });
      try (Reader payload =
          new InputStreamReader(
              connector
                  .connect(
                      URI.create(String.format("http://localhost:%d/boo", server.getLocalPort())),
                      url -> ImmutableMap.of("Content-Encoding", ImmutableList.of("gzip")))
                  .getInputStream(),
              ISO_8859_1)) {
        assertThat(CharStreams.toString(payload)).isEqualTo("hello");
      }
    }
    assertThat(headers).containsEntry("x-method", ImmutableList.of("GET"));
    assertThat(headers).containsEntry("x-request-uri", ImmutableList.of("/boo"));
    assertThat(headers).containsEntry("content-encoding", ImmutableList.of("gzip"));
  }

  @Test
  public void serverError_retriesConnect() throws Exception {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 500 Incredible Catastrophe",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "Content-Length: 8",
                        "",
                        "nononono");
                  }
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
                }
              });
      try (Reader payload =
          new InputStreamReader(
              connector
                  .connect(
                      URI.create(String.format("http://localhost:%d", server.getLocalPort())),
                      url -> ImmutableMap.of())
                  .getInputStream(),
              ISO_8859_1)) {
        assertThat(CharStreams.toString(payload)).isEqualTo("hello");
        assertThat(clock.currentTimeMillis()).isGreaterThan(50L);
        assertThat(clock.currentTimeMillis()).isLessThan(150L);
      }
    }
  }

  @Test
  public void connectionRefused_retries() throws Exception {
    final int port;

    // Start and immediately stop server socket to get a free port.
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      port = server.getLocalPort();
    }

    final AtomicReference<ServerSocket> server = new AtomicReference<>();

    try {
      // Schedule server socket to be started only after retry to simulate connection retry.
      sleeper.scheduleRunnable(
          () -> {
            try {
              server.set(new ServerSocket(port, 1, InetAddress.getByName(null)));
            } catch (IOException e) {
              throw new RuntimeException(e);
            }

            @SuppressWarnings("unused")
            Future<?> possiblyIgnoredError =
                executor.submit(
                    () -> {
                      while (!executor.isShutdown()) {
                        try (Socket socket = server.get().accept()) {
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
                      }

                      return null;
                    });
          },
          1);

      try (Reader payload =
          new InputStreamReader(
              connector
                  .connect(
                      URI.create(String.format("http://localhost:%d", port)),
                      url -> ImmutableMap.of())
                  .getInputStream(),
              ISO_8859_1)) {
        assertThat(CharStreams.toString(payload)).isEqualTo("hello");
      }
    } finally {
      ServerSocket serverSocket = server.get();

      if (serverSocket != null) {
        serverSocket.close();
      }
    }
  }

  // Deactivated due to https://github.com/bazelbuild/bazel/issues/9380.
  @Ignore
  public void socketTimeout_retries() throws Exception {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  // Do nothing to cause SocketTimeoutException on client side.
                }

                // Schedule proper HTTP response once client retries.
                sleeper.scheduleRunnable(
                    () -> {
                      @SuppressWarnings("unused")
                      Future<?> possiblyIgnoredError2 =
                          executor.submit(
                              () -> {
                                while (!executor.isShutdown()) {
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
                                  } catch (IOException e) {
                                    throw new RuntimeException(e);
                                  }
                                }
                              });
                    },
                    1);
                return null;
              });

      try (Reader payload =
          new InputStreamReader(
              connector
                  .connect(
                      URI.create(String.format("http://localhost:%d", server.getLocalPort())),
                      url -> ImmutableMap.of())
                  .getInputStream(),
              ISO_8859_1)) {
        assertThat(CharStreams.toString(payload)).isEqualTo("hello");
        assertThat(clock.currentTimeMillis()).isEqualTo(1);
      }
    }
  }

  /**
   * It is important part of {@link HttpConnector} contract to not throw raw {@link
   * SocketTimeoutException} because it extends {@link java.io.InterruptedIOException} and {@link
   * HttpConnectorMultiplexer} relies on {@link java.io.InterruptedIOException} to only be thrown
   * when actual interruption happened.
   */
  @Test
  public void socketTimeout_throwsIOExceptionInsteadOfSocketTimeoutException() throws Exception {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              () -> {
                try (Socket socket = server.accept()) {
                  // Do nothing to cause SocketTimeoutException on client side.
                }
                return null;
              });

      try (Reader payload =
          new InputStreamReader(
              connector
                  .connect(
                      URI.create(String.format("http://localhost:%d", server.getLocalPort())),
                      url -> ImmutableMap.of())
                  .getInputStream(),
              ISO_8859_1)) {
        fail("Should have thrown");
      } catch (IOException expected) {
        if (expected.getCause() != null) {
          // SocketTimeoutException gets wrapped in an IOException and rethrown.
          assertThat(expected).hasCauseThat().isInstanceOf(SocketTimeoutException.class);
          assertThat(expected).hasCauseThat().hasMessageThat().ignoringCase().contains("timed out");
        } else {
          // For windows, it is possible that the thrown exception is a ConnectException (no cause)
          // from {@code HttpURLConnection.connect()} rather than a SocketTimeoutException from
          // {@code HttpURLConnection.getResponseCode()}. In the former case, we expect the
          // SocketTimeoutException to have already occurred but gets suppressed within the final
          // ConnectException (upon max retry).
          ImmutableList<Throwable> suppressed = ImmutableList.copyOf(expected.getSuppressed());
          Optional<Throwable> ste =
              suppressed.stream().filter(t -> t instanceof SocketTimeoutException).findFirst();
          assertThat(ste).isPresent();
          assertThat(ste.get()).isInstanceOf(SocketTimeoutException.class);
          assertThat(ste.get()).hasMessageThat().ignoringCase().contains("timed out");
        }
      }
    }
  }

  @Test
  public void permanentError_doesNotRetryAndThrowsIOException() throws Exception {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 401 Unauthorized",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "Content-Length: 0",
                        "",
                        "");
                  }
                  return null;
                }
              });
      thrown.expect(IOException.class);
      thrown.expectMessage("401 Unauthorized");
      connector.connect(
          URI.create(String.format("http://localhost:%d", server.getLocalPort())),
          url -> ImmutableMap.of());
    }
  }

  @Test
  public void permanentErrorNotFound_doesNotRetryAndThrowsFileNotFoundException() throws Exception {
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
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
                }
              });
      thrown.expect(FileNotFoundException.class);
      thrown.expectMessage("404 Not Found");
      connector.connect(
          URI.create(String.format("http://localhost:%d", server.getLocalPort())),
          url -> ImmutableMap.of());
    }
  }

  @Test
  public void permanentError_consumesPayloadBeforeReturningn() throws Exception {
    final CyclicBarrier barrier = new CyclicBarrier(2);
    final AtomicBoolean consumed = new AtomicBoolean();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream());
                    sendLines(
                        socket,
                        "HTTP/1.1 501 Oh No",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "Content-Length: 1",
                        "",
                        "b");
                    consumed.set(true);
                  } finally {
                    barrier.await();
                  }
                  return null;
                }
              });
      connector.connect(
          URI.create(String.format("http://localhost:%d", server.getLocalPort())),
          url -> ImmutableMap.of());
      fail();
    } catch (IOException ignored) {
      // ignored
    } finally {
      barrier.await();
    }
    assertThat(consumed.get()).isTrue();
    assertThat(clock.currentTimeMillis()).isEqualTo(0L);
  }

  @Test
  public void always500_givesUpEventually() throws Exception {
    final AtomicInteger tries = new AtomicInteger();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  while (true) {
                    try (Socket socket = server.accept()) {
                      readHttpRequest(socket.getInputStream());
                      sendLines(
                          socket,
                          "HTTP/1.1 500 Oh My",
                          "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                          "Connection: close",
                          "Content-Type: text/plain",
                          "Content-Length: 0",
                          "",
                          "");
                      tries.incrementAndGet();
                    }
                  }
                }
              });
      thrown.expect(IOException.class);
      thrown.expectMessage("500 Oh My");
      try {
        var unused =
            connector.connect(
                URI.create(String.format("http://localhost:%d", server.getLocalPort())),
                url -> ImmutableMap.of());
      } finally {
        assertThat(tries.get()).isGreaterThan(2);
      }
    }
  }

  @Test
  public void serverSays403_clientRetriesAnyway() throws Exception {
    final AtomicInteger tries = new AtomicInteger();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  while (true) {
                    try (Socket socket = server.accept()) {
                      readHttpRequest(socket.getInputStream());
                      sendLines(
                          socket,
                          "HTTP/1.1 403 Forbidden",
                          "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                          "Connection: close",
                          "Content-Type: text/plain",
                          "Content-Length: 0",
                          "",
                          "");
                      tries.incrementAndGet();
                    }
                  }
                }
              });
      thrown.expect(IOException.class);
      thrown.expectMessage("403 Forbidden");
      try {
        var unused =
            connector.connect(
                URI.create(String.format("http://localhost:%d", server.getLocalPort())),
                url -> ImmutableMap.of());
      } finally {
        assertThat(tries.get()).isGreaterThan(2);
      }
    }
  }

  @Test
  public void pathRedirect_301() throws Exception {
    redirectToDifferentPath_works("301");
  }

  @Test
  public void serverRedirect_301() throws Exception {
    redirectToDifferentServer_works("301");
  }

  /*
   * Also tests behavior for 302 and 307 codes.
   */
  @Test
  public void pathRedirect_303() throws Exception {
    redirectToDifferentPath_works("303");
  }

  @Test
  public void serverRedirects_303() throws Exception {
    redirectToDifferentServer_works("303");
  }

  public void redirectToDifferentPath_works(String code) throws Exception {
    String redirectCode = "HTTP/1.1 " + code + " Redirect";
    final Map<String, List<String>> headers1 = new ConcurrentHashMap<>();
    final Map<String, List<String>> headers2 = new ConcurrentHashMap<>();
    try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream(), headers1);
                    sendLines(
                        socket,
                        redirectCode,
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Location: /doodle.tar.gz",
                        "Content-Length: 0",
                        "",
                        "");
                  }
                  try (Socket socket = server.accept()) {
                    readHttpRequest(socket.getInputStream(), headers2);
                    sendLines(
                        socket,
                        "HTTP/1.1 200 OK",
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        "Content-Type: text/plain",
                        "Content-Length: 0",
                        "",
                        "");
                  }
                  return null;
                }
              });
      URLConnection connection =
          connector.connect(
              URI.create(String.format("http://localhost:%d", server.getLocalPort())),
              url -> ImmutableMap.of());
      assertThat(connection.getURL())
          .isEqualTo(
              URI.create(String.format("http://localhost:%d/doodle.tar.gz", server.getLocalPort()))
                  .toURL());
      try (InputStream input = connection.getInputStream()) {
        assertThat(ByteStreams.toByteArray(input)).isEmpty();
      }
    }
    assertThat(headers1).containsEntry("x-request-uri", ImmutableList.of("/"));
    assertThat(headers2).containsEntry("x-request-uri", ImmutableList.of("/doodle.tar.gz"));
  }

  public void redirectToDifferentServer_works(String code) throws Exception {
    String redirectCode = "HTTP/1.1 " + code + " Redirect";
    final String basic1 = "Basic b25lOmZpcnN0c2VjcmV0";
    final String basic2 = "Basic dHdvOnNlY29uZHNlY3JldA==";
    final Map<String, List<String>> headers1 = new ConcurrentHashMap<>();
    final Map<String, List<String>> headers2 = new ConcurrentHashMap<>();
    try (ServerSocket server1 = new ServerSocket(0, 1, InetAddress.getByName(null));
        ServerSocket server2 = new ServerSocket(0, 1, InetAddress.getByName(null))) {
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server1.accept()) {
                    readHttpRequest(socket.getInputStream(), headers1);
                    sendLines(
                        socket,
                        redirectCode,
                        "Date: Fri, 31 Dec 1999 23:59:59 GMT",
                        "Connection: close",
                        String.format(
                            "Location: http://localhost:%d/doodle.tar.gz", server2.getLocalPort()),
                        "Content-Length: 0",
                        "",
                        "");
                  }
                  return null;
                }
              });
      @SuppressWarnings("unused")
      Future<?> possiblyIgnoredError1 =
          executor.submit(
              new Callable<Object>() {
                @Override
                public Object call() throws Exception {
                  try (Socket socket = server2.accept()) {
                    readHttpRequest(socket.getInputStream(), headers2);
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
                }
              });
      // Header function that provides different auth headers for
      // the two servers.
      HttpConnector.RequestHeadersProvider authHeaders =
          url -> {
            if (url.getPort() == server1.getLocalPort()) {
              return ImmutableMap.of("Authentication", ImmutableList.of(basic1));
            } else if (url.getPort() == server2.getLocalPort()) {
              return ImmutableMap.of("Authentication", ImmutableList.of(basic2));
            } else {
              return ImmutableMap.of();
            }
          };
      URLConnection connection =
          connector.connect(
              URI.create(String.format("http://localhost:%d", server1.getLocalPort())),
              authHeaders);
      assertThat(connection.getURL())
          .isEqualTo(
              URI.create(String.format("http://localhost:%d/doodle.tar.gz", server2.getLocalPort()))
                  .toURL());
      try (InputStream input = connection.getInputStream()) {
        assertThat(ByteStreams.toByteArray(input)).isEqualTo("hello".getBytes(US_ASCII));
      }
      // Verify that the correct form of authentication is used for each server.
      assertThat(headers1).containsEntry("authentication", ImmutableList.of(basic1));
      assertThat(headers2).containsEntry("authentication", ImmutableList.of(basic2));
    }
  }

  @Test
  public void authenticatedHttpProxy_httpUrl_setsProxyAuthorization() throws Exception {
    Proxy proxy = useAuthenticatedProxy(Proxy.Type.HTTP);
    for (String urlString :
        ImmutableList.of("http://example.com/file", "HTTP://example.com/file")) {
      stubConnections.clear();
      openedProxies.clear();
      URI url = URI.create(urlString);
      HttpURLConnection connection = stubResponse(url, 200);

      assertWithMessage("url=%s", urlString)
          .that(stubConnector.connect(url, _ -> ImmutableMap.of()))
          .isSameInstanceAs(connection);

      assertWithMessage("url=%s", urlString).that(openedProxies).containsEntry(url, proxy);
      verify(connection).connect();
      verify(connection).setRequestProperty("Proxy-Authorization", BASIC_USER_PASS);
    }
  }

  @Test
  public void authenticatedSocksProxy_httpUrl_omitsProxyAuthorization() throws Exception {
    assertOmitsProxyAuthorization(Proxy.Type.SOCKS, "http://example.com/file");
  }

  @Test
  public void authenticatedProxy_httpsUrl_omitsProxyAuthorization() throws Exception {
    assertOmitsProxyAuthorization(Proxy.Type.HTTP, "https://example.com/file");
    assertOmitsProxyAuthorization(Proxy.Type.HTTP, "HTTPS://example.com/file");
    assertOmitsProxyAuthorization(Proxy.Type.SOCKS, "https://example.com/file");
  }

  @Test
  public void authenticatedHttpProxy_httpRedirectsToHttps_setsProxyAuthorizationForHttpOnly()
      throws Exception {
    URI httpUrl = URI.create("http://example.com/file");
    URI httpsUrl = URI.create("https://example.com/file");
    HttpURLConnection httpConnection = stubRedirect(httpUrl, 302, httpsUrl.toString());
    HttpURLConnection httpsConnection = stubResponse(httpsUrl, 200);
    Proxy proxy = useAuthenticatedProxy(Proxy.Type.HTTP);

    assertThat(stubConnector.connect(httpUrl, _ -> ImmutableMap.of()))
        .isSameInstanceAs(httpsConnection);

    assertThat(openedProxies).containsExactly(httpUrl, proxy, httpsUrl, proxy);
    verify(httpConnection).connect();
    verify(httpConnection).setRequestProperty("Proxy-Authorization", BASIC_USER_PASS);
    verify(httpsConnection).connect();
    verifyNoProxyAuthorization(httpsConnection);
  }

  @Test
  public void httpsRedirectToHttp_isRefused() throws Exception {
    // Cover every HTTP redirect status code followed by HttpConnector.connect:
    // 301 Moved Permanently, 302 Found, 303 See Other, and 307 Temporary Redirect.
    assertHttpsRedirectToHttpRefused(301);
    assertHttpsRedirectToHttpRefused(302);
    assertHttpsRedirectToHttpRefused(303);
    assertHttpsRedirectToHttpRefused(307);
  }

  @Test
  public void httpsRedirectToHttp_inRedirectChain_isRefused() throws Exception {
    assertRedirectToHttpsThenHttpRefused("https://a.example/1");
    assertRedirectToHttpsThenHttpRefused("http://a.example/1");
  }

  /**
   * Asserts that a request for {@code url} through a proxy of the given type that requires
   * credentials opens the connection through that proxy and carries no Proxy-Authorization header.
   */
  private void assertOmitsProxyAuthorization(Proxy.Type proxyType, String url) throws Exception {
    stubConnections.clear();
    openedProxies.clear();
    URI uri = URI.create(url);
    HttpURLConnection connection = stubResponse(uri, 200);
    Proxy proxy = useAuthenticatedProxy(proxyType);

    assertWithMessage("proxyType=%s, url=%s", proxyType, url)
        .that(stubConnector.connect(uri, _ -> ImmutableMap.of()))
        .isSameInstanceAs(connection);

    assertWithMessage("proxyType=%s, url=%s", proxyType, url)
        .that(openedProxies)
        .containsEntry(uri, proxy);
    verify(connection).connect();
    verifyNoProxyAuthorization(connection);
  }

  private static void verifyNoProxyAuthorization(HttpURLConnection connection) {
    verify(connection, never()).setRequestProperty(matches("(?i)proxy-authorization"), any());
    verify(connection, never()).addRequestProperty(matches("(?i)proxy-authorization"), any());
  }

  /**
   * Asserts that a redirect with the given status code from an https URL to an http URL fails
   * without retries, and without requesting credentials for or connecting to the http URL.
   */
  private void assertHttpsRedirectToHttpRefused(int responseCode) throws Exception {
    stubConnections.clear();
    openedProxies.clear();
    credentialRequests.clear();
    URI httpsUrl = URI.create("https://a.example/file");
    URI httpUrl = URI.create("http://b.example/file");
    HttpURLConnection httpsConnection = stubRedirect(httpsUrl, responseCode, httpUrl.toString());
    HttpURLConnection httpConnection = stubResponse(httpUrl, 200);

    UnrecoverableHttpException e =
        assertThrows(
            UnrecoverableHttpException.class,
            () -> stubConnector.connect(httpsUrl, recordingCredentials));

    assertWithMessage("responseCode=%s", responseCode)
        .that(e)
        .hasMessageThat()
        .contains("Refusing to follow redirect from https to http");
    verify(httpsConnection).connect();
    assertWithMessage("responseCode=%s", responseCode)
        .that(clock.currentTimeMillis())
        .isEqualTo(0L);
    assertWithMessage("responseCode=%s", responseCode)
        .that(credentialRequests)
        .containsExactly(httpsUrl);
    verifyNoInteractions(httpConnection);
  }

  /**
   * Asserts that the redirect from {@code firstUrl} to an https URL is followed, but that the
   * subsequent redirect to an http URL fails without requesting credentials for or connecting to
   * the http URL.
   */
  private void assertRedirectToHttpsThenHttpRefused(String firstUrl) throws Exception {
    stubConnections.clear();
    openedProxies.clear();
    credentialRequests.clear();
    URI first = URI.create(firstUrl);
    URI second = URI.create("https://b.example/2");
    URI third = URI.create("http://c.example/3");
    HttpURLConnection firstConnection = stubRedirect(first, 302, second.toString());
    HttpURLConnection secondConnection = stubRedirect(second, 302, third.toString());
    HttpURLConnection thirdConnection = stubResponse(third, 200);

    UnrecoverableHttpException e =
        assertThrows(
            UnrecoverableHttpException.class,
            () -> stubConnector.connect(first, recordingCredentials));

    assertWithMessage("firstUrl=%s", firstUrl)
        .that(e)
        .hasMessageThat()
        .contains("Refusing to follow redirect from https to http");
    verify(firstConnection).connect();
    verify(secondConnection).connect();
    assertWithMessage("firstUrl=%s", firstUrl).that(clock.currentTimeMillis()).isEqualTo(0L);
    assertWithMessage("firstUrl=%s", firstUrl)
        .that(credentialRequests)
        .containsExactly(first, second)
        .inOrder();
    verifyNoInteractions(thirdConnection);
  }

  /** Routes all requests through a proxy of the given type that requires credentials. */
  private Proxy useAuthenticatedProxy(Proxy.Type proxyType) throws Exception {
    Proxy proxy = new Proxy(proxyType, InetSocketAddress.createUnresolved("proxy.example", 3128));
    when(proxyHelper.createProxyIfNeeded(any(URI.class)))
        .thenReturn(new ProxyInfo(proxy, "user", "pass"));
    return proxy;
  }

  /** Makes {@link #stubConnector} answer requests for {@code url} with {@code responseCode}. */
  private HttpURLConnection stubResponse(URI url, int responseCode) throws Exception {
    HttpURLConnection connection = mock(HttpURLConnection.class);
    when(connection.getURL()).thenReturn(url.toURL());
    when(connection.getResponseCode()).thenReturn(responseCode);
    stubConnections.put(url, connection);
    return connection;
  }

  /** Makes {@link #stubConnector} answer requests for {@code url} with a redirect. */
  private HttpURLConnection stubRedirect(URI url, int responseCode, String location)
      throws Exception {
    HttpURLConnection connection = stubResponse(url, responseCode);
    when(connection.getHeaderField("Location")).thenReturn(location);
    return connection;
  }

  private File createTempFile(byte[] fileContents) throws IOException {
    File temp = testFolder.newFile();
    try (FileOutputStream outputStream = new FileOutputStream(temp)) {
      outputStream.write(fileContents);
    }
    return temp;
  }
}
