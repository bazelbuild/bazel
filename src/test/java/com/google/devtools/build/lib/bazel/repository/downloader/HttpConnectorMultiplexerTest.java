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

import static com.google.common.io.ByteStreams.toByteArray;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.verifyNoMoreInteractions;
import static org.mockito.Mockito.when;

import com.google.auth.Credentials;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.authandtls.StaticCredentials;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.bazel.repository.downloader.RetryingInputStream.Reconnector;
import com.google.devtools.build.lib.events.EventHandler;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URLConnection;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.Timeout;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link HttpConnectorMultiplexer}. */
@RunWith(JUnit4.class)
@SuppressWarnings("unchecked")
public class HttpConnectorMultiplexerTest {

  private static final URI TEST_URL = URI.create("http://test.example");
  private static final byte[] TEST_DATA = "test_data".getBytes(UTF_8);

  private static Optional<Checksum> makeChecksum(String string) {
    try {
      return Optional.of(Checksum.fromString(KeyType.SHA256, string));
    } catch (Checksum.InvalidChecksumException e) {
      throw new IllegalStateException(e);
    }
  }

  private static final Optional<Checksum> DUMMY_CHECKSUM =
      makeChecksum("abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd");

  @Rule public final Timeout globalTimeout = Timeout.seconds(10);

  private final HttpStream stream = new HttpStream(new ByteArrayInputStream(TEST_DATA), TEST_URL);
  private final HttpConnector connector = mock(HttpConnector.class);
  private final URLConnection connection = mock(URLConnection.class);
  private final EventHandler eventHandler = mock(EventHandler.class);
  private final HttpStream.Factory streamFactory = mock(HttpStream.Factory.class);
  private final HttpConnectorMultiplexer multiplexer =
      new HttpConnectorMultiplexer(eventHandler, connector, streamFactory);

  @Before
  public void before() throws Exception {
    when(connector.connect(eq(TEST_URL), any(HttpConnector.RequestHeadersProvider.class)))
        .thenReturn(connection);
    when(streamFactory.create(
            same(connection),
            any(URI.class),
            any(Optional.class),
            any(Reconnector.class),
            any(Optional.class)))
        .thenReturn(stream);
  }

  @Test
  public void ftpUrl_throwsIae() throws Exception {
    assertThrows(
        IllegalArgumentException.class,
        () -> multiplexer.connect(URI.create("ftp://lol.example"), Optional.empty()));
  }

  @Test
  public void threadIsInterrupted_throwsIeProntoAndDoesNothingElse() throws Exception {
    final AtomicBoolean wasInterrupted = new AtomicBoolean(true);
    Thread task =
        new Thread(
            new Runnable() {
              @Override
              public void run() {
                Thread.currentThread().interrupt();
                try {
                  var unused =
                      multiplexer.connect(URI.create("http://lol.example"), Optional.empty());
                } catch (InterruptedIOException ignored) {
                  return;
                } catch (Exception ignored) {
                  // ignored
                }
                wasInterrupted.set(false);
              }
            });
    task.start();
    task.join();
    assertThat(wasInterrupted.get()).isTrue();
    verifyNoInteractions(connector);
  }

  @Test
  public void success() throws Exception {
    assertThat(toByteArray(multiplexer.connect(TEST_URL, DUMMY_CHECKSUM))).isEqualTo(TEST_DATA);
    verify(connector).connect(eq(TEST_URL), any(HttpConnector.RequestHeadersProvider.class));
    verify(streamFactory)
        .create(
            any(URLConnection.class),
            any(URI.class),
            eq(DUMMY_CHECKSUM),
            any(Reconnector.class),
            any(Optional.class));
    verifyNoMoreInteractions(connector, streamFactory);
  }

  @Test
  public void userRangeHeader_interruptedResponse_resumesAtCorrectRange() throws Exception {
    int rangeStart = 1048576;
    int rangeEnd = 3145727;
    int bytesReadBeforeFailure = 127360;
    byte[] rangedData = new byte[rangeEnd - rangeStart + 1];
    for (int i = 0; i < rangedData.length; i++) {
      rangedData[i] = (byte) (i % 251);
    }

    InputStream interruptedStream =
        new InputStream() {
          private final ByteArrayInputStream delegate =
              new ByteArrayInputStream(
                  Arrays.copyOf(rangedData, bytesReadBeforeFailure));

          @Override
          public int read() throws IOException {
            int result = delegate.read();
            if (result == -1) {
              throw new SocketTimeoutException("body interrupted");
            }
            return result;
          }

          @Override
          public int read(byte[] buffer, int offset, int length) throws IOException {
            int result = delegate.read(buffer, offset, length);
            if (result == -1) {
              throw new SocketTimeoutException("body interrupted");
            }
            return result;
          }

          @Override
          public void close() {}
        };

    HttpURLConnection initialConnection = mock(HttpURLConnection.class);
    when(initialConnection.getURL()).thenReturn(TEST_URL.toURL());
    when(initialConnection.getHeaderField("Accept-Ranges")).thenReturn("bytes");
    when(initialConnection.getHeaderField("Content-Length"))
        .thenReturn(String.valueOf(rangedData.length));
    when(initialConnection.getHeaderField("Content-Range"))
        .thenReturn(
            String.format("bytes %d-%d/%d", rangeStart, rangeEnd, rangeEnd + 1));
    when(initialConnection.getInputStream()).thenReturn(interruptedStream);

    int resumedStart = rangeStart + bytesReadBeforeFailure;
    HttpURLConnection resumedConnection = mock(HttpURLConnection.class);
    when(resumedConnection.getURL()).thenReturn(TEST_URL.toURL());
    when(resumedConnection.getResponseCode()).thenReturn(HttpURLConnection.HTTP_PARTIAL);
    when(resumedConnection.getHeaderField("Content-Range"))
        .thenReturn(
            String.format("bytes %d-%d/%d", resumedStart, rangeEnd, rangeEnd + 1));
    when(resumedConnection.getHeaderField("Content-Length"))
        .thenReturn(String.valueOf(rangedData.length - bytesReadBeforeFailure));
    when(resumedConnection.getInputStream())
        .thenReturn(
            new ByteArrayInputStream(
                Arrays.copyOfRange(rangedData, bytesReadBeforeFailure, rangedData.length)));

    HttpConnector localConnector = mock(HttpConnector.class);
    AtomicInteger connectionCalls = new AtomicInteger();
    AtomicReference<ImmutableMap<String, List<String>>> reconnectHeaders =
        new AtomicReference<>();
    when(localConnector.connect(
            any(URI.class), any(HttpConnector.RequestHeadersProvider.class)))
        .thenAnswer(
            invocation -> {
              URI url = invocation.getArgument(0);
              HttpConnector.RequestHeadersProvider headerProvider = invocation.getArgument(1);
              ImmutableMap<String, List<String>> headers = headerProvider.get(url);
              if (connectionCalls.getAndIncrement() == 0) {
                return initialConnection;
              }
              reconnectHeaders.set(headers);
              return resumedConnection;
            });

    ProgressInputStream.Factory progressInputStreamFactory =
        mock(ProgressInputStream.Factory.class);
    when(progressInputStreamFactory.create(any(InputStream.class), any(), any(URI.class), any()))
        .thenAnswer(invocation -> invocation.getArgument(0));
    HttpConnectorMultiplexer localMultiplexer =
        new HttpConnectorMultiplexer(
            eventHandler, localConnector, new HttpStream.Factory(progressInputStreamFactory));

    try (HttpStream stream =
        localMultiplexer.connect(
            TEST_URL,
            Optional.empty(),
            ImmutableMap.of(
                "Range", ImmutableList.of("bytes=" + rangeStart + "-" + rangeEnd)),
            StaticCredentials.EMPTY,
            Optional.empty())) {
      assertThat(toByteArray(stream)).isEqualTo(rangedData);
    }

    assertThat(reconnectHeaders.get())
        .containsEntry(
            "Range", ImmutableList.of("bytes=" + resumedStart + "-" + rangeEnd));
  }

  @Test
  public void mergeHeaders_extraHeadersOverrideUserHeadersCaseInsensitively() {
    ImmutableMap<String, List<String>> baseHeaders =
        ImmutableMap.of(
            "range", ImmutableList.of("bytes=1048576-3145727"),
            "User-Agent", ImmutableList.of("Bazel/test"));
    ImmutableMap<String, List<String>> extraHeaders =
        ImmutableMap.of("Range", ImmutableList.of("bytes=1175936-3145727"));

    ImmutableMap<String, List<String>> merged =
        HttpConnectorMultiplexer.mergeHeaders(baseHeaders, extraHeaders);

    assertThat(merged)
        .containsExactly(
            "Range", ImmutableList.of("bytes=1175936-3145727"),
            "User-Agent", ImmutableList.of("Bazel/test"));
  }

  @Test
  public void failure() throws Exception {
    when(connector.connect(any(URI.class), any(HttpConnector.RequestHeadersProvider.class)))
        .thenThrow(new IOException("oops"));
    IOException e =
        assertThrows(IOException.class, () -> multiplexer.connect(TEST_URL, Optional.empty()));
    assertThat(e).hasMessageThat().contains("oops");
    verify(connector).connect(any(URI.class), any(HttpConnector.RequestHeadersProvider.class));
    verifyNoMoreInteractions(connector, streamFactory);
  }

  @Test
  public void credentialFailureIsPropagated() throws Exception {
    IOException credentialFailure = new IOException("credential helper failed");
    Credentials credentials = mock(Credentials.class);
    when(credentials.getRequestMetadata(TEST_URL)).thenThrow(credentialFailure);

    HttpConnector.RequestHeadersProvider headerFunction =
        HttpConnectorMultiplexer.getHeaderFunction(TEST_URL, ImmutableMap.of(), credentials);

    IOException thrown = assertThrows(IOException.class, () -> headerFunction.get(TEST_URL));

    assertThat(thrown).isSameInstanceAs(credentialFailure);
    verifyNoInteractions(eventHandler);
  }

  @Test
  public void testHeaderComputationFunction() throws Exception {
    ImmutableMap<String, List<String>> baseHeaders =
        ImmutableMap.of(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));
    URI originalUrl = new URI("http://hosting.example.com/user/foo/file.txt");
    ImmutableMap<URI, Map<String, List<String>>> additionalHeaders =
        ImmutableMap.of(
            originalUrl,
            ImmutableMap.of("Authentication", ImmutableList.of("Zm9vOmZvb3NlY3JldA==")));

    HttpConnector.RequestHeadersProvider headerFunction =
        HttpConnectorMultiplexer.getHeaderFunction(
            originalUrl, baseHeaders, new StaticCredentials(additionalHeaders));

    // Unrelated URL
    assertThat(headerFunction.get(URI.create("http://example.org/some/path/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));

    // With auth headers
    assertThat(headerFunction.get(URI.create("http://hosting.example.com/user/foo/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"),
            "Authentication",
            ImmutableList.of("Zm9vOmZvb3NlY3JldA=="));

    // Other hosts
    assertThat(headerFunction.get(URI.create("http://hosting2.example.com/user/foo/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));
    assertThat(headerFunction.get(URI.create("http://sub.hosting.example.com/user/foo/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));
    assertThat(headerFunction.get(URI.create("http://example.com/user/foo/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));
    assertThat(
            headerFunction.get(
                URI.create("http://hosting.example.com.evil.example/user/foo/file.txt")))
        .containsExactly(
            "Accept-Encoding",
            ImmutableList.of("gzip"),
            "User-Agent",
            ImmutableList.of("Bazel/testing"));

    // Verify that URL-specific headers overwrite
    ImmutableMap<String, List<String>> annonAuth =
        ImmutableMap.of("Authentication", ImmutableList.of("YW5vbnltb3VzOmZvb0BleGFtcGxlLm9yZw=="));
    HttpConnector.RequestHeadersProvider combinedHeaders =
        HttpConnectorMultiplexer.getHeaderFunction(
            originalUrl, annonAuth, new StaticCredentials(additionalHeaders));
    assertThat(combinedHeaders.get(URI.create("http://hosting.example.com/user/foo/file.txt")))
        .containsExactly("Authentication", ImmutableList.of("Zm9vOmZvb3NlY3JldA=="));
    assertThat(combinedHeaders.get(URI.create("http://unreleated.example.org/user/foo/file.txt")))
        .containsExactly(
            "Authentication", ImmutableList.of("YW5vbnltb3VzOmZvb0BleGFtcGxlLm9yZw=="));
  }

  @Test
  public void testHeaderComputationFunction_crossOriginStripsSensitiveHeaders() throws Exception {
    ImmutableMap<String, List<String>> baseHeaders =
        ImmutableMap.of(
            "Authorization", ImmutableList.of("Bearer token"),
            "Proxy-Authorization", ImmutableList.of("Basic proxy"),
            "Cookie", ImmutableList.of("session=123"),
            "Cookie2", ImmutableList.of("$Version=1"),
            "User-Agent", ImmutableList.of("Bazel/testing"));

    URI originalUrl = URI.create("http://EXAMPLE.COM/file.txt");

    HttpConnector.RequestHeadersProvider headerFunction =
        HttpConnectorMultiplexer.getHeaderFunction(
            originalUrl, baseHeaders, StaticCredentials.EMPTY);

    // Same origin (case-insensitive host matching e.g. EXAMPLE.COM vs example.com and default port
    // 80 normalization)
    assertThat(headerFunction.get(URI.create("http://example.com:80/other.txt")))
        .containsExactly(
            "Authorization", ImmutableList.of("Bearer token"),
            "Proxy-Authorization", ImmutableList.of("Basic proxy"),
            "Cookie", ImmutableList.of("session=123"),
            "Cookie2", ImmutableList.of("$Version=1"),
            "User-Agent", ImmutableList.of("Bazel/testing"));

    // Cross origin (host change)
    assertThat(headerFunction.get(URI.create("http://other.org/file.txt")))
        .containsExactly("User-Agent", ImmutableList.of("Bazel/testing"));

    // Cross origin (port change)
    assertThat(headerFunction.get(URI.create("http://example.com:8080/file.txt")))
        .containsExactly("User-Agent", ImmutableList.of("Bazel/testing"));

    // Cross origin (scheme change)
    assertThat(headerFunction.get(URI.create("https://example.com/file.txt")))
        .containsExactly("User-Agent", ImmutableList.of("Bazel/testing"));
  }
}
