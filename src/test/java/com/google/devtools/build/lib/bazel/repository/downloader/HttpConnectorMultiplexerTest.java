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
import static org.mockito.Mockito.times;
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
import java.io.InterruptedIOException;
import java.net.URI;
import java.net.URLConnection;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.Timeout;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.ArgumentCaptor;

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
            any(Optional.class),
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
                    same(connection),
                    eq(TEST_URL),
                    eq(DUMMY_CHECKSUM),
                    any(Reconnector.class),
                    any(Optional.class),
                    eq(Optional.empty()));
    verifyNoMoreInteractions(connector, streamFactory);
  }

  @Test
  public void reconnectWithExistingRangeHeader_replacesOriginalRange() throws Exception {
    when(connection.getURL()).thenReturn(TEST_URL.toURL());

    ImmutableMap<String, List<String>> originalHeaders =
            ImmutableMap.of("Range", ImmutableList.of("bytes=1048576-3145727"));

    multiplexer.connect(
            TEST_URL,
            Optional.empty(),
            originalHeaders,
            StaticCredentials.EMPTY,
            Optional.empty());

    ArgumentCaptor<Reconnector> reconnectorCaptor =
            ArgumentCaptor.forClass(Reconnector.class);

    verify(streamFactory)
            .create(
                    same(connection),
                    eq(TEST_URL),
                    any(Optional.class),
                    reconnectorCaptor.capture(),
                    any(Optional.class),
                    eq(Optional.of("bytes=1048576-3145727")));

    ImmutableMap<String, List<String>> retryHeaders =
            ImmutableMap.of("Range", ImmutableList.of("bytes=1175936-"));

    reconnectorCaptor.getValue().connect(new IOException("Connection reset"), retryHeaders);

    ArgumentCaptor<HttpConnector.RequestHeadersProvider> headersCaptor =
            ArgumentCaptor.forClass(HttpConnector.RequestHeadersProvider.class);

    verify(connector, times(2)).connect(eq(TEST_URL), headersCaptor.capture());

    assertThat(headersCaptor.getValue().get(TEST_URL))
            .containsEntry("Range", ImmutableList.of("bytes=1175936-"));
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
