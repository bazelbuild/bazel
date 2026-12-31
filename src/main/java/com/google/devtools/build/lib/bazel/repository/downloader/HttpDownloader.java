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

import static com.google.common.base.Preconditions.checkArgument;

import com.google.auth.Credentials;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId.FetchId;
import com.google.devtools.build.lib.buildeventstream.FetchEvent;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.util.JavaSleeper;
import com.google.devtools.build.lib.util.Sleeper;
import com.google.devtools.build.lib.vfs.Path;
import java.io.ByteArrayOutputStream;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.UnknownHostException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Semaphore;
import java.util.function.Function;

/**
 * HTTP implementation of {@link Downloader}.
 *
 * <p>This class uses {@link HttpConnectorMultiplexer} to connect to HTTP mirrors and then reads the
 * file to disk.
 *
 * <p>This class is (outside of tests) a singleton instance, living in `BazelRepositoryModule`.
 */
public class HttpDownloader implements Downloader {
  private static final Clock CLOCK = new JavaClock();
  private static final Locale LOCALE = Locale.getDefault();
  // Leave a margin beyond the JVM's default negative DNS cache lifetime.
  private static final int FIRST_UNKNOWN_HOST_RETRY_DELAY_MS = 11_000;
  private static final int MAX_UNKNOWN_HOST_RETRIES = 2;

  /**
   * Registry files are small, so fetching them is bound by latency rather than bandwidth and
   * benefits from more parallelism than archive downloads do.
   */
  private static final int MIN_PARALLEL_REGISTRY_DOWNLOADS_PER_HOST = 32;

  private final HostLimiter downloadLimiter;
  private final HostLimiter registryLimiter;
  private final float timeoutScaling;
  private final int maxAttempts;
  private final Duration maxRetryTimeout;
  private final Sleeper sleeper;
  private final Function<Map<String, String>, ProxyHelper> proxyHelperFactory;

  public HttpDownloader(
      int maxAttempts,
      Duration maxRetryTimeout,
      int maxParallelDownloadsPerHost,
      float timeoutScaling) {
    this(
        maxAttempts,
        maxRetryTimeout,
        maxParallelDownloadsPerHost,
        timeoutScaling,
        new JavaSleeper(),
        ProxyHelper::new);
  }

  @VisibleForTesting
  HttpDownloader(
      int maxAttempts,
      Duration maxRetryTimeout,
      int maxParallelDownloadsPerHost,
      float timeoutScaling,
      Sleeper sleeper,
      Function<Map<String, String>, ProxyHelper> proxyHelperFactory) {
    this.sleeper = sleeper;
    this.proxyHelperFactory = proxyHelperFactory;
    this.maxAttempts = maxAttempts;
    this.maxRetryTimeout = maxRetryTimeout;
    downloadLimiter = new HostLimiter(maxParallelDownloadsPerHost);
    registryLimiter =
        new HostLimiter(
            Math.max(MIN_PARALLEL_REGISTRY_DOWNLOADS_PER_HOST, maxParallelDownloadsPerHost));
    this.timeoutScaling = timeoutScaling;
  }

  public HttpDownloader() {
    this(0, Duration.ZERO, 8, 1.0f);
  }

  @Override
  public void download(
      List<URI> urls,
      Map<String, List<String>> headers,
      Credentials credentials,
      Optional<Checksum> checksum,
      String canonicalId,
      Path destination,
      ExtendedEventHandler eventHandler,
      Map<String, String> clientEnv,
      Optional<String> type,
      String context)
      throws IOException, InterruptedException {
    // Stream the payload straight to the destination file (without buffering a potentially large
    // archive in memory) and report progress to the CLI. On total failure, wrap every per-URL
    // failure in a single new IOException naming the URLs and the destination.
    var unused =
        this.<Void>downloadFromUrls(
            urls,
            headers,
            credentials,
            checksum,
            type,
            eventHandler,
            clientEnv,
            downloadLimiter,
            /* reportProgressEvents= */ true,
            payload -> {
              stageAndRename(
                  destination,
                  tempDestination -> {
                    try (OutputStream out = tempDestination.getOutputStream()) {
                      payload.transferTo(out);
                    }
                  });
              return null;
            },
            ioExceptions -> aggregatedDownloadException(urls, destination, ioExceptions));
  }

  /** Functional interface for writing a download payload to a staged temporary path. */
  @FunctionalInterface
  public interface StagedDownloadWriter {
    void writeTo(Path tempDestination) throws IOException, InterruptedException;
  }

  /**
   * Stages a download in a sibling temporary file and atomically renames it to {@code destination}
   * on completion, cleaning up the temporary file in all cases.
   */
  public static void stageAndRename(Path destination, StagedDownloadWriter writer)
      throws IOException, InterruptedException {
    Path parent = destination.getParentDirectory();
    if (parent != null) {
      parent.createDirectoryAndParents();
    }
    Path tempDestination =
        (parent != null ? parent : destination.getFileSystem().getPath("/"))
            .getChild(".bazel-download-" + UUID.randomUUID() + ".tmp");
    try {
      writer.writeTo(tempDestination);
      tempDestination.renameTo(destination);
    } finally {
      try {
        tempDestination.delete();
      } catch (IOException ignored) {
        // Best-effort cleanup of the staging file.
      }
    }
  }

  /**
   * Downloads the contents of the first of the given URLs that succeeds.
   *
   * <p>As with {@link #download}, the URLs are tried in order, falling back to the next one if the
   * previous one fails; callers typically pass the rewritten URLs of a single logical resource
   * (e.g. a mirror/proxy URL followed by the direct URL as a fallback). If all of them fail, the
   * thrown exception carries the last failure's message and has every failure attached as a
   * suppressed exception. It is a {@link FileNotFoundException} if the last failure is one.
   */
  public byte[] downloadAndRead(
      List<URI> urls,
      Credentials credentials,
      Optional<Checksum> checksum,
      ExtendedEventHandler eventHandler,
      Map<String, String> clientEnv)
      throws IOException, InterruptedException {
    checkArgument(!urls.isEmpty(), "Cannot download from an empty list of URLs");
    // Buffer the (small) registry file in memory and return the bytes. Unlike download(), this
    // posts no progress events and doesn't mention a destination in the failure message.
    return downloadFromUrls(
        urls,
        ImmutableMap.of(),
        credentials,
        checksum,
        Optional.empty(),
        eventHandler,
        clientEnv,
        registryLimiter,
        /* reportProgressEvents= */ false, // TODO(wyv): Do we need to report any event here?
        payload -> {
          ByteArrayOutputStream out = new ByteArrayOutputStream();
          payload.transferTo(out);
          return out.toByteArray();
        },
        HttpDownloader::lastDownloadException);
  }

  /** Limits the number of parallel downloads from each host. */
  private static final class HostLimiter {
    private static final Semaphore UNLIMITED = new Semaphore(Integer.MAX_VALUE);

    private final int maxParallelDownloadsPerHost;
    private final ConcurrentHashMap<String, Semaphore> semaphores = new ConcurrentHashMap<>();

    HostLimiter(int maxParallelDownloadsPerHost) {
      this.maxParallelDownloadsPerHost = maxParallelDownloadsPerHost;
    }

    Semaphore semaphoreFor(URI url) {
      String host = url.getHost();
      if (host == null) {
        // File URLs aren't limited.
        return UNLIMITED;
      }
      return semaphores.computeIfAbsent(
          host, unused -> new Semaphore(maxParallelDownloadsPerHost, /* fair= */ true));
    }
  }

  /** Consumes a successfully connected {@link HttpStream}, producing the download's result. */
  @FunctionalInterface
  private interface StreamProcessor<T> {
    T process(HttpStream payload) throws IOException, InterruptedException;
  }

  /**
   * Connects to each of {@code urls} in order and hands the first one that succeeds to {@code
   * processor}, returning its result. On failure it falls back to the next URL; if every URL fails,
   * an unknown host can trigger a retry of the entire list. The final failure is built by {@code
   * onAllUrlsFailed} from the last pass's errors.
   *
   * <p>This is the shared engine behind {@link #download} (which streams the payload to a file) and
   * {@link #downloadAndRead} (which reads it into memory). They differ only in how the payload is
   * consumed ({@code processor}), what is thrown when every URL fails ({@code onAllUrlsFailed}),
   * how many of them may run in parallel per host ({@code limiter}), and whether per-URL progress
   * is reported ({@code reportProgressEvents}).
   */
  private <T> T downloadFromUrls(
      List<URI> urls,
      Map<String, List<String>> headers,
      Credentials credentials,
      Optional<Checksum> checksum,
      Optional<String> type,
      ExtendedEventHandler eventHandler,
      Map<String, String> clientEnv,
      HostLimiter limiter,
      boolean reportProgressEvents,
      StreamProcessor<T> processor,
      Function<List<IOException>, IOException> onAllUrlsFailed)
      throws IOException, InterruptedException {
    HttpConnectorMultiplexer multiplexer = setUpConnectorMultiplexer(eventHandler, clientEnv);

    for (int retry = 0; ; retry++) {
      List<IOException> ioExceptions = ImmutableList.of();

      for (URI url : urls) {
        Semaphore semaphore = limiter.semaphoreFor(url);
        semaphore.acquire();
        boolean success = false;

        try (HttpStream payload = multiplexer.connect(url, checksum, headers, credentials, type)) {
          T result = processor.process(payload);
          success = true;
          return result;
        } catch (SocketTimeoutException e) {
          // SocketTimeoutExceptions are InterruptedIOExceptions; however they do not signify an
          // external interruption, but simply a failed download due to some server timing out. So
          // treat them as ordinary IOExceptions and fall back to the next URL.
          ioExceptions =
              recordFailure(
                  ioExceptions, new IOException(e), url, eventHandler, reportProgressEvents);
        } catch (InterruptedIOException e) {
          throw new InterruptedException(e.getMessage());
        } catch (IOException e) {
          ioExceptions = recordFailure(ioExceptions, e, url, eventHandler, reportProgressEvents);
        } finally {
          semaphore.release();
          if (reportProgressEvents) {
            eventHandler.post(new FetchEvent(url.toString(), FetchId.Downloader.HTTP, success));
          }
        }
      }

      int delayMillis = FIRST_UNKNOWN_HOST_RETRY_DELAY_MS << retry;
      if (retry == MAX_UNKNOWN_HOST_RETRIES
          || (maxAttempts > 0 && retry + 1 >= maxAttempts)
          || (!maxRetryTimeout.isZero()
              && maxRetryTimeout.compareTo(Duration.ofMillis(delayMillis)) < 0)
          || ioExceptions.stream().noneMatch(HttpDownloader::failedToResolveHost)) {
        throw onAllUrlsFailed.apply(ioExceptions);
      }
      // Try every mirror and release its permit before waiting on DNS.
      eventHandler.handle(
          Event.progress(
              "Unknown host while downloading, retrying all URLs in " + delayMillis + "ms"));
      sleeper.sleepMillis(delayMillis);
    }
  }

  private static boolean failedToResolveHost(IOException failure) {
    // HttpConnector retains the DNS exception while preserving the download error message.
    return failure instanceof UnrecoverableHttpException
        && Arrays.stream(failure.getSuppressed()).anyMatch(UnknownHostException.class::isInstance);
  }

  /**
   * Records a failed download attempt for {@code url}, lazily allocating the (initially empty and
   * immutable) {@code ioExceptions} list on first use and returning it for the caller to reassign.
   * When {@code reportProgressEvents} is set, the failure is also surfaced to the CLI as a warning.
   */
  private static List<IOException> recordFailure(
      List<IOException> ioExceptions,
      IOException failure,
      URI url,
      ExtendedEventHandler eventHandler,
      boolean reportProgressEvents) {
    if (ioExceptions.isEmpty()) {
      ioExceptions = new ArrayList<>(1);
    }
    ioExceptions.add(failure);
    if (reportProgressEvents) {
      eventHandler.handle(
          Event.warn(
              "Download from "
                  + url
                  + " failed: "
                  + failure.getClass()
                  + " "
                  + failure.getMessage()));
    }
    return ioExceptions;
  }

  /**
   * Builds the exception thrown by {@link #download} when every URL failed: a new {@link
   * IOException} naming the URLs and destination, with each per-URL failure attached as a
   * suppressed exception.
   */
  private static IOException aggregatedDownloadException(
      List<URI> urls, Path destination, List<IOException> ioExceptions) {
    IOException exception =
        new IOException(
            "Error downloading "
                + urls
                + " to "
                + destination
                + (ioExceptions.isEmpty()
                    ? ""
                    : ": " + Iterables.getLast(ioExceptions).getMessage()));
    for (IOException cause : ioExceptions) {
      exception.addSuppressed(cause);
    }
    return exception;
  }

  /**
   * Builds the exception thrown by {@link #downloadAndRead} when every URL failed. Like {@link
   * #aggregatedDownloadException}, this is a new exception with each per-URL failure attached as a
   * suppressed exception, so that {@link DownloadManager} sees the same structure for both methods
   * when deciding whether to retry. It carries the last failure's message and is a {@link
   * FileNotFoundException} if the last failure is one, which lets callers detect a missing registry
   * file. The list is non-empty: {@link #downloadAndRead} rejects an empty URL list, and the loop
   * records a failure for every URL it attempts.
   */
  private static IOException lastDownloadException(List<IOException> ioExceptions) {
    IOException last = Iterables.getLast(ioExceptions);
    IOException exception =
        last instanceof FileNotFoundException
            ? new FileNotFoundException(last.getMessage())
            : new IOException(last.getMessage());
    for (IOException e : ioExceptions) {
      exception.addSuppressed(e);
    }
    return exception;
  }

  private HttpConnectorMultiplexer setUpConnectorMultiplexer(
      ExtendedEventHandler eventHandler, Map<String, String> clientEnv) {
    ProxyHelper proxyHelper = proxyHelperFactory.apply(clientEnv);
    HttpConnector connector =
        new HttpConnector(
            LOCALE,
            eventHandler,
            proxyHelper,
            sleeper,
            timeoutScaling,
            maxAttempts,
            maxRetryTimeout);
    ProgressInputStream.Factory progressInputStreamFactory =
        new ProgressInputStream.Factory(LOCALE, CLOCK, eventHandler);
    HttpStream.Factory httpStreamFactory = new HttpStream.Factory(progressInputStreamFactory);
    return new HttpConnectorMultiplexer(eventHandler, connector, httpStreamFactory);
  }
}
