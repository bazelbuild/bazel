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

import com.google.common.base.Ascii;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadCompatible;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URLConnection;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import javax.annotation.Nullable;

/**
 * Input stream that reconnects on read timeouts and errors.
 *
 * <p>This class is not thread safe, but it is safe to message pass between threads.
 */
@ThreadCompatible
class RetryingInputStream extends InputStream {

  private static final int MAX_RESUMES = 3;

  /** Lambda for establishing a connection. */
  interface Reconnector {
    /** Establishes a connection with the same parameters as what was passed to us initially. */
    URLConnection connect(Throwable cause, ImmutableMap<String, List<String>> extraHeaders)
        throws IOException;
  }

  private InputStream delegate;
  private final Reconnector reconnector;
  private final Optional<String> originalRange;
  private final boolean initialPartialResponse;
  @Nullable private final String contentEncoding;
  @Nullable private final String contentLength;
  @Nullable private final String contentRange;
  private long bytesRead;
  private int resumes;
  private final ArrayList<Throwable> suppressed = new ArrayList<>();

  /**
   * @param delegate the stream of the initial response
   * @param connection the connection of the initial response; its {@code Content-Encoding} and
   *     {@code Content-Length} are used to validate full-body responses to range requests
   * @param reconnector used to reconnect after read errors
   */
  RetryingInputStream(InputStream delegate, URLConnection connection, Reconnector reconnector) {
    this(delegate, connection, reconnector, Optional.empty());
  }

  RetryingInputStream(
          InputStream delegate,
          URLConnection connection,
          Reconnector reconnector,
          Optional<String> originalRange) {
    this.delegate = delegate;
    this.reconnector = reconnector;
    this.originalRange = originalRange;
    this.initialPartialResponse = connection.getHeaderField("Content-Range") != null;
    this.contentEncoding = connection.getContentEncoding();
    this.contentLength = connection.getHeaderField("Content-Length");
    this.contentRange = connection.getHeaderField("Content-Range");
  }

  @Override
  public int read() throws IOException {
    while (true) {
      try {
        int result = delegate.read();
        if (result != -1) {
          bytesRead++;
        }
        return result;
      } catch (IOException e) {
        tryAgainIfPossible(e);
      }
    }
  }

  @Override
  public int read(byte[] buffer, int offset, int length) throws IOException {
    while (true) {
      try {
        int amount = delegate.read(buffer, offset, length);
        if (amount != -1) {
          bytesRead += amount;
        }
        return amount;
      } catch (IOException e) {
        tryAgainIfPossible(e);
      }
    }
  }

  @Override
  public int available() throws IOException {
    return delegate.available();
  }

  @Override
  public void close() throws IOException {
    delegate.close();
  }

  private void tryAgainIfPossible(IOException cause) throws IOException {
    if (cause instanceof InterruptedIOException && !(cause instanceof SocketTimeoutException)) {
      throw cause;
    }
    if (resumes >= MAX_RESUMES) {
      propagate(cause);
    }
    resumes++;
    try {
      delegate.close();
    } catch (Exception ignored) {
      // We know this connection failed so if it reminds us we're going to ignore it.
    }
    suppressed.add(cause);
    reconnectWhereWeLeftOff(cause);
  }

  private void reconnectWhereWeLeftOff(IOException cause) throws IOException {
    try {
      URLConnection connection;
      long amountRead = bytesRead;
      ByteRange initialResponseRange = null;

      if (amountRead == 0) {
        connection = reconnector.connect(cause, ImmutableMap.of());
      } else {
        long resumeOffset = amountRead;
        String rangeEnd = "";

        if (initialPartialResponse) {
          ByteRange requestedRange = parseOriginalRange();
          initialResponseRange = parseContentRange(contentRange);

          if (initialResponseRange.start != requestedRange.start
                  || (requestedRange.end != null
                  && initialResponseRange.end() > requestedRange.end)) {
            throw new IOException(
                    "Initial Content-Range does not match the original Range header");
          }

          try {
            resumeOffset = Math.addExact(initialResponseRange.start, amountRead);
          } catch (ArithmeticException e) {
            throw new IOException("Range resume offset overflow", e);
          }

          if (resumeOffset > initialResponseRange.end()) {
            delegate = InputStream.nullInputStream();
            return;
          }

          rangeEnd = Long.toString(initialResponseRange.end());
        }

        String retryRange = String.format("bytes=%d-%s", resumeOffset, rangeEnd);

        connection =
                reconnector.connect(
                        cause, ImmutableMap.of("Range", ImmutableList.of(retryRange)));

        boolean fullBody =
                connection instanceof HttpURLConnection httpConnection
                        ? httpConnection.getResponseCode() == HttpURLConnection.HTTP_OK
                        : connection.getHeaderField("Content-Range") == null;

        if (fullBody) {
          String expectedLength =
                  initialPartialResponse ? getInitialRepresentationLength() : contentLength;

          if (!Ascii.equalsIgnoreCase(
                  Strings.nullToEmpty(contentEncoding),
                  Strings.nullToEmpty(connection.getContentEncoding()))
                  || (expectedLength != null
                  && connection.getHeaderField("Content-Length") != null
                  && !expectedLength.equals(connection.getHeaderField("Content-Length")))) {
            throw new IOException(
                    String.format(
                            "Tried to reconnect at offset %,d but server sent a different representation",
                            resumeOffset));
          }

          InputStream resumedDelegate =
                  new InterruptibleInputStream(connection.getInputStream());
          ByteStreams.skipFully(resumedDelegate, resumeOffset);

          if (initialPartialResponse) {
            long remainingBytes = initialResponseRange.end() - resumeOffset + 1;
            resumedDelegate = ByteStreams.limit(resumedDelegate, remainingBytes);
          }

          delegate = resumedDelegate;
          return;
        }

        if (initialPartialResponse) {
          ByteRange resumedRange = parseContentRange(connection.getHeaderField("Content-Range"));

          if (resumedRange.start != resumeOffset
                  || resumedRange.end() != initialResponseRange.end()
                  || (initialResponseRange.total != null
                  && !initialResponseRange.total.equals(resumedRange.total))) {
            throw new IOException(
                    String.format(
                            "Tried to reconnect at offset %,d but server returned an inconsistent Content-Range",
                            resumeOffset));
          }
        } else if (!Strings.nullToEmpty(connection.getHeaderField("Content-Range"))
                .startsWith(String.format("bytes %d-", resumeOffset))) {
          throw new IOException(
                  String.format(
                          "Tried to reconnect at offset %,d but server didn't support it", resumeOffset));
        }
      }

      delegate = new InterruptibleInputStream(connection.getInputStream());
    } catch (InterruptedIOException e) {
      throw e;
    } catch (IOException e) {
      propagate(e);
    }
  }

  private ByteRange parseOriginalRange() throws IOException {
    if (originalRange.isEmpty()) {
      throw new IOException(
              "Cannot resume an initial partial response without an original Range");
    }

    String[] parts = originalRange.get().trim().split("=", -1);
    if (parts.length != 2 || !Ascii.equalsIgnoreCase(parts[0].trim(), "bytes")) {
      throw new IOException("Unsupported original Range header: " + originalRange.get());
    }

    String[] bounds = parts[1].trim().split("-", -1);
    if (bounds.length != 2 || bounds[0].isEmpty()) {
      throw new IOException("Unsupported original byte Range: " + originalRange.get());
    }

    try {
      long start = Long.parseLong(bounds[0].trim());
      Long end = bounds[1].isEmpty() ? null : Long.parseLong(bounds[1].trim());

      if (start < 0 || (end != null && end < start)) {
        throw new IOException("Invalid original byte Range: " + originalRange.get());
      }

      return new ByteRange(start, end, null);
    } catch (NumberFormatException e) {
      throw new IOException("Invalid original byte Range: " + originalRange.get(), e);
    }
  }

  private ByteRange parseContentRange(@Nullable String value) throws IOException {
    if (value == null) {
      throw new IOException("Missing Content-Range header");
    }

    String[] rangeAndTotal = value.trim().split("/", -1);
    if (rangeAndTotal.length != 2) {
      throw new IOException("Invalid Content-Range header: " + value);
    }

    String[] unitAndBounds = rangeAndTotal[0].trim().split("\\s+", 2);
    if (unitAndBounds.length != 2
            || !Ascii.equalsIgnoreCase(unitAndBounds[0], "bytes")) {
      throw new IOException("Invalid Content-Range header: " + value);
    }

    String[] bounds = unitAndBounds[1].split("-", -1);
    if (bounds.length != 2 || bounds[0].isEmpty() || bounds[1].isEmpty()) {
      throw new IOException("Invalid Content-Range header: " + value);
    }

    try {
      long start = Long.parseLong(bounds[0]);
      long end = Long.parseLong(bounds[1]);
      Long total = rangeAndTotal[1].equals("*")
              ? null
              : Long.parseLong(rangeAndTotal[1]);

      if (start < 0
              || end < start
              || (total != null && (total <= end || total <= 0))) {
        throw new IOException("Invalid Content-Range header: " + value);
      }

      return new ByteRange(start, end, total);
    } catch (NumberFormatException e) {
      throw new IOException("Invalid Content-Range header: " + value, e);
    }
  }

  @Nullable
  private String getInitialRepresentationLength() throws IOException {
    Long total = parseContentRange(contentRange).total;
    return total == null ? null : Long.toString(total);
  }

  private static final class ByteRange {
    private final long start;
    @Nullable private final Long end;
    @Nullable private final Long total;

    private ByteRange(long start, @Nullable Long end, @Nullable Long total) {
      this.start = start;
      this.end = end;
      this.total = total;
    }

    private long end() {
      return com.google.common.base.Preconditions.checkNotNull(end);
    }
  }

  private <T extends Throwable> void propagate(T error) throws T {
    for (Throwable e : suppressed) {
      error.addSuppressed(e);
    }
    throw error;
  }
}
