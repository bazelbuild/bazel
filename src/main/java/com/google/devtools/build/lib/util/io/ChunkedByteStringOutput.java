// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.util.io;

import static com.google.common.base.Preconditions.checkArgument;
import static java.util.Objects.checkFromIndexSize;

import com.google.common.annotations.VisibleForTesting;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import javax.annotation.Nullable;

/**
 * An {@link OutputStream} producing a {@link ByteString} from chunks capped at 256 KiB.
 *
 * <p>Unlike {@link ByteString.Output}, which grows backing {@code byte[]} allocations without an
 * upper bound and pre-allocates a single {@code byte[initialCapacity]} upfront, this class bounds
 * each chunk to at most 256 KiB so large outputs avoid G1 humongous allocations and ZGC large
 * pages.
 *
 * <p>This class is not thread-safe.
 */
public final class ChunkedByteStringOutput extends OutputStream {

  private static final int DEFAULT_INITIAL_CAPACITY = 128;

  /**
   * Maximum backing {@code byte[]} chunk size (256 KiB).
   *
   * <p>Comfortably below G1's humongous object threshold ({@code G1HeapRegionSize / 2}, at least
   * 512 KiB since G1's minimum region size is 1 MiB) and ZGC's 4 MiB medium-page limit (where a 4
   * MiB {@code byte[]} plus header spills into a 6 MiB large page), while large enough to keep
   * {@code RopeByteString} tree overhead negligible.
   */
  @VisibleForTesting static final int MAX_CHUNK_SIZE = 256 << 10;

  private final ArrayList<ByteString> flushedBuffers = new ArrayList<>();
  private int remainingExpectedBytes;
  private int nextChunkCapacity = DEFAULT_INITIAL_CAPACITY;
  // Uses ByteString.Output so full chunks wrap zero-copy without UnsafeByteOperations.
  @Nullable private ByteString.Output currentChunk;
  private int currentChunkRemaining;

  /** Creates a stream with default initial capacity. */
  public ChunkedByteStringOutput() {}

  /**
   * Creates a stream with the given total size hint.
   *
   * <p>Positive hints smaller than the max chunk size are preserved on the first chunk; larger
   * hints right-size the final remainder chunk. Pass {@code 0} to use the default initial capacity.
   */
  public ChunkedByteStringOutput(int initialCapacity) {
    checkArgument(initialCapacity >= 0, "initialCapacity must be >= 0: %s", initialCapacity);
    this.remainingExpectedBytes = initialCapacity;
  }

  @Override
  public void write(int b) {
    if (currentChunk == null) {
      int cap = nextChunkCap();
      currentChunk = ByteString.newOutput(cap);
      currentChunkRemaining = cap;
    }
    currentChunk.write(b);
    if (--currentChunkRemaining == 0) {
      flushCurrentChunk();
    }
  }

  @Override
  public void write(byte[] b, int off, int len) {
    checkFromIndexSize(off, len, b.length);
    while (len > 0) {
      if (currentChunk == null) {
        int chunkCap = nextChunkCap();
        if (len >= chunkCap) {
          // Fast path: skip allocating a ByteString.Output when this write fills a whole chunk.
          int chunkLen = Math.min(len, MAX_CHUNK_SIZE);
          addFlushedChunk(ByteString.copyFrom(b, off, chunkLen));
          off += chunkLen;
          len -= chunkLen;
          continue;
        }
        currentChunk = ByteString.newOutput(chunkCap);
        currentChunkRemaining = chunkCap;
      }
      int toWrite = Math.min(len, currentChunkRemaining);
      currentChunk.write(b, off, toWrite);
      currentChunkRemaining -= toWrite;
      off += toWrite;
      len -= toWrite;
      if (currentChunkRemaining == 0) {
        flushCurrentChunk();
      }
    }
  }

  /** Writes all accumulated bytes to {@code out} without constructing a {@link ByteString}. */
  public void writeTo(OutputStream out) throws IOException {
    for (ByteString chunk : flushedBuffers) {
      chunk.writeTo(out);
    }
    if (currentChunk != null) {
      currentChunk.writeTo(out);
    }
  }

  /** Returns all written bytes as a {@link ByteString} with each leaf bounded to 256 KiB. */
  public ByteString toByteString() {
    if (currentChunk != null) {
      flushCurrentChunk();
    }
    return ByteString.copyFrom(flushedBuffers);
  }

  private int nextChunkCap() {
    int target = remainingExpectedBytes > 0 ? remainingExpectedBytes : nextChunkCapacity;
    return Math.min(MAX_CHUNK_SIZE, target);
  }

  private void flushCurrentChunk() {
    ByteString chunk = currentChunk.toByteString();
    currentChunk = null;
    currentChunkRemaining = 0;
    addFlushedChunk(chunk);
  }

  private void addFlushedChunk(ByteString chunk) {
    flushedBuffers.add(chunk);
    remainingExpectedBytes = Math.max(0, remainingExpectedBytes - chunk.size());
    nextChunkCapacity = Math.min(MAX_CHUNK_SIZE, Math.max(nextChunkCapacity, chunk.size() * 2));
  }
}
