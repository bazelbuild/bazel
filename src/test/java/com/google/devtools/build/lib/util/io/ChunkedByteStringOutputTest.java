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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.protobuf.ByteString;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ChunkedByteStringOutput}. */
@RunWith(JUnit4.class)
public final class ChunkedByteStringOutputTest {

  @Test
  public void emptyStream_returnsEmptyByteString() throws Exception {
    ChunkedByteStringOutput out = new ChunkedByteStringOutput();
    assertThat(out.toByteString()).isEqualTo(ByteString.EMPTY);

    ByteArrayOutputStream sink = new ByteArrayOutputStream();
    out.writeTo(sink);
    assertThat(sink.toByteArray()).isEmpty();
  }

  @Test
  public void smallInitialCapacity_preservedOnFirstChunk() {
    ChunkedByteStringOutput out = new ChunkedByteStringOutput(16);
    // Total >= 128 so ByteString doesn't coalesce the two leaves.
    byte[] payload = new byte[16 + 128];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i + 1);
      out.write(payload[i] & 0xFF);
    }

    ByteString result = out.toByteString();
    assertThat(result.toByteArray()).isEqualTo(payload);
    List<ByteBuffer> leaves = result.asReadOnlyByteBufferList();
    assertThat(leaves).hasSize(2);
    assertThat(leaves.get(0).remaining()).isEqualTo(16);
    assertThat(leaves.get(1).remaining()).isEqualTo(128);
  }

  @Test
  public void expectedTotalSize_rightSizesFinalChunk() {
    int maxChunk = ChunkedByteStringOutput.MAX_CHUNK_SIZE;
    int remainder = 300;
    ChunkedByteStringOutput out = new ChunkedByteStringOutput(maxChunk + remainder);
    byte[] payload = new byte[maxChunk + remainder];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i * 17 + 3);
    }
    for (int off = 0; off < payload.length; off += 8192) {
      out.write(payload, off, Math.min(8192, payload.length - off));
    }

    ByteString result = out.toByteString();
    assertThat(result.toByteArray()).isEqualTo(payload);
    List<ByteBuffer> leaves = result.asReadOnlyByteBufferList();
    assertThat(leaves).hasSize(2);
    assertThat(leaves.get(0).remaining()).isEqualTo(maxChunk);
    assertThat(leaves.get(1).remaining()).isEqualTo(remainder);
  }

  @Test
  public void mixedWrites_capsEveryLeafChunkAtMaxChunkSize() throws Exception {
    int maxChunk = ChunkedByteStringOutput.MAX_CHUNK_SIZE;
    ChunkedByteStringOutput out = new ChunkedByteStringOutput(64);
    ByteArrayOutputStream expected = new ByteArrayOutputStream();

    // Single-byte writes.
    for (int i = 0; i < 300; i++) {
      out.write(i & 0xFF);
      expected.write(i & 0xFF);
    }
    // Large write spanning multiple chunks.
    byte[] big = new byte[maxChunk * 3 + 123];
    for (int i = 0; i < big.length; i++) {
      big[i] = (byte) (i * 31 + 7);
    }
    out.write(big, 0, big.length);
    expected.write(big, 0, big.length);
    Arrays.fill(big, (byte) 0xAA); // Verify defensive copy.

    // Non-zero offset slice.
    byte[] slice = new byte[500];
    for (int i = 0; i < slice.length; i++) {
      slice[i] = (byte) (255 - (i & 0xFF));
    }
    out.write(slice, 50, 350);
    expected.write(slice, 50, 350);

    byte[] expectedBytes = expected.toByteArray();

    ByteArrayOutputStream streamed = new ByteArrayOutputStream();
    out.writeTo(streamed);
    assertThat(streamed.toByteArray()).isEqualTo(expectedBytes);

    ByteString result = out.toByteString();
    assertThat(result.toByteArray()).isEqualTo(expectedBytes);
    List<ByteBuffer> leaves = result.asReadOnlyByteBufferList();
    assertThat(leaves.size()).isGreaterThan(3);
    for (ByteBuffer leaf : leaves) {
      assertThat(leaf.remaining()).isAtMost(maxChunk);
    }
  }

  @Test
  public void exactCapacityFill_producesSingleDefensivelyCopiedLeaf() {
    int maxChunk = ChunkedByteStringOutput.MAX_CHUNK_SIZE;
    ChunkedByteStringOutput out = new ChunkedByteStringOutput(maxChunk);
    byte[] payload = new byte[maxChunk];
    for (int i = 0; i < payload.length; i++) {
      payload[i] = (byte) (i ^ 0x5A);
    }
    byte[] snapshot = payload.clone();
    int half = maxChunk / 2;
    out.write(payload, 0, half);
    out.write(payload, half, maxChunk - half);
    Arrays.fill(payload, (byte) 0);

    ByteString result = out.toByteString();
    assertThat(result.toByteArray()).isEqualTo(snapshot);
    assertThat(result.asReadOnlyByteBufferList()).hasSize(1);
    assertThat(result.asReadOnlyByteBufferList().get(0).remaining()).isEqualTo(maxChunk);
  }

  @Test
  public void writesAfterToByteString_appendCleanly() {
    ChunkedByteStringOutput out = new ChunkedByteStringOutput(32);
    out.write(new byte[] {1, 2, 3}, 0, 3);
    assertThat(out.toByteString().toByteArray()).isEqualTo(new byte[] {1, 2, 3});

    out.write(new byte[] {4, 5}, 0, 2);
    assertThat(out.toByteString().toByteArray()).isEqualTo(new byte[] {1, 2, 3, 4, 5});
  }

  @Test
  public void invalidArguments_throwExpectedExceptions() {
    assertThrows(IllegalArgumentException.class, () -> new ChunkedByteStringOutput(-1));

    ChunkedByteStringOutput out = new ChunkedByteStringOutput(16);
    byte[] buf = new byte[10];
    assertThrows(IndexOutOfBoundsException.class, () -> out.write(buf, -1, 5));
    assertThrows(IndexOutOfBoundsException.class, () -> out.write(buf, 5, 6));
    assertThrows(IndexOutOfBoundsException.class, () -> out.write(buf, 0, -1));
  }
}
