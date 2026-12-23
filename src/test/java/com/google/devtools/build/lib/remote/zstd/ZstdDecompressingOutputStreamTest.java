// Copyright 2021 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote.zstd;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.github.luben.zstd.Zstd;
import com.github.luben.zstd.ZstdOutputStream;
import com.sun.management.ThreadMXBean;
import java.io.ByteArrayOutputStream;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.zip.CRC32;
import java.util.zip.CheckedOutputStream;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ZstdDecompressingOutputStream}. */
@RunWith(JUnit4.class)
public class ZstdDecompressingOutputStreamTest {
  @Test
  public void decompressionWorks() throws IOException {
    Random rand = new Random();
    byte[] data = new byte[50];
    rand.nextBytes(data);
    byte[] compressed = Zstd.compress(data);

    ByteArrayOutputStream baos = new ByteArrayOutputStream();
    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(baos)) {
      zdos.write(compressed);
      zdos.flush();
    }

    assertThat(baos.toByteArray()).isEqualTo(data);
  }

  @Test
  public void streamCanBeDecompressedOneByteAtATime() throws IOException {
    Random rand = new Random();
    byte[] data = new byte[50];
    rand.nextBytes(data);
    byte[] compressed = Zstd.compress(data);

    ByteArrayOutputStream baos = new ByteArrayOutputStream();
    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(baos)) {
      for (byte b : compressed) {
        zdos.write(b);
      }
      zdos.flush();
    }

    assertThat(baos.toByteArray()).isEqualTo(data);
  }

  @Test
  public void bytesWrittenMatchesDecompressedBytes() throws IOException {
    byte[] data = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".getBytes(UTF_8);

    ByteArrayOutputStream compressed = new ByteArrayOutputStream();
    try (ZstdOutputStream zos = new ZstdOutputStream(compressed)) {
      zos.setCloseFrameOnFlush(true);
      for (int i = 0; i < data.length; i++) {
        zos.write(data[i]);
        if (i % 5 == 0) {
          // Create multiple frames of 5 bytes each.
          zos.flush();
        }
      }
    }

    ByteArrayOutputStream decompressed = new ByteArrayOutputStream();
    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(decompressed)) {
      for (byte b : compressed.toByteArray()) {
        zdos.write(b);
        zdos.flush();
      }
    }
    assertThat(decompressed.toByteArray()).isEqualTo(data);
  }

  @Test
  public void largeOutputOfOneWrite() throws IOException {
    byte[] data = compressibleData(4 << 20);
    byte[] compressed = Zstd.compress(data);

    ByteArrayOutputStream decompressed = new ByteArrayOutputStream();
    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(decompressed)) {
      zdos.write(compressed);
    }

    assertThat(decompressed.toByteArray()).isEqualTo(data);
  }

  @Test
  public void frameEndingAtEndOfWriteIsFollowedByAnotherFrame() throws IOException {
    byte[] first = compressibleData(1000);
    byte[] second = "second frame".getBytes(UTF_8);

    ByteArrayOutputStream decompressed = new ByteArrayOutputStream();
    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(decompressed)) {
      zdos.write(Zstd.compress(first));
      zdos.write(Zstd.compress(second));
    }

    ByteArrayOutputStream expected = new ByteArrayOutputStream();
    expected.write(first);
    expected.write(second);
    assertThat(decompressed.toByteArray()).isEqualTo(expected.toByteArray());
  }

  @Test
  public void trailingEmptyFrameIsNotWritten() throws IOException {
    byte[] data = compressibleData(1000);
    ByteArrayOutputStream decompressed = new ByteArrayOutputStream();
    List<Integer> writeSizes = new ArrayList<>();
    OutputStream out =
        new FilterOutputStream(decompressed) {
          @Override
          public void write(byte[] b, int off, int len) throws IOException {
            writeSizes.add(len);
            out.write(b, off, len);
          }
        };

    try (ZstdDecompressingOutputStream zdos = new ZstdDecompressingOutputStream(out)) {
      zdos.write(Zstd.compress(data));
      zdos.write(Zstd.compress(new byte[0]));
    }

    assertThat(decompressed.toByteArray()).isEqualTo(data);
    assertThat(writeSizes).doesNotContain(0);
  }

  @Test
  public void openStreamsHoldNoBuffersBetweenWrites() throws IOException {
    // A stream exists for every compressed download in flight, of which there can be thousands.
    // Each used to hold a 128 KiB input buffer from creation to close.
    int streams = 64;
    byte[] data = compressibleData(1 << 20);
    byte[] compressed = Zstd.compress(data);
    int half = compressed.length / 2;
    CRC32[] checksums = new CRC32[streams];
    ZstdDecompressingOutputStream[] zdos = new ZstdDecompressingOutputStream[streams];
    for (int i = 0; i < streams; i++) {
      checksums[i] = new CRC32();
    }

    long allocatedBefore = allocatedBytes();
    for (int i = 0; i < streams; i++) {
      zdos[i] =
          new ZstdDecompressingOutputStream(
              new CheckedOutputStream(OutputStream.nullOutputStream(), checksums[i]));
      zdos[i].write(compressed, 0, half);
    }
    long allocated = allocatedBytes() - allocatedBefore;

    for (int i = 0; i < streams; i++) {
      zdos[i].write(compressed, half, compressed.length - half);
      zdos[i].close();
    }
    CRC32 expected = new CRC32();
    expected.update(data);
    for (CRC32 checksum : checksums) {
      assertThat(checksum.getValue()).isEqualTo(expected.getValue());
    }
    // A single pooled output buffer is allowed for; one buffer per stream is not.
    assertThat(allocated).isLessThan(streams * 128L * 1024 / 4);
  }

  private static long allocatedBytes() {
    return ((ThreadMXBean) ManagementFactory.getThreadMXBean()).getCurrentThreadAllocatedBytes();
  }

  /** Returns data that compresses to several zstd blocks. */
  private static byte[] compressibleData(int size) {
    Random rand = new Random(0);
    byte[] data = new byte[size];
    for (int i = 0; i < size; i++) {
      data[i] = (byte) ('a' + rand.nextInt(8));
    }
    return data;
  }
}
