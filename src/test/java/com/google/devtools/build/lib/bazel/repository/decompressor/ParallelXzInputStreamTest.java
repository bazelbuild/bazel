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

package com.google.devtools.build.lib.bazel.repository.decompressor;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.ClosedByInterruptException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Base64;
import java.util.concurrent.Semaphore;
import java.util.zip.CRC32;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class ParallelXzInputStreamTest {
  // Four 4 KiB blocks filled with A through D, compressed using xz with two threads,
  // CRC64, a 4 KiB block size, and a 1 MiB LZMA2 dictionary.
  private static final byte[] ARCHIVE =
      Base64.getDecoder()
          .decode(
              "/Td6WFoAAATm1rRGA8AhgCAhARAAAAAAF0QoUOAP/wAZXQAg7/u//qOxXuX4P7KqJlX4aHBB"
                  + "cBUOJBjPAAAAAKj7LwuAJds/A8AhgCAhARAAAAAAF0QoUOAP/wAZXQAhb/u//qOxXuX4P7Kq"
                  + "JlX4aHBBcBUOJBjPAAAAALMWscqw4cu7A8AhgCAhARAAAAAAF0QoUOAP/wAZXQAh7/u//qOx"
                  + "XuX4P7KqJlX4aHBBcBUOJBjPAAAAADm4Pu+5OIxJA8AhgCAhARAAAAAAF0QoUOAP/wAZXQAi"
                  + "b/u//qOxXuX4P7KqJlX4aHBBcBUOJBjPAAAAAADSgub6xjIhAAQ5gCA5gCA5gCA5gCAAAKgY"
                  + "0oCsJz4tBAAAAAAEWVo=");

  @Rule public final TemporaryFolder folder = new TemporaryFolder();

  private final Semaphore budget = new Semaphore(2);

  private InputStream tryOpen(FileInputStream file) throws IOException {
    return ParallelXzInputStream.tryOpen(file, /* minimumCompressedBytes= */ 0, budget);
  }

  private FileInputStream input(byte[] bytes) throws IOException {
    return new FileInputStream(Files.write(folder.newFile().toPath(), bytes).toFile());
  }

  @Test
  public void readsBlocksInOrder() throws Exception {
    byte[] expected = new byte[4 * 4096];
    for (int block = 0; block < 4; ++block) {
      Arrays.fill(expected, block * 4096, (block + 1) * 4096, (byte) ('A' + block));
    }
    try (var file = input(ARCHIVE);
        var decoded = tryOpen(file)) {
      assertThat(decoded).isNotNull();
      assertThat(decoded.readAllBytes()).isEqualTo(expected);
    }
  }

  @Test
  public void readsSparseExtentAcrossBlockBoundary() throws Exception {
    // A GNU sparse tar with 1 KiB XZ blocks. The first data extent starts at tar offset 512
    // and ends at 1536, so TarArchiveInputStream must read it across an XZ block boundary.
    byte[] archive =
        Base64.getDecoder()
            .decode(
                "/Td6WFoAAATm1rRGA8BNgAghARAAAAAACtlgseAD/wBFXQA5nAhG6VXe3puvG9WvHLAZ"
                    + "EtFpnbIh3NAsqK/dLAtjtLXYBcnDNJNSl4Qn5QYlNXjdOCGUc2q785VbPRmbtcSB4MfH"
                    + "DgAAAAAAcp6T2lzftJIDwBaACCEBEAAAAAC1pJTw4AP/AA5dACDv+76zgMQQdROq/vUA"
                    + "AAAAz9qXOk9a/Q8DwBOACCEBEAAAAADxb70W4AP/AAtdAABv/f//o7d/RjIAAAAMJ2kg"
                    + "l2N4wwADZYAILoAIK4AIAM/Q1I8UFzswAwAAAAAEWVo=");
    byte[] expected = new byte[2304];
    Arrays.fill(expected, 0, 1024, (byte) 'A');
    Arrays.fill(expected, 2048, expected.length, (byte) 'B');
    try (var file = input(archive);
        var decoded = tryOpen(file)) {
      assertThat(decoded).isNotNull();
      try (var tar = new TarArchiveInputStream(decoded)) {
        assertThat(tar.getNextEntry().isGNUSparse()).isTrue();
        assertThat(tar.readAllBytes()).isEqualTo(expected);
        assertThat(tar.getNextEntry()).isNull();
      }
    }
  }

  @Test
  public void leavesSerialCursorAtStartForLargeDictionary() throws Exception {
    byte[] larger = ARCHIVE.clone();
    int header = 12 + 3 * 60; // Last of four 60-byte blocks.
    larger[header + 7] = 28; // LZMA2 property for a 64 MiB dictionary.
    var crc = new CRC32();
    crc.update(larger, header, 12);
    ByteBuffer.wrap(larger, header + 12, 4)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putInt((int) crc.getValue());
    try (var file = input(larger)) {
      assertThat(tryOpen(file)).isNull();
      assertThat(file.getChannel().position()).isEqualTo(0);
    }
  }

  @Test
  public void rejectsCorruptBlockChecksum() throws Exception {
    // Read exactly to the end of each corrupt block, without an extra read to detect corruption.
    for (int block = 0; block < 4; ++block) {
      byte[] corrupt = ARCHIVE.clone();
      corrupt[71 + 60 * block] ^= 1; // Last CRC64 byte.
      int end = (block + 1) * 4096;
      try (var file = input(corrupt);
          var decoded = tryOpen(file)) {
        assertThat(decoded).isNotNull();
        assertThrows(IOException.class, () -> decoded.readNBytes(end));
        assertThrows(IOException.class, decoded::read);
      }
      assertThat(budget.availablePermits()).isEqualTo(2);
    }
  }

  @Test
  public void skipsAcrossBlocks() throws Exception {
    try (var file = input(ARCHIVE);
        var decoded = tryOpen(file)) {
      assertThat(decoded).isNotNull();
      decoded.skipNBytes(4095);
      assertThat(decoded.read()).isEqualTo((int) 'A');
      assertThat(decoded.read()).isEqualTo((int) 'B');
      decoded.skipNBytes(8191);
      assertThat(decoded.read()).isEqualTo((int) 'D');
      decoded.skipNBytes(4095);
      assertThat(decoded.read()).isEqualTo(-1);
    }
  }

  @Test
  public void boundsReadsOfTrailingStreamPadding() throws Exception {
    byte[] padded = Arrays.copyOf(ARCHIVE, ARCHIVE.length + 128 * 1024);
    try (var file = input(padded)) {
      assertThat(tryOpen(file)).isNull();
      assertThat(file.getChannel().position()).isEqualTo(0);
    }
    assertThat(budget.availablePermits()).isEqualTo(2);
  }

  @Test
  public void concatenatedStreamsFallBackWithoutConsumingEitherStream() throws Exception {
    byte[] bytes = Arrays.copyOf(ARCHIVE, 2 * ARCHIVE.length);
    System.arraycopy(ARCHIVE, 0, bytes, ARCHIVE.length, ARCHIVE.length);
    var decompressor = (TarXzFunction) TarXzFunction.INSTANCE;
    try (var file = input(bytes)) {
      assertThat(tryOpen(file)).isNull();
      try (var serial = decompressor.openDecompressor(file)) {
        assertThat(serial.readAllBytes()).hasLength(2 * 4 * 4096);
      }
    }
    assertThat(budget.availablePermits()).isEqualTo(2);
  }

  @Test
  public void closingEarlyMakesWorkersAvailableForAnotherArchive() throws Exception {
    try (var first = input(ARCHIVE);
        var second = input(ARCHIVE)) {
      try (var active = tryOpen(first)) {
        assertThat(active).isNotNull();
        assertThat(tryOpen(second)).isNull();
        assertThat(second.getChannel().position()).isEqualTo(0);
      }
      try (var next = tryOpen(second)) {
        assertThat(next).isNotNull();
      }
    }
    assertThat(budget.availablePermits()).isEqualTo(2);
  }

  @Test
  public void interruptedReaderReleasesWorkersOnClose() throws Exception {
    for (int run = 0; run < 2; ++run) {
      try (var file = input(ARCHIVE);
          var decoded = tryOpen(file)) {
        assertThat(decoded).isNotNull();
        Thread.currentThread().interrupt();
        try {
          assertThrows(ClosedByInterruptException.class, decoded::read);
        } finally {
          Thread.interrupted();
        }
      }
    }
  }
}
