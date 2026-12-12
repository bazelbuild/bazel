// Copyright 2025 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.util;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.ByteArrayInputStream;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.SequenceInputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link MapCodec}. */
@RunWith(JUnit4.class)
public final class MapCodecTest {

  private final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final Path testPath = fs.getPath("/test");

  private static final MapCodec<Integer, Integer> TEST_CODEC = new IntCodec();

  private static class IntCodec extends MapCodec<Integer, Integer> {
    @Override
    protected Integer readKey(DataInput in) throws IOException {
      return in.readInt();
    }

    @Override
    protected Integer readValue(DataInput in) throws IOException {
      return in.readInt();
    }

    @Override
    protected void writeKey(Integer key, DataOutput out) throws IOException {
      out.writeInt(key);
    }

    @Override
    protected void writeValue(Integer value, DataOutput out) throws IOException {
      out.writeInt(value);
    }
  }

  @Test
  public void createWriter_overwriteMissingFileWithEmpty() throws IOException {
    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ true)) {}

    assertByteContents(testPath, "00000000 20071105 00000000 00000042");
  }

  @Test
  public void createWriter_overwriteMissingFileWithNonEmpty() throws IOException {
    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ true)) {
      out.writeEntry(0x12345678, 0x87654321);
      out.writeEntry(0xabcdef, null);
    }

    assertByteContents(
        testPath, "00000000 20071105 00000000 00000042 fe 12345678 01 87654321 fe 00abcdef 00");
  }

  @Test
  public void createWriter_overwriteExistingFile() throws IOException {
    writeByteContents(testPath, "00000000 20071105 00000000 00000042 fe 12345678 01 87654321");

    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ true)) {
      out.writeEntry(0x87654321, 0x12345678);
    }

    assertByteContents(testPath, "00000000 20071105 00000000 00000042 fe 87654321 01 12345678");
  }

  @Test
  public void writer_appendToMissingFile() throws IOException {
    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ false)) {
      out.writeEntry(0x12345678, 0x87654321);
    }

    assertByteContents(testPath, "00000000 20071105 00000000 00000042 fe 12345678 01 87654321");
  }

  @Test
  public void writer_appendToExistingEmptyFile() throws IOException {
    writeByteContents(testPath, "00000000 20071105 00000000 00000042");

    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ false)) {
      out.writeEntry(0x87654321, 0x12345678);
    }

    assertByteContents(testPath, "00000000 20071105 00000000 00000042 fe 87654321 01 12345678");
  }

  @Test
  public void writer_appendToExistingNonEmptyFile() throws IOException {
    writeByteContents(testPath, "00000000 20071105 00000000 00000042 fe 12345678 01 87654321");

    try (var out = TEST_CODEC.createWriter(testPath, 0x42, /* overwrite= */ false)) {
      out.writeEntry(0x87654321, 0x12345678);
    }

    assertByteContents(
        testPath,
        "00000000 20071105 00000000 00000042 fe 12345678 01 87654321 fe 87654321 01 12345678");
  }

  @Test
  public void readEntries_emptyFile() throws IOException {
    writeByteContents(testPath, "00000000 20071105 00000000 00000042");

    var entries = new ArrayList<MapCodec.Entry<Integer, Integer>>();
    TEST_CODEC.readEntries(testPath, 0x42, entries::add);

    assertThat(entries).isEmpty();
  }

  @Test
  public void readEntries_nonEmptyFile() throws IOException {
    writeByteContents(
        testPath, "00000000 20071105 00000000 00000042 fe 12345678 01 87654321 fe 00abcdef 00");

    var entries = new ArrayList<MapCodec.Entry<Integer, Integer>>();
    TEST_CODEC.readEntries(testPath, 0x42, entries::add);

    assertThat(entries)
        .containsExactly(
            new MapCodec.Entry<>(0x12345678, 0x87654321), new MapCodec.Entry<>(0xabcdef, null))
        .inOrder();
  }

  @Test
  public void readEntries_fileLargerThanByteArray() throws IOException {
    byte[] header = hexBytes("00000000 20071105 00000000 00000042");
    byte[] recordPrefix = hexBytes("fe 12345678 01 87654321");
    byte[] record = Arrays.copyOf(recordPrefix, recordPrefix.length + (1 << 20));
    int recordCount = Integer.MAX_VALUE / record.length + 1;
    byte[] tombstone = hexBytes("fe 00abcdef 00");
    var largeFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public long getFileSize(PathFragment path, boolean followSymlinks) {
            return header.length + (long) recordCount * record.length + tombstone.length;
          }

          @Override
          public InputStream getInputStream(PathFragment path) {
            // All value records share the same byte array, so parsing 2 GiB requires no large file.
            List<InputStream> records = new ArrayList<>(recordCount + 2);
            records.add(new ByteArrayInputStream(header));
            for (int i = 0; i < recordCount; i++) {
              records.add(new ByteArrayInputStream(record));
            }
            records.add(new ByteArrayInputStream(tombstone));
            return new SequenceInputStream(Collections.enumeration(records));
          }
        };
    var codec =
        new IntCodec() {
          private final byte[] padding = new byte[record.length - recordPrefix.length];

          @Override
          protected Integer readValue(DataInput in) throws IOException {
            int value = super.readValue(in);
            in.readFully(padding);
            return value;
          }

          @Override
          protected void writeValue(Integer value, DataOutput out) throws IOException {
            super.writeValue(value, out);
            out.write(padding);
          }
        };

    var entries = new ArrayList<MapCodec.Entry<Integer, Integer>>();
    Path path = largeFs.getPath("/large");
    assertThat(path.getFileSize()).isGreaterThan(Integer.MAX_VALUE);

    codec.readEntries(path, 0x42, entries::add);

    assertThat(entries).hasSize(recordCount + 1);
    assertThat(entries.subList(0, recordCount))
        .containsExactlyElementsIn(
            Collections.nCopies(recordCount, new MapCodec.Entry<>(0x12345678, 0x87654321)));
    assertThat(entries.getLast()).isEqualTo(new MapCodec.Entry<>(0xabcdef, null));
  }

  @Test
  public void readEntries_missingFile() throws IOException {
    IOException e =
        assertThrows(IOException.class, () -> TEST_CODEC.readEntries(testPath, 0x42, entry -> {}));
    assertThat(e).hasMessageThat().contains("No such file or directory");
  }

  @Test
  public void readEntries_badMagicClosesStream() throws IOException {
    var trackingFs = new CloseTrackingFileSystem();
    Path path = trackingFs.getPath("/test");
    writeByteContents(path, "00000000 12345678 00000000 00000042");

    IOException e =
        assertThrows(IOException.class, () -> TEST_CODEC.readEntries(path, 0x42, entry -> {}));
    assertThat(e).hasMessageThat().contains("Bad magic number");
    assertThat(trackingFs.streamClosed).isTrue();
  }

  @Test
  public void readEntries_incompatibleVersion() throws IOException {
    writeByteContents(testPath, "00000000 20071105 00000000 00000042");

    IOException e =
        assertThrows(IOException.class, () -> TEST_CODEC.readEntries(testPath, 0x43, entry -> {}));
    assertThat(e).hasMessageThat().contains("Incompatible version");
  }

  @Test
  public void readEntries_corruptedEntry() throws IOException {
    writeByteContents(
        testPath,
        "00000000 20071105 00000000 00000042 fe 12345678 01 87654321 ff 11111111 01 22222222");

    var entries = new ArrayList<MapCodec.Entry<Integer, Integer>>();
    IOException e =
        assertThrows(IOException.class, () -> TEST_CODEC.readEntries(testPath, 0x42, entries::add));
    assertThat(e).hasMessageThat().contains("Corrupted entry");
    assertThat(entries).containsExactly(new MapCodec.Entry<>(0x12345678, 0x87654321));
  }

  private static final class CloseTrackingFileSystem extends InMemoryFileSystem {
    private boolean streamClosed;

    CloseTrackingFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public InputStream getInputStream(PathFragment path) throws IOException {
      return new FilterInputStream(super.getInputStream(path)) {
        @Override
        public void close() throws IOException {
          streamClosed = true;
          super.close();
        }
      };
    }
  }

  private static byte[] hexBytes(String hex) {
    return BaseEncoding.base16().lowerCase().decode(hex.replace(" ", ""));
  }

  private static void writeByteContents(Path path, String hex) throws IOException {
    FileSystemUtils.writeContent(path, hexBytes(hex));
  }

  private static void assertByteContents(Path path, String hex) throws IOException {
    String actual = BaseEncoding.base16().lowerCase().encode(FileSystemUtils.readContent(path));
    String expected = hex.replace(" ", "");
    assertThat(actual).isEqualTo(expected);
  }
}
