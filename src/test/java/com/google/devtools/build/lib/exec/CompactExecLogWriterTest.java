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
package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.exec.CompactExecLogWriter.Entry;
import com.google.devtools.build.lib.exec.Protos.ExecLogEntry;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class CompactExecLogWriterTest {

  @Test
  public void orderer_passesEntriesWithIdInIdOrder() throws Exception {
    List<String> written = new ArrayList<>();
    CompactExecLogWriter.Orderer orderer =
        new CompactExecLogWriter.Orderer(e -> written.add(name(e)));

    orderer.add(entry(3, "c"));
    orderer.add(entry(2, "b"));
    assertThat(written).isEmpty();
    assertThat(orderer.holdsEntries()).isTrue();
    orderer.add(entry(1, "a"));
    assertThat(written).containsExactly("1:a", "2:b", "3:c").inOrder();
    assertThat(orderer.holdsEntries()).isFalse();
    orderer.add(entry(5, "e"));
    orderer.add(entry(4, "d"));
    assertThat(written).containsExactly("1:a", "2:b", "3:c", "4:d", "5:e").inOrder();
  }

  @Test
  public void orderer_holdsEntryWithoutIdUntilAllLowerIdsAreWritten() throws Exception {
    List<String> written = new ArrayList<>();
    CompactExecLogWriter.Orderer orderer =
        new CompactExecLogWriter.Orderer(e -> written.add(name(e)));

    // Nothing has been taken yet, so the entry can't reference anything.
    orderer.add(entry(0, "first"));
    // The entry may reference 3, which can only be written after 1 and 2.
    orderer.add(entry(3, "c"));
    orderer.add(entry(0, "x"));
    // Taken after x, so x can't reference it.
    orderer.add(entry(4, "d"));
    orderer.add(entry(0, "y"));
    orderer.add(entry(1, "a"));
    assertThat(written).containsExactly("0:first", "1:a").inOrder();
    orderer.add(entry(2, "b"));
    assertThat(written)
        .containsExactly("0:first", "1:a", "2:b", "3:c", "4:d", "0:x", "0:y")
        .inOrder();
    // Once nothing is held back, an entry without ID is written right away.
    orderer.add(entry(0, "z"));
    assertThat(written.getLast()).isEqualTo("0:z");
  }

  @Test
  public void orderer_writesEntryWithoutIdBeforeLaterEntriesWithId() throws Exception {
    List<String> written = new ArrayList<>();
    CompactExecLogWriter.Orderer orderer =
        new CompactExecLogWriter.Orderer(e -> written.add(name(e)));

    orderer.add(entry(1, "a"));
    orderer.add(entry(0, "x"));
    orderer.add(entry(3, "c"));
    orderer.add(entry(2, "b"));

    assertThat(written).containsExactly("1:a", "0:x", "2:b", "3:c").inOrder();
  }

  @Test
  public void writer_writesDelimitedEntriesWithIds() throws Exception {
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    CompactExecLogWriter writer = new CompactExecLogWriter("test", out);
    ExecLogEntry file = fileEntry("file");
    ExecLogEntry spawn = spawnEntry(1);

    assertThat(writer.writeWithNewId(file)).isEqualTo(1);
    writer.writeWithoutId(spawn);
    writer.close();

    // The output is exactly what writing the entries one by one would have produced.
    ByteArrayOutputStream expected = new ByteArrayOutputStream();
    file.toBuilder().setId(1).build().writeDelimitedTo(expected);
    spawn.writeDelimitedTo(expected);
    assertThat(out.toByteArray()).isEqualTo(expected.toByteArray());
  }

  @Test
  public void writer_concurrentWritesAreConsecutiveAndReferencesPrecedeUse() throws Exception {
    int numThreads = 16;
    int entriesPerThread = 2000;
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    CompactExecLogWriter writer = new CompactExecLogWriter("test", out);

    ExecutorService executor = Executors.newFixedThreadPool(numThreads);
    try {
      List<Future<?>> futures = new ArrayList<>();
      for (int t = 0; t < numThreads; t++) {
        int thread = t;
        futures.add(
            executor.submit(
                () -> {
                  for (int i = 0; i < entriesPerThread; i++) {
                    int id = writer.writeWithNewId(fileEntry(thread + "/" + i));
                    // Every entry without ID references the entry with ID written just before it.
                    writer.writeWithoutId(spawnEntry(id));
                  }
                  return null;
                }));
      }
      for (Future<?> future : futures) {
        future.get();
      }
    } finally {
      executor.shutdownNow();
    }
    writer.close();

    ImmutableList<ExecLogEntry> entries = read(out.toByteArray());
    assertThat(entries).hasSize(2 * numThreads * entriesPerThread);
    int lastId = 0;
    HashSet<Integer> spawnInputSets = new HashSet<>();
    for (ExecLogEntry entry : entries) {
      if (entry.hasSpawn()) {
        assertThat(entry.getId()).isEqualTo(0);
        assertThat(entry.getSpawn().getInputSetId()).isAtMost(lastId);
        assertThat(spawnInputSets.add(entry.getSpawn().getInputSetId())).isTrue();
      } else {
        assertThat(entry.getId()).isEqualTo(++lastId);
      }
    }
  }

  @Test
  public void writer_closeReportsWriteFailure() throws Exception {
    OutputStream failing =
        new OutputStream() {
          @Override
          public void write(int b) throws IOException {
            throw new IOException("disk full");
          }

          @Override
          public void write(byte[] b, int off, int len) throws IOException {
            throw new IOException("disk full");
          }
        };
    CompactExecLogWriter writer = new CompactExecLogWriter("test", failing);
    // Larger than the buffer of the CodedOutputStream, so writing fails before the log is closed.
    writer.writeWithNewId(fileEntry("x".repeat(100_000)));
    // Entries handed over after the failure don't keep the log from being closed.
    for (int i = 0; i < 10; i++) {
      writer.writeWithNewId(fileEntry("file" + i));
    }

    IOException e = assertThrows(IOException.class, writer::close);
    assertThat(e).hasMessageThat().isEqualTo("disk full");
  }

  private static Entry entry(int id, String body) {
    return new Entry(id, body.getBytes(UTF_8));
  }

  private static String name(Entry entry) {
    return entry.id() + ":" + new String(entry.serializedWithoutId(), UTF_8);
  }

  private static ExecLogEntry fileEntry(String path) {
    return ExecLogEntry.newBuilder().setFile(ExecLogEntry.File.newBuilder().setPath(path)).build();
  }

  private static ExecLogEntry spawnEntry(int inputSetId) {
    return ExecLogEntry.newBuilder()
        .setSpawn(ExecLogEntry.Spawn.newBuilder().setInputSetId(inputSetId))
        .build();
  }

  private static ImmutableList<ExecLogEntry> read(byte[] bytes) throws IOException {
    ByteArrayInputStream in = new ByteArrayInputStream(bytes);
    ImmutableList.Builder<ExecLogEntry> entries = ImmutableList.builder();
    ExecLogEntry entry;
    while ((entry = ExecLogEntry.parseDelimitedFrom(in)) != null) {
      entries.add(entry);
    }
    return entries.build();
  }
}
