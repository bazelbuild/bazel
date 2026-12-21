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

import static com.google.common.base.Preconditions.checkArgument;

import com.google.common.base.Throwables;
import com.google.devtools.build.lib.exec.Protos.ExecLogEntry;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.concurrent.LinkedTransferQueue;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Writes the entries of a compact execution log in length-delimited form from a dedicated thread.
 *
 * <p>Handing an entry over never waits for other threads: its ID comes from an atomic counter, it
 * is serialized by the calling thread before it obtains the ID, and the queue it is added to is
 * lock-free. This matters because every spawn hands over entries, so a lock taken for each of them
 * is contended by every thread that executes actions; a thread that is descheduled while holding
 * it, which is likely on an overloaded machine, stalls them all.
 *
 * <p>Threads may thus add entries to the queue out of the order of their IDs. Since {@link
 * SpawnLogReconstructor} requires IDs to be consecutive in the log, the writer thread holds back an
 * entry until all entries with lower IDs have been written. An entry without ID is held back until
 * all entries that were added to the queue before it have been written, which includes every entry
 * it references.
 */
final class CompactExecLogWriter {
  /** An entry serialized without its ID, which is 0 if it has none. */
  record Entry(int id, byte[] serializedWithoutId) {}

  private static final Entry CLOSE = new Entry(0, new byte[0]);

  // The next ID to assign. IDs start at 1, as 0 means "no ID".
  private final AtomicInteger nextId = new AtomicInteger(1);
  private final LinkedTransferQueue<Entry> queue = new LinkedTransferQueue<>();
  private final Thread writerThread;
  // The first failure of the writer thread. Written by the writer thread before it terminates.
  private volatile Throwable failure;

  CompactExecLogWriter(String name, OutputStream out) {
    writerThread = new Thread(() -> writeEntries(out), "compact-exec-log-writer:" + name);
    writerThread.start();
  }

  /**
   * Writes an entry with the next available ID and returns that ID.
   *
   * <p>The entry is written after all entries whose IDs were returned before this method was
   * called.
   */
  int writeWithNewId(ExecLogEntry entry) {
    checkArgument(entry.getId() == 0, "entry already has an ID: %s", entry);
    // Serializing is the costly part, so do it before obtaining an ID, which lets the writer thread
    // write the entries with lower IDs that it is waiting for sooner.
    byte[] serialized = entry.toByteArray();
    int id = nextId.getAndIncrement();
    // Nothing between obtaining the ID and adding the entry may throw, as the writer thread would
    // otherwise wait for the ID forever.
    queue.put(new Entry(id, serialized));
    return id;
  }

  /**
   * Writes an entry without ID after all entries whose IDs were returned before this method was
   * called.
   */
  void writeWithoutId(ExecLogEntry entry) {
    checkArgument(entry.getId() == 0, "entry has an ID: %s", entry);
    queue.put(new Entry(0, entry.toByteArray()));
  }

  /** Waits for all entries handed over before to be written and closes the output stream. */
  void close() throws IOException {
    queue.put(CLOSE);
    try {
      writerThread.join();
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return;
    }
    Throwable t = failure;
    if (t != null) {
      Throwables.throwIfInstanceOf(t, IOException.class);
      Throwables.throwIfUnchecked(t);
      throw new IllegalStateException(t);
    }
  }

  private void writeEntries(OutputStream out) {
    boolean closeTaken = false;
    try (out) {
      CodedOutputStream codedOut = CodedOutputStream.newInstance(out);
      Orderer orderer = new Orderer(entry -> write(codedOut, entry));
      Entry entry;
      while ((entry = queue.take()) != CLOSE) {
        orderer.add(entry);
      }
      closeTaken = true;
      codedOut.flush();
      // The log is only closed after all spawns have been logged, so every entry has been handed
      // over. Report it if that's not the case, as the log would otherwise silently end early.
      if (orderer.holdsEntries()) {
        throw new IllegalStateException(
            "compact execution log closed while entries were being written");
      }
    } catch (InterruptedException e) {
      // Exit quietly.
    } catch (Throwable t) {
      failure = t;
      if (closeTaken) {
        return;
      }
      // Keep taking entries so that they don't pile up in memory until the log is closed.
      try {
        while (queue.take() != CLOSE) {}
      } catch (InterruptedException e) {
        // Exit quietly.
      }
    }
  }

  /** Receives entries in the order in which they must appear in the log. */
  @FunctionalInterface
  interface EntrySink {
    void write(Entry entry) throws IOException;
  }

  /**
   * Passes entries to a sink in the order in which they must appear in the log, given the order in
   * which they were taken from the queue.
   *
   * <p>Entries with an ID are passed in the order of their IDs. An entry without ID is passed after
   * all entries taken before it, as well as all entries with an ID lower than any of those.
   */
  static final class Orderer {
    private final EntrySink sink;
    // The ID of the next entry with an ID to pass to the sink.
    private int nextIdToWrite = 1;
    // The highest ID of any entry taken so far.
    private int maxIdTaken = 0;
    // Entries with an ID that have been taken before an entry with a lower ID.
    private final HashMap<Integer, byte[]> heldWithId = new HashMap<>();
    // Entries without ID that have been taken before an entry they may reference has been passed to
    // the sink, in the order in which they were taken.
    private final ArrayDeque<HeldWithoutId> heldWithoutId = new ArrayDeque<>();

    private record HeldWithoutId(int maxReferencedId, Entry entry) {}

    Orderer(EntrySink sink) {
      this.sink = sink;
    }

    boolean holdsEntries() {
      return !heldWithId.isEmpty() || !heldWithoutId.isEmpty();
    }

    void add(Entry entry) throws IOException {
      if (entry.id() == 0) {
        if (heldWithoutId.isEmpty() && maxIdTaken < nextIdToWrite) {
          sink.write(entry);
        } else {
          heldWithoutId.add(new HeldWithoutId(maxIdTaken, entry));
        }
        return;
      }
      maxIdTaken = Math.max(maxIdTaken, entry.id());
      if (entry.id() != nextIdToWrite) {
        heldWithId.put(entry.id(), entry.serializedWithoutId());
        return;
      }
      sink.write(entry);
      nextIdToWrite++;
      byte[] next;
      while ((next = heldWithId.remove(nextIdToWrite)) != null) {
        sink.write(new Entry(nextIdToWrite, next));
        nextIdToWrite++;
      }
      while (!heldWithoutId.isEmpty() && heldWithoutId.peek().maxReferencedId() < nextIdToWrite) {
        sink.write(heldWithoutId.remove().entry());
      }
    }
  }

  /**
   * Writes an entry as {@link com.google.protobuf.MessageLite#writeDelimitedTo} would after setting
   * its ID.
   *
   * <p>The ID is field 1 and thus serialized before all other fields, so the result is
   * byte-for-byte the same. Parsing would yield the same message in any case, as concatenating
   * serialized messages merges them.
   */
  private static void write(CodedOutputStream out, Entry entry) throws IOException {
    int idSize =
        entry.id() == 0
            ? 0
            : CodedOutputStream.computeUInt32Size(ExecLogEntry.ID_FIELD_NUMBER, entry.id());
    out.writeUInt32NoTag(idSize + entry.serializedWithoutId().length);
    if (entry.id() != 0) {
      out.writeUInt32(ExecLogEntry.ID_FIELD_NUMBER, entry.id());
    }
    out.writeRawBytes(entry.serializedWithoutId());
  }
}
