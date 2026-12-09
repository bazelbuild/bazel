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
package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.annotations.VisibleForTesting;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import java.lang.ref.WeakReference;
import java.util.concurrent.atomic.AtomicReferenceArray;
import javax.annotation.Nullable;

/**
 * Sharded, open-addressed weak-value table for {@link FingerprintValueCache}.
 *
 * <p>Stores each entry as a single {@link WeakReference} subclass with the 128-bit fingerprint
 * unpacked inline to avoid the per-entry wrapper overhead of a general-purpose weak-value map.
 * Entries cleared by GC or removed via {@link #remove} remain as tombstones without a reference
 * queue; later inserts reuse them and rehashing compacts them out.
 *
 * <p>Thread-safe: read hits are lock-free, while misses, overwrites, and rehashes synchronize per
 * segment.
 */
final class DeserializationCache {
  private static final int DEFAULT_SEGMENT_COUNT = 2048;
  private static final int MAX_SEGMENT_COUNT = 4096;
  private static final int INITIAL_CAPACITY = 8;
  private static final int MAX_CAPACITY = 1 << 30;

  private final Segment[] segments;

  DeserializationCache() {
    this(DEFAULT_SEGMENT_COUNT);
  }

  @VisibleForTesting
  DeserializationCache(int segmentCount) {
    checkArgument(
        segmentCount > 0
            && segmentCount <= MAX_SEGMENT_COUNT
            && (segmentCount & (segmentCount - 1)) == 0,
        "segmentCount must be a power of two in [1, %s]: %s",
        MAX_SEGMENT_COUNT,
        segmentCount);
    this.segments = new Segment[segmentCount];
    for (int i = 0; i < segmentCount; i++) {
      this.segments[i] = new Segment();
    }
  }

  /**
   * Returns the existing live value for {@code fingerprint} if present; otherwise inserts {@code
   * value} and returns {@code null}.
   */
  @Nullable
  Object putIfAbsent(PackedFingerprint fingerprint, Object value) {
    checkNotNull(value);
    long fingerprintLo = fingerprint.lo();
    long fingerprintHi = fingerprint.hi();
    int hash = hash(fingerprintLo, fingerprintHi);
    Segment segment = segmentFor(hash);
    Object existing = segment.get(fingerprintLo, fingerprintHi, hash);
    if (existing != null) {
      return existing;
    }
    return segment.put(fingerprintLo, fingerprintHi, hash, value, /* onlyIfAbsent= */ true);
  }

  /** Associates {@code fingerprint} with {@code value}, overwriting any existing entry. */
  void put(PackedFingerprint fingerprint, Object value) {
    checkNotNull(value);
    long fingerprintLo = fingerprint.lo();
    long fingerprintHi = fingerprint.hi();
    int hash = hash(fingerprintLo, fingerprintHi);
    segmentFor(hash).put(fingerprintLo, fingerprintHi, hash, value, /* onlyIfAbsent= */ false);
  }

  /**
   * Removes the entry for {@code fingerprint} if it currently refers to {@code expectedValue} (by
   * reference identity). Returns {@code true} if the entry was removed.
   */
  @CanIgnoreReturnValue
  boolean remove(PackedFingerprint fingerprint, Object expectedValue) {
    checkNotNull(expectedValue);
    long fingerprintLo = fingerprint.lo();
    long fingerprintHi = fingerprint.hi();
    int hash = hash(fingerprintLo, fingerprintHi);
    return segmentFor(hash).remove(fingerprintLo, fingerprintHi, hash, expectedValue);
  }

  void cleanUp() {
    for (Segment segment : segments) {
      segment.cleanUp();
    }
  }

  @VisibleForTesting
  int sizeForTesting() {
    int total = 0;
    for (Segment segment : segments) {
      total += segment.usedSlots();
    }
    return total;
  }

  private Segment segmentFor(int hash) {
    // Top 12 bits select the segment (up to 4096) so they don't overlap the low bits used for
    // per-segment table indexing.
    return segments[(hash >>> 20) & (segments.length - 1)];
  }

  private static int hash(long fingerprintLo, long fingerprintHi) {
    int h = 31 * Long.hashCode(fingerprintLo) + Long.hashCode(fingerprintHi);
    // Same high-to-low spread as HashMap so low-bit table indices depend on all hash bits.
    return h ^ (h >>> 16);
  }

  private static final class Segment {
    // Written only under this, read lock-free in get(). Slots never go from non-null back to
    // null and rehash() publishes a fresh array via volatile write, so lock-free probing always
    // sees intact chains and a null sentinel.
    private volatile AtomicReferenceArray<WeakEntry> table =
        new AtomicReferenceArray<>(INITIAL_CAPACITY);

    // Number of non-null slots in table (live entries plus GC-cleared tombstones).
    @GuardedBy("this")
    private int usedSlots;

    @Nullable
    Object get(long fingerprintLo, long fingerprintHi, int hash) {
      AtomicReferenceArray<WeakEntry> t = table;
      int mask = t.length() - 1;
      int idx = hash & mask;
      // Guaranteed to terminate: needsRehash() keeps at least one slot null in every published
      // table.
      while (true) {
        WeakEntry e = t.get(idx);
        if (e == null) {
          return null;
        }
        if (e.matches(fingerprintLo, fingerprintHi)) {
          // If GC or remove() cleared the entry, e.get() returns null (no later live slot can
          // exist for the same key) and putIfAbsent falls through to synchronized put().
          return e.get();
        }
        idx = (idx + 1) & mask;
      }
    }

    @CanIgnoreReturnValue
    @Nullable
    synchronized Object put(
        long fingerprintLo, long fingerprintHi, int hash, Object value, boolean onlyIfAbsent) {
      int mask = table.length() - 1;
      int firstCleared = -1;
      int idx = hash & mask;
      // Guaranteed to terminate: needsRehash() keeps at least one slot null.
      while (true) {
        WeakEntry e = table.get(idx);
        if (e == null) {
          // Only insert into firstCleared after reaching null, since the key might have been live
          // further down the probe chain past that cleared slot.
          WeakEntry entry = new WeakEntry(fingerprintLo, fingerprintHi, value);
          if (firstCleared >= 0) {
            table.set(firstCleared, entry);
            return null;
          }
          // Rehash before mutating table/usedSlots so an OOM or hashCode() error leaves the table
          // unchanged rather than publishing an unowned future or violating the null-slot
          // invariant.
          if (needsRehash(usedSlots + 1)) {
            rehash(/* allowGrow= */ true);
            if (usedSlots >= table.length() - 1) {
              throw new IllegalStateException("DeserializationCache segment reached max capacity");
            }
            idx = findNullSlot(hash);
          }
          table.set(idx, entry);
          usedSlots++;
          return null;
        }
        // Check clearedness with refersTo(null) so probing and overwrites don't call get() and
        // strengthen weakly-reachable referents during concurrent GC marking.
        if (e.refersTo(null)) {
          // Leave cleared entries in place as tombstones (nulling would break probe chains for
          // keys past this slot) and remember the first one to reuse if the key isn't found.
          if (firstCleared < 0) {
            firstCleared = idx;
          }
        } else if (e.matches(fingerprintLo, fingerprintHi)) {
          if (onlyIfAbsent) {
            Object existing = e.get();
            if (existing != null) {
              return existing;
            }
          }
          table.set(idx, new WeakEntry(fingerprintLo, fingerprintHi, value));
          return null;
        }
        idx = (idx + 1) & mask;
      }
    }

    synchronized boolean remove(
        long fingerprintLo, long fingerprintHi, int hash, Object expectedValue) {
      int mask = table.length() - 1;
      int idx = hash & mask;
      // Guaranteed to terminate: needsRehash() keeps at least one slot null.
      while (true) {
        WeakEntry e = table.get(idx);
        if (e == null) {
          return false;
        }
        if (e.matches(fingerprintLo, fingerprintHi)) {
          if (e.refersTo(expectedValue)) {
            e.clear();
            // Re-publish e via volatile write so lock-free get() observes the cleared referent.
            table.set(idx, e);
            return true;
          }
          return false;
        }
        idx = (idx + 1) & mask;
      }
    }

    synchronized void cleanUp() {
      rehash(/* allowGrow= */ false);
    }

    synchronized int usedSlots() {
      return usedSlots;
    }

    @GuardedBy("this")
    private boolean needsRehash(int nextUsedSlots) {
      int cap = table.length();
      if (cap == MAX_CAPACITY) {
        // Already at max capacity; only compact when the last sentinel null slot would be taken.
        return nextUsedSlots >= MAX_CAPACITY;
      }
      // Rehash at 5/8 (62.5%) load factor to keep linear probe chains short without float math.
      return nextUsedSlots >= (cap >>> 1) + (cap >>> 3);
    }

    @GuardedBy("this")
    private int findNullSlot(int hash) {
      int mask = table.length() - 1;
      int idx = hash & mask;
      while (table.get(idx) != null) {
        idx = (idx + 1) & mask;
      }
      return idx;
    }

    @GuardedBy("this")
    private void rehash(boolean allowGrow) {
      // Count live entries first so a table full of GC-cleared tombstones compacts in place
      // instead of doubling. If an entry is collected between the two passes, we just skip it
      // below and end up slightly under capacity.
      AtomicReferenceArray<WeakEntry> oldTable = table;
      int oldCap = oldTable.length();
      int liveCount = 0;
      for (int i = 0; i < oldCap; i++) {
        WeakEntry e = oldTable.get(i);
        if (e != null && !e.refersTo(null)) {
          liveCount++;
        }
      }
      int newCap =
          allowGrow && liveCount > oldCap / 3 && oldCap < MAX_CAPACITY ? oldCap << 1 : oldCap;
      if (newCap == oldCap && liveCount == usedSlots) {
        return;
      }
      AtomicReferenceArray<WeakEntry> newTable = new AtomicReferenceArray<>(newCap);
      int newMask = newCap - 1;
      int newUsed = 0;
      for (int i = 0; i < oldCap; i++) {
        WeakEntry e = oldTable.get(i);
        if (e != null && !e.refersTo(null)) {
          int idx = hash(e.fingerprintLo, e.fingerprintHi) & newMask;
          while (newTable.getPlain(idx) != null) {
            idx = (idx + 1) & newMask;
          }
          newTable.setPlain(idx, e);
          newUsed++;
        }
      }
      table = newTable;
      usedSlots = newUsed;
    }
  }

  private static final class WeakEntry extends WeakReference<Object> {
    // Unpacked from PackedFingerprint to avoid retaining the 32 B wrapper object.
    final long fingerprintLo;
    final long fingerprintHi;

    WeakEntry(long fingerprintLo, long fingerprintHi, Object value) {
      super(value);
      this.fingerprintLo = fingerprintLo;
      this.fingerprintHi = fingerprintHi;
    }

    boolean matches(long fingerprintLo, long fingerprintHi) {
      return this.fingerprintLo == fingerprintLo && this.fingerprintHi == fingerprintHi;
    }
  }
}
