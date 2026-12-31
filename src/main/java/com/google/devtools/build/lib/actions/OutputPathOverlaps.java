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

package com.google.devtools.build.lib.actions;

import com.google.common.hash.HashFunction;
import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.actions.Artifact.ExecPathKey;
import java.util.BitSet;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.stream.IntStream;
import javax.annotation.Nullable;

/** Identifies output paths that need the full action conflict check. */
public final class OutputPathOverlaps {
  private final BitSet candidates;
  private final boolean needsPrefixCheck;

  private OutputPathOverlaps(BitSet candidates, boolean needsPrefixCheck) {
    this.candidates = candidates;
    this.needsPrefixCheck = needsPrefixCheck;
  }

  /**
   * Returns the next candidate position at or after {@code from}, or -1 if there is none. Includes
   * both sides of every exact or strict prefix match.
   */
  public int nextCandidate(int from) {
    return candidates.nextSetBit(from);
  }

  /** If false, the caller can skip the sorted prefix check. */
  public boolean needsPrefixCheck() {
    return needsPrefixCheck;
  }

  /** Uses the existing sort for small sets and bounds the temporary table for large ones. */
  public static boolean canIndex(long count) {
    return count >= 16_384 && count < (1 << 26);
  }

  /** Returns null if the count is out of range or a path is absolute or empty. */
  @Nullable
  public static OutputPathOverlaps find(Artifact[] outputs) {
    return canIndex(outputs.length) ? new Index(outputs).scan() : null;
  }

  /**
   * Each slot stores the first occurrence of a path. Exact duplicates are marked on insertion. For
   * every slash, a lookup marks both the output and any possible ancestor. This includes permitted
   * runfiles pairs so the sorted checker sees the same neighbors.
   */
  private static final class Index {
    private static final int LINEAR_PROBES = 16;
    private static final HashFunction SECONDARY = Hashing.goodFastHash(32);

    // 31 * STRING_HASH_INVERSE == 1 with Java int overflow.
    private static final int STRING_HASH_INVERSE = 0xbdef7bdf;

    private final Artifact[] outputs;
    private final AtomicIntegerArray slots;
    private final int mask;
    private final AtomicLongArray bits;

    private Index(Artifact[] outputs) {
      this.outputs = outputs;
      bits = new AtomicLongArray(Math.ceilDiv(outputs.length, Long.SIZE));
      // Each slot stores a one-based output index. The hash is already cached on the artifact.
      slots = new AtomicIntegerArray(Integer.highestOneBit(outputs.length) << 2);
      mask = slots.length() - 1;
    }

    private void mark(int index) {
      bits.getAndAccumulate(index / Long.SIZE, 1L << (index % Long.SIZE), (a, b) -> a | b);
    }

    private BitSet snapshot() {
      return BitSet.valueOf(IntStream.range(0, bits.length()).mapToLong(bits::getPlain).toArray());
    }

    private int bucket(int hash) {
      // Consecutively numbered outputs can form long chains with String.hashCode().
      int mixed = hash * 0x9e3779b9;
      return (mixed ^ (mixed >>> 16)) & mask;
    }

    @Nullable
    private OutputPathOverlaps scan() {
      int minLength =
          IntStream.range(0, outputs.length).parallel().map(this::insert).min().orElse(0);
      if (minLength == 0) {
        return null;
      }
      int children =
          IntStream.range(0, outputs.length).parallel().map(i -> markPrefixes(i, minLength)).sum();
      return new OutputPathOverlaps(snapshot(), children != 0);
    }

    private int insert(int i) {
      Artifact output = outputs[i];
      if (output.hasAbsoluteExecPath()) {
        return 0;
      }
      int length = output.execPathKey().length();
      int previous = probe(i, output.getExecPathHashCode(), length, /* insert= */ true);
      if (previous >= 0) {
        mark(previous);
        mark(i);
      }
      return length;
    }

    /** Marks every ancestor and returns one if this output had any. */
    private int markPrefixes(int i, int minLength) {
      var path = outputs[i].execPathKey();
      int parentFound = 0;
      // Remove trailing characters from the cached String hash. A prefix shorter than the
      // shortest output cannot match.
      int hash = path.hashCode();
      for (int j = path.length() - 1; j >= minLength; j--) {
        char c = path.charAt(j);
        hash = (hash - c) * STRING_HASH_INVERSE;
        if (c == '/') {
          int parent = probe(i, hash, j, /* insert= */ false);
          if (parent >= 0) {
            mark(parent);
            parentFound = 1;
          }
        }
      }
      if (parentFound != 0) {
        mark(i);
      }
      return parentFound;
    }

    /**
     * On insertion, returns the first equal-path output. On lookup, returns the output at the given
     * prefix. Both return -1 if absent.
     */
    private int probe(int i, int hash, int length, boolean insert) {
      int slot = bucket(hash);
      ExecPathKey key = null;
      int step = 1;
      int probes = 0;
      while (true) {
        // The prefix scan starts after all insertions have joined.
        int old = insert ? slots.get(slot) : slots.getPlain(slot);
        if (old == 0) {
          if (!insert || slots.compareAndSet(slot, 0, i + 1)) {
            return -1;
          }
          continue;
        }
        Artifact output = outputs[old - 1];
        if (output.getExecPathHashCode() == hash) {
          var candidate = output.execPathKey();
          if (candidate.length() == length) {
            if (key == null) {
              key = key(outputs[i], hash, length);
            }
            if (candidate.equals(key)) {
              return old - 1;
            }
          }
        }
        if (++probes == LINEAR_PROBES) {
          // Spread names with identical String hashes. Hash the same characters regardless
          // of where the path is split. An odd step visits every slot and the table can't fill.
          if (key == null) {
            key = key(outputs[i], hash, length);
          }
          step =
              SECONDARY
                      .newHasher()
                      .putUnencodedChars(key.prefix())
                      .putUnencodedChars(key.name())
                      .hash()
                      .asInt()
                  | 1;
        }
        slot = (slot + step) & mask;
      }
    }

    private static ExecPathKey key(Artifact output, int hash, int length) {
      var path = output.execPathKey();
      if (length == path.length()) {
        return path;
      }
      String prefix = path.prefix();
      return length <= prefix.length()
          ? new ExecPathKey("", prefix.substring(0, length), hash)
          : new ExecPathKey(prefix, path.name().substring(0, length - prefix.length()), hash);
    }
  }
}
