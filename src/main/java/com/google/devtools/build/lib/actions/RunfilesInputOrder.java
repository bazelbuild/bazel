// Copyright 2014 The Bazel Authors. All rights reserved.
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

import static com.google.devtools.build.lib.actions.Artifact.EXEC_PATH_COMPARATOR;
import static com.google.devtools.build.lib.actions.RunfilesFiles.BLOCK_SIZE;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.RunfilesFiles.Block;
import com.google.devtools.build.lib.actions.RunfilesFiles.SortedInputs;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.concurrent.atomic.AtomicReferenceArray;
import javax.annotation.Nullable;

/** Reuses the known exec-path order of inputs shared with a recently built runfiles tree. */
record RunfilesInputOrder(ImmutableList<SortedInputs> parts, @Nullable Sample remember) {
  private static final int MIN_INPUTS = 1024;
  private static final AtomicReferenceArray<Hint> hints = new AtomicReferenceArray<>(4096);

  private record PrivateInputs(ImmutableList<Artifact> files) implements SortedInputs {}

  private record Hint(Sample sample, WeakReference<RunfilesFiles> files) {}

  private record Sample(int first, int second) {
    int slot() {
      return (first ^ second) & (hints.length() - 1);
    }

    // Similar sets often have the same two smallest path hashes even when their nested sets
    // yield files in different orders. The sample only selects a hint.
    @Nullable
    static Sample of(ImmutableList<Artifact> inputs) {
      int first = Integer.MAX_VALUE;
      int second = Integer.MAX_VALUE;
      for (var a : inputs) {
        if (a.isRunfilesTree()) {
          // The regular-file index does not admit runfiles tree artifacts.
          return null;
        }
        int h = a.getExecPath().hashCode() * 0x9e3779b9;
        h ^= h >>> 16;
        if (h < first) {
          second = first;
          first = h;
        } else if (h < second) {
          second = h;
        }
      }
      return new Sample(first, second);
    }
  }

  static RunfilesInputOrder sorted(NestedSet<Artifact> allInputs) {
    var inputs = allInputs.toList();
    Sample sample = inputs.size() >= MIN_INPUTS ? Sample.of(inputs) : null;
    if (sample != null) {
      Hint hint = hints.get(sample.slot());
      if (hint != null && hint.sample.equals(sample)) {
        var parts = using(hint.files.get(), inputs);
        if (parts != null) {
          return new RunfilesInputOrder(parts, null);
        }
      }
    }
    var sorted = ImmutableList.sortedCopyOf(EXEC_PATH_COMPARATOR, inputs);
    return new RunfilesInputOrder(ImmutableList.of(new PrivateInputs(sorted)), sample);
  }

  RunfilesFiles finish(ImmutableList<Block> blocks) {
    var files = new RunfilesFiles(blocks);
    // Only the full sort publishes a hint. Its flat list splits into BLOCK_SIZE strides,
    // even if other values reuse those blocks interleaved with shorter private lists.
    if (remember != null && files.size >= MIN_INPUTS) {
      hints.set(remember.slot(), new Hint(remember, new WeakReference<>(files)));
    }
    return files;
  }

  // Unrelated trees can contain the same two files used to select a hint.
  // Before splitting a flat value or building its index, check for overlap
  // elsewhere in the inputs.
  @SuppressWarnings("ReferenceEquality")
  private static boolean likelyToShare(RunfilesFiles hint, ImmutableList<Artifact> inputs) {
    var flat = hint.flatFiles();
    if (flat == null) {
      return true;
    }
    int matches = 0;
    for (int i = 1; i < 16; i += 2) {
      Artifact file = inputs.get((int) ((long) inputs.size() * i / 16));
      int rank = Collections.binarySearch(flat, file, EXEC_PATH_COMPARATOR);
      if (rank >= 0 && flat.get(rank) == file && ++matches == 2) {
        return true;
      }
    }
    return false;
  }

  @Nullable
  @SuppressWarnings("ReferenceEquality")
  static ImmutableList<SortedInputs> using(
      @Nullable RunfilesFiles hint, ImmutableList<Artifact> inputs) {
    if (hint == null
        || hint.size / 2 > inputs.size()
        || inputs.size() / 2 > hint.size
        || !likelyToShare(hint, inputs)) {
      return null;
    }
    var ranks = hint.positionsIfUnique(ActionInputMap::positionsIfUnique);
    if (ranks == null) {
      // A stable sort of another set could order equal paths differently.
      return null;
    }
    var blocks = hint.split();
    if (blocks == null) {
      return null;
    }
    var selected = new BitSet(hint.size);
    var substitutions = new BitSet();
    var extra = new ArrayList<Artifact>();
    for (var file : inputs) {
      int rank = ranks.applyAsInt(file);
      if (rank >= 0) {
        if (file == blocks.get(rank / BLOCK_SIZE).files().get(rank % BLOCK_SIZE)) {
          selected.set(rank);
          continue;
        }
        substitutions.set(rank);
      }
      extra.add(file);
    }
    if (extra.size() > inputs.size() / 2 || selected.intersects(substitutions)) {
      // A substitution alone is fine. If both instances appear, a stable sort has to order
      // their occurrences too.
      return null;
    }
    extra.sort(EXEC_PATH_COMPARATOR);

    var parts = ImmutableList.<SortedInputs>builder();
    var gap = new ArrayList<Artifact>();
    int next = 0;
    int rank = 0;
    int missing = selected.nextClearBit(0);
    for (Block block : blocks) {
      while (next < extra.size()
          && EXEC_PATH_COMPARATOR.compare(extra.get(next), block.first()) < 0) {
        gap.add(extra.get(next++));
      }
      int end = rank + block.files().size();
      if (missing < rank) {
        missing = selected.nextClearBit(rank);
      }
      if (missing >= end
          && (next == extra.size()
              || EXEC_PATH_COMPARATOR.compare(block.last(), extra.get(next)) < 0)) {
        emit(parts, gap);
        parts.add(block);
      } else {
        for (int i = rank; i < end; i++) {
          if (selected.get(i)) {
            gap.add(block.files().get(i - rank));
          }
        }
      }
      rank = end;
    }
    gap.addAll(extra.subList(next, extra.size()));
    emit(parts, gap);
    return parts.build();
  }

  private static void emit(ImmutableList.Builder<SortedInputs> parts, ArrayList<Artifact> gap) {
    if (!gap.isEmpty()) {
      gap.sort(EXEC_PATH_COMPARATOR);
      parts.add(new PrivateInputs(ImmutableList.copyOf(gap)));
      gap.clear();
    }
  }
}
