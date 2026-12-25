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

package com.google.devtools.build.lib.collect.nestedset;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.collect.compacthashset.CompactHashSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSet.VisitedArraySet;
import java.lang.ref.WeakReference;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.annotation.Nullable;

/** Traverses a nested set in storage order using an exclusively owned table of leaves. */
final class NestedSetExpander {
  // Consecutive expansions often need tables of similar size. Reusing a cleared table avoids
  // allocating and growing the backing arrays. Each expander has its own allowance so the
  // bound on storage kept for reuse also covers tables borrowed by small traversals.
  private static final NestedSetExpander[] EXPANDERS = new NestedSetExpander[32];
  private static final long MAX_TABLE_BYTES =
      Runtime.getRuntime().maxMemory() / 64 / EXPANDERS.length;

  static {
    Arrays.setAll(EXPANDERS, unused -> new NestedSetExpander());
  }

  private final AtomicBoolean busy = new AtomicBoolean();
  // Only the traversal that claimed this expander may read or write idle.
  @Nullable private WeakReference<CompactHashSet<?>> idle;

  private NestedSetExpander() {}

  static <E> ImmutableList<E> expand(Object[] children) {
    // Start at different slots so concurrent expansions need fewer attempts to claim a table.
    int start = (int) Thread.currentThread().threadId();
    for (int i = 0; i < EXPANDERS.length; i++) {
      var expander = EXPANDERS[(start + i) & (EXPANDERS.length - 1)];
      if (!expander.busy.get() && expander.busy.compareAndSet(false, true)) {
        try {
          return expander.expandWithReuse(children);
        } finally {
          expander.busy.set(false);
        }
      }
    }
    return traverse(children, CompactHashSet.createWithExpectedSize(128));
  }

  @SuppressWarnings("unchecked") // Idle tables have no leaves and can accept any E.
  private <E> ImmutableList<E> expandWithReuse(Object[] children) {
    var previous = idle;
    var table = previous == null ? null : previous.get();
    idle = null;
    CompactHashSet<E> leaves =
        table == null ? CompactHashSet.createWithExpectedSize(128) : (CompactHashSet<E>) table;
    var result = traverse(children, leaves);
    if (leaves.estimatedTableBytes() <= MAX_TABLE_BYTES) {
      leaves.clear();
      idle = table == null ? new WeakReference<>(leaves) : previous;
    }
    return result;
  }

  private static <E> ImmutableList<E> traverse(Object[] children, CompactHashSet<E> leaves) {
    var visited = new VisitedArraySet();
    visited.add(children);
    walk(visited, leaves, children);
    return ImmutableList.copyOf(leaves);
  }

  @SuppressWarnings("unchecked") // All leaves have type E.
  private static <E> void walk(
      VisitedArraySet visited, CompactHashSet<E> leaves, Object[] children) {
    for (Object child : children) {
      if (child instanceof Object[] array) {
        if (visited.add(array)) {
          walk(visited, leaves, array);
        }
      } else {
        leaves.add((E) child);
      }
    }
  }
}
