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
package com.google.devtools.build.skyframe;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.concurrent.ForkJoinQuiescingExecutor;
import com.google.devtools.build.lib.concurrent.NamedForkJoinPool;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import javax.annotation.Nullable;

/**
 * Finds unevaluated dirty nodes that can be kept because their previous dependencies are unchanged
 * and any dirty dependencies can themselves be kept.
 *
 * <p>One unresolvable dependency is enough to rule out keeping a node. Stop checking a candidate at
 * its first unresolved dependency. If we later keep that dependency, resume where we left off. Each
 * candidate waits on at most one dependency at a time, so we don't have to remember every dirty
 * edge.
 */
final class ChangePrunableNodesFinder {
  private static final int PARENTS_PER_BATCH = 128;

  private static final List<Parent> KEPT = ImmutableList.of();

  private final ConcurrentLinkedQueue<ArrayList<SkyKey>> keptLists = new ConcurrentLinkedQueue<>();
  private final InMemoryGraph graph;
  private final ImmutableSet<SkyKey> candidates;

  // compute appends a parent waiting on a dependency. The task that atomically replaces the
  // list with KEPT owns the saved iterators and can resume each parent exactly once.
  private final ConcurrentHashMap<SkyKey, List<Parent>> parentsByDep = new ConcurrentHashMap<>();

  ChangePrunableNodesFinder(InMemoryGraph graph, ImmutableSet<SkyKey> candidates) {
    this.graph = graph;
    this.candidates = candidates;
  }

  private record Parent(SkyKey key, Version lastEvaluated, Iterator<SkyKey> remaining) {
    private List<Parent> register(SkyKey unusedDep, @Nullable List<Parent> parents) {
      if (parents == KEPT) {
        return KEPT;
      }
      if (parents == null) {
        parents = new ArrayList<>(1);
      }
      parents.add(this);
      return parents;
    }
  }

  ImmutableSet<SkyKey> find() {
    return find(Runtime.getRuntime().availableProcessors());
  }

  @VisibleForTesting
  ImmutableSet<SkyKey> find(int parallelism) {
    int size = candidates.size();
    if (size == 0) {
      return candidates;
    }

    int numTasks = Math.min(size, parallelism);
    var executor =
        ForkJoinQuiescingExecutor.newBuilder()
            .withOwnershipOf(NamedForkJoinPool.newNamedPool("find-change-prunable-nodes", numTasks))
            .build();
    var keys = candidates.asList();
    for (long i = 0; i < numTasks; i++) {
      int start = (int) (i * size / numTasks);
      int end = (int) ((i + 1) * size / numTasks);
      executor.execute(() -> new Scan(executor).scan(keys.subList(start, end)));
    }
    try {
      executor.awaitQuiescence(/* interruptWorkers= */ true);
    } catch (InterruptedException e) {
      // It's always safe to collect more nodes.
      Thread.currentThread().interrupt();
      return ImmutableSet.of();
    }

    int count = 0;
    for (var kept : keptLists) {
      count += kept.size();
    }
    if (count == size) {
      return candidates;
    }
    var result = ImmutableSet.<SkyKey>builderWithExpectedSize(count);
    for (var kept : keptLists) {
      result.addAll(kept);
    }
    return result.build();
  }

  private final class Scan {
    private final ArrayList<SkyKey> kept = new ArrayList<>();
    private final ArrayDeque<List<Parent>> ready = new ArrayDeque<>();
    private final ForkJoinQuiescingExecutor executor;

    private Scan(ForkJoinQuiescingExecutor executor) {
      this.executor = executor;
    }

    private void scan(ImmutableList<SkyKey> keys) {
      for (var key : keys) {
        if (Thread.currentThread().isInterrupted()) {
          return;
        }
        if (!(graph.getIfPresent(key) instanceof IncrementalInMemoryNodeEntry entry)) {
          continue;
        }
        var deps = entry.lastBuildDepsIfChangePrunable();
        if (deps == null) {
          continue;
        }
        checkDeps(key, entry.lastEvaluatedVersion(), deps.iterator());
        resume(ready.pollLast());
      }
    }

    private void resume(@Nullable List<Parent> batch) {
      while (batch != null) {
        for (var parent : batch) {
          if (Thread.currentThread().isInterrupted()) {
            return;
          }
          checkDeps(parent.key(), parent.lastEvaluated(), parent.remaining());
        }
        batch = ready.pollLast();
      }
    }

    private void checkDeps(SkyKey key, Version lastEvaluated, Iterator<SkyKey> remaining) {
      while (remaining.hasNext()) {
        var dep = remaining.next();
        var child = graph.getIfPresent(dep);
        if (child == null || !child.getVersion().atMost(lastEvaluated)) {
          return;
        }
        if (child.isDone() || parentsByDep.get(dep) == KEPT) {
          continue;
        }
        if (!candidates.contains(dep)) {
          return;
        }
        // If another worker just kept dep, continue here. Otherwise that worker will claim
        // this parent if and when it keeps dep.
        var parent = new Parent(key, lastEvaluated, remaining);
        if (parentsByDep.compute(dep, parent::register) != KEPT) {
          return;
        }
      }

      if (kept.isEmpty()) {
        keptLists.add(kept);
      }
      kept.add(key);
      var parents = parentsByDep.put(key, KEPT);
      if (parents == null) {
        return;
      }
      if (parents.size() <= PARENTS_PER_BATCH) {
        ready.add(parents);
      } else {
        // Copy each batch so a slow task can't keep every resumed iterator alive.
        for (var batch : Iterables.partition(parents, PARENTS_PER_BATCH)) {
          executor.execute(() -> new Scan(executor).resume(batch));
        }
      }
    }
  }
}
