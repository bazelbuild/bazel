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
package com.google.devtools.build.lib.query2.aquery;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.collect.compacthashset.CompactHashSet;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.WalkableGraph;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Set;

/** Distinguishes aspect applications in this analysis from those cached by earlier commands. */
final class AspectScope {
  private final WalkableGraph graph;
  private final Set<SkyKey> inScope;
  private final Set<SkyKey> outside = CompactHashSet.create();

  AspectScope(WalkableGraph graph, Iterable<? extends SkyKey> roots) throws InterruptedException {
    this.graph = graph;
    // getReverseDeps includes completed errors and cycles, but omits dirty entries.
    this.inScope = CompactHashSet.create(graph.getReverseDeps(roots).keySet());
  }

  /**
   * Determines whether a path of analysis dependencies leads from a requested root to the aspect.
   * Classifies each ancestor once, even for aspects that have many requesters in common.
   */
  synchronized boolean contains(AspectKey aspect) throws InterruptedException {
    if (!inScope.contains(aspect) && !outside.contains(aspect)) {
      classifyAncestors(aspect);
    }
    return inScope.contains(aspect);
  }

  private void classifyAncestors(AspectKey aspect) throws InterruptedException {
    List<SkyKey> pending = ImmutableList.of(aspect);
    var reachable = new ArrayDeque<SkyKey>();
    var children = new HashMap<SkyKey, List<SkyKey>>();
    children.put(aspect, new ArrayList<>());

    // Walk back to known requesters, batching lookups when there are several keys at the
    // same depth. Save only the edges we examined so a positive answer doesn't require
    // enumerating the rest of a large rule's direct deps.
    while (!pending.isEmpty()) {
      var next = new ArrayList<SkyKey>();
      var batch = pending.size() == 1 ? null : graph.getReverseDeps(pending);
      for (var child : pending) {
        var parents =
            batch == null
                ? graph.getReverseDepsOrEmpty(child)
                : batch.getOrDefault(child, ImmutableList.of());
        if (Iterables.any(parents, inScope::contains)) {
          reachable.add(child);
          continue;
        }
        for (SkyKey parent : parents) {
          if (!outside.contains(parent) && isAnalysisKey(parent)) {
            children
                .computeIfAbsent(
                    parent,
                    p -> {
                      next.add(p);
                      return new ArrayList<>(1);
                    })
                .add(child);
          }
        }
      }
      pending = next;
    }

    // Defer negative answers until we've followed every path down from known requesters.
    // A cycle in a failed analysis can still have reachable members.
    while (!reachable.isEmpty()) {
      SkyKey key = reachable.removeLast();
      var deps = children.remove(key);
      if (deps != null) {
        inScope.add(key);
        reachable.addAll(deps);
      }
    }
    outside.addAll(children.keySet());
  }

  private static boolean isAnalysisKey(SkyKey key) {
    var function = key.functionName();
    return function.equals(SkyFunctions.CONFIGURED_TARGET)
        || function.equals(SkyFunctions.ASPECT)
        || function.equals(SkyFunctions.TOOLCHAIN_RESOLUTION);
  }
}
