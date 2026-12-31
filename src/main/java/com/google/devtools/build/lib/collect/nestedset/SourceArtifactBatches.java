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
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import javax.annotation.Nullable;

/** Partitions the sources in a nested set into disjoint Skyframe requests. */
public final class SourceArtifactBatches {
  // Amortize the cost of a Skyframe node across at least this many requests.
  private static final int MIN_SIZE = 32;

  /** Returns a shared key for an ordered collection of distinct sources, if large enough. */
  @Nullable
  public static ArtifactNestedSetKey batch(Collection<Artifact> distinctInputs) {
    if (distinctInputs.size() < MIN_SIZE) {
      return null;
    }
    for (Artifact input : distinctInputs) {
      if (!input.isSourceArtifact()) {
        return null;
      }
    }
    return ArtifactNestedSetKey.forSourceBatch(distinctInputs.toArray());
  }

  /** Keeps child depsets, derived inputs and the declared input out of the batch. */
  @Nullable
  public static ArtifactNestedSetKey batchDirectInputs(
      NestedSet<Artifact> inputs, @Nullable Artifact declared) {
    if (!(inputs.getChildren() instanceof Object[] children) || children.length < MIN_SIZE) {
      return null;
    }
    int count = 0;
    for (Object child : children) {
      if (child instanceof SourceArtifact source && !source.equals(declared)) {
        count++;
      }
    }
    if (count < MIN_SIZE) {
      return null;
    }
    if (count == children.length) {
      return ArtifactNestedSetKey.forSourceBatch(children);
    }
    Object[] sources = new Object[count];
    int next = 0;
    for (Object child : children) {
      if (child instanceof SourceArtifact source && !source.equals(declared)) {
        sources[next++] = source;
      }
    }
    return ArtifactNestedSetKey.forSourceBatch(sources);
  }

  /**
   * Returns keys covering each source once, or an empty list if none can be grouped. {@code
   * flattened} is the result of {@code outputs.toList()}.
   */
  public static ImmutableList<SkyKey> partition(
      NestedSet<Artifact> outputs, ImmutableList<Artifact> flattened) {
    if (flattened.size() < MIN_SIZE || outputs.getApproxDepth() <= 2) {
      return ImmutableList.of();
    }
    int count = 0;
    for (var artifact : flattened) {
      if (artifact.isSourceArtifact() && ++count == MIN_SIZE) {
        var batches =
            new SourceArtifactBatches(
                outputs.getOrder() == Order.LINK_ORDER ? flattened.reverse() : flattened);
        return batches.collect((Object[]) outputs.getChildren());
      }
    }
    return ImmutableList.of();
  }

  private final ImmutableList<Artifact> flattened;
  private final NestedSet.VisitedArraySet visited = new NestedSet.VisitedArraySet();
  private final ArrayDeque<Frame> stack = new ArrayDeque<>();
  private final ArrayList<SourceArtifact> pending = new ArrayList<>();
  private int next;

  private SourceArtifactBatches(ImmutableList<Artifact> flattened) {
    this.flattened = flattened;
  }

  private static final class Frame {
    final Object[] children;
    final int begin;
    int index;
    boolean flat = true;

    Frame(Object[] children, int begin) {
      this.children = children;
      this.begin = begin;
    }
  }

  private ImmutableList<SkyKey> collect(Object[] children) {
    var keys = ImmutableList.<SkyKey>builder();
    boolean grouped = false;
    stack.push(new Frame(children, 0));
    while (!stack.isEmpty()) {
      Frame frame = stack.peek();
      if (frame.index < frame.children.length && next < flattened.size()) {
        visitNext(frame);
        continue;
      }
      stack.pop();
      if (!stack.isEmpty() && pending.size() - frame.begin >= MIN_SIZE) {
        // End batches at subset boundaries so roots sharing a subset use the same key.
        keys.add(takeBatch(frame));
        grouped = true;
      }
    }
    return grouped && next == flattened.size() ? keys.addAll(pending).build() : ImmutableList.of();
  }

  private void visitNext(Frame frame) {
    Object child = frame.children[frame.index++];
    if (child instanceof Object[] subset) {
      frame.flat = false;
      if (visited.add(subset)) {
        stack.push(new Frame(subset, pending.size()));
      }
    } else if (child.equals(flattened.get(next))) {
      // Walk in toList's order. A first occurrence matches the next item in the
      // flattened list. A duplicate can't match it. Only arrays need a visited set.
      next++;
      if (child instanceof SourceArtifact source) {
        pending.add(source);
      }
    }
  }

  private ArtifactNestedSetKey takeBatch(Frame frame) {
    var batch = pending.subList(frame.begin, pending.size());
    // In a flat subset, matching counts mean every member was a new source.
    // The key can then reuse the depset's immutable array.
    var sources =
        frame.flat && batch.size() == frame.children.length ? frame.children : batch.toArray();
    batch.clear();
    return ArtifactNestedSetKey.forSourceBatch(sources);
  }
}
