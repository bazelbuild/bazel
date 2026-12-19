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

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import javax.annotation.Nullable;

/** Learns action durations and propagates estimated remaining critical paths through input DAGs. */
public final class CriticalPathScheduler implements ActionContext {
  private static final double DEFAULT_SECONDS = 1.0;
  private static final double MIN_SECONDS = 0.01;
  // Each observation discounts a mnemonic's earlier ones, so the fit tracks the current build.
  private static final double DECAY = 0.98;
  private static final int MIN_FIT_SAMPLES = 8;
  // A rank increase smaller than this is not re-propagated, which bounds repeated traversals.
  private static final double MIN_RELATIVE_GAIN = 0.02;
  private static final double MIN_ABSOLUTE_GAIN = 0.05;

  /** Per-build state, including placeholders for producers not yet evaluated. */
  private static final class Node {
    volatile double downstream;
    @Nullable volatile NestedSet<Artifact> inputs;
    @Nullable volatile String mnemonic;
    volatile int sourceFiles;
    @Nullable volatile String outputPath;
  }

  /** Decayed least-squares sums for duration = a + b * sourceFiles. Immutable; swapped whole. */
  private record Fit(double n, double sx, double sy, double sxx, double sxy) {
    Fit add(double x, double y) {
      return new Fit(
          n * DECAY + 1, sx * DECAY + x, sy * DECAY + y, sxx * DECAY + x * x, sxy * DECAY + x * y);
    }

    double estimate(double x) {
      double mean = sy / n;
      double det = n * sxx - sx * sx;
      if (n < MIN_FIT_SAMPLES || det <= 1e-9 * n * n) {
        return Math.max(MIN_SECONDS, mean);
      }
      double b = Math.max(0, (n * sxy - sx * sy) / det);
      double a = (sy - b * sx) / n;
      return Math.max(MIN_SECONDS, a + b * x);
    }
  }

  private final ConcurrentHashMap<ActionLookupData, Node> nodes = new ConcurrentHashMap<>();
  // Keyed by a NestedSet's children array; arrays hash and compare by identity.
  private final ConcurrentHashMap<Object, Double> pushedThrough = new ConcurrentHashMap<>();
  private final Cache<String, Fit> fits = Caffeine.newBuilder().maximumSize(1000).build();
  private final Cache<String, Double> measured = Caffeine.newBuilder().maximumSize(100_000).build();

  private record Grant(String mnemonic, @Nullable Node node, long startNanos) {}

  // Accessed under the ResourceManager lock.
  private final Map<Integer, Grant> granted = new HashMap<>();
  private final AtomicLong generation = new AtomicLong();
  private final Clock clock;

  public CriticalPathScheduler() {
    this(BlazeClock.instance());
  }

  CriticalPathScheduler(Clock clock) {
    this.clock = clock;
  }

  /** Discards action graph references while retaining bounded duration history. */
  public void reset() {
    nodes.clear();
    pushedThrough.clear();
    granted.clear();
    generation.incrementAndGet();
  }

  /** Normalizes configuration directories while keeping execution and target outputs distinct. */
  static String outputPath(String execPath) {
    if (execPath.startsWith("bazel-out/")) {
      int slash = execPath.indexOf('/', "bazel-out/".length());
      if (slash > 0) {
        String config = execPath.substring("bazel-out/".length(), slash);
        return (config.contains("-exec") ? "exec" : "tgt") + execPath.substring(slash);
      }
    }
    return execPath;
  }

  private double ownSeconds(
      @Nullable String mnemonic, int sourceFiles, @Nullable String outputPath) {
    Double m = outputPath == null ? null : measured.getIfPresent(outputPath);
    if (m != null) {
      return m;
    }
    Fit fit = mnemonic == null ? null : fits.getIfPresent(mnemonic);
    return fit == null ? DEFAULT_SECONDS : fit.estimate(sourceFiles);
  }

  private double rankOf(Node node) {
    return ownSeconds(node.mnemonic, node.sourceFiles, node.outputPath) + node.downstream;
  }

  private static int countSourceFiles(NestedSet<Artifact> inputs) {
    Object children = inputs.getChildren();
    if (children instanceof Object[] array) {
      int n = 0;
      for (Object c : array) {
        if (c instanceof Artifact a && a.isSourceArtifact()) {
          n++;
        }
      }
      return n;
    }
    return children instanceof Artifact a && a.isSourceArtifact() ? 1 : 0;
  }

  public void onEvaluate(ActionLookupData key, Action action) {
    Node node = nodes.computeIfAbsent(key, k -> new Node());
    NestedSet<Artifact> inputs;
    double rank;
    synchronized (node) {
      if (node.inputs != null) {
        return;
      }
      inputs = action.getInputs();
      node.mnemonic = action.getMnemonic();
      node.sourceFiles = countSourceFiles(inputs);
      Artifact output = action.getPrimaryOutput();
      node.outputPath = output == null ? null : outputPath(output.getExecPathString());
      node.inputs = inputs;
      rank = rankOf(node);
    }
    push(inputs, rank);
  }

  private record Push(Object item, double rank) {}

  private void push(NestedSet<Artifact> inputs, double rank) {
    ArrayDeque<Push> work = new ArrayDeque<>();
    Set<ActionLookupData> active = new HashSet<>();
    work.push(new Push(inputs.getChildren(), rank));
    while (!work.isEmpty()) {
      Push next = work.pop();
      Object item = next.item();
      double r = next.rank();
      if (item instanceof ActionLookupData key) {
        active.remove(key);
        continue;
      }
      if (item instanceof Object[] children) {
        Double previous = pushedThrough.putIfAbsent(children, r);
        if (previous != null) {
          while (previous < r && !pushedThrough.replace(children, previous, r)) {
            previous = pushedThrough.get(children);
          }
          if (previous >= r) {
            continue;
          }
        }
        for (Object child : children) {
          work.push(new Push(child, r));
        }
      } else if (item instanceof Artifact.DerivedArtifact derived
          && derived.hasGeneratingActionKey()) {
        ActionLookupData key = derived.getGeneratingActionKey();
        // Leave action-cycle diagnostics to Skyframe instead of propagating an unbounded rank.
        if (active.contains(key)) {
          continue;
        }
        Node producer = nodes.computeIfAbsent(key, k -> new Node());
        NestedSet<Artifact> producerInputs;
        double producerRank;
        synchronized (producer) {
          double old = producer.downstream;
          if (r <= old + Math.max(MIN_ABSOLUTE_GAIN, old * MIN_RELATIVE_GAIN)) {
            continue;
          }
          producer.downstream = r;
          producerInputs = producer.inputs;
          producerRank = rankOf(producer);
        }
        generation.incrementAndGet();
        if (producerInputs != null) {
          active.add(key);
          work.push(new Push(key, 0));
          work.push(new Push(producerInputs.getChildren(), producerRank));
        }
      }
    }
  }

  @Nullable
  private Node nodeOf(ActionExecutionMetadata owner) {
    if (owner.getPrimaryOutput() instanceof Artifact.DerivedArtifact derived
        && derived.hasGeneratingActionKey()) {
      return nodes.get(derived.getGeneratingActionKey());
    }
    return null;
  }

  /** The rank of a local resource request; callers hold the ResourceManager lock. */
  public double rank(ActionExecutionMetadata owner) {
    Node node = nodeOf(owner);
    return node == null ? ownSeconds(owner.getMnemonic(), 0, null) : rankOf(node);
  }

  public long generation() {
    return generation.get();
  }

  public boolean isMeasured(ActionExecutionMetadata owner) {
    Node node = nodeOf(owner);
    return node != null
        && node.outputPath != null
        && measured.getIfPresent(node.outputPath) != null;
  }

  /** Callers hold the ResourceManager lock. */
  public void granted(int requestId, ActionExecutionMetadata owner) {
    granted.put(requestId, new Grant(owner.getMnemonic(), nodeOf(owner), clock.nanoTime()));
  }

  /** Callers hold the ResourceManager lock. */
  public void released(int requestId) {
    Grant grant = granted.remove(requestId);
    if (grant == null) {
      return;
    }
    double seconds = Math.max(MIN_SECONDS, (clock.nanoTime() - grant.startNanos()) / 1e9);
    Node node = grant.node();
    int sourceFiles = node == null ? 0 : node.sourceFiles;
    fits.asMap()
        .compute(
            grant.mnemonic(),
            (k, fit) -> (fit == null ? new Fit(0, 0, 0, 0, 0) : fit).add(sourceFiles, seconds));
    if (node != null && node.outputPath != null) {
      measured.put(node.outputPath, seconds);
    }
    generation.incrementAndGet();
  }
}
