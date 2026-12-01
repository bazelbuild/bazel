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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.skyframe.TransitiveClosureCounter.Counts;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.skyframe.GroupedDeps;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import org.junit.After;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link AnalysisGraphRecorder}. */
@RunWith(JUnit4.class)
public final class AnalysisGraphRecorderTest {
  private static final BuildConfigurationKey CONFIG_KEY =
      BuildConfigurationKey.create(BuildOptions.builder().build());

  private final AnalysisGraphRecorder recorder = new AnalysisGraphRecorder();

  @After
  public void finishRecording() {
    recorder.finishRecording();
  }

  @Test
  public void count_dependenciesRecordedFirst() throws Exception {
    ConfiguredTargetKey leaf = key("//pkg:leaf");
    ConfiguredTargetKey mid = key("//pkg:mid");
    ConfiguredTargetKey root = key("//pkg:root");
    recorder.record(leaf, 5, deps());
    recorder.record(mid, 2, deps(leaf));
    recorder.record(root, 1, deps(mid));

    assertThat(recorder.count(ImmutableList.of(root, mid, leaf), 1L << 20))
        .containsExactly(
            root, new Counts(3, 8),
            mid, new Counts(2, 7),
            leaf, new Counts(1, 5));
  }

  @Test
  public void count_dependenciesNeverRecordedAreDropped() throws Exception {
    ConfiguredTargetKey ghost = key("//pkg:ghost");
    ConfiguredTargetKey leaf = key("//pkg:leaf");
    ConfiguredTargetKey mid = key("//pkg:mid");
    ConfiguredTargetKey root = key("//pkg:root");
    // ghost, e.g. a dependency that failed, is never recorded.
    recorder.record(leaf, 5, deps());
    recorder.record(mid, 2, deps(ghost, leaf));
    recorder.record(root, 1, deps(mid));

    assertThat(recorder.count(ImmutableList.of(root, ghost), 1L << 20))
        .containsExactly(root, new Counts(3, 8));
  }

  @Test
  public void count_ignoresIrrelevantDepsAndDoesNotCountNonRuleNodes() throws Exception {
    ConfiguredTargetKey sourceFile =
        ConfiguredTargetKey.builder().setLabel(Label.parseCanonicalUnchecked("//pkg:a.cc")).build();
    ConfiguredTargetKey outputFile = key("//pkg:out");
    ConfiguredTargetKey generator = key("//pkg:gen");
    ConfiguredTargetKey root = key("//pkg:root");
    recorder.record(generator, 4, deps(sourceFile));
    recorder.record(outputFile, -1, deps(generator));
    recorder.record(root, 1, deps(outputFile, sourceFile));

    assertThat(recorder.count(ImmutableList.of(root), 1L << 20))
        .containsExactly(root, new Counts(2, 5));
  }

  @Test
  public void count_canOnlyBeCalledOnce() throws Exception {
    ConfiguredTargetKey root = key("//pkg:root");
    recorder.record(root, 1, deps());
    assertThat(recorder.count(ImmutableList.of(root), 1L << 20))
        .containsExactly(root, new Counts(1, 1));

    // The key map was released by the first call.
    assertThrows(
        IllegalStateException.class, () -> recorder.count(ImmutableList.of(root), 1L << 20));
  }

  @Test
  public void count_noRoots() throws Exception {
    ConfiguredTargetKey leaf = key("//pkg:leaf");
    recorder.record(leaf, 5, deps());

    assertThat(recorder.count(ImmutableList.of(), 1L << 20)).isEmpty();
    // Still releases the key map.
    assertThrows(
        IllegalStateException.class, () -> recorder.count(ImmutableList.of(leaf), 1L << 20));
  }

  @Test
  public void count_rootsNotRecorded() throws Exception {
    recorder.record(key("//pkg:leaf"), 5, deps());

    assertThat(recorder.count(ImmutableList.of(key("//pkg:ghost")), 1L << 20)).isEmpty();
  }

  @Test
  public void count_nodesRecordedAfterFinishingAreIgnored() throws Exception {
    ConfiguredTargetKey leaf = key("//pkg:leaf");
    ConfiguredTargetKey root = key("//pkg:root");
    recorder.record(leaf, 5, deps());
    recorder.finishRecording();
    recorder.record(root, 1, deps(leaf));

    assertThat(recorder.count(ImmutableList.of(root, leaf), 1L << 20))
        .containsExactly(leaf, new Counts(1, 5));
  }

  @Test
  public void count_manyRootsInSeveralPasses() throws Exception {
    // A chain where node i depends on node i - 1; every node is a root. A tiny mask budget forces
    // one pass per 64 roots.
    int n = 300;
    List<ConfiguredTargetKey> keys = new ArrayList<>();
    for (int i = 0; i < n; i++) {
      keys.add(key("//pkg:n" + i));
      recorder.record(keys.get(i), 1, i == 0 ? deps() : deps(keys.get(i - 1)));
    }

    ImmutableMap<SkyKey, Counts> counts = recorder.count(keys, /* maxMaskBytes= */ 1);

    assertThat(counts).hasSize(n);
    for (int i = 0; i < n; i++) {
      assertThat(counts.get(keys.get(i))).isEqualTo(new Counts(i + 1, i + 1));
    }
  }

  @Test
  public void count_nodeWithoutParentsThatIsNotARoot() throws Exception {
    // `top` (e.g. a top-level aspect) depends on `leaf`, but no root reaches `top`.
    ConfiguredTargetKey leaf = key("//pkg:leaf");
    ConfiguredTargetKey root = key("//pkg:root");
    ConfiguredTargetKey top = key("//pkg:top");
    recorder.record(leaf, 5, deps());
    recorder.record(root, 1, deps(leaf));
    recorder.record(top, 3, deps(leaf));

    assertThat(recorder.count(ImmutableList.of(root), 1L << 20))
        .containsExactly(root, new Counts(2, 6));
  }

  @Test
  public void count_longReferenceChains() throws Exception {
    // Every node depends on the same leaves plus its predecessor, so each record can reference its
    // predecessor's, which would make for chains much longer than the cap.
    List<ConfiguredTargetKey> leaves = new ArrayList<>();
    for (int i = 0; i < 20; i++) {
      leaves.add(key("//pkg:leaf" + i));
      recorder.record(leaves.get(i), 1, deps());
    }
    int n = 200;
    List<ConfiguredTargetKey> chain = new ArrayList<>();
    for (int i = 0; i < n; i++) {
      chain.add(key("//pkg:c" + i));
      List<SkyKey> nodeDeps = new ArrayList<>(leaves);
      if (i > 0) {
        nodeDeps.add(chain.get(i - 1));
      }
      recorder.record(chain.get(i), 2, deps(nodeDeps.toArray(new SkyKey[0])));
    }

    ImmutableMap<SkyKey, Counts> counts = recorder.count(chain, 1L << 20);

    for (int i = 0; i < n; i++) {
      assertThat(counts.get(chain.get(i))).isEqualTo(new Counts(20 + i + 1, 20 + 2L * (i + 1)));
    }
  }

  @Test
  public void count_randomDagRecordedConcurrently() throws Exception {
    // Larger than a block, recorded from several threads like Skyframe does: a node is recorded
    // once all of its dependencies have been, in an otherwise nondeterministic order.
    int n = 20_000;
    Random random = new Random(42);
    List<ConfiguredTargetKey> keys = new ArrayList<>(n);
    List<int[]> depLists = new ArrayList<>(n);
    List<List<Integer>> rdepLists = new ArrayList<>(n);
    int[] actions = new int[n];
    for (int i = 0; i < n; i++) {
      keys.add(key("//pkg:r" + i));
      rdepLists.add(new ArrayList<>());
      int degree = i == 0 ? 0 : random.nextInt(Math.min(i, 12) + 1);
      Set<Integer> depSet = new LinkedHashSet<>();
      for (int d = 0; d < degree; d++) {
        // Mostly nearby nodes, like real analysis graphs, sometimes far away ones.
        depSet.add(
            random.nextInt(4) == 0 ? random.nextInt(i) : i - 1 - random.nextInt(Math.min(i, 50)));
      }
      depLists.add(depSet.stream().mapToInt(Integer::intValue).toArray());
      for (int d : depLists.get(i)) {
        rdepLists.get(d).add(i);
      }
      actions[i] = random.nextInt(5) == 0 ? -1 : random.nextInt(10);
    }
    AtomicIntegerArray remainingDeps = new AtomicIntegerArray(n);
    LinkedBlockingQueue<Integer> ready = new LinkedBlockingQueue<>();
    for (int i = 0; i < n; i++) {
      remainingDeps.set(i, depLists.get(i).length);
      if (depLists.get(i).length == 0) {
        ready.add(i);
      }
    }
    AtomicInteger recorded = new AtomicInteger();
    ExecutorService executor = Executors.newFixedThreadPool(8);
    for (int t = 0; t < 8; t++) {
      executor.execute(() -> {
        while (recorded.get() < n) {
          Integer i;
          try {
            i = ready.poll(10, TimeUnit.MILLISECONDS);
          } catch (InterruptedException e) {
            throw new IllegalStateException(e);
          }
          if (i == null) {
            continue;
          }
          GroupedDeps groupedDeps = new GroupedDeps();
          for (int d : depLists.get(i)) {
            groupedDeps.appendSingleton(keys.get(d));
          }
          recorder.record(keys.get(i), actions[i], groupedDeps);
          recorded.incrementAndGet();
          for (int r : rdepLists.get(i)) {
            if (remainingDeps.decrementAndGet(r) == 0) {
              ready.add(r);
            }
          }
        }
      });
    }
    executor.shutdown();
    assertThat(executor.awaitTermination(1, TimeUnit.MINUTES)).isTrue();
    assertThat(recorded.get()).isEqualTo(n);

    List<ConfiguredTargetKey> roots = new ArrayList<>();
    for (int i = n - 1; i >= 0; i -= 97) {
      roots.add(keys.get(i));
    }
    ImmutableMap<SkyKey, Counts> counts = recorder.count(roots, 1L << 20);

    assertThat(counts).hasSize(roots.size());
    for (ConfiguredTargetKey root : roots) {
      assertThat(counts.get(root)).isEqualTo(expectedCounts(keys.indexOf(root), depLists, actions));
    }
  }

  private static Counts expectedCounts(int root, List<int[]> depLists, int[] actions) {
    boolean[] seen = new boolean[depLists.size()];
    Deque<Integer> stack = new ArrayDeque<>();
    stack.push(root);
    seen[root] = true;
    long nodes = 0;
    long actionCount = 0;
    while (!stack.isEmpty()) {
      int u = stack.pop();
      if (actions[u] >= 0) {
        nodes++;
        actionCount += actions[u];
      }
      for (int d : depLists.get(u)) {
        if (!seen[d]) {
          seen[d] = true;
          stack.push(d);
        }
      }
    }
    return new Counts(nodes, actionCount);
  }

  private static ConfiguredTargetKey key(String label) {
    return ConfiguredTargetKey.builder()
        .setLabel(Label.parseCanonicalUnchecked(label))
        .setConfigurationKey(CONFIG_KEY)
        .build();
  }

  private static GroupedDeps deps(SkyKey... keys) {
    GroupedDeps deps = new GroupedDeps();
    for (SkyKey key : keys) {
      deps.appendSingleton(key);
    }
    return deps;
  }
}
