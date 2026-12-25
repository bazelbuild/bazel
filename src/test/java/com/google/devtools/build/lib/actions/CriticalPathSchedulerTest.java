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

import static com.google.common.truth.Truth.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.ResourceManager.ResourcePriority;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests rank propagation and local resource scheduling. */
@RunWith(JUnit4.class)
public final class CriticalPathSchedulerTest {
  private final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final ArtifactRoot outputRoot =
      ArtifactRoot.asDerivedRoot(
          fs.getPath("/exec"), RootType.OUTPUT, PathFragment.create("bazel-out/k8-fastbuild/bin"));
  private final ManualClock clock = new ManualClock();
  private final CriticalPathScheduler scheduler = new CriticalPathScheduler(clock);
  private int nextAction;

  private Action action(String name, NestedSet<Artifact> inputs) {
    ActionLookupData key =
        ActionLookupData.create(ActionsTestUtil.NULL_ARTIFACT_OWNER, nextAction++);
    DerivedArtifact output =
        DerivedArtifact.create(
            outputRoot, outputRoot.getExecPath().getRelative(name), key.getActionLookupKey());
    output.setGeneratingActionKey(key);
    Action action = mock(Action.class);
    when(action.getPrimaryOutput()).thenReturn(output);
    when(action.getInputs()).thenReturn(inputs);
    when(action.getMnemonic()).thenReturn(name);
    when(action.describe()).thenReturn(name);
    return action;
  }

  private Action action(String name, Action... producers) {
    NestedSetBuilder<Artifact> inputs = NestedSetBuilder.stableOrder();
    for (Action producer : producers) {
      inputs.add(producer.getPrimaryOutput());
    }
    return action(name, inputs.build());
  }

  private void evaluate(Action action) {
    scheduler.onEvaluate(
        ((DerivedArtifact) action.getPrimaryOutput()).getGeneratingActionKey(), action);
  }

  private void measure(Action action, int seconds) {
    evaluate(action);
    scheduler.granted(0, action);
    clock.advance(Duration.ofSeconds(seconds));
    scheduler.released(0);
  }

  @Test
  public void consumerFirst_propagatesLongestChain() {
    Action producer = action("producer");
    Action middle = action("middle", producer);
    Action consumer = action("consumer", middle);
    evaluate(consumer);
    evaluate(middle);
    evaluate(producer);
    assertThat(scheduler.rank(producer)).isEqualTo(3);
    assertThat(scheduler.rank(middle)).isEqualTo(2);
    assertThat(scheduler.rank(consumer)).isEqualTo(1);
  }

  @Test
  public void producerFirst_repropagatesHigherRank() {
    Action producer = action("producer");
    Action middle = action("middle", producer);
    Action consumer = action("consumer", middle);
    evaluate(producer);
    evaluate(middle);
    evaluate(consumer);
    assertThat(scheduler.rank(producer)).isEqualTo(3);
  }

  @Test
  public void sharedInputs_useLongestConsumerRatherThanSum() {
    Action producer = action("producer");
    Action shortConsumer = action("short", producer);
    Action longConsumer = action("long", producer);
    measure(longConsumer, 5);
    scheduler.reset();
    evaluate(shortConsumer);
    evaluate(longConsumer);
    evaluate(producer);
    assertThat(scheduler.rank(producer)).isEqualTo(6);
  }

  @Test
  public void sharedNestedSet_higherRankIsPropagatedAgain() {
    Action first = action("first");
    Action second = action("second");
    NestedSet<Artifact> shared =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(first.getPrimaryOutput())
            .add(second.getPrimaryOutput())
            .build();
    Action shortConsumer = action("short", shared);
    Action longConsumer = action("long", shared);
    measure(longConsumer, 7);
    scheduler.reset();
    evaluate(shortConsumer);
    evaluate(longConsumer);
    evaluate(first);
    evaluate(second);
    assertThat(scheduler.rank(first)).isEqualTo(8);
    assertThat(scheduler.rank(second)).isEqualTo(8);
  }

  @Test
  public void restartedEvaluation_doesNotCountConsumerTwice() {
    Action producer = action("producer");
    Action consumer = action("consumer", producer);
    evaluate(consumer);
    evaluate(consumer);
    evaluate(producer);
    assertThat(scheduler.rank(producer)).isEqualTo(2);
  }

  @Test
  public void reset_discardsGraphAndRetainsMeasuredDuration() {
    Action producer = action("producer");
    Action consumer = action("consumer", producer);
    measure(producer, 4);
    evaluate(consumer);
    assertThat(scheduler.rank(producer)).isEqualTo(5);
    scheduler.reset();
    evaluate(producer);
    assertThat(scheduler.rank(producer)).isEqualTo(4);
    assertThat(scheduler.isMeasured(producer)).isTrue();
  }

  @Test
  public void durationMeasurement_excludesTimeBeforeResourceGrant() {
    Action action = action("action");
    evaluate(action);
    clock.advance(Duration.ofSeconds(100));
    measure(action, 2);
    assertThat(scheduler.rank(action)).isEqualTo(2);
  }

  @Test
  public void unknownAction_usesMnemonicHistory() {
    Action measured = action("Compile");
    measure(measured, 3);
    Action unknown = action("Compile");
    assertThat(scheduler.rank(unknown)).isEqualTo(3);
    assertThat(scheduler.isMeasured(unknown)).isFalse();
  }

  @Test
  public void outputPath_normalizesConfigurationsAndSeparatesExecutionOutputs() {
    assertThat(CriticalPathScheduler.outputPath("bazel-out/k8-fastbuild/bin/foo"))
        .isEqualTo(CriticalPathScheduler.outputPath("bazel-out/k8-opt/bin/foo"));
    assertThat(CriticalPathScheduler.outputPath("bazel-out/k8-opt-exec-123/bin/foo"))
        .isNotEqualTo(CriticalPathScheduler.outputPath("bazel-out/k8-opt/bin/foo"));
    assertThat(CriticalPathScheduler.outputPath("other/foo")).isEqualTo("other/foo");
  }

  @Test
  public void sourceInputs_doNotCreateProducerNodes() {
    Artifact source =
        new Artifact.SourceArtifact(
            ArtifactRoot.asSourceRoot(Root.fromPath(fs.getPath("/exec"))),
            PathFragment.create("source.cc"),
            ArtifactOwner.NULL_OWNER);
    Action action =
        action(
            "Compile",
            NestedSetBuilder.create(
                com.google.devtools.build.lib.collect.nestedset.Order.STABLE_ORDER, source));
    evaluate(action);
    assertThat(scheduler.rank(action)).isEqualTo(1);
  }

  @Test
  public void concurrentConsumers_keepLargestRank() throws Exception {
    Action producer = action("producer");
    evaluate(producer);
    List<Action> consumers = new ArrayList<>();
    for (int i = 1; i <= 20; i++) {
      Action consumer = action("consumer" + i, producer);
      measure(consumer, i);
      consumers.add(consumer);
    }
    scheduler.reset();
    evaluate(producer);
    try (var executor = Executors.newFixedThreadPool(4)) {
      List<java.util.concurrent.Future<?>> futures = new ArrayList<>();
      for (Action consumer : consumers) {
        futures.add(executor.submit(() -> evaluate(consumer)));
      }
      for (var future : futures) {
        future.get(10, TimeUnit.SECONDS);
      }
    }
    assertThat(scheduler.rank(producer)).isEqualTo(21);
  }

  @Test
  public void mnemonicFit_predictsDurationFromDirectSourceInputs() {
    ArtifactRoot sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(fs.getPath("/exec")));
    Artifact firstSource =
        new Artifact.SourceArtifact(
            sourceRoot, PathFragment.create("first.cc"), ArtifactOwner.NULL_OWNER);
    Artifact secondSource =
        new Artifact.SourceArtifact(
            sourceRoot, PathFragment.create("second.cc"), ArtifactOwner.NULL_OWNER);
    for (int i = 0; i < 10; i++) {
      Action small = action("small" + i);
      when(small.getMnemonic()).thenReturn("Compile");
      measure(small, 2);
      Action large =
          action(
              "large" + i,
              NestedSetBuilder.<Artifact>stableOrder().add(firstSource).add(secondSource).build());
      when(large.getMnemonic()).thenReturn("Compile");
      measure(large, 6);
    }
    Action prediction =
        action("prediction", NestedSetBuilder.<Artifact>stableOrder().add(firstSource).build());
    when(prediction.getMnemonic()).thenReturn("Compile");
    evaluate(prediction);
    assertThat(scheduler.rank(prediction)).isWithin(0.000001).of(4);
  }

  @Test
  public void zeroDurationMeasurement_keepsRankPositive() {
    Action action = action("instant");
    measure(action, 0);
    assertThat(scheduler.rank(action)).isGreaterThan(0.0);
  }

  @Test(timeout = 10000)
  public void actionCycle_doesNotLoopDuringRankPropagation() {
    Action first = action("first");
    Action second = action("second", first);
    NestedSet<Artifact> cycleInputs =
        NestedSetBuilder.<Artifact>stableOrder().add(second.getPrimaryOutput()).build();
    when(first.getInputs()).thenReturn(cycleInputs);
    evaluate(first);
    evaluate(second);
    assertThat(Double.isFinite(scheduler.rank(first))).isTrue();
    assertThat(Double.isFinite(scheduler.rank(second))).isTrue();
  }

  @Test
  public void diamond_propagatesLongestPathRegardlessOfInputOrder() {
    Action root = action("root");
    Action producer = action("producer", root);
    Action middle = action("middle", producer);
    Action consumer = action("consumer", middle);
    evaluate(root);
    evaluate(producer);
    evaluate(middle);
    evaluate(consumer);
    Action joined = action("joined", consumer, producer);
    evaluate(joined);
    assertThat(scheduler.rank(root)).isEqualTo(5);
  }

  private final class Request implements AutoCloseable {
    final CountDownLatch acquired = new CountDownLatch(1);
    final CountDownLatch finish = new CountDownLatch(1);
    final TestThread thread;

    Request(ResourceManager manager, Action action, double cpu, List<String> order) {
      thread =
          new TestThread(
              () -> {
                try (var handle =
                    manager.acquireResources(
                        action, ResourceSet.create(1, cpu, 0), ResourcePriority.LOCAL)) {
                  order.add(action.getMnemonic());
                  acquired.countDown();
                  finish.await();
                }
              });
      thread.start();
    }

    void awaitAcquired() throws Exception {
      assertThat(acquired.await(10, TimeUnit.SECONDS)).isTrue();
    }

    @Override
    public void close() throws Exception {
      finish.countDown();
      thread.joinAndAssertState(10000);
    }
  }

  private ResourceManager manager(boolean enabled, double cpu) {
    ResourceManager manager = new ResourceManager(scheduler);
    manager.setCriticalPathScheduling(enabled);
    manager.setAvailableResources(ResourceSet.create(1000, cpu, 10));
    return manager;
  }

  private static void awaitQueued(ResourceManager manager, int count) {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
    while (manager.getWaitCount() != count && System.nanoTime() < deadline) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(count);
  }

  @Test
  public void disabled_newSmallRequestsCanRepeatedlyBypassWideRequest() throws Exception {
    ResourceManager manager = manager(false, 4);
    List<String> order = Collections.synchronizedList(new ArrayList<>());
    List<Request> running = new ArrayList<>();
    try {
      for (int i = 0; i < 3; i++) {
        Request request = new Request(manager, action("initial" + i), 1, order);
        running.add(request);
        request.awaitAcquired();
      }
      try (Request wide = new Request(manager, action("wide"), 4, order)) {
        awaitQueued(manager, 1);
        for (int i = 0; i < 10; i++) {
          running.removeFirst().close();
          Request replacement = new Request(manager, action("replacement" + i), 1, order);
          running.add(replacement);
          replacement.awaitAcquired();
          assertThat(wide.acquired.getCount()).isEqualTo(1);
        }
        for (Request request : running) {
          request.close();
        }
        running.clear();
        wide.awaitAcquired();
      }
    } finally {
      for (Request request : running) {
        request.close();
      }
    }
    assertThat(order.getLast()).isEqualTo("wide");
  }

  @Test
  public void enabled_measuredWideRequestReservesCpuAgainstNewRequests() throws Exception {
    ResourceManager manager = manager(true, 4);
    Action wideAction = action("wide");
    measure(wideAction, 10);
    List<String> order = Collections.synchronizedList(new ArrayList<>());
    try (Request first = new Request(manager, action("first"), 1, order)) {
      first.awaitAcquired();
      try (Request second = new Request(manager, action("second"), 1, order)) {
        second.awaitAcquired();
        try (Request third = new Request(manager, action("third"), 1, order)) {
          third.awaitAcquired();
          try (Request wide = new Request(manager, wideAction, 4, order)) {
            awaitQueued(manager, 1);
            first.close();
            try (Request replacement = new Request(manager, action("replacement"), 1, order)) {
              awaitQueued(manager, 2);
              assertThat(replacement.acquired.getCount()).isEqualTo(1);
              second.close();
              wide.awaitAcquired();
              assertThat(replacement.acquired.getCount()).isEqualTo(1);
              wide.close();
              replacement.awaitAcquired();
            }
          }
        }
      }
    }
    assertThat(order).containsExactly("first", "second", "third", "wide", "replacement").inOrder();
  }

  @Test
  public void enabled_longerDownstreamChainGetsResourcesFirst() throws Exception {
    ResourceManager manager = manager(true, 1);
    Action shortAction = action("short");
    Action producer = action("producer");
    Action consumer = action("consumer", producer);
    evaluate(shortAction);
    evaluate(producer);
    List<String> order = Collections.synchronizedList(new ArrayList<>());
    try (Request blocker = new Request(manager, action("blocker"), 1, order)) {
      blocker.awaitAcquired();
      try (Request first = new Request(manager, shortAction, 1, order)) {
        awaitQueued(manager, 1);
        try (Request second = new Request(manager, producer, 1, order)) {
          awaitQueued(manager, 2);
          evaluate(consumer);
          blocker.close();
          second.awaitAcquired();
          assertThat(first.acquired.getCount()).isEqualTo(1);
          second.close();
          first.awaitAcquired();
        }
      }
    }
    assertThat(order).containsExactly("blocker", "producer", "short").inOrder();
  }

  @Test
  public void enabled_equalRanksPreferWiderCpuRequest() throws Exception {
    ResourceManager manager = manager(true, 4);
    List<String> order = Collections.synchronizedList(new ArrayList<>());
    try (Request blocker = new Request(manager, action("blocker"), 4, order)) {
      blocker.awaitAcquired();
      try (Request small = new Request(manager, action("small"), 1, order)) {
        awaitQueued(manager, 1);
        try (Request wide = new Request(manager, action("wide"), 4, order)) {
          awaitQueued(manager, 2);
          blocker.close();
          wide.awaitAcquired();
          assertThat(small.acquired.getCount()).isEqualTo(1);
          wide.close();
          small.awaitAcquired();
        }
      }
    }
    assertThat(order).containsExactly("blocker", "wide", "small").inOrder();
  }

  @Test
  public void enabled_cancelledRequestDoesNotReserveCpu() throws Exception {
    ResourceManager manager = manager(true, 4);
    List<String> order = Collections.synchronizedList(new ArrayList<>());
    Action wideAction = action("wide");
    measure(wideAction, 10);
    try (Request blocker = new Request(manager, action("blocker"), 3, order)) {
      blocker.awaitAcquired();
      TestThread cancelled =
          new TestThread(
              () -> {
                org.junit.Assert.assertThrows(
                    InterruptedException.class,
                    () ->
                        manager.acquireResources(
                            wideAction, ResourceSet.create(1, 4, 0), ResourcePriority.LOCAL));
              });
      cancelled.start();
      awaitQueued(manager, 1);
      cancelled.interrupt();
      cancelled.joinAndAssertState(10000);
      try (Request small = new Request(manager, action("small"), 1, order)) {
        small.awaitAcquired();
      }
    }
    assertThat(manager.getWaitCount()).isEqualTo(0);
  }
}
