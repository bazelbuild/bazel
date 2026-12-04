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
package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.Sets;
import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.TopLevelEntityAnalysisConcludedEvent;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link AnalysisOperationWatcher}. */
@RunWith(JUnit4.class)
public final class AnalysisOperationWatcherTest {

  private static final SkyFunctionName TEST_FUNCTION_NAME =
      SkyFunctionName.createHermetic("TEST_TOP_LEVEL");

  private record TestSkyKey(int id) implements SkyKey {
    @Override
    public SkyFunctionName functionName() {
      return TEST_FUNCTION_NAME;
    }
  }

  @Test
  public void concurrentEvents_invokesFinisherExactlyOnceAfterAllKeysConclude() throws Exception {
    int numKeys = 64;
    int numThreads = 8;
    for (int trial = 0; trial < 20; trial++) {
      Set<SkyKey> expectedKeys = Sets.newConcurrentHashSet();
      List<SkyKey> keys = new ArrayList<>(numKeys);
      for (int i = 0; i < numKeys; i++) {
        SkyKey key = new TestSkyKey(i);
        expectedKeys.add(key);
        keys.add(key);
      }

      EventBus eventBus = new EventBus();
      AtomicInteger finisherCalls = new AtomicInteger();
      AtomicInteger remainingAtCallback = new AtomicInteger(-1);
      try (AnalysisOperationWatcher unused =
          AnalysisOperationWatcher.createAndRegisterWithEventBus(
              expectedKeys,
              eventBus,
              () -> {
                finisherCalls.incrementAndGet();
                remainingAtCallback.set(expectedKeys.size());
              })) {
        ExecutorService pool = Executors.newFixedThreadPool(numThreads);
        CountDownLatch startGate = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        try {
          for (int t = 0; t < numThreads; t++) {
            int threadIdx = t;
            futures.add(
                pool.submit(
                    () -> {
                      startGate.await();
                      // Post assigned keys twice (simulating duplicate SkyFunction restarts) plus
                      // an unexpected key.
                      for (int i = threadIdx; i < numKeys; i += numThreads) {
                        eventBus.post(
                            TopLevelEntityAnalysisConcludedEvent.create(keys.get(i), true));
                        eventBus.post(
                            TopLevelEntityAnalysisConcludedEvent.create(keys.get(i), true));
                      }
                      eventBus.post(
                          TopLevelEntityAnalysisConcludedEvent.create(
                              new TestSkyKey(numKeys + threadIdx), true));
                      return null;
                    }));
          }
          startGate.countDown();
          for (Future<?> f : futures) {
            f.get(10, TimeUnit.SECONDS);
          }
        } finally {
          pool.shutdownNow();
        }
      }

      assertThat(finisherCalls.get()).isEqualTo(1);
      assertThat(remainingAtCallback.get()).isEqualTo(0);
    }
  }

  @Test
  public void duplicateAndUnexpectedEvents_ignoredBeforeAllExpectedKeysRemoved() {
    SkyKey key1 = new TestSkyKey(1);
    SkyKey key2 = new TestSkyKey(2);
    SkyKey unexpected = new TestSkyKey(99);
    Set<SkyKey> expectedKeys = Sets.newConcurrentHashSet();
    expectedKeys.add(key1);
    expectedKeys.add(key2);

    EventBus eventBus = new EventBus();
    AtomicInteger finisherCalls = new AtomicInteger();
    try (AnalysisOperationWatcher unused =
        AnalysisOperationWatcher.createAndRegisterWithEventBus(
            expectedKeys, eventBus, finisherCalls::incrementAndGet)) {
      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(unexpected, true));
      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(key1, true));
      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(key1, true));
      assertThat(finisherCalls.get()).isEqualTo(0);

      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(key2, true));
      assertThat(finisherCalls.get()).isEqualTo(1);

      // Additional events after completion must not re-fire the finisher.
      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(key2, true));
      assertThat(finisherCalls.get()).isEqualTo(1);
    }
  }

  @Test
  public void emptyExpectedKeys_neverInvokesFinisher() {
    EventBus eventBus = new EventBus();
    AtomicInteger finisherCalls = new AtomicInteger();
    try (AnalysisOperationWatcher unused =
        AnalysisOperationWatcher.createAndRegisterWithEventBus(
            Sets.newConcurrentHashSet(), eventBus, finisherCalls::incrementAndGet)) {
      eventBus.post(TopLevelEntityAnalysisConcludedEvent.create(new TestSkyKey(1), true));
      assertThat(finisherCalls.get()).isEqualTo(0);
    }
  }
}
