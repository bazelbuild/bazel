// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.profiler;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.profiler.MemoryProfiler.MemoryProfileStableHeapParameters;
import com.google.devtools.build.lib.profiler.MemoryProfiler.Sleeper;
import com.google.devtools.build.lib.skymetal.SkymetalMemory;
import com.google.devtools.build.lib.skymetal.TrackingAllocatorTestUtils;
import com.google.devtools.common.options.OptionsParsingException;
import java.io.ByteArrayOutputStream;
import java.lang.management.MemoryMXBean;
import java.lang.management.MemoryUsage;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Pattern;
import org.junit.After;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.Mockito;

/** Tests for {@link MemoryProfiler}. */
@RunWith(JUnit4.class)
public class MemoryProfilerTest {

  // Match something that's guaranteed to be in the heap histogram. The actual FillerArray class
  // varies by JDK version, and it's an error if nothing matches.
  private static final Pattern FILLER_PATTERN = Pattern.compile("java\\.lang\\.Class");

  @After
  public void tearDown() {
    MemoryProfiler.instance().stop();
  }

  @Test
  public void profilerDoesOneGcAndNoSleepNormally() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    MemoryMXBean bean = Mockito.mock(MemoryMXBean.class);
    MemoryUsage heapUsage = new MemoryUsage(0, 0, 0, 0);
    MemoryUsage nonHeapUsage = new MemoryUsage(5, 5, 5, 5);
    when(bean.getHeapMemoryUsage()).thenReturn(heapUsage);
    when(bean.getNonHeapMemoryUsage()).thenReturn(nonHeapUsage);
    RecordingSleeper sleeper = new RecordingSleeper();
    MemoryProfiler.HeapAndNonHeap result =
        profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.ANALYZE, bean, sleeper);
    assertThat(result.heap()).isSameInstanceAs(heapUsage);
    assertThat(result.nonHeap()).isSameInstanceAs(nonHeapUsage);
    assertThat(sleeper.sleeps).isEmpty();
    verify(bean, times(1)).gc();
    profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.FINISH, bean, sleeper);
    verify(bean, times(2)).gc();
    assertThat(sleeper.sleeps).isEmpty();
  }

  @Test
  public void profilerDoesOneGcAndNoSleepExceptInFinish() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("3,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    MemoryMXBean bean = Mockito.mock(MemoryMXBean.class);
    MemoryUsage emptyHeap = new MemoryUsage(0, 0, 0, 0);
    MemoryUsage emptyNonHeap = new MemoryUsage(0, 0, 0, 0);
    when(bean.getHeapMemoryUsage()).thenReturn(emptyHeap);
    when(bean.getNonHeapMemoryUsage()).thenReturn(emptyNonHeap);
    RecordingSleeper sleeper = new RecordingSleeper();
    MemoryProfiler.HeapAndNonHeap result =
        profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.ANALYZE, bean, sleeper);
    assertThat(result.heap()).isSameInstanceAs(emptyHeap);
    assertThat(result.nonHeap()).isSameInstanceAs(emptyNonHeap);
    assertThat(sleeper.sleeps).isEmpty();
    verify(bean, times(1)).gc();
    verify(bean, times(1)).getHeapMemoryUsage();
    verify(bean, times(1)).getNonHeapMemoryUsage();
    MemoryUsage heapUsage = new MemoryUsage(0, 1, 2, 2);
    when(bean.getHeapMemoryUsage())
        .thenReturn(new MemoryUsage(5, 5, 5, 5), heapUsage, new MemoryUsage(10, 1, 10, 10));
    MemoryUsage nonHeapUsage = new MemoryUsage(2, 2, 2, 2);
    when(bean.getNonHeapMemoryUsage())
        .thenReturn(new MemoryUsage(1, 1, 1, 1), nonHeapUsage, new MemoryUsage(2, 2, 2, 2));
    result = profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.FINISH, bean, sleeper);
    assertThat(result.heap()).isSameInstanceAs(heapUsage);
    assertThat(result.nonHeap()).isSameInstanceAs(nonHeapUsage);
    assertThat(sleeper.sleeps)
        .containsExactly(Duration.ofSeconds(10), Duration.ofSeconds(10))
        .inOrder();
    verify(bean, times(4)).gc();
    verify(bean, times(4)).getHeapMemoryUsage();
    // Avoid call when heap usage is not minimal.
    verify(bean, times(3)).getNonHeapMemoryUsage();
  }

  @Test
  public void profilerHasMultiplePairs() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("2,1,3,4,5,6"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    MemoryMXBean bean = Mockito.mock(MemoryMXBean.class);

    MemoryUsage heapUsage = new MemoryUsage(0, 0, 0, 0);
    MemoryUsage nonHeapUsage = new MemoryUsage(5, 5, 5, 5);
    when(bean.getHeapMemoryUsage()).thenReturn(heapUsage);
    when(bean.getNonHeapMemoryUsage()).thenReturn(nonHeapUsage);

    RecordingSleeper sleeper = new RecordingSleeper();
    MemoryProfiler.HeapAndNonHeap result =
        profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.ANALYZE, bean, sleeper);
    assertThat(result.heap()).isSameInstanceAs(heapUsage);
    assertThat(result.nonHeap()).isSameInstanceAs(nonHeapUsage);
    assertThat(sleeper.sleeps).isEmpty();

    verify(bean, times(1)).gc();
    profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.FINISH, bean, sleeper);
    // 1 for call to ANALYZE + spec'd runs
    verify(bean, times(1 + 2 + 3 + 5)).gc();

    assertThat(sleeper.sleeps)
        .containsExactly(
            Duration.ofSeconds(1), // 2 * 1s, but we skip the first sleep
            Duration.ofSeconds(4), // 3 * 4s
            Duration.ofSeconds(4),
            Duration.ofSeconds(4),
            Duration.ofSeconds(6), // 5 * 6s
            Duration.ofSeconds(6),
            Duration.ofSeconds(6),
            Duration.ofSeconds(6),
            Duration.ofSeconds(6))
        .inOrder();
  }

  @Test
  public void profilerHasBadInputOddValues() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    OptionsParsingException e =
        assertThrows(
            OptionsParsingException.class,
            () ->
                profiler.setStableMemoryParameters(
                    new MemoryProfileStableHeapParameters.Converter().convert("1,10,7"),
                    FILLER_PATTERN));
    assertThat(e)
        .hasMessageThat()
        .contains("Expected even number of comma-separated integer values");
  }

  @Test
  public void profilerHasBadInputNotInts() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    OptionsParsingException e =
        assertThrows(
            OptionsParsingException.class,
            () ->
                profiler.setStableMemoryParameters(
                    new MemoryProfileStableHeapParameters.Converter()
                        .convert("1,10,74,22,horse,goat"),
                    FILLER_PATTERN));
    assertThat(e)
        .hasMessageThat()
        .contains(
            "Expected even number of comma-separated integer values, could not parse integer in"
                + " list");
  }

  @Test
  public void markPhase_awaitsQuiescenceAtFinish() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    AtomicBoolean awaitCalled = new AtomicBoolean(false);
    profiler.setQuiescenceAwaiter(() -> awaitCalled.set(true));

    profiler.markPhase(ProfilePhase.ANALYZE);
    assertThat(awaitCalled.get()).isFalse();

    profiler.markPhase(ProfilePhase.FINISH);
    assertThat(awaitCalled.get()).isTrue();
  }

  @Test
  public void markPhase_quiescenceAwaiterResetOnStop() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    AtomicBoolean awaitCalled = new AtomicBoolean(false);
    profiler.setQuiescenceAwaiter(() -> awaitCalled.set(true));
    profiler.stop();

    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());
    profiler.markPhase(ProfilePhase.FINISH);
    assertThat(awaitCalled.get()).isFalse();
  }

  @Test
  public void markPhase_recordsRustHeapPerPhaseAndAtFinish() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    profiler.start(out);

    long baseline = SkymetalMemory.getUsedBytes();
    try (var initAlloc = TrackingAllocatorTestUtils.allocate(32_768)) {
      profiler.markPhase(ProfilePhase.ANALYZE);
      assertThat(profiler.getRustHeapUsedMemoryAtFinish()).isEqualTo(0L);

      long expectedAfterInit = baseline + initAlloc.size();
      try (var finishAlloc = TrackingAllocatorTestUtils.allocate(65_536)) {
        profiler.markPhase(ProfilePhase.FINISH);

        long expectedAtFinish = expectedAfterInit + finishAlloc.size();
        assertThat(profiler.getRustHeapUsedMemoryAtFinish()).isEqualTo(expectedAtFinish);
        assertThat(out.toString(UTF_8).lines().toList())
            .containsAtLeast(
                ProfilePhase.INIT.description + ":rust-heap:used:" + expectedAfterInit,
                ProfilePhase.ANALYZE.description + ":rust-heap:used:" + expectedAtFinish)
            .inOrder();
      }
    }

    profiler.stop();
    assertThat(profiler.getRustHeapUsedMemoryAtFinish()).isEqualTo(0L);
  }

  @Test
  public void start_resetsRustHeapUsedMemoryAtFinish() throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("1,10"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());

    long baseline = SkymetalMemory.getUsedBytes();
    try (var alloc = TrackingAllocatorTestUtils.allocate(65_536)) {
      profiler.markPhase(ProfilePhase.FINISH);
      assertThat(profiler.getRustHeapUsedMemoryAtFinish()).isEqualTo(baseline + alloc.size());
    }

    profiler.start(ByteStreams.nullOutputStream());
    assertThat(profiler.getRustHeapUsedMemoryAtFinish()).isEqualTo(0L);
  }

  @Test
  public void prepareBeanAndGetLocalMinUsage_usesPostGcHeapSamplerWithoutExtraGc()
      throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("3,5"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());

    MemoryMXBean bean = Mockito.mock(MemoryMXBean.class);
    // Deliberately make raw MemoryMXBean used bytes disagree with same-GC filler-adjusted bytes:
    // cycle 0: raw=100, adj=90; cycle 1: raw=150, adj=70 (true min); cycle 2: raw=110, adj=80.
    when(bean.getHeapMemoryUsage())
        .thenReturn(
            new MemoryUsage(10, 100, 200, 300),
            new MemoryUsage(10, 150, 200, 300),
            new MemoryUsage(10, 110, 200, 300));
    MemoryUsage expectedNonHeap = new MemoryUsage(2, 2, 2, 2);
    when(bean.getNonHeapMemoryUsage())
        .thenReturn(new MemoryUsage(1, 1, 1, 1), expectedNonHeap, new MemoryUsage(3, 3, 3, 3));

    long[] usedSamples = {90L, 70L, 80L};
    int[] calls = {0};
    RecordingSleeper sleeper = new RecordingSleeper();

    MemoryProfiler.HeapAndNonHeap result =
        profiler.prepareBeanAndGetLocalMinUsage(
            ProfilePhase.FINISH, bean, sleeper, () -> usedSamples[calls[0]++]);

    assertThat(calls[0]).isEqualTo(3);
    assertThat(result.heap().getUsed()).isEqualTo(70L);
    assertThat(result.nonHeap()).isSameInstanceAs(expectedNonHeap);
    verify(bean, times(0)).gc();
    assertThat(sleeper.sleeps)
        .containsExactly(Duration.ofSeconds(5), Duration.ofSeconds(5))
        .inOrder();
  }

  @Test
  public void prepareBeanAndGetLocalMinUsage_fallsBackToBeanGcWhenPostGcHeapSamplerFails()
      throws Exception {
    MemoryProfiler profiler = MemoryProfiler.instance();
    profiler.setStableMemoryParameters(
        new MemoryProfileStableHeapParameters.Converter().convert("2,1"), FILLER_PATTERN);
    profiler.start(ByteStreams.nullOutputStream());

    MemoryMXBean bean = Mockito.mock(MemoryMXBean.class);
    MemoryUsage first = new MemoryUsage(0, 200, 500, 500);
    MemoryUsage second = new MemoryUsage(0, 120, 500, 500);
    when(bean.getHeapMemoryUsage()).thenReturn(first, second);
    when(bean.getNonHeapMemoryUsage()).thenReturn(new MemoryUsage(0, 10, 10, 10));
    RecordingSleeper sleeper = new RecordingSleeper();

    MemoryProfiler.HeapAndNonHeap result =
        profiler.prepareBeanAndGetLocalMinUsage(ProfilePhase.FINISH, bean, sleeper, () -> -1L);

    assertThat(result.heap()).isSameInstanceAs(second);
    verify(bean, times(2)).gc();
  }

  private static class RecordingSleeper implements Sleeper {
    private final List<Duration> sleeps = new ArrayList<>();

    @Override
    public void sleep(Duration duration) {
      sleeps.add(duration);
    }
  }
}
