// Copyright 2020 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.worker.WorkerTestUtils.createWorkerKey;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.metrics.CgroupsInfoCollector;
import com.google.devtools.build.lib.metrics.PsInfoCollector;
import com.google.devtools.build.lib.metrics.ResourceSnapshot;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.devtools.build.lib.worker.WorkerTestUtils.FakeSubprocess;
import com.google.devtools.common.options.Options;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CountDownLatch;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests WorkerPool. */
@RunWith(JUnit4.class)
public class WorkerPoolTest {

  public static final FileSystem fileSystem =
      new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256);

  private int workerIds = 1;

  private WorkerPool workerPool;
  private WorkerFactory factoryMock;

  private static final WorkerOptions options = Options.getDefaults(WorkerOptions.class);

  private static class TestWorker extends SingleplexWorker {
    TestWorker(
        WorkerKey workerKey, int workerId, Path workDir, Path logFile, WorkerOptions options) {
      super(workerKey, workerId, workDir, logFile, options, null);
    }
  }

  @Before
  public void setUp() throws Exception {
    factoryMock = spy(new WorkerFactory(fileSystem.getPath("/outputbase/bazel-workers"), options));
    workerPool =
        new WorkerPoolImpl(
            factoryMock,
            new WorkerPoolConfig(
                /* workerMaxInstances= */ ImmutableList.of(Maps.immutableEntry("mnem", 2)),
                /* workerMaxMultiplexInstances= */ ImmutableList.of(
                    Maps.immutableEntry("mnem", 2))));
    doAnswer(
            arg ->
                new TestWorker(
                    arg.getArgument(0),
                    workerIds++,
                    fileSystem.getPath("/workDir"),
                    fileSystem.getPath("/logDir"),
                    options))
        .when(factoryMock)
        .create(any());
    doAnswer(
            args -> {
              Worker worker = args.getArgument(1);
              return worker.getStatus().isValid();
            })
        .when(factoryMock)
        .validateWorker(any(), any());
    doAnswer(
            args -> {
              Worker worker = args.getArgument(1);
              worker.destroy();
              return null;
            })
        .when(factoryMock)
        .destroyWorker(any(), any());
  }

  @After
  public void tearDown() {
    WorkerMultiplexerManager.resetForTesting();
  }

  @Test
  public void testBorrow_createsWhenNeeded() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    assertThat(worker1.getWorkerId()).isEqualTo(1);
    assertThat(worker2.getWorkerId()).isEqualTo(2);
    verify(factoryMock, times(2)).create(workerKey);
  }

  @Test
  public void testBorrow_reusesWhenPossible() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    workerPool.returnWorker(workerKey, worker1);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    assertThat(worker1).isSameInstanceAs(worker2);
    verify(factoryMock).create(workerKey);
  }

  @Test
  public void testBorrow_nonSpecifiedKey() throws Exception {
    WorkerKey workerKey1 = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey1);
    Worker worker1a = workerPool.borrowWorker(workerKey1);
    assertThat(worker1.getWorkerId()).isEqualTo(1);
    assertThat(worker1a.getWorkerId()).isEqualTo(2);
    WorkerKey workerKey2 = createWorkerKey(fileSystem, "other", false);
    Worker worker2 = workerPool.borrowWorker(workerKey2);
    assertThat(worker2.getWorkerId()).isEqualTo(3);
    verify(factoryMock, times(2)).create(workerKey1);
    verify(factoryMock).create(workerKey2);
  }

  @Test
  public void testBorrow_pooledByKey() throws Exception {
    WorkerKey workerKey1 = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey1);
    Worker worker1a = workerPool.borrowWorker(workerKey1);
    assertThat(worker1.getWorkerId()).isEqualTo(1);
    assertThat(worker1a.getWorkerId()).isEqualTo(2);
    WorkerKey workerKey2 = createWorkerKey(fileSystem, "mnem", false, "arg1");
    Worker worker2 = workerPool.borrowWorker(workerKey2);
    assertThat(worker2.getWorkerId()).isEqualTo(3);
    verify(factoryMock, times(2)).create(workerKey1);
    verify(factoryMock).create(workerKey2);
  }

  @Test
  public void testBorrow_separateMultiplexWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    assertThat(worker1.getWorkerId()).isEqualTo(1);
    workerPool.returnWorker(workerKey, worker1);

    WorkerKey multiplexKey = createWorkerKey(fileSystem, "mnem", true);
    Worker multiplexWorker1 = workerPool.borrowWorker(multiplexKey);
    Worker multiplexWorker2 = workerPool.borrowWorker(multiplexKey);
    Worker worker1a = workerPool.borrowWorker(workerKey);

    assertThat(multiplexWorker1.getWorkerId()).isEqualTo(2);
    assertThat(multiplexWorker2.getWorkerId()).isEqualTo(3);
    assertThat(worker1a.getWorkerId()).isEqualTo(1);

    verify(factoryMock).create(workerKey);
    verify(factoryMock, times(2)).create(multiplexKey);
  }

  @Test
  public void testBorrow_doomedWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);

    worker1.getStatus().maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_MEMORY_PRESSURE);

    assertThat(worker1.getStatus().isKilled()).isFalse();
    assertThat(worker2.getStatus().isKilled()).isFalse();

    workerPool.returnWorker(workerKey, worker1);

    assertThat(worker1.getStatus().isKilled()).isTrue();
    assertThat(worker2.getStatus().isKilled()).isFalse();
  }

  @Test
  public void testBorrow_blocksWhenUnavailable() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker unused1 = workerPool.borrowWorker(workerKey);
    Worker unused2 = workerPool.borrowWorker(workerKey);
    TestThread blockedBorrowThread =
        new TestThread(
            () -> {
              Worker unused = workerPool.borrowWorker(workerKey);
            });
    blockedBorrowThread.start();

    AssertionError e =
        assertThrows(AssertionError.class, () -> blockedBorrowThread.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(2);
  }

  @Test
  public void testBorrow_blockedThread_getsReturnedWorker() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker unused2 = workerPool.borrowWorker(workerKey);
    TestThread blockedBorrowThread =
        new TestThread(
            () -> {
              // This blocks until worker1 returns its object.
              Worker worker = workerPool.borrowWorker(workerKey);
              assertThat(worker).isSameInstanceAs(worker1);
            });
    blockedBorrowThread.start();

    // We want to 3rd borrow to be blocked for some time.
    Thread.sleep(500);
    workerPool.returnWorker(worker1.getWorkerKey(), worker1);

    blockedBorrowThread.joinAndAssertState(10000);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(2);
  }

  @Test
  public void testBorrow_blockedThread_createsWorkerWhenInvalidated() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker unused2 = workerPool.borrowWorker(workerKey);
    TestThread blockedBorrowThread =
        new TestThread(
            () -> {
              Worker worker = workerPool.borrowWorker(workerKey);
              // Create a new worker instead.
              assertThat(worker.getWorkerId()).isEqualTo(3);
            });
    blockedBorrowThread.start();

    // We want to 3rd borrow to be blocked for some time.
    Thread.sleep(500);
    workerPool.invalidateWorker(worker1);

    blockedBorrowThread.joinAndAssertState(10000);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(2);
  }

  @Test
  public void testBorrow_blockedThread_remainsBlockedWhenInvalidatedAndShrunk() throws Exception {
    assumeTrue(workerPool instanceof WorkerPoolImpl);
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker unused2 = workerPool.borrowWorker(workerKey);
    TestThread blockedBorrowThread =
        new TestThread(
            () -> {
              Worker unused = workerPool.borrowWorker(workerKey);
            });
    blockedBorrowThread.start();

    // There's no need to wait here as it doesn't matter whether #invalidateObject gets called
    // before or after the 3rd #borrowObject, the pool would not have the quota and borrowing will
    // still get blocked.
    worker1.getStatus().maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_MEMORY_PRESSURE);
    workerPool.invalidateWorker(worker1);

    AssertionError e =
        assertThrows(AssertionError.class, () -> blockedBorrowThread.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(1);
  }

  @Test
  public void testEvict_evictsIdleWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    workerPool.returnWorker(workerKey, worker1);
    workerPool.returnWorker(workerKey, worker2);
    ImmutableSet<Integer> evicted =
        workerPool.evictWorkers(ImmutableSet.of(worker1.getWorkerId(), worker2.getWorkerId()));
    assertThat(evicted).containsExactly(worker1.getWorkerId(), worker2.getWorkerId());
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
  }

  @Test
  public void testEvict_doesNotEvictActiveWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    workerPool.returnWorker(workerKey, worker1);
    ImmutableSet<Integer> evicted =
        workerPool.evictWorkers(ImmutableSet.of(worker1.getWorkerId(), worker2.getWorkerId()));
    // Worker2 does not get evicted because it is still active.
    assertThat(evicted).containsExactly(worker1.getWorkerId());
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(1);
  }

  @Test
  public void testGetIdleWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);

    assertThat(workerPool.getIdleWorkers()).isEmpty();
    workerPool.returnWorker(workerKey, worker1);
    workerPool.returnWorker(workerKey, worker2);

    assertThat(workerPool.getIdleWorkers())
        .containsExactly(worker1.getWorkerId(), worker2.getWorkerId());
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
  }

  @Test
  public void testShrinkingPool_doesNotShrinkBelowOneWorker() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(2);

    Worker worker1 = workerPool.borrowWorker(workerKey);
    // Shrink the worker pool by 1.
    worker1.getStatus().maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_MEMORY_PRESSURE);
    workerPool.returnWorker(workerKey, worker1);
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(1);

    Worker worker2 = workerPool.borrowWorker(workerKey);
    // Attempt to shrink the pool again.
    worker2.getStatus().maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_MEMORY_PRESSURE);
    workerPool.returnWorker(workerKey, worker2);
    // It should not be shrunk below 1.
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(1);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
  }

  @Test
  public void testGetNumActive() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(2);
    workerPool.returnWorker(workerKey, worker1);
    workerPool.returnWorker(workerKey, worker2);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
  }

  @Test
  public void testReset_removesPreviouslyShrunkValues() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(2);

    Worker worker1 = workerPool.borrowWorker(workerKey);
    // Shrink the worker pool by 1.
    worker1.getStatus().maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_MEMORY_PRESSURE);
    workerPool.returnWorker(workerKey, worker1);
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(1);

    workerPool.reset();
    assertThat(workerPool.getMaxTotalPerKey(workerKey)).isEqualTo(2);
  }

  @Test
  public void testClose_destroysWorkers() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = workerPool.borrowWorker(workerKey);
    Worker worker2 = workerPool.borrowWorker(workerKey);
    workerPool.returnWorker(workerKey, worker1);
    workerPool.returnWorker(workerKey, worker2);
    workerPool.close();
    verify(factoryMock).destroyWorker(workerKey, worker1);
    verify(factoryMock).destroyWorker(workerKey, worker2);
  }

  private static class ProcessWithId extends FakeSubprocess {
    private final long processId;

    ProcessWithId(long processId) throws IOException {
      super(new PipedInputStream(new PipedOutputStream()));
      this.processId = processId;
    }

    @Override
    public long getProcessId() {
      return processId;
    }
  }

  private final ManualClock clock = new ManualClock();
  private final Map<Long, Integer> processMemoryKb = new HashMap<>();
  private final PsInfoCollector psInfoCollector = mock(PsInfoCollector.class);
  private WorkerProcessMetricsCollector metricsCollector;

  private void useMeasuredWorkers() throws Exception {
    metricsCollector =
        spy(
            new WorkerProcessMetricsCollector(psInfoCollector, mock(CgroupsInfoCollector.class)));
    metricsCollector.setClock(clock);
    doAnswer(
            args ->
                ResourceSnapshot.create(ImmutableMap.copyOf(processMemoryKb), clock.now()))
        .when(metricsCollector)
        .collectResourceUsage();
    workerPool =
        new WorkerPoolImpl(
            factoryMock,
            new WorkerPoolConfig(
                /* workerMaxInstances= */ ImmutableList.of(Maps.immutableEntry("mnem", 2)),
                /* workerMaxMultiplexInstances= */ ImmutableList.of(
                    Maps.immutableEntry("mnem", 2))),
            metricsCollector);
    doAnswer(args -> createWorkerWithProcess(args.getArgument(0))).when(factoryMock).create(any());
  }

  private Worker createWorkerWithProcess(WorkerKey key) throws Exception {
    int workerId = workerIds++;
    Path logFile = fileSystem.getPath("/logDir");
    Worker worker;
    if (key.isMultiplex()) {
      WorkerMultiplexer multiplexer = WorkerMultiplexerManager.getInstance(key, logFile);
      multiplexer.setProcessFactory(params -> new ProcessWithId(100 + workerId));
      worker = new WorkerProxy(key, workerId, logFile, multiplexer, key.getExecRoot());
    } else {
      worker =
          new WorkerTestUtils.TestWorker(
              key,
              workerId,
              fileSystem.getPath("/workDir"),
              logFile,
              new ProcessWithId(100 + workerId),
              options);
    }
    worker.prepareExecution(null, null, null, ImmutableMap.of());
    return worker;
  }

  private Worker borrowMeasured(WorkerKey key, int memoryKb) throws Exception {
    Worker worker = workerPool.borrowWorker(key);
    clock.advanceMillis(1000);
    metricsCollector.registerWorker(
        worker.getWorkerId(),
        worker.getProcessId(),
        worker.getStatus(),
        key.getMnemonic(),
        key.isMultiplex(),
        key.isSandboxed(),
        key.hashCode(),
        /* cgroup= */ null);
    processMemoryKb.put(worker.getProcessId(), memoryKb);
    return worker;
  }

  @Test
  public void testFreeIdleWorkerMemory_endsOldestLastRequestFirstUntilCovered() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    WorkerKey otherKey = createWorkerKey(fileSystem, "other", false);
    Worker oldest = borrowMeasured(key, 300);
    Worker middle = borrowMeasured(otherKey, 200);
    Worker newest = borrowMeasured(key, 400);
    workerPool.returnWorker(key, newest);
    workerPool.returnWorker(otherKey, middle);
    workerPool.returnWorker(key, oldest);

    workerPool.freeIdleWorkerMemory(500, clock.now());

    assertThat(workerPool.getIdleWorkers()).containsExactly(newest.getWorkerId());
    assertThat(oldest.getStatus().get()).isEqualTo(Status.KILLED_DUE_TO_MEMORY_PRESSURE);
    assertThat(middle.getStatus().get()).isEqualTo(Status.KILLED_DUE_TO_MEMORY_PRESSURE);
    assertThat(newest.getStatus().isValid()).isTrue();
    assertThat(workerPool.getMaxTotalPerKey(key)).isEqualTo(2);
    assertThat(workerPool.getNumActive(key)).isEqualTo(0);
  }

  @Test
  public void testFreeIdleWorkerMemory_notEnoughIdleMemory_keepsWorkers() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    WorkerKey multiplexKey = createWorkerKey(fileSystem, "mnem", true, "fakeBinary");
    Worker worker1 = borrowMeasured(key, 300);
    Worker worker2 = borrowMeasured(key, 300);
    Worker activeProxy = borrowMeasured(multiplexKey, 300);
    Worker idleProxy = borrowMeasured(multiplexKey, 300);
    workerPool.returnWorker(key, worker1);
    workerPool.returnWorker(key, worker2);
    workerPool.returnWorker(multiplexKey, idleProxy);

    workerPool.freeIdleWorkerMemory(601, clock.now());

    assertThat(workerPool.getIdleWorkers())
        .containsExactly(worker1.getWorkerId(), worker2.getWorkerId(), idleProxy.getWorkerId());
    assertThat(activeProxy.getExitValue()).isEmpty();
  }

  @Test
  public void testFreeIdleWorkerMemory_keepsActiveAndUnmeasuredWorkers() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    WorkerKey otherKey = createWorkerKey(fileSystem, "other", false);
    Worker active = borrowMeasured(key, 300);
    Worker idle = borrowMeasured(key, 300);
    Worker unmeasured = borrowMeasured(otherKey, 0);
    workerPool.returnWorker(key, idle);
    workerPool.returnWorker(otherKey, unmeasured);

    workerPool.freeIdleWorkerMemory(300, clock.now());

    assertThat(workerPool.getIdleWorkers()).containsExactly(unmeasured.getWorkerId());
    assertThat(idle.getExitValue()).isPresent();
    assertThat(active.getExitValue()).isEmpty();
    assertThat(unmeasured.getStatus().isValid()).isTrue();
    workerPool.returnWorker(key, active);
    assertThat(workerPool.getIdleWorkers())
        .containsExactly(active.getWorkerId(), unmeasured.getWorkerId());
    assertThat(workerPool.getMaxTotalPerKey(key)).isEqualTo(2);
  }

  @Test
  public void testFreeIdleWorkerMemory_noIdleWorkers_doesNotMeasure() throws Exception {
    useMeasuredWorkers();
    borrowMeasured(createWorkerKey(fileSystem, "mnem", false), 300);

    workerPool.freeIdleWorkerMemory(1000, clock.now());

    verify(metricsCollector, never()).collectResourceUsage();
  }

  @Test
  public void testFreeIdleWorkerMemory_measuresAfterRequestBegan() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker worker = borrowMeasured(key, 100);
    workerPool.returnWorker(key, worker);
    Instant requestTime = clock.now();
    doAnswer(args -> processMemoryKb.put(worker.getProcessId(), 300))
        .when(psInfoCollector)
        .discardSnapshotStartedBefore(requestTime);

    workerPool.freeIdleWorkerMemory(300, requestTime);

    assertThat(worker.getExitValue()).isPresent();
  }

  @Test
  public void testFreeIdleWorkerMemory_multiplexWithActiveWorker_isKept() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", true, "fakeBinary");
    Worker active = borrowMeasured(key, 300);
    Worker idle = borrowMeasured(key, 300);
    workerPool.returnWorker(key, idle);

    workerPool.freeIdleWorkerMemory(300, clock.now());

    assertThat(workerPool.getIdleWorkers()).containsExactly(idle.getWorkerId());
    assertThat(active.getExitValue()).isEmpty();
    workerPool.returnWorker(key, active);
    assertThat(workerPool.getIdleWorkers())
        .containsExactly(idle.getWorkerId(), active.getWorkerId());
    assertThat(workerPool.getMaxTotalPerKey(key)).isEqualTo(2);
  }

  @Test
  public void testFreeIdleWorkerMemory_idleMultiplex_countsProcessOnce() throws Exception {
    useMeasuredWorkers();
    WorkerKey multiplexKey = createWorkerKey(fileSystem, "mnem", true, "fakeBinary");
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker proxy1 = borrowMeasured(multiplexKey, 300);
    Worker proxy2 = borrowMeasured(multiplexKey, 300);
    Worker second = borrowMeasured(key, 300);
    Worker third = borrowMeasured(key, 300);
    workerPool.returnWorker(multiplexKey, proxy1);
    workerPool.returnWorker(multiplexKey, proxy2);
    workerPool.returnWorker(key, second);
    workerPool.returnWorker(key, third);

    workerPool.freeIdleWorkerMemory(600, clock.now());

    assertThat(workerPool.getIdleWorkers()).containsExactly(third.getWorkerId());
    assertThat(proxy1.getExitValue()).isPresent();
    assertThat(proxy1.getStatus().get()).isEqualTo(Status.KILLED_DUE_TO_MEMORY_PRESSURE);
    assertThat(second.getExitValue()).isPresent();
  }

  @Test
  public void testFreeIdleWorkerMemory_multiplexBorrowedMeanwhile_staysValid() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", true, "fakeBinary");
    Worker idle = borrowMeasured(key, 300);
    workerPool.returnWorker(key, idle);
    List<Worker> borrowed = new ArrayList<>();
    doAnswer(
            args -> {
              borrowed.add(workerPool.borrowWorker(key));
              args.<Worker>getArgument(1).destroy();
              return null;
            })
        .when(factoryMock)
        .destroyWorker(any(), any());

    workerPool.freeIdleWorkerMemory(300, clock.now());

    assertThat(borrowed).hasSize(1);
    assertThat(borrowed.get(0).getExitValue()).isEmpty();
    assertThat(borrowed.get(0).getStatus().isValid()).isTrue();
    workerPool.returnWorker(key, borrowed.get(0));
    assertThat(workerPool.getIdleWorkers()).containsExactly(borrowed.get(0).getWorkerId());
    assertThat(workerPool.getMaxTotalPerKey(key)).isEqualTo(2);
  }

  @Test
  public void testFreeIdleWorkerMemory_destroysWithoutPoolLock() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    workerPool.returnWorker(key, borrowMeasured(key, 300));
    List<Boolean> quotas = new ArrayList<>();
    doAnswer(
            args -> {
              quotas.add(
                  CompletableFuture.supplyAsync(() -> workerPool.hasAvailableQuota(key))
                      .completeOnTimeout(false, 30, SECONDS)
                      .get());
              args.<Worker>getArgument(1).destroy();
              return null;
            })
        .when(factoryMock)
        .destroyWorker(any(), any());

    workerPool.freeIdleWorkerMemory(300, clock.now());

    assertThat(quotas).containsExactly(true);
  }

  @Test
  public void testFreeIdleWorkerMemory_endsWorkersInParallel() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker worker1 = borrowMeasured(key, 300);
    Worker worker2 = borrowMeasured(key, 300);
    workerPool.returnWorker(key, worker1);
    workerPool.returnWorker(key, worker2);
    CountDownLatch bothStarted = new CountDownLatch(2);
    Queue<Boolean> sawBoth = new ConcurrentLinkedQueue<>();
    doAnswer(
            args -> {
              bothStarted.countDown();
              sawBoth.add(bothStarted.await(30, SECONDS));
              args.<Worker>getArgument(1).destroy();
              return null;
            })
        .when(factoryMock)
        .destroyWorker(any(), any());

    workerPool.freeIdleWorkerMemory(600, clock.now());

    assertThat(sawBoth).containsExactly(true, true);
    assertThat(worker1.getExitValue()).isPresent();
    assertThat(worker2.getExitValue()).isPresent();
  }

  @Test
  public void testFreeIdleWorkerMemory_interruptedBefore_endsNoWorkers() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker worker = borrowMeasured(key, 300);
    workerPool.returnWorker(key, worker);

    Thread.currentThread().interrupt();
    assertThrows(
        InterruptedException.class, () -> workerPool.freeIdleWorkerMemory(300, clock.now()));

    assertThat(workerPool.getIdleWorkers()).containsExactly(worker.getWorkerId());
  }

  @Test
  public void testFreeIdleWorkerMemory_interruptedMeanwhile_waitsForExit() throws Exception {
    useMeasuredWorkers();
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker worker = borrowMeasured(key, 300);
    workerPool.returnWorker(key, worker);
    Thread requester = Thread.currentThread();
    doAnswer(
            args -> {
              requester.interrupt();
              Thread.sleep(100);
              args.<Worker>getArgument(1).destroy();
              return null;
            })
        .when(factoryMock)
        .destroyWorker(any(), any());

    workerPool.freeIdleWorkerMemory(300, clock.now());

    assertThat(Thread.interrupted()).isTrue();
    assertThat(worker.getExitValue()).isPresent();
  }
}
