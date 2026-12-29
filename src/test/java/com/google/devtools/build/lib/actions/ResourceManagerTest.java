// Copyright 2015 The Bazel Authors. All rights reserved.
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
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Maps;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.actions.ResourceManager.ResourceHandle;
import com.google.devtools.build.lib.actions.ResourceManager.ResourcePriority;
import com.google.devtools.build.lib.actions.ResourceManager.ResourceRequest;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Worker.Code;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.Worker;
import com.google.devtools.build.lib.worker.WorkerKey;
import com.google.devtools.build.lib.worker.WorkerPool;
import com.google.devtools.build.lib.worker.WorkerProcessStatus;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.devtools.build.lib.worker.WorkerTestUtils;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ResourceManager}. */
@RunWith(JUnit4.class)
public final class ResourceManagerTest {

  private final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final ActionExecutionMetadata resourceOwner = new ResourceOwnerStub();
  private final ResourceManager manager = new ResourceManager();
  private Worker worker;
  private WorkerProcessStatus workerStatus;
  private AtomicInteger counter;
  private MachineLoadProvider machineLoadProvider;
  CyclicBarrier sync;
  CyclicBarrier sync2;

  @Before
  public void configureResourceManager() throws Exception {
    manager.setAvailableResources(
        ResourceSet.create(
            ImmutableMap.of(
                ResourceSet.MEMORY, 1000.0, ResourceSet.CPU, 1.0, "gpu", 2.0, "fancyresource", 1.5),
            /* localTestCount= */ 2));
    counter = new AtomicInteger(0);
    sync = new CyclicBarrier(2);
    sync2 = new CyclicBarrier(2);
    manager.resetResourceUsage();
    worker = mock(Worker.class);
    machineLoadProvider = mock(MachineLoadProvider.class);
    workerStatus = spy(new WorkerProcessStatus());
    when(worker.getStatus()).thenReturn(workerStatus);
    manager.setWorkerPool(WorkerTestUtils.createTestWorkerPool(worker));
  }

  private ResourceHandle acquire(double ram, double cpu, int tests, ResourcePriority priority)
      throws InterruptedException, IOException, ExecException {
    return manager.acquireResources(resourceOwner, ResourceSet.create(ram, cpu, tests), priority);
  }

  private ResourceHandle acquire(double ram, double cpu, int tests)
      throws InterruptedException, IOException, ExecException {
    return acquire(ram, cpu, tests, ResourcePriority.LOCAL);
  }

  private ResourceHandle acquire(double ram, double cpu, int tests, String mnemonic)
      throws InterruptedException, IOException, ExecException {

    return manager.acquireResources(
        resourceOwner,
        ResourceSet.create(
            ImmutableMap.of(ResourceSet.MEMORY, ram, ResourceSet.CPU, cpu),
            tests,
            createWorkerKey(mnemonic)),
        ResourcePriority.LOCAL);
  }

  @CanIgnoreReturnValue
  private ResourceHandle acquire(
      double ram,
      double cpu,
      ImmutableMap<String, Double> extraResources,
      int tests,
      ResourcePriority priority)
      throws InterruptedException, IOException, NoSuchElementException, ExecException {
    ImmutableMap.Builder<String, Double> resources = ImmutableMap.builder();
    resources.putAll(extraResources).put(ResourceSet.MEMORY, ram).put(ResourceSet.CPU, cpu);
    return manager.acquireResources(
        resourceOwner, ResourceSet.create(resources.buildOrThrow(), tests), priority);
  }

  @CanIgnoreReturnValue
  private ResourceHandle acquire(
      double ram, double cpu, ImmutableMap<String, Double> extraResources, int tests)
      throws InterruptedException, IOException, NoSuchElementException, ExecException {
    return acquire(ram, cpu, extraResources, tests, ResourcePriority.LOCAL);
  }

  private void release(ResourceHandle resourceHandle) throws IOException, InterruptedException {
    manager.releaseResources(resourceHandle.getRequest(), /* worker= */ null);
  }

  private void validate(int count) {
    assertThat(counter.incrementAndGet()).isEqualTo(count);
  }

  private WorkerKey createWorkerKey(String mnemonic) {
    return new WorkerKey(
        /* args= */ ImmutableList.of(),
        /* env= */ ImmutableMap.of(),
        /* execRoot= */ fs.getPath("/outputbase/execroot/workspace"),
        /* mnemonic= */ mnemonic,
        /* workerFilesCombinedHash= */ HashCode.fromInt(0),
        /* workerFilesWithDigests= */ ImmutableSortedMap.of(),
        /* sandboxed= */ false,
        /* useInMemoryTracking= */ false,
        /* multiplex= */ false,
        /* cancellable= */ false,
        WorkerProtocolFormat.PROTO);
  }

  @Test
  public void allowOneActionOnResourceUnavailable_success() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // TODO: b/405364605 - Add a test for false case after we start throwing an exception.
    manager.setAllowOneActionOnResourceUnavailable(true);

    // When nothing is consuming RAM, then ResourceManager will successfully acquire an over-budget
    // request for RAM if allow_one_action_on_resource_unavailable is set to true.
    double bigRam = 10000.0;
    ResourceHandle bigRamHandle = acquire(bigRam, 0, 0);
    // When RAM is consumed,
    // Then Resource Manager will be "in use":
    assertThat(manager.inUse()).isTrue();
    release(bigRamHandle);
    // When that RAM is released,
    // Then Resource Manager will not be "in use":
    assertThat(manager.inUse()).isFalse();

    // Ditto, for CPU:
    double bigCpu = 10.0;
    ResourceHandle bigCpuHandle = acquire(0, bigCpu, 0);
    assertThat(manager.inUse()).isTrue();
    release(bigCpuHandle);
    assertThat(manager.inUse()).isFalse();

    // Ditto, for tests:
    int bigTests = 10;
    ResourceHandle bigTestsHandle = acquire(0, 0, bigTests);
    assertThat(manager.inUse()).isTrue();
    release(bigTestsHandle);
    assertThat(manager.inUse()).isFalse();

    // Ditto, for extra resources:
    ImmutableMap<String, Double> bigExtraResources =
        ImmutableMap.of("gpu", 10.0, "fancyresource", 10.0);
    ResourceHandle bigGpuHandle = acquire(0, 0, bigExtraResources, 0);
    assertThat(manager.inUse()).isTrue();
    release(bigGpuHandle);
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void noAllowOneActionOnResourceUnavailable_exception() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // When nothing is consuming RAM, then ResourceManager should fail to acquire an over-budget
    // request for RAM, when allow_one_action_on_resource_unavailable is not explicitly set.
    double bigRam = 10000.0;
    assertThrows(UserExecException.class, () -> acquire(bigRam, 0, 0));
  }

  @Test
  public void testThatCpuCanBeOverallocated() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // Given CPU is partially acquired:
    acquire(0, 0.5, 0);

    // When a request for CPU is made that would slightly overallocate CPU,
    // Then the request succeeds:
    TestThread thread1 = new TestThread(() -> assertThat(acquire(0, 0.6, 0)).isNotNull());
    thread1.start();
    thread1.joinAndAssertState(10000);
  }

  @Test
  public void testThatCpuAllocationIsNoncommutative() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // Given that CPU has a small initial allocation:
    ResourceHandle smallCpuHandle = acquire(0, 0.099, 0);

    // When a request for a large CPU allocation is made,
    // Then the request succeeds:
    TestThread thread1 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(0, 0.99, 0);
              // Cleanup
              release(handle);
            });
    thread1.start();
    thread1.joinAndAssertState(10000);

    // Cleanup
    release(smallCpuHandle);
    assertThat(manager.inUse()).isFalse();

    // Given that CPU has a large initial allocation:
    acquire(0, 0.99, 0);

    // When a request for a small CPU allocation is made,
    // Then the request fails:
    TestThread thread2 = new TestThread(() -> acquire(0, 0.099, 0));
    thread2.start();
    AssertionError e = assertThrows(AssertionError.class, () -> thread2.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
    // Note that this behavior is surprising and probably not intended.
  }

  @Test
  public void testThatRamCannotBeOverallocated() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // Given RAM is partially acquired:
    acquire(500, 0, 0);

    // When a request for RAM is made that would slightly overallocate RAM,
    // Then the request fails (got timeout):
    TestThread thread1 = new TestThread(() -> acquire(600, 0, 0));
    thread1.start();
    AssertionError e = assertThrows(AssertionError.class, () -> thread1.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testThatTestsCannotBeOverallocated() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // Given test count is partially acquired:
    acquire(0, 0, 1);

    // When a request for tests is made that would slightly overallocate tests,
    // Then the request fails:
    TestThread thread1 = new TestThread(() -> acquire(0, 0, 2));
    thread1.start();
    AssertionError e = assertThrows(AssertionError.class, () -> thread1.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testThatExtraResourcesCannotBeOverallocated() throws Exception {
    assertThat(manager.inUse()).isFalse();

    // Given a partially acquired extra resources:
    acquire(0, 0, ImmutableMap.of("gpu", 1.0), 1);

    // When a request for extra resources is made that would overallocate,
    // Then the request fails:
    TestThread thread1 = new TestThread(() -> acquire(0, 0, ImmutableMap.of("gpu", 1.1), 0));
    thread1.start();
    AssertionError e = assertThrows(AssertionError.class, () -> thread1.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testHasResources() throws Exception {
    assertThat(manager.inUse()).isFalse();
    assertThat(manager.threadHasResources()).isFalse();
    ResourceHandle gpuHandle = acquire(1, 0.1, ImmutableMap.of("gpu", 1.0), 1);
    assertThat(manager.threadHasResources()).isTrue();

    // We have resources in this thread - make sure other threads
    // are not affected.
    TestThread thread1 =
        new TestThread(
            () -> {
              ResourceHandle handle;
              assertThat(manager.threadHasResources()).isFalse();
              handle = acquire(1, 0, 0);
              assertThat(manager.threadHasResources()).isTrue();
              release(handle);
              assertThat(manager.threadHasResources()).isFalse();
              handle = acquire(0, 0.1, 0);
              assertThat(manager.threadHasResources()).isTrue();
              release(handle);
              assertThat(manager.threadHasResources()).isFalse();
              handle = acquire(0, 0, 1);
              assertThat(manager.threadHasResources()).isTrue();
              release(handle);
              assertThat(manager.threadHasResources()).isFalse();
              handle = acquire(0, 0, ImmutableMap.of("gpu", 1.0), 0);
              assertThat(manager.threadHasResources()).isTrue();
              release(handle);
              assertThat(manager.threadHasResources()).isFalse();
            });
    thread1.start();
    thread1.joinAndAssertState(10000);

    release(gpuHandle);
    assertThat(manager.threadHasResources()).isFalse();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  @SuppressWarnings("ThreadPriorityCheck")
  public void testConcurrentLargeRequests() throws Exception {
    assertThat(manager.inUse()).isFalse();

    double requestedRam = 700;
    double requestedCpu = 0.7;

    TestThread thread1 =
        new TestThread(
            () -> {
              ResourceHandle handle1 = acquire(requestedRam, requestedCpu, 0);
              sync.await();
              validate(1);
              sync.await();
              // Wait till other thread will be locked.
              while (manager.getWaitCount() == 0) {
                Thread.yield();
              }
              release(handle1);
              assertThat(manager.getWaitCount()).isEqualTo(0);
              ResourceHandle handle2 =
                  acquire(requestedRam, requestedCpu, 0); // Will be blocked by the thread2.
              validate(3);
              release(handle2);
            });
    TestThread thread2 =
        new TestThread(
            () -> {
              sync2.await();
              assertThat(isAvailable(manager, requestedRam, requestedCpu, 0)).isFalse();
              ResourceHandle handle =
                  acquire(requestedRam, requestedCpu, 0); // Will be blocked by the thread1.
              validate(2);
              sync2.await();
              // Wait till other thread will be locked.
              while (manager.getWaitCount() == 0) {
                Thread.yield();
              }
              release(handle);
            });

    thread1.start();
    thread2.start();
    sync.await(1, TimeUnit.SECONDS);
    assertThat(manager.inUse()).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(0);
    sync2.await(1, TimeUnit.SECONDS);
    sync.await(1, TimeUnit.SECONDS);
    sync2.await(1, TimeUnit.SECONDS);
    thread1.joinAndAssertState(1000);
    thread2.joinAndAssertState(1000);
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void testInterruptedAcquisitionClearsResources() throws Exception {
    assertThat(manager.inUse()).isFalse();
    // Acquire a small amount of resources so that future requests can block (the initial request
    // always succeeds even if it's for too much).
    TestThread smallThread = new TestThread(() -> acquire(400, 0, 0));
    smallThread.start();
    smallThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    TestThread thread1 =
        new TestThread(
            () -> {
              Thread.currentThread().interrupt();
              assertThrows(InterruptedException.class, () -> acquire(700, 0, 0));
            });
    thread1.start();
    thread1.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    // This should process the queue. If the request from above is still present, it will take all
    // the available memory. But it shouldn't.
    manager.setAvailableResources(
        ResourceSet.create(/* memoryMb= */ 2000, /* cpu= */ 1, /* localTestCount= */ 2));
    TestThread thread2 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(700, 0, 0);
              release(handle);
            });
    thread2.start();
    thread2.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
  }

  @Test
  @SuppressWarnings("ThreadPriorityCheck")
  public void testOutOfOrderAllocation() throws Exception {
    final CyclicBarrier sync3 = new CyclicBarrier(2);
    final CyclicBarrier sync4 = new CyclicBarrier(2);

    assertThat(manager.inUse()).isFalse();

    TestThread thread1 =
        new TestThread(
            () -> {
              sync.await();
              ResourceHandle handle = acquire(900, 0.5, 0); // Will be blocked by the main thread.
              validate(5);
              release(handle);
              sync.await();
            });

    TestThread thread2 =
        new TestThread(
            () -> {
              // Wait till other thread will be locked
              while (manager.getWaitCount() == 0) {
                Thread.yield();
              }
              ResourceHandle handle = acquire(100, 0.1, 0);
              validate(2);
              release(handle);
              sync2.await();
              handle = acquire(200, 0.5, 0);
              validate(4);
              sync2.await();
              release(handle);
            });

    TestThread thread3 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(100, 0.4, 0);
              sync3.await();
              sync3.await();
              release(handle);
            });

    TestThread thread4 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(750, 0.3, 0);
              sync4.await();
              sync4.await();
              release(handle);
            });

    // Lock 900 MB, 0.9 CPU in total (spread over three threads so that we can individually release
    // parts of it).
    ResourceHandle handle = acquire(50, 0.2, 0);
    thread3.start();
    thread4.start();
    sync3.await(1, TimeUnit.SECONDS);
    sync4.await(1, TimeUnit.SECONDS);
    validate(1);

    // Start thread1, which will try to acquire 900 MB, 0.5 CPU, but can't, so it has to wait.
    thread1.start();
    sync.await(1, TimeUnit.SECONDS);

    // Start thread2, which will successfully acquire and release 100 MB, 0.1 CPU.
    thread2.start();
    // Signal thread2 to acquire 200 MB and 0.5 CPU, which will block.
    sync2.await(1, TimeUnit.SECONDS);

    // Waiting till both threads are locked.
    while (manager.getWaitCount() < 2) {
      Thread.yield();
    }

    validate(3); // Thread1 is now first in the queue and Thread2 is second.

    // Release 100 MB, 0.4 CPU. This allows Thread2 to continue out of order.
    sync3.await(1, TimeUnit.SECONDS);
    sync2.await(1, TimeUnit.SECONDS);

    // Release 750 MB, 0.3 CPU. At this point thread1 will finally acquire resources.
    sync4.await(1, TimeUnit.SECONDS);
    sync.await(1, TimeUnit.SECONDS);

    // Release all remaining resources.
    release(handle);
    thread1.join();
    thread2.join();
    thread3.join();
    thread4.join();

    assertThat(manager.inUse()).isFalse();
  }

  @Test
  @SuppressWarnings("ThreadPriorityCheck")
  public void testRelease_highPriorityFirst() throws Exception {
    assertThat(manager.inUse()).isFalse();

    TestThread thread1 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(700, 0, 0);
              sync.await();
              sync2.await();
              release(handle);
            });
    thread1.start();
    // Wait for thread1 to have acquired its RAM
    sync.await(1, TimeUnit.SECONDS);

    // Set up threads that compete for resources
    CyclicBarrier syncDynamicStandalone =
        startAcquireReleaseThread(ResourcePriority.DYNAMIC_STANDALONE);
    while (manager.getWaitCount() < 1) {
      Thread.yield();
    }
    CyclicBarrier syncDynamicWorker = startAcquireReleaseThread(ResourcePriority.DYNAMIC_WORKER);
    while (manager.getWaitCount() < 2) {
      Thread.yield();
    }
    CyclicBarrier syncLocal = startAcquireReleaseThread(ResourcePriority.LOCAL);
    while (manager.getWaitCount() < 3) {
      Thread.yield();
    }

    sync2.await();

    while (syncLocal.getNumberWaiting()
            + syncDynamicWorker.getNumberWaiting()
            + syncDynamicStandalone.getNumberWaiting()
        == 0) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(2);
    assertThat(syncLocal.getNumberWaiting()).isEqualTo(1);
    syncLocal.await(1, TimeUnit.SECONDS);

    while (syncDynamicWorker.getNumberWaiting() + syncDynamicStandalone.getNumberWaiting() == 0) {
      Thread.yield();
    }
    assertThat(syncDynamicWorker.getNumberWaiting()).isEqualTo(1);
    assertThat(manager.getWaitCount()).isEqualTo(1);

    syncDynamicWorker.await(1, TimeUnit.SECONDS);
    while (syncDynamicStandalone.getNumberWaiting() == 0) {
      Thread.yield();
    }
    assertThat(syncDynamicStandalone.getNumberWaiting()).isEqualTo(1);
    assertThat(manager.getWaitCount()).isEqualTo(0);
    syncDynamicStandalone.await(1, TimeUnit.SECONDS);
  }

  @Test
  @SuppressWarnings("ThreadPriorityCheck")
  public void testRelease_dynamicLifo() throws Exception {
    assertThat(manager.inUse()).isFalse();

    TestThread thread1 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(700, 0, 0);
              sync.await();
              sync2.await();
              release(handle);
            });
    thread1.start();
    // Wait for thread1 to have acquired enough RAM to block the other threads.
    sync.await(1, TimeUnit.SECONDS);

    // Set up threads that compete for resources
    final CyclicBarrier syncDynamicStandalone1 =
        startAcquireReleaseThread(ResourcePriority.DYNAMIC_STANDALONE);
    while (manager.getWaitCount() < 1) {
      Thread.yield();
    }
    final CyclicBarrier syncDynamicWorker1 =
        startAcquireReleaseThread(ResourcePriority.DYNAMIC_WORKER);
    while (manager.getWaitCount() < 2) {
      Thread.yield();
    }
    final CyclicBarrier syncDynamicStandalone2 =
        startAcquireReleaseThread(ResourcePriority.DYNAMIC_STANDALONE);
    while (manager.getWaitCount() < 3) {
      Thread.yield();
    }
    final CyclicBarrier syncDynamicWorker2 =
        startAcquireReleaseThread(ResourcePriority.DYNAMIC_WORKER);
    while (manager.getWaitCount() < 4) {
      Thread.yield();
    }

    // Wewease the kwaken!
    sync2.await();

    while (syncDynamicStandalone1.getNumberWaiting()
            + syncDynamicStandalone2.getNumberWaiting()
            + syncDynamicWorker1.getNumberWaiting()
            + syncDynamicWorker2.getNumberWaiting()
        == 0) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(3);
    assertThat(syncDynamicWorker2.getNumberWaiting()).isEqualTo(1);
    syncDynamicWorker2.await(1, TimeUnit.SECONDS);

    while (syncDynamicStandalone1.getNumberWaiting()
            + syncDynamicStandalone2.getNumberWaiting()
            + syncDynamicWorker1.getNumberWaiting()
        == 0) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(2);
    assertThat(syncDynamicWorker1.getNumberWaiting()).isEqualTo(1);
    syncDynamicWorker1.await(1, TimeUnit.SECONDS);

    while (syncDynamicStandalone1.getNumberWaiting() + syncDynamicStandalone2.getNumberWaiting()
        == 0) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(1);
    assertThat(syncDynamicStandalone2.getNumberWaiting()).isEqualTo(1);
    syncDynamicStandalone2.await(1, TimeUnit.SECONDS);

    while (syncDynamicStandalone1.getNumberWaiting() == 0) {
      Thread.yield();
    }
    assertThat(manager.getWaitCount()).isEqualTo(0);
    assertThat(syncDynamicStandalone1.getNumberWaiting()).isEqualTo(1);
    syncDynamicStandalone1.await(1, TimeUnit.SECONDS);
  }

  private CyclicBarrier startAcquireReleaseThread(ResourcePriority priority) {
    final CyclicBarrier sync = new CyclicBarrier(2);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(700, 0, 0, priority);
              sync.await();
              release(handle);
            });
    thread.start();
    return sync;
  }

  @Test
  public void testNonexistingResource() throws Exception {
    // If we try to use nonexisting resource we should return an error
    TestThread thread1 =
        new TestThread(
            () ->
                assertThrows(
                    UserExecException.class,
                    () -> acquire(0, 0, ImmutableMap.of("nonexisting", 1.0), 0)));
    thread1.start();
    thread1.joinAndAssertState(1000);
  }

  @Test
  public void testAcquireWithWorker_acquireAndRelease() throws Exception {
    int memory = 100;
    when(worker.getWorkerKey()).thenReturn(createWorkerKey("dummy"));

    assertThat(manager.inUse()).isFalse();
    ResourceHandle handle = acquire(memory, 1, 0, "dummy");
    assertThat(manager.inUse()).isTrue();

    assertThat(handle.getWorker().getWorkerKey().getMnemonic()).isEqualTo("dummy");
    release(handle);
    // When that RAM is released,
    // Then Resource Manager will not be "in use":
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void acquireResources_workerFailsToStart_keepsNoResources() throws Exception {
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.hasAvailableQuota(any())).thenReturn(true);
    when(workerPool.borrowWorker(any())).thenThrow(new IOException("failed to start"));
    manager.setWorkerPool(workerPool);

    assertThrows(
        IOException.class,
        () -> acquire(/* ram= */ 100, /* cpu= */ 1, /* tests= */ 1, /* mnemonic= */ "dummy"));

    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void waitingRequest_workerFailsToStart_failsAloneAndLetsOthersGoOn() throws Exception {
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.hasAvailableQuota(any())).thenReturn(true);
    when(workerPool.borrowWorker(any())).thenThrow(new IOException("failed to start"));
    manager.setWorkerPool(workerPool);
    ResourceHandle running = acquire(/* ram= */ 0, /* cpu= */ 1, /* tests= */ 0);
    TestThread failing =
        new TestThread(
            () -> {
              IOException e =
                  assertThrows(
                      IOException.class,
                      () -> acquire(/* ram= */ 0, /* cpu= */ 1, /* tests= */ 0, "dummy"));
              assertThat(e).hasMessageThat().isEqualTo("failed to start");
              assertThat(manager.threadHasResources()).isFalse();
            });
    failing.start();
    while (manager.getWaitCount() < 1) {
      Thread.yield();
    }
    TestThread next =
        new TestThread(() -> release(acquire(/* ram= */ 0, /* cpu= */ 1, /* tests= */ 0)));
    next.start();
    while (manager.getWaitCount() < 2) {
      Thread.yield();
    }

    // Doesn't throw: the worker is none of the business of this action.
    release(running);

    failing.joinAndAssertState(10000);
    next.joinAndAssertState(10000);
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void testInvalidateAndClose() throws IOException, InterruptedException, ExecException {
    ResourceHandle handle;
    verify(workerStatus, times(0)).maybeUpdateStatus(any());

    handle = acquire(0, 0, 0, "dummy");
    handle.invalidateAndClose(new InterruptedException());
    verify(workerStatus).maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_INTERRUPTED_EXCEPTION);

    handle = acquire(0, 0, 0, "dummy");
    handle.invalidateAndClose(new IOException());
    verify(workerStatus).maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_IO_EXCEPTION);

    handle = acquire(0, 0, 0, "dummy");
    handle.invalidateAndClose(
        new UserExecException(
            FailureDetail.newBuilder()
                .setWorker(FailureDetails.Worker.newBuilder().setCode(Code.NO_RESPONSE))
                .build()));
    verify(workerStatus)
        .maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_USER_EXEC_EXCEPTION, Code.NO_RESPONSE);

    handle = acquire(0, 0, 0, "dummy");
    handle.invalidateAndClose(null);
    verify(workerStatus).maybeUpdateStatus(Status.PENDING_KILL_DUE_TO_UNKNOWN);
  }

  @Test
  public void testCPULoadScheduling_cantAcquireWhileWindowFull() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    // Acquire 1 CPU
    acquire(0, 1, 0);
    // Set load only for 0.1 CPU
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.1);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(0, 1, 0);
              release(handle);
            });

    thread.start();

    // Can't allocate because window contains estimation for the first action
    AssertionError e = assertThrows(AssertionError.class, () -> thread.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testCPULoadScheduling_cantAcquireWhileCpuLoaded() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    // Acquire 1 CPU
    acquire(0, 1, 0);
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.9);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(0, 1, 0);
              release(handle);
            });
    // clean the window
    manager.windowUpdate();

    thread.start();

    // Can't allocate because cpu load is too high.
    AssertionError e = assertThrows(AssertionError.class, () -> thread.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testCPULoadScheduling_success() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    // Acquire 1 CPU
    acquire(0, 1, 0);
    // Set load only for 0.1 CPU
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.1);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(0, 1, 0);
              release(handle);
            });
    manager.windowUpdate();

    thread.start();

    thread.joinAndAssertState(10000);
  }

  @Test
  public void testMemoryLoadScheduling_success() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ false,
        /* memoryLoadScheduling= */ true,
        Duration.ofSeconds(5));
    // Acquire 100 memory
    acquire(100, 0, 0);
    // Set load for 100 memory
    when(machineLoadProvider.getCurrentMemoryUsageMb()).thenReturn(100.0);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(100, 0, 0);
              release(handle);
            });
    manager.windowUpdate();

    thread.start();

    thread.joinAndAssertState(10000);
  }

  @Test
  public void testMemoryLoadScheduling_cantAcquireWhileMemoryLoaded() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ false,
        /* memoryLoadScheduling= */ true,
        Duration.ofSeconds(5));
    // Acquire 100 memory
    acquire(100, 0, 0);
    when(machineLoadProvider.getCurrentMemoryUsageMb()).thenReturn(950.0);
    TestThread thread =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(100, 0, 0);
              release(handle);
            });
    manager.windowUpdate();

    thread.start();

    // Can't allocate because memory load is too high (950 + 100 > 1000).
    AssertionError e = assertThrows(AssertionError.class, () -> thread.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  @Test
  public void testScaledCpuRequestSucceeds() throws Exception {
    ResourceHandle handle = acquire(0, 1.5, 0);
    release(handle);
  }

  @Test
  public void testCPULoadScheduling_unavailableCpuFailsWithoutAllowOneAction() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.0);

    for (double[] cpu : new double[][] {{-1, 1}, {0, 1}, {1, 2}}) {
      manager.setAvailableResources(
          ResourceSet.create(/* memoryMb= */ 1000, /* cpu= */ cpu[0], /* localTestCount= */ 2));

      TestThread thread =
          new TestThread(
              () -> {
                UserExecException e =
                    assertThrows(UserExecException.class, () -> acquire(0, cpu[1], 0));
                assertThat(e.getFailureDetail().getLocalExecution().getCode())
                    .isEqualTo(FailureDetails.LocalExecution.Code.NOT_ENOUGH_LOCAL_RESOURCE);
              });
      thread.setDaemon(true);
      thread.start();
      thread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    }
  }

  @Test
  public void testUnavailableCpuFailsWhenWorkerQuotaUnavailable() throws Exception {
    WorkerPool workerPool = mock(WorkerPool.class);
    WorkerKey workerKey = createWorkerKey("dummy");
    when(workerPool.hasAvailableQuota(workerKey)).thenReturn(false);
    manager.setWorkerPool(workerPool);
    ResourceSet resources =
        ResourceSet.create(
            ImmutableMap.of(ResourceSet.MEMORY, 0.0, ResourceSet.CPU, 2.0),
            /* localTestCount= */ 0,
            workerKey);

    TestThread thread =
        new TestThread(
            () -> {
              UserExecException e =
                  assertThrows(
                      UserExecException.class,
                      () ->
                          manager.acquireResources(
                              resourceOwner, resources, ResourcePriority.LOCAL));
              assertThat(e.getFailureDetail().getLocalExecution().getCode())
                  .isEqualTo(FailureDetails.LocalExecution.Code.NOT_ENOUGH_LOCAL_RESOURCE);
            });
    thread.setDaemon(true);
    thread.start();
    thread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    assertThat(manager.getWaitCount()).isEqualTo(0);

    manager.setAllowOneActionOnResourceUnavailable(true);
    assertThat(manager.areResourcesAvailable(resources)).isFalse();
  }

  @Test
  public void testUnavailableCpuFailsWhileCpuIsInUse() throws Exception {
    ResourceHandle handle = acquire(0, 1, 0);

    TestThread thread =
        new TestThread(
            () -> {
              UserExecException e = assertThrows(UserExecException.class, () -> acquire(0, 2, 0));
              assertThat(e.getFailureDetail().getLocalExecution().getCode())
                  .isEqualTo(FailureDetails.LocalExecution.Code.NOT_ENOUGH_LOCAL_RESOURCE);
            });
    thread.setDaemon(true);
    thread.start();
    thread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    assertThat(manager.getWaitCount()).isEqualTo(0);
    release(handle);
  }

  @Test
  public void testCPULoadScheduling_allowsOneActionWhenCpuUnavailable() throws Exception {
    manager.setAllowOneActionOnResourceUnavailable(true);
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.0);

    for (double availableCpu : new double[] {1, 0, -1}) {
      manager.setAvailableResources(
          ResourceSet.create(
              /* memoryMb= */ 1000, /* cpu= */ availableCpu, /* localTestCount= */ 2));

      assertThat(isAvailable(manager, 0, 1, 0)).isTrue();
      ResourceHandle handle = acquire(0, 1, 0);
      assertThat(isAvailable(manager, 0, 1, 0)).isFalse();
      release(handle);
    }
  }

  @Test
  public void testCPULoadScheduling_allowsExplicitZeroCpuWithNoCpuCapacity() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    manager.setAvailableResources(
        ResourceSet.create(/* memoryMb= */ 1000, /* cpu= */ 0, /* localTestCount= */ 2));
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.0);

    for (boolean allowOneAction : new boolean[] {false, true}) {
      manager.setAllowOneActionOnResourceUnavailable(allowOneAction);
      TestThread thread =
          new TestThread(
              () -> {
                ResourceHandle handle = acquire(0, 0, 0);
                release(handle);
              });
      thread.setDaemon(true);
      thread.start();
      thread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    }
  }

  @Test
  public void testCPULoadScheduling_allowsOneCpuActionWhileMemoryIsInUse() throws Exception {
    manager.setAllowOneActionOnResourceUnavailable(true);
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.0);

    ResourceHandle memoryHandle = acquire(1, 0, 0);
    assertThat(isAvailable(manager, 0, 1, 0)).isTrue();
    release(memoryHandle);
  }

  @Test
  public void testCPULoadScheduling_cantAcquireX3Cpu() throws Exception {
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    // Set load only for 0.1 CPU
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.1);
    for (int i = 0; i < 3; i++) {
      CountDownLatch latch = new CountDownLatch(1);
      TestThread thread =
          new TestThread(
              () -> {
                acquire(0, 0, 0);
                latch.countDown();
              });
      thread.start();
      latch.await();
      manager.windowUpdate();
    }
    manager.setAllowOneActionOnResourceUnavailable(true);
    assertThat(isAvailable(manager, 0, 0, 0)).isFalse();
    assertThat(isAvailable(manager, 0, 1, 0)).isFalse();
    manager.setAllowOneActionOnResourceUnavailable(false);

    TestThread thread4 =
        new TestThread(
            () -> {
              ResourceHandle handle = acquire(0, 1, 0);
              release(handle);
            });

    thread4.start();

    // Can't allocate because there is a hard limit x3 total CPU number.
    AssertionError e = assertThrows(AssertionError.class, () -> thread4.joinAndAssertState(1000));
    assertThat(e).hasCauseThat().hasMessageThat().contains("is still alive");
  }

  /** A request on its own thread, as it may have to wait. */
  private final class AsyncRequest {
    private final FutureTask<ResourceHandle> acquisition;
    private final Thread thread;

    AsyncRequest(double ram, double cpu) {
      this(ResourceSet.createWithRamCpu(ram, cpu));
    }

    AsyncRequest(ResourceSet resources) {
      this(resources, ResourcePriority.LOCAL);
    }

    AsyncRequest(ResourceSet resources, ResourcePriority priority) {
      acquisition =
          new FutureTask<>(() -> manager.acquireResources(resourceOwner, resources, priority));
      thread = new Thread(acquisition);
      thread.start();
    }

    /** Returns once the request is granted or {@code waitCountIfBlocked} requests wait. */
    @SuppressWarnings("ThreadPriorityCheck")
    boolean isGranted(int waitCountIfBlocked) {
      while (!acquisition.isDone() && manager.getWaitCount() != waitCountIfBlocked) {
        Thread.yield();
      }
      return acquisition.isDone();
    }

    void release() throws Exception {
      ResourceHandle handle =
          acquisition.get(TestUtils.WAIT_TIMEOUT_MILLISECONDS, TimeUnit.MILLISECONDS);
      manager.acquireResourceOwnership();
      handle.close();
    }

    void interrupt() {
      thread.interrupt();
      assertThat(failure()).isInstanceOf(InterruptedException.class);
    }

    Throwable failure() {
      return assertThrows(
              ExecutionException.class,
              () -> acquisition.get(TestUtils.WAIT_TIMEOUT_MILLISECONDS, TimeUnit.MILLISECONDS))
          .getCause();
    }
  }

  private void preventStarvationWithTwoCpus() {
    manager.setAvailableResources(
        ResourceSet.create(
            ImmutableMap.of(ResourceSet.MEMORY, 1000.0, ResourceSet.CPU, 2.0, "gpu", 1.0),
            /* localTestCount= */ 1));
    manager.setPreventLocalStarvation(true);
  }

  private static ImmutableMap<String, Double> cpus(double cpu) {
    return ImmutableMap.of(ResourceSet.CPU, cpu);
  }

  @Test
  public void preventStarvation_wideRequestIsNotPassedForItsResource() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest first = new AsyncRequest(0, 1);
    AsyncRequest second = new AsyncRequest(0, 1);
    assertThat(first.isGranted(1)).isTrue();
    assertThat(second.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest queuedBefore = new AsyncRequest(0, 1);
    assertThat(queuedBefore.isGranted(2)).isFalse();

    first.release();

    assertThat(manager.getWaitCount()).isEqualTo(2);
    AsyncRequest newRequest = new AsyncRequest(0, 1);
    assertThat(newRequest.isGranted(3)).isFalse();
    AsyncRequest memoryOnly = new AsyncRequest(100, 0);
    assertThat(memoryOnly.isGranted(4)).isTrue();
    memoryOnly.release();
    assertThat(manager.getWaitCount()).isEqualTo(3);

    second.release();
    assertThat(wide.isGranted(3)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(2);

    wide.release();
    queuedBefore.release();
    newRequest.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void withoutPreventStarvation_wideRequestIsPassed() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setPreventLocalStarvation(false);
    AsyncRequest first = new AsyncRequest(0, 1);
    AsyncRequest second = new AsyncRequest(0, 1);
    assertThat(first.isGranted(1)).isTrue();
    assertThat(second.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(1)).isFalse();

    first.release();
    AsyncRequest younger = new AsyncRequest(0, 1);
    assertThat(younger.isGranted(2)).isTrue();

    second.release();
    younger.release();
    wide.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_severalWideRequestsGetTheirTurnInOrder() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest firstWide = new AsyncRequest(0, 2);
    assertThat(firstWide.isGranted(1)).isFalse();
    AsyncRequest secondWide = new AsyncRequest(0, 2);
    assertThat(secondWide.isGranted(2)).isFalse();
    AsyncRequest thirdWide = new AsyncRequest(0, 2);
    assertThat(thirdWide.isGranted(3)).isFalse();
    AsyncRequest narrow = new AsyncRequest(0, 1);
    assertThat(narrow.isGranted(4)).isFalse();

    running.release();
    assertThat(firstWide.isGranted(4)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(3);
    firstWide.release();
    assertThat(secondWide.isGranted(3)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(2);
    secondWide.release();
    assertThat(thirdWide.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    thirdWide.release();
    narrow.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_wideRequestsForDifferentResourcesAreBothNotPassed()
      throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(300, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wideMemory = new AsyncRequest(800, 0);
    assertThat(wideMemory.isGranted(1)).isFalse();
    AsyncRequest wideCpu = new AsyncRequest(0, 2);
    assertThat(wideCpu.isGranted(2)).isFalse();

    AsyncRequest memory = new AsyncRequest(250, 0);
    assertThat(memory.isGranted(3)).isFalse();
    AsyncRequest cpu = new AsyncRequest(0, 1);
    assertThat(cpu.isGranted(4)).isFalse();
    AsyncRequest gpu = new AsyncRequest(ResourceSet.create(ImmutableMap.of("gpu", 1.0)));
    assertThat(gpu.isGranted(5)).isTrue();

    gpu.release();
    running.release();
    wideMemory.release();
    wideCpu.release();
    memory.release();
    cpu.release();
    assertThat(manager.inUse()).isFalse();
  }

  /** All need the same other resource, {@code wide} also two CPUs, {@code holder} one. */
  private void checkCpusAreCollectedLast(ResourceSet holder, ResourceSet wide, ResourceSet other)
      throws Exception {
    AsyncRequest holderRequest = new AsyncRequest(holder);
    assertThat(holderRequest.isGranted(1)).isTrue();
    AsyncRequest wideRequest = new AsyncRequest(wide);
    assertThat(wideRequest.isGranted(1)).isFalse();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(2)).isTrue();
    AsyncRequest otherRequest = new AsyncRequest(other);
    assertThat(otherRequest.isGranted(2)).isFalse();

    holderRequest.release();

    assertThat(manager.getWaitCount()).isEqualTo(2);
    AsyncRequest cpuRequest = new AsyncRequest(0, 1);
    assertThat(cpuRequest.isGranted(3)).isFalse();

    running.release();
    assertThat(wideRequest.isGranted(3)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(2);
    wideRequest.release();
    otherRequest.release();
    cpuRequest.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_missingExtraResource_leavesCpusToOthers() throws Exception {
    preventStarvationWithTwoCpus();
    checkCpusAreCollectedLast(
        ResourceSet.create(ImmutableMap.of(ResourceSet.CPU, 1.0, "gpu", 1.0)),
        ResourceSet.create(ImmutableMap.of(ResourceSet.CPU, 2.0, "gpu", 1.0)),
        ResourceSet.create(ImmutableMap.of("gpu", 1.0)));
  }

  @Test
  public void preventStarvation_missingMemory_leavesCpusToOthers() throws Exception {
    preventStarvationWithTwoCpus();
    checkCpusAreCollectedLast(
        ResourceSet.createWithRamCpu(1000, 1),
        ResourceSet.create(ImmutableMap.of(ResourceSet.CPU, 2.0, ResourceSet.MEMORY, 1000.0)),
        ResourceSet.createWithRamCpu(1000, 0));
  }

  @Test
  public void preventStarvation_missingTestSlot_leavesCpusToOthers() throws Exception {
    preventStarvationWithTwoCpus();
    checkCpusAreCollectedLast(
        ResourceSet.create(cpus(1), /* localTestCount= */ 1),
        ResourceSet.create(cpus(2), /* localTestCount= */ 1),
        ResourceSet.createWithLocalTestCount(1));
  }

  @Test
  public void preventStarvation_missingWorker_leavesCpusToOthers() throws Exception {
    preventStarvationWithTwoCpus();
    WorkerKey key = createWorkerKey("dummy");
    when(worker.getWorkerKey()).thenReturn(key);
    AtomicInteger active = new AtomicInteger();
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.getMaxTotalPerKey(key)).thenReturn(1);
    when(workerPool.getNumActive(key)).thenAnswer(invocation -> active.get());
    when(workerPool.hasAvailableQuota(key)).thenAnswer(invocation -> active.get() < 1);
    when(workerPool.borrowWorker(key))
        .thenAnswer(
            invocation -> {
              active.incrementAndGet();
              return worker;
            });
    doAnswer(
            invocation -> {
              active.decrementAndGet();
              return null;
            })
        .when(workerPool)
        .returnWorker(key, worker);
    manager.setWorkerPool(workerPool);

    checkCpusAreCollectedLast(
        ResourceSet.create(cpus(1), /* localTestCount= */ 0, key),
        ResourceSet.create(cpus(2), /* localTestCount= */ 0, key),
        ResourceSet.create(ImmutableMap.of(), /* localTestCount= */ 0, key));
  }

  @Test
  public void preventStarvation_requestThatLeavesEnoughIsGranted() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(600, 2);
    assertThat(wide.isGranted(1)).isFalse();

    AsyncRequest small = new AsyncRequest(400, 0);
    assertThat(small.isGranted(2)).isTrue();
    small.release();
    AsyncRequest large = new AsyncRequest(401, 0);
    assertThat(large.isGranted(2)).isFalse();

    running.release();
    wide.release();
    large.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestThatIsOnlyMissingReservedMemoryIsNotPassed()
      throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(600, 2);
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest large = new AsyncRequest(500, 0);
    assertThat(large.isGranted(2)).isFalse();

    AsyncRequest small = new AsyncRequest(100, 0);
    assertThat(small.isGranted(3)).isFalse();

    running.release();
    wide.release();
    large.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_dynamicRequestsDoNotPassLocalOnes() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(1)).isFalse();

    AsyncRequest dynamicWorker =
        new AsyncRequest(ResourceSet.create(cpus(1)), ResourcePriority.DYNAMIC_WORKER);
    assertThat(dynamicWorker.isGranted(2)).isFalse();
    AsyncRequest dynamicStandalone =
        new AsyncRequest(ResourceSet.create(cpus(1)), ResourcePriority.DYNAMIC_STANDALONE);
    assertThat(dynamicStandalone.isGranted(3)).isFalse();

    // Makes the manager go through the waiting requests.
    AsyncRequest memoryOnly = new AsyncRequest(100, 0);
    memoryOnly.release();
    assertThat(manager.getWaitCount()).isEqualTo(3);

    running.release();
    assertThat(wide.isGranted(3)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(2);
    wide.release();
    dynamicWorker.release();
    dynamicStandalone.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_dynamicRequestsBlockNobody() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wideWorker =
        new AsyncRequest(ResourceSet.create(cpus(2)), ResourcePriority.DYNAMIC_WORKER);
    assertThat(wideWorker.isGranted(1)).isFalse();
    AsyncRequest wideStandalone =
        new AsyncRequest(ResourceSet.create(cpus(2)), ResourcePriority.DYNAMIC_STANDALONE);
    assertThat(wideStandalone.isGranted(2)).isFalse();

    for (ResourcePriority priority : ResourcePriority.values()) {
      AsyncRequest narrow = new AsyncRequest(ResourceSet.create(cpus(1)), priority);
      assertThat(narrow.isGranted(3)).isTrue();
      narrow.release();
    }

    AsyncRequest second = new AsyncRequest(0, 1);
    assertThat(second.isGranted(3)).isTrue();
    AsyncRequest waitingNarrow =
        new AsyncRequest(ResourceSet.create(cpus(1)), ResourcePriority.DYNAMIC_WORKER);
    assertThat(waitingNarrow.isGranted(3)).isFalse();
    AsyncRequest newestWide =
        new AsyncRequest(ResourceSet.create(cpus(2)), ResourcePriority.DYNAMIC_WORKER);
    assertThat(newestWide.isGranted(4)).isFalse();
    second.release();
    assertThat(waitingNarrow.isGranted(4)).isTrue();

    waitingNarrow.release();
    running.release();
    newestWide.release();
    wideWorker.release();
    wideStandalone.release();
    assertThat(manager.inUse()).isFalse();
  }

  private void checkLoadOfOtherProcessesDoesNotStopActions(
      ResourceSet narrow, ResourceSet wide, Runnable endLoad) throws Exception {
    AsyncRequest wideRequest = new AsyncRequest(wide);
    assertThat(wideRequest.isGranted(1)).isFalse();
    AsyncRequest first = new AsyncRequest(narrow);
    assertThat(first.isGranted(2)).isTrue();
    // The load that is measured now stands for the first action too.
    manager.windowUpdate();
    AsyncRequest second = new AsyncRequest(narrow);
    assertThat(second.isGranted(2)).isFalse();

    first.release();
    assertThat(second.isGranted(2)).isTrue();
    manager.windowUpdate();
    AsyncRequest third = new AsyncRequest(narrow);
    assertThat(third.isGranted(2)).isFalse();

    endLoad.run();
    second.release();
    assertThat(wideRequest.isGranted(2)).isTrue();
    wideRequest.release();
    third.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_cpuLoadOfOtherProcessesDoesNotStopActions() throws Exception {
    preventStarvationWithTwoCpus();
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.5);

    checkLoadOfOtherProcessesDoesNotStopActions(
        ResourceSet.createWithRamCpu(100, 0.5),
        ResourceSet.createWithRamCpu(1000, 2),
        () -> when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.0));
  }

  @Test
  public void preventStarvation_memoryLoadOfOtherProcessesDoesNotStopActions() throws Exception {
    preventStarvationWithTwoCpus();
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ false,
        /* memoryLoadScheduling= */ true,
        Duration.ofSeconds(5));
    when(machineLoadProvider.getCurrentMemoryUsageMb()).thenReturn(700.0);

    checkLoadOfOtherProcessesDoesNotStopActions(
        ResourceSet.createWithRamCpu(100, 0),
        ResourceSet.createWithRamCpu(500, 0),
        () -> when(machineLoadProvider.getCurrentMemoryUsageMb()).thenReturn(0.0));
  }

  private void checkRoomBesideWaitingRequestIsUsed(String resource) throws Exception {
    manager.setAvailableResources(
        ResourceSet.create(
            ImmutableMap.of(ResourceSet.MEMORY, 10.0, ResourceSet.CPU, 10.0, "gpu", 10.0),
            /* localTestCount= */ 1));
    manager.setPreventLocalStarvation(true);
    AsyncRequest running = new AsyncRequest(ResourceSet.create(ImmutableMap.of(resource, 7.0)));
    assertThat(running.isGranted(1)).isTrue();
    // For CPUs, 60% of the amount is enough to start.
    double wideAmount = resource.equals(ResourceSet.CPU) ? 8 / 0.6 : 8;
    AsyncRequest wide = new AsyncRequest(ResourceSet.create(ImmutableMap.of(resource, wideAmount)));
    assertThat(wide.isGranted(1)).isFalse();

    AsyncRequest fits = new AsyncRequest(ResourceSet.create(ImmutableMap.of(resource, 1.5)));
    assertThat(fits.isGranted(2)).isTrue();
    // 1.5 is free, but the wide request would have to wait for more than 0.5 of it.
    AsyncRequest delays = new AsyncRequest(ResourceSet.create(ImmutableMap.of(resource, 1.0)));
    assertThat(delays.isGranted(2)).isFalse();

    running.release();
    assertThat(wide.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);

    wide.release();
    fits.release();
    delays.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_roomBesideWaitingRequestIsUsed_memory() throws Exception {
    checkRoomBesideWaitingRequestIsUsed(ResourceSet.MEMORY);
  }

  @Test
  public void preventStarvation_roomBesideWaitingRequestIsUsed_cpu() throws Exception {
    checkRoomBesideWaitingRequestIsUsed(ResourceSet.CPU);
  }

  @Test
  public void preventStarvation_roomBesideWaitingRequestIsUsed_extraResource() throws Exception {
    checkRoomBesideWaitingRequestIsUsed("gpu");
  }

  @Test
  public void preventStarvation_largeRequestIsNotDelayedByStreamOfSmallOnes() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(600, 0);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest large = new AsyncRequest(700, 0);
    assertThat(large.isGranted(1)).isFalse();

    AsyncRequest small = new AsyncRequest(150, 0);
    assertThat(small.isGranted(2)).isTrue();
    for (int i = 0; i < 10; i++) {
      AsyncRequest next = new AsyncRequest(150, 0);
      assertThat(next.isGranted(2)).isTrue();
      small.release();
      small = next;
    }

    running.release();
    assertThat(large.isGranted(1)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(0);
    large.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_runningRequestsThatFitBesideWaitingOneUseTheRoom()
      throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest first = new AsyncRequest(250, 0);
    assertThat(first.isGranted(1)).isTrue();
    AsyncRequest second = new AsyncRequest(250, 0);
    assertThat(second.isGranted(1)).isTrue();
    AsyncRequest large = new AsyncRequest(700, 0);
    assertThat(large.isGranted(1)).isFalse();
    AsyncRequest small = new AsyncRequest(100, 0);
    assertThat(small.isGranted(2)).isFalse();

    first.release();
    assertThat(large.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    second.release();
    large.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_severalLargeRequestsLeaveRoomAndGetTheirTurnInOrder()
      throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest first = new AsyncRequest(700, 0);
    assertThat(first.isGranted(1)).isTrue();
    AsyncRequest second = new AsyncRequest(700, 0);
    assertThat(second.isGranted(1)).isFalse();
    AsyncRequest third = new AsyncRequest(700, 0);
    assertThat(third.isGranted(2)).isFalse();

    AsyncRequest small = new AsyncRequest(300, 0);
    assertThat(small.isGranted(3)).isTrue();
    first.release();
    assertThat(second.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);

    small.release();
    AsyncRequest otherSmall = new AsyncRequest(300, 0);
    assertThat(otherSmall.isGranted(2)).isTrue();
    second.release();
    assertThat(third.isGranted(1)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(0);

    third.release();
    otherSmall.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestThatFindsTooLittleRoomIsNotPassedBySmallerOnes()
      throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(600, 0);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest large = new AsyncRequest(700, 0);
    assertThat(large.isGranted(1)).isFalse();
    AsyncRequest first = new AsyncRequest(200, 0);
    assertThat(first.isGranted(2)).isTrue();
    AsyncRequest second = new AsyncRequest(200, 0);
    assertThat(second.isGranted(2)).isFalse();
    AsyncRequest smaller = new AsyncRequest(100, 0);
    assertThat(smaller.isGranted(3)).isFalse();

    first.release();
    assertThat(second.isGranted(3)).isTrue();
    assertThat(smaller.isGranted(2)).isTrue();

    running.release();
    large.release();
    second.release();
    smaller.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestForMoreMemoryThanThereIsLeavesNoRoom() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setAllowOneActionOnResourceUnavailable(true);
    AsyncRequest running = new AsyncRequest(100, 0);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest oversized = new AsyncRequest(5000, 0);
    assertThat(oversized.isGranted(1)).isFalse();
    AsyncRequest small = new AsyncRequest(100, 0);
    assertThat(small.isGranted(2)).isFalse();

    running.release();
    assertThat(oversized.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    oversized.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  private void checkStreamOfFractionsDoesNotStarveLargeRequest(double small, double large)
      throws Exception {
    manager.setAvailableResources(
        ResourceSet.create(ImmutableMap.of("gpu", 1.0), /* localTestCount= */ 1));
    manager.setPreventLocalStarvation(true);
    ResourceSet smallAmount = ResourceSet.create(ImmutableMap.of("gpu", small));
    List<AsyncRequest> requests = new ArrayList<>();
    int running = (int) Math.round(1 / small) - 1;
    for (int i = 0; i < running; i++) {
      AsyncRequest request = new AsyncRequest(smallAmount);
      assertThat(request.isGranted(1)).isTrue();
      requests.add(request);
    }
    AsyncRequest largeRequest = new AsyncRequest(ResourceSet.create(ImmutableMap.of("gpu", large)));
    assertThat(largeRequest.isGranted(1)).isFalse();

    for (int i = 0; i < running - 1; i++) {
      AsyncRequest younger = new AsyncRequest(smallAmount);
      assertThat(younger.isGranted(i + 2)).isFalse();
      requests.add(younger);
      requests.get(i).release();
    }
    assertThat(largeRequest.isGranted(running)).isTrue();

    largeRequest.release();
    for (AsyncRequest request : requests.subList(running - 1, requests.size())) {
      request.release();
    }
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_streamOfFifthsDoesNotStarveLargeRequest() throws Exception {
    checkStreamOfFractionsDoesNotStarveLargeRequest(0.2, 0.8);
  }

  @Test
  public void preventStarvation_streamOfTenthsDoesNotStarveLargeRequest() throws Exception {
    checkStreamOfFractionsDoesNotStarveLargeRequest(0.1, 0.9);
  }

  /** Returns the first resource that {@code waiting} is missing next to {@code running}. */
  private static String firstMissing(
      ImmutableMap<String, Integer> available,
      ImmutableMap<String, Integer> waiting,
      Collection<ImmutableMap<String, Integer>> running) {
    for (String resource : available.keySet()) {
      int needed = waiting.get(resource);
      int used = running.stream().mapToInt(amounts -> amounts.get(resource)).sum();
      // 3/5 of the CPUs are enough to start. A request for more than there is runs alone.
      double necessary = resource.equals(ResourceSet.CPU) ? needed * 3 / 5.0 : needed;
      if (needed > 0 && used > 0 && used + necessary > available.get(resource) + 0.01) {
        return resource;
      }
    }
    throw new AssertionError("waits although it is missing nothing");
  }

  /** Counts in whole tenths or sevenths, which a double can't represent exactly. */
  @Test
  public void preventStarvation_oldestRequestNeverWaitsForOneThatPassedIt() throws Exception {
    long seed = 33858;
    Random random = new Random(seed);
    // In the order in which requests collect them.
    ImmutableList<String> resources =
        ImmutableList.of("fancyresource", "gpu", ResourceSet.MEMORY, ResourceSet.CPU);
    Map<String, Integer> passed = new HashMap<>();
    manager.setAllowOneActionOnResourceUnavailable(true);
    manager.setPreventLocalStarvation(true);
    for (int round = 0; round < 3000; round++) {
      int parts = random.nextBoolean() ? 10 : 7;
      ImmutableMap<String, Integer> available =
          Maps.toMap(resources, unused -> parts + random.nextInt(parts + 1));
      manager.setAvailableResources(toResourceSet(available, parts));
      Map<Integer, ResourceRequest> requests = new HashMap<>();
      Map<Integer, ImmutableMap<String, Integer>> amounts = new HashMap<>();
      Map<Integer, ResourceManager.ResourceLatch> waiting = new LinkedHashMap<>();
      List<Integer> running = new ArrayList<>();
      int oldest = -1;
      String missing = null;
      Set<Integer> startedBefore = ImmutableSet.of();

      for (int step = 0; step < 60; step++) {
        if (!running.isEmpty() && random.nextInt(5) < 2) {
          int ended = running.remove(random.nextInt(running.size()));
          manager.acquireResourceOwnership();
          manager.releaseResources(requests.get(ended), /* worker= */ null);
        } else {
          ImmutableMap<String, Integer> requested =
              Maps.toMap(
                  resources,
                  resource ->
                      switch (random.nextInt(6)) {
                        case 0, 1 -> 0;
                        case 2 -> 1 + random.nextInt(available.get(resource) + 1);
                        default -> 1 + random.nextInt(2);
                      });
          amounts.put(step, requested);
          requests.put(
              step,
              new ResourceRequest(
                  resourceOwner,
                  toResourceSet(requested, parts),
                  ResourcePriority.LOCAL,
                  /* getId= */ step));
          ResourceManager.ResourceLatch latch = manager.acquire(requests.get(step));
          if (latch.getLatch() != null) {
            waiting.put(step, latch);
          } else {
            running.add(step);
          }
        }
        for (int id : ImmutableList.copyOf(waiting.keySet())) {
          if (waiting.get(id).getLatch().getCount() == 0) {
            waiting.remove(id);
            running.add(id);
          }
        }
        if (waiting.isEmpty()) {
          oldest = -1;
          continue;
        }

        int nowOldest = waiting.keySet().iterator().next();
        ImmutableMap<String, Integer> needed = amounts.get(nowOldest);
        String nowMissing =
            firstMissing(available, needed, Collections2.transform(running, amounts::get));
        String where = String.format("seed %d, round %d, step %d", seed, round, step);
        if (nowOldest == oldest) {
          assertWithMessage("%s: keeps what it has collected", where)
              .that(resources.indexOf(nowMissing))
              .isAtLeast(resources.indexOf(missing));
        }
        if (nowOldest != oldest || !nowMissing.equals(missing)) {
          oldest = nowOldest;
          missing = nowMissing;
          startedBefore = ImmutableSet.copyOf(running);
        }
        List<ImmutableMap<String, Integer>> inTheWay = new ArrayList<>();
        for (int id : running) {
          if (startedBefore.contains(id)) {
            inTheWay.add(amounts.get(id));
          } else if (amounts.get(id).get(missing) > 0) {
            passed.merge(missing, 1, Integer::sum);
          }
        }
        assertWithMessage("%s: is missing the resource without those that passed it", where)
            .that(firstMissing(available, needed, inTheWay))
            .isEqualTo(missing);
      }
      manager.resetResourceUsage();
    }
    for (String resource : resources) {
      assertWithMessage(resource).that(passed.get(resource)).isGreaterThan(1000);
    }
  }

  private static ResourceSet toResourceSet(ImmutableMap<String, Integer> amounts, int parts) {
    return ResourceSet.create(
        ImmutableMap.copyOf(Maps.transformValues(amounts, amount -> (double) amount / parts)));
  }

  @Test
  public void preventStarvation_amountOfZeroDoesNotCountAsTooLargeForRoom() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setAllowOneActionOnResourceUnavailable(true);
    AsyncRequest running = new AsyncRequest(100, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest oversized = new AsyncRequest(5000, 0);
    assertThat(oversized.isGranted(1)).isFalse();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(2)).isFalse();

    AsyncRequest small = new AsyncRequest(0, 1);
    assertThat(small.isGranted(3)).isFalse();

    running.release();
    assertThat(oversized.isGranted(3)).isTrue();
    assertThat(wide.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    oversized.release();
    wide.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  private void checkRoomIsUsedWhileOthersWait(ResourceSet... others) throws Exception {
    manager.setAvailableResources(ResourceSet.createWithRamCpu(16000, 8));
    manager.setPreventLocalStarvation(true);
    AsyncRequest running = new AsyncRequest(250, 5);
    assertThat(running.isGranted(1)).isTrue();
    List<AsyncRequest> large = new ArrayList<>();
    large.add(new AsyncRequest(4000, 6));
    assertThat(large.get(0).isGranted(1)).isFalse();
    for (ResourceSet other : others) {
      large.add(new AsyncRequest(other));
      assertThat(large.getLast().isGranted(large.size())).isFalse();
    }

    AsyncRequest small = new AsyncRequest(250, 1);
    assertThat(small.isGranted(large.size() + 1)).isTrue();

    int waiting = large.size();
    for (AsyncRequest next : large) {
      running.release();
      assertThat(next.isGranted(waiting)).isTrue();
      waiting--;
      assertThat(manager.getWaitCount()).isEqualTo(waiting);
      AsyncRequest nextSmall = new AsyncRequest(250, 1);
      assertThat(nextSmall.isGranted(waiting + 1)).isTrue();
      small.release();
      small = nextSmall;
      running = next;
    }
    running.release();
    small.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestsTooLargeForRoomDoNotKeepAllMemory() throws Exception {
    ResourceSet large = ResourceSet.createWithRamCpu(4000, 6);
    checkRoomIsUsedWhileOthersWait(large, large, large);
  }

  @Test
  public void preventStarvation_requestTooLargeForRoomDoesNotBlockMemory() throws Exception {
    checkRoomIsUsedWhileOthersWait(ResourceSet.createWithRamCpu(13000, 6));
  }

  @Test
  public void preventStarvation_nobodyPassesRequestThatWaitsForLoadToFall() throws Exception {
    preventStarvationWithTwoCpus();
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    AsyncRequest running = new AsyncRequest(0, 1.9);
    assertThat(running.isGranted(1)).isTrue();
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.5);
    manager.windowUpdate();
    AsyncRequest waiting = new AsyncRequest(0, 1);
    assertThat(waiting.isGranted(1)).isFalse();

    AsyncRequest younger = new AsyncRequest(0, 0.4);
    assertThat(younger.isGranted(2)).isFalse();

    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(1.0);
    manager.windowUpdate();
    assertThat(waiting.isGranted(2)).isTrue();
    running.release();
    waiting.release();
    younger.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_allTestSlotsAreKeptForWaitingTest() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setAvailableResources(
        ResourceSet.create(
            ImmutableMap.of(ResourceSet.MEMORY, 1000.0, ResourceSet.CPU, 2.0),
            /* localTestCount= */ 10));
    AsyncRequest running = new AsyncRequest(ResourceSet.createWithLocalTestCount(7));
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(ResourceSet.createWithLocalTestCount(8));
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest narrow = new AsyncRequest(ResourceSet.createWithLocalTestCount(1));
    assertThat(narrow.isGranted(2)).isFalse();

    running.release();
    wide.release();
    narrow.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_oversizedRequestGetsItsTurn() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setAllowOneActionOnResourceUnavailable(true);
    AsyncRequest first = new AsyncRequest(0, 1);
    AsyncRequest second = new AsyncRequest(0, 1);
    assertThat(first.isGranted(1)).isTrue();
    assertThat(second.isGranted(1)).isTrue();
    AsyncRequest oversized = new AsyncRequest(0, 10);
    assertThat(oversized.isGranted(1)).isFalse();

    first.release();
    AsyncRequest younger = new AsyncRequest(0, 1);
    assertThat(younger.isGranted(2)).isFalse();

    second.release();
    assertThat(oversized.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    oversized.release();
    younger.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_oversizedTestGetsItsTurn() throws Exception {
    preventStarvationWithTwoCpus();
    manager.setAllowOneActionOnResourceUnavailable(true);
    AsyncRequest running = new AsyncRequest(ResourceSet.create(cpus(1), /* localTestCount= */ 1));
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest oversized = new AsyncRequest(ResourceSet.createWithLocalTestCount(5));
    assertThat(oversized.isGranted(1)).isFalse();
    AsyncRequest younger = new AsyncRequest(ResourceSet.createWithLocalTestCount(1));
    assertThat(younger.isGranted(2)).isFalse();

    running.release();
    assertThat(oversized.isGranted(2)).isTrue();
    assertThat(manager.getWaitCount()).isEqualTo(1);
    oversized.release();
    younger.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestWhoseWorkerFailsToStartBlocksNobody() throws Exception {
    preventStarvationWithTwoCpus();
    WorkerKey key = createWorkerKey("dummy");
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.hasAvailableQuota(key)).thenReturn(true);
    when(workerPool.borrowWorker(key)).thenThrow(new IOException("failed to start"));
    manager.setWorkerPool(workerPool);
    AsyncRequest running = new AsyncRequest(0, 2);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide =
        new AsyncRequest(ResourceSet.create(cpus(2), /* localTestCount= */ 0, key));
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest waiting = new AsyncRequest(0, 1);
    assertThat(waiting.isGranted(2)).isFalse();

    // Nothing else would make the manager look at the queue after this.
    running.release();

    assertThat(wide.failure()).hasMessageThat().isEqualTo("failed to start");
    waiting.release();
    AsyncRequest newRequest = new AsyncRequest(0, 2);
    newRequest.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_newRequestsGoOnAfterWorkerFailedToStart() throws Exception {
    preventStarvationWithTwoCpus();
    WorkerKey key = createWorkerKey("dummy");
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.hasAvailableQuota(key)).thenReturn(true);
    when(workerPool.borrowWorker(key)).thenThrow(new IOException("failed to start"));
    manager.setWorkerPool(workerPool);
    AsyncRequest running = new AsyncRequest(0, 2);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide =
        new AsyncRequest(ResourceSet.create(cpus(2), /* localTestCount= */ 0, key));
    assertThat(wide.isGranted(1)).isFalse();

    running.release();

    assertThat(wide.failure()).hasMessageThat().isEqualTo("failed to start");
    AsyncRequest first = new AsyncRequest(0, 1);
    AsyncRequest second = new AsyncRequest(0, 1);
    first.release();
    second.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestIsNotPassedByOneThatOnlyFitsOverallocated()
      throws Exception {
    preventStarvationWithTwoCpus();
    manager.initializeLoadFunctionality(
        machineLoadProvider,
        /* cpuLoadScheduling= */ true,
        /* memoryLoadScheduling= */ false,
        Duration.ofSeconds(5));
    AsyncRequest running = new AsyncRequest(0, 0.1);
    assertThat(running.isGranted(1)).isTrue();
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(2.0);
    AsyncRequest waiting = new AsyncRequest(0, 1);
    assertThat(waiting.isGranted(1)).isFalse();
    // The waiting request fits from now on, but gets its CPU only when the queue is processed.
    when(machineLoadProvider.getCurrentCpuUsage()).thenReturn(0.0);

    // Bazel would start it next to an action for one CPU, but not the other way round.
    AsyncRequest younger = new AsyncRequest(0, 1.4);
    assertThat(younger.isGranted(2)).isFalse();

    running.release();
    waiting.release();
    younger.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_interruptedRequestBlocksNobody() throws Exception {
    preventStarvationWithTwoCpus();
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest narrow = new AsyncRequest(0, 1);
    assertThat(narrow.isGranted(2)).isFalse();

    wide.interrupt();

    assertThat(narrow.isGranted(1)).isTrue();
    narrow.release();
    running.release();
    assertThat(manager.inUse()).isFalse();
  }

  @Test
  public void preventStarvation_requestIsInterruptedEvenIfOtherWorkerFailsToStart()
      throws Exception {
    preventStarvationWithTwoCpus();
    WorkerKey key = createWorkerKey("dummy");
    WorkerPool workerPool = mock(WorkerPool.class);
    when(workerPool.hasAvailableQuota(key)).thenReturn(true);
    when(workerPool.borrowWorker(key)).thenThrow(new IOException("failed to start"));
    manager.setWorkerPool(workerPool);
    AsyncRequest running = new AsyncRequest(0, 1);
    assertThat(running.isGranted(1)).isTrue();
    AsyncRequest wide = new AsyncRequest(0, 2);
    assertThat(wide.isGranted(1)).isFalse();
    AsyncRequest workerRequest =
        new AsyncRequest(ResourceSet.create(cpus(1), /* localTestCount= */ 0, key));
    assertThat(workerRequest.isGranted(2)).isFalse();

    wide.interrupt();

    assertThat(workerRequest.failure()).hasMessageThat().isEqualTo("failed to start");
    running.release();
    assertThat(manager.inUse()).isFalse();
  }

  synchronized boolean isAvailable(ResourceManager rm, double ram, double cpu, int localTestCount) {
    return rm.areResourcesAvailable(ResourceSet.create(ram, cpu, localTestCount));
  }

  private static class ResourceOwnerStub implements ActionExecutionMetadata {

    @Override
    @Nullable
    public String getProgressMessage() {
      throw new IllegalStateException();
    }

    @Override
    public ActionOwner getOwner() {
      throw new IllegalStateException();
    }

    @Override
    public boolean isShareable() {
      throw new IllegalStateException();
    }

    @Override
    public String prettyPrint() {
      throw new IllegalStateException();
    }

    @Override
    public String getMnemonic() {
      throw new IllegalStateException();
    }

    @Override
    public boolean inputsKnown() {
      throw new IllegalStateException();
    }

    @Override
    public boolean discoversInputs() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getTools() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getInputs() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getOriginalInputs() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getSchedulingDependencies() {
      throw new IllegalStateException();
    }

    @Override
    public Collection<String> getClientEnvironmentVariables() {
      throw new IllegalStateException();
    }

    @Override
    public ImmutableSet<Artifact> getOutputs() {
      throw new IllegalStateException();
    }

    @Override
    public Artifact getPrimaryInput() {
      throw new IllegalStateException();
    }

    @Override
    public Artifact getPrimaryOutput() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getMandatoryInputs() {
      throw new IllegalStateException();
    }

    @Override
    public NestedSet<Artifact> getInputFilesForExtraAction(
        ActionExecutionContext actionExecutionContext) {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    @Override
    public String getKey(
        ActionKeyContext actionKeyContext, @Nullable InputMetadataProvider inputMetadataProvider) {
      throw new IllegalStateException();
    }

    @Override
    @Nullable
    public String describeKey() {
      throw new IllegalStateException();
    }

    @Override
    public String describe() {
      return "ResourceOwnerStubAction";
    }

    @Override
    public ImmutableSet<Artifact> getMandatoryOutputs() {
      return ImmutableSet.of();
    }

    @Override
    public ImmutableMap<String, String> getExecProperties() {
      throw new IllegalStateException();
    }

    @Nullable
    @Override
    public PlatformInfo getExecutionPlatform() {
      throw new IllegalStateException();
    }
  }
}
