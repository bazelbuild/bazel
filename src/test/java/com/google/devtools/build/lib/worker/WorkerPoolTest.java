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
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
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
  public void clonePrivatePoolDefaultsToOneInstanceUnlessExplicitlyConfigured() {
    WorkerKey privateKey = clonePrivateKey(0);
    WorkerKey ordinaryKey = createWorkerKey(fileSystem, "mnem", false);
    WorkerPoolImpl defaults =
        new WorkerPoolImpl(
            factoryMock, new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()));
    assertThat(defaults.getMaxTotalPerKey(privateKey)).isEqualTo(1);
    assertThat(defaults.getMaxTotalPerKey(ordinaryKey)).isEqualTo(4);
    assertThat(workerPool.getMaxTotalPerKey(privateKey)).isEqualTo(2);
    WorkerPoolImpl explicitAuto =
        new WorkerPoolImpl(
            factoryMock,
            new WorkerPoolConfig(
                ImmutableList.of(Maps.immutableEntry("mnem", (Integer) null)),
                ImmutableList.of()));
    assertThat(explicitAuto.getMaxTotalPerKey(privateKey)).isEqualTo(4);
  }

  @Test
  public void nativeClonePrivateSwcDefaultsToTwoButExplicitLimitWins() {
    WorkerKey nativeSwc = mock(WorkerKey.class);
    when(nativeSwc.isClonePrivate()).thenReturn(true);
    when(nativeSwc.getMnemonic()).thenReturn("SWCCompile");
    when(nativeSwc.getArgs()).thenReturn(ImmutableList.of(
        "external/swc/swcx-worker", "--clone-private-inline", "--persistent_worker"));
    WorkerPoolImpl defaults = new WorkerPoolImpl(
        factoryMock, new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()));
    assertThat(defaults.getMaxTotalPerKey(nativeSwc)).isEqualTo(2);

    WorkerPoolImpl explicit = new WorkerPoolImpl(
        factoryMock, new WorkerPoolConfig(
            ImmutableList.of(Maps.immutableEntry("SWCCompile", 1)), ImmutableList.of()));
    assertThat(explicit.getMaxTotalPerKey(nativeSwc)).isEqualTo(1);

    WorkerKey otherClonePrivate = mock(WorkerKey.class);
    when(otherClonePrivate.isClonePrivate()).thenReturn(true);
    when(otherClonePrivate.getMnemonic()).thenReturn("SWCCompile");
    when(otherClonePrivate.getArgs()).thenReturn(ImmutableList.of("tools/node", "--persistent_worker"));
    assertThat(defaults.getMaxTotalPerKey(otherClonePrivate)).isEqualTo(1);
  }

  @Test
  public void clonePrivateSwcAddonDefaultsToTwoButExplicitLimitWins() {
    String toolRoot = "bazel-out/darwin_arm64-opt-exec/bin/pkg/addon_worker_tools";
    PathFragment node = PathFragment.create(toolRoot + "/bin/node");
    PathFragment script = PathFragment.create(toolRoot + "/worker.js");
    WorkerKey addon = mock(WorkerKey.class);
    when(addon.isClonePrivate()).thenReturn(true);
    when(addon.getMnemonic()).thenReturn("SWCWorkerCompile");
    when(addon.getClonePrivateTarget()).thenReturn(Label.parseCanonicalUnchecked("//:worker"));
    when(addon.getEnv()).thenReturn(ImmutableMap.of(
        "BAZEL_BINDIR", ".", "TMPDIR", "/tmp"));
    when(addon.getArgs()).thenReturn(ImmutableList.of(node.getPathString(),
        "--preserve-symlinks-main", script.getPathString(), "--imports", "--cohort=//:worker",
        "--manifest=bazel-out/darwin_arm64-fastbuild/bin/pkg/worker.json", "--inline-output",
        "--private-input-root=../../inputs", "--persistent_worker"));
    when(addon.getClonePrivateTools()).thenReturn(new ToolBootstrapSnapshot(
        Map.of(node, new Tool(Kind.FILE, node, null, ByteString.copyFrom(new byte[32])),
            script, new Tool(Kind.FILE, script, null, ByteString.copyFrom(new byte[32]))),
        Map.of(node, 0100755, script, 0100644)));

    WorkerPoolImpl defaults = new WorkerPoolImpl(
        factoryMock, new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()));
    assertThat(defaults.getMaxTotalPerKey(addon)).isEqualTo(2);
    WorkerPoolImpl explicit = new WorkerPoolImpl(
        factoryMock, new WorkerPoolConfig(
            ImmutableList.of(Maps.immutableEntry("SWCWorkerCompile", 1)), ImmutableList.of()));
    assertThat(explicit.getMaxTotalPerKey(addon)).isEqualTo(1);
    when(addon.getMnemonic()).thenReturn("SWCWorkerCompileSmall");
    assertThat(new WorkerPoolImpl(factoryMock,
        new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()))
        .getMaxTotalPerKey(addon)).isEqualTo(1);
    when(addon.getMnemonic()).thenReturn("SWCWorkerCompile");
    ToolBootstrapSnapshot nonExecutable = new ToolBootstrapSnapshot(
        Map.of(node, new Tool(Kind.FILE, node, null, ByteString.copyFrom(new byte[32])),
            script, new Tool(Kind.FILE, script, null, ByteString.copyFrom(new byte[32]))),
        Map.of(node, 0100644, script, 0100644));
    when(addon.getClonePrivateTools()).thenReturn(nonExecutable);
    assertThat(new WorkerPoolImpl(factoryMock,
        new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()))
        .getMaxTotalPerKey(addon)).isEqualTo(1);
  }

  @Test
  public void clonePrivateDefaultQueuesAndReusesOneWorker() throws Exception {
    WorkerKey key = clonePrivateKey(0);
    WorkerPoolImpl defaults =
        new WorkerPoolImpl(
            factoryMock, new WorkerPoolConfig(ImmutableList.of(), ImmutableList.of()));
    Worker first = defaults.borrowWorker(key);
    TestThread next =
        new TestThread(
            () -> {
              Worker reused = defaults.borrowWorker(key);
              assertThat(reused).isSameInstanceAs(first);
              defaults.returnWorker(key, reused);
            });
    next.start();
    try {
      waitUntilWaiting(next);
      defaults.returnWorker(key, first);
      next.joinAndAssertState(5000);
      assertThat(defaults.getNumActive(key)).isEqualTo(0);
      verify(factoryMock, times(1)).create(key);
    } finally {
      next.interrupt();
      defaults.close();
    }
  }

  @Test
  public void testBorrow_failedCreationReleasesQuota() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    AtomicInteger attempts = new AtomicInteger();
    doAnswer(
            arg -> {
              if (attempts.getAndIncrement() < 8) {
                throw new IOException("worker creation failed");
              }
              return new TestWorker(
                  arg.getArgument(0),
                  workerIds++,
                  fileSystem.getPath("/workDir"),
                  fileSystem.getPath("/logDir"),
                  options);
            })
        .when(factoryMock)
        .create(workerKey);

    for (int i = 0; i < 8; i++) {
      assertThat(assertThrows(IOException.class, () -> workerPool.borrowWorker(workerKey)))
          .hasMessageThat()
          .isEqualTo("worker creation failed");
      assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
    }

    TestThread borrowThread =
        new TestThread(
            () -> {
              Worker worker = workerPool.borrowWorker(workerKey);
              assertThat(worker.getWorkerId()).isEqualTo(1);
              workerPool.returnWorker(workerKey, worker);
            });
    borrowThread.start();
    try {
      borrowThread.joinAndAssertState(5000);
    } finally {
      borrowThread.interrupt();
    }
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
    verify(factoryMock, times(9)).create(workerKey);
  }

  @Test
  public void testBorrow_failedCreationPassesQuotaToWaitingBorrower() throws Exception {
    WorkerKey workerKey = createWorkerKey(fileSystem, "mnem", false);
    Worker heldWorker = workerPool.borrowWorker(workerKey);
    CountDownLatch creationStarted = new CountDownLatch(1);
    CountDownLatch failCreation = new CountDownLatch(1);
    AtomicInteger attempts = new AtomicInteger();
    doAnswer(
            arg -> {
              if (attempts.getAndIncrement() == 0) {
                creationStarted.countDown();
                failCreation.await();
                throw new IOException("worker creation failed");
              }
              return new TestWorker(
                  arg.getArgument(0),
                  workerIds++,
                  fileSystem.getPath("/workDir"),
                  fileSystem.getPath("/logDir"),
                  options);
            })
        .when(factoryMock)
        .create(workerKey);

    TestThread failingBorrow =
        new TestThread(
            () ->
                assertThat(assertThrows(IOException.class, () -> workerPool.borrowWorker(workerKey)))
                    .hasMessageThat()
                    .isEqualTo("worker creation failed"));
    TestThread waitingBorrow =
        new TestThread(
            () -> {
              Worker worker = workerPool.borrowWorker(workerKey);
              assertThat(worker.getWorkerId()).isEqualTo(2);
              workerPool.returnWorker(workerKey, worker);
            });
    failingBorrow.start();
    try {
      assertThat(creationStarted.await(5, TimeUnit.SECONDS)).isTrue();
      waitingBorrow.start();
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
      while (waitingBorrow.getState() != Thread.State.WAITING && System.nanoTime() < deadline) {
        Thread.yield();
      }
      assertThat(waitingBorrow.getState()).isEqualTo(Thread.State.WAITING);
      failCreation.countDown();
      failingBorrow.joinAndAssertState(5000);
      waitingBorrow.joinAndAssertState(5000);
    } finally {
      failCreation.countDown();
      failingBorrow.interrupt();
      waitingBorrow.interrupt();
    }
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(1);
    workerPool.returnWorker(workerKey, heldWorker);
    assertThat(workerPool.getNumActive(workerKey)).isEqualTo(0);
  }

  @Test
  public void testBorrow_interruptedWaiterDoesNotKeepFailedCreationQuota() throws Exception {
    WorkerKey key = createWorkerKey(fileSystem, "mnem", false);
    Worker held = workerPool.borrowWorker(key);
    CountDownLatch creating = new CountDownLatch(1);
    CountDownLatch fail = new CountDownLatch(1);
    AtomicInteger attempts = new AtomicInteger();
    doAnswer(
            arg -> {
              if (attempts.getAndIncrement() == 0) {
                creating.countDown();
                fail.await();
                throw new IOException("creation failed");
              }
              return new TestWorker(
                  arg.getArgument(0), workerIds++, fileSystem.getPath("/workDir"),
                  fileSystem.getPath("/logDir"), options);
            })
        .when(factoryMock)
        .create(key);
    TestThread failing =
        new TestThread(
            () -> assertThrows(IOException.class, () -> workerPool.borrowWorker(key)));
    TestThread cancelled =
        new TestThread(
            () -> assertThrows(InterruptedException.class, () -> workerPool.borrowWorker(key)));
    failing.start();
    try {
      assertThat(creating.await(5, TimeUnit.SECONDS)).isTrue();
      cancelled.start();
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
      while (cancelled.getState() != Thread.State.WAITING && System.nanoTime() < deadline) {
        Thread.yield();
      }
      assertThat(cancelled.getState()).isEqualTo(Thread.State.WAITING);
      cancelled.interrupt();
      cancelled.joinAndAssertState(5000);
      fail.countDown();
      failing.joinAndAssertState(5000);
      assertThat(workerPool.getNumActive(key)).isEqualTo(1);

      TestThread next =
          new TestThread(
              () -> {
                Worker worker = workerPool.borrowWorker(key);
                workerPool.returnWorker(key, worker);
              });
      next.start();
      try {
        next.joinAndAssertState(5000);
      } finally {
        next.interrupt();
      }
    } finally {
      fail.countDown();
      failing.interrupt();
      cancelled.interrupt();
      workerPool.returnWorker(key, held);
    }
    assertThat(workerPool.getNumActive(key)).isEqualTo(0);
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
  public void testBorrow_handedWorkerUsesWaitingClonePrivateManifest() throws Exception {
    WorkerKey launchedKey = clonePrivateKey(0);
    WorkerKey currentKey = clonePrivateKey(1);
    assertThat(launchedKey).isEqualTo(currentKey);
    assertThat(launchedKey.getClonePrivateTools().sameManifest(currentKey.getClonePrivateTools()))
        .isFalse();
    validateClonePrivateManifest();
    Worker handed = workerPool.borrowWorker(launchedKey);
    Worker held = workerPool.borrowWorker(launchedKey);
    AtomicReference<Worker> borrowed = new AtomicReference<>();
    TestThread waiter = new TestThread(() -> borrowed.set(workerPool.borrowWorker(currentKey)));
    waiter.start();
    try {
      waitUntilWaiting(waiter);
      // This passes validation against launchedKey but not against the waiter's currentKey.
      workerPool.returnWorker(launchedKey, handed);
      waiter.joinAndAssertState(5000);
      assertThat(borrowed.get()).isNotSameInstanceAs(handed);
      assertThat(borrowed.get().getWorkerKey()).isSameInstanceAs(currentKey);
      assertThat(workerPool.getNumActive(currentKey)).isEqualTo(2);
      assertThat(workerPool.getIdleWorkers()).isEmpty();
      verify(factoryMock).destroyWorker(launchedKey, handed);
      workerPool.returnWorker(currentKey, borrowed.get());
      workerPool.returnWorker(launchedKey, held);
      assertThat(workerPool.getNumActive(currentKey)).isEqualTo(0);
    } finally {
      waiter.interrupt();
    }
  }

  @Test
  public void testRetireIdleClonePrivateWorkersPreservesOrdinaryWorkers() throws Exception {
    WorkerKey markedKey = clonePrivateKey(0);
    WorkerKey ordinaryKey = createWorkerKey(fileSystem, "mnem", false);
    Worker marked = workerPool.borrowWorker(markedKey);
    Worker ordinary = workerPool.borrowWorker(ordinaryKey);
    workerPool.returnWorker(markedKey, marked);
    workerPool.returnWorker(ordinaryKey, ordinary);

    ((WorkerPoolImpl) workerPool).retireIdleClonePrivateWorkers();

    verify(factoryMock).destroyWorker(markedKey, marked);
    assertThat(ordinary.getStatus().isKilled()).isFalse();
    assertThat(workerPool.getIdleWorkers()).containsExactly(ordinary.getWorkerId());
    assertThat(workerPool.borrowWorker(ordinaryKey)).isSameInstanceAs(ordinary);
    workerPool.returnWorker(ordinaryKey, ordinary);
  }

  @Test
  public void testBorrow_handedWorkerDestroyFailureTransfersReservation() throws Exception {
    WorkerKey launchedKey = clonePrivateKey(0);
    WorkerKey currentKey = clonePrivateKey(1);
    validateClonePrivateManifest();
    Worker handed = workerPool.borrowWorker(launchedKey);
    Worker held = workerPool.borrowWorker(launchedKey);
    doAnswer(
            args -> {
              throw new IllegalStateException("destroy failed");
            })
        .when(factoryMock)
        .destroyWorker(launchedKey, handed);
    TestThread first =
        new TestThread(
            () ->
                assertThat(
                        assertThrows(
                                IllegalStateException.class,
                                () -> workerPool.borrowWorker(currentKey))
                            .getMessage())
                    .isEqualTo("destroy failed"));
    AtomicReference<Worker> borrowed = new AtomicReference<>();
    TestThread second = new TestThread(() -> borrowed.set(workerPool.borrowWorker(currentKey)));
    first.start();
    try {
      waitUntilWaiting(first);
      second.start();
      waitUntilWaiting(second);
      workerPool.returnWorker(launchedKey, handed);
      first.joinAndAssertState(5000);
      second.joinAndAssertState(5000);
      assertThat(borrowed.get().getWorkerKey()).isSameInstanceAs(currentKey);
      assertThat(workerPool.getNumActive(currentKey)).isEqualTo(2);
      workerPool.returnWorker(currentKey, borrowed.get());
      workerPool.returnWorker(launchedKey, held);
      assertThat(workerPool.getNumActive(currentKey)).isEqualTo(0);
    } finally {
      first.interrupt();
      second.interrupt();
    }
  }

  private void validateClonePrivateManifest() {
    // This spy replaces factory.create(), so it does not record private-worker generations.
    doAnswer(
            args -> {
              WorkerKey requested = args.getArgument(0);
              Worker worker = args.getArgument(1);
              return worker.getStatus().isValid()
                  && requested.getClonePrivateTools()
                      .sameManifest(worker.getWorkerKey().getClonePrivateTools());
            })
        .when(factoryMock)
        .validateWorker(any(), any());
  }

  private static WorkerKey clonePrivateKey(int digestByte) {
    byte[] digest = new byte[32];
    digest[0] = (byte) digestByte;
    ToolBootstrapSnapshot snapshot =
        new ToolBootstrapSnapshot(
            Map.of(
                PathFragment.create("tools/node"),
                new Tool(
                    Kind.FILE,
                    PathFragment.create("bin/node"),
                    null,
                    ByteString.copyFrom(digest))));
    return createWorkerKey("mnem", fileSystem, false, true)
        .forClonePrivateTarget(Label.parseCanonicalUnchecked("//pkg:target"), "cfg-a", snapshot);
  }

  private static void waitUntilWaiting(TestThread thread) {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
    while (thread.getState() != Thread.State.WAITING && System.nanoTime() < deadline) {
      Thread.yield();
    }
    assertThat(thread.getState()).isEqualTo(Thread.State.WAITING);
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
}
