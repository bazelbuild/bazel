// Copyright 2021 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote.grpc;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;

import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import io.reactivex.rxjava3.core.Single;
import io.reactivex.rxjava3.plugins.RxJavaPlugins;
import io.reactivex.rxjava3.subjects.SingleSubject;
import java.io.IOException;
import java.util.Collections;
import java.util.HashSet;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link DynamicConnectionPool}. */
@RunWith(JUnit4.class)
public class DynamicConnectionPoolTest {
  private static final int UNLIMITED_CONNECTIONS = 0;

  private final AtomicReference<Throwable> rxGlobalThrowable = new AtomicReference<>();
  private final Connection connection0 = mock(Connection.class);
  private final Connection connection1 = mock(Connection.class);
  private final AtomicInteger attempts = new AtomicInteger();
  private final Single<Connection> connect =
      Single.fromSupplier(() -> attempts.getAndIncrement() == 0 ? connection0 : connection1);

  @Before
  public void setUp() {
    RxJavaPlugins.setErrorHandler(rxGlobalThrowable::set);
  }

  @After
  public void tearDown() throws Throwable {
    RxJavaPlugins.setErrorHandler(null);
    Throwable t = rxGlobalThrowable.get();
    if (t != null) {
      throw t;
    }
  }

  @Test
  public void rejectsNonpositiveConcurrencyPerConnection() {
    for (int limit : new int[] {0, -1}) {
      assertThrows(
          IllegalArgumentException.class, () -> new DynamicConnectionPool<>(connect, limit, 1));
    }
  }

  @Test
  public void withConnection_afterCompletion_reusesConnection() throws Exception {
    try (var pool = new DynamicConnectionPool<>(connect, 1, UNLIMITED_CONNECTIONS)) {
      var first = pool.withConnection(Futures::immediateFuture);
      var second = pool.withConnection(Futures::immediateFuture);

      assertThat(getDone(first)).isSameInstanceAs(connection0);
      assertThat(getDone(second)).isSameInstanceAs(connection0);
    }
    verify(connection0).close();
  }

  @Test
  public void withConnection_belowLimit_sharesActiveConnection() throws Exception {
    try (var pool = new DynamicConnectionPool<>(connect, 2, UNLIMITED_CONNECTIONS)) {
      var release = SettableFuture.<Void>create();
      var first =
          pool.withConnection(c -> Futures.transform(release, unused -> c, directExecutor()));
      var second = pool.withConnection(Futures::immediateFuture);

      assertThat(getDone(second)).isSameInstanceAs(connection0);
      release.set(null);
      assertThat(getDone(first)).isSameInstanceAs(connection0);
    }
  }

  @Test
  public void withConnection_atCapacityDuringSetup_usesAnotherConnection() throws Exception {
    var pending = SingleSubject.<Connection>create();
    var setup =
        Single.defer(() -> attempts.getAndIncrement() == 0 ? pending : Single.just(connection1));
    try (var pool = new DynamicConnectionPool<>(setup, 1, UNLIMITED_CONNECTIONS)) {
      var first = pool.withConnection(Futures::immediateFuture);
      var second = pool.withConnection(Futures::immediateFuture);

      assertThat(first.isDone()).isFalse();
      assertThat(getDone(second)).isSameInstanceAs(connection1);
      pending.onSuccess(connection0);
      assertThat(first.get(10, SECONDS)).isSameInstanceAs(connection0);
    }
  }

  @Test
  public void withConnection_atConnectionLimit_waitsForCapacity() throws Exception {
    try (var pool = new DynamicConnectionPool<>(connect, 1, 2)) {
      var first = pool.withConnection(unused -> SettableFuture.create());
      var second = pool.withConnection(unused -> SettableFuture.create());
      var waiting = pool.withConnection(Futures::immediateFuture);

      assertThat(waiting.isDone()).isFalse();
      assertThat(attempts.get()).isEqualTo(2);
      first.cancel(false);
      second.cancel(false);
      assertThat(waiting.get(10, SECONDS)).isAnyOf(connection0, connection1);
    }
  }

  @Test
  public void withConnection_parallelRequests_useDistinctConnections() throws Exception {
    int n = 200;
    var setup = Single.fromSupplier(() -> mock(Connection.class));
    try (var pool = new DynamicConnectionPool<>(setup, 1, UNLIMITED_CONNECTIONS);
        var executor = Executors.newFixedThreadPool(n)) {
      var inFlight = new CyclicBarrier(n);
      Callable<Connection> borrow =
          () ->
              getDone(
                  pool.withConnection(
                      c -> {
                        inFlight.await(10, SECONDS);
                        return Futures.immediateFuture(c);
                      }));

      var connections = new HashSet<Connection>();
      for (var request : executor.invokeAll(Collections.nCopies(n, borrow))) {
        connections.add(getDone(request));
      }
      assertThat(connections).hasSize(n);
    }
  }

  private static void assertClosed(ListenableFuture<?> request) {
    var error = assertThrows(ExecutionException.class, () -> request.get(10, SECONDS));
    assertThat(error).hasCauseThat().isInstanceOf(IllegalStateException.class);
    assertThat(error).hasCauseThat().hasMessageThat().contains("closed");
  }

  @Test
  public void closePool_noNewConnectionAllowed() throws IOException {
    var pool = new DynamicConnectionPool<>(connect, 1, UNLIMITED_CONNECTIONS);
    pool.close();

    assertClosed(pool.withConnection(Futures::immediateFuture));
    assertThat(attempts.get()).isEqualTo(0);
  }

  @Test
  public void closePool_cancelsPendingSetup() throws IOException {
    var pending = SingleSubject.<Connection>create();
    var pool = new DynamicConnectionPool<>(pending, 1, 1);
    var request = pool.withConnection(Futures::immediateFuture);
    var queued = pool.withConnection(Futures::immediateFuture);
    assertThat(pending.hasObservers()).isTrue();
    assertThat(queued.isDone()).isFalse();

    pool.close();

    assertThat(pending.hasObservers()).isFalse();
    assertClosed(request);
    assertClosed(queued);
  }

  @Test
  public void closeCancelsSetupEvenWhileFactoryIsSubscribing() throws Exception {
    var started = new CountDownLatch(1);
    var cancelled = new CountDownLatch(1);
    var release = new CountDownLatch(1);
    var setup =
        Single.<Connection>create(
            emitter -> {
              emitter.setCancellable(cancelled::countDown);
              started.countDown();
              release.await();
            });
    var pool = new DynamicConnectionPool<>(setup, 1, UNLIMITED_CONNECTIONS);
    try (var executor = Executors.newFixedThreadPool(2)) {
      var check =
          executor.submit(() -> assertClosed(pool.withConnection(Futures::immediateFuture)));
      try {
        assertThat(started.await(10, SECONDS)).isTrue();
        var close =
            executor.submit(
                () -> {
                  pool.close();
                  return null;
                });

        close.get(10, SECONDS);
        assertThat(cancelled.getCount()).isEqualTo(0);
      } finally {
        release.countDown();
      }
      check.get(10, SECONDS);
    }
  }

  @Test
  public void closePool_releasesEveryConnectionEvenIfOneCloseFails() throws Exception {
    var pool = new DynamicConnectionPool<>(connect, 1, UNLIMITED_CONNECTIONS);
    var held = pool.withConnection(unused -> SettableFuture.create());
    var second = pool.withConnection(Futures::immediateFuture);
    assertThat(getDone(second)).isSameInstanceAs(connection1);
    held.cancel(false);
    doThrow(new IOException()).when(connection0).close();
    doThrow(new IOException()).when(connection1).close();

    IOException failure = assertThrows(IOException.class, pool::close);

    verify(connection0).close();
    verify(connection1).close();
    assertThat(failure.getSuppressed()).hasLength(1);
  }
}
