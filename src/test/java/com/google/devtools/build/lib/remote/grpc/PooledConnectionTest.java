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
import static com.google.common.util.concurrent.Futures.catching;
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.Futures.transform;
import static com.google.common.util.concurrent.Futures.transformAsync;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.Future.State.SUCCESS;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;

import com.google.common.util.concurrent.AsyncFunction;
import com.google.common.util.concurrent.ForwardingListenableFuture.SimpleForwardingListenableFuture;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.remote.util.RxNoGlobalErrorsRule;
import io.grpc.Context;
import io.reactivex.rxjava3.core.Single;
import io.reactivex.rxjava3.subjects.SingleSubject;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Permit ownership and channel lifetime with a single pooled connection. */
@RunWith(JUnit4.class)
public final class PooledConnectionTest {
  @Rule public final RxNoGlobalErrorsRule rxNoGlobalErrorsRule = new RxNoGlobalErrorsRule();

  private static final AsyncFunction<Connection, String> RPC = conn -> immediateFuture("done");

  private final Connection connection = mock(Connection.class);
  private final SingleSubject<Connection> handshake = SingleSubject.create();

  @Test
  public void completionListenerCanImmediatelyStartNextRpc() throws Exception {
    var pool = new DynamicConnectionPool<>(Single.just(connection), 1, 1);
    var reply = SettableFuture.<String>create();
    var active = pool.withConnection(conn -> reply);
    var listener = transform(active, unused -> pool.withConnection(RPC).state(), directExecutor());

    reply.set("done");

    assertThat(getDone(listener)).isEqualTo(SUCCESS);
  }

  @Test
  public void rpcKeepsCallerContextAcrossHandshakeAndPermitWaits() throws Exception {
    Context.Key<String> rpcId = Context.key("rpc-id");
    AsyncFunction<Connection, String> readRpcId = unused -> immediateFuture(rpcId.get());
    try (var pool = new DynamicConnectionPool<>(handshake, 1, 1)) {
      var waitingForChannel =
          Context.current().withValue(rpcId, "a").call(() -> pool.withConnection(readRpcId));
      var waitingForPermit =
          Context.current().withValue(rpcId, "b").call(() -> pool.withConnection(readRpcId));
      assertThat(waitingForChannel.isDone()).isFalse();
      assertThat(waitingForPermit.isDone()).isFalse();

      handshake.onSuccess(connection);

      assertThat(waitingForChannel.get(10, SECONDS)).isEqualTo("a");
      assertThat(waitingForPermit.get(10, SECONDS)).isEqualTo("b");
    }
  }

  @Test
  public void rpcThatDeclinesCancellationKeepsItsPermit() throws Exception {
    try (var pool = new DynamicConnectionPool<>(Single.just(connection), 1, 1)) {
      var reply = SettableFuture.<String>create();
      var rpc =
          new SimpleForwardingListenableFuture<>(reply) {
            @Override
            public boolean cancel(boolean mayInterruptIfRunning) {
              return false;
            }
          };
      var active = pool.withConnection(unused -> rpc);

      active.cancel(true);
      var next = pool.withConnection(RPC);

      assertThat(next.isDone()).isFalse();
      reply.set("finished");
      assertThat(next.get(10, SECONDS)).isEqualTo("done");
    }
  }

  @Test
  public void blockedCompletionListenerDoesNotPreventAnotherGrant() throws Exception {
    try (var pool = new DynamicConnectionPool<>(Single.just(connection), 2, 1);
        var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      var held = pool.withConnection(unused -> SettableFuture.create());
      var otherHeld = pool.withConnection(unused -> SettableFuture.create());
      var first = pool.withConnection(RPC);
      var second = pool.withConnection(RPC);
      assertThat(first.isDone()).isFalse();
      assertThat(second.isDone()).isFalse();
      var inListener = new CountDownLatch(1);
      var listener =
          transformAsync(
              first,
              unused -> {
                inListener.countDown();
                return immediateFuture(second.get(10, SECONDS));
              },
              directExecutor());

      var release = executor.submit(() -> held.cancel(true));
      assertThat(inListener.await(10, SECONDS)).isTrue();
      otherHeld.cancel(true);

      assertThat(listener.get(10, SECONDS)).isEqualTo("done");
      assertThat(release.get(10, SECONDS)).isTrue();
    }
  }

  @Test
  public void queuedImmediateRpcsDoNotRecurseThroughReleases() throws Exception {
    try (var pool = new DynamicConnectionPool<>(Single.just(connection), 1, 1)) {
      var held = pool.withConnection(unused -> SettableFuture.create());
      for (int i = 0; i < 10_000; i++) {
        var unused = pool.withConnection(RPC);
      }
      var last = pool.withConnection(RPC);

      held.cancel(true);

      assertThat(last.get(10, SECONDS)).isEqualTo("done");
    }
  }

  @Test
  public void failureListenerCanRetryWhenStartingRpcThrows() throws Exception {
    var pool = new DynamicConnectionPool<>(handshake, 1, 1);
    var failed =
        pool.withConnection(
            conn -> {
              throw new IOException();
            });
    var retry =
        catching(
            failed,
            IOException.class,
            unused -> pool.withConnection(RPC).state(),
            directExecutor());

    handshake.onSuccess(connection);

    assertThat(retry.get(10, SECONDS)).isEqualTo(SUCCESS);
  }

  @Test
  public void cancellationSkipsQueuedWorkAndStopsActiveWorkBeforeReusingSlot() throws Exception {
    var pool = new DynamicConnectionPool<>(Single.just(connection), 1, 1);
    var reply = SettableFuture.<String>create();
    var active = pool.withConnection(conn -> reply);
    var queuedWork = new AtomicBoolean();
    var queued =
        pool.withConnection(
            conn -> {
              queuedWork.set(true);
              return immediateFuture("queued");
            });
    assertThat(queued.cancel(false)).isTrue();
    var next = pool.withConnection(conn -> immediateFuture(reply.isCancelled()));

    active.cancel(true);

    assertThat(next.get(10, SECONDS)).isTrue();
    assertThat(queuedWork.get()).isFalse();
  }

  @Test
  public void cancellationInsideOperationHoldsSlotUntilReturnedWorkIsCancelled() throws Exception {
    var pool = new DynamicConnectionPool<>(handshake, 1, 1);
    var reply = SettableFuture.<String>create();
    var first = new AtomicReference<ListenableFuture<String>>();
    first.set(
        pool.withConnection(
            conn -> {
              first.get().cancel(true);
              return reply;
            }));
    var next = pool.withConnection(conn -> immediateFuture(reply.isCancelled()));

    handshake.onSuccess(connection);

    assertThat(next.get(10, SECONDS)).isTrue();
  }

  @Test
  public void handshakeRemainsSharedAcrossCancellations() throws Exception {
    var attempts = new AtomicInteger();
    var connect = handshake.doOnSubscribe(unused -> attempts.incrementAndGet());
    var pool = new DynamicConnectionPool<>(connect, 2, 1);
    var first = pool.withConnection(RPC);
    var second = pool.withConnection(RPC);

    first.cancel(false);
    assertThat(second.isDone()).isFalse();
    second.cancel(false);
    assertThat(handshake.hasObservers()).isTrue();

    var active = pool.withConnection(conn -> SettableFuture.create());
    var next = pool.withConnection(RPC);
    handshake.onSuccess(connection);
    assertThat(next.get(10, SECONDS)).isEqualTo("done");
    assertThat(attempts.get()).isEqualTo(1);
    active.cancel(false);
  }

  @Test
  public void cancellingAsPermitArrivesReturnsPermitExactlyOnce() throws Exception {
    var waiting = new AtomicReference<ListenableFuture<String>>();
    var setups =
        List.of(
                handshake,
                Single.fromCallable(
                    () -> {
                      waiting.get().cancel(true);
                      return connection;
                    }))
            .iterator();
    var pool = new DynamicConnectionPool<>(Single.defer(setups::next), 1, 1);
    var first = pool.withConnection(RPC);
    waiting.set(pool.withConnection(RPC));

    // Returning the first permit wakes the second request, which cancels during its setup.
    var failure = new IOException();
    handshake.onError(failure);

    assertThat(assertThrows(ExecutionException.class, () -> first.get(10, SECONDS)))
        .hasCauseThat()
        .isSameInstanceAs(failure);
    assertThrows(CancellationException.class, () -> waiting.get().get(10, SECONDS));
    var reply = SettableFuture.<String>create();
    assertOneSlot(pool, pool.withConnection(conn -> reply), reply);
  }

  @Test
  public void cancellingFailedCallerFromNextRpcDoesNotAddSlot() throws Exception {
    var setups = List.of(handshake, Single.just(connection)).iterator();
    var pool = new DynamicConnectionPool<>(Single.defer(setups::next), 1, 1);
    var first = pool.withConnection(RPC);
    var reply = SettableFuture.<String>create();
    var second =
        pool.withConnection(
            conn -> {
              first.cancel(true);
              return reply;
            });

    handshake.onError(new IOException());

    assertOneSlot(pool, second, reply);
  }

  private static void assertOneSlot(
      DynamicConnectionPool<Connection> pool,
      ListenableFuture<String> active,
      SettableFuture<String> reply)
      throws Exception {
    var next = pool.withConnection(RPC);
    assertThat(next.isDone()).isFalse();
    reply.set("active");
    assertThat(active.get(10, SECONDS)).isEqualTo("active");
    assertThat(next.get(10, SECONDS)).isEqualTo("done");
  }

  @Test
  public void permitReservedBeforeCloseCannotOpenChannelAfterClose() throws IOException {
    var attempts = new AtomicInteger();
    var single =
        new PooledConnection<>(handshake.doOnSubscribe(unused -> attempts.incrementAndGet()), 1);
    var reserved = single.permits.acquire();

    single.close();

    assertClosed(single.start(reserved, RPC));
    assertThat(attempts.get()).isEqualTo(0);
  }

  @Test
  public void closeDuringDeliveryDiscardsChannel() {
    var pool = new AtomicReference<DynamicConnectionPool<Connection>>();
    var connect = handshake.doOnSuccess(unused -> pool.get().close());
    pool.set(new DynamicConnectionPool<>(connect, 1, 1));
    var result = pool.get().withConnection(RPC);

    handshake.onSuccess(connection);

    assertClosed(result);
    verify(connection).discard();
  }

  private static void assertClosed(ListenableFuture<?> result) {
    assertThat(assertThrows(ExecutionException.class, () -> result.get(10, SECONDS)))
        .hasCauseThat()
        .isInstanceOf(IllegalStateException.class);
  }
}
