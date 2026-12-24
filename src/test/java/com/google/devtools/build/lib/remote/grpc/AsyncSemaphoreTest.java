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
package com.google.devtools.build.lib.remote.grpc;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static org.junit.Assert.assertThrows;

import com.google.common.util.concurrent.ListenableFuture;
import java.util.ArrayList;
import java.util.concurrent.Callable;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link AsyncSemaphore}. */
@RunWith(JUnit4.class)
public final class AsyncSemaphoreTest {
  @Test
  public void eachReleaseGrantsOnePermitInQueueOrder() throws Exception {
    var semaphore = new AsyncSemaphore(2);
    assertThat(semaphore.tryAcquire()).isTrue();
    getDone(semaphore.acquire());
    assertThat(semaphore.tryAcquire()).isFalse();

    var first = semaphore.acquire();
    var second = semaphore.acquire();
    assertThat(first.isDone()).isFalse();
    semaphore.release();
    getDone(first);
    assertThat(second.isDone()).isFalse();
    semaphore.release();
    getDone(second);
    assertThat(semaphore.tryAcquire()).isFalse();

    semaphore.release();
    semaphore.release();
    assertThat(semaphore.tryAcquire()).isTrue();
    assertThat(semaphore.tryAcquire()).isTrue();
    assertThat(semaphore.tryAcquire()).isFalse();
  }

  @Test
  public void cancellingQueuedRequestConsumesNoPermit() throws Exception {
    var semaphore = new AsyncSemaphore(1);
    getDone(semaphore.acquire());
    var first = semaphore.acquire();
    var second = semaphore.acquire();
    assertThat(first.cancel(false)).isTrue();

    semaphore.release();

    getDone(second);
    assertThat(second.cancel(false)).isFalse();
    assertThat(semaphore.tryAcquire()).isFalse();
  }

  @Test
  public void concurrentReleasesAndCancellationsGrantAllPermits() throws Exception {
    int capacity = 16;
    var semaphore = new AsyncSemaphore(capacity);
    for (int i = 0; i < capacity; i++) {
      getDone(semaphore.acquire());
    }

    var requests = new ArrayList<ListenableFuture<Void>>();
    var start = new CyclicBarrier(2 * capacity);
    Callable<Void> release =
        () -> {
          start.await();
          semaphore.release();
          return null;
        };
    var tasks = new ArrayList<Callable<Void>>();
    for (int i = 0; i < capacity; i++) {
      var cancellable = semaphore.acquire();
      requests.add(cancellable);
      requests.add(semaphore.acquire());
      tasks.add(release);
      tasks.add(
          () -> {
            start.await();
            cancellable.cancel(false);
            return null;
          });
    }

    try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      for (var result : executor.invokeAll(tasks)) {
        getDone(result);
      }
    }

    // There are enough non-cancelled requests to claim every returned permit.
    assertThat(requests.stream().filter(f -> f.state() == Future.State.SUCCESS).count())
        .isEqualTo(capacity);
    assertThat(semaphore.tryAcquire()).isFalse();
  }

  @Test
  public void grantListenerCanReturnPermitOutsideSemaphoreLock() throws Exception {
    var semaphore = new AsyncSemaphore(1);
    getDone(semaphore.acquire());
    var first = semaphore.acquire();
    var second = semaphore.acquire();
    first.addListener(
        () -> {
          assertThat(Thread.holdsLock(semaphore)).isFalse();
          semaphore.release();
        },
        directExecutor());

    semaphore.release();

    getDone(second);
    assertThat(semaphore.tryAcquire()).isFalse();
  }

  @Test
  public void listenerErrorDoesNotStrandQueue() throws Exception {
    var semaphore = new AsyncSemaphore(1);
    getDone(semaphore.acquire());
    var failure = new AssertionError("from listener");
    semaphore
        .acquire()
        .addListener(
            () -> {
              semaphore.release();
              throw failure;
            },
            directExecutor());
    var second = semaphore.acquire();

    assertThat(assertThrows(AssertionError.class, semaphore::release)).isSameInstanceAs(failure);

    getDone(second);
  }

  @Test
  public void closeDuringGrantFailsPendingAndFutureAcquisitions() throws Exception {
    var semaphore = new AsyncSemaphore(1);
    getDone(semaphore.acquire());
    var first = semaphore.acquire();
    var second = semaphore.acquire();
    first.addListener(
        () -> {
          semaphore.close();
          assertClosed(second);
          semaphore.release();
        },
        directExecutor());

    semaphore.release();
    semaphore.close();

    getDone(first);
    assertClosed(semaphore.acquire());
    assertThat(semaphore.tryAcquire()).isFalse();
  }

  private static void assertClosed(ListenableFuture<?> future) {
    assertThat(assertThrows(ExecutionException.class, () -> getDone(future)))
        .hasCauseThat()
        .isInstanceOf(IllegalStateException.class);
  }
}
