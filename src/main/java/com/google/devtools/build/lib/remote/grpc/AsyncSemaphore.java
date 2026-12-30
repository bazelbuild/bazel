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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import java.io.Closeable;
import java.util.LinkedHashSet;
import java.util.List;
import javax.annotation.concurrent.GuardedBy;

/**
 * Transfers one permit per release. A release can complete a pending acquisition inline. The pool
 * schedules queued RPCs separately so their callbacks never run inside another call's release.
 */
@ThreadSafe
final class AsyncSemaphore implements Closeable {
  // Insertion order for grants, constant-time removal on cancellation.
  @GuardedBy("this")
  private final LinkedHashSet<SettableFuture<Void>> waiters = new LinkedHashSet<>();

  @GuardedBy("this")
  private int permits;

  @GuardedBy("this")
  private boolean closed; // Implies permits == 0; subsequent releases are ignored.

  AsyncSemaphore(int permits) {
    checkArgument(permits >= 0);
    this.permits = permits;
  }

  synchronized boolean tryAcquire() {
    if (permits == 0) {
      return false;
    }
    permits--;
    return true;
  }

  /**
   * Success obliges the caller to release once. Cancelling a pending acquisition takes no permit.
   */
  synchronized ListenableFuture<Void> acquire() {
    if (tryAcquire()) {
      return immediateVoidFuture();
    }
    if (closed) {
      return immediateFailedFuture(new IllegalStateException("closed"));
    }
    var waiter = SettableFuture.<Void>create();
    waiters.add(waiter);
    waiter.addListener(
        () -> {
          if (waiter.isCancelled()) {
            synchronized (this) {
              waiters.remove(waiter);
            }
          }
        },
        directExecutor());
    return waiter;
  }

  void release() {
    while (true) {
      SettableFuture<Void> waiter;
      synchronized (this) {
        if (closed) {
          return;
        }
        if (waiters.isEmpty()) {
          permits++;
          return;
        }
        waiter = waiters.removeFirst();
      }
      if (waiter.set(null)) {
        return;
      }
      // The waiter was cancelled after removal. Offer the permit to the next waiter.
    }
  }

  @Override
  public void close() {
    List<SettableFuture<Void>> pending;
    synchronized (this) {
      closed = true;
      permits = 0;
      pending = List.copyOf(waiters);
      waiters.clear();
    }
    for (var waiter : pending) {
      waiter.setException(new IllegalStateException("closed"));
    }
  }
}
