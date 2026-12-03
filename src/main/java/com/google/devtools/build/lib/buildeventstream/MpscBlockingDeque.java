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
package com.google.devtools.build.lib.buildeventstream;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.Iterables;
import java.util.ArrayDeque;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.LockSupport;
import javax.annotation.Nullable;

/**
 * A lock-free, unbounded multi-producer single-consumer (MPSC) blocking deque.
 *
 * <p>Multiple producer threads may concurrently append to the tail via {@link #addLast(Object)}
 * without acquiring any lock. Exactly one consumer thread may call {@link #addFirst(Object)},
 * {@link #pollFirst()}, {@link #pollFirst(long, TimeUnit)}, {@link #takeFirst()}, {@link #size()},
 * and {@link #snapshot()}.
 *
 * <p>Consumer-side {@link #addFirst(Object)} pushes items to a consumer-local {@link ArrayDeque}
 * that is always drained before the shared {@link ConcurrentLinkedQueue}, supporting zero-lock
 * retry re-queuing on the consumer thread.
 */
public final class MpscBlockingDeque<E> {

  private final ConcurrentLinkedQueue<E> inbound = new ConcurrentLinkedQueue<>();
  private final ArrayDeque<E> front = new ArrayDeque<>();

  // Non-null only while the single consumer thread is parking (or about to park) on an empty
  // queue. In steady-state non-empty operation this stays null so producers only perform a shared
  // volatile read with no cache-line invalidation.
  private final AtomicReference<Thread> parkedConsumer = new AtomicReference<>();

  /** Appends {@code item} to the tail of the queue. Thread-safe for multiple concurrent producers. */
  public void addLast(E item) {
    checkNotNull(item);
    inbound.offer(item);
    Thread waiter = parkedConsumer.get();
    if (waiter != null && parkedConsumer.compareAndSet(waiter, null)) {
      LockSupport.unpark(waiter);
    }
  }

  /**
   * Clears all pending items from the shared producer-to-consumer inbound queue.
   *
   * <p>Thread-safe to invoke from any thread; does not touch the consumer-local front deque.
   */
  public void clearInbound() {
    inbound.clear();
  }

  /**
   * Prepends {@code item} to the front of the queue. Must only be called by the single consumer
   * thread.
   */
  public void addFirst(E item) {
    checkNotNull(item);
    front.addFirst(item);
  }

  /**
   * Removes and returns the first element, or {@code null} if empty. Must only be called by the
   * single consumer thread.
   */
  @Nullable
  public E pollFirst() {
    E item = front.pollFirst();
    return item != null ? item : inbound.poll();
  }

  /**
   * Removes and returns the first element, blocking until an element becomes available or the
   * consumer thread is interrupted. Must only be called by the single consumer thread.
   */
  public E takeFirst() throws InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    E item = pollFirst();
    if (item != null) {
      return item;
    }
    Thread current = Thread.currentThread();
    while (true) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      // Publish waiter before re-polling inbound (Dekker ordering via volatile store + CAS/load).
      parkedConsumer.set(current);
      item = inbound.poll();
      if (item != null) {
        parkedConsumer.set(null);
        return item;
      }
      if (Thread.interrupted()) {
        parkedConsumer.set(null);
        throw new InterruptedException();
      }
      LockSupport.park(this);
      parkedConsumer.set(null);
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      item = inbound.poll();
      if (item != null) {
        return item;
      }
    }
  }

  /**
   * Removes and returns the first element, waiting up to the specified timeout if necessary. Must
   * only be called by the single consumer thread.
   */
  @Nullable
  public E pollFirst(long timeout, TimeUnit unit) throws InterruptedException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    E item = pollFirst();
    if (item != null) {
      return item;
    }
    long timeoutNanos = unit.toNanos(timeout);
    if (timeoutNanos <= 0L) {
      return null;
    }
    long deadline = System.nanoTime() + timeoutNanos;
    Thread current = Thread.currentThread();
    while (true) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      parkedConsumer.set(current);
      item = inbound.poll();
      if (item != null) {
        parkedConsumer.set(null);
        return item;
      }
      long remainingNanos = deadline - System.nanoTime();
      if (remainingNanos <= 0L) {
        parkedConsumer.set(null);
        return inbound.poll();
      }
      if (Thread.interrupted()) {
        parkedConsumer.set(null);
        throw new InterruptedException();
      }
      LockSupport.parkNanos(this, remainingNanos);
      parkedConsumer.set(null);
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      item = inbound.poll();
      if (item != null) {
        return item;
      }
      if (deadline - System.nanoTime() <= 0L) {
        return null;
      }
    }
  }

  /**
   * Returns an approximate count of queued elements (O(N) in inbound queue size; intended for
   * diagnostics/logging only). Must only be called by the single consumer thread.
   */
  public int size() {
    return front.size() + inbound.size();
  }

  /**
   * Returns a weakly consistent view of elements in dequeue order for diagnostics/logging. Must
   * only be called by the single consumer thread.
   */
  public Iterable<E> snapshot() {
    return Iterables.concat(front, inbound);
  }
}
