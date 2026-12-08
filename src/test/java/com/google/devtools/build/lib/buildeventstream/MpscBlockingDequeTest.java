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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit and concurrency tests for {@link MpscBlockingDeque}. */
@RunWith(JUnit4.class)
public final class MpscBlockingDequeTest {

  @Test
  public void fifoAndAddFirstOrdering() throws Exception {
    MpscBlockingDeque<String> queue = new MpscBlockingDeque<>();
    queue.addLast("a");
    queue.addLast("b");
    queue.addFirst("retry-2");
    queue.addFirst("retry-1");

    assertThat(queue.size()).isEqualTo(4);
    assertThat(queue.snapshot()).containsExactly("retry-1", "retry-2", "a", "b").inOrder();

    assertThat(queue.takeFirst()).isEqualTo("retry-1");
    assertThat(queue.takeFirst()).isEqualTo("retry-2");
    assertThat(queue.takeFirst()).isEqualTo("a");
    assertThat(queue.takeFirst()).isEqualTo("b");
    assertThat(queue.pollFirst()).isNull();
    assertThat(queue.size()).isEqualTo(0);
  }

  @Test
  public void pollFirstWithTimeoutExpiresAndWakesEarly() throws Exception {
    MpscBlockingDeque<String> queue = new MpscBlockingDeque<>();
    assertThat(queue.pollFirst(10, TimeUnit.MILLISECONDS)).isNull();

    ExecutorService producer = Executors.newSingleThreadExecutor();
    try {
      Future<?> producerFuture =
          producer.submit(
              () -> {
                try {
                  Thread.sleep(20);
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                }
                queue.addLast("woke-up");
              });
      assertThat(queue.pollFirst(5, TimeUnit.SECONDS)).isEqualTo("woke-up");
      producerFuture.get(5, TimeUnit.SECONDS);
    } finally {
      producer.shutdownNow();
    }
  }

  @Test
  public void takeFirstThrowsImmediatelyWhenAlreadyInterruptedEvenIfNonEmpty() {
    MpscBlockingDeque<String> queue = new MpscBlockingDeque<>();
    queue.addLast("item");

    Thread.currentThread().interrupt();
    try {
      assertThrows(InterruptedException.class, queue::takeFirst);
      assertThat(Thread.currentThread().isInterrupted()).isFalse();
      // Item should remain in the queue when interrupted before dequeue.
      assertThat(queue.pollFirst()).isEqualTo("item");
    } finally {
      Thread.interrupted();
    }
  }

  @Test
  public void takeFirstWakesOnInterruptWhileParked() throws Exception {
    MpscBlockingDeque<String> queue = new MpscBlockingDeque<>();
    CountDownLatch started = new CountDownLatch(1);
    AtomicBoolean interrupted = new AtomicBoolean();

    Thread consumer =
        new Thread(
            () -> {
              started.countDown();
              try {
                queue.takeFirst();
              } catch (InterruptedException e) {
                interrupted.set(true);
              }
            });
    consumer.start();
    assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();
    // Allow consumer to reach LockSupport.park.
    Thread.sleep(20);
    consumer.interrupt();
    consumer.join(5000);

    assertThat(consumer.isAlive()).isFalse();
    assertThat(interrupted.get()).isTrue();
  }

  @Test
  public void clearInboundDropsQueuedProducersOnly() {
    MpscBlockingDeque<String> queue = new MpscBlockingDeque<>();
    queue.addLast("in-1");
    queue.addLast("in-2");
    queue.addFirst("front-1");

    queue.clearInbound();

    assertThat(queue.pollFirst()).isEqualTo("front-1");
    assertThat(queue.pollFirst()).isNull();
  }

  @Test
  public void multiProducerSingleConsumerStressNoLostItemsOrWakeups() throws Exception {
    int numProducers = 8;
    int itemsPerProducer = 20_000;
    int totalItems = numProducers * itemsPerProducer;
    MpscBlockingDeque<Integer> queue = new MpscBlockingDeque<>();
    CountDownLatch startGate = new CountDownLatch(1);
    ExecutorService producers = Executors.newFixedThreadPool(numProducers);
    List<Future<?>> producerFutures = new ArrayList<>();

    try {
      for (int p = 0; p < numProducers; p++) {
        int base = p * itemsPerProducer;
        producerFutures.add(
            producers.submit(
                () -> {
                  try {
                    startGate.await();
                  } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return;
                  }
                  for (int i = 0; i < itemsPerProducer; i++) {
                    queue.addLast(base + i);
                    // Periodically yield so the consumer hits empty-queue park/unpark transitions.
                    if ((i & 0x3FF) == 0) {
                      Thread.yield();
                    }
                  }
                }));
      }

      startGate.countDown();

      BitSet seen = new BitSet(totalItems);
      int[] lastPerProducer = new int[numProducers];
      java.util.Arrays.fill(lastPerProducer, -1);

      for (int count = 0; count < totalItems; count++) {
        Integer value = queue.pollFirst(10, TimeUnit.SECONDS);
        assertThat(value).isNotNull();
        assertThat(seen.get(value)).isFalse();
        seen.set(value);

        // Verify strict per-producer FIFO ordering.
        int producerId = value / itemsPerProducer;
        int seq = value % itemsPerProducer;
        assertThat(seq).isEqualTo(lastPerProducer[producerId] + 1);
        lastPerProducer[producerId] = seq;
      }

      for (Future<?> f : producerFutures) {
        f.get(10, TimeUnit.SECONDS);
      }
      assertThat(seen.cardinality()).isEqualTo(totalItems);
      assertThat(queue.pollFirst()).isNull();
    } finally {
      producers.shutdownNow();
    }
  }
}
