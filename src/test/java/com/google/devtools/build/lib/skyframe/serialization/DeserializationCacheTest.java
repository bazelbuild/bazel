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
package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint.getFingerprintForTesting;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import com.google.common.testing.GcFinalization;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class DeserializationCacheTest {

  @Test
  public void resizeAndOverwrite() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    int entryCount = 4_000;
    List<Object> strongValues = new ArrayList<>(entryCount);

    for (int i = 0; i < entryCount; i++) {
      PackedFingerprint fp = new PackedFingerprint(i, i * 31L);
      Object value = new Object();
      strongValues.add(value);
      assertThat(cache.putIfAbsent(fp, value)).isNull();
    }
    assertThat(cache.sizeForTesting()).isEqualTo(entryCount);

    // Verify hits and overwrites.
    for (int i = 0; i < entryCount; i++) {
      PackedFingerprint fp = new PackedFingerprint(i, i * 31L);
      Object expected = strongValues.get(i);
      assertThat(cache.putIfAbsent(fp, new Object())).isSameInstanceAs(expected);

      Object replacement = new Object();
      strongValues.set(i, replacement);
      cache.put(fp, replacement);
      assertThat(cache.putIfAbsent(fp, new Object())).isSameInstanceAs(replacement);
    }
    assertThat(cache.sizeForTesting()).isEqualTo(entryCount);
  }

  @Test(timeout = 30000)
  public void gcExpungesEntriesWithoutCountDrift() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    PackedFingerprint liveFp = new PackedFingerprint(1L, 2L);
    PackedFingerprint overwrittenFp = new PackedFingerprint(3L, 4L);
    PackedFingerprint ephemeralFp = new PackedFingerprint(5L, 6L);

    Object liveValue = new Object();
    assertThat(cache.putIfAbsent(liveFp, liveValue)).isNull();

    // Overwrite an entry before its old value is collected to ensure GC of the old value and
    // cleanUp() leave the replacement intact with an accurate slot count.
    Object overwrittenOld = new Object();
    Object overwrittenNew = new Object();
    assertThat(cache.putIfAbsent(overwrittenFp, overwrittenOld)).isNull();
    cache.put(overwrittenFp, overwrittenNew);
    WeakReference<Object> overwrittenOldRef = new WeakReference<>(overwrittenOld);
    overwrittenOld = null;

    Object ephemeralValue = new Object();
    assertThat(cache.putIfAbsent(ephemeralFp, ephemeralValue)).isNull();
    WeakReference<Object> ephemeralRef = new WeakReference<>(ephemeralValue);
    ephemeralValue = null;

    GcFinalization.awaitClear(overwrittenOldRef);
    GcFinalization.awaitClear(ephemeralRef);

    cache.cleanUp();
    assertThat(cache.sizeForTesting()).isEqualTo(2);
    assertThat(cache.putIfAbsent(liveFp, new Object())).isSameInstanceAs(liveValue);
    assertThat(cache.putIfAbsent(overwrittenFp, new Object())).isSameInstanceAs(overwrittenNew);

    Object reinserted = new Object();
    assertThat(cache.putIfAbsent(ephemeralFp, reinserted)).isNull();
    assertThat(cache.putIfAbsent(ephemeralFp, new Object())).isSameInstanceAs(reinserted);
    assertThat(cache.sizeForTesting()).isEqualTo(3);
  }

  @Test
  public void distinguishesFingerprintsMatchingOnlyLoOrOnlyHi() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    // XORing with (1L << 32) | 1L preserves Long.hashCode, forcing probe-chain collisions so
    // matches() must compare fingerprintLo and fingerprintHi independently.
    long sameHashDelta = (1L << 32) | 1L;
    PackedFingerprint base = new PackedFingerprint(1L, 2L);
    PackedFingerprint sameLoDiffHi = new PackedFingerprint(1L, 2L ^ sameHashDelta);
    PackedFingerprint diffLoSameHi = new PackedFingerprint(1L ^ sameHashDelta, 2L);
    Object baseVal = new Object();
    Object sameLoVal = new Object();
    Object sameHiVal = new Object();

    cache.put(base, baseVal);
    cache.put(sameLoDiffHi, sameLoVal);
    cache.put(diffLoSameHi, sameHiVal);

    assertThat(cache.putIfAbsent(base, new Object())).isSameInstanceAs(baseVal);
    assertThat(cache.putIfAbsent(sameLoDiffHi, new Object())).isSameInstanceAs(sameLoVal);
    assertThat(cache.putIfAbsent(diffLoSameHi, new Object())).isSameInstanceAs(sameHiVal);
  }

  private static PackedFingerprint collidingZeroHashFingerprint(int id) {
    long hi = ((long) id << 32) | (id & 0xFFFFFFFFL);
    return new PackedFingerprint(0L, hi);
  }

  @Test(timeout = 30000)
  public void probesPastAndReusesGcTombstonesWithoutCleanUp() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    PackedFingerprint fp1 = collidingZeroHashFingerprint(1);
    PackedFingerprint fp2 = collidingZeroHashFingerprint(2);
    PackedFingerprint fp3 = collidingZeroHashFingerprint(3);
    Object v1 = new Object();
    Object v2 = new Object();
    cache.put(fp1, v1);
    cache.put(fp2, v2);
    WeakReference<Object> v1Ref = new WeakReference<>(v1);
    v1 = null;

    GcFinalization.awaitClear(v1Ref);

    // Without cleanUp(), fp1's slot is a tombstone ahead of live fp2 in the same probe chain.
    assertThat(cache.putIfAbsent(fp2, new Object())).isSameInstanceAs(v2);
    Object v2Replacement = new Object();
    cache.put(fp2, v2Replacement);
    assertThat(cache.putIfAbsent(fp2, new Object())).isSameInstanceAs(v2Replacement);
    assertThat(cache.sizeForTesting()).isEqualTo(2);

    // Inserting a new colliding key reuses fp1's tombstone slot without growing usedSlots.
    Object v3 = new Object();
    assertThat(cache.putIfAbsent(fp3, v3)).isNull();
    assertThat(cache.sizeForTesting()).isEqualTo(2);
    assertThat(cache.putIfAbsent(fp2, new Object())).isSameInstanceAs(v2Replacement);
    assertThat(cache.putIfAbsent(fp3, new Object())).isSameInstanceAs(v3);
  }

  @Test(timeout = 30000)
  public void compactsTombstonesInPlaceOnRehash() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    // Initial capacity is 8 (rehash threshold 5). Place live0 + 3 ephemeral colliding entries in
    // slots 0..3, let the 3 ephemeral entries be GC'd, then insert into slot 4 to trigger rehash.
    PackedFingerprint fp0 = collidingZeroHashFingerprint(0);
    PackedFingerprint fp4 = new PackedFingerprint(0L, 4L);
    Object live0 = new Object();
    cache.put(fp0, live0);

    List<WeakReference<Object>> ephemeralRefs = new ArrayList<>();
    for (int i = 1; i <= 3; i++) {
      Object ephemeral = new Object();
      cache.put(collidingZeroHashFingerprint(i), ephemeral);
      ephemeralRefs.add(new WeakReference<>(ephemeral));
    }
    for (WeakReference<Object> ref : ephemeralRefs) {
      GcFinalization.awaitClear(ref);
    }
    assertThat(cache.sizeForTesting()).isEqualTo(4);

    Object live1 = new Object();
    assertThat(cache.putIfAbsent(fp4, live1)).isNull();
    assertThat(cache.sizeForTesting()).isEqualTo(2);
    assertThat(cache.putIfAbsent(fp0, new Object())).isSameInstanceAs(live0);
    assertThat(cache.putIfAbsent(fp4, new Object())).isSameInstanceAs(live1);
  }

  @Test(timeout = 30000)
  public void concurrentPutIfAbsentPutAndResize() throws Exception {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 2);
    int threads = 8;
    int keyCount = 2_000;
    Object[] finalValues = new Object[keyCount];
    PackedFingerprint[] fingerprints = new PackedFingerprint[keyCount];
    for (int k = 0; k < keyCount; k++) {
      finalValues[k] = new Object();
      fingerprints[k] = getFingerprintForTesting("key-" + k);
    }

    ExecutorService executor = Executors.newFixedThreadPool(threads);
    try {
      CountDownLatch start = new CountDownLatch(1);
      List<Callable<Void>> tasks = new ArrayList<>();
      for (int t = 0; t < threads; t++) {
        int threadId = t;
        tasks.add(() -> {
          start.await();
          for (int k = 0; k < keyCount; k++) {
            int key = (k + threadId * 131) % keyCount;
            PackedFingerprint fp = fingerprints[key];
            SettableFuture<Object> op = SettableFuture.create();
            Object prev = cache.putIfAbsent(fp, op);
            if (prev == null) {
              // Claimer simulates completing the fetch and unwrapping into the final value.
              op.set(finalValues[key]);
              cache.put(fp, finalValues[key]);
            } else if (prev instanceof ListenableFuture<?> future) {
              assertThat(future.get()).isSameInstanceAs(finalValues[key]);
            } else {
              assertThat(prev).isSameInstanceAs(finalValues[key]);
            }
          }
          return null;
        });
      }

      List<Future<Void>> futures = new ArrayList<>();
      for (Callable<Void> task : tasks) {
        futures.add(executor.submit(task));
      }
      start.countDown();
      for (Future<Void> future : futures) {
        future.get();
      }
    } finally {
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }

    assertThat(cache.sizeForTesting()).isEqualTo(keyCount);
    for (int k = 0; k < keyCount; k++) {
      assertThat(cache.putIfAbsent(fingerprints[k], new Object())).isSameInstanceAs(finalValues[k]);
    }
  }

  @Test
  public void segmentCountValidationAndDefaultSharding() {
    assertThrows(IllegalArgumentException.class, () -> new DeserializationCache(0));
    assertThrows(IllegalArgumentException.class, () -> new DeserializationCache(-1));
    assertThrows(IllegalArgumentException.class, () -> new DeserializationCache(3));
    assertThrows(IllegalArgumentException.class, () -> new DeserializationCache(8192));

    DeserializationCache defaultCache = new DeserializationCache();
    PackedFingerprint key = getFingerprintForTesting("key");
    assertThrows(NullPointerException.class, () -> defaultCache.putIfAbsent(key, null));
    assertThrows(NullPointerException.class, () -> defaultCache.put(key, null));

    for (DeserializationCache cache :
        new DeserializationCache[] {defaultCache, new DeserializationCache(4096)}) {
      int count = 4096;
      List<Object> values = new ArrayList<>(count);
      for (int i = 0; i < count; i++) {
        PackedFingerprint fp = getFingerprintForTesting("seg-" + i);
        Object value = new Object();
        values.add(value);
        assertThat(cache.putIfAbsent(fp, value)).isNull();
      }
      assertThat(cache.sizeForTesting()).isEqualTo(count);
      for (int i = 0; i < count; i++) {
        assertThat(cache.putIfAbsent(getFingerprintForTesting("seg-" + i), new Object()))
            .isSameInstanceAs(values.get(i));
      }
    }
  }

  @Test(timeout = 30000)
  public void concurrentLockFreeReadsWithCleanUpAndOverwrites() throws Exception {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 2);
    int liveCount = 500;
    Object[] liveValues = new Object[liveCount];
    PackedFingerprint[] liveFps = new PackedFingerprint[liveCount];
    for (int i = 0; i < liveCount; i++) {
      liveValues[i] = new Object();
      liveFps[i] = getFingerprintForTesting("live-" + i);
      cache.put(liveFps[i], liveValues[i]);
    }

    ExecutorService executor = Executors.newFixedThreadPool(6);
    try {
      CountDownLatch start = new CountDownLatch(1);
      List<Callable<Void>> tasks = new ArrayList<>();
      for (int r = 0; r < 3; r++) {
        tasks.add(() -> {
          start.await();
          for (int round = 0; round < 10; round++) {
            for (int i = 0; i < liveCount; i++) {
              assertThat(cache.putIfAbsent(liveFps[i], new Object()))
                  .isSameInstanceAs(liveValues[i]);
            }
          }
          return null;
        });
      }
      for (int w = 0; w < 2; w++) {
        int writerId = w;
        tasks.add(() -> {
          start.await();
          for (int i = 0; i < 2_000; i++) {
            PackedFingerprint fp = getFingerprintForTesting("ephemeral-" + writerId + "-" + i);
            cache.put(fp, new Object());
          }
          return null;
        });
      }
      tasks.add(() -> {
        start.await();
        for (int i = 0; i < 50; i++) {
          cache.cleanUp();
        }
        return null;
      });

      List<Future<Void>> futures = new ArrayList<>();
      for (Callable<Void> task : tasks) {
        futures.add(executor.submit(task));
      }
      start.countDown();
      for (Future<Void> future : futures) {
        future.get();
      }
    } finally {
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }

    for (int i = 0; i < liveCount; i++) {
      assertThat(cache.putIfAbsent(liveFps[i], new Object())).isSameInstanceAs(liveValues[i]);
    }
  }

  @Test
  public void remove_matchesByIdentityAndPreservesProbeChains() {
    DeserializationCache cache = new DeserializationCache(/* segmentCount= */ 1);
    PackedFingerprint fp1 = collidingZeroHashFingerprint(1);
    PackedFingerprint fpZero = new PackedFingerprint(0L, 0L);
    PackedFingerprint absentFp = collidingZeroHashFingerprint(2);
    Object v1 = new ArrayList<>();
    Object vZero = new Object();

    assertThat(cache.remove(absentFp, v1)).isFalse();

    assertThat(cache.putIfAbsent(fp1, v1)).isNull();
    assertThat(cache.putIfAbsent(fpZero, vZero)).isNull();

    // Absent key probing past occupied slots returns false.
    assertThat(cache.remove(absentFp, v1)).isFalse();
    // Equal-but-distinct value must not match: remove checks reference identity, not equals().
    assertThat(cache.remove(fp1, new ArrayList<>())).isFalse();
    assertThat(cache.putIfAbsent(fp1, new Object())).isSameInstanceAs(v1);

    assertThat(cache.remove(fp1, v1)).isTrue();
    assertThat(cache.remove(fp1, v1)).isFalse();
    // Clearing fp1's slot must not block probing past it to a later colliding entry.
    assertThat(cache.putIfAbsent(fpZero, new Object())).isSameInstanceAs(vZero);

    // Re-inserting fpZero after removing both colliding entries reuses slot 0 ahead of fpZero's
    // old cleared slot at slot 1 without losing track of future lookups or removals.
    assertThat(cache.remove(fpZero, vZero)).isTrue();
    Object vZeroReplacement = new Object();
    assertThat(cache.putIfAbsent(fpZero, vZeroReplacement)).isNull();
    assertThat(cache.sizeForTesting()).isEqualTo(2);
    assertThat(cache.putIfAbsent(fpZero, new Object())).isSameInstanceAs(vZeroReplacement);
    assertThat(cache.remove(fpZero, vZeroReplacement)).isTrue();
    assertThat(cache.remove(fpZero, vZeroReplacement)).isFalse();

    // cleanUp compacts out all cleared slots.
    cache.cleanUp();
    assertThat(cache.sizeForTesting()).isEqualTo(0);

    Object v1Replacement = new Object();
    assertThat(cache.putIfAbsent(fp1, v1Replacement)).isNull();
    assertThat(cache.putIfAbsent(fp1, new Object())).isSameInstanceAs(v1Replacement);
  }
}
