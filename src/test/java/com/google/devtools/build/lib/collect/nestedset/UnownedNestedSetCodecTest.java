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
package com.google.devtools.build.lib.collect.nestedset;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.testing.GcFinalization;
import com.google.common.util.concurrent.AbstractFuture;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutorOwner;
import com.google.devtools.build.lib.runtime.MemoryOptimizations;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueCache;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.KeyBytesProvider;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SerializationResult;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatus;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link UnownedNestedSetCodec}. */
@RunWith(JUnit4.class)
public final class UnownedNestedSetCodecTest {

  private static final class ItemA implements NestedSetsShouldBeInternedByEquality {
    private final String name;

    private ItemA(String name) {
      this.name = name;
    }

    @Override
    public boolean equals(Object other) {
      return other instanceof ItemA that && name.equals(that.name);
    }

    @Override
    public int hashCode() {
      return name.hashCode();
    }
  }

  private static final class ItemB implements NestedSetsShouldBeInternedByEquality {
    private final String name;

    private ItemB(String name) {
      this.name = name;
    }

    @Override
    public boolean equals(Object other) {
      return other instanceof ItemB that && name.equals(that.name);
    }

    @Override
    public int hashCode() {
      return name.hashCode();
    }
  }

  @Test
  public void roundTrip_emptySingletonAndDeepDiamond() throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);

    for (Order order : Order.values()) {
      NestedSet<ItemA> empty = order.emptySet();
      NestedSet<ItemA> deserialized = roundTrip(codec, codec, empty);
      assertThat(deserialized).isSameInstanceAs(empty);
    }

    NestedSet<ItemA> singleton =
        NestedSetBuilder.<ItemA>stableOrder().add(new ItemA("only")).buildUnowned();
    NestedSet<ItemA> deserializedSingleton = roundTrip(codec, codec, singleton);
    assertThat(deserializedSingleton.getOwner()).isNull();
    assertThat(deserializedSingleton.toList()).containsExactly(new ItemA("only"));

    NestedSet<ItemA> base =
        NestedSetBuilder.<ItemA>stableOrder()
            .addAll(ImmutableList.of(new ItemA("a"), new ItemA("b")))
            .buildUnowned();
    NestedSet<ItemA> left =
        NestedSetBuilder.<ItemA>stableOrder()
            .add(new ItemA("left"))
            .addTransitive(base)
            .buildUnowned();
    NestedSet<ItemA> right =
        NestedSetBuilder.<ItemA>stableOrder()
            .add(new ItemA("right"))
            .addTransitive(base)
            .buildUnowned();
    NestedSet<ItemA> deep =
        NestedSetBuilder.<ItemA>stableOrder()
            .add(new ItemA("top"))
            .addTransitive(left)
            .addTransitive(right)
            .buildUnowned();
    assertThat(deep.getApproxDepth()).isGreaterThan(2);

    NestedSet<ItemA> deserializedDeep = roundTrip(codec, codec, deep);
    assertThat(deserializedDeep.getOwner()).isNull();
    assertThat(deserializedDeep.toList()).containsExactlyElementsIn(deep.toList()).inOrder();
  }

  @Test
  public void roundTrip_largeFlatArrayCrossesChunkBoundaryAndCompresses() throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSetBuilder<ItemA> builder = NestedSetBuilder.stableOrder();
    for (int i = 0; i < 1500; i++) {
      builder.add(new ItemA("elem_" + i));
    }
    NestedSet<ItemA> large = builder.buildUnowned();

    AtomicBoolean sawCompressedEntry = new AtomicBoolean(false);
    InMemoryFingerprintValueStore backing = new InMemoryFingerprintValueStore();
    FingerprintValueStore observingStore =
        new FingerprintValueStore() {
          @Override
          public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
            if (serializedBytes.length > 0 && serializedBytes[0] != 0) {
              sawCompressedEntry.set(true);
            }
            return backing.put(fingerprint, serializedBytes);
          }

          @Override
          public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
            return backing.get(fingerprint);
          }
        };

    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codec, codec)).build());
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(
            FingerprintValueService.createForTesting(observingStore), new InlineBox<>(large));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }
    assertThat(sawCompressedEntry.get()).isTrue();

    @SuppressWarnings("unchecked")
    NestedSet<ItemA> decoded =
        ((InlineBox<ItemA>)
                codecs.deserializeMemoizedAndBlocking(
                    FingerprintValueService.createForTesting(observingStore),
                    serialized.getObject()))
            .value();
    assertThat(decoded.getOwner()).isNull();
    assertThat(decoded.toList()).containsExactlyElementsIn(large.toList()).inOrder();
  }

  @Test
  public void deserialize_internsDeepEquivalentSetsAcrossIndependentDecodes() throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSet<ItemA> inner =
        NestedSetBuilder.<ItemA>stableOrder()
            .addAll(ImmutableList.of(new ItemA("a"), new ItemA("b")))
            .buildUnowned();
    NestedSet<ItemA> original =
        NestedSetBuilder.<ItemA>stableOrder()
            .add(new ItemA("top"))
            .addTransitive(inner)
            .buildUnowned();
    assertThat(original.getApproxDepth()).isGreaterThan(2);

    FingerprintValueStore store = new InMemoryFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codec, codec)).build());
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(writerFvs, new InlineBox<>(original));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }

    // Use separate FingerprintValueService instances sharing only the backing store so each decode
    // starts with an empty DeserializationCache and identity depends solely on bottom-up
    // NestedSetInterner array + unowned-set interning.
    NestedSetInterner.clear();
    @SuppressWarnings("unchecked")
    NestedSet<ItemA> first =
        ((InlineBox<ItemA>)
                codecs.deserializeMemoizedAndBlocking(
                    FingerprintValueService.createForTesting(store), serialized.getObject()))
            .value();
    @SuppressWarnings("unchecked")
    NestedSet<ItemA> second =
        ((InlineBox<ItemA>)
                codecs.deserializeMemoizedAndBlocking(
                    FingerprintValueService.createForTesting(store), serialized.getObject()))
            .value();

    assertThat(first.getOwner()).isNull();
    assertThat(second).isSameInstanceAs(first);
  }

  @Test
  public void validatedArraysCache_allowsGarbageCollectionOfCanonicalAndAliasEntries()
      throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSet<ItemA> original =
        NestedSetBuilder.<ItemA>stableOrder()
            .addAll(ImmutableList.of(new ItemA("gc_a"), new ItemA("gc_b")))
            .buildUnowned();

    // Case 1: Canonical self-entry (canonicalAlias == null). Disable NestedSetInterner so only
    // VALIDATED_ARRAYS holds metadata for the decoded array.
    boolean previousEfficacy = MemoryOptimizations.allowNonDeterministicEfficacy.getAndSet(false);
    try {
      WeakReference<Object[]> weakChildren = decodeAndReturnWeakChildren(codec, original);
      GcFinalization.awaitClear(weakChildren);
      UnownedNestedSetCodec.cleanUpValidatedArraysForTesting();
    } finally {
      MemoryOptimizations.allowNonDeterministicEfficacy.set(previousEfficacy);
    }

    // Case 2: Weak alias entry (key != canonical) created via SyncMode.LINKED when an equal
    // canonical array is already interned. Dropping the alias key must allow GC to reclaim it.
    NestedSetInterner.clear();
    NestedSet<ItemA> canonicalSet =
        NestedSetBuilder.<ItemA>stableOrder()
            .addAll(ImmutableList.of(new ItemA("alias_a"), new ItemA("alias_b")))
            .buildUnowned();
    assertThat(canonicalSet.getChildren()).isInstanceOf(Object[].class);

    WeakReference<Object[]> weakAliasKey = createAndValidateLinkedAliasWeakRef(codec);
    GcFinalization.awaitClear(weakAliasKey);
    UnownedNestedSetCodec.cleanUpValidatedArraysForTesting();
    // Keep canonicalSet live until after alias reclamation check.
    assertThat(canonicalSet.toList())
        .containsExactly(new ItemA("alias_a"), new ItemA("alias_b"))
        .inOrder();
  }

  private static WeakReference<Object[]> decodeAndReturnWeakChildren(
      UnownedNestedSetCodec<ItemA> codec, NestedSet<ItemA> original) throws Exception {
    NestedSet<ItemA> decoded = roundTrip(codec, codec, original);
    Object[] children = (Object[]) decoded.getChildren();
    assertThat(UnownedNestedSetCodec.isArrayCachedForTesting(children)).isTrue();
    return new WeakReference<>(children);
  }

  private static WeakReference<Object[]> createAndValidateLinkedAliasWeakRef(
      UnownedNestedSetCodec<ItemA> codec) throws Exception {
    // Distinct non-interned Object[] equal to canonicalSet's children; SyncMode.LINKED puts this
    // raw array into deserializationCache, and iterative validation records an alias entry
    // mapping rawArray -> WeakReference(canonicalArray).
    Object[] rawArray = new Object[] {new ItemA("alias_a"), new ItemA("alias_b")};
    FingerprintValueService linkedFvs =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);
    ObjectCodecs writerCodecs =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .add(
                    new CorruptBoxWriterCodec(
                        new CorruptPayload(
                            /* depthAndOrder= */ 8,
                            /* isEmpty= */ false,
                            /* isSingleton= */ false,
                            null,
                            rawArray)))
                .build());
    ObjectCodecs readerCodecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codec, codec)).build());
    SerializationResult<ByteString> serialized =
        writerCodecs.serializeMemoizedAndBlocking(
            linkedFvs, new InlineBox<>(Order.STABLE_ORDER.emptySet()));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }
    @SuppressWarnings("unchecked")
    NestedSet<ItemA> decoded =
        ((InlineBox<ItemA>)
                readerCodecs.deserializeMemoizedAndBlocking(linkedFvs, serialized.getObject()))
            .value();
    assertThat(decoded.getChildren()).isNotSameInstanceAs(rawArray);
    assertThat(UnownedNestedSetCodec.isArrayCachedForTesting(rawArray)).isTrue();
    return new WeakReference<>(rawArray);
  }

  @Test
  public void serialize_rejectsOwnedNestedSet() {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSet<ItemA> owned;
    try (var _ = NestedSetOwnerScope.enter("//pkg:owner")) {
      owned = NestedSetBuilder.<ItemA>stableOrder().add(new ItemA("a")).build();
    }

    SerializationException exception =
        assertThrows(SerializationException.class, () -> roundTrip(codec, codec, owned));
    assertThat(exception).hasCauseThat().isInstanceOf(IllegalArgumentException.class);
    assertThat(exception).hasCauseThat().hasMessageThat().contains("//pkg:owner");
  }

  @Test
  public void forType_rejectsListenableFutureElementClass() {
    IllegalArgumentException ex =
        assertThrows(
            IllegalArgumentException.class,
            () -> UnownedNestedSetCodec.forType(FutureElement.class));
    assertThat(ex).hasMessageThat().contains(FutureElement.class.getName());
  }

  @Test
  public void deserialize_rejectsWrongElementTypeAtBoundary() {
    UnownedNestedSetCodec<ItemB> writerCodec = UnownedNestedSetCodec.forType(ItemB.class);
    UnownedNestedSetCodec<ItemA> readerCodec = UnownedNestedSetCodec.forType(ItemA.class);

    NestedSet<ItemB> singletonB =
        NestedSetBuilder.<ItemB>stableOrder().add(new ItemB("wrong")).buildUnowned();
    SerializationException singletonEx =
        assertThrows(
            SerializationException.class, () -> roundTrip(writerCodec, readerCodec, singletonB));
    assertThat(singletonEx).hasMessageThat().contains(ItemA.class.getName());
    assertThat(singletonEx).hasMessageThat().contains(ItemB.class.getName());

    NestedSet<ItemB> multiB =
        NestedSetBuilder.<ItemB>stableOrder()
            .addAll(ImmutableList.of(new ItemB("w1"), new ItemB("w2")))
            .buildUnowned();
    SerializationException multiEx =
        assertThrows(
            SerializationException.class, () -> roundTrip(writerCodec, readerCodec, multiB));
    assertThat(multiEx).hasMessageThat().contains(ItemA.class.getName());
    assertThat(multiEx).hasMessageThat().contains(ItemB.class.getName());
  }

  @Test
  public void deserialize_rejectsWrongElementTypeOnWarmCacheAndLinkedMode() throws Exception {
    UnownedNestedSetCodec<ItemB> codecB = UnownedNestedSetCodec.forType(ItemB.class);
    UnownedNestedSetCodec<ItemA> codecA = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSet<ItemB> multiB =
        NestedSetBuilder.<ItemB>stableOrder()
            .addAll(ImmutableList.of(new ItemB("b1"), new ItemB("b2")))
            .buildUnowned();

    // Case 1: Warm NOT_LINKED FingerprintValueCache hit populated by ItemB decode.
    FingerprintValueStore store = new InMemoryFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs codecsB =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codecB, codecB)).build());
    ObjectCodecs codecsA =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codecA, codecA)).build());
    SerializationResult<ByteString> serialized =
        codecsB.serializeMemoizedAndBlocking(writerFvs, new InlineBox<>(multiB));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }

    FingerprintValueService sharedReaderFvs = FingerprintValueService.createForTesting(store);
    @SuppressWarnings("unchecked")
    NestedSet<ItemB> decodedB =
        ((InlineBox<ItemB>)
                codecsB.deserializeMemoizedAndBlocking(sharedReaderFvs, serialized.getObject()))
            .value();
    assertThat(decodedB.toList()).containsExactly(new ItemB("b1"), new ItemB("b2")).inOrder();

    SerializationException warmHitEx =
        assertThrows(
            SerializationException.class,
            () -> codecsA.deserializeMemoizedAndBlocking(sharedReaderFvs, serialized.getObject()));
    assertThat(warmHitEx).hasMessageThat().contains(ItemA.class.getName());
    assertThat(warmHitEx).hasMessageThat().contains(ItemB.class.getName());

    // Case 2: SyncMode.LINKED cache hit populated directly by ItemB serialization.
    FingerprintValueService linkedFvs =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);
    SerializationResult<ByteString> linkedSerialized =
        codecsB.serializeMemoizedAndBlocking(linkedFvs, new InlineBox<>(multiB));
    if (linkedSerialized.getFutureToBlockWritesOn() != null) {
      linkedSerialized.getFutureToBlockWritesOn().get();
    }

    SerializationException linkedHitEx =
        assertThrows(
            SerializationException.class,
            () -> codecsA.deserializeMemoizedAndBlocking(linkedFvs, linkedSerialized.getObject()));
    assertThat(linkedHitEx).hasMessageThat().contains(ItemA.class.getName());
    assertThat(linkedHitEx).hasMessageThat().contains(ItemB.class.getName());
  }

  @Test
  public void deserialize_rejectsWrongElementTypeDuringConcurrentInFlightFetch() throws Exception {
    UnownedNestedSetCodec<ItemB> codecB = UnownedNestedSetCodec.forType(ItemB.class);
    UnownedNestedSetCodec<ItemA> codecA = UnownedNestedSetCodec.forType(ItemA.class);
    NestedSet<ItemB> multiB =
        NestedSetBuilder.<ItemB>stableOrder()
            .addAll(ImmutableList.of(new ItemB("c1"), new ItemB("c2")))
            .buildUnowned();

    InMemoryFingerprintValueStore backing = new InMemoryFingerprintValueStore();
    CountDownLatch firstGetStarted = new CountDownLatch(1);
    SettableFuture<byte[]> heldGet = SettableFuture.create();
    AtomicBoolean holdFirst = new AtomicBoolean(false);
    byte[][] capturedBytes = new byte[1][];

    FingerprintValueStore gatedStore =
        new FingerprintValueStore() {
          @Override
          public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
            return backing.put(fingerprint, serializedBytes);
          }

          @Override
          public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
            ListenableFuture<byte[]> underlying = backing.get(fingerprint);
            if (holdFirst.compareAndSet(true, false)) {
              try {
                capturedBytes[0] = underlying.get();
              } catch (Exception e) {
                throw new AssertionError(e);
              }
              firstGetStarted.countDown();
              return heldGet;
            }
            return underlying;
          }
        };

    ObjectCodecs codecsB =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codecB, codecB)).build());
    ObjectCodecs codecsA =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codecA, codecA)).build());
    SerializationResult<ByteString> serialized =
        codecsB.serializeMemoizedAndBlocking(
            FingerprintValueService.createForTesting(gatedStore), new InlineBox<>(multiB));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }

    FingerprintValueService sharedFvs = FingerprintValueService.createForTesting(gatedStore);
    holdFirst.set(true);
    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      Future<Object> futureB =
          executor.submit(
              () -> codecsB.deserializeMemoizedAndBlocking(sharedFvs, serialized.getObject()));
      assertThat(firstGetStarted.await(10, TimeUnit.SECONDS)).isTrue();

      CountDownLatch threadAStarted = new CountDownLatch(1);
      AtomicReference<Thread> threadARef = new AtomicReference<>();
      Future<SerializationException> futureA =
          executor.submit(
              () -> {
                threadARef.set(Thread.currentThread());
                threadAStarted.countDown();
                return assertThrows(
                    SerializationException.class,
                    () ->
                        codecsA.deserializeMemoizedAndBlocking(sharedFvs, serialized.getObject()));
              });

      // Wait deterministically until thread A is parked inside SharedValueDeserializationContext
      // awaiting thread B's in-flight getOperation future before releasing heldGet.
      assertThat(threadAStarted.await(10, TimeUnit.SECONDS)).isTrue();
      long deadlineNanos = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
      boolean joinedInFlight = false;
      while (System.nanoTime() < deadlineNanos) {
        Thread threadA = threadARef.get();
        if (threadA.getState() == Thread.State.WAITING && isWaitingInMakeSynchronous(threadA)) {
          joinedInFlight = true;
          break;
        }
        Thread.onSpinWait();
      }
      assertThat(joinedInFlight).isTrue();
      heldGet.set(capturedBytes[0]);

      @SuppressWarnings("unchecked")
      NestedSet<ItemB> decodedB = ((InlineBox<ItemB>) futureB.get(10, TimeUnit.SECONDS)).value();
      assertThat(decodedB.toList()).containsExactly(new ItemB("c1"), new ItemB("c2")).inOrder();

      SerializationException concurrentEx = futureA.get(10, TimeUnit.SECONDS);
      assertThat(concurrentEx).hasMessageThat().contains(ItemA.class.getName());
      assertThat(concurrentEx).hasMessageThat().contains(ItemB.class.getName());
    } finally {
      // Ensure blocked uninterruptible callers are always released even if an assertion fails.
      heldGet.cancel(/* mayInterruptIfRunning= */ false);
      executor.shutdownNow();
    }
  }

  @Test
  public void deserialize_concurrentMultiThreadedSubarrayCompletionsPreserveExactActualDepth()
      throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);

    // Construct a root with two competing subarrays: a deep branch (depth 6) and a shallow branch
    // (depth 2). A CyclicBarrier gates the deepest leaf node of deepBranch together with
    // shallowBranch (identified by their exact fingerprints) so deepBranch has already fetched all
    // intermediate levels before both branches cascade into root's ArrayChildSetter simultaneously.
    Object[] deepLeaf = new Object[] {new ItemA("d0"), new ItemA("d1")}; // depth 2
    Object[] deepBranch = deepLeaf;
    for (int level = 3; level <= 6; level++) {
      deepBranch = new Object[] {new ItemA("d" + level), deepBranch};
    }
    Object[] shallowBranch = new Object[] {new ItemA("s0"), new ItemA("s1")}; // depth 2
    Object[] root = new Object[] {deepBranch, shallowBranch}; // actual depth 7

    ByteString deepLeafFp = captureSingleSharedArrayFingerprint(deepLeaf);
    ByteString shallowFp = captureSingleSharedArrayFingerprint(shallowBranch);
    assertThat(deepLeafFp).isNotEqualTo(shallowFp);

    InMemoryFingerprintValueStore backing = new InMemoryFingerprintValueStore();
    ObjectCodecs writerUnderestimated =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .add(
                    new CorruptBoxWriterCodec(
                        new CorruptPayload(
                            /* depthAndOrder= */ 6 << 2, // depth = 6 (< actual depth 7)
                            /* isEmpty= */ false,
                            /* isSingleton= */ false,
                            null,
                            root)))
                .build());
    SerializationResult<ByteString> underestimatedBytes =
        writerUnderestimated.serializeMemoizedAndBlocking(
            FingerprintValueService.createForTesting(backing),
            new InlineBox<>(Order.STABLE_ORDER.emptySet()));
    if (underestimatedBytes.getFutureToBlockWritesOn() != null) {
      underestimatedBytes.getFutureToBlockWritesOn().get();
    }

    ObjectCodecs readerCodecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codec, codec)).build());
    ExecutorService pool = Executors.newFixedThreadPool(4);
    ExecutorService storePool = Executors.newFixedThreadPool(2);
    try {
      for (int trial = 0; trial < 20; trial++) {
        NestedSetInterner.clear();
        CyclicBarrier leafCompletionBarrier = new CyclicBarrier(2);
        FingerprintValueStore synchronizedStore =
            new FingerprintValueStore() {
              @Override
              public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
                return backing.put(fingerprint, serializedBytes);
              }

              @Override
              public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
                ListenableFuture<byte[]> underlying = backing.get(fingerprint);
                ByteString fp = ByteString.copyFrom(fingerprint.toBytes());
                // Hold the deepest leaf of deepBranch and shallowBranch until both are ready so
                // their completion callbacks race into root's ArrayNodeBuilder concurrently.
                if (fp.equals(deepLeafFp) || fp.equals(shallowFp)) {
                  SettableFuture<byte[]> coordinated = SettableFuture.create();
                  storePool.execute(
                      () -> {
                        try {
                          byte[] data = underlying.get();
                          leafCompletionBarrier.await(5, TimeUnit.SECONDS);
                          coordinated.set(data);
                        } catch (Throwable t) {
                          coordinated.setException(t);
                        }
                      });
                  return coordinated;
                }
                return underlying;
              }
            };

        FingerprintValueService mtFvs =
            new FingerprintValueService(
                new SafeExecutorOwner(pool),
                synchronizedStore,
                new FingerprintValueCache(FingerprintValueCache.SyncMode.NOT_LINKED),
                FingerprintValueService.NONPROD_FINGERPRINTER);
        SerializationException ex =
            assertThrows(
                SerializationException.class,
                () ->
                    readerCodecs.deserializeMemoizedAndBlocking(
                        mtFvs, underestimatedBytes.getObject()));
        assertThat(ex).hasMessageThat().contains("smaller than actual depth 7");
      }
    } finally {
      storePool.shutdownNow();
      pool.shutdownNow();
    }
  }

  private static ByteString captureSingleSharedArrayFingerprint(Object[] leafArray)
      throws Exception {
    AtomicReference<ByteString> captured = new AtomicReference<>();
    InMemoryFingerprintValueStore backing = new InMemoryFingerprintValueStore();
    FingerprintValueStore captureStore =
        new FingerprintValueStore() {
          @Override
          public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
            assertThat(captured.compareAndSet(null, ByteString.copyFrom(fingerprint.toBytes())))
                .isTrue();
            return backing.put(fingerprint, serializedBytes);
          }

          @Override
          public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
            return backing.get(fingerprint);
          }
        };
    ObjectCodecs writer =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .add(
                    new CorruptBoxWriterCodec(
                        new CorruptPayload(
                            /* depthAndOrder= */ 8,
                            /* isEmpty= */ false,
                            /* isSingleton= */ false,
                            null,
                            leafArray)))
                .build());
    SerializationResult<ByteString> res =
        writer.serializeMemoizedAndBlocking(
            FingerprintValueService.createForTesting(captureStore),
            new InlineBox<>(Order.STABLE_ORDER.emptySet()));
    if (res.getFutureToBlockWritesOn() != null) {
      res.getFutureToBlockWritesOn().get();
    }
    return captured.get();
  }

  @Test
  public void deserialize_overlappingDeepChainValidatesEachSharedNodeOnce() throws Exception {
    UnownedNestedSetCodec<ItemA> codec = UnownedNestedSetCodec.forType(ItemA.class);
    int chainLength = 500;
    List<NestedSet<ItemA>> chain = new ArrayList<>(chainLength);
    NestedSet<ItemA> current =
        NestedSetBuilder.<ItemA>stableOrder()
            .addAll(ImmutableList.of(new ItemA("base0"), new ItemA("base1")))
            .buildUnowned();
    chain.add(current);
    for (int i = 1; i < chainLength; i++) {
      current =
          NestedSetBuilder.<ItemA>stableOrder()
              .add(new ItemA("item_" + i))
              .addTransitive(current)
              .buildUnowned();
      chain.add(current);
    }

    FingerprintValueStore store = new InMemoryFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().add(new InlineBoxCodec<>(codec, codec)).build());
    // Serialize the deepest root first on a cold FingerprintValueService (exercises cold
    // serialization), then serialize all remaining roots.
    List<ByteString> encoded = new ArrayList<>(chainLength);
    for (int i = chainLength - 1; i >= 0; i--) {
      SerializationResult<ByteString> result =
          codecs.serializeMemoizedAndBlocking(writerFvs, new InlineBox<>(chain.get(i)));
      if (result.getFutureToBlockWritesOn() != null) {
        result.getFutureToBlockWritesOn().get();
      }
      encoded.add(result.getObject());
    }

    AtomicLong visits = new AtomicLong();
    UnownedNestedSetCodec.setValidationVisitsObserverForTesting(visits);
    try {
      // Decoding all 500 overlapping roots must validate each unique shared node once (O(N), not
      // O(N^2) = ~125,000 visits) without stack overflow.
      NestedSetInterner.clear();
      FingerprintValueService readerFvs = FingerprintValueService.createForTesting(store);
      for (int i = 0; i < chainLength; i++) {
        @SuppressWarnings("unchecked")
        NestedSet<ItemA> decoded =
            ((InlineBox<ItemA>)
                    codecs.deserializeMemoizedAndBlocking(readerFvs, encoded.get(i)))
                .value();
        assertThat(decoded.getOwner()).isNull();
        if (i == 0) {
          assertThat(decoded.toList())
              .containsExactlyElementsIn(chain.get(chainLength - 1).toList())
              .inOrder();
        }
      }
      assertThat(visits.get()).isEqualTo(chainLength);

      // Also exercise the iterative fallback (SyncMode.LINKED with cleared VALIDATED_ARRAYS) on
      // the full depth-500 chain to verify zero recursion and O(N) reuse across all roots.
      visits.set(0);
      NestedSetInterner.clear();
      FingerprintValueService linkedFvs =
          FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);
      List<ByteString> linkedEncoded = new ArrayList<>(chainLength);
      for (NestedSet<ItemA> set : chain) {
        SerializationResult<ByteString> result =
            codecs.serializeMemoizedAndBlocking(linkedFvs, new InlineBox<>(set));
        if (result.getFutureToBlockWritesOn() != null) {
          result.getFutureToBlockWritesOn().get();
        }
        linkedEncoded.add(result.getObject());
      }
      for (int i = chainLength - 1; i >= 0; i--) {
        @SuppressWarnings("unchecked")
        NestedSet<ItemA> decoded =
            ((InlineBox<ItemA>)
                    codecs.deserializeMemoizedAndBlocking(linkedFvs, linkedEncoded.get(i)))
                .value();
        assertThat(decoded.getOwner()).isNull();
      }
      assertThat(visits.get()).isEqualTo(chainLength);
    } finally {
      UnownedNestedSetCodec.setValidationVisitsObserverForTesting(null);
    }
  }

  @Test
  public void deserialize_validatesDepthBoundsAndAllowsApproxOverestimation() throws Exception {
    // Empty set with non-zero depth.
    SerializationException emptyNonZeroDepthEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 4,
                        /* isEmpty= */ true,
                        /* isSingleton= */ false,
                        null,
                        null)));
    assertThat(emptyNonZeroDepthEx).hasMessageThat().contains("Invalid empty");

    // Singleton with depth 0, negative depth, and depth 2.
    SerializationException zeroDepthEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        Order.STABLE_ORDER.ordinal(),
                        /* isEmpty= */ false,
                        /* isSingleton= */ true,
                        new ItemA("a"),
                        null)));
    assertThat(zeroDepthEx).hasMessageThat().contains("depth 0");

    SerializationException negativeDepthEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        -4,
                        /* isEmpty= */ false,
                        /* isSingleton= */ true,
                        new ItemA("a"),
                        null)));
    assertThat(negativeDepthEx).hasMessageThat().contains("depth -1");

    SerializationException oversizedSingletonDepthEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ true,
                        new ItemA("a"),
                        null)));
    assertThat(oversizedSingletonDepthEx).hasMessageThat().contains("depth 2");

    // Non-singleton with depth 1.
    SerializationException shallowArrayEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 4,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {new ItemA("a"), new ItemA("b")})));
    assertThat(shallowArrayEx).hasMessageThat().contains("depth 1");

    // Non-singleton depth 2 with nested depth-3 array (impossible underestimate).
    SerializationException underestimatedDepthEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8, // depth = 2
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {
                          new ItemA("top"), new Object[] {new ItemA("a"), new ItemA("b")}
                        })));
    assertThat(underestimatedDepthEx).hasMessageThat().contains("smaller than actual depth 3");

    // Approximate depth overestimation (depth 5 for flat depth-2 array) must remain allowed.
    NestedSet<ItemA> overestimated =
        deserializeCorrupt(
            new CorruptPayload(
                /* depthAndOrder= */ 20, // depth = 5
                /* isEmpty= */ false,
                /* isSingleton= */ false,
                null,
                new Object[] {new ItemA("a"), new ItemA("b")}));
    assertThat(overestimated.toList()).containsExactly(new ItemA("a"), new ItemA("b")).inOrder();
    assertThat(overestimated.getApproxDepth()).isEqualTo(5);
  }

  @Test
  public void deserialize_rejectsNullAndArraySingletonChildren() {
    SerializationException nullSingletonEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 4,
                        /* isEmpty= */ false,
                        /* isSingleton= */ true,
                        /* singleton= */ null,
                        null)));
    assertThat(nullSingletonEx).hasMessageThat().contains("null children");

    SerializationException arraySingletonEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 4,
                        /* isEmpty= */ false,
                        /* isSingleton= */ true,
                        new Object[] {new ItemA("a"), new ItemA("b")},
                        null)));
    assertThat(arraySingletonEx).hasMessageThat().contains(ItemA.class.getName());
  }

  @Test
  public void deserialize_rejectsMalformedArrayNodesAndDuplicateFlatLeaves() {
    // Negative and excessive declared lengths must fail with SerializationException before
    // allocating Object[], for both bounded (uncompressed) and streaming (compressed) inputs.
    SerializationException negativeLenEx =
        assertThrows(SerializationException.class, () -> deserializeCorruptArrayLength(-1, 0));
    assertThat(negativeLenEx).hasMessageThat().contains("length -1");

    SerializationException hugeBoundedLenEx =
        assertThrows(
            SerializationException.class,
            () -> deserializeCorruptArrayLength(Integer.MAX_VALUE, 0));
    assertThat(hugeBoundedLenEx).hasMessageThat().contains("exceeds remaining payload bytes");

    // Pad with 4 KiB of zeros so ChunkedValueSerialization compresses the entry with Zstd and
    // SharedValueDeserializationContext decodes via a streaming CodedInputStream
    // (getBytesUntilLimit() == -1). Lazy chunk allocation must fail cleanly without OOM.
    AtomicBoolean sawCompressedCorruptEntry = new AtomicBoolean(false);
    SerializationException hugeCompressedLenEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorruptArrayLength(
                    Integer.MAX_VALUE, /* trailingZeroBytes= */ 4096, sawCompressedCorruptEntry));
    assertThat(sawCompressedCorruptEntry.get()).isTrue();
    assertThat(hugeCompressedLenEx).isNotNull();

    SerializationException emptyArrayEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[0])));
    assertThat(emptyArrayEx).hasMessageThat().contains("length 0");

    SerializationException singletonArrayEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {new ItemA("only")})));
    assertThat(singletonArrayEx).hasMessageThat().contains("length 1");

    SerializationException nestedSingletonArrayEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 12,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {new ItemA("a"), new Object[] {new ItemA("nested")}})));
    assertThat(nestedSingletonArrayEx).hasMessageThat().contains("length 1");

    SerializationException nullElementEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {new ItemA("a"), null})));
    assertThat(nullElementEx).hasMessageThat().contains("null element");

    // Duplicate leaves in small (<= 8) and large (> 8) flat nodes violate NestedSet.toList().
    SerializationException dupSmallEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        new Object[] {new ItemA("dup"), new ItemA("dup")})));
    assertThat(dupSmallEx).hasMessageThat().contains("Duplicate element");

    Object[] largeWithDup = new Object[10];
    for (int i = 0; i < 9; i++) {
      largeWithDup[i] = new ItemA("k" + i);
    }
    largeWithDup[9] = new ItemA("k3");
    SerializationException dupLargeEx =
        assertThrows(
            SerializationException.class,
            () ->
                deserializeCorrupt(
                    new CorruptPayload(
                        /* depthAndOrder= */ 8,
                        /* isEmpty= */ false,
                        /* isSingleton= */ false,
                        null,
                        largeWithDup)));
    assertThat(dupLargeEx).hasMessageThat().contains("Duplicate element");

    // Cyclic Object[] embedded in a leaf slot (isSubarray=false) is rejected at the leaf boundary.
    Object[] cyclic = new Object[2];
    cyclic[0] = new ItemA("a");
    cyclic[1] = cyclic;
    SerializationException cyclicLeafEx =
        assertThrows(
            SerializationException.class, () -> deserializeCorruptRawLeafArray(cyclic));
    assertThat(cyclicLeafEx).hasMessageThat().contains(ItemA.class.getName());
  }

  private static boolean isWaitingInMakeSynchronous(Thread thread) {
    for (StackTraceElement frame : thread.getStackTrace()) {
      if (frame.getClassName().endsWith("SharedValueDeserializationContext")
          && frame.getMethodName().equals("makeSynchronous")) {
        return true;
      }
    }
    return false;
  }

  private static final class FutureElement extends AbstractFuture<Object>
      implements NestedSetsShouldBeInternedByEquality {}

  private static final class InlineBox<E> {
    private final NestedSet<E> value;

    private InlineBox(NestedSet<E> value) {
      this.value = value;
    }

    private NestedSet<E> value() {
      return value;
    }
  }

  private static final class InlineBoxCodec<
          W extends NestedSetsShouldBeInternedByEquality,
          R extends NestedSetsShouldBeInternedByEquality>
      extends DeferredObjectCodec<InlineBox<?>> {
    private final UnownedNestedSetCodec<W> writerCodec;
    private final UnownedNestedSetCodec<R> readerCodec;

    private InlineBoxCodec(
        UnownedNestedSetCodec<W> writerCodec, UnownedNestedSetCodec<R> readerCodec) {
      this.writerCodec = writerCodec;
      this.readerCodec = readerCodec;
    }

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    @SuppressWarnings("unchecked")
    public Class<InlineBox<?>> getEncodedClass() {
      return (Class<InlineBox<?>>) ((Class<?>) InlineBox.class);
    }

    @Override
    @SuppressWarnings("unchecked")
    public void serialize(
        SerializationContext context, InlineBox<?> obj, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      writerCodec.serialize(context, (NestedSet<W>) obj.value(), codedOut);
    }

    @Override
    public DeferredValue<InlineBox<?>> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      DeferredValue<NestedSet<R>> deferred = readerCodec.deserializeDeferred(context, codedIn);
      return () -> new InlineBox<>(deferred.call());
    }
  }

  private record CorruptPayload(
      int depthAndOrder,
      boolean isEmpty,
      boolean isSingleton,
      @Nullable Object singleton,
      @Nullable Object[] array) {}

  private static final class CorruptBoxWriterCodec extends DeferredObjectCodec<InlineBox<?>> {
    private final CorruptPayload payload;

    private CorruptBoxWriterCodec(CorruptPayload payload) {
      this.payload = payload;
    }

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    @SuppressWarnings("unchecked")
    public Class<InlineBox<?>> getEncodedClass() {
      return (Class<InlineBox<?>>) ((Class<?>) InlineBox.class);
    }

    @Override
    public void serialize(
        SerializationContext context, InlineBox<?> ignored, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      codedOut.writeInt32NoTag(payload.depthAndOrder());
      codedOut.writeBoolNoTag(payload.isEmpty());
      if (payload.isEmpty()) {
        return;
      }
      codedOut.writeBoolNoTag(payload.isSingleton());
      if (payload.isSingleton()) {
        context.serialize(payload.singleton(), codedOut);
      } else {
        context.putSharedValue(payload.array(), NestedArrayCodec.nestedArrayCodec(), codedOut);
      }
    }

    @Override
    public DeferredValue<InlineBox<?>> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn) {
      throw new UnsupportedOperationException("write-only test codec");
    }
  }

  private record RawLengthSpec(int declaredLength, int trailingZeroBytes) {}

  private static final class RawLengthArrayCodec extends DeferredObjectCodec<RawLengthSpec> {
    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<RawLengthSpec> getEncodedClass() {
      return RawLengthSpec.class;
    }

    @Override
    public void serialize(
        SerializationContext context, RawLengthSpec spec, CodedOutputStream codedOut)
        throws IOException {
      codedOut.writeInt32NoTag(spec.declaredLength());
      if (spec.trailingZeroBytes() > 0) {
        codedOut.writeRawBytes(new byte[spec.trailingZeroBytes()]);
      }
    }

    @Override
    public DeferredValue<RawLengthSpec> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn) {
      throw new UnsupportedOperationException("write-only test codec");
    }
  }

  private static final class RawLeafArrayCodec extends DeferredObjectCodec<Object[]> {
    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<Object[]> getEncodedClass() {
      return Object[].class;
    }

    @Override
    public void serialize(SerializationContext context, Object[] obj, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      codedOut.writeInt32NoTag(obj.length);
      for (Object child : obj) {
        codedOut.writeBoolNoTag(/* value= */ false);
        context.serialize(child, codedOut);
      }
    }

    @Override
    public DeferredValue<Object[]> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn) {
      throw new UnsupportedOperationException("write-only test codec");
    }
  }

  private static final class CorruptSharedArrayWriterCodec
      extends DeferredObjectCodec<InlineBox<?>> {
    private final Object sharedTarget;
    private final DeferredObjectCodec<?> sharedCodec;

    private CorruptSharedArrayWriterCodec(Object sharedTarget, DeferredObjectCodec<?> sharedCodec) {
      this.sharedTarget = sharedTarget;
      this.sharedCodec = sharedCodec;
    }

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    @SuppressWarnings("unchecked")
    public Class<InlineBox<?>> getEncodedClass() {
      return (Class<InlineBox<?>>) ((Class<?>) InlineBox.class);
    }

    @Override
    @SuppressWarnings("unchecked")
    public void serialize(
        SerializationContext context, InlineBox<?> ignored, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      codedOut.writeInt32NoTag(/* value= */ 8);
      codedOut.writeBoolNoTag(/* value= */ false); // isEmpty
      codedOut.writeBoolNoTag(/* value= */ false); // isSingleton
      context.putSharedValue(sharedTarget, (DeferredObjectCodec<Object>) sharedCodec, codedOut);
    }

    @Override
    public DeferredValue<InlineBox<?>> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn) {
      throw new UnsupportedOperationException("write-only test codec");
    }
  }

  private static NestedSet<ItemA> deserializeCorrupt(CorruptPayload payload) throws Exception {
    return deserializeWithWriterCodec(new CorruptBoxWriterCodec(payload), /* sawCompressed= */ null);
  }

  private static void deserializeCorruptArrayLength(int declaredLength, int trailingZeroBytes)
      throws Exception {
    deserializeCorruptArrayLength(declaredLength, trailingZeroBytes, /* sawCompressed= */ null);
  }

  private static void deserializeCorruptArrayLength(
      int declaredLength, int trailingZeroBytes, @Nullable AtomicBoolean sawCompressed)
      throws Exception {
    deserializeWithWriterCodec(
        new CorruptSharedArrayWriterCodec(
            new RawLengthSpec(declaredLength, trailingZeroBytes), new RawLengthArrayCodec()),
        sawCompressed);
  }

  private static void deserializeCorruptRawLeafArray(Object[] rawArray) throws Exception {
    deserializeWithWriterCodec(
        new CorruptSharedArrayWriterCodec(rawArray, new RawLeafArrayCodec()),
        /* sawCompressed= */ null);
  }

  @SuppressWarnings("unchecked")
  private static NestedSet<ItemA> deserializeWithWriterCodec(
      DeferredObjectCodec<InlineBox<?>> writerCodec, @Nullable AtomicBoolean sawCompressed)
      throws Exception {
    UnownedNestedSetCodec<ItemA> readerCodec = UnownedNestedSetCodec.forType(ItemA.class);
    InMemoryFingerprintValueStore backing = new InMemoryFingerprintValueStore();
    FingerprintValueStore store =
        new FingerprintValueStore() {
          @Override
          public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
            if (sawCompressed != null && serializedBytes.length > 0 && serializedBytes[0] != 0) {
              sawCompressed.set(true);
            }
            return backing.put(fingerprint, serializedBytes);
          }

          @Override
          public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
            return backing.get(fingerprint);
          }
        };
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs writerCodecs =
        new ObjectCodecs(AutoRegistry.get().getBuilder().add(writerCodec).build());
    ObjectCodecs readerCodecs =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .add(new InlineBoxCodec<>(readerCodec, readerCodec))
                .build());
    SerializationResult<ByteString> serialized =
        writerCodecs.serializeMemoizedAndBlocking(
            writerFvs, new InlineBox<>(Order.STABLE_ORDER.emptySet()));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }
    return ((InlineBox<ItemA>)
            readerCodecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject()))
        .value();
  }

  @SuppressWarnings("unchecked")
  private static <
          W extends NestedSetsShouldBeInternedByEquality,
          R extends NestedSetsShouldBeInternedByEquality>
      NestedSet<R> roundTrip(
          UnownedNestedSetCodec<W> writerCodec,
          UnownedNestedSetCodec<R> readerCodec,
          NestedSet<W> original)
          throws Exception {
    FingerprintValueStore store = new InMemoryFingerprintValueStore();
    FingerprintValueService writerFvs = FingerprintValueService.createForTesting(store);
    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .add(new InlineBoxCodec<>(writerCodec, readerCodec))
                .build());
    SerializationResult<ByteString> serialized =
        codecs.serializeMemoizedAndBlocking(writerFvs, new InlineBox<>(original));
    if (serialized.getFutureToBlockWritesOn() != null) {
      serialized.getFutureToBlockWritesOn().get();
    }
    return ((InlineBox<R>)
            codecs.deserializeMemoizedAndBlocking(
                FingerprintValueService.createForTesting(store), serialized.getObject()))
        .value();
  }
}
