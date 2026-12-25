// Copyright 2024 The Bazel Authors. All rights reserved.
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

import static com.google.common.hash.Hashing.murmur3_128;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.Executors.newSingleThreadExecutor;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Throwables;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutor;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutorOwner;
import com.google.devtools.build.lib.util.DecimalBucketer;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;
import java.util.function.LongSupplier;
import javax.annotation.Nullable;

/**
 * Bundles the components needed to store serialized values by fingerprint, the storage interface,
 * the cache and the hash function for computing fingerprints.
 */
public final class FingerprintValueService implements KeyValueWriter {

  /** A {@link Fingerprinter} implementation for non-production use. */
  public static final Fingerprinter NONPROD_FINGERPRINTER =
      new Fingerprinter() {
        @Override
        public PackedFingerprint fingerprint(byte[] input) {
          return PackedFingerprint.fromBytes(murmur3_128().hashBytes(input).asBytes());
        }

        @Override
        public PackedFingerprint fingerprint(byte[] input, String salt) {
          return PackedFingerprint.fromBytes(
              murmur3_128()
                  .newHasher()
                  .putInt(salt.length())
                  .putUnencodedChars(salt)
                  .putBytes(input)
                  .hash()
                  .asBytes());
        }
      };

  private final SafeExecutor executor;
  private final FingerprintValueStore store;
  private final FingerprintValueCache cache;
  private final LongSupplier nanoTime;

  /**
   * The function used to generate fingerprints.
   *
   * <p>Used to derive {@link #fingerprintPlaceholder} and {@link #fingerprintLength}.
   */
  private final Fingerprinter fingerprinter;

  private final PackedFingerprint fingerprintPlaceholder;
  private final int fingerprintLength;

  private final DecimalBucketer getLatencyMicros = new DecimalBucketer();
  private final DecimalBucketer setLatencyMicros = new DecimalBucketer();

  /**
   * Returns an instance that uses a {@link FingerprintValueStore} that indicates a missing entry by
   * returning null, which is what analysis caching expects.
   */
  @VisibleForTesting
  public static FingerprintValueService createForAnalysisCacheTesting() {
    return createForTesting(new InMemoryFingerprintValueStore(true));
  }

  @VisibleForTesting
  public static FingerprintValueService createForTesting() {
    return createForTesting(
        new InMemoryFingerprintValueStore(), FingerprintValueCache.SyncMode.NOT_LINKED);
  }

  @VisibleForTesting
  public static FingerprintValueService createForTesting(FingerprintValueStore store) {
    return createForTesting(store, FingerprintValueCache.SyncMode.NOT_LINKED);
  }

  @VisibleForTesting
  public static FingerprintValueService createForTesting(FingerprintValueCache.SyncMode mode) {
    return createForTesting(new InMemoryFingerprintValueStore(), mode);
  }

  @VisibleForTesting
  public static FingerprintValueService createForTesting(
      FingerprintValueCache.SyncMode mode, int maxSerializationCacheSize) {
    return new FingerprintValueService(
        new SafeExecutorOwner(newSingleThreadExecutor()),
        new InMemoryFingerprintValueStore(),
        new FingerprintValueCache(mode, maxSerializationCacheSize),
        NONPROD_FINGERPRINTER);
  }

  private static FingerprintValueService createForTesting(
      FingerprintValueStore store, FingerprintValueCache.SyncMode mode) {
    return new FingerprintValueService(
        new SafeExecutorOwner(newSingleThreadExecutor()),
        store,
        new FingerprintValueCache(mode),
        NONPROD_FINGERPRINTER);
  }

  public FingerprintValueService(
      SafeExecutor executor,
      FingerprintValueStore store,
      FingerprintValueCache cache,
      Fingerprinter fingerprinter) {
    this(executor, store, cache, fingerprinter, System::nanoTime);
  }

  @VisibleForTesting
  FingerprintValueService(
      SafeExecutor executor,
      FingerprintValueStore store,
      FingerprintValueCache cache,
      Fingerprinter fingerprinter,
      LongSupplier nanoTime) {
    this.executor = executor;
    this.store = store;
    this.cache = cache;
    this.fingerprinter = fingerprinter;
    this.nanoTime = nanoTime;

    this.fingerprintPlaceholder = fingerprint(new byte[] {});
    this.fingerprintLength = fingerprintPlaceholder.toBytes().length;
  }

  /**
   * Serializes a {@link SkyKey}, concatenates it with the {@link FrontierNodeVersion}, computes the
   * fingerprint, and returns the {@link PackedFingerprint}.
   */
  public static PackedFingerprint computeFingerprint(
      FingerprintValueService fingerprintValueService,
      ObjectCodecs codecs,
      SkyKey key,
      FrontierNodeVersion nodeVersion)
      throws InterruptedException, SerializationException {
    AsyncSerializationTask serializeKeyTask =
        codecs.serializeMemoizedAsync(fingerprintValueService, key, /* profileCollector= */ null);
    serializeKeyTask.run();

    ListenableFuture<PackedFingerprint> fingerprintFuture =
        Futures.transform(
            serializeKeyTask,
            k ->
                fingerprintValueService.fingerprint(
                    nodeVersion.concat(k.getObject().toByteArray())),
            // Keys are hopefully small enough that it's reasonable to not spawn off a separate task
            directExecutor());

    try {
      return fingerprintFuture.get();
    } catch (ExecutionException e) {
      Throwables.throwIfInstanceOf(e.getCause(), SerializationException.class);
      throw new IllegalStateException(e);
    }
  }

  public void shutdown() {
    store.shutdown();
  }

  public Fingerprinter getFingerprinter() {
    return fingerprinter;
  }

  /** Delegates to {@link FingerprintValueStore#put}. */
  @Override
  public WriteStatus put(KeyBytesProvider fingerprint, byte[] serializedBytes) {
    long before = nanoTime.getAsLong();
    WriteStatus status = store.put(fingerprint, serializedBytes);
    status.addListener(
        () -> setLatencyMicros.add(TimeUnit.NANOSECONDS.toMicros(nanoTime.getAsLong() - before)),
        directExecutor());
    return status;
  }

  public FingerprintValueStore.Stats getStats() {
    FingerprintValueStore.Stats storeStats = store.getStats();
    return new FingerprintValueStore.Stats(
        storeStats.valueBytesReceived(),
        storeStats.valueBytesSent(),
        storeStats.keyBytesSent(),
        storeStats.entriesWritten(),
        storeStats.entriesFound(),
        storeStats.entriesNotFound(),
        storeStats.getBatches(),
        storeStats.setBatches(),
        getLatencyMicros.getBuckets(),
        setLatencyMicros.getBuckets(),
        storeStats.getBatchLatencyMicros(),
        storeStats.setBatchLatencyMicros());
  }

  /** Delegates to {@link FingerprintValueStore#get}. */
  public ListenableFuture<byte[]> get(KeyBytesProvider fingerprint) throws IOException {
    long before = nanoTime.getAsLong();
    ListenableFuture<byte[]> result = store.get(fingerprint);
    result.addListener(
        () -> getLatencyMicros.add(TimeUnit.NANOSECONDS.toMicros(nanoTime.getAsLong() - before)),
        directExecutor());
    return result;
  }

  /** Delegates to {@link FingerprintValueCache#getOrClaimPutOperation}. */
  @Nullable
  Object getOrClaimPutOperation(Object obj, ListenableFuture<PutOperation> putOperation) {
    return cache.getOrClaimPutOperation(obj, putOperation);
  }

  /** Delegates to {@link FingerprintValueCache#getOrClaimGetOperation}. */
  @Nullable
  Object getOrClaimGetOperation(
      PackedFingerprint fingerprint, ListenableFuture<Object> getOperation) {
    return cache.getOrClaimGetOperation(fingerprint, getOperation);
  }

  /** Computes the fingerprint of {@code bytes}. */
  @Override
  public PackedFingerprint fingerprint(byte[] bytes) {
    return fingerprinter.fingerprint(bytes);
  }

  /** Computes the fingerprint of {@code bytes} with a salt. */
  @Override
  public PackedFingerprint fingerprint(byte[] bytes, String salt) {
    return fingerprinter.fingerprint(bytes, salt);
  }

  /** Convenience overload of {@link #fingerprint(byte[])}. */
  @VisibleForTesting
  PackedFingerprint fingerprint(ByteString bytes) {
    return fingerprint(bytes.toByteArray());
  }

  /**
   * A placeholder fingerprint to use when the actual fingerprint is not yet available.
   *
   * <p>The placeholder has the same length as the real fingerprint so the real fingerprint can
   * overwrite the placeholder when it becomes available.
   */
  PackedFingerprint fingerprintPlaceholder() {
    return fingerprintPlaceholder;
  }

  /** The fixed length of fingerprints. */
  int fingerprintLength() {
    return fingerprintLength;
  }

  /**
   * Executor for scheduling work related to serializing and deserializing values from the
   * fingerprint value store.
   *
   * <p>Technically, this should be plumbed separately but for the time being, {@link
   * FingerprintValueService} is a convenient container for the {@link Executor}.
   */
  public SafeExecutor getExecutor() {
    return executor;
  }

  @VisibleForTesting
  public FingerprintValueStore getStoreForTesting() {
    return store;
  }

  @VisibleForTesting
  public PackedFingerprint getCachedFingerprintForTesting(Object object) {
    return (PackedFingerprint) cache.getSerializationCache().getIfPresent(object);
  }

  @VisibleForTesting
  public long getSerializationCacheSizeForTesting() {
    return cache.getSerializationCache().estimatedSize();
  }

  @VisibleForTesting
  public void cacheCleanUpForTesting() {
    cache.cleanUpForTesting();
  }
}
