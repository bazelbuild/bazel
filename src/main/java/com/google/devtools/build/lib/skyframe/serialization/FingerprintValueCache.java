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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.util.concurrent.FutureCallback;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.skyframe.serialization.FutureHelpers.FutureStatusCallback;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.LookupAbandonedException;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.MissingSharedValueBytesException;
import java.io.IOException;
import java.util.concurrent.ExecutionException;
import javax.annotation.Nullable;

/**
 * A bidirectional, in-memory, weak cache storing fingerprint ↔ value associations for the {@link
 * FingerprintValueStore}.
 */
public final class FingerprintValueCache {
  /**
   * Fingerprint to value cache.
   *
   * <p>Used to deduplicate fetches, or in some cases, where the object to be fetched was already
   * serialized, retrieves the already existing object.
   *
   * <p>Keyed directly by the 128-bit fingerprint ({@code lo}, {@code hi}) without wrapper objects.
   *
   * <p>The values in this cache are always {@code Object} or {@code ListenableFuture<Object>}. We
   * avoid a common wrapper object both for memory efficiency and because our cache eviction policy
   * is based on value GC, and wrapper objects would defeat that.
   *
   * <p>While a fetch for the contents is outstanding, the value in the cache will be a {@link
   * ListenableFuture}. When it is resolved, it is replaced with the unwrapped {@code Object}.
   */
  private final DeserializationCache deserializationCache = new DeserializationCache();

  private static final ListenableFuture<Object> MISSING_SHARED_VALUE_BYTES_FUTURE =
      immediateFailedFuture(MissingSharedValueBytesException.INSTANCE);

  /**
   * {@link Object} contents to store result mapping, eventually a fingerprint, but a future while
   * in-flight or in case of errors.
   *
   * <p>This cache deduplicates serializing the same contents to the {@link FingerprintValueStore}.
   * Its entries are as follows.
   *
   * <ul>
   *   <li>key: the content value object, using reference equality
   *   <li>value: either a {@code ListenableFuture<PutOperation>} when the operation is in flight or
   *       a {@link PackedFingerprint} fingerprint when it is complete
   * </ul>
   *
   * <p>{@code ListenableFuture<PutOperation>} contains two distinct asynchronous operations.
   *
   * <ul>
   *   <li><em>Outer {@code ListenableFuture}</em>: represents the asynchronous completion of
   *       serialization, fingerprinting and the initialization of the {@link
   *       FingerprintValueStore#put} operation.
   *   <li><em>{@link PutOperation#writeStatus}</em>: represents the completion of the {@link
   *       FingerprintValueStore#put} operation.
   * </ul>
   */
  private final Cache<Object, Object> serializationCache;

  private final SyncMode mode;

  /** Determines synchronization behavior of the bidirectional cache. */
  public enum SyncMode {
    /**
     * Keeps the two caches {@link #serializationCache} and {@link #deserializationCache}
     * synchronized in a best-effort manner.
     *
     * <p>When a cache operation completes asynchronously, it updates the cache entry's value from a
     * future pointing to the result to the result itself. It also updates the reverse mapping at
     * the same time. This may save work when the client is simultaneously a cache reader and
     * writer.
     */
    LINKED,
    /**
     * The two caches are not synchronized.
     *
     * <p>This saves memory when the client is exclusively a reader or writer.
     *
     * <p>It is also useful in testing round-tripping behavior when populating the reverse mapping
     * would cause a cache hit that reduces test coverage. That is, when linked, serialization
     * followed by deserialization would result in a cache hit that skips actual deserialization
     * work.
     */
    NOT_LINKED,
  }

  /** Constructs a {@link SyncMode#LINKED} cache with an unbounded serialization cache. */
  public FingerprintValueCache() {
    this(SyncMode.LINKED);
  }

  /** Constructs a {@link FingerprintValueCache} with an unbounded serialization cache. */
  public FingerprintValueCache(SyncMode mode) {
    this(mode, /* maxSerializationCacheSize= */ -1);
  }

  /**
   * Constructs a {@link FingerprintValueCache}.
   *
   * @param mode synchronization behavior between the two caches
   * @param maxSerializationCacheSize maximum number of entries in {@link #serializationCache}, or
   *     {@code -1} for unbounded
   */
  public FingerprintValueCache(SyncMode mode, int maxSerializationCacheSize) {
    checkArgument(
        maxSerializationCacheSize >= -1,
        "maxSerializationCacheSize must be >= -1, got %s",
        maxSerializationCacheSize);
    this.mode = mode;
    Caffeine<Object, Object> builder = Caffeine.newBuilder().weakKeys();
    if (maxSerializationCacheSize >= 0) {
      builder
          .initialCapacity(
              Math.min(SerializationConstants.DESERIALIZATION_POOL_SIZE, maxSerializationCacheSize))
          .maximumSize(maxSerializationCacheSize);
    } else {
      builder.initialCapacity(SerializationConstants.DESERIALIZATION_POOL_SIZE);
    }
    this.serializationCache = builder.build();
  }

  @VisibleForTesting
  Cache<Object, Object> getSerializationCache() {
    return serializationCache;
  }

  /**
   * Gets the result of a previous {@code putOperation} or registers a new one for {@code obj}, the
   * {@link #serializationCache} key.
   *
   * <p>If the {@code obj} has already been serialized or if its serialization is in-flight, returns
   * a non-null object that may be either:
   *
   * <ul>
   *   <li>a {@code ListenableFuture<PutOperation>} if it is still in flight; or
   *   <li>a {@link PackedFingerprint} fingerprint if writing to remote storage is successful.
   * </ul>
   *
   * <p>If a {@code ListenableFuture<PutOperation>} is returned, its expected {@link
   * ExecutionException} causes are {@link SerializationException} and {@link IOException}. The
   * caller must ensure that these are the only possible causes.
   *
   * <p>If a previous operation is returned, {@code putOperation} is ignored. Otherwise, if a null
   * value is returned, the caller owns the {@code putOperation} and must ensure it completes and
   * handle its errors.
   */
  @Nullable
  Object getOrClaimPutOperation(Object obj, ListenableFuture<PutOperation> putOperation) {
    // Any contention here is caused by two threads racing to serialize the same object. Since
    // the serialization is pure CPU work, it's tempting to simplify this code by using
    // `computeIfAbsent` instead. That unfortunately leads to recursive `ConcurrentMap` updates,
    // which isn't supported.
    Object previous = serializationCache.asMap().putIfAbsent(obj, putOperation);
    if (previous != null) {
      return previous;
    }
    unwrapFingerprintWhenDone(obj, putOperation);
    return null;
  }

  /**
   * Gets the result of a previous {@code getOperation} or registers a new one for {@code
   * fingerprint}, the {@link #deserializationCache} key.
   *
   * <p>This is used to avoid deduplicate fetches or fetching an object that had already been
   * serialized from this cache. If the key is for an already stored or retrieved object, or one
   * where retrievial is in-flight, returns a non-null value that can be one of the following.
   *
   * <ul>
   *   <li>a {@code ListenableFuture<Object>} if retrieval is in-flight; or
   *   <li>an {@link Object} if it is already known for the key.
   * </ul>
   *
   * <p>If a {@code ListenableFuture<Object>} is returned, its possible {@link ExecutionException}
   * causes are {@link SerializationException}, {@link IOException} and {@link
   * MissingFingerprintValueException}. The caller must ensure these are the only possible causes.
   *
   * <p>If a non-null value is returned, {@code getOperation} is ignored. Otherwise, when this
   * returns null, the caller must ensure that {@code getOperation} is eventually completed with the
   * or an error. The caller is responsible for handling errors.
   */
  @Nullable
  Object getOrClaimGetOperation(
      PackedFingerprint fingerprint, ListenableFuture<Object> getOperation) {
    Object previous = deserializationCache.putIfAbsent(fingerprint, getOperation);
    if (previous != null) {
      return previous;
    }
    unwrapValueWhenDone(fingerprint, getOperation);
    return null;
  }

  /** Forces internal cache maintenance for testing. */
  @VisibleForTesting
  public void cleanUpForTesting() {
    serializationCache.cleanUp();
    deserializationCache.cleanUp();
  }

  /** Populates the reverse mapping and unwraps futures when they are no longer needed. */
  private void unwrapFingerprintWhenDone(Object obj, ListenableFuture<PutOperation> putOperation) {
    Futures.addCallback(
        putOperation,
        new FutureCallback<PutOperation>() {
          @Override
          public void onSuccess(PutOperation operation) {
            // Serialization and fingerprinting has succeeded and storing the bytes in the
            // FingerprintValueStore has started.

            if (mode.equals(SyncMode.LINKED)) {
              // Stores the reverse mapping in `deserializationCache`.
              deserializationCache.put(operation.fingerprint(), obj);
            }

            // It's possible to discard the outermost future at this point and only keep the
            // PutOperation instead, but for simplicity, discards both once both succeed.

            Futures.addCallback(
                operation.writeStatus(),
                new FutureStatusCallback() {
                  @Override
                  public void onSuccess() {
                    // The object has been successfully written to remote storage. Discards all the
                    // wrappers.
                    serializationCache.put(obj, operation.fingerprint());
                  }

                  @Override
                  public void onFailure(Throwable t) {
                    // Failure will be reported by the owner of `putOperation`.
                  }
                },
                directExecutor());
          }

          @Override
          public void onFailure(Throwable t) {
            // Failure will be reported by the owner of `putOperation`.
          }
        },
        directExecutor());
  }

  /** Unwraps the future and populates the reverse mapping when done. */
  private void unwrapValueWhenDone(
      PackedFingerprint fingerprint, ListenableFuture<Object> getOperation) {
    Futures.addCallback(
        getOperation,
        new FutureCallback<Object>() {
          @Override
          public void onSuccess(Object value) {
            deserializationCache.put(fingerprint, value);
            if (mode.equals(SyncMode.LINKED)) {
              // Stores the reverse mapping in `serializationCache`.
              serializationCache.put(value, fingerprint);
            }
          }

          @Override
          public void onFailure(Throwable t) {
            // Failure will be reported by the owner of the `getOperation`.

            // If a value fails to deserialize because it's missing bytes for a
            // shared value, it will consistently fail for any subsequent
            // lookups, so cache the failure.
            if (t instanceof MissingSharedValueBytesException) {
              deserializationCache.put(fingerprint, MISSING_SHARED_VALUE_BYTES_FUTURE);
            } else if (t instanceof LookupAbandonedException) {
              // LookupAbandonedException means the owning SkyKey abandoned its Skyframe lookups
              // due to compute-state eviction, interruption, or a PeerFailedException when an
              // unrelated sibling under the same SkyKey missed bytes, rather than this value
              // itself being missing.
              //
              // Removing only this future by identity lets later SkyKeys retry healthy siblings
              // immediately instead of hitting the failed future until weak-value GC runs, while
              // preserving concurrent puts, newer retries, and cached
              // MISSING_SHARED_VALUE_BYTES_FUTURE entries for actual misses.
              deserializationCache.remove(fingerprint, getOperation);
            }
          }
        },
        directExecutor());
  }
}
