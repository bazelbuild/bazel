// Copyright 2018 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.aggregateWriteStatuses;
import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Stopwatch;
import com.google.common.collect.ImmutableList;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.Hashing;
import com.google.common.util.concurrent.AbstractFuture;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.skyframe.serialization.DeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore.MissingFingerprintValueException;
import com.google.devtools.build.lib.skyframe.serialization.InMemoryFingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint;
import com.google.devtools.build.lib.skyframe.serialization.PutOperation;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationDependencyProvider;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatus;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.SettableWriteStatus;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.time.Duration;
import java.util.HashSet;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executor;
import java.util.function.Function;

/**
 * Supports association between fingerprints and NestedSet contents. A single NestedSetStore
 * instance should be globally available across a single process.
 *
 * <p>Maintains the fingerprint → contents side of the bimap by decomposing nested Object[]'s.
 *
 * <p>For example, suppose the NestedSet A can be drawn as:
 *
 * <pre>
 *         A
 *       /  \
 *      B   C
 *     / \
 *    D  E
 * </pre>
 *
 * <p>Then, in memory, A = [[D, E], C]. To store the NestedSet, we would rely on the fingerprint
 * value FPb = fingerprint([D, E]) and write
 *
 * <pre>{@code A -> fingerprint(FPb, C)}</pre>
 *
 * <p>On retrieval, A will be reconstructed by first retrieving A using its fingerprint, and then
 * recursively retrieving B using its fingerprint.
 */
public class NestedSetStore {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final Duration FETCH_FROM_STORAGE_LOGGING_THRESHOLD = Duration.ofSeconds(5);

  public static final Function<SerializationDependencyProvider, ?> NO_CONTEXT = ctx -> "";

  private final FingerprintValueStore fingerprintValueStore;
  private final Executor executor;
  private final NestedSetSerializationCache nestedSetCache;
  private final Function<SerializationDependencyProvider, ?> cacheContextFn;

  /**
   * Creates a NestedSetStore with the provided {@link FingerprintValueStore} and executor for
   * deserialization.
   *
   * <p>Takes a function that produces a caching context object from a {@link
   * SerializationDependencyProvider}. The context should work as described in {@link
   * NestedSetSerializationCache} to disambiguate different contents that have the same serialized
   * representation. If a one-to-one correspondence between contents and serialized representation
   * is guaranteed, use {@link #NO_CONTEXT}, which uses a constant object for the cache context.
   */
  public NestedSetStore(
      FingerprintValueStore fingerprintValueStore,
      Executor executor,
      BugReporter bugReporter,
      Function<SerializationDependencyProvider, ?> cacheContextFn) {
    this(
        fingerprintValueStore,
        executor,
        new NestedSetSerializationCache(bugReporter),
        cacheContextFn);
  }

  @VisibleForTesting
  NestedSetStore(
      FingerprintValueStore fingerprintValueStore,
      Executor executor,
      NestedSetSerializationCache nestedSetCache,
      Function<SerializationDependencyProvider, ?> cacheContextFn) {
    this.fingerprintValueStore = checkNotNull(fingerprintValueStore);
    this.executor = checkNotNull(executor);
    this.nestedSetCache = checkNotNull(nestedSetCache);
    this.cacheContextFn = checkNotNull(cacheContextFn);
  }

  /** Creates a NestedSetStore with an in-memory storage backend and no caching context. */
  public static NestedSetStore inMemory() {
    return new NestedSetStore(
        new InMemoryFingerprintValueStore(),
        directExecutor(),
        BugReporter.defaultInstance(),
        NO_CONTEXT);
  }

  /** Cancels pending fetch futures and evicts failed write entries from the cache. */
  public void cleanUp() {
    nestedSetCache.cleanUp();
  }

  /**
   * Computes and returns the fingerprint for the given {@link NestedSet} contents using the given
   * {@link SerializationContext}, while also associating the contents with the computed fingerprint
   * in the store. Recursively does the same for all transitive {@code Object[]} members of the
   * provided contents.
   *
   * <p>We wish to compute a fingerprint for each array only once. However, this is not currently
   * enforced, due to the check-then-act race below, where we check {@link
   * NestedSetSerializationCache#fingerprintForContents} and then, significantly later, call {@link
   * NestedSetSerializationCache#putIfAbsent}. It is not straightforward to solve this with a
   * typical cache loader because the fingerprint computation is recursive, and cache loaders must
   * not attempt to update the cache while loading a result. Even if we duplicate fingerprint
   * computation, only one thread will end up calling {@link FingerprintValueStore#put} (the one
   * that wins the race to {@link NestedSetSerializationCache#putIfAbsent}).
   */
  PutOperation computeFingerprintAndStore(
      Object[] contents, SerializationContext serializationContext)
      throws SerializationException, IOException {
    return computeFingerprintAndStore(
        contents, serializationContext, cacheContextFn.apply(serializationContext));
  }

  private PutOperation computeFingerprintAndStore(
      Object[] contents, SerializationContext serializationContext, Object cacheContext)
      throws SerializationException, IOException {
    PutOperation priorFingerprint = nestedSetCache.fingerprintForContents(contents);
    if (priorFingerprint != null) {
      return priorFingerprint;
    }

    // Resolve transitive children first so duplicate child fingerprints can be dropped before
    // writing the element count. Keeping the first occurrence preserves toList() order for every
    // Order, including LINK_ORDER.
    Object[] resolvedContents = new Object[contents.length];
    int resolvedCount = 0;
    PutOperation firstChildPut = null;
    HashSet<PackedFingerprint> seenChildFingerprints = null;
    ImmutableList.Builder<WriteStatus> futureBuilder = ImmutableList.builder();

    for (int i = 0; i < contents.length; i++) {
      Object child = contents[i];
      if (child instanceof Object[] childArray) {
        PutOperation childPut =
            computeFingerprintAndStore(childArray, serializationContext, cacheContext);
        PackedFingerprint childFingerprint = childPut.fingerprint();
        if (firstChildPut == null) {
          firstChildPut = childPut;
        } else if (seenChildFingerprints == null) {
          if (childFingerprint.equals(firstChildPut.fingerprint())) {
            continue;
          }
          seenChildFingerprints = HashSet.newHashSet(contents.length - i + 1);
          seenChildFingerprints.add(firstChildPut.fingerprint());
          seenChildFingerprints.add(childFingerprint);
        } else if (!seenChildFingerprints.add(childFingerprint)) {
          continue;
        }
        resolvedContents[resolvedCount++] = childFingerprint;
        futureBuilder.add(childPut.writeStatus());
      } else {
        resolvedContents[resolvedCount++] = child;
      }
    }

    if (resolvedCount == 1 && firstChildPut != null) {
      // Every entry collapsed to a single transitive child. Reuse its fingerprint directly so we
      // never write a length-1 array, which would violate NestedSet's invariant that arrays have
      // at least two elements.
      PutOperation existingResult =
          nestedSetCache.putContentsToFingerprintIfAbsent(contents, firstChildPut);
      return existingResult != null ? existingResult : firstChildPut;
    }

    // For every fingerprint computation, we need to use a new memoization table.  This is required
    // to guarantee that the same child will always have the same fingerprint - otherwise,
    // differences in memoization context could cause part of a child to be memoized in one
    // fingerprinting but not in the other.  We expect this clearing of memoization state to be a
    // major source of extra work over the naive serialization approach.  The same value may have to
    // be serialized many times across separate fingerprintings.
    SerializationContext newSerializationContext = serializationContext.getFreshContext();
    ByteArrayOutputStream byteArrayOutputStream = new ByteArrayOutputStream();
    CodedOutputStream codedOutputStream = CodedOutputStream.newInstance(byteArrayOutputStream);

    try {
      codedOutputStream.writeInt32NoTag(resolvedCount);
      for (int i = 0; i < resolvedCount; i++) {
        newSerializationContext.serialize(resolvedContents[i], codedOutputStream);
      }
      codedOutputStream.flush();
    } catch (IOException e) {
      throw new SerializationException("Could not serialize NestedSet contents", e);
    }

    byte[] serializedBytes = byteArrayOutputStream.toByteArray();
    // TODO: b/368012715 - reconsider use of md5.
    PackedFingerprint fingerprint =
        PackedFingerprint.fromBytes(Hashing.md5().hashBytes(serializedBytes).asBytes());
    var localWriteFuture = new SettableWriteStatus();
    futureBuilder.add(localWriteFuture);

    // If this is a NestedSet<NestedSet>, serialization of the contents will itself have writes.
    WriteStatus innerWriteFutures = newSerializationContext.createFutureToBlockWritingOn();
    if (innerWriteFutures != null) {
      futureBuilder.add(innerWriteFutures);
    }

    var result = new PutOperation(fingerprint, aggregateWriteStatuses(futureBuilder.build()));

    PutOperation existingResult = nestedSetCache.putIfAbsent(contents, result, cacheContext);
    if (existingResult != null) {
      return existingResult; // Another thread won the fingerprint computation race.
    }

    // This fingerprint was not cached previously, so we must ensure that it is written to storage.
    localWriteFuture.completeWith(fingerprintValueStore.put(fingerprint, serializedBytes));
    return result;
  }

  @SuppressWarnings("unchecked")
  private static ListenableFuture<Object[]> maybeWrapInFuture(Object contents) {
    if (contents instanceof Object[]) {
      return immediateFuture((Object[]) contents);
    }
    return (ListenableFuture<Object[]>) contents;
  }

  /**
   * Retrieves and deserializes the NestedSet contents associated with the given fingerprint.
   *
   * <p>We wish to only do one deserialization per fingerprint. This is enforced by the {@link
   * #nestedSetCache}, which is responsible for returning the actual contents or the canonical
   * future that will contain the results of the deserialization. If that future is not owned by the
   * current call of this method, it doesn't have to do anything further.
   *
   * <p>The return value is either an {@code Object[]} or a {@code ListenableFuture<Object[]>},
   * which may be completed with a {@link MissingFingerprintValueException}.
   */
  Object getContentsAndDeserialize(
      PackedFingerprint fingerprint, DeserializationContext deserializationContext)
      throws IOException {
    return getContentsAndDeserialize(
        fingerprint, deserializationContext, cacheContextFn.apply(deserializationContext));
  }

  // All callers will test on type and check return value if it's a future.
  @SuppressWarnings("FutureReturnValueIgnored")
  private Object getContentsAndDeserialize(
      PackedFingerprint fingerprint,
      DeserializationContext deserializationContext,
      Object cacheContext)
      throws IOException {
    DeserializationFuture future = new DeserializationFuture();
    Object contents = nestedSetCache.putFutureIfAbsent(fingerprint, future, cacheContext);
    if (contents != null) {
      return contents;
    }
    ListenableFuture<byte[]> retrieved = fingerprintValueStore.get(fingerprint);
    Stopwatch fetchStopwatch = Stopwatch.createStarted();
    future.setFuture(
        Futures.transformAsync(
            retrieved,
            bytes -> {
              // The future should have failed with MissingFingerprintValueException if the
              // fingerprint was not present in the FingerprintValueStore.
              checkNotNull(bytes);

              Duration fetchDuration = fetchStopwatch.elapsed();
              if (FETCH_FROM_STORAGE_LOGGING_THRESHOLD.compareTo(fetchDuration) < 0) {
                logger.atInfo().atMostEvery(5, SECONDS).log(
                    "NestedSet fetch took: %dms, size: %dB",
                    fetchDuration.toMillis(), bytes.length);
              }

              CodedInputStream codedIn = CodedInputStream.newInstance(bytes);
              int numberOfElements = codedIn.readInt32();
              DeserializationContext newDeserializationContext =
                  deserializationContext.getFreshContext();

              // The elements of this list are futures for the deserialized values of these
              // NestedSet contents. For direct members, the futures complete immediately and yield
              // an Object. For transitive members (fingerprints), the futures complete with the
              // underlying fetch, and yield Object[]s.
              ImmutableList.Builder<ListenableFuture<?>> deserializationFutures =
                  ImmutableList.builderWithExpectedSize(numberOfElements);
              for (int i = 0; i < numberOfElements; i++) {
                if (future.isCancelled()) {
                  throw new CancellationException("NestedSet deserialization cancelled");
                }
                Object deserializedElement = newDeserializationContext.deserialize(codedIn);
                if (deserializedElement instanceof PackedFingerprint transitiveFingerprint) {
                  Object innerContents =
                      getContentsAndDeserialize(
                          transitiveFingerprint, deserializationContext, cacheContext);
                  deserializationFutures.add(maybeWrapInFuture(innerContents));
                } else {
                  deserializationFutures.add(Futures.immediateFuture(deserializedElement));
                }
              }

              return Futures.transform(
                  Futures.allAsList(deserializationFutures.build()), List::toArray, executor);
            },
            executor));
    return future;
  }

  /**
   * Future representing in-progress {@link NestedSet} deserialization that overrides {@link
   * #toString} to avoid recursively formatting its {@code setFuture} delegate chain.
   *
   * <p>Without this override, {@link AbstractFuture#toString} would traverse pending futures across
   * the {@link NestedSet} DAG without visited node deduplication, causing exponential string
   * expansion and OOMs on deep diamond DAGs. Notably, this is called in production code when
   * constructing a {@link TimeoutException} message in {@link NestedSet#toListWithTimeout}.
   */
  private static final class DeserializationFuture extends AbstractFuture<Object[]> {

    @Override // Increase visibility.
    protected boolean setFuture(ListenableFuture<? extends Object[]> future) {
      return super.setFuture(future);
    }

    @Override
    public String toString() {
      String status = isCancelled() ? "CANCELLED" : isDone() ? "DONE" : "PENDING";
      return "DeserializationFuture@%s[status=%s]"
          .formatted(Integer.toHexString(System.identityHashCode(this)), status);
    }
  }
}
