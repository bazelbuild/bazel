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

import static com.google.common.base.Throwables.throwIfInstanceOf;
import static com.google.common.util.concurrent.Futures.addCallback;
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.common.util.concurrent.FutureCallback;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.LookupAbandonedException;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.StateEvictedException;
import com.google.devtools.build.lib.skyframe.serialization.analysis.FileOpNodeMemoizingLookup;
import com.google.devtools.build.lib.skyframe.serialization.analysis.LookupResult;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCacheClient;
import com.google.devtools.build.lib.skyframe.serialization.analysis.SkycacheChannelStateAdvisor;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.devtools.build.skyframe.SkyFunction.Environment.SkyKeyComputeState;
import com.google.devtools.build.skyframe.SkyFunction.LookupEnvironment;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import com.google.protobuf.ByteString;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import javax.annotation.Nullable;

/** Fetches remotely stored {@link SkyValue}s by {@link SkyKey}. */
public final class SkyValueRetriever {

  private final FingerprintValueService fingerprintValueService;
  private final ObjectCodecs codecs;
  private final FrontierNodeVersion frontierNodeVersion;
  @Nullable private final FileOpNodeMemoizingLookup fileOpNodes;
  private final SkycacheChannelStateAdvisor channelStateAdvisor;

  public SkyValueRetriever(
      FingerprintValueService fingerprintValueService,
      ObjectCodecs codecs,
      FrontierNodeVersion frontierNodeVersion,
      @Nullable FileOpNodeMemoizingLookup fileOpNodes,
      SkycacheChannelStateAdvisor channelStateAdvisor) {
    this.fingerprintValueService = fingerprintValueService;
    this.codecs = codecs;
    this.frontierNodeVersion = frontierNodeVersion;
    this.fileOpNodes = fileOpNodes;
    this.channelStateAdvisor = Preconditions.checkNotNull(channelStateAdvisor);
  }

  /**
   * A wrapper for the mutable state of the analysis cache deserialization machinery.
   *
   * <p>It's mostly a continuation but also contains various kinds of data mostly useful for
   * debugging that are orthogonal to the continuation.
   */
  public enum RetrievalPhase {
    TOTAL,
    INITIAL_QUERY,
    WAITING_FOR_CACHE_SERVICE_RESPONSE,
    WAITING_FOR_FUTURE_LOOKUP_CONTINUATION,
    WAITING_FOR_LOOKUP_CONTINUATION,
    WAITING_FOR_FUTURE_RESULT
  }

  public static final class RetrievalContext {
    @GuardedBy("this")
    private SerializationState state;

    @GuardedBy("this")
    private boolean stateEvicted;

    private int restarts;
    private boolean resultRecorded;
    @Nullable private ByteString invalidationFingerprint;
    private long startTimestampNanos;
    private long lastTransitionTimestampNanos;
    private final EnumMap<RetrievalPhase, Long> phaseDurationNanos =
        new EnumMap<>(RetrievalPhase.class);

    public RetrievalContext() {
      state = InitialQuery.INITIAL_QUERY;
      restarts = 0;
      startTimestampNanos = 0;
      lastTransitionTimestampNanos = 0;
    }

    public synchronized SerializationState getState() {
      return state;
    }

    private void cleanupSerializationState() {
      SerializationState stateToCleanUp;
      synchronized (this) {
        if (stateEvicted) {
          return;
        }
        stateEvicted = true;
        stateToCleanUp = this.state;
      }
      stateToCleanUp.cleanupSerializationState();
    }

    public int getRestarts() {
      return restarts;
    }

    public void addRestart() {
      restarts++;
    }

    /**
     * Marks that the terminal retrieval result has been recorded for metrics and returns {@code
     * true} on the first call, or {@code false} if already recorded on an earlier Skyframe restart.
     */
    public boolean markResultRecorded() {
      if (resultRecorded) {
        return false;
      }
      resultRecorded = true;
      return true;
    }

    @Nullable
    public ByteString getInvalidationFingerprint() {
      return invalidationFingerprint;
    }

    public void setInvalidationFingerprint(ByteString invalidationFingerprint) {
      this.invalidationFingerprint = invalidationFingerprint;
    }

    public boolean isInitialQuery() {
      return getState() == InitialQuery.INITIAL_QUERY;
    }

    public void setStartTimestampNanos(long startTimestampNanos) {
      this.startTimestampNanos = startTimestampNanos;
      this.lastTransitionTimestampNanos = startTimestampNanos;
    }

    private void transitionTo(SerializationState nextState) {
      long now = BlazeClock.nanoTime();
      SerializationState previousState;
      boolean evicted;
      synchronized (this) {
        previousState = this.state;
        this.state = nextState;
        evicted = stateEvicted;
      }
      if (lastTransitionTimestampNanos != 0) {
        RetrievalPhase currentPhase = getPhase(previousState);
        if (currentPhase != null) {
          long elapsed = now - lastTransitionTimestampNanos;
          Long old = phaseDurationNanos.put(currentPhase, elapsed);
          Preconditions.checkState(old == null);
        }
      }
      this.lastTransitionTimestampNanos = now;
      if (evicted) {
        // Compute state was evicted asynchronously while an evaluator thread was concurrently
        // executing tryRetrieve before transitioning to nextState.
        nextState.cleanupSerializationState();
      }
    }

    private static RetrievalPhase getPhase(SerializationState state) {
      return switch (state) {
        case InitialQuery unused -> RetrievalPhase.INITIAL_QUERY;
        case WaitingForCacheServiceResponse unused ->
            RetrievalPhase.WAITING_FOR_CACHE_SERVICE_RESPONSE;
        case WaitingForFutureLookupContinuation unused ->
            RetrievalPhase.WAITING_FOR_FUTURE_LOOKUP_CONTINUATION;
        case WaitingForLookupContinuation unused -> RetrievalPhase.WAITING_FOR_LOOKUP_CONTINUATION;
        case WaitingForFutureResult unused -> RetrievalPhase.WAITING_FOR_FUTURE_RESULT;
        case NoCachedData unused -> throw new IllegalStateException();
        case RetrievedValue unused -> throw new IllegalStateException();
      };
    }

    public void recordPhaseDurationNanos(RetrievalPhase phase, long nanos) {
      Long old = phaseDurationNanos.put(phase, nanos);
      Preconditions.checkState(old == null);
    }

    public ImmutableMap<RetrievalPhase, Long> getPhaseDurationMicros() {
      ImmutableMap.Builder<RetrievalPhase, Long> builder = ImmutableMap.builder();
      builder.put(RetrievalPhase.TOTAL, getTotalElapsedTimeMicros());
      for (RetrievalPhase phase : RetrievalPhase.values()) {
        if (phase == RetrievalPhase.TOTAL) {
          continue;
        }
        long nanos = phaseDurationNanos.getOrDefault(phase, 0L);
        builder.put(phase, nanos / 1000L);
      }
      return builder.buildOrThrow();
    }

    public long getTotalElapsedTimeMicros() {
      if (startTimestampNanos == 0) {
        return 0L;
      }
      return (BlazeClock.nanoTime() - startTimestampNanos) / 1000L;
    }

    private SerializationException failWithSerializationException(SerializationException e) {
      transitionTo(NoCachedData.of(e.getReason()));
      return e;
    }

    private SerializationException failWithSerializationException(String message, Throwable cause) {
      if (cause instanceof ExecutionException) {
        // Background futures (such as analysisCacheClient.lookup and SharedBytesProcessor) may
        // fail with an Error; unwrap and rethrow Error on the evaluator thread instead of
        // treating it as a recoverable cache miss.
        throwIfInstanceOf(cause.getCause(), Error.class);
      }
      return failWithSerializationException(new SerializationException(message, cause));
    }
  }

  /**
   * A {@link SkyKeyComputeState} implementation may additionally support this interface to enable
   * the {@link SkyFunction} to use {@link #tryRetrieve}.
   *
   * <p>Provides access to a {@link SerializationState} that is intended to persist across Skyframe
   * restarts and which is used to represent the state of the serialization machinery.
   */
  public interface RetrievalContextProvider {
    RetrievalContext getRetrievalContext();
  }

  /** A {@link RetrievalContextProvider} implemented as a {@link SkyKeyComputeState}. */
  public static class SerializableSkyKeyComputeState
      implements RetrievalContextProvider, SkyKeyComputeState {
    @GuardedBy("this")
    @Nullable
    private RetrievalContext retrievalContext;

    @GuardedBy("this")
    private boolean closed;

    @Override
    public final synchronized RetrievalContext getRetrievalContext() {
      if (retrievalContext == null) {
        retrievalContext = new RetrievalContext();
        if (closed) {
          retrievalContext.cleanupSerializationState();
        }
      }
      return retrievalContext;
    }

    @Override
    public final synchronized void close() {
      closed = true;
      if (retrievalContext != null) {
        retrievalContext.cleanupSerializationState();
      }
    }
  }

  /**
   * Opaque state of serialization.
   *
   * <p>Clients must call {@link #cleanupSerializationState()} if state is evicted.
   *
   * <p>Each permitted type corresponds to a mostly sequential state.
   *
   * <ol>
   *   <li>{@link InitialQuery}: serializes the key and initiates fetching via the
   *       AnalysisCacheService client.
   *   <li>{@link WaitingForCacheServiceResponse}: waits for value bytes from the
   *       AnalysisCacheService to become available and begins deserialization. When the result is
   *       available immediately, may directly transition to {@link RetrievedValue}.
   *   <li>{@link WaitingForFutureLookupContinuation}: waits for the {@link
   *       SkyframeLookupContinuation} to become available. This corresponds to immediate
   *       deserialization of any owned shared bytes. Immediate means that the shared bytes have
   *       been processed, but pending futures might be registered by this step. The significance of
   *       this instant is that all {@link SkyKey}s that need to be looked up to deserialize the
   *       value are known.
   *   <li>{@link WaitingForLookupContinuation}: looks up any {@link SkyKey}s needed for
   *       deserialization and waits for any resulting Skyframe restarts.
   *   <li>{@link WaitingForFutureResult}: waits for remaining futures needed to complete
   *       deserialization. This includes: any required <i>unowned</i> shared values; a small amount
   *       of work to set values in parents; and propagating the corresponding futures.
   *   <li>{@link NoCachedData}: a sentinel state representing a known cache miss. This is a
   *       terminal serialization state so that Skyframe restarts during the fallback local
   *       evaluation will not try to fetch the non-existent value again and waste computation.
   *   <li>{@link RetrievedValue}: returns the retrieved value, idempotently.
   * </ol>
   */
  public sealed interface SerializationState
      permits SkyValueRetriever.InitialQuery,
          SkyValueRetriever.WaitingForCacheServiceResponse,
          SkyValueRetriever.WaitingForFutureLookupContinuation,
          SkyValueRetriever.WaitingForLookupContinuation,
          SkyValueRetriever.WaitingForFutureResult,
          SkyValueRetriever.NoCachedData,
          SkyValueRetriever.RetrievedValue {
    default void cleanupSerializationState() {}
  }

  /** Return value of {@link #tryRetrieve}. */
  public sealed interface RetrievalResult
      permits SkyValueRetriever.Restart,
          SkyValueRetriever.NoCachedData,
          SkyValueRetriever.RetrievedValue {}

  /**
   * Deserialization requires a Skyframe restart to proceed.
   *
   * <p>This may indicate that deserialization is blocked on an unavailable Skyframe value or
   * asynchronous I/O. When {@link #tryRetrieve} is called inside a {@link SkyFunction} returning
   * null from {@link SkyFunction#compute} is appropriate.
   */
  public enum Restart implements RetrievalResult {
    RESTART;
  }

  /**
   * There was no associated data in the cache for the requested key.
   *
   * <p>A typical client falls back on local computation upon seeing this.
   */
  public static final class NoCachedData implements SerializationState, RetrievalResult {
    private static final ImmutableMap<MissReason, NoCachedData> INSTANCES;

    static {
      EnumMap<MissReason, NoCachedData> instances = new EnumMap<>(MissReason.class);
      for (MissReason reason : EnumSet.allOf(MissReason.class)) {
        instances.put(reason, new NoCachedData(reason));
      }
      INSTANCES = Maps.immutableEnumMap(instances);
    }

    /** Returns the canonical instance for {@code reason}. */
    public static NoCachedData of(MissReason reason) {
      return INSTANCES.get(Preconditions.checkNotNull(reason));
    }

    private final MissReason reason;

    private NoCachedData(MissReason reason) {
      this.reason = reason;
    }

    public MissReason reason() {
      return reason;
    }

    @Override
    public String toString() {
      return "NoCachedData[reason=" + reason + "]";
    }
  }

  /** The value was successfully retrieved. */
  public record RetrievedValue(SkyValue value) implements SerializationState, RetrievalResult {}

  /**
   * Attempts to retrieve the value associated with {@code key} from {@code
   * fingerprintValueService}.
   *
   * <p>The key is formed by serializing the SkyKey, appending the version metadata, and
   * fingerprinting the result.
   *
   * @param analysisCacheClient client for querying the AnalysisCacheService. Uses frontier-based
   *     invalidation.
   * @return a {@link RetrievalResult} instance. This can be {@link NoCachedData} when there is no
   *     data associated with the given key.
   */
  public RetrievalResult tryRetrieve(
      LookupEnvironment env,
      DependOnFutureShim futuresShim,
      RemoteAnalysisCacheClient analysisCacheClient,
      SkyKey key,
      RetrievalContext retrievalContext)
      throws InterruptedException, SerializationException {
    try {
      while (true) {
        switch (retrievalContext.getState()) {
          case InitialQuery unused -> {
            if (channelStateAdvisor.isSchedulingHashesExhausted()) {
              NoCachedData result =
                  NoCachedData.of(MissReason.MISS_REASON_SCHEDULING_HASHES_EXHAUSTED);
              retrievalContext.transitionTo(result);
              return result;
            }

            if (channelStateAdvisor.isSaturated()) {
              NoCachedData result = NoCachedData.of(MissReason.MISS_REASON_CACHE_SATURATED);
              retrievalContext.transitionTo(result);
              return result;
            }

            PackedFingerprint cacheKey;
            try {
              cacheKey =
                  FingerprintValueService.computeFingerprint(
                      fingerprintValueService,
                      this.codecs,
                      key,
                      this.frontierNodeVersion);
            } catch (SerializationException e) {
              throw retrievalContext.failWithSerializationException(e);
            }
            ListenableFuture<LookupResult> futureResponse =
                analysisCacheClient.lookup(ByteString.copyFrom(cacheKey.toBytes()));

            retrievalContext.transitionTo(new WaitingForCacheServiceResponse(futureResponse));
            switch (futuresShim.dependOnFuture(futureResponse)) {
              case DONE -> {} // continues to the next state
              case NOT_DONE -> {
                return Restart.RESTART;
              }
            }
          }
          case WaitingForCacheServiceResponse(ListenableFuture<LookupResult> futureResult) -> {
            LookupResult result;
            try {
              result = getDone(futureResult);
            } catch (ExecutionException e) {
              throw retrievalContext.failWithSerializationException(
                  "getting cache response for " + key, e);
            }
            if (result.value() == null) {
              retrievalContext.transitionTo(NoCachedData.of(result.missReason()));
              continue;
            }
            if (fileOpNodes != null && result.invalidationFingerprint() != null) {
              retrievalContext.setInvalidationFingerprint(result.invalidationFingerprint());
            }
            Object value;
            try {
              value =
                  codecs.deserializeWithSkyframe(
                      fingerprintValueService, result.value().newCodedInput());
            } catch (SerializationException e) {
              throw retrievalContext.failWithSerializationException(e);
            } catch (RuntimeException e) {
              throw retrievalContext.failWithSerializationException(
                  "deserializing value for " + key, e);
            }
            if (!(value instanceof ListenableFuture)) {
              if (fileOpNodes != null) {
                fileOpNodes.registerRemoteFingerprint(
                    key, retrievalContext.getInvalidationFingerprint());
              }
              retrievalContext.transitionTo(new RetrievedValue((SkyValue) value));
              continue;
            }
            @SuppressWarnings("unchecked")
            var futureContinuation = (ListenableFuture<SkyframeLookupContinuation>) value;
            retrievalContext.transitionTo(
                new WaitingForFutureLookupContinuation(futureContinuation));
            switch (futuresShim.dependOnFuture(futureContinuation)) {
              case DONE -> {} // continues to the next state
              case NOT_DONE -> {
                return Restart.RESTART;
              }
            }
          }
          case WaitingForFutureLookupContinuation(
                  ListenableFuture<SkyframeLookupContinuation> futureContinuation) -> {
            // This state is transient. It discards the wrapping future before
            // WaitingForLookupContinuation so restarts from that state do not need repeat the
            // unwrapping.
            try {
              retrievalContext.transitionTo(
                  new WaitingForLookupContinuation(getDone(futureContinuation)));
            } catch (ExecutionException e) {
              throw retrievalContext.failWithSerializationException(
                  "waiting for all owned shared values for " + key, e);
            }
          }
          case WaitingForLookupContinuation(SkyframeLookupContinuation lookupContinuation) -> {
            ListenableFuture<?> futureResult;
            try {
              futureResult = lookupContinuation.process(env); // only source of InterruptedException
            } catch (SkyframeDependencyException e) {
              throw retrievalContext.failWithSerializationException(
                  "skyframe dependency error during deserialization for " + key, e);
            } catch (LookupAbandonedException e) {
              throw retrievalContext.failWithSerializationException(
                  "lookup abandoned during deserialization for " + key, e);
            }
            if (futureResult == null) {
              return Restart.RESTART;
            }
            retrievalContext.transitionTo(new WaitingForFutureResult(futureResult));
            switch (futuresShim.dependOnFuture(futureResult)) {
              case DONE -> {} // continues to the next state
              case NOT_DONE -> {
                return Restart.RESTART;
              }
            }
          }
          case WaitingForFutureResult(ListenableFuture<?> futureResult) -> {
            try {
              SkyValue retrievedValue = (SkyValue) getDone(futureResult);
              if (fileOpNodes != null) {
                fileOpNodes.registerRemoteFingerprint(
                    key, retrievalContext.getInvalidationFingerprint());
              }
              retrievalContext.transitionTo(new RetrievedValue(retrievedValue));
            } catch (ExecutionException e) {
              throw retrievalContext.failWithSerializationException(
                  "waiting for deserialization result for " + key, e);
            }
          }
          case RetrievedValue value -> {
            return value;
          }
          case NoCachedData noCachedData -> {
            return noCachedData;
          }
        }
      }
    } catch (CancellationException e) {
      // CancellationException may be thrown from any of the calls to getDone. Reports
      // NO_CACHED_DATA to bail out of remote retrieval.
      //
      // TODO: b/438142239 - ideally, CancellationException would be handled by Skyframe. However,
      // it is only thrown by this method and NO_CACHED_DATA is a safe fallback.
      var result = NoCachedData.of(MissReason.MISS_REASON_UNSPECIFIED);
      retrievalContext.transitionTo(result);
      return result;
    }
  }

  private enum InitialQuery implements SerializationState {
    INITIAL_QUERY;
  }

  @VisibleForTesting
  record WaitingForCacheServiceResponse(ListenableFuture<LookupResult> lookupResult)
      implements SerializationState {}

  @VisibleForTesting
  record WaitingForFutureLookupContinuation(
      ListenableFuture<SkyframeLookupContinuation> futureContinuation)
      implements SerializationState {
    @Override
    public void cleanupSerializationState() {
      // futureContinuation only waits for owned shared-value fetches and their deserialization
      // tasks on fingerprintValueService's executor to finish collecting SkyKey lookups (see
      // SkyframeLookupCollector); it does not wait on Skyframe lookups or shared-value futures
      // owned by other Skyframe threads (which are awaited in WaitingForFutureResult). Because
      // those tasks complete independently of Skyframe evaluation, this callback is guaranteed to
      // run.
      addCallback(
          futureContinuation,
          new FutureCallback<SkyframeLookupContinuation>() {
            @Override
            public void onSuccess(SkyframeLookupContinuation continuation) {
              continuation.abandon(StateEvictedException.INSTANCE);
            }

            @Override
            public void onFailure(Throwable t) {
              // If futureContinuation fails, SkyframeLookupCollector.notifyFetchException has
              // already abandoned any registered lookups.
            }
          },
          directExecutor());
    }
  }

  @VisibleForTesting
  record WaitingForLookupContinuation(SkyframeLookupContinuation continuation)
      implements SerializationState {
    @Override
    public void cleanupSerializationState() {
      continuation.abandon(StateEvictedException.INSTANCE);
    }
  }

  @VisibleForTesting
  record WaitingForFutureResult(ListenableFuture<?> futureResult) implements SerializationState {}
}
