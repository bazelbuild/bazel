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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableMap;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.InvalidationLookupMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.UploadPhaseTimings;
import com.google.devtools.build.lib.buildtool.buildevent.ExecutionStartingEvent;
import com.google.devtools.build.lib.concurrent.ThreadSafety;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.skyframe.ActionTemplateExpansionValue.ActionTemplateExpansionKey;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.NoCachedData;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.Restart;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalPhase;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalResult;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievedValue;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCachingServicesSupplier.Peer;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.devtools.build.lib.util.DecimalBucketer;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/** Records remote analysis caching metrics and events for a command invocation. */
@ThreadSafety.ThreadSafe
public class RemoteAnalysisCachingEventListener {

  /** A SkyFunction/retrieval phase pair for logging. */
  public record FunctionAndPhase(SkyFunctionName functionName, RetrievalPhase phase) {
    public FunctionAndPhase {
      checkNotNull(functionName);
      checkNotNull(phase);
    }
  }

  private final ConcurrentHashMap<Peer, AtomicLong> peers = new ConcurrentHashMap<>();
  private final AtomicInteger serializationExceptionCount = new AtomicInteger();
  private final ConcurrentHashMap<SkyFunctionName, AtomicLong> hitsBySkyFunctionName =
      new ConcurrentHashMap<>();
  private final ConcurrentHashMap<SkyFunctionName, AtomicLong> missesBySkyFunctionName =
      new ConcurrentHashMap<>();
  private final ConcurrentHashMap<SkyFunctionName, AtomicLong>
      hitsDuringExecutionBySkyFunctionName = new ConcurrentHashMap<>();
  private final ConcurrentHashMap<SkyFunctionName, AtomicLong>
      missesDuringExecutionBySkyFunctionName = new ConcurrentHashMap<>();
  private volatile boolean inExecutionPhase;
  private final ConcurrentHashMap<FunctionAndPhase, DecimalBucketer> hitLatenciesBySkyFunctionName =
      new ConcurrentHashMap<>();
  private final ConcurrentHashMap<FunctionAndPhase, DecimalBucketer>
      missLatenciesBySkyFunctionName = new ConcurrentHashMap<>();

  private final ConcurrentHashMap<MissReason, AtomicLong> missesByReason =
      new ConcurrentHashMap<>();
  private final AtomicReference<InvalidationLookupMetrics> invalidationLookupMetrics =
      new AtomicReference<>();

  private final AtomicReference<FrontierNodeVersion> skyValueVersion = new AtomicReference<>();

  private final AtomicReference<UploadPhaseTimings> uploadPhaseTimings = new AtomicReference<>();

  private volatile FingerprintValueStore.Stats fingerprintValueStoreStats =
      FingerprintValueStore.EMPTY_STATS;
  private volatile RemoteAnalysisCacheClient.Stats remoteAnalysisCacheStats =
      RemoteAnalysisCacheClient.EMPTY_STATS;

  @Nullable
  private volatile Supplier<FingerprintValueStore.Stats> liveFingerprintValueStoreStatsSupplier;

  @Nullable
  private volatile Supplier<RemoteAnalysisCacheClient.Stats> liveRemoteAnalysisCacheStatsSupplier;

  @Nullable private volatile Consumer<SkyKey> serializedNodeListener;

  /** Records a serialized Skyframe node whose upload has been initiated. */
  @ThreadSafe
  public void recordSerializedNode(SkyKey key) {
    checkNotNull(key);
    Consumer<SkyKey> listener = serializedNodeListener;
    if (listener != null) {
      listener.accept(key);
    }
  }

  @VisibleForTesting
  public void setSerializedNodeListenerForTesting(@Nullable Consumer<SkyKey> listener) {
    this.serializedNodeListener = listener;
  }

  /** Records the phase timings of a synchronous upload. */
  public void recordUploadPhaseTimings(UploadPhaseTimings timings) {
    uploadPhaseTimings.set(checkNotNull(timings));
  }

  /**
   * Returns the phase timings of this invocation's synchronous upload, or null if there was none.
   */
  @Nullable
  public UploadPhaseTimings getUploadPhaseTimings() {
    return uploadPhaseTimings.get();
  }

  /** Returns the total number of remote analysis cache hits recorded for this invocation. */
  public long getCacheHitsCount() {
    return hitsBySkyFunctionName.values().stream().mapToLong(AtomicLong::get).sum();
  }

  /** Returns the total number of remote analysis cache misses recorded for this invocation. */
  public long getCacheMissesCount() {
    return missesBySkyFunctionName.values().stream().mapToLong(AtomicLong::get).sum();
  }

  public void recordPeers(Map<Peer, AtomicLong> newPeers) {
    if (newPeers != null) {
      newPeers.forEach(
          (peer, count) ->
              this.peers.computeIfAbsent(peer, k -> new AtomicLong()).addAndGet(count.get()));
    }
  }

  public Map<Peer, AtomicLong> getPeers() {
    return ImmutableMap.copyOf(peers);
  }

  /**
   * Registers suppliers used to read live service stats if metrics are collected before {@link
   * #recordServiceStats} finalizes them, such as during a crash or out-of-memory error.
   */
  public void setLiveServiceStatsSuppliers(
      Supplier<FingerprintValueStore.Stats> fvsStatsSupplier,
      Supplier<RemoteAnalysisCacheClient.Stats> raccStatsSupplier) {
    liveFingerprintValueStoreStatsSupplier = checkNotNull(fvsStatsSupplier);
    liveRemoteAnalysisCacheStatsSupplier = checkNotNull(raccStatsSupplier);
  }

  public void recordServiceStats(
      FingerprintValueStore.Stats fvsStats, RemoteAnalysisCacheClient.Stats raccStats) {
    fingerprintValueStoreStats = checkNotNull(fvsStats);
    remoteAnalysisCacheStats = checkNotNull(raccStats);
    // Clear live suppliers only after storing finalized stats so concurrent readers never observe
    // null suppliers together with stale defaults.
    liveFingerprintValueStoreStatsSupplier = null;
    liveRemoteAnalysisCacheStatsSupplier = null;
  }

  public FingerprintValueStore.Stats getFingerprintValueStoreStats() {
    Supplier<FingerprintValueStore.Stats> liveSupplier = liveFingerprintValueStoreStatsSupplier;
    if (liveSupplier != null) {
      FingerprintValueStore.Stats stats = liveSupplier.get();
      return stats == null ? FingerprintValueStore.EMPTY_STATS : stats;
    }
    return fingerprintValueStoreStats;
  }

  public RemoteAnalysisCacheClient.Stats getRemoteAnalysisCacheStats() {
    Supplier<RemoteAnalysisCacheClient.Stats> liveSupplier = liveRemoteAnalysisCacheStatsSupplier;
    if (liveSupplier != null) {
      RemoteAnalysisCacheClient.Stats stats = liveSupplier.get();
      return stats == null ? RemoteAnalysisCacheClient.EMPTY_STATS : stats;
    }
    return remoteAnalysisCacheStats;
  }

  @ThreadSafe
  public void recordRetrievalResult(
      RetrievalResult result, SkyKey key, ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    switch (result) {
      case RetrievedValue unusedValue -> recordCacheHit(key, phaseDurationMicros);
      case NoCachedData noCachedData ->
          recordCacheMiss(key, noCachedData.reason(), phaseDurationMicros);
      case Restart _ -> {}
    }
  }

  @VisibleForTesting
  public void recordRetrievalResult(RetrievalResult result, SkyKey key, long elapsedTimeMicros) {
    recordRetrievalResult(result, key, ImmutableMap.of(RetrievalPhase.TOTAL, elapsedTimeMicros));
  }

  private static void recordLatencies(
      ConcurrentHashMap<FunctionAndPhase, DecimalBucketer> latenciesMap,
      SkyFunctionName functionName,
      ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    phaseDurationMicros.forEach(
        (phase, micros) ->
            latenciesMap
                .computeIfAbsent(
                    new FunctionAndPhase(functionName, phase), k -> new DecimalBucketer())
                .add(micros));
  }

  /**
   * Starts recording cache lookups in the during-execution hit and miss maps. Only non-Skymeld
   * builds post {@link ExecutionStartingEvent}, so Skymeld builds leave those maps empty.
   */
  @Subscribe
  @SuppressWarnings("unused")
  public void onExecutionStarting(ExecutionStartingEvent event) {
    inExecutionPhase = true;
  }

  /** Returns the number of cache hits grouped by SkyFunction name. */
  public ImmutableMap<SkyFunctionName, AtomicLong> getHitsBySkyFunctionName() {
    return ImmutableMap.copyOf(hitsBySkyFunctionName);
  }

  /** Returns the number of cache misses grouped by SkyFunction name. */
  public ImmutableMap<SkyFunctionName, AtomicLong> getMissesBySkyFunctionName() {
    return ImmutableMap.copyOf(missesBySkyFunctionName);
  }

  /**
   * Returns true for analysis-phase {@link ActionLookupKey}s: every {@link ActionLookupKey} except
   * {@link ActionTemplateExpansionKey}. This matches {@code
   * SkyframeExecutor.isAnalysisPhaseActionLookupKey}.
   */
  private static boolean isAnalysisPhaseActionLookupKey(SkyKey key) {
    return key instanceof ActionLookupKey && !(key instanceof ActionTemplateExpansionKey);
  }

  /** Returns the number of execution-phase cache hits grouped by SkyFunction name. */
  public ImmutableMap<SkyFunctionName, AtomicLong> getHitsDuringExecutionBySkyFunctionName() {
    return ImmutableMap.copyOf(hitsDuringExecutionBySkyFunctionName);
  }

  /** Returns the number of execution-phase cache misses grouped by SkyFunction name. */
  public ImmutableMap<SkyFunctionName, AtomicLong> getMissesDuringExecutionBySkyFunctionName() {
    return ImmutableMap.copyOf(missesDuringExecutionBySkyFunctionName);
  }

  /** Returns the latency distribution of cache hits grouped by SkyFunction name and Phase. */
  public ImmutableMap<FunctionAndPhase, DecimalBucketer> getHitLatenciesBySkyFunctionName() {
    return ImmutableMap.copyOf(hitLatenciesBySkyFunctionName);
  }

  /** Returns the latency distribution of cache misses grouped by SkyFunction name and Phase. */
  public ImmutableMap<FunctionAndPhase, DecimalBucketer> getMissLatenciesBySkyFunctionName() {
    return ImmutableMap.copyOf(missLatenciesBySkyFunctionName);
  }

  public ImmutableMap<MissReason, AtomicLong> getMissesByReason() {
    return ImmutableMap.copyOf(missesByReason);
  }

  /** Records a {@link SerializationException} encountered during SkyValue retrievals. */
  public void recordSerializationException(
      SerializationException e,
      SkyKey key,
      ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    serializationExceptionCount.incrementAndGet();
    recordCacheMiss(key, e.getReason(), phaseDurationMicros);
  }

  /**
   * Returns the number of {@link SerializationException}s that were thrown during this invocation.
   */
  public int getSerializationExceptionCounts() {
    return serializationExceptionCount.get();
  }

  public void recordSkyValueVersion(FrontierNodeVersion version) {
    this.skyValueVersion.set(version);
  }

  public FrontierNodeVersion getSkyValueVersion() {
    return skyValueVersion.get();
  }

  public void setInvalidationLookupMetrics(InvalidationLookupMetrics invalidationLookupMetrics) {
    this.invalidationLookupMetrics.set(invalidationLookupMetrics);
  }

  public InvalidationLookupMetrics getInvalidationLookupMetrics() {
    return invalidationLookupMetrics.get();
  }

  protected void recordCacheHit(
      SkyKey key, ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    hitsBySkyFunctionName
        .computeIfAbsent(key.functionName(), k -> new AtomicLong())
        .incrementAndGet();
    if (inExecutionPhase && isAnalysisPhaseActionLookupKey(key)) {
      hitsDuringExecutionBySkyFunctionName
          .computeIfAbsent(key.functionName(), k -> new AtomicLong())
          .incrementAndGet();
    }
    recordLatencies(hitLatenciesBySkyFunctionName, key.functionName(), phaseDurationMicros);
  }

  protected void recordCacheMiss(
      SkyKey key, MissReason reason, ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    if (reason == MissReason.MISS_REASON_NOT_ATTEMPTED) {
      // Not actually a cache miss
      return;
    }

    missesBySkyFunctionName
        .computeIfAbsent(key.functionName(), k -> new AtomicLong())
        .incrementAndGet();
    if (inExecutionPhase && isAnalysisPhaseActionLookupKey(key)) {
      missesDuringExecutionBySkyFunctionName
          .computeIfAbsent(key.functionName(), k -> new AtomicLong())
          .incrementAndGet();
    }
    recordLatencies(missLatenciesBySkyFunctionName, key.functionName(), phaseDurationMicros);

    missesByReason.computeIfAbsent(reason, r -> new AtomicLong()).incrementAndGet();
  }
}
