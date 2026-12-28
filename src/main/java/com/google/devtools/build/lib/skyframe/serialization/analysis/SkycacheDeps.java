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

package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.eventbus.EventBus;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.UploadPhaseTimings;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutor;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueCache;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.Fingerprinter;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import com.google.devtools.build.lib.skyframe.serialization.KeyValueWriter;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalPhase;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalResult;
import com.google.devtools.build.lib.versioning.LongVersionGetter;
import com.google.devtools.build.skyframe.InMemoryGraph;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import javax.annotation.Nullable;

/**
 * Implementation of remote analysis cache functionality that is needed for reading and writing.
 *
 * <p>This single concrete class currently backs both the reader ({@link
 * SkycacheReaderDepsProvider}) and writer ({@link SkycacheWriterDepsProvider}) views. Build-level
 * lifecycle coordination lives in {@link RemoteAnalysisCacheManager}.
 */
public class SkycacheDeps implements SkycacheWriterDepsProvider, SkycacheReaderDepsProvider {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final long CLIENT_LOOKUP_TIMEOUT_SEC = 20L;

  private final RemoteAnalysisCacheMode mode;
  private final String serializedFrontierProfile;
  private final RemoteAnalysisCachingEventListener listener;
  private final FrontierNodeVersion frontierNodeVersion;
  private final boolean skycacheAnalysisOnly;
  private final boolean emitUploadedEvents;

  private final ListenableFuture<ObjectCodecs> objectCodecs;
  @Nullable private final ListenableFuture<FingerprintValueService> fingerprintValueServiceFuture;
  private final LazyResolver<FingerprintValueService> fingerprintValueService;
  private final LazyResolver<? extends RemoteAnalysisCacheClient> analysisCacheClient;
  private final LazyResolver<? extends RemoteAnalysisMetadataWriter> metadataWriter;
  private final SkycacheChannelStateAdvisor channelStateAdvisor;

  // Volatile because double-checked locking is used in the getter
  @Nullable private volatile SkyValueRetriever skyValueRetriever;
  @Nullable private volatile SkycacheUploadClient skycacheUploadClient;
  @Nullable private volatile FileOpNodeMemoizingLookup fileOpNodes;

  private final InMemoryGraph graph;
  private final EventBus eventBus;
  private final LongVersionGetter versionGetter;

  private final AtomicBoolean sawCacheHit = new AtomicBoolean();

  public static SkycacheDeps createDisabled() {
    return new SkycacheDeps();
  }

  SkycacheDeps(
      RemoteAnalysisCacheMode mode,
      RemoteAnalysisCachingServicesSupplier servicesSupplier,
      RemoteAnalysisCachingEventListener listener,
      ListenableFuture<ObjectCodecs> objectCodecs,
      FrontierNodeVersion frontierNodeVersion,
      String serializedFrontierProfile,
      boolean skycacheAnalysisOnly,
      boolean emitUploadedEvents,
      int maxSerializationCacheSize,
      Fingerprinter fingerprinterForAnalysisCaching,
      InMemoryGraph graph,
      EventBus eventBus,
      LongVersionGetter versionGetter,
      SafeExecutor commandExecutor) {
    this.mode = mode;
    this.skycacheAnalysisOnly = skycacheAnalysisOnly;
    this.emitUploadedEvents = emitUploadedEvents;
    this.serializedFrontierProfile = serializedFrontierProfile;

    this.objectCodecs = objectCodecs;
    this.listener = listener;

    this.frontierNodeVersion = frontierNodeVersion;

    this.fingerprintValueServiceFuture =
        servicesSupplier.getFingerprintValueStore() == null
            ? null
            : Futures.transform(
                servicesSupplier.getFingerprintValueStore(),
                store ->
                    new FingerprintValueService(
                        commandExecutor,
                        store,
                        new FingerprintValueCache(
                            FingerprintValueCache.SyncMode.NOT_LINKED, maxSerializationCacheSize),
                        fingerprinterForAnalysisCaching),
                directExecutor());
    this.fingerprintValueService =
        new LazyResolver<>(this.fingerprintValueServiceFuture, "fingerprint value service");
    this.analysisCacheClient =
        new LazyResolver<>(servicesSupplier.getAnalysisCacheClient(), "analysis cache client");
    this.metadataWriter =
        new LazyResolver<>(servicesSupplier.getMetadataWriter(), "metadata writer");
    this.channelStateAdvisor = servicesSupplier.getChannelStateAdvisor();

    this.graph = graph;
    this.eventBus = eventBus;
    this.versionGetter = versionGetter;
  }

  private SkycacheDeps() {
    this.mode = RemoteAnalysisCacheMode.OFF;
    this.skycacheAnalysisOnly = false;
    this.emitUploadedEvents = false;
    this.serializedFrontierProfile = "";
    this.objectCodecs = null;
    this.listener = null;
    this.frontierNodeVersion = null;
    this.fingerprintValueServiceFuture = null;
    this.fingerprintValueService = new LazyResolver<>(null, "");
    this.analysisCacheClient = new LazyResolver<>(null, "");
    this.metadataWriter = new LazyResolver<>(null, "");
    this.channelStateAdvisor = SkycacheChannelStateAdvisor.DISABLED;

    this.graph = null;
    this.eventBus = null;
    this.versionGetter = null;
  }

  static <T> T resolveWithTimeout(Future<? extends T> future, String what)
      throws InterruptedException {
    if (future == null) {
      return null;
    }
    try (SilentCloseable unused = Profiler.instance().profile("resolveWithTimeout: " + what)) {
      return future.get(CLIENT_LOOKUP_TIMEOUT_SEC, SECONDS);
    } catch (ExecutionException | TimeoutException e) {
      logger.atWarning().withCause(e).log("Unable to initialize %s", what);
      return null;
    }
  }

  private void checkEnabled() {
    Preconditions.checkState(
        mode != RemoteAnalysisCacheMode.OFF, "Remote analysis cache is disabled");
  }

  @Override
  public RemoteAnalysisCacheMode mode() {
    return mode;
  }

  @Override
  public String getSerializedFrontierProfile() {
    checkEnabled();
    return serializedFrontierProfile;
  }

  @Override
  public FrontierNodeVersion getSkyValueVersion() {
    checkEnabled();
    return frontierNodeVersion;
  }

  @Override
  public ObjectCodecs getObjectCodecs() throws InterruptedException {
    checkEnabled();
    try {
      return objectCodecs.get();
    } catch (ExecutionException e) {
      throw new IllegalStateException("Failed to initialize ObjectCodecs", e);
    }
  }

  @Nullable
  ListenableFuture<FingerprintValueService> getFingerprintValueServiceFuture() {
    return fingerprintValueServiceFuture;
  }

  @Override
  @Nullable
  public FingerprintValueService getFingerprintValueService() throws InterruptedException {
    checkEnabled();
    return fingerprintValueService.get();
  }

  @Override
  @Nullable
  public KeyValueWriter getFileInvalidationWriter() throws InterruptedException {
    checkEnabled();
    return getFingerprintValueService();
  }

  @Override
  @Nullable
  public RemoteAnalysisCacheClient getAnalysisCacheClient() throws InterruptedException {
    checkEnabled();
    return analysisCacheClient.get();
  }

  FingerprintValueStore.Stats getFingerprintValueStoreStatsIfReady() {
    FingerprintValueService service = fingerprintValueService.getIfDone();
    return service == null ? FingerprintValueStore.EMPTY_STATS : service.getStats();
  }

  RemoteAnalysisCacheClient.Stats getAnalysisCacheClientStatsIfReady() {
    RemoteAnalysisCacheClient client = analysisCacheClient.getIfDone();
    return client == null ? RemoteAnalysisCacheClient.EMPTY_STATS : client.getStats();
  }

  @Override
  @Nullable
  public FileOpNodeMemoizingLookup getFileOpNodes() throws InterruptedException {
    checkEnabled();
    if (!mode.isUploadEnabled()) {
      return null;
    }

    if (fileOpNodes != null) {
      return fileOpNodes;
    }

    FingerprintValueService fingerprintValueService = getFingerprintValueService();
    if (fingerprintValueService == null) {
      return null;
    }
    synchronized (this) {
      if (fileOpNodes == null) {
        fileOpNodes =
            new FileOpNodeMemoizingLookup(
                fingerprintValueService.getExecutor(),
                graph,
                ImmutableSet.of(),
                /* shouldDiscardMemory= */ false,
                /* referencedPackages= */ null);
      }
      return fileOpNodes;
    }
  }

  @Override
  @Nullable
  public SkyValueRetriever getSkyValueRetriever() throws InterruptedException {
    checkEnabled();
    if (skyValueRetriever != null) {
      return skyValueRetriever;
    }

    FingerprintValueService fingerprintValueService = getFingerprintValueService();
    if (fingerprintValueService == null) {
      return null;
    }
    ObjectCodecs codecs = getObjectCodecs();
    FileOpNodeMemoizingLookup fileOp =
        mode.isUploadEnabled() ? Preconditions.checkNotNull(getFileOpNodes()) : null;

    synchronized (this) {
      if (skyValueRetriever == null) {
        skyValueRetriever =
            new SkyValueRetriever(
                fingerprintValueService,
                codecs,
                frontierNodeVersion,
                fileOp,
                channelStateAdvisor);
      }
      return skyValueRetriever;
    }
  }

  @Override
  @Nullable
  public SkycacheUploadClient getSkycacheUploadClient() throws InterruptedException {
    checkEnabled();
    if (skycacheUploadClient != null) {
      return skycacheUploadClient;
    }

    FingerprintValueService fingerprintValueService = getFingerprintValueService();
    if (fingerprintValueService == null) {
      return null;
    }
    ObjectCodecs codecs = getObjectCodecs();
    FileOpNodeMemoizingLookup fileOp = Preconditions.checkNotNull(getFileOpNodes());

    synchronized (this) {
      if (skycacheUploadClient == null) {
        skycacheUploadClient =
            new SkycacheUploadClient(
                fingerprintValueService,
                codecs,
                frontierNodeVersion,
                graph,
                eventBus,
                listener::recordSerializedNode,
                versionGetter,
                emitUploadedEvents,
                fileOp);
      }
      return skycacheUploadClient;
    }
  }

  @Override
  public void waitForUploadCompletion() throws InterruptedException, ExecutionException {
    var client = skycacheUploadClient;
    if (client != null) {
      client.waitForCompletion();
    }
  }

  @Override
  @Nullable
  public RemoteAnalysisMetadataWriter getMetadataWriter() throws InterruptedException {
    checkEnabled();
    return metadataWriter.get();
  }

  @Override
  public void recordRetrievalResult(
      RetrievalResult retrievalResult,
      SkyKey key,
      ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    checkEnabled();
    if (retrievalResult instanceof SkyValueRetriever.RetrievedValue) {
      sawCacheHit.set(true);
    }
    listener.recordRetrievalResult(retrievalResult, key, phaseDurationMicros);
  }

  @Override
  public boolean sawCacheHit() {
    return sawCacheHit.get();
  }

  @Override
  public void recordSerializationException(
      SerializationException e,
      SkyKey key,
      ImmutableMap<RetrievalPhase, Long> phaseDurationMicros) {
    checkEnabled();
    listener.recordSerializationException(e, key, phaseDurationMicros);
  }

  @Override
  public void recordSerializedNode(SkyKey key) {
    checkEnabled();
    listener.recordSerializedNode(key);
  }

  @Override
  public void recordUploadPhaseTimings(UploadPhaseTimings timings) {
    checkEnabled();
    listener.recordUploadPhaseTimings(timings);
  }

  @Override
  public boolean getSkycacheAnalysisOnly() {
    checkEnabled();
    return skycacheAnalysisOnly;
  }

  @Override
  public boolean getEmitUploadedEvents() {
    checkEnabled();
    return emitUploadedEvents;
  }

  /**
   * Encapsulates lazy, thread-safe initialization of a remote service.
   *
   * <p>This class exists to:
   *
   * <ul>
   *   <li><b>Cache Timeouts:</b> It caches the result of {@code resolveWithTimeout} (even if it
   *       returns {@code null} due to {@link TimeoutException} or {@link ExecutionException}) by
   *       setting {@code initialized = true}. This prevents subsequent calls from blocking again on
   *       incomplete futures, avoiding cascading timeouts.
   *   <li><b>Serialize Resolution:</b> The blocking {@code resolveWithTimeout} call is kept
   *       <i>inside</i> the {@code synchronized(this)} block of the resolver instance. This ensures
   *       that only one thread attempts to resolve the service concurrently, preventing duplicate
   *       warnings and redundant resource usage (log spam).
   * </ul>
   */
  private static final class LazyResolver<T> {
    @Nullable private final Future<? extends T> future;
    private final String description;
    @Nullable private volatile T resolvedValue;
    private volatile boolean initialized = false;

    private LazyResolver(@Nullable Future<? extends T> future, String description) {
      this.future = future;
      this.description = description;
    }

    @Nullable
    private T get() throws InterruptedException {
      if (initialized) {
        return resolvedValue;
      }
      synchronized (this) {
        if (!initialized) {
          resolvedValue = resolveWithTimeout(future, description);
          initialized = true;
        }
        return resolvedValue;
      }
    }

    /**
     * Returns the resolved value without blocking or acquiring locks if it is already available, or
     * {@code null} otherwise.
     */
    @Nullable
    private T getIfDone() {
      if (initialized) {
        return resolvedValue;
      }
      if (future == null || !future.isDone() || future.isCancelled()) {
        return null;
      }
      try {
        return Futures.getDone(future);
      } catch (ExecutionException | CancellationException e) {
        return null;
      }
    }
  }
}
