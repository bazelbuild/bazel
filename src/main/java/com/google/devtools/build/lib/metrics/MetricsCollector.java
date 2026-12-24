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
package com.google.devtools.build.lib.metrics;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableMultiset;
import com.google.common.eventbus.AllowConcurrentEvents;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.ActionCompletionEvent;
import com.google.devtools.build.lib.actions.ActionResultReceivedEvent;
import com.google.devtools.build.lib.actions.AnalysisGraphStatsEvent;
import com.google.devtools.build.lib.actions.DynamicStrategyRegistry.DynamicMode;
import com.google.devtools.build.lib.actions.TotalAndConfiguredTargetOnlyMetric;
import com.google.devtools.build.lib.actions.cache.PostableActionCacheStats;
import com.google.devtools.build.lib.analysis.AnalysisPhaseCompleteEvent;
import com.google.devtools.build.lib.analysis.AnalysisPhaseStartedEvent;
import com.google.devtools.build.lib.analysis.BlazeVersionInfo;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ActionSummary;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ActionSummary.ActionData;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ActionSummary.RunnerCount;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.AnalysisCacheDiscard;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ArtifactMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.AspectCount;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.RuleClassCount;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.StarlarkProviderStats;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BzlMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.CumulativeMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.Distribution;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.DynamicExecutionMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.MemoryMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.MemoryMetrics.GarbageMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.NetworkMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.PackageMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.Entry;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.LatencyBySkyFunction;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.UploadPhaseTimings;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.TargetMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.TimingMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.WorkerMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.WorkerPoolMetrics;
import com.google.devtools.build.lib.buildtool.CommandPrecompleteEvent;
import com.google.devtools.build.lib.buildtool.buildevent.CriticalPathEvent;
import com.google.devtools.build.lib.buildtool.buildevent.ExecutionPhaseCompleteEvent;
import com.google.devtools.build.lib.buildtool.buildevent.ExecutionStartingEvent;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.clock.BlazeClock.NanosToMillisSinceEpochConverter;
import com.google.devtools.build.lib.dynamic.DynamicExecutionFinishedEvent;
import com.google.devtools.build.lib.metrics.MetricsModule.Options;
import com.google.devtools.build.lib.metrics.PostGCMemoryUseRecorder.PeakHeap;
import com.google.devtools.build.lib.packages.StarlarkProvider;
import com.google.devtools.build.lib.packages.metrics.ExtremaPackageMetricsRecorder;
import com.google.devtools.build.lib.packages.metrics.PackageLoadMetrics;
import com.google.devtools.build.lib.packages.metrics.PackageMetricsPackageLoadingListener;
import com.google.devtools.build.lib.packages.metrics.PackageMetricsRecorder;
import com.google.devtools.build.lib.profiler.MemoryProfiler;
import com.google.devtools.build.lib.profiler.NetworkMetricsCollector;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.CrashEvent;
import com.google.devtools.build.lib.runtime.LocationPrinter;
import com.google.devtools.build.lib.runtime.SpawnStats;
import com.google.devtools.build.lib.skyframe.AnalysisCacheDiscardedEvent;
import com.google.devtools.build.lib.skyframe.BuildResultListener;
import com.google.devtools.build.lib.skyframe.ExecutionFinishedEvent;
import com.google.devtools.build.lib.skyframe.SkyframeStats;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.SomeExecutionStartedEvent;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.TopLevelTargetPendingExecutionEvent;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalPhase;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCacheClient;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCachingEventListener;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCachingServicesSupplier;
import com.google.devtools.build.lib.util.DecimalBucketer.Bucket;
import com.google.devtools.build.lib.worker.WorkerProcessMetrics;
import com.google.devtools.build.lib.worker.WorkerProcessMetricsCollector;
import com.google.devtools.build.lib.worker.WorkerProcessStatus;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyframeGraphStatsEvent;
import com.google.devtools.build.skyframe.SkyframeGraphStatsEvent.EvaluationStats;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.protobuf.util.Durations;
import java.time.Duration;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAccumulator;
import java.util.function.LongConsumer;
import java.util.stream.Stream;
import javax.annotation.Nullable;

class MetricsCollector {

  private static final RemoteAnalysisCacheStatistics EMPTY_REMOTE_ANALYSIS_CACHE_STATISTICS =
      collectRemoteAnalysisCacheStats(new RemoteAnalysisCachingEventListener());

  private final CommandEnvironment env;
  private final boolean recordMetricsForAllMnemonics;
  private final boolean recordSkyframeMetrics;
  // For ActionSummary.
  private final ConcurrentHashMap<String, ActionStats> actionStatsMap = new ConcurrentHashMap<>();

  // For CumulativeMetrics.
  private final AtomicInteger numAnalyses;
  private final AtomicInteger numBuilds;
  private final String instanceId;

  private final ActionSummary.Builder actionSummary = ActionSummary.newBuilder();
  private final TargetMetrics.Builder targetMetrics = TargetMetrics.newBuilder();
  private final PackageMetrics.Builder packageMetrics = PackageMetrics.newBuilder();
  private final BzlMetrics.Builder bzlMetrics = BzlMetrics.newBuilder();
  @Nullable private volatile AnalysisCacheDiscard analysisCacheDiscard;

  private final TimingMetrics.Builder timingMetrics = TimingMetrics.newBuilder();
  private final ArtifactMetrics.Builder artifactMetrics = ArtifactMetrics.newBuilder();
  private final BuildGraphMetrics.Builder buildGraphMetrics = BuildGraphMetrics.newBuilder();
  private final DynamicExecutionStats dynamicExecutionStats = new DynamicExecutionStats();
  private final SpawnStats spawnStats = new SpawnStats();
  // Skymeld-specific: we don't have an ExecutionStartingEvent for skymeld, so we have to use
  // TopLevelTargetExecutionStartedEvent. This AtomicBoolean is so that we only account for the
  // build once.
  private final AtomicBoolean buildAccountedFor;

  // Identify when the actual actions execution starts (excluding workspace status actions).
  private final AtomicBoolean executionStarted;

  private final AtomicBoolean buildMetricsPosted = new AtomicBoolean(false);

  @CanIgnoreReturnValue
  private MetricsCollector(
      CommandEnvironment env, AtomicInteger numAnalyses, AtomicInteger numBuilds) {
    this.env = env;
    Options options = env.getOptions().getOptions(Options.class);
    this.recordMetricsForAllMnemonics =
        options != null && options.getRecordMetricsForAllMnemonics();
    this.recordSkyframeMetrics = options != null && options.getRecordSkyframeMetrics();
    this.numAnalyses = numAnalyses;
    this.numBuilds = numBuilds;
    this.instanceId = env.getRuntime().getInstanceId().toString();
    env.getEventBus().register(this);
    WorkerProcessMetricsCollector.instance().setClock(env.getClock());
    this.buildAccountedFor = new AtomicBoolean();
    this.executionStarted = new AtomicBoolean();
  }

  static void installInEnv(
      CommandEnvironment env, AtomicInteger numAnalyses, AtomicInteger numBuilds) {
    new MetricsCollector(env, numAnalyses, numBuilds);
  }

  @SuppressWarnings("unused")
  @Subscribe
  public synchronized void logAnalysisStartingEvent(AnalysisPhaseStartedEvent event) {
    numAnalyses.getAndIncrement();
  }

  @SuppressWarnings("unused")
  @Subscribe
  public void onAnalysisCacheDiscarded(AnalysisCacheDiscardedEvent event) {
    analysisCacheDiscard =
        AnalysisCacheDiscard.newBuilder()
            .setReason(event.reason())
            .addAllChangedOptions(event.changedOptions())
            .build();
  }

  @SuppressWarnings("unused")
  @Subscribe
  public void onAnalysisPhaseComplete(AnalysisPhaseCompleteEvent event) {
    TotalAndConfiguredTargetOnlyMetric actionsConstructed = event.getActionsConstructed();
    actionSummary
        .setActionsCreated(actionsConstructed.total())
        .setActionsCreatedNotIncludingAspects(actionsConstructed.configuredTargetsOnly());
    TotalAndConfiguredTargetOnlyMetric targetsConfigured = event.getTargetsConfigured();
    targetMetrics
        .setTargetsConfigured(targetsConfigured.total())
        .setTargetsConfiguredNotIncludingAspects(targetsConfigured.configuredTargetsOnly());
    timingMetrics.setAnalysisPhaseTimeInMs(event.getTimeInMs());

    packageMetrics.setPackagesLoaded(event.getPkgManagerStats().getPackagesSuccessfullyLoaded());

    if (PackageMetricsPackageLoadingListener.getInstance().getPublishPackageMetricsInBep()) {
      PackageMetricsRecorder recorder =
          PackageMetricsPackageLoadingListener.getInstance().getPackageMetricsRecorder();
      if (recorder != null) {
        Stream<PackageLoadMetrics> metrics = recorder.getPackageLoadMetrics().stream();

        if (recorder.getRecorderType() == PackageMetricsRecorder.Type.ONLY_EXTREMES) {
          ExtremaPackageMetricsRecorder extremaPackageMetricsRecorder =
              (ExtremaPackageMetricsRecorder) recorder;
          // Safeguard: we have 5 metrics, so print at most 5 times the number of packages as being
          // tracked per metric.
          metrics = metrics.limit(5L * extremaPackageMetricsRecorder.getNumPackagesToTrack());
        }
        metrics.forEach(packageMetrics::addPackageLoadMetrics);
        bzlMetrics.mergeFrom(recorder.getBzlMetrics());
      }
    }

    ImmutableMap<String, Integer> actionsConstructedByMnemonic =
        event.getActionsConstructedByMnemonic();
    for (var entry : actionsConstructedByMnemonic.entrySet()) {
      ActionStats actionStats = actionStatsMap.computeIfAbsent(entry.getKey(), ActionStats::new);
      actionStats.numActionsRegistered.addAndGet(entry.getValue());
    }
  }

  @SuppressWarnings("unused")
  @Subscribe
  public synchronized void logAnalysisGraphStats(AnalysisGraphStatsEvent event) {
    // Check only one event per build. No proto3 check for presence, so check for not-default value.
    if (buildGraphMetrics.getActionLookupValueCount() > 0) {
      BugReport.sendBugReport(
          new IllegalStateException(
              "Already initialized build graph metrics builder: "
                  + buildGraphMetrics
                  + ", "
                  + event.getBuildGraphMetrics()));
    }
    buildGraphMetrics.mergeFrom(event.getBuildGraphMetrics());
  }

  @SuppressWarnings("unused")
  @Subscribe
  public synchronized void logExecutionStartingEvent(ExecutionStartingEvent event) {
    numBuilds.getAndIncrement();
  }

  // Skymeld-specific: we don't have an ExecutionStartingEvent for skymeld, so we have to use
  // TopLevelTargetExecutionStartedEvent
  @Subscribe
  public synchronized void handleExecutionPhaseStart(
      @SuppressWarnings("unused") TopLevelTargetPendingExecutionEvent event) {
    if (buildAccountedFor.compareAndSet(/* expectedValue= */ false, /* newValue= */ true)) {
      numBuilds.getAndIncrement();
    }
  }

  @Subscribe
  public void onSomeExecutionStarted(SomeExecutionStartedEvent event) {
    if (event.countedInExecutionTime()) {
      if (executionStarted.compareAndSet(false, true)) {
        Duration elapsedWallTime = Profiler.instance().getProfileElapsedTime();
        if (elapsedWallTime != null) {
          timingMetrics.setActionsExecutionStartInMs(elapsedWallTime.toMillis());
        }
      }
    }
  }

  @Subscribe
  public void handleExecutionPhaseComplete(ExecutionPhaseCompleteEvent event) {
    timingMetrics.setExecutionPhaseTimeInMs(event.getTimeInMs());
  }

  @SuppressWarnings("unused")
  @Subscribe
  @AllowConcurrentEvents
  public void onActionComplete(ActionCompletionEvent event) {
    ActionStats actionStats =
        actionStatsMap.computeIfAbsent(event.getAction().getMnemonic(), ActionStats::new);
    actionStats.numActionsExecuted.incrementAndGet();
    actionStats.firstStarted.accumulate(event.getRelativeActionStartTimeNanos());
    actionStats.lastEnded.accumulate(BlazeClock.nanoTime());
    spawnStats.incrementActionCount();
  }

  @Subscribe
  @AllowConcurrentEvents
  public void actionResultReceived(ActionResultReceivedEvent event) {
    spawnStats.countActionResult(event.getActionResult());
    ActionStats actionStats =
        actionStatsMap.computeIfAbsent(event.getAction().getMnemonic(), ActionStats::new);
    int systemTime = event.getActionResult().cumulativeCommandExecutionSystemTimeInMs();
    if (systemTime > 0) {
      actionStats.systemTime.addAndGet(systemTime);
    }
    int userTime = event.getActionResult().cumulativeCommandExecutionUserTimeInMs();
    if (userTime > 0) {
      actionStats.userTime.addAndGet(userTime);
    }
  }

  @SuppressWarnings("unused")
  @Subscribe
  public void onExecutionComplete(ExecutionFinishedEvent event) {
    artifactMetrics
        .setSourceArtifactsRead(event.sourceArtifactsRead())
        .setOutputArtifactsSeen(event.outputArtifactsSeen())
        .setOutputArtifactsFromActionCache(event.outputArtifactsFromActionCache())
        .setTopLevelArtifacts(event.topLevelArtifacts());
  }

  @SuppressWarnings("unused")
  @Subscribe
  public void onDynamicExecutionFinishedEvent(DynamicExecutionFinishedEvent event) {
    dynamicExecutionStats.update(
        event.getMnemonic(),
        event.getLocalBranchName(),
        event.getRemoteBranchName(),
        event.getWinnerBranchType());
  }

  private ImmutableList<BuildMetrics.EvaluationStat> toEvaluationStats(
      ImmutableMap<SkyFunctionName, Integer> map) {
    return map.entrySet().stream()
        .map(e ->
            BuildMetrics.EvaluationStat.newBuilder()
                .setSkyfunctionName(e.getKey().getName())
                .setCount(e.getValue())
                .build())
        .collect(toImmutableList());
  }

  @SuppressWarnings("unused")
  @Subscribe
  public void onSkyframeGraphStats(SkyframeGraphStatsEvent event) {
    EvaluationStats evaluationStats = event.getEvaluationStats();
    buildGraphMetrics.addAllDirtiedValues(toEvaluationStats(evaluationStats.dirtied()));
    buildGraphMetrics.addAllChangedValues(toEvaluationStats(evaluationStats.changed()));
    buildGraphMetrics.addAllBuiltValues(toEvaluationStats(evaluationStats.built()));
    buildGraphMetrics.addAllCleanedValues(toEvaluationStats(evaluationStats.cleaned()));
    buildGraphMetrics.addAllEvaluatedValues(toEvaluationStats(evaluationStats.evaluated()));
    buildGraphMetrics.setPostInvocationSkyframeNodeCount(event.getGraphSize());
  }

  // This needs to be done in CommandPrecompleteEvent because the metrics are reported on the BEP,
  // which is closed in BlazeModule.afterCommand().
  @SuppressWarnings("unused")
  @Subscribe
  public void onCommandPrecompleteEvent(CommandPrecompleteEvent event) {
    publishBuildMetrics(/* onCrash= */ false);
  }

  // On crashes and handled OOMs, CommandPrecompleteEvent is normally skipped, so publish remote
  // analysis cache stats here when caching was active.
  @SuppressWarnings("unused")
  @Subscribe
  public void onCrash(CrashEvent event) {
    publishBuildMetrics(/* onCrash= */ true);
  }

  private void publishBuildMetrics(boolean onCrash) {
    // An async crash on a background thread can race with afterCommand()'s
    // CommandPrecompleteEvent. Claim buildMetricsPosted so BuildMetrics is recorded and posted at
    // most once per command, and full metrics collection does not run after a crash has started.
    if (!buildMetricsPosted.compareAndSet(false, true)) {
      return;
    }
    BuildMetrics buildMetrics;
    if (onCrash) {
      RemoteAnalysisCacheStatistics remoteAnalysisCacheStatistics =
          collectRemoteAnalysisCacheStats();
      if (remoteAnalysisCacheStatistics.equals(EMPTY_REMOTE_ANALYSIS_CACHE_STATISTICS)) {
        return;
      }
      buildMetrics =
          BuildMetrics.newBuilder()
              .setRemoteAnalysisCacheStatistics(remoteAnalysisCacheStatistics)
              .build();
    } else {
      buildMetrics = createBuildMetrics();
    }
    env.setBuildMetrics(buildMetrics);
    env.getEventBus().post(new BuildMetricsEvent(buildMetrics));
  }

  @Subscribe
  public void onCriticalPath(CriticalPathEvent event) {
    com.google.protobuf.Duration protoDuration =
        Durations.fromNanos(event.getCriticalPath().getAggregatedElapsedTime().toNanos());
    timingMetrics.setCriticalPathTime(protoDuration);
  }

  @SuppressWarnings("unused")
  @Subscribe
  private void logActionCacheStatistics(PostableActionCacheStats stats) {
    actionSummary.setActionCacheStatistics(stats.asProto());
  }

  private BuildMetrics createBuildMetrics() {
    ImmutableList<WorkerProcessMetrics> workerProcessMetrics =
        WorkerProcessMetricsCollector.instance().collectMetrics();
    // Restrict the number of WorkerMetrics that we report based on a predefined prioritization so
    // that we don't spam the BEP in the event that something like a kill-create cycle happens.
    ImmutableList<WorkerMetrics> workerMetrics =
        WorkerProcessMetricsCollector.limitWorkerMetricsToPublish(
            workerProcessMetrics.stream()
                .map(WorkerProcessMetrics::toProto)
                .collect(toImmutableList()),
            WorkerProcessMetricsCollector.MAX_PUBLISHED_WORKER_METRICS);

    addSkyframeStats(buildGraphMetrics);
    buildGraphMetrics.addAllAnalysisEvaluationsDuringExecution(
        toEvaluationStats(
            env.getSkyframeExecutor().getAndClearAnalysisEvaluationsDuringExecution()));

    RemoteAnalysisCacheStatistics remoteAnalysisCacheStatistics = collectRemoteAnalysisCacheStats();

    BuildMetrics.Builder buildMetrics =
        BuildMetrics.newBuilder()
            .setActionSummary(finishActionSummary())
            .setMemoryMetrics(createMemoryMetrics())
            .setTargetMetrics(targetMetrics.build())
            .setPackageMetrics(packageMetrics.build())
            .setBzlMetrics(bzlMetrics.build())
            .setTimingMetrics(finishTimingMetrics())
            .setCumulativeMetrics(createCumulativeMetrics())
            .setArtifactMetrics(artifactMetrics.build())
            .setBuildGraphMetrics(buildGraphMetrics.build())
            .addAllWorkerMetrics(workerMetrics)
            .setWorkerPoolMetrics(createWorkerPoolMetrics(workerProcessMetrics))
            .setDynamicExecutionMetrics(dynamicExecutionStats.toMetrics())
            .setRemoteAnalysisCacheStatistics(remoteAnalysisCacheStatistics);

    NetworkMetrics networkMetrics = NetworkMetricsCollector.instance().collectMetrics();
    if (networkMetrics != null) {
      buildMetrics.setNetworkMetrics(networkMetrics);
    }

    if (analysisCacheDiscard != null) {
      buildMetrics.setAnalysisCacheDiscard(analysisCacheDiscard);
    }

    return buildMetrics.build();
  }

  private static Distribution computeDistributionProto(List<Bucket> buckets) {
    Distribution.Builder result = Distribution.newBuilder();

    for (var b : buckets) {
      result.addHistogramBucket(
          Distribution.HistogramBucket.newBuilder()
              .setMin(b.minInclusive())
              .setMax(b.maxExclusive())
              .setCount(b.count())
              .build());
    }
    return result.build();
  }

  private RemoteAnalysisCacheStatistics collectRemoteAnalysisCacheStats() {
    RemoteAnalysisCachingEventListener listener = env.getRemoteAnalysisCachingEventListener();
    RemoteAnalysisCachingServicesSupplier supplier =
        env.getBlazeWorkspace().remoteAnalysisCachingServicesSupplier();
    if (supplier != null && supplier.getPeers() != null) {
      listener.recordPeers(supplier.getPeers());
    }
    return collectRemoteAnalysisCacheStats(listener);
  }

  private static RemoteAnalysisCacheStatistics collectRemoteAnalysisCacheStats(
      RemoteAnalysisCachingEventListener listener) {
    RemoteAnalysisCacheStatistics.Builder result =
        RemoteAnalysisCacheStatistics.newBuilder()
            .setCacheHits(listener.getCacheHitsCount())
            .setCacheMisses(listener.getCacheMissesCount());

    for (var entry : listener.getMissesByReason().entrySet()) {
      result.addCacheMissesByReason(
          Entry.newBuilder()
              .setKey(entry.getKey().name())
              .setValue(entry.getValue().get())
              .build());
    }

    for (var entry : listener.getMissesBySkyFunctionName().entrySet()) {
      result.addCacheMissesBySkyfunction(
          Entry.newBuilder()
              .setKey(entry.getKey().getName())
              .setValue(entry.getValue().get())
              .build());
    }

    for (var entry : listener.getHitsBySkyFunctionName().entrySet()) {
      result.addCacheHitsBySkyfunction(
          Entry.newBuilder()
              .setKey(entry.getKey().getName())
              .setValue(entry.getValue().get())
              .build());
    }

    for (var entry : listener.getMissesDuringExecutionBySkyFunctionName().entrySet()) {
      result.addAnalysisMissesDuringExecutionBySkyfunction(
          Entry.newBuilder()
              .setKey(entry.getKey().getName())
              .setValue(entry.getValue().get())
              .build());
    }

    for (var entry : listener.getHitsDuringExecutionBySkyFunctionName().entrySet()) {
      result.addAnalysisHitsDuringExecutionBySkyfunction(
          Entry.newBuilder()
              .setKey(entry.getKey().getName())
              .setValue(entry.getValue().get())
              .build());
    }

    for (var entry : listener.getHitLatenciesBySkyFunctionName().entrySet()) {
      result.addLatencyBySkyfunction(
          LatencyBySkyFunction.newBuilder()
              .setSkyfunction(entry.getKey().functionName().getName())
              .setOutcome(LatencyBySkyFunction.Outcome.HIT)
              .setPhase(toProtoPhase(entry.getKey().phase()))
              .setLatency(computeDistributionProto(entry.getValue().getBuckets()))
              .build());
    }

    for (var entry : listener.getMissLatenciesBySkyFunctionName().entrySet()) {
      result.addLatencyBySkyfunction(
          LatencyBySkyFunction.newBuilder()
              .setSkyfunction(entry.getKey().functionName().getName())
              .setOutcome(LatencyBySkyFunction.Outcome.MISS)
              .setPhase(toProtoPhase(entry.getKey().phase()))
              .setLatency(computeDistributionProto(entry.getValue().getBuckets()))
              .build());
    }

    FingerprintValueStore.Stats fvsStats = listener.getFingerprintValueStoreStats();
    result
        .setValueStoreValueBytesReceived(fvsStats.valueBytesReceived())
        .setValueStoreValueBytesSent(fvsStats.valueBytesSent())
        .setValueStoreKeyBytesSent(fvsStats.keyBytesSent())
        .setValueStoreWriteOps(fvsStats.entriesWritten())
        .setValueStoreReadOpsSuccessful(fvsStats.entriesFound())
        .setValueStoreReadOpsNotFound(fvsStats.entriesNotFound())
        .setValueStoreReadBatches(fvsStats.getBatches())
        .setValueStoreWriteBatches(fvsStats.setBatches())
        .setValueStoreReadLatencyMicros(computeDistributionProto(fvsStats.getLatencyMicros()))
        .setValueStoreReadBatchLatencyMicros(
            computeDistributionProto(fvsStats.getBatchLatencyMicros()))
        .setValueStoreWriteLatencyMicros(computeDistributionProto(fvsStats.setLatencyMicros()))
        .setValueStoreWriteBatchLatencyMicros(
            computeDistributionProto(fvsStats.setBatchLatencyMicros()));

    RemoteAnalysisCacheClient.Stats raccStats = listener.getRemoteAnalysisCacheStats();
    result
        .setAnalysisCacheBytesReceived(raccStats.bytesReceived())
        .setAnalysisCacheKeyBytesSent(raccStats.bytesSent())
        .setAnalysisCacheOps(raccStats.requestsSent())
        .setAnalysisCacheBatches(raccStats.batches())
        .setAnalysisCacheReadLatencyMicros(computeDistributionProto(raccStats.latencyMicros()))
        .setAnalysisCacheReadBatchLatencyMicros(
            computeDistributionProto(raccStats.batchLatencyMicros()))
        .setMetadataLookupResult(raccStats.matchStatus());

    RemoteAnalysisCacheStatistics.InvalidationLookupMetrics invalidationMetrics =
        listener.getInvalidationLookupMetrics();
    if (invalidationMetrics != null) {
      result.setInvalidationLookupMetrics(invalidationMetrics);
    }

    result.setSerializationExceptionCount(listener.getSerializationExceptionCounts());

    UploadPhaseTimings uploadPhaseTimings = listener.getUploadPhaseTimings();
    if (uploadPhaseTimings != null) {
      result.setUploadPhaseTimings(uploadPhaseTimings);
    }

    FrontierNodeVersion skyValueVersion = listener.getSkyValueVersion();
    if (skyValueVersion != null) {
      result.setNodeVersion(
          RemoteAnalysisCacheStatistics.NodeVersion.newBuilder()
              .setEvaluatingVersion(skyValueVersion.getEvaluatingVersion())
              .setConfigurationHash(skyValueVersion.getConfigAndStarlarkSemanticsHash())
              .setBazelVersion(
                  skyValueVersion.getReleaseVersionAndInstallationHash(BlazeVersionInfo.instance()))
              .setUseFakeStampData(skyValueVersion.getUseFakeStampData())
              .build());
    }

    for (var entry : listener.getPeers().entrySet()) {
      var peer = entry.getKey();
      result.addPeers(
          RemoteAnalysisCacheStatistics.Peer.newBuilder()
              .setServiceName(peer.serviceName())
              .setId(peer.id())
              .setRequestCount(entry.getValue().get())
              .build());
    }

    return result.build();
  }

  private static LatencyBySkyFunction.Phase toProtoPhase(RetrievalPhase phase) {
    return switch (phase) {
      case TOTAL -> LatencyBySkyFunction.Phase.TOTAL;
      case INITIAL_QUERY -> LatencyBySkyFunction.Phase.INITIAL_QUERY;
      case WAITING_FOR_CACHE_SERVICE_RESPONSE ->
          LatencyBySkyFunction.Phase.WAITING_FOR_CACHE_SERVICE_RESPONSE;
      case WAITING_FOR_FUTURE_LOOKUP_CONTINUATION ->
          LatencyBySkyFunction.Phase.WAITING_FOR_FUTURE_LOOKUP_CONTINUATION;
      case WAITING_FOR_LOOKUP_CONTINUATION ->
          LatencyBySkyFunction.Phase.WAITING_FOR_LOOKUP_CONTINUATION;
      case WAITING_FOR_FUTURE_RESULT -> LatencyBySkyFunction.Phase.WAITING_FOR_FUTURE_RESULT;
    };
  }

  private ActionData buildActionData(ActionStats actionStats) {
    NanosToMillisSinceEpochConverter nanosToMillisSinceEpochConverter =
        BlazeClock.createNanosToMillisSinceEpochConverter();
    long numActionsExecuted = actionStats.numActionsExecuted.get();
    ActionData.Builder builder =
        ActionData.newBuilder()
            .setMnemonic(actionStats.mnemonic)
            .setActionsExecuted(numActionsExecuted)
            .setActionsCreated(actionStats.numActionsRegistered.get());

    if (numActionsExecuted > 0) {
      builder
          .setFirstStartedMs(
              nanosToMillisSinceEpochConverter.toEpochMillis(actionStats.firstStarted.longValue()))
          .setLastEndedMs(
              nanosToMillisSinceEpochConverter.toEpochMillis(actionStats.lastEnded.longValue()));
    }

    long systemTime = actionStats.systemTime.get();
    if (systemTime > 0) {
      builder.setSystemTime(Durations.fromMillis(systemTime));
    }
    long userTime = actionStats.userTime.get();
    if (userTime > 0) {
      builder.setUserTime(Durations.fromMillis(userTime));
    }
    return builder.build();
  }

  private static final int MAX_ACTION_DATA = 20;

  private ActionSummary finishActionSummary() {
    Stream<ActionStats> actionStatsStream = actionStatsMap.values().stream();

    if (!recordMetricsForAllMnemonics) {
      actionStatsStream =
          actionStatsStream
              .sorted(Comparator.comparingLong(a -> -a.numActionsExecuted.get()))
              .limit(MAX_ACTION_DATA);
    }

    actionStatsStream.forEach(action -> actionSummary.addActionData(buildActionData(action)));

    ImmutableMap<String, Integer> spawnSummary = spawnStats.getSummary();
    actionSummary.setActionsExecuted(spawnSummary.getOrDefault("total", 0));
    spawnSummary
        .entrySet()
        .forEach(e -> {
          RunnerCount.Builder builder = RunnerCount.newBuilder();
          builder.setName(e.getKey()).setCount(e.getValue());
          String execKind = spawnStats.getExecKindFor(e.getKey());
          if (execKind != null) {
            builder.setExecKind(execKind);
          }
          actionSummary.addRunnerCount(builder.build());
        });
    return actionSummary.build();
  }

  private void addSkyframeStats(BuildGraphMetrics.Builder builder) {
    // short-circuit if not requested
    if (!recordSkyframeMetrics) {
      return;
    }

    // NOTE: This can potentially unintentionally consume a pending Exception by
    // calling getSkyframeStats, with our Reporter which ends up consuming the
    // analysis failure unintentionally.  So if our CommandEnvironment has a
    // pending exception, don't touch the Skyframe executor.
    if (env.getPendingException() != null) {
      return;
    }

    // getSkyframeStats return Nullable for unsupported implementations, so
    // ensure we get stats before proceeding.
    SkyframeStats skyframeStats = env.getSkyframeExecutor().getSkyframeStats();
    if (skyframeStats == null) {
      return;
    }

    skyframeStats
        .ruleStats()
        .forEach(a ->
            builder.addRuleClass(
                RuleClassCount.newBuilder()
                    .setKey(a.getKey())
                    .setRuleClass(a.getName())
                    .setCount(a.getCount())
                    .setActionCount(a.getActionCount())
                    .build()));
    skyframeStats
        .aspectStats()
        .forEach(a ->
            builder.addAspect(
                AspectCount.newBuilder()
                    .setKey(a.getKey())
                    .setAspectName(a.getName())
                    .setCount(a.getCount())
                    .setActionCount(a.getActionCount())
                    .build()));

    ImmutableMultiset<StarlarkProvider> starlarkProviders = skyframeStats.starlarkProviders();
    StarlarkProviderStats.Builder providerStats =
        builder.getStarlarkProviderStatsBuilder().setTotalCount(starlarkProviders.size());
    LocationPrinter printer =
        new LocationPrinter(
            /* attemptToPrintRelativePaths= */ true,
            env.getDirectories().getWorkspace().asFragment());
    printer.packageLocatorCreated(env.getPackageLocator());
    starlarkProviders.forEachEntry((provider, count) -> {
      var providerBuilder =
          providerStats
              .addProvidersBuilder()
              .setName(provider.getName())
              .setLocation(printer.getLocationString(provider.getLocation()))
              .setCount(count);
      ImmutableMap<String, Integer> fields = provider.getFields();
      if (fields != null) {
        providerBuilder.getSchemaBuilder().setFieldCount(fields.size());
      }
    });
  }

  private static MemoryMetrics createMemoryMetrics() {
    MemoryMetrics.Builder memoryMetrics = MemoryMetrics.newBuilder();
    if (MemoryProfiler.instance().getHeapUsedMemoryAtFinish() > 0) {
      memoryMetrics.setUsedHeapSizePostBuild(MemoryProfiler.instance().getHeapUsedMemoryAtFinish());
    }
    if (MemoryProfiler.instance().getRustHeapUsedMemoryAtFinish() > 0) {
      memoryMetrics.setUsedRustHeapSizePostBuild(
          MemoryProfiler.instance().getRustHeapUsedMemoryAtFinish());
    }
    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcHeap(), memoryMetrics::setPeakPostGcHeapSize);

    if (memoryMetrics.getPeakPostGcHeapSize() < memoryMetrics.getUsedHeapSizePostBuild()) {
      // If we just did a GC and computed the heap size, update the one we got from the GC
      // notification (which may arrive too late for this specific GC).
      memoryMetrics.setPeakPostGcHeapSize(memoryMetrics.getUsedHeapSizePostBuild());
    }

    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcRustHeap(),
        memoryMetrics::setPeakPostGcRustHeapSize);

    if (memoryMetrics.getPeakPostGcRustHeapSize() < memoryMetrics.getUsedRustHeapSizePostBuild()) {
      memoryMetrics.setPeakPostGcRustHeapSize(memoryMetrics.getUsedRustHeapSizePostBuild());
    }

    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcHeapTenuredSpace(),
        memoryMetrics::setPeakPostGcTenuredSpaceHeapSize);

    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcHeapDuringExecution(),
        memoryMetrics::setPeakPostGcHeapSizeDuringExecution);

    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcRustHeapDuringExecution(),
        memoryMetrics::setPeakPostGcRustHeapSizeDuringExecution);

    setPeakHeapSize(
        PostGCMemoryUseRecorder.get().getPeakPostGcHeapTenuredSpaceDuringExecution(),
        memoryMetrics::setPeakPostGcTenuredSpaceHeapSizeDuringExecution);

    Map<String, Long> garbageStats = PostGCMemoryUseRecorder.get().getGarbageStats();
    for (Map.Entry<String, Long> garbageEntry : garbageStats.entrySet()) {
      GarbageMetrics.Builder garbageMetrics = GarbageMetrics.newBuilder();
      garbageMetrics.setType(garbageEntry.getKey()).setGarbageCollected(garbageEntry.getValue());
      memoryMetrics.addGarbageMetrics(garbageMetrics.build());
    }

    return memoryMetrics.build();
  }

  private static void setPeakHeapSize(Optional<PeakHeap> peakHeap, LongConsumer setter) {
    peakHeap.ifPresent(peak -> setter.accept(peak.bytes()));
  }

  private CumulativeMetrics createCumulativeMetrics() {
    return CumulativeMetrics.newBuilder()
        .setNumAnalyses(numAnalyses.get())
        .setNumBuilds(numBuilds.get())
        .setInstanceId(instanceId)
        .build();
  }

  private TimingMetrics finishTimingMetrics() {
    Duration elapsedWallTime = Profiler.instance().getProfileElapsedTime();
    if (elapsedWallTime != null) {
      timingMetrics.setWallTimeInMs(elapsedWallTime.toMillis());
    }
    Duration cpuTime = Profiler.instance().getServerProcessCpuTime();
    if (cpuTime != null) {
      timingMetrics.setCpuTimeInMs(cpuTime.toMillis());
    }
    BuildResultListener buildResultListener = env.getBuildResultListener();
    if (buildResultListener != null) {
      if (timingMetrics.getAnalysisPhaseTimeInMs() == 0) {
        timingMetrics.setAnalysisPhaseTimeInMs(buildResultListener.getAnalysisPhaseTimeInMillis());
      }
      if (timingMetrics.getExecutionPhaseTimeInMs() == 0) {
        timingMetrics.setExecutionPhaseTimeInMs(
            buildResultListener.getExecutionPhaseTimeInMillis());
      }
    }
    return timingMetrics.build();
  }

  /** Creates the WorkerPoolMetrics by aggregating the collected WorkerProcessMetrics. */
  static WorkerPoolMetrics createWorkerPoolMetrics(
      ImmutableList<WorkerProcessMetrics> collectedWorkerProcessMetrics) {
    HashMap<Integer, WorkerPoolStats> aggregatedPoolStats = new HashMap<>();
    for (WorkerProcessMetrics wpm : collectedWorkerProcessMetrics) {
      WorkerPoolStats poolStats =
          aggregatedPoolStats.computeIfAbsent(
              wpm.getWorkerKeyHash(), hash -> new WorkerPoolStats(wpm.getMnemonic(), hash));
      poolStats.update(wpm);
    }
    return WorkerPoolMetrics.newBuilder()
        .addAllWorkerPoolStats(
            aggregatedPoolStats.values().stream()
                .map(WorkerPoolStats::build)
                .collect(toImmutableList()))
        .build();
  }

  private static class WorkerPoolStats {
    private int createdCount;
    private int destroyedCount;
    private int evictedCount;
    private int userExecExceptionDestroyedCount;
    private int ioExceptionDestroyedCount;
    private int interruptedExceptionDestroyedCount;
    private int unknownDestroyedCount;
    private int aliveCount;
    private final String mnemonic;

    private final int hash;

    WorkerPoolStats(String mnemonic, int hash) {
      this.mnemonic = mnemonic;
      this.hash = hash;
    }

    void update(WorkerProcessMetrics wpm) {
      int numWorkers = wpm.getWorkerIds().size();
      if (wpm.isNewlyCreated()) {
        createdCount += numWorkers;
      }
      WorkerProcessStatus status = wpm.getStatus();
      if (status.isKilled()) {
        switch (status.get()) {
          // If the process is killed due to a specific reason, we attribute the cause to all
          // workers of that process (plural in the case of multiplex workers).

          case KILLED_UNKNOWN -> unknownDestroyedCount += numWorkers;
          case KILLED_DUE_TO_INTERRUPTED_EXCEPTION ->
              interruptedExceptionDestroyedCount += numWorkers;
          case KILLED_DUE_TO_IO_EXCEPTION -> ioExceptionDestroyedCount += numWorkers;
          case KILLED_DUE_TO_MEMORY_PRESSURE -> evictedCount += numWorkers;
          case KILLED_DUE_TO_USER_EXEC_EXCEPTION -> userExecExceptionDestroyedCount += numWorkers;
          default -> {}
        }
        destroyedCount += numWorkers;
      } else {
        aliveCount += numWorkers;
      }
    }

    public WorkerPoolMetrics.WorkerPoolStats build() {
      return WorkerPoolMetrics.WorkerPoolStats.newBuilder()
          .setMnemonic(mnemonic)
          .setHash(hash)
          .setCreatedCount(createdCount)
          .setDestroyedCount(destroyedCount)
          .setEvictedCount(evictedCount)
          .setUserExecExceptionDestroyedCount(userExecExceptionDestroyedCount)
          .setIoExceptionDestroyedCount(ioExceptionDestroyedCount)
          .setInterruptedExceptionDestroyedCount(interruptedExceptionDestroyedCount)
          .setUnknownDestroyedCount(unknownDestroyedCount)
          .setAliveCount(aliveCount)
          .build();
    }
  }

  private static class ActionStats {

    final LongAccumulator firstStarted;
    final LongAccumulator lastEnded;
    final AtomicLong numActionsExecuted;
    final AtomicLong numActionsRegistered;
    final String mnemonic;
    final AtomicLong systemTime;
    final AtomicLong userTime;

    ActionStats(String mnemonic) {
      this.mnemonic = mnemonic;
      firstStarted = new LongAccumulator(Math::min, Long.MAX_VALUE);
      lastEnded = new LongAccumulator(Math::max, 0);
      numActionsExecuted = new AtomicLong();
      numActionsRegistered = new AtomicLong();
      systemTime = new AtomicLong();
      userTime = new AtomicLong();
    }
  }

  /* Collects stats about dynamic execution races  of remote vs local branches **/
  static class DynamicExecutionStats {
    // Mapping from tuple <mnemonic, local branch name, remote branch name> to pair of numbers,
    // which represents corresponding number of wins of local and remote branches.
    final ConcurrentHashMap<RaceIdentifier, RaceWinners> branchWinners;

    public DynamicExecutionStats() {
      this.branchWinners = new ConcurrentHashMap<>();
    }

    public void update(String menemonic, String localName, String remoteName, DynamicMode winner) {

      branchWinners.compute(
          RaceIdentifier.create(menemonic, localName, remoteName),
          (k, oldValue) -> {
            RaceWinners newValue = new RaceWinners(/* localWins= */ 0, /* remoteWins= */ 0);

            if (oldValue != null) {
              newValue = oldValue;
            }

            switch (winner) {
              case LOCAL -> newValue.incrementLocalWins();
              case REMOTE -> newValue.incrementRemoteWins();
            }

            return newValue;
          });
    }

    static class RaceWinners {
      private int localWins;
      private int remoteWins;

      RaceWinners(int localWins, int remoteWins) {
        this.localWins = localWins;
        this.remoteWins = remoteWins;
      }

      public int getLocalWins() {
        return localWins;
      }

      public int getRemoteWins() {
        return remoteWins;
      }

      public void incrementLocalWins() {
        localWins++;
      }

      public void incrementRemoteWins() {
        remoteWins++;
      }
    }

    record RaceIdentifier(String mnemonic, String localName, String remoteName) {
      RaceIdentifier {
        requireNonNull(mnemonic, "mnemonic");
        requireNonNull(localName, "localName");
        requireNonNull(remoteName, "remoteName");
      }

      static RaceIdentifier create(String mnemonic, String localName, String remoteName) {
        return new RaceIdentifier(mnemonic, localName, remoteName);
      }
    }

    public DynamicExecutionMetrics toMetrics() {
      DynamicExecutionMetrics.Builder builder = DynamicExecutionMetrics.newBuilder();
      for (RaceIdentifier raceIdentifier : branchWinners.keySet()) {
        RaceWinners raceWinners = branchWinners.get(raceIdentifier);
        builder.addRaceStatistics(
            DynamicExecutionMetrics.RaceStatistics.newBuilder()
                .setMnemonic(raceIdentifier.mnemonic())
                .setLocalRunner(raceIdentifier.localName())
                .setRemoteRunner(raceIdentifier.remoteName())
                .setLocalWins(raceWinners.getLocalWins())
                .setRemoteWins(raceWinners.getRemoteWins())
                .build());
      }

      return builder.build();
    }
  }
}
