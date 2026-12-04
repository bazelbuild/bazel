// Copyright 2020 The Bazel Authors. All rights reserved.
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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Supplier;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.eventbus.AllowConcurrentEvents;
import com.google.common.eventbus.Subscribe;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.analysis.AnalysisPhaseCompleteEvent;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.buildtool.buildevent.ExecutionStartingEvent;
import com.google.devtools.build.lib.profiler.CounterSeriesCollector;
import com.google.devtools.build.lib.profiler.CounterSeriesTask;
import com.google.devtools.build.lib.profiler.GoogleAutoProfilerUtils;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.CommonCommandOptions;
import com.google.devtools.build.lib.runtime.InfoItem;
import com.google.devtools.build.lib.runtime.ServerBuilder;
import com.google.devtools.build.lib.skyframe.AboutToClearAnalysisCacheEvent;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.SomeExecutionStartedEvent;
import com.google.devtools.build.lib.skymetal.SkymetalMemory;
import com.google.devtools.build.lib.util.StringUtilities;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParsingResult;
import com.sun.management.GarbageCollectionNotificationInfo;
import com.sun.management.GcInfo;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BiConsumer;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;
import javax.management.Notification;
import javax.management.NotificationEmitter;
import javax.management.NotificationListener;
import javax.management.openmbean.CompositeData;

/**
 * Keeps track of the peak heap usage directly after a full GC by listening for GC notifications.
 *
 * <p>The idea behind this class is as follows. We assume that:
 *
 * <pre>
 * sizeof(heap used) = sizeof(data) + sizeof(garbage)
 * </pre>
 *
 * and that after a full GC sizeof(garbage) is close to 0.
 *
 * <p>This allows us to measure sizeof(data) by measuring sizeof(heap used) immediately after a full
 * GC.
 */
@SuppressWarnings("GoodTime") // Using long timestamps for consistency with code base.
public final class PostGCMemoryUseRecorder implements NotificationListener {
  private static PostGCMemoryUseRecorder instance = null;

  public static synchronized PostGCMemoryUseRecorder get() {
    if (instance == null) {
      instance =
          new PostGCMemoryUseRecorder(
              ManagementFactory.getGarbageCollectorMXBeans(), BugReporter.defaultInstance());
    }
    return instance;
  }

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /** The memory use and time of a build's peak post-GC heap. */
  public record PeakHeap(long bytes, long timestampMillis) {

    static PeakHeap create(long bytes, long timestampMillis) {
      return new PeakHeap(bytes, timestampMillis);
    }
  }

  @GuardedBy("this")
  private Optional<PeakHeap> peakHeapTotal = Optional.empty();

  @GuardedBy("this")
  private Optional<PeakHeap> peakHeapTenuredSpace = Optional.empty();

  @GuardedBy("this")
  private Optional<PeakHeap> peakHeapTotalDuringExecution = Optional.empty();

  @GuardedBy("this")
  private Optional<PeakHeap> peakHeapTenuredSpaceDuringExecution = Optional.empty();

  @GuardedBy("this")
  private Optional<PeakHeap> peakRustHeap = Optional.empty();

  @GuardedBy("this")
  private Optional<PeakHeap> peakRustHeapDuringExecution = Optional.empty();

  // Set to true iff a GarbageCollectionNotification reported that we were using no memory.
  @GuardedBy("this")
  private boolean memoryUsageReportedZero = false;

  @GuardedBy("this")
  private Map<String, Long> garbageStats = new HashMap<>();

  private final AtomicLong lastPostGcHeapBytes = new AtomicLong(0);

  private final BugReporter bugReporter;

  @GuardedBy("this")
  private boolean analysisComplete;

  private volatile boolean executionStarted;

  private boolean triggerGcBeforeDiscardAnalysisCache;

  @VisibleForTesting
  PostGCMemoryUseRecorder(Iterable<GarbageCollectorMXBean> mxBeans, BugReporter bugReporter) {
    for (GarbageCollectorMXBean mxBean : mxBeans) {
      // The "Copy" collector only does minor collections.
      if ("Copy".equals(mxBean.getName())) {
        continue;
      }
      logger.atInfo().log("Listening for notifications from GC: %s", mxBean.getName());
      ((NotificationEmitter) mxBean).addNotificationListener(this, null, null);
    }
    this.bugReporter = bugReporter;
  }

  @Subscribe
  private synchronized void analysisComplete(AnalysisPhaseCompleteEvent event) {
    analysisComplete = true;
  }

  @Subscribe
  @AllowConcurrentEvents
  private void executionStartedSkymeld(SomeExecutionStartedEvent event) {
    executionStarted = true;
  }

  @Subscribe
  private synchronized void executionStartedNonSkymeld(ExecutionStartingEvent event) {
    executionStarted = true;
  }

  @Subscribe
  private void aboutToClearAnalysisCache(AboutToClearAnalysisCacheEvent event) {
    if (triggerGcBeforeDiscardAnalysisCache) {
      try (var _ =
          GoogleAutoProfilerUtils.profiledAndLogged(
              "manual GC before discarding analysis cache", ProfilerTask.MANUAL_GC)) {
        System.gc();
      }
      // Google-internal SkyframeExecutor implementations may trigger multiple discards in the same
      // build (loading objects, then analysis objects). Only trigger GC the first time.
      triggerGcBeforeDiscardAnalysisCache = false;
    }
  }

  public synchronized Optional<PeakHeap> getPeakPostGcHeap() {
    return peakHeapTotal;
  }

  public synchronized Optional<PeakHeap> getPeakPostGcHeapTenuredSpace() {
    return peakHeapTenuredSpace;
  }

  public synchronized Optional<PeakHeap> getPeakPostGcHeapDuringExecution() {
    return peakHeapTotalDuringExecution;
  }

  public synchronized Optional<PeakHeap> getPeakPostGcHeapTenuredSpaceDuringExecution() {
    return peakHeapTenuredSpaceDuringExecution;
  }

  public synchronized Optional<PeakHeap> getPeakPostGcRustHeap() {
    return peakRustHeap;
  }

  public synchronized Optional<PeakHeap> getPeakPostGcRustHeapDuringExecution() {
    return peakRustHeapDuringExecution;
  }

  public synchronized boolean wasMemoryUsageReportedZero() {
    return memoryUsageReportedZero;
  }

  /**
   * Returns the number of bytes garbage collected during this invocation. Broken down by GC space.
   */
  public synchronized ImmutableMap<String, Long> getGarbageStats() {
    return ImmutableSortedMap.copyOf(garbageStats);
  }

  /**
   * Returns the total post-GC heap bytes recorded after the most recent full GC, or 0 if no full GC
   * has occurred since the last reset.
   */
  public long getLastPostGcHeapBytes() {
    return lastPostGcHeapBytes.get();
  }

  public synchronized void reset() {
    peakHeapTotal = Optional.empty();
    peakHeapTenuredSpace = Optional.empty();
    peakHeapTotalDuringExecution = Optional.empty();
    peakHeapTenuredSpaceDuringExecution = Optional.empty();
    peakRustHeap = Optional.empty();
    peakRustHeapDuringExecution = Optional.empty();
    memoryUsageReportedZero = false;
    garbageStats = new HashMap<>();
    lastPostGcHeapBytes.set(0);
    analysisComplete = false;
    executionStarted = false;
  }

  private synchronized void updatePostGCHeapMemoryUsed(
      long usedTotal, long usedTenuredSpace, long usedRustHeap, long timestampMillis) {
    peakHeapTotal = updatePeak(peakHeapTotal, usedTotal, timestampMillis);
    peakHeapTenuredSpace = updatePeak(peakHeapTenuredSpace, usedTenuredSpace, timestampMillis);
    peakRustHeap = updatePeak(peakRustHeap, usedRustHeap, timestampMillis);
    if (analysisComplete && executionStarted) {
      peakHeapTotalDuringExecution =
          updatePeak(peakHeapTotalDuringExecution, usedTotal, timestampMillis);
      peakHeapTenuredSpaceDuringExecution =
          updatePeak(peakHeapTenuredSpaceDuringExecution, usedTenuredSpace, timestampMillis);
      peakRustHeapDuringExecution =
          updatePeak(peakRustHeapDuringExecution, usedRustHeap, timestampMillis);
    }
  }

  private static Optional<PeakHeap> updatePeak(
      Optional<PeakHeap> currentPeak, long newBytes, long timestampMillis) {
    if (currentPeak.isEmpty() || newBytes > currentPeak.get().bytes()) {
      return Optional.of(PeakHeap.create(newBytes, timestampMillis));
    }
    return currentPeak;
  }

  private synchronized void updateMemoryUsageReportedZero(boolean value) {
    memoryUsageReportedZero = value;
  }

  @Override
  public void handleNotification(Notification notification, Object handback) {
    if (!notification
        .getType()
        .equals(GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION)) {
      return;
    }

    GarbageCollectionNotificationInfo info =
        GarbageCollectionNotificationInfo.from((CompositeData) notification.getUserData());

    Map<String, Long> gcBefore = new HashMap<>();
    GcInfo gcInfo = info.getGcInfo();
    for (Map.Entry<String, MemoryUsage> memoryUsage : gcInfo.getMemoryUsageBeforeGc().entrySet()) {
      String kind = memoryUsage.getKey();
      gcBefore.put(kind, memoryUsage.getValue().getUsed());
    }
    synchronized (this) {
      for (Map.Entry<String, MemoryUsage> memoryUsage : gcInfo.getMemoryUsageAfterGc().entrySet()) {
        String kind = memoryUsage.getKey();
        long before = gcBefore.containsKey(kind) ? gcBefore.get(kind) : 0;
        long diff = before - memoryUsage.getValue().getUsed();
        // The difference is potentially negative when the JVM propagates objects from one GC space
        // to another. Discard these cases.
        if (diff > 0) {
          garbageStats.compute(kind, (k, v) -> v == null ? diff : v + diff);
        }
      }
    }

    if (wasStopTheWorldGc(info)) {
      long durationNs = info.getGcInfo().getDuration() * 1_000_000;
      long end = Profiler.instance().nanoTimeMaybe();
      Profiler.instance()
          .logSimpleTask(
              end - durationNs,
              end,
              ProfilerTask.HANDLE_GC_NOTIFICATION,
              info.getGcAction().replaceFirst("^end of ", ""));
    }
    if (!GarbageCollectionMetricsUtils.isFullGc(info)) {
      return;
    }

    long usedTotal = 0;
    long usedTenuredSpace = 0;
    int tenuredSpaceEventCount = 0;
    for (Map.Entry<String, MemoryUsage> memoryUsageEntry :
        info.getGcInfo().getMemoryUsageAfterGc().entrySet()) {
      if (GarbageCollectionMetricsUtils.isTenuredSpace(memoryUsageEntry.getKey())) {
        usedTenuredSpace = memoryUsageEntry.getValue().getUsed();
        tenuredSpaceEventCount++;
      }
      usedTotal += memoryUsageEntry.getValue().getUsed();
    }
    if (tenuredSpaceEventCount > 1) {
      bugReporter.sendBugReport(
          new IllegalStateException(
              "More than one tenured space event was recorded during garbage collection."));
    }
    SkymetalMemory.reclaimOnGcNotification();
    long usedRustHeap = SkymetalMemory.getUsedBytes();
    Map<String, MemoryUsage> mem = info.getGcInfo().getMemoryUsageAfterGc();
    updatePostGCHeapMemoryUsed(
        usedTotal, usedTenuredSpace, usedRustHeap, notification.getTimeStamp());
    lastPostGcHeapBytes.set(usedTotal);
    if (usedTotal > 0) {
      logger.atInfo().log(
          "Memory use after full GC: %d total, %d tenured, %d rust",
          usedTotal, usedTenuredSpace, usedRustHeap);
    } else {
      logger.atInfo().log(
          "Amount of memory used after GC incorrectly reported as %d by JVM with values %s",
          usedTotal, mem);
      updateMemoryUsageReportedZero(true);
    }
  }

  private static final CounterSeriesTask POST_GC_HEAP_USAGE =
      new CounterSeriesTask(
          "Memory usage (Bazel, post-GC)", "post-GC heap", CounterSeriesTask.Color.GENERIC_WORK);

  private static final class PostGcHeapUsageCollector implements CounterSeriesCollector {
    @Override
    public void collect(double deltaNanos, BiConsumer<CounterSeriesTask, Double> consumer) {
      long memoryUsage = PostGCMemoryUseRecorder.get().getLastPostGcHeapBytes();
      if (memoryUsage > 0) {
        consumer.accept(POST_GC_HEAP_USAGE, (double) memoryUsage / (1024 * 1024));
      }
    }
  }

  /**
   * Module to support "blaze info peak-heap-size" / "peak-rust-heap-size" and post-GC profiler
   * collection.
   */
  public static final class PostGCMemoryUseRecorderModule extends BlazeModule {
    @Nullable private PostGcHeapUsageCollector postGcHeapUsageCollector = null;

    @Override
    public void serverInit(OptionsParsingResult startupOptions, ServerBuilder builder) {
      builder.addInfoItems(
          new PeakMemInfoItem(), new PeakRustMemInfoItem(PostGCMemoryUseRecorder::get));
    }

    @Override
    public void beforeCommand(CommandEnvironment env) {
      if (!env.getCommandName().equals("info")) {
        PostGCMemoryUseRecorder.get().reset();
        env.getEventBus().register(PostGCMemoryUseRecorder.get());
        var commonOptions = env.getOptions().getOptions(CommonCommandOptions.class);
        if (commonOptions != null
            && commonOptions.getForcedGcInterval() != null
            && !commonOptions.getForcedGcInterval().isZero()
            && !commonOptions.getForcedGcInterval().isNegative()) {
          postGcHeapUsageCollector = new PostGcHeapUsageCollector();
          Profiler.instance().registerCounterSeriesCollector(postGcHeapUsageCollector);
        }
      }
    }

    @Override
    public void afterCommand() {
      if (postGcHeapUsageCollector != null) {
        Profiler.instance().unregisterCounterSeriesCollector(postGcHeapUsageCollector);
        postGcHeapUsageCollector = null;
      }
    }
  }

  private static final class PeakMemInfoItem extends InfoItem {
    PeakMemInfoItem() {
      super(
          "peak-heap-size",
          "The peak amount of used memory in bytes after any full GC during the most recent"
              + " invocation.",
          /* hidden= */ true);
    }

    @Override
    public byte[] get(
        Supplier<BuildConfigurationValue> configurationSupplier, CommandEnvironment env) {
      return PostGCMemoryUseRecorder.get()
          .getPeakPostGcHeap()
          .map(peak -> print(StringUtilities.prettyPrintBytes(peak.bytes())))
          .orElseGet(() -> print("unknown"));
    }
  }

  @VisibleForTesting
  static final class PeakRustMemInfoItem extends InfoItem {
    private final Supplier<PostGCMemoryUseRecorder> recorderSupplier;

    @VisibleForTesting
    PeakRustMemInfoItem(Supplier<PostGCMemoryUseRecorder> recorderSupplier) {
      super(
          "peak-rust-heap-size",
          "The peak amount of used Rust heap memory in bytes after any full GC during the most"
              + " recent invocation.",
          /* hidden= */ true);
      this.recorderSupplier = recorderSupplier;
    }

    @Override
    public byte[] get(
        Supplier<BuildConfigurationValue> configurationSupplier, CommandEnvironment env) {
      return recorderSupplier
          .get()
          .getPeakPostGcRustHeap()
          .map(peak -> print(StringUtilities.prettyPrintBytes(peak.bytes())))
          .orElseGet(() -> print("unknown"));
    }
  }

  /** Module to run a full GC after a build is complete on a Blaze server. * */
  public static final class GcAfterBuildModule extends BlazeModule {

    private boolean forceGcAfterBuild = false;

    /** Command options for forcing a GC. */
    @OptionsClass
    public abstract static class Options extends OptionsBase {
      @Option(
          name = "experimental_force_gc_after_build",
          defaultValue = "false",
          documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
          effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
          help =
              """
              If true calls `System.gc()` after a build that did not run any full GC in an attempt
              to ensure that the peak post-GC heap metric is populated.
              """)
      public abstract boolean getForceGcAfterBuild();

      @Option(
          name = "experimental_force_gc_before_discard_analysis_cache",
          defaultValue = "false",
          documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
          effectTags = {OptionEffectTag.BAZEL_INTERNAL_CONFIGURATION},
          help =
              """
              If true calls `System.gc()` before discarding the analysis cache in an attempt to
              ensure that the peak post-GC heap metric captures the true peak.
              """)
      public abstract boolean getForceGcBeforeDiscardAnalysisCache();
    }

    @Override
    public ImmutableList<Class<? extends OptionsBase>> getCommonCommandOptions() {
      return ImmutableList.of(Options.class);
    }

    @Override
    public void beforeCommand(CommandEnvironment env) {
      if (env.getCommand().buildPhase().executes()) {
        var options = env.getOptions().getOptions(Options.class);
        forceGcAfterBuild = options.getForceGcAfterBuild();
        PostGCMemoryUseRecorder.get().triggerGcBeforeDiscardAnalysisCache =
            options.getForceGcBeforeDiscardAnalysisCache();
      } else {
        forceGcAfterBuild = false;
        PostGCMemoryUseRecorder.get().triggerGcBeforeDiscardAnalysisCache = false;
      }
    }

    @Override
    public void afterCommand() {
      if (forceGcAfterBuild && PostGCMemoryUseRecorder.get().getPeakPostGcHeap().isEmpty()) {
        System.gc();
      }
    }
  }

  private static boolean wasStopTheWorldGc(GarbageCollectionNotificationInfo info) {
    // Weak heuristic to determine if this was a STW gc.
    return !"No GC".equals(info.getGcCause());
  }
}
