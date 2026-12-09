// Copyright 2021 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.runtime;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.eventbus.EventBus;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.metrics.GarbageCollectionMetricsUtils;
import com.google.devtools.build.lib.runtime.MemoryPressure.MemoryPressureStats;
import com.sun.management.GarbageCollectionNotificationInfo;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryUsage;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicReference;
import javax.management.Notification;
import javax.management.NotificationEmitter;
import javax.management.NotificationListener;
import javax.management.openmbean.CompositeData;

@ThreadSafe
final class MemoryPressureListener implements NotificationListener {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final AtomicReference<EventBus> eventBus = new AtomicReference<>();
  private final AtomicReference<GcThrashingDetector> gcThrashingDetector = new AtomicReference<>();
  private final AtomicReference<GcChurningDetector> gcChurnDetector = new AtomicReference<>();
  private final Executor oomDetectorExecutor;
  private final Executor eventBusExecutor;

  private MemoryPressureListener(Executor oomDetectorExecutor, Executor eventBusExecutor) {
    this.oomDetectorExecutor = oomDetectorExecutor;
    this.eventBusExecutor = eventBusExecutor;
  }

  static MemoryPressureListener create() {
    return createFromBeans(
        ManagementFactory.getGarbageCollectorMXBeans(),
        // Use dedicated threads to handle memory pressure events. The service thread that calls
        // handleNotification for GC events is not a typical Java thread - it doesn't work with
        // debugger breakpoints and may not show up in thread dumps.
        //
        // Keep OOM detectors on a separate thread from EventBus subscribers so a slow subscriber
        // cannot starve GC thrashing or churning detection (b/594374246).
        createSingleThreadExecutor("memory-pressure-oom-detector-%d"),
        createSingleThreadExecutor("memory-pressure-event-bus-%d"));
  }

  private static Executor createSingleThreadExecutor(String nameFormat) {
    Executor executor =
        Executors.newSingleThreadExecutor(
            new ThreadFactoryBuilder().setNameFormat(nameFormat).setDaemon(true).build());
    // Start the thread eagerly so we do not allocate a native thread under memory pressure or
    // lazily add threads after server startup.
    executor.execute(() -> {});
    return executor;
  }

  @VisibleForTesting
  static MemoryPressureListener createFromBeans(
      List<GarbageCollectorMXBean> gcBeans,
      Executor oomDetectorExecutor,
      Executor eventBusExecutor) {
    ImmutableList<NotificationEmitter> tenuredGcEmitters = findTenuredCollectorBeans(gcBeans);
    if (tenuredGcEmitters.isEmpty()) {
      if (gcBeans.isEmpty()) {
        logger.atWarning().log(
            "No garbage collector MXBeans are available. Memory-pressure notifications are "
                + "disabled, so optional caches cannot be limited based on heap usage and peak "
                + "memory may be higher.");
        return new MemoryPressureListener(oomDetectorExecutor, eventBusExecutor);
      }
      var names =
          gcBeans.stream()
              .map(GarbageCollectorMXBean::getMemoryPoolNames)
              .map(Arrays::asList)
              .collect(toImmutableList());
      throw new IllegalStateException(
          String.format(
              "Unable to find tenured collector from %s: names were %s.", gcBeans, names));
    }

    MemoryPressureListener memoryPressureListener =
        new MemoryPressureListener(oomDetectorExecutor, eventBusExecutor);
    tenuredGcEmitters.forEach(e -> e.addNotificationListener(memoryPressureListener, null, null));
    return memoryPressureListener;
  }

  @VisibleForTesting
  static ImmutableList<NotificationEmitter> findTenuredCollectorBeans(
      List<GarbageCollectorMXBean> gcBeans) {
    ImmutableList.Builder<NotificationEmitter> builder = ImmutableList.builder();
    // Examine all collectors and register for notifications from those which collect the tenured
    // space. Normally there is one such collector.
    for (GarbageCollectorMXBean gcBean : gcBeans) {
      for (String name : gcBean.getMemoryPoolNames()) {
        if (GarbageCollectionMetricsUtils.isTenuredSpace(name)) {
          builder.add((NotificationEmitter) gcBean);
        }
      }
    }
    return builder.build();
  }

  @Override
  public void handleNotification(Notification notification, Object handback) {
    if (!notification
        .getType()
        .equals(GarbageCollectionNotificationInfo.GARBAGE_COLLECTION_NOTIFICATION)) {
      return;
    }

    GarbageCollectionNotificationInfo gcInfo =
        GarbageCollectionNotificationInfo.from((CompositeData) notification.getUserData());

    long tenuredSpaceUsedBytes = 0L;
    long tenuredSpaceMaxBytes = 0L;
    for (Map.Entry<String, MemoryUsage> memoryUsageEntry :
        gcInfo.getGcInfo().getMemoryUsageAfterGc().entrySet()) {
      if (!GarbageCollectionMetricsUtils.isTenuredSpace(memoryUsageEntry.getKey())) {
        continue;
      }
      MemoryUsage space = memoryUsageEntry.getValue();
      if (space.getMax() == 0L) {
        // The collector sometimes passes us nonsense stats.
        continue;
      }
      tenuredSpaceUsedBytes = space.getUsed();
      tenuredSpaceMaxBytes = space.getMax();
      break;
    }
    if (tenuredSpaceMaxBytes == 0L) {
      return;
    }

    MemoryPressureEvent event =
        MemoryPressureEvent.newBuilder()
            .setWasManualGc(gcInfo.getGcCause().equals("System.gc()"))
            .setWasGcLockerInitiatedGc(gcInfo.getGcCause().equals("GCLocker Initiated GC"))
            .setWasFullGc(GarbageCollectionMetricsUtils.isFullGc(gcInfo))
            .setTenuredSpaceUsedBytes(tenuredSpaceUsedBytes)
            .setTenuredSpaceMaxBytes(tenuredSpaceMaxBytes)
            .setDuration(Duration.ofMillis(gcInfo.getGcInfo().getDuration()))
            .build();
    oomDetectorExecutor.execute(() -> handleOomDetectors(event));
    eventBusExecutor.execute(() -> postToEventBus(event));
  }

  private void handleOomDetectors(MemoryPressureEvent event) {
    GcThrashingDetector gcThrashingDetector = this.gcThrashingDetector.get();
    if (gcThrashingDetector != null) {
      // Invoke the GcThrashingDetector directly instead of through the EventBus. This is because
      // the point of GcThrashingDetector is to [conditionally] crash Blaze, but if we crash in a
      // EventBus subscriber that means that CrashEvent and CommandCompleteEvent posted by
      // BugReporter#handleCrash never get handled because EventBus defers recursive posts until
      // after the posting subscriber has returned, but GcThrashingDetector halts the JVM and never
      // returns.
      gcThrashingDetector.handle(event);
    }
    GcChurningDetector gcChurningDetector = this.gcChurnDetector.get();
    if (gcChurningDetector != null) {
      // Same reasoning as above for invoking GcChurningDetector directly.
      gcChurningDetector.handle(event);
    }
  }

  private void postToEventBus(MemoryPressureEvent event) {
    // A null EventBus implies memory pressure event between commands with no active EventBus.
    EventBus eventBus = this.eventBus.get();
    if (eventBus != null) {
      eventBus.post(event);
    }
  }

  void initForInvocation(
      EventBus eventBus,
      GcThrashingDetector gcThrashingDetector,
      GcChurningDetector gcChurningDetector) {
    this.eventBus.set(eventBus);
    this.gcThrashingDetector.set(gcThrashingDetector);
    this.gcChurnDetector.set(gcChurningDetector);
  }

  void targetParsingComplete(int numTopLevelTargets) {
    GcChurningDetector gcChurningDetector = gcChurnDetector.get();
    if (gcChurningDetector != null) {
      gcChurningDetector.targetParsingComplete(numTopLevelTargets);
    }
  }

  void populateStats(MemoryPressureStats.Builder memoryPressureStatsBuilder) {
    GcChurningDetector gcChurningDetector = gcChurnDetector.get();
    if (gcChurningDetector != null) {
      gcChurningDetector.populateStats(memoryPressureStatsBuilder);
    }
  }

  void reset() {
    eventBus.set(null);
    gcThrashingDetector.set(null);
    gcChurnDetector.set(null);
  }
}
