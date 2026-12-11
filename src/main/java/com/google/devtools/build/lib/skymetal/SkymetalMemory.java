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

package com.google.devtools.build.lib.skymetal;

import static java.util.Objects.requireNonNull;

import java.lang.management.ManagementFactory;
import java.lang.management.MemoryMXBean;

/**
 * Central coordinator for native Skymetal (Rust) memory accounting and post-GC reclamation.
 *
 * <p>Blaze's profiler, metrics, info, and idle-GC subsystems depend only on this class rather than
 * {@link TrackingAllocator} or individual native-backed subsystems directly.
 */
public final class SkymetalMemory {

  /**
   * Returns the number of bytes currently allocated through the Rust global allocator across all
   * threads, as an unsynchronized snapshot. The returned value is always non-negative.
   */
  public static long getUsedBytes() {
    return TrackingAllocator.getAllocatedBytes();
  }

  /**
   * Reclaims native Skymetal memory immediately; intended to be called from a JVM GC notification
   * callback.
   *
   * <p>Unlike {@link #reclaimAfterExplicitGc(MemoryMXBean)}, this is safe to call on the JVM's GC
   * notification thread while commands are active: it only performs bounded, non-blocking cleanup
   * and never invokes {@code gc()}.
   */
  public static void reclaimOnGcNotification() {
    // TODO: b/587713227 - Reclaim native Skymetal memory once native-backed subsystems land.
  }

  /**
   * Reclaims native Skymetal memory immediately after an explicit JVM GC at a quiescent point,
   * using the default {@link MemoryMXBean}.
   *
   * @see #reclaimAfterExplicitGc(MemoryMXBean)
   */
  public static void reclaimAfterExplicitGc() {
    reclaimAfterExplicitGc(ManagementFactory.getMemoryMXBean());
  }

  /**
   * Reclaims native Skymetal memory immediately after an explicit JVM GC ({@link MemoryMXBean#gc()}
   * or {@link System#gc()}); intended to be called on a regular thread at a quiescent point (such
   * as build finish, idle GC, or {@code bazel info *-after-gc}).
   *
   * <p>Unlike {@link #reclaimOnGcNotification()}, this must not be called from a JVM GC
   * notification callback: it may perform full blocking cleanup and compaction, and may invoke a
   * follow-up {@link MemoryMXBean#gc()} on {@code memoryBean} if native reclamation releases Java
   * objects kept alive by native structures.
   */
  public static void reclaimAfterExplicitGc(MemoryMXBean memoryBean) {
    requireNonNull(memoryBean, "memoryBean");
    // TODO: b/587713227 - Reclaim native Skymetal memory once native-backed subsystems land.
  }

  private SkymetalMemory() {}
}
