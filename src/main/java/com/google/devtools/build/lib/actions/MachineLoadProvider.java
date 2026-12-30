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
package com.google.devtools.build.lib.actions;

import com.google.common.annotations.VisibleForTesting;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.unix.ProcMeminfoParser;
import com.google.devtools.build.lib.util.OS;
import com.sun.management.OperatingSystemMXBean;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.util.function.DoubleSupplier;

/** A provider that collects the load of a machine for the resource manager. */
public class MachineLoadProvider {

  // Operating system bean used to collect statistic about CPU load of system.
  private static final OperatingSystemMXBean osBean =
      (OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

  private static class Singleton {
    static final MachineLoadProvider instance = new MachineLoadProvider();
  }

  /** Returns singleton instance of the machine load provider. */
  public static MachineLoadProvider instance() {
    return Singleton.instance;
  }

  private final DoubleSupplier cpuLoad;
  private final Clock clock;
  private long lastSampleNanos;
  // CPU time used by the machine, and how long that was measured, since the previous
  // getCurrentCpuUsage().
  private double usedCpuNanos;
  private long measuredNanos;

  private MachineLoadProvider() {
    this(osBean::getCpuLoad, BlazeClock.instance());
  }

  @VisibleForTesting
  MachineLoadProvider(DoubleSupplier cpuLoad, Clock clock) {
    this.cpuLoad = cpuLoad;
    this.clock = clock;
    this.lastSampleNanos = clock.nanoTime();
  }

  /**
   * Returns the average number of CPUs in use on the machine since the previous call of this
   * method, or a negative value if it is not available.
   */
  public synchronized double getCurrentCpuUsage() {
    sampleCpuUsage();
    double usage = measuredNanos > 0 ? usedCpuNanos / measuredNanos : -1;
    usedCpuNanos = 0;
    measuredNanos = 0;
    return usage;
  }

  /**
   * Returns the average number of CPUs in use on the machine since the previous sample, or 0 if it
   * is not available.
   *
   * <p>The JDK averages the load since the previous call by anyone in the process, so nothing else
   * may call {@link OperatingSystemMXBean#getCpuLoad}.
   */
  public synchronized double sampleCpuUsage() {
    long now = clock.nanoTime();
    long elapsedNanos = now - lastSampleNanos;
    lastSampleNanos = now;
    double load;
    try {
      load = cpuLoad.getAsDouble();
    } catch (NullPointerException unused) {
      // A race in the JDK on Linux, see https://github.com/bazelbuild/bazel/issues/24519.
      return 0;
    }
    // The load is negative when unknown, and sometimes NaN on macOS.
    if (!(load >= 0)) {
      return 0;
    }
    double usage = load * Runtime.getRuntime().availableProcessors();
    usedCpuNanos += usage * elapsedNanos;
    measuredNanos += elapsedNanos;
    return usage;
  }

  /** Returns current memory usage of the machine in MB. */
  public double getCurrentMemoryUsageMb() {
    long systemMemoryUsageMb = -1;
    if (OS.getCurrent() == OS.LINUX) {
      // On Linux we get a better estimate by using /proc/meminfo. See
      // https://www.linuxatemyram.com/ for more info on buffer caches.
      try {
        ProcMeminfoParser procMeminfoParser = new ProcMeminfoParser("/proc/meminfo");
        systemMemoryUsageMb =
            (procMeminfoParser.getTotalKb() - procMeminfoParser.getFreeRamKb()) / 1024;
      } catch (IOException e) {
        // Silently ignore and fallback.
      }
    }
    if (systemMemoryUsageMb < 0) {
      // In case we aren't running on Linux or reading /proc/meminfo failed, fall back to
      // the OS bean.
      systemMemoryUsageMb =
          (osBean.getTotalMemorySize() - osBean.getFreeMemorySize()) / (1024 * 1024);
    }
    return systemMemoryUsageMb;
  }
}
