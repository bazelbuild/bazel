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

package com.google.devtools.build.lib.platform;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.util.OS;
import com.google.errorprone.annotations.ThreadSafe;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import java.util.function.IntConsumer;

/** A singleton that is the java side interface for dealing with memory pressure events. */
@ThreadSafe
public final class SystemMemoryPressureMonitor {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** Memory pressure statistics collected during a command. */
  public record Stats(int normalCount, int warningCount, int criticalCount) {
    public static final Stats EMPTY = new Stats(0, 0, 0);
  }

  private static final SystemMemoryPressureMonitor singleton = new SystemMemoryPressureMonitor();

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int normalCount;

  @GuardedBy("this")
  private int warningCount;

  @GuardedBy("this")
  private int criticalCount;

  public static SystemMemoryPressureMonitor getInstance() {
    return singleton;
  }

  private SystemMemoryPressureMonitor() {
    registerMemoryPressureJni(this::memoryPressureCallback);
  }

  static void registerMemoryPressureJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerMemoryPressureNative(callback);
    }
  }

  private static native void registerMemoryPressureNative(IntConsumer callback);

  static int systemMemoryPressure() {
    return IS_DARWIN ? systemMemoryPressureNative() : 0;
  }

  private static native int systemMemoryPressureNative();

  /** The possible memory pressure levels. */
  public enum Level {
    NORMAL("Normal"),
    WARNING("Warning"),
    CRITICAL("Critical");

    private final String logString;

    Level(String logString) {
      this.logString = logString;
    }

    public String logString() {
      return logString;
    }

    /**
     * These constants are mapped to enum in
     * third_party/bazel/src/main/native/darwin/system_memory_pressure_jni.cc.
     */
    static Level fromInt(int number) {
      return switch (number) {
        case 0 -> NORMAL;
        case 1 -> WARNING;
        case 2 -> CRITICAL;
        default -> throw new IllegalStateException("Unknown memory pressure level: " + number);
      };
    }
  }

  /** Return current memory pressure */
  public Level level() {
    return Level.fromInt(systemMemoryPressure());
  }

  public synchronized void startCommand() {
    startCommand(systemMemoryPressure());
  }

  @VisibleForTesting
  public synchronized void startCommand(int pressure) {
    normalCount = 0;
    warningCount = 0;
    criticalCount = 0;
    monitoringActive = true;
    if (Level.fromInt(pressure) != Level.NORMAL) {
      memoryPressureCallback(pressure);
    }
  }

  public synchronized void stopCommand() {
    monitoringActive = false;
  }

  public synchronized Stats stats() {
    return new Stats(normalCount, warningCount, criticalCount);
  }

  @VisibleForTesting
  public synchronized void memoryPressureCallback(int value) {
    Level level = Level.fromInt(value);
    logger.atInfo().log("SystemMemoryPressureEvent: %s", level.logString());
    if (monitoringActive) {
      switch (level) {
        case NORMAL -> normalCount++;
        case WARNING -> warningCount++;
        case CRITICAL -> criticalCount++;
      }
    }
  }
}
