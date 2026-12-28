// Copyright 2019 The Bazel Authors. All rights reserved.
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
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.WorkspaceBuilder;
import com.google.devtools.build.lib.util.OS;
import com.google.errorprone.annotations.ThreadSafe;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import java.util.function.IntConsumer;

/** Detects suspension events. */
@ThreadSafe
public final class SystemThermalModule extends BlazeModule {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** Thermal statistics collected during a command. */
  public record Stats(int eventCount, int highestLoad, int lowestLoad) {
    public static final Stats EMPTY = new Stats(0, Integer.MIN_VALUE, Integer.MAX_VALUE);
  }

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int eventCount;

  @GuardedBy("this")
  private int highestLoad = Integer.MIN_VALUE;

  @GuardedBy("this")
  private int lowestLoad = Integer.MAX_VALUE;

  static void registerThermalJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerThermalNative(callback);
    }
  }

  private static native void registerThermalNative(IntConsumer callback);

  static int thermalLoad() {
    return IS_DARWIN ? thermalLoadNative() : 0;
  }

  private static native int thermalLoadNative();

  @Override
  public synchronized void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    registerThermalJni(this::thermalCallback);
  }

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    startCommand(thermalLoad());
  }

  @VisibleForTesting
  public synchronized void startCommand(int initialThermalLoad) {
    eventCount = 0;
    highestLoad = Integer.MIN_VALUE;
    lowestLoad = Integer.MAX_VALUE;
    monitoringActive = true;
    reportThermalEvent(true, initialThermalLoad);
  }

  @Override
  public synchronized void afterCommand() {
    monitoringActive = false;
  }

  public synchronized Stats stats() {
    return new Stats(eventCount, highestLoad, lowestLoad);
  }

  /**
   * Callback that is called from the native thermal monitoring code. Made @VisibleForTesting
   * because it is expected to be called only from JNI callbacks which are difficult to mock.
   *
   * @param value - 0-100 where 0 is no thermal issues to 100 which is worst case.
   *     <p>Intermediate values are platform dependent.
   *     <p>For macOS the thermal states map to:
   *     <ul>
   *       <li>0 - kOSThermalPressureLevelNominal
   *       <li>33 - kOSThermalPressureLevelModerate (Expect CPU performance > 50%)
   *       <li>50 - kOSThermalPressureLevelHeavy (Expect CPU performance < 50%)
   *       <li>90 - kOSThermalPressureLevelTrapping (Expect machine is about to die).
   *       <li>100 - kOSThermalPressureLevelSleeping (Machine is going to sleep to lower heat).
   *     </ul>
   */
  @VisibleForTesting
  public synchronized void thermalCallback(int value) {
    reportThermalEvent(false, value);
  }

  private String macOSThermalDescription(int value) {
    return switch (value) {
      case 0 -> "Nominal";
      case 33 -> "Moderate";
      case 50 -> "Heavy";
      case 90 -> "Trapping";
      case 100 -> "Sleeping";
      default -> "Unknown";
    };
  }

  private synchronized void reportThermalEvent(boolean isInitialValue, int value) {
    String osDescription = "Unknown";
    if (OS.getCurrent() == OS.DARWIN) {
      osDescription = macOSThermalDescription(value);
    }
    String logString = String.format("SystemThermalEvent: %d (%s)", value, osDescription);

    if (value < 0 || value > 100) {
      // values outside this range are not expected.
      logger.atSevere().log("%s", logString);
    } else if (value > 50) {
      // 50 arbitrarily chosen as point where user is likely to be more concerned.
      logger.atWarning().log("%s", logString);
    } else if (!isInitialValue || value != 0) {
      // Don't spam the logs if we have a nominal value at startup.
      logger.atInfo().log("%s", logString);
    }

    if (monitoringActive) {
      if (highestLoad >= lowestLoad || value != 0) {
        // We don't want to record an initial value as being an anomaly unless the thermalLoad
        // starts off at a non-nominal level.
        eventCount++;
      }
      if (value > highestLoad) {
        highestLoad = value;
      }
      if (value < lowestLoad) {
        lowestLoad = value;
      }
    }
  }
}
