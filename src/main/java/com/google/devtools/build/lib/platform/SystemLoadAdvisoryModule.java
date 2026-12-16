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

/** Detects load advisory events. */
@ThreadSafe
public final class SystemLoadAdvisoryModule extends BlazeModule {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** System load advisory statistics collected during a command. */
  public record Stats(int eventCount, int highestAdvisory, int lowestAdvisory) {
    public static final Stats EMPTY = new Stats(0, Integer.MIN_VALUE, Integer.MAX_VALUE);
  }

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int eventCount;

  @GuardedBy("this")
  private int highestAdvisory = Integer.MIN_VALUE;

  @GuardedBy("this")
  private int lowestAdvisory = Integer.MAX_VALUE;

  static void registerLoadAdvisoryJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerLoadAdvisoryNative(callback);
    }
  }

  private static native void registerLoadAdvisoryNative(IntConsumer callback);

  static int systemLoadAdvisory() {
    return IS_DARWIN ? systemLoadAdvisoryNative() : 0;
  }

  private static native int systemLoadAdvisoryNative();

  @Override
  public synchronized void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    registerLoadAdvisoryJni(this::systemLoadAdvisoryCallback);
  }

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    startCommand(systemLoadAdvisory());
  }

  @VisibleForTesting
  public synchronized void startCommand(int initialLoadAdvisory) {
    eventCount = 0;
    highestAdvisory = Integer.MIN_VALUE;
    lowestAdvisory = Integer.MAX_VALUE;
    monitoringActive = true;
    reportSystemLoadAdvisoryEvent(true, initialLoadAdvisory);
  }

  @Override
  public synchronized void afterCommand() {
    monitoringActive = false;
  }

  public synchronized Stats stats() {
    return new Stats(eventCount, highestAdvisory, lowestAdvisory);
  }

  /**
   * Callback that is called from the native system load advisory monitoring code.
   *
   * @param value - 0-100
   *     <p>Intermediate values are platform dependent.
   *     <p>For macOS the system advisory states map to:
   *     <ul>
   *       <li>0 - kIOSystemLoadAdvisoryLevelGreat
   *       <li>25 - kIOSystemLoadAdvisoryLevelOK
   *       <li>75 - kIOSystemLoadAdvisoryLevelBad
   *     </ul>
   */
  @VisibleForTesting
  public synchronized void systemLoadAdvisoryCallback(int value) {
    reportSystemLoadAdvisoryEvent(false, value);
  }

  private String macOSSystemLoadAdvisoryDescription(int value) {
    return switch (value) {
      case 0 -> "Great";
      case 25 -> "OK";
      case 75 -> "Bad";
      default -> "Unknown System Load Advisory Value: " + value;
    };
  }

  private synchronized void reportSystemLoadAdvisoryEvent(boolean isInitialValue, int value) {
    String osDescription = "Unknown";
    if (OS.getCurrent() == OS.DARWIN) {
      osDescription = macOSSystemLoadAdvisoryDescription(value);
    }
    String logString = String.format("SystemLoadAdvisoryEvent: %d (%s)", value, osDescription);

    if (value < 0 || value > 100) {
      // values outside this range are not expected.
      logger.atSevere().log("%s", logString);
    } else if (value > 50) {
      // 50 arbitrarily chosen as point where user is likely to be more concerned.
      logger.atWarning().log("%s", logString);
    } else if (!isInitialValue || value > 25) {
      // Don't spam the logs if we have a Great or OK value at startup.
      logger.atInfo().log("%s", logString);
    }

    if (monitoringActive) {
      if (highestAdvisory >= lowestAdvisory || value != 0) {
        // We don't want to record an initial value as being an anomaly unless the
        // systemLoadAdvisory starts off at a non-nominal level.
        eventCount++;
      }
      if (value > highestAdvisory) {
        highestAdvisory = value;
      }
      if (value < lowestAdvisory) {
        lowestAdvisory = value;
      }
    }
  }
}
