// Copyright 2022 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkArgument;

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

/** Detects cpu speed events. */
@ThreadSafe
public final class SystemCPUSpeedModule extends BlazeModule {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** CPU speed statistics collected during a command. */
  public record Stats(int eventCount, int highestSpeed, int lowestSpeed) {
    public static final Stats EMPTY = new Stats(0, Integer.MIN_VALUE, Integer.MAX_VALUE);
  }

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int eventCount;

  @GuardedBy("this")
  private int highestSpeed = Integer.MIN_VALUE;

  @GuardedBy("this")
  private int lowestSpeed = Integer.MAX_VALUE;

  static void registerCPUSpeedJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerCPUSpeedNative(callback);
    }
  }

  private static native void registerCPUSpeedNative(IntConsumer callback);

  static int cpuSpeed() {
    return IS_DARWIN ? cpuSpeedNative() : -1;
  }

  private static native int cpuSpeedNative();

  @Override
  public synchronized void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    registerCPUSpeedJni(this::cpuSpeedCallback);
  }

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    startCommand(cpuSpeed());
  }

  @VisibleForTesting
  public synchronized void startCommand(int startingSpeed) {
    eventCount = 0;
    highestSpeed = Integer.MIN_VALUE;
    lowestSpeed = Integer.MAX_VALUE;
    monitoringActive = true;
    if (startingSpeed < 100) {
      cpuSpeedCallback(startingSpeed);
    }
  }

  @Override
  public synchronized void afterCommand() {
    monitoringActive = false;
  }

  public synchronized Stats stats() {
    return new Stats(eventCount, highestSpeed, lowestSpeed);
  }

  @VisibleForTesting
  public synchronized void cpuSpeedCallback(int speed) {
    if (speed == -1) {
      // Speeds of -1 imply an error occurred in our speed gathering code.
      // It is expected that lower level code has logged the error, so we are just going to ignore.
      return;
    }
    checkArgument(speed > 0 && speed <= 100);
    logger.atInfo().log("SystemCPUSpeedEvent: %d", speed);
    if (monitoringActive) {
      if (highestSpeed >= lowestSpeed || speed < 100) {
        // We don't want to record an initial value as being an anomaly unless the cpuSpeed
        // starts off at less than 100.
        eventCount++;
      }
      if (speed > highestSpeed) {
        highestSpeed = speed;
      }
      if (speed < lowestSpeed) {
        lowestSpeed = speed;
      }
    }
  }
}
