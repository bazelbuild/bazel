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

/** Detects suspension events. */
@ThreadSafe
public final class SystemDiskSpaceModule extends BlazeModule {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** Rough description of why the disk space event fired. */
  public enum Level {
    LOW("Low"),
    VERY_LOW("Very Low");

    private final String logString;

    Level(String logString) {
      this.logString = logString;
    }

    public String logString() {
      return logString;
    }

    /**
     * These constants are mapped to enum in
     * third_party/bazel/src/main/native/darwin/system_disk_space_monitor_jni.cc.
     */
    static Level fromInt(int number) {
      return switch (number) {
        case 0 -> LOW;
        case 1 -> VERY_LOW;
        default -> throw new IllegalStateException("Unknown disk space level: " + number);
      };
    }
  }

  /** Disk space statistics collected during a command. */
  public record Stats(int lowCount, int veryLowCount) {
    public static final Stats EMPTY = new Stats(0, 0);

    public int totalCount() {
      return lowCount + veryLowCount;
    }
  }

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int lowCount;

  @GuardedBy("this")
  private int veryLowCount;

  static void registerDiskSpaceJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerDiskSpaceNative(callback);
    }
  }

  private static native void registerDiskSpaceNative(IntConsumer callback);

  @Override
  public void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    registerDiskSpaceJni(this::diskSpaceCallback);
  }

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    lowCount = 0;
    veryLowCount = 0;
    monitoringActive = true;
  }

  @Override
  public synchronized void afterCommand() {
    monitoringActive = false;
  }

  public synchronized Stats stats() {
    return new Stats(lowCount, veryLowCount);
  }

  @VisibleForTesting
  public synchronized void diskSpaceCallback(int value) {
    Level level = Level.fromInt(value);
    logger.atInfo().log("SystemDiskSpaceEvent: %s", level.logString());
    if (monitoringActive) {
      switch (level) {
        case LOW -> lowCount++;
        case VERY_LOW -> veryLowCount++;
      }
    }
  }
}
