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
public final class SystemSuspensionModule extends BlazeModule {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  /** The possible reasons a system could be suspended. */
  public enum Reason {
    SIGTSTP("Signal SIGTSTP"),
    SIGCONT("Signal SIGCONT"),
    SLEEP("Computer put to sleep"),
    WAKE("Computer woken up");

    private final String logString;

    Reason(String logString) {
      this.logString = logString;
    }

    public String logString() {
      return logString;
    }

    /**
     * These constants are mapped to enum in
     * third_party/bazel/src/main/native/darwin/system_suspension_monitor_jni.cc.
     */
    static Reason fromInt(int number) {
      return switch (number) {
        case 0 -> SIGTSTP;
        case 1 -> SIGCONT;
        case 2 -> SLEEP;
        case 3 -> WAKE;
        default -> throw new IllegalStateException("Unknown suspension reason: " + number);
      };
    }
  }

  @GuardedBy("this")
  private boolean monitoringActive;

  @GuardedBy("this")
  private int suspensionEventCount;

  static void registerSuspensionJni(IntConsumer callback) {
    if (IS_DARWIN) {
      registerSuspensionNative(callback);
    }
  }

  private static native void registerSuspensionNative(IntConsumer callback);

  @Override
  public void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    registerSuspensionJni(this::suspendCallback);
  }

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    suspensionEventCount = 0;
    monitoringActive = true;
  }

  @Override
  public synchronized void afterCommand() {
    monitoringActive = false;
  }

  public synchronized int suspensionEventCount() {
    return suspensionEventCount;
  }

  /** Callback method called from JNI whenever a suspension event occurs. */
  @VisibleForTesting
  public synchronized void suspendCallback(int reason) {
    Reason parsedReason = Reason.fromInt(reason);
    logger.atInfo().log("SystemSuspensionEvent: %s", parsedReason.logString());
    if (monitoringActive) {
      suspensionEventCount++;
    }
  }
}
