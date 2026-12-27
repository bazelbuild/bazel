// Copyright 2025 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.server;

import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.concurrent.PooledInterner;
import com.google.devtools.build.lib.profiler.GoogleAutoProfilerUtils;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringUtilities;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.invoke.MethodHandle;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryMXBean;
import java.lang.management.MemoryUsage;
import java.time.Duration;
import javax.annotation.Nullable;

/**
 * An {@link IdleTask} to run the garbage collector, shrink interner pools and return free native
 * memory to the OS.
 */
public final class GcAndInternerShrinkingIdleTask implements IdleTask {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  // Calls int malloc_trim(size_t pad), which is only available with glibc. The lookup takes a few
  // milliseconds, so it only happens when the task first runs.
  private static final class MallocTrim {
    @Nullable private static final MethodHandle HANDLE;

    static {
      MethodHandle handle = null;
      if (OS.getCurrent() == OS.LINUX && MallocTrim.class.getModule().isNativeAccessEnabled()) {
        Linker linker = Linker.nativeLinker();
        handle =
            linker
                .defaultLookup()
                .find("malloc_trim")
                .map(
                    symbol ->
                        linker.downcallHandle(symbol, FunctionDescriptor.of(JAVA_INT, JAVA_LONG)))
                .orElse(null);
      }
      HANDLE = handle;
    }

    static void runUnlessInterrupted() {
      // A command may have arrived during the lookup.
      if (HANDLE == null || Thread.currentThread().isInterrupted()) {
        return;
      }
      try (var p = GoogleAutoProfilerUtils.logged("Idle native heap trimming")) {
        int unused = (int) HANDLE.invokeExact(0L);
      } catch (Throwable t) {
        throw new AssertionError(t);
      }
    }
  }

  private final boolean stateKeptAfterBuild;

  public GcAndInternerShrinkingIdleTask(boolean stateKeptAfterBuild) {
    this.stateKeptAfterBuild = stateKeptAfterBuild;
  }

  @Override
  public String displayName() {
    return "GC and interner shrinking";
  }

  @Override
  public Duration delay() {
    // If state was kept after the build, wait for a few seconds before triggering GC, to
    // avoid unnecessarily slowing down an immediately following incremental build.
    return stateKeptAfterBuild ? Duration.ofSeconds(10) : Duration.ZERO;
  }

  @Override
  public void run() {
    MemoryMXBean memBean = ManagementFactory.getMemoryMXBean();
    MemoryUsage before = memBean.getHeapMemoryUsage();
    try (var p = GoogleAutoProfilerUtils.logged("Idle GC")) {
      System.gc();
    }
    // Shrinking interner pools can take multiple seconds for large builds, and is maximally
    // effective for builds that don't keep state. Avoid running it if state was kept, or if the
    // cleanup was interrupted in any case.
    if (!Thread.currentThread().isInterrupted() && !stateKeptAfterBuild) {
      try (var p = GoogleAutoProfilerUtils.logged("Idle interner shrinking")) {
        PooledInterner.shrinkAll();
      }
    }
    // glibc only returns memory freed by malloc to the OS when it is at the end of an arena. A
    // command that arrives during the native call waits for it to return.
    if (!Thread.currentThread().isInterrupted()) {
      MallocTrim.runUnlessInterrupted();
    }
    MemoryUsage after = memBean.getHeapMemoryUsage();

    logger.atInfo().log(
        "[Idle GC] used: %s -> %s, committed: %s -> %s",
        StringUtilities.prettyPrintBytes(before.getUsed()),
        StringUtilities.prettyPrintBytes(after.getUsed()),
        StringUtilities.prettyPrintBytes(before.getCommitted()),
        StringUtilities.prettyPrintBytes(after.getCommitted()));
  }
}
