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

import static com.google.common.base.Preconditions.checkArgument;

import com.google.devtools.build.lib.unsafe.StringUnsafe;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/** Installs the native Rust panic handler. */
public final class SkymetalPanicHandler {

  private static final MethodHandle INSTALL =
      SkymetalBridge.downcallHandle(
          "bazel_panic_handler_install",
          FunctionDescriptor.ofVoid(
              ValueLayout.ADDRESS,
              ValueLayout.JAVA_LONG,
              ValueLayout.ADDRESS,
              ValueLayout.JAVA_LONG));

  /**
   * Configures server-lifetime crash file paths and installs the fatal Rust panic hook.
   *
   * <p>Must be called at most once per process; subsequent calls trigger a fatal Rust panic.
   */
  public static void install(String abruptExitCodeFilePath, String failureDetailFilePath) {
    checkArgument(!abruptExitCodeFilePath.isEmpty(), "abruptExitCodeFilePath must not be empty");
    checkArgument(!failureDetailFilePath.isEmpty(), "failureDetailFilePath must not be empty");
    byte[] exitBytes = StringUnsafe.getInternalStringBytes(abruptExitCodeFilePath);
    byte[] failureDetailBytes = StringUnsafe.getInternalStringBytes(failureDetailFilePath);
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment exitPathSegment = arena.allocateFrom(ValueLayout.JAVA_BYTE, exitBytes);
      MemorySegment failureDetailPathSegment =
          arena.allocateFrom(ValueLayout.JAVA_BYTE, failureDetailBytes);
      try {
        INSTALL.invokeExact(
            exitPathSegment,
            (long) exitBytes.length,
            failureDetailPathSegment,
            (long) failureDetailBytes.length);
      } catch (Throwable t) {
        throw new AssertionError(t);
      }
    }
  }

  private SkymetalPanicHandler() {}
}
