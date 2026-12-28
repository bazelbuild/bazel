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

import static com.google.devtools.build.lib.util.StringEncoding.platformToInternal;
import static java.nio.charset.StandardCharsets.UTF_8;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Subprocess helper for {@link SkymetalPanicHandlerTest} that installs the panic handler and
 * triggers a Rust panic.
 *
 * <p>Usage: {@code PanicHandlerTestHelper <mode> <abrupt_exit_code_file> <failure_detail_file>}
 *
 * <p>Supported modes:
 *
 * <ul>
 *   <li>{@code normal}: triggers a panic inside a normal FFM downcall.
 *   <li>{@code critical}: triggers a panic inside a {@link Linker.Option#critical} FFM downcall.
 * </ul>
 */
public final class PanicHandlerTestHelper {

  private static final MethodHandle TRIGGER =
      SkymetalBridge.downcallHandle(
          "bazel_panic_test_helper_trigger",
          FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

  private static final MethodHandle TRIGGER_CRITICAL =
      SkymetalBridge.downcallHandle(
          "bazel_panic_test_helper_trigger",
          FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
          Linker.Option.critical(true));

  public static void main(String[] args) {
    String mode = args[0];
    String exitFile = platformToInternal(args[1]);
    String failureDetailFile = platformToInternal(args[2]);

    SkymetalPanicHandler.install(exitFile, failureDetailFile);
    switch (mode) {
      case "normal" -> triggerNormal("normal downcall invariant violated");
      case "critical" -> triggerCritical("critical downcall invariant violated");
      default -> throw new IllegalArgumentException("Unknown mode: " + mode);
    }
  }

  private static void triggerNormal(String message) {
    byte[] bytes = message.getBytes(UTF_8);
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment seg = arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes);
      TRIGGER.invokeExact(seg, (long) bytes.length);
    } catch (Throwable t) {
      throw new AssertionError(t);
    }
  }

  private static void triggerCritical(String message) {
    byte[] bytes = message.getBytes(UTF_8);
    try (Arena arena = Arena.ofConfined()) {
      MemorySegment seg = arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes);
      TRIGGER_CRITICAL.invokeExact(seg, (long) bytes.length);
    } catch (Throwable t) {
      throw new AssertionError(t);
    }
  }

  private PanicHandlerTestHelper() {}
}
