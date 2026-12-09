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

package com.google.devtools.build.lib.platform;

import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.util.OS;

/** Reports how much physical memory macOS considers in use. */
public final class SystemMemoryUsage {
  private static final boolean IS_DARWIN = OS.getCurrent() == OS.DARWIN;

  static {
    JniLoader.loadJni();
  }

  private SystemMemoryUsage() {}

  /**
   * Returns the bytes of physical memory in use, counted like Activity Monitor's "Memory Used":
   * app memory, wired memory and compressed memory.
   *
   * <p>Unlike {@code OperatingSystemMXBean.getFreeMemorySize()}, this doesn't count cached files
   * and purgeable memory as used, which macOS keeps in inactive and speculative pages and reclaims
   * on demand.
   *
   * @return the bytes in use, or -1 when not running on macOS or the kernel doesn't answer
   */
  public static long usedMemoryBytes() {
    return IS_DARWIN ? usedMemoryBytesNative() : -1;
  }

  private static native long usedMemoryBytesNative();
}
