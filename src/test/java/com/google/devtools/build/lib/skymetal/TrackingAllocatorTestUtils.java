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

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicBoolean;

/** Test utilities for allocating live Rust heap memory through {@code TrackingAllocator}. */
public final class TrackingAllocatorTestUtils {

  /**
   * A live Rust heap allocation made through {@code TrackingAllocator}; close (e.g., via
   * try-with-resources) to free it.
   */
  public static final class Allocation implements AutoCloseable {
    private final MemorySegment pointer;
    private final long size;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private Allocation(MemorySegment pointer, long size) {
      this.pointer = pointer;
      this.size = size;
    }

    public long size() {
      return size;
    }

    @Override
    public void close() {
      if (closed.compareAndSet(false, true)) {
        Native.free(pointer, size);
      }
    }
  }

  /** Allocates {@code size} bytes through the Rust global allocator. */
  public static Allocation allocate(long size) {
    if (size <= 0) {
      throw new IllegalArgumentException("size must be positive: " + size);
    }
    MemorySegment pointer = Native.alloc(size);
    if (pointer.equals(MemorySegment.NULL)) {
      throw new IllegalStateException("Rust test allocation failed for size " + size);
    }
    return new Allocation(pointer, size);
  }

  private static final class Native {
    private static final MethodHandle ALLOC =
        SkymetalBridge.downcallHandle(
            "bazel_tracking_allocator_test_alloc", FunctionDescriptor.of(ADDRESS, JAVA_LONG));

    private static final MethodHandle FREE =
        SkymetalBridge.downcallHandle(
            "bazel_tracking_allocator_test_free", FunctionDescriptor.ofVoid(ADDRESS, JAVA_LONG));

    static MemorySegment alloc(long size) {
      try {
        return (MemorySegment) ALLOC.invokeExact(size);
      } catch (Throwable t) {
        throw new AssertionError(t);
      }
    }

    static void free(MemorySegment pointer, long size) {
      try {
        FREE.invokeExact(pointer, size);
      } catch (Throwable t) {
        throw new AssertionError(t);
      }
    }

    private Native() {}
  }

  private TrackingAllocatorTestUtils() {}
}
