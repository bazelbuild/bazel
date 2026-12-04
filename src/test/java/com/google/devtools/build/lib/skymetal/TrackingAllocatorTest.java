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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link TrackingAllocator}. */
@RunWith(JUnit4.class)
public final class TrackingAllocatorTest {

  @Test
  public void getAllocatedBytes_afterAllocAndFree_tracksExactDelta() {
    long baseline = TrackingAllocator.getAllocatedBytes();
    assertThat(baseline).isAtLeast(0L);
    try (var first = TrackingAllocatorTestUtils.allocate(65_536)) {
      assertThat(first.size()).isEqualTo(65_536L);
      assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline + 65_536L);
      try (var second = TrackingAllocatorTestUtils.allocate(16_384)) {
        assertThat(second.size()).isEqualTo(16_384L);
        assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline + 65_536L + 16_384L);
      }
      assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline + 65_536L);
    }
    assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline);
  }

  @Test
  public void close_calledTwice_freesOnce() {
    long baseline = TrackingAllocator.getAllocatedBytes();
    try (var allocation = TrackingAllocatorTestUtils.allocate(4096)) {
      assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline + 4096L);
      allocation.close();
      assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline);
    }
    assertThat(TrackingAllocator.getAllocatedBytes()).isEqualTo(baseline);
  }

  @Test
  public void allocate_nonPositiveSize_throwsIllegalArgumentException() {
    assertThrows(IllegalArgumentException.class, () -> TrackingAllocatorTestUtils.allocate(0));
    assertThrows(IllegalArgumentException.class, () -> TrackingAllocatorTestUtils.allocate(-1));
  }
}
