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

package com.google.devtools.build.lib.runtime.commands.info;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.devtools.build.lib.skymetal.SkymetalMemory;
import com.google.devtools.build.lib.skymetal.TrackingAllocatorTestUtils;
import com.google.devtools.build.lib.util.StringUtilities;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class UsedRustHeapSizeInfoItemTest {

  @Test
  public void get_usedRustHeapSize_tracksAllocationAndFree() throws Exception {
    UsedRustHeapSizeInfoItem item = new UsedRustHeapSizeInfoItem();
    assertThat(item.getName()).isEqualTo("used-rust-heap-size");
    assertThat(item.isHidden()).isFalse();

    long baseline = SkymetalMemory.getUsedBytes();
    try (var alloc = TrackingAllocatorTestUtils.allocate(500_000)) {
      String output =
          new String(item.get(/* configurationSupplier= */ null, /* env= */ null), UTF_8);
      assertThat(output)
          .isEqualTo(StringUtilities.prettyPrintBytes(baseline + alloc.size()) + "\n");
    }
    String afterFree =
        new String(item.get(/* configurationSupplier= */ null, /* env= */ null), UTF_8);
    assertThat(afterFree).isEqualTo(StringUtilities.prettyPrintBytes(baseline) + "\n");
  }

  @Test
  public void get_usedRustHeapSizeAfterGc_tracksAllocationAndFree() throws Exception {
    UsedRustHeapSizeAfterGcInfoItem item = new UsedRustHeapSizeAfterGcInfoItem();
    assertThat(item.getName()).isEqualTo("used-rust-heap-size-after-gc");
    assertThat(item.isHidden()).isTrue();

    long baseline = SkymetalMemory.getUsedBytes();
    try (var alloc = TrackingAllocatorTestUtils.allocate(500_000)) {
      String output =
          new String(item.get(/* configurationSupplier= */ null, /* env= */ null), UTF_8);
      assertThat(output)
          .isEqualTo(StringUtilities.prettyPrintBytes(baseline + alloc.size()) + "\n");
    }
    String afterFree =
        new String(item.get(/* configurationSupplier= */ null, /* env= */ null), UTF_8);
    assertThat(afterFree).isEqualTo(StringUtilities.prettyPrintBytes(baseline) + "\n");
  }
}
