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

package com.google.devtools.build.lib.bazel.repository.cache;

import static com.google.common.truth.Truth.assertThat;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link UnreportedFreeSpace}. */
@RunWith(JUnit4.class)
public final class UnreportedFreeSpaceTest {
  private final UnreportedFreeSpace unreported = new UnreportedFreeSpace();

  @Test
  public void update_countsDeletedBytesUntilTheyAreReported() {
    unreported.update(
        /* minFreeSpace= */ 10_000,
        /* usableAtStart= */ 9_000,
        /* usable= */ 9_000,
        /* deleted= */ 1_000);

    assertThat(unreported.missing(10_000, 9_000)).isEqualTo(0);
    assertThat(unreported.missing(10_000, 8_500)).isEqualTo(500);
    assertThat(unreported.missing(10_000, 10_000)).isEqualTo(0);
    assertThat(unreported.missing(10_000, 9_000)).isEqualTo(1_000);
  }

  @Test
  public void update_countsAllDeletedBytesHoweverLittleIsFree() {
    unreported.update(
        /* minFreeSpace= */ 10_000,
        /* usableAtStart= */ 2_000,
        /* usable= */ 2_000,
        /* deleted= */ 8_000);

    assertThat(unreported.missing(10_000, 2_000)).isEqualTo(0);
  }

  @Test
  public void update_countsNoMoreThanWasDeleted() {
    // 1000 bytes were deleted while another process wrote 3000.
    unreported.update(
        /* minFreeSpace= */ 10_000,
        /* usableAtStart= */ 9_000,
        /* usable= */ 7_000,
        /* deleted= */ 1_000);

    assertThat(unreported.missing(10_000, 7_000)).isEqualTo(2_000);
  }

  @Test
  public void update_countsNothingIfTheFreeSpaceGrew() {
    // 3000 bytes were deleted and reported while another process wrote 1500.
    unreported.update(
        /* minFreeSpace= */ 10_000,
        /* usableAtStart= */ 7_000,
        /* usable= */ 8_500,
        /* deleted= */ 3_000);

    assertThat(unreported.missing(10_000, 8_500)).isEqualTo(1_500);
  }
}
