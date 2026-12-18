// Copyright 2026 The Bazel Authors. All Rights Reserved.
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

package com.google.testing.junit.runner.sharding;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableMap;
import org.junit.Test;
import org.junit.runner.Description;

/** Tests for {@link MapBasedShardingFilter}. */
public final class MapBasedShardingFilterTest {

  private static final Description TEST_A =
      Description.createTestDescription(MapBasedShardingFilterTest.class, "testA");
  private static final Description TEST_B =
      Description.createTestDescription(MapBasedShardingFilterTest.class, "testB");
  private static final Description UNKNOWN_TEST =
      Description.createTestDescription(MapBasedShardingFilterTest.class, "unknown");

  @Test
  public void shouldRun_matchesAssignedShard() {
    ImmutableMap<Description, Integer> mapping = ImmutableMap.of(TEST_A, 0, TEST_B, 1);

    MapBasedShardingFilter shard0 = new MapBasedShardingFilter(mapping, 0, "custom filter");
    assertThat(shard0.shouldRun(TEST_A)).isTrue();
    assertThat(shard0.shouldRun(TEST_B)).isFalse();

    MapBasedShardingFilter shard1 = new MapBasedShardingFilter(mapping, 1, "custom filter");
    assertThat(shard1.shouldRun(TEST_A)).isFalse();
    assertThat(shard1.shouldRun(TEST_B)).isTrue();
  }

  @Test
  public void shouldRun_suiteReturnsTrue() {
    Description suite = Description.createSuiteDescription("suite");
    suite.addChild(TEST_A);
    MapBasedShardingFilter filter =
        new MapBasedShardingFilter(ImmutableMap.of(TEST_A, 0), 1, "custom filter");

    assertThat(filter.shouldRun(suite)).isTrue();
  }

  @Test
  public void shouldRun_unknownDescriptionThrows() {
    MapBasedShardingFilter filter =
        new MapBasedShardingFilter(ImmutableMap.of(TEST_A, 0), 0, "custom filter");

    assertThrows(IllegalArgumentException.class, () -> filter.shouldRun(UNKNOWN_TEST));
  }

  @Test
  public void describe_returnsConfiguredDescription() {
    MapBasedShardingFilter filter =
        new MapBasedShardingFilter(ImmutableMap.of(), 0, "custom sharding filter");

    assertThat(filter.describe()).isEqualTo("custom sharding filter");
  }

  @Test
  public void constructor_invalidArgumentsThrow() {
    assertThrows(
        IllegalArgumentException.class,
        () -> new MapBasedShardingFilter(ImmutableMap.of(), -1, "custom filter"));
    assertThrows(
        NullPointerException.class, () -> new MapBasedShardingFilter(null, 0, "custom filter"));
    assertThrows(
        NullPointerException.class, () -> new MapBasedShardingFilter(ImmutableMap.of(), 0, null));
  }
}
