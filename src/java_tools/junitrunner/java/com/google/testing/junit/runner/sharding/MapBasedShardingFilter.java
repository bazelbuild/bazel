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

import static java.util.Objects.requireNonNull;

import java.util.Map;
import org.junit.runner.Description;
import org.junit.runner.manipulation.Filter;

/** A sharding {@link Filter} backed by a precomputed mapping from test descriptions to shards. */
final class MapBasedShardingFilter extends Filter {
  private final Map<Description, Integer> testToShardMap;
  private final int shardIndex;
  private final String description;

  MapBasedShardingFilter(
      Map<Description, Integer> testToShardMap, int shardIndex, String description) {
    if (shardIndex < 0) {
      throw new IllegalArgumentException("Invalid shardIndex: " + shardIndex);
    }
    this.testToShardMap = requireNonNull(testToShardMap);
    this.shardIndex = shardIndex;
    this.description = requireNonNull(description);
  }

  @Override
  public boolean shouldRun(Description description) {
    if (description.isSuite()) {
      return true;
    }
    Integer assignedShard = testToShardMap.get(description);
    if (assignedShard == null) {
      throw new IllegalArgumentException(
          "This filter keeps a mapping from each test description to a shard, and the given"
              + " description was not passed in when filter was constructed: "
              + description);
    }
    return assignedShard == shardIndex;
  }

  @Override
  public String describe() {
    return description;
  }
}
