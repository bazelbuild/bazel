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

package com.google.devtools.build.lib.collect.compacthashset;

import static com.google.common.truth.Truth.assertThat;

import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class CompactHashSetTest {
  @Test
  public void clearSparseSetAfterRemoval() {
    var set = CompactHashSet.<String>createWithExpectedSize(128);
    // The first three strings share a hash. Removal moves the last entry into the vacated slot.
    var keys = List.of("AaAa", "AaBB", "BBAa", "other");
    set.addAll(keys);
    assertThat(set.remove("AaBB")).isTrue();

    set.clear();

    for (var key : keys) {
      assertThat(set.contains(key)).isFalse();
      assertThat(set.add(key)).isTrue();
    }
    assertThat(set).containsExactlyElementsIn(keys).inOrder();
  }
}
