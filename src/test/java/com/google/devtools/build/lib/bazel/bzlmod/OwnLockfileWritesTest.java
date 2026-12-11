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

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.cmdline.Label;
import java.util.Optional;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link OwnLockfileWrites}. */
@RunWith(JUnit4.class)
public final class OwnLockfileWritesTest {
  private static final BazelLockFileValue EMPTY = BazelLockFileValue.builder().build();

  @Test
  public void registryInputsVersion_unchangedByWriteWithSameRegistryInputs() {
    var writes = new OwnLockfileWrites();
    // Facts versions are irrelevant to the registries.
    var written =
        EMPTY.toBuilder()
            .setFactsVersions(
                ImmutableMap.of(
                    ModuleExtensionId.create(
                        Label.parseCanonicalUnchecked("@@foo+//:ext.bzl"),
                        "ext",
                        Optional.empty()),
                    1))
            .build();
    long before = writes.registryInputsVersion();

    writes.recordWrite(BazelLockFileValue.KEY, null, EMPTY, written, /* success= */ true);

    assertThat(writes.registryInputsVersion()).isEqualTo(before);
  }

  @Test
  public void registryInputsVersion_bumpedByChangedYankedVersions() {
    var writes = new OwnLockfileWrites();
    var written =
        EMPTY.toBuilder()
            .setSelectedYankedVersions(
                ImmutableMap.of(
                    BzlmodTestUtil.createModuleKey("foo", "1.0"), "even more dodgy"))
            .build();
    long before = writes.registryInputsVersion();

    writes.recordWrite(BazelLockFileValue.KEY, null, EMPTY, written, /* success= */ true);

    assertThat(writes.registryInputsVersion()).isNotEqualTo(before);
  }

  @Test
  public void registryInputsVersion_bumpedByChangedRegistryFileHashes() {
    var writes = new OwnLockfileWrites();
    var written =
        EMPTY.toBuilder()
            .setRegistryFileHashes(
                ImmutableMap.of("https://example.com/bazel_registry.json", Optional.empty()))
            .build();
    long before = writes.registryInputsVersion();

    writes.recordWrite(BazelLockFileValue.KEY, null, EMPTY, written, /* success= */ true);

    assertThat(writes.registryInputsVersion()).isNotEqualTo(before);
  }

  @Test
  public void registryInputsVersion_bumpedByFailedWrite() {
    var writes = new OwnLockfileWrites();
    long before = writes.registryInputsVersion();

    writes.recordWrite(BazelLockFileValue.KEY, null, EMPTY, EMPTY, /* success= */ false);

    assertThat(writes.registryInputsVersion()).isNotEqualTo(before);
  }
}
