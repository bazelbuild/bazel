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
import com.google.devtools.build.lib.testutil.FoundationTestCase;
import java.util.Optional;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link HiddenLockfileCache}. */
@RunWith(JUnit4.class)
public final class HiddenLockfileCacheTest extends FoundationTestCase {
  private static BazelLockFileValue valueWithRegistryFile(String url) {
    return BazelLockFileValue.builder()
        .setRegistryFileHashes(ImmutableMap.of(url, Optional.empty()))
        .build();
  }

  @Test
  public void missingLockfile_isEmpty() {
    HiddenLockfileCache cache = new HiddenLockfileCache(outputBase);

    assertThat(cache.get()).isEqualTo(BazelLockFileValue.EMPTY_LOCKFILE);
  }

  @Test
  public void unparseableLockfile_isEmpty() throws Exception {
    scratch.file(outputBase.getRelative("MODULE.bazel.lock").getPathString(), "{");
    HiddenLockfileCache cache = new HiddenLockfileCache(outputBase);

    assertThat(cache.get()).isEqualTo(BazelLockFileValue.EMPTY_LOCKFILE);
  }

  @Test
  public void get_readsLockfileOnlyOnce() {
    BazelLockFileValue onDisk = valueWithRegistryFile("https://a.example/MODULE.bazel");
    BazelLockFileModule.updateLockfile(outputBase, onDisk);
    HiddenLockfileCache cache = new HiddenLockfileCache(outputBase);

    assertThat(cache.get()).isEqualTo(onDisk);

    BazelLockFileModule.updateLockfile(
        outputBase, valueWithRegistryFile("https://b.example/MODULE.bazel"));

    assertThat(cache.get()).isEqualTo(onDisk);
    // A new server reads the file again.
    assertThat(new HiddenLockfileCache(outputBase).get())
        .isEqualTo(valueWithRegistryFile("https://b.example/MODULE.bazel"));
  }

  @Test
  public void set_replacesContents() {
    BazelLockFileModule.updateLockfile(
        outputBase, valueWithRegistryFile("https://a.example/MODULE.bazel"));
    HiddenLockfileCache cache = new HiddenLockfileCache(outputBase);
    var _ = cache.get();
    BazelLockFileValue written = valueWithRegistryFile("https://b.example/MODULE.bazel");

    cache.set(written);

    assertThat(cache.get()).isEqualTo(written);
  }
}
