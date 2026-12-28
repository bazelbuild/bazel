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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.bazel.bzlmod.Version;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RepositoryMappingValue} and {@link RepositoryMappingValue.Key} codecs. */
@RunWith(JUnit4.class)
public final class RepositoryMappingValueCodecTest {

  @Test
  public void testKeyCodec() throws Exception {
    new SerializationTester(
            RepositoryMappingValue.key(RepositoryName.MAIN),
            RepositoryMappingValue.key(RepositoryName.BUILTINS),
            RepositoryMappingValue.key(RepositoryName.create("foo")))
        .setVerificationFunction((in, out) -> assertThat(out).isSameInstanceAs(in))
        .runTests();
  }

  @Test
  public void testValueCodec() throws Exception {
    new SerializationTester(
            RepositoryMappingValue.VALUE_FOR_EMPTY_ROOT_MODULE,
            RepositoryMappingValue.NOT_FOUND_VALUE,
            RepositoryMappingValue.DEFAULT_VALUE_FOR_BUILTINS_REPO,
            RepositoryMappingValue.create(
                RepositoryMapping.create(
                    ImmutableMap.of("foo", RepositoryName.create("bar")), RepositoryName.MAIN),
                "mod",
                Version.parse("1.2.3"),
                "my_mod"))
        .runTests();
  }
}
