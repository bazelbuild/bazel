// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import java.lang.reflect.Modifier;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for codec for {@link RepositoryName}. */
@RunWith(JUnit4.class)
public class RepositoryNameCodecTest {
  @Test
  public void testCodec() throws Exception {
    new SerializationTester(
            RepositoryName.create(RepositoryName.MAIN.getName()),
            RepositoryName.create("externalandshouldntexistinthisworkspace"))
        .runTests();
  }

  @Test
  public void getSerializationLayout() throws Exception {
    assertThat(serializationLayout(RepositoryName.repositoryNameCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(serializationLayout(PathFragment.pathFragmentCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(serializationLayout(PackageIdentifier.packageIdentifierCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(serializationLayout(Label.labelCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(serializationLayout(IgnoredSubdirectories.ignoredSubdirectoriesCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);

    assertThat(serializationLayout(PackageIdentifier.deferredCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.OTHER);
    assertThat(serializationLayout(Label.deferredCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.OTHER);
    assertThat(serializationLayout(Root.rootCodec()))
        .isEqualTo(ObjectCodec.SerializationLayout.OTHER);

    assertThat(
            Modifier.isTransient(RepositoryName.class.getDeclaredField("hashCode").getModifiers()))
        .isTrue();
    assertThat(
            Modifier.isTransient(
                PackageIdentifier.class.getDeclaredField("hashCode").getModifiers()))
        .isTrue();
    assertThat(
            Modifier.isTransient(
                IgnoredSubdirectories.class.getDeclaredField("splitPatterns").getModifiers()))
        .isTrue();
  }

  private static ObjectCodec.SerializationLayout serializationLayout(ObjectCodec<?> codec) {
    return codec.getSerializationLayout();
  }
}
