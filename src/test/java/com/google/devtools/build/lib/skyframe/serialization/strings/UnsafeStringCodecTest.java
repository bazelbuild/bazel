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

package com.google.devtools.build.lib.skyframe.serialization.strings;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.skyframe.serialization.strings.UnsafeStringCodec.stringCodec;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.runtime.MemoryOptimizations;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.ByteArrayOutputStream;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link UnsafeStringCodec}. */
@RunWith(JUnit4.class)
public final class UnsafeStringCodecTest {

  @Before
  @After
  public void clearCache() {
    UnsafeStringCodec.clearDeduplicationCache();
  }

  private static byte[] serialize(String value) throws Exception {
    ByteArrayOutputStream bytesOut = new ByteArrayOutputStream();
    CodedOutputStream codedOut = CodedOutputStream.newInstance(bytesOut);
    stringCodec().serialize(/* context= */ null, value, codedOut);
    codedOut.flush();
    return bytesOut.toByteArray();
  }

  private static String deserialize(byte[] bytes) throws Exception {
    return stringCodec().deserialize(/* context= */ null, CodedInputStream.newInstance(bytes));
  }

  @Test
  public void testCodec() throws Exception {
    new SerializationTester("usually precomputed and supports weird unicodes: （╯°□°）╯︵┻━┻ ", "")
        .runTests();
  }

  @Test
  public void deduplicatesShortStringsAndClears() throws Exception {
    assertThat(deserialize(serialize(""))).isSameInstanceAs("");

    byte[] encoded = serialize("cc_library");
    String first = deserialize(encoded);
    assertThat(deserialize(encoded)).isSameInstanceAs(first);

    UnsafeStringCodec.clearDeduplicationCache();
    assertThat(deserialize(encoded)).isNotSameInstanceAs(first);
  }

  @Test
  public void twoSlotBucket_survivesCollisionsAndPromotes() throws Exception {
    assertThat(
            ImmutableSet.of(
                "AaAa".hashCode(), "AaBB".hashCode(), "BBAa".hashCode(), "BBBB".hashCode()))
        .hasSize(1);

    byte[] hot = serialize("AaAa");
    byte[] miss1 = serialize("AaBB");
    byte[] miss2 = serialize("BBAa");
    byte[] promoted = serialize("BBBB");

    String firstHot = deserialize(hot);
    var unused1 = deserialize(miss1);
    var unused2 = deserialize(miss2);
    assertThat(deserialize(hot)).isSameInstanceAs(firstHot);

    String firstPromoted = deserialize(promoted);
    assertThat(deserialize(promoted)).isSameInstanceAs(firstPromoted);
    var unused3 = deserialize(miss1);
    assertThat(deserialize(promoted)).isSameInstanceAs(firstPromoted);
  }

  @Test
  public void skipsLongStrings() throws Exception {
    byte[] longEncoded = serialize("x".repeat(300));
    assertThat(deserialize(longEncoded)).isNotSameInstanceAs(deserialize(longEncoded));
  }

  @Test
  public void respectsAllowNonDeterministicEfficacy() throws Exception {
    byte[] shortEncoded = serialize("quote_include_paths");
    boolean previous = MemoryOptimizations.allowNonDeterministicEfficacy.getAndSet(false);
    try {
      assertThat(deserialize(shortEncoded)).isNotSameInstanceAs(deserialize(shortEncoded));
    } finally {
      MemoryOptimizations.allowNonDeterministicEfficacy.set(previous);
    }
  }
}
