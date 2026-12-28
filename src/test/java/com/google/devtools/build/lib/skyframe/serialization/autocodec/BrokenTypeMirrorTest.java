// Copyright 2024 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization.autocodec;

import static com.google.common.base.Throwables.getRootCause;
import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class BrokenTypeMirrorTest {

  @AutoCodec
  static class BrokenChild extends Parent {
    @SuppressWarnings("UnusedMethod")
    private BrokenChild(int parentField1, int parentField2) {
      super(parentField1, parentField2);
    }

    @AutoCodec.Interner
    @SuppressWarnings("CanIgnoreReturnValueSuggester")
    static BrokenChild intern(BrokenChild value) {
      return value;
    }
  }

  // This test case reproduces b/319301818.
  @Test
  public void brokenCodec_throwsException() {
    IllegalStateException thrown =
        assertThrows(IllegalStateException.class, BrokenTypeMirrorTest_BrokenChild_AutoCodec::new);
    assertThat(thrown)
        .hasMessageThat()
        .contains(
            "BrokenTypeMirrorTest.BrokenChild's AutoCodec expected 0 fields, but there were 2"
                + " serializable fields at runtime. See b/319301818 for explanation and"
                + " workaround.");
  }

  // Verifies that the entire AutoRegistry will be broken by such a codec, regardless of whether
  // the codec is specifically used. This behavior is a consequence of logic in
  // `CodecScanner.processLikelyCodec`.
  @Test
  public void brokenCodec_breaksAutoRegistry() {
    IllegalStateException thrown = assertThrows(IllegalStateException.class, AutoRegistry::get);
    IllegalStateException rootCause = (IllegalStateException) getRootCause(thrown);
    assertThat(rootCause)
        .hasMessageThat()
        .contains(
            "BrokenTypeMirrorTest.BrokenChild's AutoCodec expected 0 fields, but there were 2"
                + " serializable fields at runtime. See b/319301818 for explanation and"
                + " workaround.");
  }
}
