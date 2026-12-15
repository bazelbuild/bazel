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
package com.google.devtools.build.lib.util;

import static com.google.common.truth.Truth.assertThat;

import java.util.regex.Pattern;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link HeapOffsetHelper}. */
@RunWith(JUnit4.class)
public final class HeapOffsetHelperTest {
  @Test
  public void getSizeOfFillerArrayOnHeap_parsesHistogramWithFourDigitLineNumbers() {
    String histogram =
        """
         num     #instances         #bytes  class name (module)
        -------------------------------------------------------
           1:        123456      172193632  jdk.internal.vm.FillerArray (java.base@21.0.8)
           2:         50000        4000000  [B (java.base@21.0.8)
        1234:             5             80  jdk.internal.vm.FillerObject (java.base@21.0.8)
        Total        173461      176193712
        """;
    Pattern pattern = Pattern.compile("jdk\\.internal\\.vm\\.Filler.+");

    long offset = HeapOffsetHelper.getSizeOfFillerArrayOnHeap(histogram, pattern);

    assertThat(offset).isEqualTo(172193632L + 80L);
  }
}
