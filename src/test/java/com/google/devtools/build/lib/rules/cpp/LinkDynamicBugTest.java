// Copyright 2007 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.rules.cpp;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** A regression test for http://b/717659. */
@RunWith(JUnit4.class)
public class LinkDynamicBugTest extends BuildIntegrationTestCase {

  @Test
  public void testDynamicLinkWithSourceAndDep() throws Exception {
    write(
        "ldbt/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_binary(
            name = "libldbt.so",
            srcs = ["ldbt.cc"],
            linkshared = 1,
            linkstatic = 1,
            deps = [":libdep"],
        )

        cc_library(
            name = "libdep",
            srcs = ["dep.cc"],
            hdrs = ["dep.h"],
        )
        """);
    write("ldbt/ldbt.cc",
        "#error THIS SHOULD BE COMPILED");
    write("ldbt/dep.h",
        "extern \"C\" void deplibfunc();");
    write("ldbt/dep.cc",
        "#include \"ldbt/dep.h\"",
        "#include <stdio.h>",
        "extern \"C\" void deplibfunc() {",
        "   printf(\"deplibfunc\\n\");",
        "}");

    // Divert output into recorder:
    RecordingOutErr recordedOutput = new RecordingOutErr();
    this.outErr = recordedOutput;

    assertThrows(BuildFailedException.class, () -> buildTarget("//ldbt:libldbt.so"));

    // Good: the original bug (717659) was that C files weren't being compiled
    // when they appeared in "srcs" lines of cc_binary rules for .so files with
    // linkshared=1.  This test proves we attempted to compile the .cc file:
    assertThat(recordedOutput.errAsLatin1()).containsMatch("#error THIS SHOULD BE COMPILED");
  }
}
