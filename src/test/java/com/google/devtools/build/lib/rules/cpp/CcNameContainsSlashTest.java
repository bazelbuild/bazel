// Copyright 2006 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Test of libraries whose name contains a slash,
 * in particular for the case where the part after the slash is identical.
 */
@RunWith(JUnit4.class)
public class CcNameContainsSlashTest extends BuildIntegrationTestCase {
  private void writeHelloLibraryFiles(boolean staticLib1, boolean staticLib2,
                                      boolean staticMain) throws IOException {
    write(
        "hello_library/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo/hello_library',",
        "           srcs = ['foo/hello_library.cc'],",
        "           hdrs = ['foo/hello_library.h'],",
        "           linkstatic = " + (staticLib1 ? 1 : 0) + ")",
        "cc_library(name = 'bar/hello_library',",
        "           srcs = ['bar/hello_library.cc'],",
        "           hdrs = ['bar/hello_library.h'],",
        "           linkstatic = " + (staticLib2 ? 1 : 0) + ")");

    write("hello_library/foo/hello_library.h",
        "extern void foo_hello_library();");

    write("hello_library/bar/hello_library.h",
        "extern void bar_hello_library();");

    write("hello_library/foo/hello_library.cc",
        "#include <stdio.h>",
        "void foo_hello_library() {",
        "  printf(\"Hello, foo!\\n\");",
        "}");

    write("hello_library/bar/hello_library.cc",
        "#include <stdio.h>",
        "void bar_hello_library() {",
        "  printf(\"Hello, bar!\\n\");",
        "}");

    write(
        "main/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name = 'main',",
        "          deps = ['//hello_library:foo/hello_library',",
        "                  '//hello_library:bar/hello_library'],",
        "          srcs = ['main.cc'],",
        "          linkstatic = " + (staticMain ? 1 : 0) + ",",
        ")");

    write("main/main.cc",
        "#include <stdio.h>",
        "#include \"hello_library/foo/hello_library.h\"",
        "#include \"hello_library/bar/hello_library.h\"",
        "int main() {",
        "  foo_hello_library();",
        "  bar_hello_library();",
        "  printf(\"Hello, world!\\n\");",
        "  return 0;",
        "}");
  }

  @Test
  public void testBuildHelloLibWithDynLibAndNonstaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(false, false, false);
  }

  @Test
  public void testBuildHelloLibWithMixedLibAndNonstaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(false, true, false);
  }

  @Test
  public void testBuildHelloLibWithStaticLibAndNonstaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(true, true, false);
  }

  @Test
  public void testBuildHelloLibWithDynLibAndStaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(false, false, true);
  }

  @Test
  public void testBuildHelloLibWithMixedLibAndStaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(false, true, true);
  }

  @Test
  public void testBuildHelloLibWithStaticLibStaticMain() throws Exception {
    doTestBuildAndRunHelloWithLibrary(true, true, true);
  }

  /**
   * Build and run "//main" with the specified options, verifying that the program produces the
   * expected output. Note, the binary must be executable on the execution architecture.
   */
  private void doTestBuildAndRunHelloWithLibrary(
      boolean staticLib1, boolean staticLib2, boolean staticMain) throws Exception {
    Path executable = doTestBuildHelloWithLibrary(staticLib1, staticLib2, staticMain);
    assertThat(run(executable)).isEqualTo("Hello, foo!\nHello, bar!\nHello, world!\n");
  }

  /**
   * Build "//main" with the specified options.
   */
  private Path doTestBuildHelloWithLibrary(boolean staticLib1, boolean staticLib2,
      boolean staticMain) throws Exception {
    writeHelloLibraryFiles(staticLib1, staticLib2, staticMain);
    buildTarget("//main");
    Path executable = getExecutableLocation("//main");
    assertThat(executable.getBaseName()).isEqualTo("main");
    return executable;
  }
}
