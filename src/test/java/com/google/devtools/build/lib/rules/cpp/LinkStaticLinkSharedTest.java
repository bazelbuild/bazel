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
import static com.google.common.truth.Truth.assertWithMessage;

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.vfs.Path;
import java.util.Objects;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Test handling the linkstatic and linkshared attributes.
 */
@RunWith(JUnit4.class)
public class LinkStaticLinkSharedTest extends BuildIntegrationTestCase {
  /**
   * This method sets up a sandbox with a cc_binary target that depends on a cc_library that has a
   * certain function. The arguments to this method determine the value of linkshared and linkstatic
   * attributes in the cc_binary target in BUILD. Empty string means the respective argument is
   * omitted from the BUILD file. Legal values in the BUILD language for linkshared and linkstatic
   * are just "0" and "1" and the individual test cases below run each of the combinations of
   * linkshared and linkstatic attribute values.
   *
   * <p>This method first tests that we can successfully build the cc_binary with the specified
   * attributes, and that the resulting executable runs successfully (or in the linkshared=1 cases,
   * that the resulting shared library can be successfully dlopened). Then it tests the staticness
   * of the linking by removing the library artifacts and running the executable (or dlopening the
   * shared library) again without rebuilding; this should work if and only if the cc_binary
   * artifact was linked with static_linking_mode.
   */
  private void runLinkingTest(String binaryVersion, String linkStaticArg, String linkSharedArg)
      throws Exception {
    boolean expectSuccess = !linkStaticArg.equals("0");

    String binaryTargetName;
    if (linkSharedArg.equals("1")) {
      binaryTargetName = "libbin.so";
      if (!binaryVersion.isEmpty()) {
        binaryTargetName += binaryVersion;
      }
    } else {
      binaryTargetName = "bin";
    }
    write(
        "link_static/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_binary(name = '" + binaryTargetName + "',",
        // libfoo.so's get no main()
        linkSharedArg.equals("1") ? "" : "srcs = [ 'bin.cc' ],",
        "          deps = [ ':libdep' ],",
        linkStaticArg.isEmpty() ? "" : "linkstatic = " + linkStaticArg + ",",
        linkSharedArg.isEmpty() ? "" : "linkshared = " + linkSharedArg + ",",
        "          )",
        "cc_library(name = 'libdep',",
        "           srcs = [ 'libdep.cc' ],",
        "           hdrs = [ 'libdep.h' ],",
        "           alwayslink = 1)",
        "cc_binary(name = 'dlopener',",
        "          srcs = [ 'dlopener.cc' ],",
        "          linkstatic = 0,", // overrides the default for cc_binary
        "          linkopts = [ '-ldl' ])");
    write("link_static/libdep.cc",
          "#include <stdio.h>",
          "extern \"C\" void libfunc() {",
          "  printf(\"link_static test\\n\");",
          "};");
    write("link_static/libdep.h", "extern \"C\" void libfunc();");
    write("link_static/bin.cc",
          "#include \"link_static/libdep.h\"",
          "int main(void) {",
          "  libfunc();",
          "  return 0;",
          "};");
    write(
        "link_static/dlopener.cc",
        "#include <dlfcn.h>",
        "#include <stdio.h>",
        "int main(void) {",
        // It's OK to hard-code blaze-bin explicitly here because this is a
        // blaze test; obviously, you wouldn't want to do something like this
        // in a real BUILD or source file that had to interact with
        // mach/make-dbg/quickie, etc.
        "  void *libbin = ",
        "    dlopen(\""
            + getRuntime().getProductName()
            + "-bin/link_static/"
            + binaryTargetName
            + "\", RTLD_NOW);",
        "  if (NULL == libbin) {",
        "    fprintf(stderr, \"%s\\n\", dlerror());",
        "    return 3;",
        "  }",
        "  void (*func)() =",
        "    reinterpret_cast<void (*)()>(dlsym(libbin, \"libfunc\"));",
        "  if (!func) {",
        "    return 2;",
        "  }",
        "  (*func)();",
        "  return 0;",
        "};");

    // Avoid noisy output.
    addOptions("--show_result=0");

    // Build dlopener before setting the command-line options,
    // because dlopener won't work if it is built with "-static".
    buildTarget("//link_static:dlopener");
    Path dlopener = getExecutableLocation("//link_static:dlopener");

    String successStr = expectSuccess ? "succeed" : "fail";
    String notSuccessStr = !expectSuccess ? "succeed" : "fail";
    String expectationStr =
        "Expected to "
            + successStr
            + " but "
            + notSuccessStr
            + "ed!  "
            + "linkStaticArg was ["
            + linkStaticArg
            + "] and "
            + "linkSharedArg was ["
            + linkSharedArg
            + "]";

    buildTarget("//link_static:libdep", "//link_static:" + binaryTargetName);
    Path executable = getExecutableLocation("//link_static:" + binaryTargetName);

    boolean isBinary = !linkSharedArg.equals("1");

    // Check the executable runs to start with.
    assertThat(checkWorks(isBinary, executable, dlopener)).isEqualTo("link_static test\n");

    // Nuke the library artifacts if we actually built them.
    for (Artifact libArtifact : getArtifacts("//link_static:libdep")) {
      assertWithMessage("%s didn't exist!", libArtifact)
          .that(libArtifact.getPath().delete())
          .isTrue();
    }

    // Check the executable fails or runs according to expectation.
    String result;
    try {
      result = checkWorks(isBinary, executable, dlopener);
      assertWithMessage("%s.  Result: %s", expectationStr, result)
          .that(expectSuccess)
          .isEqualTo(Objects.equals(result, "link_static test\n"));
    } catch (Exception e) {
      assertWithMessage(expectationStr).that(expectSuccess).isFalse();
    }
  }

  // A generalization of super.run to test dlopening an .so.
  private String checkWorks(boolean isBinary, Path executable, Path dlopener)
      throws Exception {
    if (isBinary) {
      return run(executable);
    }
    return run(dlopener);
  }

  // Apologies for the layout of test cases in this file.  Ideally there'd be a
  // single testFoo() with a nested for loop running through the argument
  // combinations for doTest (about which see doTest).  But that's not possible
  // because each invocation of doTest wants a clean playground and
  // BuildIntegrationTestCase doesn't allow calling setUp twice in the same
  // test, even with tearDown in between.  So instead we hardcode all 9
  // combinations of the attributes {"","0","1"} * {"","0","1"}.

  @Test
  public void testStaticMissingSharedMissing() throws Exception {
    runLinkingTest("", "", "");
  }

  @Test
  public void testStaticMissingShared0() throws Exception {
    runLinkingTest("", "", "0");
  }

  @Test
  public void testStaticMissingShared1() throws Exception {
    runLinkingTest("", "", "1");
  }

  @Test
  public void testStatic0SharedMissing() throws Exception {
    runLinkingTest("", "0", "");
  }

  @Test
  public void testStatic0Shared0() throws Exception {
    runLinkingTest("", "0", "0");
  }

  @Test
  public void testStatic0Shared1() throws Exception {
    runLinkingTest("", "0", "1");
  }

  @Test
  public void testStatic1SharedMissing() throws Exception {
    runLinkingTest("", "1", "");
  }

  @Test
  public void testStatic1Shared0() throws Exception {
    runLinkingTest("", "1", "0");
  }

  @Test
  public void testStatic1Shared1() throws Exception {
    runLinkingTest("", "1", "1");
  }

  @Test
  public void testVersionedStaticMissingShared1() throws Exception {
    runLinkingTest(".2", "", "1");
  }

  @Test
  public void testVersionedStatic0Shared1() throws Exception {
    runLinkingTest(".2", "0", "1");
  }

  @Test
  public void testVersionedStatic1Shared1() throws Exception {
    runLinkingTest(".2", "1", "1");
  }
}
