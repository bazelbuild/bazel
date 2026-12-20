// Copyright 2015 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.runtime.commands;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.testutil.MoreAsserts.assertNonZeroExitCode;
import static com.google.devtools.build.lib.testutil.MoreAsserts.assertStderrContainsRegex;
import static com.google.devtools.build.lib.testutil.MoreAsserts.assertStdoutContainsRegex;
import static com.google.devtools.build.lib.testutil.MoreAsserts.assertZeroExitCode;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.extra.ExtraActionSummary;
import com.google.devtools.build.lib.actions.extra.ExtraActionsBase;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.includescanning.IncludeScanningModule;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.protobuf.ExtensionRegistry;
import com.google.protobuf.TextFormat;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link PrintActionCommand}. */
@RunWith(JUnit4.class)
public class PrintActionCommandTest extends BuildIntegrationTestCase {
  private BlazeCommandDispatcher dispatcher;
  private RecordingOutErr recordingOutErr = new RecordingOutErr();
  private ExtensionRegistry registry;
  private ExtraActionSummary.Builder builder;

  private ImmutableList<String> makeArgs(String... args) {
    ImmutableList.Builder<String> result = ImmutableList.builder();
    result.add(args[0]);
    result.addAll(runtimeWrapper.getOptions());
    for (int i = 1; i < args.length; i++) {
      result.add(args[i]);
    }
    return result.build();
  }

  private ImmutableList<String> makePrintActionCcArgs(
      boolean build, String mnemonicToFilterOn, String... extraArgs) {
    ImmutableList.Builder<String> args =
        ImmutableList.<String>builder()
            .add("print_action")
            .addAll(runtimeWrapper.getOptions())
            .add(
                "--cc_include_scanning",
                "--features=cc_include_scanning",
                // Disable .d post-compile pruning so OSS test toolchains with
                // cxx_builtin_include_directories = ["/"] do not filter out scanned project
                // headers.
                "--nocc_dotd_files")
            .add(extraArgs);
    if (!build) {
      args.add("--nobuild");
    }
    if (mnemonicToFilterOn != null) {
      args.add("--print_action_mnemonics=" + mnemonicToFilterOn);
    }
    return args.build();
  }

  /**
   * Setup the build view for all the tests.
   */
  @Before
  public final void writeFiles() throws Exception  {
    write(
        "food/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        load("@rules_java//java:java_library.bzl", "java_library")
        load("@rules_python//python:py_library.bzl", "py_library")
        package(features=['-parse_headers'])

        filegroup(
            name = "abc",
            srcs = ["msg.xmb"],
        )

        cc_library(
            name = "candy",
            srcs = [
                "inc.h",
                "msg.cc",
                "peanuts.cc",
                "sugar.cc",
            ],
            deps = [
                ":bakers",
                ":oven",
            ],
        )

        cc_library(
            name = "bakers",
            srcs = [
                "alice.cc",
                "chef.cc",
                "mom.cc",
            ],
            hdrs = ["chef.h"],
        )

        cc_library(
            name = "oven",
            hdrs = ["tray.h"],
        )

        cc_library(
            name = "lib",
            srcs = ["h.h"],
            features = ["parse_headers"],
        )

        java_library(
            name = "lunch",
            srcs = [
                "apples.java",
                "broccoli.java",
                "celery.java",
            ],
        )

        java_library(
            name = "dinner",
            srcs = [
                "alfalfa.java",
                "coffee.java",
                "spinach.java",
            ],
            deps = [":lunch"],
        )

        py_library(
            name = "breadbuild",
            srcs = ["bread.py"],
        )
        """);
    write("food/chef.h",
          "void Cook();");

    write("food/undeclared_header.h");  // note: file is not listed in hdrs above.

    write("food/alice.cc");
    write("food/mom.cc");
    write("food/chef.cc");

    write("food/sugar.cc");
    write("food/peanuts.cc");
    write("food/msg.cc", "#include \"inc.h\"");
    write("food/inc.h", "");

    write("food/tray.h");

    write("food/h.h");

    write("food/apples.java");
    write("food/broccoli.java");
    write("food/celery.java");

    write("food/spinach.java");
    write("food/alfalfa.java");
    write("food/coffee.java");

    write("food/bread.py");

    getRuntime().overrideCommands(ImmutableList.of(new PrintActionCommand()));
    dispatcher = new BlazeCommandDispatcher(getRuntime());
    registry = ExtensionRegistry.newInstance();
    ExtraActionsBase.registerAllExtensions(registry);
    builder = ExtraActionSummary.newBuilder();
  }

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder().addBlazeModule(new IncludeScanningModule());
  }

  @Test
  public void testCcFileCompileOneDependencyNoBuild() throws Exception {
    assertCppPrintActionOutputCompileOneDependency(false, true, null);
  }

  @Test
  public void testCcFileCompileOneDependencyBuild() throws Exception {
    assertCppPrintActionOutputCompileOneDependency(true, true, null);
  }

  @Test
  public void testCcFileCompileOneDependencyBuildFilteredMatchingMnemonic() throws Exception {
    assertCppPrintActionOutputCompileOneDependency(true, true, "CppCompile");
  }

  @Test
  public void testCcFileCompileOneDependencyBuildFilteredNonMatchingMnemonic() throws Exception {
    assertCppPrintActionOutputCompileOneDependency(true, false, "Javac");
  }

  private void assertCppPrintActionOutputCompileOneDependency(boolean build,
      boolean expectOutput, String mnemonicToFilterOn) throws Exception {
    ImmutableList<String> args =
        makePrintActionCcArgs(build, mnemonicToFilterOn, "--compile_one_dependency", "food/msg.cc");
    BlazeCommandResult result = dispatcher.exec(args, "test", recordingOutErr);

    // Expect the output for food/msg.cc to come from an extra
    // action for food/msg.cc from owner //food:candy

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    if (expectOutput) {
      assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
      // Checking for any individual include dir might break with a release.
      // Add some things we expect to not change and an include we think
      // will be constant.
      assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
      assertStdoutContainsRegex("source_file: \"food/msg.cc\"", out, err);
      assertStdoutContainsRegex("sources_and_headers: \"food/msg.cc\"", out, err);
      if (build) {
        assertStdoutContainsRegex("sources_and_headers: \"food/inc.h\"", out, err);
      }
      assertStdoutContainsRegex("owner: \"//food:candy\"", out, err);
      // iquote . is two compiler options, not one
      assertStdoutContainsRegex("compiler_option: \"-iquote\"\\s+compiler_option: \".\"",
                                out, err);
    } else {
      assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
      assertThat(out).isEmpty();
      assertStderrContainsRegex("no actions to print were found", out, err);
    }

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  @Test
  public void testCcFileTargetNoBuild() throws Exception {
    assertCppPrintActionOutputTarget(false, true, null);
  }

  @Test
  public void testCcFileTargetBuild() throws Exception {
    assertCppPrintActionOutputTarget(true, true, null);
  }

  @Test
  public void testCcFileTargetBuildFilteredMatchingMnemonic() throws Exception {
    assertCppPrintActionOutputTarget(true, true, "CppCompile");
  }

  @Test
  public void testCcFileTargetBuildFilteredNonMatchingMnemonic() throws Exception {
    assertCppPrintActionOutputTarget(true, false, "Javac");
  }

  private void assertCppPrintActionOutputTarget(boolean build,
      boolean expectOutput, String mnemonicToFilterOn) throws Exception {
    ImmutableList<String> args = makePrintActionCcArgs(build, mnemonicToFilterOn, "//food:candy");
    BlazeCommandResult result = dispatcher.exec(args, "test", recordingOutErr);

    // Expect the output for food/msg.cc to come from an extra
    // action for food/msg.cc from owner //food:candy

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    if (expectOutput) {
      assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
      // Checking for any individual include dir might break with a release.
      // Add some things we expect to not change and an include we think
      // will be constant.
      assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
      assertStdoutContainsRegex("source_file: \"food/msg.cc\"", out, err);
      assertStdoutContainsRegex("sources_and_headers: \"food/sugar.cc\"", out, err);
      assertStdoutContainsRegex("source_file: \"food/sugar.cc\"", out, err);
      assertStdoutContainsRegex("sources_and_headers: \"food/msg.cc\"", out, err);
      if (build) {
        assertStdoutContainsRegex("sources_and_headers: \"food/inc.h\"", out, err);
      }
      assertStdoutContainsRegex("owner: \"//food:candy\"", out, err);
      // iquote . is two compiler options, not one
      assertStdoutContainsRegex("compiler_option: \"-iquote\"\\s+compiler_option: \".\"",
                                out, err);

      TextFormat.merge(out, registry, builder);   // throws on parse errors
    } else {
      assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
      assertThat(out).isEmpty();
      assertStderrContainsRegex("no actions to print were found", out, err);
    }
  }

  // Expect the output for food/chef.cc to come from an extra
  // action for food/chefs.cc from owner //food:bakers
  // It should not come from the rule food:candy that depends on it.
  @Test
  public void testCcFileHasCorrectOwner() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "food/chef.cc"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    // Checking for any individual include dir might break with a release.
    // Add some things we expect to not change and an include we think
    // will be constant.
    assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
    assertStdoutContainsRegex("source_file: \"food/chef.cc\"", out, err);
    assertStdoutContainsRegex("owner: \"//food:bakers\"", out, err);
    // iquote . is two compiler options, not one
    assertStdoutContainsRegex("compiler_option: \"-iquote\"\\s+compiler_option: \".\"",
                              out, err);

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  // Ensure that when you ask for a header file that is listed in hdrs for a rule
  // that you get back the action for the cc file in that rule. Verify that we don't
  // consider unrelated rules ('abc' in the test setup).
  @Test
  public void testCppHeaderFile() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "food/chef.h"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    // Checking for any individual include dir might break with a release.
    // Add some things we expect to not change and an include we think
    // will be constant.
    assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
    // NOTE: source is chef.cc here, not chef.h.  It's the action for the .cc file.
    // It can be _any_ of the 3 source files listed, but will be the first.
    assertStdoutContainsRegex("source_file: \"food/alice.cc\"", out, err);
    assertStdoutContainsRegex("owner: \"//food:bakers\"", out, err);
    // iquote . is two compiler options, not one
    assertStdoutContainsRegex("compiler_option: \"-iquote\"\\s+compiler_option: \".\"",
                              out, err);

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  @Test
  public void testAlternativeTargetForHeaderFile() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs(
                "print_action",
                "--features=parse_headers",
                "--nobuild",
                "--compile_one_dependency",
                "food/tray.h"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
    // we picked a different target that depends on 'tray.h'
    assertStdoutContainsRegex("source_file: \"food/(sugar|peanuts|msg).cc\"", out, err);

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  @Test
  public void testAlternativeTargetForBadRule() throws Exception {
    write(
        "spicy/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "public",
            deps = [":pepper"],
        )

        cc_library(
            name = "pepper",
            hdrs = [
                "black.h",
                "white.h",
            ],
        )

        cc_library(
            name = "pepper-hot",
            hdrs = [
                "black.h",
                "cayenne.h",
                "white.h",
            ],
        )

        cc_library(
            name = "random",
            hdrs = ["misc.h"],
        )
        """);

    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "spicy/black.h"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertThat(out).isEmpty();
    assertStderrContainsRegex(
        "ERROR: ConfiguredTarget\\(//spicy:pepper, .*\\) is not a supported target kind", out, err);
  }

  private static void assertBootclasspath(String out, String err) {
    assertStdoutContainsRegex(
        AnalysisMock.get().isThisBazel()
            ? "bootclasspath: \".*tools/jdk/jdk/jre/lib/rt\\.jar"
            : "bootclasspath: \"tools/jdk/ct\\.jar",
        out,
        err);
  }

  @Test
  public void testJavaFile() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "food/celery.java"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    // Checking for any individual include dir might break with a release.
    // Add some things we expect to not change and an include we think
    // will be constant.
    assertStdoutContainsRegex("mnemonic: \"Javac\"", out, err);
    assertStdoutContainsRegex("source_file: \"food/celery.java\"", out, err);
    assertStdoutContainsRegex("owner: \"//food:lunch\"", out, err);
    assertBootclasspath(out, err);

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  @Test
  public void testJavaFileForHigherLevelLibrary() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "food/coffee.java"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    // Checking for any individual include dir might break with a release.
    // Add some things we expect to not change and an include we think
    // will be constant.
    assertStdoutContainsRegex("mnemonic: \"Javac\"", out, err);
    assertStdoutContainsRegex("source_file: \"food/coffee.java\"", out, err);
    assertStdoutContainsRegex("owner: \"//food:dinner\"", out, err);
    assertBootclasspath(out, err);

    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  /** Ensure that if you ask for a file that isn't there you get an error. */
  @Test
  public void testMissingCcFile() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs(
                "print_action", "--nobuild", "--compile_one_dependency", "food/missing_file.cc"),
            "test",
            recordingOutErr);
    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertThat(out).isEmpty();
    assertStderrContainsRegex("no such target '//food:missing_file.cc'", out, err);
  }

  @Test
  public void testKeepGoing() throws Exception {
    write(
        "broken/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "broken",
            srcs = ["bad.cc"],
        )
        """);
    write("broken/bad.cc",
          "This_should_not_compile");
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--keep_going", "--compile_one_dependency", "broken/bad.cc"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    TextFormat.merge(out, registry, builder);   // throws on parse errors
  }

  /* Regression test for b/8279234: NPE in PrintActionCommand.exec(). */
  @Test
  public void testMiscFailure() throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs(
                "print_action",
                "--compile_one_dependency",
                "food/msg.cc",
                "--keep_going",
                "--invalid_arg=blahblah"),
            "test",
            recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertThat(out).isEmpty();
    assertStderrContainsRegex("Unrecognized option: --invalid_arg=blahblah", out, err);
  }

  /* Regression test for b/12192297: NPE in PrintActionCommand.DefaultActionFilter */
  @Test
  public void testNoGeneratingAction() throws Exception {
    AnalysisMock.get().pySupport().setup(mockToolsConfig);
    BlazeCommandResult result =
        dispatcher.exec(
            makeArgs("print_action", "--nobuild", "--compile_one_dependency", "food/bread.py"),
            "test",
            recordingOutErr);
    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertNonZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertStderrContainsRegex("no actions to print were found", out, err);
  }

  @Test
  public void testSelectSameTargetForHeaderFile() throws Exception {
    ImmutableList<String> args =
        makeArgs(
            "print_action",
            "--nobuild",
            "--compile_one_dependency",
            "--process_headers_in_dependencies",
            "food/h.h");

    BlazeCommandResult result = dispatcher.exec(args, "test", recordingOutErr);

    String out = recordingOutErr.outAsLatin1();
    String err = recordingOutErr.errAsLatin1();
    assertZeroExitCode(result.getExitCode().getNumericExitCode(), out, err);
    assertStdoutContainsRegex("mnemonic: \"CppCompile\"", out, err);
    assertStdoutContainsRegex("source_file: \"food/h.h\"", out, err);
  }
}
