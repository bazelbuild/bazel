// Copyright 2011 The Bazel Authors. All rights reserved.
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
import static com.google.common.truth.Truth.assertWithMessage;

import com.google.common.base.Joiner;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.AllowValues;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.DisallowValues;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.FlagPolicy;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.SetValue;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.SetValue.Behavior;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.UseDefault;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.common.options.Converters;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.RegexPatternOption;
import com.google.devtools.common.options.TestOptions;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.protobuf.TextFormat;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link CanonicalizeCommand}. */
@RunWith(JUnit4.class)
public class CanonicalizeCommandTest {
  @OptionsClass
  public abstract static class CanonicalizingTestOptions extends OptionsBase {
    @Deprecated
    @Option(
        name = "foo",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "null",
        metadataTags = {OptionMetadataTag.DEPRECATED})
    public abstract String getFoo();

    @Deprecated
    @Option(
        name = "new_flag",
        oldName = "old_flag",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "null",
        metadataTags = {OptionMetadataTag.DEPRECATED})
    public abstract String getNewFlag();

    @Deprecated
    @Option(
        name = "require_repeat",
        defaultValue = "false",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        implicitRequirements = {"--repeat=42"},
        metadataTags = {OptionMetadataTag.DEPRECATED})
    public abstract boolean getRequireIt();

    @Deprecated
    @Option(
        name = "repeat",
        defaultValue = "null",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        allowMultiple = true,
        metadataTags = {OptionMetadataTag.DEPRECATED})
    public abstract List<String> getRepeatableOption();

    private static final String TEST_PATTERN_DEFAULT_VALUE = "a^";

    @Deprecated
    @Option(
        name = "test_pattern",
        defaultValue = TEST_PATTERN_DEFAULT_VALUE,
        converter = Converters.RegexPatternConverter.class,
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        metadataTags = {OptionMetadataTag.DEPRECATED})
    public abstract RegexPatternOption getPatternOption();
  }

  private static class TestModule extends BlazeModule {
    @Override
    public Iterable<Class<? extends OptionsBase>> getCommonCommandOptions() {
      return ImmutableList.of(TestOptions.class, CanonicalizingTestOptions.class);
    }
  }

  private Scratch scratch;
  private BlazeCommandDispatcher dispatcher;

  @Before
  public final void setup() {
    scratch = new Scratch("/workspace");
    dispatcher =
        BlazeDispatchTester.newDispatcher(
            scratch,
            ImmutableList.of(new TestModule()),
            new CanonicalizeCommand(),
            new BuildCommand(),
            new TestCommand());
  }

  @Test
  public void starlarkFlagsIncludeDefaultsAndPreserveCollectionSyntax() throws Exception {
    String workspace = LabelConstants.MAIN_REPO_DIR_NAME + "/";
    scratch.file(workspace + "MODULE.bazel");
    scratch.file(
        workspace + "flags/defs.bzl",
        """
        def _impl(ctx):
            return []
        int_flag = rule(implementation = _impl, build_setting = config.int(flag = True))
        list_flag = rule(implementation = _impl, build_setting = config.string_list(flag = True))
        multiple = rule(implementation = _impl, build_setting = config.string(flag = True, allow_multiple = True))
        repeatable = rule(implementation = _impl, build_setting = config.string_list(flag = True, repeatable = True))
        """);
    scratch.file(
        workspace + "flags/BUILD",
        """
        load(":defs.bzl", "int_flag", "list_flag", "multiple", "repeatable")
        int_flag(name = "count", build_setting_default = 0)
        list_flag(name = "list", build_setting_default = [])
        multiple(name = "multiple", build_setting_default = "default")
        repeatable(name = "repeatable", build_setting_default = [])
        """);

    new CanonicalizeTester()
        .includeDefaultValues()
        .args(
            "--//flags:count=0",
            "--//flags:list=one,two",
            "--//flags:multiple=one",
            "--//flags:multiple=two",
            "--//flags:repeatable=one",
            "--//flags:repeatable=two")
        .test(
            "--//flags:count=0",
            "--//flags:list=one,two",
            "--//flags:multiple=one",
            "--//flags:multiple=two",
            "--//flags:repeatable=one",
            "--//flags:repeatable=two");
  }

  private class CanonicalizeTester {

    private String policy;
    private String command;
    private String[] args;
    private boolean includeDefaultValues = false;

    @CanIgnoreReturnValue
    public CanonicalizeTester policy(InvocationPolicy.Builder invocationPolicyBuilder) {
      this.policy = TextFormat.printer().printToString(invocationPolicyBuilder.build());
      return this;
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester command(String command) {
      this.command = command;
      return this;
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester args(String... args) {
      this.args = args;
      return this;
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester includeDefaultValues() {
      this.includeDefaultValues = true;
      return this;
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester test(String... resultArgs) throws Exception {
      ImmutableList.Builder<String> args = ImmutableList.builder();
      args.add("canonicalize-flags");
      if (policy != null) {
        args.add("--invocation_policy=" + policy);
      }
      if (command != null) {
        args.add("--for_command=" + command);
      }
      if (includeDefaultValues) {
        args.add("--experimental_include_default_values");
      } else {
        args.add("--noexperimental_include_default_values");
      }
      if (this.args != null) {
        args.add("--");
        args.add(this.args);
      }

      RecordingOutErr outErr = new RecordingOutErr();
      BlazeCommandResult result = dispatcher.exec(args.build(), "test", outErr);
      assertThat(result.shutdown()).isFalse();
      assertWithMessage(
              "Dispatcher returned %s\nStdout:\n%s\nStderr:\n%s",
              result.getExitCode(), outErr.outAsLatin1(), outErr.errAsLatin1())
          .that(result.getExitCode())
          .isEqualTo(ExitCode.SUCCESS);
      assertThat(outErr.outAsLatin1()).contains(Joiner.on("\n").join(resultArgs));
      return this;
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester testPolicy(List<String> intendedResults) throws Exception {
      return testPolicy(intendedResults, ImmutableList.of());
    }

    @CanIgnoreReturnValue
    public CanonicalizeTester testPolicy(
        List<String> intendedResults, List<String> nonIntendedResults) throws Exception {
      ImmutableList.Builder<String> args = ImmutableList.builder();
      args.add("canonicalize-flags");
      // Request the policy to be printed.
      args.add("--canonicalize_policy");
      if (policy != null) {
        args.add("--invocation_policy=" + policy);
      }
      if (command != null) {
        args.add("--for_command=" + command);
      }
      // Ignore the arguments, only testing policy.

      RecordingOutErr outErr = new RecordingOutErr();
      BlazeCommandResult result = dispatcher.exec(args.build(), "test", outErr);
      assertThat(result.shutdown()).isFalse();
      String stdout = outErr.outAsLatin1();
      String stderr = outErr.errAsLatin1();
      assertWithMessage(
              "Dispatcher returned %s\nStdout:\n%s\nStderr:\n%s",
              result.getExitCode(), stdout, stderr)
          .that(result.getExitCode())
          .isEqualTo(ExitCode.SUCCESS);

      // Check that the result strings each occur in stdout, order does not matter.
      for (String output : intendedResults) {
        assertThat(stdout).contains(output);
      }
      for (String nonresult : nonIntendedResults) {
        assertThat(stdout).doesNotContain(nonresult);
      }
      return this;
    }
  }

  private static ImmutableList<String> makeOutputStringExpectations(FlagPolicy... policies) {
    ImmutableList.Builder<String> builder = ImmutableList.builder();
    for (FlagPolicy policy : policies) {
      builder.add(
          TextFormat.printer()
              .printToString(InvocationPolicy.newBuilder().addFlagPolicies(policy)));
    }

    return builder.build();
  }

  private CanonicalizeTester tester() {
    return new CanonicalizeTester();
  }

  @Test
  public void testBuildSetting() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        int_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.int(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "int_setting")

        int_setting(
            name = "setting",
            build_setting_default = 3,
        )
        """);
    tester().args("--//test:setting=2").test("--//test:setting=2");
    tester().args("--//test:setting=3").test();
  }

  @Test
  public void testBuildSettingBoolForms() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        bool_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "bool_setting")

        bool_setting(
            name = "setting",
            build_setting_default = 0,
        )
        """);
    tester().args("--//test:setting=True").test("--//test:setting=true");
    tester().args("--//test:setting=1").test("--//test:setting=true");
  }

  @Test
  public void testAllowMultipleBuildSetting() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        my_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.string(flag = True, allow_multiple = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "my_setting")

        my_setting(
            name = "setting",
            build_setting_default = "onion",
        )
        """);
    tester()
        .args("--//test:setting=carrot", "--//test:setting=eggplant")
        .test("--//test:setting=carrot", "--//test:setting=eggplant");
  }

  @Test
  public void testLabelBuildSetting() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        label_flag(
            name = "setting",
            build_setting_default = ":beans",
        )

        filegroup(name = "rice")

        filegroup(name = "beans")
        """);
    tester().args("--//test:setting=//test:beans").test();
    tester().args("--//test:setting=//test:rice").test("--//test:setting=//test:rice");
  }

  @Test
  public void testStringListBuildSetting() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        my_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.string_list(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "my_setting")

        my_setting(
            name = "setting",
            build_setting_default = ["cucumber"],
        )
        """);
    tester().args("--//test:setting=potato,tomato").test("--//test:setting=potato,tomato");
  }

  @Test
  public void testStringSetBuildSetting() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        repeatable_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.string_set(flag = True, repeatable = True),
        )
        non_repeatable_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.string_set(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "repeatable_setting", "non_repeatable_setting")

        repeatable_setting(
            name = "repeatable_setting",
            build_setting_default = set(["v1", "v2"]),
        )

        non_repeatable_setting(
            name = "non_repeatable_setting",
            build_setting_default = set(["v1", "v2"]),
        )
        """);
    tester()
        .args(
            "--//test:repeatable_setting=v1",
            "--//test:repeatable_setting=v2,v3",
            "--//test:repeatable_setting=v3,v2",
            "--//test:repeatable_setting=v1")
        .test(
            "--//test:repeatable_setting=v1",
            "--//test:repeatable_setting=v2,v3",
            "--//test:repeatable_setting=v3,v2");

    tester()
        .args("--//test:non_repeatable_setting=v2,v3,v1,v2,v2")
        .test("--//test:non_repeatable_setting=v1,v2,v3");

    // include default values to be shown in the output.
    tester()
        .includeDefaultValues()
        .args(
            "--//test:repeatable_setting=v1",
            "--//test:repeatable_setting=v2",
            "--//test:repeatable_setting=v1")
        .test("--//test:repeatable_setting=v1", "--//test:repeatable_setting=v2");

    // do not include default values, not shown in the output.
    tester().args("--//test:non_repeatable_setting=v1,v2,v1").test();
  }

  @Test
  public void testFlagAliasing() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        my_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.string(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "my_setting")

        my_setting(
            name = "setting",
            build_setting_default = "rutabaga",
        )
        """);
    tester()
        .args("--flag_alias=veg=//test:setting", "--veg=fennel")
        .test("--flag_alias=veg=//test:setting", "--//test:setting=fennel");
  }

  @Test
  public void testBuildSettingAndNativeOption() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        int_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.int(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "int_setting")

        int_setting(
            name = "setting",
            build_setting_default = 3,
        )

        int_setting(
            name = "other-setting",
            build_setting_default = 4,
        )
        """);
    tester()
        .args("--//test:setting=2", "--cpu=darn", "--//test:other-setting=2")
        .test("--cpu=darn", "--//test:other-setting=2", "--//test:setting=2");
    tester()
        .args("--cpu=darn", "--//test:setting=2", "--foo=bar")
        .test("--cpu=darn", "--foo=bar", "--//test:setting=2");
  }

  @Test
  public void testBuildSettingsWithDefaultValue_areNotIncluded() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        int_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.int(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "int_setting")

        int_setting(
            name = "setting",
            build_setting_default = 3,
        )

        int_setting(
            name = "other-setting",
            build_setting_default = 4,
        )
        """);
    tester()
        .args("--//test:setting=3", "--cpu=darn", "--//test:other-setting=4")
        .test("--cpu=darn");
  }

  @Test
  public void testBuildSettingsWithDefaultValue_areIncludedIfRequested() throws Exception {
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/build_setting.bzl",
        """
        def _build_setting_impl(ctx):
            return []

        int_setting = rule(
            implementation = _build_setting_impl,
            build_setting = config.int(flag = True),
        )
        """);
    scratch.file(
        "/workspace/" + LabelConstants.MAIN_REPO_DIR_NAME + "/test/BUILD",
        """
        load("//test:build_setting.bzl", "int_setting")

        int_setting(
            name = "setting",
            build_setting_default = 3,
        )

        int_setting(
            name = "other-setting",
            build_setting_default = 4,
        )
        """);
    tester()
        .includeDefaultValues()
        .args("--//test:setting=3", "--cpu=darn", "--//test:other-setting=4")
        .test("--cpu=darn", "--//test:other-setting=4", "--//test:setting=3");
  }

  @Test
  public void testBuildOption() throws Exception {
    tester().args("--cpu=darn").test("--cpu=darn");
  }

  @Test
  public void testCommonOptionsAreSupported() throws Exception {
    tester().args("--show_progress").test("--show_progress=1");
  }

  @Test
  public void testInheritedOptionsAreSupported() throws Exception {
    tester().command("test").args("--flaky_test_attempts=5").test("--flaky_test_attempts=5");
  }

  @Test
  public void testOldNameOption() throws Exception {
    tester().args("--old_flag=foo").test("--new_flag=foo");
  }

  @Test
  public void testRepeatableOptions() throws Exception {
    tester().args("--repeat=1").test("--repeat=1");
    tester()
        .args("--repeat=1", "--repeat=3", "--repeat=5")
        .test("--repeat=1", "--repeat=3", "--repeat=5");
  }

  @Test
  public void testImpliedRepeatableOptions() throws Exception {
    // Test that the implied --repeat=42 is missing.
    tester().args("--repeat=1", "--require_repeat").test("--repeat=1", "--require_repeat");
    tester()
        .args("--repeat=1", "--require_repeat", "--repeat=3", "--repeat=5")
        .test("--repeat=1", "--require_repeat=1", "--repeat=3", "--repeat=5");
  }

  @Test
  public void testInvocationPolicySetValue() throws Exception {
    FlagPolicy testStringSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringSetValue);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringSetValue);

    // Test that it overrides the user's value
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=user value")
        .test("--test_string=policy value")
        .testPolicy(expectedPolicies);

    // Test that it overrides the default value
    tester()
        .policy(invocationPolicyBuilder)
        .test("--test_string=policy value")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueMultipleValues() throws Exception {
    FlagPolicy testMultipleStringSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_multiple_string")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("policy value 1")
                    .addFlagValue("policy value 2"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testMultipleStringSetValue);

    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(testMultipleStringSetValue);

    // Test that it overrides the user's value
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_multiple_string=user value 1", "--test_multiple_string=user value 2")
        .test("--test_multiple_string=policy value 1", "--test_multiple_string=policy value 2")
        .testPolicy(expectedPolicies);

    // Test that it overrides the default value
    tester()
        .policy(invocationPolicyBuilder)
        .test("--test_multiple_string=policy value 1", "--test_multiple_string=policy value 2")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueWithExpandedFlag() throws Exception {
    FlagPolicy expandedBSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("true"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(expandedBSetValue);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(expandedBSetValue);

    // Test that the policy makes expanded_b false in the canonicalization, so the expansion's true
    // value is overridden, and that the value appears in the canonical invocation policy. The
    // expansion's order a,b,c,d, and b is overridden by the policy so in the order should be
    // (a,c,d) from expansion, followed by b.
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_expansion")
        .test("--expanded_a=0", "--expanded_c=42", "--expanded_d=bar", "--expanded_b=1")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueWithExpansionFlag() throws Exception {
    FlagPolicy testExpansionSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_expansion")
            /* Don't set a flag value here because expansion flags must be declared as Void. */
            .setSetValue(SetValue.newBuilder().setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testExpansionSetValue);

    // For an expansion flag, we would expect the flag to not be in the canonical policy,
    // but to be split into its expansion.
    ImmutableList<String> unexpectedPolicies = makeOutputStringExpectations(testExpansionSetValue);

    FlagPolicy expandedA =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_a")
            .setSetValue(
                SetValue.newBuilder()
                    .addFlagValue("0")
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES))
            .build();
    FlagPolicy expandedB =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("false"))
            .build();
    FlagPolicy expandedC =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_c")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("42"))
            .build();
    FlagPolicy expandedD =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_d")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("bar"))
            .build();
    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(expandedA, expandedB, expandedC, expandedD);

    // Test that the policy causes the expansion.
    tester()
        .policy(invocationPolicyBuilder)
        .test("--expanded_a=0", "--expanded_b=0", "--expanded_c=42", "--expanded_d=bar")
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueWithRecursiveExpansionFlag() throws Exception {
    FlagPolicy testRecursiveExpansionSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_recursive_expansion_top_level")
            /* Don't set a flag value here because expansion flags must be declared as Void. */
            .setSetValue(SetValue.newBuilder().setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testRecursiveExpansionSetValue);

    // For an expansion flag, we would expect the flag to not be in the canonical policy,
    // but to be split into its expansion.
    ImmutableList<String> unexpectedPolicies =
        makeOutputStringExpectations(testRecursiveExpansionSetValue);

    FlagPolicy expandedA =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_a")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("false"))
            .build();
    FlagPolicy expandedC =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_c")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("56"))
            .build();
    FlagPolicy expandedB =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("false"))
            .build();
    FlagPolicy expandedD =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_d")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("baz"))
            .build();
    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(expandedA, expandedB, expandedC, expandedD);

    // Test that the policy causes the expansion.
    tester()
        .policy(invocationPolicyBuilder)
        .test("--expanded_a=0", "--expanded_c=56", "--expanded_b=0", "--expanded_d=baz")
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueWithImplicitlyRequiredFlags() throws Exception {
    FlagPolicy implicitReqASetValue =
        FlagPolicy.newBuilder()
            .setFlagName("implicit_requirement_a")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.FINAL_VALUE_IGNORE_OVERRIDES)
                    .addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(implicitReqASetValue);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(implicitReqASetValue);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_implicit_requirement=user value 1")
        // The user value is set first, so the canonical list maintains that order.
        .test("--test_implicit_requirement=user value 1", "--implicit_requirement_a=policy value")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicySetValueOverridable() throws Exception {
    FlagPolicy testStringOverridableSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.ALLOW_OVERRIDES)
                    .addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringOverridableSetValue);

    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(testStringOverridableSetValue);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=user value")
        .test("--test_string=user value")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefault() throws Exception {
    FlagPolicy testStringUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringUseDefault);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringUseDefault);

    // Test that the canonicalized value is the default value.
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=user value")
        .test() // no option means the default value
        .testPolicy(expectedPolicies);

    // Test that the canonicalized value is the default value.
    tester()
        .policy(invocationPolicyBuilder)
        .test() // no option means the default value
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefaultWithExpansionFlags() throws Exception {
    FlagPolicy testExpansionUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_expansion")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testExpansionUseDefault);

    // For an expansion flag, we would expect the flag to not be in the canonical policy,
    // but to be split into its expansion.
    ImmutableList<String> unexpectedPolicies =
        makeOutputStringExpectations(testExpansionUseDefault);

    FlagPolicy expandedA =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_a")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedB =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedC =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_c")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedD =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_d")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(expandedA, expandedB, expandedC, expandedD);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_recursive_expansion_top_level")
        .test() // should all be back to default values
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefaultWithRecursiveExpansionFlags() throws Exception {
    FlagPolicy testRecursiveExpansionUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_recursive_expansion_top_level")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testRecursiveExpansionUseDefault);

    // For an expansion flag, we would expect the flag to not be in the canonical policy,
    // but to be split into its expansion.
    ImmutableList<String> unexpectedPolicies =
        makeOutputStringExpectations(testRecursiveExpansionUseDefault);

    FlagPolicy expandedA =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_a")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedB =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedC =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_c")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy expandedD =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_d")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(expandedA, expandedB, expandedC, expandedD);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_expansion")
        .test() // should all be back to default values
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefaultWithExpandedFlags() throws Exception {
    FlagPolicy expandedBUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("expanded_b")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(expandedBUseDefault);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(expandedBUseDefault);

    // This is different from testInvocationPolicySetValueWithExpansionFlag in that
    // expanded_b will be missing instead of set to false, indicating to use the default.
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_expansion")
        .test("--expanded_a=0", "--expanded_c=42", "--expanded_d=bar")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefaultWithFlagsWithImplicitRequirements() throws Exception {
    FlagPolicy testImplicitRequirementUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_implicit_requirement")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder
        .addFlagPoliciesBuilder()
        .setFlagName("test_implicit_requirement")
        .getUseDefaultBuilder();

    // With an implicitly required flag, we would expect it to also appear in the canonical policy.
    FlagPolicy implicitRequirementAUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("implicit_requirement_a")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(
            testImplicitRequirementUseDefault, implicitRequirementAUseDefault);

    tester()
        .policy(invocationPolicyBuilder)
        .args(
            "--test_implicit_requirement=user value",
            "--implicit_requirement_a=implicit user value")
        .test() // should all be back to defaults
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyUseDefaultWithImplicitlyRequiredFlags() throws Exception {
    FlagPolicy implicitRequirementAUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("implicit_requirement_a")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(implicitRequirementAUseDefault);

    ImmutableList<String> expectedPolicies =
        makeOutputStringExpectations(implicitRequirementAUseDefault);

    tester()
        .policy(invocationPolicyBuilder)
        .args(
            "--test_implicit_requirement=user value",
            "--implicit_requirement_a=implicit user value")
        .test("--test_implicit_requirement=user value")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyAllowValuesSetsNewValue() throws Exception {
    FlagPolicy testStringAllowValues =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setAllowValues(
                AllowValues.newBuilder()
                    .addAllowedValues("foo")
                    .addAllowedValues("bar")
                    .setNewValue("foo"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringAllowValues);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringAllowValues);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=baz")
        .test("--test_string=foo")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyDisallowValuesSetsNewValue() throws Exception {
    FlagPolicy testStringDisallowValues =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setDisallowValues(
                DisallowValues.newBuilder().addDisallowedValues("foo").setNewValue("bar"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringDisallowValues);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringDisallowValues);

    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=foo")
        .test("--test_string=bar")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyAllowValuesSetsNewDefaultWhenFlagDefaultIsDisallowed()
      throws Exception {
    FlagPolicy testStringAllowValues =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setAllowValues(
                AllowValues.newBuilder()
                    // default value from flag's definition is not allowed
                    .addAllowedValues("foo")
                    .addAllowedValues("bar")
                    .setNewValue("new default"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringAllowValues);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringAllowValues);

    tester()
        .policy(invocationPolicyBuilder)
        .test("--test_string=new default")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyDisallowValuesSetsNewDefaultWhenFlagDefaultIsDisallowed()
      throws Exception {
    FlagPolicy testStringDisallowValues =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setDisallowValues(
                DisallowValues.newBuilder()
                    .addDisallowedValues(TestOptions.TEST_STRING_DEFAULT)
                    .setNewValue("baz"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringDisallowValues);

    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringDisallowValues);

    tester().policy(invocationPolicyBuilder).test("--test_string=baz").testPolicy(expectedPolicies);
  }

  @Test
  public void testInvocationPolicyFlagPolicyDoesNotApply() throws Exception {
    FlagPolicy testStringSetValue =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .addCommands("test")
            .setSetValue(SetValue.newBuilder().addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringSetValue);

    // The setValue policy will be filtered out, since it applies to an irrelevant command.
    // Expect an empty resulting policy.
    ImmutableList<String> expectedPolicies = makeOutputStringExpectations();

    tester()
        .policy(invocationPolicyBuilder)
        .command("canonicalize-flags")
        .args("--test_string=user value")
        .test("--test_string=user value")
        .testPolicy(expectedPolicies);
  }

  @Test
  public void testConflictingFlagPolicyCollapses() throws Exception {
    FlagPolicy testStringUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy testStringOverridable =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.ALLOW_OVERRIDES)
                    .addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringUseDefault);
    invocationPolicyBuilder.addFlagPolicies(testStringOverridable);

    ImmutableList<String> unexpectedPolicies = makeOutputStringExpectations(testStringUseDefault);
    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringOverridable);

    // Since later priority wins, the user value should not have been wiped by the useDefault, but
    // should have been permitted to override the SetValue.
    tester()
        .policy(invocationPolicyBuilder)
        .args("--test_string=user value")
        .test("--test_string=user value")
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testConflictingFlagPolicyCollapseWithCommandInMind() throws Exception {
    FlagPolicy testStringUseDefault =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .setUseDefault(UseDefault.getDefaultInstance())
            .build();
    FlagPolicy testStringOverridable =
        FlagPolicy.newBuilder()
            .setFlagName("test_string")
            .addCommands("test")
            .setSetValue(
                SetValue.newBuilder()
                    .setBehavior(Behavior.ALLOW_OVERRIDES)
                    .addFlagValue("policy value"))
            .build();
    InvocationPolicy.Builder invocationPolicyBuilder = InvocationPolicy.newBuilder();
    invocationPolicyBuilder.addFlagPolicies(testStringUseDefault);
    invocationPolicyBuilder.addFlagPolicies(testStringOverridable);

    // For the command "build", a flag policy that only applies for "test" should not override the
    // earlier, more general policy. The effective policy should wipe the user's value.
    ImmutableList<String> unexpectedPolicies = makeOutputStringExpectations(testStringOverridable);
    ImmutableList<String> expectedPolicies = makeOutputStringExpectations(testStringUseDefault);
    tester()
        .command("build")
        .policy(invocationPolicyBuilder)
        .args("--test_string=user value")
        .test("")
        .testPolicy(expectedPolicies, unexpectedPolicies);
  }

  @Test
  public void testRegexFlagPolicySameAsDefault() throws Exception {
    InvocationPolicy.Builder invocationPolicyBuilder =
        InvocationPolicy.newBuilder()
            .addFlagPolicies(
                FlagPolicy.newBuilder()
                    .setFlagName("test_pattern")
                    .setAllowValues(
                        AllowValues.newBuilder()
                            .addAllowedValues(CanonicalizingTestOptions.TEST_PATTERN_DEFAULT_VALUE)
                            .setUseDefault(UseDefault.getDefaultInstance())
                            .build())
                    .build());

    tester().command("build").policy(invocationPolicyBuilder).test("");
  }
}
