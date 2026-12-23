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
package com.google.devtools.build.lib.analysis.config;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.common.testing.EqualsTester;
import com.google.devtools.build.lib.analysis.PlatformConfiguration;
import com.google.devtools.build.lib.analysis.config.BuildOptions.MapBackedChecksumCache;
import com.google.devtools.build.lib.analysis.config.BuildOptions.OptionsChecksumCache;
import com.google.devtools.build.lib.analysis.util.AnalysisTestUtil;
import com.google.devtools.build.lib.analysis.util.ConfigurationTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsClass;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import net.starlark.java.eval.StarlarkList;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link BuildConfigurationValue}. */
@RunWith(TestParameterInjector.class)
public final class BuildConfigurationValueTest extends ConfigurationTestCase {

  @Test
  public void testBasics() throws Exception {
    if (analysisMock.isThisBazel()) {
      return;
    }

    BuildConfigurationValue config = create("--cpu=piii");
    String outputDirPrefix =
        outputBase
            + "/execroot/"
            + LabelConstants.MAIN_REPO_DIR_NAME
            + "/blaze-out/.*piii-fastbuild";

    assertThat(config.getOutputDirectory().getRoot().toString()).matches(outputDirPrefix);
    assertThat(config.getBinDirectory().getRoot().toString()).matches(outputDirPrefix + "/bin");
    assertThat(config.getTestLogsDirectory().getRoot().toString())
        .matches(outputDirPrefix + "/testlogs");
  }

  @Test
  public void testPlatformSuffix() throws Exception {
    if (analysisMock.isThisBazel()) {
      return;
    }

    BuildConfigurationValue config = create("--platform_suffix=test");
    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(
            String.format(
                "%s/execroot/%s/blaze-out/.*%s-fastbuild-test",
                outputBase, LabelConstants.MAIN_REPO_DIR_NAME, config.getCpu()));
  }

  @Test
  public void testEnvironment() throws Exception {
    if (analysisMock.isThisBazel()) {
      return;
    }

    ImmutableMap<String, String> env = create().getLocalShellEnvironment();
    assertThat(env).containsEntry("LANG", "en_US");
    assertThat(env).containsKey("PATH");
    assertThat(env.get("PATH")).contains("/bin:/usr/bin");
  }

  @Test
  public void testCaching() {
    CoreOptions a = Options.getDefaults(CoreOptions.class);
    CoreOptions b = Options.getDefaults(CoreOptions.class);
    // The String representations of the CoreOptions must be equal even if these are
    // different objects, if they were created with the same options (no options in this case).
    assertThat(b.toString()).isEqualTo(a.toString());
    assertThat(b.checksum()).isEqualTo(a.checksum());
  }

  @Test
  public void testTargetEnvironment() throws Exception {
    BuildConfigurationValue oneEnvConfig = create("--target_environment=//foo");
    assertThat(oneEnvConfig.getTargetEnvironments()).containsExactly(Label.parseCanonical("//foo"));

    BuildConfigurationValue twoEnvsConfig =
        create("--target_environment=//foo", "--target_environment=//bar");
    assertThat(twoEnvsConfig.getTargetEnvironments())
        .containsExactly(Label.parseCanonical("//foo"), Label.parseCanonical("//bar"));

    BuildConfigurationValue noEnvsConfig = create();
    assertThat(noEnvsConfig.getTargetEnvironments()).isEmpty();
  }

  @Test
  public void testGlobalMakeVariableOverride() throws Exception {
    assertThat(create().getMakeEnvironment()).containsEntry("COMPILATION_MODE", "fastbuild");
    BuildConfigurationValue config = create("--define", "COMPILATION_MODE=fluttershy");
    assertThat(config.getMakeEnvironment()).containsEntry("COMPILATION_MODE", "fluttershy");
  }

  @Test
  public void testTargetCpuFromCpuFlag() throws Exception {
    BuildConfigurationValue config =
        create(
            "--noincompatible_target_cpu_from_platform",
            "--cpu=piii",
            "--platforms=" + TestConstants.PLATFORM_LABEL);
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "piii");
  }

  @Test
  public void testTargetCpuFromPlatform() throws Exception {
    BuildConfigurationValue config =
        create(
            "--cpu=piii",
            "--platforms=" + TestConstants.PLATFORM_LABEL,
            "--incompatible_target_cpu_from_platform");
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "x86_64");
  }

  @Test
  public void testTargetCpuFromPlatformWithCpuMapping() throws Exception {
    BuildConfigurationValue config =
        create(
            "--cpu=piii",
            "--platforms=" + TestConstants.PLATFORM_LABEL,
            "--incompatible_target_cpu_from_platform",
            "--override_platform_cpu_name=" + TestConstants.PLATFORM_LABEL + "=new_cpu");
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "new_cpu");
  }

  @Test
  public void testTargetCpuFromPlatform_multipleCpuMappings_lastOneWins() throws Exception {
    BuildConfigurationValue config =
        create(
            "--cpu=piii",
            "--platforms=" + TestConstants.PLATFORM_LABEL,
            "--incompatible_target_cpu_from_platform",
            "--override_platform_cpu_name=" + TestConstants.PLATFORM_LABEL + "=new_cpu_1",
            "--override_platform_cpu_name=" + TestConstants.PLATFORM_LABEL + "=new_cpu_2");
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "new_cpu_2");
  }

  @Test
  public void testTargetCpuFromPlatform_platformFlagsAppendedAndDeduplicated() throws Exception {
    scratch.overwriteFile(
        "test_platforms/BUILD",
        "platform(",
        "    name = 'custom',",
        "    flags = [",
        "       " + " '--override_platform_cpu_name=//test_platforms:custom=platform_override',",
        "    ],",
        ")");
    BuildConfigurationValue config =
        create(
            "--platforms=//test_platforms:custom",
            "--override_platform_cpu_name=//test_platforms:other=foo",
            "--override_platform_cpu_name=//test_platforms:custom=cli_override");

    // The platform flags should be appended to CLI flags rather than replacing them,
    // and duplicate entries for the same platform label should be replaced by the latest override.
    assertThat(config.getOptions().get(CoreOptions.class).getOverridePlatformCpuName())
        .containsExactly(
            Maps.immutableEntry(Label.parseCanonicalUnchecked("//test_platforms:other"), "foo"),
            Maps.immutableEntry(
                Label.parseCanonicalUnchecked("//test_platforms:custom"), "platform_override"))
        .inOrder();
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "platform_override");
  }

  @Test
  public void testExecConfigTargetCpuFromPlatform() throws Exception {
    BuildConfigurationValue config =
        createExec(
            "--cpu=x86_64",
            "--host_platform=" + TestConstants.PIII_PLATFORM_LABEL,
            "--incompatible_target_cpu_from_platform");
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "x86_32");
  }

  @Test
  public void testExecConfigTargetCpuFromPlatformWithCpuMapping() throws Exception {
    BuildConfigurationValue config =
        createExec(
            "--cpu=x86_64",
            "--host_platform=" + TestConstants.PIII_PLATFORM_LABEL,
            "--incompatible_target_cpu_from_platform",
            "--override_platform_cpu_name=" + TestConstants.PIII_PLATFORM_LABEL + "=new_cpu");
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "new_cpu");
  }

  @Test
  public void testGetBuildOptionDetails() throws Exception {
    // Directly defined options:
    assertThat(create("-c", "dbg").getBuildOptionDetails().getOptionValue("compilation_mode"))
        .isEqualTo(CompilationMode.DBG);
    assertThat(create("-c", "opt").getBuildOptionDetails().getOptionValue("compilation_mode"))
        .isEqualTo(CompilationMode.OPT);

    // Options defined in a fragment:
    assertThat(create("--force_pic").getBuildOptionDetails().getOptionValue("force_pic"))
        .isEqualTo(Boolean.TRUE);
    assertThat(create("--noforce_pic").getBuildOptionDetails().getOptionValue("force_pic"))
        .isEqualTo(Boolean.FALSE);

    // Legitimately null option:
    assertThat(create().getBuildOptionDetails().getOptionValue("test_filter")).isNull();
  }

  @Test
  public void testConfigFragmentsAreShareableAcrossConfigurations() throws Exception {
    // Note we can't use any fragments that load files (e.g. CROSSTOOL) because those get
    // Skyframe-invalidated between create() calls.
    BuildConfigurationValue config1 = create("--javacopt=foo");
    BuildConfigurationValue config2 = create("--javacopt=bar");
    BuildConfigurationValue config3 = create("--toolchain_resolution_debug=.*");
    // Shared because all platform options are the same:
    assertThat(config1.getFragment(PlatformConfiguration.class))
        .isSameInstanceAs(config2.getFragment(PlatformConfiguration.class));
    // Distinct because the platform options differ:
    assertThat(config1.getFragment(PlatformConfiguration.class))
        .isNotSameInstanceAs(config3.getFragment(PlatformConfiguration.class));
  }

  @Test
  public void testCommandLineVariables() throws Exception {
    BuildConfigurationValue config =
        create("--define", "a=b/c:d", "--define", "b=FOO", "--define", "DEFUN=Nope");
    assertThat(config.getCommandLineBuildVariables().get("a")).isEqualTo("b/c:d");
    assertThat(config.getCommandLineBuildVariables().get("b")).isEqualTo("FOO");
    assertThat(config.getCommandLineBuildVariables().get("DEFUN")).isEqualTo("Nope");
  }

  // Regression test for bug #2518997:
  // "--define in blazerc overrides --define from command line"
  @Test
  public void testCommandLineVariablesOverride() throws Exception {
    BuildConfigurationValue config = create("--define", "a=b", "--define", "a=c");
    assertThat(config.getCommandLineBuildVariables().get("a")).isEqualTo("c");
  }

  @Test
  public void testNormalization_definesWithDifferentNames() throws Exception {
    BuildConfigurationValue config = create("--define", "a=1", "--define", "b=2");
    CoreOptions options = config.getOptions().get(CoreOptions.class);
    assertThat(options.getNormalizedCommandLineBuildVariables())
        .containsExactly("a", "1", "b", "2");
  }

  @Test
  public void testNormalization_definesWithSameName() throws Exception {
    BuildConfigurationValue config = create("--define", "a=1", "--define", "a=2");
    CoreOptions options = config.getOptions().get(CoreOptions.class);
    assertThat(options.getNormalizedCommandLineBuildVariables()).containsExactly("a", "2");
    assertThat(config).isEqualTo(create("--define", "a=2"));
  }

  // This is really a test of option parsing, not command-line variable
  // semantics.
  @Test
  public void testCommandLineVariablesWithFunnyCharacters() throws Exception {
    BuildConfigurationValue config =
        create(
            "--define", "foo=#foo",
            "--define", "comma=a,b",
            "--define", "space=foo bar",
            "--define", "thing=a \"quoted\" thing",
            "--define", "qspace=a\\ quoted\\ space",
            "--define", "#a=pounda");
    assertThat(config.getCommandLineBuildVariables().get("foo")).isEqualTo("#foo");
    assertThat(config.getCommandLineBuildVariables().get("comma")).isEqualTo("a,b");
    assertThat(config.getCommandLineBuildVariables().get("space")).isEqualTo("foo bar");
    assertThat(config.getCommandLineBuildVariables().get("thing")).isEqualTo("a \"quoted\" thing");
    assertThat(config.getCommandLineBuildVariables().get("qspace")).isEqualTo("a\\ quoted\\ space");
    assertThat(config.getCommandLineBuildVariables().get("#a")).isEqualTo("pounda");
  }

  @Test
  public void testExecDefine_isAllowedByDefault() throws Exception {
    BuildConfigurationValue cfg = createExec("--define=foo=bar");
    assertThat(cfg.getCommandLineBuildVariables().get("foo")).isEqualTo("bar");
  }

  @Test
  public void testExecDefine_isIgnoredIfExcludedAndNotAllowed() throws Exception {
    BuildConfigurationValue cfg =
        createExec("--define=foo=bar", "--experimental_exclude_defines_from_exec_config=true");
    assertThat(cfg.getCommandLineBuildVariables()).doesNotContainKey("foo");
  }

  @Test
  public void testExecDefine_isPropagatedIfAllowedByFlag() throws Exception {
    BuildConfigurationValue cfg =
        createExec(
            "--define=foo=bar",
            "--experimental_exclude_defines_from_exec_config=true",
            "--experimental_propagate_custom_flag=foo",
            "--define=baz=qux");
    assertThat(cfg.getCommandLineBuildVariables()).containsEntry("foo", "bar");
    assertThat(cfg.getCommandLineBuildVariables()).doesNotContainEntry("baz", "qux");
  }

  @Test
  public void testExecStarlarkFlag_isDisallowedByDefault() throws Exception {
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        def _impl(ctx):
            return []

        bool_flag = rule(
            implementation = _impl,
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "my_starlark_flag/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "bool_flag")

        bool_flag(
            name = "starlark_flag",
            build_setting_default = False,
        )
        """);
    BuildConfigurationValue cfg =
        createExec(ImmutableMap.of("//my_starlark_flag:starlark_flag", "true"));
    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//my_starlark_flag:starlark_flag")))
        .isNull();
  }

  @Test
  public void testExecStarlarkFlag_isIgnoredIfExcludedAndNotAllowed() throws Exception {
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        def _impl(ctx):
            return []

        bool_flag = rule(
            implementation = _impl,
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "my_starlark_flag/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "bool_flag")

        bool_flag(
            name = "starlark_flag",
            build_setting_default = False,
        )
        """);
    BuildConfigurationValue cfg =
        createExec(
            ImmutableMap.of("//my_starlark_flag:starlark_flag", "true"),
            "--experimental_exclude_starlark_flags_from_exec_config=true");
    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//my_starlark_flag:starlark_flag")))
        .isNull();
  }

  @Test
  public void testExecStarlarkFlag_isPropagatedIfAllowedByFlag() throws Exception {
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        def _impl(ctx):
            return []

        bool_flag = rule(
            implementation = _impl,
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "my_starlark_flag/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "bool_flag")

        bool_flag(
            name = "starlark_flag",
            build_setting_default = False,
        )

        bool_flag(
            name = "other_starlark_flag",
            build_setting_default = False,
        )
        """);
    BuildConfigurationValue cfg =
        createExec(
            ImmutableMap.of(
                "//my_starlark_flag:starlark_flag",
                "true",
                "//my_starlark_flag:other_starlark_flag",
                "true"),
            "--experimental_exclude_starlark_flags_from_exec_config=true",
            // Verify that labels are parsed rather than compared as strings by specifying the
            // label in non-canonical form.
            "--experimental_propagate_custom_flag=@//my_starlark_flag:starlark_flag");
    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//my_starlark_flag:starlark_flag")))
        .isEqualTo("true");
    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//my_starlark_flag:other_starlark_flag")))
        .isNull();
  }

  @Test
  public void testExecStarlarkFlag_isPropagatedByTargetPattern() throws Exception {
    scratch.file("my_starlark_flag/BUILD");
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        bool_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.bool(flag = True),
        )
        """);
    scratch.file(
        "flags_to_propagate/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "bool_flag")
        bool_flag(
            name = "include_me",
            build_setting_default = False,
        )
        """);
    scratch.file(
        "flags_to_reset/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "bool_flag")
        bool_flag(
            name = "exclude_me",
            build_setting_default = False,
        )
        """);

    BuildConfigurationValue cfg =
        createExec(
            ImmutableMap.of(
                "//flags_to_propagate:include_me", "true", "//flags_to_reset:exclude_me", "true"),
            "--experimental_exclude_starlark_flags_from_exec_config=true",
            "--experimental_propagate_custom_flag=//flags_to_propagate/...");

    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//flags_to_propagate:include_me")))
        .isEqualTo("true");
    assertThat(
            cfg.getOptions()
                .getStarlarkOptions()
                .get(Label.parseCanonicalUnchecked("//flags_to_reset:exclude_me")))
        .isNull();
  }

  @Test
  public void starlarkFlagExecScopes(@TestParameter boolean propagateByDefault) throws Exception {
    scratch.file("my_starlark_flag/BUILD");
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(), "on_leave_scope": attr.string()},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "string_flag")
        string_flag(
            name = "default_scope",
            build_setting_default = "default",
        )
        string_flag(
            name = "target_scope",
            build_setting_default = "default",
            scope = "target",
        )
        string_flag(
            name = "universal_scope",
            build_setting_default = "default",
            scope = "universal",
        )
        string_flag(
            name = "flag_in_exec_config_set_to_another_value",
            build_setting_default = "default",
            scope = "target",
            on_leave_scope = "another_value"
        )
        string_flag(
            name = "flag_in_exec_config_set_to_default",
            build_setting_default = "default",
            scope = "target",
            on_leave_scope = "default"
        )
        string_flag(
            name = "project_scope",
            build_setting_default = "default",
            scope = "project",
        )
        string_flag(
            name = "platform_scope",
            build_setting_default = "default",
            scope = "platform",
        )
        string_flag(
            name = "another_flag",
            build_setting_default = "default",
        )
        string_flag(
            name = "flag_in_exec_config_reference_another_flag_value",
            build_setting_default = "default",
            scope = "exec:--//test:another_flag",
        )
        """);

    BuildOptions targetOptions =
        parseBuildOptions(
            ImmutableMap.of(
                "//test:default_scope",
                "custom",
                "//test:target_scope",
                "custom",
                "//test:universal_scope",
                "custom",
                "//test:project_scope",
                "custom",
                "//test:platform_scope",
                "custom",
                "//test:flag_in_exec_config_set_to_another_value",
                "target_value",
                "//test:flag_in_exec_config_set_to_default",
                "target_value",
                "//test:flag_in_exec_config_reference_another_flag_value",
                "target_value"),
            "--experimental_exclude_starlark_flags_from_exec_config="
                + (propagateByDefault ? "false" : "true"));

    BuildOptions execOptions =
        AnalysisTestUtil.execOptions(targetOptions, skyframeExecutor, reporter);

    if (propagateByDefault) {
      assertThat(execOptions.getStarlarkOptions())
          .containsExactly(
              Label.parseCanonicalUnchecked(
                  "//test:universal_scope"), // Universal survives all transitions, of course.
              "custom",
              Label.parseCanonicalUnchecked(
                  "//test:project_scope"), // This is just asserting that project scope survives the
              // exec transition.  If we had changed project scope,
              // this flag wouldn't be present.
              "custom",
              Label.parseCanonicalUnchecked("//test:default_scope"),
              "custom");
    } else {
      // //test:flag_in_exec_config_set_to_default and
      // //test:flag_in_exec_config_reference_another_flag_value take values equal to their
      // defaults.
      assertThat(execOptions.getStarlarkOptions())
          .containsExactly(
              Label.parseCanonicalUnchecked(
                  "//test:universal_scope"), // Universal survives all transitions, of course.
              "custom",
              Label.parseCanonicalUnchecked(
                  "//test:project_scope"), // This is just asserting that project scope survives the
              // exec transition.  If we had changed project scope,
              // this flag wouldn't be present.
              "custom",
              Label.parseCanonicalUnchecked("//test:flag_in_exec_config_set_to_another_value"),
              "another_value");
    }
  }

  @Test
  public void starlarkFlagExecScope_usesReferencedValue(
      @TestParameter boolean setReferencedFlag, @TestParameter boolean allowsMultiple)
      throws Exception {
    scratch.file(
        "test/flags.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True, allow_multiple = %s),
            attrs = {"scope": attr.string()},
        )
        """
            .formatted(allowsMultiple ? "True" : "False"));
    scratch.file(
        "test/BUILD",
        """
        load(":flags.bzl", "string_flag")
        string_flag(
            name = "flag",
            build_setting_default = "flag-default",
            scope = "exec:--//aliases:other",
        )
        """);
    scratch.file(
        "other/BUILD",
        """
        load("//test:flags.bzl", "string_flag")
        string_flag(name = "flag", build_setting_default = "other-default")
        """);
    scratch.file("aliases/BUILD", "alias(name = 'other', actual = '//other:flag')");
    ImmutableMap.Builder<String, Object> values = ImmutableMap.builder();
    values.put("//test:flag", allowsMultiple ? ImmutableList.of("custom") : "custom");
    if (setReferencedFlag) {
      values.put("//other:flag", allowsMultiple ? ImmutableList.of("explicit") : "explicit");
    }
    BuildOptions targetOptions =
        parseBuildOptions(
            values.buildOrThrow(), "--experimental_exclude_starlark_flags_from_exec_config=true");

    BuildOptions execOptions =
        AnalysisTestUtil.execOptions(targetOptions, skyframeExecutor, reporter);

    String expected = setReferencedFlag ? "explicit" : "other-default";
    assertThat(execOptions.getStarlarkOptions())
        .containsEntry(
            Label.parseCanonicalUnchecked("//test:flag"),
            allowsMultiple ? StarlarkList.immutableOf(expected) : expected);
    if (!setReferencedFlag) {
      assertThat(targetOptions.getStarlarkOptions())
          .doesNotContainKey(Label.parseCanonicalUnchecked("//other:flag"));
    }
  }

  @Test
  public void starlarkFlagExecScope_hostFlagAliasAtFlagDefault_unsetsFlag(
      @TestParameter boolean allowsMultiple) throws Exception {
    scratch.file(
        "test/flags.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True, allow_multiple = %s),
            attrs = {"scope": attr.string()},
        )
        """
            .formatted(allowsMultiple ? "True" : "False"));
    scratch.file(
        "test/BUILD",
        """
        load(":flags.bzl", "string_flag")
        string_flag(
            name = "flag",
            build_setting_default = "default",
            scope = "exec:--//test:host_flag",
        )
        string_flag(name = "host_flag", build_setting_default = "default")
        """);
    BuildOptions targetOptions =
        parseBuildOptions(
            ImmutableMap.of("//test:flag", allowsMultiple ? ImmutableList.of("custom") : "custom"),
            "--experimental_exclude_starlark_flags_from_exec_config=true",
            "--flag_alias=host_flag=//test:host_flag");

    BuildOptions execOptions =
        AnalysisTestUtil.execOptions(targetOptions, skyframeExecutor, reporter);

    assertThat(execOptions.getStarlarkOptions())
        .doesNotContainKey(Label.parseCanonicalUnchecked("//test:flag"));
  }

  @Test
  public void starlarkFlagOnLeaveScope_allowsMultiple(@TestParameter boolean onLeaveScopeIsDefault)
      throws Exception {
    scratch.file(
        "test/flags.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True, allow_multiple = True),
            attrs = {"scope": attr.string(), "on_leave_scope": attr.string()},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":flags.bzl", "string_flag")
        string_flag(
            name = "flag",
            build_setting_default = "default",
            scope = "target",
            on_leave_scope = "%s",
        )
        """
            .formatted(onLeaveScopeIsDefault ? "default" : "exec"));
    BuildOptions targetOptions =
        parseBuildOptions(
            ImmutableMap.of("//test:flag", ImmutableList.of("custom")),
            "--experimental_exclude_starlark_flags_from_exec_config=true");

    BuildOptions execOptions =
        AnalysisTestUtil.execOptions(targetOptions, skyframeExecutor, reporter);

    Label flag = Label.parseCanonicalUnchecked("//test:flag");
    if (onLeaveScopeIsDefault) {
      assertThat(execOptions.getStarlarkOptions()).doesNotContainKey(flag);
    } else {
      assertThat(execOptions.getStarlarkOptions())
          .containsEntry(flag, StarlarkList.immutableOf("exec"));
    }
  }

  @Test
  public void starlarkFlagExecScopes_take_precedence_over_custom_overrides() throws Exception {
    scratch.file("my_starlark_flag/BUILD");
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(values = ["target", "universal", "platform"])},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//my_starlark_flag:rule_defs.bzl", "string_flag")
        string_flag(
            name = "default_scope",
            build_setting_default = "default",
        )
        string_flag(
            name = "target_scope",
            build_setting_default = "default",
            scope = "target",
        )
        string_flag(
            name = "platform_scope",
            build_setting_default = "default",
            scope = "platform",
        )
        """);

    BuildConfigurationValue execConfig =
        createExec(
            ImmutableMap.of(
                "//test:default_scope",
                "custom",
                "//test:target_scope",
                "custom",
                "//test:platform_scope",
                "custom"),
            "--experimental_exclude_starlark_flags_from_exec_config=true",
            "--experimental_propagate_custom_flag=//test:target_scope",
            "--experimental_propagate_custom_flag=//test:platform_scope",
            "--experimental_propagate_custom_flag=//test:default_scope");

    assertThat(execConfig.getOptions().getStarlarkOptions())
        .containsExactly(Label.parseCanonicalUnchecked("//test:default_scope"), "custom");
  }

  @Test
  public void labelFlagExecScopes(@TestParameter boolean propagateByDefault) throws Exception {
    scratch.file(
        "test/BUILD",
        """
        label_flag(
            name = "default_scope",
            build_setting_default = "//foo",
        )
        label_flag(
            name = "target_scope",
            build_setting_default = "//foo",
            scope = "target",
        )
        label_flag(
            name = "universal_scope",
            build_setting_default = "//foo",
            scope = "universal",
        )
        """);

    BuildConfigurationValue execConfig =
        createExec(
            ImmutableMap.of(
                "//test:default_scope",
                "//custom",
                "//test:target_scope",
                "//custom",
                "//test:universal_scope",
                "//custom"),
            "--experimental_exclude_starlark_flags_from_exec_config="
                + (propagateByDefault ? "false" : "true"));

    if (propagateByDefault) {
      assertThat(execConfig.getOptions().getStarlarkOptions())
          .containsExactly(
              Label.parseCanonicalUnchecked("//test:universal_scope"),
              "//custom",
              Label.parseCanonicalUnchecked("//test:default_scope"),
              "//custom");
    } else {
      assertThat(execConfig.getOptions().getStarlarkOptions())
          .containsExactly(Label.parseCanonicalUnchecked("//test:universal_scope"), "//custom");
    }
  }

  @Test
  public void ruleDefinedDefaultScope(
      @TestParameter boolean propagateByDefault, @TestParameter boolean parseFromCommandLine)
      throws Exception {
    scratch.file("my_starlark_flag/BUILD");
    scratch.file(
        "my_starlark_flag/rule_defs.bzl",
        """
        target_scoped_by_rule_definition = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "target")},
        )
        universal_scoped_by_rule_definition = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "universal")},
        )
        project_scoped_by_rule_definition = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string(default = "project")},
        )
        default_scoped_by_rule_definition = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string()},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(
            "//my_starlark_flag:rule_defs.bzl",
            "target_scoped_by_rule_definition",
            "universal_scoped_by_rule_definition",
            "project_scoped_by_rule_definition",
            "default_scoped_by_rule_definition",
        )
        target_scoped_by_rule_definition(
            name = "target_scope",
            build_setting_default = "default",
        )
        universal_scoped_by_rule_definition(
            name = "universal_scope",
            build_setting_default = "default",
        )
        project_scoped_by_rule_definition(
            name = "project_scope",
            build_setting_default = "default",
        )
        default_scoped_by_rule_definition(
            name = "default_scope",
            build_setting_default = "default",
        )
        """);

    BuildOptions targetOptions =
        parseFromCommandLine
            ? skyframeExecutor.createBuildOptionsForTesting(
                reporter,
                ImmutableList.<String>builder()
                    .addAll(TestConstants.PRODUCT_SPECIFIC_FLAGS)
                    .add(
                        "--//test:target_scope=custom",
                        "--//test:universal_scope=custom",
                        "--//test:project_scope=custom",
                        "--//test:default_scope=custom",
                        "--experimental_exclude_starlark_flags_from_exec_config="
                            + (propagateByDefault ? "false" : "true"))
                    .build())
            : parseBuildOptions(
                ImmutableMap.of(
                    "//test:target_scope",
                    "custom",
                    "//test:universal_scope",
                    "custom",
                    "//test:project_scope",
                    "custom",
                    "//test:default_scope",
                    "custom"),
                "--experimental_exclude_starlark_flags_from_exec_config="
                    + (propagateByDefault ? "false" : "true"));

    BuildOptions execOptions =
        AnalysisTestUtil.execOptions(targetOptions, skyframeExecutor, reporter);

    if (propagateByDefault) {
      assertThat(execOptions.getStarlarkOptions())
          .containsExactly(
              Label.parseCanonicalUnchecked("//test:default_scope"),
              "custom",
              Label.parseCanonicalUnchecked("//test:universal_scope"),
              "custom",
              Label.parseCanonicalUnchecked("//test:project_scope"),
              "custom");
    } else {
      assertThat(execOptions.getStarlarkOptions())
          .containsExactly(
              Label.parseCanonicalUnchecked("//test:universal_scope"),
              "custom",
              Label.parseCanonicalUnchecked("//test:project_scope"),
              "custom");
    }
  }

  @Test
  public void testHostCompilationModeDefault() throws Exception {
    BuildConfigurationValue cfg = createExec();
    assertThat(cfg.getCompilationMode()).isEqualTo(CompilationMode.OPT);
  }

  @Test
  public void testHostCompilationModeNonDefault() throws Exception {
    BuildConfigurationValue cfg = createExec("--host_compilation_mode=dbg");
    assertThat(cfg.getCompilationMode()).isEqualTo(CompilationMode.DBG);
  }

  @Test
  public void testIncompatibleMergeGenfilesDirectory() throws Exception {
    BuildConfigurationValue target = create("--incompatible_merge_genfiles_directory");
    BuildConfigurationValue exec = createExec("--incompatible_merge_genfiles_directory");
    assertThat(target.getGenfilesDirectory()).isEqualTo(target.getBinDirectory());
    assertThat(exec.getGenfilesDirectory()).isEqualTo(exec.getBinDirectory());
  }

  private ImmutableList<BuildConfigurationValue> getTestConfigurations() throws Exception {
    return ImmutableList.of(
        create(),
        create("--cpu=piii"),
        create("--javacopt=foo"),
        create("--platform_suffix=-test"),
        create("--target_environment=//foo", "--target_environment=//bar"),
        create("--incompatible_merge_genfiles_directory"),
        create(
            "--define",
            "foo=#foo",
            "--define",
            "comma=a,b",
            "--define",
            "space=foo bar",
            "--define",
            "thing=a \"quoted\" thing",
            "--define",
            "qspace=a\\ quoted\\ space",
            "--define",
            "#a=pounda"));
  }

  @Test
  public void testCodec() throws Exception {
    // Unnecessary ImmutableList.copyOf apparently necessary to choose non-varargs constructor.
    new SerializationTester(ImmutableList.copyOf(getTestConfigurations()))
        .addDependency(FileSystem.class, getScratch().getFileSystem())
        .addDependency(OptionsChecksumCache.class, new MapBackedChecksumCache())
        .setVerificationFunction(BuildConfigurationValueTest::verifyDeserialized)
        .runTests();
  }

  @Test
  public void testKeyCodec() throws Exception {
    new SerializationTester(
            getTestConfigurations().stream()
                .map(BuildConfigurationValue::getKey)
                .collect(ImmutableList.toImmutableList()))
        .addDependency(OptionsChecksumCache.class, new MapBackedChecksumCache())
        .runTests();
  }

  @Test
  public void testPlatformInOutputDir_legacy_defaultPlatform() throws Exception {
    BuildConfigurationValue config =
        create(
            "--experimental_use_platforms_in_output_dir_legacy_heuristic",
            "--cpu=k8");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/k8-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_legacy_withPlatform() throws Exception {
    scratch.file("platform/BUILD", "platform(name = 'alpha')");
    BuildConfigurationValue config =
        create(
            "--experimental_use_platforms_in_output_dir_legacy_heuristic",
            "--platforms=//platform:alpha");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/alpha-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_legacy_withSlashInPlatformName() throws Exception {
    scratch.file("platform/BUILD", "platform(name = 'alpha/beta')");
    BuildConfigurationValue config =
        create(
            "--experimental_use_platforms_in_output_dir_legacy_heuristic",
            "--platforms=//platform:alpha/beta");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/alpha_beta-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_defaultPlatform() throws Exception {
    BuildConfigurationValue config =
        create(
            "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
            "--cpu=k8");
    // See tests of these flags with platform_mappings for more realistic results.
    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/platform-\\w*-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_withPlatform() throws Exception {
    scratch.file("platform/BUILD", "platform(name = 'alpha')");
    BuildConfigurationValue config =
        create(
            "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
            "--platforms=//platform:alpha");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/platform-\\w*-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_withPlatformAndMatchingOverride() throws Exception {
    scratch.file("platform/BUILD", "platform(name = 'alpha')");
    BuildConfigurationValue config =
        create(
            "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
            "--override_platform_cpu_name=//platform:alpha=alpha",
            "--platforms=//platform:alpha");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/alpha-fastbuild");
  }

  @Test
  public void testPlatformInOutputDir_withPlatformAndNonMatchingOverride() throws Exception {
    scratch.file("platform/BUILD", "platform(name = 'alpha')");
    BuildConfigurationValue config =
        create(
            "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
            "--override_platform_cpu_name=//platform:beta=beta",
            "--platforms=//platform:alpha");

    assertThat(config.getOutputDirectory().getRoot().toString())
        .matches(".*/[^/]+-out/platform-\\w*-fastbuild");
  }

  @Test
  public void testConfigurationEquality() throws Exception {
    // Note that, in practice, test_arg should not be used as a no-op argument; however,
    // these configurations are never trimmed nor even used to build targets so not an issue.
    new EqualsTester()
        .addEqualityGroup(
            createRaw(parseBuildOptions("--test_arg=1a"), "k8"),
            createRaw(parseBuildOptions("--test_arg=1a"), "k8"))
        // Different BuildOptions means non-equal
        .addEqualityGroup(createRaw(parseBuildOptions("--test_arg=1b"), "k8"))
        .addEqualityGroup(createRaw(parseBuildOptions("--test_arg=2"), "k8"))
        // Different transitionDirectoryNameFragment means non-equal
        .addEqualityGroup(createRaw(parseBuildOptions("--test_arg=3"), "k8"))
        .addEqualityGroup(createRaw(parseBuildOptions("--test_arg=3"), "arm"))
        .addEqualityGroup(createRaw(parseBuildOptions("--test_arg=3"), "risc"))
        .testEquals();
  }

  @Test
  public void mnemonicDependsOnBaseline_stHash() throws Exception {
    BuildOptions baseline = parseBuildOptions();
    BuildOptions withDefine = parseBuildOptions("--define=a=b");
    BuildOptions withOpt = parseBuildOptions("-c", "opt");

    // Options equal to the baseline: no ST-hash.
    assertThat(createConfigurationWithBaseline(withDefine, withDefine).mnemonicDependsOnBaseline())
        .isFalse();
    // A hashed option differs from the baseline: ST-hash.
    assertThat(createConfigurationWithBaseline(baseline, withDefine).mnemonicDependsOnBaseline())
        .isTrue();
    // Only an explicit-in-output-path option differs: still no ST-hash.
    assertThat(createConfigurationWithBaseline(baseline, withOpt).mnemonicDependsOnBaseline())
        .isFalse();
  }

  /** Options that consult the baseline while contributing nothing to the mnemonic. */
  @OptionsClass
  public abstract static class BaselineConsultingOptions extends FragmentOptions {
    @Override
    public void processForOutputPathMnemonic(OutputDirectoriesContext ctx) {
      var _ = ctx.getBaseline(CoreOptions.class);
    }
  }

  @Test
  public void mnemonicDependsOnBaseline_optionsConsultBaseline() throws Exception {
    BuildOptions options =
        parseBuildOptions().toBuilder()
            .addFragmentOptions(Options.getDefaults(BaselineConsultingOptions.class))
            .build();

    OutputPathMnemonicComputer.Result result =
        OutputPathMnemonicComputer.computeMnemonic(options, options);

    // No ST-hash (options equal the baseline), yet the options looked at the baseline.
    assertThat(result.mnemonic()).doesNotContain("ST-");
    assertThat(result.dependsOnBaseline()).isTrue();
  }

  /**
   * Partial verification of deserialized BuildConfigurationValue.
   *
   * <p>Direct comparison of deserialized to subject doesn't work because Fragment classes do not
   * implement equals. This runs the part of BuildConfigurationValue.equals that has equals
   * definitions.
   */
  private static void verifyDeserialized(
      BuildConfigurationValue subject, BuildConfigurationValue deserialized) {
    assertThat(deserialized.getOptions()).isEqualTo(subject.getOptions());
  }
}
