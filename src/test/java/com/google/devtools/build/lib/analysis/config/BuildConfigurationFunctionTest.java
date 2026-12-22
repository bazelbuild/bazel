// Copyright 2022 The Bazel Authors. All rights reserved.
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
import static com.google.devtools.build.lib.skyframe.BzlLoadValue.keyForBuild;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.Provider;
import com.google.devtools.build.lib.packages.StarlarkProvider;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.rules.cpp.CppConfiguration;
import com.google.devtools.build.lib.rules.java.JavaConfiguration;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import com.google.testing.junit.testparameterinjector.TestParameters;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link BuildConfigurationFunction}'s special behaviors. */
@RunWith(TestParameterInjector.class)
public final class BuildConfigurationFunctionTest extends BuildViewTestCase {

  @Before
  public void setupMyInfo() throws Exception {
    scratch.file("myinfo/myinfo.bzl", "MyInfo = provider()");

    scratch.file("myinfo/BUILD");
  }

  private static StructImpl getMyInfoFromTarget(ConfiguredTarget configuredTarget)
      throws Exception {
    Provider.Key key =
        new StarlarkProvider.Key(
            keyForBuild(Label.parseCanonical("//myinfo:myinfo.bzl")), "MyInfo");
    return (StructImpl) configuredTarget.get(key);
  }

  private void writeAllowlistFile() throws Exception {
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = [
                "//test/...",
            ],
        )
        """);
  }

  private void writeBuildSettingsBzl() throws Exception {
    scratch.file(
        "test/build_settings.bzl",
        """
        BuildSettingInfo = provider(fields = ["value"])

        def _impl(ctx):
            return [BuildSettingInfo(value = ctx.build_setting_value)]

        string_flag = rule(implementation = _impl, build_setting = config.string(flag = True))
        """);
  }

  private String getMnemonic(ConfiguredTarget target) {
    return getConfiguration(target).getMnemonic();
  }

  @Test
  public void testHasHash() throws Exception {
    writeAllowlistFile();
    writeBuildSettingsBzl();
    scratch.file(
        "test/transitions.bzl",
        """
        def _foo_impl(settings, attr):
            return {"//test:foo": "transitioned"}

        foo_transition = transition(
            implementation = _foo_impl,
            inputs = [],
            outputs = ["//test:foo"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "foo_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(cfg = foo_transition),
            },
        )

        def _basic_impl(ctx):
            return []

        simple = rule(_basic_impl)
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:build_settings.bzl", "string_flag")
        load("//test:rules.bzl", "my_rule", "simple")

        string_flag(
            name = "foo",
            build_setting_default = "default",
        )

        my_rule(
            name = "test",
            dep = ":dep",
        )

        simple(name = "dep")
        """);

    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    @SuppressWarnings("unchecked")
    ConfiguredTarget dep =
        Iterables.getOnlyElement(
            (List<ConfiguredTarget>) getMyInfoFromTarget(test).getValue("dep"));

    assertThat(getMnemonic(dep))
        .endsWith(
            OutputPathMnemonicComputer.transitionDirectoryNameFragment(
                ImmutableList.of("//test:foo=transitioned")));
  }

  @Test
  public void avoidHashForInExplicitOutputPath() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/transitions.bzl",
        """
        def _opt_impl(settings, attr):
            return {"//command_line_option:compilation_mode": "opt"}

        opt_transition = transition(
            implementation = _opt_impl,
            inputs = [],
            outputs = ["//command_line_option:compilation_mode"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "opt_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(cfg = opt_transition),
            },
        )

        def _basic_impl(ctx):
            return []

        simple = rule(_basic_impl)
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "my_rule", "simple")

        my_rule(
            name = "test",
            dep = ":dep",
        )

        simple(name = "dep")
        """);

    useConfiguration("--compilation_mode=fastbuild");
    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getConfiguration(test).getMnemonic()).contains("fastbuild");
    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    @SuppressWarnings("unchecked")
    ConfiguredTarget dep =
        Iterables.getOnlyElement(
            (List<ConfiguredTarget>) getMyInfoFromTarget(test).getValue("dep"));

    assertThat(getConfiguration(dep).getMnemonic()).contains("opt");
    assertThat(getMnemonic(dep)).doesNotContain("-ST-");
  }

  @Test
  public void avoidHashForCpuUsedAsPlatformName() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/transitions.bzl",
        """
        def _cpu_impl(settings, attr):
            return {"//command_line_option:cpu": "alpha"}

        cpu_transition = transition(
            implementation = _cpu_impl,
            inputs = [],
            outputs = ["//command_line_option:cpu"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "cpu_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(cfg = cpu_transition),
            },
        )

        def _basic_impl(ctx):
            return []

        simple = rule(_basic_impl)
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "my_rule", "simple")

        my_rule(
            name = "test",
            dep = ":dep",
        )

        simple(name = "dep")
        """);

    // Without an explicit --platforms, the legacy heuristic names the output directory after the
    // CPU, which must thus not also contribute to the ST hash.
    useConfiguration("--cpu=k8", "--experimental_use_platforms_in_output_dir_legacy_heuristic");
    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).isEqualTo("k8-fastbuild");

    @SuppressWarnings("unchecked")
    ConfiguredTarget dep =
        Iterables.getOnlyElement(
            (List<ConfiguredTarget>) getMyInfoFromTarget(test).getValue("dep"));

    assertThat(getMnemonic(dep)).isEqualTo("alpha-fastbuild");
  }

  @Test
  public void abaAvoidsHash() throws Exception {
    writeAllowlistFile();
    writeBuildSettingsBzl();
    scratch.file(
        "test/transitions.bzl",
        """
        def _toggle_impl(settings, attr):
            if (settings["//test:foo"] != "default"):
                return {"//test:foo": "default"}
            else:
                return {"//test:foo": "transitioned"}

        toggle_foo_transition = transition(
            implementation = _toggle_impl,
            inputs = ["//test:foo"],
            outputs = ["//test:foo"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "toggle_foo_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(cfg = toggle_foo_transition),
            },
        )

        def _basic_impl(ctx):
            return []

        simple = rule(_basic_impl)
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:build_settings.bzl", "string_flag")
        load("//test:rules.bzl", "my_rule", "simple")

        string_flag(
            name = "foo",
            build_setting_default = "default",
        )

        my_rule(
            name = "test",
            dep = ":middle",
        )

        my_rule(
            name = "middle",
            dep = ":root",
        )

        simple(name = "root")
        """);

    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    @SuppressWarnings("unchecked")
    ConfiguredTarget middle =
        Iterables.getOnlyElement(
            (List<ConfiguredTarget>) getMyInfoFromTarget(test).getValue("dep"));

    assertThat(getMnemonic(middle))
        .endsWith(
            OutputPathMnemonicComputer.transitionDirectoryNameFragment(
                ImmutableList.of("//test:foo=transitioned")));

    @SuppressWarnings("unchecked")
    ConfiguredTarget root =
        Iterables.getOnlyElement(
            (List<ConfiguredTarget>) getMyInfoFromTarget(middle).getValue("dep"));

    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    assertThat(getConfiguration(test)).isEqualTo(getConfiguration(root));
    assertThat(getConfiguration(test)).isNotEqualTo(getConfiguration(middle));

    // This should be implied by everything else but as a final check....
    assertThat(getConfiguration(test).getMnemonic())
        .isEqualTo(getConfiguration(root).getMnemonic());
  }

  @Test
  public void testPlatformExplicitInOutputDir_withPlatformMappings() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/transitions.bzl",
        """
        def _platform_impl(settings, attr):
            return {"//command_line_option:platforms": [attr.platform]}

        platform_transition = transition(
            implementation = _platform_impl,
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "platform_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(),
            },
        )

        def _basic_impl(ctx):
            return []

        as_platform = rule(
            implementation = _basic_impl,
            cfg = platform_transition,
            attrs = {
                "platform": attr.label(default = "//platforms:alpha"),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "as_platform", "my_rule")

        my_rule(
            name = "test",
            dep = ":dep",
        )

        as_platform(
            name = "dep",
            platform = "//platforms:beta",
        )
        """);
    scratch.file(
        "platforms/BUILD",
        """
        platform(name = "alpha")

        platform(name = "beta")
        """);
    scratch.file(
        "tools/platform_mappings",
        "platforms:",
        "  //platforms:alpha",
        "    --cpu=alpha",
        "  //platforms:beta",
        "    --cpu=beta",
        "flags:",
        "  --cpu=alpha",
        "    //platforms:alpha",
        "  --cpu=beta",
        "    //platforms:beta");

    useConfiguration(
        "--compilation_mode=fastbuild",
        "--platforms=//platforms:alpha",
        "--platform_mappings=tools/platform_mappings",
        "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
        "--override_platform_cpu_name=//platforms:alpha=alpha",
        "--override_platform_cpu_name=//platforms:beta=beta");
    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).contains("alpha-fastbuild");
    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    ConfiguredTarget dep = (ConfiguredTarget) getMyInfoFromTarget(test).getValue("dep");

    assertThat(getMnemonic(dep)).contains("beta-fastbuild");
    assertThat(getMnemonic(dep)).doesNotContain("-ST-");

    // Verify platform_mappings applied properly
    assertThat(getConfiguration(test).getCpu()).isEqualTo("alpha");
    assertThat(getConfiguration(dep).getCpu()).isEqualTo("beta");
  }

  @Test
  public void testPlatformExplicitInOutputDir_withMorePlatformMappings() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/transitions.bzl",
        """
        def _platform_impl(settings, attr):
            return {"//command_line_option:platforms": [attr.platform]}

        platform_transition = transition(
            implementation = _platform_impl,
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")
        load("//test:transitions.bzl", "platform_transition")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(),
            },
        )

        def _basic_impl(ctx):
            return []

        as_platform = rule(
            implementation = _basic_impl,
            cfg = platform_transition,
            attrs = {
                "platform": attr.label(default = "//platforms:alpha"),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "as_platform", "my_rule")

        my_rule(
            name = "test",
            dep = ":dep",
        )

        as_platform(
            name = "dep",
            platform = "//platforms:beta",
        )
        """);
    scratch.file(
        "platforms/BUILD",
        """
        platform(name = "alpha")

        platform(name = "beta")
        """);

    // Test just wants to transition some options not usually explicitly in the output path
    // so if those options are changed/removed, just replace them here.
    scratch.file(
        "tools/platform_mappings",
        "platforms:",
        "  //platforms:alpha",
        "    --cpu=alpha",
        "    --use_ijars=false",
        "    --dynamic_mode=default",
        "  //platforms:beta",
        "    --cpu=beta",
        "    --use_ijars=true",
        "    --dynamic_mode=off");

    useConfiguration(
        "--compilation_mode=fastbuild",
        "--platforms=//platforms:alpha",
        "--platform_mappings=tools/platform_mappings",
        "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
        "--override_platform_cpu_name=//platforms:alpha=alpha",
        "--override_platform_cpu_name=//platforms:beta=beta");
    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).contains("alpha-fastbuild");
    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    ConfiguredTarget dep = (ConfiguredTarget) getMyInfoFromTarget(test).getValue("dep");

    assertThat(getMnemonic(dep)).contains("beta-fastbuild");
    assertThat(getMnemonic(dep)).doesNotContain("-ST-");

    // Verify platform_mappings applied properly
    assertThat(getConfiguration(test).getCpu()).isEqualTo("alpha");
    assertThat(getConfiguration(test).getFragment(CppConfiguration.class).getDynamicModeFlag())
        .isEqualTo(CppConfiguration.DynamicMode.DEFAULT);
    assertThat(getConfiguration(test).getFragment(JavaConfiguration.class).getUseIjars()).isFalse();
    assertThat(getConfiguration(dep).getCpu()).isEqualTo("beta");
    assertThat(getConfiguration(dep).getFragment(CppConfiguration.class).getDynamicModeFlag())
        .isEqualTo(CppConfiguration.DynamicMode.OFF);
    assertThat(getConfiguration(dep).getFragment(JavaConfiguration.class).getUseIjars()).isTrue();
  }

  @Test
  public void testPlatformExplicitInOutputDir_withExecConfigDep() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")

        def _impl(ctx):
            return MyInfo(dep = ctx.attr.dep)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(cfg = 'exec'),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "my_rule")

        my_rule(
            name = "test",
            dep = ":dep",
        )

        my_rule(
            name = "dep",
        )
        """);
    scratch.file(
        "platforms/BUILD",
        """
        platform(name = "alpha")
        """);

    useConfiguration(
        "--compilation_mode=fastbuild",
        "--platforms=//platforms:alpha",
        "--host_platform=//platforms:alpha",
        "--noexperimental_use_platforms_in_output_dir_legacy_heuristic",
        "--override_platform_cpu_name=//platforms:alpha=alpha-override");
    ConfiguredTarget test = getConfiguredTarget("//test");

    assertThat(getMnemonic(test)).contains("alpha-override-fastbuild");
    assertThat(getMnemonic(test)).doesNotContain("-ST-");

    ConfiguredTarget dep = (ConfiguredTarget) getMyInfoFromTarget(test).getValue("dep");

    // The platform name override is used in dep with exec config
    assertThat(getMnemonic(dep)).contains("alpha-override-opt-exec");
    assertThat(getMnemonic(dep)).doesNotContain("-ST-");
  }

  @Test
  @TestParameters({
    "{limitOutputDirToPlatforms: [],"
        + "t1Path: p1-fastbuild,"
        + "d1Path: p1-fastbuild,"
        + "d2Path: p2-opt-exec,"
        + "d3Path: p3-fastbuild}",
    "{limitOutputDirToPlatforms: [//platforms:p1],"
        + "t1Path: p1-fastbuild,"
        + "d1Path: p1-fastbuild,"
        + "d2Path: p2-opt-exec,"
        + "d3Path: p3_cpu-fastbuild}",
    "{limitOutputDirToPlatforms: [//platforms:p1, //platforms:p3],"
        + "t1Path: p1-fastbuild,"
        + "d1Path: p1-fastbuild,"
        + "d2Path: p2-opt-exec,"
        + "d3Path: p3-fastbuild}",
  })
  public void testLimitOutputDirToPlatforms(
      List<String> limitOutputDirToPlatforms,
      String t1Path,
      String d1Path,
      String d2Path,
      String d3Path)
      throws Exception {
    writeAllowlistFile();
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")

        def _p3_transition_impl(settings, attr):
            return {
                "//command_line_option:platforms": ["//platforms:p3"]
            }

        p3_transition = transition(
            implementation = _p3_transition_impl,
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )

        def _impl(ctx):
            d3 = ctx.attr.d3[0] if ctx.attr.d3 else None
            return MyInfo(d1 = ctx.attr.d1, d2 = ctx.attr.d2, d3 = d3)

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "d1": attr.label(),
                "d2": attr.label(cfg = 'exec'),
                "d3": attr.label(cfg = p3_transition),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "my_rule")

        my_rule(
            name = "t1",
            d1 = ":d1",
            d2 = ":d2",
            d3 = ":d3",
        )

        my_rule(name = "d1")
        my_rule(name = "d2")
        my_rule(name = "d3")
        """);
    scratch.file(
        "platforms/BUILD",
        """
        platform(name = "p1")
        platform(name = "p2")
        platform(name = "p3", flags = ["--cpu=p3_cpu"])
        """);
    useConfiguration(
        "--compilation_mode=fastbuild",
        "--platforms=//platforms:p1",
        "--cpu=p1_cpu",
        "--host_platform=//platforms:p2",
        "--host_cpu=p2_cpu",
        "--incompatible_limit_platforms_in_output_dir_to="
            + String.join(",", limitOutputDirToPlatforms));

    ConfiguredTarget t1 = getConfiguredTarget("//test:t1");
    assertThat(getMnemonic(t1)).isEqualTo(t1Path);

    ConfiguredTarget d1 = (ConfiguredTarget) getMyInfoFromTarget(t1).getValue("d1");
    assertThat(getMnemonic(d1)).isEqualTo(d1Path);

    ConfiguredTarget d2 = (ConfiguredTarget) getMyInfoFromTarget(t1).getValue("d2");
    assertThat(getMnemonic(d2)).isEqualTo(d2Path);

    ConfiguredTarget d3 = (ConfiguredTarget) getMyInfoFromTarget(t1).getValue("d3");
    assertThat(getMnemonic(d3)).contains(d3Path);
    // Neither p3 nor p3_cpu identifies the platform, as other packages can have a p3, and p3 isn't
    // the baseline platform, so the platform is in the hash.
    assertThat(getMnemonic(d3)).contains("-ST-");
  }

  private void writeSameNamedPlatforms() throws Exception {
    writeAllowlistFile();
    scratch.file(
        "a/BUILD",
        """
        constraint_setting(name = "flavor")
        constraint_value(name = "red", constraint_setting = ":flavor")
        constraint_value(name = "blue", constraint_setting = ":flavor")
        platform(name = "linux_x86_64", constraint_values = [":red"])
        """);
    scratch.file(
        "b/BUILD",
        """
        platform(name = "linux_x86_64", constraint_values = ["//a:blue"])
        """);
    scratch.file(
        "test/rules.bzl",
        """
        load("//myinfo:myinfo.bzl", "MyInfo")

        def _a_impl(settings, attr):
            return {"//command_line_option:platforms": ["//a:linux_x86_64"]}

        a_transition = transition(
            implementation = _a_impl,
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )

        def _b_impl(settings, attr):
            return {"//command_line_option:platforms": ["//b:linux_x86_64"]}

        b_transition = transition(
            implementation = _b_impl,
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )

        def _impl(ctx):
            return MyInfo(
                on_a = ctx.attr.on_a[0] if ctx.attr.on_a else None,
                on_b = ctx.attr.on_b[0] if ctx.attr.on_b else None,
                on_exec = ctx.attr.on_exec,
            )

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "on_a": attr.label(cfg = a_transition),
                "on_b": attr.label(cfg = b_transition),
                "on_exec": attr.label(cfg = "exec"),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load("//test:rules.bzl", "my_rule")

        my_rule(name = "top", on_a = ":dep", on_b = ":dep")
        my_rule(name = "exec_on_a", exec_compatible_with = ["//a:red"], on_exec = ":dep")
        my_rule(name = "exec_on_b", exec_compatible_with = ["//a:blue"], on_exec = ":dep")
        my_rule(name = "exec_on_host", on_exec = ":dep")
        my_rule(name = "dep")
        """);
  }

  private String getMnemonicOf(ConfiguredTarget target, String attr) throws Exception {
    return getMnemonic((ConfiguredTarget) getMyInfoFromTarget(target).getValue(attr));
  }

  @Test
  public void sameNamedPlatformsInLegacyHeuristic_getDistinctOutputDirectories() throws Exception {
    writeSameNamedPlatforms();
    useConfiguration(
        "--compilation_mode=fastbuild",
        "--experimental_use_platforms_in_output_dir_legacy_heuristic");

    ConfiguredTarget top = getConfiguredTarget("//test:top");
    String onA = getMnemonicOf(top, "on_a");
    String onB = getMnemonicOf(top, "on_b");

    assertThat(onA).startsWith("linux_x86_64-fastbuild-ST-");
    assertThat(onB).startsWith("linux_x86_64-fastbuild-ST-");
    assertThat(onA).isNotEqualTo(onB);
  }

  @Test
  public void baselinePlatformInLegacyHeuristic_keepsItsBareOutputDirectory() throws Exception {
    writeSameNamedPlatforms();
    useConfiguration(
        "--compilation_mode=fastbuild",
        "--platforms=//a:linux_x86_64",
        "--experimental_use_platforms_in_output_dir_legacy_heuristic");

    ConfiguredTarget top = getConfiguredTarget("//test:top");

    assertThat(getMnemonic(top)).isEqualTo("linux_x86_64-fastbuild");
    assertThat(getMnemonicOf(top, "on_a")).isEqualTo("linux_x86_64-fastbuild");
    assertThat(getMnemonicOf(top, "on_b")).startsWith("linux_x86_64-fastbuild-ST-");
  }

  @Test
  public void sameNamedExecPlatformsInLegacyHeuristic_getDistinctOutputDirectories()
      throws Exception {
    writeSameNamedPlatforms();
    useConfiguration(
        "--experimental_use_platforms_in_output_dir_legacy_heuristic",
        "--host_platform=//a:linux_x86_64",
        "--extra_execution_platforms=//a:linux_x86_64,//b:linux_x86_64");

    String onA = getMnemonicOf(getConfiguredTarget("//test:exec_on_a"), "on_exec");
    String onB = getMnemonicOf(getConfiguredTarget("//test:exec_on_b"), "on_exec");

    assertThat(onA).isEqualTo("linux_x86_64-opt-exec");
    assertThat(onB).startsWith("linux_x86_64-opt-exec-ST-");
  }

  @Test
  public void defaultHostPlatformInLegacyHeuristic_keepsBareExecOutputDirectory()
      throws Exception {
    writeSameNamedPlatforms();
    // The default is an alias, while exec configurations have the platform it points to.
    useConfiguration(
        "--experimental_use_platforms_in_output_dir_legacy_heuristic",
        "--host_platform=" + PlatformOptions.DEFAULT_HOST_PLATFORM);

    String onExec = getMnemonicOf(getConfiguredTarget("//test:exec_on_host"), "on_exec");

    assertThat(onExec).endsWith("-opt-exec");
  }

  @Test
  public void aliasedHostPlatformInLegacyHeuristic_hashesOnlyOtherExecPlatforms()
      throws Exception {
    writeSameNamedPlatforms();
    scratch.file("c/BUILD", "alias(name = 'linux_x86_64', actual = '//a:linux_x86_64')");
    useConfiguration(
        "--experimental_use_platforms_in_output_dir_legacy_heuristic",
        "--host_platform=//c:linux_x86_64",
        "--extra_execution_platforms=//b:linux_x86_64");

    String onA = getMnemonicOf(getConfiguredTarget("//test:exec_on_a"), "on_exec");
    String onB = getMnemonicOf(getConfiguredTarget("//test:exec_on_b"), "on_exec");

    assertThat(onA).isEqualTo("linux_x86_64-opt-exec");
    assertThat(onB).startsWith("linux_x86_64-opt-exec-ST-");
  }

  @Test
  public void testPlatformWithNoCPUConstraint_emptyTargetCpu() throws Exception {
    scratch.file(
        "platforms/BUILD",
        """
        platform(
            name = "no_cpu_platform",
        )
        """);
    scratch.file(
        "test/lib.bzl",
        """
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {
                "exec_deps": attr.label_list(cfg = "exec"),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":lib.bzl", "my_rule")
        my_rule(
            name = "parent",
            exec_deps = [":child"]
        )
        my_rule(name = "child")
        """);

    useConfiguration(
        "--incompatible_target_cpu_from_platform",
        "--platforms=//platforms:no_cpu_platform",
        "--extra_execution_platforms=//platforms:no_cpu_platform");

    BuildConfigurationValue config = getConfiguration(getConfiguredTarget("//test:parent"));
    assertThat(config.isExecConfiguration()).isFalse();
    assertThat(config.getMakeEnvironment()).containsEntry("TARGET_CPU", "");

    BuildConfigurationValue execConfig =
        getConfiguration(
            getDirectPrerequisite(getConfiguredTarget("//test:parent"), "//test:child"));

    assertThat(execConfig.isExecConfiguration()).isTrue();
    assertThat(execConfig.getMakeEnvironment()).containsEntry("TARGET_CPU", "");
  }
}
