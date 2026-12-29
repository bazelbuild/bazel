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
package com.google.devtools.build.lib.analysis.config.transitions;

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CommonOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.analysis.util.MockRule;
import com.google.devtools.build.lib.testutil.TestRuleClassProvider;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link NoConfigTransition}. */
@RunWith(JUnit4.class)
public class NoConfigTransitionTest extends BuildViewTestCase {
  // Custom rule that self-transitions to NoConfigTransition.
  private static final MockRule NO_CONFIG_RULE =
      () ->
          MockRule.define(
              "no_config_rule", (builder, env) -> builder.cfg(NoConfigTransition.getFactory()));

  @Override
  protected ConfiguredRuleClassProvider createRuleClassProvider() {
    ConfiguredRuleClassProvider.Builder builder =
        new ConfiguredRuleClassProvider.Builder().addRuleDefinition(NO_CONFIG_RULE);
    TestRuleClassProvider.addStandardRules(builder);
    return builder.build();
  }

  @Test
  public void preventsConfiguredTargetForking() throws Exception {
    // Write a custom Starlark rule that arbitrarily transitions its configuration. Have two
    // instances of that rule transition to different configurations and each depend on the same
    // no_config_rule. We expect there to be only one instance of the no_config_rule.
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = [
                "//...",
            ],
        )
        """);
    scratch.file(
        "foo/defs.bzl",
        """
        # Define the flag to transition on:
        FlagInfo = provider(fields = {"value": "The value."})
        custom_flag = rule(
            implementation = lambda ctx: FlagInfo(value = ctx.build_setting_value),
            build_setting = config.string(flag = True),
        )

        # Define the transitioning rule:
        my_transition = transition(
            implementation = lambda settings, attr: {"//foo:my_flag": attr.flag_value},
            inputs = [],
            outputs = ["//foo:my_flag"],
        )

        transition_rule = rule(
            implementation = lambda ctx: [],
            cfg = my_transition,
            attrs = {
                "flag_value": attr.string(),
                "dep": attr.label(),
            },
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        load(":defs.bzl", "custom_flag", "transition_rule")

        custom_flag(
            name = "my_flag",
            build_setting_default = "default flag value",
        )

        no_config_rule(name = "config_free_target")

        transition_rule(
            name = "parent1",
            dep = ":config_free_target",
            flag_value = "parent1 setting",
        )

        transition_rule(
            name = "parent2",
            dep = ":config_free_target",
            flag_value = "parent2 different setting",
        )
        """);

    ConfiguredTarget parent1 = getConfiguredTarget("//foo:parent1");
    ConfiguredTarget parent2 = getConfiguredTarget("//foo:parent2");

    assertThat(parent1.getConfigurationKey()).isNotEqualTo(parent2.getConfigurationKey());
    assertThat(getDirectPrerequisite(parent1, "//foo:config_free_target"))
        .isSameInstanceAs(getDirectPrerequisite(parent2, "//foo:config_free_target"));
  }

  @Test
  public void preventsConfiguredTargetForkingOnCoreOptions() throws Exception {
    // Ideally NoConfigTransition would contain empty BuildOptions. In practice it keeps CoreOptions
    // because core Blaze logic reads CoreOptions (see NoConfigTransition for details). Crucially,
    // it contains CoreOptions default values - not the values inherited from the source config,
    // except for the analysis phase flags. So we still expect config forking to be impossible.
    scratch.overwriteFile(
        "tools/allowlists/function_transition_allowlist/BUILD",
        """
        package_group(
            name = "function_transition_allowlist",
            packages = [
                "//...",
            ],
        )
        """);
    scratch.file(
        "foo/defs.bzl",
        """
        def _my_transition_impl(settings, attr):
            return {"//command_line_option:features": [attr.feature]}

        my_transition = transition(
            implementation = _my_transition_impl,
            inputs = [],
            outputs = ["//command_line_option:features"],
        )

        transition_features_rule = rule(
            implementation = lambda ctx: [],
            cfg = my_transition,
            attrs = {
                "feature": attr.string(),
                "dep": attr.label(),
            },
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        load(":defs.bzl", "transition_features_rule")

        no_config_rule(name = "config_free_target")

        transition_features_rule(
            name = "parent1",
            dep = ":config_free_target",
            feature = "one",
        )

        transition_features_rule(
            name = "parent2",
            dep = ":config_free_target",
            feature = "two",
        )
        """);

    ConfiguredTarget parent1 = getConfiguredTarget("//foo:parent1");
    ConfiguredTarget parent2 = getConfiguredTarget("//foo:parent2");

    // Sanity check: ensure the flag we're changing is actually in CoreOptions. If you're moving the
    // flag out of CoreOptions, replace it with another CoreOptions flag.
    assertThat(
            parent1
                .getConfigurationKey()
                .getOptions()
                .get(CoreOptions.class)
                .getClass()
                .getMethod("getDefaultFeatures"))
        .isNotNull();
    assertThat(parent1.getConfigurationKey()).isNotEqualTo(parent2.getConfigurationKey());
    assertThat(getDirectPrerequisite(parent1, "//foo:config_free_target"))
        .isSameInstanceAs(getDirectPrerequisite(parent2, "//foo:config_free_target"));
  }

  @Test
  public void defaultAnalysisPhaseFlags_noForking() throws Exception {
    BuildOptions noConfigOptions = CommonOptions.noConfigOptions(targetConfig.getOptions());
    assertThat(noConfigOptions.hasNoConfig()).isTrue();

    useConfiguration("--features=foo");
    assertThat(CommonOptions.noConfigOptions(targetConfig.getOptions()))
        .isSameInstanceAs(noConfigOptions);
  }

  @Test
  public void inheritsAnalysisPhaseFlags() throws Exception {
    useConfiguration(
        "--nocheck_visibility",
        "--verbose_visibility_errors",
        "--experimental_enforce_transitive_visibility",
        "--noincompatible_check_testonly_for_output_files",
        "--features=foo");

    BuildOptions noConfigOptions = CommonOptions.noConfigOptions(targetConfig.getOptions());
    assertThat(noConfigOptions.hasNoConfig()).isTrue();
    assertThat(CommonOptions.isNoConfigOptions(noConfigOptions)).isTrue();
    assertThat(CommonOptions.isNoConfigOptions(targetConfig.getOptions())).isFalse();
    CoreOptions noConfigCore = noConfigOptions.get(CoreOptions.class);
    assertThat(noConfigCore.getCheckVisibility()).isFalse();
    assertThat(noConfigCore.getVerboseVisibilityErrors()).isTrue();
    assertThat(noConfigCore.getEnforceTransitiveVisibility()).isTrue();
    assertThat(noConfigCore.getCheckTestonlyForOutputFiles()).isFalse();
    // Only the analysis phase flags are inherited.
    assertThat(noConfigCore.getDefaultFeatures()).isEmpty();
    assertThat(CommonOptions.noConfigOptions(targetConfig.getOptions()))
        .isSameInstanceAs(noConfigOptions);
    // Exec transition propagates all four analysis phase flags, so target and exec configs share
    // the exact same no-config configuration without forking.
    assertThat(CommonOptions.noConfigOptions(execConfig.getOptions()))
        .isSameInstanceAs(noConfigOptions);
  }

  @Test
  public void analysisPhaseFlagVariants_haveDistinctOutputDirectories() throws Exception {
    // The exec transition propagates the analysis phase flags, but the execution platform's flags
    // change one of them. The no-config target is thus reached in two variants of the no-config
    // configuration.
    scratch.file(
        "foo/defs.bzl",
        """
        def _gen_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".txt")
            ctx.actions.write(out, "constant")
            return [DefaultInfo(files = depset([out]))]

        gen = rule(implementation = _gen_impl)

        consumer = rule(
            implementation = lambda ctx: [],
            attrs = {"dep": attr.label(cfg = config.none())},
        )

        exec_parent = rule(
            implementation = lambda ctx: [],
            attrs = {"exec_dep": attr.label(cfg = "exec")},
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        load(":defs.bzl", "consumer", "exec_parent", "gen")

        platform(
            name = "exec_platform",
            flags = ["--verbose_visibility_errors"],
        )

        gen(name = "gen")

        consumer(
            name = "consumer",
            dep = ":gen",
        )

        exec_parent(
            name = "exec_parent",
            exec_dep = ":consumer",
        )
        """);
    useConfiguration("--extra_execution_platforms=//foo:exec_platform");

    ConfiguredTarget gen =
        getDirectPrerequisite(getConfiguredTarget("//foo:consumer"), "//foo:gen");
    ConfiguredTarget execConsumer =
        getDirectPrerequisite(getConfiguredTarget("//foo:exec_parent"), "//foo:consumer");
    ConfiguredTarget variantGen = getDirectPrerequisite(execConsumer, "//foo:gen");

    assertThat(gen.getConfigurationKey()).isNotEqualTo(variantGen.getConfigurationKey());
    Artifact out = getOnlyElement(getFilesToBuild(gen).toList());
    Artifact variantOut = getOnlyElement(getFilesToBuild(variantGen).toList());
    assertThat(out.getRoot().getExecPath().getParentDirectory().getBaseName())
        .isEqualTo("fastbuild-noconfig");
    assertThat(variantOut.getRoot().getExecPath().getParentDirectory().getBaseName())
        .matches("fastbuild-noconfig-ST-[0-9a-f]{12}");
  }

  @Test
  public void checkVisibility_doesNotAffectOutputDirectory() throws Exception {
    // Skycache reuses entries uploaded with --check_visibility in builds with --nocheck_visibility,
    // so the output directory of the no-config configuration must not depend on it.
    scratch.file(
        "foo/defs.bzl",
        """
        def _gen_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".txt")
            ctx.actions.write(out, "constant")
            return [DefaultInfo(files = depset([out]))]

        gen = rule(implementation = _gen_impl)

        consumer = rule(
            implementation = lambda ctx: [],
            attrs = {"dep": attr.label(cfg = config.none())},
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        load(":defs.bzl", "consumer", "gen")

        gen(name = "gen")

        consumer(
            name = "consumer",
            dep = ":gen",
        )
        """);
    useConfiguration("--nocheck_visibility");

    ConfiguredTarget gen =
        getDirectPrerequisite(getConfiguredTarget("//foo:consumer"), "//foo:gen");

    assertThat(gen.getConfigurationKey().getOptions().get(CoreOptions.class).getCheckVisibility())
        .isFalse();
    Artifact out = getOnlyElement(getFilesToBuild(gen).toList());
    assertThat(out.getRoot().getExecPath().getParentDirectory().getBaseName())
        .isEqualTo("fastbuild-noconfig");
  }

  @Test
  public void checkVisibility_appliesWithoutConfiguration() throws Exception {
    scratch.file(
        "private/BUILD",
        """
        constraint_setting(
            name = "setting",
            visibility = ["//visibility:private"],
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        constraint_value(
            name = "value",
            constraint_setting = "//private:setting",
        )
        """);

    reporter.removeHandler(failFastHandler);
    assertThat(getConfiguredTarget("//foo:value")).isNull();
    assertContainsEvent("Visibility error:");

    eventCollector.clear();
    useConfiguration("--nocheck_visibility");
    ConfiguredTarget value = getConfiguredTarget("//foo:value");
    assertThat(value).isNotNull();
    assertThat(value.getConfigurationKey().getOptions().hasNoConfig()).isTrue();
    assertDoesNotContainEvent("Visibility error:");
  }
}
