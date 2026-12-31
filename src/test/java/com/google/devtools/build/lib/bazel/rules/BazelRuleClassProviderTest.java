// Copyright 2016 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.rules;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static com.google.devtools.build.lib.bazel.rules.BazelRuleClassProvider.pathOrDefault;
import static org.junit.Assume.assumeTrue;

import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ActionEnvironment;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider.RuleSet;
import com.google.devtools.build.lib.analysis.ShellConfiguration;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.Fragment;
import com.google.devtools.build.lib.analysis.config.FragmentClassSet;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.util.AnalysisTestUtil;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.bazel.rules.BazelRuleClassProvider.StrictActionEnvOptions;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.packages.RuleClass;
import com.google.devtools.build.lib.rules.config.ConfigRules;
import com.google.devtools.build.lib.rules.core.CoreRules;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.Options;
import java.util.HashSet;
import java.util.Set;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests consistency of {@link BazelRuleClassProvider}. */
@RunWith(JUnit4.class)
public class BazelRuleClassProviderTest extends BuildViewTestCase {

  private static void checkConfigConsistency(ConfiguredRuleClassProvider provider) {
    // Check that every fragment required by a rule is present.
    FragmentClassSet configurationFragments = provider.getFragmentRegistry().getAllFragments();
    for (RuleClass ruleClass : provider.getRuleClassMap().values()) {
      for (Class<?> fragment :
          ruleClass.getConfigurationFragmentPolicy().getRequiredConfigurationFragments()) {
        assertWithMessage(ruleClass.toString()).that(configurationFragments).contains(fragment);
      }
    }

    Set<Class<? extends FragmentOptions>> configOptions =
        provider.getFragmentRegistry().getOptionsClasses();
    for (Class<? extends Fragment> fragmentClass : configurationFragments) {
      // Check that every options class required for fragment creation is provided.
      for (Class<? extends FragmentOptions> options : Fragment.requiredOptions(fragmentClass)) {
        assertThat(configOptions).contains(options);
      }
    }
  }

  private static void checkModule(RuleSet top) {
    ConfiguredRuleClassProvider.Builder builder = new ConfiguredRuleClassProvider.Builder();
    builder.setToolsRepository(RepositoryName.BAZEL_TOOLS);
    Set<RuleSet> result = new HashSet<>();
    result.add(BazelRuleClassProvider.BAZEL_SETUP);
    collectTransitiveClosure(result, top);
    for (RuleSet module : result) {
      module.init(builder);
    }
    ConfiguredRuleClassProvider provider = builder.build();
    assertThat(provider).isNotNull();
    checkConfigConsistency(provider);
  }

  private static void collectTransitiveClosure(Set<RuleSet> result, RuleSet module) {
    if (result.add(module)) {
      for (RuleSet dep : module.requires()) {
        collectTransitiveClosure(result, dep);
      }
    }
  }

  @Test
  public void coreConsistency() {
    checkModule(CoreRules.INSTANCE);
  }

  @Test
  public void genericConsistency() {
    checkModule(GenericRules.INSTANCE);
  }

  @Test
  public void configConsistency() {
    checkModule(ConfigRules.INSTANCE);
  }

  @Test
  public void protoConsistency() {
    checkModule(BazelRuleClassProvider.PROTO_RULES);
  }

  @Test
  public void cppConsistency() {
    checkModule(CcRules.INSTANCE);
  }

  @Test
  public void javaConsistency() {
    checkModule(JavaRules.INSTANCE);
  }

  @Test
  public void pythonConsistency() {
    checkModule(BazelRuleClassProvider.PYTHON_RULES);
  }

  @Test
  public void androidConsistency() {
    checkModule(BazelRuleClassProvider.ANDROID_RULES);
  }

  @Test
  public void objcConsistency() {
    checkModule(ObjcRules.INSTANCE);
  }

  @Test
  public void toolchainConsistency() {
    checkModule(ToolchainRules.INSTANCE);
  }

  @Test
  public void strictActionEnv() throws Exception {
    if (OS.getCurrent() == OS.WINDOWS) {
      return;
    }

    BuildOptions options =
        BuildOptions.of(
            ImmutableList.of(
                CoreOptions.class, ShellConfiguration.Options.class, StrictActionEnvOptions.class),
            "--experimental_strict_action_env",
            "--action_env=FOO=bar");

    ActionEnvironment env = BazelRuleClassProvider.SHELL_ACTION_ENV.apply(options, OS.LINUX);
    assertThat(env.getFixedEnv()).containsEntry("PATH", "/bin:/usr/bin:/sbin:/usr/sbin");
    assertThat(env.getFixedEnv()).containsEntry("FOO", "bar");
  }

  @Test
  public void strictActionEnvUsesExecutionOs() throws Exception {
    BuildOptions options =
        BuildOptions.of(
            ImmutableList.of(
                CoreOptions.class, ShellConfiguration.Options.class, StrictActionEnvOptions.class),
            "--incompatible_strict_action_env");

    assertThat(BazelRuleClassProvider.SHELL_ACTION_ENV.apply(options, OS.LINUX).getFixedEnv())
        .containsEntry("PATH", "/bin:/usr/bin:/sbin:/usr/sbin");
    assertThat(BazelRuleClassProvider.SHELL_ACTION_ENV.apply(options, OS.WINDOWS).getFixedEnv())
        .containsEntry(
            "PATH",
            pathOrDefault(
                OS.WINDOWS,
                null,
                BazelRuleClassProvider.getShellExecutableForOs(
                    OS.WINDOWS, options.get(ShellConfiguration.Options.class))));
  }

  @Test
  public void nonStrictActionEnvIgnoresExecutionOs() throws Exception {
    BuildOptions options =
        BuildOptions.of(
            ImmutableList.of(
                CoreOptions.class, ShellConfiguration.Options.class, StrictActionEnvOptions.class),
            "--noincompatible_strict_action_env");

    ActionEnvironment hostEnv =
        BazelRuleClassProvider.SHELL_ACTION_ENV.apply(options, OS.getCurrent());
    for (OS os : OS.values()) {
      assertThat(BazelRuleClassProvider.SHELL_ACTION_ENV.apply(options, os)).isEqualTo(hostEnv);
    }
  }

  @Test
  public void actionEnvironmentFollowsExecutionPlatform() throws Exception {
    // --incompatible_strict_action_env is only available in Bazel.
    assumeTrue(analysisMock.isThisBazel());

    scratch.file(
        "platforms/BUILD",
        """
        platform(
            name = "linux",
            constraint_values = ["@platforms//os:linux"],
        )

        platform(
            name = "windows",
            constraint_values = ["@platforms//os:windows"],
        )

        constraint_value(
            name = "plan9",
            constraint_setting = "@platforms//os:os",
        )

        platform(
            name = "unknown_os",
            constraint_values = [":plan9"],
        )

        platform(name = "no_os")
        """);
    scratch.file(
        "test/defs.bzl",
        """
        def _impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".out")
            ctx.actions.run_shell(
                outputs = [out],
                command = "touch $1",
                arguments = [out.path],
                use_default_shell_env = True,
            )
            return [DefaultInfo(files = depset([out]))]

        my_rule = rule(implementation = _impl)
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":defs.bzl", "my_rule")

        my_rule(
            name = "on_linux",
            exec_compatible_with = ["@platforms//os:linux"],
        )

        my_rule(
            name = "on_windows",
            exec_compatible_with = ["@platforms//os:windows"],
        )

        my_rule(name = "anywhere")
        """);

    useConfiguration(
        "--incompatible_strict_action_env",
        "--extra_execution_platforms=//platforms:linux,//platforms:windows");
    assertThat(getDefaultShellPath("//test:on_linux")).isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin");
    assertThat(getDefaultShellPath("//test:on_windows"))
        .isEqualTo(pathOrDefault(OS.WINDOWS, null, getShellExecutableForOs(OS.WINDOWS)));

    // An OS that Bazel doesn't know about gets the generic Unix environment.
    useConfiguration(
        "--incompatible_strict_action_env", "--extra_execution_platforms=//platforms:unknown_os");
    assertThat(getDefaultShellPath("//test:anywhere")).isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin");

    // Without an OS constraint, the host OS decides.
    useConfiguration(
        "--incompatible_strict_action_env", "--extra_execution_platforms=//platforms:no_os");
    assertThat(getDefaultShellPath("//test:anywhere"))
        .isEqualTo(pathOrDefault(OS.getCurrent(), null, getShellExecutableForOs(OS.getCurrent())));
  }

  private String getDefaultShellPath(String label) throws Exception {
    var action = getGeneratingAction(getFilesToBuild(getConfiguredTarget(label)).getSingleton());
    return ((SpawnAction) action).getEnvironment().getFixedEnv().get("PATH");
  }

  private PathFragment getShellExecutableForOs(OS os) {
    return BazelRuleClassProvider.getShellExecutableForOs(
        os, targetConfig.getOptions().get(ShellConfiguration.Options.class));
  }

  @Test
  public void pathOrDefaultOnUnix() {
    assertThat(pathOrDefault(OS.LINUX, null, null)).isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin");
    assertThat(pathOrDefault(OS.LINUX, "/not/bin", null))
        .isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin");
    assertThat(pathOrDefault(OS.OPENBSD, null, null))
        .isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin:/usr/local/bin");
    assertThat(pathOrDefault(OS.FREEBSD, null, null))
        .isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin:/usr/local/bin");
    assertThat(pathOrDefault(OS.NETBSD, null, null))
        .isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin:/usr/pkg/bin");
    assertThat(pathOrDefault(OS.DARWIN, null, null)).isEqualTo("/bin:/usr/bin:/sbin:/usr/sbin");
  }

  @Test
  public void pathOrDefaultOnWindows() {
    String defaultWindowsPath = "";
    String systemRoot = System.getenv("SYSTEMROOT");
    if (Strings.isNullOrEmpty(systemRoot)) {
      systemRoot = "C:\\Windows";
    }
    defaultWindowsPath += ";" + systemRoot;
    defaultWindowsPath += ";" + systemRoot + "\\System32";
    defaultWindowsPath += ";" + systemRoot + "\\System32\\WindowsPowerShell\\v1.0";
    assertThat(pathOrDefault(OS.WINDOWS, null, null)).isEqualTo(defaultWindowsPath);
    assertThat(pathOrDefault(OS.WINDOWS, "C:/mypath", null))
        .isEqualTo(defaultWindowsPath + ";C:/mypath");
    assertThat(pathOrDefault(OS.WINDOWS, "C:/mypath", PathFragment.create("D:/foo/shell")))
        .isEqualTo("D:\\foo" + defaultWindowsPath + ";C:/mypath");
  }

  @Test
  public void optionsAlsoApplyToHost() throws Exception {
    BuildOptions options = targetConfig.getOptions().clone();
    var strictActionEnvOptions = options.get(StrictActionEnvOptions.class);
    if (strictActionEnvOptions == null) {
      // This Bazel build doesn't include StrictActionEnvOptions. Nothing to test.
      return;
    }
    strictActionEnvOptions.setUseStrictActionEnv(true);

    StrictActionEnvOptions h =
        AnalysisTestUtil.execOptions(options, skyframeExecutor, reporter)
            .get(StrictActionEnvOptions.class);

    assertThat(h.getUseStrictActionEnv()).isTrue();
  }

  @Test
  public void getShellExecutableUnset() {
    assertThat(determineShellExecutable(OS.LINUX, null))
        .isEqualTo(PathFragment.create("/bin/bash"));
    assertThat(determineShellExecutable(OS.FREEBSD, null))
        .isEqualTo(PathFragment.create("/usr/local/bin/bash"));
    assertThat(determineShellExecutable(OS.OPENBSD, null))
        .isEqualTo(PathFragment.create("/usr/local/bin/bash"));
    assertThat(determineShellExecutable(OS.WINDOWS, null))
        .isEqualTo(PathFragment.create("C:/msys64/usr/bin/bash.exe"));
  }

  @Test
  public void getShellExecutableIfSet() {
    PathFragment binBash = PathFragment.create("/bin/bash");
    assertThat(determineShellExecutable(OS.LINUX, binBash))
        .isEqualTo(PathFragment.create("/bin/bash"));
    assertThat(determineShellExecutable(OS.FREEBSD, binBash))
        .isEqualTo(PathFragment.create("/bin/bash"));
    assertThat(determineShellExecutable(OS.OPENBSD, binBash))
        .isEqualTo(PathFragment.create("/bin/bash"));
    assertThat(determineShellExecutable(OS.WINDOWS, binBash))
        .isEqualTo(PathFragment.create("/bin/bash"));
  }

  private static PathFragment determineShellExecutable(OS os, PathFragment executableOption) {
    ShellConfiguration.Options options = Options.getDefaults(ShellConfiguration.Options.class);
    options.setShellExecutable(executableOption);
    return BazelRuleClassProvider.getShellExecutableForOs(os, options);
  }
}
