// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ShellConfiguration.Options;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.util.AnalysisTestUtil;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.vfs.PathFragment;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Unit tests for {@link ShellConfiguration}.
 */
@RunWith(JUnit4.class)
public class ShellConfigurationTest extends BuildViewTestCase {

  @Test
  public void optionsAlsoApplyToHost() throws Exception {
    BuildOptions options = targetConfig.getOptions().clone();
    options.get(Options.class).setShellExecutable(PathFragment.create("/my/shell/binary"));

    ShellConfiguration.Options execOptions =
        AnalysisTestUtil.execOptions(options, skyframeExecutor, reporter)
            .get(ShellConfiguration.Options.class);
    assertThat(execOptions.getShellExecutable()).isEqualTo(PathFragment.create("/my/shell/binary"));
  }

  @Test
  public void shellExecutableTargetAlsoAppliesToHost() throws Exception {
    BuildOptions options = targetConfig.getOptions().clone();
    options.get(Options.class).setShellExecutableTarget(Label.parseCanonical("//shell:bash"));

    ShellConfiguration.Options execOptions =
        AnalysisTestUtil.execOptions(options, skyframeExecutor, reporter)
            .get(ShellConfiguration.Options.class);
    assertThat(execOptions.getShellExecutableTarget())
        .isEqualTo(Label.parseCanonical("//shell:bash"));
  }

  private void writeShellAndUsers() throws Exception {
    scratch.file(
        "shell/BUILD",
        """
        filegroup(
            name = "bash",
            srcs = ["bash.exe"],
            data = ["msys-2.0.dll"],
            visibility = ["//visibility:private"],
        )

        filegroup(
            name = "two_files",
            srcs = ["bash.exe", "msys-2.0.dll"],
        )

        genrule(
            name = "own_package",
            outs = ["own_package.txt"],
            cmd = "touch $@",
        )
        """);
    scratch.file(
        "pkg/defs.bzl",
        """
        def _impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".txt")
            ctx.actions.run_shell(outputs = [out], command = "touch " + out.path)
            return [DefaultInfo(files = depset([out]))]

        shell_rule = rule(implementation = _impl)
        """);
    scratch.file(
        "pkg/BUILD",
        """
        load(":defs.bzl", "shell_rule")

        genrule(
            name = "gen",
            outs = ["gen.txt"],
            cmd = "touch $@",
        )

        shell_rule(name = "starlark")
        """);
  }

  private Action actionFor(String label) throws Exception {
    return getGeneratingAction(getFilesToBuild(getConfiguredTarget(label)).getSingleton());
  }

  @Test
  public void shellExecutableTargetRunsShellActionsWithTheShellAsInput() throws Exception {
    writeShellAndUsers();
    useConfiguration("--shell_executable_target=//shell:bash");

    for (String label : new String[] {"//pkg:gen", "//pkg:starlark"}) {
      Action action = actionFor(label);
      assertThat(((SpawnAction) action).getArguments().get(0)).isEqualTo("shell/bash.exe");
      assertThat(ActionsTestUtil.prettyArtifactNames(action.getInputs()))
          .containsAtLeast("shell/bash.exe", "shell/msys-2.0.dll");
    }
  }

  @Test
  public void shellExecutableTargetUnsetKeepsTheShellPath() throws Exception {
    writeShellAndUsers();
    useConfiguration("--shell_executable=/bin/myshell");

    for (String label : new String[] {"//pkg:gen", "//pkg:starlark"}) {
      Action action = actionFor(label);
      assertThat(((SpawnAction) action).getArguments().get(0)).isEqualTo("/bin/myshell");
      assertThat(ActionsTestUtil.prettyArtifactNames(action.getInputs()))
          .containsNoneOf("shell/bash.exe", "shell/msys-2.0.dll");
    }
  }

  @Test
  public void shellExecutableTargetPackageKeepsTheShellPath() throws Exception {
    writeShellAndUsers();
    useConfiguration("--shell_executable=/bin/myshell", "--shell_executable_target=//shell:bash");

    Action action = actionFor("//shell:own_package");
    assertThat(((SpawnAction) action).getArguments().get(0)).isEqualTo("/bin/myshell");
  }

  @Test
  public void shellExecutableTargetMustBeExecutable() throws Exception {
    writeShellAndUsers();
    useConfiguration("--shell_executable_target=//shell:two_files");
    reporter.removeHandler(failFastHandler);

    getConfiguredTarget("//pkg:gen");

    assertContainsEvent("--shell_executable_target=//shell:two_files is not an executable target");
  }
}
