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

package com.google.devtools.build.lib.starlarkbuildapi;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.docgen.annot.DocCategory;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.StarlarkSet;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.eval.StarlarkValue;

/** Interface for a configuration object which holds information about the build environment. */
@StarlarkBuiltin(
    name = "configuration",
    category = DocCategory.BUILTIN,
    doc =
        "This object holds information about the environment in which the build is running. See the"
            + " <a href='https://bazel.build/extending/rules#configurations'>Rules page</a> for"
            + " more on the general concept of configurations.")
public interface BuildConfigurationApi extends StarlarkValue {

  @StarlarkMethod(name = "bin_dir", structField = true, documented = false)
  @Deprecated
  FileRootApi getBinDir();

  @StarlarkMethod(name = "genfiles_dir", structField = true, documented = false)
  @Deprecated
  FileRootApi getGenfilesDir();

  @StarlarkMethod(
      name = "host_path_separator",
      structField = true,
      doc =
          """
          Deprecated: This returns the path separator for the OS on which Bazel runs, which may
          differ from the execution platforms for actions registered by this rule. Instead, use
          <code>ctx.target_platform_has_constraint</code> to check for
          <code>@platforms//os:windows</code>, possibly in a dependency with
          <code>cfg = "exec"</code>.
          <p>Returns the separator for PATH environment variable, which is ':' on Unix.
          """)
  @Deprecated
  String getHostPathSeparator();

  @StarlarkMethod(
      name = "default_shell_env",
      structField = true,
      doc =
          "A dictionary representing the static local shell environment. It maps variables "
              + "to their values (strings). This environment is computed for the OS Bazel runs on, "
              + "so with <code>--incompatible_strict_action_env</code> it may differ from the "
              + "environment that <code>use_default_shell_env = True</code> gives an action, "
              + "which is computed for the OS of the action's execution platform.")
  @Deprecated // Use getActionEnvironment instead.
  ImmutableMap<String, String> getLocalShellEnvironment();

  @StarlarkMethod(
      name = "test_env",
      structField = true,
      doc =
          "A dictionary containing user-specified test environment variables and their values, as"
              + " set by the <code>--test_env</code> options. DO NOT USE! This is not the complete"
              + " environment!")
  ImmutableMap<String, String> getTestEnv();

  @StarlarkMethod(
      name = "coverage_enabled",
      structField = true,
      doc =
          "A boolean that tells whether code coverage is enabled for this run. Note that this does"
              + " not compute whether a specific rule should be instrumented for code coverage data"
              + " collection. For that, see the <a"
              + " href=\"../builtins/ctx.html#coverage_instrumented\"><code>ctx.coverage_instrumented</code></a>"
              + " function.")
  boolean isCodeCoverageEnabled();

  @StarlarkMethod(
      name = "short_id",
      structField = true,
      doc =
          """
          A short identifier for this configuration understood by the <code>config</code> and \
          </code>query</code> subcommands. \

          <p>Use this to distinguish different configurations for the same target in a way that \
          is friendly to humans and tool usage, for example in an aspect used by an IDE. \
          Keep in mind the following caveats: \
          <ul> \
            <li>The value may differ across Bazel versions, including patch releases. \
            <li>The value encodes the value of <b>every</b> flag, including those that aren't \
                otherwise relevant for the current target and may thus invalidate caches more \
                frequently. \
          </ul>
          """)
  String getShortId();

  @StarlarkMethod(name = "stamp_binaries", documented = false, useStarlarkThread = true)
  boolean stampBinariesForStarlark(StarlarkThread thread) throws EvalException;

  @StarlarkMethod(
      name = "is_tool_configuration",
      doc = "Returns true when building in the tool (exec) configuration.")
  boolean isToolConfiguration();

  @StarlarkMethod(
      name = "has_separate_genfiles_directory",
      documented = false,
      useStarlarkThread = true)
  boolean hasSeparateGenfilesDirectoryForStarlark(StarlarkThread thread) throws EvalException;

  /**
   * @deprecated Always returns false; the sibling repository layout no longer exists.
   */
  @Deprecated
  @StarlarkMethod(
      name = "is_sibling_repository_layout",
      documented = false,
      useStarlarkThread = true)
  boolean isSiblingRepositoryLayoutForStarlark(StarlarkThread thread) throws EvalException;

  @StarlarkMethod(name = "runfiles_enabled", documented = false, useStarlarkThread = true)
  boolean runfilesEnabledForStarlark(StarlarkThread thread) throws EvalException;

  @StarlarkMethod(name = "disabled_features", documented = false, useStarlarkThread = true)
  StarlarkSet<String> getDisabledFeatures(StarlarkThread thread) throws EvalException;
}
