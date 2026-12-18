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

import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptionConverters.LabelConverter;
import com.google.devtools.build.lib.analysis.config.Fragment;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.config.RequiresOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.OptionsUtils.PathFragmentConverter;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsClass;
import java.util.Map;
import java.util.Optional;
import java.util.function.Function;
import javax.annotation.Nullable;

/** A configuration fragment that tells where the shell is. */
@RequiresOptions(options = {ShellConfiguration.Options.class})
public class ShellConfiguration extends Fragment {

  private static Map<OS, PathFragment> shellExecutables;

  private static Function<Options, PathFragment> optionsBasedDefault;

  /**
   * Injects a function for retrieving the default sh path from build options, and a map for
   * locating the correct sh executable given a set of target constraints.
   */
  public static void injectShellExecutableFinder(
      Function<Options, PathFragment> shellFromOptionsFinder, Map<OS, PathFragment> osToShellMap) {
    // It'd be nice not to have to set a global static field. But there are so many disparate calls
    // to getShellExecutables() (in both the build's analysis phase and in the run command) that
    // feeding this through instance variables is unwieldy. Fortunately this info is a function of
    // the Blaze implementation and not something that might change between builds.
    optionsBasedDefault = shellFromOptionsFinder;
    shellExecutables = osToShellMap;
  }

  @Nullable private final PathFragment defaultShellExecutableFromOptions;
  @Nullable private final Label shellExecutableTarget;

  public ShellConfiguration(BuildOptions buildOptions) {
    Options options = buildOptions.get(Options.class);
    this.defaultShellExecutableFromOptions = optionsBasedDefault.apply(options);
    this.shellExecutableTarget = options.getShellExecutableTarget();
  }

  static Optional<PathFragment> getShellExecutable(OS os) {
    return Optional.ofNullable(shellExecutables.get(os));
  }

  /* Returns the default shell from build options if set explicitly. */
  @Nullable
  PathFragment getOptionsBasedDefault() {
    return defaultShellExecutableFromOptions;
  }

  /** Returns the target set by {@code --shell_executable_target}, or null. */
  @Nullable
  public Label getShellExecutableTarget() {
    return shellExecutableTarget;
  }

  /** An option that tells Bazel where the shell is. */
  @OptionsClass
  public abstract static class Options extends FragmentOptions {
    @Option(
        name = "shell_executable",
        converter = PathFragmentConverter.class,
        defaultValue = "null",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.LOADING_AND_ANALYSIS},
        help =
            """
            Absolute path to the shell executable for Bazel to use. If this is unset, but the
            `BAZEL_SH` environment variable is set on the first Bazel invocation (that starts
            up a Bazel server), Bazel uses that. If neither is set, Bazel uses a hard-coded
            default path depending on the OS of the action's execution platform, or the OS
            Bazel runs on if the platform has no `@platforms//os` constraint:
            - Windows: `C:/msys64/usr/bin/bash.exe`
            - FreeBSD and OpenBSD: `/usr/local/bin/bash`
            - All others: `/bin/bash`.

            Note that using a shell that is not compatible with `bash` may lead
            to build failures or runtime failures of the generated binaries.
            """)
    public abstract PathFragment getShellExecutable();

    public abstract void setShellExecutable(PathFragment value);

    @Option(
        name = "shell_executable_target",
        converter = LabelConverter.class,
        defaultValue = "null",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {
          OptionEffectTag.LOADING_AND_ANALYSIS,
          OptionEffectTag.CHANGES_INPUTS,
          OptionEffectTag.ACTION_COMMAND_LINES
        },
        help =
            """
            An executable target to use as the shell of genrules, `ctx.actions.run_shell`,
            `ctx.resolve_command` and extra actions. It is built for the execution platform of
            the rule's default execution group. Its executable replaces `--shell_executable` on
            those command lines, and its files and default runfiles become inputs of each such
            action, so the shell is part of the action key and is available to sandboxed and
            remote execution. Rules in the package of this target, test actions and `bazel run`
            keep using `--shell_executable`.
            """)
    public abstract Label getShellExecutableTarget();

    public abstract void setShellExecutableTarget(Label value);
  }
}
