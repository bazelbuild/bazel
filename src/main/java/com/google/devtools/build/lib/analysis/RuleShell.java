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

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.vfs.PathFragment;
import javax.annotation.Nullable;

/**
 * The shell of a rule's shell actions: the path to put on their command lines, and the inputs the
 * actions need to run it.
 */
public record RuleShell(PathFragment executable, NestedSet<Artifact> inputs) {

  /**
   * Returns the shell for a shell action of the rule: the executable of {@code
   * --shell_executable_target} with its files and default runfiles as inputs if the rule depends
   * on it, else the path {@link ShToolchain#getPathForPlatform} returns, with no inputs.
   */
  public static RuleShell of(RuleContext ruleContext, @Nullable PlatformInfo platformInfo) {
    RuleShell fromPath =
        new RuleShell(
            ShToolchain.getPathForPlatform(ruleContext.getConfiguration(), platformInfo),
            NestedSetBuilder.emptySet(Order.STABLE_ORDER));
    TransitiveInfoCollection target =
        ruleContext.isAttrDefined(ShToolchain.SHELL_EXECUTABLE_TARGET_ATTR, BuildType.LABEL)
            ? ruleContext.getPrerequisite(ShToolchain.SHELL_EXECUTABLE_TARGET_ATTR)
            : null;
    if (target == null) {
      return fromPath;
    }
    FilesToRunProvider filesToRun = target.getProvider(FilesToRunProvider.class);
    Artifact executable = filesToRun == null ? null : filesToRun.getExecutable();
    if (executable == null) {
      ruleContext.ruleError(
          String.format(
              "--shell_executable_target=%s is not an executable target", target.getLabel()));
      return fromPath;
    }
    NestedSetBuilder<Artifact> inputs = NestedSetBuilder.stableOrder();
    inputs.add(executable);
    inputs.addTransitive(target.getProvider(FileProvider.class).getFilesToBuild());
    RunfilesProvider runfiles = target.getProvider(RunfilesProvider.class);
    if (runfiles != null) {
      inputs.addTransitive(runfiles.getDefaultRunfiles().getAllArtifacts());
    }
    return new RuleShell(executable.getExecPath(), inputs.build());
  }
}
