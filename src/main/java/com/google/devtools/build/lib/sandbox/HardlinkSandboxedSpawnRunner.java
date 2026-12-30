// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.sandbox;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;

/**
 * Runs a spawn in its own execution root that links to the files in the main execution root. On
 * Windows, the inputs are hard links to (or, where linking fails, copies of) those files. On Linux
 * and macOS, where the whole execution root is writable, the inputs are relative symlinks into a
 * separate tree of such hard links in the sandbox directory.
 *
 * <p>The spawn is not isolated from the rest of the file system. This runner exists for hosts
 * without any other sandbox, such as Windows without the BuildXL sandbox, so that spawns whose
 * paths are rewritten by a {@link com.google.devtools.build.lib.actions.PathMapper}, which can't
 * run in the main execution root, can still run locally. As the inputs resolve to hard links in
 * the sandbox, tools that resolve symlinks stay inside it, and Windows needs no symlink privilege.
 */
final class HardlinkSandboxedSpawnRunner extends AbstractSandboxSpawnRunner {

  private final Path execRoot;
  private final Path sandboxBase;
  private final LocalEnvProvider localEnvProvider;
  private final TreeDeleter treeDeleter;

  HardlinkSandboxedSpawnRunner(
      CommandEnvironment cmdEnv, Path sandboxBase, TreeDeleter treeDeleter) {
    super(cmdEnv);
    this.execRoot = cmdEnv.getExecRoot();
    this.localEnvProvider = LocalEnvProvider.forCurrentOs(cmdEnv.getClientEnv());
    this.sandboxBase = sandboxBase;
    this.treeDeleter = treeDeleter;
  }

  @Override
  protected SandboxedSpawn prepareSpawn(Spawn spawn, SpawnExecutionContext context)
      throws IOException, InterruptedException {
    Path sandboxPath =
        sandboxBase.getRelative(getName()).getRelative(Integer.toString(context.getId()));
    sandboxPath.createDirectoryAndParents();

    // The execroot of the sandboxed process must end with the workspace name, just like the main
    // execroot does.
    Path sandboxExecRoot = sandboxPath.getRelative("execroot").getRelative(execRoot.getBaseName());
    sandboxExecRoot.createDirectoryAndParents();
    Path sandboxTmp = sandboxPath.getRelative("tmp");
    sandboxTmp.createDirectory();

    ImmutableMap<String, String> environment =
        localEnvProvider.rewriteLocalEnv(
            spawn.getEnvironment(), binTools, sandboxTmp.getPathString());

    SandboxInputs inputs =
        SandboxHelpers.processInputFiles(
            context.getInputMapping(/* willAccessRepeatedly= */ true), execRoot);
    SandboxOutputs outputs = SandboxHelpers.getOutputs(spawn);

    return new HardlinkedSandboxedSpawn(
        sandboxPath,
        sandboxExecRoot,
        absoluteArgv0(spawn.getArguments(), sandboxExecRoot),
        environment,
        inputs,
        outputs,
        getWritableDirs(sandboxExecRoot, environment),
        treeDeleter,
        /* sandboxDebugPath= */ null,
        /* statisticsPath= */ null,
        getSandboxOptions().getSandboxDebug(),
        /* interactiveDebugArguments= */ null,
        spawn.getMnemonic()) {
      @Override
      public boolean useSubprocessTimeout() {
        return true;
      }
    };
  }

  /**
   * Resolves a relative executable path against the sandbox execroot, since {@link
   * com.google.devtools.build.lib.shell.SubprocessBuilder} rejects relative paths with a parent
   * directory, and a bare name must still be looked up in {@code PATH}.
   */
  private static ImmutableList<String> absoluteArgv0(
      ImmutableList<String> arguments, Path sandboxExecRoot) {
    PathFragment argv0 = PathFragment.create(arguments.get(0));
    if (argv0.isAbsolute() || argv0.segmentCount() < 2) {
      return arguments;
    }
    return ImmutableList.<String>builderWithExpectedSize(arguments.size())
        .add(sandboxExecRoot.getRelative(argv0).getPathFile().getPath())
        .addAll(arguments.subList(1, arguments.size()))
        .build();
  }

  @Override
  public boolean canExec(Spawn spawn) {
    return super.canExec(spawn) && Spawns.usesPathMapping(spawn);
  }

  @Override
  public String getName() {
    return "hardlink-sandbox";
  }
}
