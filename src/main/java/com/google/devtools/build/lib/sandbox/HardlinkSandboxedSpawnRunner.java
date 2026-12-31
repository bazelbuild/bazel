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
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.SortedMap;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Runs a spawn in its own execution root that links to the files in the main execution root. On
 * Windows, the input files are hard links to (or, where linking fails, copies of) those files. On
 * Linux and macOS, where the whole execution root is writable, the input files are relative
 * symlinks into a separate tree of such hard links in the sandbox directory. A source directory is
 * a single symlink to the original directory, or a junction on Windows.
 *
 * <p>The spawn is not isolated from the rest of the file system. This runner exists for hosts
 * without any other sandbox, such as Windows without the BuildXL sandbox, so that spawns whose
 * paths are rewritten by a {@link com.google.devtools.build.lib.actions.PathMapper}, which can't
 * run in the main execution root, can still run locally. As input files resolve to hard links in
 * the sandbox, tools that resolve symlinks stay inside it, except in a source directory. Windows
 * needs no symlink privilege.
 */
final class HardlinkSandboxedSpawnRunner extends AbstractSandboxSpawnRunner {

  private final Path execRoot;
  private final Path sandboxBase;
  private final LocalEnvProvider localEnvProvider;
  private final TreeDeleter treeDeleter;
  // Many spawns share a source directory, which doesn't change during the build.
  private final ConcurrentHashMap<Path, Boolean> linkableDirectories = new ConcurrentHashMap<>();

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

    SortedMap<PathFragment, ActionInput> inputMapping =
        context.getInputMapping(/* willAccessRepeatedly= */ true);
    SandboxInputs inputs = SandboxHelpers.processInputFiles(inputMapping, execRoot);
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

      @Override
      protected void copyFile(Path source, Path target) throws IOException {
        if (inputMapping.get(target.relativeTo(sandboxExecRoot)) instanceof SourceArtifact
            && source.isDirectory()
            // The target exists if an output or a writable directory lies below it.
            && !target.exists()) {
          Path directory = source.resolveSymbolicLinks();
          if (isLinkable(directory)) {
            target.createSymbolicLink(directory);
            return;
          }
        }
        super.copyFile(source, target);
      }
    };
  }

  private boolean isLinkable(Path directory) throws IOException {
    Boolean linkable = linkableDirectories.get(directory);
    if (linkable == null) {
      linkable = !hasEscapingSymlink(directory, directory);
      linkableDirectories.put(directory, linkable);
    }
    return linkable;
  }

  /**
   * Returns whether a symlink below {@code directory} points outside of {@code root}. If it is
   * relative, Windows resolves it against the path of a junction to the root, not against the root.
   */
  private static boolean hasEscapingSymlink(Path directory, Path root) throws IOException {
    for (Dirent dirent : directory.readdir(Symlinks.NOFOLLOW)) {
      Path child = directory.getChild(dirent.getName());
      if (dirent.getType() == Dirent.Type.DIRECTORY) {
        if (hasEscapingSymlink(child, root)) {
          return true;
        }
      } else if (dirent.getType() == Dirent.Type.SYMLINK) {
        if (!directory.getRelative(child.readSymbolicLink()).startsWith(root)) {
          return true;
        }
      }
    }
    return false;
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
