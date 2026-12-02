// Copyright 2019 The Bazel Authors. All rights reserved.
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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.exec.RunfilesTreeUpdater;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.WindowsSandboxUtil.NetworkPolicy;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeSet;

/** Spawn runner that uses the {@code windows-sandbox} binary to execute a local subprocess. */
final class WindowsSandboxedSpawnRunner extends AbstractSandboxSpawnRunner {

  // Leave headroom below CreateProcessW's 32767-character command-line limit for quoting slack and
  // the "<windows-sandbox> @<response-file>" prefix.
  @VisibleForTesting static final int MAX_INLINE_COMMAND_LINE_LENGTH = 30000;

  private final Path execRoot;
  private final Path sandboxBase;
  private final PathFragment windowsSandbox;
  private final Duration timeoutKillDelay;
  private final TreeDeleter treeDeleter;
  private final boolean allowNetwork;
  private final RunfilesTreeUpdater runfilesTreeUpdater;

  /**
   * Creates a sandboxed spawn runner that uses the {@code windows-sandbox} tool.
   *
   * @param cmdEnv the command environment to use
   * @param sandboxBase path to the sandbox base directory
   * @param timeoutKillDelay an additional grace period before killing timing out commands
   * @param windowsSandboxPath path to windows-sandbox binary
   * @param treeDeleter scheduler for tree deletions
   */
  WindowsSandboxedSpawnRunner(
      CommandEnvironment cmdEnv,
      Path sandboxBase,
      Duration timeoutKillDelay,
      PathFragment windowsSandboxPath,
      TreeDeleter treeDeleter) {
    super(cmdEnv);
    this.execRoot = cmdEnv.getExecRoot();
    this.sandboxBase = sandboxBase;
    this.windowsSandbox = windowsSandboxPath;
    this.timeoutKillDelay = timeoutKillDelay;
    this.treeDeleter = treeDeleter;
    this.allowNetwork = SandboxHelpers.shouldAllowNetwork(cmdEnv.getOptions());
    this.runfilesTreeUpdater = cmdEnv.getRunfilesTreeUpdater();
  }

  @Override
  public boolean canExec(Spawn spawn) {
    return canExecSpawn(spawn);
  }

  @VisibleForTesting
  static boolean canExecSpawn(Spawn spawn) {
    // In-place execution in execRoot cannot remap paths into a separate virtual input tree,
    // matching LocalSpawnRunner.canExec.
    return Spawns.mayBeSandboxed(spawn) && !Spawns.usesPathMapping(spawn);
  }

  /**
   * Rewrites the spawn environment so {@code TMP}, {@code TEMP}, and {@code TMPDIR} (matched
   * case-insensitively on Windows) are isolated to the per-spawn {@code commandTmpDir} ({@code
   * <sandboxPath>\work}) with native backslash separators, instead of inheriting the host client's
   * {@code %TMP%}/{@code %TEMP%}.
   */
  @VisibleForTesting
  static ImmutableMap<String, String> rewriteSpawnEnvironment(
      Map<String, String> spawnEnv, Path commandTmpDir) {
    ImmutableMap.Builder<String, String> result = ImmutableMap.builder();
    for (Map.Entry<String, String> entry : spawnEnv.entrySet()) {
      String key = entry.getKey();
      if (!isTempEnvVar(key)) {
        result.put(key, entry.getValue());
      }
    }
    String isolatedTmp = WindowsSandboxUtil.toWindowsPath(commandTmpDir);
    result.put("TMP", isolatedTmp);
    result.put("TEMP", isolatedTmp);
    result.put("TMPDIR", isolatedTmp);
    return result.buildOrThrow();
  }

  private static boolean isTempEnvVar(String key) {
    return key.equalsIgnoreCase("TMP")
        || key.equalsIgnoreCase("TEMP")
        || key.equalsIgnoreCase("TMPDIR");
  }

  @Override
  protected SandboxedSpawn prepareSpawn(Spawn spawn, SpawnExecutionContext context)
      throws IOException, ExecException, InterruptedException {
    Path sandboxPath =
        sandboxBase.getRelative(getName()).getRelative(Integer.toString(context.getId()));
    boolean success = false;
    try {
      Path commandTmpDir = sandboxPath.getRelative("work");
      commandTmpDir.createDirectoryAndParents();
      ImmutableMap<String, String> environment =
          rewriteSpawnEnvironment(spawn.getEnvironment(), commandTmpDir);

      // Materialize input runfiles trees before computing sandbox grants, matching
      // LocalSpawnRunner.
      List<RunfilesTree> runfilesTrees = new ArrayList<>();
      for (ActionInput input : spawn.getInputFiles().flatten()) {
        if (input instanceof Artifact artifact && artifact.isRunfilesTree()) {
          runfilesTrees.add(
              context.getInputMetadataProvider().getRunfilesMetadata(input).getRunfilesTree());
        }
      }
      if (!runfilesTrees.isEmpty()) {
        runfilesTreeUpdater.updateRunfiles(runfilesTrees);
      }

      SortedMap<PathFragment, ActionInput> inputMap =
          context.getInputMapping(/* willAccessRepeatedly= */ true);
      SandboxInputs readablePaths = SandboxHelpers.processInputFiles(inputMap, execRoot);

      ImmutableSet.Builder<Path> writablePaths = ImmutableSet.builder();
      writablePaths.addAll(getWritableDirs(execRoot, environment));
      for (ActionInput output : spawn.getOutputFiles()) {
        writablePaths.add(execRoot.getRelative(output.getExecPath()));
      }

      SandboxOptions sandboxOptions = getSandboxOptions();
      Path sandboxDebugPath =
          sandboxOptions.getSandboxDebug() ? sandboxPath.getRelative("debug.out") : null;
      Path statisticsPath = sandboxPath.getRelative("stats.out");
      NetworkPolicy networkPolicy = computeNetworkPolicy(allowNetwork, spawn, sandboxOptions);

      Duration timeout = context.getTimeout();

      WindowsSandboxUtil.CommandLineBuilder commandLineBuilder =
          WindowsSandboxUtil.commandLineBuilder(windowsSandbox, spawn.getArguments())
              .setWorkingDirectory(execRoot)
              .setWritableFilesAndDirectories(writablePaths.build())
              .setReadableFilesAndDirectories(
                  collectReadablePaths(execRoot, inputMap, readablePaths, runfilesTrees))
              .setInaccessiblePaths(getInaccessiblePaths())
              .setNetworkPolicy(networkPolicy)
              .setSandboxDebugPath(sandboxDebugPath)
              .setStatisticsPath(statisticsPath)
              .setKillDelay(timeoutKillDelay);

      if (!timeout.isZero()) {
        commandLineBuilder.setTimeout(timeout);
      }

      WindowsSandboxedSpawn sandboxedSpawn =
          new WindowsSandboxedSpawn(
              sandboxPath,
              execRoot,
              environment,
              maybeUseArgumentFile(commandLineBuilder.build(), sandboxPath),
              treeDeleter,
              sandboxDebugPath,
              statisticsPath,
              spawn.getMnemonic());
      success = true;
      return sandboxedSpawn;
    } finally {
      if (!success && !getSandboxOptions().getSandboxDebug()) {
        try {
          treeDeleter.deleteTree(sandboxPath);
        } catch (IOException ignored) {
          // Best-effort cleanup of partially prepared scratch directory.
        }
      }
    }
  }

  /**
   * Computes the ordered set of readable paths to grant for a spawn: each declared input's in-place
   * execroot path, its {@link SandboxInputs} target path, and its backing {@link Artifact#getPath}
   * (covering source/external junction targets, runfiles forests, and {@code declare_symlink}
   * artifacts; derived {@code bazel-out/...} paths deduplicate in the returned set), plus runfiles
   * and symlink-tree manifests ({@code <bin>.runfiles_manifest}, {@code
   * <tree>.symlink_tree_manifest}, and {@code <root>/MANIFEST}).
   */
  @VisibleForTesting
  static ImmutableSet<Path> collectReadablePaths(
      Path execRoot,
      Map<PathFragment, ActionInput> inputMap,
      SandboxInputs readablePaths,
      List<RunfilesTree> runfilesTrees) {
    Set<Path> readableFiles = new TreeSet<>();
    Set<PathFragment> runfilesRoots = new HashSet<>();
    for (RunfilesTree tree : runfilesTrees) {
      runfilesRoots.add(tree.getExecPath());
    }
    for (Map.Entry<PathFragment, Path> entry : readablePaths.getFiles().entrySet()) {
      PathFragment key = entry.getKey();
      readableFiles.add(execRoot.getRelative(key));
      Path value = entry.getValue();
      if (value != null) {
        readableFiles.add(value);
      }
      if (inputMap.get(key) instanceof Artifact artifact) {
        readableFiles.add(artifact.getPath());
      }
      collectRunfilesRoot(key, runfilesRoots);
    }
    for (PathFragment symlink : readablePaths.getSymlinks().keySet()) {
      readableFiles.add(execRoot.getRelative(symlink));
      ActionInput backingInput = inputMap.get(symlink);
      if (backingInput != null) {
        readableFiles.add(execRoot.getRelative(backingInput.getExecPath()));
        if (backingInput instanceof Artifact artifact) {
          readableFiles.add(artifact.getPath());
        }
      }
      collectRunfilesRoot(symlink, runfilesRoots);
    }

    for (PathFragment root : runfilesRoots) {
      readableFiles.add(execRoot.getRelative(siblingPath(root, ".symlink_tree_manifest")));
      if (root.getBaseName().endsWith(".runfiles")) {
        readableFiles.add(execRoot.getRelative(siblingPath(root, "_manifest")));
      }
      readableFiles.add(execRoot.getRelative(root.getChild("MANIFEST")));
    }
    return ImmutableSet.copyOf(readableFiles);
  }

  private static PathFragment siblingPath(PathFragment path, String suffix) {
    PathFragment parent = path.getParentDirectory();
    String name = path.getBaseName() + suffix;
    return parent == null ? PathFragment.create(name) : parent.getRelative(name);
  }

  @VisibleForTesting
  static NetworkPolicy computeNetworkPolicy(
      boolean allowNetworkByDefault, Spawn spawn, SandboxOptions sandboxOptions) {
    boolean isolateNetwork =
        !(allowNetworkByDefault
            || Spawns.requiresNetwork(spawn, sandboxOptions.getDefaultSandboxAllowNetwork()));
    if (!isolateNetwork) {
      return NetworkPolicy.ALLOW;
    }
    return sandboxOptions.getSandboxEnableLoopbackDevice()
        ? NetworkPolicy.LOOPBACK_ONLY
        : NetworkPolicy.BLOCK_ALL;
  }

  private static void collectRunfilesRoot(PathFragment key, Set<PathFragment> runfilesRoots) {
    for (PathFragment p = key; p != null; p = p.getParentDirectory()) {
      if (p.getBaseName().endsWith(".runfiles")) {
        runfilesRoots.add(p);
        break;
      }
    }
  }

  /**
   * Spills sandbox options (everything between {@code argv[0]} and {@code "--"}) into a UTF-8
   * {@code @response-file} when the estimated command-line length exceeds {@link
   * #MAX_INLINE_COMMAND_LINE_LENGTH}. The {@code "--"} separator and the child command arguments
   * remain inline so arguments containing embedded newlines (such as {@code bash -c "<script>"})
   * are never split across response-file lines.
   */
  @VisibleForTesting
  static ImmutableList<String> maybeUseArgumentFile(
      ImmutableList<String> arguments, Path sandboxPath) throws IOException {
    if (estimateWindowsCommandLineLength(arguments) <= MAX_INLINE_COMMAND_LINE_LENGTH) {
      return arguments;
    }

    int commandStart = arguments.indexOf("--");
    if (commandStart < 0) {
      commandStart = arguments.size();
    }
    if (commandStart <= 1) {
      return arguments;
    }

    Path argumentFile = sandboxPath.getRelative("sandbox_args.txt");
    StringBuilder content = new StringBuilder();
    for (String arg : arguments.subList(1, commandStart)) {
      content.append(StringEncoding.internalToUnicode(arg)).append('\n');
    }
    FileSystemUtils.writeContent(argumentFile, StandardCharsets.UTF_8, content.toString());

    return ImmutableList.<String>builder()
        .add(arguments.get(0))
        .add("@" + WindowsSandboxUtil.toWindowsPath(argumentFile))
        .addAll(arguments.subList(commandStart, arguments.size()))
        .build();
  }

  /**
   * Computes the exact character length of {@code arguments} when serialized into a Windows {@code
   * CreateProcessW} command line under {@code CommandLineToArgvW} quoting rules (including doubled
   * backslashes before quotes and before the closing quote).
   */
  @VisibleForTesting
  static int estimateWindowsCommandLineLength(List<String> arguments) {
    if (arguments.isEmpty()) {
      return 0;
    }
    int total = 0;
    for (int i = 0; i < arguments.size(); i++) {
      if (i > 0) {
        total += 1; // space separator
      }
      total += estimateWindowsArgumentLength(arguments.get(i));
    }
    return total;
  }

  private static int estimateWindowsArgumentLength(String rawArg) {
    String arg = StringEncoding.internalToUnicode(rawArg);
    if (arg.isEmpty()) {
      return 2; // ""
    }
    boolean needsQuotes = false;
    for (int i = 0; i < arg.length(); i++) {
      char c = arg.charAt(i);
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '"') {
        needsQuotes = true;
        break;
      }
    }
    if (!needsQuotes) {
      return arg.length();
    }
    int length = 2; // surrounding quotes
    int backslashes = 0;
    for (int i = 0; i < arg.length(); i++) {
      char c = arg.charAt(i);
      if (c == '\\') {
        backslashes++;
      } else if (c == '"') {
        // Double pending backslashes plus one escape backslash + the quote itself.
        length += backslashes * 2 + 2;
        backslashes = 0;
      } else {
        length += backslashes + 1;
        backslashes = 0;
      }
    }
    // Double trailing backslashes before the closing quote.
    length += backslashes * 2;
    return length;
  }

  @Override
  public String getName() {
    return "windows-sandbox";
  }
}
