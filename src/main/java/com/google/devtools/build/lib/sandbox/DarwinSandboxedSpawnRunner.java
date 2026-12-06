// Copyright 2014 The Bazel Authors. All rights reserved.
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

import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.local.LocalEnvProvider;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.ProcessWrapper;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.shell.Command;
import com.google.devtools.build.lib.shell.CommandException;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import javax.annotation.Nullable;

/** Spawn runner that uses Darwin (macOS) sandboxing to execute a process. */
final class DarwinSandboxedSpawnRunner extends AbstractSandboxSpawnRunner {
  private static final String CLONE_PRIVATE_SANDBOX_DIR = "darwin-clone-private";
  private static final String CLONE_CACHED_EXECUTABLE = "supports-darwin-clone-cached-executable";
  private static final String CLONE_CACHED_RUNTIME = "supports-darwin-clone-cached-runtime";
  private static final String CLONE_CACHED_AUXILIARY = "supports-darwin-clone-cached-auxiliary";
  private static final String CLONE_CACHED_AUXILIARY_ENV =
      "supports-darwin-clone-cached-auxiliary-env";
  private static final String CACHED_RUNTIME_ENV = "BAZEL_DARWIN_CLONE_CACHED_RUNTIME";
  private static final String ORIGINAL_EXECUTABLE_ENV =
      "BAZEL_DARWIN_CLONE_ORIGINAL_EXECUTABLE";
  // Keep denying and preserving old server cache namespaces even though no new ones are created.
  static final String LEGACY_DECLARED_TOOL_CACHE_BASE = "darwin-declared-tool-cache";

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /** Path to the {@code sandbox-exec} system tool to use. */
  @VisibleForTesting
  static String sandboxExecBinary = "/usr/bin/sandbox-exec";

  // Since checking if sandbox is supported is expensive, we remember what we've checked.
  private static Boolean isSupported = null;

  /**
   * Returns whether the darwin sandbox is supported on the local machine by running a small command
   * in it.
   */
  public static boolean isSupported(CommandEnvironment cmdEnv) throws InterruptedException {
    if (OS.getCurrent() != OS.DARWIN) {
      return false;
    }
    if (ProcessWrapper.fromCommandEnvironment(cmdEnv) == null) {
      return false;
    }
    if (isSupported == null) {
      isSupported = computeIsSupported(cmdEnv.getClientEnv());
    }
    return isSupported;
  }

  private static boolean computeIsSupported(ImmutableMap<String, String> clientEnv)
      throws InterruptedException {
    ImmutableList<String> args =
        ImmutableList.of(sandboxExecBinary, "-p", "(version 1) (allow default)", "/usr/bin/true");

    ImmutableMap<String, String> env = ImmutableMap.of();
    File cwd = new File("/usr/bin");

    Command cmd = new Command(args, env, cwd, clientEnv);
    try {
      cmd.execute(ByteStreams.nullOutputStream(), ByteStreams.nullOutputStream());
    } catch (CommandException e) {
      logger.atWarning().withCause(e).log(
          "Checking for darwin sandbox support failed: %s", e.getMessage());
      return false;
    }

    return true;
  }

  private final Path execRoot;
  @Nullable private final Path workspace;
  private final boolean allowNetwork;
  private final ProcessWrapper processWrapper;
  private final Path sandboxBase;
  @Nullable private final Path executableCacheBase;
  @Nullable private final Path privateWorkerBase;
  @Nullable private final Path cloneProcessWrapper;
  private final boolean cloneAllInputs;
  private final boolean clonePrivateWorkers;
  private final TreeDeleter treeDeleter;

  /**
   * The set of directories that always should be writable, independent of the Spawn itself.
   *
   * <p>We cache this, because creating it involves executing {@code getconf}, which is expensive.
   */
  private final ImmutableSet<Path> alwaysWritableDirs;

  private final LocalEnvProvider localEnvProvider;

  /**
   * Creates a sandboxed spawn runner that uses the {@code process-wrapper} tool and the MacOS
   * {@code sandbox-exec} binary.
   *
   * @param cmdEnv the command environment to use
   * @param sandboxBase path to the sandbox base directory
   */
  DarwinSandboxedSpawnRunner(CommandEnvironment cmdEnv, Path sandboxBase, TreeDeleter treeDeleter)
      throws IOException {
    super(cmdEnv);
    this.execRoot = cmdEnv.getExecRoot();
    this.workspace = cmdEnv.getWorkspace();
    this.allowNetwork = SandboxHelpers.shouldAllowNetwork(cmdEnv.getOptions());
    this.alwaysWritableDirs = getAlwaysWritableDirs(cmdEnv.getRuntime().getFileSystem());
    this.processWrapper = ProcessWrapper.fromCommandEnvironment(cmdEnv);
    this.localEnvProvider = LocalEnvProvider.forCurrentOs(cmdEnv.getClientEnv());
    this.cloneAllInputs = getSandboxOptions().getExperimentalDarwinSandboxCloneInputs();
    this.clonePrivateWorkers =
        getSandboxOptions().getExperimentalDarwinSandboxClonePrivateWorkers();
    // Seatbelt path rules must name the physical tree when sandboxBase uses an alias such as /tmp.
    this.sandboxBase =
        cloneAllInputs || clonePrivateWorkers
            ? sandboxBase.resolveSymbolicLinks()
            : sandboxBase;
    this.executableCacheBase =
        cloneAllInputs || clonePrivateWorkers
            ? cmdEnv.getOutputBase().resolveSymbolicLinks()
            : null;
    this.privateWorkerBase =
        clonePrivateWorkers
            ? cmdEnv.getOutputBase().getRelative(cmdEnv.getRuntime().getProductName() + "-workers")
            : null;
    this.treeDeleter = treeDeleter;
    if ((cloneAllInputs || clonePrivateWorkers)
        && (sandboxBase.startsWith(execRoot)
            || (workspace != null && sandboxBase.startsWith(workspace))
            || sandboxBase.resolveSymbolicLinks().startsWith(execRoot.resolveSymbolicLinks())
            || (workspace != null
                && sandboxBase.resolveSymbolicLinks().startsWith(workspace.resolveSymbolicLinks())))) {
      throw new IOException(
          "Cloned sandbox base must be outside the denied host execroot and workspace: "
              + sandboxBase);
    }
    if (executableCacheBase != null
        && (executableCacheBase.startsWith(execRoot.resolveSymbolicLinks())
            || (workspace != null
                && executableCacheBase.startsWith(workspace.resolveSymbolicLinks())))) {
      throw new IOException("Executable cache base must be outside denied host roots: "
          + executableCacheBase);
    }
    if (cloneAllInputs || clonePrivateWorkers) {
      Path sharedTools = this.sandboxBase.getRelative(
          clonePrivateWorkers && !cloneAllInputs ? CLONE_PRIVATE_SANDBOX_DIR : getName());
      if (sharedTools.isSymbolicLink()) {
        throw new IOException("Cloned sandbox tools directory must not be a symlink: " + sharedTools);
      }
      sharedTools.createDirectoryAndParents();
      if (!sharedTools.resolveSymbolicLinks().equals(sharedTools)) {
        throw new IOException("Cloned sandbox tools directory escapes sandbox base: " + sharedTools);
      }
      Path originalWrapper =
          execRoot
              .getFileSystem()
              .getPath(processWrapper.commandLineBuilder(ImmutableList.of()).build().get(0));
      Path installedWrapper =
          installedProcessWrapper(
              originalWrapper, cmdEnv.getDirectories().getInstallBase(), this.sandboxBase,
              execRoot, workspace, getInaccessiblePaths());
      if (installedWrapper != null) {
        // The install base is already a stable, trusted executable tree. Recopying the wrapper
        // for every command gives it a new inode and makes its first sandboxed launch expensive.
        cloneProcessWrapper = installedWrapper;
      } else {
        cloneProcessWrapper = sharedTools.getChild("process-wrapper");
        Path stagedWrapper = sharedTools.getChild("process-wrapper-" + UUID.randomUUID() + ".tmp");
        try {
          FileSystemUtils.copyFile(originalWrapper, stagedWrapper);
          stagedWrapper.renameTo(cloneProcessWrapper);
        } finally {
          stagedWrapper.delete();
        }
      }
    } else {
      cloneProcessWrapper = null;
    }
  }

  @VisibleForTesting
  @Nullable
  static Path installedProcessWrapper(
      Path original,
      Path installBase,
      Path sandboxBase,
      Path execRoot,
      @Nullable Path workspace,
      Set<Path> inaccessiblePaths)
      throws IOException {
    if (!original.equals(installBase.getChild("process-wrapper"))
        || !original.isFile(Symlinks.NOFOLLOW)
        || !original.isExecutable()) {
      return null;
    }
    Path physical = original.resolveSymbolicLinks();
    if (!physical.equals(installBase.resolveSymbolicLinks().getChild("process-wrapper"))
        || overlaps(physical, sandboxBase)
        || overlaps(physical, execRoot.resolveSymbolicLinks())
        || (workspace != null && overlaps(physical, workspace.resolveSymbolicLinks()))
        || isBlocked(physical, inaccessiblePaths)) {
      return null;
    }
    return physical;
  }

  private static boolean isBlocked(Path path, Set<Path> inaccessiblePaths) {
    return inaccessiblePaths.stream().anyMatch(path::startsWith);
  }

  private static void addPathToSetIfExists(FileSystem fs, Set<Path> paths, String path)
      throws IOException {
    if (path != null) {
      addPathToSetIfExists(paths, fs.getPath(path));
    }
  }

  private static void addPathToSetIfExists(Set<Path> paths, Path path) throws IOException {
    if (path.exists()) {
      paths.add(path.resolveSymbolicLinks());
    }
  }

  private ImmutableSet<Path> getAlwaysWritableDirs(FileSystem fs) throws IOException {
    HashSet<Path> writableDirs = new HashSet<>();

    addPathToSetIfExists(fs, writableDirs, "/dev");
    addPathToSetIfExists(fs, writableDirs, "/tmp");
    addPathToSetIfExists(fs, writableDirs, "/private/tmp");
    addPathToSetIfExists(fs, writableDirs, "/private/var/tmp");

    // On macOS, processes may write to not only $TMPDIR but also to two other temporary
    // directories. We get their values from from getconf from the client. This comes
    // from the client instead of being computed here because after logging out and back
    // in getconf no longer works when run from a server process from a previous user
    // session. See https://github.com/bazelbuild/bazel/issues/7692.
    addPathToSetIfExists(fs, writableDirs, clientEnv.get("DARWIN_USER_TEMP_DIR"));
    addPathToSetIfExists(fs, writableDirs, clientEnv.get("DARWIN_USER_CACHE_DIR"));
    // We don't add any value for $TMPDIR here, instead we compute its value later in
    // {@link #actuallyExec} and add it as a writable directory in
    // {@link AbstractSandboxSpawnRunner#getWritableDirs}.

    // ~/Library/Caches and ~/Library/Logs need to be writable (cf. issue #2231).
    Path homeDir = fs.getPath(StringEncoding.platformToInternal(System.getProperty("user.home")));
    addPathToSetIfExists(writableDirs, homeDir.getRelative("Library/Caches"));
    addPathToSetIfExists(writableDirs, homeDir.getRelative("Library/Logs"));

    // Certain Xcode tools expect to be able to write to this path.
    addPathToSetIfExists(writableDirs, homeDir.getRelative("Library/Developer"));

    return ImmutableSet.copyOf(writableDirs);
  }

  @Override
  protected SandboxedSpawn prepareSpawn(Spawn spawn, SpawnExecutionContext context)
      throws IOException, InterruptedException {
    boolean cloneInputs = shouldCloneInputs(cloneAllInputs, clonePrivateWorkers, spawn);
    // Each invocation of "exec" gets its own sandbox base.
    // Note that the value returned by context.getId() is only unique inside one given SpawnRunner,
    // so we have to prefix our name to turn it into a globally unique value.
    Path sandboxPath =
        sandboxBase
            .getRelative(cloneInputs && clonePrivateWorkers && !cloneAllInputs
                ? CLONE_PRIVATE_SANDBOX_DIR : getName())
            .getRelative(Integer.toString(context.getId()));
    sandboxPath.getParentDirectory().createDirectory();
    sandboxPath.createDirectory();

    // b/64689608: The execroot of the sandboxed process must end with the workspace name, just like
    // the normal execroot does.
    String workspaceName = execRoot.getBaseName();
    Path sandboxExecRoot = sandboxPath.getRelative("execroot").getRelative(workspaceName);

    Path privateTmp = sandboxPath.getRelative("tmp");
    if (cloneInputs) {
      privateTmp.createDirectory();
    }
    ImmutableMap<String, String> environment =
        localEnvProvider.rewriteLocalEnv(spawn.getEnvironment(), binTools, "/tmp");
    if (cloneInputs) {
      ImmutableMap.Builder<String, String> privateEnv = ImmutableMap.builder();
      for (var entry : environment.entrySet()) {
        if (!entry.getKey().equals("TMPDIR")) {
          privateEnv.put(entry);
        }
      }
      environment = privateEnv.put("TMPDIR", privateTmp.getPathString()).buildOrThrow();
    }
    String runtimeTool = spawn.getExecutionInfo().get(CLONE_CACHED_RUNTIME);
    boolean cacheLauncher = spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE);
    String auxiliaryTool = spawn.getExecutionInfo().get(CLONE_CACHED_AUXILIARY);
    String auxiliaryEnv = spawn.getExecutionInfo().get(CLONE_CACHED_AUXILIARY_ENV);
    if (runtimeTool != null && environment.containsKey(CACHED_RUNTIME_ENV)) {
      throw new IOException("Cached runtime environment variable is reserved");
    }
    if (cacheLauncher && runtimeTool != null && environment.containsKey(ORIGINAL_EXECUTABLE_ENV)) {
      throw new IOException("Original cached executable environment variable is reserved");
    }
    if (auxiliaryTool != null && environment.containsKey(auxiliaryEnv)) {
      throw new IOException("Cached auxiliary environment variable is reserved");
    }

    final HashSet<Path> writableDirs = new HashSet<>(alwaysWritableDirs);
    ImmutableSet<Path> extraWritableDirs = getWritableDirs(sandboxExecRoot, environment);
    writableDirs.addAll(extraWritableDirs);

    var declaredInputs = context.getInputMapping(/* willAccessRepeatedly= */ true);
    SandboxInputs inputs = SandboxHelpers.processInputFiles(declaredInputs, execRoot);
    if (cloneInputs && (runtimeTool != null || cacheLauncher)
        && spawn.getArguments().isEmpty()) {
      throw new IOException("Cached executable action has no command");
    }
    Path cachedLauncher =
        cloneInputs && cacheLauncher
            ? stageDeclaredExecutable(
                spawn, context, declaredInputs, inputs, spawn.getArguments().get(0))
            : null;
    Path cachedRuntime =
        cloneInputs && runtimeTool != null
            ? stageDeclaredExecutable(spawn, context, declaredInputs, inputs, runtimeTool)
            : null;
    Path cachedAuxiliary =
        cloneInputs && auxiliaryTool != null
            ? stageDeclaredExecutable(spawn, context, declaredInputs, inputs, auxiliaryTool)
            : null;
    checkDistinctCachedExecutables(cachedLauncher, cachedRuntime, cachedAuxiliary);
    if (cachedRuntime != null) {
      environment = ImmutableMap.<String, String>builder()
          .putAll(environment)
          .put(CACHED_RUNTIME_ENV, cachedRuntime.getPathString())
          .buildOrThrow();
    }
    if (cachedLauncher != null && cachedRuntime != null) {
      environment = withCachedLauncherEnvironment(
          environment, sandboxExecRoot, spawn.getArguments().get(0));
    }
    if (cachedAuxiliary != null) {
      environment = withCachedAuxiliaryEnvironment(environment, auxiliaryEnv, cachedAuxiliary);
    }
    SandboxOutputs outputs = SandboxHelpers.getOutputs(spawn);
    FileOutErr outErr = context.getFileOutErr();

    final Path sandboxConfigPath = sandboxPath.getRelative("sandbox.sb");
    Duration timeout = context.getTimeout();

    ImmutableList<String> spawnArguments = spawn.getArguments();
    if (cachedLauncher != null) {
      spawnArguments = withCachedLauncherArguments(spawnArguments, cachedLauncher);
    }
    ProcessWrapper.CommandLineBuilder processWrapperCommandLineBuilder =
        processWrapper
            .commandLineBuilder(spawnArguments)
            .addExecutionInfo(spawn.getExecutionInfo())
            .setTimeout(timeout);
    if (cloneInputs) {
      processWrapperCommandLineBuilder.overrideProcessWrapperPath(cloneProcessWrapper.asFragment());
      // Replace Bazel's inherited writable stdout/stderr descriptors after entering Seatbelt.
      Path stdoutPath = Spawns.getStdoutRedirectPath(spawn, sandboxExecRoot);
      processWrapperCommandLineBuilder
          .setStdoutPath(
              (stdoutPath != null
                  ? stdoutPath
                  : resolveLogPath(outErr.getOutputPath(), sandboxBase, executableCacheBase))
                  .asFragment())
          .setStderrPath(
              resolveLogPath(outErr.getErrorPath(), sandboxBase, executableCacheBase).asFragment())
          .appendOutput();
    }

    Path statisticsPath = sandboxPath.getRelative("stats.out");
    processWrapperCommandLineBuilder.setStatisticsPath(statisticsPath.asFragment());
    ImmutableList<String> commandLine =
        ImmutableList.<String>builder()
            .add(sandboxExecBinary)
            .add("-f")
            .add(sandboxConfigPath.getPathString())
            .addAll(processWrapperCommandLineBuilder.build())
            .build();

    boolean allowNetworkForThisSpawn =
        allowNetwork
            || Spawns.requiresNetwork(spawn, getSandboxOptions().getDefaultSandboxAllowNetwork());

    if (cloneInputs) {
      return new ContainedCopyingSandboxedSpawn(
              sandboxPath,
              sandboxExecRoot,
              commandLine,
              environment,
              inputs,
              outputs,
              writableDirs,
              treeDeleter,
              statisticsPath,
              spawn.getMnemonic(),
              spawn.getTargetLabel(),
              // A detached child may retain a descriptor to the renamed execroot; do not reuse it.
              /* allowStash= */ false,
              // A link to a declared host input can outlive its private clone and later read
              // different host bytes. Publish links only to outputs staged by this action.
              /* restrictOutputLinksToStagedOutputs= */ true,
              /* protectedStageBase= */ cloneAllInputs || clonePrivateWorkers
                  ? sandboxBase.getChild(CLONE_PRIVATE_SANDBOX_DIR)
                  : null) {
            @Override
            protected void copyFile(Path source, Path target) throws IOException {
              PathFragment staged = target.relativeTo(sandboxExecRoot);
              if (source.equals(execRoot.getRelative(staged))
                  && declaredSourceAliasRoot(
                      source, staged, declaredInputs, inputs, context.getInputMetadataProvider(),
                      execRoot, executableCacheBase) != null
                  && readVerifiedSourceLink(
                      source, staged, declaredInputs, inputs, context.getInputMetadataProvider(),
                      execRoot, workspace, executableCacheBase) == null) {
                try {
                  FileStamp before = FileStamp.of(
                      DarwinCloneFiles.stat(source.getPathString(), /* follow= */ false));
                  if (cloneDeclaredWorkspaceSourceAlias(source, target, before)) {
                    return;
                  }
                } catch (NativePosixFilesException e) {
                  throw new IOException(e.getMessage(), e);
                }
                throw new IOException("Sandbox declared source alias changed while staging: "
                    + source);
              }
              super.copyFile(source, target);
            }

            @Override
            protected void cloneFile(
                Path source, Path target, @Nullable FileStamp expected) throws IOException {
              if (expected == null) {
                throw new IOException("Clone source has no captured physical identity: " + source);
              }
              CloneSource location =
                  authorizedDeclaredPackageSource(
                      source, target.relativeTo(sandboxExecRoot), declaredInputs, inputs,
                      context.getInputMetadataProvider(), execRoot, workspace, executableCacheBase);
              try {
                DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
                    location.root().getPathString(),
                    location.relative().getPathString(),
                    sandboxExecRoot.getPathString(),
                    target.relativeTo(sandboxExecRoot).getPathString(),
                    expected.asNativeStat());
                if (!location.equals(
                    authorizedDeclaredPackageSource(
                        source, target.relativeTo(sandboxExecRoot), declaredInputs, inputs,
                        context.getInputMetadataProvider(), execRoot, workspace,
                        executableCacheBase))) {
                  throw new IOException("Clone source repository changed while staging: " + source);
                }
              } catch (NativePosixFilesException e) {
                throw new IOException(
                    e.getMessage() + " (source root " + location.root() + ", relative "
                        + location.relative() + ")", e);
              }
            }

            @Override
            protected boolean cloneDeclaredWorkspaceSourceAlias(
                Path source, Path target, FileStamp linkStamp) throws IOException {
              PathFragment staged = target.relativeTo(sandboxExecRoot);
              Path sourceRoot = declaredSourceAliasRoot(
                  source, staged, declaredInputs, inputs, context.getInputMetadataProvider(),
                  execRoot, executableCacheBase);
              if (sourceRoot == null) {
                return false;
              }
              CloneSource location =
                  authorizedCloneSource(source, execRoot, workspace, executableCacheBase);
              if (!location.relative().equals(staged)
                  || !(location.root().equals(execRoot)
                      || staged.segmentCount() == 1
                          && sourceRoot.equals(workspace)
                          && location.root().equals(workspace))) {
                return false;
              }
              Path physical = sourceRoot.getRelative(staged);
              try {
                DarwinCloneFiles.Stat fileStamp =
                    DarwinCloneFiles.stat(physical.getPathString(), /* follow= */ false);
                DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
                    sourceRoot.getPathString(), staged.getPathString(),
                    sandboxExecRoot.getPathString(), staged.getPathString(), fileStamp);
                if (!linkStamp.asNativeStat().equals(
                        DarwinCloneFiles.stat(source.getPathString(), /* follow= */ false))
                    || !fileStamp.equals(
                        DarwinCloneFiles.stat(physical.getPathString(), /* follow= */ false))
                    || !location.equals(
                        authorizedCloneSource(source, execRoot, workspace, executableCacheBase))
                    || !sourceRoot.equals(declaredSourceAliasRoot(
                        source, staged, declaredInputs, inputs, context.getInputMetadataProvider(),
                        execRoot, executableCacheBase))) {
                  throw new IOException("Sandbox declared source alias changed while staging: "
                      + source);
                }
              } catch (NativePosixFilesException e) {
                throw new IOException(e.getMessage(), e);
              }
              return true;
            }

            @Override
            protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
              String name = staged.getPathString();
              return workspace != null
                      && (isDeclaredGeneratedRunfilesMember(staged, inputs, execRoot)
                          || cachedLauncher != null
                              && name.equals(spawn.getArguments().get(0))
                          || cachedRuntime != null && name.equals(runtimeTool)
                          || cachedAuxiliary != null && name.equals(auxiliaryTool))
                  ? workspace
                  : null;
            }

            @Nullable private Set<Path> declaredExternalReferents;

            @Override
            protected boolean isDeclaredWorkspaceReferent(Path referent) throws IOException {
              return DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
                  referent, declaredInputs, inputs, context.getInputMetadataProvider(),
                  execRoot, workspace);
            }

            @Override
            protected synchronized boolean isDeclaredExternalReferent(Path referent)
                throws IOException {
              if (declaredExternalReferents == null) {
                Set<Path> sources = new HashSet<>();
                for (var entry : declaredInputs.entrySet()) {
                  PathFragment name = entry.getKey();
                  if (name.segmentCount() < 3 || !name.getSegment(0).equals("external")
                      || !(entry.getValue() instanceof SourceArtifact)) {
                    continue;
                  }
                  Path source = inputs.getFiles().get(name);
                  FileArtifactValue metadata =
                      context.getInputMetadataProvider().getInputMetadata(entry.getValue());
                  if (source != null && source.equals(execRoot.getRelative(name))
                      && source.isFile(Symlinks.NOFOLLOW)
                      && metadata != null && metadata.getDigest() != null
                      && metadata.getDigest().length == 32 && !metadata.isRemote()) {
                    sources.add(source.resolveSymbolicLinks());
                  }
                }
                declaredExternalReferents = Set.copyOf(sources);
              }
              return declaredExternalReferents.contains(referent.resolveSymbolicLinks());
            }

            @Override
            protected String readSourceLink(Path source) throws IOException {
              CloneSource location =
                  authorizedDeclaredPackageSource(
                      source, source.relativeTo(execRoot), declaredInputs, inputs,
                      context.getInputMetadataProvider(), execRoot, workspace, executableCacheBase);
              try {
                return DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
                    location.root().getPathString(), location.relative().getPathString());
              } catch (NativePosixFilesException e) {
                throw new IOException(e.getMessage(), e);
              }
            }

            @Override
            public void createFileSystem() throws IOException, InterruptedException {
              super.createFileSystem();
              writeConfig(
                  sandboxConfigPath,
                  writableDirs,
                  getInaccessiblePaths(),
                  allowNetworkForThisSpawn,
                  statisticsPath,
                  execRoot,
                  workspace,
                  sandboxPath,
                  outErr,
                  cloneProcessWrapper,
                  sandboxBase,
                  privateWorkerBase,
                  executableCacheBase,
                  cachedLauncher != null ? cachedLauncher : cachedRuntime,
                  cachedLauncher != null && cachedRuntime != null
                      ? cachedRuntime : cachedAuxiliary);
            }
          };
    }
    return new SymlinkedSandboxedSpawn(
        sandboxPath,
        sandboxExecRoot,
        execRoot,
        commandLine,
        environment,
        inputs,
        outputs,
        writableDirs,
        treeDeleter,
        /* sandboxDebugPath= */ null,
        statisticsPath,
        /* interactiveDebugArguments= */ null,
        spawn.getMnemonic(),
        spawn.getTargetLabel()) {
      @Override
      public void createFileSystem() throws IOException, InterruptedException {
        super.createFileSystem();
        writeConfig(
            sandboxConfigPath,
            writableDirs,
            getInaccessiblePaths(),
            allowNetworkForThisSpawn,
            statisticsPath,
            /* hostExecRoot= */ null,
            /* hostWorkspace= */ null,
            /* sandboxPath= */ null,
            /* outErr= */ null,
            /* cloneProcessWrapper= */ null,
            /* sandboxBase= */ cloneAllInputs || clonePrivateWorkers ? sandboxBase : null,
            privateWorkerBase,
            executableCacheBase,
            /* cachedExecutable= */ null);
      }
    };
  }

  record CloneSource(Path root, PathFragment relative) {}

  @VisibleForTesting
  static String readVerifiedSourceLink(
      Path source, PathFragment staged, Map<PathFragment, ActionInput> declaredInputs,
      SandboxInputs inputs,
      InputMetadataProvider metadataProvider, Path execRoot, @Nullable Path workspace,
      @Nullable Path outputBase) throws IOException {
    // Top-level workspace aliases already resolve to physical files through the authorized root.
    CloneSource location = authorizedDeclaredPackageSource(
        source, staged, declaredInputs, inputs, metadataProvider, execRoot, workspace, outputBase);
    try {
      String raw = DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
          location.root().getPathString(), location.relative().getPathString());
      PathFragment name = source.relativeTo(execRoot);
      Path sourceRoot = name.equals(staged) && name.segmentCount() > 1
          ? declaredSourceAliasRoot(
              source, name, declaredInputs, inputs, metadataProvider, execRoot, outputBase)
          : null;
      if (raw != null && sourceRoot != null
          && raw.equals(sourceRoot.getRelative(name).getPathString())) {
        // A split symlink forest plants exact declared source leaves below physical dirs.
        return null;
      }
      return raw;
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  static CloneSource authorizedCloneSource(
      Path source, Path execRoot, @Nullable Path workspace, @Nullable Path outputBase)
      throws IOException {
    if (source.getFileSystem() != execRoot.getFileSystem()
        || !source.startsWith(execRoot)
        || source.equals(execRoot)
        || !execRoot.equals(execRoot.resolveSymbolicLinks())) {
      throw new IOException("Clone source is outside the physical execution root: " + source);
    }
    PathFragment relative = source.relativeTo(execRoot);
    Path first = execRoot.getChild(relative.getSegment(0));
    Path root = execRoot;
    if (first.isSymbolicLink()) {
      PathFragment target = first.readSymbolicLink();
      if (workspace != null
          && target.equals(workspace.getChild(first.getBaseName()).asFragment())) {
        root = workspace;
      } else if (outputBase != null
          && first.getBaseName().equals("external")
          && target.equals(outputBase.getChild("external").asFragment())) {
        root = outputBase;
      } else {
        throw new IOException("Clone source traverses an untrusted execroot link: " + first);
      }
    }
    if (!root.isDirectory(Symlinks.NOFOLLOW)
        || !root.equals(root.resolveSymbolicLinks())) {
      throw new IOException("Clone source root is not a physical directory: " + root);
    }
    if (first.getBaseName().equals("external") && relative.segmentCount() > 2) {
      Path externalRoot = root.equals(outputBase) ? outputBase.getChild("external") : first;
      Path repository = externalRoot.getChild(relative.getSegment(1));
      Path physicalRepository = repository.resolveSymbolicLinks();
      if (!physicalRepository.isDirectory(Symlinks.NOFOLLOW)
          || !physicalRepository.equals(physicalRepository.resolveSymbolicLinks())) {
        throw new IOException("Clone source repository is not physical: " + repository);
      }
      return new CloneSource(
          physicalRepository, relative.subFragment(2, relative.segmentCount()));
    }
    return new CloneSource(root, relative);
  }

  @VisibleForTesting
  static CloneSource authorizedDeclaredPackageSource(
      Path source, PathFragment staged, Map<PathFragment, ActionInput> declaredInputs,
      SandboxInputs inputs, InputMetadataProvider metadataProvider, Path execRoot,
      @Nullable Path workspace, @Nullable Path outputBase) throws IOException {
    CloneSource ordinary = authorizedCloneSource(source, execRoot, workspace, outputBase);
    PathFragment name = ordinary.relative();
    if (!ordinary.root().equals(execRoot) || !name.equals(staged)
        || name.segmentCount() < 3) {
      return ordinary;
    }
    Path prefix = execRoot;
    for (int i = 0; i < name.segmentCount() - 1; i++) {
      prefix = prefix.getChild(name.getSegment(i));
      if (!prefix.isSymbolicLink()) {
        continue;
      }
      PathFragment packagePrefix = name.subFragment(0, i + 1);
      ActionInput input = declaredInputs.get(name);
      if (i == 0
          || !source.equals(inputs.getFiles().get(name))
          || !(input instanceof SourceArtifact artifact)
          || !name.equals(artifact.getExecPath())
          || artifact.getRoot().isExternal()
          || !prefix.getParentDirectory().equals(
              prefix.getParentDirectory().resolveSymbolicLinks())) {
        throw new IOException("Clone source traverses an untrusted package link: " + prefix);
      }
      // The artifact's Bazel source root, not the link text, authorizes this forest edge.
      Path sourceRoot = artifact.getRoot().getRoot().asPath();
      Path physicalDirectory = sourceRoot.getRelative(packagePrefix);
      if (sourceRoot.getFileSystem() != execRoot.getFileSystem()
          || sourceRoot.startsWith(execRoot)
          || (outputBase != null && sourceRoot.startsWith(outputBase))
          || !sourceRoot.isDirectory(Symlinks.NOFOLLOW)
          || !sourceRoot.equals(sourceRoot.resolveSymbolicLinks())
          || !physicalDirectory.isDirectory(Symlinks.NOFOLLOW)
          || !physicalDirectory.equals(physicalDirectory.resolveSymbolicLinks())
          || !prefix.readSymbolicLink().equals(physicalDirectory.asFragment())) {
        throw new IOException("Clone source traverses an untrusted package link: " + prefix);
      }
      Path physical = sourceRoot.getRelative(name);
      FileArtifactValue metadata = metadataProvider.getInputMetadata(artifact);
      if (metadata == null || metadata.isRemote()) {
        throw new IOException("Clone package source is not a declared physical file: " + source);
      }
      if (physical.isSymbolicLink()) {
        // Stage relative link text in the private sandbox; never follow its host referent.
        String raw;
        try {
          raw = DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
              physicalDirectory.getPathString(),
              name.subFragment(i + 1, name.segmentCount()).getPathString());
        } catch (NativePosixFilesException e) {
          throw new IOException(e.getMessage(), e);
        }
        if (raw == null || raw.startsWith("/")) {
          throw new IOException("Clone package source link is not relative: " + source);
        }
      } else if (!physical.isFile(Symlinks.NOFOLLOW)
          || !physical.equals(physical.resolveSymbolicLinks())
          || metadata.getType() != FileStateType.REGULAR_FILE
          || metadata.getDigest() == null || metadata.getDigest().length != 32) {
        throw new IOException("Clone package source is not a declared physical file: " + source);
      }
      return new CloneSource(
          physicalDirectory, name.subFragment(i + 1, name.segmentCount()));
    }
    return ordinary;
  }

  private Path stageDeclaredExecutable(
      Spawn spawn, SpawnExecutionContext context, Map<PathFragment, ActionInput> declaredInputs,
      SandboxInputs inputs, String toolPath)
      throws IOException, InterruptedException {
    PathFragment executable = PathFragment.create(toolPath);
    if (executable.isEmpty() || executable.isAbsolute()
        || executable.containsUplevelReferences()
        || !executable.getPathString().equals(toolPath)) {
      throw new IOException("Cached executable must be a declared execroot-relative tool");
    }
    ActionInput input = declaredInputs.get(executable);
    Path mapped = inputs.getFiles().get(executable);
    // A directly declared runtime need not flatten a potentially huge transitive tool set.
    if (input == null || mapped == null
        || (!spawn.getToolFiles().getLeaves().contains(input)
            && !spawn.getToolFiles().toSet().contains(input))) {
      throw new IOException("Cached executable is not an exact declared tool input");
    }
    if (execRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256) {
      throw new IOException("Cached executable requires SHA-256 input metadata");
    }
    FileArtifactValue metadata = context.getInputMetadataProvider().getInputMetadata(input);
    if (metadata == null || metadata.getDigest() == null || metadata.getDigest().length != 32) {
      throw new IOException("Cached executable requires a trusted SHA-256 input digest");
    }
    Path physical = mapped.resolveSymbolicLinks();
    if (!physical.startsWith(execRoot)
        && !isDeclaredSourceReferent(
            physical, declaredInputs, inputs, context.getInputMetadataProvider(), execRoot)) {
      throw new IOException("Cached executable outside execroot lacks a declared source referent");
    }
    return DarwinCloneExecutableCache.stage(executableCacheBase, sandboxBase, physical,
        metadata.getDigest());
  }

  @VisibleForTesting
  static boolean isDeclaredGeneratedRunfilesMember(
      PathFragment staged, SandboxInputs inputs, Path execRoot) {
    String path = staged.getPathString();
    int marker = path.indexOf(".runfiles/");
    if (marker < 0 || staged.segmentCount() < 6
        || !staged.getSegment(0).equals("bazel-out")
        || !staged.getSegment(2).equals("bin")) {
      return false;
    }
    PathFragment tree = PathFragment.create(path.substring(0, marker + ".runfiles".length()));
    Path mappedTree = inputs.getFiles().get(tree);
    Path mappedMember = inputs.getFiles().get(staged);
    return mappedTree != null && mappedTree.equals(execRoot.getRelative(tree))
        || mappedMember != null && mappedMember.equals(execRoot.getRelative(staged));
  }

  @VisibleForTesting
  static boolean isDeclaredWorkspaceReferent(
      Path referent, Map<PathFragment, ActionInput> declaredInputs, SandboxInputs inputs,
      InputMetadataProvider metadataProvider, Path execRoot, @Nullable Path workspace)
      throws IOException {
    if (workspace == null || !referent.startsWith(workspace)
        || !referent.isFile(Symlinks.NOFOLLOW)
        || !referent.equals(referent.resolveSymbolicLinks())) {
      return false;
    }
    PathFragment direct = referent.relativeTo(workspace);
    if (isDeclaredSourceReferentEntry(referent, direct, declaredInputs.get(direct), inputs,
        metadataProvider, execRoot)) {
      return true;
    }
    return isDeclaredSourceReferent(referent, declaredInputs, inputs, metadataProvider, execRoot);
  }

  @VisibleForTesting
  static boolean isDeclaredWorkspaceSourceAlias(
      Path source, PathFragment name, Map<PathFragment, ActionInput> declaredInputs,
      SandboxInputs inputs, InputMetadataProvider metadataProvider, Path execRoot,
      @Nullable Path workspace) throws IOException {
    return workspace != null
        && workspace.equals(declaredSourceAliasRoot(
            source, name, declaredInputs, inputs, metadataProvider, execRoot,
            /* outputBase= */ null));
  }

  @Nullable
  private static Path declaredSourceAliasRoot(
      Path source, PathFragment name, Map<PathFragment, ActionInput> declaredInputs,
      SandboxInputs inputs, InputMetadataProvider metadataProvider, Path execRoot,
      @Nullable Path outputBase) throws IOException {
    if (name.isEmpty()
        || !source.equals(execRoot.getRelative(name))
        || !source.equals(inputs.getFiles().get(name))
        || !(declaredInputs.get(name) instanceof SourceArtifact artifact)
        || !name.equals(artifact.getExecPath())
        || artifact.getRoot() == null
        || artifact.getRoot().isExternal()
        || !source.isSymbolicLink()
        || !source.getParentDirectory().isDirectory(Symlinks.NOFOLLOW)
        || !source.getParentDirectory().equals(
            source.getParentDirectory().resolveSymbolicLinks())) {
      return null;
    }
    Path sourceRoot = artifact.getRoot().getRoot().asPath();
    if (sourceRoot.getFileSystem() != execRoot.getFileSystem()
        || sourceRoot.startsWith(execRoot)
        || (outputBase != null && sourceRoot.startsWith(outputBase))
        || !sourceRoot.isDirectory(Symlinks.NOFOLLOW)
        || !sourceRoot.equals(sourceRoot.resolveSymbolicLinks())) {
      return null;
    }
    Path physical = sourceRoot.getRelative(name);
    if (!physical.isFile(Symlinks.NOFOLLOW)
        || !physical.equals(physical.resolveSymbolicLinks())) {
      return null;
    }
    FileArtifactValue metadata = metadataProvider.getInputMetadata(artifact);
    if (metadata == null || metadata.getType() != FileStateType.REGULAR_FILE
        || metadata.getDigest() == null || metadata.getDigest().length != 32
        || metadata.isRemote()) {
      return null;
    }
    try {
      // Never authorize a different host path merely because the link resolves to the same file.
      return physical.getPathString().equals(DarwinCloneFiles.readlink(source.getPathString()))
          ? sourceRoot : null;
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private static boolean isDeclaredSourceReferent(
      Path referent, Map<PathFragment, ActionInput> declaredInputs, SandboxInputs inputs,
      InputMetadataProvider metadataProvider, Path execRoot) throws IOException {
    if (!referent.isFile(Symlinks.NOFOLLOW)
        || !referent.equals(referent.resolveSymbolicLinks())) {
      return false;
    }
    for (var entry : declaredInputs.entrySet()) {
      if (isDeclaredSourceReferentEntry(referent, entry.getKey(), entry.getValue(), inputs,
          metadataProvider, execRoot)) {
        return true;
      }
    }
    return false;
  }

  private static boolean isDeclaredSourceReferentEntry(
      Path referent, PathFragment name, @Nullable ActionInput input, SandboxInputs inputs,
      InputMetadataProvider metadataProvider, Path execRoot) throws IOException {
    if (!(input instanceof SourceArtifact artifact) || !name.equals(artifact.getExecPath())) {
      return false;
    }
    Path source = inputs.getFiles().get(name);
    if (source == null || !source.equals(execRoot.getRelative(name))
        || !source.isFile(Symlinks.NOFOLLOW)
        || !source.resolveSymbolicLinks().equals(referent)) {
      return false;
    }
    FileArtifactValue metadata = metadataProvider.getInputMetadata(artifact);
    return metadata != null && metadata.getType() == FileStateType.REGULAR_FILE
        && metadata.getDigest() != null && metadata.getDigest().length == 32
        && !metadata.isRemote();
  }

  @VisibleForTesting
  static boolean shouldCloneInputs(boolean cloneAllInputs, boolean clonePrivateWorkers, Spawn spawn)
      throws IOException {
    String cachedRuntime = spawn.getExecutionInfo().get(CLONE_CACHED_RUNTIME);
    String auxiliary = spawn.getExecutionInfo().get(CLONE_CACHED_AUXILIARY);
    String auxiliaryEnv = spawn.getExecutionInfo().get(CLONE_CACHED_AUXILIARY_ENV);
    if (spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE)
        && !"1".equals(spawn.getExecutionInfo().get(CLONE_CACHED_EXECUTABLE))) {
      throw new IOException("Invalid cached executable support value; expected 1");
    }
    if (spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE)
        && cachedRuntime != null
        && spawn.getEnvironment().containsKey(ORIGINAL_EXECUTABLE_ENV)) {
      throw new IOException("Original cached executable environment variable is reserved");
    }
    if (spawn.getExecutionInfo().containsKey(CLONE_CACHED_AUXILIARY)
        != spawn.getExecutionInfo().containsKey(CLONE_CACHED_AUXILIARY_ENV)) {
      throw new IOException("Cached auxiliary requires both tool and environment markers");
    }
    if (auxiliary != null) {
      validateCachedToolPath(auxiliary);
      if (auxiliaryEnv == null || !auxiliaryEnv.matches("[A-Z][A-Z0-9_]*")
          || auxiliaryEnv.equals("PATH") || auxiliaryEnv.equals("HOME")
          || auxiliaryEnv.equals("TMPDIR") || auxiliaryEnv.startsWith("BAZEL_")
          || auxiliaryEnv.startsWith("JS_BINARY__") || auxiliaryEnv.startsWith("DYLD_")
          || auxiliaryEnv.startsWith("LD_")) {
        throw new IOException("Invalid cached auxiliary environment variable");
      }
      if (spawn.getEnvironment().containsKey(auxiliaryEnv)
          || spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE)
          || auxiliary.equals(cachedRuntime)
          || (!spawn.getArguments().isEmpty()
              && auxiliary.equals(spawn.getArguments().get(0)))) {
        throw new IOException("Conflicting cached auxiliary tool or environment");
      }
    }
    if (spawn.getExecutionInfo().containsKey(CLONE_CACHED_RUNTIME)) {
      validateCachedToolPath(cachedRuntime);
      if (spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE)
          && !spawn.getArguments().isEmpty()
          && cachedRuntime.equals(spawn.getArguments().get(0))) {
        throw new IOException("Cached launcher and runtime must be distinct tools");
      }
      if (spawn.getEnvironment().containsKey(CACHED_RUNTIME_ENV)) {
        throw new IOException("Cached runtime environment variable is reserved");
      }
    }
    if (spawn.getExecutionInfo().containsKey("supports-darwin-clone-private-worker-bootstrap")
        && !"1".equals(
            spawn.getExecutionInfo().get("supports-darwin-clone-private-worker-bootstrap"))) {
      throw new IOException("Invalid clone-private worker bootstrap value; expected 1");
    }
    if (spawn.getExecutionInfo().containsKey("requires-darwin-clone-private-staging")
        && !"1".equals(spawn.getExecutionInfo().get("requires-darwin-clone-private-staging"))) {
      throw new IOException("Invalid requires-darwin-clone-private-staging value; expected 1");
    }
    if ("1".equals(spawn.getExecutionInfo().get("requires-darwin-clone-private-staging"))
        || "1".equals(
            spawn.getExecutionInfo().get("supports-darwin-clone-private-worker-bootstrap"))) {
      if (!cloneAllInputs && !clonePrivateWorkers) {
        throw new IOException("Marked clone-private spawn requires a Darwin clone option");
      }
      return true;
    }
    return cloneAllInputs
        || (clonePrivateWorkers
            && (spawn.getExecutionInfo().containsKey(CLONE_CACHED_EXECUTABLE)
                || cachedRuntime != null || auxiliary != null));
  }

  private static void validateCachedToolPath(String tool) throws IOException {
    if (tool == null || tool.isEmpty() || !PathFragment.isNormalized(tool)) {
      throw new IOException("Invalid cached tool path");
    }
    PathFragment path = PathFragment.create(tool);
    if (path.isAbsolute() || path.containsUplevelReferences()
        || !path.getPathString().equals(tool)) {
      throw new IOException("Invalid cached tool path");
    }
  }

  @VisibleForTesting
  static ImmutableMap<String, String> withCachedLauncherEnvironment(
      ImmutableMap<String, String> environment, Path sandboxExecRoot, String launcher)
      throws IOException {
    if (environment.containsKey(ORIGINAL_EXECUTABLE_ENV)) {
      throw new IOException("Original cached executable environment variable is reserved");
    }
    validateCachedToolPath(launcher);
    return ImmutableMap.<String, String>builder()
        .putAll(environment)
        .put(ORIGINAL_EXECUTABLE_ENV, sandboxExecRoot.getRelative(launcher).getPathString())
        .buildOrThrow();
  }

  @VisibleForTesting
  static ImmutableList<String> withCachedLauncherArguments(
      ImmutableList<String> arguments, Path cachedLauncher) {
    return ImmutableList.<String>builder()
        .add(cachedLauncher.getPathString())
        .addAll(arguments.subList(1, arguments.size()))
        .build();
  }

  @VisibleForTesting
  static void checkDistinctCachedExecutables(
      @Nullable Path cachedLauncher, @Nullable Path cachedRuntime, @Nullable Path cachedAuxiliary)
      throws IOException {
    if (cachedLauncher != null && cachedLauncher.equals(cachedRuntime)) {
      throw new IOException("Cached launcher and runtime resolve to the same executable");
    }
    if (cachedAuxiliary != null && (cachedAuxiliary.equals(cachedLauncher)
        || cachedAuxiliary.equals(cachedRuntime))) {
      throw new IOException("Cached auxiliary resolves to another cached executable");
    }
  }

  @VisibleForTesting
  static ImmutableMap<String, String> withCachedAuxiliaryEnvironment(
      ImmutableMap<String, String> environment, String name, Path executable) throws IOException {
    if (environment.containsKey(name)) {
      throw new IOException("Cached auxiliary environment variable is reserved");
    }
    return ImmutableMap.<String, String>builder()
        .putAll(environment)
        .put(name, executable.getPathString())
        .buildOrThrow();
  }

  /** Escapes quotes and backslashes for Apple SBPL Scheme string literals. */
  private static String escapeSchemeString(String s) {
    if (s == null) {
      return "";
    }
    return s.replace("\\", "\\\\").replace("\"", "\\\"");
  }

  private static void denyHostPaths(PrintWriter out, String operation, Iterable<Path> paths)
      throws IOException {
    out.println("(deny " + operation);
    for (Path path : paths) {
      Path resolved = path.resolveSymbolicLinks();
      out.println("    (subpath \"" + escapeSchemeString(resolved.getPathString()) + "\")");
      if (!resolved.equals(path)) {
        out.println("    (subpath \"" + escapeSchemeString(path.getPathString()) + "\")");
      }
    }
    out.println(")");
  }

  private static boolean overlaps(Path first, Path second) {
    return first.startsWith(second) || second.startsWith(first);
  }

  private static Path resolveExistingParents(Path path) throws IOException {
    ArrayDeque<String> missing = new ArrayDeque<>();
    Path parent = path;
    while (parent != null && parent.statIfFound(Symlinks.NOFOLLOW) == null) {
      missing.addFirst(parent.getBaseName());
      parent = parent.getParentDirectory();
    }
    if (parent == null) {
      throw new IOException("No existing ancestor of " + path);
    }
    Path resolved = parent.resolveSymbolicLinks();
    for (String segment : missing) {
      resolved = resolved.getChild(segment);
    }
    return resolved;
  }

  private static boolean isWritableByLegacyAction(Path path, Set<Path> writableRoots)
      throws IOException {
    Path resolved = resolveExistingParents(path);
    for (Path writable : writableRoots) {
      if (path.startsWith(writable) || resolved.startsWith(writable)) {
        return true;
      }
    }
    return false;
  }

  private static Path resolveLogPath(
      Path path, @Nullable Path sandboxBase, @Nullable Path executableCacheBase)
      throws IOException {
    // JavaSubprocessFactory unlinks an existing log leaf before opening its own redirect.
    // Resolving that leaf for the wrapper would send its output to a different file.
    if (path.isSymbolicLink()) {
      throw new IOException("Cloned sandbox log must not be a symlink: " + path);
    }
    Path resolved = resolveExistingParents(path);
    if (sandboxBase != null) {
      Path cache = sandboxBase.getChild(LEGACY_DECLARED_TOOL_CACHE_BASE);
      Path executableCache = sandboxBase.getChild(DarwinCloneExecutableCache.CACHE_DIR);
      if (path.startsWith(cache) || resolved.startsWith(cache)
          || path.startsWith(executableCache) || resolved.startsWith(executableCache)) {
        throw new IOException("Cloned sandbox log overlaps private tool cache: " + path);
      }
    }
    if (executableCacheBase != null) {
      Path cache = executableCacheBase.getChild(DarwinCloneExecutableCache.CACHE_DIR);
      if (path.startsWith(cache) || resolved.startsWith(cache)) {
        throw new IOException("Cloned sandbox log overlaps private executable cache: " + path);
      }
    }
    return resolved;
  }

  @VisibleForTesting
  static void writeConfig(
      Path sandboxConfigPath,
      Set<Path> writableDirs,
      Set<Path> inaccessiblePaths,
      boolean allowNetwork,
      @Nullable Path statisticsPath,
      @Nullable Path hostExecRoot,
      @Nullable Path hostWorkspace,
      @Nullable Path sandboxPath,
      @Nullable FileOutErr outErr,
      @Nullable Path cloneProcessWrapper,
      @Nullable Path sandboxBase)
      throws IOException {
    writeConfig(
        sandboxConfigPath, writableDirs, inaccessiblePaths, allowNetwork, statisticsPath,
        hostExecRoot, hostWorkspace, sandboxPath, outErr, cloneProcessWrapper, sandboxBase,
        /* privateWorkerBase= */ null);
  }

  private static void writeConfig(
      Path sandboxConfigPath,
      Set<Path> writableDirs,
      Set<Path> inaccessiblePaths,
      boolean allowNetwork,
      @Nullable Path statisticsPath,
      @Nullable Path hostExecRoot,
      @Nullable Path hostWorkspace,
      @Nullable Path sandboxPath,
      @Nullable FileOutErr outErr,
      @Nullable Path cloneProcessWrapper,
      @Nullable Path sandboxBase,
      @Nullable Path privateWorkerBase)
      throws IOException {
    writeConfig(
        sandboxConfigPath, writableDirs, inaccessiblePaths, allowNetwork, statisticsPath,
        hostExecRoot, hostWorkspace, sandboxPath, outErr, cloneProcessWrapper, sandboxBase,
        privateWorkerBase, /* executableCacheBase= */ null, /* cachedExecutable= */ null);
  }

  @VisibleForTesting
  static void writeConfig(
      Path sandboxConfigPath,
      Set<Path> writableDirs,
      Set<Path> inaccessiblePaths,
      boolean allowNetwork,
      @Nullable Path statisticsPath,
      @Nullable Path hostExecRoot,
      @Nullable Path hostWorkspace,
      @Nullable Path sandboxPath,
      @Nullable FileOutErr outErr,
      @Nullable Path cloneProcessWrapper,
      @Nullable Path sandboxBase,
      @Nullable Path privateWorkerBase,
      @Nullable Path executableCacheBase,
      @Nullable Path cachedExecutable)
      throws IOException {
    writeConfig(
        sandboxConfigPath, writableDirs, inaccessiblePaths, allowNetwork, statisticsPath,
        hostExecRoot, hostWorkspace, sandboxPath, outErr, cloneProcessWrapper, sandboxBase,
        privateWorkerBase, executableCacheBase, cachedExecutable, /* cachedAuxiliary= */ null);
  }

  @VisibleForTesting
  static void writeConfig(
      Path sandboxConfigPath,
      Set<Path> writableDirs,
      Set<Path> inaccessiblePaths,
      boolean allowNetwork,
      @Nullable Path statisticsPath,
      @Nullable Path hostExecRoot,
      @Nullable Path hostWorkspace,
      @Nullable Path sandboxPath,
      @Nullable FileOutErr outErr,
      @Nullable Path cloneProcessWrapper,
      @Nullable Path sandboxBase,
      @Nullable Path privateWorkerBase,
      @Nullable Path executableCacheBase,
      @Nullable Path cachedExecutable,
      @Nullable Path cachedAuxiliary)
      throws IOException {
    if (cachedAuxiliary != null && cachedAuxiliary.equals(cachedExecutable)) {
      throw new IOException("Cached auxiliary and runtime must be distinct");
    }
    if (cloneProcessWrapper != null && isBlocked(cloneProcessWrapper, inaccessiblePaths)) {
      throw new IOException("Cloned sandbox process wrapper is blocked: " + cloneProcessWrapper);
    }
    ImmutableList.Builder<Path> cachedLeavesBuilder = ImmutableList.builder();
    if (cachedExecutable != null) {
      cachedLeavesBuilder.add(cachedExecutable);
    }
    if (cachedAuxiliary != null) {
      cachedLeavesBuilder.add(cachedAuxiliary);
    }
    ImmutableList<Path> cachedLeaves = cachedLeavesBuilder.build();
    for (Path cachedLeaf : cachedLeaves) {
      if (hostExecRoot == null || executableCacheBase == null
          || !cachedLeaf.getParentDirectory().getParentDirectory()
              .equals(executableCacheBase.getChild(DarwinCloneExecutableCache.CACHE_DIR))
          || cachedLeaf.startsWith(hostExecRoot.resolveSymbolicLinks())
          || (hostWorkspace != null
              && cachedLeaf.startsWith(hostWorkspace.resolveSymbolicLinks()))
          || !cachedLeaf.equals(cachedLeaf.resolveSymbolicLinks())
          || !cachedLeaf.isFile(Symlinks.NOFOLLOW)
          || isBlocked(cachedLeaf, inaccessiblePaths)) {
        throw new IOException("Unsafe cloned sandbox executable cache path: " + cachedLeaf);
      }
    }
    PrintWriter out =
        new PrintWriter(
            new BufferedWriter(new OutputStreamWriter(sandboxConfigPath.getOutputStream(), UTF_8)));
    try (out) {
      // Note: In Apple's sandbox configuration language, the *last* matching rule wins.
      out.println("(version 1)");
      out.println("(debug deny)");
      out.println("(allow default)");
      if (hostExecRoot == null) {
        out.println("(allow process-exec (with no-sandbox) (literal \"/bin/ps\"))");
      }

      if (!allowNetwork) {
        out.println("(deny network*)");
      }
      if (!allowNetwork && hostExecRoot == null) {
        // Legacy actions keep local networking; cloned actions must not use a host service
        // (including a Unix socket) to read files outside their private input tree.
        // Binding to any local address must be allowed: servers commonly bind to the wildcard
        // address (0.0.0.0 or ::), which the "localhost" filter does not match. Outbound
        // traffic stays restricted to loopback by the rules below, so a sandboxed spawn still
        // cannot reach another host.
        //
        // Inbound traffic cannot be restricted the same way. macOS decides network-inbound
        // from the local address alone, and "localhost" there matches every address assigned
        // to the machine rather than just 127.0.0.1 and ::1, so a peer elsewhere on the
        // network can reach a spawn that listens on a non-loopback address. Filtering
        // network-inbound on the remote address is not an option: such a rule compiles but
        // has no effect. The Linux sandbox does not have this gap because its network
        // namespace only ever has a loopback interface.
        // See https://github.com/bazelbuild/bazel/issues/14828.
        out.println("(allow network-bind (local ip \"*:*\"))");
        out.println("(allow network-inbound (local ip \"localhost:*\"))");
        out.println("(allow network* (remote ip \"localhost:*\"))");
        // Unix domain sockets are filesystem-scoped IPC and cannot reach other hosts, so
        // allow them in both directions, just like the Linux network namespace does.
        out.println("(allow network* (local unix-socket))");
        out.println("(allow network* (remote unix-socket))");
      }

      // By default, everything is read-only.
      out.println("(deny file-write*)");

      out.println("(allow file-write*");
      for (Path path : writableDirs) {
        out.println("    (subpath \"" + escapeSchemeString(path.getPathString()) + "\")");
      }
      if (statisticsPath != null) {
        out.println("    (literal \"" + escapeSchemeString(statisticsPath.getPathString()) + "\")");
      }
      out.println(")");

      if (!inaccessiblePaths.isEmpty() && hostExecRoot == null) {
        out.println("(deny file-read*");
        // The sandbox configuration file is not part of a cache key and sandbox-exec doesn't care
        // about ordering of paths in expressions, so it's fine if the iteration order is random.
        for (Path inaccessiblePath : inaccessiblePaths) {
          out.println("    (subpath \"" + escapeSchemeString(inaccessiblePath.toString()) + "\")");
        }
        out.println(")");
      }
      if (hostExecRoot != null) {
        // The root directory itself must remain readable for dyld to launch even /bin/sh.
        // A root-scoped deny, unlike an unfiltered one, permits this narrow exception.
        out.println("(deny file-read* (subpath \"/\"))");
        out.println("(allow file-read* (literal \"/\")");
        for (String systemPath :
            ImmutableList.of("/System", "/usr/bin", "/usr/lib", "/bin", "/sbin", "/dev")) {
          out.println("    (subpath \"" + systemPath + "\")");
        }
        // The x86_64 translation runtime lives outside the system subpaths above.
        out.println("    (literal \"/Library/Apple/usr/libexec/oah/libRosettaRuntime\")");
        out.println("    (literal \"/private/var/select/sh\")");
        out.println("    (subpath \"" + escapeSchemeString(sandboxPath.getPathString()) + "\")");
        out.println(")");
        out.println("(allow file-read*");
        for (Path parent = sandboxPath.getParentDirectory();
            parent != null;
            parent = parent.getParentDirectory()) {
          out.println("    (literal \"" + escapeSchemeString(parent.getPathString()) + "\")");
        }
        out.println(")");
        // Never let an exception for the sandbox tree or runtime mask an original host root.
        denyHostPaths(out, "file-read*", ImmutableList.of(hostExecRoot));
        if (hostWorkspace != null) {
          denyHostPaths(out, "file-read*", ImmutableList.of(hostWorkspace));
        }
        out.println("(deny file-write* (subpath \"/\"))");
        out.println("(allow file-write* (subpath \""
            + escapeSchemeString(sandboxPath.getPathString())
            + "\") (subpath \"/dev\"))");
        out.println("(deny process-exec (subpath \"/\"))");
        out.println("(allow process-exec (subpath \""
            + escapeSchemeString(sandboxPath.getPathString())
            + "\") (subpath \"/System\") (subpath \"/usr/bin\") (subpath \"/bin\") (subpath \"/sbin\"))");
        ImmutableList<Path> hostPaths =
            hostWorkspace == null
                ? ImmutableList.of(hostExecRoot)
                : ImmutableList.of(hostExecRoot, hostWorkspace);
        denyHostPaths(out, "file-write*", hostPaths);
        denyHostPaths(out, "process-exec", hostPaths);
        for (Path cachedLeaf : cachedLeaves) {
          for (Path parent = cachedLeaf.getParentDirectory();
              parent != null;
              parent = parent.getParentDirectory()) {
            out.println("(allow file-read-metadata (literal \""
                + escapeSchemeString(parent.getPathString()) + "\"))");
          }
          String literal = "(literal \"" + escapeSchemeString(cachedLeaf.getPathString()) + "\")";
          out.println("(allow file-read* " + literal + ")");
          out.println("(allow process-exec " + literal + ")");
          out.println("(deny file-write* " + literal + ")");
        }
        String wrapper = escapeSchemeString(cloneProcessWrapper.getPathString());
        out.println("(allow file-read* (literal \"" + wrapper + "\"))");
        out.println("(allow process-exec (literal \"" + wrapper + "\"))");
        for (Path logPath : ImmutableList.of(outErr.getOutputPath(), outErr.getErrorPath())) {
          String literal =
              "(literal \""
                  + escapeSchemeString(
                      resolveLogPath(logPath, sandboxBase, executableCacheBase).getPathString())
                  + "\")";
          out.println("(allow file-read* " + literal + ")");
          out.println("(allow file-write* " + literal + ")");
        }
      }
      if (hostExecRoot != null && !inaccessiblePaths.isEmpty()) {
        // Seatbelt uses the last matching rule. A blocked path must override every system,
        // sandbox, wrapper and log read exception emitted above.
        out.println("(deny file-read*");
        for (Path inaccessiblePath : inaccessiblePaths) {
          out.println("    (subpath \"" + escapeSchemeString(inaccessiblePath.toString()) + "\")");
        }
        out.println(")");
      }
      if (hostExecRoot == null && sandboxBase != null) {
        // Unmarked actions can run alongside clone-private workers. Their legacy policy must not
        // let the otherwise writable host temp directory expose another action's private state.
        ImmutableList.Builder<Path> privateRoots =
            ImmutableList.<Path>builder()
                .add(sandboxBase.getChild(SandboxStash.CLONE_SANDBOX_STASH_BASE))
                .add(sandboxBase.getChild(DarwinCloneExecutableCache.CACHE_DIR))
                .add(sandboxBase.getChild(LEGACY_DECLARED_TOOL_CACHE_BASE))
                .add(sandboxBase.getChild(CLONE_PRIVATE_SANDBOX_DIR));
        if (executableCacheBase != null) {
          privateRoots.add(executableCacheBase.getChild(DarwinCloneExecutableCache.CACHE_DIR));
        }
        if (privateWorkerBase != null) {
          privateRoots.add(privateWorkerBase);
        }
        Set<Path> writableRoots = new HashSet<>(writableDirs);
        for (Path writable : writableDirs) {
          writableRoots.add(resolveExistingParents(writable));
        }
        ImmutableSet.Builder<Path> protectedRoots = ImmutableSet.builder();
        for (Path privateRoot : privateRoots.build()) {
          protectedRoots.add(privateRoot, resolveExistingParents(privateRoot));
        }
        for (Path privateRoot : protectedRoots.build()) {
          String subpath =
              "(subpath \"" + escapeSchemeString(privateRoot.getPathString()) + "\")";
          out.println("(deny file-read* " + subpath + ")");
          out.println("(deny file-write* " + subpath + ")");
          out.println("(deny process-exec " + subpath + ")");
          // A subpath denial alone is ineffective if an action can rename a writable ancestor
          // and access the same tree under a new path. Protect each movable directory itself.
          for (Path parent = privateRoot.getParentDirectory();
              parent != null && parent.getParentDirectory() != null
                  && isWritableByLegacyAction(parent.getParentDirectory(), writableRoots);
              parent = parent.getParentDirectory()) {
            out.println("(deny file-write* (literal \""
                + escapeSchemeString(parent.getPathString()) + "\"))");
          }
        }
      }
    }
    if (out.checkError()) {
      throw new IOException("Could not write Darwin sandbox policy: " + sandboxConfigPath);
    }
  }

  @Override
  public String getName() {
    return "darwin-sandbox";
  }
}
