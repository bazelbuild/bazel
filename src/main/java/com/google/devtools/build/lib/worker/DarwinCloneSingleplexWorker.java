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

package com.google.devtools.build.lib.worker;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerIncrementalInputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInlineOutputs;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputSwap;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerProcessIdentity;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerQuiescence;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerSandboxPolicy;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerProtocol.ClonePrivateFallbackReason;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/** A default-off, single-request clone-private Darwin worker. Never stages a host input symlink. */
final class DarwinCloneSingleplexWorker extends SingleplexWorker {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final Path workerBase;
  private final Path workerRoot;
  private final Path processWrapper;
  private final ClonePrivateToolProofStore.Receipt receipt;
  private final Path pidFile;
  private final Path policy;

  @Nullable private DarwinCloneWorkerQuiescence.Identity child;
  @Nullable private Subprocess wrapper;
  @Nullable private WorkResponse pendingResponse;
  @Nullable private SandboxOutputs preparedOutputs;
  @Nullable private DarwinCloneWorkerIncrementalInputs.Manifest manifest;
  @Nullable private PathFragment scriptName;
  private Set<String> mappedInputs = Set.of();
  private Set<String> regularInputs = Set.of();
  private Set<String> virtualFlagFiles = Set.of();
  private Map<PathFragment, Path> flagSources = Map.of();
  private Map<PathFragment, byte[]> flagDigests = Map.of();
  private boolean prepared;
  private boolean nativeSwc;
  private boolean launched;
  private boolean requestSent;
  private boolean handoffUncertain;
  private boolean quarantine;
  private boolean destroyed;
  private boolean ownsPrivateTree;

  DarwinCloneSingleplexWorker(
      WorkerKey key,
      int id,
      Path workerBase,
      Path workerRoot,
      Path logFile,
      WorkerOptions options,
      Path processWrapper,
      ClonePrivateToolProofStore.Receipt receipt,
      @Nullable VirtualCgroupFactory cgroup) {
    super(key, id, workerRoot.getRelative("execroot/_main"), logFile, options, cgroup);
    this.workerBase = workerBase;
    this.workerRoot = workerRoot;
    this.processWrapper = processWrapper;
    this.receipt = receipt;
    this.pidFile = workerBase.getChild("child.pid");
    this.policy = workerRoot.getChild("worker.sb");
  }

  @Override
  public boolean isSandboxed() {
    return true;
  }

  @Override
  public void prepareExecution(
      SandboxInputs inputs,
      SandboxOutputs outputs,
      Set<PathFragment> workerFiles,
      ImmutableMap<String, String> clientEnv)
      throws IOException {
    throw new IOException("Generic preparation cannot enter the clone-private worker");
  }

  /** Only the runner's exact mapped split may enter this preparation path. */
  @Override
  public synchronized void prepareClonePrivateExecution(
      DarwinCloneWorkerMappedInputs.SplitInputs split,
      SandboxOutputs outputs,
      ImmutableMap<String, String> clientEnv)
      throws IOException, InterruptedException, UserExecException {
    if (destroyed || quarantine || prepared || pendingResponse != null) {
      throw new IOException("Clone-private worker is busy or has been invalidated");
    }
    validate(split, outputs, clientEnv);
    try {
      if (!launched) {
        createPrivateTree();
        DarwinCloneWorkerTools.stageBeforeLaunch(
            true, workerBase, workerRoot, workerKey.getExecRoot(),
            workerKey.getClonePrivateTools(), receipt.proof(), receipt.selectionKey());
        DarwinCloneWorkerIncrementalInputs.PreparedStage stage =
            DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
                true, workerBase, workerRoot, workerKey.getExecRoot(), split.regular().inputs(),
                split.regular().copyDigestsForStager(), split.regular().workspaceSources());
        publishAndDispose(null, stage);
        Path executable = executable();
        DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
            policy, workerRoot, workerKey.getExecRoot(), null,
            workerRoot.getChild("inputs"), workerRoot.getChild("tools"),
            workerRoot.getChild("out"), workerRoot.getChild("tmp"),
            workerRoot.getChild("logs"), workerRoot.getChild("execroot"),
            executable, workerRoot.getRelative("logs/stdout"), logFile,
            /* denyFork= */ true);
      } else {
        // The runner must issue the receipt only for an explicitly marked synchronous-inline
        // action. Its rule/adapter owns the logical fs.writeSync response contract; this class
        // confines physical effects even when an adapter returns stale or dishonest bytes.
        if (manifest == null || child == null || wrapper == null || !wrapper.isAlive()) {
          throw new IOException("Clone-private reuse has no live verified worker or input manifest");
        }
        DarwinCloneWorkerQuiescence.withStoppedOrKillOnFailure(
            true, child,
            () -> {
              if (!wrapper.isAlive()) {
                throw new IOException("Clone-private wrapper exited before input exchange");
              }
              try {
                manifest = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
                    true, workerBase, workerRoot, workerKey.getExecRoot(), manifest,
                    split.regular().inputs(), split.regular().copyDigestsForStager(),
                    split.regular().workspaceSources());
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while exchanging stopped-worker inputs", e);
              }
              return null;
            });
      }
      preparedOutputs = outputs;
      Set<String> allowed = new HashSet<>();
      split.regular().inputs().getFiles().keySet().forEach(p -> allowed.add(p.getPathString()));
      regularInputs = Set.copyOf(allowed);
      workerKey.getClonePrivateTools().tools().keySet().forEach(p -> allowed.add(p.getPathString()));
      mappedInputs = Set.copyOf(allowed);
      Set<String> flags = new HashSet<>();
      split.requestFlagFiles().getFiles().keySet().forEach(p -> flags.add(p.getPathString()));
      virtualFlagFiles = Set.copyOf(flags);
      flagSources = Map.copyOf(split.requestFlagFiles().getFiles());
      Map<PathFragment, byte[]> expectedFlags = new HashMap<>();
      for (Map.Entry<VirtualActionInput, byte[]> entry :
          split.requestFlagFiles().getVirtualInputDigests().entrySet()) {
        expectedFlags.put(entry.getKey().getExecPath(), entry.getValue().clone());
      }
      if (!expectedFlags.keySet().equals(flagSources.keySet())) {
        throw new IOException("Incomplete clone-private request flag digests");
      }
      flagDigests = Map.copyOf(expectedFlags);
      prepared = true;
      if (!launched) {
        // SingleplexWorker initializes the bounded protobuf protocol; it stages no inputs here.
        super.prepareExecution(
            new SandboxInputs(Map.of(), Map.of(), Map.of()), outputs, Set.of(), clientEnv);
        launched = true;
      }
      requestSent = false;
    } catch (IOException | InterruptedException | UserExecException | RuntimeException | Error e) {
      quarantine |= handoffUncertain || child != null;
      try {
        destroy();
      } catch (RuntimeException cleanup) {
        e.addSuppressed(cleanup);
      }
      throw e;
    }
  }

  private void publishAndDispose(
      @Nullable DarwinCloneWorkerIncrementalInputs.Manifest old,
      DarwinCloneWorkerIncrementalInputs.PreparedStage stage) throws IOException {
    try {
      DarwinCloneWorkerIncrementalInputs.publishPrepared(
          true, workerBase, workerRoot, old, stage);
      DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage.stagedInputs());
      manifest = stage.manifest();
    } catch (IOException failure) {
      // An exchange may already have happened. Never resume or reuse after uncertain disposal.
      quarantine = true;
      throw failure;
    }
  }

  private void validate(
      DarwinCloneWorkerMappedInputs.SplitInputs split,
      SandboxOutputs outputs,
      ImmutableMap<String, String> clientEnv)
      throws IOException {
    if (OS.getCurrent() != OS.DARWIN || !workerKey.isClonePrivate()
        || workerKey.getClonePrivateTools() == null || receipt == null
        || receipt.proof() == null || receipt.selectionKey() == null
        || !receipt.proof().matchesExecRoot(workerKey.getExecRoot())
        || !receipt.proof().snapshot().sameManifest(workerKey.getClonePrivateTools())
        || !receipt.selectionKey().equals(receipt.proof().selectionKey())
        || split == null || outputs == null || clientEnv == null || cgroupFactory != null
        || !workerRoot.getParentDirectory().equals(workerBase)
        || !logFile.equals(workerRoot.getRelative("logs/stderr"))
        || workerKey.getArgs().isEmpty()
        || !split.tools().getFiles().keySet().stream()
            .allMatch(workerKey.getClonePrivateTools().tools()::containsKey)
        || !split.tools().getSymlinks().keySet().stream()
            .allMatch(workerKey.getClonePrivateTools().tools()::containsKey)
        || split.tools().getFiles().size() + split.tools().getSymlinks().size()
            != workerKey.getClonePrivateTools().tools().size()
        || !split.requestFlagFiles().getSymlinks().isEmpty()
        || outputs.files().size() != 1 || !outputs.dirs().isEmpty()) {
      // Cgroup containment has not been proven for the wrapper's sandbox-exec child.
      throw new IOException("Unsupported clone-private worker split, environment or output");
    }
    Map.Entry<PathFragment, PathFragment> output = outputs.files().entrySet().iterator().next();
    if (!safeRelative(output.getKey()) || !output.getKey().equals(output.getValue())) {
      throw new IOException("Clone-private worker requires one direct inline output");
    }
    if (!".".equals(workerKey.getEnv().get("BAZEL_BINDIR"))
        || workerKey.getEnv().get("TMPDIR") == null
        || !workerKey.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      throw new IOException("Unverified clone-private worker startup environment");
    }
    ImmutableList<String> args = workerKey.getArgs();
    boolean nativeStartup = nativeSwcStartup(args);
    if (!nativeStartup) {
      if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
          || !args.get(3).equals("--imports")
          || (!args.get(4).equals("--cohort=" + workerKey.getClonePrivateTarget())
              && !args.get(4).equals(
                  "--cohort=" + workerKey.getClonePrivateTarget().getUnambiguousCanonicalForm()))
          || !args.get(5).startsWith("--manifest=")
          || !args.get(6).equals("--inline-output")
          || !args.get(7).equals("--private-input-root=../../inputs")
          || !args.get(8).equals("--persistent_worker")) {
        throw new IOException("Unsupported clone-private Node adapter startup arguments");
      }
      PathFragment script = PathFragment.create(args.get(2));
      PathFragment manifestPath = PathFragment.create(args.get(5).substring("--manifest=".length()));
      ToolBootstrapSnapshot.Tool declaredScript = workerKey.getClonePrivateTools().tools().get(script);
      if (!safeRelative(script) || declaredScript == null
          || (declaredScript.kind() != Kind.FILE && declaredScript.kind() != Kind.LINK)
          || !args.get(2).equals(script.getPathString())
          || !safeRelative(manifestPath)
          || !args.get(5).equals("--manifest=" + manifestPath.getPathString())
          || !split.regular().inputs().getFiles().containsKey(manifestPath)) {
        throw new IOException("Node script or manifest is not a direct declared input");
      }
      scriptName = script;
    }
    if (!processWrapper.asFragment().isAbsolute()
        || !processWrapper.isFile(Symlinks.NOFOLLOW)
        || !processWrapper.isExecutable()
        || !processWrapper.equals(processWrapper.resolveSymbolicLinks())
        || processWrapper.startsWith(workerBase)
        || processWrapper.startsWith(workerKey.getExecRoot())) {
      throw new IOException("Unsafe clone-private process wrapper");
    }
    String executableName = executablePath().getBaseName();
    if (nativeStartup ? !nativeSwcExecutableName(executableName) : !executableName.equals("node")) {
      throw new IOException(nativeStartup
          ? "Clone-private native adapter requires the declared SWC executable"
          : "Clone-private adapter requires the declared Node executable");
    }
    nativeSwc = nativeStartup;
  }

  static boolean nativeSwcStartup(ImmutableList<String> args) {
    if (args == null || args.size() != 3
        || !"--clone-private-inline".equals(args.get(1))
        || !"--persistent_worker".equals(args.get(2))) {
      return false;
    }
    PathFragment executable = PathFragment.create(args.get(0));
    return safeRelative(executable) && args.get(0).equals(executable.getPathString())
        && nativeSwcExecutableName(executable.getBaseName());
  }

  private static boolean nativeSwcExecutableName(String name) {
    return name.equals("swcx-worker") || name.equals("swc-darwin-arm64")
        || name.equals("swc-darwin-x64");
  }

  private PathFragment executablePath() throws IOException {
    String arg = workerKey.getArgs().get(0);
    PathFragment relative = PathFragment.create(arg);
    ToolBootstrapSnapshot.Tool tool = workerKey.getClonePrivateTools().tools().get(relative);
    if (!safeRelative(relative) || tool == null || tool.kind() != Kind.FILE
        || !arg.equals(relative.getPathString())) {
      throw new IOException("Worker executable is not a direct declared regular tool: " + arg);
    }
    return relative;
  }

  private Path executable() throws IOException {
    Path result = workerRoot.getChild("tools").getRelative(executablePath());
    if (!result.isFile(Symlinks.NOFOLLOW)
        || !result.equals(result.resolveSymbolicLinks()) || !result.isExecutable()) {
      throw new IOException("Clone-private worker executable is not a physical private file");
    }
    return result;
  }

  private static boolean safeRelative(PathFragment path) {
    return path != null && !path.isEmpty() && !path.isAbsolute()
        && !path.containsUplevelReferences() && !path.getPathString().contains("//");
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute() && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private void createPrivateTree() throws IOException {
    Path parent = workerBase.getParentDirectory();
    if (!physicalDirectory(parent) || workerBase.exists(Symlinks.NOFOLLOW)
        || workerBase.startsWith(workerKey.getExecRoot())
        || workerKey.getExecRoot().startsWith(workerBase)) {
      throw new IOException("Unsafe clone-private worker base");
    }
    Files.createDirectory(
        workerBase.getPathFile().toPath(),
        PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")));
    ownsPrivateTree = true;
    if (!physicalDirectory(workerBase)
        || (((Number) Files.getAttribute(
                    workerBase.getPathFile().toPath(), "unix:mode", LinkOption.NOFOLLOW_LINKS))
                .intValue() & 0777) != 0700) {
      throw new IOException("Clone-private worker base is not private");
    }
    workerRoot.createDirectory();
    for (String directory : new String[] {"inputs", "out", "tmp", "logs", "execroot"}) {
      workerRoot.getChild(directory).createDirectory();
    }
    workDir.createDirectory();
    if (!physicalDirectory(workerRoot) || !physicalDirectory(workDir)
        || pidFile.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Unsafe clone-private worker layout");
    }
  }

  @Override
  protected Subprocess createProcess(ImmutableMap<String, String> clientEnv)
      throws IOException {
    if (!prepared || wrapper != null || child != null || !physicalDirectory(workerBase)
        || pidFile.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Clone-private worker process cannot be launched");
    }
    ImmutableList.Builder<String> command = ImmutableList.builder();
    command.add(processWrapper.getPathString(), "--child_pid_file=" + pidFile.getPathString(),
        "--", "/usr/bin/sandbox-exec", "-f", policy.getPathString(),
        executable().getPathString());
    if (nativeSwc) {
      command.add("--clone-private-inline", "--persistent_worker");
    } else {
      Path privateScript = workerRoot.getChild("tools").getRelative(scriptName);
      Path resolvedScript = privateScript.resolveSymbolicLinks();
      if (!resolvedScript.startsWith(workerRoot.getChild("tools"))
          || !resolvedScript.isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Node adapter script does not resolve to a private tool");
      }
      command.add("--preserve-symlinks-main", privateScript.getPathString(),
          "--persistent_worker", "--imports",
          workerKey.getArgs().get(4), workerKey.getArgs().get(5),
          "--inline-output",
          "--private-input-root=" + workerRoot.getChild("inputs").getPathString());
    }
    ImmutableList<String> args = command.build();
    SubprocessBuilder builder = createProcessBuilder(args, clientEnv);
    builder.setEnv(ImmutableMap.of("TMPDIR", workerRoot.getChild("tmp").getPathString(),
        "HOME", workerRoot.getChild("tmp").getPathString(), "PATH", "/usr/bin:/bin",
        "BAZEL_BINDIR", "."));
    wrapper = builder.start();
    handoffUncertain = true;
    child = DarwinCloneWorkerProcessIdentity.captureSubprocess(
        true, workerBase.getPathFile().toPath(), pidFile.getPathFile().toPath(), wrapper);
    handoffUncertain = false;
    return wrapper;
  }

  @Override
  void putRequest(WorkRequest request) throws IOException {
    synchronized (this) {
      if (!launched || destroyed || requestSent || request == null || request.getCancel()
          || !request.getSandboxDir().isEmpty()) {
        throw new IOException("Clone-private worker accepts only its first singleplex request");
      }
      for (var input : request.getInputsList()) {
        if (!mappedInputs.contains(input.getPath())
            && !virtualFlagFiles.contains(input.getPath())) {
          throw new IOException("Worker request contains an undeclared private input");
        }
      }
      if (nativeSwc) {
        if (!safeNativeSwcRequest(request.getArgumentsList(), regularInputs, preparedOutputs)) {
          throw new IOException("Unsafe clone-private native SWC request");
        }
      } else {
        for (String arg : request.getArgumentsList()) {
          // No response-file expansion, absolute path, traversal, or unverified host path can be
          // smuggled in through request arguments. A bare mapped relative file is permitted.
          if (!safeRequestArgument(arg, mappedInputs, preparedOutputs)) {
            throw new IOException("Unsafe clone-private worker request argument: " + arg);
          }
        }
      }
      checkFlagFiles();
      requestSent = true;
    }
    super.putRequest(request);
  }

  private void checkFlagFiles() throws IOException {
    for (Map.Entry<PathFragment, Path> entry : flagSources.entrySet()) {
      Path source = entry.getValue();
      byte[] expected = flagDigests.get(entry.getKey());
      if (source == null || expected == null || expected.length != 32
          || !source.equals(workerKey.getExecRoot().getRelative(entry.getKey()))
          || !physicalDirectory(source.getParentDirectory())
          || !source.equals(source.resolveSymbolicLinks())
          || !source.isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Unsafe clone-private virtual request flag file");
      }
      java.nio.file.Path nio = source.getPathFile().toPath();
      Map<String, Object> before =
          Files.readAttributes(
              nio, "unix:dev,ino,mode,size,lastModifiedTime,ctime,nlink", LinkOption.NOFOLLOW_LINKS);
      byte[] bytes;
      try (InputStream stream = Files.newInputStream(nio, LinkOption.NOFOLLOW_LINKS)) {
        bytes = stream.readNBytes((1 << 20) + 1);
      }
      if (bytes.length > (1 << 20)
          || !before.equals(Files.readAttributes(
              nio, "unix:dev,ino,mode,size,lastModifiedTime,ctime,nlink", LinkOption.NOFOLLOW_LINKS))
          || !MessageDigest.isEqual(sha256(bytes), expected)) {
        throw new IOException("Clone-private request flag bytes changed after validation");
      }
    }
  }

  private static byte[] sha256(byte[] bytes) throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256").digest(bytes);
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is unavailable", e);
    }
  }

  static boolean safeNativeSwcRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || args.isEmpty() || !"compile".equals(args.get(0))
        || outputs == null || outputs.files().size() != 1 || !outputs.dirs().isEmpty()) {
      return false;
    }
    String output = outputs.files().keySet().iterator().next().getPathString();
    boolean sourceSeen = false;
    boolean outputSeen = false;
    boolean configSeen = false;
    boolean mapsSeen = false;
    for (int i = 1; i < args.size(); i++) {
      String arg = args.get(i);
      if ("compile".equals(arg) || !safeRequestArgument(arg, regularInputs, outputs)) {
        return false;
      }
      if (arg.equals("--out-file=" + output) && !outputSeen) {
        outputSeen = true;
      } else if (arg.startsWith("--config-file=") && !configSeen
          && regularInputs.contains(arg.substring("--config-file=".length()))) {
        configSeen = true;
      } else if (arg.equals("--source-maps=false") && !mapsSeen) {
        mapsSeen = true;
      } else if (!arg.startsWith("--") && regularInputs.contains(arg) && !sourceSeen) {
        sourceSeen = true;
      } else {
        return false;
      }
    }
    return sourceSeen && outputSeen && configSeen && mapsSeen;
  }

  static boolean safeRequestArgument(
      String arg, Set<String> mappedInputs, @Nullable SandboxOutputs outputs) {
    if (arg == null || arg.length() > 2048) {
      return false;
    }
    if (mappedInputs.contains(arg) && safeMappedRequestPath(arg)) {
      return true;
    }
    int equals = arg.indexOf('=');
    if (equals > 0 && arg.substring(0, equals).matches("--[A-Za-z][A-Za-z0-9_-]*")) {
      String value = arg.substring(equals + 1);
      return (mappedInputs.contains(value) && safeMappedRequestPath(value))
          || (outputs != null && outputs.files().keySet().stream()
              .anyMatch(path -> path.getPathString().equals(value) && safeMappedRequestPath(value)))
          || (!value.contains("..") && value.matches("[A-Za-z0-9_.,:+-]+"));
    }
    return arg.matches("--[A-Za-z][A-Za-z0-9_-]*");
  }

  private static boolean safeMappedRequestPath(String value) {
    if (value.isEmpty() || value.charAt(0) == '@' || value.indexOf('\0') >= 0
        || value.indexOf('\n') >= 0 || value.indexOf('\r') >= 0) {
      return false;
    }
    try {
      PathFragment path = PathFragment.create(value);
      // Exact spelling prevents normalized traversal or redundant components from matching an alias.
      return safeRelative(path) && value.equals(path.getPathString());
    } catch (IllegalArgumentException e) {
      return false;
    }
  }

  @Override
  WorkResponse getResponse(int requestId) throws IOException, InterruptedException {
    synchronized (this) {
      if (!requestSent || pendingResponse != null || preparedOutputs == null) {
        throw new IOException("Clone-private worker response is not expected");
      }
    }
    WorkResponse response = super.getResponse(requestId);
    if (response == null || response.getWasCancelled()) {
      throw new IOException("Unsupported clone-private worker inline response");
    }
    boolean fallbackReply =
        response.getClonePrivateFallbackReasonValue() != 0
            || (nativeSwc && response.getExitCode() == 125);
    if (fallbackReply
        ? !nativeSwc || !validFallbackResponse(requestId, response)
        : response.hasInlineOutput() != (response.getExitCode() == 0)
            || (response.hasInlineOutput() && response.getInlineOutput().size() > 1024 * 1024)) {
      throw new IOException("Unsupported clone-private worker inline response");
    }
    synchronized (this) {
      if (destroyed || pendingResponse != null) {
        throw new IOException("Clone-private worker was destroyed while reading its response");
      }
      pendingResponse = response;
    }
    return response;
  }

  boolean isNativeSwc() {
    return nativeSwc && prepared;
  }

  static boolean validFallbackResponse(int requestId, WorkResponse response) {
    ClonePrivateFallbackReason reason = response.getClonePrivateFallbackReason();
    return response.getRequestId() == requestId
        && response.getExitCode() == 125
        && !response.getWasCancelled()
        && !response.hasInlineOutput()
        && response.getOutput().isEmpty()
        && (reason == ClonePrivateFallbackReason.UNSUPPORTED_CONFIG
            || reason == ClonePrivateFallbackReason.OUTPUT_TOO_LARGE);
  }

  @Override
  public synchronized void finishExecution(Path execRoot, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    WorkResponse response = pendingResponse;
    if (response == null || !workerKey.getExecRoot().equals(execRoot)
        || !preparedOutputs.equals(outputs) || child == null || wrapper == null
        || !wrapper.isAlive()) {
      quarantine = true;
      throw new IOException("Clone-private worker output ownership or child identity changed");
    }
    pendingResponse = null;
    if (response.getExitCode() == 0) {
      PathFragment output = outputs.files().keySet().iterator().next();
      byte[] bytes = response.getInlineOutput().toByteArray();
      try {
        // The response bytes are detached from the child. Publication reads no worker files, and
        // the confined child has no access to the host execroot, so only input exchange needs a stop.
        DarwinCloneWorkerInlineOutputs.Publication publication =
            DarwinCloneWorkerInlineOutputs.tryPublish(
                true, workerRoot, execRoot, outputs, output, bytes);
        if (publication == null) {
          throw new IOException("Clone-private inline output was not eligible for publication");
        }
        publication.commit();
      } catch (IOException | InterruptedException | RuntimeException | Error e) {
        quarantine = true;
        throw e;
      }
    }
    super.finishExecution(execRoot, outputs);
    prepared = false;
    requestSent = false;
    // The rule's synchronous adapter, explicitly selected by the runner's marker, owns the
    // semantic no-async-work contract. Private trees stay read-only across the next exchange.
  }

  @Override
  synchronized void destroy() {
    if (destroyed) {
      return;
    }
    destroyed = true;
    pendingResponse = null;
    if (child != null) {
      try {
        DarwinCloneWorkerQuiescence.terminateAndConfirm(true, child);
      } catch (IOException | RuntimeException e) {
        quarantine = true;
        logger.atWarning().withCause(e).log("Clone-private worker child death unconfirmed");
      }
    } else if (handoffUncertain) {
      quarantine = true;
    }
    try {
      super.destroy();
    } catch (RuntimeException e) {
      quarantine = true;
      logger.atWarning().withCause(e).log("Clone-private wrapper death unconfirmed");
    } finally {
      status.setKilled();
    }
    if (wrapper != null && wrapper.isAlive()) {
      quarantine = true;
      wrapper.destroy();
    }
    if (!quarantine && ownsPrivateTree) {
      try {
        if (!workerBase.exists(Symlinks.NOFOLLOW)) {
          return;
        }
        if (!physicalDirectory(workerBase)
            || (workerRoot.exists(Symlinks.NOFOLLOW) && !physicalDirectory(workerRoot))) {
          throw new IOException("Clone-private worker tree changed during teardown");
        }
        workerBase.deleteTree();
      } catch (IOException e) {
        quarantine = true;
        logger.atWarning().withCause(e).log("Quarantining clone-private worker tree");
      }
    }
  }
}
