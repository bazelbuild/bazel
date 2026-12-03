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
import com.google.common.hash.HashCode;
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
import com.google.protobuf.ByteString;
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
  // These are reviewed fixture bytes, not digests supplied by a BUILD file or worker manifest.
  // A separate Sass 1.19 adapter needs its own independently pinned complete closure.
  private static final ImmutableMap<String, String> TRUSTED_SASS_FIXTURE_SHA256 =
      ImmutableMap.<String, String>builder()
          .put("node", "35d4bc736bbe4161f0c074aa140ddb74586e46969bc2ad63d32c838bec4463ff")
          .put("worker_tool.js", "772f79747119b4be96e3d52ff0cd897204db27332388e1b9f5d3d23caf721443")
          .put("sass_tool/sass.node.js", "eb7a01ba57a04a0a421bdef0bf2f43558af4790b540a45501ec83900b07b0625")
          .put("sass_tool/sass.dart.js", "f558f0ddc8031343d8351e61ca0b364fb6143679b17b85cbd9be04b5ed74965f")
          .put("sass_tool/node_modules/immutable/package.json", "662ad133db0b86e4a4f780f01dcd04d850e6ca54780f96b37b518316fc682abf")
          .put("sass_tool/node_modules/immutable/dist/immutable.js", "357518ba2cab55c9990e60550dadddb8c39108bfe44ace61809af254a34d5d54")
          .buildOrThrow();

  private final Path workerBase;
  private final Path workerRoot;
  private final Path processWrapper;
  private final ClonePrivateToolProofStore.Receipt receipt;
  private final Path pidFile;
  private final Path policy;

  @Nullable private DarwinCloneWorkerQuiescence.Identity child;
  @Nullable private Subprocess wrapper;
  @Nullable private WorkResponse pendingResponse;
  // Diagnostic only after recovery fails: never retry outside the host output lock.
  @Nullable private DarwinCloneWorkerInlineOutputs.PairPublication unresolvedPair;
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
  private boolean sassPair;
  private boolean swcPair;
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
        || outputs.files().size() != (sassPair || swcPair ? 2 : 1)
        || !outputs.dirs().isEmpty()) {
      // Cgroup containment has not been proven for the wrapper's sandbox-exec child.
      throw new IOException("Unsupported clone-private worker split, environment or output");
    }
    if (sassPair ? !(sassPairStartup(workerKey, outputs)
            || sassProjectPairStartup(workerKey, outputs))
        : swcPair ? !(swcPairStartup(workerKey, outputs)
            || swcAddonPairStartup(workerKey, outputs))
            : outputs.files().entrySet().stream()
                .anyMatch(output -> !safeRelative(output.getKey())
                    || !output.getKey().equals(output.getValue()))) {
      throw new IOException("Clone-private worker requires verified direct inline outputs");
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
        if (!(swcPair
            ? safeNativeSwcPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)
            : safeNativeSwcRequest(request.getArgumentsList(), regularInputs, preparedOutputs))) {
          throw new IOException("Unsafe clone-private native SWC request");
        }
      } else if (sassPair) {
        if (!(sassProjectPairStartup(workerKey, preparedOutputs)
            ? safeSassProjectPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)
            : safeSassPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs))) {
          throw new IOException("Unsafe clone-private Sass CSS/map request");
        }
      } else if (swcPair) {
        if (!safeSwcAddonPairRequest(request.getArgumentsList(), regularInputs, preparedOutputs)) {
          throw new IOException("Unsafe clone-private Node SWC JS/map request");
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
    return safeNativeSwcRequest(args, regularInputs, outputs, false);
  }

  static boolean safeNativeSwcPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    return safeNativeSwcRequest(args, regularInputs, outputs, true);
  }

  private static boolean safeNativeSwcRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs,
      boolean pair) {
    if (args == null || args.isEmpty() || !"compile".equals(args.get(0))
        || regularInputs == null || outputs == null || !outputs.dirs().isEmpty()
        || (pair ? !swcPairOutputs(outputs) : outputs.files().size() != 1)) {
      return false;
    }
    String output = pair
        ? outputs.files().keySet().stream()
            .filter(path -> path.getPathString().endsWith(".js"))
            .findFirst().orElseThrow().getPathString()
        : outputs.files().keySet().iterator().next().getPathString();
    String source = null;
    String sourceFileName = null;
    String config = null;
    boolean outputSeen = false;
    boolean configSeen = false;
    boolean mapsSeen = false;
    for (int i = 1; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || "compile".equals(arg) || arg.length() > 2048
          || (!(pair && arg.startsWith("--source-file-name="))
              && !safeRequestArgument(arg, regularInputs, outputs))) {
        return false;
      }
      if (arg.equals("--out-file=" + output) && !outputSeen) {
        outputSeen = true;
      } else if (arg.startsWith("--config-file=") && !configSeen
          && regularInputs.contains(arg.substring("--config-file=".length()))) {
        configSeen = true;
        config = arg.substring("--config-file=".length());
      } else if (arg.equals("--source-maps=" + pair) && !mapsSeen) {
        mapsSeen = true;
      } else if (pair && arg.startsWith("--source-file-name=") && sourceFileName == null) {
        sourceFileName = arg.substring("--source-file-name=".length());
      } else if (!arg.startsWith("--") && regularInputs.contains(arg) && source == null) {
        source = arg;
      } else {
        return false;
      }
    }
    return source != null && outputSeen && configSeen && mapsSeen
        && (!pair || (!source.equals(config)
            && sourceFileNameFor(output, source).equals(sourceFileName)
            && args.equals(List.of("compile", "--config-file=" + config,
                "--source-maps=true", "--source-file-name=" + sourceFileName,
                "--out-file=" + output, source))));
  }

  private static String sourceFileNameFor(String output, String source) {
    PathFragment outputPath = PathFragment.create(output);
    PathFragment input = PathFragment.create(source);
    if (outputPath.segmentCount() > 3
        && outputPath.getSegment(0).equals("bazel-out")
        && outputPath.getSegment(2).equals("bin")) {
      if (input.segmentCount() > 3
          && input.subFragment(0, 3).equals(outputPath.subFragment(0, 3))) {
        input = input.subFragment(3, input.segmentCount());
      }
      outputPath = outputPath.subFragment(3, outputPath.segmentCount());
    }
    PathFragment parent = outputPath.getParentDirectory();
    int common = 0;
    while (common < parent.segmentCount() && common < input.segmentCount()
        && parent.getSegment(common).equals(input.getSegment(common))) {
      common++;
    }
    StringBuilder relative = new StringBuilder();
    for (int i = common; i < parent.segmentCount(); i++) {
      relative.append("../");
    }
    relative.append(input.subFragment(common, input.segmentCount()).getPathString());
    return relative.toString();
  }

  private static boolean swcPairOutputs(SandboxOutputs outputs) {
    if (outputs.files().size() != 2 || !outputs.dirs().isEmpty()) {
      return false;
    }
    for (PathFragment js : outputs.files().keySet()) {
      String path = js.getPathString();
      if (path.endsWith(".js") && safeMappedRequestPath(path)
          && js.equals(outputs.files().get(js))) {
        PathFragment map = PathFragment.create(path + ".map");
        return map.equals(outputs.files().get(map));
      }
    }
    return false;
  }

  static boolean swcAddonPairStartup(WorkerKey key, SandboxOutputs outputs) {
    return outputs != null && swcPairOutputs(outputs) && swcAddonStartup(key);
  }

  static boolean swcAddonStartup(WorkerKey key) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    PathFragment node = PathFragment.create(args.get(0));
    PathFragment script = PathFragment.create(args.get(2));
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    String nodeName = node.getPathString();
    if (!nodeName.matches(
        "bazel-out/[A-Za-z0-9_+.-]+-exec/bin/(?:[A-Za-z0-9_+.-]+/)*"
            + "[A-Za-z0-9_+.-]+_worker_tools/bin/node")) {
      return false;
    }
    String toolRoot = nodeName.substring(0, nodeName.length() - "/bin/node".length());
    return script.getPathString().equals(toolRoot + "/worker.js")
        && safeMappedRequestPath(args.get(0)) && safeMappedRequestPath(args.get(2))
        && directRegularTool(tools, node, true) && directRegularTool(tools, script, false);
  }

  private static boolean directRegularTool(
      ToolBootstrapSnapshot tools, PathFragment path, boolean executable) {
    ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
    Integer mode = tools.fileModes().get(path);
    return tool != null && tool.kind() == Kind.FILE && path.equals(tool.source())
        && mode != null && (mode & 0170000) == 0100000
        && (!executable || (mode & 0111) != 0);
  }

  /** A structural grant: workspace-provided Sass tools remain responsible for CSS semantics. */
  static boolean sassProjectPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || outputs == null || outputs.files().size() != 2 || !outputs.dirs().isEmpty()
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).startsWith("--manifest=")
        || !safeMappedRequestPath(args.get(5).substring("--manifest=".length()))
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    String nodeName = args.get(0);
    if (!nodeName.matches(
        "bazel-out/[A-Za-z0-9_+.-]+-exec/bin/(?:[A-Za-z0-9_+.-]+/)*"
            + "[A-Za-z0-9_+.-]+_sass_worker_tools/bin/node")) {
      return false;
    }
    String toolRoot = nodeName.substring(0, nodeName.length() - "/bin/node".length());
    String ownerPackage = key.getClonePrivateTarget().getPackageFragment().getPathString();
    String ownerName = key.getClonePrivateTarget().getName();
    String execPrefix = nodeName.substring(0, nodeName.indexOf("/bin/") + 5);
    if (!ownerName.matches("[A-Za-z0-9_+.-]+")
        || !toolRoot.equals(execPrefix + (ownerPackage.isEmpty() ? "" : ownerPackage + "/")
            + ownerName + "_sass_worker_tools")) {
      return false;
    }
    if (!safeMappedRequestPath(args.get(2))) {
      return false;
    }
    PathFragment node = PathFragment.create(nodeName);
    PathFragment script = PathFragment.create(args.get(2));
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    Set<String> legacyTools = Set.of(
        toolRoot + "/bin/node", toolRoot + "/worker.js", toolRoot + "/sass/sass.dart.js");
    Set<String> modernTools = Set.of(
        toolRoot + "/bin/node", toolRoot + "/worker.js", toolRoot + "/sass/sass.dart.js",
        toolRoot + "/sass/sass.node.js",
        toolRoot + "/node_modules/immutable/package.json",
        toolRoot + "/node_modules/immutable/dist/immutable.js");
    Set<String> names = tools.tools().keySet().stream().map(PathFragment::getPathString)
        .collect(java.util.stream.Collectors.toSet());
    if (!args.get(2).equals(toolRoot + "/worker.js")
        || !directRegularTool(tools, node, true)
        || !directRegularTool(tools, script, false)
        || !(names.equals(legacyTools) || names.equals(modernTools))
        || !tools.tools().keySet().stream().allMatch(path ->
            safeMappedRequestPath(path.getPathString())
                && directRegularTool(tools, path, path.equals(node)))) {
      return false;
    }
    for (PathFragment css : outputs.files().keySet()) {
      String path = css.getPathString();
      if (!safeMappedRequestPath(path)
          || !path.matches(
              "bazel-out/[A-Za-z0-9_+.-]+/bin/(?:[A-Za-z0-9_+.-]+/)*"
                  + "[A-Za-z0-9_+.-]+\\.css")) {
        continue;
      }
      String prefix = path.substring(0, path.indexOf("/bin/") + 5);
      if (!path.startsWith(prefix + (ownerPackage.isEmpty() ? "" : ownerPackage + "/"))) {
        continue;
      }
      PathFragment map = PathFragment.create(path + ".map");
      return css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map));
    }
    return false;
  }

  static boolean safeSassProjectPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || args.size() < 5 || regularInputs == null || outputs == null
        || outputs.files().size() != 2 || args.subList(0, 5).stream().anyMatch(a -> a == null)) {
      return false;
    }
    String source = args.get(0).startsWith("--input=") ? args.get(0).substring(8) : "";
    String output = args.get(1).startsWith("--output=") ? args.get(1).substring(9) : "";
    if (!safeMappedRequestPath(source) || !regularInputs.contains(source)
        || !(source.endsWith(".scss") || source.endsWith(".sass"))
        || !safeMappedRequestPath(output) || !output.endsWith(".css")
        || args.get(0).length() > 2048 || args.get(1).length() > 2048
        || !PathFragment.create(output).equals(
            outputs.files().get(PathFragment.create(output)))
        || !PathFragment.create(output + ".map")
            .equals(outputs.files().get(PathFragment.create(output + ".map")))
        || !(args.get(2).equals("--style=compressed") || args.get(2).equals("--style=expanded"))
        || !args.get(3).equals("--source-map=true")
        || !(args.get(4).equals("--embed-sources=true")
            || args.get(4).equals("--embed-sources=false"))) {
      return false;
    }
    Set<String> imports = new HashSet<>();
    for (int i = 5; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || !arg.startsWith("--import=") || arg.length() > 2048) {
        return false;
      }
      String imported = arg.substring("--import=".length());
      if (!safeMappedRequestPath(imported) || !regularInputs.contains(imported)
          || !imports.add(imported) || imported.equals(source)) {
        return false;
      }
    }
    return true;
  }

  static boolean safeSwcAddonPairRequest(
      List<String> args, Set<String> regularInputs, @Nullable SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || !swcPairOutputs(outputs)
        || args.size() < 4 || args.get(0) == null || args.get(1) == null
        || args.get(2) == null || args.get(3) == null) {
      return false;
    }
    String source = args.get(0).startsWith("--src=") ? args.get(0).substring(6) : "";
    String output = outputs.files().keySet().stream()
        .filter(path -> path.getPathString().endsWith(".js"))
        .findFirst().orElseThrow().getPathString();
    if (!regularInputs.contains(source) || !safeMappedRequestPath(source)
        || args.get(0).length() > 2048 || args.get(1).length() > 2048
        || !args.get(1).equals("--out-file=" + output)
        || !args.get(2).equals("--source-maps=true")) {
      return false;
    }
    // This is a logical map spelling, not a path used for file access.
    String logicalSource = sourceFileNameFor(output, source);
    if (args.get(3).length() > 2048
        || !args.get(3).equals("--source-file-name=" + logicalSource)) {
      return false;
    }
    Set<String> seen = new HashSet<>();
    for (int i = 4; i < args.size(); i++) {
      String arg = args.get(i);
      if (arg == null || !arg.startsWith("--import=")) {
        return false;
      }
      String imported = arg.substring("--import=".length());
      if (!safeMappedRequestPath(imported) || !regularInputs.contains(imported)
          || !seen.add(imported) || arg.length() > 2048) {
        return false;
      }
    }
    return true;
  }

  static boolean swcPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || key.getClonePrivateTools() == null
        || !nativeSwcStartup(key.getArgs()) || outputs == null || !swcPairOutputs(outputs)
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    PathFragment executable = PathFragment.create(key.getArgs().get(0));
    ToolBootstrapSnapshot.Tool tool = key.getClonePrivateTools().tools().get(executable);
    Integer mode = key.getClonePrivateTools().fileModes().get(executable);
    return tool != null && tool.kind() == Kind.FILE && executable.equals(tool.source())
        && mode != null && (mode & 0170000) == 0100000 && (mode & 0111) != 0;
  }

  /** Only the fixed generated fixture toolchain is permitted to return a second inline file. */
  static boolean sassPairStartup(WorkerKey key, SandboxOutputs outputs) {
    if (key == null || !key.isClonePrivate() || outputs == null || key.getClonePrivateTools() == null
        || !outputs.dirs().isEmpty() || outputs.files().size() != 2
        || !".".equals(key.getEnv().get("BAZEL_BINDIR"))
        || key.getEnv().get("TMPDIR") == null
        || !key.getEnv().keySet().equals(Set.of("BAZEL_BINDIR", "TMPDIR"))) {
      return false;
    }
    ImmutableList<String> args = key.getArgs();
    if (sass119PairStartup(key, outputs, args)) {
      return true;
    }
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || !(args.get(4).equals("--cohort=//:worker")
            || args.get(4).equals("--cohort=@@//:worker"))
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).equals("--manifest=fixture.json")
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")) {
      return false;
    }
    if (!args.get(0).matches("bazel-out/[A-Za-z0-9_+.-]+-exec/bin/node")
        || !args.get(2).matches("bazel-out/[A-Za-z0-9_+.-]+/bin/worker_tool\\.js")) {
      return false;
    }
    String execPrefix = args.get(0).substring(0, args.get(0).length() - "node".length());
    String targetPrefix =
        args.get(2).substring(0, args.get(2).length() - "worker_tool.js".length());
    if (execPrefix.equals(targetPrefix) || targetPrefix.matches("bazel-out/[^/]+-exec/bin/")) {
      return false;
    }
    Set<String> names = Set.of(
        execPrefix + "node", targetPrefix + "worker_tool.js",
        targetPrefix + "sass_tool/sass.node.js",
        targetPrefix + "sass_tool/sass.dart.js",
        targetPrefix + "sass_tool/node_modules/immutable/package.json",
        targetPrefix + "sass_tool/node_modules/immutable/dist/immutable.js");
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    if (tools.tools().size() != names.size() || tools.fileModes().size() != names.size()
        || !tools.tools().keySet().stream().map(PathFragment::getPathString).collect(
            java.util.stream.Collectors.toSet()).equals(names)) {
      return false;
    }
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
      Integer mode = tools.fileModes().get(path);
      String relativeName = name.substring(name.indexOf("/bin/") + "/bin/".length());
      String expectedHash = TRUSTED_SASS_FIXTURE_SHA256.get(relativeName);
      if (tool == null || tool.kind() != Kind.FILE || !path.equals(tool.source())
          || mode == null || (mode & 0170000) != 0100000
          || expectedHash == null
          || !tool.digest().equals(ByteString.copyFrom(HashCode.fromString(expectedHash).asBytes()))
          || (name.equals(execPrefix + "node") && (mode & 0111) == 0)) {
        return false;
      }
    }
    for (String kind : List.of("selector", "import")) {
      if (hasSassPairOutput(targetPrefix, kind, outputs)) {
        return true;
      }
    }
    for (int i = 0; i < 40; i++) {
      if (hasSassPairOutput(targetPrefix, indexedSassKind(i), outputs)) {
        return true;
      }
    }
    return false;
  }

  private static boolean sass119PairStartup(
      WorkerKey key, SandboxOutputs outputs, ImmutableList<String> args) {
    if (args.size() != 9 || !args.get(1).equals("--preserve-symlinks-main")
        || !args.get(3).equals("--imports")
        || !(args.get(4).equals("--cohort=//:sass_project_owner")
            || args.get(4).equals("--cohort=@@//:sass_project_owner"))
        || (!args.get(4).equals("--cohort=" + key.getClonePrivateTarget())
            && !args.get(4).equals(
                "--cohort=" + key.getClonePrivateTarget().getUnambiguousCanonicalForm()))
        || !args.get(5).equals("--manifest=manifest_unregistered.json")
        || !args.get(6).equals("--inline-output")
        || !args.get(7).equals("--private-input-root=../../inputs")
        || !args.get(8).equals("--persistent_worker")
        || !args.get(0).matches("bazel-out/[A-Za-z0-9_+.-]+-exec/bin/node")
        || !args.get(2).matches(
            "bazel-out/[A-Za-z0-9_+.-]+/bin/private_worker_adapter\\.js")) {
      return false;
    }
    String targetPrefix = args.get(2).substring(
        0, args.get(2).length() - "private_worker_adapter.js".length());
    Set<String> names = Set.of(args.get(0), args.get(2),
        targetPrefix + "sass_tool/sass.dart.js");
    ToolBootstrapSnapshot tools = key.getClonePrivateTools();
    if (tools.tools().size() != names.size() || tools.fileModes().size() != names.size()
        || !tools.tools().keySet().stream().map(PathFragment::getPathString).collect(
            java.util.stream.Collectors.toSet()).equals(names)) {
      return false;
    }
    Map<String, String> reviewed = Map.of(
        args.get(0), TRUSTED_SASS_FIXTURE_SHA256.get("node"),
        args.get(2), "8c47c4ce698f847576cdee5ec92afa4b63f7ccdfb5e4d873823b56c28a8722fb",
        targetPrefix + "sass_tool/sass.dart.js",
            "43723c8e15d2f7b0fa3df4b83cf08a7ae4aa3107d5e8b1062909ff1d6508bda5");
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      ToolBootstrapSnapshot.Tool tool = tools.tools().get(path);
      Integer mode = tools.fileModes().get(path);
      if (tool == null || tool.kind() != Kind.FILE || !path.equals(tool.source())
          || mode == null || (mode & 0170000) != 0100000
          || (name.equals(args.get(0)) && (mode & 0111) == 0)
          || !tool.digest().equals(ByteString.copyFrom(
              HashCode.fromString(reviewed.get(name)).asBytes()))) {
        return false;
      }
    }
    for (int i = 1; i <= 40; i++) {
      PathFragment css = PathFragment.create(targetPrefix + "input" + i + ".css");
      PathFragment map = PathFragment.create(css.getPathString() + ".map");
      if (css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map))) {
        return true;
      }
    }
    return false;
  }

  private static String indexedSassKind(int index) {
    return "entry_" + (index < 10 ? "00" : "0") + index;
  }

  private static boolean hasSassPairOutput(
      String targetPrefix, String kind, SandboxOutputs outputs) {
    PathFragment css = PathFragment.create(targetPrefix + "worker/" + kind + ".css");
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    return css.equals(outputs.files().get(css)) && map.equals(outputs.files().get(map));
  }

  static boolean safeSassPairRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs) {
    if (args == null || regularInputs == null || outputs == null || outputs.files().size() != 2) {
      return false;
    }
    PathFragment css = outputs.files().keySet().stream()
        .filter(path -> path.getPathString().endsWith(".css"))
        .findFirst().orElse(null);
    if (css == null) {
      return false;
    }
    if (safeSass119PairRequest(args, regularInputs, outputs, css)) {
      return true;
    }
    String output = "--output=" + css.getPathString();
    String flags = css.getPathString().substring(0, css.getPathString().length() - 4) + ".flags";
    if (css.getPathString().endsWith("/selector.css")) {
      return args.equals(List.of("--input=inputs/selector.scss", output))
          && regularInputs.equals(Set.of("fixture.json", "inputs/selector.scss", flags));
    }
    if (css.getPathString().endsWith("/import.css")) {
      return args.equals(List.of("--input=inputs/entry.scss",
              "--include=inputs/includes/_palette.scss", output))
          && regularInputs.equals(Set.of(
              "fixture.json", "inputs/entry.scss", "inputs/includes/_palette.scss", flags));
    }
    for (int i = 0; i < 40; i++) {
      String kind = indexedSassKind(i);
      if (!css.getPathString().matches(
          "bazel-out/[A-Za-z0-9_+.-]+/bin/worker/" + kind + "\\.css")) {
        continue;
      }
      PathFragment map = PathFragment.create(css.getPathString() + ".map");
      return outputs.dirs().isEmpty() && css.equals(outputs.files().get(css))
          && map.equals(outputs.files().get(map))
          && args.equals(List.of("--input=inputs/" + kind + ".scss",
              "--include=inputs/includes/_palette.scss", output))
          && regularInputs.equals(Set.of("fixture.json", "inputs/" + kind + ".scss",
              "inputs/includes/_palette.scss", flags));
    }
    return false;
  }

  private static boolean safeSass119PairRequest(
      List<String> args, Set<String> regularInputs, SandboxOutputs outputs, PathFragment css) {
    String path = css.getPathString();
    java.util.regex.Matcher match = java.util.regex.Pattern.compile(
        "bazel-out/([A-Za-z0-9_+.-]+)/bin/input([1-9]|[1-3][0-9]|40)\\.css")
        .matcher(path);
    if (!match.matches() || match.group(1).equals(".") || match.group(1).equals("..")) {
      return false;
    }
    String number = match.group(2);
    String bindir = "bazel-out/" + match.group(1) + "/bin";
    boolean include = number.equals("19");
    List<String> prefixes = List.of(".", bindir, bindir);
    ImmutableList.Builder<String> expectedArgs = ImmutableList.builder();
    expectedArgs.add("--input=input" + number + ".scss", "--output=" + path,
        "--style=compressed", "--source-map=true", "--embed-sources=false");
    for (String prefix : prefixes) {
      expectedArgs.add("--load-path=" + prefix + "/");
      if (include) {
        expectedArgs.add("--load-path=" + prefix + "/includes");
      }
    }
    PathFragment map = PathFragment.create(path + ".map");
    return outputs.dirs().isEmpty() && css.equals(outputs.files().get(css))
        && map.equals(outputs.files().get(map)) && args.equals(expectedArgs.build())
        && regularInputs.equals(include
            ? Set.of("input" + number + ".scss", "includes/_palette.scss",
                "manifest_unregistered.json",
                bindir + "/sass_project_owner.requests/bin" + number + ".flags")
            : Set.of("input" + number + ".scss", "manifest_unregistered.json",
                bindir + "/sass_project_owner.requests/bin" + number + ".flags"));
  }

  synchronized void enableSassPairForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || swcPair) {
      throw new IOException("Clone-private Sass pair worker is busy");
    }
    sassPair = true;
  }

  synchronized void enableSwcPairForAction() throws IOException {
    if (destroyed || prepared || requestSent || pendingResponse != null || sassPair || swcPair
        || !(nativeSwcStartup(workerKey.getArgs()) || swcAddonStartup(workerKey))) {
      throw new IOException("Clone-private SWC pair worker is busy or has unsupported startup");
    }
    swcPair = true;
  }

  static boolean validSassPairResponse(int requestId, WorkResponse response) {
    return response != null && response.getRequestId() == requestId
        && !response.getWasCancelled() && response.getClonePrivateFallbackReasonValue() == 0
        && response.getUnknownFields().asMap().isEmpty()
        && response.hasInlineOutput() == (response.getExitCode() == 0)
        && response.hasInlineSourceMap() == (response.getExitCode() == 0)
        && (response.getExitCode() != 0 || response.getOutput().isEmpty())
        && response.getInlineOutput().size() <= 1024 * 1024
        && response.getInlineSourceMap().size()
            <= 1024 * 1024 - response.getInlineOutput().size();
  }

  static boolean validSwcPairResponse(int requestId, WorkResponse response) {
    return validSassPairResponse(requestId, response);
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
    boolean invalid = fallbackReply
        ? !nativeSwc || !validFallbackResponse(requestId, response)
        : sassPair || swcPair
            ? !(sassPair ? validSassPairResponse(requestId, response)
                : validSwcPairResponse(requestId, response))
            : response.hasInlineOutput() != (response.getExitCode() == 0)
                || response.hasInlineSourceMap()
                || (response.hasInlineOutput() && response.getInlineOutput().size() > 1024 * 1024);
    if (invalid) {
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
        && !response.hasInlineSourceMap()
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
      try {
        // The response bytes are detached from the child. Publication reads no worker files, and
        // the confined child has no access to the host execroot, so only input exchange needs a stop.
        if (sassPair || swcPair) {
          PathFragment primary = outputs.files().keySet().stream()
              .filter(path -> path.getPathString().endsWith(sassPair ? ".css" : ".js"))
              .findFirst().orElseThrow();
          DarwinCloneWorkerInlineOutputs.PairPublication publication =
              DarwinCloneWorkerInlineOutputs.tryPublishPair(
                  true, workerRoot, execRoot, outputs, primary,
                  response.getInlineOutput().toByteArray(),
                  response.getInlineSourceMap().toByteArray());
          if (publication == null) {
            throw new IOException("Clone-private inline pair is not eligible for publication");
          }
          commitPair(publication);
        } else {
          PathFragment output = outputs.files().keySet().iterator().next();
          DarwinCloneWorkerInlineOutputs.Publication publication =
              DarwinCloneWorkerInlineOutputs.tryPublish(
                  true, workerRoot, execRoot, outputs, output,
                  response.getInlineOutput().toByteArray());
          if (publication == null) {
            throw new IOException("Clone-private inline output was not eligible for publication");
          }
          publication.commit();
        }
      } catch (DarwinCloneWorkerInlineOutputs.PairPublication.RecoveryException e) {
        if (!recoverPair(e.publication(), e)) {
          retainUnresolvedPair(e.publication(), e);
        }
        quarantine = true;
        throw e;
      } catch (IOException | InterruptedException | RuntimeException | Error e) {
        quarantine = true;
        throw e;
      }
    }
    super.finishExecution(execRoot, outputs);
    prepared = false;
    requestSent = false;
    sassPair = false;
    swcPair = false;
    // The rule's synchronous adapter, explicitly selected by the runner's marker, owns the
    // semantic no-async-work contract. Private trees stay read-only across the next exchange.
  }

  private void commitPair(DarwinCloneWorkerInlineOutputs.PairPublication publication)
      throws IOException {
    try {
      publication.commit();
    } catch (DarwinCloneWorkerInlineOutputs.PairPublication.CommittedCleanupException failure) {
      try {
        publication.commit();
        return;
      } catch (IOException retryFailure) {
        failure.addSuppressed(retryFailure);
      }
      retainUnresolvedPair(publication, failure);
      throw failure;
    } catch (IOException failure) {
      if (!recoverPair(publication, failure)) {
        retainUnresolvedPair(publication, failure);
      }
      throw failure;
    }
  }

  private void retainUnresolvedPair(
      DarwinCloneWorkerInlineOutputs.PairPublication publication, IOException failure) {
    unresolvedPair = publication;
    quarantine = true;
    logger.atWarning().withCause(failure).log(
        "Quarantining clone-private inline pair with unresolved publication handle");
  }

  private static boolean recoverPair(
      DarwinCloneWorkerInlineOutputs.PairPublication publication, IOException failure) {
    try {
      publication.rollback();
    } catch (IOException recoveryFailure) {
      failure.addSuppressed(recoveryFailure);
    }
    // JNI may already have restored the first leaf before its stage-disposal failure.
    try {
      publication.discardRolledBack();
      return true;
    } catch (IOException recoveryFailure) {
      failure.addSuppressed(recoveryFailure);
      return false;
    }
  }

  @Override
  synchronized void destroy() {
    if (destroyed) {
      return;
    }
    destroyed = true;
    if (unresolvedPair != null) {
      quarantine = true;
      logger.atWarning().log(
          "Clone-private inline pair recovery was not completed under the output lock;"
              + " retaining its private tree");
    }
    sassPair = false;
    swcPair = false;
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
