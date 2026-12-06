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

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;
import javax.annotation.Nullable;

/** Default-off prelaunch preparation of privately cloned tools; does not route a worker. */
public final class DarwinCloneWorkerTools {
  private DarwinCloneWorkerTools() {}

  private static final int MAX_TOOLS = 16384;
  private static final int MAX_INPUTS = 131072;
  private static final int MAX_PATH_LENGTH = 2048;

  private record SourceStamp(
      long dev, long ino, long mode, long size, long mtime, long ctime, long nlink) {}

  private record RepositoryStamp(long rootDev, long rootIno) {}

  private record VerifiedSource(
      Path resolved, SourceStamp stamp, ByteString digest, @Nullable RepositoryStamp repository) {}

  /** Bounded, detached verification; staging also requires an exact receipt and fresh checks. */
  public static final class WarmToolProof {
    private final Path hostExecRoot;
    @Nullable private final Path trustedRepoContentsRoot;
    private final ToolBootstrapSnapshot snapshot;
    private final String selectionKey;
    private final ImmutableMap<PathFragment, VerifiedSource> files;

    private WarmToolProof(
        Path hostExecRoot,
        @Nullable Path trustedRepoContentsRoot,
        ToolBootstrapSnapshot snapshot,
        String selectionKey,
        Map<PathFragment, VerifiedSource> files) {
      this.hostExecRoot = hostExecRoot;
      this.trustedRepoContentsRoot = trustedRepoContentsRoot;
      this.snapshot = snapshot;
      this.selectionKey = selectionKey;
      this.files = ImmutableMap.copyOf(files);
    }

    public ToolBootstrapSnapshot snapshot() {
      return snapshot;
    }

    /** Complete metadata-bound selection captured along with the checked tool bytes. */
    public String selectionKey() {
      return selectionKey;
    }

    public boolean matchesExecRoot(Path execRoot) {
      return hostExecRoot.equals(execRoot);
    }

    public boolean matchesTrustedRepoContentsRoot(@Nullable Path root) {
      return java.util.Objects.equals(trustedRepoContentsRoot, root);
    }

    boolean matchesSourceStamp(
        PathFragment name,
        long dev,
        long ino,
        long mode,
        long size,
        long mtime,
        long ctime,
        long nlink) throws IOException {
      VerifiedSource source = files.get(name);
      return source != null
          && source.resolved().equals(
              physicalToolSource(hostExecRoot, snapshot.tools().get(name).source(),
                  trustedRepoContentsRoot))
          && java.util.Objects.equals(source.repository(),
              repositoryStamp(hostExecRoot, snapshot.tools().get(name).source()))
          && source.stamp().equals(new SourceStamp(dev, ino, mode, size, mtime, ctime, nlink));
    }
  }

  /** Cold capture, including a byte proof for each declared file; not a staging receipt by itself. */
  public static WarmToolProof captureColdVerified(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot)
      throws IOException, InterruptedException {
    return captureColdVerified(
        spawn, inputMapping, allInputs, metadata, hostExecRoot, null);
  }

  public static WarmToolProof captureColdVerified(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      @Nullable Path trustedRepoContentsRoot)
      throws IOException, InterruptedException {
    return captureVerified(
        spawn, inputMapping, allInputs, metadata, hostExecRoot, trustedRepoContentsRoot, null);
  }

  /**
   * Rechecks the complete current inventory. Only files with unchanged physical sources, nofollow
   * stamps, and fresh local metadata digests avoid byte reads; changed files are fully rehashed.
   * The returned snapshot must still be compared with the launched worker's manifest for reuse.
   */
  public static WarmToolProof verifyWarm(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      WarmToolProof previous)
      throws IOException, InterruptedException {
    return verifyWarm(
        spawn, inputMapping, allInputs, metadata, hostExecRoot, null, previous);
  }

  public static WarmToolProof verifyWarm(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      @Nullable Path trustedRepoContentsRoot,
      WarmToolProof previous)
      throws IOException, InterruptedException {
    if (previous == null || hostExecRoot == null || !hostExecRoot.equals(previous.hostExecRoot)
        || !java.util.Objects.equals(trustedRepoContentsRoot, previous.trustedRepoContentsRoot)
        || OS.getCurrent() != OS.DARWIN
        || !(hostExecRoot.getFileSystem() instanceof UnixFileSystem)
        || !Files.getFileStore(hostExecRoot.getPathFile().toPath())
            .type().equalsIgnoreCase("apfs")) {
      throw new IOException("Unsupported or mismatched cold-verified tool proof");
    }
    return captureVerified(
        spawn, inputMapping, allInputs, metadata, hostExecRoot, trustedRepoContentsRoot, previous);
  }

  /**
   * Captures exactly the declared tools from the runner's already-expanded mapping and inputs.
   * Does not retain action objects or metadata providers. Only complete, locally digested tool
   * inventories are eligible; ordinary inputs in {@code allInputs} are never selected.
   */
  public static ToolBootstrapSnapshot capture(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot)
      throws IOException, InterruptedException {
    return captureVerified(spawn, inputMapping, allInputs, metadata, hostExecRoot, null, null)
        .snapshot();
  }

  private static WarmToolProof captureVerified(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      @Nullable Path trustedRepoContentsRoot,
      WarmToolProof previous)
      throws IOException, InterruptedException {
    if (spawn == null || inputMapping == null || allInputs == null || metadata == null
        || hostExecRoot == null || inputMapping.size() > MAX_INPUTS
        || hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || !physicalDirectory(hostExecRoot)) {
      throw new IOException("Unsafe clone-private tool capture");
    }
    SortedMap<PathFragment, ActionInput> mapping = new TreeMap<>(inputMapping.comparator());
    mapping.putAll(inputMapping);
    Map<PathFragment, Path> files = new HashMap<>(allInputs.getFiles());
    Map<PathFragment, PathFragment> links = new HashMap<>(allInputs.getSymlinks());
    if (mapping.containsValue(null)
        || files.containsKey(null) || links.containsKey(null) || links.containsValue(null)
        || !Collections.disjoint(files.keySet(), links.keySet())) {
      throw new IOException("Incomplete clone-private tool mapping");
    }
    Optional<DarwinDeclaredToolInputs.MappedPartialSelection> current;
    try (var ignored = Profiler.instance().profile("clone-private tool selection")) {
      current =
          DarwinDeclaredToolInputs.partialSelectionWithMappedPaths(
              spawn, mapping, metadata, hostExecRoot);
    }
    if (current.isEmpty()) {
      throw new IOException("Clone-private worker has no complete declared tool selection");
    }
    SortedMap<PathFragment, Path> mapped = current.get().mappedPaths();
    if (mapped.isEmpty()) {
      throw new IOException("Clone-private worker has no mapped declared tools");
    }
    DarwinDeclaredToolInputs.PartialSelection selection = current.get().selection();
    Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles = runfiles(spawn, metadata);
    Map<PathFragment, PathFragment> directoryAliases;
    try (var ignored = Profiler.instance().profile("clone-private tool directory aliases")) {
      directoryAliases =
          directoryAliases(mapping, mapped, selection, files, links, runfiles, hostExecRoot);
    }
    Set<PathFragment> accepted = new HashSet<>(selection.eligibleMappedPaths());
    accepted.addAll(directoryAliases.keySet());
    if (!accepted.equals(mapped.keySet())
        || !selection.excludedMappedPaths().equals(directoryAliases.keySet())) {
      throw new IOException(
          "Clone-private worker requires all mapped tools to be eligible: mapped="
              + mapped.size()
              + ", eligible=" + selection.eligibleMappedPaths().size()
              + ", excluded=" + selection.excludedMappedPaths().size()
              + ", first excluded="
              + selection.excludedMappedPaths().asList().subList(
                  0, Math.min(3, selection.excludedMappedPaths().size())));
    }

    Map<PathFragment, Tool> captured = new HashMap<>();
    Map<PathFragment, Integer> fileModes = new HashMap<>();
    Map<PathFragment, VerifiedSource> verified = new HashMap<>();
    Set<String> folded = new HashSet<>();
    Set<String> parents = new HashSet<>();
    long fileChecksStarted = System.nanoTime();
    for (var entry : mapped.entrySet()) {
      interrupted();
      PathFragment name = entry.getKey();
      Path source = entry.getValue();
      ActionInput input = mapping.get(name);
      if (name.getPathString().length() > MAX_PATH_LENGTH
          || !uniquePath(name, folded, parents) || input == null) {
        throw new IOException("Unsafe mapped tool: " + name);
      }
      if (input == VirtualActionInput.EMPTY_MARKER) {
        if (source != null || !files.containsKey(name) || files.get(name) != null
            || links.containsKey(name)) {
          throw new IOException("Unsafe empty runfile: " + name);
        }
        captured.put(name, new Tool(Kind.EMPTY, null, null, ByteString.copyFrom(hashEmpty())));
        continue;
      }
      PathFragment sourceName = input.getExecPath();
      if (input instanceof VirtualActionInput || input.isDirectory()
          || sourceName.isAbsolute() || sourceName.containsUplevelReferences()
          || sourceName.isEmpty() || sourceName.getPathString().length() > MAX_PATH_LENGTH
          || source == null || !source.equals(hostExecRoot.getRelative(sourceName))) {
        throw new IOException("Unsafe mapped tool: " + name);
      }
      if (directoryAliases.containsKey(name)) {
        if (files.containsKey(name) || !links.containsKey(name)
            || !links.get(name).equals(readDeclaredLinkText(source))) {
          throw new IOException("Unsafe declared tool directory link: " + name);
        }
        captured.put(
            name,
            new Tool(
                Kind.DIR_LINK,
                sourceName,
                directoryAliases.get(name),
                ByteString.copyFrom(
                    hashText(readDeclaredLinkText(source).getPathString()))));
        continue;
      }
      if (links.containsKey(name)) {
        PathFragment link = links.get(name);
        if (files.containsKey(name) || !physicalDirectory(source.getParentDirectory())
            || !source.isSymbolicLink()
            || !link.equals(selection.symlinkTargets().get(name))
            || !link.equals(readLinkText(source))) {
          throw new IOException("Unsafe declared tool link: " + name);
        }
        PathFragment target = name.getParentDirectory().getRelative(link);
        if (target.isAbsolute() || target.containsUplevelReferences()
            || !files.containsKey(target) || files.get(target) == null) {
          throw new IOException("Tool link does not point to a declared file: " + name);
        }
        captured.put(name, new Tool(Kind.LINK, sourceName, link, null));
        continue;
      }
      if (!files.containsKey(name) || input.isSymlink() || !source.equals(files.get(name))) {
        throw new IOException("Unsafe mapped tool file: " + name);
      }
      FileArtifactValue value = null;
      boolean runfile = false;
      for (var root : runfiles.entrySet()) {
        if (name.startsWith(root.getKey())) {
          value = root.getValue().get(input);
          runfile = true;
          break;
        }
      }
      if (!runfile) {
        value = metadata.getInputMetadata(input);
      }
      if (value == null || value.getType() != FileStateType.REGULAR_FILE
          || value instanceof FileArtifactValue.ConstantMetadataValue
          || value.isRemote() || value.isInMemoryOutput() || value.getResolvedPath() != null
          || value.getDigest() == null || value.getDigest().length != 32
          || (input instanceof Artifact artifact && artifact.isConstantMetadata())) {
        throw new IOException("Tool lacks local SHA-256 metadata: " + name);
      }
      byte[] digest = Arrays.copyOf(value.getDigest(), 32);
      ByteString checkedDigest = ByteString.copyFrom(digest);
      Path physical = physicalToolSource(hostExecRoot, sourceName, trustedRepoContentsRoot);
      RepositoryStamp repository = repositoryStamp(hostExecRoot, sourceName);
      SourceStamp stamp = sourceStamp(physical);
      if (stamp.size() != value.getSize()) {
        throw new IOException("Tool size differs from local metadata: " + name);
      }
      VerifiedSource old = previous == null ? null : previous.files.get(name);
      if (old == null || !old.resolved().equals(physical) || !old.stamp().equals(stamp)
          || !old.digest().equals(checkedDigest)
          || !java.util.Objects.equals(old.repository(), repository)) {
        checkFile(physical, digest);
      }
      verified.put(name, new VerifiedSource(physical, stamp, checkedDigest, repository));
      fileModes.put(name, (int) stamp.mode());
      captured.put(name, new Tool(Kind.FILE, sourceName, null, checkedDigest));
    }
    Profiler.instance().logSimpleTask(
        fileChecksStarted, ProfilerTask.INFO, "clone-private tool mapped file checks");
    for (var entry : captured.entrySet()) {
      if (entry.getValue().kind() == Kind.LINK) {
        PathFragment target = entry.getKey().getParentDirectory().getRelative(entry.getValue().link());
        Tool targetTool = captured.get(target);
        if (targetTool == null || targetTool.kind() != Kind.FILE) {
          throw new IOException("Tool link target is not a declared physical file: " + entry.getKey());
        }
      }
    }
    long sourceRecheckStarted = System.nanoTime();
    for (var entry : verified.entrySet()) {
      interrupted();
      Tool tool = captured.get(entry.getKey());
      VerifiedSource source = entry.getValue();
      if (!source.resolved().equals(
              physicalToolSource(hostExecRoot, tool.source(), trustedRepoContentsRoot))
          || !java.util.Objects.equals(source.repository(),
              repositoryStamp(hostExecRoot, tool.source()))
          || !source.stamp().equals(sourceStamp(source.resolved()))) {
        throw new IOException("Tool source changed during capture: " + entry.getKey());
      }
    }
    Profiler.instance().logSimpleTask(
        sourceRecheckStarted, ProfilerTask.INFO, "clone-private tool source rechecks");
    return new WarmToolProof(
        hostExecRoot, trustedRepoContentsRoot, new ToolBootstrapSnapshot(captured, fileModes),
        selection.contentKey(), verified);
  }

  private static SourceStamp sourceStamp(Path source) throws IOException {
    if (!source.asFragment().isAbsolute()
        || !physicalDirectory(source.getParentDirectory())
        || !source.equals(source.resolveSymbolicLinks())) {
      throw new IOException("Unsafe physical tool source: " + source);
    }
    Map<String, Object> attrs =
        Files.readAttributes(
            source.getPathFile().toPath(),
            "unix:dev,ino,mode,size,lastModifiedTime,ctime,nlink",
            LinkOption.NOFOLLOW_LINKS);
    long mode = ((Number) attrs.get("mode")).longValue();
    long nlink = ((Number) attrs.get("nlink")).longValue();
    if ((mode & 0170000) != 0100000 || nlink != 1) {
      throw new IOException("Unsupported physical tool source: " + source);
    }
    return new SourceStamp(
        ((Number) attrs.get("dev")).longValue(),
        ((Number) attrs.get("ino")).longValue(),
        mode,
        ((Number) attrs.get("size")).longValue(),
        ((FileTime) attrs.get("lastModifiedTime")).to(TimeUnit.NANOSECONDS),
        ((FileTime) attrs.get("ctime")).to(TimeUnit.NANOSECONDS),
        nlink);
  }

  /**
   * Installs exactly the declared tools at {@code workerRoot/tools/<mapped path>}.
   * {@code toolInputs} must contain ONLY the selected tools from this same expanded mapping, not
   * ordinary action inputs. The caller exclusively owns the prelaunch worker base and must deny
   * the worker access to staging siblings; tools must not already exist. No process may execute
   * from tools until this method returns. Source stability after return and safe process launch
   * (including inherited FDs and Seatbelt confinement) remain the caller's responsibility.
   *
   * <p>Only implicit empty runfiles and relative links directly to a mapped, privately cloned
   * regular file are supported. Other virtual inputs and metadata without a local SHA-256 digest
   * are unsupported. Failure before installation leaves tools absent. This is not a shared executed
   * inode cache: the stage is cloned and checked against trusted metadata before installation.
   */
  public static Path stageBeforeLaunch(
      boolean enabled,
      Path workerBase,
      Path workerRoot,
      Path hostExecRoot,
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs toolInputs,
      InputMetadataProvider metadata)
      throws IOException, InterruptedException {
    if (!enabled) {
      throw new IOException("Clone-private worker tools are disabled");
    }
    if (OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != workerRoot.getFileSystem()
        || workerBase.getFileSystem() != hostExecRoot.getFileSystem()
        || hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || !physicalDirectory(workerBase)
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || !workerRoot.getParentDirectory().equals(workerBase)
        || workerBase.startsWith(hostExecRoot)
        || hostExecRoot.startsWith(workerBase)
        || !Files.getFileStore(workerBase.getPathFile().toPath()).type().equalsIgnoreCase("apfs")) {
      throw new IOException("Unsafe clone-private worker tool roots");
    }
    Path tools = workerRoot.getChild("tools");
    if (tools.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Clone-private worker tools already exist: " + tools);
    }

    // Snapshot the two caller-supplied maps once, before inspecting any input or staging files.
    SortedMap<PathFragment, ActionInput> mapping = new TreeMap<>(inputMapping.comparator());
    mapping.putAll(inputMapping);
    Map<PathFragment, Path> files = new HashMap<>(toolInputs.getFiles());
    Map<PathFragment, PathFragment> links = new HashMap<>(toolInputs.getSymlinks());
    if (files.isEmpty() && links.isEmpty()
        || files.containsKey(null)
        || links.containsKey(null)
        || links.containsValue(null)
        || !toolInputs.getVirtualInputDigests().isEmpty()
        || !Collections.disjoint(files.keySet(), links.keySet())) {
      throw new IOException("Incomplete or unsupported declared tool inventory");
    }
    SortedMap<PathFragment, Path> mapped =
        DarwinDeclaredToolInputs.mappedPaths(spawn, mapping, metadata, hostExecRoot);
    Set<PathFragment> stagedPaths = new HashSet<>(files.keySet());
    stagedPaths.addAll(links.keySet());
    if (!mapped.keySet().equals(stagedPaths)) {
      throw new IOException("Tool destinations do not match the expanded mapping");
    }
    Optional<DarwinDeclaredToolInputs.PartialSelection> selection =
        DarwinDeclaredToolInputs.partialSelection(spawn, mapping, metadata, hostExecRoot);
    if (selection.isEmpty()
        || !selection.get().excludedMappedPaths().isEmpty()
        || !selection.get().eligibleMappedPaths().equals(stagedPaths)
        || !selection.get().symlinkTargets().keySet().equals(links.keySet())) {
      throw new IOException("Incomplete or unsupported declared tool provenance");
    }

    Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles = runfiles(spawn, metadata);
    Map<PathFragment, byte[]> digests = new HashMap<>();
    Map<PathFragment, PathFragment> aliasTargets = new HashMap<>();
    Set<String> folded = new HashSet<>();
    Set<String> parents = new HashSet<>();
    for (var entry : mapped.entrySet()) {
      interrupted();
      PathFragment name = entry.getKey();
      Path source = entry.getValue();
      ActionInput input = mapping.get(name);
      if (!uniquePath(name, folded, parents) || input == null) {
        throw new IOException("Unsafe mapped tool: " + name);
      }
      if (input == VirtualActionInput.EMPTY_MARKER) {
        if (source != null || !files.containsKey(name) || files.get(name) != null) {
          throw new IOException("Unsafe empty runfile: " + name);
        }
        digests.put(name, hashEmpty());
        continue;
      }
      if (input instanceof VirtualActionInput
          || input.isDirectory()
          || input.getExecPath().isAbsolute()
          || input.getExecPath().containsUplevelReferences()
          || source == null
          || !source.equals(hostExecRoot.getRelative(input.getExecPath()))) {
        throw new IOException("Unsafe mapped tool: " + name);
      }
      if (links.containsKey(name)) {
        if (!physicalDirectory(source.getParentDirectory())
            || !source.isSymbolicLink()
            || !links.get(name).equals(selection.get().symlinkTargets().get(name))
            || !links.get(name).equals(readLinkText(source))) {
          throw new IOException("Unsafe declared tool link: " + name);
        }
        PathFragment target = name.getParentDirectory().getRelative(links.get(name));
        if (target.isAbsolute() || target.containsUplevelReferences() || !files.containsKey(target)) {
          throw new IOException("Tool link does not point to a declared file: " + name);
        }
        aliasTargets.put(name, target);
        continue;
      }
      if (input.isSymlink() || !source.equals(files.get(name))) {
        throw new IOException("Unsafe mapped tool file: " + name);
      }
      FileArtifactValue value = null;
      boolean runfile = false;
      for (var root : runfiles.entrySet()) {
        if (name.startsWith(root.getKey())) {
          value = root.getValue().get(input);
          runfile = true;
          break;
        }
      }
      if (!runfile) {
        value = metadata.getInputMetadata(input);
      }
      if (value == null
          || value.getType() != FileStateType.REGULAR_FILE
          || value instanceof FileArtifactValue.ConstantMetadataValue
          || value.isRemote()
          || value.isInMemoryOutput()
          || value.getResolvedPath() != null
          || value.getDigest() == null
          || value.getDigest().length != 32
          || (input instanceof Artifact artifact && artifact.isConstantMetadata())) {
        throw new IOException("Tool lacks local SHA-256 metadata: " + name);
      }
      byte[] digest = Arrays.copyOf(value.getDigest(), 32);
      checkFile(source, digest);
      digests.put(name, digest);
    }
    for (var alias : aliasTargets.entrySet()) {
      if (!digests.containsKey(alias.getValue()) || files.get(alias.getValue()) == null) {
        throw new IOException("Tool link target is not a declared physical file: " + alias.getKey());
      }
    }

    SandboxInputs frozen =
        new SandboxInputs(
            Collections.unmodifiableMap(files), ImmutableMap.of(), ImmutableMap.copyOf(links));
    Path stage = DarwinCloneWorkerInputs.stageForLiveWorker(workerBase, workerRoot, hostExecRoot, frozen);
    try {
      for (var entry : mapped.entrySet()) {
        interrupted();
        PathFragment name = entry.getKey();
        if (aliasTargets.containsKey(name)) {
          Path source = entry.getValue();
          Path privateLink = stage.getRelative(name);
          Path privateTarget = stage.getRelative(aliasTargets.get(name));
          if (!physicalDirectory(source.getParentDirectory())
              || !links.get(name).equals(readLinkText(source))
              || !links.get(name).equals(readLinkText(privateLink))
              || !privateLink.resolveSymbolicLinks().equals(privateTarget)) {
            throw new IOException("Tool link changed while staging: " + name);
          }
          continue;
        }
        Path source = entry.getValue();
        byte[] digest = digests.get(name);
        Path privateTool = stage.getRelative(name);
        if (source != null) {
          checkFile(source, digest);
        }
        checkFile(privateTool, digest);
        if (source != null
            && Files.isSameFile(source.getPathFile().toPath(), privateTool.getPathFile().toPath())) {
          throw new IOException("Tool clone shares a host inode: " + name);
        }
      }
      if (tools.exists(Symlinks.NOFOLLOW)) {
        throw new IOException("Clone-private worker tools appeared during staging");
      }
      // Both directories are on the same APFS volume. Never replace an existing tools tree.
      Files.move(stage.getPathFile().toPath(), tools.getPathFile().toPath());
      return tools;
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      try {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage);
      } catch (IOException cleanupFailure) {
        failure.addSuppressed(cleanupFailure);
      }
      throw failure;
    }
  }

  /**
   * Test-only snapshot staging; a snapshot alone does not prove declared-tool selection. Factory
   * callers must use the public receipt-bound overload below. The caller must own the worker base and
   * launch policy; no worker may run or see staging siblings until this returns. Source bytes,
   * links, private bytes and inode separation are checked afresh, without consulting an
   * action-scoped metadata provider or ever falling back to host symlinks.
   */
  static Path stageBeforeLaunch(
      boolean enabled,
      Path workerBase,
      Path workerRoot,
      Path hostExecRoot,
      ToolBootstrapSnapshot snapshot)
      throws IOException, InterruptedException {
    return stageSnapshotBeforeLaunch(
        enabled, workerBase, workerRoot, hostExecRoot, snapshot, null, null);
  }

  /**
   * Stages the factory's detached receipt without a Spawn, input mapping, or metadata provider.
   * Both the manifest and complete selection key must match the cold-verified proof exactly. The
   * proof's physical file identities are rechecked before and after cloning; the existing byte,
   * link and private-inode checks still apply. As with the other overloads, the caller must own
   * the prelaunch base, deny access to staging siblings, and keep sources stable through launch.
   */
  public static Path stageBeforeLaunch(
      boolean enabled,
      Path workerBase,
      Path workerRoot,
      Path hostExecRoot,
      ToolBootstrapSnapshot snapshot,
      WarmToolProof proof,
      String selectionKey)
      throws IOException, InterruptedException {
    if (!enabled) {
      throw new IOException("Clone-private worker tools are disabled");
    }
    if (proof == null) {
      throw new IOException("Clone-private worker tool staging requires a verified proof");
    }
    return stageSnapshotBeforeLaunch(
        enabled, workerBase, workerRoot, hostExecRoot, snapshot, proof, selectionKey);
  }

  private static Path stageSnapshotBeforeLaunch(
      boolean enabled,
      Path workerBase,
      Path workerRoot,
      Path hostExecRoot,
      ToolBootstrapSnapshot snapshot,
      WarmToolProof proof,
      String selectionKey)
      throws IOException, InterruptedException {
    if (!enabled) {
      throw new IOException("Clone-private worker tools are disabled");
    }
    if (snapshot == null || snapshot.tools().isEmpty()
        || OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != workerRoot.getFileSystem()
        || workerBase.getFileSystem() != hostExecRoot.getFileSystem()
        || hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || !physicalDirectory(workerBase)
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || !workerRoot.getParentDirectory().equals(workerBase)
        || workerBase.startsWith(hostExecRoot)
        || hostExecRoot.startsWith(workerBase)
        || !Files.getFileStore(workerBase.getPathFile().toPath()).type().equalsIgnoreCase("apfs")) {
      throw new IOException("Unsafe clone-private worker tool roots");
    }
    Path tools = workerRoot.getChild("tools");
    if (tools.exists(Symlinks.NOFOLLOW)) {
      throw new IOException("Clone-private worker tools already exist: " + tools);
    }
    if (proof != null) {
      if (!proof.matchesExecRoot(hostExecRoot)
          || selectionKey == null
          || selectionKey.isEmpty()
          || !selectionKey.equals(proof.selectionKey())
          || !proof.snapshot().sameManifest(snapshot)
          || !proof.files.keySet().equals(snapshot.fileModes().keySet())) {
        throw new IOException("Clone-private worker tool receipt does not match verified selection");
      }
      for (var entry : snapshot.tools().entrySet()) {
        interrupted();
        if ((entry.getValue().kind() == Kind.FILE) != proof.files.containsKey(entry.getKey())) {
          throw new IOException("Incomplete clone-private worker tool receipt: " + entry.getKey());
        }
      }
    }
    Map<PathFragment, Path> files = new HashMap<>();
    Map<PathFragment, PathFragment> links = new HashMap<>();
    for (var entry : snapshot.tools().entrySet()) {
      interrupted();
      PathFragment name = entry.getKey();
      Tool tool = entry.getValue();
      if (tool.kind() == Kind.EMPTY) {
        files.put(name, null);
      } else {
        Path source = hostExecRoot.getRelative(tool.source());
        if (tool.kind() == Kind.FILE) {
          source = physicalToolSource(
              hostExecRoot, tool.source(), proof == null ? null : proof.trustedRepoContentsRoot);
          if (proof != null) {
            checkProofSource(proof, name, source);
          }
          Integer mode = snapshot.fileModes().get(name);
          if (mode != null && sourceStamp(source).mode() != mode) {
            throw new IOException("Tool mode changed before staging: " + name);
          }
          checkFile(source, tool.digest().toByteArray());
          files.put(name, source);
        } else if (tool.kind() == Kind.DIR_LINK) {
          if (!physicalDirectory(source.getParentDirectory())
              || !directoryLinkStillPointsTo(source, hostExecRoot, snapshot, name, tool)) {
            throw new IOException("Tool directory link changed before staging: " + name);
          }
          links.put(name, tool.link());
        } else {
          if (!physicalDirectory(source.getParentDirectory())
              || !tool.link().equals(readLinkText(source))) {
            throw new IOException("Tool link changed before staging: " + name);
          }
          links.put(name, tool.link());
        }
      }
    }
    SandboxInputs frozen =
        new SandboxInputs(
            Collections.unmodifiableMap(files), ImmutableMap.of(), ImmutableMap.copyOf(links));
    Path stage = DarwinCloneWorkerInputs.stageForLiveWorker(workerBase, workerRoot, hostExecRoot, frozen);
    try {
      for (var entry : snapshot.tools().entrySet()) {
        interrupted();
        PathFragment name = entry.getKey();
        Tool tool = entry.getValue();
        Path privateTool = stage.getRelative(name);
        if (tool.kind() == Kind.LINK || tool.kind() == Kind.DIR_LINK) {
          Path source = hostExecRoot.getRelative(tool.source());
          Path target = stage.getRelative(name.getParentDirectory().getRelative(tool.link()));
          if (!physicalDirectory(source.getParentDirectory())
              || (tool.kind() == Kind.DIR_LINK
                  ? !directoryLinkStillPointsTo(source, hostExecRoot, snapshot, name, tool)
                  : !tool.link().equals(readLinkText(source)))
              || !tool.link().equals(readLinkText(privateTool))
              || !privateTool.resolveSymbolicLinks().equals(target)
              || (tool.kind() == Kind.DIR_LINK && !physicalDirectory(target))) {
            throw new IOException("Tool link changed while staging: " + name);
          }
          continue;
        }
        byte[] digest = tool.digest().toByteArray();
        if (tool.kind() == Kind.FILE) {
          Path source = files.get(name);
          if (!source.equals(physicalToolSource(
              hostExecRoot, tool.source(), proof == null ? null : proof.trustedRepoContentsRoot))) {
            throw new IOException("External tool repository changed while staging: " + name);
          }
          Integer mode = snapshot.fileModes().get(name);
          if (mode != null && (sourceStamp(source).mode() != mode
              || sourceStamp(privateTool).mode() != mode)) {
            throw new IOException("Tool mode changed while staging: " + name);
          }
          checkFile(source, digest);
          checkFile(privateTool, digest);
          if (Files.isSameFile(source.getPathFile().toPath(), privateTool.getPathFile().toPath())) {
            throw new IOException("Tool clone shares a host inode: " + name);
          }
        } else {
          checkFile(privateTool, digest);
        }
      }
      if (proof != null) {
        for (var entry : proof.files.entrySet()) {
          interrupted();
          PathFragment name = entry.getKey();
          checkProofSource(
              proof, name, physicalToolSource(hostExecRoot, snapshot.tools().get(name).source(),
                  proof.trustedRepoContentsRoot));
        }
      }
      if (tools.exists(Symlinks.NOFOLLOW)) {
        throw new IOException("Clone-private worker tools appeared during staging");
      }
      Files.move(stage.getPathFile().toPath(), tools.getPathFile().toPath());
      return tools;
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      try {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage);
      } catch (IOException cleanupFailure) {
        failure.addSuppressed(cleanupFailure);
      }
      throw failure;
    }
  }

  private static void checkProofSource(WarmToolProof proof, PathFragment name, Path source)
      throws IOException {
    VerifiedSource verified = proof.files.get(name);
    if (verified == null || !verified.resolved().equals(source)
        || !java.util.Objects.equals(verified.repository(),
            repositoryStamp(proof.hostExecRoot, proof.snapshot.tools().get(name).source()))
        || !verified.stamp().equals(sourceStamp(source))) {
      throw new IOException("Clone-private worker tool source differs from verified receipt: " + name);
    }
  }

  private static byte[] hashEmpty() throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256").digest();
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is unavailable", e);
    }
  }

  private static byte[] hashText(String text) throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8));
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is unavailable", e);
    }
  }

  private static Path physicalToolSource(
      Path hostExecRoot, PathFragment sourceName, @Nullable Path trustedRepoContentsRoot)
      throws IOException {
    Path spelled = hostExecRoot.getRelative(sourceName);
    if (sourceName.segmentCount() < 3 || !sourceName.getSegment(0).equals("external")) {
      if (physicalDirectory(spelled.getParentDirectory())
          && spelled.equals(spelled.resolveSymbolicLinks())) {
        return spelled;
      }
      throw new IOException("Tool source has an unverified parent link: " + spelled);
    }
    if (!hostExecRoot.getParentDirectory().getBaseName().equals("execroot")) {
      throw new IOException("Tool source has an unverified parent link: " + spelled);
    }
    String repo = sourceName.getSegment(1);
    Path base = hostExecRoot.getParentDirectory().getParentDirectory();
    Path repository = base.getChild("external").getChild(repo);
    Path alias = hostExecRoot.getChild("external").getChild(repo);
    if (!physicalDirectory(base) || !physicalDirectory(base.getChild("external"))
        || !physicalDirectory(hostExecRoot.getChild("external"))
        || !alias.isSymbolicLink()
        || !alias.readSymbolicLinkUnchecked().equals(repository.asFragment())) {
      throw new IOException("External tool repository link changed: " + alias);
    }
    Path resolvedRoot;
    if (repository.isSymbolicLink()) {
      if (trustedRepoContentsRoot == null
          || trustedRepoContentsRoot.getFileSystem() != hostExecRoot.getFileSystem()
          || !physicalDirectory(trustedRepoContentsRoot)) {
        throw new IOException("Untrusted external tool repository link: " + repository);
      }
      PathFragment text = repository.readSymbolicLinkUnchecked();
      if (!text.isAbsolute()) {
        throw new IOException("Non-absolute external tool repository link: " + repository);
      }
      resolvedRoot = hostExecRoot.getFileSystem().getPath(text);
      PathFragment relativeRoot = resolvedRoot.asFragment();
      if (!resolvedRoot.startsWith(trustedRepoContentsRoot)
          || resolvedRoot.equals(trustedRepoContentsRoot)
          || relativeRoot.segmentCount() != trustedRepoContentsRoot.asFragment().segmentCount() + 2
          || !relativeRoot.getSegment(relativeRoot.segmentCount() - 2).matches("[0-9a-f]{64}")
          || !relativeRoot.getBaseName().matches(
              "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")) {
        throw new IOException("External tool repository is outside the trusted cache: " + repository);
      }
    } else {
      resolvedRoot = repository;
    }
    Path source = resolvedRoot.getRelative(sourceName.subFragment(2, sourceName.segmentCount()));
    if (!physicalDirectory(resolvedRoot) || !physicalDirectory(source.getParentDirectory())
        || !source.equals(source.resolveSymbolicLinks())
        || !spelled.resolveSymbolicLinks().equals(source)
        || !repository.resolveSymbolicLinks().equals(resolvedRoot)
        || !alias.readSymbolicLinkUnchecked().equals(repository.asFragment())) {
      throw new IOException("External tool source changed: " + spelled);
    }
    return source;
  }

  @Nullable
  private static RepositoryStamp repositoryStamp(Path hostExecRoot, PathFragment sourceName)
      throws IOException {
    if (sourceName.segmentCount() < 3 || !sourceName.getSegment(0).equals("external")) {
      return null;
    }
    String repo = sourceName.getSegment(1);
    Path repository = hostExecRoot.getParentDirectory().getParentDirectory()
        .getChild("external").getChild(repo);
    Path root = repository.resolveSymbolicLinks();
    long[] rootId = nodeId(root);
    return new RepositoryStamp(rootId[0], rootId[1]);
  }

  private static long[] nodeId(Path path) throws IOException {
    Map<String, Object> attrs = Files.readAttributes(
        path.getPathFile().toPath(), "unix:dev,ino", LinkOption.NOFOLLOW_LINKS);
    return new long[] {
        ((Number) attrs.get("dev")).longValue(), ((Number) attrs.get("ino")).longValue()};
  }

  /** Rechecks the same pinned repository alias used to capture an external declared tool. */
  public static boolean isVerifiedToolFileSource(
      Path hostExecRoot, PathFragment sourceName, @Nullable Path trustedRepoContentsRoot)
      throws IOException {
    Path physical = physicalToolSource(hostExecRoot, sourceName, trustedRepoContentsRoot);
    return physical.isFile(Symlinks.NOFOLLOW);
  }

  private static PathFragment readDeclaredLinkText(Path link) throws IOException {
    if (!link.isSymbolicLink()) {
      throw new IOException("Declared tool directory link changed type: " + link);
    }
    return DarwinDeclaredToolInputs.canonicalPrivateLinkText(
            Files.readSymbolicLink(link.getPathFile().toPath()).toString())
        .filter(text -> !text.isEmpty())
        .orElseThrow(() -> new IOException("Noncanonical declared tool directory link: " + link));
  }

  private static Map<PathFragment, PathFragment> directoryAliases(
      SortedMap<PathFragment, ActionInput> mapping,
      SortedMap<PathFragment, Path> mapped,
      DarwinDeclaredToolInputs.PartialSelection selection,
      Map<PathFragment, Path> files,
      Map<PathFragment, PathFragment> links,
      Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles,
      Path hostExecRoot)
      throws IOException, InterruptedException {
    Map<PathFragment, PathFragment> aliases = new HashMap<>();
    if (selection.excludedMappedPaths().isEmpty()) {
      return aliases;
    }
    Map<Path, Map<PathFragment, Map<PathFragment, PathFragment>>> childrenByRoot = new HashMap<>();
    Set<Path> duplicateRoots = new HashSet<>();
    Map<PathFragment, Integer> mappedPrefixes = new HashMap<>();
    for (var entry : mapped.entrySet()) {
      interrupted();
      PathFragment childName = entry.getKey();
      for (PathFragment prefix = childName; !prefix.isEmpty(); ) {
        mappedPrefixes.merge(prefix, 1, Integer::sum);
        PathFragment parent = prefix.getParentDirectory();
        if (parent.equals(prefix)) {
          break;
        }
        prefix = parent;
      }
      ActionInput input = mapping.get(childName);
      if (!(input instanceof TreeFileArtifact child)
          || !selection.eligibleMappedPaths().contains(childName)) {
        continue;
      }
      Path root = hostExecRoot.getRelative(child.getParent().getExecPath());
      if (!root.startsWith(hostExecRoot)
          || !child.getParent().getExecPath().equals(root.relativeTo(hostExecRoot))
          || !root.getRelative(child.getParentRelativePath()).equals(entry.getValue())) {
        continue;
      }
      PathFragment canonical = childName;
      for (int i = 0; i < child.getParentRelativePath().segmentCount(); i++) {
        canonical = canonical.getParentDirectory();
      }
      Map<PathFragment, PathFragment> children =
          childrenByRoot.computeIfAbsent(root, unused -> new HashMap<>())
              .computeIfAbsent(canonical, unused -> new HashMap<>());
      if (children.putIfAbsent(child.getParentRelativePath(), childName) != null) {
        duplicateRoots.add(root);
      }
    }
    for (PathFragment name : selection.excludedMappedPaths()) {
      interrupted();
      Path source = mapped.get(name);
      if (source == null || !links.containsKey(name) || files.containsKey(name)
          || !physicalDirectory(source.getParentDirectory())
          || !links.get(name).equals(readDeclaredLinkText(source))) {
        continue;
      }
      Path root = source.resolveSymbolicLinks();
      if (!root.startsWith(hostExecRoot) || !physicalDirectory(root)) {
        continue;
      }
      Map<PathFragment, Map<PathFragment, PathFragment>> candidates = childrenByRoot.get(root);
      if (candidates == null) {
        continue;
      }
      if (candidates.size() != 1) {
        throw new IOException("Ambiguous declared tool directory: " + name);
      }
      if (duplicateRoots.contains(root)) {
        throw new IOException("Duplicate declared tool directory child: " + name);
      }
      var candidate = candidates.entrySet().iterator().next();
      PathFragment canonical = candidate.getKey();
      Map<PathFragment, PathFragment> children = candidate.getValue();
      if (children.isEmpty() || name.startsWith(canonical)
          || canonical.startsWith(name) || !sameRunfilesRoot(name, canonical, runfiles)
          || !completePhysicalTree(root, children.keySet())) {
        continue;
      }
      if (mappedPrefixes.getOrDefault(canonical, 0) != children.size()) {
        throw new IOException("Mixed declared tool directory: " + canonical);
      }
      PathFragment privateLink = relativeLink(name.getParentDirectory(), canonical);
      PathFragment target = name.getParentDirectory().getRelative(privateLink);
      if (!target.equals(canonical)) {
        throw new IOException("Unsafe declared tool directory alias: " + name);
      }
      aliases.put(name, privateLink);
    }
    return aliases;
  }

  private static boolean sameRunfilesRoot(
      PathFragment alias,
      PathFragment canonical,
      Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles) {
    for (PathFragment root : runfiles.keySet()) {
      if (alias.startsWith(root) && canonical.startsWith(root)) {
        return true;
      }
    }
    return false;
  }

  private static PathFragment relativeLink(PathFragment parent, PathFragment target) {
    int common = 0;
    while (common < parent.segmentCount() && common < target.segmentCount()
        && parent.getSegment(common).equals(target.getSegment(common))) {
      common++;
    }
    StringBuilder text = new StringBuilder();
    for (int i = common; i < parent.segmentCount(); i++) {
      text.append("../");
    }
    for (int i = common; i < target.segmentCount(); i++) {
      if (i > common) {
        text.append('/');
      }
      text.append(target.getSegment(i));
    }
    return PathFragment.create(text.toString());
  }

  private static boolean completePhysicalTree(Path root, Set<PathFragment> children)
      throws IOException, InterruptedException {
    Set<PathFragment> seen = new HashSet<>();
    Set<PathFragment> expectedDirectories = new HashSet<>();
    for (PathFragment child : children) {
      for (PathFragment parent = child.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        expectedDirectories.add(parent);
      }
    }
    ArrayDeque<PathFragment> directories = new ArrayDeque<>();
    directories.add(PathFragment.EMPTY_FRAGMENT);
    int nodes = 0;
    while (!directories.isEmpty()) {
      interrupted();
      PathFragment relative = directories.removeFirst();
      Path directory = root.getRelative(relative);
      if ((!relative.isEmpty() && !expectedDirectories.remove(relative))
          || !physicalDirectory(directory)) {
        return false;
      }
      try (DirectoryStream<java.nio.file.Path> entries =
          Files.newDirectoryStream(directory.getPathFile().toPath())) {
        for (java.nio.file.Path entry : entries) {
          if (++nodes > 2 * MAX_TOOLS) {
            return false;
          }
          if ((nodes & 63) == 0) {
            interrupted();
          }
          PathFragment child = relative.getRelative(entry.getFileName().toString());
          BasicFileAttributes attributes =
              Files.readAttributes(entry, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
          if (attributes.isDirectory()) {
            directories.addLast(child);
          } else if (!attributes.isRegularFile() || !children.contains(child)
              || !seen.add(child)) {
            return false;
          }
        }
      }
    }
    return expectedDirectories.isEmpty() && seen.equals(children);
  }

  private static boolean directoryLinkStillPointsTo(
      Path source, Path hostExecRoot, ToolBootstrapSnapshot snapshot, PathFragment name, Tool link)
      throws IOException, InterruptedException {
    if (!source.isSymbolicLink()
        || !MessageDigest.isEqual(
            hashText(readDeclaredLinkText(source).getPathString()), link.digest().toByteArray())) {
      return false;
    }
    PathFragment canonical = name.getParentDirectory().getRelative(link.link());
    Map<PathFragment, PathFragment> children = new HashMap<>();
    Path root = null;
    for (var entry : snapshot.tools().entrySet()) {
      if (!entry.getKey().startsWith(canonical)) {
        continue;
      }
      if (entry.getValue().kind() != Kind.FILE) {
        return false;
      }
      PathFragment child = entry.getKey().relativeTo(canonical);
      Path candidate = hostExecRoot.getRelative(entry.getValue().source());
      for (int i = 0; i < child.segmentCount(); i++) {
        candidate = candidate.getParentDirectory();
      }
      if (root != null && !root.equals(candidate)) {
        return false;
      }
      root = candidate;
      children.put(child, entry.getKey());
    }
    return root != null && root.equals(source.resolveSymbolicLinks())
        && physicalDirectory(root) && completePhysicalTree(root, children.keySet());
  }

  private static PathFragment readLinkText(Path link) throws IOException {
    if (!link.isSymbolicLink()) {
      throw new IOException("Declared tool link changed type: " + link);
    }
    String raw = Files.readSymbolicLink(link.getPathFile().toPath()).toString();
    PathFragment text = DarwinDeclaredToolInputs.canonicalPrivateLinkText(raw)
        .orElseThrow(() -> new IOException("Noncanonical declared tool link: " + link));
    if (text.isEmpty() || text.isAbsolute()) {
      throw new IOException("Tool link must be relative: " + link);
    }
    return text;
  }

  private static Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles(
      Spawn spawn, InputMetadataProvider metadata) {
    Map<PathFragment, Map<ActionInput, FileArtifactValue>> roots = new HashMap<>();
    for (ActionInput tool : spawn.getToolFiles().toSet()) {
      if (!(tool instanceof Artifact artifact) || !artifact.isRunfilesTree()) {
        continue;
      }
      RunfilesArtifactValue value = metadata.getRunfilesMetadata(tool);
      if (value == null) {
        continue;
      }
      PathFragment root = value.getRunfilesTree().getExecPath();
      if (!spawn.getPathMapper().isNoop() && root.getBaseName().endsWith(".runfiles")) {
        String name = root.getBaseName();
        root = spawn.getPathMapper().map(root.replaceName(name.substring(0, name.length() - 9)))
            .replaceName(name);
      }
      Map<ActionInput, FileArtifactValue> members = new HashMap<>();
      value.forEachFile(members::put);
      value.forEachTree((tree, treeValue) -> {
        if (treeValue != null) {
          members.putAll(treeValue.getChildValues());
        }
      });
      roots.put(root, members);
    }
    return roots;
  }

  private static void checkFile(Path file, byte[] digest) throws IOException {
    if (!file.asFragment().isAbsolute()
        || !physicalDirectory(file.getParentDirectory())
        || !file.equals(file.resolveSymbolicLinks())
        || !file.isFile(Symlinks.NOFOLLOW)
        || ((Number) Files.getAttribute(file.getPathFile().toPath(), "unix:nlink", LinkOption.NOFOLLOW_LINKS))
                .longValue() != 1
        || !MessageDigest.isEqual(hashBytes(file), digest)) {
      throw new IOException("Tool source or private clone changed: " + file);
    }
  }

  private static byte[] hashBytes(Path file) throws IOException {
    MessageDigest sha256;
    try {
      sha256 = MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 is unavailable", e);
    }
    try (InputStream stream =
        Files.newInputStream(file.getPathFile().toPath(), LinkOption.NOFOLLOW_LINKS)) {
      byte[] buffer = new byte[8192];
      for (int size; (size = stream.read(buffer)) != -1; ) {
        sha256.update(buffer, 0, size);
      }
    }
    return sha256.digest();
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static boolean uniquePath(PathFragment name, Set<String> folded, Set<String> parents) {
    if (name == null || name.isEmpty() || name.isAbsolute() || name.containsUplevelReferences()) {
      return false;
    }
    String raw = name.getPathString();
    for (int i = 0; i < raw.length(); i++) {
      if (raw.charAt(i) < '!' || raw.charAt(i) > '~' || raw.charAt(i) == '\\') {
        return false;
      }
    }
    String lower = raw.toLowerCase(Locale.ROOT);
    if (folded.contains(lower) || parents.contains(lower)) {
      return false;
    }
    for (int slash = lower.indexOf('/'); slash >= 0; slash = lower.indexOf('/', slash + 1)) {
      String parent = lower.substring(0, slash);
      if (folded.contains(parent)) {
        return false;
      }
      parents.add(parent);
    }
    return folded.add(lower);
  }

  private static void interrupted() throws InterruptedException {
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted staging clone-private worker tools");
    }
  }
}
