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

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.MissingDepExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputs.WorkspaceSource;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import com.google.protobuf.ByteString;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;

/** Exact mapped-file eligibility for a future, default-off clone-private worker. Never routes one. */
public final class DarwinCloneWorkerMappedInputs {
  private DarwinCloneWorkerMappedInputs() {}

  private static final int MAX_INPUTS = 131072;
  private static final int MAX_ORDINARY_LINKS = 8192;
  private static final int MAX_PATH_LENGTH = 2048;
  private static final int MAX_FLAG_BYTES = 1 << 20;
  private static final int MAX_FLAG_LINES = 65536;
  private static final int MAX_EXPANSION_DEPTH = 32;

  /** A disjoint split; neither this result nor its tool snapshot authorizes worker routing. */
  public static final class SplitInputs {
    private final Map<PathFragment, Path> toolFiles;
    private final Map<PathFragment, PathFragment> toolLinks;
    private final Map<VirtualActionInput, byte[]> toolVirtuals;
    private final Map<PathFragment, Path> flagFiles;
    private final Map<VirtualActionInput, byte[]> flagVirtuals;
    private final EligibleInputs regular;
    private final List<String> expandedArguments;
    private final Map<PathFragment, byte[]> capturedFlagContents;
    private final boolean resolvedSourceLinkFallback;

    private SplitInputs(
        Map<PathFragment, Path> toolFiles,
        Map<PathFragment, PathFragment> toolLinks,
        Map<VirtualActionInput, byte[]> toolVirtuals,
        Map<PathFragment, Path> flagFiles,
        Map<VirtualActionInput, byte[]> flagVirtuals,
        EligibleInputs regular,
        List<String> expandedArguments,
        Map<PathFragment, byte[]> capturedFlagContents,
        boolean resolvedSourceLinkFallback) {
      this.toolFiles = Collections.unmodifiableMap(new HashMap<>(toolFiles));
      this.toolLinks = Map.copyOf(toolLinks);
      this.toolVirtuals = copyVirtuals(toolVirtuals);
      this.flagFiles = Map.copyOf(flagFiles);
      this.flagVirtuals = copyVirtuals(flagVirtuals);
      this.regular = regular;
      this.expandedArguments = List.copyOf(expandedArguments);
      this.capturedFlagContents =
          capturedFlagContents == null ? null : copyBytes(capturedFlagContents);
      this.resolvedSourceLinkFallback = resolvedSourceLinkFallback;
    }

    public SandboxInputs tools() {
      return new SandboxInputs(toolFiles, copyVirtuals(toolVirtuals), toolLinks);
    }

    public SandboxInputs requestFlagFiles() {
      return new SandboxInputs(flagFiles, copyVirtuals(flagVirtuals), Map.of());
    }

    public EligibleInputs regular() {
      return regular;
    }

    /** The bounded @ expansion captured during validation, without reopening host flag files. */
    public List<String> expandedArguments() {
      return expandedArguments;
    }

    public boolean hasCapturedFlagContents() {
      return capturedFlagContents != null;
    }

    public Map<PathFragment, byte[]> capturedFlagContents() {
      return capturedFlagContents == null ? Map.of() : copyBytes(capturedFlagContents);
    }

    public boolean requiresResolvedSourceLinkFallback() {
      return resolvedSourceLinkFallback;
    }
  }

  private static <K> Map<K, byte[]> copyBytes(Map<K, byte[]> originals) {
    Map<K, byte[]> copy = new HashMap<>();
    originals.forEach((input, bytes) -> copy.put(input, bytes.clone()));
    return Collections.unmodifiableMap(copy);
  }

  private static Map<VirtualActionInput, byte[]> copyVirtuals(
      Map<VirtualActionInput, byte[]> originals) {
    return copyBytes(originals);
  }

  /**
   * Splits an exact, already-expanded mapping. {@code tools} must be the verified snapshot captured
   * for this very mapping, not a caller-constructed exclusion list. {@code requestFlagPaths} are
   * explicit virtual destinations: bounded replay of the worker's @ expansion of the unexpanded
   * {@code requestArguments} must consume all of them. A bare --flagfile= argument does not expand
   * in the worker request. This does not verify tool host bytes or enable routing; private staging
   * must still verify them before publication.
   */
  public static Optional<SplitInputs> split(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlagPaths,
      List<String> requestArguments)
      throws IOException, InterruptedException, MissingDepExecException {
    return split(
        inputMapping, sandboxInputs, metadata, hostExecRoot, tools, requestFlagPaths,
        requestArguments, /* trustedRepoContentsRoot= */ null);
  }

  public static Optional<SplitInputs> split(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlagPaths,
      List<String> requestArguments,
      Path trustedRepoContentsRoot)
      throws IOException, InterruptedException, MissingDepExecException {
    return split(
        inputMapping, sandboxInputs, metadata, hostExecRoot, tools, requestFlagPaths,
        requestArguments, trustedRepoContentsRoot, false);
  }

  public static Optional<SplitInputs> split(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlagPaths,
      List<String> requestArguments,
      Path trustedRepoContentsRoot,
      boolean sparseTypecheck)
      throws IOException, InterruptedException, MissingDepExecException {
    return split(
        inputMapping, sandboxInputs, metadata, hostExecRoot, tools, requestFlagPaths,
        requestArguments, trustedRepoContentsRoot, sparseTypecheck, null);
  }

  public static Optional<SplitInputs> split(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlagPaths,
      List<String> requestArguments,
      Path trustedRepoContentsRoot,
      boolean sparseTypecheck,
      Map<VirtualActionInput, byte[]> virtualContents)
      throws IOException, InterruptedException, MissingDepExecException {
    return split(inputMapping, sandboxInputs, metadata, hostExecRoot, tools, requestFlagPaths,
        requestArguments, trustedRepoContentsRoot, sparseTypecheck, virtualContents, false);
  }

  static Optional<SplitInputs> split(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      ToolBootstrapSnapshot tools,
      Set<PathFragment> requestFlagPaths,
      List<String> requestArguments,
      Path trustedRepoContentsRoot,
      boolean sparseTypecheck,
      Map<VirtualActionInput, byte[]> virtualContents,
      boolean allowResolvedSourceLinkFallback)
      throws IOException, InterruptedException, MissingDepExecException {
    if (virtualContents != null
        && virtualContents.entrySet().stream()
            .anyMatch(entry -> entry.getKey() == null || entry.getValue() == null)) {
      return Optional.empty();
    }
    if (inputMapping == null || sandboxInputs == null || metadata == null || hostExecRoot == null
        || tools == null || requestFlagPaths == null || requestArguments == null
        || inputMapping.size() > MAX_INPUTS || tools.tools().isEmpty()
        || tools.tools().size() > MAX_INPUTS
        || sandboxInputs.getFiles().size() > MAX_INPUTS
        || sandboxInputs.getSymlinks().size() > MAX_INPUTS
        || requestFlagPaths.size() > MAX_INPUTS || requestArguments.size() > MAX_INPUTS
        || hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || !physicalDirectory(hostExecRoot)) {
      return Optional.empty();
    }
    Map<PathFragment, ActionInput> mapped = new HashMap<>(inputMapping);
    Map<PathFragment, Path> files = new HashMap<>(sandboxInputs.getFiles());
    Map<PathFragment, PathFragment> links = new HashMap<>(sandboxInputs.getSymlinks());
    Map<VirtualActionInput, byte[]> virtuals = new HashMap<>(sandboxInputs.getVirtualInputDigests());
    Map<VirtualActionInput, byte[]> captured =
        virtualContents == null ? null : copyVirtuals(virtualContents);
    if (virtuals.size() > MAX_INPUTS || mapped.containsKey(null) || mapped.containsValue(null)
        || files.containsKey(null)
        || links.containsKey(null) || links.containsValue(null) || virtuals.containsKey(null)
        || virtuals.containsValue(null) || requestFlagPaths.stream().anyMatch(p -> p == null)
        || (captured != null && !virtuals.keySet().containsAll(captured.keySet()))
        || !Collections.disjoint(files.keySet(), links.keySet())
        || !mapped.keySet().equals(union(files.keySet(), links.keySet()))) {
      return Optional.empty();
    }
    Set<String> names = new HashSet<>();
    for (PathFragment name : mapped.keySet()) {
      if (invalidPath(name) || name.getPathString().length() > MAX_PATH_LENGTH) {
        return Optional.empty();
      }
      String path = name.getPathString();
      if (!names.add(path)) {
        return Optional.empty();
      }
    }
    for (String name : names) {
      for (int slash = name.indexOf('/'); slash >= 0; slash = name.indexOf('/', slash + 1)) {
        if (names.contains(name.substring(0, slash))) {
          return Optional.empty();
        }
      }
    }

    Map<PathFragment, Path> toolFiles = new HashMap<>();
    Map<PathFragment, PathFragment> toolLinks = new HashMap<>();
    Map<VirtualActionInput, byte[]> toolVirtuals = new HashMap<>();
    Map<PathFragment, Path> flagFiles = new HashMap<>();
    Map<VirtualActionInput, byte[]> flagVirtuals = new HashMap<>();
    Map<PathFragment, byte[]> flagContents = captured == null ? null : new HashMap<>();
    Set<PathFragment> toolSources = new HashSet<>();
    tools.tools().values().forEach(tool -> {
      if (tool.source() != null) {
        toolSources.add(tool.source());
      }
    });
    SortedMap<PathFragment, ActionInput> ordinary =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    Map<PathFragment, Path> ordinaryFiles = new HashMap<>();
    Map<PathFragment, ActionInput> ordinaryLinkInputs = new HashMap<>();
    Map<PathFragment, PathFragment> ordinaryLinks = new HashMap<>();
    Map<Path, Boolean> linkedParents = new HashMap<>();
    boolean resolvedSourceLinkFallback = false;
    for (var entry : mapped.entrySet()) {
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted splitting clone-private worker inputs");
      }
      PathFragment name = entry.getKey();
      ActionInput input = entry.getValue();
      Tool tool = tools.tools().get(name);
      Path source = files.get(name);
      if (tool != null) {
        if (!matchesTool(
            name, input, source, files, links, virtuals, tool, hostExecRoot,
            trustedRepoContentsRoot)) {
          return Optional.empty();
        }
        if (tool.kind() == Kind.EMPTY) {
          toolFiles.put(name, null);
          toolVirtuals.put((VirtualActionInput) input, virtuals.get(input));
        } else if (tool.kind() == Kind.LINK || tool.kind() == Kind.DIR_LINK) {
          toolLinks.put(name, links.get(name));
        } else {
          toolFiles.put(name, source);
        }
      } else if (input instanceof VirtualActionInput virtual) {
        if (!requestFlagPaths.contains(name) || virtual == VirtualActionInput.EMPTY_MARKER
            || virtual.isSymlink()
            || invalidPath(virtual.getExecPath()) || !name.equals(virtual.getExecPath())
            || toolSources.contains(virtual.getExecPath())
            || links.containsKey(name)
            || (captured == null
                ? !physicalFile(source, virtual.getExecPath(), hostExecRoot)
                : source == null || !source.equals(hostExecRoot.getRelative(name))
                    || captured.get(virtual) == null
                    || captured.get(virtual).length > MAX_FLAG_BYTES
                    || !Arrays.equals(sha256(captured.get(virtual)), virtuals.get(virtual)))
            || virtuals.get(virtual) == null || virtuals.get(virtual).length != 32) {
          return Optional.empty();
        }
        flagFiles.put(name, source);
        flagVirtuals.put(virtual, virtuals.get(virtual));
        if (flagContents != null) {
          flagContents.put(name, captured.get(virtual));
        }
      } else {
        if (requestFlagPaths.contains(name) || toolSources.contains(input.getExecPath())
            || requestFlagPaths.contains(input.getExecPath())) {
          return Optional.empty();
        }
        if (links.containsKey(name)) {
          if (invalidPath(input.getExecPath())) {
            return Optional.empty();
          }
          ordinaryLinkInputs.put(name, input);
          ordinaryLinks.put(name, links.get(name));
        } else {
          boolean fallbackInput = false;
          if (allowResolvedSourceLinkFallback && captured != null
              && input instanceof SourceArtifact && source != null
              && source.getFileSystem() == hostExecRoot.getFileSystem()
              && source.equals(hostExecRoot.getRelative(input.getExecPath()))) {
            boolean leafLink = source.isSymbolicLink();
            if (leafLink || linkedParent(source.getParentDirectory(), hostExecRoot, linkedParents)) {
              FileArtifactValue value = metadata.getInputMetadataChecked(input);
              if (value != null && value.getSourceSymlinkProvenance() != null) {
                if (!resolvedSourceLinkCandidate(input, source, value)) {
                  return Optional.empty();
                }
                fallbackInput = true;
              } else if (leafLink) {
                // An unresolved leaf without link provenance is not a verified CLI input.
                return Optional.empty();
              }
            }
          }
          if (fallbackInput) {
            resolvedSourceLinkFallback = true;
          } else {
            ordinary.put(name, input);
            ordinaryFiles.put(name, source);
          }
        }
      }
    }
    if (!mapped.keySet().containsAll(tools.tools().keySet())
        || ordinaryLinks.size() > MAX_ORDINARY_LINKS
        || !requestFlagPaths.equals(flagFiles.keySet())
        || (captured != null && !captured.keySet().equals(flagVirtuals.keySet()))
        || virtuals.size() != toolVirtuals.size() + flagVirtuals.size()) {
      return Optional.empty();
    }
    Optional<EligibleInputs> regular;
    try (var ignored = Profiler.instance().profile("clone-private mapped regular selection")) {
      regular =
          select(
              ordinary, new SandboxInputs(ordinaryFiles, Map.of(), Map.of()), metadata,
              hostExecRoot, /* allowWorkspaceAliases= */ true,
              /* allowMaterializedRemote= */ true, sparseTypecheck);
    }
    if (regular.isEmpty()) {
      return Optional.empty();
    }
    EligibleInputs validatedRegular = regular.orElseThrow();
    ImmutableMap.Builder<PathFragment, ByteString> linkDigests = ImmutableMap.builder();
    Set<PathFragment> blocked = union(tools.tools().keySet(), requestFlagPaths);
    try (var ignored = Profiler.instance().profile("clone-private mapped link validation")) {
      Set<PathFragment> declaredTargets =
          ordinaryLinks.isEmpty()
              ? Set.of()
              : declaredFilePrefixes(validatedRegular.inputs().getFiles().keySet());
      for (var entry : ordinaryLinks.entrySet()) {
        PathFragment name = entry.getKey();
        PathFragment raw = entry.getValue();
        ActionInput input = ordinaryLinkInputs.get(name);
        Path source = hostExecRoot.getRelative(input.getExecPath());
        Optional<ByteString> digest =
            validatedOrdinaryLinkDigest(name, raw, input, source, hostExecRoot, metadata);
        if (digest.isEmpty()
            || !mappedLinkTarget(name, ordinaryLinks, declaredTargets, blocked)) {
          return Optional.empty();
        }
        linkDigests.put(name, digest.orElseThrow());
      }
      // Reject cycles even when an alias targets a directory containing another alias.
      if (hasLinkCycle(ordinaryLinks)) {
        return Optional.empty();
      }
    }
    validatedRegular = validatedRegular.withLinks(ordinaryLinks, linkDigests.buildOrThrow());
    Optional<List<String>> expandedArguments;
    try (var ignored = Profiler.instance().profile("clone-private mapped argument expansion")) {
      expandedArguments =
          expandRequestArguments(
              requestArguments, files, mapped, tools.tools().keySet(), requestFlagPaths,
              flagVirtuals, validatedRegular.digests,
              validatedRegular.inputs().getFiles(), hostExecRoot, flagContents,
              resolvedSourceLinkFallback);
    }
    if (expandedArguments.isEmpty()) {
      return Optional.empty();
    }
    return Optional.of(new SplitInputs(
        toolFiles, toolLinks, toolVirtuals, flagFiles, flagVirtuals, validatedRegular,
        expandedArguments.orElseThrow(), flagContents, resolvedSourceLinkFallback));
  }

  private static boolean resolvedSourceLinkCandidate(
      ActionInput input, Path source, FileArtifactValue value) throws IOException {
    if (!(input instanceof SourceArtifact) || input.isSymlink()
        || (!source.isSymbolicLink() && !source.isFile(Symlinks.NOFOLLOW))) {
      return false;
    }
    return value != null && value.getType() == FileStateType.REGULAR_FILE
        && !(value instanceof FileArtifactValue.ConstantMetadataValue)
        && !value.isRemote() && !value.isInMemoryOutput() && value.getResolvedPath() == null
        && value.getDigest() != null && value.getDigest().length == 32
        && value.getSourceSymlinkProvenance() != null;
  }

  private static boolean linkedParent(Path parent, Path root, Map<Path, Boolean> checked)
      throws IOException {
    Path current = parent;
    while (!current.equals(root)) {
      if (!current.startsWith(root)) {
        return false;
      }
      Boolean known = checked.get(current);
      if (known != null) {
        return known;
      }
      if (current.isSymbolicLink()) {
        checked.put(current, true);
        return true;
      }
      current = current.getParentDirectory();
    }
    checked.put(parent, false);
    return false;
  }

  /** Rejects only mapping defects that prefetch cannot repair; full validation still follows it. */
  static boolean maySplitBeforePrefetch(
      SortedMap<PathFragment, ActionInput> mapping, SandboxInputs inputs, Path root,
      ToolBootstrapSnapshot tools, Set<PathFragment> requestFlags, List<String> arguments) {
    if (mapping == null || inputs == null || root == null || tools == null
        || requestFlags == null || arguments == null || mapping.size() > MAX_INPUTS
        || tools.tools().isEmpty() || tools.tools().size() > MAX_INPUTS
        || inputs.getFiles().size() > MAX_INPUTS || inputs.getSymlinks().size() > MAX_INPUTS
        || requestFlags.size() > MAX_INPUTS || arguments.size() > MAX_INPUTS
        || inputs.getVirtualInputDigests().size() > MAX_INPUTS
        || mapping.size() != inputs.getFiles().size() + inputs.getSymlinks().size()
        || !mapping.keySet().containsAll(tools.tools().keySet())) {
      return false;
    }
    int ordinaryLinkCount = 0;
    for (var entry : mapping.entrySet()) {
      PathFragment name = entry.getKey();
      ActionInput input = entry.getValue();
      Tool tool = tools.tools().get(name);
      if (invalidPath(name) || name.getPathString().length() > MAX_PATH_LENGTH || input == null
          || inputs.getFiles().containsKey(name) == inputs.getSymlinks().containsKey(name)) {
        return false;
      }
      if (input instanceof VirtualActionInput virtual) {
        byte[] digest = inputs.getVirtualInputDigests().get(virtual);
        if (digest == null || !inputs.getFiles().containsKey(name) || (tool != null
            ? tool.kind() != Kind.EMPTY || virtual != VirtualActionInput.EMPTY_MARKER
                || digest.length != 0
            : !requestFlags.contains(name) || virtual == VirtualActionInput.EMPTY_MARKER
                || virtual.isSymlink() || !name.equals(virtual.getExecPath())
                || digest.length != 32)) {
          return false;
        }
      } else if (invalidPath(input.getExecPath())
          || (tool != null && (tool.kind() == Kind.EMPTY || invalidPath(tool.source())
              || !input.getExecPath().equals(tool.source())
              || (tool.kind() == Kind.FILE
                  ? input.isSymlink() || !inputs.getFiles().containsKey(name)
                  : tool.kind() != Kind.LINK && tool.kind() != Kind.DIR_LINK
                      || !inputs.getSymlinks().containsKey(name))))
          || (tool == null && (requestFlags.contains(name)
              || (inputs.getSymlinks().containsKey(name)
                  && !structuralOrdinaryLink(name, inputs.getSymlinks().get(name)))))
          || (inputs.getFiles().containsKey(name)
              && !root.getRelative(input.getExecPath()).equals(inputs.getFiles().get(name)))) {
        return false;
      }
      if (tool == null && inputs.getSymlinks().containsKey(name)
          && ++ordinaryLinkCount > MAX_ORDINARY_LINKS) {
        return false;
      }
    }
    // An @ file may refer to virtual flags transitively, so only reject when no mapped
    // non-tool file can even start expansion. This never reads host flag contents.
    if (!requestFlags.isEmpty()) {
      for (String arg : arguments) {
        if (arg != null && arg.length() > 1 && arg.startsWith("@")
            && !arg.startsWith("@@") && !arg.contains("//")) {
          PathFragment name = PathFragment.create(arg.substring(1));
          if (mapping.containsKey(name) && !tools.tools().containsKey(name)) {
            return true;
          }
        }
      }
      return false;
    }
    return true;
  }

  private static Set<PathFragment> union(Set<PathFragment> first, Set<PathFragment> second) {
    Set<PathFragment> result = new HashSet<>(first);
    result.addAll(second);
    return result;
  }

  private static boolean physicalFile(Path source, PathFragment execPath, Path root)
      throws IOException {
    return source != null && source.getFileSystem() == root.getFileSystem()
        && source.equals(root.getRelative(execPath))
        && physicalDirectory(source.getParentDirectory())
        && source.equals(source.resolveSymbolicLinks()) && source.isFile(Symlinks.NOFOLLOW);
  }

  private static boolean structuralOrdinaryLink(PathFragment name, PathFragment raw) {
    return raw != null && !raw.isEmpty() && !raw.isAbsolute()
        && raw.getPathString().length() <= MAX_PATH_LENGTH
        && !invalidPath(name.getParentDirectory().getRelative(raw))
        && name.getParentDirectory().getRelative(raw).getPathString().length() <= MAX_PATH_LENGTH;
  }

  private static Optional<ByteString> validatedOrdinaryLinkDigest(
      PathFragment name, PathFragment link, ActionInput input, Path source, Path root,
      InputMetadataProvider metadata)
      throws IOException, InterruptedException, MissingDepExecException {
    if (input instanceof VirtualActionInput || invalidPath(input.getExecPath())
        || source.getFileSystem() != root.getFileSystem()
        || !source.equals(root.getRelative(input.getExecPath()))
        || !physicalDirectory(source.getParentDirectory()) || !source.isSymbolicLink()) {
      return Optional.empty();
    }
    FileArtifactValue value = metadata.getInputMetadataChecked(input);
    if (value == null || value.getType() != FileStateType.SYMLINK
        || value instanceof FileArtifactValue.ConstantMetadataValue || value.isRemote()
        || value.isInMemoryOutput() || value.getResolvedPath() != null
        || value.getDigest() == null || value.getDigest().length != 32) {
      return Optional.empty();
    }
    String raw = value.getUnresolvedSymlinkTarget();
    // PathFragment normalizes on construction; compare the original metadata text first.
    if (raw == null || raw.isEmpty() || raw.length() > MAX_PATH_LENGTH
        || raw.indexOf('\\') >= 0 || raw.indexOf('\0') >= 0
        || raw.indexOf('\n') >= 0 || raw.indexOf('\r') >= 0
        || !raw.equals(PathFragment.create(raw).getPathString())
        || !link.equals(PathFragment.create(raw)) || !structuralOrdinaryLink(name, link)
        || !raw.equals(source.readSymbolicLinkRaw())
        || !Arrays.equals(value.getDigest(),
            FileArtifactValue.computeUnresolvedSymlinkDigest(source, raw))) {
      return Optional.empty();
    }
    return Optional.of(ByteString.copyFrom(value.getDigest()));
  }

  private static Set<PathFragment> declaredFilePrefixes(Set<PathFragment> files) {
    Set<PathFragment> prefixes = new HashSet<>(files);
    for (PathFragment file : files) {
      for (PathFragment parent = file.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        if (!prefixes.add(parent)) {
          break;
        }
      }
    }
    return prefixes;
  }

  private static boolean mappedLinkTarget(
      PathFragment name, Map<PathFragment, PathFragment> links, Set<PathFragment> declaredTargets,
      Set<PathFragment> blocked) {
    PathFragment target = resolveLink(name, links);
    if (invalidPath(target) || target.getPathString().length() > MAX_PATH_LENGTH
        || name.startsWith(target)) {
      return false;
    }
    for (PathFragment forbidden : blocked) {
      if (target.startsWith(forbidden) || forbidden.startsWith(target)) {
        return false;
      }
    }
    return declaredTargets.contains(target);
  }

  private static PathFragment resolveLink(
      PathFragment name, Map<PathFragment, PathFragment> links) {
    PathFragment path = name;
    Set<PathFragment> visited = new HashSet<>();
    for (int i = 0; i <= links.size(); i++) {
      PathFragment prefix = path;
      while (!prefix.isEmpty()) {
        PathFragment raw = links.get(prefix);
        if (raw != null) {
          if (!visited.add(prefix)) {
            return null;
          }
          path = prefix.getParentDirectory().getRelative(raw).getRelative(path.relativeTo(prefix));
          if (invalidPath(path) || path.getPathString().length() > MAX_PATH_LENGTH) {
            return null;
          }
          break;
        }
        prefix = prefix.getParentDirectory();
      }
      if (prefix.isEmpty()) {
        return path;
      }
    }
    return null;
  }

  static boolean hasLinkCycle(Map<PathFragment, PathFragment> links) {
    if (links.isEmpty()) {
      return false;
    }
    List<PathFragment> names = new ArrayList<>(links.keySet());
    names.sort(PathFragment.HIERARCHICAL_COMPARATOR);
    int leafBase = 1;
    while (leafBase < names.size()) {
      leafBase <<= 1;
    }
    int[] indegree = new int[leafBase * 2];
    List<List<Integer>> edges = new ArrayList<>(indegree.length);
    for (int i = 0; i < indegree.length; i++) {
      edges.add(new ArrayList<>());
    }
    // Segment nodes share descendant edges instead of materializing every link in a subtree.
    for (int i = 1; i < leafBase; i++) {
      addCycleEdge(edges, indegree, i, i * 2);
      addCycleEdge(edges, indegree, i, i * 2 + 1);
    }
    for (int i = 0; i < names.size(); i++) {
      PathFragment name = names.get(i);
      PathFragment target = name.getParentDirectory().getRelative(links.get(name));
      int source = leafBase + i;
      for (PathFragment prefix = target; prefix != null && !prefix.isEmpty();
          prefix = prefix.getParentDirectory()) {
        int ancestor = Collections.binarySearch(
            names, prefix, PathFragment.HIERARCHICAL_COMPARATOR);
        if (ancestor >= 0) {
          addCycleEdge(edges, indegree, source, leafBase + ancestor);
        }
      }
      int exact = Collections.binarySearch(
          names, target, PathFragment.HIERARCHICAL_COMPARATOR);
      int first = exact >= 0 ? exact + 1 : -exact - 1;
      int lower = first;
      int upper = names.size();
      while (lower < upper) {
        int middle = (lower + upper) >>> 1;
        if (names.get(middle).startsWith(target)) {
          lower = middle + 1;
        } else {
          upper = middle;
        }
      }
      for (int left = leafBase + first, right = leafBase + lower; left < right;
          left >>>= 1, right >>>= 1) {
        if ((left & 1) != 0) {
          addCycleEdge(edges, indegree, source, left++);
        }
        if ((right & 1) != 0) {
          addCycleEdge(edges, indegree, source, --right);
        }
      }
    }
    ArrayDeque<Integer> ready = new ArrayDeque<>();
    for (int node = 1; node < indegree.length; node++) {
      if (indegree[node] == 0) {
        ready.add(node);
      }
    }
    int visited = 0;
    while (!ready.isEmpty()) {
      int node = ready.removeFirst();
      visited++;
      for (int next : edges.get(node)) {
        if (--indegree[next] == 0) {
          ready.addLast(next);
        }
      }
    }
    return visited != indegree.length - 1;
  }

  private static void addCycleEdge(
      List<List<Integer>> edges, int[] indegree, int from, int to) {
    edges.get(from).add(to);
    indegree[to]++;
  }

  private static boolean matchesTool(
      PathFragment name, ActionInput input, Path source, Map<PathFragment, Path> files,
      Map<PathFragment, PathFragment> links, Map<VirtualActionInput, byte[]> virtuals,
      Tool tool, Path root, Path trustedRepoContentsRoot) throws IOException {
    if (tool.kind() == Kind.EMPTY) {
      return input == VirtualActionInput.EMPTY_MARKER && files.containsKey(name) && source == null
          && !links.containsKey(name) && virtuals.get(input) != null
          && virtuals.get(input).length == 0
          && tool.digest() != null
          && tool.digest().equals(ByteString.copyFrom(sha256(new byte[0])));
    }
    if (input instanceof VirtualActionInput || invalidPath(input.getExecPath())
        || invalidPath(tool.source()) || !input.getExecPath().equals(tool.source())) {
      return false;
    }
    // processInputFiles records links only in getSymlinks(), not in getFiles().
    if (links.containsKey(name) && !files.containsKey(name)) {
      source = root.getRelative(tool.source());
    }
    if (source == null || source.getFileSystem() != root.getFileSystem()
        || !source.equals(root.getRelative(tool.source()))) {
      return false;
    }
    if (tool.kind() == Kind.FILE) {
      return files.containsKey(name) && !links.containsKey(name) && !input.isSymlink()
          && DarwinCloneWorkerTools.isVerifiedToolFileSource(
              root, tool.source(), trustedRepoContentsRoot);
    }
    if (files.containsKey(name) || !links.containsKey(name) || !physicalDirectory(source.getParentDirectory())
        || !source.isSymbolicLink() || !links.get(name).equals(source.readSymbolicLink())) {
      return false;
    }
    if (tool.kind() == Kind.LINK) {
      return links.get(name).equals(tool.link());
    }
    return tool.kind() == Kind.DIR_LINK && tool.digest() != null
        && tool.digest().equals(ByteString.copyFrom(
            sha256(links.get(name).getPathString().getBytes(StandardCharsets.UTF_8))));
  }

  private static byte[] sha256(byte[] bytes) throws IOException {
    try {
      return MessageDigest.getInstance("SHA-256").digest(bytes);
    } catch (NoSuchAlgorithmException e) {
      throw new IOException("SHA-256 unavailable", e);
    }
  }

  private static Optional<List<String>> expandRequestArguments(
      List<String> arguments, Map<PathFragment, Path> files,
      Map<PathFragment, ActionInput> mapped, Set<PathFragment> toolPaths,
      Set<PathFragment> expected, Map<VirtualActionInput, byte[]> virtuals,
      Map<PathFragment, ByteString> regularDigests, Map<PathFragment, Path> regularFiles, Path root,
      Map<PathFragment, byte[]> capturedFlags, boolean rejectNestedFlags)
      throws IOException, InterruptedException {
    Set<PathFragment> consumed = new HashSet<>();
    Set<PathFragment> visiting = new HashSet<>();
    int[] budget = {MAX_FLAG_BYTES, MAX_FLAG_LINES};
    List<String> expanded = new ArrayList<>();
    for (String arg : arguments) {
      if (arg == null || !expandFlag(arg, files, mapped, toolPaths, expected, virtuals,
          regularDigests, regularFiles, root, capturedFlags, rejectNestedFlags,
          consumed, visiting, budget,
          expanded, 0)) {
        return Optional.empty();
      }
    }
    return consumed.equals(expected) ? Optional.of(List.copyOf(expanded)) : Optional.empty();
  }

  private static boolean expandFlag(
      String arg, Map<PathFragment, Path> files, Map<PathFragment, ActionInput> mapped,
      Set<PathFragment> toolPaths, Set<PathFragment> expected,
      Map<VirtualActionInput, byte[]> virtuals, Map<PathFragment, ByteString> regularDigests,
      Map<PathFragment, Path> regularFiles, Path root, Map<PathFragment, byte[]> capturedFlags,
      boolean rejectNestedFlags,
      Set<PathFragment> consumed,
      Set<PathFragment> visiting, int[] budget, List<String> expanded, int depth)
      throws IOException, InterruptedException {
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted expanding clone-private flag files");
    }
    if (arg.length() > MAX_FLAG_BYTES) {
      return false;
    }
    if (rejectNestedFlags && (arg.startsWith("--flagfile") || arg.startsWith("-flagfile")
        || arg.startsWith("@@") || (arg.startsWith("@") && arg.contains("//")))) {
      return false;
    }
    boolean moduleValue = !expanded.isEmpty()
        && (expanded.getLast().equals("--helpers-module")
            || expanded.getLast().equals("--jsx-import-source"));
    boolean sourceRootValue = !expanded.isEmpty() && expanded.getLast().equals("--source-root");
    if (rejectNestedFlags && arg.startsWith("@")
        && (depth > 0 || moduleValue || sourceRootValue)) {
      return false;
    }
    if (!arg.startsWith("@") || arg.startsWith("@@") || arg.matches("^@.*//.*")
        || moduleValue || sourceRootValue) {
      expanded.add(arg);
      return true;
    }
    PathFragment name = PathFragment.create(arg.substring(1));
    ActionInput input = mapped.get(name);
    Path source = input instanceof VirtualActionInput ? files.get(name) : regularFiles.get(name);
    if (depth >= MAX_EXPANSION_DEPTH || invalidPath(name)
        || name.getPathString().length() > MAX_PATH_LENGTH || source == null
        || toolPaths.contains(name) || input == null || !visiting.add(name)) {
      return false;
    }
    try {
      boolean captured = input instanceof VirtualActionInput && capturedFlags != null;
      if (rejectNestedFlags && !captured) {
        return false;
      }
      if (captured && !capturedFlags.containsKey(name)) {
        return false;
      }
      if (!captured && (!physicalDirectory(source.getParentDirectory())
          || !source.equals(source.resolveSymbolicLinks())
          || !source.isFile(Symlinks.NOFOLLOW))) {
        return false;
      }
      byte[] bytes = captured
          ? capturedFlags.get(name)
          : readFlagNofollow(source, budget[0] + 1);
      if (bytes.length > budget[0]) {
        return false;
      }
      budget[0] -= bytes.length;
      byte[] actualDigest = sha256(bytes);
      if (input instanceof VirtualActionInput virtual) {
        if (!expected.contains(name) || !Arrays.equals(actualDigest, virtuals.get(virtual))) {
          return false;
        }
        consumed.add(name);
      } else {
        // The same detached metadata digest must authenticate expansion and private staging.
        if (expected.contains(name) || invalidPath(input.getExecPath())
            || !root.getRelative(input.getExecPath()).equals(files.get(name))
            || !physicalDirectory(source.getParentDirectory())
            || !source.equals(source.resolveSymbolicLinks())
            || !source.isFile(Symlinks.NOFOLLOW)
            || !ByteString.copyFrom(actualDigest).equals(regularDigests.get(name))) {
          return false;
        }
      }
      try (BufferedReader reader = new BufferedReader(
          new StringReader(new String(bytes, StandardCharsets.UTF_8)))) {
        String line;
        while ((line = reader.readLine()) != null) {
          if (--budget[1] < 0 || !expandFlag(line, files, mapped, toolPaths, expected,
              virtuals, regularDigests, regularFiles, root, capturedFlags, rejectNestedFlags,
              consumed, visiting, budget,
              expanded, depth + 1)) {
            return false;
          }
        }
      }
      return true;
    } finally {
      visiting.remove(name);
    }
  }

  static byte[] readFlagNofollow(Path source, int limit) throws IOException {
    if (!(source.getFileSystem() instanceof UnixFileSystem)) {
      // In-memory filesystems used by selection tests cannot provide descriptor-relative opens.
      try (var stream = source.getInputStream()) {
        return stream.readNBytes(limit);
      }
    }
    return readFlagNofollowNative(source.getPathString(), limit);
  }

  private static native byte[] readFlagNofollowNative(String source, int limit) throws IOException;

  /** An immutable snapshot of sources and metadata digests, not proof that host bytes are stable. */
  public static final class EligibleInputs {
    private final SandboxInputs inputs;
    private final ImmutableMap<PathFragment, ByteString> digests;
    private final ImmutableMap<PathFragment, WorkspaceSource> workspaceSources;
    private final ImmutableMap<PathFragment, ByteString> linkDigests;

    private EligibleInputs(
        ImmutableMap<PathFragment, Path> files, ImmutableMap<PathFragment, ByteString> digests,
        ImmutableMap<PathFragment, WorkspaceSource> workspaceSources) {
      this(files, digests, workspaceSources, Map.of(), ImmutableMap.of());
    }

    private EligibleInputs(
        ImmutableMap<PathFragment, Path> files, ImmutableMap<PathFragment, ByteString> digests,
        ImmutableMap<PathFragment, WorkspaceSource> workspaceSources,
        Map<PathFragment, PathFragment> links,
        ImmutableMap<PathFragment, ByteString> linkDigests) {
      this.inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.copyOf(links));
      this.digests = digests;
      this.workspaceSources = workspaceSources;
      this.linkDigests = linkDigests;
    }

    private EligibleInputs withLinks(
        Map<PathFragment, PathFragment> links,
        ImmutableMap<PathFragment, ByteString> linkDigests) {
      return new EligibleInputs(ImmutableMap.copyOf(inputs.getFiles()), digests, workspaceSources,
          links, linkDigests);
    }

    public SandboxInputs inputs() {
      return inputs;
    }

    public ImmutableMap<PathFragment, WorkspaceSource> workspaceSources() {
      return workspaceSources;
    }

    /** Returns fresh byte arrays, indexed by exactly the destinations in {@link #inputs()}. */
    public Map<PathFragment, byte[]> copyDigestsForStager() {
      ImmutableMap.Builder<PathFragment, byte[]> copy = ImmutableMap.builder();
      digests.forEach((path, digest) -> copy.put(path, digest.toByteArray()));
      return copy.buildOrThrow();
    }

    /** Returns detached trusted Bazel symlink digests keyed by ordinary link destination. */
    public Map<PathFragment, byte[]> copyLinkDigestsForRequest() {
      ImmutableMap.Builder<PathFragment, byte[]> copy = ImmutableMap.builder();
      linkDigests.forEach((path, digest) -> copy.put(path, digest.toByteArray()));
      return copy.buildOrThrow();
    }
  }

  /**
   * Checks one already-expanded input mapping against its matching SandboxInputs. No filesystem
   * contents are hashed here: the trusted stager must hash the private clones before publication.
   * Missing metadata or unsupported input types are ineligible; metadata I/O failures and Skyframe
   * restarts propagate.
   */
  public static Optional<EligibleInputs> select(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot)
      throws IOException, InterruptedException, MissingDepExecException {
    return select(inputMapping, sandboxInputs, metadata, hostExecRoot,
        /* allowWorkspaceAliases= */ false, /* allowMaterializedRemote= */ false,
        /* sparseTypecheck= */ false);
  }

  private static Optional<EligibleInputs> select(
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs sandboxInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      boolean allowWorkspaceAliases,
      boolean allowMaterializedRemote,
      boolean sparseTypecheck)
      throws IOException, InterruptedException, MissingDepExecException {
    if (inputMapping == null || sandboxInputs == null || metadata == null || hostExecRoot == null) {
      return Optional.empty();
    }
    // SandboxInputs does not itself freeze its backing maps. Never retain caller-owned maps.
    Map<PathFragment, ActionInput> mapped = new HashMap<>(inputMapping);
    Map<PathFragment, Path> files = new HashMap<>(sandboxInputs.getFiles());
    if (hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || !physicalDirectory(hostExecRoot)
        || !sandboxInputs.getSymlinks().isEmpty()
        || !sandboxInputs.getVirtualInputDigests().isEmpty()
        || mapped.containsKey(null)
        || mapped.containsValue(null)
        || files.containsKey(null)
        || files.containsValue(null)
        || !mapped.keySet().equals(files.keySet())) {
      return Optional.empty();
    }

    ImmutableMap.Builder<PathFragment, ByteString> digests = ImmutableMap.builder();
    Map<PathFragment, WorkspaceSource> workspaceSources = new HashMap<>();
    Map<PathFragment, Path> stagedFiles = new HashMap<>(files);
    Map<Path, WorkspaceSource.CaptureGroup> sharedAliases = new HashMap<>();
    Set<Path> physicalAliases = new HashSet<>();
    Set<Path> checkedParents = new HashSet<>();
    Set<Path> workspaceParents = new HashSet<>();
    for (Map.Entry<PathFragment, ActionInput> entry : mapped.entrySet()) {
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted checking clone-private worker inputs");
      }
      PathFragment destination = entry.getKey();
      ActionInput input = entry.getValue();
      if (invalidPath(destination)
          || input == null
          || input instanceof VirtualActionInput
          || input.isSymlink()
          || invalidPath(input.getExecPath())) {
        return Optional.empty();
      }
      Path source = files.get(destination);
      if (source == null || source.getFileSystem() != hostExecRoot.getFileSystem()
          || !source.equals(hostExecRoot.getRelative(input.getExecPath()))) {
        return Optional.empty();
      }
      boolean workspaceAlias = false;
      if (allowWorkspaceAliases && input instanceof SourceArtifact artifact
          && !artifact.getRoot().isExternal()
          && artifact.getRootRelativePath().equals(input.getExecPath())) {
        Path workspaceRoot = artifact.getRoot().getRoot().asPath();
        Path alias = hostExecRoot.getChild(input.getExecPath().getSegment(0));
        WorkspaceSource.CaptureGroup group = sharedAliases.get(alias);
        if (group == null && !physicalAliases.contains(alias)) {
          try {
            group = WorkspaceSource.CaptureGroup.capture(
                hostExecRoot, workspaceRoot, input.getExecPath());
            sharedAliases.put(alias, group);
          } catch (IOException e) {
            // A physical execroot source does not need a workspace alias.
            physicalAliases.add(alias);
          }
        }
        if (group != null) {
          if (!group.workspaceRoot().equals(workspaceRoot)) {
            return Optional.empty();
          }
          WorkspaceSource workspace;
          try {
            workspace = sparseTypecheck
                ? group.declareSourceForStaging(input.getExecPath(), artifact.getPath())
                : group.captureSource(input.getExecPath(), artifact.getPath());
          } catch (IOException e) {
            return Optional.empty();
          }
          workspaceSources.put(destination, workspace);
          stagedFiles.put(destination, workspace.physical());
          if (!sparseTypecheck) {
            workspaceParents.add(workspace.physical().getParentDirectory());
          }
          workspaceAlias = true;
        }
      }
      if (!workspaceAlias) {
        Path parent = source.getParentDirectory();
        // A physical parent and a nofollow regular leaf need no second full-path resolution.
        // Recheck every cached parent after the metadata lookups below.
        if (!sparseTypecheck
            && ((!checkedParents.contains(parent) && !physicalDirectory(parent))
                || !source.isFile(Symlinks.NOFOLLOW))) {
          return Optional.empty();
        }
        if (!sparseTypecheck) {
          checkedParents.add(parent);
        }
      }
      FileArtifactValue value = metadata.getInputMetadataChecked(input);
      if (value == null
          || value.getType() != FileStateType.REGULAR_FILE
          || value instanceof FileArtifactValue.ConstantMetadataValue
          || (value.isRemote() && !allowMaterializedRemote)
          || value.getResolvedPath() != null
          || value.isInMemoryOutput()) {
        return Optional.empty();
      }
      byte[] digest = value.getDigest();
      if (digest == null || digest.length != 32) {
        return Optional.empty();
      }
      digests.put(destination, ByteString.copyFrom(digest));
    }
    // The cache is only a request-local admission shortcut, never a staging proof.
    for (Path parent : checkedParents) {
      if (!physicalDirectory(parent)) {
        return Optional.empty();
      }
    }
    // A parent changed during a metadata lookup must not be admitted, even though the native
    // root-pinned clone and WorkspaceSource.verify independently reject it during staging.
    for (Path parent : workspaceParents) {
      if (!physicalDirectory(parent)) {
        return Optional.empty();
      }
    }
    for (WorkspaceSource.CaptureGroup group : sharedAliases.values()) {
      try {
        group.verify();
      } catch (IOException e) {
        return Optional.empty();
      }
    }
    return Optional.of(new EligibleInputs(
        ImmutableMap.copyOf(stagedFiles), digests.buildOrThrow(),
        ImmutableMap.copyOf(workspaceSources)));
  }

  private static boolean invalidPath(PathFragment path) {
    return path == null || path.isEmpty() || path.isAbsolute() || path.containsUplevelReferences();
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }
}
