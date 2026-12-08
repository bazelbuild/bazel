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

import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;

import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedSet;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;

/** Identifies declared tools at their exact sandbox input locations without staging them. */
final class DarwinDeclaredToolInputs {
  private DarwinDeclaredToolInputs() {}

  private static final int MAX_PREPARED_RUNFILES = 16;
  private static final int MAX_PARTIAL_INPUTS = 131072;
  private static final int MAX_PARTIAL_HOLES = 256;
  // Only metadata-derived data is shared. Never cache filesystem resolution or staged input state.
  private static final Map<IdentityKey, FutureTask<Optional<PreparedRunfiles>>> PREPARED =
      new LinkedHashMap<>(MAX_PREPARED_RUNFILES, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(
            Map.Entry<IdentityKey, FutureTask<Optional<PreparedRunfiles>>> entry) {
          return size() > MAX_PREPARED_RUNFILES;
        }
      };

  private record IdentityKey(RunfilesArtifactValue value, boolean allowHoles) {
    @Override
    public boolean equals(Object other) {
      return other instanceof IdentityKey key
          && value == key.value
          && allowHoles == key.allowHoles;
    }

    @Override
    public int hashCode() {
      return 31 * System.identityHashCode(value) + Boolean.hashCode(allowHoles);
    }
  }

  private record PreparedRunfiles(
      Map<PathFragment, ActionInput> expected,
      Map<ActionInput, FileArtifactValue> members,
      byte[] digest) {}

  record PartialSelection(
      String contentKey,
      ImmutableSortedSet<PathFragment> eligibleMappedPaths,
      ImmutableSortedSet<PathFragment> excludedMappedPaths,
      ImmutableSortedSet<PathFragment> aliasedMappedPaths,
      Map<PathFragment, PathFragment> symlinkTargets) {}

  record MappedPartialSelection(
      PartialSelection selection, SortedMap<PathFragment, Path> mappedPaths) {}

  private record LinkCandidate(Path source, PathFragment text) {}

  private record Root(ActionInput tool, PathFragment path, PreparedRunfiles prepared) {}

  private static Optional<PreparedRunfiles> prepare(
      RunfilesArtifactValue value, boolean allowHoles) {
    IdentityKey key = new IdentityKey(value, allowHoles);
    FutureTask<Optional<PreparedRunfiles>> task;
    synchronized (PREPARED) {
      task =
          PREPARED.computeIfAbsent(
              key, unused -> new FutureTask<>(() -> prepareUncached(value, allowHoles)));
    }
    task.run(); // Exactly one caller prepares this value, outside the global cache lock.
    try {
      return task.get();
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return Optional.empty();
    } catch (ExecutionException e) {
      synchronized (PREPARED) {
        PREPARED.remove(key, task);
      }
      if (e.getCause() instanceof RuntimeException failure) {
        throw failure;
      }
      if (e.getCause() instanceof Error failure) {
        throw failure;
      }
      throw new IllegalStateException(e.getCause());
    }
  }

  private static Optional<PreparedRunfiles> prepareUncached(
      RunfilesArtifactValue value, boolean allowHoles) {
    byte[] digest = value.getMetadata().getDigest();
    if (digest == null || digest.length == 0 || (!allowHoles && !safeRunfiles(value))) {
      return Optional.empty();
    }
    if (allowHoles) {
      int count = 0;
      for (Artifact unused : value.getAllArtifacts()) {
        if (++count > MAX_PARTIAL_INPUTS) {
          return Optional.empty();
        }
      }
    }
    Map<PathFragment, ActionInput> expected = new HashMap<>();
    if (!addExpectedRunfiles(
        value, expected, allowHoles ? MAX_PARTIAL_INPUTS : Integer.MAX_VALUE)) {
      return Optional.empty();
    }
    Map<ActionInput, FileArtifactValue> members = allowHoles ? new HashMap<>() : Map.of();
    if (allowHoles) {
      value.forEachFile(members::put);
      value.forEachTree(
          (tree, metadata) -> {
            if (metadata != null) {
              members.putAll(metadata.getChildValues());
            }
          });
    }
    return Optional.of(
        new PreparedRunfiles(
            Map.copyOf(expected), Map.copyOf(members), Arrays.copyOf(digest, digest.length)));
  }

  /**
   * A bounded, metadata-bound candidate inventory, not a cache hit or permission to stage files.
   * Consumers must stage and verify eligible bytes and stage holes through the ordinary sandbox
   * path. Unlike {@link #versionKey}, a runfiles or direct source symlink does not invalidate
   * regular peers. Only links to an exactly mapped, privately verified file can be staged.
   */
  static Optional<PartialSelection> partialSelection(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot)
      throws IOException {
    return selectPartial(spawn, inputMapping, metadataProvider, execRoot, null);
  }

  /** Returns the exact mapped tool inventory from the same current provenance walk. */
  static Optional<MappedPartialSelection> partialSelectionWithMappedPaths(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot)
      throws IOException {
    SortedMap<PathFragment, Path> mapped = new TreeMap<>(HIERARCHICAL_COMPARATOR);
    return selectPartial(spawn, inputMapping, metadataProvider, execRoot, mapped)
        .map(
            selection ->
                new MappedPartialSelection(selection, Collections.unmodifiableSortedMap(mapped)));
  }

  private static Optional<PartialSelection> selectPartial(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot,
      SortedMap<PathFragment, Path> mapped)
      throws IOException {
    ImmutableSortedSet.Builder<PathFragment> eligible =
        ImmutableSortedSet.orderedBy(HIERARCHICAL_COMPARATOR);
    ImmutableSortedSet.Builder<PathFragment> excluded =
        ImmutableSortedSet.orderedBy(HIERARCHICAL_COMPARATOR);
    ImmutableSortedSet.Builder<PathFragment> aliased =
        ImmutableSortedSet.orderedBy(HIERARCHICAL_COMPARATOR);
    Map<PathFragment, PathFragment> links = new LinkedHashMap<>();
    Optional<String> key =
        key(
            spawn,
            inputMapping,
            metadataProvider,
            execRoot,
            true,
            eligible,
            excluded,
            aliased,
            links,
            mapped);
    return key.map(
        k -> new PartialSelection(k, eligible.build(), excluded.build(), aliased.build(), Map.copyOf(links)));
  }

  /**
   * Selects only entries present in the spawn's expanded input mapping. Like {@code
   * ExpandedSpawnLogContext}, a tree child inherits its parent's tool status and entries under a
   * declared runfiles tree are tools. Path mapping of the runfiles root mirrors SpawnInputExpander.
   * The returned keys are sandbox-relative, while the values are source paths in the host execroot.
   * Implicit empty runfiles have a null source, just as in SandboxInputs.
   */
  static SortedMap<PathFragment, Path> mappedPaths(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot) {
    ImmutableSet<? extends ActionInput> tools = spawn.getToolFiles().toSet();
    List<PathFragment> runfilesRoots = new ArrayList<>();
    for (ActionInput tool : tools) {
      if (tool instanceof Artifact artifact && artifact.isRunfilesTree()) {
        RunfilesArtifactValue value = metadataProvider.getRunfilesMetadata(tool);
        if (value != null) {
          runfilesRoots.add(mappedRunfilesRoot(spawn, value.getRunfilesTree().getExecPath()));
        }
      }
    }
    return selectPaths(tools, runfilesRoots, inputMapping, execRoot);
  }

  private static SortedMap<PathFragment, Path> selectPaths(
      ImmutableSet<? extends ActionInput> tools,
      List<PathFragment> runfilesRoots,
      SortedMap<PathFragment, ActionInput> inputMapping,
      Path execRoot) {
    SortedMap<PathFragment, Path> result = new TreeMap<>(HIERARCHICAL_COMPARATOR);
    for (Map.Entry<PathFragment, ActionInput> entry : inputMapping.entrySet()) {
      ActionInput input = entry.getValue();
      PathFragment mappedPath = entry.getKey();
      if (tools.contains(input)
          || (input instanceof TreeFileArtifact child && tools.contains(child.getParent()))
          || runfilesRoots.stream().anyMatch(mappedPath::startsWith)) {
        result.put(
            mappedPath,
            input instanceof VirtualActionInput.EmptyActionInput
                ? null
                : execRoot.getRelative(input.getExecPath()));
      }
    }
    return Collections.unmodifiableSortedMap(result);
  }

  /**
   * Returns a deterministic version key, or empty if any declared tool cannot be identified by
   * content metadata. Runfiles members use the tree's composite digest and validated mapping;
   * directly declared tools use individual digests. Metadata-only runfiles preparation is cached
   * by object identity; each call still validates the exact mapping, file modes, and source
   * parents. The key is not a validation of source files or a safe-to-publish signal: callers must
   * independently verify staged bytes and prevent concurrent source modifications. Do not use it
   * to bypass normal sandbox input validation. Filesystems without reliable mode information
   * return no key.
   *
   * <p>Even when only sandboxed actions and their descendants are considered adversarial, reusing
   * parent resolution across actions requires proof that the sandbox denies writes to every host
   * parent and to any writable hardlink alias of its inputs. This helper does not assume such a
   * guarantee for any sandbox mode.
   */
  static Optional<String> versionKey(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot)
      throws IOException {
    return key(spawn, inputMapping, metadataProvider, execRoot, false, null, null, null, null, null);
  }

  private static Optional<String> key(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      InputMetadataProvider metadataProvider,
      Path execRoot,
      boolean partial,
      ImmutableSortedSet.Builder<PathFragment> eligible,
      ImmutableSortedSet.Builder<PathFragment> excluded,
      ImmutableSortedSet.Builder<PathFragment> aliased,
      Map<PathFragment, PathFragment> links,
      SortedMap<PathFragment, Path> mapped)
      throws IOException {
    ImmutableSet<? extends ActionInput> tools = spawn.getToolFiles().toSet();
    if (tools.isEmpty() || (partial && inputMapping.size() > MAX_PARTIAL_INPUTS)) {
      return Optional.empty();
    }
    Fingerprint fingerprint = new Fingerprint();
    fingerprint.addString(
        partial ? "darwin-declared-tools-partial-v1" : "darwin-declared-tools-v3");
    fingerprint.addString(execRoot.getFileSystem().getDigestFunction().toString());
    Set<ActionInput> represented = new HashSet<>();
    Map<TreeArtifact, Set<TreeFileArtifact>> expectedTrees = new HashMap<>();
    Map<TreeArtifact, Set<TreeFileArtifact>> seenTrees = new HashMap<>();
    List<Root> roots = new ArrayList<>();
    for (ActionInput tool : tools) {
      if (tool instanceof Artifact artifact && artifact.isFileset()) {
        return Optional.empty();
      }
      if (tool instanceof Artifact artifact && artifact.isRunfilesTree()) {
        RunfilesArtifactValue value = metadataProvider.getRunfilesMetadata(tool);
        if (value == null) {
          return Optional.empty();
        }
        Optional<PreparedRunfiles> prepared = prepare(value, partial);
        if (prepared.isEmpty()) {
          return Optional.empty();
        }
        roots.add(
            new Root(
                tool,
                mappedRunfilesRoot(spawn, value.getRunfilesTree().getExecPath()),
                prepared.get()));
      } else if (tool instanceof TreeArtifact tree) {
        TreeArtifactValue metadata = metadataProvider.getTreeMetadata(tree);
        if (metadata == null
            || metadata.getArchivedArtifact() != null
            || metadata.getChildren().isEmpty()) {
          return Optional.empty();
        }
        for (Map.Entry<TreeFileArtifact, FileArtifactValue> child :
            metadata.getChildValues().entrySet()) {
          if (child.getKey().isConstantMetadata() || !contentFile(child.getValue())) {
            return Optional.empty();
          }
        }
        expectedTrees.put(tree, new HashSet<>(metadata.getChildren()));
      }
    }
    roots.sort(Comparator.comparing(Root::path, HIERARCHICAL_COMPARATOR));
    for (int i = 0; i < roots.size(); i++) {
      for (int j = i + 1; j < roots.size(); j++) {
        if (roots.get(i).path().startsWith(roots.get(j).path())
            || roots.get(j).path().startsWith(roots.get(i).path())) {
          return Optional.empty();
        }
      }
    }
    if (partial && !completeRunfilesMapping(roots, inputMapping, tools)) {
      return Optional.empty();
    }
    fingerprint.addInt(roots.size());
    for (Root root : roots) {
      fingerprint.addPath(root.path());
      fingerprint.addBytes(root.prepared().digest());
    }
    Map<Root, Integer> seenRunfiles = new IdentityHashMap<>();
    Set<String> foldedPaths = partial ? new HashSet<>() : null;
    Set<String> foldedParents = partial ? new HashSet<>() : null;
    if (partial) {
      // Also reject collisions against non-tools, which can otherwise shadow selected tools.
      for (PathFragment name : inputMapping.keySet()) {
        if (name.isEmpty()
            || name.isAbsolute()
            || name.containsUplevelReferences()
            || !uniqueFoldedPath(name, foldedPaths, foldedParents)) {
          return Optional.empty();
        }
      }
    }

    int count = 0;
    int holes = 0;
    Map<PathFragment, LinkCandidate> candidates = new LinkedHashMap<>();
    Map<PathFragment, PathFragment> fileSources = new HashMap<>();
    byte[] emptyDigest =
        execRoot
            .getFileSystem()
            .getDigestFunction()
            .getHashFunction()
            .hashBytes(new byte[0])
            .asBytes();
    for (Map.Entry<PathFragment, ActionInput> entry : inputMapping.entrySet()) {
      PathFragment mappedPath = entry.getKey();
      ActionInput input = entry.getValue();
      Root root = enclosingRoot(roots, mappedPath);
      if (root == null
          && !tools.contains(input)
          && !(input instanceof TreeFileArtifact child && tools.contains(child.getParent()))) {
        continue;
      }
      if (mappedPath.isAbsolute()
          || mappedPath.containsUplevelReferences()
          || (!(input instanceof VirtualActionInput)
              && (input.getExecPath().isAbsolute()
                  || input.getExecPath().containsUplevelReferences()))) {
        return Optional.empty();
      }
      count++;
      if (partial && count > MAX_PARTIAL_INPUTS) {
        return Optional.empty();
      }
      if (input instanceof Artifact artifact
          && (artifact.isFileset()
              || (artifact.isConstantMetadata() && (!partial || root == null)))) {
        return Optional.empty();
      }
      if ((!partial && (input.isDirectory() || input.isSymlink()))
          || (partial && root == null && input.isDirectory())) {
        return Optional.empty();
      }
      if (input instanceof VirtualActionInput
          && (input != VirtualActionInput.EMPTY_MARKER || root == null)) {
        return Optional.empty();
      }
      if (root != null && !matchesRunfileMember(root, mappedPath, input, tools, partial)) {
        return Optional.empty();
      }
      if (root != null) {
        // A root is represented only when every provenance-backed member is mapped.
        seenRunfiles.merge(root, 1, Integer::sum);
        if (!partial
            && (tools.contains(input)
                || (input instanceof TreeFileArtifact child && tools.contains(child.getParent())))) {
          return Optional.empty();
        }
      }
      if (tools.contains(input)) {
        represented.add(input);
      }
      if (input instanceof TreeFileArtifact child && tools.contains(child.getParent())) {
        Set<TreeFileArtifact> expected = expectedTrees.get(child.getParent());
        if (expected == null
            || !expected.contains(child)
            || !seenTrees
                .computeIfAbsent(child.getParent(), unused -> new HashSet<>())
                .add(child)) {
          return Optional.empty();
        }
      }
      fingerprint.addPath(mappedPath);
      if (input == VirtualActionInput.EMPTY_MARKER) {
        if (mapped != null) {
          mapped.put(mappedPath, null);
        }
        fingerprint.addString("implicit-empty-runfile");
        fingerprint.addBytes(emptyDigest);
        if (partial) {
          eligible.add(mappedPath);
        }
        continue;
      }
      Path source = execRoot.getRelative(input.getExecPath());
      if (mapped != null) {
        mapped.put(mappedPath, source);
      }
      Path parent = source.getParentDirectory();
      // A parent link can retarget between two entries within this acquisition.
      Path resolvedParent = parent.resolveSymbolicLinks();
      fingerprint.addString(resolvedParent.getPathString());
      FileStatus status = source.statIfFound(Symlinks.NOFOLLOW);
      if (status == null || (!partial && !status.isFile())) {
        return Optional.empty();
      }
      int mode = status.getPermissions();
      if (mode < 0 && (!partial || status.isFile())) {
        return Optional.empty();
      }
      fingerprint.addInt(mode);
      if (root != null) {
        // The composite digest binds member content; the status additionally binds its mode.
        fingerprint.addString("runfile");
        if (partial) {
          ActionInput member = root.prepared().expected().get(mappedPath.relativeTo(root.path()));
          FileArtifactValue memberMetadata = root.prepared().members().get(member);
          if (!input.equals(member) && status.isFile()) {
            FileArtifactValue directMetadata = metadataProvider.getInputMetadata(input);
            if (!contentFile(memberMetadata)
                || !contentFile(directMetadata)
                || memberMetadata.getSize() != directMetadata.getSize()
                || !Arrays.equals(memberMetadata.getDigest(), directMetadata.getDigest())) {
              return Optional.empty();
            }
            aliased.add(mappedPath);
          }
          if (status.isFile()
              && !input.isSymlink()
              && !input.isDirectory()
              && !(input instanceof Artifact artifact && artifact.isConstantMetadata())
              && contentFile(memberMetadata)) {
            fingerprint.addString("eligible");
            eligible.add(mappedPath);
            fileSources.put(mappedPath, source.asFragment());
          } else if (status.isSymbolicLink()) {
            PathFragment text = privateLinkText(source);
            fingerprint.addString("runfile-symlink");
            fingerprint.addString(source.getPathString());
            fingerprint.addLong(status.getNodeId());
            fingerprint.addString(text.getPathString());
            candidates.put(mappedPath, new LinkCandidate(source, text));
          } else {
            if (++holes > MAX_PARTIAL_HOLES) {
              return Optional.empty();
            }
            fingerprint.addString("hole");
            fingerprint.addString(source.getPathString());
            fingerprint.addString(status.isSymbolicLink() ? "symlink" : "unsupported");
            fingerprint.addLong(status.getNodeId());
            if (status.isSymbolicLink()) {
              fingerprint.addString(source.readSymbolicLinkUnchecked().getPathString());
            }
            excluded.add(mappedPath);
          }
        }
        continue;
      }
      if (partial && status.isSymbolicLink()) {
        fingerprint.addString("direct-symlink");
        fingerprint.addPath(input.getExecPath());
        fingerprint.addString(source.getPathString());
        fingerprint.addLong(status.getNodeId());
        PathFragment text = privateLinkText(source);
        fingerprint.addString(text.getPathString());
        candidates.put(mappedPath, new LinkCandidate(source, text));
        continue;
      }
      if (!status.isFile() || input.isSymlink()) {
        return Optional.empty();
      }
      FileArtifactValue metadata = metadataProvider.getInputMetadata(input);
      if (!contentFile(metadata)
          || (input instanceof Artifact artifact && artifact.isConstantMetadata())) {
        return Optional.empty();
      }
      fingerprint.addPath(input.getExecPath());
      fingerprint.addString(source.getPathString());
      fingerprint.addBytes(metadata.getDigest());
      fingerprint.addLong(metadata.getSize());
      if (partial) {
        eligible.add(mappedPath);
        fileSources.put(mappedPath, source.asFragment());
      }
    }
    if (partial) {
      for (var candidate : candidates.entrySet()) {
        PathFragment name = candidate.getKey();
        LinkCandidate link = candidate.getValue();
        PathFragment target = privateTarget(name, link, fileSources, execRoot);
        if (target == null) {
          if (++holes > MAX_PARTIAL_HOLES) {
            return Optional.empty();
          }
          fingerprint.addString("symlink-hole");
          excluded.add(name);
        } else {
          fingerprint.addString("private-symlink");
          fingerprint.addPath(target);
          eligible.add(name);
          links.put(name, target);
        }
      }
    }
    for (Root root : roots) {
      if (seenRunfiles.getOrDefault(root, 0) != root.prepared().expected().size()) {
        return Optional.empty();
      }
      represented.add(root.tool());
    }
    for (Map.Entry<TreeArtifact, Set<TreeFileArtifact>> tree : expectedTrees.entrySet()) {
      if (!tree.getValue().equals(seenTrees.get(tree.getKey()))) {
        return Optional.empty();
      }
      represented.add(tree.getKey());
    }
    if (!represented.containsAll(tools)) {
      return Optional.empty();
    }
    fingerprint.addInt(count);
    if (partial && count == holes) {
      return Optional.empty();
    }
    return Optional.of(fingerprint.hexDigestAndReset());
  }

  /** Refuses link text whose native resolution would differ from PathFragment's spelling. */
  private static PathFragment privateLinkText(Path source) throws IOException {
    if (!(source.getFileSystem() instanceof UnixFileSystem)) {
      return source.readSymbolicLinkUnchecked();
    }
    String raw;
    try {
      raw = DarwinCloneFiles.readlink(source.getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot read declared tool link: " + source, e);
    }
    return canonicalPrivateLinkText(raw)
        .orElseThrow(() -> new IOException("Unsafe or changed declared tool link: " + source));
  }

  static Optional<PathFragment> canonicalPrivateLinkText(String raw) {
    if (raw == null) {
      return Optional.empty();
    }
    PathFragment text = PathFragment.create(raw);
    // Normalizing a/../b before resolving a can silently change the link's destination.
    if (!raw.equals(text.getPathString())) {
      return Optional.empty();
    }
    return Optional.of(text);
  }

  /** Returns a relative link into the private version, never into the host execroot. */
  private static PathFragment privateTarget(
      PathFragment name,
      LinkCandidate link,
      Map<PathFragment, PathFragment> files,
      Path execRoot) {
    PathFragment text = link.text();
    PathFragment hostTarget = link.source().getParentDirectory().asFragment().getRelative(text);
    if (!hostTarget.startsWith(execRoot.asFragment())) {
      return null;
    }
    PathFragment chosen = null;
    if (!text.isAbsolute()) {
      PathFragment mappedTarget = name.getParentDirectory().getRelative(text);
      if (!mappedTarget.containsUplevelReferences()
          && hostTarget.equals(files.get(mappedTarget))) {
        chosen = mappedTarget;
      }
    } else {
      PathFragment sameName = hostTarget.relativeTo(execRoot.asFragment());
      if (hostTarget.equals(files.get(sameName))) {
        chosen = sameName;
      } else {
        for (var file : files.entrySet()) {
          if (hostTarget.equals(file.getValue())) {
            if (chosen != null) {
              return null;
            }
            chosen = file.getKey();
          }
        }
      }
    }
    if (chosen == null) {
      return null;
    }
    try {
      PathFragment physicalSource = link.source().resolveSymbolicLinks().asFragment();
      PathFragment physicalReferent =
          execRoot.getFileSystem().getPath(files.get(chosen)).resolveSymbolicLinks().asFragment();
      if (!physicalSource.equals(physicalReferent)) {
        return null;
      }
    } catch (IOException e) {
      return null;
    }
    if (!text.isAbsolute()) {
      return text;
    }
    PathFragment parent = name.getParentDirectory();
    int common = 0;
    while (common < parent.segmentCount()
        && common < chosen.segmentCount()
        && parent.getSegment(common).equals(chosen.getSegment(common))) {
      common++;
    }
    StringBuilder relative = new StringBuilder();
    for (int i = common; i < parent.segmentCount(); i++) {
      relative.append("../");
    }
    for (int i = common; i < chosen.segmentCount(); i++) {
      relative.append(chosen.getSegment(i));
      if (i + 1 < chosen.segmentCount()) {
        relative.append('/');
      }
    }
    return PathFragment.create(relative.toString());
  }

  private static boolean uniqueFoldedPath(
      PathFragment path, Set<String> foldedPaths, Set<String> foldedParents) {
    String name = path.getPathString();
    // APFS Unicode folding is not Java's Unicode folding; fall back rather than guessing.
    for (int i = 0; i < name.length(); i++) {
      if (name.charAt(i) > 127) {
        return false;
      }
    }
    String folded = name.toLowerCase(Locale.ROOT);
    if (foldedPaths.contains(folded) || foldedParents.contains(folded)) {
      return false;
    }
    for (int end = folded.indexOf('/'); end >= 0; end = folded.indexOf('/', end + 1)) {
      String parent = folded.substring(0, end);
      if (foldedPaths.contains(parent)) {
        return false;
      }
      foldedParents.add(parent);
    }
    foldedPaths.add(folded);
    return true;
  }

  private static Root enclosingRoot(List<Root> roots, PathFragment path) {
    for (Root root : roots) {
      if (path.startsWith(root.path())) {
        return root;
      }
    }
    return null;
  }

  private static boolean completeRunfilesMapping(
      List<Root> roots,
      SortedMap<PathFragment, ActionInput> inputMapping,
      ImmutableSet<? extends ActionInput> tools) {
    Map<Root, Integer> seen = new IdentityHashMap<>();
    for (var entry : inputMapping.entrySet()) {
      Root root = enclosingRoot(roots, entry.getKey());
      if (root == null) {
        continue;
      }
      ActionInput input = entry.getValue();
      if (!matchesRunfileMember(root, entry.getKey(), input, tools, true)) {
        return false;
      }
      seen.merge(root, 1, Integer::sum);
    }
    for (Root root : roots) {
      if (seen.getOrDefault(root, 0) != root.prepared().expected().size()) {
        return false;
      }
    }
    return true;
  }

  private static boolean matchesRunfileMember(
      Root root,
      PathFragment mappedPath,
      ActionInput input,
      ImmutableSet<? extends ActionInput> tools,
      boolean partial) {
    ActionInput expected = root.prepared().expected().get(mappedPath.relativeTo(root.path()));
    return input.equals(expected)
        || (partial
            && input instanceof Artifact
            && expected instanceof Artifact
            && tools.contains(input)
            && input.getExecPath().equals(expected.getExecPath()));
  }

  static boolean addExpectedRunfiles(
      RunfilesArtifactValue value, Map<PathFragment, ActionInput> expected, int maxExpanded) {
    Map<Artifact, TreeArtifactValue> trees = new HashMap<>();
    Set<Artifact> files = new HashSet<>();
    value.forEachFile((artifact, metadata) -> files.add(artifact));
    value.forEachTree((artifact, metadata) -> trees.put(artifact, metadata));
    for (Map.Entry<PathFragment, Artifact> entry :
        value.getRunfilesTree().getMapping().entrySet()) {
      PathFragment mapped = entry.getKey();
      Artifact artifact = entry.getValue();
      if (expected.size() >= maxExpanded
          || mapped.isAbsolute()
          || mapped.containsUplevelReferences()) {
        return false;
      }
      if (artifact == null) {
        if (expected.putIfAbsent(mapped, VirtualActionInput.EMPTY_MARKER) != null) {
          return false;
        }
      } else if (artifact.isFileset() || artifact.isRunfilesTree()) {
        return false;
      } else if (artifact.isTreeArtifact()) {
        TreeArtifactValue tree = trees.get(artifact);
        if (tree == null || tree.getArchivedArtifact() != null) {
          return false;
        }
        if (tree.getChildren().isEmpty()) {
          if (expected.putIfAbsent(mapped, artifact) != null) {
            return false;
          }
        } else {
          if (tree.getChildren().size() > maxExpanded - expected.size()) {
            return false;
          }
          for (TreeFileArtifact child : tree.getChildren()) {
            PathFragment childPath = mapped.getRelative(child.getParentRelativePath());
            if (childPath.isAbsolute()
                || childPath.containsUplevelReferences()
                || expected.putIfAbsent(childPath, child) != null) {
              return false;
            }
          }
        }
      } else if (!files.contains(artifact)
          || expected.putIfAbsent(mapped, artifact) != null) {
        return false;
      }
    }
    return true;
  }

  private static boolean contentFile(FileArtifactValue metadata) {
    return metadata != null
        && metadata.getType() == FileStateType.REGULAR_FILE
        && !(metadata instanceof FileArtifactValue.ConstantMetadataValue)
        && !metadata.isRemote()
        && metadata.getResolvedPath() == null
        && metadata.getDigest() != null
        && metadata.getDigest().length > 0;
  }

  private static boolean safeRunfiles(RunfilesArtifactValue value) {
    for (Artifact member : value.getAllArtifacts()) {
      if (member.isConstantMetadata() || member.isFileset()) {
        return false;
      }
    }
    boolean[] safe = {true};
    value.forEachFile((file, metadata) -> safe[0] &= contentFile(metadata));
    value.forEachTree(
        (tree, metadata) -> {
          if (metadata == null) {
            safe[0] = false;
            return;
          }
          for (Map.Entry<TreeFileArtifact, FileArtifactValue> child :
              metadata.getChildValues().entrySet()) {
            safe[0] &= !child.getKey().isConstantMetadata() && contentFile(child.getValue());
          }
        });
    return safe[0];
  }

  private static PathFragment mappedRunfilesRoot(Spawn spawn, PathFragment root) {
    if (spawn.getPathMapper().isNoop()) {
      return root;
    }
    String name = root.getBaseName();
    if (!name.endsWith(".runfiles")) {
      return root;
    }
    PathFragment executable =
        root.replaceName(name.substring(0, name.length() - ".runfiles".length()));
    return spawn.getPathMapper().map(executable).replaceName(name);
  }
}
