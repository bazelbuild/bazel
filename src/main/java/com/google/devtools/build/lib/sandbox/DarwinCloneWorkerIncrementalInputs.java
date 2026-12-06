// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.sandbox;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputs.WorkspaceSource;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.unix.UnixMode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import javax.annotation.Nullable;

/** Default-off input preparation only; never routes a worker or publishes a staged tree. */
public final class DarwinCloneWorkerIncrementalInputs {
  private DarwinCloneWorkerIncrementalInputs() {}

  private record Stamp(long dev, long ino, long mode, long mtime, long ctime, long size,
                       long nlink) {}

  private record Entry(Path source, Stamp stamp, String digest, Stamp privateStamp) {}

  private record LinkEntry(String text, Stamp privateStamp) {}

  private record CheckedTree(
      Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Map<String, Stamp> directories) {}

  private record WorkspaceParent(Path alias, Path parent) {}

  /** Opaque proof produced only by a checked full stage, bound to that stage's directory inode. */
  public static final class Manifest {
    private final Path workerRoot;
    private final Stamp stageIdentity;
    private final ImmutableMap<PathFragment, Entry> entries;
    private final ImmutableMap<PathFragment, LinkEntry> links;
    private final ImmutableMap<String, Stamp> directories;
    private final boolean trustedDigests;
    private final ImmutableMap<PathFragment, WorkspaceSource> workspaceSources;
    private final boolean sparseSubset;

    private Manifest(Path workerRoot, Stamp stageIdentity, Map<PathFragment, Entry> entries) {
      this(workerRoot, stageIdentity, entries, Map.of(), false, Map.of());
    }

    private Manifest(
        Path workerRoot, Stamp stageIdentity, Map<PathFragment, Entry> entries,
        Map<String, Stamp> directories, boolean trustedDigests) {
      this(workerRoot, stageIdentity, entries, directories, trustedDigests, Map.of());
    }

    private Manifest(
        Path workerRoot, Stamp stageIdentity, Map<PathFragment, Entry> entries,
        Map<String, Stamp> directories, boolean trustedDigests,
        Map<PathFragment, WorkspaceSource> workspaceSources) {
      this(workerRoot, stageIdentity, entries, Map.of(), directories, trustedDigests,
          workspaceSources);
    }

    private Manifest(
        Path workerRoot, Stamp stageIdentity, Map<PathFragment, Entry> entries,
        Map<PathFragment, LinkEntry> links, Map<String, Stamp> directories,
        boolean trustedDigests, Map<PathFragment, WorkspaceSource> workspaceSources) {
      this(workerRoot, stageIdentity, entries, links, directories, trustedDigests,
          workspaceSources, false);
    }

    private Manifest(
        Path workerRoot, Stamp stageIdentity, Map<PathFragment, Entry> entries,
        Map<PathFragment, LinkEntry> links, Map<String, Stamp> directories,
        boolean trustedDigests, Map<PathFragment, WorkspaceSource> workspaceSources,
        boolean sparseSubset) {
      this.workerRoot = workerRoot;
      this.stageIdentity = stageIdentity;
      this.entries = ImmutableMap.copyOf(entries);
      this.links = ImmutableMap.copyOf(links);
      this.directories = ImmutableMap.copyOf(directories);
      this.trustedDigests = trustedDigests;
      this.workspaceSources = ImmutableMap.copyOf(workspaceSources);
      this.sparseSubset = sparseSubset;
    }
  }

  public record PreparedStage(Path stagedInputs, Manifest manifest) {}

  /** Publishes only the checked stage while the caller owns a stopped worker and its input root. */
  public static void publishPrepared(
      boolean enabled, Path workerBase, Path workerRoot, Manifest previous,
      PreparedStage prepared) throws IOException {
    requireEnabled(enabled);
    Objects.requireNonNull(prepared);
    Manifest next = Objects.requireNonNull(prepared.manifest());
    Path active = workerRoot.getChild("inputs");
    if (!workerRoot.equals(next.workerRoot)
        || !workerBase.equals(prepared.stagedInputs().getParentDirectory())
        || !sameIdentity(next.stageIdentity, stamp(prepared.stagedInputs()))
        || (previous != null && (!workerRoot.equals(previous.workerRoot)
            || !sameIdentity(previous.stageIdentity, stamp(active))))) {
      throw new IOException("Prepared worker input manifest does not match swap roots");
    }
    DarwinCloneWorkerInputSwap.publish(workerBase, workerRoot, prepared.stagedInputs());
    if (!sameIdentity(next.stageIdentity, stamp(active))) {
      // A failed postcondition is never permission to resume or reuse this worker.
      throw new IOException("Published worker inputs do not match prepared manifest");
    }
  }

  /**
   * Capture source stamps before full staging, then authenticate the private bytes against the
   * stamped host bytes. The caller must exchange this exact stage into workerRoot/inputs before
   * using its manifest. A bare stageForLiveWorker result has no reusable provenance.
   */
  public static PreparedStage stageFullWithManifest(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    Map<PathFragment, Path> files = declaredFiles(inputs, workerBase, workerRoot);
    Map<PathFragment, Entry> before = stampFiles(files);
    Path stage = DarwinCloneWorkerInputs.stageForLiveWorker(
        workerBase, workerRoot, hostExecRoot, immutableInputs(files));
    try {
      checkSources(before);
      checkTree(stage, before);
      checkSources(before);
      return new PreparedStage(
          stage, new Manifest(workerRoot, stamp(stage), bindPrivateStamps(stage, before)));
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      dispose(workerBase, stage, e);
      throw e;
    }
  }

  /**
   * Stages an incremental replacement; does not publish, route, fork, or touch outputs. The caller
   * must exclusively own the worker base, deny worker access to staging siblings, and keep host
   * sources stable. After a response, stop and verify the exact worker and its target cohort,
   * stage inputs, then stop/verify that same cohort again before a separate exchange and resume;
   * deny forks and descendants throughout. The active private tree must not be mutable during or
   * between these stops. The caller owns and must dispose the returned stage on abandonment.
   * Output confinement, response quiescence, and safe output promotion are separate prerequisites;
   * this API does not enable persistent workers. There is no stamp-only fast path: unchanged files
   * are hashed and checked against authenticated private bytes before their APFS snapshot is reused.
   */
  public static PreparedStage stageIncrementally(
      boolean enabled,
      Path workerBase,
      Path workerRoot,
      Path hostExecRoot,
      Manifest previous,
      SandboxInputs inputs)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    if (previous == null || !previous.workerRoot.equals(workerRoot)) {
      throw new IOException("Missing full-stage input provenance");
    }
    Map<PathFragment, Path> files = declaredFiles(inputs, workerBase, workerRoot);
    Path active = workerRoot.getChild("inputs");
    if (!sameIdentity(previous.stageIdentity, stamp(active))) {
      throw new IOException("Published inputs do not match the full-stage manifest");
    }
    checkTree(active, previous.entries, true);
    Map<PathFragment, Entry> current = stampFiles(files);
    Map<PathFragment, Path> changed = new HashMap<>();
    for (var entry : current.entrySet()) {
      Entry old = previous.entries.get(entry.getKey());
      Entry next = entry.getValue();
      if (old == null
          || !Objects.equals(old.source, next.source)
          || !Objects.equals(old.stamp, next.stamp)
          || !old.digest.equals(next.digest)) {
        changed.put(entry.getKey(), next.source);
      }
    }
    checkSources(current);
    Path stage = DarwinCloneWorkerInputs.stageSnapshotOfPrivateInputs(true, workerBase, workerRoot);
    Path donor = null;
    try {
      checkTree(active, previous.entries, true);
      checkTree(stage, previous.entries);
      if (!sameIdentity(previous.stageIdentity, stamp(active))) {
        throw new IOException("Published inputs changed during snapshot");
      }
      if (!changed.isEmpty()) {
        donor = DarwinCloneWorkerInputs.stageForLiveWorker(
            workerBase, workerRoot, hostExecRoot, immutableInputs(changed));
        Map<PathFragment, Entry> replacements = new HashMap<>();
        for (PathFragment name : changed.keySet()) {
          replacements.put(name, current.get(name));
        }
        checkSources(replacements);
        checkTree(donor, replacements);
      }
      for (PathFragment name : previous.entries.keySet()) {
        if (!current.containsKey(name) || changed.containsKey(name)) {
          deleteNofollow(stage, name);
        }
      }
      pruneEmptyDirectories(stage);
      for (PathFragment name : changed.keySet()) {
        createParents(stage, name);
        moveNofollow(workerBase, donor, stage, name);
      }
      checkTree(stage, current);
      checkTree(active, previous.entries, true);
      checkSources(current);
      if (!sameIdentity(previous.stageIdentity, stamp(active))) {
        throw new IOException("Published inputs changed during incremental stage");
      }
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted staging incremental worker inputs");
      }
      if (donor != null) {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, donor);
        donor = null;
      }
      return new PreparedStage(
          stage, new Manifest(workerRoot, stamp(stage), bindPrivateStamps(stage, current)));
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      dispose(workerBase, stage, e);
      if (donor != null) {
        dispose(workerBase, donor, e);
      }
      throw e;
    }
  }

  /**
   * Opt-in metadata-equivalent full stage. {@code expectedDigests} must come from trusted Bazel
   * input metadata, indexed by the exact mapped destination; it must not be derived from host
   * bytes by the worker. Every private clone is hashed against that digest before it is trusted.
   * The caller must publish this exact stage separately before using its manifest.
   *
   * <p>Reuse assumes immutable, read-only inputs: the worker must be Seatbelt-read-only with no
   * inherited writable input FDs. External same-UID mutation is NOT excluded by stamps. This API
   * does not establish quiescence, publish a manifest (publication remains separate and disabled),
   * route a worker, or enable workers.
   */
  public static PreparedStage stageFullWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests)
      throws IOException, InterruptedException {
    return stageFullWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, inputs, expectedDigests, Map.of());
  }

  public static PreparedStage stageFullWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    Map<PathFragment, PathFragment> links;
    Map<PathFragment, Path> files;
    Map<PathFragment, Entry> before;
    try (var ignored = Profiler.instance().profile("clone-private trusted input preflight")) {
      links = declaredLinks(inputs, workerRoot);
      if (!inputs.getVirtualInputDigests().isEmpty()) {
        throw new IOException("Incremental worker virtual inputs are unsupported");
      }
      files = declaredFiles(
          new SandboxInputs(inputs.getFiles(), Map.of(), Map.of()), workerBase, workerRoot);
      checkLinkTopology(files.keySet(), links);
      checkWorkspaceSources(files, workspaceSources);
      before = stampTrustedFiles(files, expectedDigests);
    }
    Path stage;
    try (var ignored = Profiler.instance().profile("clone-private trusted input clones")) {
      stage = DarwinCloneWorkerInputs.stageForTrustedWorkerWithWorkspaceSources(
          workerBase, workerRoot, hostExecRoot, immutableInputs(files), workspaceSources);
    }
    try {
      checkSourceStamps(before);
      verifyWorkspaceSources(workspaceSources);
      installLinks(stage, links);
      Map<PathFragment, LinkEntry> stagedLinks;
      Map<PathFragment, Entry> stagedFiles;
      Map<String, Stamp> stagedDirectories;
      try (var ignored = Profiler.instance().profile("clone-private trusted input bind")) {
        stagedLinks = bindLinks(stage, links);
        stagedFiles = bindPrivateStamps(stage, before);
        stagedDirectories = directoryStamps(stage);
      }
      try (var ignored = Profiler.instance().profile("clone-private trusted input check")) {
        checkTrustedTree(stage, stagedFiles, stagedLinks, stagedDirectories, true, true);
      }
      checkSourceStamps(before);
      verifyWorkspaceSources(workspaceSources);
      return new PreparedStage(stage, new Manifest(
          workerRoot, stamp(stage), stagedFiles, stagedLinks, stagedDirectories,
          true, workspaceSources));
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      dispose(workerBase, stage, e);
      throw e;
    }
  }

  /**
   * Stages only selected regular files from a complete, independently validated input mapping.
   * Logical links are intentionally absent from the physical tree: the opted-in adapter must
   * resolve them against the complete authenticated namespace and refuse unstaged reads. This
   * stage alone must not be used with workers that inspect the private filesystem directly.
   * A caller must stop and verify the same worker before publishing, then retry at most once with
   * a full stage if a declared-but-unstaged read occurs without publishing an output.
   */
  public static PreparedStage stageSubsetWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot,
      SandboxInputs declared, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources, Set<PathFragment> selected)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    Map<PathFragment, Path> files;
    try (var ignored = Profiler.instance().profile("clone-private sparse declared validation")) {
      files = validatedSubsetFiles(
          workerBase, workerRoot, declared, expectedDigests, workspaceSources, selected);
    }
    Map<PathFragment, Path> subset = new HashMap<>();
    Map<PathFragment, byte[]> digests = new HashMap<>();
    for (PathFragment name : selected) {
      subset.put(name, files.get(name));
      digests.put(name, expectedDigests.get(name));
    }
    PreparedStage staged = stageFullWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, immutableInputs(subset), digests,
        selectedWorkspaceSources(workspaceSources, selected));
    return new PreparedStage(staged.stagedInputs(), sparseSubsetManifest(staged.manifest()));
  }

  /**
   * Updates only selected regular files in the stopped worker's sparse private tree. The full
   * declared mapping is checked before reducing it to the selected files; logical links remain
   * absent. The caller must hold the same exclusive stopped-worker ownership as for
   * {@link #updateStoppedInputsWithTrustedDigests} and quarantine the worker on failure.
   */
  public static Manifest updateStoppedSubsetWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs declared, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources, Set<PathFragment> selected)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    Map<PathFragment, Path> files;
    try (var ignored = Profiler.instance().profile("clone-private sparse declared validation")) {
      files = validatedSubsetFiles(
          workerBase, workerRoot, declared, expectedDigests, workspaceSources, selected);
    }
    if (previous == null || !previous.trustedDigests || !previous.sparseSubset
        || !previous.links.isEmpty()) {
      throw new IOException("Missing trusted sparse stopped-worker input provenance");
    }
    Map<PathFragment, Path> subset = new HashMap<>();
    Map<PathFragment, byte[]> digests = new HashMap<>();
    for (PathFragment name : selected) {
      subset.put(name, files.get(name));
      digests.put(name, expectedDigests.get(name));
    }
    Manifest updated = updateStoppedInputsWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, previous, immutableInputs(subset), digests,
        selectedWorkspaceSources(workspaceSources, selected));
    return sparseSubsetManifest(updated);
  }

  private static Manifest sparseSubsetManifest(Manifest manifest) {
    return new Manifest(
        manifest.workerRoot, manifest.stageIdentity, manifest.entries, manifest.links,
        manifest.directories, manifest.trustedDigests, manifest.workspaceSources, true);
  }

  private static Map<PathFragment, Path> validatedSubsetFiles(
      Path workerBase, Path workerRoot, SandboxInputs declared,
      Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources, Set<PathFragment> selected)
      throws IOException {
    if (declared == null || !declared.getVirtualInputDigests().isEmpty()
        || selected == null || workspaceSources == null) {
      throw new IOException("Missing trusted subset input mapping");
    }
    // Validate every declared name and link topology here; the full-stage/stopped-update callee
    // checks selected source leaves and their nofollow parents immediately before using them.
    Map<PathFragment, Path> files = declaredFiles(
        new SandboxInputs(declared.getFiles(), Map.of(), Map.of()), workerBase, workerRoot,
        Set.of());
    Map<PathFragment, PathFragment> links = declaredLinks(declared, workerRoot);
    checkLinkTopology(files.keySet(), links);
    for (var link : links.entrySet()) {
      PathFragment target = link.getKey().getParentDirectory().getRelative(link.getValue());
      if (target.isEmpty() || target.isAbsolute() || target.containsUplevelReferences()) {
        throw new IOException("Escaping logical worker input link: " + link.getKey());
      }
    }
    if (expectedDigests == null || !expectedDigests.keySet().equals(files.keySet())
        || !files.keySet().containsAll(selected)
        || !files.keySet().containsAll(workspaceSources.keySet())) {
      throw new IOException("Subset differs from the validated regular input mapping");
    }
    return files;
  }

  /**
   * While the exact no-fork worker is stopped, replace a link-bearing input tree. Stable mapped
   * file paths and link text permit only regular-file moves; topology changes require a full
   * authenticated stage and directory swap. The caller must quarantine the worker on failure.
   * Unchanged files require the exact private nofollow stamps bound by an authenticated stage;
   * changed clones are hashed both before and after the move. File-only updates retain their
   * existing incremental path.
   */
  public static Manifest updateStoppedInputsWithTrustedDigestsAndLinks(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    if (previous == null || !previous.trustedDigests || !workerRoot.equals(previous.workerRoot)
        || !workerRoot.equals(workerBase.getChild("worker"))) {
      throw new IOException("Missing trusted stopped-worker input provenance");
    }
    Map<PathFragment, PathFragment> links = declaredLinks(inputs, workerRoot);
    if (previous.links.isEmpty() && links.isEmpty()) {
      return updateStoppedInputsWithTrustedDigests(
          enabled, workerBase, workerRoot, hostExecRoot, previous, inputs, expectedDigests,
          workspaceSources);
    }
    if (!inputs.getVirtualInputDigests().isEmpty()) {
      throw new IOException("Incremental worker virtual inputs are unsupported");
    }
    Map<PathFragment, Path> files;
    try (var ignored = Profiler.instance().profile("clone-private same-links declared paths")) {
      files = declaredFiles(
          new SandboxInputs(inputs.getFiles(), Map.of(), Map.of()), workerBase, workerRoot);
    }
    checkLinkTopology(files.keySet(), links);
    if (previous.entries.keySet().equals(files.keySet())
        && sameLinkText(previous.links, links)) {
      return updateStoppedSameLinks(
          workerBase, workerRoot, hostExecRoot, previous, files, expectedDigests,
          workspaceSources);
    }
    Path active = workerRoot.getChild("inputs");
    if (!sameIdentity(previous.stageIdentity, stamp(active))) {
      throw new IOException("Published inputs do not match the trusted manifest");
    }
    checkTrustedTree(active, previous.entries, previous.links, previous.directories, true, true);
    PreparedStage prepared = stageFullWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, inputs, expectedDigests, workspaceSources);
    boolean publicationAttempted = false;
    try {
      checkTrustedTree(active, previous.entries, previous.links, previous.directories, true, true);
      checkTrustedTree(prepared.stagedInputs(), prepared.manifest.entries,
          prepared.manifest.links, prepared.manifest.directories, true, true);
      verifyWorkspaceSources(workspaceSources);
      checkSourceStamps(prepared.manifest.entries);
      interrupted();
      publicationAttempted = true;
      publishPrepared(enabled, workerBase, workerRoot, previous, prepared);
      checkTrustedTree(active, prepared.manifest.entries, prepared.manifest.links,
          prepared.manifest.directories, true, true);
      DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, prepared.stagedInputs());
      return new Manifest(workerRoot, stamp(active), prepared.manifest.entries,
          prepared.manifest.links, directoryStamps(active), true, workspaceSources);
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      if (!publicationAttempted) {
        dispose(workerBase, prepared.stagedInputs(), failure);
      }
      // After an attempted swap, the stage may hold the former active tree. Retain it on failure.
      throw failure;
    }
  }

  private static boolean sameLinkText(
      Map<PathFragment, LinkEntry> previous, Map<PathFragment, PathFragment> links) {
    if (!previous.keySet().equals(links.keySet())) {
      return false;
    }
    for (var item : links.entrySet()) {
      if (!previous.get(item.getKey()).text.equals(item.getValue().getPathString())) {
        return false;
      }
    }
    return true;
  }

  private static Manifest updateStoppedSameLinks(
      Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      Map<PathFragment, Path> files, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException, InterruptedException {
    checkWorkspaceSources(files, workspaceSources);
    Map<PathFragment, Entry> current;
    try (var ignored = Profiler.instance().profile("clone-private same-links source stamping")) {
      current = stampTrustedFiles(files, expectedDigests);
    }
    Path active = workerRoot.getChild("inputs");
    Stamp activeIdentity = stamp(active);
    if (!sameIdentity(previous.stageIdentity, activeIdentity)) {
      throw new IOException("Published inputs do not match the trusted manifest");
    }
    Map<PathFragment, Path> changed = new HashMap<>();
    Map<PathFragment, Entry> result = new HashMap<>(current);
    for (var item : current.entrySet()) {
      Entry old = previous.entries.get(item.getKey());
      Entry next = item.getValue();
      if (!old.source.equals(next.source) || !old.stamp.equals(next.stamp)
          || !old.digest.equals(next.digest)
          || !sameWorkspaceSource(previous.workspaceSources.get(item.getKey()),
              workspaceSources.get(item.getKey()))) {
        changed.put(item.getKey(), next.source);
      } else {
        result.put(item.getKey(), old);
      }
    }
    try (var ignored =
        Profiler.instance().profile("clone-private same-links source stamps initial")) {
      checkSourceStamps(current);
    }
    if (changed.isEmpty()) {
      // No entry moves: the checked private stamps and link closure remain bound to this root.
      try (var ignored = Profiler.instance().profile("clone-private same-links old tree initial")) {
        checkStoppedSameLinksSnapshot(active, activeIdentity, previous);
      }
      verifyWorkspaceSources(workspaceSources);
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed during stopped reuse");
      }
      interrupted();
      return previous.workspaceSources.equals(workspaceSources)
          ? previous
          : new Manifest(
              workerRoot, previous.stageIdentity, previous.entries, previous.links,
              previous.directories, true, workspaceSources);
    }
    Path donor = null;
    try {
      if (!changed.isEmpty()) {
        try (var ignored = Profiler.instance().profile("clone-private same-links changed donor")) {
          donor = DarwinCloneWorkerInputs.stageForTrustedWorkerWithWorkspaceSources(
              workerBase, workerRoot, hostExecRoot, immutableInputs(changed),
              selectedWorkspaceSources(workspaceSources, changed.keySet()));
          Map<PathFragment, Entry> replacements = new HashMap<>();
          for (PathFragment name : changed.keySet()) {
            replacements.put(name, current.get(name));
          }
          checkSourceStamps(replacements);
          checkTrustedTree(donor, replacements, Map.of(), false, true);
        }
      }
      // No link or mapped-file path may change here, so no parent is pruned or traversed via a
      // link. Native moves remain restricted to single-link regular files and nofollow parents.
      try (var ignored = Profiler.instance().profile("clone-private same-links old tree pre-move")) {
        checkStoppedSameLinksSnapshot(active, activeIdentity, previous);
      }
      try (var ignored =
          Profiler.instance().profile("clone-private same-links source stamps pre-move")) {
        checkSourceStamps(current);
      }
      verifyWorkspaceSources(workspaceSources);
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed before stopped exchange");
      }
      interrupted();
      for (PathFragment name : changed.keySet()) {
        deleteNofollow(active, name);
        moveIntoActiveNofollow(workerBase, workerRoot, donor, active, name);
      }
      CheckedTree checked;
      try (var ignored = Profiler.instance().profile("clone-private same-links final bind")) {
        checked = checkTrustedTreeAndBind(active, result, previous.links, changed.keySet());
      }
      for (PathFragment name : files.keySet()) {
        if (!changed.containsKey(name)
            && !previous.entries.get(name).privateStamp.equals(
                checked.entries().get(name).privateStamp)) {
          throw new IOException("Unchanged private input replaced during stopped update: " + name);
        }
      }
      try (var ignored =
          Profiler.instance().profile("clone-private same-links source stamps post-move")) {
        checkSourceStamps(current);
      }
      verifyWorkspaceSources(workspaceSources);
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed during stopped exchange");
      }
      interrupted();
      if (donor != null) {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, donor);
        donor = null;
      }
      return new Manifest(
          workerRoot, stamp(active), checked.entries(), checked.links(), checked.directories(),
          true, workspaceSources);
    } catch (IOException | InterruptedException | RuntimeException | Error failure) {
      if (donor != null) {
        dispose(workerBase, donor, failure);
      }
      throw failure;
    }
  }

  /** Verifies complete stopped-worker provenance without following private filesystem links. */
  private static void checkStoppedSameLinksSnapshot(
      Path active, Stamp activeIdentity, Manifest previous)
      throws IOException, InterruptedException {
    Map<String, Entry> files = new HashMap<>();
    Map<String, LinkEntry> links = new HashMap<>();
    Map<String, String> dirs = new HashMap<>();
    dirs.put("", "");
    for (var item : previous.entries.entrySet()) {
      if (item.getValue().privateStamp == null
          || files.putIfAbsent(item.getKey().getPathString(), item.getValue()) != null) {
        throw new IOException("Incomplete private input file provenance");
      }
    }
    for (var item : previous.links.entrySet()) {
      if (item.getValue().privateStamp == null
          || links.putIfAbsent(item.getKey().getPathString(), item.getValue()) != null) {
        throw new IOException("Incomplete private input link provenance");
      }
    }
    for (String name : files.keySet()) {
      for (PathFragment parent = PathFragment.create(name).getParentDirectory();
          !parent.isEmpty(); parent = parent.getParentDirectory()) {
        dirs.put(parent.getPathString(),
            StringEncoding.internalToPlatform(parent.getPathString()));
      }
    }
    for (String name : links.keySet()) {
      for (PathFragment parent = PathFragment.create(name).getParentDirectory();
          !parent.isEmpty(); parent = parent.getParentDirectory()) {
        dirs.put(parent.getPathString(),
            StringEncoding.internalToPlatform(parent.getPathString()));
      }
    }
    if (!Collections.disjoint(files.keySet(), links.keySet())
        || !Collections.disjoint(files.keySet(), dirs.keySet())
        || !Collections.disjoint(links.keySet(), dirs.keySet())
        || !previous.directories.keySet().equals(new HashSet<>(dirs.values()))) {
      throw new IOException("Incomplete private input tree provenance");
    }
    Map<String, DarwinCloneWorkerTreeScan.Metadata> snapshot = DarwinCloneWorkerTreeScan.scan(active);
    if (snapshot.size() != files.size() + links.size() + dirs.size()) {
      throw new IOException("Missing or unexpected private input tree entries");
    }
    record Identity(long dev, long ino) {}
    Set<Identity> identities = new HashSet<>();
    for (var item : snapshot.entrySet()) {
      String name = item.getKey();
      var metadata = item.getValue();
      Stamp now = treeScanStamp(metadata);
      if (!identities.add(new Identity(now.dev, now.ino))) {
        throw new IOException("Aliased private input tree entry: " + name);
      }
      String directory = dirs.get(name);
      if (directory != null) {
        Stamp prior = previous.directories.get(directory);
        if (prior == null || (now.mode & UnixMode.S_IFMT) != UnixMode.S_IFDIR
            || !sameIdentity(prior, now) || prior.mode != now.mode
            || prior.mtime != now.mtime || prior.size != now.size || prior.nlink != now.nlink
            || (name.isEmpty() ? !activeIdentity.equals(now) : prior.ctime != now.ctime)) {
          throw new IOException("Changed private input directory: " + name);
        }
      } else if (files.containsKey(name)) {
        if ((now.mode & UnixMode.S_IFMT) != UnixMode.S_IFREG || now.nlink != 1
            || !files.get(name).privateStamp.equals(now)) {
          throw new IOException("Unsafe or changed private input: " + name);
        }
      } else if (links.containsKey(name)) {
        LinkEntry prior = links.get(name);
        if ((now.mode & UnixMode.S_IFMT) != UnixMode.S_IFLNK || now.nlink != 1
            || !prior.privateStamp.equals(now) || !prior.text.equals(metadata.linkText())) {
          throw new IOException("Unsafe or changed private input link: " + name);
        }
      } else {
        throw new IOException("Unexpected private input tree entry: " + name);
      }
    }
    java.nio.file.Path nioRoot = active.getPathFile().toPath();
    Set<String> expectedFiles = new HashSet<>();
    Set<String> expectedLinks = new HashSet<>();
    for (String name : files.keySet()) {
      expectedFiles.add(StringEncoding.internalToPlatform(name));
    }
    for (String name : links.keySet()) {
      expectedLinks.add(StringEncoding.internalToPlatform(name));
    }
    Set<String> expectedDirs = new HashSet<>(dirs.values());
    for (PathFragment name : previous.links.keySet()) {
      checkSnapshotLinkClosure(
          nioRoot, name, expectedFiles, expectedLinks, expectedDirs, previous.links, snapshot);
    }
    interrupted();
  }

  private static Stamp treeScanStamp(DarwinCloneWorkerTreeScan.Metadata metadata) {
    return new Stamp(metadata.dev(), metadata.ino(), metadata.mode(), metadata.mtime(),
        metadata.ctime(), metadata.size(), metadata.nlink());
  }

  /**
   * Opt-in fast replacement using a trusted full-stage manifest. An unchanged file is reused
   * only when its mapped source, trusted digest, and nofollow source stamp all match; the private
   * tree must retain its identity, topology, types, links, and stamps. Changed/added clones are
   * hashed against current trusted digests. The caller owns and must separately publish/dispose
   * the returned stage under the same exclusive ownership and quiescence rules as
   * {@link #stageIncrementally}.
   */
  public static PreparedStage stageIncrementallyWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests)
      throws IOException, InterruptedException {
    return stageIncrementallyWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, previous, inputs, expectedDigests,
        /* conservativeSnapshot= */ false);
  }

  /**
   * Retains the generic pre- and post-snapshot scans in addition to trusted manifest checks.
   * Both variants require a stable, exclusively owned read-only tree; extra scans do not protect
   * against an external same-UID writer or make worker reuse safe.
   */
  public static PreparedStage stageIncrementallyWithTrustedDigestsConservative(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests)
      throws IOException, InterruptedException {
    return stageIncrementallyWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, previous, inputs, expectedDigests,
        /* conservativeSnapshot= */ true);
  }

  /**
   * Replaces only changed files in the published tree. The caller must hold exclusive ownership
   * with the exact no-fork child stopped, and kill it rather than resume after any failure.
   * Changed bytes are cloned and checked against Bazel metadata before any published entry moves.
   */
  public static Manifest updateStoppedInputsWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests)
      throws IOException, InterruptedException {
    return updateStoppedInputsWithTrustedDigests(
        enabled, workerBase, workerRoot, hostExecRoot, previous, inputs, expectedDigests, Map.of());
  }

  public static Manifest updateStoppedInputsWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    if (previous == null || !previous.trustedDigests || !previous.workerRoot.equals(workerRoot)
        || !workerRoot.equals(workerBase.getChild("worker"))) {
      throw new IOException("Missing trusted stopped-worker input provenance");
    }
    Map<PathFragment, Path> files;
    Map<PathFragment, Entry> current;
    try (var ignored = Profiler.instance().profile("clone-private stopped source preflight")) {
      files = declaredFiles(inputs, workerBase, workerRoot);
      checkWorkspaceSources(files, workspaceSources);
      current = stampTrustedFilesWithPrivateReuse(
          files, expectedDigests, previous.entries, previous.workspaceSources, workspaceSources);
    }
    Path active = workerRoot.getChild("inputs");
    Stamp activeIdentity = stamp(active);
    if (!sameIdentity(previous.stageIdentity, activeIdentity)) {
      throw new IOException("Published inputs do not match the trusted manifest");
    }
    Map<PathFragment, Path> changed = new HashMap<>();
    Map<PathFragment, Entry> changedEntries = new HashMap<>();
    Map<PathFragment, Entry> result = new HashMap<>(current);
    for (var item : current.entrySet()) {
      Entry old = previous.entries.get(item.getKey());
      Entry next = item.getValue();
      if (old == null || !old.source.equals(next.source) || !old.stamp.equals(next.stamp)
          || !old.digest.equals(next.digest)
          || !sameWorkspaceSource(previous.workspaceSources.get(item.getKey()),
              workspaceSources.get(item.getKey()))) {
        changed.put(item.getKey(), next.source);
        changedEntries.put(item.getKey(), next);
      } else {
        result.put(item.getKey(), old);
      }
    }
    checkSourceStamps(changedEntries);
    boolean samePaths = previous.entries.keySet().equals(current.keySet());
    Set<PathFragment> dropped = new HashSet<>(previous.entries.keySet());
    dropped.removeAll(current.keySet());
    Path donor = null;
    try {
      if (!changed.isEmpty()) {
        try (var ignored = Profiler.instance().profile("clone-private stopped input changed clones")) {
          donor = DarwinCloneWorkerInputs.stageForTrustedWorkerWithWorkspaceSources(
              workerBase, workerRoot, hostExecRoot, immutableInputs(changed),
              selectedWorkspaceSources(workspaceSources, changed.keySet()));
          Map<PathFragment, Entry> replacements = new HashMap<>();
          for (PathFragment name : changed.keySet()) {
            replacements.put(name, current.get(name));
          }
          checkSourceStamps(replacements);
          checkTrustedTree(donor, replacements, Map.of(), false, true);
        }
      }
      try (var ignored = Profiler.instance().profile("clone-private stopped prior tree check")) {
        if (!samePaths) {
          checkTrustedTree(active, previous.entries, previous.directories, true, false);
        } else {
          checkPriorDirectories(active, previous.directories);
          checkOldChangedLeaves(active, previous, changed.keySet());
        }
      }
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed before stopped exchange");
      }
      try (var ignored = Profiler.instance().profile("clone-private stopped input replacement")) {
        try (var deletion = Profiler.instance().profile("clone-private stopped input deletion")) {
          String[] stale = previous.entries.keySet().stream()
              .filter(name -> !current.containsKey(name) || changed.containsKey(name))
              .map(PathFragment::getPathString)
              .sorted()
              .toArray(String[]::new);
          deleteStoppedEntries(active, stale);
        }
        if (!dropped.isEmpty()) {
          try (var pruning =
              Profiler.instance().profile("clone-private stopped directory pruning")) {
            pruneStoppedEmptyDirectories(active, previous, dropped);
          }
        }
        for (PathFragment name : changed.keySet()) {
          createParents(active, name);
          moveIntoActiveNofollow(workerBase, workerRoot, donor, active, name);
        }
      }
      CheckedTree checked;
      try (var ignored = Profiler.instance().profile("clone-private stopped final bind")) {
        checked = !samePaths ? checkTrustedTreeAndBind(active, result)
            : checkTrustedTreeAndBindAfterStoppedMove(
                active, result, previous.directories, changed.keySet());
        checkSourceStamps(changedEntries);
        verifyWorkspaceSources(workspaceSources);
      }
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed during stopped exchange");
      }
      interrupted();
      if (donor != null) {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, donor);
        donor = null;
      }
      return new Manifest(
          workerRoot, stamp(active), checked.entries(), checked.directories(), true,
          workspaceSources);
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      if (donor != null) {
        dispose(workerBase, donor, e);
      }
      throw e;
    }
  }

  private static PreparedStage stageIncrementallyWithTrustedDigests(
      boolean enabled, Path workerBase, Path workerRoot, Path hostExecRoot, Manifest previous,
      SandboxInputs inputs, Map<PathFragment, byte[]> expectedDigests,
      boolean conservativeSnapshot)
      throws IOException, InterruptedException {
    requireEnabled(enabled);
    checkRoots(workerBase, workerRoot, hostExecRoot);
    if (previous == null || !previous.trustedDigests || !previous.workerRoot.equals(workerRoot)) {
      throw new IOException("Missing trusted full-stage input provenance");
    }
    Map<PathFragment, Path> files;
    Map<PathFragment, Entry> current;
    Path active = workerRoot.getChild("inputs");
    try (var ignored = Profiler.instance().profile("clone-private input source and active checks")) {
      files = declaredFiles(inputs, workerBase, workerRoot);
      current = stampTrustedFiles(files, expectedDigests);
      if (!sameIdentity(previous.stageIdentity, stamp(active))) {
        throw new IOException("Published inputs do not match the trusted manifest");
      }
      checkTrustedTree(active, previous.entries, previous.directories, true, false);
    }
    Map<PathFragment, Path> changed = new HashMap<>();
    Map<PathFragment, Entry> result = new HashMap<>(current);
    for (var item : current.entrySet()) {
      Entry old = previous.entries.get(item.getKey());
      Entry next = item.getValue();
      if (old == null || !old.source.equals(next.source) || !old.stamp.equals(next.stamp)
          || !old.digest.equals(next.digest)) {
        changed.put(item.getKey(), next.source);
      } else {
        result.put(item.getKey(), old);
      }
    }
    Path stage;
    try (var ignored = Profiler.instance().profile("clone-private input snapshot")) {
      checkSourceStamps(current);
      stage = conservativeSnapshot
          ? DarwinCloneWorkerInputs.stageSnapshotOfPrivateInputs(true, workerBase, workerRoot)
          : DarwinCloneWorkerInputs.stageSnapshotOfCheckedPrivateInputs(workerBase, workerRoot);
    }
    Path donor = null;
    try {
      try (var ignored = Profiler.instance().profile("clone-private input snapshot checks")) {
        checkTrustedTree(active, previous.entries, previous.directories, true, false);
        checkTrustedTree(stage, previous.entries, previous.directories, false, false);
        if (!sameIdentity(previous.stageIdentity, stamp(active))) {
          throw new IOException("Published inputs changed during snapshot");
        }
      }
      if (!changed.isEmpty()) {
        try (var ignored = Profiler.instance().profile("clone-private input changed clones")) {
          donor = DarwinCloneWorkerInputs.stageForLiveWorker(
              workerBase, workerRoot, hostExecRoot, immutableInputs(changed));
          Map<PathFragment, Entry> replacements = new HashMap<>();
          for (PathFragment name : changed.keySet()) {
            replacements.put(name, current.get(name));
          }
          checkSourceStamps(replacements);
          checkTrustedTree(donor, replacements, Map.of(), false, true);
        }
      }
      CheckedTree checked;
      try (var ignored = Profiler.instance().profile("clone-private input replacement and final checks")) {
        boolean dropped = false;
        for (PathFragment name : previous.entries.keySet()) {
          if (!current.containsKey(name) || changed.containsKey(name)) {
            deleteNofollow(stage, name);
            dropped |= !current.containsKey(name);
          }
        }
        if (dropped) {
          pruneEmptyDirectories(stage);
        }
        for (PathFragment name : changed.keySet()) {
          createParents(stage, name);
          moveNofollow(workerBase, donor, stage, name);
        }
        checked = checkTrustedTreeAndBind(stage, result);
        checkTrustedTree(active, previous.entries, previous.directories, true, false);
        checkSourceStamps(current);
        if (!sameIdentity(previous.stageIdentity, stamp(active))) {
          throw new IOException("Published inputs changed during incremental stage");
        }
      }
      interrupted();
      if (donor != null) {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, donor);
        donor = null;
      }
      return new PreparedStage(stage, new Manifest(
          workerRoot, stamp(stage), checked.entries(), checked.directories(), true));
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      dispose(workerBase, stage, e);
      if (donor != null) {
        dispose(workerBase, donor, e);
      }
      throw e;
    }
  }

  private static native void deleteEntry(String root, String relative)
      throws NativePosixFilesException;

  private static native void deleteEntries(String root, String[] relatives)
      throws NativePosixFilesException;

  private static native void pruneStoppedDirectories(
      String root, String[] relativeDirectories, long[] identities)
      throws NativePosixFilesException;

  private static native void moveEntry(
      String base, String donorRelative, String stageRelative, long[] rootIdentities)
      throws NativePosixFilesException;

  static void moveNofollow(Path base, Path donor, Path stage, PathFragment name) throws IOException {
    if (donor == null || stage == null || donor.equals(stage)
        || !base.equals(donor.getParentDirectory())
        || !base.equals(stage.getParentDirectory())
        || name == null || name.isEmpty() || name.isAbsolute()
        || name.containsUplevelReferences()) {
      throw new IOException("Unsafe private input move roots or path");
    }
    Stamp donorIdentity = stamp(donor);
    Stamp stageIdentity = stamp(stage);
    try {
      moveEntry(
          base.getPathString(),
          donor.relativeTo(base).getRelative(name).getPathString(),
          stage.relativeTo(base).getRelative(name).getPathString(),
          new long[] {donorIdentity.dev, donorIdentity.ino, stageIdentity.dev, stageIdentity.ino});
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot move private input without following parents: " + name, e);
    }
  }

  private static void moveIntoActiveNofollow(
      Path base, Path workerRoot, Path donor, Path active, PathFragment name) throws IOException {
    if (donor == null || !base.equals(donor.getParentDirectory())
        || !base.getChild("worker").equals(workerRoot)
        || !workerRoot.getChild("inputs").equals(active)
        || name == null || name.isEmpty() || name.isAbsolute()
        || name.containsUplevelReferences()) {
      throw new IOException("Unsafe stopped-worker input move roots or path");
    }
    Stamp donorIdentity = stamp(donor);
    Stamp workerIdentity = stamp(workerRoot);
    Stamp activeIdentity = stamp(active);
    try {
      moveEntry(
          base.getPathString(),
          donor.relativeTo(base).getRelative(name).getPathString(),
          active.relativeTo(base).getRelative(name).getPathString(),
          new long[] {
            donorIdentity.dev, donorIdentity.ino, workerIdentity.dev, workerIdentity.ino,
            activeIdentity.dev, activeIdentity.ino
          });
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot move stopped-worker input without following parents: " + name, e);
    }
    if (!sameIdentity(activeIdentity, stamp(active))) {
      throw new IOException("Published input root changed during stopped-worker move");
    }
  }

  private static void checkOldChangedLeaves(
      Path active, Manifest previous, Set<PathFragment> changed) throws IOException {
    for (PathFragment name : changed) {
      Entry old = previous.entries.get(name);
      if (old == null) {
        continue;
      }
      Path parent = active;
      StringBuilder relative = new StringBuilder();
      for (int i = 0; i < name.segmentCount() - 1; i++) {
        if (!relative.isEmpty()) {
          relative.append('/');
        }
        relative.append(name.getSegment(i));
        parent = parent.getChild(name.getSegment(i));
        Stamp prior = previous.directories.get(
            StringEncoding.internalToPlatform(relative.toString()));
        Stamp now = stamp(parent);
        if (prior == null || (now.mode & UnixMode.S_IFMT) != UnixMode.S_IFDIR
            || !sameIdentity(prior, now) || prior.mode != now.mode) {
          throw new IOException("Changed private input parent before stopped move: " + name);
        }
      }
      if (old.privateStamp == null
          || !old.privateStamp.equals(regularStamp(active.getRelative(name)))) {
        throw new IOException("Changed private input before stopped move: " + name);
      }
    }
  }

  private static void checkPriorDirectories(Path active, Map<String, Stamp> directories)
      throws IOException {
    // Check ancestors first so that no later path is reached through a substituted link.
    for (String relative : directories.keySet().stream()
        .sorted(Comparator.comparingInt(String::length)).toList()) {
      Stamp prior = directories.get(relative);
      Stamp now = stamp(relative.isEmpty() ? active
          : active.getRelative(StringEncoding.platformToInternal(relative)));
      if ((now.mode & UnixMode.S_IFMT) != UnixMode.S_IFDIR
          || !sameIdentity(prior, now) || prior.mode != now.mode
          || prior.mtime != now.mtime || prior.size != now.size || prior.nlink != now.nlink
          || (!relative.isEmpty() && prior.ctime != now.ctime)) {
        throw new IOException("Changed private input directory before stopped move: " + relative);
      }
    }
  }

  private static void deleteNofollow(Path stage, PathFragment name) throws IOException {
    try {
      deleteEntry(stage.getPathString(), name.getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot remove stale private input: " + name, e);
    }
  }

  private static void deleteStoppedEntries(Path stage, String[] names) throws IOException {
    if (names.length == 0) {
      return;
    }
    try {
      deleteEntries(stage.getPathString(), names);
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot remove stale private inputs", e);
    }
  }

  private static void dispose(Path base, Path stage, Throwable failure) {
    try {
      DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    } catch (IOException e) {
      failure.addSuppressed(e);
    }
  }

  private static void requireEnabled(boolean enabled) throws IOException {
    if (!enabled) {
      throw new IOException("Incremental live-worker inputs are disabled");
    }
  }

  private static void checkRoots(Path base, Path worker, Path host) throws IOException {
    if (OS.getCurrent() != OS.DARWIN
        || !(base.getFileSystem() instanceof UnixFileSystem)
        || base.getFileSystem() != worker.getFileSystem()
        || base.getFileSystem() != host.getFileSystem()
        || !worker.getParentDirectory().equals(base)
        || !physicalDirectory(base)
        || !physicalDirectory(worker)
        || !physicalDirectory(host)
        || !physicalDirectory(worker.getChild("inputs"))
        || base.startsWith(host)
        || host.startsWith(base)
        || !Files.getFileStore(base.getPathFile().toPath()).type().equalsIgnoreCase("apfs")) {
      throw new IOException("Unsafe incremental worker input roots");
    }
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static Map<PathFragment, Path> declaredFiles(
      SandboxInputs inputs, Path base, Path worker) throws IOException {
    return declaredFiles(inputs, base, worker, null);
  }

  private static Map<PathFragment, Path> declaredFiles(
      SandboxInputs inputs, Path base, Path worker,
      @Nullable Set<PathFragment> selected) throws IOException {
    if (inputs == null || !inputs.getSymlinks().isEmpty()
        || !inputs.getVirtualInputDigests().isEmpty()) {
      throw new IOException("Incremental worker input symlinks and virtual inputs are unsupported");
    }
    Map<PathFragment, Path> files = new HashMap<>(inputs.getFiles());
    Set<PathFragment> parents = new HashSet<>();
    Set<Path> checkedSourceParents = new HashSet<>();
    int publishedRootDepth = worker.getChild("inputs").asFragment().segmentCount();
    if (publishedRootDepth >= DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH) {
      throw new IOException("Clone-private input root exceeds native scan depth");
    }
    int entries = 1;
    long bytes = Integer.BYTES + Integer.BYTES + 7L * Long.BYTES + Integer.BYTES;
    for (var entry : files.entrySet()) {
      PathFragment name = entry.getKey();
      if (name == null || name.isEmpty() || name.isAbsolute()
          || name.containsUplevelReferences() || name.getPathString().contains("//")) {
        throw new IOException("Unsafe incremental worker input path: " + name);
      }
      if (name.segmentCount() > DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH) {
        throw new IOException("Clone-private input tree exceeds stopped scan depth");
      }
      // The native no-follow digester pins every absolute root component as well as the file.
      if (publishedRootDepth + name.segmentCount()
          >= DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH) {
        throw new IOException("Clone-private input path exceeds native digest depth");
      }
      entries++;
      bytes += Integer.BYTES + 7L * Long.BYTES + Integer.BYTES
          + name.getPathString().length();
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        if (parents.add(parent)) {
          entries++;
          bytes += Integer.BYTES + 7L * Long.BYTES + Integer.BYTES
              + parent.getPathString().length();
        }
      }
      checkTreeScanBudget(entries, bytes);
      Path source = entry.getValue();
      if (source != null
          && (source.getFileSystem() != base.getFileSystem()
              || !source.asFragment().isAbsolute()
              || source.startsWith(base)
              || source.startsWith(worker))) {
        throw new IOException("Unsafe incremental worker input source: " + source);
      }
      if (source != null && (selected == null || selected.contains(name))) {
        Path sourceParent = source.getParentDirectory();
        if (checkedSourceParents.add(sourceParent) && !physicalDirectory(sourceParent)) {
          throw new IOException("Unsafe incremental worker input source parent: " + sourceParent);
        }
        if (!source.isFile(Symlinks.NOFOLLOW)) {
          throw new IOException("Unsafe incremental worker input source: " + source);
        }
      }
    }
    for (PathFragment name : files.keySet()) {
      if (parents.contains(name)) {
        throw new IOException("Input path is also a parent: " + name);
      }
    }
    // Recheck cached parents after validating their nofollow leaves.
    for (Path sourceParent : checkedSourceParents) {
      if (!physicalDirectory(sourceParent)) {
        throw new IOException("Unsafe incremental worker input source parent: " + sourceParent);
      }
    }
    return files;
  }

  private static Map<PathFragment, PathFragment> declaredLinks(SandboxInputs inputs, Path worker)
      throws IOException {
    if (inputs == null) {
      throw new IOException("Missing incremental worker inputs");
    }
    Map<PathFragment, PathFragment> links = new HashMap<>(inputs.getSymlinks());
    int publishedRootDepth = worker.getChild("inputs").asFragment().segmentCount();
    for (var item : links.entrySet()) {
      PathFragment name = item.getKey();
      PathFragment target = item.getValue();
      if (name == null || name.isEmpty() || name.isAbsolute()
          || name.containsUplevelReferences() || name.getPathString().contains("//")
          || target == null || target.isEmpty() || target.isAbsolute()
          || target.getPathString().length() > DarwinCloneWorkerTreeScan.MAX_LINK_BYTES
          || publishedRootDepth + name.segmentCount()
              >= DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH
          || !StringEncoding.platformToInternal(
              StringEncoding.internalToPlatform(target.getPathString()))
              .equals(target.getPathString())) {
        throw new IOException("Unsafe mapped worker input link: " + name);
      }
    }
    return links;
  }

  static void checkLinkTopology(
      Set<PathFragment> files, Map<PathFragment, PathFragment> links) throws IOException {
    Set<PathFragment> leaves = new HashSet<>(files);
    for (PathFragment link : links.keySet()) {
      if (!leaves.add(link)) {
        throw new IOException("Duplicate mapped worker input: " + link);
      }
    }
    Set<PathFragment> directories = new HashSet<>();
    int entries = 1;
    long bytes = Integer.BYTES + Integer.BYTES + 7L * Long.BYTES + Integer.BYTES;
    // Internal path strings store raw filename bytes as Latin-1, matching the native scan.
    for (PathFragment leaf : leaves) {
      if (leaf.segmentCount() > DarwinCloneWorkerTreeScan.MAX_DIRECTORY_DEPTH) {
        throw new IOException("Clone-private input tree exceeds stopped scan depth");
      }
      entries++;
      bytes += Integer.BYTES + 7L * Long.BYTES + Integer.BYTES
          + leaf.getPathString().length();
      PathFragment target = links.get(leaf);
      if (target != null) {
        bytes += target.getPathString().length();
      }
      for (PathFragment parent = leaf.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        if (leaves.contains(parent)) {
          throw new IOException("Mapped input is also a parent: " + parent);
        }
        if (directories.add(parent)) {
          entries++;
          bytes += Integer.BYTES + 7L * Long.BYTES + Integer.BYTES
              + parent.getPathString().length();
        }
      }
      checkTreeScanBudget(entries, bytes);
    }
  }

  static void checkTreeScanBudget(int entries, long bytes) throws IOException {
    if (entries > DarwinCloneWorkerTreeScan.MAX_ENTRIES
        || bytes > DarwinCloneWorkerTreeScan.MAX_BYTES) {
      throw new IOException("Clone-private input tree exceeds stopped scan budget");
    }
  }

  private static void installLinks(Path stage, Map<PathFragment, PathFragment> links)
      throws IOException {
    for (var item : links.entrySet()) {
      createParents(stage, item.getKey());
      stage.getRelative(item.getKey()).createSymbolicLink(item.getValue());
    }
  }

  private static Map<PathFragment, LinkEntry> bindLinks(
      Path stage, Map<PathFragment, PathFragment> links) throws IOException {
    Map<PathFragment, LinkEntry> result = new HashMap<>();
    for (var item : links.entrySet()) {
      Path path = stage.getRelative(item.getKey());
      Stamp now = stamp(path);
      if ((now.mode & UnixMode.S_IFMT) != UnixMode.S_IFLNK
          || !StringEncoding.internalToPlatform(item.getValue().getPathString()).equals(
              Files.readSymbolicLink(path.getPathFile().toPath()).toString())) {
        throw new IOException("Changed mapped worker input link: " + item.getKey());
      }
      result.put(item.getKey(), new LinkEntry(item.getValue().getPathString(), now));
    }
    return result;
  }

  private static void checkWorkspaceSources(
      Map<PathFragment, Path> files, Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException {
    if (workspaceSources == null || !files.keySet().containsAll(workspaceSources.keySet())) {
      throw new IOException("Undeclared workspace source");
    }
    for (var item : workspaceSources.entrySet()) {
      WorkspaceSource source = item.getValue();
      if (source == null || !source.physical().equals(files.get(item.getKey()))) {
        throw new IOException("Workspace source does not match mapped input: " + item.getKey());
      }
    }
    verifyWorkspaceSources(workspaceSources);
  }

  private static void verifyWorkspaceSources(Map<PathFragment, WorkspaceSource> sources)
      throws IOException {
    Map<WorkspaceParent, WorkspaceSource> verified = new HashMap<>();
    for (WorkspaceSource source : sources.values()) {
      WorkspaceParent parent = new WorkspaceParent(source.alias(), source.physical().getParentDirectory());
      WorkspaceSource first = verified.putIfAbsent(parent, source);
      if (first == null) {
        source.verify();
      } else if (!source.workspaceRoot().equals(first.workspaceRoot())
          || !source.workspaceRoot().getRelative(source.relative()).equals(source.physical())
          || source.rootDev() != first.rootDev() || source.rootIno() != first.rootIno()
          || source.aliasDev() != first.aliasDev() || source.aliasIno() != first.aliasIno()
          || source.aliasCtime() != first.aliasCtime()) {
        throw new IOException("Inconsistent workspace source alias or physical parent");
      }
    }
  }

  private static boolean sameWorkspaceSource(WorkspaceSource old, WorkspaceSource next) {
    if (old == null || next == null) {
      return old == next;
    }
    // Bazel may recreate the execroot alias between requests. The new proof verifies its
    // current inode; reuse depends on the physical source identity and trusted digest instead.
    return old.workspaceRoot().equals(next.workspaceRoot())
        && old.relative().equals(next.relative())
        && old.physical().equals(next.physical())
        && old.alias().equals(next.alias())
        && old.rootDev() == next.rootDev()
        && old.rootIno() == next.rootIno();
  }

  private static Map<PathFragment, WorkspaceSource> selectedWorkspaceSources(
      Map<PathFragment, WorkspaceSource> sources, Set<PathFragment> selected) {
    Map<PathFragment, WorkspaceSource> result = new HashMap<>();
    for (PathFragment name : selected) {
      WorkspaceSource source = sources.get(name);
      if (source != null) {
        result.put(name, source);
      }
    }
    return result;
  }

  private static SandboxInputs immutableInputs(Map<PathFragment, Path> files) {
    return new SandboxInputs(
        Collections.unmodifiableMap(new HashMap<>(files)), ImmutableMap.of(), ImmutableMap.of());
  }

  private static Map<PathFragment, Entry> stampFiles(Map<PathFragment, Path> files)
      throws IOException, InterruptedException {
    Map<PathFragment, Entry> result = new HashMap<>();
    for (var entry : files.entrySet()) {
      interrupted();
      Path source = entry.getValue();
      if (source == null) {
        result.put(entry.getKey(), new Entry(null, null, emptyDigest(), null));
      } else {
        Stamp before = regularStamp(source);
        String digest = digest(source.getPathFile().toPath());
        if (!before.equals(regularStamp(source))) {
          throw new IOException("Input source changed during hashing: " + source);
        }
        result.put(entry.getKey(), new Entry(source, before, digest, null));
      }
    }
    return result;
  }

  private static Map<PathFragment, Entry> stampTrustedFiles(
      Map<PathFragment, Path> files, Map<PathFragment, byte[]> expectedDigests)
      throws IOException, InterruptedException {
    if (expectedDigests == null || !expectedDigests.keySet().equals(files.keySet())) {
      throw new IOException("Missing or extra trusted input digest");
    }
    Map<PathFragment, Entry> result = new HashMap<>();
    for (var item : files.entrySet()) {
      interrupted();
      Path source = item.getValue();
      byte[] expected = expectedDigests.get(item.getKey());
      if (source == null || expected == null || expected.length != 32) {
        throw new IOException("Missing physical source or SHA-256 digest: " + item.getKey());
      }
      result.put(item.getKey(), new Entry(
          source, regularStamp(source), java.util.HexFormat.of().formatHex(expected), null));
    }
    return result;
  }

  private static Map<PathFragment, Entry> stampTrustedFilesWithPrivateReuse(
      Map<PathFragment, Path> files, Map<PathFragment, byte[]> expectedDigests,
      Map<PathFragment, Entry> previous, Map<PathFragment, WorkspaceSource> previousSources,
      Map<PathFragment, WorkspaceSource> workspaceSources)
      throws IOException, InterruptedException {
    if (expectedDigests == null || !expectedDigests.keySet().equals(files.keySet())) {
      throw new IOException("Missing or extra trusted input digest");
    }
    Map<PathFragment, Entry> result = new HashMap<>();
    for (var item : files.entrySet()) {
      interrupted();
      PathFragment name = item.getKey();
      Path source = item.getValue();
      byte[] expected = expectedDigests.get(name);
      if (source == null || expected == null || expected.length != 32) {
        throw new IOException("Missing physical source or SHA-256 digest: " + name);
      }
      String digest = java.util.HexFormat.of().formatHex(expected);
      Entry old = previous.get(name);
      // The trusted digest identifies private bytes already bound to the prior manifest.
      // No source is opened for reuse; the stopped-tree scan still checks every private leaf.
      if (old != null && old.privateStamp != null && source.equals(old.source)
          && digest.equals(old.digest)
          && sameWorkspaceSource(previousSources.get(name), workspaceSources.get(name))) {
        result.put(name, old);
      } else {
        result.put(name, new Entry(source, regularStamp(source), digest, null));
      }
    }
    return result;
  }

  private static void checkSourceStamps(Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    for (Entry entry : entries.values()) {
      interrupted();
      if (!entry.stamp.equals(regularStamp(entry.source))) {
        throw new IOException("Input source changed since staging: " + entry.source);
      }
    }
  }

  private static void checkSources(Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    for (Entry entry : entries.values()) {
      interrupted();
      if (entry.source != null) {
        if (!entry.stamp.equals(regularStamp(entry.source))
            || !entry.digest.equals(digest(entry.source.getPathFile().toPath()))
            || !entry.stamp.equals(regularStamp(entry.source))) {
          throw new IOException("Input source changed since staging: " + entry.source);
        }
      }
    }
  }

  private static Stamp regularStamp(Path path) throws IOException {
    Stamp result = stamp(path);
    if ((result.mode & UnixMode.S_IFMT) != UnixMode.S_IFREG || result.nlink != 1) {
      throw new IOException("Input must be a single-link regular file: " + path);
    }
    return result;
  }

  private static Stamp stamp(Path path) throws IOException {
    Map<String, Object> values = Files.readAttributes(
        path.getPathFile().toPath(), "unix:dev,ino,mode,lastModifiedTime,ctime,size,nlink",
        LinkOption.NOFOLLOW_LINKS);
    return new Stamp(
        ((Number) values.get("dev")).longValue(),
        ((Number) values.get("ino")).longValue(),
        ((Number) values.get("mode")).longValue(),
        ((java.nio.file.attribute.FileTime) values.get("lastModifiedTime"))
            .to(java.util.concurrent.TimeUnit.NANOSECONDS),
        ((java.nio.file.attribute.FileTime) values.get("ctime")).to(java.util.concurrent.TimeUnit.NANOSECONDS),
        ((Number) values.get("size")).longValue(),
        ((Number) values.get("nlink")).longValue());
  }

  private static boolean sameIdentity(Stamp first, Stamp second) {
    return first.dev == second.dev && first.ino == second.ino;
  }

  private static String emptyDigest() {
    return java.util.HexFormat.of().formatHex(sha256().digest());
  }

  private static MessageDigest sha256() {
    try {
      return MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
  }

  private static String digest(java.nio.file.Path path) throws IOException {
    MessageDigest hash = sha256();
    try (InputStream input = Files.newInputStream(
        path, StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS)) {
      byte[] buffer = new byte[65536];
      for (int length; (length = input.read(buffer)) != -1; ) {
        hash.update(buffer, 0, length);
      }
    }
    return java.util.HexFormat.of().formatHex(hash.digest());
  }

  private static Map<PathFragment, Entry> bindPrivateStamps(
      Path stage, Map<PathFragment, Entry> entries) throws IOException {
    Map<PathFragment, Entry> bound = new HashMap<>();
    for (var item : entries.entrySet()) {
      Entry entry = item.getValue();
      bound.put(item.getKey(), new Entry(
          entry.source, entry.stamp, entry.digest, regularStamp(stage.getRelative(item.getKey()))));
    }
    return bound;
  }

  // NIO exposes decoded platform names; Bazel's PathFragments retain filename bytes.
  private static PathFragment fromNioName(String relative) {
    return PathFragment.create(StringEncoding.platformToInternal(relative));
  }

  private static Path fromNioPath(Path root, java.nio.file.Path path) {
    return root.getFileSystem().getPath(StringEncoding.platformToInternal(path.toString()));
  }

  private static void checkTree(Path root, Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    checkTree(root, entries, false);
  }

  private static void checkTree(Path root, Map<PathFragment, Entry> entries, boolean active)
      throws IOException, InterruptedException {
    Set<String> expectedFiles = new HashSet<>();
    Set<String> expectedDirs = new HashSet<>();
    for (PathFragment name : entries.keySet()) {
      expectedFiles.add(StringEncoding.internalToPlatform(name.getPathString()));
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        expectedDirs.add(StringEncoding.internalToPlatform(parent.getPathString()));
      }
    }
    Set<String> seen = new HashSet<>();
    java.nio.file.Path nioRoot = root.getPathFile().toPath();
    Files.walkFileTree(nioRoot, new SimpleFileVisitor<>() {
      @Override
      public FileVisitResult preVisitDirectory(java.nio.file.Path dir, BasicFileAttributes attrs)
          throws IOException {
        String relative = nioRoot.relativize(dir).toString();
        if (!relative.isEmpty() && (!attrs.isDirectory() || !expectedDirs.contains(relative))) {
          throw new IOException("Unexpected private input directory: " + dir);
        }
        return FileVisitResult.CONTINUE;
      }

      @Override
      public FileVisitResult visitFile(java.nio.file.Path file, BasicFileAttributes attrs)
          throws IOException {
        String relative = nioRoot.relativize(file).toString();
        Entry expected = entries.get(fromNioName(relative));
        if (!expectedFiles.contains(relative) || !attrs.isRegularFile()
            || ((Number) Files.getAttribute(file, "unix:nlink", LinkOption.NOFOLLOW_LINKS)).longValue() != 1
            || !expected.digest.equals(digest(file))
            || (expected.privateStamp != null
                && (active
                    ? !expected.privateStamp.equals(stamp(fromNioPath(root, file)))
                    : expected.privateStamp.mode
                            != ((Number) Files.getAttribute(file, "unix:mode", LinkOption.NOFOLLOW_LINKS)).longValue()
                        || expected.privateStamp.size != attrs.size()))) {
          throw new IOException("Unsafe or changed private input: " + file);
        }
        seen.add(relative);
        return FileVisitResult.CONTINUE;
      }
    });
    if (!seen.equals(expectedFiles)) {
      expectedFiles.removeAll(seen);
      throw new IOException("Missing private inputs: " + expectedFiles);
    }
    interrupted();
  }

  private static Map<String, Stamp> directoryStamps(Path root) throws IOException {
    Map<String, Stamp> dirs = new HashMap<>();
    java.nio.file.Path nioRoot = root.getPathFile().toPath();
    Files.walkFileTree(nioRoot, new SimpleFileVisitor<>() {
      @Override
      public FileVisitResult preVisitDirectory(java.nio.file.Path dir, BasicFileAttributes attrs)
          throws IOException {
        dirs.put(nioRoot.relativize(dir).toString(),
            stamp(fromNioPath(root, dir)));
        return FileVisitResult.CONTINUE;
      }
    });
    return dirs;
  }

  private static void checkTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<String, Stamp> directories,
      boolean active, boolean hashAll)
      throws IOException, InterruptedException {
    checkTrustedTree(root, entries, Map.of(), directories, active, hashAll);
  }

  private static void checkTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Map<String, Stamp> directories, boolean active, boolean hashAll)
      throws IOException, InterruptedException {
    inspectTrustedTree(root, entries, links, directories, active, hashAll, false);
  }

  private static CheckedTree checkTrustedTreeAndBind(Path root, Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    return inspectTrustedTree(root, entries, Map.of(), Map.of(), false, false, true);
  }

  private static CheckedTree checkTrustedTreeAndBindAfterStoppedMove(
      Path root, Map<PathFragment, Entry> entries, Map<String, Stamp> previousDirectories,
      Set<PathFragment> changed) throws IOException, InterruptedException {
    return inspectTrustedTree(
        root, entries, Map.of(), previousDirectories, false, false, true, changed, true);
  }

  private static CheckedTree bindStoppedTreeFromSnapshot(
      Path root, Map<PathFragment, Entry> entries, Map<String, Stamp> previousDirectories,
      Set<PathFragment> changed, Map<String, Map.Entry<PathFragment, Entry>> expectedFiles,
      Set<String> expectedDirs)
      throws IOException, InterruptedException {
    Map<PathFragment, Entry> bound = new HashMap<>();
    Map<String, Stamp> boundDirectories = new HashMap<>();
    try (var ignored = Profiler.instance().profile("clone-private stopped native scan")) {
      DarwinCloneWorkerTreeScan.visit(root, (relative, metadata) -> {
        Stamp now = new Stamp(metadata.dev(), metadata.ino(), metadata.mode(), metadata.mtime(),
            metadata.ctime(), metadata.size(), metadata.nlink());
        if (expectedDirs.contains(relative)) {
          String directory = StringEncoding.internalToPlatform(relative);
          Stamp prior = previousDirectories.get(directory);
          if ((now.mode & UnixMode.S_IFMT) != UnixMode.S_IFDIR || prior == null
              || !sameIdentity(prior, now) || prior.mode != now.mode) {
            throw new IOException("Changed private input directory: " + relative);
          }
          return boundDirectories.putIfAbsent(directory, now) == null;
        } else {
          Map.Entry<PathFragment, Entry> file = expectedFiles.get(relative);
          if (file == null) {
            throw new IOException("Unexpected private input tree entry: " + relative);
          }
          PathFragment name = file.getKey();
          Entry expected = file.getValue();
          if (expected == null || (now.mode & UnixMode.S_IFMT) != UnixMode.S_IFREG
              || now.nlink != 1
              || (expected.privateStamp != null && (changed.contains(name)
                  ? expected.privateStamp.mode != now.mode
                      || expected.privateStamp.size != now.size
                      || expected.privateStamp.nlink != now.nlink
                  : !expected.privateStamp.equals(now)))) {
            throw new IOException("Unsafe or changed private input: " + relative);
          }
          return bound.putIfAbsent(
              name, new Entry(expected.source, expected.stamp, expected.digest, now)) == null;
        }
      });
    }
    if (bound.size() != expectedFiles.size() || boundDirectories.size() != expectedDirs.size()) {
      throw new IOException("Missing or unexpected private input tree entries");
    }
    Stamp rootStamp = boundDirectories.get("");
    var rootMetadata = treeScanMetadata(rootStamp);
    for (PathFragment name : changed) {
      Entry expected = entries.get(name);
      Entry scanned = bound.get(name);
      if (expected == null || scanned == null
          || !expected.digest.equals(DarwinCloneWorkerTreeScan.digest(
              root, name, rootMetadata, treeScanMetadata(scanned.privateStamp)))) {
        throw new IOException("Unsafe or changed private input: " + name);
      }
    }
    interrupted();
    return new CheckedTree(bound, Map.of(), boundDirectories);
  }

  private static DarwinCloneWorkerTreeScan.Metadata treeScanMetadata(Stamp stamp) {
    return new DarwinCloneWorkerTreeScan.Metadata(stamp.dev, stamp.ino, stamp.mode,
        stamp.mtime, stamp.ctime, stamp.size, stamp.nlink);
  }

  private static CheckedTree checkTrustedTreeAndBind(
      Path root, Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Set<PathFragment> changed)
      throws IOException, InterruptedException {
    return inspectTrustedTree(root, entries, links, Map.of(), false, false, true, changed);
  }

  private static CheckedTree inspectTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Map<String, Stamp> directories,
      boolean active, boolean hashAll, boolean bind)
      throws IOException, InterruptedException {
    return inspectTrustedTree(root, entries, links, directories, active, hashAll, bind, Set.of());
  }

  private static CheckedTree inspectTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Map<String, Stamp> directories,
      boolean active, boolean hashAll, boolean bind, Set<PathFragment> changed)
      throws IOException, InterruptedException {
    return inspectTrustedTree(root, entries, links, directories, active, hashAll, bind, changed,
        false);
  }

  private static CheckedTree inspectTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<PathFragment, LinkEntry> links,
      Map<String, Stamp> directories, boolean active, boolean hashAll, boolean bind,
      Set<PathFragment> changed, boolean verifyPrior)
      throws IOException, InterruptedException {
    if (verifyPrior && bind && !active && !hashAll && links.isEmpty()) {
      Map<String, Map.Entry<PathFragment, Entry>> rawFiles = new HashMap<>();
      Set<String> rawDirs = new HashSet<>();
      rawDirs.add("");
      for (var file : entries.entrySet()) {
        if (rawFiles.putIfAbsent(file.getKey().getPathString(), file) != null) {
          throw new IOException("Overlapping trusted worker input paths");
        }
        for (PathFragment parent = file.getKey().getParentDirectory(); !parent.isEmpty();
            parent = parent.getParentDirectory()) {
          rawDirs.add(parent.getPathString());
        }
      }
      for (String name : rawFiles.keySet()) {
        if (rawDirs.contains(name)) {
          throw new IOException("Overlapping trusted worker input topology");
        }
      }
      return bindStoppedTreeFromSnapshot(root, entries, directories, changed, rawFiles, rawDirs);
    }
    Set<String> expectedFiles = new HashSet<>();
    Set<String> expectedLinks = new HashSet<>();
    Set<String> expectedDirs = new HashSet<>();
    expectedDirs.add("");
    expectedFiles.addAll(entries.keySet().stream()
        .map(name -> StringEncoding.internalToPlatform(name.getPathString())).toList());
    expectedLinks.addAll(links.keySet().stream()
        .map(name -> StringEncoding.internalToPlatform(name.getPathString())).toList());
    if (!Collections.disjoint(expectedFiles, expectedLinks)) {
      throw new IOException("Overlapping trusted worker input types");
    }
    Set<PathFragment> leaves = new HashSet<>(entries.keySet());
    leaves.addAll(links.keySet());
    for (PathFragment name : leaves) {
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        expectedDirs.add(StringEncoding.internalToPlatform(parent.getPathString()));
      }
    }
    if (!Collections.disjoint(expectedFiles, expectedDirs)
        || !Collections.disjoint(expectedLinks, expectedDirs)) {
      throw new IOException("Overlapping trusted worker input topology");
    }
    if (active && !directories.keySet().equals(expectedDirs)) {
      throw new IOException("Incomplete trusted directory provenance");
    }
    Set<String> seenFiles = new HashSet<>();
    Set<String> seenLinks = new HashSet<>();
    Set<String> seenDirs = new HashSet<>();
    Map<PathFragment, Entry> bound = bind ? new HashMap<>() : null;
    Map<PathFragment, LinkEntry> boundLinks = bind ? new HashMap<>() : null;
    Map<String, Stamp> boundDirectories = bind ? new HashMap<>() : null;
    java.nio.file.Path nioRoot = root.getPathFile().toPath();
    Files.walkFileTree(nioRoot, new SimpleFileVisitor<>() {
      @Override
      public FileVisitResult preVisitDirectory(java.nio.file.Path dir, BasicFileAttributes attrs)
          throws IOException {
        String relative = nioRoot.relativize(dir).toString();
        if (!attrs.isDirectory() || !expectedDirs.contains(relative)) {
          throw new IOException("Unexpected private input directory: " + dir);
        }
        Stamp prior = directories.get(relative);
        Stamp now = stamp(fromNioPath(root, dir));
        if (prior != null && (verifyPrior
            ? (!sameIdentity(prior, now) || prior.mode != now.mode)
            : active
            ? (!sameIdentity(prior, now) || prior.mode != now.mode
                || prior.mtime != now.mtime || prior.size != now.size
                || prior.nlink != now.nlink
                // Publishing renames the stage root, changing only its ctime.
                || (!relative.isEmpty() && prior.ctime != now.ctime))
            : (prior.mode != now.mode || prior.size != now.size
                || prior.nlink != now.nlink))) {
          throw new IOException("Changed private input directory: " + dir);
        }
        if (bind) {
          boundDirectories.put(relative, now);
        }
        seenDirs.add(relative);
        return FileVisitResult.CONTINUE;
      }

      @Override
      public FileVisitResult visitFile(java.nio.file.Path file, BasicFileAttributes attrs)
          throws IOException {
        String relative = nioRoot.relativize(file).toString();
        if (expectedLinks.contains(relative)) {
          LinkEntry expected = links.get(fromNioName(relative));
          Stamp now = stamp(fromNioPath(root, file));
          if (!attrs.isSymbolicLink()
              || (now.mode & UnixMode.S_IFMT) != UnixMode.S_IFLNK
              || !StringEncoding.internalToPlatform(expected.text).equals(
                  Files.readSymbolicLink(file).toString())
              || ((active || bind) && !expected.privateStamp.equals(now))
              || (!active && !bind && (expected.privateStamp.mode != now.mode
                  || expected.privateStamp.size != now.size))) {
            throw new IOException("Unsafe or changed private input link: " + file);
          }
          if (bind) {
            boundLinks.put(fromNioName(relative), new LinkEntry(expected.text, now));
          }
          seenLinks.add(relative);
          return FileVisitResult.CONTINUE;
        }
        PathFragment name = fromNioName(relative);
        Entry expected = entries.get(name);
        if (!expectedFiles.contains(relative) || !attrs.isRegularFile()) {
          throw new IOException("Unexpected private input file: " + file);
        }
        Stamp now = regularStamp(fromNioPath(root, file));
        if ((expected.privateStamp != null && ((active || (verifyPrior && !changed.contains(name)))
            ? !expected.privateStamp.equals(now)
            : expected.privateStamp.mode != now.mode
                || expected.privateStamp.size != now.size
                || expected.privateStamp.nlink != now.nlink))
            || ((hashAll || changed.contains(name))
                && (!expected.digest.equals(digest(file))
                || !now.equals(regularStamp(fromNioPath(root, file)))))) {
          throw new IOException("Unsafe or changed private input: " + file);
        }
        if (bind) {
          bound.put(name,
              new Entry(expected.source, expected.stamp, expected.digest, now));
        }
        seenFiles.add(relative);
        return FileVisitResult.CONTINUE;
      }
    });
    if (!seenFiles.equals(expectedFiles) || !seenLinks.equals(expectedLinks)
        || !seenDirs.equals(expectedDirs)
        || (verifyPrior && !seenDirs.containsAll(directories.keySet()))) {
      throw new IOException("Missing private input files, links or directories");
    }
    for (PathFragment link : links.keySet()) {
      checkLinkClosure(nioRoot, link, expectedFiles, expectedLinks, expectedDirs, links);
    }
    interrupted();
    return bind ? new CheckedTree(bound, boundLinks, boundDirectories) : null;
  }

  private static void checkLinkClosure(
      java.nio.file.Path root, PathFragment link, Set<String> files, Set<String> links,
      Set<String> dirs, Map<PathFragment, LinkEntry> manifest) throws IOException {
    ArrayDeque<String> remaining = new ArrayDeque<>();
    remaining.add(StringEncoding.internalToPlatform(link.getBaseName()));
    java.nio.file.Path current = root.resolve(
        StringEncoding.internalToPlatform(link.getParentDirectory().getPathString()));
    int expansions = 0;
    while (!remaining.isEmpty()) {
      java.nio.file.Path next = current.resolve(remaining.removeFirst()).normalize();
      if (!next.startsWith(root)) {
        throw new IOException("Mapped input link escapes the private tree: " + link);
      }
      String relative = root.relativize(next).toString();
      BasicFileAttributes attrs = Files.readAttributes(
          next, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
      if (attrs.isSymbolicLink()) {
        if (!links.contains(relative) || ++expansions > 40) {
          throw new IOException("Undeclared or cyclic private input link: " + link);
        }
        String target = Files.readSymbolicLink(next).toString();
        if (!StringEncoding.internalToPlatform(manifest.get(fromNioName(relative)).text)
            .equals(target)) {
          throw new IOException("Changed private input link: " + next);
        }
        java.nio.file.Path targetPath = java.nio.file.Path.of(target);
        if (targetPath.isAbsolute()) {
          throw new IOException("Absolute private input link: " + link);
        }
        ArrayDeque<String> rest = new ArrayDeque<>();
        for (java.nio.file.Path segment : targetPath) {
          rest.add(segment.toString());
        }
        rest.addAll(remaining);
        remaining = rest;
        current = next.getParent();
      } else if (attrs.isDirectory() && dirs.contains(relative)) {
        current = next;
      } else if (attrs.isRegularFile() && files.contains(relative) && remaining.isEmpty()) {
        current = next;
      } else {
        throw new IOException("Mapped input link reaches an undeclared entry: " + link);
      }
    }
  }

  private static void checkSnapshotLinkClosure(
      java.nio.file.Path root, PathFragment link, Set<String> files, Set<String> links,
      Set<String> dirs, Map<PathFragment, LinkEntry> manifest,
      Map<String, DarwinCloneWorkerTreeScan.Metadata> snapshot) throws IOException {
    ArrayDeque<String> remaining = new ArrayDeque<>();
    remaining.add(StringEncoding.internalToPlatform(link.getBaseName()));
    java.nio.file.Path current = root.resolve(
        StringEncoding.internalToPlatform(link.getParentDirectory().getPathString()));
    int expansions = 0;
    while (!remaining.isEmpty()) {
      java.nio.file.Path next = current.resolve(remaining.removeFirst()).normalize();
      if (!next.startsWith(root)) {
        throw new IOException("Mapped input link escapes the private tree: " + link);
      }
      String relative = root.relativize(next).toString();
      var metadata = snapshot.get(fromNioName(relative).getPathString());
      if (metadata == null) {
        throw new IOException("Mapped input link reaches an undeclared entry: " + link);
      }
      long kind = metadata.mode() & UnixMode.S_IFMT;
      if (kind == UnixMode.S_IFLNK) {
        if (!links.contains(relative) || ++expansions > 40) {
          throw new IOException("Undeclared or cyclic private input link: " + link);
        }
        String target = StringEncoding.internalToPlatform(metadata.linkText());
        if (!StringEncoding.internalToPlatform(manifest.get(fromNioName(relative)).text)
            .equals(target)) {
          throw new IOException("Changed private input link: " + next);
        }
        java.nio.file.Path targetPath = java.nio.file.Path.of(target);
        if (targetPath.isAbsolute()) {
          throw new IOException("Absolute private input link: " + link);
        }
        ArrayDeque<String> rest = new ArrayDeque<>();
        for (java.nio.file.Path segment : targetPath) {
          rest.add(segment.toString());
        }
        rest.addAll(remaining);
        remaining = rest;
        current = next.getParent();
      } else if (kind == UnixMode.S_IFDIR && dirs.contains(relative)) {
        current = next;
      } else if (kind == UnixMode.S_IFREG && files.contains(relative) && remaining.isEmpty()) {
        current = next;
      } else {
        throw new IOException("Mapped input link reaches an undeclared entry: " + link);
      }
    }
  }

  private static void pruneEmptyDirectories(Path stage) throws IOException {
    java.nio.file.Path root = stage.getPathFile().toPath();
    Files.walkFileTree(root, new SimpleFileVisitor<>() {
      @Override
      public FileVisitResult postVisitDirectory(java.nio.file.Path dir, IOException failure)
          throws IOException {
        if (failure != null) {
          throw failure;
        }
        if (!dir.equals(root)) {
          try (var children = Files.newDirectoryStream(dir)) {
            if (!children.iterator().hasNext()) {
              Files.delete(dir);
            }
          }
        }
        return FileVisitResult.CONTINUE;
      }
    });
  }

  static void pruneStoppedEmptyDirectories(
      Path active, Manifest previous, Set<PathFragment> dropped) throws IOException {
    if (previous == null || !previous.workerRoot.getChild("inputs").equals(active)) {
      throw new IOException("Missing stopped-worker directory provenance");
    }
    Set<PathFragment> parents = new HashSet<>();
    for (PathFragment name : dropped) {
      if (!previous.entries.containsKey(name)) {
        throw new IOException("Unmanifested stopped-worker input: " + name);
      }
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        parents.add(parent);
      }
    }
    var ordered = parents.stream()
        .sorted(Comparator.comparingInt(PathFragment::segmentCount).reversed()
            .thenComparing(PathFragment::getPathString))
        .toList();
    String[] directories = new String[ordered.size()];
    long[] identities = new long[2 + 3 * ordered.size()];
    identities[0] = previous.stageIdentity.dev;
    identities[1] = previous.stageIdentity.ino;
    for (int i = 0; i < ordered.size(); i++) {
      PathFragment parent = ordered.get(i);
      Stamp prior = previous.directories.get(
          StringEncoding.internalToPlatform(parent.getPathString()));
      if (prior == null) {
        throw new IOException("Unmanifested stopped-worker directory: " + parent);
      }
      directories[i] = parent.getPathString();
      identities[2 + 3 * i] = prior.dev;
      identities[3 + 3 * i] = prior.ino;
      identities[4 + 3 * i] = prior.mode;
    }
    try {
      pruneStoppedDirectories(active.getPathString(), directories, identities);
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot prune stopped-worker input directories", e);
    }
  }

  private static void createParents(Path stage, PathFragment name) throws IOException {
    Path dir = stage;
    for (int i = 0; i < name.segmentCount() - 1; i++) {
      dir = dir.getChild(name.getSegment(i));
      if (!dir.exists(Symlinks.NOFOLLOW)) {
        dir.createDirectory();
      }
      if (!dir.isDirectory(Symlinks.NOFOLLOW)) {
        throw new IOException("Unsafe private input parent: " + dir);
      }
    }
  }

  private static void interrupted() throws InterruptedException {
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted checking incremental worker inputs");
    }
  }
}
