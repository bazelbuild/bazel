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
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/** Default-off input preparation only; never routes a worker or publishes a staged tree. */
public final class DarwinCloneWorkerIncrementalInputs {
  private DarwinCloneWorkerIncrementalInputs() {}

  private record Stamp(long dev, long ino, long mode, long mtime, long ctime, long size,
                       long nlink) {}

  private record Entry(Path source, Stamp stamp, String digest, Stamp privateStamp) {}

  private record CheckedTree(Map<PathFragment, Entry> entries, Map<String, Stamp> directories) {}

  private record WorkspaceParent(Path alias, Path parent) {}

  /** Opaque proof produced only by a checked full stage, bound to that stage's directory inode. */
  public static final class Manifest {
    private final Path workerRoot;
    private final Stamp stageIdentity;
    private final ImmutableMap<PathFragment, Entry> entries;
    private final ImmutableMap<String, Stamp> directories;
    private final boolean trustedDigests;
    private final ImmutableMap<PathFragment, WorkspaceSource> workspaceSources;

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
      this.workerRoot = workerRoot;
      this.stageIdentity = stageIdentity;
      this.entries = ImmutableMap.copyOf(entries);
      this.directories = ImmutableMap.copyOf(directories);
      this.trustedDigests = trustedDigests;
      this.workspaceSources = ImmutableMap.copyOf(workspaceSources);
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
    Map<PathFragment, Path> files = declaredFiles(inputs, workerBase, workerRoot);
    checkWorkspaceSources(files, workspaceSources);
    Map<PathFragment, Entry> before = stampTrustedFiles(files, expectedDigests);
    Path stage = DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
        workerBase, workerRoot, hostExecRoot, immutableInputs(files), workspaceSources);
    try {
      checkSourceStamps(before);
      verifyWorkspaceSources(workspaceSources);
      checkTrustedTree(stage, before, Map.of(), false, true);
      checkSourceStamps(before);
      verifyWorkspaceSources(workspaceSources);
      return new PreparedStage(stage, new Manifest(
          workerRoot, stamp(stage), bindPrivateStamps(stage, before),
          directoryStamps(stage), true, workspaceSources));
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      dispose(workerBase, stage, e);
      throw e;
    }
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
    Map<PathFragment, Path> files = declaredFiles(inputs, workerBase, workerRoot);
    checkWorkspaceSources(files, workspaceSources);
    Map<PathFragment, Entry> current = stampTrustedFiles(files, expectedDigests);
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
      if (old == null || !old.source.equals(next.source) || !old.stamp.equals(next.stamp)
          || !old.digest.equals(next.digest)
          || !sameWorkspaceSource(previous.workspaceSources.get(item.getKey()),
              workspaceSources.get(item.getKey()))) {
        changed.put(item.getKey(), next.source);
      } else {
        result.put(item.getKey(), old);
      }
    }
    checkSourceStamps(current);
    Path donor = null;
    try {
      if (!changed.isEmpty()) {
        try (var ignored = Profiler.instance().profile("clone-private stopped input changed clones")) {
          donor = DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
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
      checkTrustedTree(active, previous.entries, previous.directories, true, false);
      if (!sameIdentity(activeIdentity, stamp(active))) {
        throw new IOException("Published inputs changed before stopped exchange");
      }
      try (var ignored = Profiler.instance().profile("clone-private stopped input replacement")) {
        boolean dropped = false;
        for (PathFragment name : previous.entries.keySet()) {
          if (!current.containsKey(name) || changed.containsKey(name)) {
            deleteNofollow(active, name);
            dropped |= !current.containsKey(name);
          }
        }
        if (dropped) {
          pruneEmptyDirectories(active);
        }
        for (PathFragment name : changed.keySet()) {
          createParents(active, name);
          moveIntoActiveNofollow(workerBase, workerRoot, donor, active, name);
        }
      }
      CheckedTree checked = checkTrustedTreeAndBind(active, result);
      checkSourceStamps(current);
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

  private static void deleteNofollow(Path stage, PathFragment name) throws IOException {
    try {
      deleteEntry(stage.getPathString(), name.getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot remove stale private input: " + name, e);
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
    if (inputs == null || !inputs.getSymlinks().isEmpty()
        || !inputs.getVirtualInputDigests().isEmpty()) {
      throw new IOException("Incremental worker input symlinks and virtual inputs are unsupported");
    }
    Map<PathFragment, Path> files = new HashMap<>(inputs.getFiles());
    Set<PathFragment> parents = new HashSet<>();
    for (var entry : files.entrySet()) {
      PathFragment name = entry.getKey();
      if (name == null || name.isEmpty() || name.isAbsolute()
          || name.containsUplevelReferences() || name.getPathString().contains("//")) {
        throw new IOException("Unsafe incremental worker input path: " + name);
      }
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        parents.add(parent);
      }
      Path source = entry.getValue();
      if (source != null
          && (source.getFileSystem() != base.getFileSystem()
              || !source.asFragment().isAbsolute()
              || source.startsWith(base)
              || source.startsWith(worker)
              || !source.equals(source.resolveSymbolicLinks())
              || !physicalDirectory(source.getParentDirectory()))) {
        throw new IOException("Unsafe incremental worker input source: " + source);
      }
    }
    for (PathFragment name : files.keySet()) {
      if (parents.contains(name)) {
        throw new IOException("Input path is also a parent: " + name);
      }
    }
    return files;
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

  private static void checkTree(Path root, Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    checkTree(root, entries, false);
  }

  private static void checkTree(Path root, Map<PathFragment, Entry> entries, boolean active)
      throws IOException, InterruptedException {
    Set<String> expectedFiles = new HashSet<>();
    Set<String> expectedDirs = new HashSet<>();
    for (PathFragment name : entries.keySet()) {
      expectedFiles.add(name.getPathString());
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        expectedDirs.add(parent.getPathString());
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
        Entry expected = entries.get(PathFragment.create(relative));
        if (!expectedFiles.contains(relative) || !attrs.isRegularFile()
            || ((Number) Files.getAttribute(file, "unix:nlink", LinkOption.NOFOLLOW_LINKS)).longValue() != 1
            || !expected.digest.equals(digest(file))
            || (expected.privateStamp != null
                && (active
                    ? !expected.privateStamp.equals(stamp(root.getFileSystem().getPath(file.toString())))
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
            stamp(root.getFileSystem().getPath(dir.toString())));
        return FileVisitResult.CONTINUE;
      }
    });
    return dirs;
  }

  private static void checkTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<String, Stamp> directories,
      boolean active, boolean hashAll)
      throws IOException, InterruptedException {
    inspectTrustedTree(root, entries, directories, active, hashAll, false);
  }

  private static CheckedTree checkTrustedTreeAndBind(Path root, Map<PathFragment, Entry> entries)
      throws IOException, InterruptedException {
    return inspectTrustedTree(root, entries, Map.of(), false, false, true);
  }

  private static CheckedTree inspectTrustedTree(
      Path root, Map<PathFragment, Entry> entries, Map<String, Stamp> directories,
      boolean active, boolean hashAll, boolean bind)
      throws IOException, InterruptedException {
    Set<String> expectedFiles = new HashSet<>();
    Set<String> expectedDirs = new HashSet<>();
    expectedDirs.add("");
    for (PathFragment name : entries.keySet()) {
      expectedFiles.add(name.getPathString());
      for (PathFragment parent = name.getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        expectedDirs.add(parent.getPathString());
      }
    }
    if (active && !directories.keySet().equals(expectedDirs)) {
      throw new IOException("Incomplete trusted directory provenance");
    }
    Set<String> seenFiles = new HashSet<>();
    Set<String> seenDirs = new HashSet<>();
    Map<PathFragment, Entry> bound = bind ? new HashMap<>() : null;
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
        Stamp now = stamp(root.getFileSystem().getPath(dir.toString()));
        if (prior != null && (active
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
        Entry expected = entries.get(PathFragment.create(relative));
        if (!expectedFiles.contains(relative) || !attrs.isRegularFile()) {
          throw new IOException("Unexpected private input file: " + file);
        }
        Stamp now = regularStamp(root.getFileSystem().getPath(file.toString()));
        if ((expected.privateStamp != null && (active
            ? !expected.privateStamp.equals(now)
            : expected.privateStamp.mode != now.mode
                || expected.privateStamp.size != now.size
                || expected.privateStamp.nlink != now.nlink))
            || (hashAll && (!expected.digest.equals(digest(file))
                || !now.equals(regularStamp(root.getFileSystem().getPath(file.toString())))))) {
          throw new IOException("Unsafe or changed private input: " + file);
        }
        if (bind) {
          bound.put(PathFragment.create(relative),
              new Entry(expected.source, expected.stamp, expected.digest, now));
        }
        seenFiles.add(relative);
        return FileVisitResult.CONTINUE;
      }
    });
    if (!seenFiles.equals(expectedFiles) || !seenDirs.equals(expectedDirs)) {
      throw new IOException("Missing private input files or directories");
    }
    interrupted();
    return bind ? new CheckedTree(bound, boundDirectories) : null;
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
