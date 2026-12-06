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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.NativePosixFilesException.PosixError;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.FileTime;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantLock;

/** Input preparation primitives for a clone-private worker; neither enables persistent workers. */
public final class DarwinCloneWorkerInputs {
  private static final String STAGE_PREFIX = ".bazel-clone-worker-inputs-stage-";
  private static final ConcurrentHashMap<String, StageLock> CLONE_STAGE_LOCKS =
      new ConcurrentHashMap<>();

  private DarwinCloneWorkerInputs() {}

  private static final class StageLock {
    final ReentrantLock lock = new ReentrantLock();
    // Guarded by the map's compute operation for this key; includes waiting callers.
    int users;
  }

  static final class StageLockLease implements AutoCloseable {
    private final String base;
    private final StageLock slot;

    private StageLockLease(String base, StageLock slot) {
      this.base = base;
      this.slot = slot;
    }

    @Override
    public void close() {
      slot.lock.unlock();
      releaseStageLock(base, slot);
    }
  }

  static StageLockLease acquireStageLock(Path workerBase) throws InterruptedException {
    // Physical worker bases cannot have alias paths; use the path string so different Path
    // instances (or UnixFileSystem wrappers) for the same base share a lock.
    String base = workerBase.getPathString();
    StageLock slot =
        CLONE_STAGE_LOCKS.compute(
            base,
            (key, current) -> {
              if (current == null) {
                current = new StageLock();
              }
              current.users++;
              return current;
            });
    try {
      slot.lock.lockInterruptibly();
    } catch (InterruptedException e) {
      releaseStageLock(base, slot);
      throw e;
    }
    return new StageLockLease(base, slot);
  }

  private static void releaseStageLock(String base, StageLock slot) {
    CLONE_STAGE_LOCKS.compute(
        base,
        (key, current) -> {
          if (current != slot) {
            throw new IllegalStateException("Clone stage lock changed while in use");
          }
          return --slot.users == 0 ? null : slot;
        });
  }

  /** A source artifact behind exactly one Bazel-created main-workspace execroot link. */
  public record WorkspaceSource(
      Path workspaceRoot, PathFragment relative, Path alias, Path physical,
      long rootDev, long rootIno, long aliasDev, long aliasIno, long aliasCtime) {
    public static WorkspaceSource capture(
        Path execRoot, Path workspaceRoot, PathFragment relative, Path source) throws IOException {
      CaptureGroup group = CaptureGroup.capture(execRoot, workspaceRoot, relative);
      WorkspaceSource captured = group.captureSource(relative, source);
      captured.verify();
      return captured;
    }

    public void verify() throws IOException {
      if (!physicalDirectory(workspaceRoot) || !physicalDirectory(physical.getParentDirectory())
          || !physical.isFile(Symlinks.NOFOLLOW)
          || !physical.equals(physical.resolveSymbolicLinks())
          || !workspaceRoot.getRelative(relative).equals(physical)
          || !alias.isSymbolicLink()
          || !alias.readSymbolicLink()
              .equals(workspaceRoot.getChild(relative.getSegment(0)).asFragment())
          || !(relative.segmentCount() == 1
                  ? alias.resolveSymbolicLinks()
                  : alias.getRelative(relative.subFragment(1, relative.segmentCount()))
                      .resolveSymbolicLinks())
              .equals(physical)) {
        throw new IOException("Workspace source alias changed before cloning");
      }
      Map<String, Object> root = attributes(workspaceRoot);
      Map<String, Object> link = attributes(alias);
      if (number(root, "dev") != rootDev || number(root, "ino") != rootIno
          || number(link, "dev") != aliasDev || number(link, "ino") != aliasIno
          || ((FileTime) link.get("ctime")).to(TimeUnit.NANOSECONDS) != aliasCtime) {
        throw new IOException("Workspace source root or execroot alias changed");
      }
    }

    private static Map<String, Object> attributes(Path path) throws IOException {
      return Files.readAttributes(
          path.getPathFile().toPath(), "unix:dev,ino,ctime", LinkOption.NOFOLLOW_LINKS);
    }

    private static long number(Map<String, Object> attributes, String key) {
      return ((Number) attributes.get(key)).longValue();
    }

    /** One request-local proof for the shared Bazel-created top-level execroot alias. */
    public record CaptureGroup(
        Path execRoot, Path workspaceRoot, Path alias, long rootDev, long rootIno,
        long aliasDev, long aliasIno, long aliasCtime) {
      public static CaptureGroup capture(
          Path execRoot, Path workspaceRoot, PathFragment relative) throws IOException {
        if (relative == null || relative.isEmpty() || relative.isAbsolute()
            || relative.containsUplevelReferences() || execRoot == null || workspaceRoot == null
            || execRoot.getFileSystem() != workspaceRoot.getFileSystem()
            || !physicalDirectory(execRoot) || !physicalDirectory(workspaceRoot)) {
          throw new IOException("Unverified main-workspace source root");
        }
        Path alias = execRoot.getChild(relative.getSegment(0));
        if (!alias.isSymbolicLink() || !alias.readSymbolicLink()
            .equals(workspaceRoot.getChild(relative.getSegment(0)).asFragment())) {
          throw new IOException("Workspace source does not have one exact execroot directory alias");
        }
        Map<String, Object> root = attributes(workspaceRoot);
        Map<String, Object> link = attributes(alias);
        return new CaptureGroup(
            execRoot, workspaceRoot, alias, number(root, "dev"), number(root, "ino"),
            number(link, "dev"), number(link, "ino"),
            ((FileTime) link.get("ctime")).to(TimeUnit.NANOSECONDS));
      }

    public WorkspaceSource captureSource(PathFragment relative, Path source) throws IOException {
      WorkspaceSource captured = declareSourceForStaging(relative, source);
      if (!physicalDirectory(source.getParentDirectory())
          || !source.isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Unverified main-workspace source file");
      }
      return captured;
    }

    /** Structural provenance only; the selected file must be verified by private staging. */
    public WorkspaceSource declareSourceForStaging(PathFragment relative, Path source)
        throws IOException {
      if (relative == null || relative.isEmpty() || relative.isAbsolute()
          || relative.containsUplevelReferences() || source == null
          || source.getFileSystem() != workspaceRoot.getFileSystem()
          || !alias.getBaseName().equals(relative.getSegment(0))
          || !workspaceRoot.getRelative(relative).equals(source)) {
        throw new IOException("Unverified main-workspace source file");
      }
      return new WorkspaceSource(
          workspaceRoot, relative, alias, source,
          rootDev, rootIno, aliasDev, aliasIno, aliasCtime);
      }

      public void verify() throws IOException {
        if (!physicalDirectory(execRoot) || !physicalDirectory(workspaceRoot)
            || !alias.getParentDirectory().equals(execRoot) || !alias.isSymbolicLink()
            || !alias.readSymbolicLink()
                .equals(workspaceRoot.getChild(alias.getBaseName()).asFragment())) {
          throw new IOException("Workspace source alias changed during capture");
        }
        Map<String, Object> root = attributes(workspaceRoot);
        Map<String, Object> link = attributes(alias);
        if (number(root, "dev") != rootDev || number(root, "ino") != rootIno
            || number(link, "dev") != aliasDev || number(link, "ino") != aliasIno
            || ((FileTime) link.get("ctime")).to(TimeUnit.NANOSECONDS) != aliasCtime) {
          throw new IOException("Workspace source root or execroot alias changed during capture");
        }
      }
    }
  }

  private static native void cloneDeclaredWorkspaceSource(
      String sourceRoot, String sourceRelative, String stageRoot, String stageRelative,
      long[] rootIdentities) throws NativePosixFilesException;

  /** Clones one physical file using the same pinned, no-follow native source and stage roots. */
  static void cloneDeclaredPhysicalFile(Path source, Path stageRoot, String stageName)
      throws IOException {
    Path sourceRoot = source.getParentDirectory();
    Map<String, Object> sourceIdentity = WorkspaceSource.attributes(sourceRoot);
    Map<String, Object> stageIdentity = WorkspaceSource.attributes(stageRoot);
    try {
      cloneDeclaredWorkspaceSource(
          sourceRoot.getPathString(), source.getBaseName(), stageRoot.getPathString(), stageName,
          new long[] {
            WorkspaceSource.number(sourceIdentity, "dev"),
            WorkspaceSource.number(sourceIdentity, "ino"),
            WorkspaceSource.number(stageIdentity, "dev"),
            WorkspaceSource.number(stageIdentity, "ino")
          });
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot clone physical source into private stage", e);
    }
  }

  private static native int declaredCloneConcurrency(int descriptorsPerClone);

  /**
   * Opt-in, non-publishing APFS snapshot of the existing private {@code workerRoot/inputs} tree.
   * The returned directory is owned by the caller and must be disposed of after use. This method
   * does not read host inputs, replace changed or deleted host inputs, establish worker quiescence,
   * or make incremental refresh safe. No factory or worker routing invokes it.
   *
   * <p>The caller must exclusively own the worker base and keep the input tree stable during the
   * snapshot. No worker may access staging siblings. Only directories, single-link regular files,
   * and relative links resolving entirely within inputs are supported. The source must already be
   * clone-private; this method cannot turn host symlinks into private inputs.
   */
  public static Path stageSnapshotOfPrivateInputs(boolean enabled, Path workerBase, Path workerRoot)
      throws IOException, InterruptedException {
    return stageSnapshotOfPrivateInputs(enabled, workerBase, workerRoot, false);
  }

  /**
   * Only for a trusted-digest caller that has checked the complete active tree immediately before
   * cloning and will check both trees against that manifest immediately afterward. The native
   * clone rejects links in any ancestor and pins the source root. This skips only the generic
   * scans, not either manifest check; the public conservative snapshot retains both scans.
   */
  static Path stageSnapshotOfCheckedPrivateInputs(Path workerBase, Path workerRoot)
      throws IOException, InterruptedException {
    return stageSnapshotOfPrivateInputs(true, workerBase, workerRoot, true);
  }

  private static Path stageSnapshotOfPrivateInputs(
      boolean enabled, Path workerBase, Path workerRoot, boolean checkedByTrustedCaller)
      throws IOException, InterruptedException {
    if (!enabled) {
      throw new IOException("Clone-private worker input snapshot is disabled");
    }
    if (OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != workerRoot.getFileSystem()
        || !physicalDirectory(workerBase)
        || !Files.getFileStore(workerBase.getPathFile().toPath()).type().equalsIgnoreCase("apfs")
        || !physicalDirectory(workerRoot)
        || !workerRoot.getParentDirectory().equals(workerBase)
        || !physicalDirectory(workerRoot.getChild("inputs"))) {
      throw new IOException("Unsafe clone-private worker input snapshot roots");
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before snapshotting clone-private worker inputs");
    }
    if (!checkedByTrustedCaller) {
      validateStageTree(workerRoot.getChild("inputs"));
    }
    Path stage = workerBase.getChild(STAGE_PREFIX + UUID.randomUUID());
    boolean cloned = false;
    try {
      try {
        clonePrivateInputs(
            workerBase.getPathString(), workerRoot.getBaseName(), stage.getBaseName());
      } catch (NativePosixFilesException e) {
        throw new IOException("Cannot snapshot clone-private worker inputs", e);
      }
      cloned = true;
      if (!physicalDirectory(stage)) {
        throw new IOException("Unsafe clone-private worker input snapshot stage: " + stage);
      }
      if (!checkedByTrustedCaller) {
        validateStageTree(stage);
      }
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted snapshotting clone-private worker inputs");
      }
      return stage;
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      if (cloned) {
        try {
          DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage);
        } catch (IOException cleanupFailure) {
          e.addSuppressed(cleanupFailure);
        }
      }
      throw e;
    }
  }

  private static native void clonePrivateInputs(String base, String worker, String stage)
      throws NativePosixFilesException;

  /**
   * Builds a complete, independent input tree for a later {@link
   * DarwinCloneWorkerInputSwap#publish} without accessing the active worker inputs or asserting
   * that the worker has exited.
   *
   * <p>The returned physical directory is a sibling of {@code workerRoot}, not a worker-visible
   * child. The caller must exclusively own the worker base and use a process-lifetime policy that
   * denies the worker both reads and writes to staging siblings. The caller must establish request
   * quiescence and source stability separately; this method neither publishes nor enables a worker.
   * Only regular file sources and contained, relative links with existing targets are supported.
   * No writable host or input descriptors may be inherited by the worker. The caller owns the
   * returned directory and must dispose of it after publication or abandonment.
   */
  public static Path stageForLiveWorker(
      Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs)
      throws IOException, InterruptedException {
    return stageForLiveWorker(workerBase, workerRoot, hostExecRoot, inputs, true, false);
  }

  private static Path stageForLiveWorker(
      Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs,
      boolean validateCompleteTree, boolean pinPhysicalSources)
      throws IOException, InterruptedException {
    Objects.requireNonNull(inputs);
    if (OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != workerRoot.getFileSystem()
        || workerBase.getFileSystem() != hostExecRoot.getFileSystem()
        || !physicalDirectory(workerBase)
        || !physicalDirectory(workerRoot)
        || !workerRoot.getParentDirectory().equals(workerBase)
        || !physicalDirectory(hostExecRoot)
        || overlaps(workerBase, hostExecRoot)) {
      throw new IOException("Unsafe live clone-private worker input roots");
    }
    SandboxInputs declaredInputs = snapshotAndValidateInputs(workerRoot, inputs);
    for (Path source : declaredInputs.getFiles().values()) {
      if (source != null
          && (source.startsWith(workerBase)
              || source.resolveSymbolicLinks().startsWith(workerBase))) {
        throw new IOException("Live worker input source is inside worker base: " + source);
      }
    }
    for (var entry : declaredInputs.getSymlinks().entrySet()) {
      if (entry.getValue() != null && entry.getValue().isAbsolute()) {
        throw new IOException("Live worker input link must be relative: " + entry.getKey());
      }
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before staging clone-private worker inputs");
    }

    Path stage = workerBase.getChild(STAGE_PREFIX + UUID.randomUUID());
    stage.createDirectory();
    try {
      if (!physicalDirectory(stage)) {
        throw new IOException("Unsafe clone-private worker input stage: " + stage);
      }
      if (pinPhysicalSources) {
        Map<PathFragment, Path> specialFiles = new LinkedHashMap<>();
        for (var entry : declaredInputs.getFiles().entrySet()) {
          if (entry.getValue() == null) {
            specialFiles.put(entry.getKey(), null);
          }
        }
        createInputs(
            stage, stage,
            new SandboxInputs(specialFiles, declaredInputs.getVirtualInputDigests(),
                declaredInputs.getSymlinks()),
            SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()));
        Map<PathFragment, Path> physical = new LinkedHashMap<>();
        for (var entry : declaredInputs.getFiles().entrySet()) {
          if (entry.getValue() != null) {
            physical.put(entry.getKey(), entry.getValue());
          }
        }
        clonePhysicalSources(stage, physical);
      } else {
        createInputs(
            stage, stage, declaredInputs,
            SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()));
      }
      validateClonedFiles(stage, declaredInputs);
      if (validateCompleteTree) {
        validateStageTree(stage);
      }
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted staging clone-private worker inputs");
      }
      return stage;
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      try {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage);
      } catch (IOException cleanupFailure) {
        e.addSuppressed(cleanupFailure);
      }
      throw e;
    }
  }

  private static void clonePhysicalSources(Path stage, Map<PathFragment, Path> sources)
      throws IOException, InterruptedException {
    int descriptorsPerClone = 4;
    for (var entry : sources.entrySet()) {
      stage.getRelative(entry.getKey().getParentDirectory()).createDirectoryAndParents();
      descriptorsPerClone = Math.max(
          descriptorsPerClone,
          4 + entry.getValue().getParentDirectory().asFragment().segmentCount()
              + stage.asFragment().segmentCount()
              + entry.getKey().getParentDirectory().segmentCount());
    }
    int concurrency = sources.size() < 128 ? 1 : declaredCloneConcurrency(descriptorsPerClone);
    if (concurrency == 1) {
      for (var entry : sources.entrySet()) {
        if (Thread.currentThread().isInterrupted()) {
          throw new InterruptedException("Interrupted cloning physical worker inputs");
        }
        cloneDeclaredPhysicalFile(entry.getValue(), stage, entry.getKey().getPathString());
      }
      return;
    }
    List<Map.Entry<PathFragment, Path>> entries = new ArrayList<>(sources.entrySet());
    AtomicReference<IOException> failure = new AtomicReference<>();
    try (ExecutorService executor = Executors.newFixedThreadPool(concurrency)) {
      try {
        List<Future<?>> tasks = new ArrayList<>();
        for (int worker = 0; worker < concurrency; worker++) {
          int start = worker * entries.size() / concurrency;
          int end = (worker + 1) * entries.size() / concurrency;
          tasks.add(executor.submit(() -> {
            try {
              for (int i = start; i < end && failure.get() == null; i++) {
                if (Thread.currentThread().isInterrupted()) {
                  throw new java.io.InterruptedIOException("Interrupted cloning physical inputs");
                }
                var entry = entries.get(i);
                cloneDeclaredPhysicalFile(entry.getValue(), stage, entry.getKey().getPathString());
              }
            } catch (IOException e) {
              failure.compareAndSet(null, e);
              throw new java.io.UncheckedIOException(e);
            }
          }));
        }
        for (Future<?> task : tasks) {
          try {
            task.get();
          } catch (ExecutionException e) {
            if (e.getCause() instanceof java.io.UncheckedIOException cloneFailure) {
              throw cloneFailure.getCause();
            }
            throw new IOException("Cannot stage declared physical worker inputs", e.getCause());
          }
        }
        if (failure.get() != null) {
          throw failure.get();
        }
      } catch (IOException | InterruptedException | RuntimeException | Error e) {
        executor.shutdownNow();
        throw e;
      }
    }
  }

  /** Adds authenticated physical workspace files to a private stage; never stages their aliases. */
  public static Path stageForLiveWorkerWithWorkspaceSources(
      Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs,
      Map<PathFragment, WorkspaceSource> sources) throws IOException, InterruptedException {
    try (StageLockLease ignored = acquireStageLock(workerBase)) {
      return stageForLiveWorkerWithWorkspaceSourcesLocked(
          workerBase, workerRoot, hostExecRoot, inputs, sources, false, false);
    }
  }

  /** The caller must authenticate the complete staged tree before publishing or moving any leaf. */
  static Path stageForTrustedWorkerWithWorkspaceSources(
      Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs,
      Map<PathFragment, WorkspaceSource> sources) throws IOException, InterruptedException {
    if (inputs == null || !inputs.getSymlinks().isEmpty()
        || !inputs.getVirtualInputDigests().isEmpty()) {
      throw new IOException("Trusted worker stage requires only regular files");
    }
    try (StageLockLease ignored = acquireStageLock(workerBase)) {
      return stageForLiveWorkerWithWorkspaceSourcesLocked(
          workerBase, workerRoot, hostExecRoot, inputs, sources, false, true);
    }
  }

  private static Path stageForLiveWorkerWithWorkspaceSourcesLocked(
      Path workerBase, Path workerRoot, Path hostExecRoot, SandboxInputs inputs,
      Map<PathFragment, WorkspaceSource> sources, boolean forceSerial,
      boolean trustedCallerChecksTree)
      throws IOException, InterruptedException {
    if (sources.isEmpty()) {
      return stageForLiveWorker(
          workerBase, workerRoot, hostExecRoot, inputs, true, !trustedCallerChecksTree);
    }
    sources = new LinkedHashMap<>(sources);
    Map<PathFragment, Path> regular = new LinkedHashMap<>(inputs.getFiles());
    for (var entry : sources.entrySet()) {
      requireRelative(entry.getKey());
      WorkspaceSource source = entry.getValue();
      if (source == null || !source.alias().getParentDirectory().equals(hostExecRoot)
          || source.physical().startsWith(workerBase)
          || source.workspaceRoot().startsWith(workerBase)
          || !source.physical().equals(regular.remove(entry.getKey()))) {
        throw new IOException("Workspace source does not match the declared private input");
      }
      source.verify();
    }
    Path stage = stageForLiveWorker(
        workerBase, workerRoot, hostExecRoot,
        new SandboxInputs(regular, inputs.getVirtualInputDigests(), inputs.getSymlinks()),
        inputs.getSymlinks().isEmpty(), !trustedCallerChecksTree);
    try {
      Map<String, Object> stageRoot = WorkspaceSource.attributes(stage);
      long stageDev = WorkspaceSource.number(stageRoot, "dev");
      long stageIno = WorkspaceSource.number(stageRoot, "ino");
      cloneWorkspaceSources(stage, sources, stageDev, stageIno, forceSerial);
      if (!trustedCallerChecksTree) {
        validateStageTree(stage);
      }
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted staging workspace sources");
      }
      return stage;
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      boolean disposed = false;
      try {
        DarwinCloneWorkerInputSwap.disposeOldInputs(workerBase, stage);
        disposed = true;
      } catch (IOException cleanup) {
        e.addSuppressed(cleanup);
      }
      if (disposed && !forceSerial && e instanceof IOException failure
          && failure.getCause() instanceof NativePosixFilesException nativeFailure
          && nativeFailure.getError() == PosixError.EMFILE
          && !Thread.currentThread().isInterrupted()) {
        return stageForLiveWorkerWithWorkspaceSourcesLocked(
            workerBase, workerRoot, hostExecRoot, inputs, sources, true,
            trustedCallerChecksTree);
      }
      throw e;
    }
  }

  private static void cloneWorkspaceSources(
      Path stage, Map<PathFragment, WorkspaceSource> sources, long stageDev, long stageIno,
      boolean forceSerial)
      throws IOException, InterruptedException {
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before cloning workspace sources");
    }
    // Prepare parents before the tasks start so no two clones create the same directory.
    for (var entry : sources.entrySet()) {
      stage.getRelative(entry.getKey().getParentDirectory()).createDirectoryAndParents();
    }
    int descriptorsPerClone = 4;
    for (var entry : sources.entrySet()) {
      WorkspaceSource source = entry.getValue();
      descriptorsPerClone = Math.max(
          descriptorsPerClone,
          4 + source.workspaceRoot().asFragment().segmentCount()
              + source.relative().getParentDirectory().segmentCount()
              + stage.asFragment().segmentCount()
              + entry.getKey().getParentDirectory().segmentCount());
    }
    int concurrency = forceSerial || sources.size() < 128
        ? 1 : declaredCloneConcurrency(descriptorsPerClone);
    if (concurrency == 1) {
      for (var entry : sources.entrySet()) {
        if (Thread.currentThread().isInterrupted()) {
          throw new InterruptedException("Interrupted cloning workspace sources");
        }
        cloneWorkspaceSource(stage, entry, stageDev, stageIno);
      }
      return;
    }
    List<Map.Entry<PathFragment, WorkspaceSource>> entries = new ArrayList<>(sources.entrySet());
    AtomicReference<IOException> failure = new AtomicReference<>();
    try (ExecutorService executor = Executors.newFixedThreadPool(concurrency)) {
      try {
        List<Future<?>> tasks = new ArrayList<>();
        for (int worker = 0; worker < concurrency; worker++) {
          int start = worker * entries.size() / concurrency;
          int end = (worker + 1) * entries.size() / concurrency;
          tasks.add(
              executor.submit(
                  () -> {
                    try {
                      for (int i = start; i < end; i++) {
                        if (failure.get() != null) {
                          return;
                        }
                        if (Thread.currentThread().isInterrupted()) {
                          throw new java.io.InterruptedIOException(
                              "Interrupted cloning workspace sources");
                        }
                        cloneWorkspaceSource(stage, entries.get(i), stageDev, stageIno);
                      }
                    } catch (IOException e) {
                      failure.compareAndSet(null, e);
                      throw new java.io.UncheckedIOException(e);
                    }
                  }));
        }
        for (Future<?> task : tasks) {
          try {
            task.get();
          } catch (ExecutionException e) {
            if (e.getCause() instanceof java.io.UncheckedIOException cloneFailure) {
              throw cloneFailure.getCause();
            }
            throw new IOException("Cannot stage declared workspace sources", e.getCause());
          }
        }
        if (failure.get() != null) {
          throw failure.get();
        }
      } catch (IOException | InterruptedException | RuntimeException | Error e) {
        executor.shutdownNow();
        throw e;
      }
    }
  }

  private static void cloneWorkspaceSource(
      Path stage, Map.Entry<PathFragment, WorkspaceSource> entry, long stageDev, long stageIno)
      throws IOException {
    WorkspaceSource source = entry.getValue();
    source.verify();
    try {
      cloneDeclaredWorkspaceSource(
          source.workspaceRoot().getPathString(), source.relative().getPathString(),
          stage.getPathString(), entry.getKey().getPathString(),
          new long[] {source.rootDev(), source.rootIno(), stageDev, stageIno});
    } catch (NativePosixFilesException e) {
      throw new IOException("Cannot clone a declared physical workspace source", e);
    }
    source.verify();
  }

  /**
   * Rebuilds {@code workerRoot/execroot/<workspace>} from the complete inputs for one request.
   * Directory sources are not yet supported: the native source stamp covers only the directory
   * itself, not concurrent mutations of its descendants. A directory input fails before cleanup.
   *
   * <p>The worker and ALL descendants must have exited and been reaped, and no other process may
   * access this private tree during preparation. The worker executable must be outside
   * {@code workerRoot/execroot}. A surviving worker can mutate even an unchanged cloned input
   * immediately after this returns; this method cannot prepare a live persistent worker safely.
   * The caller must also ensure no writable host descriptors are inherited when launching a new
   * worker. This method does not promote outputs or grant any sandbox policy. Native promotion
   * clones regular outputs to distinct staging inodes, so a retained FD to the original cannot
   * mutate a published output. Concurrent writes during that snapshot can still produce an
   * inconsistent response; cancellation, process quiescence, and FD confinement remain separate
   * requirements.
   *
   * <p>{@code workerStoppedAndReaped} is a caller assertion, not proof of quiescence. It must not
   * be inferred from a completed request or a process exit without checking descendants. A false
   * value fails before any filesystem changes. Failure or interruption invalidates the entire
   * private execroot. The worker factory must remain disabled until these conditions and safe
   * output promotion are enforceable.
   */
  public static void refreshAfterWorkerExit(
      Path workerRoot,
      Path privateExecRoot,
      Path hostExecRoot,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      boolean workerStoppedAndReaped)
      throws IOException, InterruptedException {
    if (!workerStoppedAndReaped) {
      throw new IOException("Cannot refresh inputs while a clone-private worker may be running");
    }
    Objects.requireNonNull(inputs);
    Objects.requireNonNull(outputs);
    if (OS.getCurrent() != OS.DARWIN
        || !(workerRoot.getFileSystem() instanceof UnixFileSystem)
        || workerRoot.getFileSystem() != privateExecRoot.getFileSystem()
        || workerRoot.getFileSystem() != hostExecRoot.getFileSystem()
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || !privateExecRoot.getParentDirectory().equals(workerRoot.getChild("execroot"))
        || overlaps(workerRoot, hostExecRoot)) {
      throw new IOException("Unsafe clone-private worker input roots");
    }
    SandboxInputs declaredInputs = snapshotAndValidateInputs(workerRoot, inputs);
    for (var entry : outputs.files().entrySet()) {
      requireRelative(entry.getKey());
      requireRelative(entry.getValue());
    }
    for (var entry : outputs.dirs().entrySet()) {
      requireRelative(entry.getKey());
      requireRelative(entry.getValue());
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before refreshing clone-private worker inputs");
    }

    // Replace the whole tree, including undeclared outputs and dropped inputs. Never reuse a
    // writable clone based solely on the host source's unchanged stamp.
    ContainedCopyingSandboxedSpawn.deleteClonePrivateExecroot(workerRoot);
    try {
      createInputs(workerRoot, privateExecRoot, declaredInputs, outputs);
      validateClonedFiles(privateExecRoot, declaredInputs);
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted refreshing clone-private worker inputs");
      }
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      try {
        ContainedCopyingSandboxedSpawn.deleteClonePrivateExecroot(workerRoot);
      } catch (IOException cleanupFailure) {
        e.addSuppressed(cleanupFailure);
      }
      throw e;
    }
  }

  private static SandboxInputs snapshotAndValidateInputs(Path workerRoot, SandboxInputs inputs)
      throws IOException {
    // SandboxInputs may wrap mutable maps, and null file values mean empty-file inputs.
    SandboxInputs declaredInputs =
        new SandboxInputs(
            Collections.unmodifiableMap(new LinkedHashMap<>(inputs.getFiles())),
            inputs.getVirtualInputDigests(),
            Collections.unmodifiableMap(new LinkedHashMap<>(inputs.getSymlinks())));
    for (var entry : declaredInputs.getFiles().entrySet()) {
      requireRelative(entry.getKey());
      Path source = entry.getValue();
      if (source != null) {
        if (source.getFileSystem() != workerRoot.getFileSystem()
            || source.startsWith(workerRoot)
            || source.resolveSymbolicLinks().startsWith(workerRoot)) {
          throw new IOException("Unsafe clone-private worker input source: " + source);
        }
        if (!source.isFile()) {
          throw new IOException("Clone-private worker input must be a regular file: " + source);
        }
      }
    }
    for (var entry : declaredInputs.getSymlinks().entrySet()) {
      requireRelative(entry.getKey());
      if (declaredInputs.getFiles().containsKey(entry.getKey())) {
        throw new IOException("Duplicate clone-private worker input: " + entry.getKey());
      }
    }
    return declaredInputs;
  }

  private static void createInputs(
      Path sandboxRoot,
      Path execRoot,
      SandboxInputs inputs,
      SandboxOutputs outputs)
      throws IOException, InterruptedException {
    new ContainedCopyingSandboxedSpawn(
            sandboxRoot,
            execRoot,
            ImmutableList.of(),
            ImmutableMap.of(),
            inputs,
            outputs,
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "clone-private-worker",
            /* targetLabel= */ null,
            /* allowStash= */ false)
        .createFileSystem();
  }

  private static void validateClonedFiles(Path execRoot, SandboxInputs inputs) throws IOException {
    // A source can change type after preflight; do not return a recursively cloned tree.
    for (PathFragment input : inputs.getFiles().keySet()) {
      if (!execRoot.getRelative(input).isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Clone-private worker input changed type: " + input);
      }
    }
  }

  private static void validateStageTree(Path stage) throws IOException {
    java.nio.file.Path root = stage.getPathFile().toPath();
    Files.walkFileTree(
        root,
        new SimpleFileVisitor<>() {
          @Override
          public FileVisitResult visitFile(java.nio.file.Path file, BasicFileAttributes attributes)
              throws IOException {
            if (attributes.isSymbolicLink()) {
              validateStageLink(root, file);
            } else if (!attributes.isRegularFile()
                || ((Number) Files.getAttribute(file, "unix:nlink", LinkOption.NOFOLLOW_LINKS))
                        .longValue() != 1L) {
              throw new IOException("Unsafe clone-private worker input entry: " + file);
            }
            return FileVisitResult.CONTINUE;
          }
        });
  }

  private static void validateStageLink(java.nio.file.Path root, java.nio.file.Path link)
      throws IOException {
    ArrayDeque<String> remaining = new ArrayDeque<>();
    remaining.add(link.getFileName().toString());
    java.nio.file.Path current = link.getParent();
    int links = 0;
    while (!remaining.isEmpty()) {
      java.nio.file.Path next = current.resolve(remaining.removeFirst()).normalize();
      if (!next.startsWith(root)) {
        throw new IOException("Live worker input link escapes stage: " + link);
      }
      BasicFileAttributes attributes =
          Files.readAttributes(next, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
      if (attributes.isSymbolicLink()) {
        if (++links > 40) {
          throw new IOException("Live worker input link cycle: " + link);
        }
        java.nio.file.Path target = Files.readSymbolicLink(next);
        if (target.isAbsolute()) {
          throw new IOException("Live worker input link must be relative: " + next);
        }
        ArrayDeque<String> prefix = new ArrayDeque<>();
        for (java.nio.file.Path segment : target) {
          prefix.add(segment.toString());
        }
        prefix.addAll(remaining);
        remaining = prefix;
        current = next.getParent();
      } else if (attributes.isDirectory() || attributes.isRegularFile()) {
        if (!remaining.isEmpty() && !attributes.isDirectory()) {
          throw new IOException("Live worker input link traverses a file: " + link);
        }
        current = next;
      } else {
        throw new IOException("Live worker input link reaches a special file: " + link);
      }
    }
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static boolean overlaps(Path first, Path second) {
    return first.startsWith(second) || second.startsWith(first);
  }

  private static void requireRelative(PathFragment path) throws IOException {
    if (path == null || path.isEmpty() || path.isAbsolute() || path.containsUplevelReferences()) {
      throw new IOException("Unsafe clone-private worker path: " + path);
    }
  }
}
