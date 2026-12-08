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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/** Opt-in publication of one small, already-collected worker response, without reading worker out/. */
public final class DarwinCloneWorkerInlineOutputs {
  private static final int MAX_BYTES = 1024 * 1024;
  private static final int MAX_FILES = 256;

  private DarwinCloneWorkerInlineOutputs() {}

  /** Decodes detached inline entries; no worker filesystem path is consulted. */
  public static ImmutableMap<PathFragment, byte[]> decodeMany(
      ByteString payload, SandboxOutputs outputs) throws IOException {
    if (payload.size() > MAX_BYTES || outputs.files().isEmpty()
        || outputs.files().size() > MAX_FILES || !outputs.dirs().isEmpty()) {
      throw new IOException("Unsupported inline multi-file response size or outputs");
    }
    ImmutableMap.Builder<PathFragment, byte[]> decoded = ImmutableMap.builder();
    CodedInputStream input = payload.newCodedInput();
    int count = 0;
    while (!input.isAtEnd()) {
      if (input.readTag() != 10 || ++count > outputs.files().size()) {
        throw new IOException("Invalid inline multi-file entry");
      }
      CodedInputStream entry = input.readBytes().newCodedInput();
      String name = null;
      byte[] bytes = null;
      while (!entry.isAtEnd()) {
        switch (entry.readTag()) {
          case 10 -> {
            if (name != null) {
              throw new IOException("Duplicate inline multi-file path field");
            }
            name = entry.readStringRequireUtf8();
          }
          case 18 -> {
            if (bytes != null) {
              throw new IOException("Duplicate inline multi-file content field");
            }
            bytes = entry.readByteArray();
          }
          default -> throw new IOException("Unknown inline multi-file entry field");
        }
      }
      if (name == null || bytes == null || !PathFragment.isNormalized(name)) {
        throw new IOException("Incomplete or non-normalized inline multi-file entry");
      }
      String internal = StringEncoding.unicodeToInternal(name);
      if (!name.equals(StringEncoding.internalToUnicode(internal))) {
        throw new IOException("Invalid UTF-8 inline multi-file output path");
      }
      PathFragment path = PathFragment.create(internal);
      if (path.isEmpty() || path.isAbsolute() || path.containsUplevelReferences()
          || !path.equals(outputs.files().get(path))) {
        throw new IOException("Undeclared inline multi-file output: " + name);
      }
      decoded.put(path, bytes);
    }
    try {
      ImmutableMap<PathFragment, byte[]> result = decoded.buildOrThrow();
      if (!result.keySet().equals(outputs.files().keySet())) {
        throw new IOException("Incomplete inline multi-file response");
      }
      return result;
    } catch (IllegalArgumentException e) {
      throw new IOException("Duplicate inline multi-file output", e);
    }
  }

  static native int checkedOldMode(String hostRoot, String relative)
      throws NativePosixFilesException;

  static native void checkPrivateStage(String stageBase, String stageName)
      throws NativePosixFilesException;

  /**
   * Publishes an exact set of direct, regular files from detached response bytes, never worker
   * output paths. Returns false without filesystem access for ineligible responses. The caller
   * must exclusively own the host leaves and their parent topology; this is not crash-atomic.
   * Cleanup errors after promotion may be reported even though the new outputs are committed.
   * The worker's write policy must cover only {@code workerRoot}, not its physical parent.
   */
  public static boolean tryPublishMany(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      Map<PathFragment, byte[]> response)
      throws IOException, InterruptedException {
    return tryPublishManyInternal(enabled, workerRoot, hostExecRoot, outputs, response, false, null);
  }

  @FunctionalInterface
  interface BeforePromotion {
    void run() throws IOException;
  }

  static boolean publishManyWithHookForTesting(
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      Map<PathFragment, byte[]> response,
      BeforePromotion beforePromotion)
      throws IOException, InterruptedException {
    return tryPublishManyInternal(
        true, workerRoot, hostExecRoot, outputs, response, false, beforePromotion);
  }

  // Tests interruption after all bytes have been staged but before any host promotion.
  static boolean interruptStagedManyForTesting(
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      Map<PathFragment, byte[]> response)
      throws IOException, InterruptedException {
    return tryPublishManyInternal(true, workerRoot, hostExecRoot, outputs, response, true, null);
  }

  private static boolean tryPublishManyInternal(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      Map<PathFragment, byte[]> response,
      boolean interruptAfterStaging,
      BeforePromotion beforePromotion)
      throws IOException, InterruptedException {
    if (!enabled) {
      return false;
    }
    Objects.requireNonNull(workerRoot);
    Objects.requireNonNull(hostExecRoot);
    Objects.requireNonNull(outputs);
    Objects.requireNonNull(response);
    if (OS.getCurrent() != OS.DARWIN
        || outputs.files().isEmpty()
        || outputs.files().size() > MAX_FILES
        || !outputs.dirs().isEmpty()
        || response.size() != outputs.files().size()
        || !response.keySet().equals(outputs.files().keySet())) {
      return false;
    }
    ImmutableMap.Builder<PathFragment, byte[]> detached = ImmutableMap.builder();
    int total = 0;
    for (var entry : outputs.files().entrySet()) {
      PathFragment path = entry.getKey();
      byte[] bytes = response.get(path);
      if (path == null
          || !path.equals(entry.getValue())
          || path.isEmpty()
          || path.isAbsolute()
          || path.containsUplevelReferences()
          || bytes == null
          || bytes.length > MAX_BYTES - total) {
        return false;
      }
      for (PathFragment other : outputs.files().keySet()) {
        if (!path.equals(other) && (path.startsWith(other) || other.startsWith(path))) {
          return false;
        }
      }
      total += bytes.length;
      detached.put(path, Arrays.copyOf(bytes, bytes.length));
    }
    Path stageBase = workerRoot.getParentDirectory();
    if (!(hostExecRoot.getFileSystem() instanceof UnixFileSystem)
        || workerRoot.getFileSystem() != hostExecRoot.getFileSystem()
        || stageBase == null
        || !physicalDirectory(stageBase)
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || hostExecRoot.startsWith(workerRoot)
        || workerRoot.startsWith(hostExecRoot)) {
      throw new IOException("Unsafe inline multi-file output roots");
    }
    ImmutableMap.Builder<PathFragment, Integer> previousModes = ImmutableMap.builder();
    for (PathFragment output : outputs.files().keySet()) {
      Path destination = hostExecRoot.getRelative(output);
      for (Path parent = destination.getParentDirectory(); !parent.equals(hostExecRoot);
          parent = parent.getParentDirectory()) {
        FileStatus status = parent.statIfFound(Symlinks.NOFOLLOW);
        if (status != null && (!status.isDirectory() || !physicalDirectory(parent))) {
          throw new IOException("Unsafe inline multi-file output parent: " + parent);
        }
      }
      FileStatus old = destination.statIfFound(Symlinks.NOFOLLOW);
      if (old != null && !old.isFile()) {
        throw new IOException("Inline multi-file output is not a regular file: " + destination);
      }
      if (old != null) {
        int mode;
        try {
          mode = checkedOldMode(hostExecRoot.getPathString(), output.getPathString());
        } catch (NativePosixFilesException e) {
          throw new IOException("Unsafe inline multi-file output: " + destination, e);
        }
        if ((mode & (0400 | 07000)) != 0400) {
          throw new IOException("Unsupported inline multi-file output permissions: " + destination);
        }
        previousModes.put(output, mode);
      }
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before inline multi-file staging");
    }

    // This private sibling is outside the workerRoot-only writable sandbox policy.
    Path source = stageBase.getChild(".bazel-inline-multi-stage-" + UUID.randomUUID());
    Files.createDirectory(
        source.getPathFile().toPath(),
        PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")));
    Throwable failure = null;
    try {
      try {
        checkPrivateStage(stageBase.getPathString(), source.getBaseName());
      } catch (NativePosixFilesException e) {
        throw new IOException("Unsafe inline multi-file stage: " + source, e);
      }
      Map<PathFragment, Integer> modes = previousModes.buildOrThrow();
      for (var entry : detached.buildOrThrow().entrySet()) {
        if (Thread.currentThread().isInterrupted()) {
          throw new InterruptedException("Interrupted staging inline multi-file response");
        }
        Path file = source.getRelative(entry.getKey());
        file.getParentDirectory().createDirectoryAndParents();
        // Case-insensitive APFS can alias two distinct declared output spellings.
        if (Files.exists(file.getPathFile().toPath(), LinkOption.NOFOLLOW_LINKS)) {
          throw new IOException("Aliased inline multi-file output: " + entry.getKey());
        }
        FileSystemUtils.writeContent(file, entry.getValue());
        Integer mode = modes.get(entry.getKey());
        if (mode != null) {
          file.chmod(mode);
        }
      }
      if (interruptAfterStaging) {
        Thread.currentThread().interrupt();
      }
      if (beforePromotion != null) {
        beforePromotion.run();
      }
      if (Thread.currentThread().isInterrupted()) {
        throw new InterruptedException("Interrupted before inline multi-file promotion");
      }
      new ContainedCopyingSandboxedSpawn(
              workerRoot,
              source,
              ImmutableList.of(),
              ImmutableMap.of(),
              SandboxInputs.getEmptyInputs(),
              outputs,
              ImmutableSet.of(),
              new SynchronousTreeDeleter(),
              /* statisticsPath= */ null,
              "clone-inline-multi-file",
              /* targetLabel= */ null,
              /* allowStash= */ false,
              /* restrictOutputLinksToStagedOutputs= */ true,
              stageBase,
              /* privateInlineSource= */ true)
          .copyOutputs(hostExecRoot);
      return true;
    } catch (IOException | InterruptedException | RuntimeException | Error e) {
      failure = e;
      throw e;
    } finally {
      try {
        source.deleteTree();
      } catch (IOException cleanupFailure) {
        if (failure != null) {
          failure.addSuppressed(cleanupFailure);
        } else {
          throw cleanupFailure;
        }
      }
    }
  }

  /** Opaque, single-use recovery handle; never manipulate its stage through a Java path. */
  public static final class Publication {
    /** The new output is committed; only private-stage cleanup may be retried. */
    public static final class CommittedCleanupException extends IOException {
      private CommittedCleanupException(IOException cause) {
        super("Inline output is committed; retry commit to finish cleanup", cause);
      }
    }

    private final String hostRoot;
    private final String relative;
    private final String stage;
    private final long parentDev;
    private final long parentIno;
    private final long stageDev;
    private final long stageIno;
    private final long publishedDev;
    private final long publishedIno;
    private final long previousDev;
    private final long previousIno;
    private final boolean hadPrevious;
    // Set by native code only after removing the saved leaf; permits cleanup retry, not rollback.
    private boolean removalStarted;
    private State state = State.PUBLISHED;

    private enum State {
      PUBLISHED,
      COMMITTED_PENDING_CLEANUP,
      ROLLED_BACK,
      FINISHED
    }

    private Publication(
        String hostRoot,
        String relative,
        String stage,
        long parentDev,
        long parentIno,
        long stageDev,
        long stageIno,
        long publishedDev,
        long publishedIno,
        long previousDev,
        long previousIno,
        boolean hadPrevious) {
      this.hostRoot = hostRoot;
      this.relative = relative;
      this.stage = stage;
      this.parentDev = parentDev;
      this.parentIno = parentIno;
      this.stageDev = stageDev;
      this.stageIno = stageIno;
      this.publishedDev = publishedDev;
      this.publishedIno = publishedIno;
      this.previousDev = previousDev;
      this.previousIno = previousIno;
      this.hadPrevious = hadPrevious;
    }

    public boolean hadPrevious() {
      return hadPrevious;
    }

    /** Accept the new output and discard the saved old file, if any; retry on cleanup failure. */
    public synchronized void commit() throws IOException {
      if (state != State.PUBLISHED && state != State.COMMITTED_PENDING_CLEANUP) {
        throw new IOException("Inline publication is no longer pending");
      }
      try {
        finish(0);
        state = State.FINISHED;
      } catch (IOException failure) {
        if (removalStarted) {
          state = State.COMMITTED_PENDING_CLEANUP;
          throw new CommittedCleanupException(failure);
        }
        throw failure;
      }
    }

    /** Restore the old output (or absence), retaining the new file until {@link #discardRolledBack()}. */
    public synchronized void rollback() throws IOException {
      if (state != State.PUBLISHED || removalStarted) {
        throw new IOException("Inline publication is no longer pending");
      }
      finish(1);
      state = State.ROLLED_BACK;
    }

    /** Remove the displaced new file after a successful rollback. Retry on cleanup failure. */
    public synchronized void discardRolledBack() throws IOException {
      if (state != State.ROLLED_BACK) {
        throw new IOException("Inline publication has not been rolled back");
      }
      finish(2);
      state = State.FINISHED;
    }

    private void finish(int operation) throws IOException {
      try {
        finishNative(this, operation);
      } catch (NativePosixFilesException e) {
        throw new IOException(e.getMessage(), e);
      }
    }
  }

  /** Recovery handle for two direct siblings. The caller exclusively owns both host leaves. */
  public static final class PairPublication {
    /** A rename failed and automatic rollback could not finish; retain this handle for recovery. */
    public static final class RecoveryException extends IOException {
      private final PairPublication publication;

      private RecoveryException(PairPublication publication) {
        super("Inline pair publication needs rollback and stage disposal; retain recovery handle");
        this.publication = publication;
      }

      public PairPublication publication() {
        return publication;
      }
    }

    /** Both new outputs are committed; retry commit to finish private-stage cleanup. */
    public static final class CommittedCleanupException extends IOException {
      private CommittedCleanupException(IOException cause) {
        super("Inline output pair is committed; retry commit to finish cleanup", cause);
      }
    }

    private final String hostRoot;
    private final String relative;
    private final String stage;
    // Parent, stage, two published files, two previous files (dev, ino pairs), and the
    // two expected leaf modes after publication.
    private final long[] identities;
    private final boolean[] hadPrevious;
    private final boolean[] removalStarted = new boolean[2];
    // Native updates this after every successful rename, including during rollback.
    private int publishedMask;
    private boolean commitCleanupStarted;
    private boolean rolledBack;
    private boolean finished;

    private PairPublication(
        String hostRoot, String relative, String stage, long[] identities, boolean[] hadPrevious) {
      this.hostRoot = hostRoot;
      this.relative = relative;
      this.stage = stage;
      this.identities = identities;
      this.hadPrevious = hadPrevious;
    }

    public synchronized void commit() throws IOException {
      if (finished || rolledBack || publishedMask != 3) {
        throw new IOException("Inline pair publication is not fully pending");
      }
      try {
        finishPairNative(this, 0);
        finished = true;
      } catch (NativePosixFilesException e) {
        IOException failure = new IOException(e.getMessage(), e);
        if (commitCleanupStarted) {
          throw new CommittedCleanupException(failure);
        }
        throw failure;
      }
    }

    /** Restore both old outputs (or their absence) before permitting stage disposal. */
    public synchronized void rollback() throws IOException {
      if (finished
          || rolledBack
          || publishedMask == 0
          || commitCleanupStarted
          || removalStarted[0]
          || removalStarted[1]) {
        throw new IOException("Inline pair publication cannot be rolled back");
      }
      try {
        finishPairNative(this, 1);
        rolledBack = true;
      } catch (NativePosixFilesException e) {
        throw new IOException(e.getMessage(), e);
      }
    }

    /** Remove both new files only after the old state has been fully restored. */
    public synchronized void discardRolledBack() throws IOException {
      if (finished || !rolledBack || publishedMask != 0) {
        throw new IOException("Inline pair has not been rolled back");
      }
      try {
        finishPairNative(this, 2);
        finished = true;
      } catch (NativePosixFilesException e) {
        throw new IOException(e.getMessage(), e);
      }
    }
  }

  /**
   * Returns null (not success) without touching the filesystem when disabled or ineligible. A
   * successful call returns an unfinished handle: the caller must commit or roll back, then dispose
   * a rolled-back stage. It publishes only {@code bytes}; it never opens worker out/. The caller
   * must exclusively own the host output and its parent topology throughout these operations. No
   * crash-atomicity or safety against concurrent renames of the same leaf is claimed.
   */
  public static Publication tryPublish(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      PathFragment output,
      byte[] bytes)
      throws IOException, InterruptedException {
    return tryPublishInternal(enabled, workerRoot, hostExecRoot, outputs, output, bytes, false);
  }

  /**
   * Publishes only two exactly declared direct files, {@code css} and {@code css + ".map"}. Returns
   * null without filesystem access if disabled or ineligible. The caller must exclusively own both
   * host leaves until it commits or rolls back and disposes the returned handle. On a failed native
   * rollback, a {@link PairPublication.RecoveryException} retains that handle. There is no crash
   * atomicity between the two renames. If an unpublished stage cannot be safely disposed, neither
   * host leaf changes; the private stage may remain for explicit inspection rather than deleting
   * filesystem entries whose identity cannot be proved.
   */
  public static PairPublication tryPublishPair(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      PathFragment css,
      byte[] cssBytes,
      byte[] mapBytes)
      throws IOException, InterruptedException {
    return tryPublishPairInternal(
        enabled, workerRoot, hostExecRoot, outputs, css, cssBytes, mapBytes, 0);
  }

  // 1/2 interrupt before/between renames; 3 fails the second; 4 fails auto-rollback;
  // 5 fails disposal after auto-rollback; 6 fails disposal before publication.
  static PairPublication publishPairWithFaultForTesting(
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      PathFragment css,
      byte[] cssBytes,
      byte[] mapBytes,
      int fault)
      throws IOException, InterruptedException {
    return tryPublishPairInternal(
        true, workerRoot, hostExecRoot, outputs, css, cssBytes, mapBytes, fault);
  }

  private static PairPublication tryPublishPairInternal(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      PathFragment css,
      byte[] cssBytes,
      byte[] mapBytes,
      int fault)
      throws IOException, InterruptedException {
    if (!enabled) {
      return null;
    }
    Objects.requireNonNull(workerRoot);
    Objects.requireNonNull(hostExecRoot);
    Objects.requireNonNull(outputs);
    Objects.requireNonNull(css);
    Objects.requireNonNull(cssBytes);
    Objects.requireNonNull(mapBytes);
    PathFragment map = PathFragment.create(css.getPathString() + ".map");
    if (cssBytes.length > MAX_BYTES
        || mapBytes.length > MAX_BYTES - cssBytes.length
        || outputs.files().size() != 2
        || !outputs.dirs().isEmpty()
        || !css.equals(outputs.files().get(css))
        || !map.equals(outputs.files().get(map))
        || css.isEmpty()
        || css.isAbsolute()
        || css.containsUplevelReferences()
        || OS.getCurrent() != OS.DARWIN) {
      return null;
    }
    if (!(hostExecRoot.getFileSystem() instanceof UnixFileSystem)
        || workerRoot.getFileSystem() != hostExecRoot.getFileSystem()
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || hostExecRoot.startsWith(workerRoot)
        || workerRoot.startsWith(hostExecRoot)) {
      throw new IOException("Unsafe inline output pair roots");
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before inline pair publication");
    }
    try {
      PairPublication publication =
          publishPairBytes(hostExecRoot.getPathString(), css.getPathString(), cssBytes, mapBytes, fault);
      if (publication == null) {
        throw new IOException("Native inline pair publication returned no result");
      }
      return publication;
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  // Exercises the JNI interruption check after staging, before the single publication syscall.
  static Publication interruptBeforeCommitForTesting(
      Path workerRoot, Path hostExecRoot, SandboxOutputs outputs, PathFragment output, byte[] bytes)
      throws IOException, InterruptedException {
    return tryPublishInternal(true, workerRoot, hostExecRoot, outputs, output, bytes, true);
  }

  private static Publication tryPublishInternal(
      boolean enabled,
      Path workerRoot,
      Path hostExecRoot,
      SandboxOutputs outputs,
      PathFragment output,
      byte[] bytes,
      boolean interruptForTesting)
      throws IOException, InterruptedException {
    if (!enabled) {
      return null;
    }
    Objects.requireNonNull(workerRoot);
    Objects.requireNonNull(hostExecRoot);
    Objects.requireNonNull(outputs);
    Objects.requireNonNull(output);
    Objects.requireNonNull(bytes);
    if (bytes.length > MAX_BYTES
        || outputs.files().size() != 1
        || !outputs.dirs().isEmpty()
        || !output.equals(outputs.files().get(output))
        || output.isEmpty()
        || output.isAbsolute()
        || output.containsUplevelReferences()
        || OS.getCurrent() != OS.DARWIN) {
      return null;
    }
    if (!(hostExecRoot.getFileSystem() instanceof UnixFileSystem)
        || workerRoot.getFileSystem() != hostExecRoot.getFileSystem()
        || !physicalDirectory(workerRoot)
        || !physicalDirectory(hostExecRoot)
        || hostExecRoot.startsWith(workerRoot)
        || workerRoot.startsWith(hostExecRoot)) {
      throw new IOException("Unsafe inline output roots");
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new InterruptedException("Interrupted before inline output publication");
    }
    try {
      Publication publication =
          publishBytes(hostExecRoot.getPathString(), output.getPathString(), bytes,
              interruptForTesting);
      if (publication == null) {
        throw new IOException("Native inline publication returned no result");
      }
      return publication;
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static native Publication publishBytes(
      String hostRoot, String relative, byte[] bytes, boolean interruptForTesting)
      throws NativePosixFilesException, InterruptedException;

  private static native void finishNative(Publication publication, int operation)
      throws NativePosixFilesException;

  private static native PairPublication publishPairBytes(
      String hostRoot, String relative, byte[] cssBytes, byte[] mapBytes, int fault)
      throws NativePosixFilesException, InterruptedException, PairPublication.RecoveryException;

  private static native void finishPairNative(PairPublication publication, int operation)
      throws NativePosixFilesException;
}
