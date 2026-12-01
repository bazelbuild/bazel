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

import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.Objects;

/** Opt-in publication of one small, already-collected worker response, without reading worker out/. */
public final class DarwinCloneWorkerInlineOutputs {
  private static final int MAX_BYTES = 1024 * 1024;

  private DarwinCloneWorkerInlineOutputs() {}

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
}
