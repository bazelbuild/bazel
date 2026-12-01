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

import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;

/** Atomic directory exchange for a private, read-only input tree of a retained Darwin worker. */
public final class DarwinCloneWorkerInputSwap {
  private static final String STAGE_PREFIX = ".bazel-clone-worker-inputs-stage-";

  private DarwinCloneWorkerInputSwap() {}

  /**
   * Exchanges {@code workerRoot/inputs} with a fully prepared staging directory next to the
   * worker. After a successful exchange, {@code stagedInputs} holds the previous input tree.
   *
   * <p>The caller must stage independent, checked APFS clones with only contained symlinks, keep
   * the worker's cwd outside both exchanged directories, and install a process-lifetime policy
   * that denies worker writes to both inputs and the staging sibling. A response does not by
   * itself establish process quiescence. This primitive does not start or enable a worker.
   */
  public static void publish(Path workerBase, Path workerRoot, Path stagedInputs)
      throws IOException {
    if (OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != workerRoot.getFileSystem()
        || workerBase.getFileSystem() != stagedInputs.getFileSystem()
        || !workerRoot.getParentDirectory().equals(workerBase)
        || !stagedInputs.getParentDirectory().equals(workerBase)
        || !stagedInputs.getBaseName().startsWith(STAGE_PREFIX)
        || !isPhysicalDirectory(workerBase)
        || !isPhysicalDirectory(workerRoot)
        || !isPhysicalDirectory(stagedInputs)
        || !isPhysicalDirectory(workerRoot.getChild("inputs"))) {
      throw new IOException("Unsafe clone-private worker input swap roots");
    }
    try {
      swapDirectories(
          workerBase.getPathString(),
          workerRoot.getRelative("inputs").relativeTo(workerBase).getPathString(),
          stagedInputs.relativeTo(workerBase).getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  /** Deletes the old input tree left at the staging sibling without following a substituted link. */
  public static void disposeOldInputs(Path workerBase, Path stagedInputs) throws IOException {
    if (OS.getCurrent() != OS.DARWIN
        || !(workerBase.getFileSystem() instanceof UnixFileSystem)
        || workerBase.getFileSystem() != stagedInputs.getFileSystem()
        || !stagedInputs.getParentDirectory().equals(workerBase)
        || !stagedInputs.getBaseName().startsWith(STAGE_PREFIX)
        || !isPhysicalDirectory(workerBase)) {
      throw new IOException("Unsafe old clone-private worker input directory");
    }
    try {
      deleteStagedDirectory(
          workerBase.getPathString(), stagedInputs.relativeTo(workerBase).getPathString());
    } catch (NativePosixFilesException e) {
      throw new IOException(e.getMessage(), e);
    }
  }

  private static boolean isPhysicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static native void swapDirectories(String base, String active, String staged)
      throws NativePosixFilesException;

  private static native void deleteStagedDirectory(String base, String staged)
      throws NativePosixFilesException;
}
