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
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.HashSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/** Output-only adapter for the clone sandbox's validated native promotion and rollback. */
public final class DarwinCloneWorkerOutputs {
  private static final int MAX_DIRECT_FILES = 256;
  private static final int MAX_DIRECT_ENTRIES = 2 * MAX_DIRECT_FILES + 2;
  private static final long MAX_DIRECT_BYTES = 512L * 1024 * 1024;

  private DarwinCloneWorkerOutputs() {}

  /** Checks the complete stopped-worker compartment, including extra names and hardlink aliases. */
  public static void validateDirectFiles(Path workerRoot, SandboxOutputs outputs)
      throws IOException {
    if (!outputs.dirs().isEmpty()) {
      throw new IOException("Clone-private direct files cannot declare a directory");
    }
    validateDirectOutputs(workerRoot, outputs);
  }

  /** Checks every node below a single declared tree or the existing direct-file set. */
  public static void validateDirectOutputs(Path workerRoot, SandboxOutputs outputs)
      throws IOException {
    inspectDirectOutputs(workerRoot, outputs, /* requireAll= */ true);
  }

  private static Set<String> inspectDirectOutputs(
      Path workerRoot, SandboxOutputs outputs, boolean requireAll) throws IOException {
    Path out = workerRoot.getChild("out");
    if (!isPhysicalDirectory(workerRoot) || !isPhysicalDirectory(out)
        || (outputs.files().isEmpty() && outputs.dirs().isEmpty())
        || outputs.files().size() > MAX_DIRECT_FILES
        || outputs.dirs().size() > 1
        || (!outputs.files().isEmpty() && !outputs.dirs().isEmpty())) {
      throw new IOException("Unsafe clone-private direct output compartment");
    }
    Set<String> files = new HashSet<>();
    Set<String> directories = new HashSet<>();
    for (var entry : outputs.files().entrySet()) {
      requireRelativeOutput(entry);
      if (!entry.getKey().equals(entry.getValue())) {
        throw new IOException("Clone-private direct output is not a direct file");
      }
      files.add(entry.getKey().getPathString());
      for (PathFragment parent = entry.getKey().getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        directories.add(parent.getPathString());
      }
    }
    String tree = null;
    for (var entry : outputs.dirs().entrySet()) {
      requireRelativeOutput(entry);
      if (!entry.getKey().equals(entry.getValue())) {
        throw new IOException("Clone-private output tree is not direct");
      }
      tree = entry.getKey().getPathString();
      for (PathFragment parent = entry.getKey().getParentDirectory(); !parent.isEmpty();
          parent = parent.getParentDirectory()) {
        directories.add(parent.getPathString());
      }
    }
    String treeRoot = tree;
    Set<String> found = new HashSet<>();
    long[] totalBytes = {0};
    int[] entries = {0};
    int[] treeFiles = {0};
    boolean[] foundTree = {false};
    DarwinCloneWorkerTreeScan.visitBounded(
        out,
        treeRoot == null ? DarwinCloneWorkerTreeScan.MAX_ENTRIES : MAX_DIRECT_ENTRIES,
        (relative, metadata) -> {
          if ((treeRoot != null && ++entries[0] > MAX_DIRECT_ENTRIES)
              || relative.length() > 2048) {
            throw new IOException("Clone-private direct output tree exceeds its bounds");
          }
          int kind = (int) (metadata.mode() & 0170000);
          if (relative.isEmpty()) {
            if (kind != 0040000) {
              throw new IOException("Clone-private output root changed type");
            }
          } else if (directories.contains(relative)) {
            if (kind != 0040000) {
              throw new IOException("Clone-private output parent is not a directory: " + relative);
            }
          } else if (files.contains(relative)
              || (treeRoot != null && relative.startsWith(treeRoot + "/") && kind != 0040000)) {
            if (kind != 0100000
                || metadata.nlink() != 1
                || metadata.size() < 0
                || metadata.size() > MAX_DIRECT_BYTES - totalBytes[0]
                || ++treeFiles[0] > MAX_DIRECT_FILES) {
              throw new IOException("Unsafe clone-private direct file: " + relative);
            }
            totalBytes[0] += metadata.size();
            found.add(relative);
          } else if (treeRoot != null
              && (relative.equals(treeRoot) || relative.startsWith(treeRoot + "/"))) {
            if (kind != 0040000) {
              throw new IOException("Clone-private output tree changed type: " + relative);
            }
            foundTree[0] |= relative.equals(treeRoot);
          } else {
            throw new IOException("Undeclared clone-private output: " + relative);
          }
          return true;
        });
    if (requireAll && (!found.containsAll(files) || (treeRoot != null && !foundTree[0]))) {
      throw new IOException("Missing clone-private direct output");
    }
    return found;
  }

  /** Only call while the worker is stopped, after successful publication or before reuse. */
  public static void clearOut(Path workerRoot) throws IOException {
    Path out = workerRoot.getChild("out");
    if (!isPhysicalDirectory(workerRoot) || !isPhysicalDirectory(out)) {
      throw new IOException("Unsafe clone-private output cleanup root");
    }
    DarwinCloneWorkerTreeScan.visitBounded(out, MAX_DIRECT_ENTRIES, (relative, metadata) -> {
      if ((metadata.mode() & 0170000) != 0040000) {
        throw new IOException("Unexpected clone-private output before cleanup: " + relative);
      }
      return true;
    });
    out.deleteTree();
    out.createDirectory();
  }

  /** Matches inline output permissions while the validated worker is stopped. */
  public static void prepareDirectFileModes(
      Path workerRoot, Path hostExecRoot, SandboxOutputs outputs) throws IOException {
    Set<String> files = inspectDirectOutputs(workerRoot, outputs, /* requireAll= */ true);
    if (!outputs.dirs().isEmpty()) {
      // A TreeArtifact replaces its previous directory as a unit, including leaf file modes.
      return;
    }
    for (String relative : files) {
      PathFragment name = PathFragment.create(relative);
      Path destination = hostExecRoot.getRelative(name);
      FileStatus old = destination.statIfFound(Symlinks.NOFOLLOW);
      if (old != null) {
        if (!old.isFile()) {
          throw new IOException("Existing clone-private output is not a file: " + destination);
        }
        int mode;
        try {
          mode = DarwinCloneWorkerInlineOutputs.checkedOldMode(
              hostExecRoot.getPathString(), name.getPathString());
        } catch (NativePosixFilesException e) {
          throw new IOException("Unsafe existing clone-private output: " + destination, e);
        }
        if ((mode & (0400 | 07000)) != 0400) {
          throw new IOException("Unsupported clone-private output permissions: " + destination);
        }
        workerRoot.getRelative("out/" + name.getPathString()).chmod(mode);
      }
    }
  }

  /** Allows only still-present declared sources when clone staging could not unlink them. */
  public static void clearPublishedOut(Path workerRoot, SandboxOutputs outputs) throws IOException {
    inspectDirectOutputs(workerRoot, outputs, /* requireAll= */ false);
    Path out = workerRoot.getChild("out");
    out.deleteTree();
    out.createDirectory();
  }

  /**
   * Promotes declared outputs from a private worker execroot to the host execroot.
   *
   * <p>This does not launch or confine a worker. The caller must own the physical private tree,
   * supply the complete inputs and outputs of the completed request, hold the output lock, and
   * ensure the worker and its descendants cannot write to the private tree during promotion.
   * Cancelled requests must never call this method. It must not be paired with generic worker
   * input symlinks or {@link SandboxHelpers#moveOutputs}.
   *
   * <p>{@code privateExecRoot} must be {@code workerRoot/execroot/<workspace>}. The native staging
   * directory is a sibling of {@code workerRoot}, outside the worker's writable policy tree.
   */
  public static void promote(
      Path workerRoot,
      Path privateExecRoot,
      Path hostExecRoot,
      SandboxInputs inputs,
      SandboxOutputs outputs)
      throws IOException, InterruptedException {
    if (!privateExecRoot.getParentDirectory().equals(workerRoot.getChild("execroot"))) {
      throw new IOException("Unsafe clone-private worker output execroot");
    }
    promoteFromPrivateRoot(workerRoot, privateExecRoot, hostExecRoot, inputs, outputs);
  }

  /**
   * Promotes outputs from a disjoint writable {@code workerRoot/out} compartment.
   *
   * <p>This is not a live-worker output snapshot: the caller must ensure the worker and all its
   * descendants cannot write to {@code outRoot} for the entire promotion, including through
   * previously opened file descriptors. A WorkResponse alone is not evidence of that condition.
   * The cwd and read-only input compartments are never promoted.
   */
  public static void promoteFromOutRoot(
      Path workerRoot,
      Path outRoot,
      Path hostExecRoot,
      SandboxInputs inputs,
      SandboxOutputs outputs)
      throws IOException, InterruptedException {
    if (!outRoot.equals(workerRoot.getChild("out"))) {
      throw new IOException("Unsafe clone-private worker output compartment");
    }
    promoteFromPrivateRoot(workerRoot, outRoot, hostExecRoot, inputs, outputs);
  }

  private static void promoteFromPrivateRoot(
      Path workerRoot,
      Path privateRoot,
      Path hostExecRoot,
      SandboxInputs inputs,
      SandboxOutputs outputs)
      throws IOException, InterruptedException {
    Objects.requireNonNull(inputs);
    Objects.requireNonNull(outputs);
    if (workerRoot.getFileSystem() != privateRoot.getFileSystem()
        || workerRoot.getFileSystem() != hostExecRoot.getFileSystem()
        || !isPhysicalDirectory(workerRoot)
        || !isPhysicalDirectory(privateRoot)
        || !isPhysicalDirectory(hostExecRoot)
        || overlaps(workerRoot, hostExecRoot)) {
      throw new IOException("Unsafe clone-private worker output roots");
    }
    for (Map.Entry<PathFragment, PathFragment> output : outputs.files().entrySet()) {
      requireRelativeOutput(output);
    }
    for (Map.Entry<PathFragment, PathFragment> output : outputs.dirs().entrySet()) {
      requireRelativeOutput(output);
    }
    new ContainedCopyingSandboxedSpawn(
            workerRoot,
            privateRoot,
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
        .copyRequiredOutputs(hostExecRoot);
  }

  private static boolean isPhysicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute()
        && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static boolean overlaps(Path first, Path second) {
    return first.startsWith(second) || second.startsWith(first);
  }

  private static void requireRelativeOutput(Map.Entry<PathFragment, PathFragment> output)
      throws IOException {
    if (invalidRelative(output.getKey()) || invalidRelative(output.getValue())) {
      throw new IOException("Unsafe clone-private worker output: " + output);
    }
  }

  private static boolean invalidRelative(PathFragment path) {
    return path == null || path.isEmpty() || path.isAbsolute() || path.containsUplevelReferences();
  }
}
