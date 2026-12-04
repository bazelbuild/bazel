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
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.Map;
import java.util.Objects;

/** Output-only adapter for the clone sandbox's validated native promotion and rollback. */
public final class DarwinCloneWorkerOutputs {
  private DarwinCloneWorkerOutputs() {}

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
        .copyOutputs(hostExecRoot);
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
