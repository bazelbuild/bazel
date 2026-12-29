// Copyright 2018 The Bazel Authors. All rights reserved.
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

import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.sandbox.SandboxHelpers;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxContents;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import javax.annotation.Nullable;

/** Creates and manages the contents of a working directory of a persistent worker. */
final class WorkerExecRoot {
  private final Path workDir;
  private final Path execRoot;
  private final List<PathFragment> extraDirs;

  private final boolean useInMemoryTracking;
  @Nullable private SandboxContents sandboxContents;
  private boolean lastRequestPrepared = false;

  /**
   * Creates a new WorkerExecRoot.
   *
   * @param workDir The directory (workspace dir) that the worker will be executing in.
   * @param execRoot The exec root that the inputs are symlinks to.
   * @param extraDirs Directories that must survive sandbox cleanup, e.g. for things that are
   *     bind-mounted.
   */
  public WorkerExecRoot(
      Path workDir, Path execRoot, List<PathFragment> extraDirs, boolean useInMemoryTracking) {
    this.workDir = workDir;
    this.execRoot = execRoot;
    this.extraDirs = extraDirs;
    // Copies are not tracked, as a copy that is kept can be older than its source.
    this.useInMemoryTracking =
        useInMemoryTracking
            && workDir.getFileSystem().supportsSymbolicLinksNatively(workDir.asFragment());
  }

  public void createFileSystem(
      Set<PathFragment> workerFiles,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      TreeDeleter treeDeleter)
      throws IOException, InterruptedException {
    workDir.createDirectoryAndParents();

    // First compute all the inputs and directories that we need. This is based only on
    // `workerFiles`, `inputs` and `outputs` and won't do any I/O.
    Set<PathFragment> inputsToCreate = new LinkedHashSet<>();
    LinkedHashSet<PathFragment> dirsToCreate = new LinkedHashSet<>(extraDirs);
    SandboxHelpers.populateInputsAndDirsToCreate(
        ImmutableSet.of(),
        inputsToCreate,
        dirsToCreate,
        Iterables.concat(workerFiles, inputs.getFiles().keySet(), inputs.getSymlinks().keySet()),
        outputs);

    // If we have information about the previous contents of the sandbox, update it to reflect
    // filesystem changes that have happened in the interim, to speed up the cleanup process below.
    // TODO(tjgq): Consider doing this asynchronously in between worker invocations.
    if (sandboxContents != null) {
      if (!lastRequestPrepared) {
        // It may have recorded a directory's change time without cleaning everything below it.
        sandboxContents.takeChangeTimes(null);
      }
      lastRequestPrepared = false;
      // Taken before the first read, so that a late write of the worker is found at the next
      // request if it is missed now.
      long timestamp = takeTimestamp();
      Set<PathFragment> neededDirs = new HashSet<>();
      for (PathFragment dir : dirsToCreate) {
        for (var parent = dir; parent != null && neededDirs.add(parent); ) {
          parent = parent.getParentDirectory();
        }
      }
      SandboxHelpers.updateContentMap(
          workDir.getParentDirectory(),
          workDir,
          execRoot,
          timestamp,
          sandboxContents,
          /* isNeededDir= */ dir ->
              dir.startsWith(workDir) && neededDirs.contains(dir.relativeTo(workDir)));
    }

    // Then do a full traversal of the parent directory of `workDir`. This will use what we computed
    // above, delete anything unnecessary and update `inputsToCreate`/`dirsToCreate` if something is
    // can be left without changes (e.g., a symlink that already points to the right destination).
    // The traversal starts at the parent directory because that is where the sandbox contents map
    // is rooted; `workDir` is its only entry.
    SandboxHelpers.cleanExisting(
        workDir.getParentDirectory(),
        inputs,
        inputsToCreate,
        dirsToCreate,
        workDir,
        treeDeleter,
        execRoot,
        sandboxContents);

    // Finally, create anything that is still missing. This is non-strict only for historical
    // reasons, we haven't seen what would break if we make it strict.
    SandboxHelpers.createDirectories(dirsToCreate, workDir, /* strict= */ false);
    createInputs(inputsToCreate, inputs, workDir);

    // Track the sandbox contents in memory. This makes the cleanup faster in subsequent runs.
    if (useInMemoryTracking) {
      SandboxContents contents =
          SandboxHelpers.createContentMap(workDir, execRoot, inputs, outputs);
      if (sandboxContents == null) {
        // The worker process hasn't been started yet.
        SandboxHelpers.recordChangeTimes(workDir.getParentDirectory(), contents, takeTimestamp());
      } else {
        contents.takeChangeTimes(sandboxContents);
      }
      sandboxContents = contents;
      lastRequestPrepared = true;
    }
  }

  private long takeTimestamp() throws IOException {
    return SandboxHelpers.takeContentMapTimestamp(
        workDir.getParentDirectory().getParentDirectory());
  }

  static void createInputs(Iterable<PathFragment> inputsToCreate, SandboxInputs inputs, Path dir)
      throws IOException, InterruptedException {
    for (PathFragment fragment : inputsToCreate) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path key = dir.getRelative(fragment);
      if (inputs.getFiles().containsKey(fragment)) {
        Path fileDest = inputs.getFiles().get(fragment);
        if (fileDest != null) {
          key.createSymbolicLink(fileDest);
        } else {
          FileSystemUtils.createEmptyFile(key);
        }
      } else if (inputs.getSymlinks().containsKey(fragment)) {
        PathFragment symlinkDest = inputs.getSymlinks().get(fragment);
        if (symlinkDest != null) {
          key.createSymbolicLink(symlinkDest);
        }
      }
    }
  }

  public void copyOutputs(Path execRoot, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    SandboxHelpers.moveOutputs(outputs, workDir, execRoot);
  }
}
