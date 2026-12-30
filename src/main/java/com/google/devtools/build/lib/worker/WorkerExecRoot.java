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
import com.google.devtools.build.lib.sandbox.SandboxHelpers.EditTimestamp;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxContents;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerInputStore.FileVersion;
import com.google.devtools.build.lib.worker.WorkerInputStore.StoredFile;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Predicate;
import javax.annotation.Nullable;

/** Creates and manages the contents of a working directory of a persistent worker. */
final class WorkerExecRoot {
  private final Path workDir;
  private final Path execRoot;
  private final List<PathFragment> extraDirs;
  private final WorkerInputStore inputStore;

  /** The files in {@link #workDir} that are hard links into {@link #inputStore}. */
  private final Map<PathFragment, StoredFile> storedInputs = new ConcurrentHashMap<>();

  private final boolean useInMemoryTracking;
  private boolean cleared = false;
  @Nullable private SandboxContents sandboxContents;
  private long sandboxContentsTimestamp;

  /**
   * Creates a new WorkerExecRoot.
   *
   * @param workDir The directory (workspace dir) that the worker will be executing in.
   * @param execRoot The exec root that the inputs are symlinks to.
   * @param extraDirs Directories that must survive sandbox cleanup, e.g. for things that are
   *     bind-mounted.
   * @param inputStore Where the inputs are hard linked from if the file system would copy them
   *     instead of creating symlinks.
   */
  public WorkerExecRoot(
      Path workDir,
      Path execRoot,
      List<PathFragment> extraDirs,
      boolean useInMemoryTracking,
      WorkerInputStore inputStore) {
    this.workDir = workDir;
    this.execRoot = execRoot;
    this.extraDirs = extraDirs;
    this.useInMemoryTracking = useInMemoryTracking;
    this.inputStore = inputStore;
  }

  public void createFileSystem(
      Set<PathFragment> workerFiles,
      SandboxInputs inputs,
      SandboxOutputs outputs,
      TreeDeleter treeDeleter)
      throws IOException, InterruptedException {
    if (!cleared) {
      // A directory left by an earlier worker with the same ID (e.g. of a killed server, or one
      // whose workDir could not be deleted) must not be reused: cleanExisting would keep its
      // copies of inputs if they look unchanged, but they may belong to a different worker.
      workDir.getParentDirectory().deleteTree();
      cleared = true;
    }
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

    EditTimestamp editTimestamp = newEditTimestamp();
    SandboxHelpers.StagedCopyChecker stagedCopyChecker =
        (copy, input, target) -> {
          StoredFile storedInput = storedInputs.get(input);
          if (storedInput != null) {
            // DigestUtils would read the file again for each worker that has a link to it.
            return storedInput.hasContents(inputs.getInputMetadata(input))
                && storedInput.isUnmodifiedLink(copy, editTimestamp);
          }
          return SandboxHelpers.isUnchangedCopy(
              copy, input, target, inputs, workerFiles, editTimestamp);
        };

    try {
      deleteOldStoredInputs(inputs, editTimestamp);

      // If we have information about the previous contents of the sandbox, update it to reflect
      // filesystem changes that have happened in the interim, to speed up the cleanup process
      // below.
      // TODO(tjgq): Consider doing this asynchronously in between worker invocations.
      if (sandboxContents != null) {
        SandboxHelpers.updateContentMap(
            workDir.getParentDirectory(), sandboxContentsTimestamp, sandboxContents);
      }

      // Then do a full traversal of the parent directory of `workDir`. This will use what we
      // computed above, delete anything unnecessary and update `inputsToCreate`/`dirsToCreate` if
      // something is can be left without changes (e.g., a symlink that already points to the right
      // destination). The traversal starts at the parent directory because that is where the
      // sandbox contents map is rooted; `workDir` is its only entry.
      SandboxHelpers.cleanExisting(
          workDir.getParentDirectory(),
          inputs,
          inputsToCreate,
          dirsToCreate,
          workDir,
          treeDeleter,
          execRoot,
          sandboxContents,
          stagedCopyChecker);
    } catch (InterruptedIOException e) {
      throw e;
    } catch (IOException e) {
      throw new StaleSandboxException(e);
    }

    // Finally, create anything that is still missing. This is non-strict only for historical
    // reasons, we haven't seen what would break if we make it strict.
    SandboxHelpers.createDirectories(dirsToCreate, workDir, /* strict= */ false);
    releaseStoredInputsExcept(
        input -> inputs.getFiles().containsKey(input) && !inputsToCreate.contains(input));
    if (!workDir.getFileSystem().supportsSymbolicLinksNatively(workDir.asFragment())) {
      linkStoredInputs(inputsToCreate, inputs, editTimestamp);
    }
    createInputs(inputsToCreate, inputs, workDir);

    // Track the sandbox contents in memory. This makes the cleanup faster in subsequent runs.
    if (useInMemoryTracking) {
      sandboxContents = SandboxHelpers.createContentMap(workDir, execRoot, inputs, outputs);
      sandboxContentsTimestamp =
          SandboxHelpers.takeContentMapTimestamp(workDir.getParentDirectory());
    }
  }

  private EditTimestamp newEditTimestamp() {
    return new EditTimestamp(workDir.getParentDirectory());
  }

  /** Deletes the links that aren't needed anymore, as far as {@link #inputStore} can do that. */
  private void deleteOldStoredInputs(SandboxInputs inputs, EditTimestamp timestamp)
      throws IOException, InterruptedException {
    for (Iterator<Map.Entry<PathFragment, StoredFile>> it = storedInputs.entrySet().iterator();
        it.hasNext(); ) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Map.Entry<PathFragment, StoredFile> storedInput = it.next();
      PathFragment input = storedInput.getKey();
      StoredFile file = storedInput.getValue();
      if (!file.hasContents(inputs.getInputMetadata(input))
          && inputStore.deleteLink(file, workDir.getRelative(input), timestamp)) {
        it.remove();
      }
    }
  }

  /** Creates and removes those of {@code inputsToCreate} that {@link #inputStore} can link. */
  private void linkStoredInputs(
      Set<PathFragment> inputsToCreate, SandboxInputs inputs, EditTimestamp timestamp)
      throws IOException, InterruptedException {
    for (Iterator<PathFragment> it = inputsToCreate.iterator(); it.hasNext(); ) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      PathFragment input = it.next();
      Path source = inputs.getFiles().get(input);
      if (source == null) {
        continue;
      }
      StoredFile storedInput =
          inputStore.createLink(
              workDir.getRelative(input), source, inputs.getInputMetadata(input), timestamp);
      if (storedInput != null) {
        storedInputs.put(input, storedInput);
        it.remove();
      }
    }
  }

  /** Must be called after {@link #workDir} was deleted. */
  void releaseStoredInputs() {
    releaseStoredInputsExcept(input -> false);
  }

  private void releaseStoredInputsExcept(Predicate<PathFragment> isStillStaged) {
    storedInputs
        .entrySet()
        .removeIf(
            storedInput -> {
              if (isStillStaged.test(storedInput.getKey())) {
                return false;
              }
              inputStore.release(storedInput.getValue());
              return true;
            });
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

  /**
   * Moves the outputs of the current request to {@code execRoot}.
   *
   * @throws IOException also if an input was modified, which reaches the sandboxes of all workers
   *     that have a link to it. The hermetic Linux sandbox checks this too.
   */
  public void copyOutputs(Path execRoot, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    Set<FileVersion> inputVersions = new HashSet<>();
    EditTimestamp editTimestamp = newEditTimestamp();
    for (Map.Entry<PathFragment, StoredFile> storedInput : storedInputs.entrySet()) {
      if (storedInput.getValue().wasModified(editTimestamp)) {
        throw new IOException(
            "input dependency " + storedInput.getKey() + " was modified during execution.");
      }
      inputVersions.add(storedInput.getValue().version());
    }
    // Windows has no node IDs here, but an output that is a hard link to an input has its size and
    // modification time. Any other output with the same ones is only copied needlessly.
    SandboxHelpers.moveOutputs(
        outputs,
        workDir,
        execRoot,
        inputVersions.isEmpty()
            ? SandboxHelpers.SharedFileChecker.NONE_SHARED
            : stat -> inputVersions.contains(FileVersion.of(stat)));
  }
}
