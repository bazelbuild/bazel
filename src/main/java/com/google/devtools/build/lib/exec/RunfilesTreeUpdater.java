// Copyright 2019 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.exec;

import com.google.common.base.Throwables;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.RunfilesTreeInUseEvent;
import com.google.devtools.build.lib.analysis.RunfilesSupport;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.nio.file.DirectoryNotEmptyException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.concurrent.ThreadSafe;

/**
 * Utility used in local execution to create a runfiles tree if {@code --nobuild_runfile_links} has
 * been specified.
 *
 * <p>It is safe to call {@link #updateRunfiles} concurrently.
 */
@ThreadSafe
public class RunfilesTreeUpdater {
  private final Path execRoot;
  private final ExtendedEventHandler eventHandler;

  /**
   * Deduplicates multiple attempts to update the same runfiles tree.
   *
   * <p>Attempts may occur concurrently, e.g. if multiple local actions have the same input.
   *
   * <p>The presence of an entry in the map signifies that an earlier attempt to update the
   * corresponding runfiles tree was started, and will (have) set the future upon completion. The
   * future is set to false if the tree has to be updated again by the next spawn that uses it, in
   * which case the entry has been removed.
   */
  private final ConcurrentHashMap<PathFragment, CompletableFuture<Boolean>> updatedTrees =
      new ConcurrentHashMap<>();

  public RunfilesTreeUpdater(Path execRoot, ExtendedEventHandler eventHandler) {
    this.execRoot = execRoot;
    this.eventHandler = eventHandler;
  }

  /**
   * Creates or updates input runfiles trees for a spawn.
   *
   * <p>The spawn's inputs should be prefetched first. Where symlinks to files are emulated by
   * copies, a file that doesn't exist yet can't be accessed through the tree.
   */
  public void updateRunfiles(Iterable<RunfilesTree> runfilesTrees)
      throws ExecException, IOException, InterruptedException {
    for (RunfilesTree tree : runfilesTrees) {
      if (tree.isBuildRunfileLinks()) {
        continue;
      }
      while (!updateOrAwait(tree)) {
        // Some files didn't exist at the earlier attempt, which was made for a spawn whose inputs
        // weren't prefetched, such as a local one tagged with disable-local-prefetch. They may have
        // been prefetched for this spawn.
      }
    }
  }

  /**
   * Updates a runfiles tree or waits for an earlier attempt to do so.
   *
   * @return false if there was an earlier attempt that left the tree incomplete
   */
  private boolean updateOrAwait(RunfilesTree tree)
      throws ExecException, IOException, InterruptedException {
    PathFragment runfilesDir = tree.getExecPath();
    var freshFuture = new CompletableFuture<Boolean>();
    CompletableFuture<Boolean> priorFuture = updatedTrees.putIfAbsent(runfilesDir, freshFuture);

    if (priorFuture == null) {
      // We are the first attempt; update the runfiles tree and mark the future complete.
      try {
        boolean complete = updateRunfilesTree(tree);
        if (!complete) {
          // Remove the entry first so that those who wait for the future don't find it again.
          updatedTrees.remove(runfilesDir);
        }
        freshFuture.complete(complete);
        return true;
      } catch (Exception e) {
        freshFuture.completeExceptionally(e);
        throw e;
      }
    }

    // There was a previous attempt; wait for it to complete.
    try {
      return priorFuture.join();
    } catch (CompletionException e) {
      Throwable cause = e.getCause();
      if (cause != null) {
        Throwables.throwIfInstanceOf(cause, ExecException.class);
        Throwables.throwIfInstanceOf(cause, IOException.class);
        Throwables.throwIfInstanceOf(cause, InterruptedException.class);
        Throwables.throwIfUnchecked(cause);
      }
      throw new AssertionError("Unexpected exception", e);
    }
  }

  /**
   * Updates a runfiles tree.
   *
   * @return whether the tree is complete, see {@link SymlinkTreeHelper#createRunfilesSymlinks}
   */
  private boolean updateRunfilesTree(RunfilesTree tree) throws IOException, ExecException {
    Path runfilesDir = execRoot.getRelative(tree.getExecPath());
    Path inputManifest =
        execRoot.getRelative(RunfilesSupport.inputManifestExecPath(tree.getExecPath()));
    if (!inputManifest.exists()) {
      return true;
    }
    // If SymlinkTreeAction created the tree in an earlier build with --build_runfile_links, it has
    // to run again in the next one. This comes first so that it also applies if the update is
    // interrupted.
    execRoot.getRelative(RunfilesSupport.treeStampPath(tree.getExecPath())).delete();

    Path outputManifest =
        execRoot.getRelative(RunfilesSupport.outputManifestExecPath(tree.getExecPath()));

    SymlinkTreeHelper helper = new SymlinkTreeHelper(inputManifest, outputManifest, runfilesDir);

    if (!runfilesDir.exists()) {
      runfilesDir.createDirectoryAndParents();
    }

    return switch (tree.getSymlinksMode()) {
      case CREATE -> {
        // Don't skip the update if the output manifest matches the input manifest: it only lists
        // paths, so it stays the same when a runfile that was copied is edited. The helper leaves
        // everything that is up to date untouched.

        // The output manifest is linked in the same way as the runfiles. If it is a regular file
        // even though symlinks are supported, the tree was created without
        // --windows_enable_symlinks.
        if (!helper.requiresExistingFileTargets() && outputManifest.isFile(Symlinks.NOFOLLOW)) {
          deleteCopies(runfilesDir, outputManifest);
        }
        try {
          yield createLinks(helper, tree);
        } catch (ExecException e) {
          if (!helper.requiresExistingFileTargets() || !mayBeDueToFileInUse(e)) {
            throw e;
          }
          // An idle persistent worker may run or have loaded an outdated copy, which Windows then
          // can't delete.
          eventHandler.post(new RunfilesTreeInUseEvent(tree.getExecPath()));
          try {
            yield createLinks(helper, tree);
          } catch (ExecException retryException) {
            retryException.addSuppressed(e);
            throw retryException;
          }
        }
      }
      case SKIP -> {
        helper.createMinimalRunfilesDirectory();
        yield true;
      }
    };
  }

  private static boolean createLinks(SymlinkTreeHelper helper, RunfilesTree tree)
      throws ExecException {
    boolean complete = helper.createRunfilesSymlinks(tree.getMapping());
    helper.linkManifest();
    return complete;
  }

  /**
   * Deletes the files and links in a tree of copies, since the helper would keep a copy in place of
   * an empty file and a junction to a file.
   *
   * <p>The output manifest is left to the helper so that the tree is still recognized as one of
   * copies if a file can't be deleted because it is in use. Directories are left to it as well, as
   * they may be the working directory of a program started by {@code bazel run}.
   */
  private static void deleteCopies(Path runfilesDir, Path outputManifest) throws IOException {
    for (Path path :
        FileSystemUtils.traverseTree(
            runfilesDir,
            path -> !path.equals(outputManifest) && !path.isDirectory(Symlinks.NOFOLLOW))) {
      path.delete();
    }
  }

  /**
   * Returns whether the update may have failed because a file in the tree is in use.
   *
   * <p>Windows reports this in the same way as missing permissions. A directory can also appear to
   * be non-empty while a deleted file in it is still open.
   */
  private static boolean mayBeDueToFileInUse(ExecException e) {
    return Throwables.getCausalChain(e).stream()
        .anyMatch(
            cause ->
                cause instanceof AccessDeniedException
                    || cause instanceof DirectoryNotEmptyException);
  }
}
