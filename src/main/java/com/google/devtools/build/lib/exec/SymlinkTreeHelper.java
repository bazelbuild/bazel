// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.exec;

import static com.google.common.base.Preconditions.checkArgument;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.EnvironmentalExecException;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.FilesetOutputSymlink;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.server.FailureDetails.Execution.Code;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.HashMap;
import java.util.Map;
import javax.annotation.Nullable;

/**
 * Helper class responsible for the symlink tree creation. Used to generate runfiles and fileset
 * symlink farms.
 */
public final class SymlinkTreeHelper {

  private static final PathFragment MAIN_REPO_DIR_NAME_FRAGMENT =
      PathFragment.create(LabelConstants.MAIN_REPO_DIR_NAME);

  private final Path inputManifest;
  private final Path outputManifest;
  private final Path symlinkTreeRoot;
  private final SharedRunfilesCopies sharedCopies;

  /**
   * Creates SymlinkTreeHelper instance. Can be used independently of SymlinkTreeAction.
   *
   * @param inputManifest exec path to the input runfiles manifest
   * @param outputManifest path to the output runfiles manifest
   * @param symlinkTreeRoot the root of the symlink tree to be created
   * @param sharedCopies the copies of files in other runfiles trees, used if the file system
   *     emulates symlinks to files with copies
   */
  public SymlinkTreeHelper(
      Path inputManifest,
      Path outputManifest,
      Path symlinkTreeRoot,
      SharedRunfilesCopies sharedCopies) {
    // Do not indirect paths through overlay filesystems (such as the action filesystem or a
    // snapshotting filesystem), for a few reasons:
    // (1) we always want to create the symlinks on disk, even if the overlay filesystem creates
    //     them in memory (at the time of writing, no action filesystem implementations do so, but
    //     this may change in the future).
    // (2) current action filesystem implementations are not a true overlay filesystem, so errors
    //     might occur in an incremental build when the parent directory of a symlink exists on disk
    //     but not in memory (see https://github.com/bazelbuild/bazel/issues/24867).
    // (3) Changes made to a file referenced by a symlink tree should be reflected in the symlink
    //     tree without having to rebuild. Therefore, if a snapshotting file system is used, we must
    //     use the underlying non-snapshotting file system instead to create the symlink tree.
    this.inputManifest = inputManifest.forHostFileSystem();
    this.outputManifest = outputManifest.forHostFileSystem();
    this.symlinkTreeRoot = symlinkTreeRoot.forHostFileSystem();
    this.sharedCopies = sharedCopies;
  }

  interface TargetPathFunction<T> {
    /** Obtains a symlink target path from a T. */
    PathFragment get(T target) throws IOException;
  }

  private interface EntryCreator<T> {
    /** Creates a symlink, or what the file system emulates it with, from a T. */
    void create(Path entry, T target) throws IOException;
  }

  /**
   * Returns whether the file system requires the targets of symlinks to regular files to exist when
   * the symlinks are created.
   *
   * <p>This is the case on Windows unless {@code --windows_enable_symlinks} is set: the file system
   * emulates symlinks to files with copies, which requires the file to be present, and would
   * otherwise fall back to creating a junction, which can't be used to access a file.
   */
  public boolean requiresExistingFileTargets() {
    return !symlinkTreeRoot
        .getFileSystem()
        .supportsSymbolicLinksNatively(symlinkTreeRoot.asFragment());
  }

  /** Creates a symlink tree for a fileset by making VFS calls. */
  public void createFilesetSymlinks(Map<PathFragment, PathFragment> symlinkMap)
      throws ExecException {
    createSymlinks(symlinkMap, (path) -> path, Path::createSymbolicLink);
  }

  /** Creates a symlink tree for a runfiles by making VFS calls. */
  public void createRunfilesSymlinks(Map<PathFragment, Artifact> symlinks) throws ExecException {
    TargetPathFunction<Artifact> targetPathFn =
        (artifact) ->
            artifact.isSymlink()
                // Unresolved symlinks are created textually.
                ? artifact.getPath().readSymbolicLink()
                : artifact.getPath().asFragment();
    boolean fileSymlinksAreCopies = requiresExistingFileTargets();
    createSymlinks(
        symlinks,
        targetPathFn,
        (entry, artifact) -> {
          if (fileSymlinksAreCopies && canShareCopy(artifact)) {
            PathFragment target = targetPathFn.get(artifact);
            // With --experimental_sibling_repository_layout, the path of a file in an external
            // repository doesn't end with its exec path.
            PathFragment execPath = artifact.getExecPath();
            sharedCopies.create(entry, target, target.endsWith(execPath) ? execPath : target);
          } else {
            entry.createSymbolicLink(targetPathFn.get(artifact));
          }
        });
  }

  /**
   * Returns whether the runfiles trees can share one read-only copy of the file.
   *
   * <p>Source files of the main repository are excluded, since tests may edit their test data or a
   * copy of it that has the same attributes. They are usually small. Action outputs are read-only
   * anyway, and nothing should edit an external repository.
   */
  private static boolean canShareCopy(Artifact artifact) {
    return !artifact.isSymlink()
        && !artifact.isDirectory()
        && (!artifact.isSourceArtifact() || artifact.getRoot().isExternal());
  }

  /** Creates a symlink tree. */
  private <T> void createSymlinks(
      Map<PathFragment, T> symlinkMap,
      TargetPathFunction<T> targetPathFn,
      EntryCreator<T> entryCreator)
      throws ExecException {
    // Our strategy is to minimize mutating file system operations as much as possible. Ideally, if
    // there is an existing symlink tree with the expected contents, we don't make any changes. Our
    // algorithm goes as follows:
    //
    // 1. Create a tree structure that represents the entire set of paths that we want to exist. The
    //    tree structure contains a node for every intermediate directory. For example, this is the
    //    tree structure corresponding to the symlinks {"a/b/c": "foobar", "a/d/e": null}:
    //
    //      / b - c (symlink to "foobar")
    //    a
    //      \ d - e (empty file)
    //
    //    Note that we need to distinguish directories, symlinks, and empty files. In the Directory
    //    class below, we use two maps for that purpose: one for directories, and one for symlinks
    //    and empty files. This avoids having to create additional classes / objects to distinguish
    //    them.
    //
    // 2. Perform a depth-first traversal over the on-disk file system tree and make each directory
    //    match our expected directory layout. To that end, call readdir, and compare the result
    //    with the contents of the corresponding node in the in-memory tree.
    //
    //    For each Dirent entry in the readdir result:
    //    - If the entry is not in the current node, if the entry has an incompatible type, or if it
    //      is a symlink that points to the wrong location, delete the entry on disk (recursively).
    //    - Otherwise:
    //      - If the entry is a directory, recurse into that directory
    //      - In all cases, delete the entry in the current in-memory node.
    //
    // 3. For every remaining entry in the node, create the corresponding file, symlink, or
    //    directory on disk. If it is a directory, recurse into that directory.
    try (SilentCloseable c = Profiler.instance().profile("Create symlink tree")) {
      Directory<T> root = new Directory<>();
      PathFragment previousParent = PathFragment.EMPTY_FRAGMENT;
      Directory<T> parentDir = root;
      for (Map.Entry<PathFragment, T> entry : symlinkMap.entrySet()) {
        PathFragment path = entry.getKey();
        checkArgument(!path.isEmpty() && !path.isAbsolute(), path);
        PathFragment parent = path.getParentDirectory();
        if (!parent.equals(previousParent)) {
          // walk creates intermediate directory nodes as a side effect.
          parentDir = root.walk(parent);
          previousParent = parent;
        }
        parentDir.addSymlink(path.getBaseName(), entry.getValue());
      }
      root.syncTreeRecursively(
          symlinkTreeRoot, targetPathFn, entryCreator, requiresExistingFileTargets());
      createWorkspaceSubdirectory();
    } catch (IOException e) {
      throw new EnvironmentalExecException(e, Code.SYMLINK_TREE_CREATION_IO_EXCEPTION);
    }
  }

  /**
   * Creates a minimal runfiles directory containing only the output manifest and the workspace
   * subdirectory. This is the expected state with --noenable_runfiles or --nobuild_runfile_links.
   */
  public void createMinimalRunfilesDirectory() throws ExecException {
    clearRunfilesDirectory();
    linkManifest();
    createWorkspaceSubdirectory();
  }

  /** Deletes the contents of the runfiles directory. */
  private void clearRunfilesDirectory() throws ExecException {
    try (SilentCloseable c = Profiler.instance().profile("Clear symlink tree")) {
      symlinkTreeRoot.deleteTreesBelow();
    } catch (IOException e) {
      throw new EnvironmentalExecException(e, Code.SYMLINK_TREE_DELETION_IO_EXCEPTION);
    }
  }

  /** Links the output manifest to the input manifest. */
  public void linkManifest() throws ExecException {
    // TODO(b/443703909): This should probably be a copy, not a symlink.
    try {
      outputManifest.delete();
      outputManifest.createSymbolicLink(inputManifest);
    } catch (IOException e) {
      throw new EnvironmentalExecException(e, Code.SYMLINK_TREE_MANIFEST_LINK_IO_EXCEPTION);
    }
  }

  public void createWorkspaceSubdirectory() throws ExecException {
    // Always create the subdirectory corresponding to the workspace (i.e., the main repository).
    // This is required by tests as their working directory, even with --noenable_runfiles. But if
    // the test action creates the directory and then proceeds to execute the test spawn, this logic
    // would remove it. For the sake of consistency, always create the directory instead.
    try {
      symlinkTreeRoot.getRelative(LabelConstants.MAIN_REPO_DIR_NAME).createDirectory();
    } catch (IOException e) {
      throw new EnvironmentalExecException(e, Code.SYMLINK_TREE_CREATION_IO_EXCEPTION);
    }
  }

  /**
   * Processes a list of fileset symlinks into a map that can be passed to {@link
   * com.google.devtools.build.lib.vfs.OutputService#createSymlinkTree}.
   *
   * <p>By convention, all symlinks are placed under a directory named {@link
   * LabelConstants#MAIN_REPO_DIR_NAME}.
   */
  static ImmutableMap<PathFragment, PathFragment> processFilesetLinks(
      ImmutableList<FilesetOutputSymlink> links) {
    PathFragment root = MAIN_REPO_DIR_NAME_FRAGMENT;
    var symlinks = ImmutableMap.<PathFragment, PathFragment>builderWithExpectedSize(links.size());
    for (FilesetOutputSymlink symlink : links) {
      symlinks.put(root.getRelative(symlink.name()), symlink.target().getPath().asFragment());
    }
    // Fileset links are already deduplicated by name in SkyframeFilesetManifestAction.
    return symlinks.buildOrThrow();
  }

  private static final class Directory<T> {
    private final Map<String, T> symlinks = new HashMap<>();
    private final Map<String, Directory<T>> directories = new HashMap<>();

    void addSymlink(String basename, @Nullable T target) {
      // Fileset children take precedence over a symlink or empty file at their parent.
      if (!directories.containsKey(basename)) {
        symlinks.put(basename, target);
      }
    }

    Directory<T> walk(PathFragment dir) {
      Directory<T> result = this;
      for (String segment : dir.segments()) {
        result.symlinks.remove(segment);
        result = result.directories.computeIfAbsent(segment, unused -> new Directory<>());
      }
      return result;
    }

    /**
     * Makes the directory at the given path match this node.
     *
     * @param targetPathFn computes the target path of a symlink from its value
     * @param entryCreator creates the symlinks
     * @param fileSymlinksAreCopies whether the file system emulates symlinks to regular files with
     *     copies (see {@link SymlinkTreeHelper#requiresExistingFileTargets}). In this case, an
     *     existing symlink (or junction) is replaced rather than kept as-is, as it may be a
     *     junction to a file that was created while the file didn't exist yet.
     */
    void syncTreeRecursively(
        Path at,
        TargetPathFunction<T> targetPathFn,
        EntryCreator<T> entryCreator,
        boolean fileSymlinksAreCopies)
        throws IOException {
      FileStatus stat = at.statIfFound(Symlinks.NOFOLLOW);
      if (stat == null || !stat.isDirectory()) {
        if (stat != null) {
          at.deleteTree();
        }
        at.createDirectoryAndParents();
        createMissingEntries(at, entryCreator);
        return;
      }
      // If the directory already exists, ensure it has appropriate permissions.
      int perms = stat.getPermissions();
      if (perms == -1) {
        at.chmod(0755);
      } else if ((perms & 0700) != 0700) {
        at.chmod(perms | 0700);
      }
      for (Dirent dirent : at.readdir(Symlinks.NOFOLLOW)) {
        String basename = dirent.getName();
        Path next = at.getChild(basename);
        if (symlinks.containsKey(basename)) {
          T value = symlinks.get(basename);
          if (value == null && dirent.getType() == Dirent.Type.FILE) {
            // For historical reasons, we don't truncate the file if one exists.
            // TODO(tjgq): Ponder whether this is still necessary to preserve the intentional
            // non-hermeticity of symlink trees under source edits.
            symlinks.remove(basename);
          } else if (value != null
              && dirent.getType() == Dirent.Type.SYMLINK
              && !fileSymlinksAreCopies) {
            FileSystemUtils.ensureSymbolicLink(next, targetPathFn.get(value));
            symlinks.remove(basename);
          } else {
            // Leave deleted entries in the map for createMissingEntries.
            next.deleteTree();
          }
        } else if (directories.containsKey(basename) && dirent.getType() == Dirent.Type.DIRECTORY) {
          directories
              .remove(basename)
              .syncTreeRecursively(next, targetPathFn, entryCreator, fileSymlinksAreCopies);
        } else {
          next.deleteTree();
        }
      }

      createMissingEntries(at, entryCreator);
    }

    void createMissingEntries(Path at, EntryCreator<T> entryCreator) throws IOException {
      for (Map.Entry<String, T> entry : symlinks.entrySet()) {
        Path next = at.getChild(entry.getKey());
        T value = entry.getValue();
        if (value == null) {
          FileSystemUtils.createEmptyFile(next);
        } else {
          entryCreator.create(next, value);
        }
      }
      for (Map.Entry<String, Directory<T>> entry : directories.entrySet()) {
        Path next = at.getChild(entry.getKey());
        next.createDirectory();
        entry.getValue().createMissingEntries(next, entryCreator);
      }
    }
  }
}
