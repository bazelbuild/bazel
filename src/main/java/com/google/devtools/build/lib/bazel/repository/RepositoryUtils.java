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

package com.google.devtools.build.lib.bazel.repository;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.skyframe.PackageLookupFunction;
import com.google.devtools.build.lib.skyframe.PackageLookupValue;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.FileSymlinkLoopException;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.windows.WindowsFileOperations;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;
import java.util.SortedMap;
import java.util.TreeMap;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Starlark;

/** Utility methods related to repo fetching. */
public class RepositoryUtils {

  public static final String WORKSPACE_SYMLINK_NAME = "_main";

  private RepositoryUtils() {}

  public static boolean isValidRepoRoot(Path directory) throws IOException {
    // Keep in sync with //src/main/cpp/workspace_layout.h
    return directory.getRelative(LabelConstants.WORKSPACE_DOT_BAZEL_FILE_NAME).exists()
        || directory.getRelative(LabelConstants.WORKSPACE_FILE_NAME).exists()
        || directory.getRelative(LabelConstants.MODULE_DOT_BAZEL_FILE_NAME).exists()
        || directory.getRelative(LabelConstants.REPO_FILE_NAME).exists();
  }

  @Nullable
  public static RootedPath getRootedPathFromLabel(Label label, Environment env)
      throws InterruptedException, EvalException {
    SkyKey pkgSkyKey = PackageLookupValue.key(label.getPackageIdentifier());
    PackageLookupValue pkgLookupValue = (PackageLookupValue) env.getValue(pkgSkyKey);
    if (pkgLookupValue == null) {
      return null;
    }
    if (!pkgLookupValue.packageExists()) {
      String message = pkgLookupValue.getErrorMsg();
      if (pkgLookupValue == PackageLookupValue.NO_BUILD_FILE_VALUE) {
        message = PackageLookupFunction.explainNoBuildFileValue(label.getPackageIdentifier(), env);
      }
      throw Starlark.errorf("Unable to load package for %s: %s", label, message);
    }

    // And now for the file
    Root packageRoot = pkgLookupValue.getRoot();
    return RootedPath.toRootedPath(packageRoot, label.toPathFragment());
  }

  protected static Path getExternalRepositoryDirectory(BlazeDirectories directories) {
    return directories.getOutputBase().getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION);
  }

  /**
   * The result of {@link #replantSymlinks}.
   *
   * @param localCacheObstacle why the repo is not safe to cache in the local repo contents cache
   *     after replanting, or empty if it is
   * @param remoteCacheObstacle why the repo is not safe to cache in the remote repo contents cache
   *     after replanting, or empty if it is
   */
  public record ReplantSymlinksResult(
      Optional<String> localCacheObstacle, Optional<String> remoteCacheObstacle) {
    public boolean safeForLocalCache() {
      return localCacheObstacle.isEmpty();
    }

    public boolean safeForRemoteCache() {
      return remoteCacheObstacle.isEmpty();
    }
  }

  /**
   * Replants the symlinks under the specified repository directory.
   *
   * <p>Re-writes symlinks that originally point to a path under the external root to relative
   * paths. Same-repo symlinks (those pointing back into {@code repoDir}) are replanted to
   * repo-relative paths that work regardless of the repo's physical location. Cross-repo symlinks
   * are replanted to relative paths going through {@code repoDirParentToExternalRoot}.
   *
   * @param repoDir The path to the repository directory.
   * @param workspace The path to the workspace directory.
   * @param externalRepoRoot The path to the root of external repositories.
   * @param repoDirParentToExternalRoot The relative path from the parent directory of {@code
   *     repoDir} to the external root (or a symlink to it), which is used to rewrite cross-repo
   *     symlink targets to relative paths.
   * @param replantSymlinksIntoMainRepo If true, symlinks pointing into the main repo are treated
   *     like cross-repo symlinks by routing them through a symlink to the workspace planted under
   *     the external root (used by vendoring, where the vendored repo has to keep working from a
   *     different checkout of the workspace). If false, such symlinks are left untouched.
   * @throws IOException If an I/O error occurs while replanting the symlinks.
   */
  @CanIgnoreReturnValue
  public static ReplantSymlinksResult replantSymlinks(
      Path repoDir,
      Path workspace,
      Path externalRepoRoot,
      PathFragment repoDirParentToExternalRoot,
      boolean replantSymlinksIntoMainRepo)
      throws IOException {
    // Sorted so that the reported symlink doesn't depend on the order of directory entries. The
    // targets are recorded since replanting can replace a symlink with a copy of the file it points
    // to if the file system doesn't support symlinks to files.
    var nonPortableSymlinks = new TreeMap<Path, PathFragment>();
    // TODO(#30160): Repos with symlinks pointing out of the repo are currently excluded from the
    // remote repo contents cache since cross-FS resolution of symlinks proved tricky to get right.
    var symlinksOutOfRepo = new TreeMap<Path, PathFragment>();
    // The contents of a repo retrieved from the remote repo contents cache are served from memory,
    // where a name only matches a directory entry with the exact same spelling. On disk, a symlink
    // can also resolve if its target is spelled differently, e.g. with different case on a
    // case-insensitive file system or as a short name on Windows. Such a symlink would be dangling
    // in a repo retrieved from the cache.
    var misspelledSymlinks = new TreeMap<Path, PathFragment>();
    var directoryEntries = new HashMap<Path, ImmutableSet<String>>();
    try {
      Collection<Path> symlinks = FileSystemUtils.traverseTree(repoDir, Path::isSymbolicLink);
      Path workspaceSymlinkUnderExternal = externalRepoRoot.getChild(WORKSPACE_SYMLINK_NAME);
      if (replantSymlinksIntoMainRepo) {
        FileSystemUtils.ensureSymbolicLink(workspaceSymlinkUnderExternal, workspace);
      }
      for (Path symlink : symlinks) {
        PathFragment target = symlink.readSymbolicLink();
        PathFragment originalTarget = target;
        if (!isSpelledExactly(repoDir, symlink, target, directoryEntries)) {
          misspelledSymlinks.put(symlink, originalTarget);
        }
        if (target.startsWith(workspace.asFragment())) {
          symlinksOutOfRepo.put(symlink, originalTarget);
          if (!replantSymlinksIntoMainRepo) {
            // Symlinks pointing into the main repo can't be replanted to a relative path that
            // stays under the external root. They make the repo unsafe to cache.
            nonPortableSymlinks.put(symlink, originalTarget);
            continue;
          }
          target =
              workspaceSymlinkUnderExternal
                  .asFragment()
                  .getRelative(target.relativeTo(workspace.asFragment()));
        }
        if (!target.isAbsolute()) {
          // A symlink that was created with a relative target by the repo rule. Resolve it
          // against the symlink's parent directory to determine whether it stays within the repo.
          if (!symlink.getParentDirectory().getRelative(target).startsWith(repoDir)) {
            nonPortableSymlinks.put(symlink, originalTarget);
            symlinksOutOfRepo.put(symlink, originalTarget);
          }
          continue;
        }
        if (!target.startsWith(externalRepoRoot.asFragment())) {
          // This symlink doesn't point into any Bazel repo, including the main repo, and thus its
          // target isn't managed by Bazel. We assume such symlinks are portable across machines
          // on which the repo is relevant (e.g. /lib/ld-linux.so* or /usr/bin/ld)
          symlinksOutOfRepo.put(symlink, originalTarget);
          continue;
        }
        PathFragment newTarget;
        if (target.startsWith(repoDir.asFragment())) {
          // Same-repo symlink: replant relative within the repo. This is always safe regardless
          // of where the repo is physically located.
          PathFragment targetRelativeToRepo = target.relativeTo(repoDir.asFragment());
          int depth = symlink.relativeTo(repoDir).segmentCount() - 1;
          newTarget = PathFragment.create("../".repeat(depth)).getRelative(targetRelativeToRepo);
        } else {
          // Cross-repo symlink: replant through the parent directory. Directory symlinks, including
          // those created with --windows_enable_directory_symlinks, resolve relative targets
          // against
          // physical paths. Moving the repo to a shared cache therefore breaks these links.
          // Junctions can preserve the logical parent on Windows, but relying on that would
          // disagree
          // with FileFunction's resolution and would not work with directory symlinks.
          // Rewrite for consistency even if not portable. A mix of absolute and relative symlinks
          // would result in less predictable behavior and reduced test coverage.
          newTarget =
              PathFragment.create(
                      "../"
                          .repeat(
                              symlink.relativeTo(repoDir.getParentDirectory()).segmentCount() - 1))
                  .getRelative(repoDirParentToExternalRoot)
                  .getRelative(target.relativeTo(externalRepoRoot.asFragment()));
          nonPortableSymlinks.put(symlink, newTarget);
          symlinksOutOfRepo.put(symlink, newTarget);
        }
        if (OS.getCurrent() == OS.WINDOWS) {
          // On Windows, FileSystemUtils.ensureSymbolicLink always resolves paths to absolute
          // paths. Use WindowsFileOperations.createSymlink here instead to preserve the relative
          // target path.
          var symlinkNioPath = symlink.getFileSystem().getNioPath(symlink.asFragment());
          var newTargetNioPath = symlink.getFileSystem().getNioPath(newTarget);
          if (symlinkNioPath == null || newTargetNioPath == null) {
            nonPortableSymlinks.put(symlink, originalTarget);
            symlinksOutOfRepo.put(symlink, originalTarget);
            continue;
          }
          // The new target resolves to the same file as the original one.
          boolean targetIsDirectory = symlink.isDirectory();
          symlink.delete();
          try {
            WindowsFileOperations.createSymlink(
                symlinkNioPath.toString(), newTargetNioPath.toString(), targetIsDirectory);
          } catch (IOException e) {
            // Creating a real symlink failed (likely no Developer Mode or symlink privilege).
            // Restore the original symlink/junction and mark as non-portable. The absolute target
            // also doesn't resolve within the repo when restored elsewhere.
            FileSystemUtils.ensureSymbolicLink(symlink, originalTarget);
            nonPortableSymlinks.put(symlink, originalTarget);
            symlinksOutOfRepo.put(symlink, originalTarget);
          }
        } else {
          FileSystemUtils.ensureSymbolicLink(symlink, newTarget);
        }
      }
      var remoteCacheObstacle =
          symlinksOutOfRepo.isEmpty()
              ? describeFirst(
                  repoDir, misspelledSymlinks, "doesn't spell its target like the file system does")
              : describeFirst(repoDir, symlinksOutOfRepo, "doesn't resolve within the repo");
      return new ReplantSymlinksResult(
          describeFirst(repoDir, nonPortableSymlinks, "isn't portable"), remoteCacheObstacle);
    } catch (IOException e) {
      throw new IOException(
          String.format("Failed to rewrite symlinks under %s: %s", repoDir, e.getMessage()), e);
    }
  }

  /**
   * Names the first of the given symlinks and their common problem, if there are any.
   *
   * @param symlinks the symlinks with their targets
   */
  private static Optional<String> describeFirst(
      Path repoDir, SortedMap<Path, PathFragment> symlinks, String problem) {
    if (symlinks.isEmpty()) {
      return Optional.empty();
    }
    Path symlink = symlinks.firstKey();
    String description =
        "symlink %s -> %s %s"
            .formatted(symlink.relativeTo(repoDir), symlinks.get(symlink), problem);
    if (symlinks.size() > 1) {
      description += " (and %d more)".formatted(symlinks.size() - 1);
    }
    return Optional.of(description);
  }

  /**
   * Returns whether the given symlink of the given repo, if it resolves within the repo, also does
   * so if names only match directory entries with the exact same spelling.
   *
   * @param directoryEntries a cache of the names of the entries of the directories visited so far
   */
  private static boolean isSpelledExactly(
      Path repoDir,
      Path symlink,
      PathFragment target,
      Map<Path, ImmutableSet<String>> directoryEntries) {
    // The segments of a relative target are checked as they are written in the symlink. Appending
    // them to an absolute path would replace short names on Windows with the names they stand for.
    Path current;
    if (target.isAbsolute()) {
      if (!target.startsWith(repoDir.asFragment())) {
        return true;
      }
      current = repoDir;
      target = target.relativeTo(repoDir.asFragment());
    } else {
      current = symlink.getParentDirectory();
      if (!current.getRelative(target).startsWith(repoDir)) {
        return true;
      }
    }
    try {
      if (!symlink.exists()) {
        // Only symlinks that resolve on disk have to resolve in the same way in memory.
        return true;
      }
    } catch (FileSymlinkLoopException e) {
      return true;
    } catch (IOException e) {
      return false;
    }
    try {
      for (String segment : target.segments()) {
        if (segment.equals("..")) {
          Path parent = current.getParentDirectory();
          if (parent != null) {
            current = parent;
          }
          continue;
        }
        ImmutableSet<String> entries = directoryEntries.get(current);
        if (entries == null) {
          entries =
              current.getDirectoryEntries().stream()
                  .map(Path::getBaseName)
                  .collect(ImmutableSet.toImmutableSet());
          directoryEntries.put(current, entries);
        }
        if (!entries.contains(segment)) {
          return false;
        }
        current = current.getChild(segment);
      }
    } catch (IOException e) {
      // The symlink resolves on disk, but not when its normalized target is followed one segment
      // at a time.
      return false;
    }
    return true;
  }
}
