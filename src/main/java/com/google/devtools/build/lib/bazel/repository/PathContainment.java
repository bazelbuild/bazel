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

package com.google.devtools.build.lib.bazel.repository;

import com.google.common.base.Splitter;
import com.google.common.collect.Lists;
import com.google.devtools.build.lib.vfs.FileSymlinkLoopException;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.File;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;
import javax.annotation.Nullable;

/**
 * Verifies that paths stay contained within an external repository directory even when pre-existing
 * symlinks contain unnormalized {@code ..} segments or point outside the root.
 */
public final class PathContainment {

  private static final Splitter SLASH_SPLITTER = Splitter.on('/').omitEmptyStrings();

  private PathContainment() {}

  /**
   * Returns whether {@code target} stays within {@code root}, resolving any symlinks along the path
   * segment-by-segment using raw symlink targets.
   *
   * @param root the repository (or patch output) directory root
   * @param target the target path to validate
   * @param checkLeaf whether to also resolve a symlink at the leaf segment of {@code target}; pass
   *     {@code false} only when the caller replaces or creates the leaf entry itself without
   *     following a symlink at the leaf
   * @return {@code true} if {@code target} stays within {@code root}, or {@code false} if {@code
   *     target} is lexically outside {@code root} or traverses outside {@code root} through a
   *     symlink
   * @throws FileSymlinkLoopException if symlink traversal exceeds {@link FileSystem#MAX_SYMLINKS}
   * @throws IOException if filesystem metadata or symlink targets cannot be read
   */
  public static boolean isWithinRoot(Path root, Path target, boolean checkLeaf) throws IOException {
    if (!startsWithCaseSensitive(target, root)) {
      return false;
    }
    if (!root.exists(Symlinks.NOFOLLOW)) {
      return true;
    }
    PathFragment rel = target.relativeTo(root);
    PathFragment pathToCheck = checkLeaf ? rel : rel.getParentDirectory();
    if (pathToCheck == null || pathToCheck.isEmpty()) {
      return true;
    }
    Path canonicalRoot = root.resolveSymbolicLinks();
    Deque<String> remaining = new ArrayDeque<>(pathToCheck.splitToListOfSegments());
    // Always canonicalRoot or a descendant of it reached without passing through a symlink. Below a
    // missing entry or a file, isSymbolicLink() is simply false, so ".." stays lexical there.
    Path current = canonicalRoot;
    int symlinksFollowed = 0;
    while (!remaining.isEmpty()) {
      String segment = remaining.removeFirst();
      if (segment.equals(".")) {
        continue;
      }
      if (segment.equals("..")) {
        if (current.equals(canonicalRoot)) {
          return false;
        }
        current = current.getParentDirectory();
        continue;
      }
      current = current.getChild(segment);
      if (current.isSymbolicLink()) {
        if (++symlinksFollowed > FileSystem.MAX_SYMLINKS) {
          throw new FileSymlinkLoopException(target.asFragment());
        }
        current = followSymlink(root, canonicalRoot, current, remaining);
        if (current == null) {
          return false;
        }
      }
    }
    return true;
  }

  /**
   * Prepends the raw target segments of {@code link} to {@code remaining} and returns the directory
   * they are relative to, or {@code null} if the target leaves the root.
   */
  @Nullable
  private static Path followSymlink(
      Path root, Path canonicalRoot, Path link, Deque<String> remaining) throws IOException {
    String rawTarget = link.readSymbolicLinkRaw();
    if (File.separatorChar == '\\') {
      // Also rejects drive-relative targets such as "C:foo", which are not absolute.
      if (rawTarget.indexOf(':') >= 0 && !PathFragment.isAbsolute(rawTarget)) {
        return null;
      }
      rawTarget = rawTarget.replace('\\', '/');
    }
    List<String> rawSegments = SLASH_SPLITTER.splitToList(rawTarget);
    Path base;
    List<String> segments;
    if (!PathFragment.isAbsolute(rawTarget)) {
      base = link.getParentDirectory();
      segments = rawSegments;
    } else {
      // Normalizing "." and "//" is sound, but collapsing ".." lexically is not.
      if (rawSegments.contains("..")) {
        return null;
      }
      Path absTarget = root.getFileSystem().getPath(rawTarget);
      Path prefix =
          startsWithCaseSensitive(absTarget, canonicalRoot)
              ? canonicalRoot
              : (startsWithCaseSensitive(absTarget, root) ? root : null);
      if (prefix == null) {
        return null;
      }
      base = canonicalRoot;
      segments = absTarget.relativeTo(prefix).splitToListOfSegments();
    }
    for (String segment : Lists.reverse(segments)) {
      remaining.addFirst(segment);
    }
    return base;
  }

  private static boolean startsWithCaseSensitive(Path path, Path prefix) {
    if (!path.startsWith(prefix)) {
      return false;
    }
    String pathStr = path.getPathString();
    String prefixStr = prefix.getPathString();
    // On release-8.9.1, WindowsOsPathPolicy makes Path#startsWith case-insensitive (unlike Bazel
    // 9+). Keep drive-letter matching case-insensitive on Windows, while comparing all remaining
    // segments case-sensitively so case-mismatched paths cannot match.
    int start =
        File.separatorChar == '\\'
                && prefixStr.length() >= 3
                && prefixStr.charAt(1) == ':'
                && prefixStr.charAt(2) == '/'
            ? 1
            : 0;
    return pathStr.regionMatches(start, prefixStr, start, prefixStr.length() - start);
  }
}
