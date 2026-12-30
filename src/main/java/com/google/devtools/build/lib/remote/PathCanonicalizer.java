// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.remote;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.devtools.build.lib.vfs.FileSystem.ERR_NOT_A_DIRECTORY;
import static com.google.devtools.build.lib.vfs.FileSystem.ERR_NO_SUCH_FILE_OR_DIR;

import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSymlinkLoopException;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystem.NotASymlinkException;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.Iterator;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;

/**
 * Canonicalizes paths like {@link FileSystem#resolveSymbolicLinks}, while storing the intermediate
 * results in a trie so they can be reused by future canonicalizations.
 *
 * <p>This is an implementation detail of {@link RemoteActionFileSystem}, factored out for testing.
 * Because {@link RemoteActionFileSystem} implements a union filesystem and must account for the
 * possibility of symlinks straddling the underlying filesystems, the performance of large
 * filesystem scans can be greatly improved with a custom {@link FileSystem#resolveSymbolicLinks}
 * implementation that leverages the trie to avoid repeated work.
 *
 * <p>On case-insensitive filesystems, accessing the same path through different case variations
 * will produce distinct trie entries. This could be fixed, but it's a performance rather than a
 * correctness concern, and shouldn't matter most of the time.
 *
 * <p>Thread-safe: concurrent calls to {@link #resolveSymbolicLinks} are supported. As with {@link
 * FileSystem#resolveSymbolicLinks}, the result is undefined if the filesystem is mutated
 * concurrently.
 */
final class PathCanonicalizer {

  interface Resolver {
    /**
     * Returns the {@link FileStatus} for a path without following symlinks, or null if it does not
     * exist. All but the last path segment must be canonical; implementations may exploit this
     * property for efficiency.
     *
     * @throws IOException if an I/O error occurs
     */
    @Nullable
    FileStatus statIfFound(PathFragment path) throws IOException;

    /**
     * Returns the target path of a symbolic link. All but the last path segment must be canonical;
     * implementations may exploit this property for efficiency.
     *
     * @throws NotASymlinkException if the path is not a symbolic link
     * @throws IOException if an I/O error occurs
     */
    PathFragment readSymbolicLink(PathFragment path) throws IOException;

    /** Whether a directory may be reused without checking its status on the next traversal. */
    boolean cacheDirectory(FileStatus status);
  }

  /** A trie node. */
  private sealed interface Node {}

  /** A trie node corresponding to a symlink. */
  private record SymlinkNode(PathFragment targetPath) implements Node {}

  /** A trie node corresponding to a directory. */
  private static final class DirectoryNode extends ConcurrentHashMap<String, Node> implements Node {
    private final boolean revalidate;

    DirectoryNode() {
      this(false);
    }

    DirectoryNode(boolean revalidate) {
      super(/* initialCapacity= */ 1);
      this.revalidate = revalidate;
    }
  }

  /** A trie node corresponding to a file. */
  private enum NonDirectoryNode implements Node {
    INSTANCE
  }

  private final Resolver resolver;
  private final DirectoryNode root = new DirectoryNode();

  PathCanonicalizer(Resolver resolver) {
    this.resolver = resolver;
  }

  /** Returns the root node for an absolute path. */
  private DirectoryNode getRootNode(PathFragment path) {
    checkArgument(path.isAbsolute());
    // Unix has a single root. Windows has one root per drive.
    if (path.getDriveStrLength() > 1) {
      return (DirectoryNode)
          root.computeIfAbsent(path.getDriveStr(), unused -> new DirectoryNode());
    }
    return root;
  }

  /**
   * Canonicalizes a path, reusing cached information if possible.
   *
   * @param path the path to canonicalize.
   * @param maxLinks the maximum number of symlinks that can be followed in the process of
   *     canonicalizing the path.
   * @throws FileSymlinkLoopException if too many symlinks had to be followed.
   * @throws FileNotFoundException if one of the path components could not be found
   * @throws IOException if an I/O error occurs
   * @return the canonical path.
   */
  private PathFragment resolveSymbolicLinks(PathFragment path, int maxLinks) throws IOException {
    // This code is carefully written to be as fast as possible when the path is already canonical
    // and has been previously cached. Avoid making changes without benchmarking. A tree artifact
    // with hundreds of thousands of files makes for a good benchmark.

    DirectoryNode node = getRootNode(path);
    Iterable<String> segments = path.segments();
    String pathString = path.getPathString();
    int segmentStart = path.getDriveStrLength();

    // Loop invariants:
    // - `segmentStart` is the offset of the current `segment` in `pathString`.
    // - `path` is the absolute path to canonicalize. It is already canonical up to the separator
    //   before the current `segment`.
    // - `node` is the trie node corresponding to the `path` prefix ending before the current
    //   `segment`, or to the root path for the first segment.
    for (String segment : segments) {
      int segmentEnd = segmentStart + segment.length();
      Node nextNode = node.get(segment);
      if (nextNode == null || nextNode instanceof DirectoryNode directory && directory.revalidate) {
        PathFragment naivePath =
            segmentEnd == pathString.length()
                ? path
                : PathFragment.createAlreadyNormalized(pathString.substring(0, segmentEnd));
        FileStatus status = resolver.statIfFound(naivePath);
        if (status == null) {
          throw new FileNotFoundException(naivePath.getPathString() + ERR_NO_SUCH_FILE_OR_DIR);
        }
        if (nextNode == null) {
          Node resolvedNode;
          if (status.isSymbolicLink()) {
            resolvedNode = new SymlinkNode(resolver.readSymbolicLink(naivePath));
          } else if (status.isDirectory()) {
            resolvedNode = new DirectoryNode(/* revalidate= */ !resolver.cacheDirectory(status));
          } else {
            resolvedNode = NonDirectoryNode.INSTANCE;
          }
          nextNode = node.computeIfAbsent(segment, unused -> resolvedNode);
        } else if (status.isSymbolicLink()) {
          // Retain the virtual directory as a probe if the physical symlink is later removed.
          nextNode = new SymlinkNode(resolver.readSymbolicLink(naivePath));
        } else if (!status.isDirectory()) {
          // Likewise, preserve its cached children if a physical file is later removed.
          nextNode = NonDirectoryNode.INSTANCE;
        }
      }

      switch (nextNode) {
        case SymlinkNode(PathFragment targetPath) -> {
          if (maxLinks == 0) {
            throw new FileSymlinkLoopException(
                path.getPathString() + FileSystem.ERR_TOO_MANY_SYMLINKS);
          }
          maxLinks--;

          // Compute the path obtained by resolving the symlink.
          // Note that path normalization already handles uplevel references.
          PathFragment resolvedPrefix;
          if (targetPath.isAbsolute()) {
            resolvedPrefix = targetPath;
          } else {
            // Drop the separator before `segment`, unless the parent is the root itself.
            int parentEnd = Math.max(segmentStart - 1, path.getDriveStrLength());
            resolvedPrefix =
                PathFragment.createAlreadyNormalized(pathString.substring(0, parentEnd))
                    .getRelative(targetPath);
          }
          PathFragment newPath =
              segmentEnd == pathString.length()
                  ? resolvedPrefix
                  : appendNormalized(resolvedPrefix, pathString.substring(segmentEnd + 1));

          // For absolute symlinks, we must start over.
          // For relative symlinks, it would have been possible to restart after the already
          // canonicalized prefix, but they're too rare to be worth optimizing for.
          return resolveSymbolicLinks(newPath, maxLinks);
        }
        case DirectoryNode directoryNode -> {
          node = directoryNode;
          segmentStart = segmentEnd + 1;
        }
        case NonDirectoryNode ignored -> {
          if (segmentEnd < pathString.length()) {
            throw new FileNotFoundException(pathString + ERR_NOT_A_DIRECTORY);
          }
          segmentStart = segmentEnd + 1;
        }
      }
    }

    return path;
  }

  /**
   * Canonicalizes a path, reusing cached information if possible.
   *
   * <p>See {@link FileSystem#resolveSymbolicLinks} for the full specification.
   *
   * @param path the path to canonicalize.
   * @throws FileSymlinkLoopException if too many symlinks had to be followed.
   * @throws IOException if an I/O error occurs
   * @return the canonical path.
   */
  PathFragment resolveSymbolicLinks(PathFragment path) throws IOException {
    return resolveSymbolicLinks(path, FileSystem.MAX_SYMLINKS);
  }

  /**
   * Returns the normalized absolute path {@code base} followed by {@code suffix}, which must be a
   * non-empty suffix of a normalized absolute path and thus has no "." or ".." segments.
   */
  private static PathFragment appendNormalized(PathFragment base, String suffix) {
    String basePath = base.getPathString();
    return PathFragment.createAlreadyNormalized(
        basePath.length() == base.getDriveStrLength()
            ? basePath + suffix
            : basePath + PathFragment.SEPARATOR_CHAR + suffix);
  }

  /** Removes cached information for a path prefix. */
  void clearPrefix(PathFragment pathPrefix) {
    Node node = getRootNode(pathPrefix);
    DirectoryNode parent = null;
    String parentSegment = null;
    Iterator<String> segments = pathPrefix.segments().iterator();
    boolean hasNext = segments.hasNext();

    while (node != null && hasNext) {
      String segment = segments.next();
      hasNext = segments.hasNext();

      switch (node) {
        case SymlinkNode symlinkNode -> {
          // Invalidate all intermediate symlinks.
          if (parent != null) {
            parent.remove(parentSegment);
          }
          return;
        }
        case NonDirectoryNode ignored -> {
          if (parent != null) {
            parent.remove(parentSegment);
          }
          return;
        }
        case DirectoryNode directoryNode -> {
          if (!hasNext) {
            // Found the path prefix.
            directoryNode.remove(segment);
          } else {
            parent = directoryNode;
            parentSegment = segment;
            node = directoryNode.get(segment);
          }
        }
      }
    }
  }
}
