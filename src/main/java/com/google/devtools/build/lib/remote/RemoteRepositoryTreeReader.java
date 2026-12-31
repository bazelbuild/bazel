// Copyright 2025 The Bazel Authors. All rights reserved.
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

import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;

import build.bazel.remote.execution.v2.Digest;
import build.bazel.remote.execution.v2.Directory;
import build.bazel.remote.execution.v2.Tree;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Interner;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.FileSystemSnapshot;
import com.google.devtools.build.lib.vfs.inmemoryfs.FileSystemSnapshot.RegularFile;
import java.io.IOException;
import java.lang.ref.WeakReference;
import java.util.Map;
import java.util.function.Consumer;

/** Turns a cached remote repository into a validated filesystem snapshot. */
final class RemoteRepositoryTreeReader {
  FileSystemSnapshot.Directory read(
      DigestUtil digestUtil,
      Tree tree,
      PathFragment repo,
      Consumer<PathFragment> filesToPrefetch,
      Consumer<PathFragment> symlinksToPrefetch)
      throws IOException {
    var directories =
        tree.getChildrenList().stream()
            .collect(toImmutableMap(digestUtil::compute, directory -> directory, (a, b) -> a));
    return new Response(this, repo, directories, filesToPrefetch, symlinksToPrefetch)
        .read(tree.getRoot(), repo);
  }

  private static boolean isValidName(String name) {
    try {
      PathFragment.checkSeparators(name);
    } catch (PathFragment.InvalidBaseNameException e) {
      return false;
    }
    return !name.isEmpty() && !PathFragment.isAbsolute(name) && PathFragment.isNormalized(name);
  }

  /** Shares metadata across concurrent reads without keeping unused snapshots alive. */
  static final class Cache {
    private WeakReference<RemoteRepositoryTreeReader> current = new WeakReference<>(null);

    synchronized RemoteRepositoryTreeReader get() {
      var reader = current.get();
      if (reader == null) {
        reader = new RemoteRepositoryTreeReader();
        current = new WeakReference<>(reader);
      }
      return reader;
    }
  }

  // Use the REAPI digest to avoid hashing every descendant again. Equality also checks the
  // validated entries. Since child directories are interned first, matching children are the
  // same objects when their parents are compared.
  private record SharedDirectory(Digest digest, FileSystemSnapshot.Directory snapshot) {
    @Override
    public int hashCode() {
      return digest.hashCode();
    }
  }

  private final Interner<SharedDirectory> directories = BlazeInterners.newStrongInterner();
  private final Interner<String> names = BlazeInterners.newStrongInterner();

  private String internName(String unicodeName) throws IOException {
    String name = unicodeToInternal(unicodeName);
    if (!isValidName(name)) {
      throw new IOException("invalid remote repo tree node name: " + name);
    }
    return names.intern(name);
  }

  private record Response(
      RemoteRepositoryTreeReader reader,
      PathFragment repo,
      Map<Digest, Directory> directories,
      Consumer<PathFragment> filesToPrefetch,
      Consumer<PathFragment> linksToPrefetch) {
    FileSystemSnapshot.Directory read(Directory directory, PathFragment path) throws IOException {
      var children =
          ImmutableMap.<String, FileSystemSnapshot>builderWithExpectedSize(
              directory.getFilesCount()
                  + directory.getDirectoriesCount()
                  + directory.getSymlinksCount());

      for (var file : directory.getFilesList()) {
        String name = reader.internName(file.getName());
        if (shouldPrefetch(name)) {
          filesToPrefetch.accept(path.getChild(name));
        }
        children.put(
            name,
            new RegularFile(
                DigestUtil.toBinaryDigest(file.getDigest()),
                file.getDigest().getSizeBytes(),
                file.getIsExecutable()));
      }
      for (var link : directory.getSymlinksList()) {
        String name = reader.internName(link.getName());
        var target = PathFragment.create(unicodeToInternal(link.getTarget()));
        var resolved = path.getRelative(target);
        if (!resolved.startsWith(repo)) {
          throw new IOException(
              "Path traversal detected: symlink target " + resolved + " is outside " + repo);
        }
        if (shouldPrefetch(name)) {
          linksToPrefetch.accept(path.getChild(name));
        }
        children.put(name, new FileSystemSnapshot.Symlink(target));
      }
      for (var child : directory.getDirectoriesList()) {
        String name = reader.internName(child.getName());
        var subpath = path.getChild(name);
        var digest = child.getDigest();
        var subdirectory = directories.get(digest);
        if (subdirectory == null) {
          throw new IOException(
              "Directory %s with digest %s not found in tree".formatted(subpath, digest.getHash()));
        }
        // Validate this response and collect its prefetch paths even on a cache hit. A
        // symlink that was in-bounds at the last mount may escape at this path.
        var subtree = read(subdirectory, subpath);
        var shared = reader.directories.intern(new SharedDirectory(digest, subtree));
        children.put(name, shared.snapshot());
      }
      try {
        return new FileSystemSnapshot.Directory(children.buildOrThrow());
      } catch (IllegalArgumentException e) {
        throw new IOException(
            "duplicate remote repository file in " + path + ": " + e.getMessage(), e);
      }
    }
  }

  /**
   * Whether reads of the given path should be served from the native file system, which requires
   * its contents to be materialized eagerly when injecting a repo.
   *
   * <p>This is decided by the path a read is made through, which for a symlink is not the path of
   * the file that ends up being materialized.
   */
  static boolean shouldPrefetch(PathFragment path) {
    // .bzl files are typically small and the loads between them can form complex DAGs that can only
    // be discovered layer by layer, so prefetching is worthwhile to reduce the number of sequential
    // cache requests.
    // The REPO.bazel and .bazelignore files, if present, are dependencies of any package and will
    // thus have to be fetched anyway. Prefetching them also ensures that their loss from the remote
    // cache results in a cache miss rather than a build failure.
    return shouldPrefetch(path.getBaseName());
  }

  private static boolean shouldPrefetch(String name) {
    return name.endsWith(".bzl") || name.equals("REPO.bazel") || name.equals(".bazelignore");
  }
}
