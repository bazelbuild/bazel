// Copyright 2019 The Bazel Authors. All rights reserved.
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
//
package com.google.devtools.build.lib.vfs.inmemoryfs;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.Arrays;

/** Path-independent file metadata. Can be shared by directories without sharing mutable inodes. */
public sealed interface FileSystemSnapshot extends InMemoryFileSystem.DirectoryEntry {
  default Dirent.Type type() {
    return switch (this) {
      case RegularFile _ -> Dirent.Type.FILE;
      case Symlink _ -> Dirent.Type.SYMLINK;
      case Directory _ -> Dirent.Type.DIRECTORY;
    };
  }

  record Directory(ImmutableMap<String, FileSystemSnapshot> children)
      implements FileSystemSnapshot {
    @Override
    public String toString() {
      // Duplicate-name diagnostics mustn't try to print the entire subtree.
      return "directory with " + children.size() + " children";
    }
  }

  record Symlink(PathFragment target) implements FileSystemSnapshot {}

  /** Takes ownership of the digest and gives each materialized inode its own copy. */
  record RegularFile(byte[] digest, long size, boolean executable) implements FileSystemSnapshot {
    @Override
    public byte[] digest() {
      return digest.clone();
    }

    @Override
    public int hashCode() {
      return Arrays.hashCode(digest);
    }

    @Override
    public boolean equals(Object other) {
      return other instanceof RegularFile file
          && size == file.size
          && executable == file.executable
          && Arrays.equals(digest, file.digest);
    }
  }
}
