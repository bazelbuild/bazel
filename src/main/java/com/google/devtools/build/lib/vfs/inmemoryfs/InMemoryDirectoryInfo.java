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
package com.google.devtools.build.lib.vfs.inmemoryfs;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem.DirectoryEntry;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import javax.annotation.Nullable;

/**
 * Represents a directory stored in an {@link InMemoryFileSystem}.
 *
 * <p>Not thread-safe. Access should be synchronized from the referencing {@link
 * InMemoryFileSystem}.
 */
final class InMemoryDirectoryInfo extends InMemoryContentInfo {

  // getSize() can be called on a FileStatus outside the filesystem monitor.
  private volatile Map<String, DirectoryEntry> directoryContent;

  @Nullable private final Mount mount;

  // One creation time for the entire tree, including files opened long after installation.
  record Mount(Clock clock, long timeNanos, InMemoryFileSystem.FileFactory files) {
    InMemoryContentInfo materialize(FileSystemSnapshot child) {
      return switch (child) {
        case FileSystemSnapshot.Directory dir -> new InMemoryDirectoryInfo(dir, this);
        case FileSystemSnapshot.Symlink link ->
            new InMemoryLinkInfo(clock, link.target(), timeNanos);
        case FileSystemSnapshot.RegularFile file -> files.create(file, clock, timeNanos);
      };
    }
  }

  InMemoryDirectoryInfo(Clock clock) {
    super(clock);
    directoryContent = HashMap.newHashMap(0);
    mount = null;
    setExecutable(true);
  }

  InMemoryDirectoryInfo(FileSystemSnapshot.Directory tree, Mount mount) {
    super(mount.clock(), 0755, mount.timeNanos());
    this.directoryContent = ImmutableMap.copyOf(tree.children());
    this.mount = mount;
  }

  // Listing, sizing or probing a directory needn't copy its contents. After the first
  // materialization or mutation, each slot owns just the descriptor or inode it needs.
  private Map<String, DirectoryEntry> mutableChildren() {
    if (directoryContent instanceof ImmutableMap) {
      // Looking up an inode must not change the order of a subsequent directory listing.
      directoryContent = new LinkedHashMap<>(directoryContent);
    }
    return directoryContent;
  }

  /**
   * Adds a new child to this directory under the given name. Callers must ensure that no entry of
   * that name exists already.
   */
  void addChild(String name, InMemoryContentInfo inode) {
    Preconditions.checkNotNull(name);
    Preconditions.checkNotNull(inode);
    if (mutableChildren().put(name, inode) != null) {
      throw new IllegalArgumentException("File already exists: " + name);
    }
    markModificationTime();
  }

  /**
   * Does a directory lookup, and returns the inode for the specified name, or null if the child is
   * not found.
   */
  @Nullable
  InMemoryContentInfo getChild(String name) {
    DirectoryEntry entry = directoryContent.get(name);
    if (entry instanceof FileSystemSnapshot stored) {
      var inode = Preconditions.checkNotNull(mount).materialize(stored);
      mutableChildren().put(name, inode);
      return inode;
    }
    return (InMemoryContentInfo) entry; // May be null.
  }

  /** Removes a previously existing child from the directory specified by this object. */
  void removeChild(String name) {
    if (mutableChildren().remove(name) == null) {
      throw new IllegalArgumentException(name + " is not a member of this directory");
    }
    markModificationTime();
  }

  /** Returns the contents of this directory. */
  Map<String, DirectoryEntry> getAllChildren() {
    return directoryContent;
  }

  @Override
  public boolean isDirectory() {
    return true;
  }

  @Override
  public boolean isSymbolicLink() {
    return false;
  }

  @Override
  public boolean isFile() {
    return false;
  }

  @Override
  public boolean isSpecialFile() {
    return false;
  }

  /**
   * In the InMemory hierarchy, the getSize on a directory always returns the number of children in
   * the directory.
   */
  @Override
  public long getSize() {
    return directoryContent.size();
  }

  @Override
  InMemoryDirectoryInfo asDirectory() {
    return this;
  }
}
