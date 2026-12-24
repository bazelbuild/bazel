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
package com.google.devtools.build.lib.vfs.util;

import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;

/**
 * An in-memory file system that emulates symlinks like WindowsFileSystem does without
 * --windows_enable_symlinks: files are copied, unless the target is declared to be a directory, and
 * everything else gets a junction, for which a regular symlink with an absolute target stands in.
 */
public class EmulatedSymlinksFileSystem extends InMemoryFileSystem {
  private boolean emulateSymlinks = true;

  public EmulatedSymlinksFileSystem() {
    super(new JavaClock(), DigestHashFunction.SHA256);
  }

  /** Sets whether symlinks are emulated. If not, this is a regular in-memory file system. */
  public void setEmulateSymlinks(boolean emulateSymlinks) {
    this.emulateSymlinks = emulateSymlinks;
  }

  @Override
  public boolean supportsSymbolicLinksNatively(PathFragment path) {
    return !emulateSymlinks;
  }

  @Override
  public void createSymbolicLink(
      PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
      throws IOException {
    if (!emulateSymlinks) {
      super.createSymbolicLink(linkPath, targetFragment, type);
      return;
    }
    Path target = getPath(linkPath.getParentDirectory().getRelative(targetFragment));
    if (type != SymlinkTargetType.DIRECTORY && target.isFile()) {
      FileSystemUtils.copyFile(target, getPath(linkPath));
    } else {
      super.createSymbolicLink(linkPath, target.asFragment(), type);
    }
  }
}
