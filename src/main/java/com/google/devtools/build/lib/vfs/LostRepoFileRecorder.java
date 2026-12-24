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

package com.google.devtools.build.lib.vfs;

/**
 * Implemented by {@link FileSystem}s that serve the contents of external repositories from a remote
 * cache, which may lose the contents of individual files.
 */
public interface LostRepoFileRecorder {

  /**
   * Records that the remote cache has lost the contents of the file at the given path.
   *
   * @return whether the path lies in a repository served from the remote cache, which is then
   *     fetched again after the current command
   */
  boolean recordLostRepoFile(PathFragment path);
}
