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
package com.google.devtools.build.lib.actions;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.Set;

/**
 * Conveys changed-file statistics discovered during Skyframe diffing for an invocation. If many
 * files have changed, {@link #changedFiles} will be empty, while {@link #changedFileCount} still
 * reflects the total count.
 *
 * @param changedFiles A set with one {@link PathFragment} for each file that changed since the last
 *     build, or an empty set if the set is unknown or exceeded the tracking limit.
 * @param changedFileCount The number of changed files since the last build.
 * @param invalidatedFileValueCount The number of {@code FileValue} nodes invalidated in the build.
 *     This can differ from {@link #changedFileCount}; in particular, a single file change can
 *     invalidate multiple {@code FileValue} nodes.
 */
public record ChangedFiles(
    ImmutableSet<PathFragment> changedFiles, int changedFileCount, int invalidatedFileValueCount) {
  public ChangedFiles {
    requireNonNull(changedFiles, "changedFiles");
  }

  public static ChangedFiles create(
      Set<PathFragment> changedFiles, int changedFileCount, int invalidatedFileValueCount) {
    return new ChangedFiles(
        ImmutableSet.copyOf(changedFiles), changedFileCount, invalidatedFileValueCount);
  }
}
