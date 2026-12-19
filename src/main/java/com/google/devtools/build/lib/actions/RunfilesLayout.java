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

package com.google.devtools.build.lib.actions;

import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.Collections;
import java.util.SortedMap;
import java.util.function.Function;
import javax.annotation.Nullable;

/** A resolved runfiles mapping in manifest order, grouped to share directory prefixes. */
public final class RunfilesLayout {
  /** Receives a link or, for a null target, an empty file. */
  @FunctionalInterface
  public interface EntryVisitor<E extends Exception> {
    void visit(PathFragment relativePath, @Nullable Artifact target) throws E;
  }

  private static final PathFragment MAIN_REPO =
      PathFragment.create(LabelConstants.MAIN_REPO_DIR_NAME);

  private final SortedMap<PathFragment, Artifact> workspace;
  private final SortedMap<PathFragment, Artifact> root;

  /**
   * Takes ownership of a resolved manifest partitioned by directory. If {@code workspace} is
   * nonempty, it holds all descendants of the main repository, relative to that directory. All
   * remaining paths are relative to the root. Both maps must be in natural path order.
   */
  public RunfilesLayout(
      SortedMap<PathFragment, Artifact> workspace, SortedMap<PathFragment, Artifact> root) {
    this.workspace = workspace;
    this.root = root;
  }

  static RunfilesLayout fromMapping(SortedMap<PathFragment, Artifact> mapping) {
    return new RunfilesLayout(Collections.emptySortedMap(), mapping);
  }

  /**
   * Visits entries in manifest order. The visitor receives a directory (the root or main
   * repository) and returns a consumer for paths relative to it.
   */
  public <E extends Exception> void visit(Function<PathFragment, EntryVisitor<E>> visitor)
      throws E {
    if (workspace.isEmpty()) {
      visitEntries(root, visitor.apply(PathFragment.EMPTY_FRAGMENT));
    } else if (root.isEmpty()) {
      visitEntries(workspace, visitor.apply(MAIN_REPO));
    } else {
      // The workspace paths are contiguous. Only the first needs a full name.
      PathFragment pivot = MAIN_REPO.getRelative(workspace.firstKey());
      var rootVisitor = visitor.apply(PathFragment.EMPTY_FRAGMENT);
      visitEntries(root.headMap(pivot), rootVisitor);
      visitEntries(workspace, visitor.apply(MAIN_REPO));
      visitEntries(root.tailMap(pivot), rootVisitor);
    }
  }

  private static <E extends Exception> void visitEntries(
      SortedMap<PathFragment, Artifact> entries, EntryVisitor<E> visitor) throws E {
    for (var entry : entries.entrySet()) {
      visitor.visit(entry.getKey(), entry.getValue());
    }
  }

  /** Hashes the same bytes as visiting a flat mapping in root-relative path order. */
  public void fingerprint(Fingerprint fp) {
    fp.addInt(root.size() + workspace.size());
    visit(
        directory ->
            (name, target) -> {
              if (directory.isEmpty()) {
                fp.addPath(name);
              } else {
                fp.addDescendantPath(directory, name);
              }
              fp.addBoolean(target != null);
              if (target != null) {
                fp.addPath(target.getExecPath());
              }
            });
  }
}
