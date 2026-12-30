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

package com.google.devtools.build.lib.exec;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;

import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.exec.SpawnInputExpander.InputSink;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.SortedMap;
import java.util.TreeMap;
import javax.annotation.Nullable;

/** Resolves which inputs must be present for a local spawn before it is staged. */
final class PrefetchInputs implements InputSink {
  private final TreeMap<PathFragment, ActionInput> files = new TreeMap<>(HIERARCHICAL_COMPARATOR);
  // Disjoint directory mounts. No other mapping can be at or below a mount.
  private final TreeMap<PathFragment, TreeArtifactValue> trees =
      new TreeMap<>(HIERARCHICAL_COMPARATOR);

  private static boolean contains(PathFragment path, @Nullable PathFragment child) {
    return child != null && child.startsWith(path);
  }

  @Override
  public void put(PathFragment path, ActionInput input) {
    checkArgument(!path.isAbsolute(), path);
    var parent = trees.floorKey(path);
    if (parent != null && path.startsWith(parent)) {
      for (var child : trees.remove(parent).getChildren()) {
        files.put(parent.getRelative(child.getParentRelativePath()), child);
      }
    }
    files.put(path, input);
  }

  @Override
  public void putTree(PathFragment path, TreeArtifactValue tree) {
    if (canMount(path)) {
      trees.put(path, tree);
    } else {
      // Expand overlapping inputs to preserve last-insertion precedence.
      InputSink.super.putTree(path, tree);
    }
  }

  private boolean canMount(PathFragment path) {
    var parent = trees.floorKey(path);
    return OS.getCurrent() != OS.WINDOWS
        && !path.isAbsolute()
        && (parent == null || !path.startsWith(parent))
        && !contains(path, trees.ceilingKey(path))
        && !contains(path, files.ceilingKey(path));
  }

  // Prefetch needs the same inputs (including aliases), but has no staging order.
  Iterable<? extends ActionInput> values() {
    if (trees.isEmpty()) {
      return files.values();
    }
    return Iterables.concat(
        files.values(),
        Iterables.concat(Iterables.transform(trees.values(), TreeArtifactValue::getChildren)));
  }

  /** Reuse the mapping for staging if prefetch had to expand it fully anyway. */
  @Nullable
  SortedMap<PathFragment, ActionInput> expanded() {
    return trees.isEmpty() ? files : null;
  }
}
