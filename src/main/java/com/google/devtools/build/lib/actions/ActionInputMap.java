// Copyright 2018 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;
import static java.util.stream.Collectors.toList;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.MoreObjects;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.actions.Artifact.FilesetArtifact;
import com.google.devtools.build.lib.actions.Artifact.RunfilesArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.BiConsumer;
import javax.annotation.Nullable;

/**
 * Helper for {@link InputMetadataProvider} implementations.
 *
 * <p>Allows {@link FileArtifactValue} lookups by exec path or {@link ActionInput}. <i>Also</i>
 * allows {@link ActionInput} to be looked up by exec path.
 *
 * <p>This class implements a closed hash-map with the "links" of each bucket's linked list being
 * stored in a flat array to avoid memory allocations and garbage collection.
 *
 * <p>This class is thread-compatible.
 */
public final class ActionInputMap
    implements InputMetadataProvider, RunfilesArtifactValue.FileIndex {

  // Stored metadata can itself be null.
  private static final Object ABSENT = new Object();
  private int size;
  @Nullable private RunfilesArtifactValue.FileIndex sharedRunfiles;

  /**
   * The hash buckets. Values are indexes into the four arrays. The number of buckets is always the
   * smallest power of 2 that is larger than the number of elements.
   */
  private int[] table;

  /** Flat array of the next pointers that make up the linked list behind each hash bucket. */
  private int[] next;

  /** The {@link ActionInput} keys stored in this map. */
  private ActionInput[] keys;

  /**
   * The values stored in this map. Each value is one of {@link FileArtifactValue}, {@link
   * TreeArtifactValue} or {@link RunfilesArtifactValue}.
   */
  private Object[] values;

  /**
   * The tree artifacts stored in this map, indexed by their exec paths. This is used to locate
   * TreeFileArtifacts without storing them and their metadata in the main map, which would be
   * significantly more expensive.
   */
  private final TreeMap<PathFragment, TreeArtifactValue> treeArtifacts =
      Maps.newTreeMap(PathFragment.HIERARCHICAL_COMPARATOR);

  /** The filesets stored in this map. */
  private final Map<Artifact, FilesetOutputTree> filesets = Maps.newTreeMap();

  /** The runfiles trees stored in this map. */
  private final List<RunfilesTree> runfilesTrees = new ArrayList<>();

  public ActionInputMap(int sizeHint) {
    sizeHint = Math.max(1, sizeHint);
    int tableSize = Integer.highestOneBit(sizeHint) << 1;
    size = 0;

    table = new int[tableSize];
    Arrays.fill(table, -1);

    next = new int[sizeHint];
    keys = new ActionInput[sizeHint];
    values = new Object[sizeHint];
  }

  /**
   * Adds file entries with the same first-insertion semantics as individual calls to {@link #put}.
   */
  public void putFilesFrom(RunfilesArtifactValue runfiles) {
    if (!trySharingRunfiles(runfiles)) {
      runfiles.forEachFile(this::put);
    }
  }

  /**
   * Uses a shared read-only lookup for a runfiles tree larger than the private table. Share at most
   * one so a miss probes at most two tables.
   *
   * <p>Private entries take precedence, and later inserts check both tables. If files may collide
   * with an existing tree, individual puts report the first conflict in file order.
   */
  private boolean trySharingRunfiles(RunfilesArtifactValue runfiles) {
    if (sharedRunfiles != null || runfiles.fileCount() <= keys.length || !treeArtifacts.isEmpty()) {
      return false;
    }
    sharedRunfiles = runfiles.fileIndex(ActionInputMap::indexFiles);
    return true;
  }

  private static RunfilesArtifactValue.FileIndex indexFiles(RunfilesArtifactValue runfiles) {
    ActionInputMap index = new ActionInputMap(runfiles.fileCount());
    runfiles.forEachFile(index::put);
    return index;
  }

  @Nullable
  private ActionInput getStoredInput(@Nullable ActionInput input, PathFragment path) {
    int index = getIndex(input, path);
    if (index != -1) {
      return keys[index];
    }
    return sharedRunfiles == null ? null : sharedRunfiles.getInput(path);
  }

  @Nullable
  private Object getStoredMetadata(ActionInput input) {
    return getStoredMetadata(input, input.getExecPath());
  }

  @Nullable
  private Object getStoredMetadata(@Nullable ActionInput input, PathFragment path) {
    int index = getIndex(input, path);
    if (index != -1) {
      return values[index];
    }
    if (sharedRunfiles != null) {
      FileArtifactValue value = sharedRunfiles.getMetadata(path);
      if (value != null) {
        return value;
      }
    }
    return ABSENT;
  }

  /**
   * Returns the index of the entry with the given exec path, or -1 if there is none.
   *
   * @param input an input with the given exec path, if available
   */
  private int getIndex(@Nullable ActionInput input, PathFragment execPath) {
    int hashCode = execPath.hashCode();
    int index = hashCode & (table.length - 1);
    index = table[index];
    while (index != -1) {
      ActionInput key = keys[index];
      // Inputs are usually looked up with the instance they were added with.
      if (key == input) {
        return index;
      }
      PathFragment otherExecPath = key.getExecPath();
      if (hashCode == otherExecPath.hashCode() && execPath.equals(otherExecPath)) {
        return index;
      }
      index = next[index];
    }
    return -1;
  }

  @Nullable
  @Override
  public FileArtifactValue getInputMetadata(ActionInput input) {
    return getInputMetadataChecked(input);
  }

  @Nullable
  @Override
  public FileArtifactValue getInputMetadataChecked(ActionInput input) {
    if (input instanceof RunfilesArtifact) {
      RunfilesArtifactValue runfilesMetadata = getRunfilesMetadata(input);
      return runfilesMetadata == null ? null : runfilesMetadata.getMetadata();
    }
    if (input instanceof FilesetArtifact) {
      FilesetOutputTree filesetOutput = getFileset(input);
      return filesetOutput == null ? null : filesetOutput.getMetadata();
    }

    if (input instanceof TreeFileArtifact treeFileArtifact) {
      Object treeValue = getStoredMetadata(treeFileArtifact.getParent());
      if (treeValue != ABSENT) {
        checkArgument(
            treeValue instanceof TreeArtifactValue,
            "Requested tree file artifact under non-tree/omitted tree artifact: %s",
            input);
        return ((TreeArtifactValue) treeValue).getChildValues().get(treeFileArtifact);
      }
    }
    Object value = getStoredMetadata(input);
    if (value != ABSENT) {
      return value instanceof TreeArtifactValue treeValue
          ? treeValue.getMetadata()
          : (FileArtifactValue) value;
    }
    if (input instanceof Artifact) {
      // Non tree artifacts cannot overlap with tree files, therefore we can skip searching the
      // parents.
      return null;
    }

    // Check the trees in case input is a non-Artifact ActionInput pointing to a tree artifact file.
    // This can happen if both a TreeArtifact and a Fileset containing the TreeArtifact are inputs
    // to the same action.
    return getMetadataFromTreeArtifacts(input.getExecPath());
  }

  @Nullable
  @Override
  public FilesetOutputTree getFileset(ActionInput input) {
    checkArgument(input instanceof FilesetArtifact, input);

    return filesets.get(input);
  }

  @Override
  public Map<Artifact, FilesetOutputTree> getFilesets() {
    return Collections.unmodifiableMap(filesets);
  }

  @Nullable
  @Override
  public RunfilesArtifactValue getRunfilesMetadata(ActionInput input) {
    checkArgument(input instanceof RunfilesArtifact, input);

    Object value = getStoredMetadata(input);
    return value == ABSENT ? null : (RunfilesArtifactValue) value;
  }

  @Override
  public ImmutableList<RunfilesTree> getRunfilesTrees() {
    return ImmutableList.copyOf(runfilesTrees);
  }

  /**
   * For each tree artifact in this input map, invokes the given callback with its exec path and its
   * metadata.
   */
  public void forEachTreeArtifact(BiConsumer<PathFragment, TreeArtifactValue> consumer) {
    treeArtifacts.forEach(consumer);
  }

  /**
   * Returns metadata for given path.
   *
   * <p>This method is less efficient than {@link #getInputMetadata(ActionInput)}, please use that
   * method instead of this one when looking up {@linkplain ActionInput action inputs}.
   */
  @Nullable
  public FileArtifactValue getMetadata(PathFragment execPath) {
    Object value = getStoredMetadata(/* input= */ null, execPath);
    if (value != ABSENT) {
      return value instanceof TreeArtifactValue treeValue
          ? treeValue.getMetadata()
          : (FileArtifactValue) value;
    }

    // Fall back to searching the tree artifacts.
    return getMetadataFromTreeArtifacts(execPath);
  }

  @Nullable
  private FileArtifactValue getMetadataFromTreeArtifacts(PathFragment execPath) {
    TreeArtifactValue tree = getEnclosingTreeMetadata(execPath);
    if (tree == null) {
      return null;
    }

    Map.Entry<?, FileArtifactValue> entry = tree.findChildEntryByExecPath(execPath);
    return entry != null ? entry.getValue() : null;
  }

  @Nullable
  @Override
  public TreeArtifactValue getTreeMetadata(ActionInput input) {
    checkArgument(input instanceof TreeArtifact, input);
    return getTreeMetadata(input.getExecPath());
  }

  @Nullable
  public TreeArtifactValue getTreeMetadata(PathFragment execPath) {
    Object value = getStoredMetadata(/* input= */ null, execPath);
    return value instanceof TreeArtifactValue treeValue ? treeValue : null;
  }

  @Nullable
  @Override
  public TreeArtifactValue getEnclosingTreeMetadata(PathFragment execPath) {
    Map.Entry<PathFragment, TreeArtifactValue> entry = treeArtifacts.floorEntry(execPath);
    if (entry != null && execPath.startsWith(entry.getKey())) {
      return entry.getValue();
    }
    return null;
  }

  @Nullable
  @Override
  public ActionInput getInput(PathFragment execPath) {
    ActionInput stored = getStoredInput(/* input= */ null, execPath);
    if (stored != null) {
      return stored;
    }

    // Search ancestor paths since execPathString may point to a TreeFileArtifact within one of the
    // tree artifacts.
    TreeArtifactValue tree = getEnclosingTreeMetadata(execPath);
    if (tree == null) {
      return null;
    }

    // We must return an entry from the map since a duplicate would not have the generating action
    // key set.
    Map.Entry<TreeFileArtifact, ?> entry = tree.findChildEntryByExecPath(execPath);
    return entry != null ? entry.getKey() : null;
  }

  /**
   * Returns count of unique, top-level {@linkplain ActionInput action inputs} in the map.
   *
   * <p>Top-level means that each tree artifact, counts as 1, irrespective of the number of children
   * it has.
   */
  @Override
  public int sizeForDebugging() {
    if (sharedRunfiles == null) {
      return size;
    }
    int count = sharedRunfiles.sizeForDebugging();
    for (int i = 0; i < size; i++) {
      if (sharedRunfiles.getInput(keys[i].getExecPath()) == null) {
        count++;
      }
    }
    return count;
  }

  public void put(ActionInput input, FileArtifactValue metadata) {
    checkArgument(
        !(input instanceof TreeArtifact),
        "Can't add tree artifact: %s using put -- please use putTreeArtifact for that",
        input);
    checkArgument(
        !(input instanceof RunfilesArtifact),
        "Can't add runfiles tree: %s using put -- please use putRunfilesMetadata for that",
        input);

    ActionInput previous = putIfAbsent(input, metadata);
    checkArgument(
        !(previous instanceof TreeArtifact),
        "Tried to overwrite tree artifact with a file: '%s' with the same exec path",
        input);
  }

  public void putFileset(Artifact input, FilesetOutputTree outputTree) {
    checkArgument(input.isFileset(), input);

    filesets.put(input, outputTree);
  }

  public void putRunfilesMetadata(Artifact input, RunfilesArtifactValue metadata) {
    checkArgument(input.isRunfilesTree(), input);

    ActionInput previous = putIfAbsent(input, metadata);
    checkState(previous == null);

    runfilesTrees.add(metadata.getRunfilesTree());
  }

  public void putTreeArtifact(Artifact tree, TreeArtifactValue treeArtifactValue) {
    checkArgument(tree.isTreeArtifact(), tree);
    ActionInput previous = putIfAbsent(tree, treeArtifactValue);
    if (previous != null) {
      checkArgument(
          previous instanceof TreeArtifact,
          "Tried to overwrite file with a tree artifact: '%s' with the same exec path",
          tree);
      return;
    }

    treeArtifacts.put(tree.getExecPath(), treeArtifactValue);
  }

  @Nullable
  private ActionInput putIfAbsent(ActionInput input, Object metadata) {
    PathFragment path = input.getExecPath();
    ActionInput previous = getStoredInput(input, path);
    if (previous != null) {
      return previous;
    }
    if (size >= keys.length) {
      resize();
    }
    int bucket = path.hashCode() & (table.length - 1);
    next[size] = table[bucket];
    table[bucket] = size;
    keys[size] = input;
    values[size] = metadata;
    size++;
    return null;
  }

  @VisibleForTesting
  void clear() {
    Arrays.fill(table, -1);
    Arrays.fill(next, -1);
    Arrays.fill(keys, null);
    Arrays.fill(values, null);
    size = 0;
    sharedRunfiles = null;
    treeArtifacts.clear();
    filesets.clear();
    runfilesTrees.clear();
  }

  private void resize() {
    // Resize the data containers.
    keys = Arrays.copyOf(keys, size * 2);
    values = Arrays.copyOf(values, size * 2);
    next = Arrays.copyOf(next, size * 2);

    // Resize and recreate the table and links if necessary. We can take shortcuts here as we know
    // there are no duplicate keys.
    if (table.length < size * 2) {
      table = new int[table.length * 2];
      Arrays.fill(table, -1);
      for (int i = 0; i < size; i++) {
        int index = keys[i].getExecPath().hashCode() & (table.length - 1);
        next[i] = table[index];
        table[index] = i;
      }
    }
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("private-size", size)
        .add("all-files", sizeForDebugging())
        .add("first-fifty-private-keys", Arrays.stream(keys).limit(50).collect(toList()))
        .add("first-fifty-private-values", Arrays.stream(values).limit(50).collect(toList()))
        .toString();
  }
}
