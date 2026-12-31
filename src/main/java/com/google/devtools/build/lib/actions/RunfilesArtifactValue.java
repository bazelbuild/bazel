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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.base.MoreObjects;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.FileArtifactValue.ConstantMetadataValue;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.lib.util.Fingerprint;

/**
 * The artifacts behind a runfiles tree.
 *
 * <p>NB: since this class contains a nested set (through {@link RunfilesTree}), {@link
 * RunfilesTreeAction} needs to be special-cased in {@code
 * Actions.assignOwnersAndThrowIfConflictMaybeToleratingSharedActions}. The comment in that method
 * explains why.
 */
@AutoCodec
public final class RunfilesArtifactValue implements RichArtifactData {

  /** A callback for consuming artifacts in a runfiles tree. */
  @FunctionalInterface
  public interface RunfilesConsumer<T> {
    void accept(Artifact artifact, T metadata);
  }

  private final FileArtifactValue metadata;
  private final RunfilesTree runfilesTree;

  private final RunfilesFiles files;

  // Parallel lists.
  private final ImmutableList<Artifact> trees;
  private final ImmutableList<TreeArtifactValue> treeValues;

  // Parallel lists
  private final ImmutableList<Artifact> filesets;
  private final ImmutableList<FilesetOutputTree> filesetValues;

  @AutoCodec.Instantiator
  public RunfilesArtifactValue(
      RunfilesTree runfilesTree,
      ImmutableList<Artifact> filesForSerialization,
      ImmutableList<FileArtifactValue> metadataForSerialization,
      ImmutableList<Artifact> trees,
      ImmutableList<TreeArtifactValue> treeValues,
      ImmutableList<Artifact> filesets,
      ImmutableList<FilesetOutputTree> filesetValues) {
    this(
        runfilesTree,
        new RunfilesFiles(filesForSerialization, metadataForSerialization),
        trees,
        treeValues,
        filesets,
        filesetValues);
  }

  ImmutableList<Artifact> filesForSerialization() {
    return files.forSerialization().files();
  }

  ImmutableList<FileArtifactValue> metadataForSerialization() {
    return files.forSerialization().metadata();
  }

  RunfilesArtifactValue(
      RunfilesTree runfilesTree,
      RunfilesFiles files,
      ImmutableList<Artifact> trees,
      ImmutableList<TreeArtifactValue> treeValues,
      ImmutableList<Artifact> filesets,
      ImmutableList<FilesetOutputTree> filesetValues) {
    this.runfilesTree = checkNotNull(runfilesTree);
    this.files = checkNotNull(files);
    this.trees = checkNotNull(trees);
    this.treeValues = checkNotNull(treeValues);
    this.filesets = checkNotNull(filesets);
    this.filesetValues = checkNotNull(filesetValues);
    checkArgument(
        trees.size() == treeValues.size() && filesets.size() == filesetValues.size(),
        "Size mismatch: %s",
        this);

    // Compute the digest of this runfiles tree by combining its layout and the digests of every
    // artifact it references.
    this.metadata = FileArtifactValue.createSymlinkTreeProxy(computeDigest());
  }

  private byte[] computeDigest() {
    Fingerprint result = new Fingerprint();

    var mapping = runfilesTree.getMapping();
    result.addInt(mapping.size());
    mapping.forEach(
        (path, artifact) -> {
          result.addPath(path);
          result.addBoolean(artifact != null);
          if (artifact != null) {
            result.addPath(artifact.getExecPath());
          }
        });

    result.addInt(files.size);
    files.forEach(
        (file, value) ->
            (file.isConstantMetadata() ? ConstantMetadataValue.INSTANCE : value).addTo(result));

    result.addInt(trees.size());
    for (int i = 0; i < trees.size(); i++) {
      result.addBytes(treeValues.get(i).getDigest());
    }

    result.addInt(filesets.size());
    for (int i = 0; i < filesets.size(); i++) {
      FilesetOutputTree fileset = filesetValues.get(i);
      fileset.addTo(result);
    }

    return result.digestAndReset();
  }

  public RunfilesArtifactValue withOverriddenRunfilesTree(RunfilesTree overrideTree) {
    return new RunfilesArtifactValue(
        overrideTree, files, trees, treeValues, filesets, filesetValues);
  }

  /** Returns the data of the artifact for this value, as computed by the action cache checker. */
  public FileArtifactValue getMetadata() {
    return metadata;
  }

  /** Returns the runfiles tree this value represents. */
  public RunfilesTree getRunfilesTree() {
    return runfilesTree;
  }

  /**
   * Returns all artifacts in the runfiles tree this value represents. Tree artifacts and filesets
   * are included, but are not expanded.
   *
   * <p>This is similar to calling {@link RunfilesTree#getArtifacts} on the result of {@link
   * #getRunfilesTree}, except this method additionally includes manifest files.
   */
  public Iterable<Artifact> getAllArtifacts() {
    return Iterables.concat(files.files(), trees, filesets);
  }

  /** Visits the file artifacts that this runfiles artifact expands to, together with their data. */
  public void forEachFile(RunfilesConsumer<FileArtifactValue> consumer) {
    files.forEach(consumer);
  }

  /** Visits the tree artifacts that this runfiles artifact expands to, together with their data. */
  public void forEachTree(RunfilesConsumer<TreeArtifactValue> consumer) {
    for (int i = 0; i < trees.size(); i++) {
      consumer.accept(trees.get(i), treeValues.get(i));
    }
  }

  /**
   * Visits the fileset artifacts that this runfiles artifact expands to, together with their data.
   */
  public void forEachFileset(RunfilesConsumer<FilesetOutputTree> consumer) {
    for (int i = 0; i < filesets.size(); i++) {
      consumer.accept(filesets.get(i), filesetValues.get(i));
    }
  }

  @Override
  public boolean equals(Object o) {
    // This method, seemingly erroneously, does not check whether the runfilesTree of the two
    // objects are equivalent. This is because it's unnecessary because the layout of the runfiles
    // tree is already factored into the equality decision in two ways:
    // - Through "metadata", which takes the layout into account (see computeDigest())
    // - Through the runfiles input manifest file, which is part of the runfiles tree, which
    //   contains the exact mapping and whose digest is in "fileValues"
    if (this == o) {
      return true;
    }
    if (!(o instanceof RunfilesArtifactValue that)) {
      return false;
    }
    return metadata.equals(that.metadata)
        && files.sameContents(that.files)
        && trees.equals(that.trees)
        && treeValues.equals(that.treeValues)
        && filesets.equals(that.filesets)
        && filesetValues.equals(that.filesetValues);
  }

  @Override
  public int hashCode() {
    return metadata.hashCode();
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("metadata", metadata)
        .add("files", files.files())
        .add("fileValues", files.metadata())
        .add("trees", trees)
        .add("treeValues", treeValues)
        .add("filesets", filesets)
        .add("filesetValues", filesetValues)
        .toString();
  }
}
