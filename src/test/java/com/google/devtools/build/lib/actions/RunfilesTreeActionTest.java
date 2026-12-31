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

import static com.google.common.truth.Truth.assertThat;
import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.Runfiles;
import com.google.devtools.build.lib.analysis.RunfilesSupport;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.NestedSetOwnerScope;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationRegistrySetupHelpers;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class RunfilesTreeActionTest {
  // Include a partial final block.
  private static final int COUNT = 1153;
  private final InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final ArtifactRoot root =
      ArtifactRoot.asDerivedRoot(fs.getPath("/execroot"), ArtifactRoot.RootType.OUTPUT, "out");
  private final ActionInputMap original = new ActionInputMap(COUNT);
  private ImmutableList<Artifact> files;
  private RunfilesTree layout;
  private RunfilesArtifactValue first;

  @Before
  public void buildFirstTree() {
    var inputs = ImmutableList.<Artifact>builder();
    for (int i = 0; i < COUNT; i++) {
      var file = file(name(i));
      inputs.add(file);
      original.put(file, metadata(i));
    }
    files = inputs.build();
    layout = layout("link");
    first = produce(layout, files, original);
  }

  private static String name(int i) {
    return "file" + (10000 + i);
  }

  private Artifact file(String path) {
    var file = (Artifact.DerivedArtifact) ActionsTestUtil.createArtifact(root, path);
    file.setGeneratingActionKey(ActionsTestUtil.NULL_ACTION_LOOKUP_DATA);
    return file;
  }

  private static FileArtifactValue metadata(int i) {
    return FileArtifactValue.createForRemoteFileWithMaterializationData(
        Hashing.sha256().hashInt(i).asBytes(), i, 0, Instant.ofEpochSecond(1), false);
  }

  private RunfilesTree layout(String link) {
    try (var _ = NestedSetOwnerScope.enter(link)) {
      return new RunfilesSupport.RunfilesTreeImpl(
          PathFragment.create("test.runfiles"),
          new Runfiles.Builder().addSymlink(PathFragment.create(link), files.getFirst()).build());
    }
  }

  private RunfilesArtifactValue produce(
      RunfilesTree tree, List<Artifact> inputs, ActionInputMap data) {
    try (var _ = NestedSetOwnerScope.enter(tree)) {
      var action =
          new RunfilesTreeAction(
              ActionsTestUtil.NULL_ACTION_OWNER,
              tree,
              NestedSetBuilder.<Artifact>stableOrder().addAll(inputs).build(),
              ImmutableSet.of(ActionsTestUtil.createRunfilesArtifact(root, "out/test.runfiles")));
      return (RunfilesArtifactValue) action.reconstructRichDataOnActionCacheHit(data);
    }
  }

  @Test
  public void reorderWithInsertionsRemovalsAndChangesToFileMetadata() {
    var regular = new ArrayList<>(files);
    regular.remove(17);
    var extra = file(name(100) + "_extra");
    regular.add(100, extra);
    var data = new ActionInputMap(COUNT);
    for (Artifact file : regular) {
      if (!file.equals(extra) && !file.equals(files.get(500))) {
        data.put(file, original.getInputMetadata(file));
      }
    }
    data.put(extra, metadata(COUNT));
    var changed = metadata(500);
    data.put(files.get(500), changed);
    var tree = ActionsTestUtil.createTreeArtifactWithGeneratingAction(root, name(600) + "_tree");
    var fileset = ActionsTestUtil.createFilesetArtifact(root, "out/" + name(900) + "_fileset");
    data.putTreeArtifact(tree, TreeArtifactValue.empty());
    data.putFileset(fileset, FilesetOutputTree.EMPTY);
    var inputs = new ArrayList<>(regular);
    inputs.addAll(List.of(fileset, tree));

    var result = produce(layout, inputs.reversed(), data);
    changed.setExpirationTime(Instant.ofEpochSecond(2));

    var expected =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.copyOf(regular),
            regular.stream().map(data::getInputMetadata).collect(ImmutableList.toImmutableList()),
            ImmutableList.of(tree),
            ImmutableList.of(TreeArtifactValue.empty()),
            ImmutableList.of(fileset),
            ImmutableList.of(FilesetOutputTree.EMPTY));
    assertThat(result).isEqualTo(expected);
    assertThat(result.hashCode()).isEqualTo(expected.hashCode());
    assertThat(result.getMetadata()).isEqualTo(expected.getMetadata());
    var next = regular.iterator();
    result.forEachFile(
        (file, value) -> {
          assertThat(file).isSameInstanceAs(next.next());
          assertThat(value).isSameInstanceAs(data.getInputMetadata(file));
        });
    assertThat(next.hasNext()).isFalse();
    first.forEachFile(
        (file, value) -> assertThat(value.getExpirationTime()).isEqualTo(Instant.ofEpochSecond(1)));
  }

  @Test
  public void reusesUnchangedBlockButReadsCurrentLease() throws Exception {
    var values =
        files.stream().map(original::getInputMetadata).collect(ImmutableList.toImmutableList());
    var candidate = new RunfilesFiles(files, values);
    var parts = requireNonNull(RunfilesInputOrder.using(candidate, files.reverse()));
    var block = requireNonNull(candidate.split()).getFirst();
    assertThat(parts.getFirst()).isSameInstanceAs(block);
    assertThat(RunfilesTreeAction.withCurrentMetadata(block, original)).isSameInstanceAs(block);

    var current = new ActionInputMap(block.files().size());
    var renewed = metadata(0);
    renewed.setExpirationTime(Instant.ofEpochSecond(2));
    current.put(files.getFirst(), renewed);
    for (Artifact file : block.files().subList(1, block.files().size())) {
      current.put(file, original.getInputMetadata(file));
    }
    var updated = RunfilesTreeAction.withCurrentMetadata(block, current);
    assertThat(updated.metadata().getFirst()).isSameInstanceAs(renewed);
    assertThat(updated.files()).isSameInstanceAs(block.files());
    assertThat(block.metadata().getFirst()).isSameInstanceAs(values.getFirst());
  }

  @Test
  public void tiesFollowNestedSetOrder() {
    var derived = files.get(64);
    var source =
        ActionsTestUtil.createArtifact(
            ArtifactRoot.asSourceRoot(Root.fromPath(fs.getPath("/execroot"))),
            derived.getExecPathString());
    var expected = new ArrayList<>(files);
    expected.add(64, source);
    var before = produce(layout, expected, original);
    var after = produce(layout, expected.reversed(), original);
    assertThat(before.getAllArtifacts()).containsExactlyElementsIn(expected).inOrder();
    expected.set(64, derived);
    expected.set(65, source);
    assertThat(after.getAllArtifacts()).containsExactlyElementsIn(expected).inOrder();
  }

  @Test
  public void serializedBytesMatchFlatListsAndPreserveAliasesThroughOverrides() throws Exception {
    var renamed = layout("renamed");
    var override = layout("override");
    var second = produce(renamed, files.reverse(), original);
    var values = ImmutableList.of(first, second, second.withOverriddenRunfilesTree(override));
    var flat = flat(renamed);
    var expected = ImmutableList.of(flat(layout), flat, flat.withOverriddenRunfilesTree(override));
    var codecs =
        new ObjectCodecs(
                AutoRegistry.get()
                    .getBuilder()
                    .addReferenceConstants(files)
                    .addReferenceConstant(layout)
                    .addReferenceConstant(renamed)
                    .addReferenceConstant(override)
                    .build())
            .withCodecOverridesForTesting(
                SerializationRegistrySetupHelpers.analysisCachingCodecs());
    var service = FingerprintValueService.createForTesting();

    var bytes = RoundTripping.toBytesMemoizedAndBlocking(codecs, service, values);
    var decoded = codecs.deserializeMemoizedAndBlocking(service, bytes);

    assertThat(decoded).isEqualTo(expected);
    assertThat(bytes)
        .isEqualTo(RoundTripping.toBytesMemoizedAndBlocking(codecs, service, expected));
    assertThat(RoundTripping.toBytesMemoizedAndBlocking(codecs, service, decoded)).isEqualTo(bytes);
    assertThat(values.getLast().getMetadata()).isNotEqualTo(second.getMetadata());
  }

  private RunfilesArtifactValue flat(RunfilesTree tree) {
    // Independently produced trees had independent backing lists.
    return new RunfilesArtifactValue(
        tree,
        ImmutableList.copyOf(new ArrayList<>(files)),
        files.stream().map(original::getInputMetadata).collect(ImmutableList.toImmutableList()),
        ImmutableList.of(),
        ImmutableList.of(),
        ImmutableList.of(),
        ImmutableList.of());
  }
}
