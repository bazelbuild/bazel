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

package com.google.devtools.build.lib.runtime;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ActionInputMap;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.RunfilesArtifact;
import com.google.devtools.build.lib.actions.ArtifactPathResolver;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.CompletionContext;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.buildeventstream.ArtifactGroupNamer;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventProtocolOptions;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.File;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.NamedSetOfFiles;
import com.google.devtools.build.lib.buildeventstream.PathConverter;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link NamedArtifactGroup}. */
@RunWith(JUnit4.class)
public final class NamedArtifactGroupTest {

  private final FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final ArtifactRoot outputRoot =
      ArtifactRoot.asDerivedRoot(fileSystem.getPath("/execroot"), RootType.OUTPUT, "out");
  private final ActionInputMap inputMap = new ActionInputMap(0);
  private final CompletionContext completionContext =
      new CompletionContext(ArtifactPathResolver.IDENTITY, inputMap);

  private Artifact createFileArtifact(String relativePath) {
    Artifact artifact = ActionsTestUtil.createArtifact(outputRoot, relativePath);
    inputMap.put(
        artifact,
        FileArtifactValue.createForNormalFile(
            new byte[] {1, 2, 3}, /* proxy= */ null, /* size= */ 10L));
    return artifact;
  }

  private RunfilesArtifact createRunfilesArtifact(String name) {
    return ActionsTestUtil.createRunfilesArtifact(outputRoot, "out/" + name);
  }

  private static ImmutableList<Path> localFilePaths(NamedArtifactGroup group) {
    return group.referencedLocalFiles().stream().map(file -> file.path).collect(toImmutableList());
  }

  private static NamedSetOfFiles toNamedSetProto(NamedArtifactGroup group, NestedSet<?> expanded) {
    CountingArtifactGroupNamer namer = new CountingArtifactGroupNamer();
    for (NestedSet<?> nonLeaf : expanded.getNonLeaves()) {
      try (var ignored = namer.maybeName(nonLeaf)) {}
    }
    BuildEventContext eventContext =
        new BuildEventContext() {
          @Override
          public PathConverter pathConverter() {
            return new PathConverter.FileUriPathConverter();
          }

          @Override
          public ArtifactGroupNamer artifactGroupNamer() {
            return namer;
          }

          @Override
          public BuildEventProtocolOptions getOptions() {
            return Options.getDefaults(BuildEventProtocolOptions.class);
          }
        };
    BuildEvent proto = group.asStreamProto(eventContext);
    return proto.getNamedSetOfFiles();
  }

  @Test
  public void expandSet_noLeaves_returnsOriginalSetUnchanged() {
    NestedSet<Artifact> childA =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createFileArtifact("a1.txt"))
            .add(createFileArtifact("a2.txt"))
            .build();
    NestedSet<Artifact> childB =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createFileArtifact("b1.txt"))
            .add(createFileArtifact("b2.txt"))
            .build();
    NestedSet<Artifact> parent =
        NestedSetBuilder.<Artifact>stableOrder()
            .addTransitive(childA)
            .addTransitive(childB)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, parent);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(expanded).isSameInstanceAs(parent);
    assertThat(expanded.getLeaves()).isEmpty();
    assertThat(expanded.getNonLeaves()).hasSize(2);
    assertThat(group.referencedLocalFiles()).isEmpty();
    NamedSetOfFiles proto = toNamedSetProto(group, expanded);
    assertThat(proto.getFilesList()).isEmpty();
    assertThat(proto.getFileSetsList()).hasSize(2);
  }

  @Test
  public void expandSet_skippedDirectLeafWithSingleNonLeaf_recursivelyExpandsChild() {
    Artifact a1 = createFileArtifact("a1.txt");
    Artifact a2 = createFileArtifact("a2.txt");
    NestedSet<Artifact> child = NestedSetBuilder.<Artifact>stableOrder().add(a1).add(a2).build();
    NestedSet<Artifact> parent =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r1.runfiles"))
            .addTransitive(child)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, parent);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(localFilePaths(group)).containsExactly(a1.getPath(), a2.getPath());
    assertThat(expanded.getNonLeaves()).isEmpty();
    NamedSetOfFiles proto = toNamedSetProto(group, expanded);
    assertThat(proto.getFilesList().stream().map(File::getName))
        .containsExactly("a1.txt", "a2.txt");
    assertThat(proto.getFileSetsList()).isEmpty();
  }

  @Test
  public void expandSet_skippedDirectLeafWithNonStableOrderChild_recursivelyExpandsChild() {
    Artifact a1 = createFileArtifact("a1.txt");
    Artifact a2 = createFileArtifact("a2.txt");
    NestedSet<Artifact> child = NestedSetBuilder.<Artifact>compileOrder().add(a1).add(a2).build();
    NestedSet<Artifact> parent =
        NestedSetBuilder.<Artifact>compileOrder()
            .add(createRunfilesArtifact("r1.runfiles"))
            .addTransitive(child)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, parent);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(localFilePaths(group)).containsExactly(a1.getPath(), a2.getPath());
    assertThat(expanded.getNonLeaves()).isEmpty();
  }

  @Test
  public void expandSet_skippedDirectLeavesAcrossMultipleLevels_recursivelyExpandsDescendant() {
    Artifact a1 = createFileArtifact("a1.txt");
    Artifact a2 = createFileArtifact("a2.txt");
    NestedSet<Artifact> leafSet = NestedSetBuilder.<Artifact>stableOrder().add(a1).add(a2).build();
    NestedSet<Artifact> middle =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r1.runfiles"))
            .addTransitive(leafSet)
            .build();
    NestedSet<Artifact> outer =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r2.runfiles"))
            .addTransitive(middle)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, outer);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(localFilePaths(group)).containsExactly(a1.getPath(), a2.getPath());
    assertThat(expanded.getNonLeaves()).isEmpty();
  }

  @Test
  public void expandSet_skippedLeafWithInlinedNonLeafHavingNoLeaves_preservesGrandchildren() {
    NestedSet<Artifact> grandchildA =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createFileArtifact("a1.txt"))
            .add(createFileArtifact("a2.txt"))
            .build();
    NestedSet<Artifact> grandchildB =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createFileArtifact("b1.txt"))
            .add(createFileArtifact("b2.txt"))
            .build();
    NestedSet<Artifact> middle =
        NestedSetBuilder.<Artifact>stableOrder()
            .addTransitive(grandchildA)
            .addTransitive(grandchildB)
            .build();
    NestedSet<Artifact> outer =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r1.runfiles"))
            .addTransitive(middle)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, outer);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(expanded.getLeaves()).isEmpty();
    assertThat(expanded.getNonLeaves()).hasSize(2);
    assertThat(group.referencedLocalFiles()).isEmpty();
  }

  @Test
  public void expandSet_allLeavesSkippedRecursively_returnsEmptySet() {
    NestedSet<Artifact> inner =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r1.runfiles"))
            .add(createRunfilesArtifact("r2.runfiles"))
            .build();
    NestedSet<Artifact> outer =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(createRunfilesArtifact("r3.runfiles"))
            .addTransitive(inner)
            .build();

    NestedSet<?> expanded = NamedArtifactGroup.expandSet(completionContext, outer);
    NamedArtifactGroup group = new NamedArtifactGroup("0", completionContext, expanded);

    assertThat(expanded.isEmpty()).isTrue();
    assertThat(group.referencedLocalFiles()).isEmpty();
  }

  @Test
  public void expandSet_linkOrderSharedBackingArrayChildren_doesNotExposeRawArtifacts() {
    Artifact a1 = createFileArtifact("a1.txt");
    Artifact a2 = createFileArtifact("a2.txt");
    NestedSet<Artifact> child1 = NestedSetBuilder.<Artifact>linkOrder().add(a1).add(a2).build();
    NestedSet<Artifact> child2 = NestedSetBuilder.<Artifact>linkOrder().add(a1).add(a2).build();
    NestedSet<Artifact> parentNoDirects =
        NestedSetBuilder.<Artifact>newBuilder(Order.LINK_ORDER)
            .addTransitive(child1)
            .addTransitive(child2)
            .build();
    NestedSet<Artifact> parentWithSkippedDirect =
        NestedSetBuilder.<Artifact>newBuilder(Order.LINK_ORDER)
            .add(createRunfilesArtifact("r1.runfiles"))
            .addTransitive(child1)
            .addTransitive(child2)
            .build();

    NestedSet<?> expandedNoDirects =
        NamedArtifactGroup.expandSet(completionContext, parentNoDirects);
    NamedArtifactGroup groupNoDirects =
        new NamedArtifactGroup("0", completionContext, expandedNoDirects);
    assertThat(expandedNoDirects).isSameInstanceAs(parentNoDirects);
    assertThat(expandedNoDirects.getLeaves()).isEmpty();
    assertThat(expandedNoDirects.getNonLeaves()).hasSize(2);
    assertThat(groupNoDirects.referencedLocalFiles()).isEmpty();
    NamedSetOfFiles protoNoDirects = toNamedSetProto(groupNoDirects, expandedNoDirects);
    assertThat(protoNoDirects.getFilesList()).isEmpty();
    assertThat(protoNoDirects.getFileSetsList()).hasSize(2);

    NestedSet<?> expandedWithSkippedDirect =
        NamedArtifactGroup.expandSet(completionContext, parentWithSkippedDirect);
    NamedArtifactGroup groupWithSkippedDirect =
        new NamedArtifactGroup("1", completionContext, expandedWithSkippedDirect);
    assertThat(expandedWithSkippedDirect.getLeaves()).isEmpty();
    assertThat(expandedWithSkippedDirect.getNonLeaves()).hasSize(2);
    assertThat(groupWithSkippedDirect.referencedLocalFiles()).isEmpty();
    NamedSetOfFiles protoWithSkippedDirect =
        toNamedSetProto(groupWithSkippedDirect, expandedWithSkippedDirect);
    assertThat(protoWithSkippedDirect.getFilesList()).isEmpty();
    assertThat(protoWithSkippedDirect.getFileSetsList()).hasSize(2);
  }
}
