// Copyright 2015 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionConflictException;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.actions.ActionOwner;
import com.google.devtools.build.lib.actions.ActionTemplate;
import com.google.devtools.build.lib.actions.Actions;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.BasicActionLookupValue;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.MetadataDigestUtils;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.actions.util.TestAction.DummyAction;
import com.google.devtools.build.lib.analysis.actions.SpawnActionTemplate;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.skyframe.ActionTemplateExpansionValue.ActionTemplateExpansionKey;
import com.google.devtools.build.lib.skyframe.ArtifactFunction.SourceArtifactException;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileStatusWithDigestAdapter;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.skyframe.Differencer.DiffWithDelta.Delta;
import com.google.devtools.build.skyframe.EvaluationContext;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ArtifactFunction}. */
// Doesn't actually need any particular Skyframe, but is only relevant to Skyframe full mode.
@RunWith(JUnit4.class)
public class ArtifactFunctionTest extends ArtifactFunctionTestCase {

  @Before
  public final void setUp() {
    delegateActionExecutionFunction = new SimpleActionExecutionFunction();
  }

  private void assertFileArtifactValueMatches() throws Exception {
    Artifact output = createDerivedArtifact("output");
    Path path = output.getPath();
    file(path, "contents");
    assertValueMatches(path.stat(), path.getDigest(), evaluateFileArtifactValue(output));
  }

  @Test
  public void testBasicArtifact() throws Exception {
    fastDigest = false;
    assertFileArtifactValueMatches();
  }

  @Test
  public void testBasicArtifactWithXattr() throws Exception {
    fastDigest = true;
    assertFileArtifactValueMatches();
  }

  @Test
  public void sourceSymlinkRetargetSameBytesChangesLocalActionCacheDigest() throws Exception {
    Artifact input = createSourceArtifact("link");
    writeFile(root.getRelative("a"), "same");
    writeFile(root.getRelative("b"), "same");
    Path link = input.getPath();
    link.createSymbolicLink(PathFragment.create("a"));
    FileArtifactValue before = evaluateFileArtifactValue(input);

    link.delete();
    link.createSymbolicLink(PathFragment.create("b"));
    differencer.invalidate(ImmutableList.of(FileStateValue.key(input.getRootedPath())));
    FileArtifactValue after = evaluateFileArtifactValue(input);
    assertThat(after.getDigest()).isEqualTo(before.getDigest());
    assertThat(after).isNotEqualTo(before);
    assertThat(after.couldBeModifiedSince(before)).isTrue();
    assertThat(MetadataDigestUtils.fromMetadata(ImmutableMap.of(input.getExecPath(), after)))
        .isNotEqualTo(
            MetadataDigestUtils.fromMetadata(ImmutableMap.of(input.getExecPath(), before)));
  }

  @Test
  public void sourceSymlinkWithEarlyFileMetadataRetainsProvenance() throws Exception {
    Artifact input = createSourceArtifact("link");
    Path target = root.getRelative("target");
    writeFile(target, "same");
    input.getPath().createSymbolicLink(PathFragment.create("target"));
    FileArtifactValue cachedMetadata = FileArtifactValue.createForTesting(target);
    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(createSourceArtifact("target").getRootedPath()),
            Delta.justNew(new FileStateValue.RegularFileStateValueWithMetadata(cachedMetadata))));

    FileArtifactValue value = evaluateFileArtifactValue(input);
    assertThat(value.getDigest()).isEqualTo(cachedMetadata.getDigest());
    assertThat(value.getSourceSymlinkProvenance()).isNotNull();
    assertThat(value.couldBeModifiedSince(cachedMetadata)).isTrue();
    assertThat(MetadataDigestUtils.fromMetadata(ImmutableMap.of(input.getExecPath(), value)))
        .isNotEqualTo(
            MetadataDigestUtils.fromMetadata(
                ImmutableMap.of(input.getExecPath(), cachedMetadata)));
  }

  private void assertDirectoryCacheDigestChanges(
      Artifact input, FileArtifactValue before, FileArtifactValue after) {
    assertThat(after.getDigest()).isNotEqualTo(before.getDigest());
    assertThat(after.couldBeModifiedSince(before)).isTrue();
    assertThat(MetadataDigestUtils.fromMetadata(ImmutableMap.of(input.getExecPath(), after)))
        .isNotEqualTo(
            MetadataDigestUtils.fromMetadata(ImmutableMap.of(input.getExecPath(), before)));
  }

  @Test
  public void sourceDirectoryRootLinkRetargetEqualContentsChangesCacheDigest() throws Exception {
    Artifact input = createSourceArtifact("link");
    writeFile(root.getRelative("a/child"), "same");
    writeFile(root.getRelative("b/child"), "same");
    Path link = input.getPath();
    link.createSymbolicLink(PathFragment.create("a"));
    FileArtifactValue before = evaluateFileArtifactValue(input);

    link.delete();
    link.createSymbolicLink(PathFragment.create("b"));
    differencer.invalidate(ImmutableList.of(FileStateValue.key(input.getRootedPath())));
    assertDirectoryCacheDigestChanges(input, before, evaluateFileArtifactValue(input));
  }

  @Test
  public void sourceDirectoryRootLinkRawSpellingChangesCacheDigest() throws Exception {
    Artifact input = createSourceArtifact("link");
    writeFile(root.getRelative("dir/child"), "same");
    input.getPath().createSymbolicLink(PathFragment.create("dir"));
    // The filesystem normalizes link targets; inject two states with identical normalized targets.
    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(input.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(
                    PathFragment.create("dir"), "./dir"))));
    FileArtifactValue before = evaluateFileArtifactValue(input);

    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(input.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(PathFragment.create("dir"), "dir"))));
    assertDirectoryCacheDigestChanges(input, before, evaluateFileArtifactValue(input));
  }

  @Test
  public void emptySourceDirectoryBelowLinkRawSpellingChangesCacheDigest() throws Exception {
    Artifact link = createSourceArtifact("link");
    Artifact input = createSourceArtifact("link/empty");
    root.getRelative("dir/empty").createDirectoryAndParents();
    link.getPath().createSymbolicLink(PathFragment.create("dir"));
    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(link.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(
                    PathFragment.create("dir"), "./dir"))));
    FileArtifactValue before = evaluateFileArtifactValue(input);

    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(link.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(PathFragment.create("dir"), "dir"))));
    assertDirectoryCacheDigestChanges(input, before, evaluateFileArtifactValue(input));
  }

  @Test
  public void sourceDirectoryNestedLinkRawSpellingChangesCacheDigest() throws Exception {
    Artifact input = createSourceArtifact("parent");
    Artifact link = createSourceArtifact("parent/link");
    writeFile(root.getRelative("parent/dir/child"), "same");
    link.getPath().createSymbolicLink(PathFragment.create("dir"));
    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(link.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(
                    PathFragment.create("dir"), "./dir"))));
    FileArtifactValue before = evaluateFileArtifactValue(input);

    differencer.inject(
        ImmutableMap.of(
            FileStateValue.key(link.getRootedPath()),
            Delta.justNew(
                new FileStateValue.SymlinkFileStateValue(PathFragment.create("dir"), "dir"))));
    assertDirectoryCacheDigestChanges(input, before, evaluateFileArtifactValue(input));
  }

  @Test
  public void sourceDirectoryNestedLinkRetargetEqualContentsChangesCacheDigest() throws Exception {
    Artifact input = createSourceArtifact("parent");
    Artifact linkedFile = createSourceArtifact("parent/link/child");
    Artifact link = createSourceArtifact("parent/link");
    writeFile(root.getRelative("parent/a/child"), "same");
    writeFile(root.getRelative("parent/b/child"), "same");
    Path linkPath = link.getPath();
    linkPath.createSymbolicLink(PathFragment.create("a"));
    FileArtifactValue before = evaluateFileArtifactValue(input);
    FileArtifactValue linkedFileBefore = evaluateFileArtifactValue(linkedFile);

    linkPath.delete();
    linkPath.createSymbolicLink(PathFragment.create("b"));
    differencer.invalidate(ImmutableList.of(FileStateValue.key(link.getRootedPath())));
    assertDirectoryCacheDigestChanges(input, before, evaluateFileArtifactValue(input));
    assertThat(evaluateFileArtifactValue(linkedFile).getDigest())
        .isEqualTo(linkedFileBefore.getDigest());
  }

  @Test
  public void testMissingNonMandatoryArtifact() throws Throwable {
    Artifact input = createSourceArtifact("input1");
    assertThat(evaluateArtifactValue(input)).isNotNull();
  }

  @Test
  public void testUnreadableInputWithFsWithAvailableDigest() throws Throwable {
    final byte[] expectedDigest = {1, 2, 3, 4};
    setupRoot(
        new CustomInMemoryFs() {
          @Override
          public byte[] getDigest(PathFragment path) throws IOException {
            return path.getBaseName().equals("unreadable") ? expectedDigest : super.getDigest(path);
          }
        });

    Artifact input = createSourceArtifact("unreadable");
    Path inputPath = input.getPath();
    file(inputPath, "dummynotused");
    inputPath.chmod(0);

    FileArtifactValue value = (FileArtifactValue) evaluateArtifactValue(input);

    FileStatus stat = inputPath.stat();
    assertThat(value.getSize()).isEqualTo(stat.getSize());
    assertThat(value.getDigest()).isEqualTo(expectedDigest);
  }

  /**
   * Tests that ArtifactFunction rethrows a transitive {@link IOException} as an {@link
   * SourceArtifactException}.
   */
  @Test
  public void testIOException_endToEnd() throws Throwable {
    IOException exception = new IOException("beep");
    setupRoot(
        new CustomInMemoryFs() {
          @Override
          public FileStatus statIfFound(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getBaseName().equals("bad")) {
              throw exception;
            }
            return super.statIfFound(path, followSymlinks);
          }
        });
    Artifact sourceArtifact = createSourceArtifact("bad");
    SourceArtifactException e =
        assertThrows(SourceArtifactException.class, () -> evaluateArtifactValue(sourceArtifact));
    assertThat(e)
        .hasMessageThat()
        .isEqualTo("error reading file '" + sourceArtifact.getExecPathString() + "': beep");
  }

  @Test
  public void testActionTreeArtifactOutput() throws Throwable {
    TreeArtifact artifact = createDerivedTreeArtifactWithAction("treeArtifact");
    TreeFileArtifact treeFileArtifact1 = createFakeTreeFileArtifact(artifact, "child1", "hello1");
    TreeFileArtifact treeFileArtifact2 = createFakeTreeFileArtifact(artifact, "child2", "hello2");

    TreeArtifactValue value = (TreeArtifactValue) evaluateArtifactValue(artifact);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact1);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact2);
    assertThat(value.getChildValues().get(treeFileArtifact1).getDigest()).isNotNull();
    assertThat(value.getChildValues().get(treeFileArtifact2).getDigest()).isNotNull();
  }

  @Test
  public void testSpawnActionTemplate() throws Throwable {
    // artifact1 is a tree artifact generated by normal action.
    TreeArtifact artifact1 = createDerivedTreeArtifactWithAction("treeArtifact1");
    createFakeTreeFileArtifact(artifact1, "child1", "hello1");
    createFakeTreeFileArtifact(artifact1, "child2", "hello2");

    // artifact2 is a tree artifact generated by action template.
    TreeArtifact artifact2 = createDerivedTreeArtifactOnly("treeArtifact2");
    SpawnActionTemplate actionTemplate =
        ActionsTestUtil.createDummySpawnActionTemplate(artifact1, artifact2);
    actions.add(actionTemplate);
    TreeFileArtifact treeFileArtifact1 =
        createFakeExpansionTreeFileArtifact(actionTemplate, artifact2, "child1", "hello1");
    TreeFileArtifact treeFileArtifact2 =
        createFakeExpansionTreeFileArtifact(actionTemplate, artifact2, "child2", "hello2");

    TreeArtifactValue value = (TreeArtifactValue) evaluateArtifactValue(artifact2);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact1);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact2);
    assertThat(value.getChildValues().get(treeFileArtifact1).getDigest()).isNotNull();
    assertThat(value.getChildValues().get(treeFileArtifact2).getDigest()).isNotNull();
  }

  @Test
  public void testConsecutiveSpawnActionTemplates() throws Throwable {
    // artifact1 is a tree artifact generated by normal action.
    TreeArtifact artifact1 = createDerivedTreeArtifactWithAction("treeArtifact1");
    createFakeTreeFileArtifact(artifact1, "child1", "hello1");
    createFakeTreeFileArtifact(artifact1, "child2", "hello2");

    // artifact2 is a tree artifact generated by action template.
    TreeArtifact artifact2 = createDerivedTreeArtifactOnly("treeArtifact2");
    SpawnActionTemplate template2 =
        ActionsTestUtil.createDummySpawnActionTemplate(artifact1, artifact2);
    actions.add(template2);
    createFakeExpansionTreeFileArtifact(template2, artifact2, "child1", "hello1");
    createFakeExpansionTreeFileArtifact(template2, artifact2, "child2", "hello2");

    // artifact3 is a tree artifact generated by action template.
    TreeArtifact artifact3 = createDerivedTreeArtifactOnly("treeArtifact3");
    SpawnActionTemplate template3 =
        ActionsTestUtil.createDummySpawnActionTemplate(artifact2, artifact3);
    actions.add(template3);
    TreeFileArtifact treeFileArtifact1 =
        createFakeExpansionTreeFileArtifact(template3, artifact3, "child1", "hello1");
    TreeFileArtifact treeFileArtifact2 =
        createFakeExpansionTreeFileArtifact(template3, artifact3, "child2", "hello2");

    TreeArtifactValue value = (TreeArtifactValue) evaluateArtifactValue(artifact3);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact1);
    assertThat(value.getChildValues()).containsKey(treeFileArtifact2);
    assertThat(value.getChildValues().get(treeFileArtifact1).getDigest()).isNotNull();
    assertThat(value.getChildValues().get(treeFileArtifact2).getDigest()).isNotNull();
  }

  @Test
  public void testActionTemplateGeneratesMultipleOutputTreesFromDifferentActions()
      throws Throwable {
    // `inputTree` is a tree artifact generated by normal action.
    TreeArtifact inputTree = createDerivedTreeArtifactWithAction("treeArtifact1");
    createFakeTreeFileArtifact(inputTree, "child1", "hello1");
    createFakeTreeFileArtifact(inputTree, "child2", "hello2");
    TreeArtifact outputTree1 = createDerivedTreeArtifactOnly("treeArtifact2");
    TreeArtifact outputTree2 = createDerivedTreeArtifactOnly("treeArtifact3");
    ActionTemplate<DummyAction> template =
        new TestActionTemplate(
            ImmutableList.of(inputTree), ImmutableSet.of(outputTree1, outputTree2)) {
          @Override
          public ImmutableList<DummyAction> generateActionsForInputArtifacts(
              ImmutableList<TreeFileArtifact> inputTreeFileArtifacts,
              ActionLookupKey artifactOwner,
              EventHandler eventHandler) {
            ImmutableList.Builder<DummyAction> actions = ImmutableList.builder();
            for (TreeArtifact outputTree : ImmutableSet.of(outputTree1, outputTree2)) {
              TreeFileArtifact output =
                  TreeFileArtifact.createTemplateExpansionOutput(
                      outputTree, "child", artifactOwner);
              actions.add(new DummyAction(NestedSetBuilder.emptySet(Order.STABLE_ORDER), output));
            }
            return actions.build();
          }
        };
    actions.add(template);
    TreeFileArtifact treeFileArtifact1 =
        createFakeExpansionTreeFileArtifact(template, outputTree1, "child", "hello");
    TreeFileArtifact treeFileArtifact2 =
        createFakeExpansionTreeFileArtifact(template, outputTree2, "child", "hello");
    TreeArtifactValue value = (TreeArtifactValue) evaluateArtifactValue(outputTree1);
    TreeArtifactValue value2 = (TreeArtifactValue) evaluateArtifactValue(outputTree2);

    assertThat(value.getChildValues()).containsKey(treeFileArtifact1);
    assertThat(value2.getChildValues()).containsKey(treeFileArtifact2);
    // The TreeArtifactValue for outputTree1 should not contain the child from outputTree2 and vice
    // versa.
    assertThat(value.getChildValues()).doesNotContainKey(treeFileArtifact2);
    assertThat(value2.getChildValues()).doesNotContainKey(treeFileArtifact1);
    assertThat(value.getChildValues().get(treeFileArtifact1).getDigest()).isNotNull();
    assertThat(value2.getChildValues().get(treeFileArtifact2).getDigest()).isNotNull();
  }

  @Test
  public void testSubdirectoryArtifactsGetFlattenedIntoTopLevelTreeArtifact() throws Throwable {
    TreeArtifact inputTree = createDerivedTreeArtifactWithAction("inputTree");
    createFakeTreeFileArtifact(inputTree, "child1", "hello1");
    createFakeTreeFileArtifact(inputTree, "child2", "hello2");
    TreeArtifact topLevelTree = createDerivedTreeArtifactOnly("topLevelTree");
    // topLevelTree is a tree artifact generated by action template.
    ActionTemplate<DummyAction> template =
        new TestActionTemplate(ImmutableList.of(inputTree), ImmutableSet.of(topLevelTree)) {
          @Override
          public ImmutableList<DummyAction> generateActionsForInputArtifacts(
              ImmutableList<TreeFileArtifact> inputTreeFileArtifacts,
              ActionLookupKey artifactOwner,
              EventHandler eventHandler) {
            ImmutableList.Builder<DummyAction> actions = ImmutableList.builder();
            actions.add(
                new DummyAction(
                    NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                    TreeFileArtifact.createTemplateExpansionOutput(
                        topLevelTree, "file1.txt", artifactOwner)));
            actions.add(
                new DummyAction(
                    NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                    TreeArtifact.createSubTreeArtifact(
                        topLevelTree, PathFragment.create("subdir1"), artifactOwner)));
            actions.add(
                new DummyAction(
                    NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                    TreeArtifact.createSubTreeArtifact(
                        topLevelTree, PathFragment.create("subdir2"), artifactOwner)));
            return actions.build();
          }
        };
    actions.add(template);
    topLevelTree.setGeneratingActionKey(ActionLookupData.create(ALL_OWNER, actions.size() - 1));

    TreeFileArtifact file1 =
        createFakeExpansionTreeFileArtifact(template, topLevelTree, "file1.txt", "hello");
    TreeArtifact subTree1 = createSubTreeArtifact("subdir1", topLevelTree, 1);
    TreeFileArtifact file2 = createFakeTreeFileArtifact(subTree1, "child1", "hello1");
    TreeFileArtifact file3 = createFakeTreeFileArtifact(subTree1, "child2", "hello2");
    TreeArtifact subTree2 = createSubTreeArtifact("subdir2", topLevelTree, 2);
    TreeFileArtifact file4 = createFakeTreeFileArtifact(subTree2, "child1", "hello1");
    TreeFileArtifact file5 = createFakeTreeFileArtifact(subTree2, "child2", "hello2");

    TreeArtifactValue topTreeValue = (TreeArtifactValue) evaluateArtifactValue(topLevelTree);
    TreeArtifactValue subTree1Value = (TreeArtifactValue) evaluateArtifactValue(subTree1);
    TreeArtifactValue subTree2Value = (TreeArtifactValue) evaluateArtifactValue(subTree2);
    // The top level tree artifact value should contain a flattened view of all the files under it
    // (including the files from its subdirectories).
    assertThat(topTreeValue.getChildren()).containsExactly(file1, file2, file3, file4, file5);
    // Whilst the subtree tree artifact values only contain the files directly under them.
    assertThat(subTree1Value.getChildren()).containsExactly(file2, file3);
    assertThat(subTree2Value.getChildren()).containsExactly(file4, file5);
  }

  private static void file(Path path, String contents) throws Exception {
    path.getParentDirectory().createDirectoryAndParents();
    writeFile(path, contents);
  }

  private Artifact createSourceArtifact(String path) {
    return ActionsTestUtil.createArtifactWithExecPath(
        ArtifactRoot.asSourceRoot(Root.fromPath(root)), PathFragment.create(path));
  }

  private DerivedArtifact createDerivedArtifact(String path) {
    PathFragment execPath = PathFragment.create("out").getRelative(path);
    DerivedArtifact output =
        DerivedArtifact.create(
            ArtifactRoot.asDerivedRoot(root, RootType.OUTPUT, "out"), execPath, ALL_OWNER);
    actions.add(new DummyAction(NestedSetBuilder.emptySet(Order.STABLE_ORDER), output));
    output.setGeneratingActionKey(ActionLookupData.create(ALL_OWNER, actions.size() - 1));
    return output;
  }

  private TreeArtifact createDerivedTreeArtifactWithAction(String path) {
    TreeArtifact treeArtifact = createDerivedTreeArtifactOnly(path);
    actions.add(new DummyAction(NestedSetBuilder.emptySet(Order.STABLE_ORDER), treeArtifact));
    treeArtifact.setGeneratingActionKey(ActionLookupData.create(ALL_OWNER, actions.size() - 1));
    return treeArtifact;
  }

  private TreeArtifact createDerivedTreeArtifactOnly(String path) {
    PathFragment execPath = PathFragment.create("out").getRelative(path);
    return TreeArtifact.create(
        ArtifactRoot.asDerivedRoot(root, RootType.OUTPUT, "out"), execPath, ALL_OWNER);
  }

  private TreeArtifact createSubTreeArtifact(
      String path, TreeArtifact parent, int templateActionIndex) {
    ActionTemplateExpansionKey key =
        ActionTemplateExpansionValue.key(
            parent.getArtifactOwner(), parent.getGeneratingActionKey().getActionIndex());
    return TreeArtifact.createSubTreeArtifact(
        parent, PathFragment.create(path), ActionLookupData.create(key, templateActionIndex));
  }

  @CanIgnoreReturnValue
  private static TreeFileArtifact createFakeTreeFileArtifact(
      TreeArtifact treeArtifact, String parentRelativePath, String content) throws Exception {
    TreeFileArtifact treeFileArtifact =
        TreeFileArtifact.createTreeOutput(treeArtifact, parentRelativePath);
    Path path = treeFileArtifact.getPath();
    path.getParentDirectory().createDirectoryAndParents();
    writeFile(path, content);
    return treeFileArtifact;
  }

  @CanIgnoreReturnValue
  private TreeFileArtifact createFakeExpansionTreeFileArtifact(
      ActionTemplate<?> actionTemplate,
      TreeArtifact outputTreeArtifact,
      String parentRelativePath,
      String content)
      throws Exception {
    int actionIndex = Iterables.indexOf(actions, actionTemplate::equals);
    Preconditions.checkState(actionIndex >= 0, "%s not registered", actionTemplate);
    TreeFileArtifact treeFileArtifact =
        TreeFileArtifact.createTemplateExpansionOutput(
            outputTreeArtifact,
            parentRelativePath,
            ActionTemplateExpansionValue.key(ALL_OWNER, actionIndex));
    Path path = treeFileArtifact.getPath();
    path.getParentDirectory().createDirectoryAndParents();
    writeFile(path, content);
    return treeFileArtifact;
  }

  private static void assertValueMatches(FileStatus file, byte[] digest, FileArtifactValue value)
      throws IOException {
    assertThat(value.getSize()).isEqualTo(file.getSize());
    if (digest == null) {
      assertThat(value.getDigest()).isNull();
      assertThat(value.getModifiedTime()).isEqualTo(file.getLastModifiedTimeNanos());
    } else {
      assertThat(value.getDigest()).isEqualTo(digest);
    }
  }

  private FileArtifactValue evaluateFileArtifactValue(Artifact artifact) throws Exception {
    SkyValue value = evaluateArtifactValue(artifact);
    assertThat(value).isInstanceOf(FileArtifactValue.class);
    return (FileArtifactValue) value;
  }

  private SkyValue evaluateArtifactValue(Artifact artifact) throws Exception {
    SkyKey key = Artifact.key(artifact);
    EvaluationResult<SkyValue> result = evaluate(ImmutableList.of(key).toArray(new SkyKey[0]));
    if (result.hasError()) {
      throw result.getError().getException();
    }
    SkyValue value = result.get(key);
    if (value instanceof ActionExecutionValue actionExecutionValue) {
      return actionExecutionValue.getExistingFileArtifactValue(artifact);
    }
    return value;
  }

  private void setGeneratingActions()
      throws InterruptedException,
          ActionConflictException,
          Actions.ArtifactGeneratedByOtherRuleException,
          Actions.SourceArtifactUsedAsOutputException {
    if (evaluator.getExistingValue(ALL_OWNER) == null) {
      ImmutableList<ActionAnalysisMetadata> generatingActions = ImmutableList.copyOf(actions);
      Actions.assignOwnersAndThrowIfConflictToleratingSharedActions(
          actionKeyContext, generatingActions, ALL_OWNER);
      differencer.inject(
          ImmutableMap.of(ALL_OWNER, Delta.justNew(new BasicActionLookupValue(generatingActions))));
    }
  }

  private <E extends SkyValue> EvaluationResult<E> evaluate(SkyKey... keys)
      throws InterruptedException,
          ActionConflictException,
          Actions.ArtifactGeneratedByOtherRuleException,
          Actions.SourceArtifactUsedAsOutputException {
    setGeneratingActions();
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(SkyframeExecutor.DEFAULT_THREAD_COUNT)
            .setEventHandler(NullEventHandler.INSTANCE)
            .build();
    return evaluator.evaluate(Arrays.asList(keys), evaluationContext);
  }

  /**
   * Value builder for actions that just stats and stores the output file (which must either be
   * orphaned or exist).
   */
  private static final class SimpleActionExecutionFunction implements SkyFunction {
    SimpleActionExecutionFunction() {}

    @Override
    public SkyValue compute(SkyKey skyKey, Environment env) throws InterruptedException {
      Map<Artifact, FileArtifactValue> artifactData = new HashMap<>();
      Map<Artifact, TreeArtifactValue> treeArtifactData = new HashMap<>();
      ActionLookupData actionLookupData = (ActionLookupData) skyKey.argument();
      ActionLookupValue actionLookupValue =
          (ActionLookupValue) env.getValue(actionLookupData.getActionLookupKey());
      Action action = actionLookupValue.getAction(actionLookupData.getActionIndex());
      Artifact output = Iterables.getOnlyElement(action.getOutputs());

      try {
        if (output instanceof TreeArtifact parent) {
          TreeFileArtifact treeFileArtifact1 = TreeFileArtifact.createTreeOutput(parent, "child1");
          TreeFileArtifact treeFileArtifact2 = TreeFileArtifact.createTreeOutput(parent, "child2");
          TreeArtifactValue tree =
              TreeArtifactValue.newBuilder(parent)
                  .putChild(
                      treeFileArtifact1, FileArtifactValue.createForTesting(treeFileArtifact1))
                  .putChild(
                      treeFileArtifact2, FileArtifactValue.createForTesting(treeFileArtifact2))
                  .build();
          treeArtifactData.put(output, tree);
        } else if (output.isRunfilesTree()) {
          artifactData.put(output, FileArtifactValue.RUNFILES_TREE_MARKER);
        } else {
          Path path = output.getPath();
          FileArtifactValue noDigest =
              ActionOutputMetadataStore.fileArtifactValueFromArtifact(
                  output,
                  FileStatusWithDigestAdapter.maybeAdapt(path.statIfFound(Symlinks.NOFOLLOW)),
                  SyscallCache.NO_CACHE,
                  null);
          FileArtifactValue withDigest =
              FileArtifactValue.createFromInjectedDigest(noDigest, path.getDigest());
          artifactData.put(output, withDigest);
        }
      } catch (IOException e) {
        throw new IllegalStateException(e);
      }
      return ActionsTestUtil.createActionExecutionValue(
          ImmutableMap.copyOf(artifactData), ImmutableMap.copyOf(treeArtifactData));
    }
  }

  private abstract static class TestActionTemplate implements ActionTemplate<DummyAction> {
    private final ImmutableList<TreeArtifact> inputTreeArtifacts;
    private final ImmutableSet<TreeArtifact> outputTreeArtifacts;

    TestActionTemplate(
        ImmutableList<TreeArtifact> inputTreeArtifacts,
        ImmutableSet<TreeArtifact> outputTreeArtifacts) {
      this.inputTreeArtifacts = inputTreeArtifacts;
      this.outputTreeArtifacts = outputTreeArtifacts;
    }

    @Override
    public ImmutableList<TreeArtifact> getInputTreeArtifacts() {
      return inputTreeArtifacts;
    }

    @Override
    public ImmutableSet<Artifact> getOutputs() {
      return ImmutableSet.copyOf(outputTreeArtifacts);
    }

    @Override
    public ActionOwner getOwner() {
      return ActionsTestUtil.NULL_ACTION_OWNER;
    }

    @Override
    public boolean isShareable() {
      return false;
    }

    @Override
    public String getMnemonic() {
      return "TestActionTemplate";
    }

    @Override
    public String getKey(
        ActionKeyContext actionKeyContext, @Nullable InputMetadataProvider inputMetadataProvider) {
      Fingerprint fp = new Fingerprint();
      for (TreeArtifact inputTreeArtifact : inputTreeArtifacts) {
        fp.addPath(inputTreeArtifact.getPath());
      }
      for (TreeArtifact outputTreeArtifact : outputTreeArtifacts) {
        fp.addPath(outputTreeArtifact.getPath());
      }
      return fp.hexDigestAndReset();
    }

    @Override
    public String prettyPrint() {
      return "TestActionTemplate for " + outputTreeArtifacts;
    }

    @Override
    public String describe() {
      return prettyPrint();
    }

    @Override
    public NestedSet<Artifact> getTools() {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    @Override
    public NestedSet<Artifact> getInputs() {
      return NestedSetBuilder.wrap(Order.STABLE_ORDER, inputTreeArtifacts);
    }

    @Override
    public NestedSet<Artifact> getOriginalInputs() {
      return getInputs();
    }

    @Override
    public NestedSet<Artifact> getSchedulingDependencies() {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    @Override
    public ImmutableList<String> getClientEnvironmentVariables() {
      return ImmutableList.of();
    }

    @Override
    public NestedSet<Artifact> getInputFilesForExtraAction(
        ActionExecutionContext actionExecutionContext) {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    @Override
    public ImmutableSet<Artifact> getMandatoryOutputs() {
      return ImmutableSet.of();
    }

    @Override
    public NestedSet<Artifact> getMandatoryInputs() {
      return NestedSetBuilder.wrap(Order.STABLE_ORDER, inputTreeArtifacts);
    }

    @Override
    public String toString() {
      return prettyPrint();
    }
  }
}
