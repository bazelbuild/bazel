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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.BasicActionLookupValue;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.actions.util.TestAction;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.concurrent.Sharder;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class ArtifactConflictFinderTest {
  // Enough unique outputs to exercise the parallel path check.
  private static final int PADDING = 16_384;

  private final ArtifactRoot root =
      ArtifactRoot.asDerivedRoot(
          new InMemoryFileSystem(DigestHashFunction.SHA256).getPath("/exec"),
          ArtifactRoot.RootType.OUTPUT,
          "out");

  private TestAction action(String... paths) {
    var outputs = ImmutableSet.<Artifact>builder();
    for (String path : paths) {
      outputs.add(ActionsTestUtil.createArtifact(root, path));
    }
    return action(outputs.build());
  }

  private static TestAction action(ImmutableSet<Artifact> outputs) {
    return new TestAction(
        TestAction.NO_EFFECT, NestedSetBuilder.emptySet(Order.STABLE_ORDER), outputs);
  }

  private ArtifactConflictFinder.ActionConflictsAndStats check(ActionAnalysisMetadata... actions)
      throws InterruptedException {
    return check(PADDING, actions);
  }

  private ArtifactConflictFinder.ActionConflictsAndStats check(
      int paddingCount, ActionAnalysisMetadata... actions) throws InterruptedException {
    var values = new Sharder<ActionLookupValue>(2, 2);
    var padding = ImmutableList.<ActionAnalysisMetadata>builderWithExpectedSize(paddingCount);
    for (int i = 0; i < paddingCount; i++) {
      padding.add(action("unique/file" + i));
    }
    values.add(new BasicActionLookupValue(padding.build()));
    // Registration of the actions under test is ordered within this shard.
    values.add(new BasicActionLookupValue(ImmutableList.copyOf(actions)));
    return ArtifactConflictFinder.findAndStoreArtifactConflicts(
        values, paddingCount + actions.length, new ActionKeyContext());
  }

  @Test
  public void countsUniqueAndSharedOutputsAndReportsExactConflict() throws Exception {
    var conflict = action("same", "right");
    var result = check(action("a", "b"), action("a", "b"), action("same", "left"), conflict);

    assertThat(result.conflicts().keySet()).containsExactly(conflict);
    // "right" was never registered after the conflict on "same".
    assertThat(result.outputArtifactCount()).isEqualTo(PADDING + 4);
  }

  @Test
  public void strictPrefixConflictWithNoRepeatedPaths() throws Exception {
    var parent = action("file");
    var child = action("file/child");
    var result = check(parent, child);

    assertThat(result.conflicts().keySet()).containsExactly(parent, child);
    assertThat(result.outputArtifactCount()).isEqualTo(PADDING + 2);
  }

  @Test
  public void longCollisionChainsStillReportEveryExactAndPrefixConflict() throws Exception {
    var actions = ImmutableList.<ActionAnalysisMetadata>builder();
    for (int i = 0; i < 256; i++) {
      // "Aa" and "BB" have the same String hash. Each of these paths hashes to the same slot.
      String name = Integer.toBinaryString(256 + i).replace("0", "Aa").replace("1", "BB");
      actions.add(action(name), action(name, name + "-other"), action(name + "/child"));
    }
    var all = actions.build();
    var result = check(all.toArray(ActionAnalysisMetadata[]::new));

    assertThat(result.conflicts().keySet()).containsExactlyElementsIn(all);
    assertThat(result.outputArtifactCount()).isEqualTo(PADDING + 512);
  }

  @Test
  public void runfilesManifestPreservesSortedConflictOrder() throws Exception {
    var runfiles = ActionsTestUtil.createRunfilesArtifact(root, "out/tool.runfiles");
    var tree = action(ImmutableSet.of(runfiles));
    var manifest = action("tool.runfiles/MANIFEST");

    var before = action("tool.runfiles/0-before");
    assertThat(check(tree, manifest, before).conflicts().keySet()).containsExactly(tree, before);

    // The permitted MANIFEST sorts between the tree and "after". Its exemption affects
    // which neighbors the sorted scan compares, even though it cannot be a conflict itself.
    var after = action("tool.runfiles/after");
    var sorted = check(/* paddingCount= */ 0, tree, manifest, after);
    assertThat(check(tree, manifest, after).conflicts().keySet())
        .containsExactlyElementsIn(sorted.conflicts().keySet());
  }

  @Test
  public void failedRegistrationCannotIntroducePrefixConflict() throws Exception {
    var conflict = action("same", "never_registered");
    var result = check(action("same"), conflict, action("never_registered/child"));
    assertThat(result.conflicts().keySet()).containsExactly(conflict);
    assertThat(result.outputArtifactCount()).isEqualTo(PADDING + 2);
  }
}
