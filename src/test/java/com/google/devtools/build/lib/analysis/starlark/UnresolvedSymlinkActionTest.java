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
package com.google.devtools.build.lib.analysis.starlark;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.NULL_ACTION_OWNER;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionContext.LostInputsCheck;
import com.google.devtools.build.lib.actions.ActionInputPrefetcher;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.UnresolvedSymlinkArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.DiscoveredModulesPruner;
import com.google.devtools.build.lib.actions.Executor;
import com.google.devtools.build.lib.actions.ThreadStateReceiver;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.exec.util.TestExecutorBuilder;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationDepsUtils;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.util.EmulatedSymlinksFileSystem;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link UnresolvedSymlinkAction}. */
@RunWith(JUnit4.class)
public class UnresolvedSymlinkActionTest extends BuildViewTestCase {

  private Path output;
  private Artifact.DerivedArtifact outputArtifact;
  private UnresolvedSymlinkAction action;

  @Override
  protected FileSystem createFileSystem() {
    return new EmulatedSymlinksFileSystem();
  }

  @Before
  public final void setUp() throws Exception {
    ArtifactRoot binDir = targetConfig.getBinDirectory();
    outputArtifact =
        UnresolvedSymlinkArtifact.create(
            binDir,
            binDir.getExecPath().getRelative("symlink"),
            ActionsTestUtil.NULL_ARTIFACT_OWNER);
    outputArtifact.setGeneratingActionKey(ActionsTestUtil.NULL_ACTION_LOOKUP_DATA);
    output = outputArtifact.getPath();
    output.getParentDirectory().createDirectoryAndParents();
    action =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "../some/relative/path",
            SymlinkTargetType.UNSPECIFIED,
            "Creating unresolved symlink");
  }

  @Test
  public void testInputsAreEmpty() {
    assertThat(action.getInputs().toList()).isEmpty();
  }

  @Test
  public void testOutputArtifactIsOutput() {
    assertThat(action.getOutputs()).containsExactly(outputArtifact);
  }

  @Test
  public void testTargetAffectsKey() {
    UnresolvedSymlinkAction action1 =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "some/path",
            SymlinkTargetType.UNSPECIFIED,
            "Creating unresolved symlink");
    UnresolvedSymlinkAction action2 =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "some/other/path",
            SymlinkTargetType.UNSPECIFIED,
            "Creating unresolved symlink");

    assertThat(computeKey(action1)).isNotEqualTo(computeKey(action2));
  }

  @Test
  public void testTargetTypeAffectsKey() {
    UnresolvedSymlinkAction action1 =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "some/path",
            SymlinkTargetType.UNSPECIFIED,
            "Creating unresolved symlink");
    UnresolvedSymlinkAction action2 =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "some/path",
            SymlinkTargetType.FILE,
            "Creating unresolved symlink");
    UnresolvedSymlinkAction action3 =
        UnresolvedSymlinkAction.create(
            NULL_ACTION_OWNER,
            outputArtifact,
            "some/path",
            SymlinkTargetType.DIRECTORY,
            "Creating unresolved symlink");

    assertThat(computeKey(action1)).isNotEqualTo(computeKey(action2));
    assertThat(computeKey(action2)).isNotEqualTo(computeKey(action3));
  }

  @Test
  public void testSymlink() throws Exception {
    ((EmulatedSymlinksFileSystem) fileSystem).setEmulateSymlinks(false);
    ActionResult actionResult = execute(action);
    assertThat(actionResult.spawnResults()).isEmpty();
    assertThat(output.isSymbolicLink()).isTrue();
    assertThat(output.readSymbolicLink()).isEqualTo(PathFragment.create("../some/relative/path"));
    assertThat(action.getPrimaryInput()).isNull();
    assertThat(action.getPrimaryOutput()).isEqualTo(outputArtifact);
  }

  @Test
  public void testEmulatedSymlink_sameLinkBeforeAndAfterTargetIsCreated() throws Exception {
    PathFragment target = PathFragment.create("../some/relative/path");
    Path targetPath = output.getParentDirectory().getRelative(target);
    targetPath.getParentDirectory().createDirectoryAndParents();

    for (SymlinkTargetType targetType : SymlinkTargetType.values()) {
      UnresolvedSymlinkAction action =
          UnresolvedSymlinkAction.create(
              NULL_ACTION_OWNER,
              outputArtifact,
              target.getPathString(),
              targetType,
              "Creating unresolved symlink");

      execute(action);
      assertThat(output.readSymbolicLink()).isEqualTo(targetPath.asFragment());
      output.delete();

      FileSystemUtils.writeContentAsLatin1(targetPath, "content");
      execute(action);
      assertThat(output.readSymbolicLink()).isEqualTo(targetPath.asFragment());
      output.delete();
      targetPath.delete();
    }
  }

  @Test
  public void testCodec() throws Exception {
    ImmutableList.Builder<UnresolvedSymlinkAction> actions = ImmutableList.builder();
    for (SymlinkTargetType targetType : SymlinkTargetType.values()) {
      for (String progressMessage :
          ImmutableList.of(
              UnresolvedSymlinkAction.DEFAULT_PROGRESS_MESSAGE, "Creating unresolved symlink")) {
        actions.add(
            UnresolvedSymlinkAction.create(
                NULL_ACTION_OWNER,
                outputArtifact,
                "../some/relative/path",
                targetType,
                progressMessage));
      }
    }
    new SerializationTester(actions.build().toArray())
        .addDependency(FileSystem.class, scratch.getFileSystem())
        .addDependency(Root.RootCodecDependencies.class, new Root.RootCodecDependencies(root))
        .addDependencies(SerializationDepsUtils.SERIALIZATION_DEPS_FOR_TEST)
        .setVerificationFunction(
            (in, out) -> {
              UnresolvedSymlinkAction inAction = (UnresolvedSymlinkAction) in;
              UnresolvedSymlinkAction outAction = (UnresolvedSymlinkAction) out;
              assertThat(inAction.getPrimaryInput()).isEqualTo(outAction.getPrimaryInput());
              assertThat(inAction.getPrimaryOutput().getFilename())
                  .isEqualTo(outAction.getPrimaryOutput().getFilename());
              assertThat(inAction.getOwner()).isEqualTo(outAction.getOwner());
              assertThat(inAction.getProgressMessage()).isEqualTo(outAction.getProgressMessage());
              assertThat(computeKey(inAction)).isEqualTo(computeKey(outAction));
              assertThat(inAction.describeKey()).isEqualTo(outAction.describeKey());
            })
        .runTests();
  }

  private ActionResult execute(UnresolvedSymlinkAction action) throws Exception {
    Executor executor = new TestExecutorBuilder(fileSystem, directories).build();
    return action.execute(
        new ActionExecutionContext(
            executor,
            /* inputMetadataProvider= */ null,
            ActionInputPrefetcher.NONE,
            actionKeyContext,
            /* outputMetadataStore= */ null,
            /* rewindingEnabled= */ false,
            LostInputsCheck.NONE,
            /* fileOutErr= */ null,
            new StoredEventHandler(),
            /* clientEnv= */ ImmutableMap.of(),
            /* actionFileSystem= */ null,
            DiscoveredModulesPruner.DEFAULT,
            SyscallCache.NO_CACHE,
            ThreadStateReceiver.NULL_INSTANCE));
  }

  private String computeKey(UnresolvedSymlinkAction action) {
    Fingerprint fp = new Fingerprint();
    action.computeKey(actionKeyContext, /* inputMetadataProvider= */ null, fp);
    return fp.hexDigestAndReset();
  }
}
