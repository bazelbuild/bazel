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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.remote.common.LostInputsEvent;
import com.google.devtools.build.lib.skyframe.ActionExecutionValue;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.EvaluationContext;
import com.google.devtools.build.skyframe.InMemoryMemoizingEvaluator;
import com.google.devtools.build.skyframe.RecordingDifferencer;
import com.google.devtools.build.skyframe.SequencedRecordingDifferencer;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link LeaseService}. */
@RunWith(JUnit4.class)
public final class LeaseServiceTest {
  private static final SkyFunctionName INPUT_FUNCTION =
      SkyFunctionName.createNonHermetic("TEST_INPUT");
  private static final SkyKey INPUT_KEY = () -> INPUT_FUNCTION;
  private static final SkyValue DUMMY_VALUE = new SkyValue() {};

  @Test
  public void handleMissingInputs_deletesDirtyRemoteActionExecutionNodesAndKeepsLocalOnes()
      throws Exception {
    FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    ArtifactRoot execRoot =
        ArtifactRoot.asDerivedRoot(fs.getPath("/execroot"), ArtifactRoot.RootType.OUTPUT, "out");
    Artifact remoteArtifact = ActionsTestUtil.createArtifact(execRoot, "remote.out");
    Artifact localArtifact = ActionsTestUtil.createArtifact(execRoot, "local.out");
    ActionLookupData remoteActionKey = ActionsTestUtil.NULL_ACTION_LOOKUP_DATA;
    ActionLookupData localActionKey = ActionsTestUtil.YET_ANOTHER_NULL_ACTION_LOOKUP_DATA;

    RecordingDifferencer differencer = new SequencedRecordingDifferencer();

    InMemoryMemoizingEvaluator evaluator =
        new InMemoryMemoizingEvaluator(
            ImmutableMap.<SkyFunctionName, SkyFunction>of(
                INPUT_FUNCTION,
                (skyKey, env) -> DUMMY_VALUE,
                SkyFunctions.ACTION_EXECUTION,
                (skyKey, env) -> {
                  if (env.getValue(INPUT_KEY) == null) {
                    return null;
                  }
                  if (skyKey.equals(remoteActionKey)) {
                    return ActionsTestUtil.createActionExecutionValue(
                        ImmutableMap.of(
                            remoteArtifact,
                            FileArtifactValue.createForRemoteFile(new byte[] {1, 2, 3}, 10, 1)));
                  }
                  if (skyKey.equals(localActionKey)) {
                    return ActionsTestUtil.createActionExecutionValue(
                        ImmutableMap.of(
                            localArtifact,
                            FileArtifactValue.createForNormalFile(
                                new byte[] {4, 5, 6}, /* proxy= */ null, 10)));
                  }
                  throw new AssertionError("Unexpected key: " + skyKey);
                }),
            differencer);

    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(1)
            .setEventHandler(NullEventHandler.INSTANCE)
            .build();

    assertThat(
            evaluator
                .evaluate(ImmutableList.of(remoteActionKey, localActionKey), evaluationContext)
                .hasError())
        .isFalse();
    assertThat(evaluator.getExistingValue(remoteActionKey)).isNotNull();
    assertThat(evaluator.getExistingValue(localActionKey)).isNotNull();

    // Dirty both action execution nodes without re-evaluating them, leaving them in the graph.
    differencer.invalidate(ImmutableList.of(INPUT_KEY));
    assertThat(evaluator.evaluate(ImmutableList.of(), evaluationContext).hasError()).isFalse();
    assertThat(evaluator.getExistingValue(remoteActionKey)).isNull();
    assertThat(evaluator.getValues().keySet()).containsAtLeast(remoteActionKey, localActionKey);

    LeaseService leaseService = new LeaseService(evaluator, () -> null, /* leaseExtension= */ null);
    leaseService.onLostInputs(new LostInputsEvent(ImmutableSet.of("digest/10")));
    leaseService.finalizeExecution();
    assertThat(evaluator.evaluate(ImmutableList.of(), evaluationContext).hasError()).isFalse();

    assertThat(evaluator.getValues().keySet()).doesNotContain(remoteActionKey);
    assertThat(evaluator.getValues().keySet()).contains(localActionKey);
  }
}
