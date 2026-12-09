// Copyright 2022 The Bazel Authors. All rights reserved.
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

import static com.google.devtools.build.lib.skyframe.ArtifactConflictFinder.NUM_JOBS;

import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.configuredtargets.InputFileConfiguredTarget;
import com.google.devtools.build.lib.analysis.configuredtargets.OutputFileConfiguredTarget;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.concurrent.Sharder;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.ArrayList;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/** Represents the traversal of the ActionLookupValues in a build. */
public final class ActionLookupValuesTraversal {
  // Some metrics indicate this is a rough average # of ALVs in a build.
  private final Sharder<ActionLookupValue> actionLookupValueShards =
      new Sharder<>(NUM_JOBS, /* expectedTotalSize= */ 200_000);

  // Each traversal worker owns one small, unsynchronized staging buffer.
  private static final int BLOCK_SIZE = 2048;
  private final ConcurrentHashMap<Thread, ArrayList<ActionLookupValue>> pending =
      new ConcurrentHashMap<>();

  // Metrics.
  private final LongAdder configuredObjectCount = new LongAdder();
  private final LongAdder configuredTargetCount = new LongAdder();
  private final LongAdder actionCount = new LongAdder();
  private final LongAdder actionCountNotIncludingAspects = new LongAdder();
  private final LongAdder inputFileConfiguredTargetCount = new LongAdder();
  private final LongAdder outputFileConfiguredTargetCount = new LongAdder();
  private final LongAdder otherConfiguredTargetCount = new LongAdder();

  @ThreadSafe
  void accumulate(ActionLookupKey key, SkyValue value) {
    boolean isConfiguredTarget = value instanceof ConfiguredTargetValue;
    boolean isActionLookupValue = value instanceof ActionLookupValue;
    if (!isConfiguredTarget && !isActionLookupValue) {
      BugReport.sendBugReport(
          new IllegalStateException(
              String.format(
                  "Should only be called with ConfiguredTargetValue or ActionLookupValue: %s %s"
                      + " %s",
                  value.getClass(), key, value)));
      return;
    }
    if (isDelegatedConfiguredTargetValue(key, value)) {
      return;
    }
    configuredObjectCount.increment();
    if (isConfiguredTarget) {
      configuredTargetCount.increment();
    }
    if (isActionLookupValue) {
      ActionLookupValue alv = (ActionLookupValue) value;
      int numActions = alv.getActions().size();
      actionCount.add(numActions);
      if (isConfiguredTarget) {
        actionCountNotIncludingAspects.add(numActions);
      }
      ArrayList<ActionLookupValue> block =
          pending.computeIfAbsent(Thread.currentThread(), unused -> new ArrayList<>());
      block.add(alv);
      if (block.size() == BLOCK_SIZE) {
        actionLookupValueShards.addAll(block);
        block.clear();
      }
      return;
    }
    ConfiguredTarget configuredTarget;
    if (value instanceof NonRuleConfiguredTargetValue nonRuleVal) {
      configuredTarget = nonRuleVal.getConfiguredTarget();
    } else if (value instanceof RemoteConfiguredTargetValue remoteVal) {
      configuredTarget = remoteVal.getConfiguredTarget();
    } else {
      BugReport.sendBugReport(
          new IllegalStateException(
              String.format("Unexpected value type: %s %s %s", value.getClass(), key, value)));
      return;
    }
    LongAdder counter =
        switch (configuredTarget) {
          case InputFileConfiguredTarget input -> inputFileConfiguredTargetCount;
          case OutputFileConfiguredTarget output -> outputFileConfiguredTargetCount;
          default -> otherConfiguredTargetCount;
        };
    counter.increment();
  }

  /**
   * Returns true if {@code value} is a {@link ConfiguredTargetValue} whose configuration does not
   * match {@code key}'s configuration, meaning the value was delegated from a different key (for
   * example, after a rule transition) and will show up again under its own key.
   */
  public static boolean isDelegatedConfiguredTargetValue(ActionLookupKey key, SkyValue value) {
    return value instanceof ConfiguredTargetValue ctValue
        && ctValue.getConfiguredTarget() != null
        && !Objects.equals(
            key.getConfigurationKey(), ctValue.getConfiguredTarget().getConfigurationKey());
  }

  Sharder<ActionLookupValue> getActionLookupValueShards() {
    // Called only after all traversal workers have joined.
    pending.values().forEach(actionLookupValueShards::addAll);
    pending.clear();
    return actionLookupValueShards;
  }

  int getActionCount() {
    return actionCount.intValue();
  }

  BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.Builder getMetrics() {
    return BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.newBuilder()
        .setActionLookupValueCount(configuredObjectCount.intValue())
        .setActionLookupValueCountNotIncludingAspects(configuredTargetCount.intValue())
        .setActionCount(actionCount.intValue())
        .setActionCountNotIncludingAspects(actionCountNotIncludingAspects.intValue())
        .setInputFileConfiguredTargetCount(inputFileConfiguredTargetCount.intValue())
        .setOutputFileConfiguredTargetCount(outputFileConfiguredTargetCount.intValue())
        .setOtherConfiguredTargetCount(otherConfiguredTargetCount.intValue());
  }
}
