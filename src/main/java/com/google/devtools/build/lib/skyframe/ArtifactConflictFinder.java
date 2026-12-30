// Copyright 2020 The Bazel Authors. All rights reserved.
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

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionConflictException;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.actions.Actions;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.MapBasedActionGraph;
import com.google.devtools.build.lib.actions.OutputPathOverlaps;
import com.google.devtools.build.lib.concurrent.ExecutorUtil;
import com.google.devtools.build.lib.concurrent.Sharder;
import com.google.devtools.build.lib.skyframe.PrecomputedValue.Precomputed;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;
import javax.annotation.Nullable;

/** An artifact conflict finder used in noskymeld mode. */
class ArtifactConflictFinder {
  static final Precomputed<ImmutableMap<ActionAnalysisMetadata, ActionConflictException>>
      ACTION_CONFLICTS = new Precomputed<>("action_conflicts");
  // Action graph construction is CPU-bound.
  static final int NUM_JOBS = Runtime.getRuntime().availableProcessors();

  private final MapBasedActionGraph actionGraph;
  private final ConcurrentMap<ActionAnalysisMetadata, ActionConflictException> conflicts =
      new ConcurrentHashMap<>();
  private final AtomicInteger uniqueOutputs = new AtomicInteger();
  private final List<Artifact> artifacts;
  private final boolean needsPrefixCheck;
  @Nullable private final Candidates candidates;

  private ArtifactConflictFinder(
      ActionKeyContext actionKeyContext, int actionCount, @Nullable Candidates candidates) {
    int sizeHint = candidates == null ? actionCount : 0;
    this.actionGraph = new MapBasedActionGraph(actionKeyContext, sizeHint);
    this.artifacts = Collections.synchronizedList(new ArrayList<>(sizeHint));
    this.candidates = candidates;
    this.needsPrefixCheck = candidates == null || candidates.overlaps.needsPrefixCheck();
  }

  /**
   * Find conflicts between generated artifacts. There are two ways to have conflicts. First, if two
   * (unshareable) actions generate the same output artifact, this will result in an {@link
   * ActionConflictException}. Second, if one action generates an artifact whose path is a prefix of
   * another artifact's path, those two artifacts cannot exist simultaneously in the output tree.
   * This causes an {@link ActionConflictException}.
   *
   * <p>This method must be called if a new action was added to the graph this build, so whenever a
   * new configured target was analyzed this build. It is somewhat expensive (~1s range for a medium
   * build as of 2014), so it should only be called when necessary.
   */
  static ActionConflictsAndStats findAndStoreArtifactConflicts(
      Sharder<ActionLookupValue> actionLookupValues,
      int actionCount,
      ActionKeyContext actionKeyContext)
      throws InterruptedException {
    var shards = ImmutableList.copyOf(actionLookupValues);
    Candidates candidates = findCandidates(shards);
    return new ArtifactConflictFinder(actionKeyContext, actionCount, candidates).check(shards);
  }

  private record Candidates(long[] offsets, OutputPathOverlaps overlaps) {}

  @Nullable
  private static Candidates findCandidates(List<List<ActionLookupValue>> shards) {
    // Actions can have many outputs. Check the table size before allocating and
    // give each shard its own slice so it can fill the final array directly.
    long[] offsets = new long[shards.size() + 1];
    IntStream.range(0, shards.size())
        .parallel()
        .forEach(
            i -> {
              long count = 0;
              for (var value : shards.get(i)) {
                for (var action : value.getActions()) {
                  count += action.getOutputs().size();
                }
              }
              offsets[i + 1] = count;
            });
    Arrays.parallelPrefix(offsets, Long::sum);
    long total = offsets[shards.size()];
    if (!OutputPathOverlaps.canIndex(total)) {
      return null;
    }

    Artifact[] outputs = new Artifact[(int) total];
    IntStream.range(0, shards.size())
        .parallel()
        .forEach(
            i -> {
              int index = (int) offsets[i];
              for (var value : shards.get(i)) {
                for (var action : value.getActions()) {
                  for (var output : action.getOutputs()) {
                    outputs[index++] = output;
                  }
                }
              }
            });
    var overlaps = OutputPathOverlaps.find(outputs);
    return overlaps == null ? null : new Candidates(offsets, overlaps);
  }

  private ActionConflictsAndStats check(List<List<ActionLookupValue>> shards)
      throws InterruptedException {
    ExecutorService executor =
        Executors.newFixedThreadPool(
            NUM_JOBS,
            new ThreadFactoryBuilder().setNameFormat("ActionLookupValue Processor %d").build());
    for (int i = 0; i < shards.size(); i++) {
      int shard = i;
      executor.execute(() -> checkShard(shard, shards.get(shard)));
    }
    if (ExecutorUtil.interruptibleShutdown(executor)) {
      throw new InterruptedException();
    }
    if (needsPrefixCheck) {
      conflicts.putAll(Actions.findArtifactPrefixConflicts(actionGraph, artifacts));
    }
    return ActionConflictsAndStats.create(
        ImmutableMap.copyOf(conflicts), actionGraph.getSize() + uniqueOutputs.get());
  }

  private void checkShard(int shard, List<ActionLookupValue> values) {
    List<Artifact> myArtifacts = new ArrayList<>(candidates == null ? values.size() : 0);
    int position = candidates == null ? 0 : (int) candidates.offsets[shard];
    int next = candidates == null ? -1 : candidates.overlaps.nextCandidate(position);
    int skipped = 0;

    for (ActionLookupValue value : values) {
      for (ActionAnalysisMetadata action : value.getActions()) {
        if (candidates != null) {
          int count = action.getOutputs().size();
          position += count;
          if (next < 0 || next >= position) {
            skipped += count;
            continue;
          }
          // Register the entire action to preserve sharing and first-conflict semantics.
          next = candidates.overlaps.nextCandidate(position);
        }
        try {
          actionGraph.registerAction(action);
        } catch (ActionConflictException e) {
          // It may be possible that we detect a conflict for the same action more than once, if
          // that action belongs to multiple aspect values. In this case we will harmlessly
          // overwrite the conflicts entry.
          conflicts.put(action, e);
          // We skip the rest of the loop, and do not add the path->artifact mapping for this
          // artifact below -- we don't need to check it since this action is already in
          // error.
          continue;
        } catch (InterruptedException e) {
          // Bail.
          Thread.currentThread().interrupt();
          return;
        }
        if (needsPrefixCheck) {
          myArtifacts.addAll(action.getOutputs());
        }
      }
    }
    if (needsPrefixCheck) {
      artifacts.addAll(myArtifacts);
    }
    if (candidates != null) {
      uniqueOutputs.addAndGet(skipped);
    }
  }

  record ActionConflictsAndStats(
      ImmutableMap<ActionAnalysisMetadata, ActionConflictException> conflicts,
      int outputArtifactCount) {
    ActionConflictsAndStats {
      requireNonNull(conflicts, "conflicts");
    }

    static ActionConflictsAndStats create(
        ImmutableMap<ActionAnalysisMetadata, ActionConflictException> conflicts,
        int artifactCount) {
      return new ActionConflictsAndStats(conflicts, artifactCount);
    }
  }
}
