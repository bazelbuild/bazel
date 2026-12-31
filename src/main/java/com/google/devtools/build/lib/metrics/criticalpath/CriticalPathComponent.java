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

package com.google.devtools.build.lib.metrics.criticalpath;

import static java.util.concurrent.TimeUnit.NANOSECONDS;

import com.google.common.base.Preconditions;
import com.google.common.collect.Interner;
import com.google.common.collect.Interners;
import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.ActionOwner;
import com.google.devtools.build.lib.actions.AggregatedSpawnMetrics;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.SpawnMetrics;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.clock.BlazeClock.NanosToMillisSinceEpochConverter;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadCompatible;
import java.time.Duration;
import java.util.function.ToLongFunction;
import javax.annotation.Nullable;

/**
 * A component of the graph over which the critical path is computed. This may be identical to the
 * action graph, but does not have to be - it may also take into account individual spawns run as
 * part of an action.
 */
@ThreadCompatible
public class CriticalPathComponent {
  // These two fields are values of BlazeClock.nanoTime() at the relevant points in time.
  private long startNanos;
  private long finishNanos = 0;
  private volatile boolean isRunning = false;

  /** The longest aggregate runtime of this component and its critical path. */
  private long aggregatedElapsedTime = 0;

  private final Action action;
  private final Artifact primaryOutput;

  /** Spawn metrics for this action. */
  @Nullable private SpawnMetrics phaseMaxMetrics = null;

  /**
   * Holds either {@code null}, a single {@link SpawnMetrics} (the vast majority of actions have
   * only one execution kind), or an {@link AggregatedSpawnMetrics} when metrics from multiple
   * execution kinds are aggregated.
   */
  @Nullable private Object spawnMetrics = null;

  private int longestRunningTotalDurationInMs = 0;
  private boolean phaseChange;

  private record RunnerDetails(String name, String subtype) {
    private static final Interner<RunnerDetails> interner = Interners.newWeakInterner();

    static RunnerDetails of(String name, @Nullable String subtype) {
      return interner.intern(new RunnerDetails(name, subtype != null ? subtype : ""));
    }
  }

  @Nullable private RunnerDetails longestPhaseSpawnRunner;

  /** Child with the maximum critical path. */
  @Nullable private CriticalPathComponent child;

  public CriticalPathComponent(Action action, long startNanos) {
    this.action = Preconditions.checkNotNull(action);
    this.primaryOutput = action.getPrimaryOutput();
    this.startNanos = startNanos;
  }

  /**
   * Record the elapsed time in case the new duration is greater. This method could be called
   * multiple times in the following cases:
   *
   * <ol>
   *   <li>Shared actions run concurrently, and the one that really gets executed takes more time to
   *       send the finish event and the one that was a cache hit manages to send the event before.
   *   <li>An action gets rewound, and is later reattempted.
   * </ol>
   *
   * <p>In both these cases we overwrite the components' times if the later call specifies a greater
   * duration.
   *
   * <p>In the former case the logic is known to be incorrect, as other actions that depend on this
   * action will not necessarily use the correct getElapsedTimeNanos(). But we do not want to block
   * action execution because of this. So in certain conditions we might see another path as the
   * critical path.
   *
   * <p>In addition, in the case of sequential spawns, Aggregate the last phase's duration values
   * with the total spawn metrics. To make sure not to add the last phase's duration multiple times,
   * only add if there is duration and reset the phase metrics once it has been aggregated.
   */
  public synchronized void finishActionExecution(
      long startNanos, long finishNanos, String finalizeReason) {
    if (isRunning || finishNanos - startNanos > getElapsedTimeNanos()) {
      this.startNanos = startNanos;
      this.finishNanos = finishNanos;
      // In case aggregatedElapsedTime was never set (such as a leaf node with no depedencies) with
      // #addDepInfo, we want to set it here in which case the elapsed time is just the run time of
      // this component.
      aggregatedElapsedTime = Math.max(aggregatedElapsedTime, this.finishNanos - this.startNanos);
      isRunning = false;
      if (longestPhaseSpawnRunner == null && !finalizeReason.isEmpty()) {
        // This is probably not the best way to do it in face of getting called multiple times.
        longestPhaseSpawnRunner = RunnerDetails.of(finalizeReason, "");
        longestRunningTotalDurationInMs = (int) NANOSECONDS.toMillis(finishNanos - startNanos);
      }
    }

    // If the phaseMaxMetrics has Duration, then we want to aggregate it to the total.
    if (this.phaseMaxMetrics != null) {
      addSpawnMetrics(this.phaseMaxMetrics);
      this.phaseMaxMetrics = null;
    }
  }

  @SuppressWarnings("ReferenceEquality")
  boolean isPrimaryOutput(Artifact possiblePrimaryOutput) {
    // We know that the keys in the CriticalPathComputer are exactly the values returned from
    // action.getPrimaryOutput(), so pointer equality is safe here.
    return possiblePrimaryOutput == primaryOutput;
  }

  /** The action for which we are storing the stat. */
  public final Action getAction() {
    return action;
  }

  /**
   * This is called by {@link CriticalPathComputer#actionStarted} to start running the action. The
   * three scenarios where this would occur is:
   *
   * <ol>
   *   <li>A new CriticalPathComponent is created and should start running.
   *   <li>A CriticalPathComponent has been created with discover inputs and beginning to execute.
   *   <li>An action was rewound and starts again.
   * </ol>
   */
  void startRunning() {
    isRunning = true;
  }

  public boolean isRunning() {
    return isRunning;
  }

  public String prettyPrintAction() {
    return action.prettyPrint();
  }

  @Nullable
  public Label getOwner() {
    ActionOwner owner = action.getOwner();
    if (owner != null && owner.getLabel() != null) {
      return owner.getLabel();
    }
    return null;
  }

  public String getMnemonic() {
    return action.getMnemonic();
  }

  @Nullable
  public String getPrimaryOutputExecPathString() {
    return primaryOutput != null ? primaryOutput.getExecPathString() : null;
  }

  public String getOwnerLabelAsString() {
    ActionOwner owner = action.getOwner();
    if (owner == null) {
      return "";
    }
    Label ownerLabel = owner.getLabel();
    if (ownerLabel == null) {
      return "";
    }
    return ownerLabel.getCanonicalForm();
  }

  public String getOwnerConfigurationAsString() {
    ActionOwner owner = action.getOwner();
    if (owner == null) {
      return "";
    }
    return owner.getConfigurationChecksum();
  }


  /**
   * An action can run multiple spawns. Those calls can be sequential or parallel. If action is a
   * sequence of calls we aggregate the SpawnMetrics of all the SpawnResults. If there are multiples
   * of the same action run in parallel, we keep the maximum runtime SpawnMetrics. We will also set
   * the longestPhaseSpawnRunnerName to the longest running spawn runner name across all phases if
   * it exists.
   */
  void addSpawnResult(
      SpawnMetrics metrics, @Nullable String runnerName, String runnerSubtype, boolean wasRemote) {
    if (this.phaseChange) {
      if (this.phaseMaxMetrics != null) {
        addSpawnMetrics(this.phaseMaxMetrics);
      }
      this.phaseMaxMetrics = metrics;
      this.phaseChange = false;
    } else if (this.phaseMaxMetrics == null
        || metrics.totalTimeInMs() > phaseMaxMetrics.totalTimeInMs()) {
      this.phaseMaxMetrics = metrics;
    }

    if (runnerName != null && metrics.totalTimeInMs() > this.longestRunningTotalDurationInMs) {
      this.longestPhaseSpawnRunner = RunnerDetails.of(runnerName, runnerSubtype);
      this.longestRunningTotalDurationInMs = metrics.totalTimeInMs();
    }
  }

  /** Set the phaseChange flag as true so we will aggregate incoming spawnMetrics. */
  void changePhase() {
    this.phaseChange = true;
  }

  private static SpawnMetrics combineSpawnMetrics(SpawnMetrics existing, SpawnMetrics other) {
    return SpawnMetrics.Builder.forExec(existing.execKind())
        .addDurations(existing)
        .addDurations(other)
        .maxNonDurations(existing)
        .maxNonDurations(other)
        .build();
  }

  private void addSpawnMetrics(SpawnMetrics metrics) {
    if (metrics.isEmpty()) {
      return;
    }
    if (this.spawnMetrics == null) {
      this.spawnMetrics = metrics;
    } else if (this.spawnMetrics instanceof SpawnMetrics existing) {
      if (existing.execKind() == metrics.execKind()) {
        this.spawnMetrics = combineSpawnMetrics(existing, metrics);
      } else {
        this.spawnMetrics = AggregatedSpawnMetrics.forExec(existing).sumDurationsMaxOther(metrics);
      }
    } else if (this.spawnMetrics instanceof AggregatedSpawnMetrics aggregated) {
      this.spawnMetrics = aggregated.sumDurationsMaxOther(metrics);
    }
  }

  /**
   * Returns total spawn metrics of the maximum (longest running) spawn metrics of all phases for
   * the execution of the action.
   */
  public AggregatedSpawnMetrics getSpawnMetrics() {
    if (spawnMetrics instanceof AggregatedSpawnMetrics asm) {
      return asm;
    }
    if (spawnMetrics instanceof SpawnMetrics sm) {
      return AggregatedSpawnMetrics.forExec(sm);
    }
    return AggregatedSpawnMetrics.EMPTY;
  }

  /**
   * Returns the maximum non-duration metric value extracted across all spawn metrics, avoiding
   * wrapper allocations when a single {@link SpawnMetrics} is stored.
   */
  public long getMaxNonDuration(long initialValue, ToLongFunction<SpawnMetrics> extract) {
    if (spawnMetrics instanceof SpawnMetrics sm) {
      return Math.max(initialValue, extract.applyAsLong(sm));
    }
    if (spawnMetrics instanceof AggregatedSpawnMetrics asm) {
      return asm.getMaxNonDuration(initialValue, extract);
    }
    return initialValue;
  }

  /**
   * Returns name of the maximum runner used for the finished spawn which took most time (see {@link
   * #addSpawnResult(SpawnResult)}), null if no spawns have finished for this action (either there
   * are no spawns or we asked before any have finished).
   */
  @Nullable
  public String getLongestPhaseSpawnRunnerName() {
    return longestPhaseSpawnRunner != null ? longestPhaseSpawnRunner.name() : null;
  }

  /** Like getLongestPhaseSpawnRunnerName(), but returns the runner details. */
  @Nullable
  public String getLongestPhaseSpawnRunnerSubtype() {
    return longestPhaseSpawnRunner != null ? longestPhaseSpawnRunner.subtype() : null;
  }

  /**
   * Updates the child component if the union of the new dependency component runtime and the
   * current component runtime is greater than the union of the current child runtime and current
   * component runtime. The caller should ensure the dependency component is not running.
   */
  synchronized void addDepInfo(CriticalPathComponent dep, long componentFinishNanos) {
    long currentElapsedTime = componentFinishNanos - startNanos;
    long aggregatedElapsedTime = dep.aggregatedElapsedTime + currentElapsedTime;
    // This corrects the overlapping run time.
    if (dep.finishNanos > startNanos) {
      aggregatedElapsedTime -= dep.finishNanos - startNanos;
    }
    if (child == null || aggregatedElapsedTime > this.aggregatedElapsedTime) {
      this.aggregatedElapsedTime = aggregatedElapsedTime;
      child = dep;
    }
  }

  public long getStartTimeNanos() {
    return startNanos;
  }

  public long getStartTimeMillisSinceEpoch(NanosToMillisSinceEpochConverter converter) {
    return converter.toEpochMillis(startNanos);
  }

  public Duration getElapsedTime() {
    return Duration.ofNanos(getElapsedTimeNanos());
  }

  long getElapsedTimeNanos() {
    if (isRunning) {
      // It can happen that we're being asked to compute a critical path even though the build was
      // interrupted. In that case, we may not have gotten an action completion event. We don't have
      // access to the clock from here, so we have to return 0.
      // Note that the critical path never includes interrupted actions, so getAggregatedElapsedTime
      // does not get called in this state.
      // If we want the critical path to contain partially executed actions in a case of interrupt,
      // then we need to tell the critical path computer that the build was interrupt, and let it
      // artificially mark all such actions as done.
      return 0;
    }
    return getElapsedTimeNanosNoCheck();
  }

  /** To be used only in debugging: skips state invariance checks to avoid crash-looping. */
  private Duration getElapsedTimeNoCheck() {
    return Duration.ofNanos(getElapsedTimeNanosNoCheck());
  }

  private long getElapsedTimeNanosNoCheck() {
    // The delta value may be negative, see note in {@link Clock#nanoTime}.
    return Math.max(0, finishNanos - startNanos);
  }

  /**
   * Returns the current critical path for the action.
   *
   * <p>Critical path is defined as : action_execution_time + max(child_critical_path).
   */
  Duration getAggregatedElapsedTime() {
    return Duration.ofNanos(aggregatedElapsedTime);
  }

  static CriticalPathComponent longerOf(
      @Nullable CriticalPathComponent current, CriticalPathComponent candidate) {
    return current == null || current.aggregatedElapsedTime < candidate.aggregatedElapsedTime
        ? candidate
        : current;
  }

  /**
   * Get the child critical path component.
   *
   * <p>The component dependency with the maximum total critical path time.
   */
  @Nullable
  public CriticalPathComponent getChild() {
    return child;
  }

  /** Returns a string representation of the action. Only for use in crash messages and the like. */
  private String getActionString() {
    return action.prettyPrint();
  }

  /** Returns a user readable representation of the critical path stats with all the details. */
  @Override
  public String toString() {
    StringBuilder sb = new StringBuilder();
    String currentTime = "still running";
    if (!isRunning) {
      currentTime = String.format("%.2f", getElapsedTimeNoCheck().toMillis() / 1000.0) + "s";
    }
    sb.append(currentTime);
    AggregatedSpawnMetrics metrics = getSpawnMetrics();
    if (!metrics.getRemoteMetrics().isEmpty()) {
      sb.append(", ");
      sb.append(metrics.toString(getElapsedTimeNoCheck(), /* summary= */ false));
    }
    sb.append(" ");
    sb.append(getActionString());
    return sb.toString();
  }
}
