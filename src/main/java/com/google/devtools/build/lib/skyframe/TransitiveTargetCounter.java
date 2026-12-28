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

import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.RuleConfiguredObjectValue;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.skyframe.AnalysisNodeMetricsEvent.AnalysisNodeMetrics;
import com.google.devtools.build.lib.skyframe.TransitiveClosureCounter.Counts;
import com.google.devtools.build.skyframe.GroupedDeps;
import com.google.devtools.build.skyframe.InMemoryGraph;
import com.google.devtools.build.skyframe.InMemoryNodeEntry;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;

/**
 * Counts the analysis nodes and actions in the transitive closures of the top-level targets of a
 * build, so that limits on them can be enforced.
 *
 * <p>There is one instance per {@code SkyframeBuildView}, which keeps the state that outlives a
 * single count:
 *
 * <ul>
 *   <li>the top-level targets that were within the limits when they were last checked, so that they
 *       are not counted again as long as they are not re-analyzed;
 *   <li>without incremental state, the analysis graph of the current build, recorded by {@link
 *       AnalysisGraphRecorder}; see {@link #startAnalysis}.
 * </ul>
 *
 * <p>The counting itself is delegated to {@link AnalysisGraphRecorder} if the analysis graph was
 * recorded, and to {@link SkyframeTransitiveTargetCounter}, which reads the Skyframe graph,
 * otherwise.
 */
public final class TransitiveTargetCounter {

  private static final Comparator<AnalysisNodeMetrics> BY_ANALYSIS_NODES =
      Comparator.comparingLong(AnalysisNodeMetrics::transitiveAnalysisNodeCount)
          .thenComparingLong(AnalysisNodeMetrics::transitiveActionCount)
          .reversed()
          .thenComparing(AnalysisNodeMetrics::label)
          .thenComparing(AnalysisNodeMetrics::configurationChecksum);

  private static final Comparator<AnalysisNodeMetrics> BY_ACTIONS =
      Comparator.comparingLong(AnalysisNodeMetrics::transitiveActionCount)
          .thenComparingLong(AnalysisNodeMetrics::transitiveAnalysisNodeCount)
          .reversed()
          .thenComparing(AnalysisNodeMetrics::label)
          .thenComparing(AnalysisNodeMetrics::configurationChecksum);

  /**
   * Limits on the transitive analysis nodes and actions of a top-level target, with {@link
   * Long#MAX_VALUE} for no limit.
   */
  private record Limits(
      long maxNodes,
      long softMaxNodes,
      long maxActions,
      long softMaxActions,
      boolean allowSoftLimitExemption) {
    static final Limits NONE =
        new Limits(Long.MAX_VALUE, Long.MAX_VALUE, Long.MAX_VALUE, Long.MAX_VALUE, false);

    /** Returns the given limits, where a non-positive limit means no limit. */
    static Limits of(
        long maxNodes,
        long softMaxNodes,
        long maxActions,
        long softMaxActions,
        boolean allowSoftLimitExemption) {
      return new Limits(
          orNoLimit(maxNodes),
          orNoLimit(softMaxNodes),
          orNoLimit(maxActions),
          orNoLimit(softMaxActions),
          allowSoftLimitExemption);
    }

    private static long orNoLimit(long limit) {
      return limit > 0 ? limit : Long.MAX_VALUE;
    }

    /**
     * Whether any of these limits is lower than in {@code other}, so that something within {@code
     * other} may not be within these.
     */
    boolean lowerThan(Limits other) {
      return maxNodes < other.maxNodes
          || softMaxNodes < other.softMaxNodes
          || maxActions < other.maxActions
          || softMaxActions < other.softMaxActions
          || (!allowSoftLimitExemption && other.allowSoftLimitExemption);
    }
  }

  /**
   * A top-level target that was counted and its transitive counts.
   *
   * @param key the key of {@code target}
   * @param target the configured target that was counted. Kept separately from {@code value}
   *     because {@link RuleConfiguredTargetValue#getConfiguredTarget} is cleared by {@code
   *     --discard_analysis_cache}
   * @param value the Skyframe value of {@code target}, whose identity tells whether it was
   *     re-analyzed since it was counted. Null if the analysis graph was recorded, when nothing is
   *     cached across builds
   * @param counts the transitive counts of {@code target}
   */
  private record CountedTarget(
      ConfiguredTargetKey key,
      ConfiguredTarget target,
      @Nullable RuleConfiguredTargetValue value,
      Counts counts) {}

  /** A top-level target to count; see {@link CountedTarget} for the fields. */
  private record TargetToCount(
      ConfiguredTarget target, @Nullable RuleConfiguredTargetValue value) {}

  /**
   * Maps the keys of top-level targets that were within the limits when they were last checked to
   * weak references to their Skyframe values. Skyframe keeps the same value instance across
   * incremental builds unless the node is re-evaluated, so a target whose value is still the same
   * does not need to be counted again.
   */
  private final ConcurrentMap<SkyKey, SkyValue> cachedTopLevelTargets =
      Caffeine.newBuilder().weakValues().<SkyKey, SkyValue>build().asMap();

  /** The limits that the targets in {@link #cachedTopLevelTargets} were checked against. */
  private Limits cachedTopLevelTargetsLimits = Limits.NONE;

  /** The analysis graph of the current build, if it is recorded; see {@link #startAnalysis}. */
  // With Skymeld, analysisEnded() clears this while the evaluation is still running. committing()
  // copes with seeing either value: nodes recorded after recording finished are never encoded.
  @Nullable private volatile AnalysisGraphRecorder recorder = null;

  /**
   * The limits to check the current build against, or null if it is not counted (or was already
   * counted); see {@link #startAnalysis} and {@link #analysisEnded}.
   */
  @Nullable private Limits limits = null;

  /**
   * The maximum number of top-level targets to report per metric (analysis nodes and actions) in
   * {@link #analysisEnded}.
   */
  private int maxTargetsToLog = 0;

  /** The first limit violation found by {@link #analysisEnded}; see {@link #getLimitViolation}. */
  @Nullable private String limitViolation = null;

  /** Whether the analysis graph of the current build is (or was) recorded. */
  private boolean recordingCurrentBuild = false;

  private final AtomicInteger countedTopLevelTargets = new AtomicInteger();

  /**
   * Called at the start of the analysis phase, before configurations are created, which already
   * analyzes platforms and their constraints. If {@code maxTargetsToLog} or any of the limits is
   * positive, the top-level targets of this build are counted, checked against the positive limits
   * and the counts of the union of the top {@code maxTargetsToLog} targets by analysis nodes and by
   * actions posted when {@link #analysisEnded} is called. Without incremental state, the analysis
   * graph is recorded for that, because Skyframe does not keep the edges of the graph then. With
   * incremental state, the Skyframe graph is counted, also with {@code --discard_analysis_cache}:
   * the top-level targets are counted before the analysis cache is discarded, and the build after
   * one with {@code --discard_analysis_cache} re-analyzes the nodes whose configured targets were
   * cleared.
   *
   * <p>Must be followed by {@link #analysisEnded} in a {@code finally} block.
   */
  public void startAnalysis(
      int maxTargetsToLog,
      long maxAnalysisNodes,
      long softMaxAnalysisNodes,
      long maxActions,
      long softMaxActions,
      boolean allowSoftLimitExemption,
      boolean tracksStateForIncrementality) {
    boolean countingEnabled =
        maxTargetsToLog > 0
            || maxAnalysisNodes > 0
            || softMaxAnalysisNodes > 0
            || maxActions > 0
            || softMaxActions > 0;
    this.limits =
        countingEnabled
            ? Limits.of(
                maxAnalysisNodes,
                softMaxAnalysisNodes,
                maxActions,
                softMaxActions,
                allowSoftLimitExemption)
            : null;
    this.maxTargetsToLog = maxTargetsToLog;
    this.limitViolation = null;
    recordingCurrentBuild = countingEnabled && !tracksStateForIncrementality;
    if (recordingCurrentBuild) {
      recorder = new AnalysisGraphRecorder();
    }
  }

  /**
   * Called right before a Skyframe node is marked done, so for the dependencies of a node before
   * the node itself.
   */
  void committing(SkyKey skyKey, SkyValue value, GroupedDeps directDeps) {
    AnalysisGraphRecorder recorder = this.recorder;
    if (recorder == null || !TransitiveClosureCounter.isRelevant(skyKey)) {
      return;
    }
    // The actions of rule configured targets are counted, unless the value is delegated to another
    // key (e.g. the one a rule's incoming transition led to): it then holds the same configured
    // target and actions as the node under that key, which is a dependency of this one and is
    // counted on its own, so counting them here too would count them twice. isRelevant() only
    // accepts ActionLookupKeys.
    int actions =
        value instanceof RuleConfiguredObjectValue ruleConfiguredObjectValue
                && !ActionLookupValuesTraversal.isDelegatedConfiguredTargetValue(
                    (ActionLookupKey) skyKey, value)
            ? ruleConfiguredObjectValue.getActions().size()
            : -1;
    recorder.record(skyKey, actions, directDeps);
  }

  /**
   * Called when the analysis of the current build ends: stops the recorder's thread, counts the
   * top-level targets among {@code targetsToBuild} if counting is enabled (see {@link
   * #startAnalysis}), posts their counts in an {@link AnalysisNodeMetricsEvent} on {@code
   * eventBus}, keeps the first limit violation for {@link #getLimitViolation} and releases the
   * recording. {@code targetsToBuild} is null if the analysis failed, in which case nothing is
   * counted. Only the first call after {@link #startAnalysis} does anything.
   *
   * <p>With Skymeld, this is called as soon as all top-level targets are analyzed, while execution
   * is still running and before the analysis cache is discarded, so the limit violation can only be
   * reported later, when the evaluation is over.
   */
  public void analysisEnded(
      InMemoryGraph graph, @Nullable Collection<ConfiguredTarget> targetsToBuild, EventBus eventBus)
      throws InterruptedException {
    Limits limits = this.limits;
    this.limits = null;
    try {
      if (targetsToBuild == null) {
        limitViolation = null;
        return;
      }
      if (limits == null) {
        return;
      }
      try (SilentCloseable c = Profiler.instance().profile("countTransitiveTargets")) {
        if (recorder != null) {
          recorder.finishRecording();
        }
        ImmutableList<CountedTarget> countedTargets = count(graph, targetsToBuild, limits);
        if (countedTargets.isEmpty()) {
          return;
        }
        List<AnalysisNodeMetrics> metrics =
            maxTargetsToLog > 0 ? new ArrayList<>(countedTargets.size()) : null;
        for (CountedTarget countedTarget : countedTargets) {
          ConfiguredTarget target = countedTarget.target();
          long nodes = countedTarget.counts().nodes();
          if (metrics != null) {
            metrics.add(
                new AnalysisNodeMetrics(
                    target.getOriginalLabel(),
                    Strings.nullToEmpty(target.getConfigurationChecksum()),
                    nodes,
                    countedTarget.counts().actions()));
          }
          String violation = findViolation(countedTarget, limits);
          if (violation == null) {
            markWithinLimits(countedTarget);
          } else if (limitViolation == null) {
            // Violating targets are not marked, so that the next build fails again rather than
            // silently succeeding.
            limitViolation = violation;
          }
        }
        if (metrics != null) {
          eventBus.post(new AnalysisNodeMetricsEvent(selectMetricsToLog(metrics, maxTargetsToLog)));
        }
      }
    } finally {
      releaseRecording();
    }
  }

  private static ImmutableList<AnalysisNodeMetrics> selectMetricsToLog(
      List<AnalysisNodeMetrics> metrics, int maxTargetsToLog) {
    metrics.sort(BY_ANALYSIS_NODES);
    if (metrics.size() <= maxTargetsToLog) {
      return ImmutableList.copyOf(metrics);
    }
    ImmutableSet.Builder<AnalysisNodeMetrics> selected =
        ImmutableSet.builderWithExpectedSize((int) Math.min(metrics.size(), 2L * maxTargetsToLog));
    selected.addAll(metrics.subList(0, maxTargetsToLog));
    metrics.sort(BY_ACTIONS);
    selected.addAll(metrics.subList(0, maxTargetsToLog));
    return selected.build().asList();
  }

  /**
   * Returns the limit that {@code countedTarget} exceeds, preferring hard limits, or null if it is
   * within all applicable limits. Rules carrying the {@code oversized_transitive_closure} tag
   * (validated against the allowlist during package loading) are exempt from soft limits when
   * {@link Limits#allowSoftLimitExemption} is true.
   */
  @Nullable
  private static String findViolation(CountedTarget countedTarget, Limits limits) {
    ConfiguredTarget target = countedTarget.target();
    Label label = target.getOriginalLabel();
    long nodes = countedTarget.counts().nodes();
    long actions = countedTarget.counts().actions();
    if (nodes > limits.maxNodes()) {
      return String.format(
          "Target %s has %d transitive analysis nodes, which exceeds the maximum allowed"
              + " limit of %d (--experimental_max_transitive_analysis_nodes)",
          label, nodes, limits.maxNodes());
    }
    if (actions > limits.maxActions()) {
      return String.format(
          "Target %s has %d transitive actions, which exceeds the maximum allowed"
              + " limit of %d (--experimental_max_transitive_actions)",
          label, actions, limits.maxActions());
    }
    boolean exemptFromSoftLimits =
        limits.allowSoftLimitExemption()
            && target.unwrapIfMerged() instanceof RuleConfiguredTarget ruleTarget
            && ruleTarget.hasOversizedTransitiveClosureTag();
    if (exemptFromSoftLimits) {
      return null;
    }
    if (nodes > limits.softMaxNodes()) {
      return String.format(
          "Target %s has %d transitive analysis nodes, which exceeds the soft maximum allowed"
              + " limit of %d (--experimental_soft_max_transitive_analysis_nodes)",
          label, nodes, limits.softMaxNodes());
    }
    if (actions > limits.softMaxActions()) {
      return String.format(
          "Target %s has %d transitive actions, which exceeds the soft maximum allowed"
              + " limit of %d (--experimental_soft_max_transitive_actions)",
          label, actions, limits.softMaxActions());
    }
    return null;
  }

  /**
   * Returns the first limit violation that {@link #analysisEnded} found in the current build, or
   * null if there was none (or the build was not counted), and clears it.
   */
  @Nullable
  public String getLimitViolation() {
    String violation = limitViolation;
    limitViolation = null;
    return violation;
  }

  /** Stops recording the analysis graph, if needed, and releases the recording. */
  private void releaseRecording() {
    if (recorder != null) {
      recorder.finishRecording();
      recorder = null;
    }
  }

  /**
   * Counts the transitive analysis nodes and actions of the rules among {@code targetsToBuild},
   * except for those that were within limits no higher than {@code limits} when they were last
   * checked and were not re-analyzed since. {@link #markWithinLimits} should be called for the
   * returned targets that are within {@code limits}, so that they are not counted again.
   *
   * <p>If the analysis graph is recorded, must be called before {@link #releaseRecording}, and at
   * most once per build.
   */
  private ImmutableList<CountedTarget> count(
      InMemoryGraph graph, Collection<ConfiguredTarget> targetsToBuild, Limits limits)
      throws InterruptedException {
    // Cached targets were within the limits they were checked against, so they only need to be
    // checked again if a limit decreased.
    if (limits.lowerThan(cachedTopLevelTargetsLimits)) {
      cachedTopLevelTargets.clear();
    }
    cachedTopLevelTargetsLimits = limits;

    // Top-level targets to count, keyed by the configured target they resolve to. Alias chains are
    // followed to their final target, so several top-level targets can map to the same key.
    Map<ConfiguredTargetKey, TargetToCount> targetsToCount = new LinkedHashMap<>();
    for (ConfiguredTarget requestedTarget : targetsToBuild) {
      ConfiguredTarget target = requestedTarget.getActual();
      ConfiguredTargetKey key = ConfiguredTargetKey.fromConfiguredTarget(target);
      if (key.getConfigurationKey() == null) {
        continue;
      }
      if (recorder != null) {
        // Without incremental state, every build analyzes from scratch, so there is nothing to
        // cache, and the graph is not consulted. Remote analysis cache hits were not recorded and
        // count as empty.
        if (target instanceof RuleConfiguredTarget) {
          targetsToCount.putIfAbsent(key, new TargetToCount(target, /* value= */ null));
        }
        continue;
      }
      // Only check locally analyzed rules; skip configured targets other than rules and remote
      // analysis cache hits. The latter can have no node under `key` at all: `key` is the lookup
      // key embedded in the configured target, and for a cache hit that configured target was
      // serialized by the uploading build, whose key for the same label can carry a different
      // configuration checksum than the key evaluated locally (Skycache's cache key does not cover
      // everything the configuration checksum does). The local graph only has the node for the
      // locally evaluated key, holding the deserialized value; the uploader's key was never
      // evaluated here. Such targets have no local closure to count anyway.
      InMemoryNodeEntry entry = graph.getIfPresent(key);
      if (entry == null
          || !entry.isDone()
          || !(entry.getValue() instanceof RuleConfiguredTargetValue value)) {
        continue;
      }
      // Skip targets whose value is unchanged since they were last checked so that null and
      // incremental builds do not pay for re-traversing their closures. ConfiguredTargetValue
      // implementations do not implement value equality, so this compares identities, as does
      // cachedTopLevelTargets, which has weak values.
      @SuppressWarnings("ReferenceEquality")
      boolean isCached = cachedTopLevelTargets.get(key) == value;
      if (isCached) {
        continue;
      }
      targetsToCount.putIfAbsent(key, new TargetToCount(target, value));
    }

    if (targetsToCount.isEmpty()) {
      return ImmutableList.of();
    }

    ImmutableMap<? extends SkyKey, Counts> countsByRoot =
        recorder == null
            ? SkyframeTransitiveTargetCounter.count(graph, targetsToCount.keySet())
            : recorder.count(targetsToCount.keySet(), TransitiveClosureCounter.MAX_MASK_BYTES);
    countedTopLevelTargets.addAndGet(targetsToCount.size());

    ImmutableList.Builder<CountedTarget> result =
        ImmutableList.builderWithExpectedSize(targetsToCount.size());
    for (Map.Entry<ConfiguredTargetKey, TargetToCount> entry : targetsToCount.entrySet()) {
      // Roots that were not recorded (e.g. remote analysis cache hits) count as empty.
      Counts counts = countsByRoot.get(entry.getKey());
      result.add(
          new CountedTarget(
              entry.getKey(),
              entry.getValue().target(),
              entry.getValue().value(),
              counts != null ? counts : new Counts(0, 0)));
    }
    return result.build();
  }

  /**
   * Records that {@code target}, returned by {@link #count}, is within the limits it was counted
   * against, so that it is not counted again until it is re-analyzed or a limit decreases. Targets
   * that are not within the limits are not marked, so that the next build fails again rather than
   * silently succeeding.
   */
  private void markWithinLimits(CountedTarget target) {
    if (target.value() != null) {
      cachedTopLevelTargets.put(target.key(), target.value());
    }
  }

  /**
   * Whether the analysis graph of the current build is or was recorded, even if the recording was
   * already discarded.
   */
  @VisibleForTesting
  public boolean recordsCurrentBuildForTesting() {
    return recordingCurrentBuild;
  }

  /** Whether the analysis graph is being recorded or was recorded and not yet discarded. */
  @VisibleForTesting
  public boolean hasRecording() {
    return recorder != null;
  }

  /** Returns the number of top-level targets counted since the last call. */
  @VisibleForTesting
  public int takeCountedTopLevelTargetsForTesting() {
    return countedTopLevelTargets.getAndSet(0);
  }
}
