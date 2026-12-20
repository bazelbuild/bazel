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
package com.google.devtools.build.lib.buildtool;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.base.Splitter;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.AnalysisGraphStatsEvent;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.analysis.AnalysisPhaseCompleteEvent;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ViewCreationFailedException;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.GotOptionsEvent;
import com.google.devtools.build.lib.runtime.commands.QueryCommand;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.server.FailureDetails.Analysis;
import com.google.devtools.build.lib.skyframe.AnalysisNodeMetricsEvent;
import com.google.devtools.build.lib.skyframe.AnalysisNodeMetricsEvent.AnalysisNodeMetrics;
import com.google.devtools.build.lib.skyframe.BzlCompileValue;
import com.google.devtools.build.lib.skyframe.TransitiveTargetCounter;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/**
 * Integration tests for {@link TransitiveTargetCounter}, {@code
 * --experimental_max_transitive_analysis_nodes} and the reported transitive target counts.
 */
@RunWith(TestParameterInjector.class)
public final class TransitiveTargetCounterIntegrationTest extends BuildIntegrationTestCase {

  @TestParameter boolean mergedSkyframeAnalysisExecution;

  /** Whether the analysis graph was recorded when each analysis phase completed. */
  private final List<Boolean> recordedAtAnalysisEnd = new ArrayList<>();

  /** Whether the recording was still held when each analysis phase completed. */
  private final List<Boolean> recordingHeldAtAnalysisEnd = new ArrayList<>();

  private final List<AnalysisNodeMetricsEvent> capturedEvents = new ArrayList<>();
  private final List<BuildGraphMetrics> capturedGraphMetrics = new ArrayList<>();

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder()
        .addBlazeModule(
            new BlazeModule() {
              @Override
              public void initializeRuleClasses(ConfiguredRuleClassProvider.Builder builder) {
                builder.setOversizedTransitiveClosureAllowlist(
                    Label.parseCanonicalUnchecked(
                        "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl"));
              }

              @Override
              public void beforeCommand(CommandEnvironment env) {
                env.getEventBus().register(this);
              }

              @Subscribe
              public void onAnalysisPhaseComplete(AnalysisPhaseCompleteEvent event) {
                recordedAtAnalysisEnd.add(
                    transitiveTargetCounter().recordsCurrentBuildForTesting());
                recordingHeldAtAnalysisEnd.add(transitiveTargetCounter().hasRecording());
              }

              @Subscribe
              public void onTransitiveTargetCounts(AnalysisNodeMetricsEvent event) {
                capturedEvents.add(event);
              }

              @Subscribe
              public void onAnalysisGraphStats(AnalysisGraphStatsEvent event) {
                capturedGraphMetrics.add(event.getBuildGraphMetrics());
              }
            });
  }

  @Before
  public void setUpOptions() throws Exception {
    if (mergedSkyframeAnalysisExecution) {
      addOptions("--experimental_merged_skyframe_analysis_execution");
    } else {
      addOptions("--noexperimental_merged_skyframe_analysis_execution");
    }
    write(
        "tools/allowlists/oversized_transitive_closure/BUILD",
        """
        exports_files(
            ["oversized_transitive_closure.allowlist.scl"],
            visibility = ["//visibility:public"],
        )
        """);
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        "ALLOWED = {}");
    write("foo/BUILD", "");
    write(
        "foo/defs.bzl",
        """
        def _count_rule_impl(ctx):
            files = []
            for out in ctx.outputs.outs:
                ctx.actions.write(out, "")
                files.append(out)
            return [DefaultInfo(files = depset(files))]

        count_rule = rule(
            implementation = _count_rule_impl,
            attrs = {
                "deps": attr.label_list(),
                "outs": attr.output_list(),
            },
        )
        """);
  }

  private TransitiveTargetCounter transitiveTargetCounter() {
    return getSkyframeExecutor().getSkyframeBuildView().getTransitiveTargetCounter();
  }

  /** Returns the number of top-level targets counted since the last call. */
  private int takeCountedTopLevelTargets() {
    return transitiveTargetCounter().takeCountedTopLevelTargetsForTesting();
  }

  private void setLimit(long limit) throws Exception {
    addOptions("--experimental_max_transitive_analysis_nodes=" + limit);
  }

  private static String limitExceededMessage(String label, long nodes, long limit) {
    return String.format(
        "Target %s has %d transitive analysis nodes, which exceeds the maximum allowed"
            + " limit of %d (--experimental_max_transitive_analysis_nodes)",
        label, nodes, limit);
  }

  private void assertLimitExceeded(String label, long nodes, long limit, String... targets) {
    ViewCreationFailedException e =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget(targets));
    assertThat(e).hasMessageThat().contains(limitExceededMessage(label, nodes, limit));
    assertThat(e.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.ANALYSIS_LIMIT_EXCEEDED);
  }

  private void assertRecorderDiscarded() {
    assertThat(transitiveTargetCounter().hasRecording()).isFalse();
  }

  @Test
  public void hardLimit_failsBuildOnlyWhenExceeded(@TestParameter boolean trackIncrementalState)
      throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }

    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
    // Skyframe keeps edges if and only if it tracks incremental state, so the analysis graph must
    // be recorded otherwise. (Without Skymeld, the limit violation fails the build before the end
    // of the analysis phase is announced, so recordedAtAnalysisEnd cannot be used here.)
    assertThat(transitiveTargetCounter().recordsCurrentBuildForTesting())
        .isEqualTo(!trackIncrementalState);
    assertRecorderDiscarded();

    setLimit(6);
    buildTarget("//foo:top");
    assertRecorderDiscarded();
  }

  @Test
  public void severalTopLevelTargetsWithTopLevelAspect(@TestParameter boolean trackIncrementalState)
      throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    // Top-level aspects are analysis nodes that no top-level target depends on.
    addOptions("--aspects=//foo:defs.bzl%count_aspect");

    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top", "//baseline:base");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);

    setLimit(6);
    buildTarget("//foo:top", "//baseline:base");
    // //baseline:base was within the limit before, so it is only re-counted if it was re-analyzed,
    // which happens on every build without incremental state.
    assertThat(takeCountedTopLevelTargets()).isEqualTo(trackIncrementalState ? 1 : 2);
    assertRecorderDiscarded();
  }

  @Test
  public void zeroLimit_countsAndReportsWithoutEnforcing(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--experimental_max_transitive_target_counts_to_log=100");
    setLimit(0);

    buildTarget("//foo:top");

    assertThat(recordedAtAnalysisEnd).containsExactly(!trackIncrementalState);
    assertTopCounts();
    assertRecorderDiscarded();
  }

  @Test
  public void noLoggingAndNoLimit_neitherRecordsNorCounts(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--experimental_max_transitive_target_counts_to_log=0");
    setLimit(0);

    buildTarget("//foo:top");

    assertThat(recordedAtAnalysisEnd).containsExactly(false);
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);
    assertThat(capturedEvents).isEmpty();
    assertRecorderDiscarded();
  }

  @Test
  public void noLogging_limitStillEnforced(@TestParameter boolean trackIncrementalState)
      throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--experimental_max_transitive_target_counts_to_log=0");

    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
    assertThat(transitiveTargetCounter().recordsCurrentBuildForTesting())
        .isEqualTo(!trackIncrementalState);
    assertThat(capturedEvents).isEmpty();
    assertRecorderDiscarded();
  }

  @Test
  public void noLogging_actionAndSoftLimitsAlsoEnableCounting(
      @TestParameter boolean trackIncrementalState,
      @TestParameter({
            "--experimental_soft_max_transitive_analysis_nodes=1000",
            "--experimental_max_transitive_actions=1000",
            "--experimental_soft_max_transitive_actions=1000"
          })
          String limitFlag)
      throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--experimental_max_transitive_target_counts_to_log=0", limitFlag);

    buildTarget("//foo:top");

    assertThat(recordedAtAnalysisEnd).containsExactly(!trackIncrementalState);
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);
    assertRecorderDiscarded();
  }

  @Test
  public void unchangedTopLevelTargetsNotCountedAgain() throws Exception {
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        package(default_visibility = ["//visibility:public"])

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "top1",
            outs = ["top1.out"],
            deps = [":dep"],
        )
        """);
    write(
        "bar/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "top2",
            outs = ["top2.out"],
        )
        """);
    setLimit(100);

    buildTarget("//foo:top1");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);

    // Only the new top-level target is counted.
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);

    // Null build: nothing is counted.
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);

    // Changing bar/BUILD re-analyzes //bar:top2, so it is counted again but //foo:top1 is not.
    write(
        "bar/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "top2",
            outs = ["top2.out"],
            deps = ["//foo:dep"],
        )
        """);
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);

    // Targets within a higher limit are not necessarily within a lower one.
    setLimit(2);
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);

    // But they are within a higher one.
    setLimit(3);
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);

    // Both exceed the limit; which one is reported depends on the order of analysis.
    setLimit(1);
    ViewCreationFailedException e =
        assertThrows(
            ViewCreationFailedException.class, () -> buildTarget("//foo:top1", "//bar:top2"));
    assertThat(e)
        .hasMessageThat()
        .matches(
            "Target (//foo:top1|//bar:top2) has 2 transitive analysis nodes, which exceeds the"
                + " maximum allowed limit of 1 \\(--experimental_max_transitive_analysis_nodes\\)");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);
  }

  @Test
  public void withoutIncrementalState_countsOnEveryBuild() throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    addOptions("--notrack_incremental_state");
    setLimit(6);

    buildTarget("//foo:top");
    buildTarget("//foo:top");

    assertThat(recordedAtAnalysisEnd).containsExactly(true, true);
    // The targets are counted and the recording released as soon as analysis is done, also with
    // Skymeld, where execution is still running then.
    assertThat(recordingHeldAtAnalysisEnd).containsExactly(false, false);
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);
    assertRecorderDiscarded();

    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
  }

  @Test
  public void targetsExceedingLimitCheckedAgainOnNextBuild(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    setLimit(5);

    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);

    setLimit(6);
    buildTarget("//foo:top");
    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
  }

  @Test
  public void worksWithDiscardAnalysisCache(@TestParameter boolean trackIncrementalState)
      throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--discard_analysis_cache");
    setLimit(6);

    buildTarget("//foo:top");
    // The analysis cache was discarded, so the next build re-analyzes and re-counts //foo:top.
    buildTarget("//foo:top");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);
    // With incremental state, the Skyframe graph is counted, before the analysis cache is
    // discarded (see TransitiveTargetCounter.startAnalysis()).
    assertThat(recordedAtAnalysisEnd)
        .containsExactly(!trackIncrementalState, !trackIncrementalState);
    assertRecorderDiscarded();

    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
  }

  @Test
  public void keepGoing_limitViolationFailsBuildWhenItIsOver(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--keep_going");
    setLimit(5);

    BuildFailedException e =
        assertThrows(BuildFailedException.class, () -> buildTarget("//foo:top"));

    assertThat(e).hasMessageThat().contains(limitExceededMessage("//foo:top", 6, 5));
    assertThat(e.getDetailedExitCode().getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.ANALYSIS_LIMIT_EXCEEDED);
    assertContainsEvent(limitExceededMessage("//foo:top", 6, 5));
    assertRecorderDiscarded();
  }

  @Test
  public void keepGoing_limitViolationDoesNotHideEarlierError(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    write(
        "bad/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "bad",
            deps = ["//missing:dep"],
            outs = ["bad.out"],
        )
        """);
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions("--keep_going");
    setLimit(5);

    BuildFailedException e =
        assertThrows(BuildFailedException.class, () -> buildTarget("//foo:top", "//bad:bad"));

    // The error of //bad:bad is reported, and the limit violation of //foo:top is still shown.
    assertThat(e.getDetailedExitCode().getFailureDetail().getAnalysis().getCode())
        .isNotEqualTo(Analysis.Code.ANALYSIS_LIMIT_EXCEEDED);
    assertContainsEvent(limitExceededMessage("//foo:top", 6, 5));
    assertRecorderDiscarded();
  }

  @Test
  public void discardAnalysisCacheAfterBuildWithoutIt_countsUnchangedTargets(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    buildTarget("//foo:top");

    // //foo:top is not re-analyzed with incremental state, but must still be counted in full.
    addOptions("--discard_analysis_cache");
    setLimit(5);
    assertLimitExceeded("//foo:top", 6, 5, "//foo:top");
  }

  @Test
  public void topLevelAliasesUnwrappedAndNonRulesSkipped() throws Exception {
    write("foo/src.txt", "hello");
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        exports_files(["src.txt"])

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "real_rule",
            outs = ["real.out"],
            deps = [":dep"],
        )

        alias(
            name = "alias1",
            actual = ":real_rule",
        )

        alias(
            name = "alias2",
            actual = ":alias1",
        )
        """);
    setLimit(1);

    // The alias chain resolves to //foo:real_rule, whose closure has 2 nodes (not 4).
    assertLimitExceeded("//foo:real_rule", 2, 1, "//foo:alias2");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);

    // Top-level input and output files are not checked.
    buildTarget("//foo:src.txt", "//foo:real.out");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);
  }

  @Test
  public void cachedTopLevelTargetsSkippedOnSubsequentBuild() throws Exception {
    addOptions("--experimental_max_transitive_target_counts_to_log=100");
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        package(default_visibility = ["//visibility:public"])

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "top1",
            outs = ["top1.out"],
            deps = [":dep"],
        )
        """);
    write(
        "bar/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "top2",
            outs = ["top2.out"],
        )
        """);

    buildTarget("//foo:top1");
    assertThat(capturedEvents).hasSize(1);
    String top1ConfigHash = getConfiguredTarget("//foo:top1").getConfigurationChecksum();
    assertThat(top1ConfigHash).isNotEmpty();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:top1"), top1ConfigHash, 2, 2));

    // Second build with //foo:top1 (cached) and //bar:top2 (uncached): only //bar:top2 is
    // traversed and reported.
    capturedEvents.clear();
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(capturedEvents).hasSize(1);
    String top2ConfigHash = getConfiguredTarget("//bar:top2").getConfigurationChecksum();
    assertThat(top2ConfigHash).isNotEmpty();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//bar:top2"), top2ConfigHash, 1, 1));

    // Third build with both cached: traversal is skipped entirely.
    capturedEvents.clear();
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(capturedEvents).isEmpty();

    // Modifying bar/BUILD invalidates //bar:top2's ConfiguredTargetValue, so it is re-counted while
    // //foo:top1 remains cached.
    write(
        "bar/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "top2",
            outs = ["top2.out"],
            deps = ["//foo:dep"],
        )
        """);
    capturedEvents.clear();
    buildTarget("//foo:top1", "//bar:top2");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//bar:top2"), top2ConfigHash, 2, 2));
  }

  @Test
  public void reportsSortedCountsInTelemetryRespectingLimitFlag() throws Exception {
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "t1",
            outs = ["t1.out"],
        )

        count_rule(
            name = "t2b",
            outs = ["t2b.out"],
            deps = [":t1"],
        )

        count_rule(
            name = "t2a",
            outs = ["t2a.out"],
            deps = [":t1"],
        )

        count_rule(
            name = "t2c",
            outs = ["t2c1.out", "t2c2.out"],
            deps = [":t1"],
        )

        count_rule(
            name = "t3",
            outs = ["t3.out"],
            deps = [":t2a"],
        )
        """);

    addOptions("--experimental_max_transitive_target_counts_to_log=3");
    buildTarget("//foo:t1", "//foo:t3", "//foo:t2b", "//foo:t2a", "//foo:t2c");

    assertThat(capturedEvents).hasSize(1);
    String configHash = getConfiguredTarget("//foo:t3").getConfigurationChecksum();
    assertThat(configHash).isNotEmpty();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(Label.parseCanonicalUnchecked("//foo:t3"), configHash, 3, 3),
            new AnalysisNodeMetrics(Label.parseCanonicalUnchecked("//foo:t2c"), configHash, 2, 3),
            new AnalysisNodeMetrics(Label.parseCanonicalUnchecked("//foo:t2a"), configHash, 2, 2))
        .inOrder();
  }

  @Test
  public void reportsUnionOfTopTargetsByNodesAndByActionsWithoutDuplicates() throws Exception {
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(name = "empty1")

        count_rule(
            name = "empty2",
            deps = [":empty1"],
        )

        count_rule(
            name = "empty3",
            deps = [":empty2"],
        )

        # 4 nodes, 1 action (top 2 by nodes only).
        count_rule(
            name = "high_nodes",
            outs = ["hn.out"],
            deps = [":empty3"],
        )

        # 3 nodes, 4 actions (top 2 by both nodes and actions; must appear once).
        count_rule(
            name = "both_high",
            outs = ["bh1.out", "bh2.out", "bh3.out", "bh4.out"],
            deps = [":empty2"],
        )

        # 1 node, 5 actions (top 2 by actions only).
        count_rule(
            name = "high_actions",
            outs = ["ha1.out", "ha2.out", "ha3.out", "ha4.out", "ha5.out"],
        )

        # 2 nodes, 3 actions (excluded from top 2 of both).
        count_rule(
            name = "mid",
            outs = ["m1.out", "m2.out", "m3.out"],
            deps = [":empty1"],
        )

        # 1 node, 1 action (excluded from top 2 of both).
        count_rule(
            name = "small",
            outs = ["s.out"],
        )
        """);

    addOptions("--experimental_max_transitive_target_counts_to_log=2");
    buildTarget(
        "//foo:small", "//foo:mid", "//foo:high_actions", "//foo:both_high", "//foo:high_nodes");

    assertThat(capturedEvents).hasSize(1);
    String configHash = getConfiguredTarget("//foo:high_nodes").getConfigurationChecksum();
    assertThat(configHash).isNotEmpty();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:high_nodes"), configHash, 4, 1),
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:both_high"), configHash, 3, 4),
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:high_actions"), configHash, 1, 5))
        .inOrder();
  }

  @Test
  public void countsMatchActionLookupValuesTraversalWithTransitionsAspectsAndAliases()
      throws Exception {
    addOptions("--experimental_max_transitive_target_counts_to_log=100");
    writeGraphWithTransitionsAspectsAndAliases();

    // 1. Build a single standalone rule to measure the fixed platform RuleConfiguredTargetValue
    // count included by SkyframeExecutor.TransitiveActionLookupKeysCollector via PlatformFunction.
    buildTarget("//baseline:base");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedGraphMetrics).hasSize(1);
    AnalysisNodeMetrics baseCounts = capturedEvents.get(0).targets().get(0);
    BuildGraphMetrics baseMetrics = capturedGraphMetrics.get(0);
    assertThat(baseCounts.transitiveAnalysisNodeCount()).isEqualTo(1);
    assertThat(baseCounts.transitiveActionCount()).isEqualTo(1);
    assertThat(baseMetrics.getActionCount()).isEqualTo(baseCounts.transitiveActionCount());
    int platformRuleCount =
        ruleAndAspectCount(baseMetrics) - (int) baseCounts.transitiveAnalysisNodeCount();

    // 2. Build //foo:top, which exercises regular rules, an alias, an aspect (with an implicit
    // rule dependency), and a rule with a Starlark configuration transition (which creates a
    // delegated ConfiguredTargetValue under the pre-transition ConfiguredTargetKey).
    // Expected RuleConfiguredObjectValues (6):
    //   - //foo:top (1 action)
    //   - //foo:dep (2 actions)
    //   - //foo:transitioned (3 actions, counted once despite pre-transition delegation)
    //   - //foo:transitioned_leaf (4 actions)
    //   - count_aspect on //foo:dep (1 action)
    //   - //foo:aspect_tool (6 actions)
    // Expected actions: 1 + 2 + 3 + 4 + 1 + 6 = 17.
    capturedEvents.clear();
    capturedGraphMetrics.clear();
    buildTarget("//foo:top");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedGraphMetrics).hasSize(1);
    AnalysisNodeMetrics topCounts = capturedEvents.get(0).targets().get(0);
    BuildGraphMetrics topMetrics = capturedGraphMetrics.get(0);
    assertThat(topCounts.transitiveAnalysisNodeCount()).isEqualTo(6);
    assertThat(topCounts.transitiveActionCount()).isEqualTo(17);
    assertThat(topMetrics.getActionCount()).isEqualTo(topCounts.transitiveActionCount());
    assertThat(ruleAndAspectCount(topMetrics) - platformRuleCount)
        .isEqualTo(topCounts.transitiveAnalysisNodeCount());
  }

  @Test
  public void severalTopLevelTargetsWithTopLevelAspect_reportsCounts(
      @TestParameter boolean trackIncrementalState) throws Exception {
    writeGraphWithTransitionsAspectsAndAliases();
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions(
        "--experimental_max_transitive_target_counts_to_log=100",
        "--aspects=//foo:defs.bzl%count_aspect");

    buildTarget("//foo:top", "//baseline:base");

    assertThat(capturedEvents).hasSize(1);
    String configHash = getConfiguredTarget("//foo:top").getConfigurationChecksum();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(Label.parseCanonicalUnchecked("//foo:top"), configHash, 6, 17),
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//baseline:base"), configHash, 1, 1));
  }

  @Test
  public void softAnalysisNodesLimitAndAllowlist() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        "ALLOWED = {}");
    write(
        "untagged/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "untagged",
            outs = ["untagged.out"],
            deps = [":dep"],
        )
        """);
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "tagged",
            outs = ["tagged.out"],
            deps = [":dep"],
            tags = ["oversized_transitive_closure"],
        )
        """);

    addOptions(
        "--experimental_max_transitive_target_counts_to_log=100",
        "--experimental_soft_max_transitive_analysis_nodes=1");

    // 1. Untagged target exceeding soft limit fails with ViewCreationFailedException.
    ViewCreationFailedException softLimitException =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//untagged:untagged"));
    assertThat(softLimitException)
        .hasMessageThat()
        .contains(
            "Target //untagged:untagged has 2 transitive analysis nodes, which exceeds the soft"
                + " maximum allowed limit of 1"
                + " (--experimental_soft_max_transitive_analysis_nodes)");

    // 2. Tagged target not in allowlist fails package loading.
    assertThrows(TargetParsingException.class, () -> buildTarget("//foo:tagged"));
    events.assertContainsError(
        "Target '//foo:tagged' has 'oversized_transitive_closure' in tags, but is not on the"
            + " allowlist"
            + " '//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl'");

    // 3. Adding target to allowlist allows build to succeed past soft limit.
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//foo:tagged": "b/576214182",
        }
        """);
    events.clear();
    capturedEvents.clear();
    buildTarget("//foo:tagged");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:tagged"),
                getConfiguredTarget("//foo:tagged").getConfigurationChecksum(),
                2,
                2));

    // 4. Removing target from allowlist invalidates the target on incremental build and fails
    // package loading.
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        "ALLOWED = {}");
    events.clear();
    assertThrows(TargetParsingException.class, () -> buildTarget("//foo:tagged"));
    events.assertContainsError(
        "Target '//foo:tagged' has 'oversized_transitive_closure' in tags, but is not on the"
            + " allowlist");

    // 5. Even when allowlisted, exceeding hard limit still fails.
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//foo:tagged": "b/576214182",
        }
        """);
    addOptions("--experimental_max_transitive_analysis_nodes=1");
    events.clear();
    ViewCreationFailedException hardLimitException =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:tagged"));
    assertThat(hardLimitException)
        .hasMessageThat()
        .contains(
            "Target //foo:tagged has 2 transitive analysis nodes, which exceeds the maximum allowed"
                + " limit of 1 (--experimental_max_transitive_analysis_nodes)");
  }

  @Test
  public void hardAndSoftActionLimits() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//foo:tagged_multi": True,
        }
        """);
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "untagged_multi",
            outs = ["a1.out", "a2.out", "a3.out"],
        )

        count_rule(
            name = "tagged_multi",
            outs = ["b1.out", "b2.out", "b3.out"],
            tags = ["oversized_transitive_closure"],
        )
        """);

    addOptions(
        "--experimental_max_transitive_target_counts_to_log=100",
        "--experimental_soft_max_transitive_actions=2",
        "--experimental_max_transitive_actions=2");

    // Exceeding hard action limit fails even when allowlisted.
    ViewCreationFailedException hardException =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:tagged_multi"));
    assertThat(hardException)
        .hasMessageThat()
        .contains(
            "Target //foo:tagged_multi has 3 transitive actions, which exceeds the maximum allowed"
                + " limit of 2 (--experimental_max_transitive_actions)");

    // Raising hard action limit: untagged target still fails soft limit, allowlisted target passes.
    addOptions("--experimental_max_transitive_actions=5");
    ViewCreationFailedException softException =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:untagged_multi"));
    assertThat(softException)
        .hasMessageThat()
        .contains(
            "Target //foo:untagged_multi has 3 transitive actions, which exceeds the soft maximum"
                + " allowed limit of 2 (--experimental_soft_max_transitive_actions)");

    capturedEvents.clear();
    buildTarget("//foo:tagged_multi");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:tagged_multi"),
                getConfiguredTarget("//foo:tagged_multi").getConfigurationChecksum(),
                1,
                3));
  }

  @Test
  public void topLevelAliasesUnwrappedForAllowlistAndNonRulesSkipped() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//foo:real_rule": "allowlisted",
        }
        """);
    write("foo/src.txt", "hello");
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        exports_files(["src.txt"])

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "real_rule",
            outs = ["real.out"],
            deps = [":dep"],
            tags = ["oversized_transitive_closure"],
        )

        alias(
            name = "alias1",
            actual = ":real_rule",
        )

        alias(
            name = "alias2",
            actual = ":alias1",
        )

        count_rule(
            name = "unallowlisted_big_rule",
            outs = ["big.out"],
            deps = [":real_rule"],
        )
        """);

    addOptions(
        "--experimental_max_transitive_target_counts_to_log=100",
        "--experimental_soft_max_transitive_analysis_nodes=1");

    // Building multilevel alias evaluates //foo:real_rule (2 nodes, not 4, and uses real_rule's
    // allowlist status).
    buildTarget("//foo:alias2");
    assertThat(capturedEvents).hasSize(1);
    String realRuleConfigHash = getConfiguredTarget("//foo:real_rule").getConfigurationChecksum();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//foo:real_rule"), realRuleConfigHash, 2, 2));

    // Top-level non-rules (InputFile and OutputFile) are not subject to transitive size check.
    events.clear();
    capturedEvents.clear();
    addOptions("--experimental_max_transitive_analysis_nodes=1");
    buildTarget("//foo:src.txt", "//foo:big.out");
    assertThat(capturedEvents).isEmpty();
  }

  @Test
  public void invalidAllowlistSyntaxFailsPackageLoading() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = ["//foo:tagged"]
        """);
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "tagged",
            outs = ["tagged.out"],
            tags = ["oversized_transitive_closure"],
        )
        """);

    assertThrows(TargetParsingException.class, () -> buildTarget("//foo:tagged"));
    events.assertContainsError(
        "Allowlist file"
            + " '//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl':"
            + " 'ALLOWED' must be a dict with string keys.");
  }

  @Test
  public void allowlistChangeOnlyInvalidatesTaggedPackagesAndTargets() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//pkg_oversized:oversized": "b/576214182",
        }
        """);
    write(
        "pkg_oversized/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "oversized",
            outs = ["oversized.out"],
            deps = [":dep"],
            tags = ["oversized_transitive_closure"],
        )
        """);
    write(
        "pkg_normal/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "normal",
            outs = ["normal.out"],
        )
        """);

    addOptions(
        "--experimental_max_transitive_target_counts_to_log=100",
        "--experimental_soft_max_transitive_analysis_nodes=1",
        "--experimental_max_transitive_analysis_nodes=10");

    buildTarget("//pkg_oversized:oversized", "//pkg_normal:normal");
    ConfiguredTarget initialOversizedCt = getConfiguredTarget("//pkg_oversized:oversized");
    ConfiguredTarget initialNormalCt = getConfiguredTarget("//pkg_normal:normal");
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//pkg_oversized:oversized"),
                initialOversizedCt.getConfigurationChecksum(),
                2,
                2),
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//pkg_normal:normal"),
                initialNormalCt.getConfigurationChecksum(),
                1,
                1))
        .inOrder();

    // Verify Skyframe dependencies: only pkg_oversized depends on the allowlist BzlCompileValue.
    SkyKey allowlistCompileKey =
        BzlCompileValue.key(
            Root.fromPath(getWorkspace()),
            Label.parseCanonicalUnchecked(
                "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl"));
    Iterable<SkyKey> oversizedPkgDeps =
        getSkyframeExecutor()
            .getEvaluator()
            .getExistingEntryAtCurrentlyEvaluatingVersion(
                PackageIdentifier.createInMainRepo("pkg_oversized"))
            .getDirectDeps();
    Iterable<SkyKey> normalPkgDeps =
        getSkyframeExecutor()
            .getEvaluator()
            .getExistingEntryAtCurrentlyEvaluatingVersion(
                PackageIdentifier.createInMainRepo("pkg_normal"))
            .getDirectDeps();
    assertThat(oversizedPkgDeps).contains(allowlistCompileKey);
    assertThat(normalPkgDeps).doesNotContain(allowlistCompileKey);

    // Modify the allowlist file (add an unrelated entry). Only //pkg_oversized:oversized should be
    // invalidated and re-analyzed; //pkg_normal:normal remains cached.
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//pkg_oversized:oversized": "b/576214182",
            "//other:target": "b/576214182",
        }
        """);
    capturedEvents.clear();
    buildTarget("//pkg_oversized:oversized", "//pkg_normal:normal");
    assertThat(getConfiguredTarget("//pkg_oversized:oversized"))
        .isNotSameInstanceAs(initialOversizedCt);
    assertThat(getConfiguredTarget("//pkg_normal:normal")).isSameInstanceAs(initialNormalCt);
    assertThat(capturedEvents).hasSize(1);
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(
                Label.parseCanonicalUnchecked("//pkg_oversized:oversized"),
                getConfiguredTarget("//pkg_oversized:oversized").getConfigurationChecksum(),
                2,
                2));
  }

  @Test
  public void queryBuildfilesLoadfilesAndRbuildfilesForAllowlist() throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//pkg_oversized:oversized": "b/576214182",
        }
        """);
    write(
        "pkg_oversized/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "oversized",
            outs = ["oversized.out"],
            tags = ["oversized_transitive_closure"],
        )
        """);
    write(
        "pkg_normal/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "normal",
            outs = ["normal.out"],
        )
        """);

    assertThat(runQuery("loadfiles(//pkg_oversized:oversized)"))
        .contains(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl");
    assertThat(runQuery("buildfiles(//pkg_oversized:oversized)"))
        .containsAtLeast(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl",
            "//tools/allowlists/oversized_transitive_closure:BUILD");

    assertThat(runQuery("loadfiles(//pkg_normal:normal)"))
        .doesNotContain(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl");
    assertThat(runQuery("buildfiles(//pkg_normal:normal)"))
        .doesNotContain(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl");

    List<String> rbuildfiles =
        runQuery(
            "rbuildfiles(tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl)",
            "--universe_scope=//pkg_oversized:all,//pkg_normal:all",
            "--order_output=no");
    assertThat(rbuildfiles).contains("//pkg_oversized:BUILD");
    assertThat(rbuildfiles).doesNotContain("//pkg_normal:BUILD");
  }

  @Test
  public void lazySymbolicMacroAllowlistEnforcementAndQuery() throws Exception {
    write("macro_defs/BUILD", "");
    write(
        "macro_defs/defs.bzl",
        """
        load("//foo:defs.bzl", "count_rule")

        def _impl(name, visibility, tagged, deps):
            count_rule(
                name = name,
                outs = [name + ".out"],
                deps = deps,
                tags = ["oversized_transitive_closure"] if tagged else [],
                visibility = visibility,
            )

        my_macro = macro(
            implementation = _impl,
            attrs = {
                "tagged": attr.bool(default = False, configurable = False),
                "deps": attr.label_list(default = []),
            },
        )
        """);
    write(
        "pkg_oversized/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")
        load("//macro_defs:defs.bzl", "my_macro")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        my_macro(
            name = "oversized",
            tagged = True,
            deps = [":dep"],
        )
        """);
    write(
        "pkg_normal/BUILD",
        """
        load("//macro_defs:defs.bzl", "my_macro")

        my_macro(
            name = "normal",
            tagged = False,
        )
        """);

    addOptions(
        "--experimental_lazy_macro_expansion_packages=*",
        "--experimental_soft_max_transitive_analysis_nodes=1");

    // 1. Unallowlisted tagged rule inside a lazily expanded symbolic macro fails package loading.
    assertThrows(TargetParsingException.class, () -> buildTarget("//pkg_oversized:oversized"));
    events.assertContainsError(
        "Target '//pkg_oversized:oversized' has 'oversized_transitive_closure' in tags, but is not"
            + " on the allowlist"
            + " '//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl'");

    // 2. Adding the target to the allowlist lets the build succeed past the soft limit.
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//pkg_oversized:oversized": "b/576214182",
        }
        """);
    events.clear();
    buildTarget("//pkg_oversized:oversized", "//pkg_normal:normal");

    // 3. The extra allowlist load shows up in blaze query (loadfiles, buildfiles, rbuildfiles).
    assertThat(
            runQuery(
                "loadfiles(//pkg_oversized:oversized)",
                "--experimental_lazy_macro_expansion_packages=*"))
        .contains(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl");
    assertThat(
            runQuery(
                "buildfiles(//pkg_oversized:oversized)",
                "--experimental_lazy_macro_expansion_packages=*"))
        .containsAtLeast(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl",
            "//tools/allowlists/oversized_transitive_closure:BUILD");
    assertThat(
            runQuery(
                "loadfiles(//pkg_normal:normal)", "--experimental_lazy_macro_expansion_packages=*"))
        .doesNotContain(
            "//tools/allowlists/oversized_transitive_closure:oversized_transitive_closure.allowlist.scl");
    List<String> rbuildfiles =
        runQuery(
            "rbuildfiles(tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl)",
            "--experimental_lazy_macro_expansion_packages=*",
            "--universe_scope=//pkg_oversized:all,//pkg_normal:all",
            "--order_output=no");
    assertThat(rbuildfiles).contains("//pkg_oversized:BUILD");
    assertThat(rbuildfiles).doesNotContain("//pkg_normal:BUILD");
  }

  @Test
  public void softLimitExemptionWithDiscardedCacheAndTopLevelAspect(
      @TestParameter boolean trackIncrementalState) throws Exception {
    write(
        "tools/allowlists/oversized_transitive_closure/oversized_transitive_closure.allowlist.scl",
        """
        ALLOWED = {
            "//foo:tagged": "b/576214182",
        }
        """);
    write(
        "foo/aspect.bzl",
        """
        def _aspect_impl(target, ctx):
            return []

        noop_aspect = aspect(implementation = _aspect_impl)
        """);
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "tagged",
            outs = ["tagged.out"],
            deps = [":dep"],
            tags = ["oversized_transitive_closure"],
        )
        """);
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    addOptions(
        "--discard_analysis_cache",
        "--aspects=//foo:aspect.bzl%noop_aspect",
        "--experimental_soft_max_transitive_analysis_nodes=1");

    buildTarget("//foo:tagged");

    // Removing the tag (even while the target remains on the allowlist) drops the exemption.
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "tagged",
            outs = ["tagged.out"],
            deps = [":dep"],
        )
        """);
    ViewCreationFailedException e =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:tagged"));
    assertThat(e)
        .hasMessageThat()
        .contains(
            "Target //foo:tagged has 2 transitive analysis nodes, which exceeds the soft maximum"
                + " allowed limit of 1 (--experimental_soft_max_transitive_analysis_nodes)");
  }

  @Test
  public void decreasingAnyLimitRechecksCachedTopLevelTargets() throws Exception {
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "top",
            outs = ["top1.out", "top2.out"],
            deps = [":dep"],
        )
        """);
    // //foo:top has 2 transitive analysis nodes and 3 transitive actions.
    addOptions(
        "--experimental_max_transitive_analysis_nodes=10",
        "--experimental_soft_max_transitive_analysis_nodes=10",
        "--experimental_max_transitive_actions=10",
        "--experimental_soft_max_transitive_actions=10");
    buildTarget("//foo:top");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(1);

    // Removing or raising limits does not re-check cached targets.
    addOptions(
        "--experimental_max_transitive_analysis_nodes=0",
        "--experimental_max_transitive_actions=20");
    buildTarget("//foo:top");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);

    addOptions("--experimental_soft_max_transitive_actions=2");
    ViewCreationFailedException e =
        assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:top"));
    assertThat(e)
        .hasMessageThat()
        .contains(
            "Target //foo:top has 3 transitive actions, which exceeds the soft maximum allowed"
                + " limit of 2 (--experimental_soft_max_transitive_actions)");

    addOptions("--experimental_soft_max_transitive_actions=10");
    buildTarget("//foo:top");
    assertThat(takeCountedTopLevelTargets()).isEqualTo(2);

    addOptions("--experimental_soft_max_transitive_analysis_nodes=1");
    e = assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:top"));
    assertThat(e)
        .hasMessageThat()
        .contains(
            "Target //foo:top has 2 transitive analysis nodes, which exceeds the soft maximum"
                + " allowed limit of 1 (--experimental_soft_max_transitive_analysis_nodes)");
  }

  @Test
  public void withoutIncrementalState_topLevelAliasOfRuleWithoutActions() throws Exception {
    // Without incremental state, Skymeld discards the analysis cache before counting, which deletes
    // the nodes of non-top-level targets without actions, like the actual target of a top-level
    // alias here.
    addOptions("--notrack_incremental_state");
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "dep",
            outs = ["dep.out"],
        )

        count_rule(
            name = "no_actions",
            deps = [":dep"],
        )

        alias(
            name = "alias",
            actual = ":no_actions",
        )
        """);
    setLimit(1);

    assertLimitExceeded("//foo:no_actions", 2, 1, "//foo:alias");
  }

  @Test
  public void withoutIncrementalState_recordingDiscardedWhenBuildFails() throws Exception {
    addOptions("--notrack_incremental_state");
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        count_rule(
            name = "broken",
            deps = [":missing"],
        )
        """);
    setLimit(100);

    assertThrows(Exception.class, () -> buildTarget("//foo:broken"));
    assertRecorderDiscarded();
    assertThat(takeCountedTopLevelTargets()).isEqualTo(0);
  }

  @Test
  public void constraintsAnalyzedForPlatformBeforeAnalysisAreCounted(
      @TestParameter boolean trackIncrementalState) throws Exception {
    // The target platform and its constraints are analyzed while creating the top-level
    // configuration, before the analysis phase; //foo:top depends on the same constraint_value
    // node (constraints are not configured) and must count it with or without incremental state.
    if (!trackIncrementalState) {
      addOptions("--notrack_incremental_state");
    }
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule")

        constraint_setting(name = "setting")

        constraint_value(
            name = "value",
            constraint_setting = ":setting",
        )

        platform(
            name = "platform",
            constraint_values = [":value"],
        )

        count_rule(
            name = "top",
            target_compatible_with = [":value"],
        )
        """);
    addOptions("--platforms=//foo:platform");
    setLimit(1);

    assertLimitExceeded("//foo:top", 3, 1, "//foo:top");
  }

  /**
   * Writes //foo:top, which exercises regular rules, an alias, an aspect (with an implicit rule
   * dependency), and a rule with a Starlark configuration transition, plus //baseline:base.
   * //foo:top has 6 transitive analysis nodes.
   */
  private void writeGraphWithTransitionsAspectsAndAliases() throws IOException {
    write(
        "foo/defs.bzl",
        """
        def _count_rule_impl(ctx):
            files = []
            for out in ctx.outputs.outs:
                ctx.actions.write(out, "")
                files.append(out)
            return [DefaultInfo(files = depset(files))]

        def _transition_impl(settings, attr):
            _ignore = (settings, attr)
            return {"//command_line_option:platform_suffix": "transitioned"}

        _my_transition = transition(
            implementation = _transition_impl,
            inputs = [],
            outputs = ["//command_line_option:platform_suffix"],
        )

        def _count_aspect_impl(target, ctx):
            out = ctx.actions.declare_file(target.label.name + ".aspect")
            ctx.actions.write(out, "")
            return [OutputGroupInfo(default = depset([out]))]

        count_aspect = aspect(
            implementation = _count_aspect_impl,
            attrs = {
                "_tool": attr.label(default = "//foo:aspect_tool"),
            },
        )

        count_rule = rule(
            implementation = _count_rule_impl,
            attrs = {
                "deps": attr.label_list(),
                "aspect_deps": attr.label_list(aspects = [count_aspect]),
                "outs": attr.output_list(),
            },
        )

        transitioned_count_rule = rule(
            implementation = _count_rule_impl,
            cfg = _my_transition,
            attrs = {
                "deps": attr.label_list(),
                "outs": attr.output_list(),
            },
        )
        """);
    write(
        "baseline/BUILD",
        """
        load("//foo:defs.bzl", "count_rule")

        count_rule(
            name = "base",
            outs = ["base.out"],
        )
        """);
    write(
        "foo/BUILD",
        """
        load(":defs.bzl", "count_rule", "transitioned_count_rule")

        count_rule(
            name = "dep",
            outs = ["dep1.out", "dep2.out"],
        )

        alias(
            name = "dep_alias",
            actual = ":dep",
        )

        count_rule(
            name = "transitioned_leaf",
            outs = ["leaf1.out", "leaf2.out", "leaf3.out", "leaf4.out"],
        )

        transitioned_count_rule(
            name = "transitioned",
            outs = ["tr1.out", "tr2.out", "tr3.out"],
            deps = [":transitioned_leaf"],
        )

        count_rule(
            name = "aspect_tool",
            outs = ["t1.out", "t2.out", "t3.out", "t4.out", "t5.out", "t6.out"],
        )

        count_rule(
            name = "top",
            outs = ["top.out"],
            deps = [":dep_alias", ":transitioned"],
            aspect_deps = [":dep"],
        )
        """);
  }

  private void assertTopCounts() throws Exception {
    assertThat(capturedEvents).hasSize(1);
    String configHash = getConfiguredTarget("//foo:top").getConfigurationChecksum();
    assertThat(capturedEvents.get(0).targets())
        .containsExactly(
            new AnalysisNodeMetrics(Label.parseCanonicalUnchecked("//foo:top"), configHash, 6, 17));
  }

  private static int ruleAndAspectCount(BuildGraphMetrics metrics) {
    return metrics.getActionLookupValueCount()
        - metrics.getInputFileConfiguredTargetCount()
        - metrics.getOutputFileConfiguredTargetCount()
        - metrics.getOtherConfiguredTargetCount();
  }

  private List<String> runQuery(String queryExpression, String... extraFlags) throws Exception {
    setupOptions();
    runtimeWrapper.addOptions(extraFlags);
    runtimeWrapper.addOptions(queryExpression);
    CommandEnvironment env = runtimeWrapper.newCommand(QueryCommand.class);
    OptionsParsingResult options = env.getOptions();
    for (BlazeModule module : getRuntime().getBlazeModules()) {
      module.beforeCommand(env);
    }
    env.getEventBus()
        .post(
            new GotOptionsEvent(
                getRuntime().getStartupOptionsProvider(),
                options,
                InvocationPolicy.getDefaultInstance()));
    for (BlazeModule module : getRuntime().getBlazeModules()) {
      env.getSkyframeExecutor().injectExtraPrecomputedValues(module.getPrecomputedValues());
    }
    try {
      env.getCommandId();
    } catch (IllegalArgumentException e) {
      // Ignored, as in QueryIntegrationTest.
    }
    ByteArrayOutputStream stdout = new ByteArrayOutputStream();
    env.getReporter()
        .addHandler(event -> {
          if (event.getKind().equals(EventKind.STDOUT)) {
            try {
              stdout.write(event.getMessageBytes());
            } catch (IOException e) {
              throw new IllegalStateException(e);
            }
          }
        });
    BlazeCommandResult result = new QueryCommand().exec(env, options);
    for (BlazeModule module : getRuntime().getBlazeModules()) {
      module.afterCommand();
    }
    assertThat(result.isSuccess()).isTrue();
    return Splitter.on('\n').trimResults().omitEmptyStrings().splitToList(stdout.toString(UTF_8));
  }
}
