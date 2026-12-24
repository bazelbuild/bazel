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
package com.google.devtools.build.lib.metrics;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.eventbus.Subscribe;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.analysis.ViewCreationFailedException;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ActionSummary.ActionData;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.ArtifactMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.AspectCount;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.BuildGraphMetrics.RuleClassCount;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.AnalysisCacheDiscard;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.CumulativeMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.Distribution;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.Entry;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.LatencyBySkyFunction;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.WorkerPoolMetrics.WorkerPoolStats;
import com.google.devtools.build.lib.buildtool.buildevent.ExecutionStartingEvent;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.profiler.MemoryProfiler;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.MemoryPressureModule;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.NoCachedData;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalContext;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalPhase;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievedValue;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCacheClient;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCachingServicesSupplier;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.TopLevelTargetsMatchStatus;
import com.google.devtools.build.lib.skymetal.TrackingAllocatorTestUtils;
import com.google.devtools.build.lib.util.DecimalBucketer;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.worker.WorkerProcessMetrics;
import com.google.devtools.build.lib.worker.WorkerProcessMetricsCollector;
import com.google.devtools.build.lib.worker.WorkerProcessStatus;
import com.google.devtools.build.lib.worker.WorkerProcessStatus.Status;
import com.google.devtools.build.skyframe.IntVersion;
import com.google.devtools.build.skyframe.NotifyingHelper;
import com.google.devtools.build.skyframe.NotifyingHelper.EventType;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.After;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests metric collection. */
@RunWith(TestParameterInjector.class)
public class MetricsCollectorTest extends BuildIntegrationTestCase {

  static class BuildMetricsEventListener extends BlazeModule {

    private BuildMetricsEvent event;
    private int eventCount;

    @Override
    public void beforeCommand(CommandEnvironment env) {
      this.event = null;
      this.eventCount = 0;
      env.getEventBus().register(this);
    }

    @Subscribe
    public void onBuildMetrics(BuildMetricsEvent event) {
      this.event = event;
      this.eventCount++;
    }
  }

  private final BuildMetricsEventListener buildMetricsEventListener =
      new BuildMetricsEventListener();
  // needed for HeapOffset options.
  private final MemoryPressureModule memoryPressureModule = new MemoryPressureModule();

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder()
        .addBlazeModule(buildMetricsEventListener)
        .addBlazeModule(memoryPressureModule);
  }

  @Before
  public void writeTrivialFooTarget() throws Exception {
    write(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            outs = ["out"],
            cmd = "touch $@",
        )
        """);
  }

  @Before
  public void setUpWorkerProcessMetricsCollector() {
    WorkerProcessMetricsCollector.instance().setClock(new JavaClock());
  }

  @After
  public void resetProfilers() {
    MemoryProfiler.instance().stop();
  }

  @Test
  public void testActionsCreated() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getActionSummary().getActionsCreated()).isGreaterThan(0L);
  }

  @Test
  public void testActionsCreatedIsZeroOnSecondBuild() throws Exception {
    buildTarget("//foo:foo");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getActionSummary().getActionsCreated()).isEqualTo(0);
  }

  @Test
  public void testActionsExecuted() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getActionSummary().getActionsExecuted()).isGreaterThan(0L);
  }

  @Test
  public void testActionsExecutedIsZeroOnSecondBuild() throws Exception {
    buildTarget("//foo:foo");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getActionSummary().getActionsExecuted()).isEqualTo(0);
  }

  @Test
  public void testActionsCreatedForIndividualMnemonics() throws Exception {
    write(
        "bar/BUILD",
        """
        load(":bar.bzl", "bar")
        bar(name = "bar")
        """);
    write(
        "bar/bar.bzl",
        """
        def _impl(ctx):
            output1 = ctx.actions.declare_file(ctx.attr.name + ".out1")
            output2 = ctx.actions.declare_file(ctx.attr.name + ".out2")
            ctx.actions.write(output1, "foo")
            ctx.actions.write(output2, "bar")
            # Note that we created 2 actions, but pass along only one of their outputs.
            return [DefaultInfo(files = depset([output1]))]

        bar = rule(
            implementation = _impl,
        )
        """);
    buildTarget("//bar:bar");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    List<ActionData> actionData = buildMetrics.getActionSummary().getActionDataList();
    ImmutableList<ActionData> fileWriteActions =
        actionData.stream()
            .filter(a -> a.getMnemonic().equals("FileWrite"))
            .collect(toImmutableList());
    assertThat(fileWriteActions).hasSize(1);
    ActionData fileWriteAction = fileWriteActions.get(0);
    assertThat(fileWriteAction.getActionsCreated()).isEqualTo(2);
    assertThat(fileWriteAction.getActionsExecuted()).isEqualTo(1);

    long totalActionsCreated = actionData.stream().mapToLong(ActionData::getActionsCreated).sum();
    long totalActionsExecuted = actionData.stream().mapToLong(ActionData::getActionsExecuted).sum();
    assertThat(totalActionsCreated).isEqualTo(3);
    assertThat(totalActionsExecuted).isEqualTo(2);
    assertThat(totalActionsCreated).isEqualTo(buildMetrics.getActionSummary().getActionsCreated());
    assertThat(totalActionsExecuted)
        .isEqualTo(buildMetrics.getActionSummary().getActionsExecuted());
  }

  @Test
  public void testActionsCreatedForIndividualMnemonicsDoNotAccumulateAcrossBuilds()
      throws Exception {
    write(
        "bar/BUILD",
        """
        load(":bar.bzl", "bar")
        bar(name = "bar")
        """);
    write(
        "bar/bar.bzl",
        """
        def _impl(ctx):
            output1 = ctx.actions.declare_file(ctx.attr.name + ".out1")
            output2 = ctx.actions.declare_file(ctx.attr.name + ".out2")
            ctx.actions.write(output1, "foo")
            ctx.actions.write(output2, "bar")
            return [DefaultInfo(files = depset([output1, output2]))]

        bar = rule(
            implementation = _impl,
        )
        """);
    buildTarget("//bar:bar");

    // Building a different target must not report the first build's FileWrite actions, and the
    // per-mnemonic counts must add up to this build's total.
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    List<ActionData> actionData = buildMetrics.getActionSummary().getActionDataList();
    assertThat(actionData.stream().map(ActionData::getMnemonic).collect(toImmutableList()))
        .doesNotContain("FileWrite");
    ImmutableList<ActionData> genruleActions =
        actionData.stream()
            .filter(a -> a.getMnemonic().equals("Genrule"))
            .collect(toImmutableList());
    assertThat(genruleActions).hasSize(1);
    assertThat(genruleActions.get(0).getActionsCreated()).isEqualTo(1);
    assertThat(actionData.stream().mapToLong(ActionData::getActionsCreated).sum())
        .isEqualTo(buildMetrics.getActionSummary().getActionsCreated());

    // A null build creates and executes no actions, so no per-mnemonic data is reported.
    buildTarget("//foo:foo");
    buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getActionSummary().getActionsCreated()).isEqualTo(0);
    assertThat(buildMetrics.getActionSummary().getActionDataList()).isEmpty();
  }

  @Test
  public void testAspectActionsCreatedNotOverCountedForAlias() throws Exception {
    write(
        "pkg/BUILD",
        """
        load(":defs.bzl", "my_rule")
        my_rule(name = "foo", dep = "dep_alias_alias")
        alias(name = "dep_alias_alias", actual = ":dep_alias")
        alias(name = "dep_alias", actual = ":dep")
        my_rule(name = "dep")
        """);
    write(
        "pkg/defs.bzl",
        """
        def _aspect_impl(target, ctx):
            f = ctx.actions.declare_file(target.label.name + ".out")
            ctx.actions.run_shell(
                outputs = [f],
                command = "touch $@",
                mnemonic = "MyAspectAction",
            )
            return [OutputGroupInfo(my_out = depset([f]))]

        my_aspect = aspect(implementation = _aspect_impl)

        def _impl(ctx):
            pass

        my_rule = rule(
            implementation = _impl,
            attrs = {
                "dep": attr.label(aspects = [my_aspect]),
            },
        )
        """);
    buildTarget("//pkg:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    List<ActionData> actionData = buildMetrics.getActionSummary().getActionDataList();
    ImmutableList<ActionData> aspectActions =
        actionData.stream()
            .filter(a -> a.getMnemonic().equals("MyAspectAction"))
            .collect(toImmutableList());
    assertThat(aspectActions).hasSize(1);
    ActionData aspectAction = aspectActions.get(0);
    assertThat(aspectAction.getActionsCreated()).isEqualTo(1);
  }

  @Test
  public void buildGraphAndArtifactMetrics() throws Exception {
    write(
        "a/BUILD",
        "genrule(name = 'a', srcs = ['//b:b', '//b:c'], outs = ['a.out'], cmd = 'cat $(SRCS) >"
            + " $@')");
    write(
        "b/BUILD",
        "genrule(name = 'b', srcs = ['b.in', 'c.in'], outs = ['b.out'], cmd = 'cat $(SRCS) > $@')",
        "genrule(name = 'c', srcs = ['c.in', 'c2.in'], outs = ['c.out'], cmd = 'cat $(SRCS) >"
            + " $@')");
    write("b/b.in", "12345");
    write("b/c.in", "12");
    createSymlink("c.in", "b/c2.in");
    write(
        "e/BUILD",
        """
        alias(
            name = "facade",
            actual = ":e.out",
        )

        genrule(
            name = "e",
            srcs = ["e.in"],
            outs = ["e.out"],
            cmd = "cat $(SRCS) > $@",
        )
        """);
    write("e/e.in", "abc");

    // Do one build of a target in a standalone package. Gets us a baseline for analysis/execution.
    buildTarget("//e:facade");
    boolean skymeldWasInvolvedForBaselineBuild =
        getCommandEnvironment().withMergedAnalysisAndExecutionSourceOfTruth();
    BuildGraphMetrics buildGraphMetrics =
        buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics();
    int actionLookupValueCount = buildGraphMetrics.getActionLookupValueCount();
    // All these numbers should be big, but just want a basic check.
    assertThat(actionLookupValueCount).isGreaterThan(0);
    assertThat(buildGraphMetrics.getActionLookupValueCountNotIncludingAspects())
        .isEqualTo(actionLookupValueCount);
    int actionCount = buildGraphMetrics.getActionCount();
    assertThat(actionCount).isGreaterThan(0);
    assertThat(buildGraphMetrics.getActionCountNotIncludingAspects()).isEqualTo(actionCount);
    assertThat(buildGraphMetrics)
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                .setOutputFileConfiguredTargetCount(1)
                .setOtherConfiguredTargetCount(1)
                .build());
    int outputArtifactCount = buildGraphMetrics.getOutputArtifactCount();
    assertThat(outputArtifactCount).isGreaterThan(0);
    int graphSize = buildGraphMetrics.getPostInvocationSkyframeNodeCount();
    assertThat(graphSize).isGreaterThan(0);
    ArtifactMetrics artifactMetrics =
        buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics();
    assertThat(artifactMetrics.getSourceArtifactsRead().getSizeInBytes()).isGreaterThan(0L);
    assertThat(artifactMetrics.getOutputArtifactsSeen())
        .isEqualTo(ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(4L).setCount(3).build());
    assertThat(artifactMetrics.getOutputArtifactsFromActionCache().getCount()).isEqualTo(0);
    assertThat(artifactMetrics.getTopLevelArtifacts())
        .isEqualTo(ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(4L).setCount(1).build());
    // Adjust for the "alias", "input" and "output" configured targets, which won't be in play
    // later.
    actionLookupValueCount -= 3;

    // Now do a build of a target with non-trivial transitive deps, and verify the metrics. Blaze
    // won't redo analysis of dependencies or re-read their sources.
    buildTarget("//a");

    buildGraphMetrics = buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics();
    assertThat(buildGraphMetrics)
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                // Two dependencies and three source files for action lookup values.
                .setActionLookupValueCount(5 + actionLookupValueCount)
                .setActionCount(2 + actionCount)
                .setInputFileConfiguredTargetCount(4)
                .setOutputArtifactCount(2 + outputArtifactCount)
                .build());

    int newGraphSize = buildGraphMetrics.getPostInvocationSkyframeNodeCount();
    assertThat(newGraphSize).isGreaterThan(graphSize);

    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            ArtifactMetrics.newBuilder()
                // 2 distinct artifacts of 6 and 3 bytes, with a symlink to the 3-byte one.
                .setSourceArtifactsRead(
                    ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(12).setCount(3))
                // b outputs 9 bytes, c outputs 6, a outputs 15, 30 total.
                .setOutputArtifactsSeen(
                    ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(30).setCount(3).build())
                .setTopLevelArtifacts(
                    ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(15).setCount(1).build())
                .build());

    // Do a null build. No useful analysis stats.
    buildTarget("//a");
    if (skymeldWasInvolvedForBaselineBuild) {
      // The BuildDriverKey of //e:facade is gone.
      newGraphSize -= 1;
    }

    // For null build, we don't do any conflict checking. As the metrics are collected during the
    // traversal that's part of conflict checking, these analysis-related numbers are 0.
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                .setActionLookupValueCount(0)
                .setActionLookupValueCountNotIncludingAspects(0)
                .setActionCount(0)
                .setActionCountNotIncludingAspects(0)
                .setInputFileConfiguredTargetCount(0)
                .setOutputArtifactCount(0)
                .setPostInvocationSkyframeNodeCount(newGraphSize)
                .build());
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .isEqualTo(ArtifactMetrics.getDefaultInstance());

    // Change a BUILD file and rebuild: no source artifacts read, but analysis stats present.
    write(
        "a/BUILD",
        "genrule(name = 'a', srcs = ['//b:c', '//b:b'], outs = ['a.out'], cmd = 'cat $(SRCS) >"
            + " $@')");
    buildTarget("//a");

    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                .setActionLookupValueCount(5 + actionLookupValueCount)
                .setActionLookupValueCountNotIncludingAspects(5 + actionLookupValueCount)
                .setActionCount(2 + actionCount)
                .setActionCountNotIncludingAspects(2 + actionCount)
                .setInputFileConfiguredTargetCount(4)
                .setOutputArtifactCount(2 + outputArtifactCount)
                .setOtherConfiguredTargetCount(0)
                // ArtifactNestedSet node for stale nested set is still in graph, since it is
                // technically still valid (even though nobody wants that nested set anymore).
                .setPostInvocationSkyframeNodeCount(newGraphSize + 1)
                .build());
    ArtifactMetrics.FilesMetric singleFileMetric =
        ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(15L).setCount(1).build();
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .isEqualTo(
            ArtifactMetrics.newBuilder()
                .setOutputArtifactsSeen(singleFileMetric)
                .setTopLevelArtifacts(singleFileMetric)
                .build());

    // Change the BUILD file without changing the action, but don't do a full build.
    write(
        "a/BUILD",
        "# Comment.",
        "genrule(name = 'a', srcs = ['//b:c', '//b:b'], outs = ['a.out'], cmd = 'cat $(SRCS) >"
            + " $@')");
    addOptions("--nobuild"); // this disables skymeld, because there is no execution phase
    buildTarget("//a");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                .setActionLookupValueCount(5 + actionLookupValueCount)
                .setActionLookupValueCountNotIncludingAspects(5 + actionLookupValueCount)
                .setActionCount(2 + actionCount)
                .setActionCountNotIncludingAspects(2 + actionCount)
                .setInputFileConfiguredTargetCount(4)
                .setOutputArtifactCount(2 + outputArtifactCount)
                .setOtherConfiguredTargetCount(0)
                .setPostInvocationSkyframeNodeCount(newGraphSize + 1)
                .build());
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .isEqualTo(ArtifactMetrics.getDefaultInstance());

    // Null --nobuild.
    buildTarget("//a");
    if (skymeldWasInvolvedForBaselineBuild) {
      // When doing --nobuild, which doesn't trigger skymeld, no new BuildDriverKey entry is put in
      // the graph while the old one is deleted.
      newGraphSize -= 1;
    }

    // Stale action execution have been GC'ed.
    assertThat(
            buildMetricsEventListener
                .event
                .getBuildMetrics()
                .getBuildGraphMetrics()
                .getPostInvocationSkyframeNodeCount())
        .isEqualTo(newGraphSize - 1);

    // Do a null full build. Back to baseline.
    addOptions("--build");
    buildTarget("//a");
    if (skymeldWasInvolvedForBaselineBuild) {
      // Extra BuildDriverKey
      newGraphSize += 1;
    }

    // We now have three copies of the ArtifactNestedSetKey, since the re-analysis didn't re-use the
    // old nested set.
    assertThat(
            buildMetricsEventListener
                .event
                .getBuildMetrics()
                .getBuildGraphMetrics()
                .getPostInvocationSkyframeNodeCount())
        .isEqualTo(newGraphSize + 2);
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            ArtifactMetrics.newBuilder()
                .setOutputArtifactsSeen(singleFileMetric)
                .setOutputArtifactsFromActionCache(singleFileMetric)
                .setTopLevelArtifacts(singleFileMetric)
                .build());

    // Change a source file. It and its symlink are both re-read.
    write("b/c.in", "1234");
    buildTarget("//a");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            BuildGraphMetrics.newBuilder()
                // Analysis not re-triggered, even of the input file that was changed.
                .setInputFileConfiguredTargetCount(0)
                .setPostInvocationSkyframeNodeCount(newGraphSize + 2)
                .build());
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .comparingExpectedFieldsOnly()
        .isEqualTo(
            ArtifactMetrics.newBuilder()
                .setSourceArtifactsRead(
                    ArtifactMetrics.FilesMetric.newBuilder().setSizeInBytes(10).setCount(2))
                .setOutputArtifactsSeen(
                    ArtifactMetrics.FilesMetric.newBuilder()
                        .setSizeInBytes(42L)
                        .setCount(3)
                        .build())
                .setTopLevelArtifacts(
                    ArtifactMetrics.FilesMetric.newBuilder()
                        .setSizeInBytes(21L)
                        .setCount(1)
                        .build())
                .build());

    // Validate RuleClass Aspect and SkyFunction data is not reported by default
    BuildGraphMetrics bgm =
        buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics();
    assertThat(bgm.getRuleClassList()).isEmpty();
    assertThat(bgm.getAspectList()).isEmpty();

    // Enable skyframe metrics via flag and verify they're reported.
    addOptions("--experimental_record_skyframe_metrics=1");
    buildTarget("//a");
    bgm = buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics();

    List<RuleClassCount> ruleClasses = bgm.getRuleClassList();
    List<AspectCount> aspectCount = bgm.getAspectList();

    assertThat(ruleClasses.stream().map(RuleClassCount::getKey))
        .containsExactly("genrule", "constraint_setting", "constraint_value", "platform");
    assertThat(aspectCount).isEmpty();
  }

  @Test
  public void treeArtifactAndTopLevelMetrics() throws Exception {
    write(
        "foo/tree_artifact_rule.bzl",
        """
        def _tree_artifact_files_impl(ctx):
            directory = ctx.actions.declare_directory(ctx.attr.name + "_artifact")
            ctx.actions.run_shell(
                outputs = [directory],
                command = "cd %s && echo a > file1 && echo bcde > file2}" % (directory.path),
            )
            return [DefaultInfo(files = depset([directory]))]

        def _several_outputs_impl(ctx):
            file = ctx.actions.declare_file(ctx.attr.name + "_file")
            ctx.actions.write(output = file, content = "abc")
            return [
                DefaultInfo(files = depset([file])),
                OutputGroupInfo(dep_files = ctx.attr.dep[DefaultInfo].files),
            ]

        my_tree = rule(implementation = _tree_artifact_files_impl)
        my_rule = rule(
            implementation = _several_outputs_impl,
            attrs = {"dep": attr.label()},
        )
        """);
    write(
        "foo/BUILD",
        """
        load("//foo:tree_artifact_rule.bzl", "my_rule", "my_tree")

        my_tree(name = "tree")

        my_rule(
            name = "top",
            dep = ":tree",
        )
        """);
    // Null build to populate silly things like fake build-info artifact.
    buildTarget();
    addOptions("--output_groups=+dep_files");
    buildTarget("//foo:top");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getArtifactMetrics())
        .ignoringFieldAbsence()
        .isEqualTo(
            ArtifactMetrics.newBuilder()
                .setOutputArtifactsSeen(
                    ArtifactMetrics.FilesMetric.newBuilder()
                        .setSizeInBytes(10L)
                        .setCount(3)
                        .build())
                .setTopLevelArtifacts(
                    ArtifactMetrics.FilesMetric.newBuilder()
                        .setSizeInBytes(10L)
                        .setCount(3)
                        .build())
                .build());
  }

  @Test
  public void testTargetCounts() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfigured()).isGreaterThan(0L);
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfiguredNotIncludingAspects())
        .isGreaterThan(0L);
  }

  @Test
  public void testTargetsCountsAreZeroOnSecondBuild() throws Exception {
    buildTarget("//foo:foo");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTargetMetrics().getTargetsLoaded()).isEqualTo(0);
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfigured()).isEqualTo(0);
  }

  @Test
  public void aspectLoadedMetric() throws Exception {
    write(
        "foo/foo.bzl",
        """
        def _aspect_impl(target, ctx):
            outfile = ctx.actions.declare_file(ctx.rule.attr.name + "aspect.out")
            ctx.actions.run_shell(
                outputs = [outfile],
                command = 'echo "1" > ' + outfile.path,
            )
            return [OutputGroupInfo(files = [outfile])]

        def _impl(ctx):
            return []

        rule_aspect = aspect(implementation = _aspect_impl, attr_aspects = ["deps"])

        aspected = rule(
            implementation = _impl,
            attrs = {"deps": attr.label_list(aspects = [rule_aspect])},
        )
        """);
    write(
        "foo/BUILD",
        """
        load("//foo:foo.bzl", "aspected")

        aspected(
            name = "top",
            deps = [":dep"],
        )

        aspected(name = "dep")
        """);
    buildTarget("//foo:top");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    // 2 additional: aspect and workspace status action.
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfigured())
        .isEqualTo(2L + buildMetrics.getTargetMetrics().getTargetsConfiguredNotIncludingAspects());
    assertThat(buildMetrics.getActionSummary().getActionsCreated())
        .isEqualTo(2L + buildMetrics.getActionSummary().getActionsCreatedNotIncludingAspects());
    // Traversing the Skyframe graph doesn't hit the workspace status action.
    assertThat(buildMetrics.getBuildGraphMetrics().getActionLookupValueCount())
        .isEqualTo(
            1L
                + buildMetrics
                    .getBuildGraphMetrics()
                    .getActionLookupValueCountNotIncludingAspects());
    assertThat(buildMetrics.getBuildGraphMetrics().getActionCount())
        .isEqualTo(1L + buildMetrics.getBuildGraphMetrics().getActionCountNotIncludingAspects());

    // Analyzing a new target makes the aspect drop out of the target metric, but the build graph
    // metric still knows about it.
    write("bar/BUILD", "genrule(name = 'bar', outs = ['out'], cmd = 'touch $@')");
    buildTarget("//foo:top", "//bar:bar");
    buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfigured())
        .isEqualTo(buildMetrics.getTargetMetrics().getTargetsConfiguredNotIncludingAspects());
    assertThat(buildMetrics.getActionSummary().getActionsCreated())
        .isEqualTo(buildMetrics.getActionSummary().getActionsCreatedNotIncludingAspects());
    assertThat(buildMetrics.getBuildGraphMetrics().getActionLookupValueCount())
        .isEqualTo(
            1L
                + buildMetrics
                    .getBuildGraphMetrics()
                    .getActionLookupValueCountNotIncludingAspects());
    assertThat(buildMetrics.getBuildGraphMetrics().getActionCount())
        .isEqualTo(1L + buildMetrics.getBuildGraphMetrics().getActionCountNotIncludingAspects());
  }

  @Test
  public void testPackagesLoaded() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getPackageMetrics().getPackagesLoaded()).isGreaterThan(0L);
  }

  @Test
  public void testPackagesLoadedIsZeroOnSecondBuild() throws Exception {
    buildTarget("//foo:foo");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getPackageMetrics().getPackagesLoaded()).isEqualTo(0);
  }

  @Test
  public void testAnalysisTimeInMs() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTimingMetrics().getAnalysisPhaseTimeInMs()).isGreaterThan(0);
  }

  @Test
  public void testAnalysisTimeInMs_onAnalysisFailure() throws Exception {
    write(
        "analysis_failure/BUILD",
        """
        genrule(
            name = "fail",
            outs = ["out"],
            cmd = "touch $@",
            tools = [":nonexistent"],
        )
        """);

    assertThrows(BuildFailedException.class, () -> buildTarget("//analysis_failure:fail"));

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTimingMetrics().getAnalysisPhaseTimeInMs()).isGreaterThan(0L);
  }

  @Test
  public void testAnalysisTimeInMs_onExecutionFailure() throws Exception {
    write(
        "exec_failure/BUILD",
        """
        genrule(
            name = "fail",
            outs = ["out"],
            cmd = "false",
        )
        """);
    addOptions("--experimental_merged_skyframe_analysis_execution");

    assertThrows(BuildFailedException.class, () -> buildTarget("//exec_failure:fail"));

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTimingMetrics().getAnalysisPhaseTimeInMs()).isGreaterThan(0L);
    assertThat(buildMetrics.getTimingMetrics().getExecutionPhaseTimeInMs()).isGreaterThan(0L);
  }

  @Test
  public void testExecutionTimeInMs() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTimingMetrics().getExecutionPhaseTimeInMs()).isGreaterThan(0);
  }

  @Test
  public void testActionsExecutionStartTimeInMs() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    long actionsExecutionStartInMs = buildMetrics.getTimingMetrics().getActionsExecutionStartInMs();
    assertThat(actionsExecutionStartInMs).isGreaterThan(0);
    assertThat(actionsExecutionStartInMs)
        .isLessThan(buildMetrics.getTimingMetrics().getWallTimeInMs());
  }

  @Test
  public void testUsedHeapSizePostBuild() throws Exception {
    // TODO(bazel-team): Fix recording used heap size on Windows.
    Assume.assumeTrue(OS.getCurrent() != OS.WINDOWS);
    addOptions("--memory_profile=/dev/null");

    // The options from above do not get added to the initial command environment,
    // so it has to be recreated here.
    try (var alloc = TrackingAllocatorTestUtils.allocate(65_536)) {
      buildTarget("//foo:foo");
      BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
      assertThat(buildMetrics.getMemoryMetrics().getUsedHeapSizePostBuild()).isGreaterThan(0L);
      assertThat(buildMetrics.getMemoryMetrics().getUsedRustHeapSizePostBuild())
          .isAtLeast(alloc.size());
      assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcRustHeapSize())
          .isAtLeast(buildMetrics.getMemoryMetrics().getUsedRustHeapSizePostBuild());
    }
    // Note that we cannot test peak heap size here since the tiny builds that we do here don't
    // trigger a full GC.
  }

  @Test
  public void testUsedHeapSizePostBuildCollectionOffByDefault() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getMemoryMetrics().getUsedHeapSizePostBuild()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getUsedRustHeapSizePostBuild()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcHeapSize()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcRustHeapSize()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcTenuredSpaceHeapSize()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcHeapSizeDuringExecution()).isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcRustHeapSizeDuringExecution())
        .isEqualTo(0);
    assertThat(buildMetrics.getMemoryMetrics().getPeakPostGcTenuredSpaceHeapSizeDuringExecution())
        .isEqualTo(0);
  }

  @Test
  public void testWallTimePostBuild() throws Exception {
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getTimingMetrics().getWallTimeInMs()).isGreaterThan(0);
  }

  @Test
  public void cumulativeMetrics() throws Exception {
    // The instance ID is the server's UUID, stable for the server's lifetime, so every event
    // below reports the same value.
    String instanceId = getRuntime().getInstanceId().toString();
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics())
        .isEqualTo(
            CumulativeMetrics.newBuilder()
                .setNumAnalyses(1)
                .setNumBuilds(1)
                .setInstanceId(instanceId)
                .build());

    addOptions("--nobuild");
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics())
        .isEqualTo(
            CumulativeMetrics.newBuilder()
                .setNumAnalyses(2)
                .setNumBuilds(1)
                .setInstanceId(instanceId)
                .build());

    addOptions("--build", "--noanalyze");
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics())
        .isEqualTo(
            CumulativeMetrics.newBuilder()
                .setNumAnalyses(2)
                .setNumBuilds(1)
                .setInstanceId(instanceId)
                .build());

    write(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            srcs = ["//noexist"],
            outs = ["out"],
            cmd = "touch $@",
        )
        """);

    addOptions("--analyze");
    assertThrows(ViewCreationFailedException.class, () -> buildTarget("//foo:foo"));
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics())
        .isEqualTo(
            CumulativeMetrics.newBuilder()
                .setNumAnalyses(3)
                .setNumBuilds(1)
                .setInstanceId(instanceId)
                .build());

    write(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            outs = ["out"],
            cmd = "/bin/false",
        )
        """);

    assertThrows(BuildFailedException.class, () -> buildTarget("//foo:foo"));
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics())
        .isEqualTo(
            CumulativeMetrics.newBuilder()
                .setNumAnalyses(4)
                .setNumBuilds(2)
                .setInstanceId(instanceId)
                .build());
  }

  @Test
  public void instanceId_matchesServerInstanceIdAndChangesOnRestart() throws Exception {
    String firstInstanceId = getRuntime().getInstanceId().toString();
    buildTarget("//foo:foo");
    assertThat(reportedInstanceId()).isEqualTo(firstInstanceId);

    // Simulate a server restart: the new runtime mints a new instance ID.
    reinitializeAndPreserveOptions();
    writeTrivialFooTarget();
    buildTarget("//foo:foo");
    String secondInstanceId = getRuntime().getInstanceId().toString();
    assertThat(secondInstanceId).isNotEqualTo(firstInstanceId);
    assertThat(reportedInstanceId()).isEqualTo(secondInstanceId);
  }

  @Test
  public void analysisCacheDiscard_optionsChanged_reportsAllNamesWithoutValues() throws Exception {
    // The names must be complete even if the warning for the user is limited.
    addOptions("--max_config_changes_to_show=0", "--define=token=s3cr3t-old", "--copt=-O1");
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().hasAnalysisCacheDiscard())
        .isFalse();

    addOptions("--define=token=s3cr3t-new", "--copt=-O2", "--action_env=TOKEN=s3cr3t-env");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getAnalysisCacheDiscard())
        .isEqualTo(
            AnalysisCacheDiscard.newBuilder()
                .setReason(AnalysisCacheDiscard.Reason.OPTIONS_CHANGED)
                .addChangedOptions("action_env")
                .addChangedOptions("copt")
                .addChangedOptions("define")
                .build());
    assertThat(buildMetrics.toString()).doesNotContain("s3cr3t");

    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().hasAnalysisCacheDiscard())
        .isFalse();
  }

  @Test
  public void analysisCacheDiscard_starlarkOptionChanged_reportsLabel() throws Exception {
    write(
        "flag/defs.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
        )
        """);
    write(
        "flag/BUILD",
        """
        load(":defs.bzl", "string_flag")

        string_flag(
            name = "token",
            build_setting_default = "",
        )
        """);
    buildTarget("//foo:foo");
    runtimeWrapper.addStarlarkOption("//flag:token", "s3cr3t");
    buildTarget("//foo:foo");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getAnalysisCacheDiscard())
        .isEqualTo(
            AnalysisCacheDiscard.newBuilder()
                .setReason(AnalysisCacheDiscard.Reason.OPTIONS_CHANGED)
                .addChangedOptions("//flag:token")
                .build());
    assertThat(buildMetrics.toString()).doesNotContain("s3cr3t");
  }

  @Test
  public void analysisCacheDiscard_discardedByPreviousBuild() throws Exception {
    addOptions("--discard_analysis_cache");
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().hasAnalysisCacheDiscard())
        .isFalse();
    buildTarget("//foo:foo");
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getAnalysisCacheDiscard())
        .isEqualTo(
            AnalysisCacheDiscard.newBuilder()
                .setReason(AnalysisCacheDiscard.Reason.DISCARDED_BY_PREVIOUS_BUILD)
                .build());
  }

  private String reportedInstanceId() {
    return buildMetricsEventListener.event.getBuildMetrics().getCumulativeMetrics().getInstanceId();
  }

  @Test
  public void testActionData() throws Exception {
    write(
        "bar/BUILD",
        """
        genrule(
            name = "bar",
            srcs = [
                ":dep1",
                ":dep2",
            ],
            outs = ["out"],
            cmd = "touch $@",
        )

        genrule(
            name = "dep1",
            outs = ["out1"],
            cmd = "touch $@",
        )

        genrule(
            name = "dep2",
            outs = ["out2"],
            cmd = "touch $@",
        )
        """);
    buildTarget("//bar");
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    List<ActionData> actionDataList = buildMetrics.getActionSummary().getActionDataList();
    assertThat(actionDataList).hasSize(2);
    assertThat(actionDataList.get(0).getMnemonic()).isEqualTo("Genrule");
    assertThat(actionDataList.get(0).getActionsExecuted()).isEqualTo(3);

    assertThat(actionDataList.get(1).getMnemonic()).isEqualTo("DummyBuildInfoAction");
    assertThat(actionDataList.get(1).getActionsExecuted()).isEqualTo(1);

    for (ActionData actionData : actionDataList) {
      assertThat(actionData.getFirstStartedMs()).isAtMost(actionData.getLastEndedMs());
    }
  }

  @Test
  public void skymeldNullIncrementalBuild_buildGraphMetricsNotCollected() throws Exception {
    write(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            outs = ["out"],
            cmd = "touch $@",
        )

        genrule(
            name = "bar",
            outs = ["out2"],
            cmd = "touch $@",
        )
        """);
    addOptions("--experimental_merged_skyframe_analysis_execution");
    BuildGraphMetrics expected =
        BuildGraphMetrics.newBuilder()
            .setActionLookupValueCount(8)
            .setActionLookupValueCountNotIncludingAspects(8)
            .setActionCount(2)
            .setActionCountNotIncludingAspects(2)
            .setInputFileConfiguredTargetCount(1)
            .setOutputArtifactCount(2)
            .build();
    buildTarget("//foo:foo", "//foo:bar");

    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(expected);

    // Null build.
    buildTarget("//foo:foo", "//foo:bar");

    BuildGraphMetrics expectedNullBuild =
        BuildGraphMetrics.newBuilder()
            .setActionLookupValueCount(0)
            .setActionLookupValueCountNotIncludingAspects(0)
            .setActionCount(0)
            .setActionCountNotIncludingAspects(0)
            .setInputFileConfiguredTargetCount(0)
            .setOutputArtifactCount(0)
            .build();
    assertThat(buildMetricsEventListener.event.getBuildMetrics().getBuildGraphMetrics())
        .comparingExpectedFieldsOnly()
        .isEqualTo(expectedNullBuild);
  }

  @Test
  public void actionTemplateExpansion_notCountedInEvaluatedTargetOrActionCounts(
      @TestParameter boolean trackIncrementalState) throws Exception {
    Assume.assumeTrue(OS.getCurrent() != OS.WINDOWS);
    addOptions(
        "--experimental_allow_map_directory",
        "--experimental_merged_skyframe_analysis_execution",
        "--loading_phase_threads=2");
    if (!trackIncrementalState) {
      addOptions(
          "--notrack_incremental_state", "--discard_analysis_cache", "--nokeep_state_after_build");
    }
    write(
        "bar/bar.bzl",
        """
        def _map_impl(template_ctx, input_directories, output_directories, tools, **kwargs):
            for child in input_directories["seed"].children:
                out = template_ctx.declare_file(
                    child.basename + ".out",
                    directory = output_directories["mapped"],
                )
                args = template_ctx.args()
                args.add_all([out, child])
                template_ctx.run(
                    inputs = [child],
                    outputs = [out],
                    executable = tools["copy_tool"],
                    arguments = [args],
                )

        def _mapped_tree_impl(ctx):
            seed = ctx.actions.declare_directory(ctx.attr.name + "_seed")
            ctx.actions.run_shell(
                outputs = [seed],
                command = "echo 1 > %s/f1 && echo 2 > %s/f2" % (seed.path, seed.path),
            )
            mapped = ctx.actions.declare_directory(ctx.attr.name + "_mapped")
            ctx.actions.map_directory(
                implementation = _map_impl,
                input_directories = {"seed": seed},
                output_directories = {"mapped": mapped},
                tools = {"copy_tool": ctx.attr.copy_tool.files_to_run},
            )
            return [DefaultInfo(files = depset([mapped]))]

        mapped_tree = rule(
            implementation = _mapped_tree_impl,
            attrs = {
                "copy_tool": attr.label(cfg = "exec", executable = True),
            },
        )
        """);
    write(
        "bar/BUILD",
        """
        load(":bar.bzl", "mapped_tree")

        genrule(
            name = "copy_tool",
            outs = ["copy_tool.sh"],
            cmd = "echo '#!/bin/sh\\ncp $$2 $$1' > $@ && chmod +x $@",
            executable = True,
        )

        mapped_tree(
            name = "mapped",
            copy_tool = ":copy_tool",
        )
        """);

    Label fooLabel = Label.parseCanonicalUnchecked("//foo:foo");
    CountDownLatch mappedExpanded = new CountDownLatch(1);
    // Delay analyzing //foo:foo until //bar:mapped has executed its seed action, finished
    // evaluating ActionTemplateExpansionKey (including
    // ActionLookupValueProgressReceiver.evaluated),
    // and started requesting its expanded actions under Skymeld, ensuring
    // ActionTemplateExpansionKey is evaluated before AnalysisPhaseCompleteEvent fires.
    injectListenerAtStartOfNextBuild((key, type, order, context) -> {
      if (type == EventType.CREATE_IF_ABSENT
          && SkyFunctions.CONFIGURED_TARGET.equals(key.functionName())
          && key instanceof ConfiguredTargetKey ctKey
          && ctKey.getLabel().equals(fooLabel)) {
        assertThat(mappedExpanded.await(30, SECONDS)).isTrue();
      } else if (type == EventType.CREATE_IF_ABSENT
          && key instanceof ActionLookupData ald
          && SkyFunctions.ACTION_TEMPLATE_EXPANSION.equals(
              ald.getActionLookupKey().functionName())) {
        mappedExpanded.countDown();
      }
    });

    buildTarget("//bar:mapped", "//foo:foo");

    assertThat(mappedExpanded.getCount()).isEqualTo(0);
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    var skyframeBuildView = getSkyframeExecutor().getSkyframeBuildView();
    // ActionTemplateExpansionKey is evaluated during execution, not analysis; it must not increment
    // SkyframeBuildView's evaluated target or action counters (which feed target_metrics and
    // action_summary when execution overlaps analysis under Skymeld). The 10 configured objects are
    // the 9 ConfiguredTargetKeys plus WorkspaceStatusValue.BUILD_INFO_KEY (and the 5 created
    // actions are the 4 target actions plus DummyBuildInfoAction).
    assertThat(buildMetrics.getTargetMetrics().getTargetsConfigured()).isEqualTo(10);
    assertThat(buildMetrics.getActionSummary().getActionsCreated()).isEqualTo(5);
    if (trackIncrementalState) {
      // Without --discard_analysis_cache, post-analysis execution must not increment the counters
      // either (with --discard_analysis_cache, BUILD_INFO_KEY is dropped at analysis end and
      // re-evaluated during //foo:foo's execution).
      assertThat(skyframeBuildView.getEvaluatedCounts().total())
          .isEqualTo(buildMetrics.getTargetMetrics().getTargetsConfigured());
      assertThat(skyframeBuildView.getEvaluatedActionCounts().total())
          .isEqualTo(buildMetrics.getActionSummary().getActionsCreated());
    }
    // BuildGraphMetrics also excludes ActionTemplateExpansionKey in both the incremental top-down
    // traversal (which roots at top-level ConfiguredTargetKeys and omits BUILD_INFO_KEY) and the
    // non-incremental full-graph sweep (which includes BUILD_INFO_KEY).
    assertThat(buildMetrics.getBuildGraphMetrics().getActionLookupValueCount())
        .isEqualTo(trackIncrementalState ? 9 : 10);
    assertThat(buildMetrics.getBuildGraphMetrics().getActionCount())
        .isEqualTo(trackIncrementalState ? 4 : 5);
    ActionData expandedActionData =
        buildMetrics.getActionSummary().getActionDataList().stream()
            .filter(d -> d.getMnemonic().equals("ExpandedTemplateAction"))
            .findFirst()
            .orElseThrow();
    assertThat(expandedActionData.getActionsCreated()).isEqualTo(0);
    assertThat(expandedActionData.getActionsExecuted()).isEqualTo(2);
  }

  @Test
  public void testCreateWorkerPoolMetrics() {
    // Given a list of WorkerProcessMetric(s), it should correctly aggregate the counts and create
    // the WorkerPoolMetrics proto.
    ImmutableList<WorkerProcessMetrics> allProcessMetrics =
        ImmutableList.of(
            // Hash 100: alive_count = 3
            //           created_count = 1
            createWorkerProcessMetrics(
                /* workerIds= */ ImmutableList.of(1),
                /* hash= */ 100,
                Status.ALIVE,
                /* newlyCreated= */ true),
            createWorkerProcessMetrics(
                /* workerIds= */ ImmutableList.of(2, 3),
                /* hash= */ 100,
                Status.ALIVE,
                /* newlyCreated= */ false),
            // Hash 200: evicted_count = 3
            //           io_exception_destroyed_count = 2
            //           unknown_destroyed_count = 1
            //           destroyed_count = 6
            //           created_count = 3  (should still be counted even if they are killed).
            createWorkerProcessMetrics(
                /* workerIds= */ ImmutableList.of(1, 2, 3),
                /* hash= */ 200,
                Status.KILLED_DUE_TO_MEMORY_PRESSURE,
                /* newlyCreated= */ false),
            createWorkerProcessMetrics(
                /* workerIds= */ ImmutableList.of(1, 2),
                /* hash= */ 200,
                Status.KILLED_DUE_TO_IO_EXCEPTION,
                /* newlyCreated= */ true),
            createWorkerProcessMetrics(
                /* workerIds= */ ImmutableList.of(1),
                /* hash= */ 200,
                Status.KILLED_UNKNOWN,
                /* newlyCreated= */ true));
    assertThat(MetricsCollector.createWorkerPoolMetrics(allProcessMetrics).getWorkerPoolStatsList())
        .containsExactly(
            WorkerPoolStats.newBuilder()
                .setMnemonic(DUMMY_MNEMONIC)
                .setHash(100)
                .setCreatedCount(1)
                .setAliveCount(3)
                .build(),
            WorkerPoolStats.newBuilder()
                .setMnemonic(DUMMY_MNEMONIC)
                .setHash(200)
                .setEvictedCount(3)
                .setIoExceptionDestroyedCount(2)
                .setUnknownDestroyedCount(1)
                .setDestroyedCount(6)
                .setCreatedCount(3)
                .build());
  }

  private static final String DUMMY_MNEMONIC = "DUMMY_MNEMONIC";

  private WorkerProcessMetrics createWorkerProcessMetrics(
      ImmutableList<Integer> workerIds, int hash, Status status, boolean newlyCreated) {
    WorkerProcessStatus processStatus = new WorkerProcessStatus();
    processStatus.maybeUpdateStatus(status);
    WorkerProcessMetrics workerProcessMetrics =
        new WorkerProcessMetrics(
            workerIds,
            /* processId= */ 0,
            processStatus,
            "DUMMY_MNEMONIC",
            /* isMultiplex= */ workerIds.size() > 1,
            /* isSandbox= */ true,
            /* workerKeyHash= */ hash);
    if (!newlyCreated) {
      // Simulate that this process has been alive since before the command.
      workerProcessMetrics.onBeforeCommand();
    }
    return workerProcessMetrics;
  }

  @Test
  public void testRemoteAnalysisCacheStats_serializationExceptionCount() throws Exception {
    runtimeWrapper.newCommand();
    getCommandEnvironment()
        .getRemoteAnalysisCachingEventListener()
        .recordSerializationException(
            new SerializationException("test error"),
            new SkyKey() {
              @Override
              public SkyFunctionName functionName() {
                return SkyFunctionName.createHermetic("DUMMY_FUNCTION");
              }
            },
            ImmutableMap.of());

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getSerializationExceptionCount()).isEqualTo(1);
  }

  @Test
  public void testRemoteAnalysisCacheStats_latencyBySkyFunction() throws Exception {
    runtimeWrapper.newCommand();
    var listener = getCommandEnvironment().getRemoteAnalysisCachingEventListener();
    SkyKey key1 =
        new SkyKey() {
          @Override
          public SkyFunctionName functionName() {
            return SkyFunctionName.createHermetic("FUNCTION_A");
          }
        };
    SkyKey key2 =
        new SkyKey() {
          @Override
          public SkyFunctionName functionName() {
            return SkyFunctionName.createHermetic("FUNCTION_B");
          }
        };
    listener.recordRetrievalResult(new RetrievedValue(new SkyValue() {}), key1, 100L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), key2, 200L);

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getCacheHits()).isEqualTo(1);
    assertThat(stats.getCacheMisses()).isEqualTo(1);
    assertThat(stats.getLatencyBySkyfunctionList())
        .containsExactly(
            LatencyBySkyFunction.newBuilder()
                .setSkyfunction("FUNCTION_A")
                .setOutcome(LatencyBySkyFunction.Outcome.HIT)
                .setPhase(LatencyBySkyFunction.Phase.TOTAL)
                .setLatency(computeExpectedDistribution(100L))
                .build(),
            LatencyBySkyFunction.newBuilder()
                .setSkyfunction("FUNCTION_B")
                .setOutcome(LatencyBySkyFunction.Outcome.MISS)
                .setPhase(LatencyBySkyFunction.Phase.TOTAL)
                .setLatency(computeExpectedDistribution(200L))
                .build());
  }

  @Test
  public void testRemoteAnalysisCacheStats_latencyBySkyFunction_phases() throws Exception {
    runtimeWrapper.newCommand();
    var listener = getCommandEnvironment().getRemoteAnalysisCachingEventListener();
    SkyKey key1 =
        new SkyKey() {
          @Override
          public SkyFunctionName functionName() {
            return SkyFunctionName.createHermetic("FUNCTION_A");
          }
        };
    RetrievalContext context = new RetrievalContext();
    context.setStartTimestampNanos(System.nanoTime() - 1000_000L);
    context.recordPhaseDurationNanos(RetrievalPhase.INITIAL_QUERY, 200_000L);
    context.recordPhaseDurationNanos(RetrievalPhase.WAITING_FOR_CACHE_SERVICE_RESPONSE, 800_000L);

    listener.recordRetrievalResult(
        new RetrievedValue(new SkyValue() {}), key1, context.getPhaseDurationMicros());

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getCacheHits()).isEqualTo(1);
    assertThat(stats.getCacheMisses()).isEqualTo(0);
    assertThat(stats.getLatencyBySkyfunctionList())
        .containsAtLeast(
            LatencyBySkyFunction.newBuilder()
                .setSkyfunction("FUNCTION_A")
                .setOutcome(LatencyBySkyFunction.Outcome.HIT)
                .setPhase(LatencyBySkyFunction.Phase.INITIAL_QUERY)
                .setLatency(computeExpectedDistribution(200L))
                .build(),
            LatencyBySkyFunction.newBuilder()
                .setSkyfunction("FUNCTION_A")
                .setOutcome(LatencyBySkyFunction.Outcome.HIT)
                .setPhase(LatencyBySkyFunction.Phase.WAITING_FOR_CACHE_SERVICE_RESPONSE)
                .setLatency(computeExpectedDistribution(800L))
                .build());
  }

  private static Distribution computeExpectedDistribution(long... values) {
    DecimalBucketer bucketer = new DecimalBucketer();
    for (long value : values) {
      bucketer.add(value);
    }
    Distribution.Builder result = Distribution.newBuilder();
    for (var b : bucketer.getBuckets()) {
      result.addHistogramBucket(
          Distribution.HistogramBucket.newBuilder()
              .setMin(b.minInclusive())
              .setMax(b.maxExclusive())
              .setCount(b.count())
              .build());
    }
    return result.build();
  }

  @Test
  public void testRemoteAnalysisCacheStats_peers() throws Exception {
    runtimeWrapper.newCommand();
    getCommandEnvironment()
        .getRemoteAnalysisCachingEventListener()
        .recordPeers(
            ImmutableMap.of(
                new RemoteAnalysisCachingServicesSupplier.Peer(
                    "skycache.AnalysisCacheService", "test-user@wj/10.0.0.1:8080"),
                new AtomicLong(1)));

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getPeersList()).hasSize(1);
    assertThat(stats.getPeers(0).getServiceName()).isEqualTo("skycache.AnalysisCacheService");
    assertThat(stats.getPeers(0).getId()).isEqualTo("test-user@wj/10.0.0.1:8080");
    assertThat(stats.getPeers(0).getRequestCount()).isEqualTo(1);
  }

  @Test
  public void remoteAnalysisCacheStats_nodeVersion_unsetWhenInactive() throws Exception {
    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    assertThat(buildMetrics.getRemoteAnalysisCacheStatistics().hasNodeVersion()).isFalse();
  }

  @Test
  public void remoteAnalysisCacheStats_nodeVersion_populatedWhenActive() throws Exception {
    runtimeWrapper.newCommand();
    var version =
        new FrontierNodeVersion(
            "checksum",
            HashCode.fromString("0123456789abcdef0123456789abcdef"),
            new byte[] {1, 2, 3},
            IntVersion.of(9000),
            "distinguisher",
            /* useFakeStampData= */ true,
            Optional.empty());
    getCommandEnvironment().getRemoteAnalysisCachingEventListener().recordSkyValueVersion(version);

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.hasRemoteAnalysisCacheStatistics()).isTrue();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.hasNodeVersion()).isTrue();
    assertThat(stats.getNodeVersion())
        .isEqualTo(
            RemoteAnalysisCacheStatistics.NodeVersion.newBuilder()
                .setEvaluatingVersion(9000L)
                // SHA-256 of length-prefixed ("checksum", {1, 2, 3}).
                .setConfigurationHash(
                    "14b9089202021c2a94e356d091b7801ce728065113063c0c805b0289dc1293cc")
                .setBazelVersion("development version-0123456789abcdef0123456789abcdef")
                .setUseFakeStampData(true)
                .build());
  }

  @Test
  public void remoteAnalysisCacheStats_publishedOnOomWhenActive() throws Exception {
    runtimeWrapper.newCommand();
    var listener = getCommandEnvironment().getRemoteAnalysisCachingEventListener();
    SkyKey hitKey = () -> SkyFunctions.CONFIGURED_TARGET;
    SkyKey missKey = () -> SkyFunctions.PACKAGE;
    listener.recordRetrievalResult(new RetrievedValue(new SkyValue() {}), hitKey, 100L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), missKey, 200L);
    listener.setLiveServiceStatsSuppliers(
        () -> FingerprintValueStore.EMPTY_STATS,
        () ->
            new RemoteAnalysisCacheClient.Stats(
                /* bytesSent= */ 128L,
                /* bytesReceived= */ 512L,
                /* requestsSent= */ 3L,
                /* batches= */ 1L,
                /* latencyMicros= */ ImmutableList.of(),
                /* batchLatencyMicros= */ ImmutableList.of(),
                TopLevelTargetsMatchStatus.MATCH_STATUS_MATCH));
    injectOomOnActionLookup();

    assertThrows(OutOfMemoryError.class, () -> buildTarget("//foo:foo"));
    assertAndClearBugReporterStoredCrash(OutOfMemoryError.class);

    assertThat(buildMetricsEventListener.eventCount).isEqualTo(1);
    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(getCommandEnvironment().getBuildMetrics()).isEqualTo(buildMetrics);
    assertThat(buildMetrics.hasActionSummary()).isFalse();
    assertThat(buildMetrics.hasMemoryMetrics()).isFalse();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getCacheHits()).isEqualTo(1);
    assertThat(stats.getCacheMisses()).isEqualTo(1);
    assertThat(stats.getAnalysisCacheOps()).isEqualTo(3L);
    assertThat(stats.getMetadataLookupResult())
        .isEqualTo(TopLevelTargetsMatchStatus.MATCH_STATUS_MATCH);
  }

  @Test
  public void remoteAnalysisCacheStats_notPublishedOnOomWhenInactive() throws Exception {
    injectOomOnActionLookup();

    assertThrows(OutOfMemoryError.class, () -> buildTarget("//foo:foo"));
    assertAndClearBugReporterStoredCrash(OutOfMemoryError.class);

    assertThat(buildMetricsEventListener.eventCount).isEqualTo(0);
    assertThat(buildMetricsEventListener.event).isNull();
    assertThat(getCommandEnvironment().getBuildMetrics()).isNull();
  }

  private void injectOomOnActionLookup() {
    AtomicBoolean threwOom = new AtomicBoolean(false);
    getSkyframeExecutor()
        .getEvaluator()
        .injectGraphTransformerForTesting(
            NotifyingHelper.makeNotifyingTransformer((key, type, order, context) -> {
              if (key instanceof ActionLookupData
                  && key.valueIsShareable()
                  && !threwOom.getAndSet(true)) {
                throw new OutOfMemoryError();
              }
            }));
  }

  @Test
  public void measuresAnalysisHitsAndMissesDuringExecution() throws Exception {
    runtimeWrapper.newCommand();
    var listener = getCommandEnvironment().getRemoteAnalysisCachingEventListener();
    SkyKey analysisHitCt = configuredTargetKey("//a:analysis_hit");
    SkyKey analysisMissCt = configuredTargetKey("//a:analysis_miss");
    SkyKey analysisHitDuringExecution = configuredTargetKey("//a:exec_hit");
    SkyKey analysisMissDuringExecution = configuredTargetKey("//a:exec_miss");
    // Not an ActionLookupKey, so it never counts as analysis.
    SkyKey executionMiss = () -> SkyFunctions.ACTION_EXECUTION;

    // Lookups before ExecutionStartingEvent must not be attributed to the execution phase.
    listener.recordRetrievalResult(new RetrievedValue(new SkyValue() {}), analysisHitCt, 25L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), analysisMissCt, 30L);

    listener.onExecutionStarting(new ExecutionStartingEvent(ImmutableList.of()));

    listener.recordRetrievalResult(
        new RetrievedValue(new SkyValue() {}), analysisHitDuringExecution, 75L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), analysisMissDuringExecution, 100L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), executionMiss, 100L);

    buildTarget("//foo:foo");

    BuildMetrics buildMetrics = buildMetricsEventListener.event.getBuildMetrics();
    assertThat(buildMetrics.getBuildGraphMetrics().getAnalysisEvaluationsDuringExecutionList())
        .isEmpty();
    RemoteAnalysisCacheStatistics stats = buildMetrics.getRemoteAnalysisCacheStatistics();
    assertThat(stats.getAnalysisHitsDuringExecutionBySkyfunctionList())
        .containsExactly(Entry.newBuilder().setKey("CONFIGURED_TARGET").setValue(1).build());
    assertThat(stats.getAnalysisMissesDuringExecutionBySkyfunctionList())
        .containsExactly(Entry.newBuilder().setKey("CONFIGURED_TARGET").setValue(1).build());
  }

  private static SkyKey configuredTargetKey(String label) {
    return ConfiguredTargetKey.builder().setLabel(Label.parseCanonicalUnchecked(label)).build();
  }
}
