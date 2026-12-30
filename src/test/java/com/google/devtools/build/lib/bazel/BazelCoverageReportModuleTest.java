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

package com.google.devtools.build.lib.bazel;

import static com.google.common.truth.Truth.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportActionsWrapper;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportArtifacts;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.bazel.coverage.BazelCoverageReportModule;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileCompression;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileType;
import com.google.devtools.build.lib.buildeventstream.BuildToolLogs.LogFileEntry;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.skyframe.CoverageReportValue;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.skyframe.MemoizingEvaluator;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsProvider;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link BazelCoverageReportModule}. */
@RunWith(JUnit4.class)
public final class BazelCoverageReportModuleTest extends BuildViewTestCase {

  private static OptionsProvider createOptions(String... args) throws Exception {
    OptionsParser parser =
        OptionsParser.builder().optionsClasses(BazelCoverageReportModule.Options.class).build();
    parser.parse(args);
    return parser;
  }

  private ConfiguredTarget setUpCoverageTarget() throws Exception {
    useConfiguration("--collect_code_coverage");
    scratch.file(
        "pkg/test.bzl",
        """
        def _my_test_impl(ctx):
            script = ctx.actions.declare_file(ctx.attr.name + ".sh")
            ctx.actions.write(script, "#!/bin/bash\\nexit 0\\n", is_executable = True)
            return [DefaultInfo(executable = script)]

        my_test = rule(
            implementation = _my_test_impl,
            test = True,
        )
        """);
    scratch.file(
        "pkg/BUILD",
        """
        load(":test.bzl", "my_test")

        my_test(name = "t")
        """);
    return getConfiguredTarget("//pkg:t");
  }

  private CoverageReportActionsWrapper createWrapper(
      BazelCoverageReportModule module, OptionsProvider options, ConfiguredTarget testTarget)
      throws Exception {
    return module
        .getCoverageReportFactory(options)
        .createCoverageReportActionsWrapper(
            reporter,
            directories,
            ImmutableList.of(testTarget),
            ImmutableList.of(testTarget),
            view.getArtifactFactory(),
            actionKeyContext,
            CoverageReportValue.COVERAGE_REPORT_KEY);
  }

  /** Ends a build in which only the actions of the given reports succeeded. */
  private static ImmutableList<LogFileEntry> buildComplete(
      BazelCoverageReportModule module, CoverageReportActionsWrapper wrapper, Artifact... built)
      throws Exception {
    MemoizingEvaluator evaluator = mock(MemoizingEvaluator.class);
    for (Artifact report : built) {
      when(evaluator.getExistingValue(Artifact.key(report))).thenReturn(mock(SkyValue.class));
    }
    SkyframeExecutor skyframeExecutor = mock(SkyframeExecutor.class);
    when(skyframeExecutor.getEvaluator()).thenReturn(evaluator);
    CommandEnvironment env = mock(CommandEnvironment.class);
    when(env.getSkyframeExecutor()).thenReturn(skyframeExecutor);
    BuildResult result = new BuildResult(/* startTimeMillis= */ 0);
    result.setCoverageReportArtifacts(
        new CoverageReportArtifacts(
            wrapper.getBaselineReportArtifact(), wrapper.getCoverageReportArtifact()));

    module.beforeCommand(env);
    module.buildComplete(result);
    module.afterCommand();

    return ImmutableList.copyOf(result.getBuildToolLogCollection().getLocalFiles());
  }

  private static LogFileEntry logFileEntry(String name, Artifact report) {
    return new LogFileEntry(
        name,
        new LocalFile(
            report.getPath(),
            LocalFileType.LOG,
            LocalFileCompression.NONE,
            /* artifactMetadata= */ null));
  }

  @Test
  public void buildComplete_withCoverageReportArtifacts_addsLocalFiles() throws Exception {
    ConfiguredTarget testTarget = setUpCoverageTarget();
    BazelCoverageReportModule module = new BazelCoverageReportModule();
    CoverageReportActionsWrapper wrapper = createWrapper(module, createOptions(), testTarget);
    Artifact coverageReport = wrapper.getCoverageReportArtifact();
    Artifact baselineReport = wrapper.getBaselineReportArtifact();

    assertThat(buildComplete(module, wrapper, coverageReport, baselineReport))
        .containsExactly(
            logFileEntry("coverage_report.lcov", coverageReport),
            logFileEntry("baseline_report.lcov", baselineReport));
  }

  @Test
  public void buildComplete_reportNotBuilt_addsNoLocalFile() throws Exception {
    ConfiguredTarget testTarget = setUpCoverageTarget();
    BazelCoverageReportModule module = new BazelCoverageReportModule();
    CoverageReportActionsWrapper wrapper = createWrapper(module, createOptions(), testTarget);
    Artifact baselineReport = wrapper.getBaselineReportArtifact();

    assertThat(buildComplete(module, wrapper, baselineReport))
        .containsExactly(logFileEntry("baseline_report.lcov", baselineReport));
  }

  @Test
  public void buildComplete_withoutCoverageReportArtifacts_addsNoLocalFiles() throws Exception {
    BazelCoverageReportModule module = new BazelCoverageReportModule();
    assertThat(module.getCoverageReportFactory(createOptions("--combined_report=none"))).isNull();

    BuildResult result = new BuildResult(/* startTimeMillis= */ 0);
    module.buildComplete(result);
    assertThat(result.getBuildToolLogCollection().getLocalFiles()).isEmpty();
  }
}
