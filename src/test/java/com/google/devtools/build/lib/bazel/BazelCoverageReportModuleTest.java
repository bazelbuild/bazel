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

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.test.CoverageConfiguration.CoverageOptions;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportActionsWrapper;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportArtifacts;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.bazel.coverage.BazelCoverageReportModule;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileCompression;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileType;
import com.google.devtools.build.lib.buildeventstream.BuildToolLogs.LogFileEntry;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.skyframe.CoverageReportValue;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsProvider;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link BazelCoverageReportModule}. */
@RunWith(JUnit4.class)
public final class BazelCoverageReportModuleTest extends BuildViewTestCase {

  private static OptionsProvider createOptions(String... args) throws Exception {
    OptionsParser parser = OptionsParser.builder().optionsClasses(CoverageOptions.class).build();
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

  @Test
  public void buildComplete_withCoverageReportArtifacts_addsLocalFiles() throws Exception {
    ConfiguredTarget testTarget = setUpCoverageTarget();
    BazelCoverageReportModule module = new BazelCoverageReportModule();

    CoverageReportActionsWrapper wrapper = createWrapper(module, createOptions(), testTarget);
    assertThat(wrapper).isNotNull();

    BuildResult result = new BuildResult(/* startTimeMillis= */ 0);
    result.setCoverageReportArtifacts(
        new CoverageReportArtifacts(
            wrapper.getBaselineReportArtifact(), wrapper.getCoverageReportArtifact()));
    module.buildComplete(result);

    assertThat(result.getBuildToolLogCollection().getLocalFiles())
        .containsExactly(
            new LogFileEntry(
                "coverage_report.lcov",
                new LocalFile(
                    wrapper.getCoverageReportArtifact().getPath(),
                    LocalFileType.LOG,
                    LocalFileCompression.NONE,
                    /* artifactMetadata= */ null)),
            new LogFileEntry(
                "baseline_report.lcov",
                new LocalFile(
                    wrapper.getBaselineReportArtifact().getPath(),
                    LocalFileType.LOG,
                    LocalFileCompression.NONE,
                    /* artifactMetadata= */ null)));
  }

  @Test
  public void buildComplete_withoutCoverageReportArtifacts_addsNoLocalFiles() throws Exception {
    BazelCoverageReportModule module = new BazelCoverageReportModule();
    assertThat(module.getCoverageReportFactory(createOptions("--combined_report=none"))).isNull();

    BuildResult result = new BuildResult(/* startTimeMillis= */ 0);
    module.buildComplete(result);
    assertThat(result.getBuildToolLogCollection().getLocalFiles()).isEmpty();
  }

  @Test
  public void nativeCombinedReportFactoryAvailable() throws Exception {
    BazelCoverageReportModule module = new BazelCoverageReportModule();
    assertThat(module.getCoverageReportFactory(createOptions("--combined_report=llvm")))
        .isNotNull();
  }
}
