// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.coverage;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportArtifacts;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.common.options.EnumConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsProvider;
import javax.annotation.Nullable;

/** Adds support for coverage report generation. */
public class BazelCoverageReportModule extends BlazeModule {

  /** Options that affect coverage report generation. */
  @OptionsClass
  public abstract static class Options extends OptionsBase {

    @Option(
        name = "combined_report",
        converter = ReportTypeConverter.class,
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.UNKNOWN},
        defaultValue = "lcov",
        help =
            "Specifies desired cumulative coverage report type. At this point only LCOV "
                + "is supported.")
    public abstract ReportType getCombinedReport();
  }

  /** Possible values for the --combined_report option. */
  public enum ReportType {
    NONE,
    LCOV,
  }

  /** Converter for the --combined_report option. */
  public static class ReportTypeConverter extends EnumConverter<ReportType> {
    public ReportTypeConverter() {
      super(ReportType.class, "combined coverage report type");
    }
  }

  @Nullable private SkyframeExecutor skyframeExecutor;

  @Override
  public ImmutableList<Class<? extends OptionsBase>> getCommandOptions(String commandName) {
    return commandName.equals("build") ? ImmutableList.of(Options.class) : ImmutableList.of();
  }

  @Override
  public void beforeCommand(CommandEnvironment env) {
    skyframeExecutor = env.getSkyframeExecutor();
  }

  @Override
  public void buildComplete(BuildResult result) {
    CoverageReportArtifacts artifacts = result.getCoverageReportArtifacts();
    if (artifacts == null) {
      return;
    }
    addReportIfBuilt(result, "coverage_report.lcov", artifacts.coverageReport());
    addReportIfBuilt(result, "baseline_report.lcov", artifacts.baselineReport());
  }

  /**
   * Adds the report to the build tool logs if this build has it.
   *
   * <p>If a test or its coverage couldn't be built, the action that merges them doesn't run. Its
   * output is then missing or left over from an earlier build.
   */
  private void addReportIfBuilt(BuildResult result, String name, Artifact report) {
    SkyValue reportValue;
    try {
      // The evaluator is fetched only now because a command can replace it before it builds.
      reportValue = skyframeExecutor.getEvaluator().getExistingValue(Artifact.key(report));
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      return;
    }
    if (reportValue != null) {
      result.getBuildToolLogCollection().addLocalFile(name, report.getPath());
    }
  }

  @Override
  public void afterCommand() {
    skyframeExecutor = null;
  }

  @Override
  @Nullable
  public CoverageReportActionFactory getCoverageReportFactory(OptionsProvider commandOptions) {
    Options options = commandOptions.getOptions(Options.class);
    if (options == null || options.getCombinedReport() == ReportType.NONE) {
      return null;
    }
    Preconditions.checkArgument(options.getCombinedReport() == ReportType.LCOV);
    return (eventHandler,
        directories,
        configuredTargets,
        targetsToTest,
        artifactFactory,
        actionKeyContext,
        actionLookupKey) ->
        new CoverageReportActionBuilder()
            .createCoverageActionsWrapper(
                eventHandler,
                directories,
                configuredTargets,
                targetsToTest,
                artifactFactory,
                actionKeyContext,
                actionLookupKey,
                new BazelCoverageHelper(),
                /* htmlReport= */ null);
  }

  private static class BazelCoverageHelper implements CoverageReportActionBuilder.CoverageHelper {
    @Override
    public ImmutableList<String> getArgs(CoverageArgs args, Artifact lcovOutput) {
      ImmutableList.Builder<String> argsBuilder =
          ImmutableList.<String>builder()
              .add(
                  args.reportGenerator().getExecutable().getExecPathString(),
                  // A file that contains all the exec paths to the coverage artifacts
                  "--reports_file=" + args.lcovArtifact().getExecPathString(),
                  "--output_file=" + lcovOutput.getExecPathString());
      return argsBuilder.build();
    }

    @Override
    public String getLocationMessage(CoverageArgs args, Artifact lcovOutput) {
      return "LCOV coverage report is located at "
          + lcovOutput.getPath().getPathString()
          + "\n and execpath is "
          + lcovOutput.getExecPathString();
    }
  }
}
