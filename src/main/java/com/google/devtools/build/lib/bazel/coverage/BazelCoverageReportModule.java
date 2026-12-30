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

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.test.CoverageConfiguration.CoverageOptions;
import com.google.devtools.build.lib.analysis.test.CoverageConfiguration.ReportType;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory.CoverageReportArtifacts;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.common.options.OptionsProvider;
import javax.annotation.Nullable;

/** Adds support for coverage report generation. */
public class BazelCoverageReportModule extends BlazeModule {

  @Override
  public void buildComplete(BuildResult result) {
    CoverageReportArtifacts artifacts = result.getCoverageReportArtifacts();
    if (artifacts == null) {
      return;
    }
    String format = artifacts.nativeProfile() == null ? "lcov" : "json";
    result
        .getBuildToolLogCollection()
        .addLocalFile("coverage_report." + format, artifacts.coverageReport().getPath())
        .addLocalFile("baseline_report." + format, artifacts.baselineReport().getPath());
    if (artifacts.nativeProfile() != null) {
      result
          .getBuildToolLogCollection()
          .addLocalFile("coverage_report.profdata", artifacts.nativeProfile().getPath());
    }
  }

  @Override
  @Nullable
  public CoverageReportActionFactory getCoverageReportFactory(OptionsProvider commandOptions) {
    CoverageOptions options = commandOptions.getOptions(CoverageOptions.class);
    if (options == null || options.getCombinedReport() == ReportType.NONE) {
      return null;
    }
    if (options.getCombinedReport() == ReportType.LLVM) {
      return (eventHandler,
          directories,
          configuredTargets,
          targetsToTest,
          artifactFactory,
          actionKeyContext,
          actionLookupKey) ->
          new CoverageReportActionBuilder()
              .createLlvmCoverageActionsWrapper(
                  eventHandler,
                  directories,
                  configuredTargets,
                  targetsToTest,
                  artifactFactory,
                  actionKeyContext,
                  actionLookupKey);
    }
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
