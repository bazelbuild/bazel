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

package com.google.devtools.build.lib.analysis.test;

import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptionConverters.LabelConverter;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.Fragment;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.config.RequiresOptions;
import com.google.devtools.build.lib.analysis.starlark.annotations.StarlarkConfigurationField;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.ThreadSafety.Immutable;
import com.google.devtools.build.lib.starlarkbuildapi.test.CoverageConfigurationApi;
import com.google.devtools.common.options.EnumConverter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsClass;
import javax.annotation.Nullable;

/** The coverage configuration fragment. */
@Immutable
@RequiresOptions(options = {CoreOptions.class, CoverageConfiguration.CoverageOptions.class})
public class CoverageConfiguration extends Fragment implements CoverageConfigurationApi {

  /** Format of the combined coverage report. */
  public enum ReportType {
    NONE,
    LCOV,
    LLVM,
  }

  public static class ReportTypeConverter extends EnumConverter<ReportType> {
    public ReportTypeConverter() {
      super(ReportType.class, "combined coverage report type");
    }
  }

  /** Command-line options. */
  @OptionsClass
  public abstract static class CoverageOptions extends FragmentOptions {

    @Option(
        name = "combined_report",
        converter = ReportTypeConverter.class,
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.AFFECTS_OUTPUTS, OptionEffectTag.LOADING_AND_ANALYSIS},
        defaultValue = "lcov",
        help = "Specifies the combined coverage report format: none, lcov, or llvm.")
    public abstract ReportType getCombinedReport();

    public abstract void setCombinedReport(ReportType value);

    @Override
    public CoverageOptions getNormalized() {
      // Disabling the combined report does not change how individual LCOV tests are built.
      if (getCombinedReport() != ReportType.NONE) {
        return this;
      }
      CoverageOptions normalized = (CoverageOptions) clone();
      normalized.setCombinedReport(ReportType.LCOV);
      return normalized;
    }

    @Option(
        name = "coverage_output_generator",
        converter = LabelConverter.class,
        defaultValue = "@bazel_tools//tools/test:lcov_merger",
        documentationCategory = OptionDocumentationCategory.TOOLCHAIN,
        effectTags = {
          OptionEffectTag.CHANGES_INPUTS,
          OptionEffectTag.AFFECTS_OUTPUTS,
          OptionEffectTag.LOADING_AND_ANALYSIS
        },
        help =
            """
            Location of the binary that is used to postprocess raw coverage reports. This must
            be a binary target. Defaults to `@bazel_tools//tools/test:lcov_merger`.
            """)
    public abstract Label getCoverageOutputGenerator();

    @Option(
        name = "coverage_report_generator",
        converter = LabelConverter.class,
        defaultValue = "@bazel_tools//tools/test:coverage_report_generator",
        documentationCategory = OptionDocumentationCategory.TOOLCHAIN,
        effectTags = {
          OptionEffectTag.CHANGES_INPUTS,
          OptionEffectTag.AFFECTS_OUTPUTS,
          OptionEffectTag.LOADING_AND_ANALYSIS
        },
        help =
            """
            Location of the binary that is used to generate coverage reports. This must
            be a binary target. Defaults to `@bazel_tools//tools/test:coverage_report_generator`.
            """)
    public abstract Label getCoverageReportGenerator();
  }

  private final CoverageOptions coverageOptions;

  public CoverageConfiguration(BuildOptions buildOptions) {
    if (!buildOptions.get(CoreOptions.class).getCollectCodeCoverage()) {
      this.coverageOptions = null;
      return;
    }
    this.coverageOptions = buildOptions.get(CoverageOptions.class);
  }

  /** Returns whether code coverage is collected in this configuration. */
  public boolean isCodeCoverageEnabled() {
    return coverageOptions != null;
  }

  public boolean isLlvmCoverageEnabled() {
    return coverageOptions != null && coverageOptions.getCombinedReport() == ReportType.LLVM;
  }

  @Override
  @StarlarkConfigurationField(
      name = "output_generator",
      doc = "Label for the coverage output generator.")
  @Nullable
  public Label outputGenerator() {
    if (coverageOptions == null) {
      return null;
    }
    return coverageOptions.getCoverageOutputGenerator();
  }

  @Nullable
  public Label reportGenerator() {
    if (coverageOptions == null) {
      return null;
    }
    return isLlvmCoverageEnabled()
        ? Label.parseCanonicalUnchecked("@bazel_tools//tools/test:llvm_coverage_report_generator")
        : coverageOptions.getCoverageReportGenerator();
  }
}
