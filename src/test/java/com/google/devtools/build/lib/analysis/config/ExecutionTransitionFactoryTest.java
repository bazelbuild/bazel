// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis.config;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.config.StarlarkExecTransitionLoader.StarlarkExecTransitionLoadingException;
import com.google.devtools.build.lib.analysis.config.transitions.PatchTransition;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.packages.AttributeTransitionData;
import com.google.devtools.build.lib.server.FailureDetails.BuildConfiguration;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.StarlarkLoading;
import com.google.devtools.build.lib.testutil.FakeAttributeMapper;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import com.google.testing.junit.testparameterinjector.TestParameters;
import java.util.Map;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link ExecutionTransitionFactory}. */
@RunWith(TestParameterInjector.class)
public class ExecutionTransitionFactoryTest extends BuildViewTestCase {
  private static final Label EXECUTION_PLATFORM = Label.parseCanonicalUnchecked("//platform:exec");

  private PatchTransition getExecTransition(Label execPlatform) throws Exception {
    return getExecTransition(execPlatform, targetConfig.getOptions());
  }

  private PatchTransition getExecTransition(Label execPlatform, BuildOptions options)
      throws Exception {
    return ExecutionTransitionFactory.createFactory()
        .create(
            AttributeTransitionData.builder()
                .attributes(FakeAttributeMapper.empty())
                .analysisData(getSkyframeExecutor().getStarlarkExecTransition(options, reporter))
                .executionPlatform(execPlatform)
                .build());
  }

  @Test
  public void executionTransition_cached() throws Exception {
    PatchTransition transition = getExecTransition(EXECUTION_PLATFORM);
    assertThat(getExecTransition(EXECUTION_PLATFORM)).isSameInstanceAs(transition);
  }

  @Test
  public void executionTransition_cacheDistinguishesScopeDetails() throws Exception {
    scratch.file(
        "test/flags.bzl",
        """
        string_flag = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = True),
            attrs = {"scope": attr.string()},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":flags.bzl", "string_flag")
        string_flag(name = "flag", build_setting_default = "default", scope = "universal")
        """);
    useConfiguration("--experimental_exclude_starlark_flags_from_exec_config=true");
    BuildOptions withoutFlag = targetConfig.getOptions();
    Label flag = Label.parseCanonicalUnchecked("//test:flag");
    BuildOptions withFlag = withoutFlag.toBuilder().addStarlarkOption(flag, "custom").build();

    PatchTransition withoutFlagTransition = getExecTransition(EXECUTION_PLATFORM, withoutFlag);
    PatchTransition withFlagTransition = getExecTransition(EXECUTION_PLATFORM, withFlag);
    assertThat(withFlagTransition).isNotSameInstanceAs(withoutFlagTransition);
    assertThat(getExecTransition(EXECUTION_PLATFORM, withFlag))
        .isSameInstanceAs(withFlagTransition);
    assertThat(
            withFlagTransition
                .patch(
                    new BuildOptionsView(withFlag, withFlagTransition.requiresOptionFragments()),
                    reporter)
                .getStarlarkOptions())
        .containsEntry(flag, "custom");

    // Editing the definition must also replace the cached transition, even with identical options.
    scratch.overwriteFile(
        "test/BUILD",
        """
        load(":flags.bzl", "string_flag")
        string_flag(name = "flag", build_setting_default = "default", scope = "target")
        """);
    invalidatePackages(/* alsoConfigs= */ false);
    PatchTransition updatedTransition = getExecTransition(EXECUTION_PLATFORM, withFlag);
    assertThat(updatedTransition).isNotSameInstanceAs(withFlagTransition);
    assertThat(
            updatedTransition
                .patch(
                    new BuildOptionsView(withFlag, updatedTransition.requiresOptionFragments()),
                    reporter)
                .getStarlarkOptions())
        .doesNotContainKey(flag);
  }

  @Test
  public void executionTransition() throws Exception {
    PatchTransition transition = getExecTransition(EXECUTION_PLATFORM);
    assertThat(transition).isNotNull();

    // Apply the transition.
    BuildOptions options =
        BuildOptions.of(
            targetConfig.getOptions().getFragmentClasses(), "--platforms=//platform:target");

    BuildOptions result =
        transition.patch(
            new BuildOptionsView(options, transition.requiresOptionFragments()),
            new StoredEventHandler());
    assertThat(result).isNotNull();
    assertThat(result).isNotSameInstanceAs(options);

    assertThat(result.get(CoreOptions.class).getIsExec()).isTrue();
    assertThat(result.get(PlatformOptions.class).getPlatforms())
        .containsExactly(EXECUTION_PLATFORM);
  }

  @Test
  public void executionTransition_noExecPlatform() throws Exception {
    // No execution platform available.
    PatchTransition transition = getExecTransition(null);
    assertThat(transition).isNotNull();

    // Apply the transition.
    BuildOptions options =
        BuildOptions.of(
            targetConfig.getOptions().getFragmentClasses(), "--platforms=//platform:target");

    BuildOptions result =
        transition.patch(
            new BuildOptionsView(options, transition.requiresOptionFragments()),
            new StoredEventHandler());
    assertThat(result).isNotNull();
    assertThat(result).isEqualTo(options);
  }

  @Test
  public void executionTransitionOutputPathDistinguisher() throws Exception {
    PatchTransition transition = getExecTransition(EXECUTION_PLATFORM);
    assertThat(transition).isNotNull();

    // Apply the transition.
    BuildOptions options =
        BuildOptions.of(
            targetConfig.getOptions().getFragmentClasses(), "--platforms=//platform:target");

    BuildOptions result =
        transition.patch(
            new BuildOptionsView(options, transition.requiresOptionFragments()),
            new StoredEventHandler());

    assertThat(result.get(CoreOptions.class).getPlatformSuffix()).isEqualTo("exec");
  }

  @Test
  @TestParameters({
    "{cmdLineRef: 'gibberish', expectedError: 'Doesn''t match expected form"
        + " //pkg:file.bzl%%symbol'}",
    "{cmdLineRef: '//test:defs.bzl', expectedError: 'Doesn''t match expected form"
        + " //pkg:file.bzl%%symbol'}",
    "{cmdLineRef: '//test:defs.bzl%', expectedError: 'Doesn''t match expected form"
        + " //pkg:file.bzl%%symbol'}",
    "{cmdLineRef: '//test:defs.bzl%symbol_doesnt_exist', expectedError: 'symbol_doesnt_exist not"
        + " found in //test:defs.bzl'}",
    "{cmdLineRef: '//test:file_doesnt_exist.bzl%symbol', expectedError:"
        + " '''//test:file_doesnt_exist.bzl'': no such file'}",
    "{cmdLineRef: '//test:defs.bzl%not_a_transition', expectedError: 'not_a_transition is not a"
        + " Starlark transition.'}"
  })
  public void starlarkExecFlagBadReferences(String cmdLineRef, String expectedError)
      throws Exception {
    scratch.file("test/defs.bzl", "not_a_transition = 4");
    scratch.file("test/BUILD");

    InvalidConfigurationException e =
        assertThrows(
            InvalidConfigurationException.class,
            () -> useConfiguration("--experimental_exec_config=" + cmdLineRef));
    assertThat(e).hasMessageThat().contains(expectedError);
    assertThat(e.getDetailedExitCode().getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(e.getDetailedExitCode().getFailureDetail().getBuildConfiguration().getCode())
        .isEqualTo(BuildConfiguration.Code.INVALID_CONFIGURATION);
  }

  @Test
  public void starlarkExecTransitionLoadingException_preservesOnlyInfrastructureDetailedExitCode() {
    DetailedExitCode infraExitCode =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("io error")
                .setStarlarkLoading(
                    StarlarkLoading.newBuilder().setCode(StarlarkLoading.Code.IO_ERROR))
                .build());
    DetailedExitCode userExitCode =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("compile error")
                .setStarlarkLoading(
                    StarlarkLoading.newBuilder().setCode(StarlarkLoading.Code.COMPILE_ERROR))
                .build());

    StarlarkExecTransitionLoadingException fromInfra =
        new StarlarkExecTransitionLoadingException(
            new InvalidConfigurationException(infraExitCode, new Exception("io error")));
    assertThat(fromInfra.getDetailedExitCode()).isEqualTo(infraExitCode);
    assertThat(fromInfra.getInfrastructureDetailedExitCode()).isEqualTo(infraExitCode);

    StarlarkExecTransitionLoadingException fromUser =
        new StarlarkExecTransitionLoadingException(
            new InvalidConfigurationException(userExitCode, new Exception("compile error")));
    assertThat(fromUser.getDetailedExitCode()).isEqualTo(userExitCode);
    assertThat(fromUser.getInfrastructureDetailedExitCode()).isNull();

    StarlarkExecTransitionLoadingException fromPlain =
        new StarlarkExecTransitionLoadingException(new IllegalStateException("plain"));
    assertThat(fromPlain.getDetailedExitCode()).isNull();
    assertThat(fromPlain.getInfrastructureDetailedExitCode()).isNull();

    StarlarkExecTransitionLoadingException fromMessage =
        new StarlarkExecTransitionLoadingException("bad transition");
    assertThat(fromMessage.getDetailedExitCode()).isNull();
    assertThat(fromMessage.getInfrastructureDetailedExitCode()).isNull();

    StarlarkExecTransitionLoadingException fromContext =
        new StarlarkExecTransitionLoadingException("flag", "//bad:ref", "missing");
    assertThat(fromContext.getDetailedExitCode()).isNull();
    assertThat(fromContext.getInfrastructureDetailedExitCode()).isNull();
  }

  /** Checks all incompatible options propagate to the exec configuration. */
  @Test
  public void incompatibleOptionsPreservedInExec() throws Exception {
    BuildOptions defaultOptions =
        BuildOptions.getDefaultBuildOptionsForFragments(
            targetConfig.getOptions().getFragmentClasses());
    ImmutableMap<String, OptionInfo> optionInfoMap = OptionInfo.buildMapFrom(defaultOptions);

    // Find all options with the INCOMPATIBLE_CHANGE metadata tag or start with "--incompatible_".
    ImmutableMap<String, OptionInfo> incompatibleOptions =
        optionInfoMap.entrySet().stream()
            .filter(
                o ->
                    o.getKey().startsWith("incompatible_")
                        || o.getValue().hasOptionMetadataTag(OptionMetadataTag.INCOMPATIBLE_CHANGE))
            .filter(o -> o.getValue().getDefinition().getType().isAssignableFrom(boolean.class))
            .filter(o -> !o.getValue().getDefinition().isDeprecated())
            // TODO: b/328442047 - Remove this when the flag is removed.
            .filter(
                // Skipping this explicitly because it is a no-op but can't be removed yet.
                o -> !o.getKey().equals("incompatible_enable_android_toolchain_resolution"))
            .collect(toImmutableMap(Map.Entry::getKey, Map.Entry::getValue));

    // Verify all "--incompatible_*" options also have the INCOMPATIBLE_CHANGE metadata tag.
    ImmutableList<String> missingMetadataTagOptions =
        incompatibleOptions.values().stream()
            .filter(o -> !o.hasOptionMetadataTag(OptionMetadataTag.INCOMPATIBLE_CHANGE))
            .map(o -> "--" + o.getDefinition().getOptionName())
            .collect(toImmutableList());
    assertThat(missingMetadataTagOptions).isEmpty();

    // Flip all incompatible (boolean) options to their non-default value.
    BuildOptions flipped = defaultOptions.clone(); // To be flipped by below logic.
    for (OptionInfo option : incompatibleOptions.values()) {
      FragmentOptions fragment = flipped.get(option.getOptionClass());
      boolean value = option.getDefinition().getBooleanValue(fragment);
      option.getDefinition().setValue(fragment, !value);
    }

    // Fix the details of the exec transition so that the check passes.
    flipped
        .get(CoreOptions.class)
        .setStarlarkExecConfig(
            targetConfig.getOptions().get(CoreOptions.class).getStarlarkExecConfig());

    PatchTransition execTransition = getExecTransition(EXECUTION_PLATFORM);
    BuildOptions execOptions =
        execTransition.patch(
            new BuildOptionsView(flipped, execTransition.requiresOptionFragments()),
            new StoredEventHandler());

    // Find which incompatible options are different in the exec config (shouldn't be any).
    ImmutableList.Builder<ChangedFlag> unpreservedOptions = new ImmutableList.Builder<>();
    for (OptionInfo incompatibleOption : incompatibleOptions.values()) {
      Class<? extends FragmentOptions> optionClass = incompatibleOption.getOptionClass();
      boolean execValue =
          incompatibleOption.getDefinition().getBooleanValue(execOptions.get(optionClass));
      boolean flippedValue =
          incompatibleOption.getDefinition().getBooleanValue(flipped.get(optionClass));
      if (execValue != flippedValue) {
        unpreservedOptions.add(
            new ChangedFlag(
                incompatibleOption.getOptionClass().getName(),
                incompatibleOption.getDefinition().getOptionName(),
                flippedValue,
                execValue));
      }
    }

    assertThat(unpreservedOptions.build()).isEmpty();
  }

  /** Store details of flags that have changed values unexpectedly. */
  private record ChangedFlag(
      String fragment, String flag, Object expectedValue, Object foundValue) {}

  /** Checks all experimental options propagate to the exec configuration. */
  @Test
  public void experimentalOptionsPreservedInExec() throws Exception {
    BuildOptions defaultOptions =
        BuildOptions.getDefaultBuildOptionsForFragments(
            targetConfig.getOptions().getFragmentClasses());
    ImmutableMap<String, OptionInfo> optionInfoMap = OptionInfo.buildMapFrom(defaultOptions);

    // Find all options with the EXPERIMENTAL metadata tag or that start with "--experimental_".
    ImmutableMap<String, OptionInfo> experimentalOptions =
        optionInfoMap.entrySet().stream()
            .filter(
                o ->
                    o.getKey().startsWith("experimental_")
                        || o.getValue().hasOptionMetadataTag(OptionMetadataTag.EXPERIMENTAL))
            .filter(o -> o.getValue().getDefinition().getType().isAssignableFrom(boolean.class))
            .filter(o -> !o.getValue().getDefinition().isDeprecated())
            // Skipping this explicitly as propagating it causes a cycle when compiling
            // the optimizer itself.
            .filter(o -> !o.getKey().equals("experimental_local_java_optimizations"))
            // A rare (only?) case of a flag named "--experimental_..." that isn't
            // actually experimental.
            .filter(o -> !o.getKey().equals("experimental_deps_ok"))
            .filter(o -> !o.getKey().equals("allow_analysis_failures"))
            .collect(toImmutableMap(Map.Entry::getKey, Map.Entry::getValue));

    // Verify all "--experimental_*" options also have the EXPERIMENTAL metadata tag.
    ImmutableList<String> missingMetadataTagOptions =
        experimentalOptions.values().stream()
            .filter(o -> !o.hasOptionMetadataTag(OptionMetadataTag.EXPERIMENTAL))
            .map(o -> "--" + o.getDefinition().getOptionName())
            .collect(toImmutableList());
    assertThat(missingMetadataTagOptions).isEmpty();

    // Flip all experimental (boolean) options to their non-default value.
    BuildOptions flipped = defaultOptions.clone(); // To be flipped by below logic.
    for (OptionInfo option : experimentalOptions.values()) {
      FragmentOptions fragment = flipped.get(option.getOptionClass());
      boolean value = option.getDefinition().getBooleanValue(fragment);
      option.getDefinition().setValue(fragment, !value);
    }

    // Fix the details of the exec transition so that the check passes.
    flipped
        .get(CoreOptions.class)
        .setStarlarkExecConfig(
            targetConfig.getOptions().get(CoreOptions.class).getStarlarkExecConfig());

    PatchTransition execTransition = getExecTransition(EXECUTION_PLATFORM);
    BuildOptions execOptions =
        execTransition.patch(
            new BuildOptionsView(flipped, execTransition.requiresOptionFragments()),
            new StoredEventHandler());

    // Find which experimental options are different in the exec config (shouldn't be any).
    ImmutableList.Builder<ChangedFlag> unpreservedOptions = new ImmutableList.Builder<>();
    for (OptionInfo experimentalOption : experimentalOptions.values()) {
      Class<? extends FragmentOptions> optionClass = experimentalOption.getOptionClass();
      boolean execValue =
          experimentalOption.getDefinition().getBooleanValue(execOptions.get(optionClass));
      boolean flippedValue =
          experimentalOption.getDefinition().getBooleanValue(flipped.get(optionClass));
      if (execValue != flippedValue) {
        unpreservedOptions.add(
            new ChangedFlag(
                experimentalOption.getOptionClass().getName(),
                experimentalOption.getDefinition().getOptionName(),
                flippedValue,
                execValue));
      }
    }

    assertThat(unpreservedOptions.build()).isEmpty();
  }

  /**
   * Analysis tests only expect failures of the target under test, so tools built for the
   * execution platform don't need a separate configuration per expect_failure analysis test.
   */
  @Test
  public void allowAnalysisFailuresResetInExec() throws Exception {
    PatchTransition transition = getExecTransition(EXECUTION_PLATFORM);
    BuildOptions options =
        BuildOptions.of(
            targetConfig.getOptions().getFragmentClasses(),
            "--allow_analysis_failures",
            "--platforms=//platform:target");
    options
        .get(CoreOptions.class)
        .setStarlarkExecConfig(
            targetConfig.getOptions().get(CoreOptions.class).getStarlarkExecConfig());

    BuildOptions result =
        transition.patch(
            new BuildOptionsView(options, transition.requiresOptionFragments()),
            new StoredEventHandler());

    assertThat(result.get(CoreOptions.class).getAllowAnalysisFailures()).isFalse();
  }

  @Test
  public void platformInOutputPathWorksInExecMode() throws Exception {
    scratch.file(
        "platforms/BUILD",
        """
        platform(name = "mock_platform")
        """);
    scratch.file(
        "test/lib.bzl",
        """
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {
                "exec_deps": attr.label_list(cfg = "exec"),
            },
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":lib.bzl", "my_rule")
        my_rule(
            name = "parent",
            exec_deps = [":child"]
        )
        my_rule(name = "child")
        """);

    useConfiguration(
        "--extra_execution_platforms=//platforms:mock_platform",
        "--override_platform_cpu_name=//platforms:mock_platform=mock_platform_path_string");
    BuildConfigurationValue execConfig =
        getConfiguration(
            getDirectPrerequisite(getConfiguredTarget("//test:parent"), "//test:child"));

    assertThat(execConfig.isExecConfiguration()).isTrue();
    assertThat(execConfig.getOutputDirectoryName()).isEqualTo("mock_platform_path_string-opt-exec");
  }
}
