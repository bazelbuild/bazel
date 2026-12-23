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

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.configuredtargets.AbstractConfiguredTarget;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.packages.AspectDescriptor;
import com.google.devtools.build.lib.packages.AspectParameters;
import com.google.devtools.build.lib.packages.Info;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.Provider;
import com.google.devtools.build.lib.packages.StarlarkAspectClass;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.commands.BuildCommand;
import com.google.devtools.build.lib.runtime.commands.CanonicalizeCommand;
import com.google.devtools.build.lib.runtime.commands.InfoCommand;
import com.google.devtools.build.lib.server.FailureDetails.Analysis;
import com.google.devtools.build.lib.server.FailureDetails.BuildConfiguration;
import com.google.devtools.build.lib.server.FailureDetails.Command;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import com.google.devtools.build.lib.server.FailureDetails.StarlarkLoading;
import com.google.devtools.build.lib.skyframe.AspectCreationException;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.BzlLoadValue;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.ConfiguredValueCreationException;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.skyframe.util.SkyframeExecutorTestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileAccessException;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.IntVersion;
import com.google.devtools.build.skyframe.NodeEntry;
import com.google.devtools.build.skyframe.NodeEntry.DependencyState;
import com.google.devtools.build.skyframe.QueryableGraph.Reason;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.io.InputStream;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;

/**
 * Integration tests verifying that environmental I/O failures during package and Starlark loading
 * preserve their infrastructure exit code and failure detail under {@code --keep_going} and {@code
 * --nokeep_going}, in both Skymeld and non-Skymeld builds.
 */
@RunWith(TestParameterInjector.class)
public final class KeepGoingInfrastructureFailureTest extends BuildIntegrationTestCase {

  private static final String SIMPLE_ASPECT_BZL =
      """
      def _impl(target, ctx):
          return []

      my_aspect = aspect(implementation = _impl)
      """;

  private static final String SIMPLE_EXEC_TRANSITION_BZL =
      """
      def _impl(settings, attr):
          return {"//command_line_option:is exec configuration": True}

      my_transition = transition(
          implementation = _impl,
          inputs = [],
          outputs = ["//command_line_option:is exec configuration"],
      )
      """;

  @Override
  protected boolean realFileSystem() {
    return true;
  }

  @Override
  protected FileSystem createFileSystem() {
    return new StubbableUnixFileSystem();
  }

  private StubbableUnixFileSystem getStubbableFileSystem() {
    return (StubbableUnixFileSystem) getFileSystem();
  }

  private BlazeCommandDispatcher dispatcher;

  @Override
  protected void setupOptions() throws Exception {
    super.setupOptions();
    getRuntime()
        .overrideCommands(
            ImmutableList.of(new BuildCommand(), new CanonicalizeCommand(), new InfoCommand()));
    dispatcher = new BlazeCommandDispatcher(getRuntime());
  }

  private BlazeCommandResult runCommand(String command, String... commandArgs) throws Exception {
    ImmutableList<String> args =
        ImmutableList.<String>builder()
            .add(command)
            .addAll(runtimeWrapper.getOptions())
            .add(commandArgs)
            .build();
    return dispatcher.exec(args, /* clientDescription= */ "test", outErr);
  }

  private BlazeCommandResult runBuildCommand(String... targets) throws Exception {
    return runCommand("build", targets);
  }

  private BlazeCommandResult runInfoCommand(String... keys) throws Exception {
    return runCommand("info", keys);
  }

  private BlazeCommandResult runCanonicalizeFlagsCommand(
      OutErr commandOutErr, String... flagsToCanonicalize) throws Exception {
    ImmutableList<String> args =
        ImmutableList.<String>builder()
            .add("canonicalize-flags")
            .addAll(runtimeWrapper.getOptions())
            .add("--for_command=build")
            .add("--")
            .add(flagsToCanonicalize)
            .build();
    return dispatcher.exec(args, /* clientDescription= */ "test", commandOutErr);
  }

  private void configureSkymeld(boolean skymeld) {
    addOptions(
        skymeld
            ? "--experimental_merged_skyframe_analysis_execution"
            : "--noexperimental_merged_skyframe_analysis_execution");
  }

  private void assertOtherIoException(DetailedExitCode exitCode) {
    assertThat(exitCode).isNotNull();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(exitCode.getFailureDetail().getPackageLoading().getCode())
        .isEqualTo(PackageLoading.Code.OTHER_IO_EXCEPTION);
    assertThat(exitCode.getFailureDetail().getMessage()).contains("Input/output error");
  }

  private void assertStarlarkLoadingIoError(DetailedExitCode exitCode) {
    assertThat(exitCode).isNotNull();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(exitCode.getFailureDetail().getStarlarkLoading().getCode())
        .isEqualTo(StarlarkLoading.Code.IO_ERROR);
    assertThat(exitCode.getFailureDetail().getMessage()).contains("Input/output error");
  }

  private void assertInvalidConfiguration(DetailedExitCode exitCode) {
    assertThat(exitCode).isNotNull();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getBuildConfiguration().getCode())
        .isEqualTo(BuildConfiguration.Code.INVALID_CONFIGURATION);
  }

  @Test
  public void depBuildFileIoException_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path depBuild = write("dep/BUILD", "filegroup(name = 'dep')");
    write("a/BUILD", "filegroup(name = 'a', srcs = ['//dep:dep'])");
    write("good/BUILD", "genrule(name = 'good', outs = ['good.out'], cmd = 'touch $@')");
    getStubbableFileSystem().stubInputStreamError(depBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a", "//good:good"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
    assertThat(getOnlyElement(getArtifacts("//good:good")).getPath().exists()).isTrue();
  }

  @Test
  public void depStarlarkIoException_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path depBzl = write("dep/defs.bzl", "X = 1");
    write("dep/BUILD", "load(':defs.bzl', 'X')", "filegroup(name = 'dep')");
    write("a/BUILD", "filegroup(name = 'a', srcs = ['//dep:dep'])");
    getStubbableFileSystem().stubInputStreamError(depBzl, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
  }

  @Test
  public void topLevelTargetIoException_keepGoing_preservesOtherIoExceptionOverUserError(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path badBuild = write("bad/BUILD", "filegroup(name = 'bad')");
    write("good/BUILD", "genrule(name = 'good', outs = ['good.out'], cmd = 'touch $@')");
    getStubbableFileSystem().stubInputStreamError(badBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(
            BuildFailedException.class,
            () -> buildTarget("//missing:target", "//bad:bad", "//good:good"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
    assertThat(getOnlyElement(getArtifacts("//good:good")).getPath().exists()).isTrue();
  }

  @Test
  public void analysisInfraFailureAndExecutionUserFailure_keepGoing_preservesInfraFailure(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path depBuild = write("dep/BUILD", "filegroup(name = 'dep')");
    write("a/BUILD", "filegroup(name = 'a', srcs = ['//dep:dep'])");
    write("fail_exec/BUILD", "genrule(name = 'fail', outs = ['fail.out'], cmd = 'exit 1')");
    getStubbableFileSystem().stubInputStreamError(depBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a", "//fail_exec:fail"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
  }

  @Test
  public void depBuildFileIoException_noKeepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going");
    Path depBuild = write("dep/BUILD", "filegroup(name = 'dep')");
    write("a/BUILD", "filegroup(name = 'a', srcs = ['//dep:dep'])");
    getStubbableFileSystem().stubInputStreamError(depBuild, new IOException("Input/output error"));

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void userAnalysisFailure_noKeepGoing_keepsParsingFailureExitCode(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going");
    write("a/BUILD", "filegroup(name = 'a', srcs = ['//missing:missing'])");

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertThat(commandResult.getDetailedExitCode().getExitCode())
        .isEqualTo(ExitCode.PARSING_FAILURE);
  }

  @Test
  public void selectConditionBuildFileIoException_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path cfgBuild = write("cfg/BUILD", "config_setting(name = 'c', define_values = {'k': 'v'})");
    write(
        "a/BUILD",
        "filegroup(name = 'a', srcs = select({'//missing:c': [], '//cfg:c': [],"
            + " '//conditions:default': []}))");
    getStubbableFileSystem().stubInputStreamError(cfgBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
  }

  @Test
  public void selectConditionBuildFileIoException_noKeepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going");
    Path cfgBuild = write("cfg/BUILD", "config_setting(name = 'c', define_values = {'k': 'v'})");
    write(
        "a/BUILD",
        "filegroup(name = 'a', srcs = select({'//cfg:c': [], '//conditions:default': []}))");
    getStubbableFileSystem().stubInputStreamError(cfgBuild, new IOException("Input/output error"));

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void selectConditionMissingPackage_noKeepGoing_keepsConfiguredValueCreationFailed(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going");
    write(
        "a/BUILD",
        "filegroup(name = 'a', srcs = select({'//missing:c': [], '//conditions:default': []}))");

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.PARSING_FAILURE);
    assertThat(exitCode.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED);
    assertThat(exitCode.getFailureDetail().getMessage())
        .contains("errors encountered resolving select() keys for //a:a");
  }

  @Test
  public void selectConditionOnRuleTransitionTarget_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going");
    Path cfgBuild = write("cfg/BUILD", "config_setting(name = 'c', define_values = {'k': 'v'})");
    write(
        "a/defs.bzl",
        """
        def _transition_impl(settings, attr):
            return {}

        _noop_transition = transition(
            implementation = _transition_impl,
            inputs = [],
            outputs = [],
        )

        def _rule_impl(ctx):
            return []

        my_rule = rule(
            implementation = _rule_impl,
            cfg = _noop_transition,
            attrs = {"deps": attr.label_list()},
        )
        """);
    write(
        "a/BUILD",
        """
        load(":defs.bzl", "my_rule")

        my_rule(
            name = "a",
            deps = select({
                "//cfg:c": [],
                "//conditions:default": [],
            }),
        )
        """);
    getStubbableFileSystem().stubInputStreamError(cfgBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
  }

  @Test
  public void topLevelAspectPackageBuildStatIoException_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going", "--aspects=//asp:defs.bzl%my_aspect");
    Path aspBuild = write("asp/BUILD");
    write("asp/defs.bzl", SIMPLE_ASPECT_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubStatError(aspBuild, new IOException("Input/output error"));

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a"));

    assertOtherIoException(thrown.getDetailedExitCode());
    assertOtherIoException(getResult().getDetailedExitCode());
  }

  @Test
  public void topLevelAspectPackageBuildStatIoException_noKeepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going", "--aspects=//asp:defs.bzl%my_aspect");
    Path aspBuild = write("asp/BUILD");
    write("asp/defs.bzl", SIMPLE_ASPECT_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubStatError(aspBuild, new IOException("Input/output error"));

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void topLevelAspectStarlarkIoException_keepGoing_preservesStarlarkLoadingIoError(
      @TestParameter boolean skymeld, @TestParameter boolean statError) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--keep_going", "--aspects=//asp:defs.bzl%my_aspect");
    write("asp/BUILD");
    Path aspBzl = write("asp/defs.bzl", SIMPLE_ASPECT_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    if (statError) {
      getStubbableFileSystem().stubStatError(aspBzl, new IOException("Input/output error"));
    } else {
      getStubbableFileSystem().stubInputStreamError(aspBzl, new IOException("Input/output error"));
    }

    BuildFailedException thrown =
        assertThrows(BuildFailedException.class, () -> buildTarget("//a:a"));

    assertStarlarkLoadingIoError(thrown.getDetailedExitCode());
    assertStarlarkLoadingIoError(getResult().getDetailedExitCode());
  }

  @Test
  public void topLevelAspectStarlarkIoException_noKeepGoing_preservesStarlarkLoadingIoError(
      @TestParameter boolean skymeld, @TestParameter boolean statError) throws Exception {
    configureSkymeld(skymeld);
    addOptions("--nokeep_going", "--aspects=//asp:defs.bzl%my_aspect");
    write("asp/BUILD");
    Path aspBzl = write("asp/defs.bzl", SIMPLE_ASPECT_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    if (statError) {
      getStubbableFileSystem().stubStatError(aspBzl, new IOException("Input/output error"));
    } else {
      getStubbableFileSystem().stubInputStreamError(aspBzl, new IOException("Input/output error"));
    }

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertStarlarkLoadingIoError(commandResult.getDetailedExitCode());
  }

  @Test
  public void execConfigBzlReadIoError_preservesStarlarkLoadingIoError(
      @TestParameter boolean keepGoing, @TestParameter boolean skymeld) throws Exception {
    configureSkymeld(skymeld);
    addOptions(
        keepGoing ? "--keep_going" : "--nokeep_going",
        "--experimental_exec_config=//exec:defs.bzl%my_transition");
    write("exec/BUILD");
    Path execBzl = write("exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubInputStreamError(execBzl, new IOException("Input/output error"));

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertStarlarkLoadingIoError(result.getDetailedExitCode());
  }

  @Test
  public void execConfigTransitiveBzlReadIoError_preservesStarlarkLoadingIoError(
      @TestParameter boolean keepGoing) throws Exception {
    addOptions(
        keepGoing ? "--keep_going" : "--nokeep_going",
        "--experimental_exec_config=//exec:defs.bzl%my_transition");
    write("exec/BUILD");
    Path helperBzl = write("exec/helper.bzl", "IS_EXEC = True");
    write(
        "exec/defs.bzl",
        """
        load(":helper.bzl", "IS_EXEC")

        def _impl(settings, attr):
            return {"//command_line_option:is exec configuration": IS_EXEC}

        my_transition = transition(
            implementation = _impl,
            inputs = [],
            outputs = ["//command_line_option:is exec configuration"],
        )
        """);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubInputStreamError(helperBzl, new IOException("Input/output error"));

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertStarlarkLoadingIoError(result.getDetailedExitCode());
  }

  @Test
  public void execConfigBzlStatIoError_preservesStarlarkLoadingIoError(
      @TestParameter boolean keepGoing) throws Exception {
    addOptions(
        keepGoing ? "--keep_going" : "--nokeep_going",
        "--experimental_exec_config=//exec:defs.bzl%my_transition");
    write("exec/BUILD");
    Path execBzl = write("exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubStatError(execBzl, new IOException("Input/output error"));

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertStarlarkLoadingIoError(result.getDetailedExitCode());
  }

  @Test
  public void execConfigPackageBuildStatIoError_preservesOtherIoException(
      @TestParameter boolean keepGoing) throws Exception {
    addOptions(
        keepGoing ? "--keep_going" : "--nokeep_going",
        "--experimental_exec_config=//exec:defs.bzl%my_transition");
    Path execBuild = write("exec/BUILD");
    write("exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubStatError(execBuild, new IOException("Input/output error"));

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertOtherIoException(result.getDetailedExitCode());
  }

  @Test
  public void execConfigBzlPermissionDenied_remainsInvalidConfiguration() throws Exception {
    addOptions("--experimental_exec_config=//exec:defs.bzl%my_transition");
    write("exec/BUILD");
    Path execBzl = write("exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem()
        .stubInputStreamError(
            execBzl, new FileAccessException("exec/defs.bzl (Permission denied)"));

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertInvalidConfiguration(result.getDetailedExitCode());
  }

  @Test
  public void execConfigMissingBzl_remainsInvalidConfiguration() throws Exception {
    addOptions("--experimental_exec_config=//exec:missing.bzl%my_transition");
    write("exec/BUILD");
    write("a/BUILD", "filegroup(name = 'a')");

    BlazeCommandResult result = runBuildCommand("//a:a");

    assertInvalidConfiguration(result.getDetailedExitCode());
  }

  @Test
  public void infoWithExecConfigBzlReadIoError_preservesStarlarkLoadingIoError() throws Exception {
    addOptions("--experimental_exec_config=//exec:defs.bzl%my_transition");
    write("exec/BUILD");
    Path execBzl = write("exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    getStubbableFileSystem().stubInputStreamError(execBzl, new IOException("Input/output error"));

    BlazeCommandResult result = runInfoCommand(getRuntime().getProductName() + "-bin");

    assertStarlarkLoadingIoError(result.getDetailedExitCode());
  }

  @Test
  public void infoWithExecConfigMissingBzl_remainsInvalidConfiguration() throws Exception {
    addOptions("--experimental_exec_config=//exec:missing.bzl%my_transition");
    write("exec/BUILD");

    BlazeCommandResult result = runInfoCommand(getRuntime().getProductName() + "-bin");

    assertInvalidConfiguration(result.getDetailedExitCode());
  }

  @Test
  public void dependencyResolverExecConfigBzlReadIoError_preservesStarlarkLoadingIoError()
      throws Exception {
    write("bad_exec/BUILD");
    Path badExecBzl = write("bad_exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    ConfiguredTargetKey ctKey =
        createConfiguredTargetKeyWithExecConfig("//bad_exec:defs.bzl%my_transition");
    getStubbableFileSystem()
        .stubInputStreamError(badExecBzl, new IOException("Input/output error"));

    EvaluationResult<SkyValue> result =
        SkyframeExecutorTestUtils.evaluate(
            getSkyframeExecutor(), ctKey, /* keepGoing= */ false, events.reporter());

    assertThat(result.hasError()).isTrue();
    Exception exception = result.getError(ctKey).getException();
    assertThat(exception).isInstanceOf(ConfiguredValueCreationException.class);
    assertStarlarkLoadingIoError(
        ((ConfiguredValueCreationException) exception).getDetailedExitCode());
  }

  @Test
  public void dependencyResolverExecConfigMissingBzl_remainsConfiguredValueCreationFailed()
      throws Exception {
    write("bad_exec/BUILD");
    ConfiguredTargetKey ctKey =
        createConfiguredTargetKeyWithExecConfig("//bad_exec:missing.bzl%my_transition");

    EvaluationResult<SkyValue> result =
        SkyframeExecutorTestUtils.evaluate(
            getSkyframeExecutor(), ctKey, /* keepGoing= */ false, events.reporter());

    assertThat(result.hasError()).isTrue();
    Exception exception = result.getError(ctKey).getException();
    assertThat(exception).isInstanceOf(ConfiguredValueCreationException.class);
    DetailedExitCode detailedExitCode =
        ((ConfiguredValueCreationException) exception).getDetailedExitCode();
    assertThat(detailedExitCode.getExitCode()).isEqualTo(ExitCode.BUILD_FAILURE);
    assertThat(detailedExitCode.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED);
  }

  @Test
  public void aspectFunctionBzlIoError_preservesStarlarkLoadingIoError(
      @TestParameter boolean statError) throws Exception {
    write("pkg/BUILD", "filegroup(name = 'base')");
    write("asp/BUILD");
    Path aspBzl = write("asp/defs.bzl", SIMPLE_ASPECT_BZL);

    buildTarget("//pkg:base");
    ConfiguredTarget baseTarget =
        getResult().getActualTargets().stream()
            .filter(t -> t.getLabel().equals(Label.parseCanonicalUnchecked("//pkg:base")))
            .findFirst()
            .orElseThrow();
    ConfiguredTargetKey baseKey =
        ConfiguredTargetKey.builder()
            .setLabel(baseTarget.getLabel())
            .setConfigurationKey(baseTarget.getConfigurationKey())
            .build();
    AspectKey aspectKey =
        AspectKeyCreator.createAspectKey(
            AspectDescriptor.of(
                new StarlarkAspectClass(
                    BzlLoadValue.keyForBuild(Label.parseCanonicalUnchecked("//asp:defs.bzl")),
                    "my_aspect"),
                AspectParameters.EMPTY),
            baseKey);

    if (statError) {
      getStubbableFileSystem().stubStatError(aspBzl, new IOException("Input/output error"));
    } else {
      getStubbableFileSystem().stubInputStreamError(aspBzl, new IOException("Input/output error"));
    }

    EvaluationResult<SkyValue> result =
        SkyframeExecutorTestUtils.evaluate(
            getSkyframeExecutor(), aspectKey, /* keepGoing= */ false, events.reporter());

    assertThat(result.hasError()).isTrue();
    Exception exception = result.getError(aspectKey).getException();
    assertThat(exception).isInstanceOf(AspectCreationException.class);
    assertStarlarkLoadingIoError(((AspectCreationException) exception).getDetailedExitCode());
  }

  @Test
  public void aspectFunctionExecConfigBzlReadIoError_preservesStarlarkLoadingIoError()
      throws Exception {
    write("bad_exec/BUILD");
    Path badExecBzl = write("bad_exec/defs.bzl", SIMPLE_EXEC_TRANSITION_BZL);
    AspectKey aspectKey =
        createAspectKeyWithInjectedBaseTarget("//bad_exec:defs.bzl%my_transition");
    getStubbableFileSystem()
        .stubInputStreamError(badExecBzl, new IOException("Input/output error"));

    EvaluationResult<SkyValue> result =
        SkyframeExecutorTestUtils.evaluate(
            getSkyframeExecutor(), aspectKey, /* keepGoing= */ false, events.reporter());

    assertThat(result.hasError()).isTrue();
    Exception exception = result.getError(aspectKey).getException();
    assertThat(exception).isInstanceOf(AspectCreationException.class);
    assertStarlarkLoadingIoError(((AspectCreationException) exception).getDetailedExitCode());
  }

  @Test
  public void aspectFunctionExecConfigMissingBzl_remainsAspectCreationFailed() throws Exception {
    write("bad_exec/BUILD");
    AspectKey aspectKey =
        createAspectKeyWithInjectedBaseTarget("//bad_exec:missing.bzl%my_transition");

    EvaluationResult<SkyValue> result =
        SkyframeExecutorTestUtils.evaluate(
            getSkyframeExecutor(), aspectKey, /* keepGoing= */ false, events.reporter());

    assertThat(result.hasError()).isTrue();
    Exception exception = result.getError(aspectKey).getException();
    assertThat(exception).isInstanceOf(AspectCreationException.class);
    DetailedExitCode detailedExitCode = ((AspectCreationException) exception).getDetailedExitCode();
    assertThat(detailedExitCode.getExitCode()).isEqualTo(ExitCode.BUILD_FAILURE);
    assertThat(detailedExitCode.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.ASPECT_CREATION_FAILED);
  }

  private ConfiguredTargetKey createConfiguredTargetKeyWithExecConfig(String execConfigRef)
      throws Exception {
    write("pkg/BUILD", "filegroup(name = 'base')");
    buildTarget("//pkg:base");
    ConfiguredTarget baseTarget =
        getResult().getActualTargets().stream()
            .filter(t -> t.getLabel().equals(Label.parseCanonicalUnchecked("//pkg:base")))
            .findFirst()
            .orElseThrow();
    BuildOptions optionsWithCustomExecConfig =
        baseTarget.getConfigurationKey().getOptions().clone();
    optionsWithCustomExecConfig.get(CoreOptions.class).setStarlarkExecConfig(execConfigRef);
    return ConfiguredTargetKey.builder()
        .setLabel(baseTarget.getLabel())
        .setConfigurationKey(BuildConfigurationKey.create(optionsWithCustomExecConfig))
        .build();
  }

  private AspectKey createAspectKeyWithInjectedBaseTarget(String execConfigRef) throws Exception {
    write("asp/BUILD");
    write("asp/defs.bzl", SIMPLE_ASPECT_BZL);
    ConfiguredTargetKey baseKey = createConfiguredTargetKeyWithExecConfig(execConfigRef);
    // Inject a pre-populated base configured target so AspectFunction loads the exec transition
    // itself rather than failing on ConfiguredTargetFunction first (as with a remote cache hit).
    ConfiguredTarget stubBase =
        new AbstractConfiguredTarget(baseKey, NestedSetBuilder.emptySet(Order.STABLE_ORDER)) {
          @Override
          public boolean isCreatedInSymbolicMacro() {
            return false;
          }

          @Override
          protected Info rawGetStarlarkProvider(Provider.Key providerKey) {
            return null;
          }

          @Override
          protected Object rawGetStarlarkProvider(String providerKey) {
            return null;
          }
        };
    ConfiguredTargetValue stubBaseValue =
        new ConfiguredTargetValue() {
          @Override
          public ConfiguredTarget getConfiguredTarget() {
            return stubBase;
          }

          @Override
          public void clear(boolean clearEverything) {}

          @Override
          public NestedSet<Package.Metadata> getTransitivePackages() {
            return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
          }
        };
    NodeEntry entry =
        getSkyframeExecutor()
            .getEvaluator()
            .getInMemoryGraph()
            .createIfAbsentBatch(/* requestor= */ null, Reason.OTHER, ImmutableList.of(baseKey))
            .get(baseKey);
    assertThat(entry.addReverseDepAndCheckIfDone(/* reverseDep= */ null))
        .isEqualTo(DependencyState.NEEDS_SCHEDULING);
    entry.markRebuilding();
    entry.setValue(stubBaseValue, IntVersion.of(0), /* maxTransitiveSourceVersion= */ null);
    return AspectKeyCreator.createAspectKey(
        AspectDescriptor.of(
            new StarlarkAspectClass(
                BzlLoadValue.keyForBuild(Label.parseCanonicalUnchecked("//asp:defs.bzl")),
                "my_aspect"),
            AspectParameters.EMPTY),
        baseKey);
  }

  @Test
  public void attrTransitionBuildSettingIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage("a", "//flag:f", "\"//flag:f\": \"val\"");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionPlatformIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path platBuild = write("plat/BUILD", "platform(name = 'p')");
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//plat:p\"]");
    stubIoError(platBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void ruleTransitionBuildSettingIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    writeRuleTransitionPackage("a", "//flag:f", "\"//flag:f\": \"val\"");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void ruleTransitionPlatformIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path platBuild = write("plat/BUILD", "platform(name = 'p')");
    writeRuleTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//plat:p\"]");
    stubIoError(platBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionUserErrorAndInfraError_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ true);
    Path platBuild = write("plat/BUILD", "platform(name = 'p')");
    write("dep/BUILD", "filegroup(name = 'dep')");
    write(
        "a/defs.bzl",
        """
        _missing_flag_t = transition(
            implementation = lambda settings, attr: {"//missing:f": "val"},
            inputs = [],
            outputs = ["//missing:f"],
        )
        _bad_plat_t = transition(
            implementation = lambda settings, attr: {
                "//command_line_option:platforms": ["//plat:p"],
            },
            inputs = [],
            outputs = ["//command_line_option:platforms"],
        )
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {
                "dep1": attr.label(cfg = _missing_flag_t),
                "dep2": attr.label(cfg = _bad_plat_t),
            },
        )
        """);
    write(
        "a/BUILD",
        """
        load(":defs.bzl", "my_rule")
        my_rule(name = "a", dep1 = "//dep:dep", dep2 = "//dep:dep")
        """);
    stubIoError(platBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionUserErrorAndSiblingInfraError_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ true);
    Path badPkgBuild = write("bad_pkg/BUILD", "filegroup(name = 'bad')");
    write("mid/BUILD", "filegroup(name = 'mid', srcs = ['//bad_pkg:bad'])");
    write("dep/BUILD", "filegroup(name = 'dep')");
    write(
        "a/defs.bzl",
        """
        _missing_flag_t = transition(
            implementation = lambda settings, attr: {"//missing:f": "val"},
            inputs = [],
            outputs = ["//missing:f"],
        )
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {
                "dep1": attr.label(cfg = _missing_flag_t),
                "dep2": attr.label(),
            },
        )
        """);
    write(
        "a/BUILD",
        """
        load(":defs.bzl", "my_rule")
        my_rule(name = "a", dep1 = "//dep:dep", dep2 = "//mid:mid")
        """);
    stubIoError(badPkgBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionMultipleBuildSettings_missingAndIo_keepGoing_preservesOtherIoException(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ true);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("dep/BUILD", "filegroup(name = 'dep')");
    write(
        "a/defs.bzl",
        """
        _t = transition(
            implementation = lambda settings, attr: {
                "//a_missing:f": "val",
                "//flag:f": "val",
                "//z_missing:f": "val",
            },
            inputs = [],
            outputs = ["//a_missing:f", "//flag:f", "//z_missing:f"],
        )
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {"dep": attr.label(cfg = _t)},
        )
        """);
    write("a/BUILD", "load(':defs.bzl', 'my_rule')", "my_rule(name = 'a', dep = '//dep:dep')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionMissingPlatform_noKeepGoing_keepsConfiguredValueCreationFailed(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//missing:p\"]");

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.PARSING_FAILURE);
    assertThat(exitCode.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED);
  }

  @Test
  public void attrTransitionMissingBuildSetting_noKeepGoing_keepsConfiguredValueCreationFailed(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage("a", "//missing:f", "\"//missing:f\": \"val\"");

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.PARSING_FAILURE);
    assertThat(exitCode.getFailureDetail().getAnalysis().getCode())
        .isEqualTo(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED);
  }

  @Test
  public void cliStarlarkFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("--//flag:f=val", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void cliStarlarkFlagMissing_keepsStarlarkOptionsParseFailure(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    write("a/BUILD", "filegroup(name = 'a')");

    BlazeCommandResult commandResult = runBuildCommand("--//missing:f=val", "//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getCommand().getCode())
        .isEqualTo(Command.Code.STARLARK_OPTIONS_PARSE_FAILURE);
  }

  @Test
  public void topLevelPlatformFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("plat/BUILD", "platform(name = 'p', flags = ['--//flag:f=val'])");
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("--platforms=//plat:p", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void topLevelPlatformFlagMissing_keepsPlatformMappingEvaluationFailure(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    write("plat/BUILD", "platform(name = 'p', flags = ['--//missing:f=val'])");
    write("a/BUILD", "filegroup(name = 'a')");

    BlazeCommandResult commandResult = runBuildCommand("--platforms=//plat:p", "//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getBuildConfiguration().getCode())
        .isEqualTo(BuildConfiguration.Code.PLATFORM_MAPPING_EVALUATION_FAILURE);
  }

  @Test
  public void attrTransitionPlatformFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("plat/BUILD", "platform(name = 'p', flags = ['--//flag:f=val'])");
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//plat:p\"]");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void ruleTransitionPlatformFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("plat/BUILD", "platform(name = 'p', flags = ['--//flag:f=val'])");
    writeRuleTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//plat:p\"]");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void platformNonFlagVisibilityPackageIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path visBuild = write("vis/BUILD", "package_group(name = 'grp', packages = ['//plat/...'])");
    var _ = writeStringFlag("flag", "internal", /* isFlag= */ false, "//vis:grp");
    write("plat/BUILD", "platform(name = 'p', flags = ['--//flag:internal=val'])");
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(visBuild);

    BlazeCommandResult commandResult = runBuildCommand("--platforms=//plat:p", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void platformNonFlagVisibilityMissingPackage_keepsNotVisibleError(
      @TestParameter boolean skymeld) throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    var _ = writeStringFlag("flag", "internal", /* isFlag= */ false, "//missing_vis:grp");
    write("plat/BUILD", "platform(name = 'p', flags = ['--//flag:internal=val'])");
    write("a/BUILD", "filegroup(name = 'a')");

    BlazeCommandResult commandResult = runBuildCommand("--platforms=//plat:p", "//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getMessage()).contains("not visible");
  }

  @Test
  public void platformMappingStarlarkFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("plat/BUILD", "platform(name = 'p')");
    write(
        "mappings",
        """
        platforms:
          //plat:p
            --//flag:f=val
        """);
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult =
        runBuildCommand("--platform_mappings=mappings", "--platforms=//plat:p", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void attrTransitionPlatformMappingStarlarkFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    write("base_plat/BUILD", "platform(name = 'p', flags = ['--compilation_mode=fastbuild'])");
    write("mapped_plat/BUILD", "platform(name = 'p')");
    write(
        "mappings",
        """
        platforms:
          //mapped_plat:p
            --//flag:f=val
        """);
    write("dep/BUILD", "filegroup(name = 'dep')");
    writeAttrTransitionPackage(
        "a",
        "//command_line_option:platforms",
        "\"//command_line_option:platforms\": [\"//mapped_plat:p\"]");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult =
        runBuildCommand("--platform_mappings=mappings", "--platforms=//base_plat:p", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void projectSclStarlarkFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    writeProjectSclDefinition("a/project_proto.scl", /* alsoWriteBuildFile= */ false);
    write(
        "a/PROJECT.scl",
        """
        load("//a:project_proto.scl", "buildable_unit_pb2", "project_pb2")
        project = project_pb2.Project.create(
            buildable_units = [
                buildable_unit_pb2.BuildableUnit.create(
                    name = "cfg",
                    flags = ["--//flag:f=val"],
                ),
            ],
        )
        """);
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult =
        runBuildCommand("--enforce_project_configs", "--scl_config=cfg", "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void projectSclConfigExpandingToStarlarkFlagIoException_preservesOtherIoException(
      @TestParameter boolean skymeld, @TestParameter boolean keepGoing) throws Exception {
    configureMode(skymeld, keepGoing);
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    writeProjectSclDefinition("a/project_proto.scl", /* alsoWriteBuildFile= */ false);
    write(
        "a/PROJECT.scl",
        """
        load("//a:project_proto.scl", "buildable_unit_pb2", "project_pb2")
        project = project_pb2.Project.create(
            buildable_units = [
                buildable_unit_pb2.BuildableUnit.create(
                    name = "cfg",
                    flags = ["--config=badflag"],
                ),
            ],
        )
        """);
    write("a/BUILD", "filegroup(name = 'a')");
    stubIoError(flagBuild);

    BlazeCommandResult commandResult =
        runBuildCommand(
            "--rc_source=client",
            "--default_override=0:build:badflag=--//flag:f=val",
            "--enforce_project_configs",
            "--scl_config=cfg",
            "//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
  }

  @Test
  public void projectSclStarlarkFlagMissing_keepsInvalidBuildOptions(@TestParameter boolean skymeld)
      throws Exception {
    configureMode(skymeld, /* keepGoing= */ false);
    writeProjectSclDefinition("a/project_proto.scl", /* alsoWriteBuildFile= */ false);
    write(
        "a/PROJECT.scl",
        """
        load("//a:project_proto.scl", "buildable_unit_pb2", "project_pb2")
        project = project_pb2.Project.create(
            buildable_units = [
                buildable_unit_pb2.BuildableUnit.create(
                    name = "cfg",
                    flags = ["--//missing:f=val"],
                ),
            ],
        )
        """);
    write("a/BUILD", "filegroup(name = 'a')");

    BlazeCommandResult commandResult =
        runBuildCommand("--enforce_project_configs", "--scl_config=cfg", "//a:a");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getBuildConfiguration().getCode())
        .isEqualTo(BuildConfiguration.Code.INVALID_BUILD_OPTIONS);
    assertThat(exitCode.getFailureDetail().getMessage()).contains("unrecognized Starlark flag");
  }

  @Test
  public void canonicalizeFlagsStarlarkFlagIoException_preservesOtherIoException()
      throws Exception {
    Path flagBuild = writeStringFlag("flag", "f", /* isFlag= */ true, "//visibility:public");
    stubIoError(flagBuild);

    RecordingOutErr recordedOutErr = new RecordingOutErr();
    BlazeCommandResult commandResult =
        runCanonicalizeFlagsCommand(recordedOutErr, "--//flag:f=val");

    assertOtherIoException(commandResult.getDetailedExitCode());
    assertThat(recordedOutErr.errAsLatin1()).contains("Error loading option //flag:f:");
  }

  @Test
  public void canonicalizeFlagsStarlarkFlagMissing_keepsStarlarkOptionsParseFailure()
      throws Exception {
    BlazeCommandResult commandResult = runCanonicalizeFlagsCommand(outErr, "--//missing:f=val");

    DetailedExitCode exitCode = commandResult.getDetailedExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(exitCode.getFailureDetail().getCommand().getCode())
        .isEqualTo(Command.Code.STARLARK_OPTIONS_PARSE_FAILURE);
  }

  private void configureMode(boolean skymeld, boolean keepGoing) {
    configureSkymeld(skymeld);
    addOptions(keepGoing ? "--keep_going" : "--nokeep_going");
  }

  private void stubIoError(Path path) {
    getStubbableFileSystem().stubInputStreamError(path, new IOException("Input/output error"));
  }

  private Path writeStringFlag(String pkg, String name, boolean isFlag, String visibility)
      throws IOException {
    write(
        pkg + "/defs.bzl",
        """
        string_setting = rule(
            implementation = lambda ctx: [],
            build_setting = config.string(flag = %s),
        )
        """
            .formatted(isFlag ? "True" : "False"));
    return write(
        pkg + "/BUILD",
        """
        load(":defs.bzl", "string_setting")
        string_setting(
            name = "%s",
            build_setting_default = "default",
            visibility = ["%s"],
        )
        """
            .formatted(name, visibility));
  }

  private void writeAttrTransitionPackage(String pkg, String outputKey, String returnEntry)
      throws IOException {
    write(
        pkg + "/defs.bzl",
        """
        _t = transition(
            implementation = lambda settings, attr: {%s},
            inputs = [],
            outputs = ["%s"],
        )
        my_rule = rule(
            implementation = lambda ctx: [],
            attrs = {"dep": attr.label(cfg = _t)},
        )
        """
            .formatted(returnEntry, outputKey));
    write(pkg + "/BUILD", "load(':defs.bzl', 'my_rule')", "my_rule(name = 'a', dep = '//dep:dep')");
  }

  private void writeRuleTransitionPackage(String pkg, String outputKey, String returnEntry)
      throws IOException {
    write(
        pkg + "/defs.bzl",
        """
        _t = transition(
            implementation = lambda settings, attr: {%s},
            inputs = [],
            outputs = ["%s"],
        )
        my_rule = rule(
            implementation = lambda ctx: [],
            cfg = _t,
        )
        """
            .formatted(returnEntry, outputKey));
    write(pkg + "/BUILD", "load(':defs.bzl', 'my_rule')", "my_rule(name = 'a')");
  }

  private static final class StubbableUnixFileSystem extends UnixFileSystem {
    private final Map<PathFragment, IOException> stubbedInputStreamErrors =
        new ConcurrentHashMap<>();
    private final Map<PathFragment, IOException> stubbedStatErrors = new ConcurrentHashMap<>();

    StubbableUnixFileSystem() {
      super(DigestHashFunction.SHA256, /* hashAttributeName= */ "");
    }

    void stubInputStreamError(Path path, IOException error) {
      stubbedInputStreamErrors.put(path.asFragment(), error);
    }

    void stubStatError(Path path, IOException error) {
      stubbedStatErrors.put(path.asFragment(), error);
    }

    @Override
    public InputStream getInputStream(PathFragment path) throws IOException {
      IOException error = stubbedInputStreamErrors.get(path);
      if (error != null) {
        throw error;
      }
      return super.getInputStream(path);
    }

    @Override
    public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
      IOException error = stubbedStatErrors.get(path);
      if (error != null) {
        throw error;
      }
      return super.stat(path, followSymlinks);
    }

    @Override
    @Nullable
    public FileStatus statIfFound(PathFragment path, boolean followSymlinks) throws IOException {
      IOException error = stubbedStatErrors.get(path);
      if (error != null) {
        throw error;
      }
      return super.statIfFound(path, followSymlinks);
    }
  }
}
