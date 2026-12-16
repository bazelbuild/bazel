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
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.commands.BuildCommand;
import com.google.devtools.build.lib.server.FailureDetails.Analysis;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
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
    getRuntime().overrideCommands(ImmutableList.of(new BuildCommand()));
    dispatcher = new BlazeCommandDispatcher(getRuntime());
  }

  private BlazeCommandResult runBuildCommand(String... targets) throws Exception {
    ImmutableList<String> args =
        ImmutableList.<String>builder()
            .add("build")
            .addAll(runtimeWrapper.getOptions())
            .add(targets)
            .build();
    return dispatcher.exec(args, /* clientDescription= */ "test", outErr);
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
    write(
        "asp/defs.bzl",
        """
        def _impl(target, ctx):
            return []

        my_aspect = aspect(implementation = _impl)
        """);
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
    write(
        "asp/defs.bzl",
        """
        def _impl(target, ctx):
            return []

        my_aspect = aspect(implementation = _impl)
        """);
    write("a/BUILD", "filegroup(name = 'a')");
    getStubbableFileSystem().stubStatError(aspBuild, new IOException("Input/output error"));

    BlazeCommandResult commandResult = runBuildCommand("//a:a");

    assertOtherIoException(commandResult.getDetailedExitCode());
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
