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

package com.google.devtools.build.lib.analysis;

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.analysis.config.BuildConfigurationValue.configurationIdMessage;

import com.google.common.collect.HashMultimap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.collect.Multimap;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.util.AnalysisTestCase;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.Aborted;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId.ConfigurationId;
import com.google.devtools.build.lib.causes.AnalysisFailedCause;
import com.google.devtools.build.lib.causes.Cause;
import com.google.devtools.build.lib.causes.LoadingFailedCause;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.server.FailureDetails.Analysis;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading.Code;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import net.starlark.java.syntax.Location;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Analysis failure reporting tests. */
@RunWith(JUnit4.class)
public class AnalysisFailureReportingTest extends AnalysisTestCase {
  private final AnalysisFailureEventCollector collector = new AnalysisFailureEventCollector();

  // TODO(mschaller): The below is closer now because of e.g. DetailedExitCode/FailureDetail.
  // original(ulfjack): Don't check for exact error message wording; instead, add machine-readable
  // details to the events, and check for those. Also check if we can remove duplicate test coverage
  // for these errors, i.e., consolidate the failure reporting tests in this class.

  @Before
  public void setup() {
    // We only test failure cases in this class.
    reporter.removeHandler(failFastHandler);
    eventBus.register(collector);
  }

  @Test
  public void testMissingRequiredAttribute() throws Exception {
    scratch.file(
        "foo/BUILD",
        """
        genrule(
            name = "foo",  # missing "out" attribute
            cmd = "",
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//foo");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//foo");

    assertThat(collector.events.keySet()).containsExactly(topLevel);

    Collection<Cause> topLevelCauses = collector.events.get(topLevel);
    assertThat(topLevelCauses).hasSize(1);

    Cause cause = Iterables.getOnlyElement(topLevelCauses);
    assertThat(cause).isInstanceOf(LoadingFailedCause.class);
    assertThat(cause.getLabel()).isEqualTo(topLevel);
    assertThat(((LoadingFailedCause) cause).getMessage())
        .isEqualTo(
            "Target '//foo:foo' contains an error and its package is in error: //foo:foo: missing"
                + " value for mandatory attribute 'outs' in 'genrule' rule");
  }

  @Test
  public void testMissingDependency() throws Exception {
    scratch.file(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            outs = ["foo.txt"],
            cmd = "command",
            tools = ["//bar"],
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//foo");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//foo");
    Label causeLabel = Label.parseCanonicalUnchecked("//bar");
    assertThat(collector.events.keySet()).containsExactly(topLevel);
    assertThat(collector.events.get(topLevel))
        .containsExactly(
            new AnalysisFailedCause(
                causeLabel,
                collector.getOnlyConfigurationId(),
                createPackageLoadingDetailedExitCode(
                        "BUILD file not found in any of the following"
                            + " directories. Add a BUILD file to a directory to mark it as a"
                            + " package.\n"
                            + " - bar",
                        Code.BUILD_FILE_MISSING)
                    .withSubjectIfAbsent("bar")
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/foo/BUILD", 1, 8))));
    FailureDetail failureDetail = getOnlyElement(collector.failureDetails.get(topLevel));
    assertThat(failureDetail.getPackageLoading().getCode()).isEqualTo(Code.BUILD_FILE_MISSING);
    assertThat(failureDetail.getSubject()).isEqualTo("bar");
    assertThat(failureDetail.getLocation().getFile()).isEqualTo("/workspace/foo/BUILD");
  }

  @Test
  public void testExpanderFailure() throws Exception {
    scratch.file(
        "test/BUILD",
        """
        genrule(
            name = "bad",
            outs = ["bad.out"],
            cmd = "cp $< $@",  # Error to use $< with no srcs
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//test:bad");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//test:bad");
    assertThat(collector.events.keySet()).containsExactly(topLevel);
    assertThat(collector.events)
        .valuesForKey(topLevel)
        .containsExactly(
            new AnalysisFailedCause(
                topLevel,
                collector.getOnlyConfigurationId(),
                createAnalysisDetailedExitCode(
                    "in cmd attribute of genrule rule //test:bad: variable '$<' : no input file")
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/test/BUILD", 1, 8))));
  }

  @Test
  public void testSeveralFailedDependencies_reportsFirstByLabel() throws Exception {
    scratch.file(
        "test/BUILD",
        """
        [genrule(
            name = name,
            outs = [name + ".out"],
            cmd = "cp $< $@",  # Error to use $< with no srcs
        ) for name in ["c", "a", "b"]]

        filegroup(
            name = "top",
            srcs = [":c", ":a", ":b"],
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//test:top");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//test:top");
    assertThat(collector.events.get(topLevel)).hasSize(3);
    FailureDetail failureDetail = getOnlyElement(collector.failureDetails.get(topLevel));
    assertThat(failureDetail.getSubject()).isEqualTo("//test:a");
    assertThat(failureDetail.getMessage())
        .isEqualTo("in cmd attribute of genrule rule //test:a: variable '$<' : no input file");
  }

  @Test
  public void testSeveralReferencesToMissingTarget_reportsFirstByLocation() throws Exception {
    scratch.file("pkg/BUILD");
    scratch.file(
        "test/BUILD",
        """
        filegroup(name = "c", srcs = ["//pkg:nope"])
        filegroup(name = "a", srcs = ["//pkg:nope"])
        filegroup(name = "b", srcs = ["//pkg:nope"])
        filegroup(name = "top", srcs = [":b", ":a", ":c"])
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//test:top");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//test:top");
    assertThat(collector.events.get(topLevel)).hasSize(3);
    FailureDetail failureDetail = getOnlyElement(collector.failureDetails.get(topLevel));
    assertThat(failureDetail.getSubject()).isEqualTo("//pkg:nope");
    assertThat(failureDetail.getLocation().getLine()).isEqualTo(1);
  }

  @Test
  public void testFailedAspect() throws Exception {
    scratch.file(
        "test/defs.bzl",
        """
        def _impl(target, ctx):
            fail("not today")

        failing_aspect = aspect(implementation = _impl)
        """);
    scratch.file("test/BUILD", "filegroup(name = 'lib')");
    AnalysisResult result =
        update(
            eventBus,
            defaultFlags().with(Flag.KEEP_GOING),
            ImmutableList.of("//test:defs.bzl%failing_aspect"),
            "//test:lib");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//test:lib");
    FailureDetail failureDetail = getOnlyElement(collector.failureDetails.get(topLevel));
    assertThat(failureDetail.getAnalysis().getCode())
        .isEqualTo(Analysis.Code.ASPECT_CREATION_FAILED);
    assertThat(failureDetail.getMessage()).contains("not today");
    assertThat(failureDetail.getSubject()).isEqualTo("//test:lib");
    assertThat(failureDetail.getLocation().getFile()).isEqualTo("/workspace/test/BUILD");
    assertThat(getOnlyElement(collector.rootCauses).getFailureDetail()).isEqualTo(failureDetail);
  }

  @Test
  public void testRuleWithSeveralErrors_postsOneEventWithAllMessages() throws Exception {
    scratch.file(
        "test/defs.bzl",
        """
        MissingInfo = provider()

        def _impl(ctx):
            pass

        needs_info = rule(
            implementation = _impl,
            attrs = {"deps": attr.label_list(providers = [MissingInfo])},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":defs.bzl", "needs_info")

        filegroup(name = "one")

        filegroup(name = "two")

        needs_info(
            name = "bad",
            deps = [":one", ":two"],
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//test:bad");
    assertThat(result.hasError()).isTrue();
    AnalysisRootCauseEvent rootCause = getOnlyElement(collector.rootCauses);
    Aborted aborted = rootCause.asStreamProto(null).getAborted();
    assertThat(aborted.getDescription()).contains("//test:one");
    assertThat(aborted.getDescription()).contains("//test:two");
    assertThat(rootCause.getFailureDetail())
        .isEqualTo(
            getOnlyElement(
                collector.failureDetails.get(Label.parseCanonicalUnchecked("//test:bad"))));
  }

  @Test
  public void testMissingExecGroup_isErrorOfTargetWithAttribute() throws Exception {
    scratch.file(
        "test/defs.bzl",
        """
        def _impl(ctx):
            pass

        bad_rule = rule(
            implementation = _impl,
            attrs = {"dep": attr.label(cfg = config.exec("missing"))},
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":defs.bzl", "bad_rule")

        filegroup(name = "ok")

        bad_rule(
            name = "bad",
            dep = ":ok",
        )
        """);
    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//test:bad");
    assertThat(result.hasError()).isTrue();
    Label topLevel = Label.parseCanonicalUnchecked("//test:bad");
    Cause cause = getOnlyElement(collector.events.get(topLevel));
    AnalysisRootCauseEvent rootCauseEvent = getOnlyElement(collector.rootCauses);
    assertThat(rootCauseEvent.getLabel()).isEqualTo(topLevel);
    assertThat(rootCauseEvent.getEventId()).isEqualTo(cause.getIdProto());
    assertThat(rootCauseEvent.getFailureDetail().getMessage())
        .isEqualTo(cause.getDetailedExitCode().getFailureDetail().getMessage());
  }

  /**
   * This error gets reported twice - once when we try to analyze the //cycles1 target, and the
   * other time when we analyze the //c target (which depends on //cycles1). This test checks that
   * both use the same error message.
   */
  @Test
  public void testSymlinkCycleReportedExactlyOnce() throws Exception {
    scratch.file(
        "gp/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'gp', deps = ['//p'])");
    scratch.file(
        "p/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'p', deps = ['//c'])");
    scratch.file(
        "c/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'c', deps = ['//cycles1'])");
    Path cycles1BuildFilePath =
        scratch.file(
            "cycles1/BUILD",
            "load('//test_defs:foo_library.bzl', 'foo_library')",
            "foo_library(name = 'cycles1', srcs = glob(['*.sh']))");
    cycles1BuildFilePath
        .getParentDirectory()
        .getRelative("cycles1.sh")
        .createSymbolicLink(PathFragment.create("cycles1.sh"));

    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//gp");
    assertThat(result.hasError()).isTrue();

    Label topLevel = Label.parseCanonicalUnchecked("//gp");
    String message =
        "Symlink issue while evaluating globs: Symlink cycle:" + " /workspace/cycles1/cycles1.sh";
    Code code = Code.EVAL_GLOBS_SYMLINK_ERROR;
    assertThat(collector.events.get(topLevel))
        .containsExactly(
            new AnalysisFailedCause(
                Label.parseCanonical("//cycles1"),
                collector.getOnlyConfigurationId(),
                createPackageLoadingDetailedExitCode(message, code)
                    .withSubjectIfAbsent("cycles1")
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/c/BUILD", 2, 12))));
  }

  @Test
  public void testVisibilityError() throws Exception {
    scratch.file(
        "foo/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'foo', deps = ['//bar'])");
    scratch.file(
        "bar/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'bar', visibility = ['//visibility:private'])");

    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//foo");
    assertThat(result.hasError()).isTrue();

    Label topLevel = Label.parseCanonicalUnchecked("//foo");
    assertThat(collector.events.get(topLevel))
        .containsExactly(
            new AnalysisFailedCause(
                Label.parseCanonical("//foo"),
                collector.getOnlyConfigurationId(),
                createAnalysisDetailedExitCode(
                    "in foo_library rule //foo:foo: "
                        + createVisibilityErrorMessage(
                            "target '//bar:bar'", "target '//foo:foo'"))
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/foo/BUILD", 2, 12))));
  }

  @Test
  public void testFileVisibilityError() throws Exception {
    scratch.file("foo/BUILD", "filegroup(name = 'foo', srcs = ['//bar:bar.sh'])");
    scratch.file("bar/BUILD", "exports_files(['bar.sh'], visibility = ['//visibility:private'])");
    scratch.file("bar/bar.sh");

    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//foo");
    assertThat(result.hasError()).isTrue();

    Label topLevel = Label.parseCanonicalUnchecked("//foo");
    assertThat(collector.events)
        .valuesForKey(topLevel)
        .containsExactly(
            new AnalysisFailedCause(
                Label.parseCanonical("//foo"),
                collector.getOnlyConfigurationId(),
                DetailedExitCode.of(
                    FailureDetail.newBuilder()
                        .setMessage(
                            "in filegroup rule //foo:foo: "
                                + createVisibilityErrorMessage(
                                    "target '//bar:bar.sh'", "target '//foo:foo'")
                                + ". To depend on that source file target, either add it to a"
                                + " filegroup() and depend on that filegroup, or else use the"
                                + " exports_files() function to change the source file's"
                                + " visibility")
                        .setAnalysis(
                            Analysis.newBuilder()
                                .setCode(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED))
                        .build())
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/foo/BUILD", 1, 10))));
  }

  @Test
  public void testVisibilityErrorNoKeepGoing() throws Exception {
    scratch.file(
        "foo/BUILD",
        "load('//test_defs:foo_test.bzl', 'foo_test')",
        "foo_test(name = 'foo', srcs = ['test.sh'], deps = ['//bar'])");
    scratch.file(
        "bar/BUILD",
        "load('//test_defs:foo_library.bzl', 'foo_library')",
        "foo_library(name = 'bar', visibility = ['//visibility:private'])");

    try {
      update(eventBus, defaultFlags(), "//foo");
    } catch (ViewCreationFailedException e) {
      // Ignored; we check for the correct eventbus event below.
    }

    Label topLevel = Label.parseCanonicalUnchecked("//foo");
    BuildConfigurationValue expectedConfig =
        skyframeExecutor.getSkyframeBuildView().getBuildConfiguration();
    String message =
        "in foo_test rule //foo:foo: "
            + createVisibilityErrorMessage("target '//bar:bar'", "target '//foo:foo'");
    assertThat(collector.events.get(topLevel))
        .containsExactly(
            new AnalysisFailedCause(
                Label.parseCanonical("//foo"),
                configurationIdMessage(expectedConfig),
                createAnalysisDetailedExitCode(message)
                    .withLocationIfAbsent(
                        Location.fromFileLineColumn("/workspace/foo/BUILD", 2, 9))));
  }

  public static DetailedExitCode createPackageLoadingDetailedExitCode(String message, Code code) {
    return DetailedExitCode.of(
        FailureDetail.newBuilder()
            .setMessage(message)
            .setPackageLoading(PackageLoading.newBuilder().setCode(code))
            .build());
  }

  public static DetailedExitCode createAnalysisDetailedExitCode(String message) {
    return DetailedExitCode.of(
        FailureDetail.newBuilder()
            .setMessage(message)
            .setAnalysis(
                Analysis.newBuilder().setCode(Analysis.Code.CONFIGURED_VALUE_CREATION_FAILED))
            .build());
  }

  // TODO(ulfjack): Add more tests for
  // - a target that has multiple analysis errors (in the target itself)
  // - a visibility error in a dependency (not in the target itself)
  // - an error in a config condition
  // - a missing top-level target (does that even get this far?)
  // - a top-level target with an InvalidConfigurationException
  // - a top-level target with a ToolchainContextException
  // - a top-level target with a visibility attribute that points to a non-package_group
  // - a top-level target with a package_group that refers to a non-package_group
  // - aspect errors

  /** Class to collect analysis failures. */
  public static class AnalysisFailureEventCollector {
    private final Multimap<Label, Cause> events = HashMultimap.create();
    private final Multimap<Label, FailureDetail> failureDetails = HashMultimap.create();
    private final List<AnalysisRootCauseEvent> rootCauses = new ArrayList<>();

    @Subscribe
    public void failureEvent(AnalysisFailureEvent event) {
      ConfiguredTargetKey failedTarget = event.getFailedTarget();
      events.putAll(failedTarget.getLabel(), event.getRootCauses().toList());
      failureDetails.put(failedTarget.getLabel(), event.getFailureDetail());
    }

    @Subscribe
    public void rootCauseEvent(AnalysisRootCauseEvent event) {
      rootCauses.add(event);
    }

    private ConfigurationId getOnlyConfigurationId() {
      // Analysis errors after the target's configuration has been determined are reported using a
      // possibly transitioned ID which is hard to retrieve from the graph if analysis of that
      // target fails. This method simply extracts them from the event ID.
      return getOnlyElement(events.entries())
          .getValue()
          .getIdProto()
          .getConfiguredLabel()
          .getConfiguration();
    }
  }

  private static String createVisibilityErrorMessage(String from, String to) {
    return String.format(
        "Visibility error:\n"
            + "%s is not visible from\n"
            + "%s\n"
            + "Recommendation: modify the visibility declaration if you think the dependency"
            + " is legitimate. For more info see https://bazel.build/concepts/visibility",
        from, to);
  }
}
