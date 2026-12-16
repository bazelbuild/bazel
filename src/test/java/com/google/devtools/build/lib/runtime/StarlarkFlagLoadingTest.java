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
package com.google.devtools.build.lib.runtime;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.config.CoreOptionConverters;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.pkgcache.TargetParsingCompleteEvent;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.skyframe.config.ParsedFlagsValue;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.ArrayList;
import java.util.List;
import net.starlark.java.eval.StarlarkInt;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests loading command-line Starlark flags through Skyframe. */
@RunWith(JUnit4.class)
public final class StarlarkFlagLoadingTest extends BuildViewTestCase {
  private final OptionsParser parser =
      OptionsParser.builder()
          .optionsClasses(CoreOptions.class)
          .skipStarlarkOptionPrefixes()
          .withAliasFlag(CoreOptionConverters.BLAZE_ALIASING_FLAG)
          .build();

  @Test
  public void loadsFlagsInOneEvaluation() throws Exception {
    writeFlags();
    var executor = spy(skyframeExecutor);
    var flagEvaluations = new ArrayList<ImmutableList<SkyKey>>();
    doAnswer(
            invocation -> {
              Iterable<SkyKey> roots = invocation.getArgument(0);
              var keys = ImmutableList.copyOf(roots);
              if (keys.getFirst() instanceof ParsedFlagsValue.Key) {
                assertThat((boolean) invocation.getArgument(1)).isTrue();
                flagEvaluations.add(keys);
              }
              return invocation.callRealMethod();
            })
        .when(executor)
        .evaluate(any(), anyBoolean(), anyInt(), any());
    var args = ImmutableList.of("--//first:count=1", "--no//second:enabled", "--//first:count=2");
    parser.parse(args);

    var events = new StoredEventHandler();
    executor.parseStarlarkOptions(parser, parser.getSkippedArgs(), false, events);

    assertThat(
            events.getPosts().stream()
                .filter(TargetParsingCompleteEvent.class::isInstance)
                .toList())
        .isEmpty();
    assertThat(flagEvaluations).hasSize(1);
    assertThat(flagEvaluations.getFirst()).hasSize(1);
    assertThat(parser.getStarlarkOptions())
        .containsExactly("//first:count", StarlarkInt.of(2), "//second:enabled", false);
    assertThat(
            skyframeExecutor
                .getEvaluator()
                .getExistingValue(PackageIdentifier.createInMainRepo("first")))
        .isNotNull();
    assertThat(
            skyframeExecutor
                .getEvaluator()
                .getExistingValue(PackageIdentifier.createInMainRepo("second")))
        .isNotNull();
  }

  @Test
  public void noFlagsDoesNotEvaluate() throws Exception {
    var events = mock(ExtendedEventHandler.class);
    skyframeExecutor.parseStarlarkOptions(parser, ImmutableList.of(), false, events);
    verifyNoInteractions(events);
  }

  @Test
  public void reportsFirstMissingTarget() throws Exception {
    writeFlags();
    var error =
        assertThrows(
            OptionsParsingException.class,
            () ->
                skyframeExecutor.parseStarlarkOptions(
                    parser,
                    ImmutableList.of("--//first:missing=1", "--//second:missing=2"),
                    false,
                    reporter));
    assertThat(error.getInvalidArgument()).isEqualTo("//first:missing");
    assertThat(error).hasMessageThat().contains("no such target");
  }

  @Test
  public void reportsFirstMissingPackage() throws Exception {
    reporter.removeHandler(failFastHandler);
    var error =
        assertThrows(
            OptionsParsingException.class,
            () ->
                skyframeExecutor.parseStarlarkOptions(
                    parser,
                    ImmutableList.of("--//missing_first:flag=1", "--//missing_second:flag=2"),
                    false,
                    reporter));
    assertThat(error.getInvalidArgument()).isEqualTo("//missing_first:flag");
    assertThat(error).hasMessageThat().contains("no such package");
  }

  @Test
  public void missingPackageTakesPrecedenceOverLaterMalformedLabel() throws Exception {
    reporter.removeHandler(failFastHandler);
    var error =
        assertThrows(
            OptionsParsingException.class,
            () ->
                skyframeExecutor.parseStarlarkOptions(
                    parser,
                    ImmutableList.of("--//missing:flag=1", "--//foo/...=1"),
                    false,
                    reporter));
    assertThat(error.getInvalidArgument()).isEqualTo("//missing:flag");
  }

  @Test
  public void malformedLabelIsAnOptionsError() throws Exception {
    var error =
        assertThrows(
            OptionsParsingException.class,
            () ->
                skyframeExecutor.parseStarlarkOptions(
                    parser, ImmutableList.of("--//foo/...=1"), false, reporter));
    assertThat(error.getInvalidArgument()).isEqualTo("//foo/...");
    assertThat(error).hasMessageThat().contains("Error loading option //foo/...");
  }

  @Test
  public void followsAliasesAndExpandsFlagAliases() throws Exception {
    writeFlags();
    scratch.file("aliases/BUILD", "alias(name = 'count', actual = '//first:count')");
    parser.parse("--flag_alias=count=//aliases:count", "--count=3", "--//first:count=4");

    skyframeExecutor.parseStarlarkOptions(parser, parser.getSkippedArgs(), false, reporter);

    assertThat(parser.getStarlarkOptions()).containsExactly("//first:count", StarlarkInt.of(4));
  }

  @Test
  public void loadsFlagsFromMultipleRepositories() throws Exception {
    for (String repo : List.of("first_repo", "second_repo")) {
      scratch.file("repos/" + repo + "/MODULE.bazel", "module(name = '" + repo + "')");
      scratch.file(
          "repos/" + repo + "/defs.bzl",
          """
          def _impl(ctx):
              return []
          flag = rule(implementation = _impl, build_setting = config.int(flag = True))
          """);
      scratch.file(
          "repos/" + repo + "/BUILD",
          """
          load(":defs.bzl", "flag")
          flag(name = "setting", build_setting_default = 0)
          """);
    }
    rewriteModuleDotBazel(
        """
        bazel_dep(name = "first_repo", repo_name = "first")
        bazel_dep(name = "second_repo")
        local_path_override(module_name = "first_repo", path = "repos/first_repo")
        local_path_override(module_name = "second_repo", path = "repos/second_repo")
        """);
    parser.parse("--@first//:setting=1", "--@@second_repo+//:setting=2");

    skyframeExecutor.parseStarlarkOptions(parser, parser.getSkippedArgs(), false, reporter);

    assertThat(parser.getStarlarkOptions())
        .containsExactly(
            "@@first_repo+//:setting", StarlarkInt.of(1),
            "@@second_repo+//:setting", StarlarkInt.of(2));
  }

  @Test
  public void defaultValuesCanBeIncluded() throws Exception {
    writeFlags();
    parser.parse("--//first:count=0", "--//second:enabled");

    skyframeExecutor.parseStarlarkOptions(parser, parser.getSkippedArgs(), false, reporter);
    assertThat(parser.getStarlarkOptions()).isEmpty();

    skyframeExecutor.parseStarlarkOptions(parser, parser.getSkippedArgs(), true, reporter);
    assertThat(parser.getStarlarkOptions())
        .containsExactly("//first:count", StarlarkInt.of(0), "//second:enabled", true);
  }

  @Test
  public void accumulatesMultipleAndRepeatableFlags() throws Exception {
    scratch.file(
        "flags/defs.bzl",
        """
        def _impl(ctx):
            return []
        multiple = rule(implementation = _impl, build_setting = config.string(flag = True, allow_multiple = True))
        repeatable = rule(implementation = _impl, build_setting = config.string_list(flag = True, repeatable = True))
        """);
    scratch.file(
        "flags/BUILD",
        """
        load(":defs.bzl", "multiple", "repeatable")
        multiple(name = "multiple", build_setting_default = "default")
        repeatable(name = "repeatable", build_setting_default = [])
        """);
    parser.parse(
        "--//flags:multiple=one",
        "--//flags:multiple=two",
        "--//flags:repeatable=one",
        "--//flags:repeatable=two");

    skyframeExecutor.parseStarlarkOptions(parser, parser.getSkippedArgs(), false, reporter);

    assertThat(parser.getStarlarkOptions())
        .containsExactly(
            "//flags:multiple", ImmutableList.of("one", "two"),
            "//flags:repeatable", ImmutableList.of("one", "two"));
    assertThat(parser.getStarlarkOptionsAllowingMultiple())
        .containsExactly("//flags:multiple", "//flags:repeatable");
  }

  @Test
  public void forwardsFetchProgressAndPropagatesInterruption() throws Exception {
    var executor = spy(skyframeExecutor);
    var events = new StoredEventHandler();
    var progress = mock(ExtendedEventHandler.FetchProgress.class);
    var interrupted = new InterruptedException("interrupted");
    doAnswer(
            invocation -> {
              Iterable<SkyKey> roots = invocation.getArgument(0);
              if (roots.iterator().next() instanceof ParsedFlagsValue.Key) {
                ExtendedEventHandler handler = invocation.getArgument(3);
                handler.post(progress);
                throw interrupted;
              }
              return invocation.callRealMethod();
            })
        .when(executor)
        .evaluate(any(), anyBoolean(), anyInt(), any());

    assertThat(
            assertThrows(
                InterruptedException.class,
                () ->
                    executor.parseStarlarkOptions(
                        parser, ImmutableList.of("--//first:count=1"), false, events)))
        .isSameInstanceAs(interrupted);
    assertThat(events.getPosts()).containsExactly(progress);
  }

  @Test
  public void commandLineParsingUsesSkyframeAndPreservesValueSuggestion() throws Exception {
    writeFlags();
    var env = mock(CommandEnvironment.class);
    when(env.getSkyframeExecutor()).thenReturn(skyframeExecutor);
    when(env.getReporter()).thenReturn(reporter);
    var helper =
        new BlazeOptionHandlerTestHelper(
            ImmutableList.of(CommonCommandOptions.class),
            true,
            null,
            true,
            InvocationPolicy.getDefaultInstance());
    var args = ImmutableList.of("--//first:count", "1");
    helper.getOptionsParser().parse(args);
    reporter.removeHandler(failFastHandler);

    var result = helper.getOptionHandler().parseStarlarkOptions(env, args);

    assertThat(result.isSuccess()).isFalse();
    assertContainsEvent("Did you mean --//first:count=1?");
  }

  private void writeFlags() throws Exception {
    scratch.file(
        "flags/defs.bzl",
        """
        def _impl(ctx):
            return []
        int_flag = rule(implementation = _impl, build_setting = config.int(flag = True))
        bool_flag = rule(implementation = _impl, build_setting = config.bool(flag = True))
        """);
    scratch.file(
        "first/BUILD",
        """
        load("//flags:defs.bzl", "int_flag")
        int_flag(name = "count", build_setting_default = 0)
        """);
    scratch.file(
        "second/BUILD",
        """
        load("//flags:defs.bzl", "bool_flag")
        bool_flag(name = "enabled", build_setting_default = True)
        """);
    scratch.file("flags/BUILD");
  }
}
