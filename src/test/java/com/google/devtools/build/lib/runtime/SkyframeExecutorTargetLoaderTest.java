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
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.pkgcache.TargetParsingPhaseTimeEvent;
import com.google.devtools.build.lib.runtime.BlazeOptionHandler.SkyframeExecutorTargetLoader;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.starlark.util.StarlarkOptionsTestCase;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.List;
import net.starlark.java.eval.StarlarkInt;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests batched loading of Starlark flag targets before their values are parsed. */
@RunWith(JUnit4.class)
public final class SkyframeExecutorTargetLoaderTest extends StarlarkOptionsTestCase {
  @Test
  public void prefetch_normalizesAndDeduplicatesFlagLabels() throws Exception {
    var executor = mock(SkyframeExecutor.class);
    var workingDirectory = PathFragment.create("subdir");
    var loader =
        new SkyframeExecutorTargetLoader(executor, workingDirectory, new StoredEventHandler());

    loader.prefetch(
        ImmutableList.of(
            "--//flags:count=one=two",
            "--//flags:count=last",
            "--no@repo//:enabled",
            "--@repo//:enabled=true",
            "--@@canonical+//:mode=value",
            "--@//flags:other",
            "--no@ignored//:flag=true",
            "--native=value",
            "//some:target"));

    verify(executor)
        .loadTargetPatternsWithoutFilters(
            any(),
            eq(
                ImmutableList.of(
                    "//flags:count", "@repo//:enabled", "@@canonical+//:mode", "@//flags:other")),
            eq(workingDirectory),
            eq(SkyframeExecutor.DEFAULT_THREAD_COUNT),
            eq(true));
  }

  @Test
  public void prefetch_fewerThanTwoDistinctLabelsDoesNotLoad() throws Exception {
    var executor = mock(SkyframeExecutor.class);
    var loader =
        new SkyframeExecutorTargetLoader(
            executor, PathFragment.EMPTY_FRAGMENT, new StoredEventHandler());

    loader.prefetch(ImmutableList.of());
    loader.prefetch(ImmutableList.of("--native=value", "//some:target"));
    loader.prefetch(
        ImmutableList.of("--//flags:enabled", "--no//flags:enabled", "--//flags:enabled=false"));

    verifyNoInteractions(executor);
  }

  @Test
  public void prefetch_forwardsOnlyFetchProgress() throws Exception {
    var executor = mock(SkyframeExecutor.class);
    var events = new StoredEventHandler();
    var progress = mock(ExtendedEventHandler.FetchProgress.class);
    doAnswer(
            invocation -> {
              ExtendedEventHandler handler = invocation.getArgument(0);
              handler.handle(Event.error("prefetch error"));
              handler.handle(Event.warn("prefetch warning"));
              handler.post(progress);
              handler.post(new TargetParsingPhaseTimeEvent(0));
              return null;
            })
        .when(executor)
        .loadTargetPatternsWithoutFilters(any(), any(), any(), anyInt(), anyBoolean());
    var loader = new SkyframeExecutorTargetLoader(executor, PathFragment.EMPTY_FRAGMENT, events);

    loader.prefetch(ImmutableList.of("--//first:flag=1", "--//second:flag=2"));

    assertThat(events.getEvents()).isEmpty();
    assertThat(events.getPosts()).containsExactly(progress);
  }

  @Test
  public void prefetch_propagatesInterruption() throws Exception {
    var executor = mock(SkyframeExecutor.class);
    var interrupted = new InterruptedException("interrupted");
    doThrow(interrupted)
        .when(executor)
        .loadTargetPatternsWithoutFilters(any(), any(), any(), anyInt(), anyBoolean());
    var loader =
        new SkyframeExecutorTargetLoader(
            executor, PathFragment.EMPTY_FRAGMENT, new StoredEventHandler());

    assertThat(
            assertThrows(
                InterruptedException.class,
                () -> loader.prefetch(ImmutableList.of("--//first:flag=1", "--//second:flag=2"))))
        .isSameInstanceAs(interrupted);
  }

  @Test
  public void parseStarlarkOptions_prefetchesPackagesBeforeLoadingIndividualFlags()
      throws Exception {
    writeFlags();
    var args = ImmutableList.of("--//first:count=1", "--no//second:enabled", "--//first:count=2");
    var executor = spy(skyframeExecutor);
    doAnswer(
            invocation -> {
              List<String> patterns = invocation.getArgument(1);
              if (patterns.size() == 1) {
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
              return invocation.callRealMethod();
            })
        .when(executor)
        .loadTargetPatternsWithoutFilters(any(), any(), any(), anyInt(), anyBoolean());
    var env = mock(CommandEnvironment.class);
    when(env.getSkyframeExecutor()).thenReturn(executor);
    when(env.getRelativeWorkingDirectory()).thenReturn(PathFragment.EMPTY_FRAGMENT);
    when(env.getReporter()).thenReturn(reporter);
    var helper =
        new BlazeOptionHandlerTestHelper(
            ImmutableList.of(CommonCommandOptions.class),
            true,
            null,
            true,
            InvocationPolicy.getDefaultInstance());
    helper.getOptionsParser().parse(args);

    var result = helper.getOptionHandler().parseStarlarkOptions(env, args);

    assertThat(result.isSuccess()).isTrue();
    assertThat(helper.getOptionsParser().getStarlarkOptions())
        .containsExactly("//first:count", StarlarkInt.of(2), "//second:enabled", false);
  }

  @Test
  public void prefetch_invalidTargetsPreserveFirstFlagError() throws Exception {
    writeFlags();
    var args = ImmutableList.of("--//first:missing=1", "--//second:missing=2");
    var events = new StoredEventHandler();
    var loader =
        new SkyframeExecutorTargetLoader(skyframeExecutor, PathFragment.EMPTY_FRAGMENT, events);

    loader.prefetch(args);

    assertThat(events.getEvents()).isEmpty();
    assertThat(events.getPosts()).isEmpty();
    reporter.removeHandler(failFastHandler);
    var error =
        assertThrows(
            OptionsParsingException.class, () -> parseStarlarkOptions(String.join(" ", args)));
    assertThat(error.getInvalidArgument()).isEqualTo("//first:missing");
    assertThat(error).hasMessageThat().contains("Error loading option //first:missing");
  }

  @Test
  public void prefetch_loadsFlagsFromMultipleRepositories() throws Exception {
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
        bazel_dep(name = "first_repo")
        bazel_dep(name = "second_repo")
        local_path_override(module_name = "first_repo", path = "repos/first_repo")
        local_path_override(module_name = "second_repo", path = "repos/second_repo")
        """);
    var args = ImmutableList.of("--@first_repo//:setting=1", "--@second_repo//:setting=2");
    var loader =
        new SkyframeExecutorTargetLoader(skyframeExecutor, PathFragment.EMPTY_FRAGMENT, reporter);

    loader.prefetch(args);

    var result = parseStarlarkOptions(String.join(" ", args));
    assertThat(result.getStarlarkOptions())
        .containsExactly(
            "@@first_repo+//:setting",
            StarlarkInt.of(1),
            "@@second_repo+//:setting",
            StarlarkInt.of(2));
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
