// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.outputfilter;

import static com.google.common.truth.Truth.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.buildtool.BuildRequest;
import com.google.devtools.build.lib.buildtool.BuildRequestOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.pkgcache.TargetParsingCompleteEvent;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingResult;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link OutputFilteringModule}. */
@RunWith(JUnit4.class)
public final class OutputFilteringModuleTest {

  @Test
  public void buildStarting_explicitOutputFilter_setsRegexOutputFilter() throws Exception {
    OptionsParser optionsParser =
        OptionsParser.builder()
            .optionsClasses(BuildRequestOptions.class, OutputFilteringModule.Options.class)
            .build();
    optionsParser.parse("--output_filter=^//pkg");
    Reporter reporter = new Reporter();
    CommandEnvironment env = mock(CommandEnvironment.class);
    when(env.getReporter()).thenReturn(reporter);
    when(env.getEventBus()).thenReturn(new EventBus());
    BuildRequest request =
        BuildRequest.builder()
            .setCommandName("build")
            .setOutErr(reporter.getOutErr())
            .setOptions(createMockOptions(optionsParser))
            .setTargets(ImmutableList.of("//pkg:a"))
            .build();
    OutputFilteringModule module = new OutputFilteringModule();

    module.beforeCommand(env);
    module.buildStarting(request);

    assertThat(reporter.showOutput("//pkg:a")).isTrue();
    assertThat(reporter.showOutput("//other:a")).isFalse();
  }

  @Test
  public void buildStarting_autoOutputFilterPackages_appliesFilterOnTargetParsingComplete()
      throws Exception {
    OptionsParser optionsParser =
        OptionsParser.builder()
            .optionsClasses(BuildRequestOptions.class, OutputFilteringModule.Options.class)
            .build();
    optionsParser.parse("--auto_output_filter=packages");
    Reporter reporter = new Reporter();
    EventBus eventBus = new EventBus();
    CommandEnvironment env = mock(CommandEnvironment.class);
    when(env.getReporter()).thenReturn(reporter);
    when(env.getEventBus()).thenReturn(eventBus);
    BuildRequest request =
        BuildRequest.builder()
            .setCommandName("build")
            .setOutErr(reporter.getOutErr())
            .setOptions(createMockOptions(optionsParser))
            .setTargets(ImmutableList.of("//pkg:a"))
            .build();
    OutputFilteringModule module = new OutputFilteringModule();

    module.beforeCommand(env);
    module.buildStarting(request);
    assertThat(reporter.showOutput("//other:a")).isTrue();

    Target target = mock(Target.class);
    when(target.getLabel()).thenReturn(Label.parseCanonicalUnchecked("//pkg:a"));
    when(target.getTargetKind()).thenReturn("genrule rule");
    eventBus.post(
        new TargetParsingCompleteEvent(
            ImmutableList.of(target),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of("//pkg:a"),
            ImmutableList.of(target),
            ImmutableList.of(),
            ImmutableSetMultimap.of(),
            ImmutableMap.of()));

    assertThat(reporter.showOutput("//pkg:a")).isTrue();
    assertThat(reporter.showOutput("//other:a")).isFalse();
  }

  private static OptionsParsingResult createMockOptions(OptionsParsingResult parsedOptions) {
    OptionsParsingResult options = mock(OptionsParsingResult.class);
    when(options.getOptions(any()))
        .thenAnswer(inv -> {
          Class<? extends OptionsBase> optionsClass = inv.getArgument(0);
          OptionsBase parsed = parsedOptions.getOptions(optionsClass);
          return parsed != null ? parsed : Options.getDefaults(optionsClass);
        });
    when(options.asCompleteListOfParsedOptions()).thenReturn(ImmutableList.of());
    return options;
  }
}
