// Copyright 2017 The Bazel Authors. All rights reserved.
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

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ArrayListMultimap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableListMultimap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ListMultimap;
import com.google.devtools.build.lib.buildtool.BuildRequestOptions;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.ConfigPolicy;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.common.options.OptionPriority.PriorityCategory;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import com.google.devtools.common.options.ParsedOptionDescription;
import com.google.devtools.common.options.TestOptions;
import java.util.Arrays;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests {@link BlazeOptionHandler}.
 *
 * <p>Avoids testing anything that is controlled by the {@link BlazeCommandDispatcher}, for
 * isolation. As a part of this, this test intentionally avoids testing how errors and informational
 * messages are logged, to minimize dependence on the ui, and only checks for the existence of these
 * messages.
 */
@RunWith(JUnit4.class)
public class BlazeOptionHandlerTest {

  private StoredEventHandler eventHandler;
  private OptionsParser parser;
  private BlazeOptionHandler optionHandler;

  @Before
  public void setUp() throws Exception {
    setUpWithInvocationPolicy(InvocationPolicy.getDefaultInstance());
  }

  /** (Re-)creates the option handler under test with the given invocation policy. */
  private void setUpWithInvocationPolicy(InvocationPolicy invocationPolicy) throws Exception {
    BlazeOptionHandlerTestHelper helper =
        new BlazeOptionHandlerTestHelper(
            ImmutableList.of(TestOptions.class, CommonCommandOptions.class, ClientOptions.class),
            /* allowResidue= */ true,
            /* aliasFlag= */ null,
            /* skipStarlarkPrefixes= */ true,
            invocationPolicy);
    eventHandler = helper.getEventHandler();
    parser = helper.getOptionsParser();
    optionHandler = helper.getOptionHandler();
  }

  private static ListMultimap<String, RcChunkOfArgs> structuredArgsFrom2SimpleRcsWithOnlyResidue() {
    ListMultimap<String, RcChunkOfArgs> structuredArgs = ArrayListMultimap.create();
    // first add all lines of rc1, then rc2, to simulate a simple, import free, 2 rc file setup.
    structuredArgs.put("build", new RcChunkOfArgs("rc1", ImmutableList.of("a")));
    structuredArgs.put("build:config", new RcChunkOfArgs("rc1", ImmutableList.of("b")));

    structuredArgs.put("common", new RcChunkOfArgs("rc2", ImmutableList.of("c")));
    structuredArgs.put("build", new RcChunkOfArgs("rc2", ImmutableList.of("d", "e")));
    structuredArgs.put("c1:other", new RcChunkOfArgs("rc2", ImmutableList.of("f", "g")));
    return structuredArgs;
  }

  private static ListMultimap<String, RcChunkOfArgs> structuredArgsFrom2SimpleRcsWithFlags() {
    ListMultimap<String, RcChunkOfArgs> structuredArgs = ArrayListMultimap.create();
    structuredArgs.put(
        "build", new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=foo")));
    structuredArgs.put(
        "build:config",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=config")));

    structuredArgs.put(
        "common", new RcChunkOfArgs("rc2", ImmutableList.of("--test_multiple_string=common")));
    structuredArgs.put(
        "build", new RcChunkOfArgs("rc2", ImmutableList.of("--test_multiple_string=bar")));
    structuredArgs.put(
        "c1:other", new RcChunkOfArgs("rc2", ImmutableList.of("--test_multiple_string=other")));
    return structuredArgs;
  }

  private static ListMultimap<String, RcChunkOfArgs>
      structuredArgsFromImportedRcsWithOnlyResidue() {
    ListMultimap<String, RcChunkOfArgs> structuredArgs = ArrayListMultimap.create();
    // first add all lines of rc1, then rc2, but then jump back to 1 as if rc2 was loaded in an
    // import statement halfway through rc1.
    structuredArgs.put("build", new RcChunkOfArgs("rc1", ImmutableList.of("a")));
    structuredArgs.put("build:config", new RcChunkOfArgs("rc1", ImmutableList.of("b")));

    structuredArgs.put("common", new RcChunkOfArgs("rc2", ImmutableList.of("c")));
    structuredArgs.put("build", new RcChunkOfArgs("rc2", ImmutableList.of("d", "e")));
    structuredArgs.put("c1:other", new RcChunkOfArgs("rc2", ImmutableList.of("f", "g")));

    structuredArgs.put("build", new RcChunkOfArgs("rc1", ImmutableList.of("h")));
    return structuredArgs;
  }

  private static ListMultimap<String, RcChunkOfArgs> structuredArgsForDifferentPlatforms() {
    ListMultimap<String, RcChunkOfArgs> structuredArgs = ArrayListMultimap.create();
    structuredArgs.put("build:linux", new RcChunkOfArgs("rc1", ImmutableList.of("command_linux")));
    structuredArgs.put(
        "build:windows", new RcChunkOfArgs("rc1", ImmutableList.of("command_windows")));
    structuredArgs.put("build:macos", new RcChunkOfArgs("rc1", ImmutableList.of("command_macos")));
    structuredArgs.put(
        "build:freebsd", new RcChunkOfArgs("rc1", ImmutableList.of("command_freebsd")));
    structuredArgs.put(
        "build:openbsd", new RcChunkOfArgs("rc1", ImmutableList.of("command_openbsd")));
    structuredArgs.put(
        "build:platform_config",
        new RcChunkOfArgs("rc1", ImmutableList.of("--enable_platform_specific_config")));
    structuredArgs.put(
        "build:platform_config_disabled",
        new RcChunkOfArgs("rc1", ImmutableList.of("--enable_platform_specific_config=false")));
    return structuredArgs;
  }

  @Test
  public void testStructureRcOptionsAndConfigs_argumentless() throws Exception {
    ListMultimap<String, RcChunkOfArgs> structuredRc =
        BlazeOptionHandler.structureRcOptionsAndConfigs(
            eventHandler,
            Arrays.asList("rc1", "rc2"),
            Arrays.asList(),
            ImmutableSet.of("build", "c1"));
    assertThat(structuredRc).isEmpty();
    assertThat(eventHandler.isEmpty()).isTrue();
  }

  @Test
  public void testStructureRcOptionsAndConfigs_configOnly() throws Exception {
    BlazeOptionHandler.structureRcOptionsAndConfigs(
        eventHandler,
        Arrays.asList("rc1", "rc2"),
        Arrays.asList(new ClientOptions.OptionOverride(0, "build:none", "a")),
        ImmutableSet.of("build"));
    assertThat(eventHandler.isEmpty()).isTrue();
  }

  @Test
  public void testStructureRcOptionsAndConfigs_emptyConfig() throws Exception {
    ListMultimap<String, RcChunkOfArgs> structuredRc =
        BlazeOptionHandler.structureRcOptionsAndConfigs(
            eventHandler,
            Arrays.asList("rc1"),
            Arrays.asList(new ClientOptions.OptionOverride(0, "common:foo", "")),
            ImmutableSet.of("build"));
    assertThat(structuredRc)
        .containsExactly("common:foo", new RcChunkOfArgs("rc1", ImmutableList.of()));
    assertThat(eventHandler.isEmpty()).isTrue();
  }

  @Test
  public void testStructureRcOptionsAndConfigs_invalidCommand() throws Exception {
    BlazeOptionHandler.structureRcOptionsAndConfigs(
        eventHandler,
        Arrays.asList("rc1", "rc2"),
        Arrays.asList(new ClientOptions.OptionOverride(0, "c1", "a")),
        ImmutableSet.of("build"));
    assertThat(eventHandler.getEvents())
        .contains(
            Event.warn("while reading option defaults file 'rc1':\n  invalid command name 'c1'."));
  }

  @Test
  public void testStructureRcOptionsAndConfigs_twoRcs() throws Exception {
    ListMultimap<String, RcChunkOfArgs> structuredRc =
        BlazeOptionHandler.structureRcOptionsAndConfigs(
            eventHandler,
            Arrays.asList("rc1", "rc2"),
            Arrays.asList(
                new ClientOptions.OptionOverride(0, "build", "a"),
                new ClientOptions.OptionOverride(0, "build:config", "b"),
                new ClientOptions.OptionOverride(1, "common", "c"),
                new ClientOptions.OptionOverride(1, "build", "d"),
                new ClientOptions.OptionOverride(1, "build", "e"),
                new ClientOptions.OptionOverride(1, "c1:other", "f"),
                new ClientOptions.OptionOverride(1, "c1:other", "g")),
            ImmutableSet.of("build", "c1"));
    assertThat(structuredRc).isEqualTo(structuredArgsFrom2SimpleRcsWithOnlyResidue());
    assertThat(eventHandler.isEmpty()).isTrue();
  }

  @Test
  public void testStructureRcOptionsAndConfigs_importedRcs() throws Exception {
    ListMultimap<String, RcChunkOfArgs> structuredRc =
        BlazeOptionHandler.structureRcOptionsAndConfigs(
            eventHandler,
            Arrays.asList("rc1", "rc2"),
            Arrays.asList(
                new ClientOptions.OptionOverride(0, "build", "a"),
                new ClientOptions.OptionOverride(0, "build:config", "b"),
                new ClientOptions.OptionOverride(1, "common", "c"),
                new ClientOptions.OptionOverride(1, "build", "d"),
                new ClientOptions.OptionOverride(1, "build", "e"),
                new ClientOptions.OptionOverride(1, "c1:other", "f"),
                new ClientOptions.OptionOverride(1, "c1:other", "g"),
                new ClientOptions.OptionOverride(0, "build", "h")),
            ImmutableSet.of("build", "c1"));
    assertThat(structuredRc).isEqualTo(structuredArgsFromImportedRcsWithOnlyResidue());
    assertThat(eventHandler.isEmpty()).isTrue();
  }

  @Test
  public void testStructureRcOptionsAndConfigs_badOverrideIndex() throws Exception {
    ListMultimap<String, RcChunkOfArgs> structuredRc =
        BlazeOptionHandler.structureRcOptionsAndConfigs(
            eventHandler,
            Arrays.asList("rc1", "rc2"),
            Arrays.asList(
                new ClientOptions.OptionOverride(0, "build", "a"),
                new ClientOptions.OptionOverride(0, "build:config", "b"),
                new ClientOptions.OptionOverride(2, "c4:other", "z"),
                new ClientOptions.OptionOverride(-1, "c3:other", "q"),
                new ClientOptions.OptionOverride(1, "common", "c"),
                new ClientOptions.OptionOverride(1, "build", "d"),
                new ClientOptions.OptionOverride(1, "build", "e"),
                new ClientOptions.OptionOverride(1, "c1:other", "f"),
                new ClientOptions.OptionOverride(1, "c1:other", "g")),
            ImmutableSet.of("build", "c1"));
    assertThat(structuredRc).isEqualTo(structuredArgsFrom2SimpleRcsWithOnlyResidue());
    assertThat(eventHandler.getEvents())
        .containsAtLeast(
            Event.warn("inconsistency in generated command line args. Ignoring bogus argument\n"),
            Event.warn("inconsistency in generated command line args. Ignoring bogus argument\n"));
  }

  @Test
  public void testParseRcOptions_empty() throws Exception {
    optionHandler.parseRcOptions(eventHandler, ArrayListMultimap.create());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
  }

  @Test
  public void testParseRcOptions_flatRcs_residue() throws Exception {
    optionHandler.parseRcOptions(eventHandler, structuredArgsFrom2SimpleRcsWithOnlyResidue());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).containsExactly("c", "a", "d", "e").inOrder();
  }

  @Test
  public void testParseRcOptions_flatRcs_flags() throws Exception {
    optionHandler.parseRcOptions(eventHandler, structuredArgsFrom2SimpleRcsWithFlags());
    assertThat(eventHandler.getEvents()).isEmpty();
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("common", "foo", "bar").inOrder();
  }

  @Test
  public void testParseRcOptions_importedRcs_residue() throws Exception {
    optionHandler.parseRcOptions(eventHandler, structuredArgsFromImportedRcsWithOnlyResidue());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).containsExactly("c", "a", "d", "e", "h").inOrder();
  }

  @Test
  public void testExpandConfigOptions_configless() throws Exception {
    optionHandler.expandConfigOptions(eventHandler, structuredArgsFrom2SimpleRcsWithOnlyResidue());
    assertThat(parser.getResidue()).isEmpty();
  }

  @Test
  public void testExpandConfigOptions_withConfig() throws Exception {
    parser.parse("--config=config");
    optionHandler.expandConfigOptions(eventHandler, structuredArgsFrom2SimpleRcsWithOnlyResidue());
    assertThat(parser.getResidue()).containsExactly("b");
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly("Found applicable config definition build:config in file rc1: b");
  }

  @Test
  public void testExpandConfigOptions_withPlatformSpecificConfigEnabled() throws Exception {
    parser.parse("--enable_platform_specific_config");
    optionHandler.expandConfigOptions(eventHandler, structuredArgsForDifferentPlatforms());
    switch (OS.getCurrent()) {
      case LINUX:
        assertThat(parser.getResidue()).containsExactly("command_linux");
        break;
      case DARWIN:
        assertThat(parser.getResidue()).containsExactly("command_macos");
        break;
      case WINDOWS:
        assertThat(parser.getResidue()).containsExactly("command_windows");
        break;
      case FREEBSD:
        assertThat(parser.getResidue()).containsExactly("command_freebsd");
        break;
      case OPENBSD:
        assertThat(parser.getResidue()).containsExactly("command_openbsd");
        break;
      default:
        assertThat(parser.getResidue()).isEmpty();
    }
  }

  @Test
  public void testExpandConfigOptions_withPlatformSpecificConfigEnabledInConfig() throws Exception {
    // --enable_platform_specific_config itself will affect the selecting of config sections.
    // Because Bazel expands config sections recursively, we want to make sure it's fine to enable
    // --enable_platform_specific_config via another config section.
    parser.parse("--config=platform_config");
    optionHandler.expandConfigOptions(eventHandler, structuredArgsForDifferentPlatforms());
    switch (OS.getCurrent()) {
      case LINUX:
        assertThat(parser.getResidue()).containsExactly("command_linux");
        break;
      case DARWIN:
        assertThat(parser.getResidue()).containsExactly("command_macos");
        break;
      case WINDOWS:
        assertThat(parser.getResidue()).containsExactly("command_windows");
        break;
      case FREEBSD:
        assertThat(parser.getResidue()).containsExactly("command_freebsd");
        break;
      case OPENBSD:
        assertThat(parser.getResidue()).containsExactly("command_openbsd");
        break;
      default:
        assertThat(parser.getResidue()).isEmpty();
    }
  }

  @Test
  public void testExpandConfigOptions_withPlatformSpecificConfigDisabledInConfig()
      throws Exception {
    parser.parse("--config=platform_config_disabled");
    optionHandler.expandConfigOptions(eventHandler, structuredArgsForDifferentPlatforms());
    assertThat(parser.getResidue()).isEmpty();
  }

  @Test
  public void testExpandConfigOptions_withPlatformSpecificConfigEnabledWhenNothingSpecified()
      throws Exception {
    parser.parse("--enable_platform_specific_config");
    optionHandler.parseRcOptions(eventHandler, ArrayListMultimap.create());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
  }

  @Test
  public void testExpandConfigOptions_platformSpecificConfigOverridesRegardlessOfOrder()
      throws Exception {
    // Platform-specific config options should override non-platform-specific options even when
    // --enable_platform_specific_config appears before the non-platform-specific option in the
    // bazelrc (or is enabled by default).
    ListMultimap<String, RcChunkOfArgs> structuredArgs = ArrayListMultimap.create();
    structuredArgs.put(
        "build",
        new RcChunkOfArgs("rc1", ImmutableList.of("--enable_platform_specific_config")));
    structuredArgs.put(
        "build",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=common_value")));
    structuredArgs.put(
        "build:linux",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=linux_value")));
    structuredArgs.put(
        "build:macos",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=macos_value")));
    structuredArgs.put(
        "build:windows",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=windows_value")));
    structuredArgs.put(
        "build:freebsd",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=freebsd_value")));
    structuredArgs.put(
        "build:openbsd",
        new RcChunkOfArgs("rc1", ImmutableList.of("--test_multiple_string=openbsd_value")));

    optionHandler.parseRcOptions(eventHandler, structuredArgs);
    optionHandler.expandConfigOptions(eventHandler, structuredArgs);

    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    // The platform-specific value should come after the common value, meaning the last value
    // (the platform-specific one) takes precedence for last-write-wins options.
    switch (OS.getCurrent()) {
      case LINUX:
        assertThat(options.getTestMultipleString())
            .containsExactly("common_value", "linux_value")
            .inOrder();
        break;
      case DARWIN:
        assertThat(options.getTestMultipleString())
            .containsExactly("common_value", "macos_value")
            .inOrder();
        break;
      case WINDOWS:
        assertThat(options.getTestMultipleString())
            .containsExactly("common_value", "windows_value")
            .inOrder();
        break;
      case FREEBSD:
        assertThat(options.getTestMultipleString())
            .containsExactly("common_value", "freebsd_value")
            .inOrder();
        break;
      case OPENBSD:
        assertThat(options.getTestMultipleString())
            .containsExactly("common_value", "openbsd_value")
            .inOrder();
        break;
      default:
        assertThat(options.getTestMultipleString()).containsExactly("common_value");
    }
  }

  @Test
  public void testExpandConfigOptions_withConfigForUnapplicableCommand() throws Exception {
    parser.parse("--config=other");
    OptionsParsingException e =
        assertThrows(
            OptionsParsingException.class,
            () ->
                optionHandler.expandConfigOptions(
                    eventHandler, structuredArgsFrom2SimpleRcsWithOnlyResidue()));
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
    assertThat(e).hasMessageThat().contains("Config value 'other' is not defined in any .rc file");
  }

  @Test
  public void testExpandConfigOptions_skippedArgsOrderPreserved() throws Exception {
    ImmutableListMultimap<String, RcChunkOfArgs> rcContent =
        ImmutableListMultimap.of(
            "build:config1",
            new RcChunkOfArgs("rc1", ImmutableList.of("--//f=2", "--//f=3")),
            "build:config2b",
            new RcChunkOfArgs("rc1", ImmutableList.of("--//f=6")),
            "build:config2",
            new RcChunkOfArgs("rc1", ImmutableList.of("--config=config2a", "--config=config2b")),
            "build:config2a",
            new RcChunkOfArgs("rc1", ImmutableList.of("--//f=5")));
    parser.parse(
        "--test_multiple_string=1",
        "--//f=1",
        "--test_multiple_string=2",
        "--config=config1",
        "--test_multiple_string=3",
        "--//f=4",
        "--test_multiple_string=4",
        "--config=config2",
        "--test_multiple_string=5",
        "--//f=7",
        "--test_multiple_string=6");
    optionHandler.expandConfigOptions(eventHandler, rcContent);

    assertThat(parser.getSkippedArgs())
        .containsExactly(
            "--//f=1", "--//f=2", "--//f=3", "--//f=4", "--//f=5", "--//f=6", "--//f=7")
        .inOrder();

    // Verify that the order of non-skipped args is as expected and that skipped args are not
    // reported as parsed.
    assertThat(
            parser.asListOfCanonicalOptions().stream()
                .map(ParsedOptionDescription::getCanonicalForm)
                .collect(toImmutableList()))
        .containsExactly(
            "--test_multiple_string=1",
            "--test_multiple_string=2",
            "--config=config1",
            "--test_multiple_string=3",
            "--test_multiple_string=4",
            "--config=config2",
            "--config=config2a",
            "--config=config2b",
            "--test_multiple_string=5",
            "--test_multiple_string=6")
        .inOrder();
    assertThat(
            parser.asCompleteListOfParsedOptions().stream()
                .map(ParsedOptionDescription::getCanonicalForm)
                .collect(toImmutableList()))
        .containsExactly(
            "--test_multiple_string=1",
            "--test_multiple_string=2",
            "--config=config1",
            "--test_multiple_string=3",
            "--test_multiple_string=4",
            "--config=config2",
            "--config=config2a",
            "--config=config2b",
            "--test_multiple_string=5",
            "--test_multiple_string=6")
        .inOrder();
  }

  @Test
  public void testUndefinedConfig() throws Exception {
    parser.parse("--config=invalid");
    OptionsParsingException e =
        assertThrows(
            OptionsParsingException.class,
            () -> optionHandler.expandConfigOptions(eventHandler, ArrayListMultimap.create()));
    assertThat(e)
        .hasMessageThat()
        .contains("Config value 'invalid' is not defined in any .rc file");
  }

  @Test
  public void testExpandConfigOptions_emptyConfig() throws Exception {
    parser.parse("--config=empty");
    ListMultimap<String, RcChunkOfArgs> rcContent = ArrayListMultimap.create();
    rcContent.put("common:empty", new RcChunkOfArgs("rc1", ImmutableList.of()));

    optionHandler.expandConfigOptions(eventHandler, rcContent);

    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly("Found applicable config definition common:empty in file rc1: ");
  }

  @Test
  public void testParseOptions_argless() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of("build"), eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
  }

  @Test
  public void testParseOptions_residue() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of("build", "res"), eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).contains("res");
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
  }

  @Test
  public void testParseOptions_explicitOption() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of("build", "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("explicit");
  }

  @Test
  public void testParseOptions_rcOption() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc_a",
                "--default_override=0:build=--test_multiple_string=rc_b",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    // Check that multiple options in the same rc chunk are collapsed into 1 announce_rc entry.
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc_a --test_multiple_string=rc_b");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("rc_a", "rc_b");
  }

  @Test
  public void testParseOptions_multipleRcs() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc1_a",
                "--default_override=1:build=--test_multiple_string=rc2",
                "--default_override=0:build=--test_multiple_string=rc1_b",
                "--rc_source=/somewhere/.blazerc",
                "--rc_source=/some/other/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_a",
            "Reading rc options for 'build' from /some/other/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc2",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_b");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("rc1_a", "rc2", "rc1_b").inOrder();
  }

  @Test
  public void testParseOptions_multipleRcsWithMultipleCommands() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc1_a",
                "--default_override=1:build=--test_multiple_string=rc2",
                "--default_override=1:common=--test_multiple_string=rc2_common",
                "--default_override=0:build=--test_multiple_string=rc1_b",
                "--default_override=0:common=--test_multiple_string=rc1_common",
                "--rc_source=/somewhere/.blazerc",
                "--rc_source=/some/other/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /some/other/.blazerc:\n"
                + "  Inherited 'common' options: --test_multiple_string=rc2_common",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  Inherited 'common' options: --test_multiple_string=rc1_common",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_a",
            "Reading rc options for 'build' from /some/other/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc2",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_b");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc2_common", "rc1_common", "rc1_a", "rc2", "rc1_b")
        .inOrder();
  }

  @Test
  public void testParseOptions_rcOptionAndExplicit() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("rc", "explicit").inOrder();
  }

  @Test
  public void testParseOptions_multiCommandRcOptionAndExplicit() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc_build_1",
                "--default_override=0:common=--test_multiple_string=rc_common",
                "--default_override=0:build=--test_multiple_string=rc_build_2",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  Inherited 'common' options: --test_multiple_string=rc_common",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc_build_1"
                + " --test_multiple_string=rc_build_2");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc_common", "rc_build_1", "rc_build_2", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_multipleRcsWithMultipleCommandsPlusExplicitOption() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc1_a",
                "--default_override=1:build=--test_multiple_string=rc2",
                "--test_multiple_string=explicit",
                "--default_override=1:common=--test_multiple_string=rc2_common",
                "--default_override=0:build=--test_multiple_string=rc1_b",
                "--default_override=0:common=--test_multiple_string=rc1_common",
                "--rc_source=/somewhere/.blazerc",
                "--rc_source=/some/other/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /some/other/.blazerc:\n"
                + "  Inherited 'common' options: --test_multiple_string=rc2_common",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  Inherited 'common' options: --test_multiple_string=rc1_common",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_a",
            "Reading rc options for 'build' from /some/other/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc2",
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc1_b");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc2_common", "rc1_common", "rc1_a", "rc2", "rc1_b", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_explicitConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit",
                "--config=conf"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --test_multiple_string=rc",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config");

    // "config" is expanded from --config=conf, which occurs last.
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc", "explicit", "config")
        .inOrder();
  }

  @Test
  public void testParseOptions_explicitEmptyConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:common:empty=",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit",
                "--config=empty"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition common:empty in file /somewhere/.blazerc: ");

    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("explicit");
  }

  @Test
  public void testParseOptions_rcSpecifiedConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=conf",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --config=conf --test_multiple_string=rc",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config");

    // "config" is expanded from --config=conf, which occurs before the explicit mention of "rc".
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("config", "rc", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_configPolicy_prepend() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            """
            Reading rc options for 'build' from /somewhere/.blazerc:
              'build' options: --test_multiple_string=rc\
            """,
            "Invocation policy prepended options: --config=conf",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config")
        .inOrder();

    // Equivalent to "build --config=conf --test_multiple_string=explicit": the config expansion
    // comes after rc options but before the explicit command line options.
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc", "config", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_configPolicy_append() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.APPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            """
            Reading rc options for 'build' from /somewhere/.blazerc:
              'build' options: --test_multiple_string=rc\
            """,
            "Invocation policy appended options: --config=conf",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config")
        .inOrder();

    // Equivalent to "build --test_multiple_string=explicit --config=conf": the config expansion
    // comes after the explicit command line options.
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("rc", "explicit", "config")
        .inOrder();
  }

  @Test
  public void testParseOptions_configPolicy_prependOverriddenByExplicitOption() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--test_string=fromConf",
                "--rc_source=/somewhere/.blazerc",
                "--test_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getOptions(TestOptions.class).getTestString()).isEqualTo("explicit");
  }

  @Test
  public void testParseOptions_configPolicy_appendOverridesExplicitOption() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.APPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--test_string=fromConf",
                "--rc_source=/somewhere/.blazerc",
                "--test_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    // Same warning as when the user passes a trailing --config that overrides an earlier option.
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "option '--config=conf' (source Invocation policy) was expanded and now overrides"
                    + " the explicit option --test_string=explicit with --test_string=fromConf"));
    assertThat(parser.getOptions(TestOptions.class).getTestString()).isEqualTo("fromConf");
  }

  @Test
  public void testParseOptions_configPolicy_multiplePoliciesInOrder() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("pre1").setOrder(ConfigPolicy.Order.PREPEND))
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("post1").setOrder(ConfigPolicy.Order.APPEND))
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("pre2").setOrder(ConfigPolicy.Order.PREPEND))
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("post2").setOrder(ConfigPolicy.Order.APPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:pre1=--test_multiple_string=pre1",
                "--default_override=0:build:pre2=--test_multiple_string=pre2",
                "--default_override=0:build:post1=--test_multiple_string=post1",
                "--default_override=0:build:post2=--test_multiple_string=post2",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsAtLeast(
            "Invocation policy prepended options: --config=pre1 --config=pre2",
            "Invocation policy appended options: --config=post1 --config=post2");
    assertThat(parser.getOptions(TestOptions.class).getTestMultipleString())
        .containsExactly("pre1", "pre2", "explicit", "post1", "post2")
        .inOrder();
  }

  @Test
  public void testParseOptions_configPolicy_recursiveConfig() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--default_override=0:build:conf=--config=other",
                "--default_override=0:build:other=--test_multiple_string=other",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getOptions(TestOptions.class).getTestMultipleString())
        .containsExactly("config", "other", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_configPolicy_reportedAsExplicitCommandLineOption() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("conf").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();

    // The --config added by policy is reported like an explicit command line option (and so shows
    // up in the "original" command line published to BEP), attributed to invocation policy.
    ImmutableList<ParsedOptionDescription> commandLineOptions =
        parser.asListOfExplicitOptions().stream()
            .filter(o -> o.getPriority().getPriorityCategory() == PriorityCategory.COMMAND_LINE)
            // Ignore the options the client uses to pass rc contents to the server.
            .filter(
                o ->
                    !ImmutableSet.of("default_override", "rc_source")
                        .contains(o.getOptionDefinition().getOptionName()))
            .collect(toImmutableList());
    assertThat(commandLineOptions.stream().map(ParsedOptionDescription::getCanonicalForm))
        .containsExactly("--config=conf", "--test_multiple_string=explicit")
        .inOrder();
    assertThat(commandLineOptions.get(0).getSource()).isEqualTo("Invocation policy");
    assertThat(commandLineOptions.get(1).getSource()).isEqualTo("command line options");
  }

  @Test
  public void testParseOptions_configPolicy_nonAsciiName() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("cönf🌱").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                unicodeToInternal(
                    "--default_override=0:build:cönf🌱=--test_multiple_string=config"),
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isTrue();
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .contains(unicodeToInternal("Invocation policy prepended options: --config=cönf🌱"));
    assertThat(parser.getOptions(TestOptions.class).getTestMultipleString())
        .containsExactly("config");
  }

  @Test
  public void testParseOptions_configPolicy_undefinedConfigIsAnError() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(
                ConfigPolicy.newBuilder().setName("invalid").setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of("build", "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isFalse();
    assertThat(exitCode.getFailureDetail().getMessage())
        .contains("Config value 'invalid' is not defined in any .rc file");
  }

  @Test
  public void testParseOptions_configPolicy_missingNameIsAnError() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(ConfigPolicy.newBuilder().setOrder(ConfigPolicy.Order.PREPEND))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of("build"), eventHandler, ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isFalse();
    assertThat(exitCode.getFailureDetail().getMessage())
        .contains("Invocation policy config_policies entry is missing a name");
  }

  @Test
  public void testParseOptions_configPolicy_undefinedOrderIsAnError() throws Exception {
    setUpWithInvocationPolicy(
        InvocationPolicy.newBuilder()
            .addConfigPolicies(ConfigPolicy.newBuilder().setName("conf"))
            .build());
    DetailedExitCode exitCode =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--test_multiple_string=config",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(exitCode.isSuccess()).isFalse();
    assertThat(exitCode.getFailureDetail().getMessage())
        .contains(
            "Invocation policy config_policies entry for config 'conf' has an undefined order");
  }

  @Test
  public void testParseOptions_recursiveConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=conf",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:other=--test_multiple_string=other",
                "--default_override=0:build:conf=--test_multiple_string=config1",
                "--default_override=0:build:conf=--config=other",
                "--default_override=0:common:other=--test_multiple_string=othercommon",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --config=conf --test_multiple_string=rc",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config1 --config=other",
            "Found applicable config definition common:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=othercommon",
            "Found applicable config definition build:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=other");

    // The 2nd config, --config=other, is added by --config=conf after conf adds its own value.
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly("config1", "othercommon", "other", "rc", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_recursiveConfigWithDifferentTokens() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:other=--test_multiple_string=other",
                "--default_override=0:build:conf=--test_multiple_string=config1",
                "--default_override=0:build:conf=--config",
                "--default_override=0:build:conf=other",
                "--rc_source=/somewhere/.blazerc",
                "--config=conf"),
            eventHandler,
            ImmutableList.builder());

    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.error(
                "In file /somewhere/.blazerc, the definition of config conf expands to another "
                    + "config that either has no value or is not in the form --config=value. For "
                    + "recursive config definitions, please do not provide the value in a "
                    + "separate token, such as in the form '--config value'."));
  }

  @Test
  public void testParseOptions_complexConfigOrder() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--test_multiple_string=rc1",
                "--default_override=0:build=--config=foo",
                "--default_override=0:build=--test_multiple_string=rc2",
                "--default_override=0:common:baz=--test_multiple_string=baz1",
                "--default_override=0:build:baz=--test_multiple_string=baz2",
                "--default_override=0:common:foo=--test_multiple_string=foo1",
                "--default_override=0:common:foo=--config=bar",
                "--default_override=0:build:foo=--test_multiple_string=foo3",
                "--default_override=0:common:foo=--test_multiple_string=foo2",
                "--default_override=0:build:foo=--test_multiple_string=foo4",
                "--default_override=0:common:bar=--test_multiple_string=bar1",
                "--default_override=0:build:bar=--test_multiple_string=bar2",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit1",
                "--config=baz",
                "--test_multiple_string=explicit2"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n  'build' options: "
                + "--test_multiple_string=rc1 --config=foo --test_multiple_string=rc2",
            "Found applicable config definition common:foo in file /somewhere/.blazerc: "
                + "--test_multiple_string=foo1 --config=bar --test_multiple_string=foo2",
            "Found applicable config definition common:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar1",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar2",
            "Found applicable config definition build:foo in file /somewhere/.blazerc: "
                + "--test_multiple_string=foo3 --test_multiple_string=foo4",
            "Found applicable config definition common:baz in file /somewhere/.blazerc: "
                + "--test_multiple_string=baz1",
            "Found applicable config definition build:baz in file /somewhere/.blazerc: "
                + "--test_multiple_string=baz2");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly(
            "rc1",
            "foo1",
            "bar1",
            "bar2",
            "foo2",
            "foo3",
            "foo4",
            "rc2",
            "explicit1",
            "baz1",
            "baz2",
            "explicit2")
        .inOrder();
  }

  @Test
  public void testParseOptions_repeatSubConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=foo",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:foo=--test_multiple_string=foo",
                "--default_override=0:build:foo=--config=bar",
                "--default_override=0:build:foo=--config=bar",
                "--default_override=0:build:bar=--test_multiple_string=bar",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [bar]. For repeatable flags, "
                    + "repeats are counted twice and may lead to unexpected behavior."));
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --config=foo --test_multiple_string=rc",
            "Found applicable config definition build:foo in file /somewhere/.blazerc: "
                + "--test_multiple_string=foo --config=bar --config=bar",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    // Bar is repeated, since it was included twice.
    assertThat(options.getTestMultipleString())
        .containsExactly("foo", "bar", "bar", "rc", "explicit")
        .inOrder();
  }

  @Test
  public void testParseOptions_repeatConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=--test_multiple_string=foo",
                "--default_override=0:build:foo=--config=bar",
                "--default_override=0:build:bar=--test_multiple_string=bar",
                "--default_override=0:build:baz=--test_multiple_string=baz",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=baz",
                "--config=foo",
                "--config=bar"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [foo, bar]. For repeatable "
                    + "flags, repeats are counted twice and may lead to unexpected behavior."));
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition build:foo in file /somewhere/.blazerc: "
                + "--test_multiple_string=foo --config=bar",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar",
            "Found applicable config definition build:baz in file /somewhere/.blazerc: "
                + "--test_multiple_string=baz",
            "Found applicable config definition build:foo in file /somewhere/.blazerc: "
                + "--test_multiple_string=foo --config=bar",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar",
            "Found applicable config definition build:bar in file /somewhere/.blazerc: "
                + "--test_multiple_string=bar");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    // Bar is repeated, since it was included twice.
    assertThat(options.getTestMultipleString())
        .containsExactly("foo", "bar", "baz", "foo", "bar", "bar")
        .inOrder();
  }

  @Test
  public void testParseOptions_repeatConfigWithoutRepeatableFlags() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=foo",
                "--default_override=0:build=--test_string=rc",
                "--default_override=0:build:foo=--test_string=foo",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(eventHandler.getEvents()).isEmpty();
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    // The result is the same as if foo had only been expanded on the command line.
    assertThat(options.getTestString()).isEqualTo("foo");
  }

  @Test
  public void testParseOptions_repeatSubConfigWithoutRepeatableFlags() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=--test_multiple_string=foo",
                "--default_override=0:build:foo=--config=baz",
                "--default_override=0:build:bar=--config=baz",
                "--default_override=0:build:baz=--test_string=baz",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=bar"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    // The repeatable flag set by foo can't have been set by baz as bar doesn't result in one.
    assertThat(eventHandler.getEvents()).isEmpty();
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString()).containsExactly("foo");
    assertThat(options.getTestString()).isEqualTo("baz");
  }

  @Test
  public void testParseOptions_repeatConfigWithExpansionToRepeatableFlag() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=--test_expansion_to_repeatable",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=foo"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [foo]. For repeatable flags, "
                    + "repeats are counted twice and may lead to unexpected behavior."));
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly(
            "expandedFirstValue",
            "expandedSecondValue",
            "expandedFirstValue",
            "expandedSecondValue")
        .inOrder();
  }

  @Test
  public void testParseOptions_repeatConfigWithImplicitRequirement() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=--test_implicit_requirement=foo",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=foo"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    // The implicit requirements of an option may be repeatable.
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [foo]. For repeatable flags, "
                    + "repeats are counted twice and may lead to unexpected behavior."));
  }

  @Test
  public void testParseOptions_repeatConfigWithStarlarkFlag() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=--//f=foo",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=foo"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    // The Starlark flag may be repeatable.
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [foo]. For repeatable flags, "
                    + "repeats are counted twice and may lead to unexpected behavior."));
    assertThat(parser.getSkippedArgs()).containsExactly("--//f=foo", "--//f=foo").inOrder();
  }

  @Test
  public void testParseOptions_repeatConfigWithResidue() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:foo=foo",
                "--rc_source=/somewhere/.blazerc",
                "--config=foo",
                "--config=foo"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [foo]. For repeatable flags, "
                    + "repeats are counted twice and may lead to unexpected behavior."));
    assertThat(parser.getResidue()).containsExactly("foo", "foo").inOrder();
  }

  @Test
  public void testParseOptions_configCycleLength1() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=foo",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:foo=--test_multiple_string=foo",
                "--default_override=0:build:foo=--config=foo",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "Config expansion has a cycle: config value foo expands to itself, see "
                    + "inheritance chain [foo]"));
  }

  @Test
  public void testParseOptions_configCycleLength2() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=foo",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:foo=--test_multiple_string=foo",
                "--default_override=0:build:foo=--config=bar",
                "--default_override=0:build:bar=--test_multiple_string=bar",
                "--default_override=0:build:bar=--config=foo",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "Config expansion has a cycle: config value foo expands to itself, see "
                    + "inheritance chain [foo, bar]"));
  }

  @Test
  public void testParseOptions_recursiveConfigWasAlreadyPresent() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build=--config=other",
                "--default_override=0:build=--config=conf",
                "--default_override=0:build=--test_multiple_string=rc",
                "--default_override=0:build:other=--test_multiple_string=other",
                "--default_override=0:build:conf=--test_multiple_string=config1",
                "--default_override=0:build:conf=--config=other",
                "--default_override=0:common:other=--test_multiple_string=othercommon",
                "--rc_source=/somewhere/.blazerc",
                "--test_multiple_string=explicit"),
            eventHandler,
            ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "The following configs were expanded more than once: [other]. For repeatable "
                    + "flags, repeats are counted twice and may lead to unexpected behavior."));

    // The 2nd config, --config=other, is expanded twice at the same time as --config=conf,
    // both initially present. The "common" definition is therefore first. other is expanded twice.
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Reading rc options for 'build' from /somewhere/.blazerc:\n"
                + "  'build' options: --config=other --config=conf --test_multiple_string=rc",
            "Found applicable config definition common:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=othercommon",
            "Found applicable config definition build:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=other",
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_multiple_string=config1 --config=other",
            "Found applicable config definition common:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=othercommon",
            "Found applicable config definition build:other in file /somewhere/.blazerc: "
                + "--test_multiple_string=other");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly(
            "othercommon", "other", "config1", "othercommon", "other", "rc", "explicit")
        .inOrder();
  }

  private static final ImmutableList<String> GREEK_ALPHABET_CHAIN =
      ImmutableList.of(
          "--default_override=0:build:alpha=--test_multiple_string=alpha",
          "--default_override=0:build:alpha=--config=beta",
          "--default_override=0:build:beta=--test_multiple_string=beta",
          "--default_override=0:build:beta=--config=gamma",
          "--default_override=0:build:gamma=--test_multiple_string=gamma",
          "--default_override=0:build:gamma=--config=delta",
          "--default_override=0:build:delta=--test_multiple_string=delta",
          "--default_override=0:build:delta=--config=epsilon",
          "--default_override=0:build:epsilon=--test_multiple_string=epsilon",
          "--default_override=0:build:epsilon=--config=zeta",
          "--default_override=0:build:zeta=--test_multiple_string=zeta",
          "--default_override=0:build:zeta=--config=eta",
          "--default_override=0:build:eta=--test_multiple_string=eta",
          "--default_override=0:build:eta=--config=theta",
          "--default_override=0:build:theta=--test_multiple_string=theta",
          "--default_override=0:build:theta=--config=iota",
          "--default_override=0:build:iota=--test_multiple_string=iota",
          "--default_override=0:build:iota=--config=kappa",
          "--default_override=0:build:kappa=--test_multiple_string=kappa",
          "--default_override=0:build:kappa=--config=lambda",
          "--default_override=0:build:lambda=--test_multiple_string=lambda",
          "--default_override=0:build:lambda=--config=mu",
          "--default_override=0:build:mu=--test_multiple_string=mu");

  @Test
  public void testParseOptions_longChain() {
    ImmutableList<String> args =
        ImmutableList.<String>builder()
            .add("build")
            .addAll(GREEK_ALPHABET_CHAIN)
            .add("--rc_source=/somewhere/.blazerc")
            .add("--config=alpha")
            .build();

    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition build:alpha in file /somewhere/.blazerc: "
                + "--test_multiple_string=alpha --config=beta",
            "Found applicable config definition build:beta in file /somewhere/.blazerc: "
                + "--test_multiple_string=beta --config=gamma",
            "Found applicable config definition build:gamma in file /somewhere/.blazerc: "
                + "--test_multiple_string=gamma --config=delta",
            "Found applicable config definition build:delta in file /somewhere/.blazerc: "
                + "--test_multiple_string=delta --config=epsilon",
            "Found applicable config definition build:epsilon in file /somewhere/.blazerc: "
                + "--test_multiple_string=epsilon --config=zeta",
            "Found applicable config definition build:zeta in file /somewhere/.blazerc: "
                + "--test_multiple_string=zeta --config=eta",
            "Found applicable config definition build:eta in file /somewhere/.blazerc: "
                + "--test_multiple_string=eta --config=theta",
            "Found applicable config definition build:theta in file /somewhere/.blazerc: "
                + "--test_multiple_string=theta --config=iota",
            "Found applicable config definition build:iota in file /somewhere/.blazerc: "
                + "--test_multiple_string=iota --config=kappa",
            "Found applicable config definition build:kappa in file /somewhere/.blazerc: "
                + "--test_multiple_string=kappa --config=lambda",
            "Found applicable config definition build:lambda in file /somewhere/.blazerc: "
                + "--test_multiple_string=lambda --config=mu",
            "Found applicable config definition build:mu in file /somewhere/.blazerc: "
                + "--test_multiple_string=mu");
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly(
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
            "lambda", "mu")
        .inOrder();
    // Expect only one warning, we don't want multiple warnings for the same chain.
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "There is a recursive chain of configs 12 configs long: [alpha, beta, gamma, "
                    + "delta, epsilon, zeta, eta, theta, iota, kappa, lambda, mu]. This seems "
                    + "excessive, and might be hiding errors."));
  }

  @Test
  public void testParseOptions_2LongChains() {
    ImmutableList<String> args =
        ImmutableList.<String>builder()
            .add("build")
            .addAll(GREEK_ALPHABET_CHAIN)
            .add("--rc_source=/somewhere/.blazerc")
            .add("--config=alpha")
            .add("--config=gamma")
            .build();

    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getResidue()).isEmpty();

    // Expect the second --config=gamma to have started a second chain, and get warnings about both.
    TestOptions options = parser.getOptions(TestOptions.class);
    assertThat(options).isNotNull();
    assertThat(options.getTestMultipleString())
        .containsExactly(
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
            "lambda", "mu", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
            "lambda", "mu")
        .inOrder();
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "There is a recursive chain of configs 12 configs long: [alpha, beta, gamma, "
                    + "delta, epsilon, zeta, eta, theta, iota, kappa, lambda, mu]. This seems "
                    + "excessive, and might be hiding errors."),
            Event.warn(
                "There is a recursive chain of configs 10 configs long: [gamma, delta, epsilon, "
                    + "zeta, eta, theta, iota, kappa, lambda, mu]. This seems excessive, "
                    + "and might be hiding errors."),
            Event.warn(
                "The following configs were expanded more than once: [gamma, delta, epsilon, zeta, "
                    + "eta, theta, iota, kappa, lambda, mu]. For repeatable flags, repeats are "
                    + "counted twice and may lead to unexpected behavior."));
  }

  @Test
  public void testWarningFlag() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--unconditional_warning",
                "You are forcing this warning to print for no apparent reason"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn("You are forcing this warning to print for no apparent reason"));
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
  }

  @Test
  public void testWarningFlag_byConfig_notTriggered() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--default_override=0:build:conf=--unconditional_warning="
                    + "config \"conf\" is deprecated, please stop using!",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes()).isEmpty();
  }

  @Test
  public void testWarningFlag_byConfig_triggered() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--config=conf",
                "--default_override=0:build:conf=--unconditional_warning="
                    + "config \"conf\" is deprecated, please stop using!",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .containsExactly(Event.warn("config \"conf\" is deprecated, please stop using!"));
    assertThat(parser.getResidue()).isEmpty();
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--unconditional_warning=config \"conf\" is deprecated, please stop using!");
  }

  @Test
  public void testConfigAfterExplicit() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--test_string=explicitValue",
                "--config=conf",
                "--default_override=0:build:conf=--test_string=fromConf",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    TestOptions parseResult = parser.getOptions(TestOptions.class);
    // In the in-place expansion, the config's expansion has precedence, but issues a warning since
    // users might not know that their explicit value was overridden.
    assertThat(eventHandler.getEvents())
        .containsExactly(
            Event.warn(
                "option '--config=conf' (source command line options) was expanded and now "
                    + "overrides the explicit option --test_string=explicitValue with "
                    + "--test_string=fromConf"));
    assertThat(parseResult.getTestString()).isEqualTo("fromConf");
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_string=fromConf");
  }

  @Test
  public void testExplicitOverridesConfig() {
    DetailedExitCode unused =
        optionHandler.parseOptions(
            ImmutableList.of(
                "build",
                "--config=conf",
                "--test_string=explicitValue",
                "--default_override=0:build:conf=--test_string=fromConf",
                "--rc_source=/somewhere/.blazerc"),
            eventHandler,
            ImmutableList.builder());
    TestOptions parseResult = parser.getOptions(TestOptions.class);
    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(parseResult.getTestString()).isEqualTo("explicitValue");
    assertThat(optionHandler.getRcfileNotes())
        .containsExactly(
            "Found applicable config definition build:conf in file /somewhere/.blazerc: "
                + "--test_string=fromConf");
  }

  @Test
  public void testParseOptions_startupOptionAfterCommand() throws Exception {
    for (String flag :
        ImmutableList.of(
            "--host_jvm_args=-Xmx1g",
            "--nobatch",
            "--nohost_jvm_debug",
            "--ignore_all_rc_files",
            "--noignore_all_rc_files",
            "--bazelrc=/somewhere/.bazelrc",
            "--nosystem_rc")) {
      String flagName = flag.contains("=") ? flag.substring(0, flag.indexOf('=')) : flag;
      StoredEventHandler localEvents = new StoredEventHandler();
      DetailedExitCode exitCode =
          optionHandler.parseOptions(
              ImmutableList.of("build", flag), localEvents, ImmutableList.builder());
      assertThat(exitCode.isSuccess()).isFalse();
      String expectedMessage =
          String.format(
              "Unrecognized option: %s (%s is a startup option and must appear before the"
                  + " 'build' command)",
              flag, flagName);
      assertThat(exitCode.getFailureDetail().getMessage())
          .isEqualTo("Error parsing options: " + expectedMessage);
      assertThat(localEvents.getEvents())
          .containsExactly(
              Event.error(flag + " :: " + expectedMessage)
                  .withTag(BlazeOptionHandler.BAD_OPTION_TAG));
    }

    // Separate-token argument (--host_jvm_args -Xmx1g) and command spellcheck suppression
    // (--nobatch with BuildRequestOptions registered, which would otherwise suggest --nobuild).
    BlazeOptionHandlerTestHelper helperWithBuildOptions =
        new BlazeOptionHandlerTestHelper(
            ImmutableList.of(
                TestOptions.class,
                CommonCommandOptions.class,
                ClientOptions.class,
                BuildRequestOptions.class),
            /* allowResidue= */ true,
            /* aliasFlag= */ null,
            /* skipStarlarkPrefixes= */ true,
            InvocationPolicy.getDefaultInstance());
    DetailedExitCode noEqualsExit =
        optionHandler.parseOptions(
            ImmutableList.of("build", "--host_jvm_args", "-Xmx1g"),
            eventHandler,
            ImmutableList.builder());
    assertThat(noEqualsExit.getFailureDetail().getMessage())
        .isEqualTo(
            "Error parsing options: Unrecognized option: --host_jvm_args (--host_jvm_args is a"
                + " startup option and must appear before the 'build' command)");
    DetailedExitCode spellcheckExit =
        helperWithBuildOptions
            .getOptionHandler()
            .parseOptions(
                ImmutableList.of("build", "--nobatch"),
                helperWithBuildOptions.getEventHandler(),
                ImmutableList.builder());
    assertThat(spellcheckExit.getFailureDetail().getMessage())
        .isEqualTo(
            "Error parsing options: Unrecognized option: --nobatch (--nobatch is a startup"
                + " option and must appear before the 'build' command)");
  }

  @Test
  public void testParseOptions_nonStartupOrHiddenOptionAfterCommand() {
    for (String flag :
        ImmutableList.of(
            "--completely_unknown_option=foo",
            "--no",
            "--nohost_jvm_args",
            "--nobazelrc",
            "--workspace_directory=/tmp")) {
      StoredEventHandler localEvents = new StoredEventHandler();
      DetailedExitCode exitCode =
          optionHandler.parseOptions(
              ImmutableList.of("build", flag), localEvents, ImmutableList.builder());
      assertThat(exitCode.isSuccess()).isFalse();
      assertThat(exitCode.getFailureDetail().getMessage())
          .isEqualTo("Error parsing options: Unrecognized option: " + flag);
    }
  }
}
