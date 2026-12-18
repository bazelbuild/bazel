// Copyright 2020 The Bazel Authors. All rights reserved.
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
import static com.google.devtools.build.lib.runtime.BlazeOptionHandler.BAD_OPTION_TAG;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.config.CoreOptionConverters;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.TestOptions;
import java.util.Map;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests --flag_alias functionality in {@link BlazeOptionHandler}. */
@RunWith(JUnit4.class)
public final class FlagAliasTest {

  private StoredEventHandler eventHandler;
  private OptionsParser parser;
  private BlazeOptionHandler optionHandler;

  @Before
  public void setUp() throws Exception {
    ImmutableList<Class<? extends OptionsBase>> optionsClasses =
        ImmutableList.of(
            TestOptions.class, CommonCommandOptions.class, ClientOptions.class, CoreOptions.class);

    BlazeOptionHandlerTestHelper helper =
        new BlazeOptionHandlerTestHelper(
            optionsClasses,
            /* allowResidue= */ true,
            /* aliasFlag= */ CoreOptionConverters.BLAZE_ALIASING_FLAG,
            /* skipStarlarkPrefixes= */ true,
            InvocationPolicy.getDefaultInstance());
    eventHandler = helper.getEventHandler();
    parser = helper.getOptionsParser();
    optionHandler = helper.getOptionHandler();
  }

  @Test
  public void useAliasWithNonStarlarkFlag() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=foo=bar: --flag_alias only supports Starlark"
                    + " build settings."));
  }

  @Test
  public void useAliasWithValueAssignment() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=//bar=7");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=foo=//bar=7: --flag_alias does not support flag"
                    + " value assignment."));
  }

  @Test
  public void useAliasWithInvalidName() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=bad$foo=//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=bad$foo=//bar: bad$foo should only consist of"
                    + " word characters to be a valid alias name."));
  }

  @Test
  public void useAliasWithoutEqualsInValue() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=foo: Flag alias definitions must be in"
                    + " the form of a 'name=label' assignment"));
  }

  @Test
  public void useAliasWithoutEqualsInArg() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias", "foo=//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
  }

  @Test
  public void useAliasWithBooleanSyntax() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=//bar", "--foo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getSkippedArgs()).contains("--//bar");
  }

  @Test
  public void useAliasWithNoBooleanSyntax() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=//bar", "--nofoo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--no//bar");
  }

  @Test
  public void useAliasWithNoBooleanSyntaxAndValue() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=//bar", "--nofoo=1");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    // Whether the value or the "no" prefix is at fault is only known after loading the flag.
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--no//bar=1");
  }

  @Test
  public void useNegatedAliasNameForSameFlag() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=foo=//bar",
            "--flag_alias=nofoo=//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                    "--flag_alias=nofoo=//bar :: Aliases foo and nofoo both map to //bar, so"
                        + " --nofoo would set it to true rather than false. --flag_alias=foo=//bar"
                        + " alone supports both --foo and --nofoo.")
                .withTag(BAD_OPTION_TAG));
  }

  @Test
  public void useNegatedAliasWithNegatedStarlarkFlag_nextToPositiveAlias() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=foo=//bar",
            "--flag_alias=nofoo=no//bar",
            "--foo",
            "--nofoo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--//bar", "--no//bar").inOrder();
  }

  @Test
  public void exactAliasTakesPrecedenceOverNoBooleanSyntax() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=thing=//bar",
            "--flag_alias=nothing=//baz",
            "--nothing");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--//baz");
  }

  @Test
  public void useNegatedAliasWithNegatedStarlarkFlag() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=nofoo=no//bar", "--nofoo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--no//bar");
    assertThat(parser.getOptions(CoreOptions.class).getCommandLineFlagAliases())
        .containsExactly(Map.entry("foo", Label.parseCanonicalUnchecked("//bar")));
  }

  @Test
  public void useNegatedAliasWithNegatedExternalStarlarkFlag() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=nofoo=no@repo//bar:baz",
            "--nofoo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--no@repo//bar:baz");
    assertThat(parser.getOptions(CoreOptions.class).getCommandLineFlagAliases())
        .containsExactly(Map.entry("foo", Label.parseCanonicalUnchecked("@repo//bar:baz")));
  }

  @Test
  public void useNegatedAliasWithNegatedStarlarkFlag_alsoAliasesPositiveForm() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=nofoo=no//bar", "--foo");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.hasErrors()).isFalse();
    assertThat(parser.getSkippedArgs()).containsExactly("--//bar");
  }

  @Test
  public void useNonNegatedAliasWithNegatedStarlarkFlag() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=no//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=foo=no//bar: --flag_alias cannot invert a"
                    + " boolean Starlark build setting. Use --flag_alias=foo=//bar instead, which"
                    + " supports both --foo and --nofoo."));
  }

  @Test
  public void useBareNoAliasWithNegatedStarlarkFlag() {
    ImmutableList<String> args =
        ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "--flag_alias=no=no//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(
            Event.error(
                "While parsing option --flag_alias=no=no//bar: no is not a valid alias name for"
                    + " the negated form of a Starlark build setting."));
  }

  @Test
  public void lastRepeatMappingTakesPrecedence() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=foo=//bar",
            "--foo",
            "--flag_alias=foo=//baz",
            "--foo");
    ImmutableList<String> expectedSkippedArgs = ImmutableList.of("--//bar", "--//baz");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getSkippedArgs()).isEqualTo(expectedSkippedArgs);
  }

  @Test
  public void setAliasInRcFile_useInRcFile() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--default_override=0:build=--flag_alias=foo=//bar",
            "--default_override=0:build=--foo",
            "--rc_source=/somewhere/.blazerc");
    ImmutableList<String> expectedSkippedArgs = ImmutableList.of("--//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getSkippedArgs()).isEqualTo(expectedSkippedArgs);
  }

  @Test
  public void setAliasInRcFile_useOnCommandLine() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--default_override=0:build=--flag_alias=foo=//bar",
            "--rc_source=/somewhere/.blazerc",
            "--foo");
    ImmutableList<String> expectedSkippedArgs = ImmutableList.of("--//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getSkippedArgs()).isEqualTo(expectedSkippedArgs);
  }

  @Test
  public void setAliasOnCommandLine_useOnCommandLine() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--flag_alias=foo=//bar", "--foo=7");
    ImmutableList<String> expectedSkippedArgs = ImmutableList.of("--//bar=7");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(parser.getSkippedArgs()).isEqualTo(expectedSkippedArgs);
  }

  // Regression test for b/172453517
  @Test
  public void aliasLogicSkipsNonDoubleDashArgs() {
    ImmutableList<String> args = ImmutableList.of("build", "--rc_source=/somewhere/.blazerc", "-=");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(Event.error("-= :: Unrecognized option: -=").withTag(BAD_OPTION_TAG));
  }

  @Test
  public void setAliasOnCommandLine_useInRcFile() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build",
            "--default_override=0:build=--foo=7",
            "--rc_source=/somewhere/.blazerc",
            "--flag_alias=foo=//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(Event.error("--foo=7 :: Unrecognized option: --foo=7").withTag(BAD_OPTION_TAG));
  }

  @Test
  public void useAliasBeforeSettingOnCommandLine() {
    ImmutableList<String> args =
        ImmutableList.of(
            "build", "--rc_source=/somewhere/.blazerc", "--foo=7", "--flag_alias=foo=//bar");
    DetailedExitCode unused =
        optionHandler.parseOptions(args, eventHandler, ImmutableList.builder());
    assertThat(eventHandler.getEvents())
        .contains(Event.error("--foo=7 :: Unrecognized option: --foo=7").withTag(BAD_OPTION_TAG));
  }
}
