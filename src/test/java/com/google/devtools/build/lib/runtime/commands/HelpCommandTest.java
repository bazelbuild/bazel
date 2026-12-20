// Copyright 2007 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.runtime.commands;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.util.Arrays.asList;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.Command;
import com.google.devtools.build.lib.runtime.commands.proto.BazelFlagsProto;
import com.google.devtools.build.lib.runtime.commands.proto.BazelFlagsProto.FlagInfo;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionMetadataTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests {@link HelpCommand}.
 *
 * <p>Any option-output specific tests are vague to avoid depending on option definitions, the
 * OptionsUsageTest already checks the formatting of individual options' usage output.
 */
@RunWith(JUnit4.class)
public class HelpCommandTest {

  /** Test options class for testing flag output. */
  @OptionsClass
  public abstract static class TestOptions extends FragmentOptions {
    @Option(
        name = "documented_flag_for_help_command_test",
        documentationCategory = OptionDocumentationCategory.GENERIC_INPUTS,
        effectTags = {OptionEffectTag.UNKNOWN},
        defaultValue = "",
        help = "Test option for testing flag output.")
    public abstract String getDocumentedFlag();

    @Option(
        name = "undocumented_flag_for_help_command_test",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.UNKNOWN},
        defaultValue = "",
        help = "Test option for testing flag output.")
    public abstract String getUndocumentedFlag();

    @Option(
        name = "hidden_flag_for_help_command_test",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.UNKNOWN},
        metadataTags = {OptionMetadataTag.HIDDEN},
        defaultValue = "",
        help = "Test option for testing flag output.")
    public abstract String getHiddenFlag();

    @Option(
        name = "internal_flag_for_help_command_test",
        documentationCategory = OptionDocumentationCategory.UNDOCUMENTED,
        effectTags = {OptionEffectTag.UNKNOWN},
        metadataTags = {OptionMetadataTag.INTERNAL},
        defaultValue = "",
        help = "Test option for testing flag output.")
    public abstract String getInternalFlag();
  }

  private static final class TestModule extends BlazeModule {
    @Override
    public ImmutableList<Class<? extends OptionsBase>> getCommandOptions(String commandName) {
      return ImmutableList.of(TestOptions.class);
    }
  }

  private final HelpCommand help = new HelpCommand();
  private final BlazeCommandDispatcher dispatcher =
      BlazeDispatchTester.newDispatcher(new Scratch(), ImmutableList.of(new TestModule()), help);

  @Test
  public void testGenericHelpListsHelpAsCommand() throws Exception {
    assertThat(runCommand("help").out)
        .containsMatch(
            "Available commands.*\n"
                + "  help\\s+"
                + help.getClass().getAnnotation(Command.class).shortDescription()
                + "\n");
  }

  @Test
  public void testHelpAcceptsHelpHelp() throws Exception {
    assertThat(runCommand("help", "help").out)
        .containsMatch("Prints a help page for the given command");
  }

  @Test
  public void testHelpWantsZeroOrOneArguments() throws Exception {
    Log log = runCommand("help", "too", "many", "args");
    assertThat(log.exitCode).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(log.error).contains("ERROR: You must specify exactly one command\n");
  }

  @Test
  public void testHelpErrorsOnUnknownCommand() throws Exception {
    Log log = runCommand("help", "oops");
    assertThat(log.exitCode).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(log.error).contains("ERROR: 'oops' is not a known command\n");
  }

  @Test
  public void testStartupOptions() throws Exception {
    assertThat(runCommand("help", "startup_options").out).containsMatch("--output_base");
  }

  @Test
  public void testStartupOptionsIncludesTags() throws Exception {
    String output = runCommand("help", "startup_options", "-l").out;
    assertThat(output).contains("--output_base");
    assertThat(output).contains("Tags: affects_outputs, loses_incremental_state");
  }

  @Test
  public void testAllInfoKeysAreListed() throws Exception {
    String output = runCommand("help", "info-keys").out;
    for (String name : InfoCommand.getHardwiredInfoItemNames(
        dispatcher.getRuntime().getProductName())) {
      assertThat(output).contains(name + " ");
    }
  }

  private static final String COMPLETION_ELEMENT =
      "(([a-zA-Z_-]+)|(\\{[a-zA-Z_-]+(,[a-zA-Z_-]+)*\\}))";
  private static final String COMPLETION_FORMAT =
      COMPLETION_ELEMENT + "(\\|" + COMPLETION_ELEMENT + ")*";
  private static final String OPTION_MATCH =
      "(--[a-zA-Z_][a-zA-Z0-9_-]*(=(" + COMPLETION_FORMAT + ")?)?\n)+";

  // This is not exactly a complete parsing for shell assignments but it is enough
  // for our test (we don't parse backslashes nor single quoting).
  private static String parseShellVariable(String script, Map<String, String> variables) {
    script = script.trim();
    if (script.isEmpty()) {
      return script;
    }
    int next = script.indexOf('=');
    assertThat(next).isAtLeast(0);
    String varName = script.substring(0, next).trim();
    assertThat(variables).doesNotContainKey(varName);
    script = script.substring(next + 1).trim();
    assertThat(script).startsWith("\"");
    script = script.substring(1);
    next = script.indexOf('"');
    assertThat(next).isAtLeast(0);
    String varValue = script.substring(0, next);
    script = script.substring(next + 1);
    if (!script.isEmpty()) {
      assertThat(script).startsWith("\n");
    }
    variables.put(varName, varValue);
    return script.trim();
  }

  private static Map<String, String> parseShellVariables(String script) {
    Map<String, String> result = new HashMap<>();
    while (!script.isEmpty()) {
      script = parseShellVariable(script, result);
    }
    return result;
  }

  private static void assertVariableMatches(Map<String, String> variables, String varName,
      String regex) {
    assertThat(variables).containsKey(varName);
    assertWithMessage(varName).that(variables.get(varName)).matches(regex);
    variables.remove(varName);
  }

  @Test
  public void testHelpCompletion() throws Exception {
    Map<String, String> variables = parseShellVariables(runCommand("help", "completion").out);

    assertThat(variables).containsKey("BAZEL_COMMAND_LIST");
    String[] cmds = variables.get("BAZEL_COMMAND_LIST").split(" ");
    variables.remove("BAZEL_COMMAND_LIST");

    assertVariableMatches(variables, "BAZEL_INFO_KEYS", "^\n([a-z[0-9]_-]+\n)+$");
    assertVariableMatches(variables, "BAZEL_STARTUP_OPTIONS", "^\n" + OPTION_MATCH + "$");
    for (String cmd : cmds) {
      String varName = "BAZEL_COMMAND_" + cmd.toUpperCase().replace("-", "_");
      assertVariableMatches(variables, varName + "_FLAGS", "^\n" + OPTION_MATCH + "$");
      if (variables.containsKey(varName + "_ARGUMENT")) {
        assertVariableMatches(variables, varName + "_ARGUMENT", COMPLETION_FORMAT);
      }
    }
    assertThat(variables).isEmpty();
  }

  @Test
  public void testHelpFlagsAsProto() throws Exception {
    // "help flags-as-proto" also returns undocumented flags, while "help completion" does not.
    assertThat(getHelpProtoFlags()).containsAtLeastElementsIn(getHelpCompletionFlags());
  }

  @Test
  public void testHelpFlagsAsProto_doesNotContainInternalFlags() throws Exception {
    Set<String> flagsInProto = getHelpProtoFlags();
    assertThat(flagsInProto).contains("documented_flag_for_help_command_test");
    assertThat(flagsInProto).contains("undocumented_flag_for_help_command_test");
    assertThat(flagsInProto).contains("hidden_flag_for_help_command_test");
    assertThat(flagsInProto).doesNotContain("internal_flag_for_help_command_test");
  }

  private Set<String> getHelpProtoFlags() throws Exception {
    byte[] proto = Base64.getDecoder().decode(runCommand("help", "flags-as-proto").out);
    BazelFlagsProto.FlagCollection collection = BazelFlagsProto.FlagCollection.parseFrom(proto);
    assertThat(collection.getFlagInfosCount()).isGreaterThan(0);

    Set<String> flags = new HashSet<>();
    for (FlagInfo info : collection.getFlagInfosList()) {
      flags.add(info.getName());
      if (info.getHasNegativeFlag()) {
        flags.add(String.format("no%s", info.getName()));
      }
    }
    return flags;
  }

  private Set<String> getHelpCompletionFlags() throws Exception {
    Set<String> flags = new HashSet<>();
    Matcher m = Pattern.compile("--(?<name>\\w+)").matcher(runCommand("help", "completion").out);
    while (m.find()) {
      flags.add(m.group("name"));
    }
    return flags;
  }

  static class Log {
    public final String error;
    public final String out;
    public final ExitCode exitCode;

    public Log(RecordingOutErr outErr, ExitCode exitCode) {
      this.out = outErr.outAsLatin1().replace(System.lineSeparator(), "\n");
      this.error = outErr.errAsLatin1().replace(System.lineSeparator(), "\n");
      this.exitCode = exitCode;
    }
  }

  private Log runCommand(String... args) throws Exception {
    RecordingOutErr outErr = new RecordingOutErr();
    BlazeCommandResult result = dispatcher.exec(asList(args), "test", outErr);
    return new Log(outErr, result.getExitCode());
  }
}
