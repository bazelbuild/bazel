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
package com.google.devtools.build.lib.actions;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.CommandLines.ExpandedCommandLines;
import com.google.devtools.build.lib.actions.ParameterFile.ParameterFileType;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.Collections;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link CommandLines}. */
@RunWith(TestParameterInjector.class)
public class CommandLinesTest {

  private final InputMetadataProvider inputMetadataProvider = null;
  private final PathFragment execPath = PathFragment.create("output.txt");
  private static final CommandLineLimits NO_LIMIT = new CommandLineLimits(10000);
  private static final CommandLineLimits DEFAULT_LIMITS = new CommandLineLimits(32768);
  private static final PathFragment EXEC_ROOT = PathFragment.create("/execroot");

  @Test
  public void expand_simpleCommandLine_returnsCorrectCommandLine() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(CommandLine.of(ImmutableList.of("--foo", "--bar")))
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.arguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.getParamFiles()).isEmpty();
  }

  @Test
  public void expand_commandLineFromArguments_returnsCorrectCommandLine() throws Exception {
    CommandLines commandLines = CommandLines.of(ImmutableList.of("--foo", "--bar"));

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.arguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.getParamFiles()).isEmpty();
  }

  @Test
  public void expand_concatCommandLines_returnsConcatenatedArguments() throws Exception {
    CommandLines commandLines =
        CommandLines.concat(
            CommandLine.of(ImmutableList.of("--before")),
            CommandLines.of(ImmutableList.of("--foo", "--bar")));

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("--before", "--foo", "--bar");
    assertThat(expanded.arguments()).containsExactly("--before", "--foo", "--bar");
    assertThat(expanded.getParamFiles()).isEmpty();
  }

  @Test
  public void expand_paramFileUseAlways_returnsCommandLineWithParamFile() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--foo", "--bar")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(true).build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.arguments()).containsExactly("@output.txt-0.params");
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getArguments())
        .containsExactly("--foo", "--bar")
        .inOrder();
  }

  @Test
  public void expand_paramFileWithCustomFlagFormat_preservesParamFileArg() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--foo", "--bar")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED)
                    .setFlagFormatString("--flagfile=%s")
                    .setUseAlways(true)
                    .build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(expanded.arguments()).containsExactly("--flagfile=output.txt-0.params");
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getParamFileArg())
        .isEqualTo("--flagfile=output.txt-0.params");
  }

  @Test
  public void expand_paramFileCommandWithinLimits_returnsNoParamFile() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--foo", "--bar")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .build();

    // Set max length to longer than command line, no param file needed
    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(expanded.arguments()).containsExactly("--foo", "--bar").inOrder();
    assertThat(expanded.getParamFiles()).isEmpty();
  }

  @Test
  public void expand_paramFileWithCustomName_usesCustomName() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--foo", "--bar")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED)
                    .setUseAlways(true)
                    .setParamFileName("custom.params")
                    .build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(expanded.arguments()).containsExactly("@custom.params");
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getExecPathString()).isEqualTo("custom.params");
  }

  @Test
  public void expand_paramFileCommandOverLimits_returnsParamFile() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--foo", "--bar")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .build();

    // Set max length to 0, spill to param file is forced
    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider, execPath, new CommandLineLimits(0), PathMapper.NOOP, 0);

    assertThat(expanded.arguments()).containsExactly("@output.txt-0.params");
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getArguments())
        .containsExactly("--foo", "--bar")
        .inOrder();
  }

  @Test
  public void expand_mixOfCommandLinesAndParamFiles_returnsCorrectCommandLines() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(CommandLine.of(ImmutableList.of("a", "b")))
            .addCommandLine(
                CommandLine.of(ImmutableList.of("c", "d")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(true).build())
            .addCommandLine(CommandLine.of(ImmutableList.of("e", "f")))
            .addCommandLine(
                CommandLine.of(ImmutableList.of("g", "h")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(true).build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, NO_LIMIT, PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("a", "b", "c", "d", "e", "f", "g", "h");
    assertThat(expanded.arguments())
        .containsExactly("a", "b", "@output.txt-0.params", "e", "f", "@output.txt-1.params");
    assertThat(expanded.getParamFiles()).hasSize(2);
    assertThat(expanded.getParamFiles().get(0).getArguments()).containsExactly("c", "d").inOrder();
    assertThat(expanded.getParamFiles().get(0).getExecPathString())
        .isEqualTo("output.txt-0.params");
    assertThat(expanded.getParamFiles().get(1).getArguments()).containsExactly("g", "h").inOrder();
    assertThat(expanded.getParamFiles().get(1).getExecPathString())
        .isEqualTo("output.txt-1.params");
  }

  @Test
  public void expand_commandsWithParamFilesSecondExceedsLimits_returnsParamFileForSecondOnly()
      throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("a", "b")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .addCommandLine(
                CommandLine.of(ImmutableList.of("c", "d")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider, execPath, new CommandLineLimits(4), PathMapper.NOOP, 0);

    assertThat(commandLines.allArguments()).containsExactly("a", "b", "c", "d").inOrder();
    assertThat(expanded.arguments()).containsExactly("a", "b", "@output.txt-0.params").inOrder();
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getArguments()).containsExactly("c", "d").inOrder();
  }

  /** Filtering of flag and positional arguments with flagsOnly. */
  @Test
  public void expand_flagsOnly_movesOnlyDashDashPrefixedFlagsToParamFile() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addCommandLine(
                CommandLine.of(ImmutableList.of("--a", "1", "--b=c", "-2")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED)
                    .setUseAlways(true)
                    .setFlagsOnly(true)
                    .build())
            .build();

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider, execPath, new CommandLineLimits(4), PathMapper.NOOP, 0);
    assertThat(commandLines.allArguments()).containsExactly("--a", "1", "--b=c", "-2");
    assertThat(expanded.arguments()).containsExactly("1", "-2", "@output.txt-0.params");
    assertThat(expanded.getParamFiles()).hasSize(1);
    assertThat(expanded.getParamFiles().get(0).getArguments())
        .containsExactly("--a", "--b=c")
        .inOrder();
  }

  @Test
  public void expand_onlyExecutableArgProcessedForPathMapping(
      @TestParameter({"0", "1", "2", "3"}) int numNonExecutableArgs,
      @TestParameter boolean normalizedExecutablePath,
      @TestParameter boolean mappableNonExecutablePath)
      throws Exception {
    CommandLines.Builder builder = CommandLines.builder();
    String executableArg =
        normalizedExecutablePath
            ? "bazel-out/k8-fastbuild/bin/my_binary"
            : "bazel-out/some/path/../my_binary";
    String nonExecutableArg =
        mappableNonExecutablePath ? "bazel-out/k8-fastbuild/bin/unrelated" : "hello/../world";
    builder.addSingleArgument(executableArg);
    for (int i = 0; i < numNonExecutableArgs; i++) {
      builder.addSingleArgument(nonExecutableArg);
    }
    CommandLines commandLines = builder.build();
    PathMapper pathMapper =
        execPath ->
            execPath.startsWith(PathFragment.create("bazel-out"))
                ? PathFragment.create("mapped").getRelative(execPath)
                : execPath;

    String expectedExecutableArg =
        normalizedExecutablePath ? "mapped/bazel-out/k8-fastbuild/bin/my_binary" : executableArg;
    Iterable<String> expectedArgs =
        Iterables.concat(
            ImmutableList.of(expectedExecutableArg),
            Collections.nCopies(numNonExecutableArgs, nonExecutableArg));
    assertThat(commandLines.allArguments(pathMapper))
        .containsExactlyElementsIn(expectedArgs)
        .inOrder();
  }

  private static CommandLines executableWithArgs(String executable, ImmutableList<String> args) {
    return CommandLines.builder()
        .addSingleArgument(executable)
        .addCommandLine(
            CommandLine.of(args),
            ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
        .build();
  }

  @Test
  public void forWindows_unlimited_returnsUnlimited() {
    assertThat(CommandLineLimits.UNLIMITED.forWindows(EXEC_ROOT))
        .isSameInstanceAs(CommandLineLimits.UNLIMITED);
  }

  @Test
  public void expand_windowsShortCommandLine_keepsArgumentsInline(
      @TestParameter WindowsExecutable executable) throws Exception {
    CommandLines commandLines =
        executableWithArgs(executable.path, ImmutableList.of("--foo", "--bar"));

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            DEFAULT_LIMITS.forWindows(EXEC_ROOT, /* comSpec= */ null),
            PathMapper.NOOP,
            0);

    assertThat(expanded.arguments()).containsExactly(executable.path, "--foo", "--bar").inOrder();
    assertThat(expanded.getParamFiles()).isEmpty();
  }

  @Test
  public void expand_windowsQuotingMayExceedLimit_movesArgumentsIntoParamFile() throws Exception {
    // Quoted as "\"", each of these arguments takes up 5 characters on the Windows command line,
    // for
    // a total that exceeds the limit.
    CommandLines commandLines =
        executableWithArgs("tools/tool.exe", ImmutableList.copyOf(Collections.nCopies(7000, "\"")));

    ExpandedCommandLines expanded =
        commandLines.expand(inputMetadataProvider, execPath, DEFAULT_LIMITS, PathMapper.NOOP, 0);
    ExpandedCommandLines expandedForWindows =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            DEFAULT_LIMITS.forWindows(EXEC_ROOT),
            PathMapper.NOOP,
            0);

    assertThat(expanded.getParamFiles()).isEmpty();
    assertThat(expandedForWindows.arguments())
        .containsExactly("tools/tool.exe", "@output.txt-0.params")
        .inOrder();
    assertThat(expandedForWindows.getParamFiles()).hasSize(1);
    assertThat(expandedForWindows.getParamFiles().get(0).getArguments()).hasSize(7000);
  }

  @Test
  public void expand_windowsOverLimit_movesAllArgumentsIntoParamFiles() throws Exception {
    CommandLines commandLines =
        CommandLines.builder()
            .addSingleArgument("tool")
            .addCommandLine(
                CommandLine.of(ImmutableList.of("a", "b")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .addCommandLine(
                CommandLine.of(ImmutableList.of("c", "d")),
                ParamFileInfo.builder(ParameterFileType.UNQUOTED).setUseAlways(false).build())
            .build();

    // These limits would only move the second command line into a param file on other platforms.
    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            new CommandLineLimits(9).forWindows(EXEC_ROOT),
            PathMapper.NOOP,
            0);

    assertThat(expanded.arguments())
        .containsExactly("tool", "@output.txt-0.params", "@output.txt-1.params")
        .inOrder();
    assertThat(expanded.getParamFiles()).hasSize(2);
    assertThat(expanded.getParamFiles().get(0).getArguments()).containsExactly("a", "b").inOrder();
    assertThat(expanded.getParamFiles().get(1).getArguments()).containsExactly("c", "d").inOrder();
  }

  enum WindowsExecutable {
    EXE("tools/tool.exe", /* runsInCmd= */ false),
    BATCH_FILE("tools/wrapper.bat", /* runsInCmd= */ true),
    UPPERCASE_CMD_FILE("tools/WRAPPER.CMD", /* runsInCmd= */ true),
    CMD_EXE("C:\\Windows\\System32\\cmd.exe", /* runsInCmd= */ true);

    private final String path;
    private final boolean runsInCmd;

    WindowsExecutable(String path, boolean runsInCmd) {
      this.path = path;
      this.runsInCmd = runsInCmd;
    }
  }

  @Test
  public void expand_windowsExecutable_determinesLimit(@TestParameter WindowsExecutable executable)
      throws Exception {
    // 15000 characters if quoting tripled the length of every argument, which only exceeds the
    // limit of cmd.exe.
    CommandLines commandLines =
        executableWithArgs(
            executable.path, ImmutableList.copyOf(Collections.nCopies(500, "aaaaaaaaa")));

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            DEFAULT_LIMITS.forWindows(EXEC_ROOT, /* comSpec= */ null),
            PathMapper.NOOP,
            0);

    assertThat(expanded.getParamFiles()).hasSize(executable.runsInCmd ? 1 : 0);
  }

  @Test
  public void expand_windowsBatchFile_comSpecCountsTowardsLimit(@TestParameter boolean longComSpec)
      throws Exception {
    // 6000 characters if quoting tripled the length of every argument.
    CommandLines commandLines =
        executableWithArgs(
            "tools/wrapper.bat", ImmutableList.copyOf(Collections.nCopies(200, "aaaaaaaaa")));
    String comSpec =
        longComSpec ? "C:\\" + "x".repeat(3000) + "\\cmd.exe" : "C:\\Windows\\system32\\cmd.exe";

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            DEFAULT_LIMITS.forWindows(EXEC_ROOT, comSpec),
            PathMapper.NOOP,
            0);

    assertThat(expanded.getParamFiles()).hasSize(longComSpec ? 1 : 0);
  }

  enum WindowsExecRoot {
    SHORT("/execroot", /* exceedsLimit= */ false),
    LONG("/" + "x".repeat(3000), /* exceedsLimit= */ true),
    // Each segment may be replaced with an 8.3 name of up to 12 characters.
    MANY_SHORT_SEGMENTS("/a".repeat(300), /* exceedsLimit= */ true);

    private final PathFragment path;
    private final boolean exceedsLimit;

    WindowsExecRoot(String path, boolean exceedsLimit) {
      this.path = PathFragment.create(path);
      this.exceedsLimit = exceedsLimit;
    }
  }

  @Test
  public void expand_windowsExecRoot_countsTowardsLimit(@TestParameter WindowsExecRoot execRoot)
      throws Exception {
    // 30000 characters if quoting tripled the length of every argument.
    CommandLines commandLines =
        executableWithArgs(
            "tools/tool.exe", ImmutableList.copyOf(Collections.nCopies(1000, "abcdefghi")));

    ExpandedCommandLines expanded =
        commandLines.expand(
            inputMetadataProvider,
            execPath,
            DEFAULT_LIMITS.forWindows(execRoot.path),
            PathMapper.NOOP,
            0);

    assertThat(expanded.getParamFiles()).hasSize(execRoot.exceedsLimit ? 1 : 0);
  }
}
