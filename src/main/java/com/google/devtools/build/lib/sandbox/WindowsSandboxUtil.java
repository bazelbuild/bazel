// Copyright 2019 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.sandbox;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.shell.SubprocessBuilder.StreamAction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * Utility functions and CLI contract for the {@code windows-sandbox} helper binary.
 *
 * <p><b>Command-line contract:</b>
 *
 * <ul>
 *   <li>{@code -h}: Probe availability; exit {@code 0} when supported.
 *   <li>{@code -W <dir>}: Working directory for the child process.
 *   <li>{@code -T <seconds>}: Wall-clock timeout in seconds before terminating the child.
 *   <li>{@code -t <seconds>}: Grace delay in seconds between timeout and forced termination.
 *   <li>{@code -l <file>} / {@code -L <file>}: Redirect child stdout / stderr to {@code <file>}.
 *   <li>{@code -w <path>}: Grant read/write access to {@code <path>} (repeatable; {@code <path>}
 *       may be an existing directory such as {@code <sandboxPath>\work} or a declared output file
 *       or directory that does not yet exist when the child starts).
 *   <li>{@code -r <path>}: Grant read-only access to {@code <path>} (repeatable; directory grants
 *       include descendants).
 *   <li>{@code -b <path>}: Block access to {@code <path>} (repeatable; overrides {@code -r}/{@code
 *       -w} grants).
 *   <li>{@code -N}: Restrict network access to loopback ({@code 127.0.0.1} / {@code ::1}).
 *   <li>{@code -n}: Block all network access including loopback.
 *   <li>{@code -D <file>}: Write sandbox debug diagnostics to {@code <file>} (replaces the legacy
 *       bare {@code -D} flag).
 *   <li>{@code -S <file>}: Write {@code ExecutionStatistics} protobuf to {@code <file>} (always
 *       passed by {@link WindowsSandboxedSpawnRunner}; backends that do not collect execution
 *       statistics may leave {@code <file>} unwritten).
 *   <li>{@code -- <program> [args...]}: End of sandbox flags; remaining tokens are passed
 *       unmodified from {@code Spawn.getArguments()} as the child command line (so {@code
 *       <program>} may be relative to {@code -W <dir>} and use forward slashes).
 * </ul>
 *
 * <p>All filesystem paths emitted by Bazel for sandbox flags (and for {@code @<path>}) are
 * formatted with native Windows backslash ({@code '\'}) directory separators.
 *
 * <p><b>Response-file ({@code @file}) protocol:</b> When sandbox options exceed Windows' command-
 * line length budget, {@link WindowsSandboxedSpawnRunner} passes {@code @<path>} before the {@code
 * "--"} separator. {@code <path>} is encoded in UTF-8 (without BOM) with one literal, unquoted
 * argument token per {@code '\n'}-terminated line (implementations should also tolerate {@code
 * "\r\n"} line endings); {@code CommandLineToArgvW} quoting/escaping is <em>not</em> applied inside
 * the response file. Arguments after {@code "--"} (the child command line) are always passed inline
 * and must not be expanded as response files by the sandbox.
 */
public final class WindowsSandboxUtil {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  static String toWindowsPath(Path path) {
    return path.getPathString().replace('/', '\\');
  }

  static String toWindowsPath(PathFragment path) {
    return path.getPathString().replace('/', '\\');
  }

  /** Network access policy for a {@code windows-sandbox} invocation. */
  public enum NetworkPolicy {
    /** Allow unrestricted network access (default). */
    ALLOW,
    /** Allow only loopback ({@code 127.0.0.1} / {@code ::1}) traffic ({@code -N}). */
    LOOPBACK_ONLY,
    /** Block all network traffic including loopback ({@code -n}). */
    BLOCK_ALL,
  }

  /**
   * Checks if the given Windows sandbox binary is available and is valid.
   *
   * @param binary path to the Windows sandbox binary
   * @return true if the binary looks good, false otherwise
   */
  public static boolean isAvailable(PathFragment binary, ImmutableMap<String, String> clientEnv) {
    Subprocess process;
    try {
      process =
          new SubprocessBuilder(clientEnv)
              .setArgv(ImmutableList.of(toWindowsPath(binary), "-h"))
              .setStdout(StreamAction.STREAM)
              .redirectErrorStream(true)
              .setWorkingDirectory(new File("."))
              .start();
    } catch (IOException e) {
      logger.atWarning().withCause(e).log(
          "Windows sandbox binary at %s seems to be missing", binary);
      return false;
    }

    ByteArrayOutputStream outErrBytes = new ByteArrayOutputStream();
    try {
      ByteStreams.copy(process.getInputStream(), outErrBytes);
    } catch (IOException e) {
      try {
        outErrBytes.write(("Failed to read stdout: " + e).getBytes(StandardCharsets.UTF_8));
      } catch (IOException e2) {
        // Should not really have happened. There is nothing we can do.
      }
    }
    String outErr = outErrBytes.toString().replaceFirst("\n$", "");

    process.waitForUninterruptibly();
    int exitCode = process.exitValue();
    if (exitCode == 0) {
      return true;
    } else {
      logger.atWarning().log(
          "Windows sandbox binary at %s returned non-zero exit code %d and output %s",
          binary, exitCode, outErr);
      return false;
    }
  }

  /** Returns a new command line builder for the {@code windows-sandbox} tool. */
  public static CommandLineBuilder commandLineBuilder(
      PathFragment windowsSandboxPath, List<String> commandArguments) {
    return new CommandLineBuilder(windowsSandboxPath, commandArguments);
  }

  /**
   * A builder class for constructing the full command line to run a command using the {@code
   * windows-sandbox} tool.
   */
  public static class CommandLineBuilder {
    private final PathFragment windowsSandboxPath;
    private Path workingDirectory;
    private Duration timeout;
    private Duration killDelay;
    private Path stdoutPath;
    private Path stderrPath;
    private Set<Path> writableFilesAndDirectories = ImmutableSet.of();
    private Set<Path> readableFilesAndDirectories = ImmutableSet.of();
    private Set<Path> inaccessiblePaths = ImmutableSet.of();
    private NetworkPolicy networkPolicy = NetworkPolicy.ALLOW;
    @Nullable private Path sandboxDebugPath;
    @Nullable private Path statisticsPath;
    private List<String> commandArguments = ImmutableList.of();

    private CommandLineBuilder(PathFragment windowsSandboxPath, List<String> commandArguments) {
      this.windowsSandboxPath = windowsSandboxPath;
      this.commandArguments = commandArguments;
    }

    /** Sets the working directory to use, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setWorkingDirectory(Path workingDirectory) {
      this.workingDirectory = workingDirectory;
      return this;
    }

    /** Sets the timeout for the command run using the {@code windows-sandbox} tool. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setTimeout(Duration timeout) {
      this.timeout = timeout;
      return this;
    }

    /**
     * Sets the kill delay for commands run using the {@code windows-sandbox} tool that exceed their
     * timeout.
     */
    @CanIgnoreReturnValue
    public CommandLineBuilder setKillDelay(Duration killDelay) {
      this.killDelay = killDelay;
      return this;
    }

    /** Sets the path to use for redirecting stdout, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setStdoutPath(Path stdoutPath) {
      this.stdoutPath = stdoutPath;
      return this;
    }

    /** Sets the path to use for redirecting stderr, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setStderrPath(Path stderrPath) {
      this.stderrPath = stderrPath;
      return this;
    }

    /** Sets the files or directories to make writable for the sandboxed process, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setWritableFilesAndDirectories(
        Set<Path> writableFilesAndDirectories) {
      this.writableFilesAndDirectories = writableFilesAndDirectories;
      return this;
    }

    /** Sets the files or directories to make readable for the sandboxed process, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setReadableFilesAndDirectories(
        Set<Path> readableFilesAndDirectories) {
      this.readableFilesAndDirectories = readableFilesAndDirectories;
      return this;
    }

    /** Sets the files or directories to make inaccessible for the sandboxed process, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setInaccessiblePaths(Set<Path> inaccessiblePaths) {
      this.inaccessiblePaths = inaccessiblePaths;
      return this;
    }

    /** Sets the network isolation policy for the sandboxed process. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setNetworkPolicy(NetworkPolicy networkPolicy) {
      this.networkPolicy = Preconditions.checkNotNull(networkPolicy);
      return this;
    }

    /** Sets the file path where sandbox debug diagnostics should be written, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setSandboxDebugPath(@Nullable Path sandboxDebugPath) {
      this.sandboxDebugPath = sandboxDebugPath;
      return this;
    }

    /** Sets the file path where execution statistics (protobuf) should be written, if any. */
    @CanIgnoreReturnValue
    public CommandLineBuilder setStatisticsPath(@Nullable Path statisticsPath) {
      this.statisticsPath = statisticsPath;
      return this;
    }

    /**
     * Builds the command line to invoke a specific command using the {@code windows-sandbox} tool.
     */
    public ImmutableList<String> build() {
      Preconditions.checkNotNull(this.windowsSandboxPath, "windowsSandboxPath is required");
      Preconditions.checkState(!this.commandArguments.isEmpty(), "commandArguments are required");

      ImmutableList.Builder<String> commandLineBuilder = ImmutableList.builder();

      commandLineBuilder.add(toWindowsPath(windowsSandboxPath));
      if (workingDirectory != null) {
        commandLineBuilder.add("-W", toWindowsPath(workingDirectory));
      }
      if (timeout != null) {
        commandLineBuilder.add("-T", Long.toString(timeout.toSeconds()));
      }
      if (killDelay != null) {
        commandLineBuilder.add("-t", Long.toString(killDelay.toSeconds()));
      }
      if (stdoutPath != null) {
        commandLineBuilder.add("-l", toWindowsPath(stdoutPath));
      }
      if (stderrPath != null) {
        commandLineBuilder.add("-L", toWindowsPath(stderrPath));
      }
      for (Path writablePath : writableFilesAndDirectories) {
        commandLineBuilder.add("-w", toWindowsPath(writablePath));
      }
      for (Path readablePath : readableFilesAndDirectories) {
        commandLineBuilder.add("-r", toWindowsPath(readablePath));
      }
      for (Path inaccessiblePath : inaccessiblePaths) {
        commandLineBuilder.add("-b", toWindowsPath(inaccessiblePath));
      }
      switch (networkPolicy) {
        case ALLOW -> {}
        case LOOPBACK_ONLY -> commandLineBuilder.add("-N");
        case BLOCK_ALL -> commandLineBuilder.add("-n");
      }
      if (sandboxDebugPath != null) {
        commandLineBuilder.add("-D", toWindowsPath(sandboxDebugPath));
      }
      if (statisticsPath != null) {
        commandLineBuilder.add("-S", toWindowsPath(statisticsPath));
      }
      commandLineBuilder.add("--");
      commandLineBuilder.addAll(commandArguments);

      return commandLineBuilder.build();
    }
  }
}
