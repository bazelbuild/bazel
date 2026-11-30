// Copyright 2023 The Bazel Authors. All rights reserved.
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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Ascii;
import com.google.devtools.build.lib.vfs.PathFragment;
import javax.annotation.Nullable;

/** Command line OS limitations, such as the max length. */
public class CommandLineLimits {
  /**
   * "Unlimited" command line limits.
   *
   * <p>Use these limits when you want to prohibit param files, or you don't use param files so you
   * don't care what the limit is.
   */
  public static final CommandLineLimits UNLIMITED = new CommandLineLimits(Integer.MAX_VALUE);

  /**
   * The maximum number of characters in the command line passed to {@code CreateProcessW},
   * excluding the terminating null character.
   */
  private static final int WINDOWS_MAX_LENGTH = 32766;

  /** The maximum number of characters on the command line of cmd.exe. */
  private static final int CMD_MAX_LENGTH = 8191;

  /** The cmd.exe that Windows runs batch files with if {@code ComSpec} isn't set. */
  private static final String DEFAULT_COM_SPEC = "C:\\Windows\\system32\\cmd.exe";

  /** The maximum length of a path segment in 8.3 form, such as {@code PROGRA~1.EXE}. */
  private static final int SHORT_NAME_MAX_LENGTH = 12;

  public final int maxLength;

  /** The exec root of a spawn that is started on Windows, or null for other spawns. */
  @Nullable private final PathFragment windowsExecRoot;

  /** The maximum length of the command line of a batch file started on Windows. */
  private final int batchFileMaxLength;

  public CommandLineLimits(int maxLength) {
    this(maxLength, null, 0);
  }

  private CommandLineLimits(
      int maxLength, @Nullable PathFragment windowsExecRoot, int batchFileMaxLength) {
    this.maxLength = maxLength;
    this.windowsExecRoot = windowsExecRoot;
    this.batchFileMaxLength = batchFileMaxLength;
  }

  /**
   * Returns these limits for a spawn that is started on Windows in the given exec root by this
   * process.
   *
   * <p>Returns {@link #UNLIMITED} as is.
   */
  public CommandLineLimits forWindows(PathFragment execRoot) {
    return forWindows(execRoot, System.getenv("ComSpec"));
  }

  /**
   * Returns these limits for a spawn that is started on Windows in the given exec root by a process
   * with the given value of {@code ComSpec}, or null if it isn't set.
   *
   * <p>Returns {@link #UNLIMITED} as is.
   */
  @VisibleForTesting
  CommandLineLimits forWindows(PathFragment execRoot, @Nullable String comSpec) {
    if (maxLength == Integer.MAX_VALUE) {
      return this;
    }
    // Windows runs a batch file as `%ComSpec% /c "<command line>"`, taking ComSpec from the
    // environment of the process that starts it rather than from that of the batch file.
    int batchFileMaxLength =
        CMD_MAX_LENGTH
            - (comSpec != null ? comSpec : DEFAULT_COM_SPEC).length()
            - " /c \"\"".length();
    return new CommandLineLimits(maxLength, execRoot, batchFileMaxLength);
  }

  /** Returns whether these limits were obtained from {@link #forWindows}. */
  public boolean isWindows() {
    return windowsExecRoot != null;
  }

  /**
   * Returns whether a command line may be too long to start a process on Windows.
   *
   * <p>Always returns false unless these limits were obtained from {@link #forWindows}.
   *
   * @param executable the first argument of the command line
   * @param otherArgsLength the sum of the lengths of all other arguments, each plus one for the
   *     separator
   */
  public boolean mayExceedWindowsLimit(String executable, long otherArgsLength) {
    if (windowsExecRoot == null) {
      return false;
    }
    // Quoting at most doubles the length of an argument and adds two quotes, so an argument and its
    // separator take up at most three times the length counted for them.
    return windowsExecutableLength(executable) + 3 * otherArgsLength > windowsMaxLength(executable);
  }

  /** Returns the maximum length of a command line that starts with the given executable. */
  private int windowsMaxLength(String executable) {
    int lastSep = Math.max(executable.lastIndexOf('/'), executable.lastIndexOf('\\'));
    String baseName = Ascii.toLowerCase(executable.substring(lastSep + 1));
    if (baseName.equals("cmd.exe")) {
      return CMD_MAX_LENGTH;
    }
    // Keep in sync with WindowsSubprocessFactory#isBatchFile.
    if (baseName.endsWith(".bat") || baseName.endsWith(".cmd") || baseName.endsWith(".btm")) {
      return batchFileMaxLength;
    }
    return WINDOWS_MAX_LENGTH;
  }

  /**
   * Returns an upper bound on the length of the executable on the command line, where it is made
   * absolute, quoted and possibly replaced with its 8.3 form.
   */
  private long windowsExecutableLength(String executable) {
    PathFragment path = PathFragment.create(executable);
    if (!path.isAbsolute() && path.segmentCount() > 1) {
      path = windowsExecRoot.getRelative(path);
    }
    long length = 2 + path.getPathString().length();
    for (String segment : path.segments()) {
      length += Math.max(SHORT_NAME_MAX_LENGTH - segment.length(), 0);
    }
    return length;
  }
}
