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

  /** The maximum length of a path segment in 8.3 form, such as {@code PROGRA~1.EXE}. */
  private static final int SHORT_NAME_MAX_LENGTH = 12;

  public final int maxLength;

  /** The exec root of a spawn that is started on Windows, or null for other spawns. */
  @Nullable private final PathFragment windowsExecRoot;

  public CommandLineLimits(int maxLength) {
    this(maxLength, null);
  }

  private CommandLineLimits(int maxLength, @Nullable PathFragment windowsExecRoot) {
    this.maxLength = maxLength;
    this.windowsExecRoot = windowsExecRoot;
  }

  /**
   * Returns these limits for a spawn that is started on Windows in the given exec root.
   *
   * <p>Returns {@link #UNLIMITED} as is.
   */
  public CommandLineLimits forWindows(PathFragment execRoot) {
    return maxLength == Integer.MAX_VALUE ? this : new CommandLineLimits(maxLength, execRoot);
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
    // Batch files are run by cmd.exe, which has a lower limit. Rather than modeling how cmd.exe
    // counts the length of its command line, treat the limit as possibly exceeded.
    if (runsInCmd(executable)) {
      return true;
    }
    // Quoting at most doubles the length of an argument and adds two quotes, so an argument and its
    // separator take up at most three times the length counted for them.
    return windowsExecutableLength(executable) + 3 * otherArgsLength > WINDOWS_MAX_LENGTH;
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

  // Keep in sync with WindowsSubprocessFactory#isBatchFile.
  private static boolean runsInCmd(String executable) {
    int lastSep = Math.max(executable.lastIndexOf('/'), executable.lastIndexOf('\\'));
    String baseName = Ascii.toLowerCase(executable.substring(lastSep + 1));
    return baseName.equals("cmd.exe")
        || baseName.endsWith(".bat")
        || baseName.endsWith(".cmd")
        || baseName.endsWith(".btm");
  }
}
