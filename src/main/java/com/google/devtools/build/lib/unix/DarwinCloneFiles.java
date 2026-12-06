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

package com.google.devtools.build.lib.unix;

/** Native file operations needed to stage contained Darwin sandbox inputs. */
public final class DarwinCloneFiles {
  private DarwinCloneFiles() {}

  /** File metadata used to verify that a cloned input has not changed. */
  public record Stat(int mode, long mtimeNanos, long ctimeNanos, long size, long ino, long dev) {}

  public static Stat stat(String path, boolean follow) throws NativePosixFilesException {
    NativePosixFiles.Stat stat =
        follow
            ? NativePosixFiles.stat(path, NativePosixFiles.StatErrorHandling.ALWAYS_THROW)
            : NativePosixFiles.lstat(path, NativePosixFiles.StatErrorHandling.ALWAYS_THROW);
    return new Stat(
        stat.mode(), stat.mtimeNanos(), stat.ctimeNanos(), stat.size(), stat.ino(), stat.dev());
  }

  /** Reads the unnormalized link target, preserving segments such as {@code a/..}. */
  public static String readlink(String path) throws NativePosixFilesException {
    return NativePosixFiles.readlink(path);
  }

  /** Reads raw symlink text below a physical source root without following any linked parent. */
  public static String readlinkRawIntoVerifiedSourceRoot(String sourceRoot, String sourceRelative)
      throws NativePosixFilesException {
    return NativePosixFiles.readlinkRawIntoVerifiedSourceRoot(sourceRoot, sourceRelative);
  }

  /**
   * Creates a new sandbox-relative symlink without following destination parents or resolving the
   * raw link text. Rejects existing destinations and unsafe paths; does not create parent
   * directories.
   */
  public static void symlinkIntoVerified(
      String sandboxRoot, String targetRelative, String rawLinkText)
      throws NativePosixFilesException {
    NativePosixFiles.symlinkIntoVerified(sandboxRoot, targetRelative, rawLinkText);
  }

  /** Clones a file or directory tree on macOS; not available on other platforms. */
  public static void clonefile(String source, String target) throws NativePosixFilesException {
    NativePosixFiles.clonefile(source, target);
  }

  /** Clones only the captured source object, including a declared source alias. */
  public static void clonefileIntoVerified(
      String source, String sandboxRoot, String targetRelative, Stat expected)
      throws NativePosixFilesException {
    NativePosixFiles.clonefileIntoVerified(
        source, sandboxRoot, targetRelative,
        new long[] {
          expected.dev(), expected.ino(), expected.mode(), expected.mtimeNanos(),
          expected.ctimeNanos(), expected.size()
        });
  }

  /** Clones a pinned source without following source-path symlinks. */
  public static void clonefileIntoVerifiedSourceRoot(
      String sourceRoot, String sourceRelative, String sandboxRoot, String targetRelative,
      Stat expected) throws NativePosixFilesException {
    NativePosixFiles.clonefileIntoVerifiedSourceRoot(
        sourceRoot, sourceRelative, sandboxRoot, targetRelative,
        new long[] {
          expected.dev(), expected.ino(), expected.mode(), expected.mtimeNanos(),
          expected.ctimeNanos(), expected.size()
        });
  }
}
