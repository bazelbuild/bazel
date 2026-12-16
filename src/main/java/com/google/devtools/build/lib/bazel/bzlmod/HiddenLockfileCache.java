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

package com.google.devtools.build.lib.bazel.bzlmod;

import com.google.devtools.build.lib.bazel.bzlmod.BazelLockFileFunction.BazelLockfileFunctionException;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.LockfileMode;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import com.google.gson.JsonParseException;
import java.io.IOException;
import javax.annotation.Nullable;

/**
 * Holds the contents of the hidden lockfile, stored as MODULE.bazel.lock under the output base.
 * This file is not visible to the user and is only removed on a {@code bazel clean --expunge},
 * similar to the persistent action cache. Thus, it
 *
 * <ul>
 *   <li>should only contain information known to be correct indefinitely and never needs to be
 *       invalidated for a correct build;
 *   <li>is not subject to the same space and mergeability constraints as the regular lockfile and
 *       can thus contain more extensive information;
 *   <li>may differ between users and checkouts of the same project as long as it doesn't affect the
 *       outcome of the build, with one exception: the build may fail with an error due to
 *       additional information in the hidden lockfile, e.g. if a module in a registry is changed
 *       retroactively and thus causes a mismatch with the hash in the persistent lockfile.
 * </ul>
 *
 * <p>Only the server owning the output base writes this file, so it isn't tracked by Skyframe.
 * Instead, it is read once per server and then kept up to date in memory. Changes made to it by
 * anything else are thus only seen after a server restart.
 */
public final class HiddenLockfileCache {

  private final Path outputBase;

  @GuardedBy("this")
  @Nullable
  private BazelLockFileValue value;

  public HiddenLockfileCache(Path outputBase) {
    this.outputBase = outputBase;
  }

  /** Returns the current contents of the hidden lockfile, reading it on first use. */
  synchronized BazelLockFileValue get() {
    if (value == null) {
      value = read();
    }
    return value;
  }

  /** Records the contents that have been written to the hidden lockfile. */
  synchronized void set(BazelLockFileValue value) {
    this.value = value;
  }

  private BazelLockFileValue read() {
    RootedPath lockfilePath =
        RootedPath.toRootedPath(Root.fromPath(outputBase), LabelConstants.MODULE_LOCKFILE_NAME);
    try (SilentCloseable c =
        Profiler.instance().profile(ProfilerTask.BZLMOD, "parse hidden lockfile")) {
      return BazelLockFileFunction.getLockfileValue(lockfilePath, LockfileMode.UPDATE);
    } catch (IOException
        | BazelLockfileFunctionException
        | JsonParseException
        | NullPointerException
        | IllegalArgumentException e) {
      // The hidden lockfile only avoids reevaluations, so it can be discarded if unreadable.
      return BazelLockFileValue.EMPTY_LOCKFILE;
    }
  }
}
