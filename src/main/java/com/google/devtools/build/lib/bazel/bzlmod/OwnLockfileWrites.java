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

import com.google.devtools.build.lib.bazel.bzlmod.BazelLockFileFunction.LockfileState;
import com.google.devtools.build.lib.skyframe.PrecomputedValue.Precomputed;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import javax.annotation.Nullable;

/**
 * Tracks this server's own writes to the workspace lockfile so that they don't invalidate Skyframe.
 *
 * <p>Every module extension depends on the lockfile value, so a changed lockfile marks most of the
 * graph as dirty. A lockfile written at the end of a command would thus make the next command slow
 * even though nothing changed that this server doesn't already know about. Instead, as long as the
 * lockfile is unchanged since this server wrote it, the state from before the write keeps being
 * injected as {@link BazelLockFileFunction#LOCKFILE_STATE}, and the lockfile value in Skyframe
 * keeps its contents from before the write. Readers of this value call {@link #currentContents} to
 * get the written contents, which are what reading the file would return.
 *
 * <p>Any other change to the lockfile drops the recorded write and injects the new state. That
 * alone isn't enough if the file is back to the injected state, for example because it didn't exist
 * before this server's write and has since been deleted. Dropping a write therefore also changes
 * {@link #LOCKFILE_GENERATION}, which every SkyFunction that ran while the write was recorded and
 * may thus have seen the written contents depends on: the readers above, and the lockfile value
 * itself, which may have been read from the written file. Other nodes aren't affected, so that
 * results computed against the file as it was before the write are still reused.
 */
public final class OwnLockfileWrites {
  /** Changes whenever a recorded write to the lockfile, which readers may have seen, is dropped. */
  public static final Precomputed<Long> LOCKFILE_GENERATION =
      new Precomputed<>("lockfile_generation");

  /**
   * Changes whenever a recorded write changes the registry file hashes or the selected yanked
   * versions. With {@code --lockfile_mode=refresh}, the registries (and thus the yanked versions)
   * are rebuilt when this changes, as they were when the lockfile write invalidated the lockfile
   * value, but not after writes that leave these unchanged.
   */
  public static final Precomputed<Long> REGISTRY_INPUTS_VERSION =
      new Precomputed<>("registry_inputs_version");

  // Accessed from Skyframe threads and from the thread that writes the lockfile.

  // The state last injected into Skyframe.
  @GuardedBy("this")
  @Nullable
  private LockfileState injectedState;

  // The state the file is known to have: the one read when injectedState was chosen, or the one
  // right after this server's own write.
  @GuardedBy("this")
  @Nullable
  private LockfileState knownState;

  // The contents of this server's last write while the file still has knownState.
  @GuardedBy("this")
  @Nullable
  private BazelLockFileValue ownWrite;

  // Incremented whenever ownWrite is dropped.
  @GuardedBy("this")
  private long generation = 0;

  @GuardedBy("this")
  private long registryInputsVersion = 0;

  /**
   * Returns the state to inject for the lockfile located in the given directory. Must be called
   * before each command, before {@link #generation}.
   */
  public synchronized LockfileState stateToInject(@Nullable Path lockfileRoot) {
    LockfileState state = LockfileState.read(lockfileRoot);
    if (state.equals(knownState)) {
      return injectedState;
    }
    // The file changed in a way this server doesn't know about.
    if (ownWrite != null) {
      generation++;
      ownWrite = null;
    }
    injectedState = state;
    knownState = state;
    return injectedState;
  }

  /** Returns the generation to inject as {@link #LOCKFILE_GENERATION} for the current command. */
  public synchronized long generation() {
    return generation;
  }

  /** Returns the version to inject as {@link #REGISTRY_INPUTS_VERSION} for the current command. */
  public synchronized long registryInputsVersion() {
    return registryInputsVersion;
  }

  /**
   * Adds a dependency on the lockfile's generation if a write to it is recorded. Returns false if
   * that dependency is missing.
   */
  public boolean dependOnGenerationIfWritten(Environment env) throws InterruptedException {
    // Writes are only recorded between commands, so this is the same across restarts of the
    // calling SkyFunction.
    synchronized (this) {
      if (ownWrite == null) {
        return true;
      }
    }
    return LOCKFILE_GENERATION.get(env) != null;
  }

  /**
   * Returns the current contents of the lockfile, given its value in Skyframe, or null if a
   * Skyframe dependency is missing. For use by SkyFunctions.
   */
  @Nullable
  public BazelLockFileValue currentContents(Environment env, BazelLockFileValue skyframeValue)
      throws InterruptedException {
    if (!dependOnGenerationIfWritten(env)) {
      return null;
    }
    return currentContents(skyframeValue);
  }

  /** Returns the current contents of the lockfile, given its value in Skyframe. */
  public synchronized BazelLockFileValue currentContents(BazelLockFileValue skyframeValue) {
    return ownWrite != null ? ownWrite : skyframeValue;
  }

  /**
   * Records that this server wrote the given contents to the lockfile located in the given
   * directory, or failed to do so.
   */
  public synchronized void recordWrite(
      @Nullable Path lockfileRoot,
      BazelLockFileValue previous,
      BazelLockFileValue written,
      boolean success) {
    // Also bump if the write failed, as the file's contents are then unknown.
    if (!success
        || !previous.getRegistryFileHashes().equals(written.getRegistryFileHashes())
        || !previous.getSelectedYankedVersions().equals(written.getSelectedYankedVersions())) {
      registryInputsVersion++;
    }
    if (success) {
      knownState = LockfileState.read(lockfileRoot);
      ownWrite = written;
    } else {
      // The file may have been partially written, so its state is unknown. The next call to
      // stateToInject treats it as changed.
      knownState = null;
    }
  }
}
