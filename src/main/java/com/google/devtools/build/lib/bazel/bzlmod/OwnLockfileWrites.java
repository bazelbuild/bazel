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
import com.google.devtools.build.skyframe.SkyKey;
import javax.annotation.Nullable;

/**
 * Tracks this server's own writes to the lockfiles so that they don't invalidate Skyframe.
 *
 * <p>Every module extension depends on both lockfile values, so a changed lockfile marks most of
 * the graph as dirty. A lockfile written at the end of a command would thus make the next command
 * slow even though nothing changed that this server doesn't already know about. Instead, as long as
 * a lockfile is unchanged since this server wrote it, the state from before the write keeps being
 * injected as {@link BazelLockFileFunction#WORKSPACE_LOCKFILE_STATE} or {@link
 * BazelLockFileFunction#HIDDEN_LOCKFILE_STATE}, and the lockfile values in Skyframe keep their
 * contents from before the write. Readers of these values call {@link #currentContents} to get the
 * written contents, which are what reading the file would return.
 *
 * <p>Any other change to a lockfile drops the recorded write and injects the new state. That alone
 * isn't enough if the file is back to the injected state, for example because it didn't exist
 * before this server's write and has since been deleted. Dropping a write therefore also changes
 * the lockfile's generation ({@link #WORKSPACE_LOCKFILE_GENERATION} or {@link
 * #HIDDEN_LOCKFILE_GENERATION}), which every SkyFunction that ran while the write was recorded and
 * may thus have seen the written contents depends on: the readers above, and the lockfile value
 * itself, which may have been read from the written file. Other nodes aren't affected, so that
 * results computed against the file as it was before the write are still reused.
 */
public final class OwnLockfileWrites {
  /**
   * Changes whenever a recorded write to the workspace lockfile, which readers may have seen, is
   * dropped.
   */
  public static final Precomputed<Long> WORKSPACE_LOCKFILE_GENERATION =
      new Precomputed<>("workspace_lockfile_generation");

  /** Like {@link #WORKSPACE_LOCKFILE_GENERATION}, but for the hidden lockfile. */
  public static final Precomputed<Long> HIDDEN_LOCKFILE_GENERATION =
      new Precomputed<>("hidden_lockfile_generation");

  /**
   * Changes whenever a recorded write changes the registry file hashes or the selected yanked
   * versions of a lockfile. With {@code --lockfile_mode=refresh}, the registries (and thus the
   * yanked versions) are rebuilt when this changes, as they were when the lockfile write
   * invalidated the lockfile value, but not after writes that leave these unchanged.
   */
  public static final Precomputed<Long> REGISTRY_INPUTS_VERSION =
      new Precomputed<>("registry_inputs_version");

  private long registryInputsVersion = 0;

  private final TrackedLockfile workspaceLockfile = new TrackedLockfile();
  private final TrackedLockfile hiddenLockfile = new TrackedLockfile();

  private TrackedLockfile get(SkyKey lockfileKey) {
    return lockfileKey.equals(BazelLockFileValue.HIDDEN_KEY) ? hiddenLockfile : workspaceLockfile;
  }

  /**
   * Returns the state to inject for the lockfile with the given key, located in the given directory.
   * Must be called for both lockfiles before each command, before {@link #generation}.
   */
  public synchronized LockfileState stateToInject(SkyKey lockfileKey, @Nullable Path lockfileRoot) {
    TrackedLockfile lockfile = get(lockfileKey);
    LockfileState state = LockfileState.read(lockfileRoot);
    if (state.equals(lockfile.knownState)) {
      return lockfile.injectedState;
    }
    // The file changed in a way this server doesn't know about.
    if (lockfile.ownWrite != null) {
      lockfile.generation++;
      lockfile.ownWrite = null;
    }
    lockfile.injectedState = state;
    lockfile.knownState = state;
    return lockfile.injectedState;
  }

  /** Returns the version to inject as {@link #REGISTRY_INPUTS_VERSION} for the current command. */
  public synchronized long registryInputsVersion() {
    return registryInputsVersion;
  }

  /**
   * Returns the generation to inject for the lockfile with the given key for the current command.
   */
  public synchronized long generation(SkyKey lockfileKey) {
    return get(lockfileKey).generation;
  }

  /**
   * Adds a dependency on the generation of the lockfile with the given key if a write to it is
   * recorded. Returns false if that dependency is missing.
   */
  public boolean dependOnGenerationIfWritten(Environment env, SkyKey lockfileKey)
      throws InterruptedException {
    // Writes are only recorded between commands, so this is the same across restarts of the
    // calling SkyFunction.
    synchronized (this) {
      if (get(lockfileKey).ownWrite == null) {
        return true;
      }
    }
    Precomputed<Long> generation =
        lockfileKey.equals(BazelLockFileValue.HIDDEN_KEY)
            ? HIDDEN_LOCKFILE_GENERATION
            : WORKSPACE_LOCKFILE_GENERATION;
    return generation.get(env) != null;
  }

  /**
   * Returns the current contents of the lockfile with the given key, given the value of that key in
   * Skyframe, or null if a Skyframe dependency is missing. For use by SkyFunctions.
   */
  @Nullable
  public BazelLockFileValue currentContents(
      Environment env, SkyKey lockfileKey, BazelLockFileValue skyframeValue)
      throws InterruptedException {
    if (!dependOnGenerationIfWritten(env, lockfileKey)) {
      return null;
    }
    return currentContents(lockfileKey, skyframeValue);
  }

  /**
   * Returns the current contents of the lockfile with the given key, given the value of that key in
   * Skyframe.
   */
  public synchronized BazelLockFileValue currentContents(
      SkyKey lockfileKey, BazelLockFileValue skyframeValue) {
    BazelLockFileValue ownWrite = get(lockfileKey).ownWrite;
    return ownWrite != null ? ownWrite : skyframeValue;
  }

  /**
   * Records that this server wrote the given contents to the lockfile with the given key, located
   * in the given directory, or failed to do so.
   */
  public synchronized void recordWrite(
      SkyKey lockfileKey,
      Path lockfileRoot,
      BazelLockFileValue previous,
      BazelLockFileValue written,
      boolean success) {
    TrackedLockfile lockfile = get(lockfileKey);
    // Also bump if the write failed, as the file's contents are then unknown.
    if (!success
        || !previous.getRegistryFileHashes().equals(written.getRegistryFileHashes())
        || !previous.getSelectedYankedVersions().equals(written.getSelectedYankedVersions())) {
      registryInputsVersion++;
    }
    if (success) {
      lockfile.knownState = LockfileState.read(lockfileRoot);
      lockfile.ownWrite = written;
    } else {
      // The file may have been partially written, so its state is unknown. The next call to
      // stateToInject treats it as changed.
      lockfile.knownState = null;
    }
  }

  // Accessed from Skyframe threads and from the threads that write the lockfiles in parallel, so
  // guarded by the enclosing instance.
  private static final class TrackedLockfile {
    // The state last injected into Skyframe.
    @Nullable private LockfileState injectedState;
    // The state the file is known to have: the one read when injectedState was chosen, or the one
    // right after this server's own write.
    @Nullable private LockfileState knownState;
    // The contents of this server's last write while the file still has knownState.
    @Nullable private BazelLockFileValue ownWrite;
    // Incremented whenever ownWrite is dropped.
    private long generation = 0;
  }
}
