// Copyright 2021 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe;

import com.google.devtools.build.lib.vfs.PathFragment;
import javax.annotation.Nullable;

/** Callback interface to receive {@link WorkspaceInfoFromDiff} when synchronizing the workspace. */
public interface WorkspaceInfoFromDiffReceiver {
  void syncWorkspaceInfoFromDiff(
      PathFragment packagePath, @Nullable WorkspaceInfoFromDiff workspaceInfoFromDiff);

  /**
   * Called at the start of each command (via {@link SkyframeExecutor#noteCommandStart}), after all
   * {@code BlazeModule#beforeCommand} hooks have completed and before workspace synchronization.
   *
   * <p>Implementations that retain per-command state derived from {@link WorkspaceInfoFromDiff}
   * should clear it here rather than in {@code BlazeModule#beforeCommand}, so that asynchronous
   * work from the previous command (such as BES uploads awaited in {@code
   * BuildEventServiceModule#beforeCommand}) finishes before the state is reset.
   */
  default void noteCommandStart() {}
}
