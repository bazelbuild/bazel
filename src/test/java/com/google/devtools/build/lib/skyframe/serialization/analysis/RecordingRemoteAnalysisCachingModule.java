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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.buildtool.buildevent.BuildCompleteEvent;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import javax.annotation.Nullable;

/**
 * Test-only {@link BlazeModule} that installs a {@link RecordingRemoteAnalysisCachingEventListener}
 * on each command and snapshots the per-build Skycache coordinator and reader deps before {@code
 * SkyframeExecutor#notifyCommandComplete} clears them.
 */
public final class RecordingRemoteAnalysisCachingModule extends BlazeModule {
  @Nullable private SkycacheCoordinator lastCoordinator;
  @Nullable private SkycacheReaderDepsProvider lastReaderDeps;

  @Override
  public void beforeCommand(CommandEnvironment env) {
    env.overrideSkycacheListenerForTesting(new RecordingRemoteAnalysisCachingEventListener());
    lastCoordinator = env.getSkyframeExecutor().getSkycacheCoordinator();
    lastReaderDeps = env.getSkyframeExecutor().getSkycacheReaderDepsProvider();
    env.getEventBus()
        .register(
            new Object() {
              @Subscribe
              public void onBuildComplete(BuildCompleteEvent event) {
                lastCoordinator = env.getSkyframeExecutor().getSkycacheCoordinator();
                lastReaderDeps = env.getSkyframeExecutor().getSkycacheReaderDepsProvider();
              }
            });
  }

  public SkycacheCoordinator getLastCoordinator() {
    return lastCoordinator;
  }

  public SkycacheReaderDepsProvider getLastReaderDeps() {
    return lastReaderDeps;
  }
}
