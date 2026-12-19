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
package com.google.devtools.build.lib.remote;

import static com.google.common.util.concurrent.Futures.immediateFailedFuture;

import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputPrefetcher;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.Spawn;
import java.io.IOException;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/**
 * Prefetches with the prefetcher of whichever command is running.
 *
 * <p>Completion events are stored in Skyframe and replayed by later commands together with the file
 * system their paths belong to. Giving that file system the prefetcher of the command that created
 * it would retain the remote state of every command that completed a target for the lifetime of the
 * server, and downloads for replayed events would go to a prefetcher that has been shut down.
 */
final class RunningCommandInputPrefetcher implements ActionInputPrefetcher {
  @Nullable private volatile ActionInputPrefetcher prefetcher;

  void set(ActionInputPrefetcher prefetcher) {
    this.prefetcher = prefetcher;
  }

  void clear() {
    this.prefetcher = null;
  }

  @Override
  public ListenableFuture<Void> prefetchFiles(
      @Nullable ActionExecutionMetadata action,
      @Nullable Spawn spawn,
      Supplier<Iterable<? extends ActionInput>> expandedInputs,
      InputMetadataProvider metadataProvider,
      Priority priority,
      Reason reason) {
    ActionInputPrefetcher current = prefetcher;
    if (current == null) {
      return immediateFailedFuture(
          new IOException(
              "Remote files can't be downloaded while no command with a remote cache is running"));
    }
    return current.prefetchFiles(action, spawn, expandedInputs, metadataProvider, priority, reason);
  }
}
