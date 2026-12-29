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
package com.google.devtools.build.lib.actions;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.Sets;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventHandler;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Counts the actions that failed in a {@code --keep_going} build, to stop it once there are too
 * many.
 *
 * <p>Only registered as an {@link ActionContext} if there is a limit. There is one instance per
 * invocation, so that the count spans all of its Skyframe evaluations (each exclusive test has its
 * own).
 */
@ThreadSafe
public final class ActionFailureLimit implements ActionContext {
  private final int limit;
  private final EventHandler eventHandler;
  // Keyed by primary output, which identifies an action even if it is shared.
  private final Set<Artifact> failedActions = Sets.newConcurrentHashSet();
  private final AtomicBoolean reached = new AtomicBoolean(false);

  public ActionFailureLimit(int limit, EventHandler eventHandler) {
    checkArgument(limit > 0, limit);
    this.limit = limit;
    this.eventHandler = checkNotNull(eventHandler);
  }

  /**
   * Records that an action failed. Recording the same action again has no effect.
   *
   * <p>Must be called before the failure is visible to Skyframe, so that the failure that reaches
   * the limit is also the one that stops the evaluation.
   *
   * @return whether the limit has been reached
   */
  public boolean recordFailure(ActionAnalysisMetadata action) {
    // An interrupted action is being cancelled, so its failure may just be a symptom of that.
    if (!Thread.currentThread().isInterrupted()
        && failedActions.add(action.getPrimaryOutput())
        && failedActions.size() >= limit
        && reached.compareAndSet(false, true)) {
      eventHandler.handle(
          Event.error(
              String.format(
                  "Stopping: %d %s failed (--keep_going_max_action_failures=%d). Results are"
                      + " incomplete.",
                  limit, limit == 1 ? "action" : "actions", limit)));
    }
    return reached.get();
  }

  /** Returns whether the limit has been reached. Never returns to false. */
  public boolean isReached() {
    return reached.get();
  }
}
