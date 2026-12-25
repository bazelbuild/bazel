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
package com.google.devtools.build.lib.exec;

import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import java.io.IOException;
import java.time.Duration;

/** An {@link IdleTask} to delete the shared copies that no runfiles tree uses any longer. */
public final class SharedRunfilesCopiesGarbageCollectorIdleTask implements IdleTask {
  private final SharedRunfilesCopies sharedCopies;

  public SharedRunfilesCopiesGarbageCollectorIdleTask(SharedRunfilesCopies sharedCopies) {
    this.sharedCopies = sharedCopies;
  }

  @Override
  public String displayName() {
    return "Shared runfiles copies garbage collector";
  }

  @Override
  public Duration delay() {
    // Doesn't slow down the next command if it follows soon.
    return Duration.ofMinutes(5);
  }

  @Override
  public void run() throws IdleTaskException, InterruptedException {
    try {
      sharedCopies.deleteUnusedCopies();
    } catch (IOException e) {
      throw new IdleTaskException(e);
    }
  }
}
