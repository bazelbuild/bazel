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

package com.google.devtools.build.lib.shell;

import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;

/** Lets other threads wait for the process start that a single thread is currently carrying out. */
final class StartInProgress {
  // The latch of the latest start, which is open if that start has ended.
  private volatile CountDownLatch latest = new CountDownLatch(0);

  /** Runs {@code start}. Must not be called concurrently. */
  <T> T run(Callable<T> start) throws Exception {
    var ended = new CountDownLatch(1);
    // This has to be visible to other threads before the process is forked; see await().
    latest = ended;
    try {
      return start.call();
    } finally {
      ended.countDown();
    }
  }

  /**
   * Waits until the start in progress, if any, has succeeded or failed. Doesn't wait for starts
   * that begin after this method has been called.
   *
   * <p>After this method returns, no process started through {@link #run} still holds an inherited
   * copy of a file descriptor that the caller closed before the call. All accesses to a volatile
   * field have a single total order that agrees with the order in each thread. So either the read
   * below sees the latch of a start and waits for it, or the read, and with it the close, comes
   * before the write in {@link #run}, and with it the fork.
   */
  void await() throws InterruptedException {
    latest.await();
  }
}
