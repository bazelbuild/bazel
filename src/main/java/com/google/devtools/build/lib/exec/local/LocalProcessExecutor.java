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
package com.google.devtools.build.lib.exec.local;

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import java.time.Duration;
import javax.annotation.Nullable;

/**
 * Executes a single local OS subprocess for {@link LocalSpawnRunner}.
 *
 * <p>Implementations handle only process spawning, I/O redirection, timeout enforcement, and
 * interrupt-driven termination, leaving Blaze-level staging (inputs, runfiles, resource locks, and
 * {@code SpawnResult} construction) to {@link LocalSpawnRunner}.
 */
interface LocalProcessExecutor {

  /** Parameters for a single local subprocess execution. */
  record Request(
      ImmutableList<String> argv,
      @Nullable ImmutableMap<String, String> env,
      ImmutableMap<String, String> clientEnv,
      Path workingDirectory,
      Path stdoutPath,
      Path stderrPath,
      Duration timeout) {
    public Request {
      requireNonNull(argv, "argv");
      requireNonNull(clientEnv, "clientEnv");
      requireNonNull(workingDirectory, "workingDirectory");
      requireNonNull(stdoutPath, "stdoutPath");
      requireNonNull(stderrPath, "stderrPath");
      requireNonNull(timeout, "timeout");
    }
  }

  /** Termination outcome of a completed local subprocess execution. */
  record Result(int rawExitCode, boolean timedOut) {}

  /**
   * Executes the subprocess described by {@code request} and waits for it to terminate.
   *
   * <p>If the calling thread is interrupted while waiting, implementations must terminate the
   * subprocess and wait for it to exit before throwing {@link InterruptedException}.
   */
  Result execute(Request request) throws IOException, InterruptedException;
}
