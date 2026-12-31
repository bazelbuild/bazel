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
package com.google.devtools.build.lib.server;

import com.google.devtools.build.lib.vfs.Path;

/**
 * A shared lock on a file that this server holds for the program that the client executes after the
 * command, as for {@code bazel run}. The client locks the file too before it starts the program, so
 * that the file stays locked until the program has exited.
 */
public interface ExecLock {
  /** The locked file. */
  Path file();

  /** Releases the lock of this server, once the client holds its own or is gone. */
  void release();
}
