// Copyright 2017 The Bazel Authors. All rights reserved.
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

import java.io.IOException;

/** Something that can create subprocesses. */
public interface SubprocessFactory {
  /**
   * Create a subprocess according to the specified parameters.
   *
   * @throws IOException if the underlying file is not executable or cannot be found
   */
  Subprocess create(SubprocessBuilder params) throws IOException;

  /**
   * Waits until the subprocess start in progress in this factory, if any, has succeeded or failed.
   * Doesn't wait for starts that are queued or begin later.
   *
   * <p>On some systems, a subprocess holds copies of all open file descriptors between fork and
   * exec. While it has such a copy of a file that was open for writing, executing that file fails
   * with ETXTBSY, even if Bazel has closed the file. Call this method after closing an executable
   * file and before asking a process that already runs to execute it. Subprocesses created by this
   * factory don't need it. It doesn't help against processes that are started in another way.
   */
  default void awaitStartInProgress() throws InterruptedException {}
}
