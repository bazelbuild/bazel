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

import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import java.io.IOException;

/** {@link LocalProcessExecutor} backed by Blaze's {@link SubprocessBuilder}. */
final class SubprocessLocalProcessExecutor implements LocalProcessExecutor {
  static final SubprocessLocalProcessExecutor INSTANCE = new SubprocessLocalProcessExecutor();

  private SubprocessLocalProcessExecutor() {}

  @Override
  public Result execute(Request request) throws IOException, InterruptedException {
    SubprocessBuilder subprocessBuilder = new SubprocessBuilder(request.clientEnv());
    subprocessBuilder.setWorkingDirectory(request.workingDirectory().getPathFile());
    subprocessBuilder.setStdout(request.stdoutPath().getPathFile());
    subprocessBuilder.setStderr(request.stderrPath().getPathFile());
    subprocessBuilder.setEnv(request.env());
    if (!request.timeout().isZero()) {
      subprocessBuilder.setTimeoutMillis(request.timeout().toMillis());
    }
    subprocessBuilder.setArgv(request.argv());
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }

    Subprocess subprocess = subprocessBuilder.start();
    try {
      subprocess.getOutputStream().close();
      subprocess.waitFor();
      return new Result(subprocess.exitValue(), subprocess.timedout());
    } catch (InterruptedException | IOException e) {
      subprocess.destroyAndWait();
      throw e;
    }
  }
}
