// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.worker;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Worker;

/** Internal handoff for a validated native SWC request that requires clone-staged CLI execution. */
final class ClonePrivateSwcFallbackException extends UserExecException {
  private final ImmutableList<String> cliArguments;

  ClonePrivateSwcFallbackException(ImmutableList<String> cliArguments) {
    super(
        FailureDetail.newBuilder()
            .setMessage("Native clone-private SWC worker requires clone-staged CLI execution")
            .setWorker(Worker.newBuilder().setCode(Worker.Code.FINISH_FAILURE))
            .build());
    this.cliArguments = cliArguments;
  }

  ImmutableList<String> cliArguments() {
    return cliArguments;
  }
}
