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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateFailedFuture;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doCallRealMethod;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.Digest;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.EnvironmentalExecException;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.remote.common.BulkTransferException;
import com.google.devtools.build.lib.remote.common.CacheNotFoundException;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link SpawnRunner}. */
@RunWith(JUnit4.class)
public final class SpawnRunnerTest {

  @Test
  public void prefetchInputsAndWait_missingBlobOfUnknownInput_retriesBuild() throws Exception {
    var e =
        prefetchWithFailure(
            new CacheNotFoundException(
                Digest.getDefaultInstance(), PathFragment.create("unknown")));

    assertThat(exitCode(e)).isEqualTo(ExitCode.REMOTE_CACHE_EVICTED);
  }

  @Test
  public void prefetchInputsAndWait_localError_doesNotRetryBuild() throws Exception {
    var e = prefetchWithFailure(new IOException("No space left on device"));

    assertThat(exitCode(e)).isEqualTo(ExitCode.REMOTE_ERROR);
    assertThat(e).hasMessageThat().contains("No space left on device");
  }

  private static ExitCode exitCode(EnvironmentalExecException e) {
    return ActionExecutionException.fromExecException(e, new ActionsTestUtil.NullAction())
        .getDetailedExitCode()
        .getExitCode();
  }

  private static EnvironmentalExecException prefetchWithFailure(IOException failure)
      throws Exception {
    var context = mock(SpawnExecutionContext.class);
    var inputMetadataProvider = mock(InputMetadataProvider.class);
    when(inputMetadataProvider.getInput(any(PathFragment.class))).thenReturn(null);
    when(context.getInputMetadataProvider()).thenReturn(inputMetadataProvider);
    when(context.prefetchInputs())
        .thenReturn(immediateFailedFuture(new BulkTransferException(failure)));
    doCallRealMethod().when(context).prefetchInputsAndWait();
    return assertThrows(EnvironmentalExecException.class, context::prefetchInputsAndWait);
  }
}
