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
package com.google.devtools.build.lib.remote.util;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static com.google.devtools.build.lib.remote.util.BulkTransfers.mergeBulkTransfer;

import com.google.common.collect.ImmutableList;
import com.google.common.util.concurrent.SettableFuture;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link BulkTransfers}. */
@RunWith(JUnit4.class)
public class BulkTransfersTest {

  @Test
  public void mergeBulkTransfer_completedByInterruptedThread_succeeds() throws Exception {
    var transfer = SettableFuture.<Void>create();
    var merged = mergeBulkTransfer(ImmutableList.of(immediateVoidFuture(), transfer));

    boolean stillInterrupted;
    Thread.currentThread().interrupt();
    try {
      transfer.set(null);
    } finally {
      stillInterrupted = Thread.interrupted();
    }

    assertThat(stillInterrupted).isTrue();
    assertThat(merged.isDone()).isTrue();
    assertThat(merged.get()).isNull();
  }
}
