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
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.devtools.build.lib.remote.util.BulkTransfers.mergeBulkTransfer;

import com.google.common.collect.ImmutableList;
import com.google.common.util.concurrent.ForwardingListenableFuture.SimpleForwardingListenableFuture;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class BulkTransfersTest {
  @Test
  public void mergeBulkTransfer_interruptedCompletionThread_preservesResultAndInterrupt()
      throws Exception {
    SettableFuture<Void> transfer = SettableFuture.create();
    ListenableFuture<Void> merged = mergeBulkTransfer(ImmutableList.of(transfer));

    Thread.currentThread().interrupt();
    try {
      transfer.set(null);
      assertThat(getDone(merged)).isNull();
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted(); // Clear the interrupt before returning to the test runner.
    }
  }

  @Test
  public void mergeBulkTransfer_cancelledWhileMerging_doesNotInterruptCompletingThread()
      throws Exception {
    // Three waiters share one transfer, like a download deduplicated by AsyncTaskCache. The thread
    // that completes the transfer notifies them one after another. The middle waiter is cancelled
    // with interruption, as getFromFuture does when its thread is interrupted, at the moment the
    // completing thread is merging that waiter's transfers.
    SettableFuture<Void> transfer = SettableFuture.create();
    AtomicReference<ListenableFuture<Void>> cancelledMerged = new AtomicReference<>();
    ListenableFuture<Void> cancelsItsWaiterWhenRead =
        new SimpleForwardingListenableFuture<Void>(transfer) {
          @Override
          public Void get() throws InterruptedException, ExecutionException {
            Void result = super.get();
            cancelledMerged.get().cancel(/* mayInterruptIfRunning= */ true);
            return result;
          }
        };
    ListenableFuture<Void> mergedBefore = mergeBulkTransfer(ImmutableList.of(transfer));
    cancelledMerged.set(mergeBulkTransfer(ImmutableList.of(cancelsItsWaiterWhenRead)));
    ListenableFuture<Void> mergedAfter = mergeBulkTransfer(ImmutableList.of(transfer));

    transfer.set(null);

    // Read and clear the flag first so that a failed assertion can't leak it to the test runner.
    boolean completingThreadInterrupted = Thread.interrupted();
    assertThat(cancelledMerged.get().isCancelled()).isTrue();
    assertThat(getDone(mergedBefore)).isNull();
    assertThat(getDone(mergedAfter)).isNull();
    assertThat(completingThreadInterrupted).isFalse();
  }
}
