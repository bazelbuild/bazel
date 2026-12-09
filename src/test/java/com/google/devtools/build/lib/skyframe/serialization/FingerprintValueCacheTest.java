// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static com.google.devtools.build.lib.skyframe.serialization.PackedFingerprint.getFingerprintForTesting;
import static com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.immediateWriteStatus;
import static org.junit.Assert.assertThrows;

import com.google.common.testing.GcFinalization;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.LookupAbandonedException;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.MissingSharedValueBytesException;
import com.google.devtools.build.lib.skyframe.serialization.SharedValueDeserializationContext.PeerFailedException;
import com.google.devtools.build.lib.skyframe.serialization.WriteStatuses.SettableWriteStatus;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.lang.ref.Reference;
import java.lang.ref.WeakReference;
import java.util.concurrent.ExecutionException;
import org.junit.Test;
import org.junit.runner.RunWith;

@RunWith(TestParameterInjector.class)
public final class FingerprintValueCacheTest {
  // FingerprintValueService delegates getOrClaimPutOperation and getOrClaimGetOperation to
  // FingerprintValueCache. The tests here test the logic in FingerprintValueCache but go through
  // through the FingerprintValueService to improve coverage there.

  @Test
  public void putOperation_isCached() {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);

    Object value = new Object();

    SettableFuture<PutOperation> op1 = SettableFuture.create();
    Object result = service.getOrClaimPutOperation(value, op1);
    assertThat(result).isNull();

    SettableFuture<PutOperation> op2 = SettableFuture.create();
    result = service.getOrClaimPutOperation(value, op2);
    assertThat(result).isSameInstanceAs(op1);
  }

  @Test
  public void getOperation_isCached() {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);

    PackedFingerprint fingerprint = getFingerprintForTesting("foo");

    SettableFuture<Object> op1 = SettableFuture.create();
    Object result = service.getOrClaimGetOperation(fingerprint, op1);
    assertThat(result).isNull();

    SettableFuture<Object> op2 = SettableFuture.create();
    result = service.getOrClaimGetOperation(fingerprint, op2);
    assertThat(result).isSameInstanceAs(op1);
  }

  @Test
  public void putOperation_isUnwrapped() {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);

    Object value = new Object();

    SettableFuture<PutOperation> putOp1 = SettableFuture.create();
    Object putResult = service.getOrClaimPutOperation(value, putOp1);
    assertThat(putResult).isNull();

    // Sets the `PutOperation` in `putOp1`, which triggers the first stage of unwrapping and
    // populates the reverse service.
    PackedFingerprint fingerprint = getFingerprintForTesting("foo");
    SettableWriteStatus writeStatus = new SettableWriteStatus();
    putOp1.set(new PutOperation(fingerprint, writeStatus));

    // A get of `fingerprint` now returns `value` immediately.
    SettableFuture<Object> getOp = SettableFuture.create();
    Object getResult = service.getOrClaimGetOperation(fingerprint, getOp);
    assertThat(getResult).isSameInstanceAs(value);

    // A second "put" of `value' sees the original, wrapped `putOp1`.
    SettableFuture<PutOperation> putOp2 = SettableFuture.create();
    putResult = service.getOrClaimPutOperation(value, putOp2);
    assertThat(putResult).isSameInstanceAs(putOp1);

    // Setting the write status fully unwraps the value.
    writeStatus.markSuccess();
    putResult = service.getOrClaimPutOperation(value, putOp2);
    assertThat(putResult).isSameInstanceAs(fingerprint);
  }

  @Test
  public void getOperation_isUnwrapped() {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);

    PackedFingerprint fingerprint = getFingerprintForTesting("foo");

    SettableFuture<Object> getOp = SettableFuture.create();
    Object result = service.getOrClaimGetOperation(fingerprint, getOp);
    assertThat(result).isNull();

    // The first put operation is owned by the caller.
    Object value = new Object();
    SettableFuture<PutOperation> putOp = SettableFuture.create();
    Object putResult = service.getOrClaimPutOperation(value, putOp);
    assertThat(putResult).isNull();

    // Completes the `getOp`, causing it to be unwrapped.
    getOp.set(value);

    // The next put operation gets the unwrapped fingerprint.
    SettableFuture<PutOperation> putOp2 = SettableFuture.create();
    putResult = service.getOrClaimPutOperation(value, putOp2);
    assertThat(putResult).isSameInstanceAs(fingerprint);

    // Completing `putOp` overwrites values, but this is benign because `value`s fingerprint should
    // be deterministic.
    PackedFingerprint fingerprint2 = getFingerprintForTesting("foo");
    putOp.set(new PutOperation(fingerprint2, immediateWriteStatus()));

    SettableFuture<PutOperation> putOp3 = SettableFuture.create();
    putResult = service.getOrClaimPutOperation(value, putOp3);
    assertThat(putResult).isSameInstanceAs(fingerprint2);
  }

  @Test
  public void notLinkedPut_doesNotAddGetEntry(@TestParameter FingerprintValueCache.SyncMode mode) {
    FingerprintValueService service = FingerprintValueService.createForTesting(mode);

    // Puts the `fingerprint` to `value` association into the service.
    PackedFingerprint fingerprint = getFingerprintForTesting("foo");
    Object value = new Object();
    Object result =
        service.getOrClaimPutOperation(
            value, immediateFuture(new PutOperation(fingerprint, immediateWriteStatus())));
    assertThat(result).isNull();

    SettableFuture<Object> getOperation = SettableFuture.create();
    result = service.getOrClaimGetOperation(fingerprint, getOperation);
    switch (mode) {
      case LINKED:
        assertThat(result).isSameInstanceAs(value);
        break;
      case NOT_LINKED:
        // The reverse, `fingerprint` to `value` entry, is not added to the cache when NOT_LINKED.
        assertThat(result).isNull();
        break;
    }
  }

  @Test
  public void notLinkedGet_doesNotAddPutEntry(@TestParameter FingerprintValueCache.SyncMode mode) {
    FingerprintValueService service = FingerprintValueService.createForTesting(mode);

    // Puts the `value` to `fingerprint` association into the service.
    PackedFingerprint fingerprint = getFingerprintForTesting("foo");
    Object value = new Object();
    Object result = service.getOrClaimGetOperation(fingerprint, immediateFuture(value));
    assertThat(result).isNull();

    var putOperation = SettableFuture.<PutOperation>create();
    result = service.getOrClaimPutOperation(value, putOperation);
    switch (mode) {
      case LINKED:
        assertThat(result).isSameInstanceAs(fingerprint);
        break;
      case NOT_LINKED:
        // The reverse `value` to `fingerprint` entry is not added to the cache when NOT_LINKED.
        assertThat(result).isNull();
        break;
    }
  }

  @Test(timeout = 30000) // timeout in case GcFinalization#awaitClear doesn't finish for any reason
  public void missingSharedValueBytesException_isCached() throws InterruptedException {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.NOT_LINKED);

    PackedFingerprint fingerprint = getFingerprintForTesting("missing");

    SettableFuture<Object> op1 = SettableFuture.create();
    Object result = service.getOrClaimGetOperation(fingerprint, op1);
    assertThat(result).isNull();

    // Completes op1 with a MissingFingerprintValueException.
    op1.setException(MissingSharedValueBytesException.INSTANCE);

    // Creates a "control" object that should be collected because there are no
    // other strong references to it.
    PackedFingerprint controlFingerprint = getFingerprintForTesting("control");
    var controlFuture = immediateFuture(new Object());
    var _ = service.getOrClaimGetOperation(controlFingerprint, controlFuture);

    WeakReference<Object> controlWeakReference = new WeakReference<>(controlFuture);
    controlFuture = null;
    GcFinalization.awaitClear(controlWeakReference);

    // Forces cache maintenance to remove controlFuture that was just GC'd.
    service.cacheCleanUpForTesting();

    // The control object should be gone.
    assertThat(service.getOrClaimGetOperation(controlFingerprint, SettableFuture.create()))
        .isNull();

    // A second get of `fingerprint` should now return an immediate failed future from
    // the cache. Note the absence of setting `op2`.
    SettableFuture<Object> op2 = SettableFuture.create();
    result = service.getOrClaimGetOperation(fingerprint, op2);

    assertThat(result).isNotNull(); // if this is null, the cache is not working.
    assertThat(result).isInstanceOf(ListenableFuture.class);

    ListenableFuture<?> cachedFuture = (ListenableFuture<?>) result;
    assertThat(cachedFuture.isDone()).isTrue();
    ExecutionException e = assertThrows(ExecutionException.class, cachedFuture::get);
    assertThat(e).hasCauseThat().isSameInstanceAs(MissingSharedValueBytesException.INSTANCE);
  }

  @Test
  public void serializationCache_respectsMaxSize(@TestParameter({"0", "2"}) int maxSize) {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(
            FingerprintValueCache.SyncMode.NOT_LINKED, maxSize);

    Object[] values = new Object[10];
    try {
      for (int i = 0; i < values.length; i++) {
        values[i] = new Object();
        PackedFingerprint fingerprint = getFingerprintForTesting("fp-" + i);
        assertThat(
                service.getOrClaimPutOperation(
                    values[i],
                    immediateFuture(new PutOperation(fingerprint, immediateWriteStatus()))))
            .isNull();
      }

      service.cacheCleanUpForTesting();
      assertThat(service.getSerializationCacheSizeForTesting()).isEqualTo(maxSize);
    } finally {
      Reference.reachabilityFence(values);
    }
  }

  @Test
  public void serializationCache_invalidMaxSizeThrows() {
    assertThrows(
        IllegalArgumentException.class,
        () -> new FingerprintValueCache(FingerprintValueCache.SyncMode.NOT_LINKED, -2));
  }

  private enum AbandonedFailure {
    LOOKUP_ABANDONED {
      @Override
      LookupAbandonedException create() {
        return new LookupAbandonedException(new InterruptedException("abandoned"));
      }
    },
    PEER_FAILED {
      @Override
      LookupAbandonedException create() {
        return new PeerFailedException(new IOException("peer failed"));
      }
    };

    abstract LookupAbandonedException create();
  }

  @Test
  public void lookupAbandonedException_isRemoved(@TestParameter AbandonedFailure failure) {
    FingerprintValueService service =
        FingerprintValueService.createForTesting(FingerprintValueCache.SyncMode.LINKED);

    PackedFingerprint fingerprint = getFingerprintForTesting("abandoned");
    SettableFuture<Object> op1 = SettableFuture.create();
    assertThat(service.getOrClaimGetOperation(fingerprint, op1)).isNull();

    SettableFuture<Object> op2 = SettableFuture.create();
    try {
      // Failing with LookupAbandonedException removes op1 even while it remains strongly
      // referenced.
      op1.setException(failure.create());

      assertThat(service.getOrClaimGetOperation(fingerprint, op2)).isNull();
    } finally {
      Reference.reachabilityFence(op1);
    }

    // A concurrent linked put overwrites op2; failing op2 afterward must not remove the live value.
    Object value = new Object();
    assertThat(
            service.getOrClaimPutOperation(
                value, immediateFuture(new PutOperation(fingerprint, immediateWriteStatus()))))
        .isNull();
    op2.setException(failure.create());

    assertThat(service.getOrClaimGetOperation(fingerprint, SettableFuture.create()))
        .isSameInstanceAs(value);
  }
}
