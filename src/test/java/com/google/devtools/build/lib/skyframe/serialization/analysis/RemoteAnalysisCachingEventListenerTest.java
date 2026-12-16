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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.RemoteAnalysisCacheStatistics.UploadPhaseTimings;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.NoCachedData;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.Restart;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievalContext;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.RetrievedValue;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.ArrayList;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Unit tests for {@link RemoteAnalysisCachingEventListener} and {@link
 * RecordingRemoteAnalysisCachingEventListener}.
 */
@RunWith(JUnit4.class)
public final class RemoteAnalysisCachingEventListenerTest {

  private static final SkyFunctionName FUNCTION_A = SkyFunctionName.createHermetic("FUNCTION_A");
  private static final SkyFunctionName FUNCTION_B = SkyFunctionName.createHermetic("FUNCTION_B");

  private record TestKey(SkyFunctionName functionName, String name) implements SkyKey {}

  @Test
  public void baseListener_countsHitsMissesAndExceptions() {
    var listener = new RemoteAnalysisCachingEventListener();
    SkyKey hitKey = new TestKey(FUNCTION_A, "hit");
    SkyKey missKey = new TestKey(FUNCTION_B, "miss");
    SkyKey notAttemptedKey = new TestKey(FUNCTION_B, "not_attempted");
    SkyKey errorKey = new TestKey(FUNCTION_A, "error");

    listener.recordRetrievalResult(new RetrievedValue(new SkyValue() {}), hitKey, 100L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), missKey, 200L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_NOT_ATTEMPTED), notAttemptedKey, 50L);
    listener.recordRetrievalResult(Restart.RESTART, hitKey, 10L);
    listener.recordSerializationException(
        new SerializationException("boom"), errorKey, ImmutableMap.of());

    assertThat(listener.getCacheHitsCount()).isEqualTo(1);
    assertThat(listener.getCacheMissesCount()).isEqualTo(2);
    assertThat(listener.getHitsBySkyFunctionName().get(FUNCTION_A).get()).isEqualTo(1);
    assertThat(listener.getMissesBySkyFunctionName().get(FUNCTION_B).get()).isEqualTo(1);
    assertThat(listener.getMissesBySkyFunctionName().get(FUNCTION_A).get()).isEqualTo(1);
    assertThat(listener.getSerializationExceptionCounts()).isEqualTo(1);
  }

  @Test
  public void recordingListener_tracksSerializedHitAndMissedKeys() {
    var listener = new RecordingRemoteAnalysisCachingEventListener();

    SkyKey serializedKey = new TestKey(FUNCTION_A, "serialized");
    SkyKey hitKey = new TestKey(FUNCTION_A, "hit");
    SkyKey missKey = new TestKey(FUNCTION_B, "miss");
    SkyKey notAttemptedKey = new TestKey(FUNCTION_B, "not_attempted");
    SkyKey errorKey = new TestKey(FUNCTION_A, "error");

    listener.recordSerializedNode(serializedKey);
    listener.recordRetrievalResult(new RetrievedValue(new SkyValue() {}), hitKey, 100L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_SKYVALUE_MISS), missKey, 200L);
    listener.recordRetrievalResult(
        NoCachedData.of(MissReason.MISS_REASON_NOT_ATTEMPTED), notAttemptedKey, 50L);
    listener.recordSerializationException(
        new SerializationException("boom"), errorKey, ImmutableMap.of());

    assertThat(listener.getSerializedKeys()).containsExactly(serializedKey);
    assertThat(listener.getSerializedKeysCount()).isEqualTo(1);
    assertThat(listener.getSkyfunctionCounts()).hasCount(FUNCTION_A, 1);
    assertThat(listener.getCacheHits()).containsExactly(hitKey);
    assertThat(listener.getCacheMisses()).containsExactly(missKey, errorKey);
    assertThat(listener.getCacheHitsCount()).isEqualTo(1);
    assertThat(listener.getCacheMissesCount()).isEqualTo(2);
  }

  @Test
  public void recordSerializedNode_notifiesTestListener() {
    var listener = new RemoteAnalysisCachingEventListener();
    List<SkyKey> observed = new ArrayList<>();
    listener.setSerializedNodeListenerForTesting(observed::add);

    SkyKey key1 = new TestKey(FUNCTION_A, "one");
    SkyKey key2 = new TestKey(FUNCTION_B, "two");

    listener.recordSerializedNode(key1);
    listener.recordSerializedNode(key2);

    assertThat(observed).containsExactly(key1, key2).inOrder();
  }

  @Test
  public void recordUploadPhaseTimings_storesTimings() {
    var listener = new RemoteAnalysisCachingEventListener();
    assertThat(listener.getUploadPhaseTimings()).isNull();

    UploadPhaseTimings timings =
        UploadPhaseTimings.newBuilder()
            .setMaterializeNodeGraphMicros(10)
            .setComputeLeafIdsAndUploadOrderMicros(20)
            .setDriveUploadsMicros(30)
            .setAwaitWritesMicros(40)
            .build();

    listener.recordUploadPhaseTimings(timings);
    assertThat(listener.getUploadPhaseTimings()).isEqualTo(timings);
  }

  @Test
  public void recordMethods_rejectNull() {
    var listener = new RemoteAnalysisCachingEventListener();
    assertThrows(NullPointerException.class, () -> listener.recordSerializedNode(null));
    assertThrows(NullPointerException.class, () -> listener.recordUploadPhaseTimings(null));
  }

  @Test
  public void retrievalContext_markResultRecorded_returnsTrueOnlyOnce() {
    var context = new RetrievalContext();
    assertThat(context.markResultRecorded()).isTrue();
    assertThat(context.markResultRecorded()).isFalse();
  }
}
