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
package com.google.devtools.build.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyFunction.Environment.SkyKeyComputeState;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ComputeStateCache}. */
@RunWith(JUnit4.class)
public final class ComputeStateCacheTest {
  private static final SkyKey KEY = GraphTester.skyKey("key");

  private final ComputeStateCache cache = new ComputeStateCache();

  @Test
  public void dropEvictable_removesAndClosesState() {
    AtomicBoolean closed = new AtomicBoolean();
    SkyKeyComputeState unused =
        cache.get(
            KEY,
            () ->
                new SkyKeyComputeState() {
                  @Override
                  public void close() {
                    closed.set(true);
                  }
                });

    cache.dropEvictable();

    assertThat(cache.contains(KEY)).isFalse();
    assertThat(closed.get()).isTrue();
  }

  /**
   * A SkyFunction that is restarted while its interrupted worker still cleans up has to find the
   * state of that worker, since that is what makes it wait for the cleanup.
   */
  @Test
  public void dropEvictable_keepsWorkerStateDuringCleanup() throws Exception {
    AtomicBoolean waiting = new AtomicBoolean();
    Environment env = mock(Environment.class);
    when(env.valuesMissing()).thenAnswer(unused -> waiting.get());
    doAnswer(
            unused -> {
              waiting.set(true);
              return null;
            })
        .when(env)
        .dependOnFuture(any());
    AtomicReference<WorkerSkyKeyComputeState<String>> stateDuringCleanup = new AtomicReference<>();
    WorkerSkyKeyComputeState<String> state = cache.get(KEY, WorkerSkyKeyComputeState::new);
    String firstResult =
        state.startOrContinueWork(
            env,
            "worker",
            workerEnv -> {
              try {
                WorkerSkyKeyComputeState.yieldForFuture(workerEnv, SettableFuture.create());
                return "not interrupted";
              } finally {
                stateDuringCleanup.set(cache.get(KEY, WorkerSkyKeyComputeState::new));
              }
            });
    assertThat(firstResult).isNull();

    cache.dropEvictable();

    assertThat(stateDuringCleanup.get()).isSameInstanceAs(state);
    WorkerSkyKeyComputeState<String> stateAfterDrop =
        cache.get(KEY, WorkerSkyKeyComputeState::new);
    assertThat(
            stateAfterDrop.startOrContinueWork(
                mock(Environment.class), "worker", workerEnv -> "restarted"))
        .isEqualTo("restarted");
  }
}
