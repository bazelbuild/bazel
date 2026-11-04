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
package com.google.devtools.build.lib.remote;

import static com.google.common.truth.Truth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ServerCapabilities;
import com.google.devtools.build.lib.remote.ChannelConnectionWithServerCapabilitiesFactory.ChannelConnectionWithServerCapabilities;
import io.grpc.ManagedChannel;
import io.reactivex.rxjava3.core.Single;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ReferenceCountedChannel}. */
@RunWith(JUnit4.class)
public class ReferenceCountedChannelTest {

  @Test
  public void release_interruptedDuringTermination_finishesClosingAndRestoresInterrupt()
      throws Exception {
    ChannelConnectionWithServerCapabilitiesFactory factory =
        mock(ChannelConnectionWithServerCapabilitiesFactory.class);
    when(factory.maxConcurrency()).thenReturn(1);
    ManagedChannel channel = mock(ManagedChannel.class);
    when(channel.awaitTermination(Integer.MAX_VALUE, SECONDS))
        .thenThrow(new InterruptedException())
        .thenReturn(true);
    var connection =
        new ChannelConnectionWithServerCapabilities(
            channel, Single.just(ServerCapabilities.getDefaultInstance()));
    when(factory.create()).thenAnswer(unused -> Single.just(connection));
    ReferenceCountedChannel refCntChannel = new ReferenceCountedChannel(factory);
    var unused = refCntChannel.withChannelBlocking(ignored -> true);

    try {
      refCntChannel.release();

      assertThat(refCntChannel.isShutdown()).isTrue();
      verify(channel).shutdownNow();
      verify(channel, times(2)).awaitTermination(Integer.MAX_VALUE, SECONDS);
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted();
    }
  }
}
