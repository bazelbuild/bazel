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
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.semver.SemVer;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.remote.ChannelConnectionWithServerCapabilitiesFactory.ChannelConnectionWithServerCapabilities;
import io.grpc.ManagedChannel;
import io.reactivex.rxjava3.core.Single;
import java.util.concurrent.CountDownLatch;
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
    var _ = refCntChannel.withChannelBlocking(unused -> true);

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

  @Test
  public void getServerCapabilities_memoizesCapabilitiesAcrossCalls() throws Exception {
    ChannelConnectionWithServerCapabilitiesFactory factory =
        mock(ChannelConnectionWithServerCapabilitiesFactory.class);
    when(factory.maxConcurrency()).thenReturn(100);

    ManagedChannel channel = mock(ManagedChannel.class);
    ChannelConnectionWithServerCapabilities connection =
        mock(ChannelConnectionWithServerCapabilities.class);
    when(connection.getChannel()).thenReturn(channel);

    ServerCapabilities expectedCaps =
        ServerCapabilities.newBuilder()
            .setHighApiVersion(SemVer.newBuilder().setMajor(2).build())
            .build();
    when(connection.getServerCapabilities()).thenReturn(Single.just(expectedCaps));
    when(factory.create()).thenAnswer(_ -> Single.just(connection));

    ReferenceCountedChannel refCntChannel = new ReferenceCountedChannel(factory);

    ServerCapabilities caps1 = refCntChannel.getServerCapabilities();
    ServerCapabilities caps2 = refCntChannel.getServerCapabilities();
    ServerCapabilities caps3 = refCntChannel.getServerCapabilities();

    assertThat(caps1).isEqualTo(expectedCaps);
    assertThat(caps2).isEqualTo(expectedCaps);
    assertThat(caps3).isEqualTo(expectedCaps);

    // Verify factory only created connection once for capabilities check
    verify(factory).create();
  }

  @Test
  public void getServerCapabilities_interrupted_throwsInterruptedException() throws Exception {
    var requested = new CountDownLatch(1);
    ReferenceCountedChannel channel = createChannelWithUnresponsiveServer(requested);
    var caller = new CapabilitiesCaller(channel);

    caller.start();
    requested.await();
    caller.interrupt();

    assertThat(caller.awaitException()).isInstanceOf(InterruptedException.class);
  }

  @Test
  public void getServerCapabilities_interruptedWhileAnotherThreadAsks_throwsInterruptedException()
      throws Exception {
    var requested = new CountDownLatch(1);
    ReferenceCountedChannel channel = createChannelWithUnresponsiveServer(requested);
    var first = new CapabilitiesCaller(channel);
    var second = new CapabilitiesCaller(channel);
    first.start();
    requested.await();

    try {
      second.start();
      second.interrupt();

      assertThat(second.awaitException()).isInstanceOf(InterruptedException.class);
      assertThat(first.isAlive()).isTrue();
    } finally {
      first.interrupt();
      var unused = first.awaitException();
    }
  }

  /**
   * Returns a channel to a server that never answers the request for its capabilities, and counts
   * down {@code requested} when that request is made.
   */
  private static ReferenceCountedChannel createChannelWithUnresponsiveServer(
      CountDownLatch requested) {
    ChannelConnectionWithServerCapabilitiesFactory factory =
        mock(ChannelConnectionWithServerCapabilitiesFactory.class);
    when(factory.maxConcurrency()).thenReturn(100);
    var connection =
        new ChannelConnectionWithServerCapabilities(
            mock(ManagedChannel.class),
            Single.<ServerCapabilities>never().doOnSubscribe(_ -> requested.countDown()));
    when(factory.create()).thenAnswer(_ -> Single.just(connection));
    return new ReferenceCountedChannel(factory);
  }

  private static final class CapabilitiesCaller extends Thread {
    private final ReferenceCountedChannel channel;
    private final SettableFuture<Throwable> exception = SettableFuture.create();

    CapabilitiesCaller(ReferenceCountedChannel channel) {
      this.channel = channel;
      setDaemon(true);
    }

    @Override
    public void run() {
      try {
        var unused = channel.getServerCapabilities();
        exception.setException(new AssertionError("the server didn't answer"));
      } catch (Throwable t) {
        exception.set(t);
      }
    }

    Throwable awaitException() throws Exception {
      return exception.get(30, SECONDS);
    }
  }
}
