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
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.ServerCapabilities;
import build.bazel.semver.SemVer;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.remote.ChannelConnectionWithServerCapabilitiesFactory.ChannelConnectionWithServerCapabilities;
import io.grpc.ManagedChannel;
import io.reactivex.rxjava3.core.Single;
import io.reactivex.rxjava3.subjects.SingleSubject;
import java.util.concurrent.CancellationException;
import java.util.concurrent.FutureTask;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link ReferenceCountedChannel}. */
@RunWith(JUnit4.class)
public class ReferenceCountedChannelTest {

  private static ReferenceCountedChannel onePermit(
      Single<ChannelConnectionWithServerCapabilities> setup) {
    var factory = mock(ChannelConnectionWithServerCapabilitiesFactory.class);
    when(factory.maxConcurrency()).thenReturn(1);
    when(factory.create()).thenAnswer(unused -> setup);
    return new ReferenceCountedChannel(factory, /* maxConnections= */ 1);
  }

  @Test
  public void cancelDuringHandoff_returnsExactlyOnePermit() throws Exception {
    var setup = SingleSubject.<ChannelConnectionWithServerCapabilities>create();
    var channel = onePermit(setup);
    try {
      var first = channel.withChannelFuture(unused -> SettableFuture.create());
      var connection = mock(ChannelConnectionWithServerCapabilities.class);
      var underlying = mock(ManagedChannel.class);
      when(connection.getChannel())
          .thenAnswer(
              unused -> {
                first.cancel(false);
                return underlying;
              });
      setup.onSuccess(connection);

      assertThrows(CancellationException.class, () -> first.get(10, SECONDS));
      var started = SettableFuture.<Void>create();
      var held =
          channel.withChannelFuture(
              unused -> {
                started.set(null);
                return SettableFuture.create();
              });
      started.get(10, SECONDS);
      var queued = channel.withChannelFuture(unused -> Futures.immediateFuture("done"));
      assertThat(queued.isDone()).isFalse();
      held.cancel(false);
      assertThat(queued.get(10, SECONDS)).isEqualTo("done");
    } finally {
      channel.release();
    }
  }

  @Test
  public void queuedBlockingCall_receivesCallerInterrupt() throws Exception {
    var connection = mock(ChannelConnectionWithServerCapabilities.class);
    var underlying = mock(ManagedChannel.class);
    when(connection.getChannel()).thenReturn(underlying);
    var channel = onePermit(Single.just(connection));
    var held = channel.withChannelFuture(unused -> SettableFuture.create());
    var request =
        new FutureTask<>(
            () -> {
              Thread caller = Thread.currentThread();
              return channel.withChannelBlocking(
                  unused -> {
                    caller.interrupt();
                    return Thread.interrupted();
                  });
            });
    var thread = Thread.ofPlatform().start(request);
    try {
      // Return the permit from another thread only after this caller is waiting for it.
      long start = System.nanoTime();
      while (thread.getState() != Thread.State.WAITING
          && System.nanoTime() - start < SECONDS.toNanos(10)) {
        Thread.sleep(1);
      }
      assertThat(thread.getState()).isEqualTo(Thread.State.WAITING);
      held.cancel(false);
      assertThat(request.get(10, SECONDS)).isTrue();
    } finally {
      request.cancel(true);
      channel.release();
    }
  }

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
}
