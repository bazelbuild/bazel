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
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.Mockito.atLeastOnce;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import build.bazel.remote.execution.v2.CacheCapabilities;
import build.bazel.remote.execution.v2.DigestFunction;
import build.bazel.remote.execution.v2.ServerCapabilities;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.SettableFuture;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.remote.RemoteServerCapabilities.ServerCapabilitiesRequirement;
import com.google.devtools.build.lib.remote.options.RemoteOptions;
import com.google.devtools.common.options.Options;
import io.grpc.ManagedChannel;
import java.io.IOException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link GoogleChannelConnectionFactory}. */
@RunWith(JUnit4.class)
public final class GoogleChannelConnectionFactoryTest {
  private final ManagedChannel channel = mock(ManagedChannel.class);
  private final SettableFuture<ServerCapabilities> capabilities = SettableFuture.create();
  private ReferenceCountedChannel refCntChannel;

  @Before
  public void setUp() throws Exception {
    when(channel.awaitTermination(anyLong(), any())).thenReturn(true);
    RemoteServerCapabilities remoteServerCapabilities = mock(RemoteServerCapabilities.class);
    when(remoteServerCapabilities.get(channel)).thenReturn(capabilities);
    refCntChannel =
        new ReferenceCountedChannel(
            new GoogleChannelConnectionFactory(
                (target, proxy, options, interceptors, serviceConfig) -> channel,
                "remote.example.com",
                /* proxy= */ null,
                Options.getDefaults(RemoteOptions.class),
                /* serviceConfig= */ ImmutableMap.of(),
                Options.getDefaults(AuthAndTLSOptions.class),
                /* interceptors= */ ImmutableList.of(),
                /* maxConcurrency= */ 100,
                new Reporter(),
                remoteServerCapabilities,
                DigestFunction.Value.SHA256,
                ServerCapabilitiesRequirement.CACHE));
  }

  @Test
  public void releaseBeforeCapabilitiesArrive_shutsDownChannel() {
    var unused = refCntChannel.withChannelFuture(c -> immediateFuture(null));
    verify(channel, never()).shutdownNow();

    refCntChannel.release();

    verify(channel).shutdownNow();
    assertThat(capabilities.isCancelled()).isTrue();
  }

  @Test
  public void capabilitiesFail_shutsDownChannel() {
    capabilities.setException(new IOException("no capabilities"));

    IOException e =
        assertThrows(IOException.class, () -> refCntChannel.withChannelBlocking(c -> null));

    assertThat(e).hasMessageThat().contains("no capabilities");
    verify(channel).shutdownNow();
  }

  @Test
  public void capabilitiesArrive_channelIsOpenUntilRelease() throws Exception {
    capabilities.set(
        ServerCapabilities.newBuilder()
            .setLowApiVersion(ApiVersion.low.toSemVer())
            .setHighApiVersion(ApiVersion.high.toSemVer())
            .setCacheCapabilities(
                CacheCapabilities.newBuilder().addDigestFunctions(DigestFunction.Value.SHA256))
            .build());

    assertThat(refCntChannel.<Object>withChannelBlocking(c -> c)).isEqualTo(channel);
    verify(channel, never()).shutdownNow();

    refCntChannel.release();
    verify(channel, atLeastOnce()).shutdownNow();
  }
}
