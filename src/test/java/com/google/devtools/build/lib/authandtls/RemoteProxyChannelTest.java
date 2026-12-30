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

package com.google.devtools.build.lib.authandtls;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.devtools.common.options.Options;
import io.grpc.ConnectivityState;
import io.grpc.HttpConnectProxiedSocketAddress;
import io.grpc.ManagedChannel;
import io.grpc.Server;
import io.grpc.netty.NettyServerBuilder;
import java.net.InetSocketAddress;
import java.util.Base64;
import java.util.concurrent.TimeUnit;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Connects real gRPC channels, as created for {@code --remote_*} and {@code --bes_backend}, to a
 * real gRPC server through {@code --remote_proxy} / {@code --bes_proxy} values.
 */
@RunWith(JUnit4.class)
public final class RemoteProxyChannelTest {

  private Server server;
  private ManagedChannel channel;

  @Before
  public void startServer() throws Exception {
    // No services: the channel only has to complete the HTTP/2 handshake to become READY.
    server = NettyServerBuilder.forAddress(new InetSocketAddress("127.0.0.1", 0)).build().start();
  }

  @After
  public void tearDown() throws Exception {
    System.clearProperty("https.proxyHost");
    System.clearProperty("https.proxyPort");
    System.clearProperty("http.nonProxyHosts");
    if (channel != null) {
      channel.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
    }
    server.shutdownNow().awaitTermination(5, TimeUnit.SECONDS);
  }

  private ManagedChannel newChannel(String target, String proxy) throws Exception {
    channel =
        GoogleAuthUtils.newChannel(
            /* executor= */ null,
            target,
            proxy,
            Options.getDefaults(AuthAndTLSOptions.class),
            /* interceptors= */ null,
            /* serviceConfig= */ null);
    return channel;
  }

  /** Waits for the channel to connect, and returns its final state. */
  private static ConnectivityState connect(ManagedChannel channel) throws InterruptedException {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
    ConnectivityState state = channel.getState(/* requestConnection= */ true);
    while (state != ConnectivityState.READY && System.nanoTime() < deadline) {
      Thread.sleep(50);
      state = channel.getState(/* requestConnection= */ true);
    }
    return state;
  }

  @Test
  public void httpProxy_tunnelsToTheTargetAndLetsTheProxyResolveIt() throws Exception {
    try (TestConnectProxy proxy = TestConnectProxy.tunnelingTo("127.0.0.1")) {
      // .invalid never resolves (RFC 6761), so this only connects if the proxy resolves it.
      String target = "grpc://remote-cache.invalid:" + server.getPort();

      ManagedChannel channel = newChannel(target, "http://127.0.0.1:" + proxy.port());

      assertThat(connect(channel)).isEqualTo(ConnectivityState.READY);
      assertThat(proxy.requests()).isNotEmpty();
      assertThat(proxy.requests().get(0))
          .startsWith("CONNECT remote-cache.invalid:" + server.getPort() + " HTTP/1.1");
      assertThat(proxy.requests().get(0)).doesNotContain("Proxy-Authorization");
    }
  }

  @Test
  public void httpProxy_sendsBasicCredentials() throws Exception {
    try (TestConnectProxy proxy = TestConnectProxy.tunnelingTo("127.0.0.1")) {
      ManagedChannel channel =
          newChannel(
              "grpc://remote-cache.invalid:" + server.getPort(),
              "http://alice:s%3Acret@127.0.0.1:" + proxy.port());

      assertThat(connect(channel)).isEqualTo(ConnectivityState.READY);
      String expected = Base64.getEncoder().encodeToString("alice:s:cret".getBytes(UTF_8));
      assertThat(proxy.requests().get(0).toLowerCase())
          .contains(("proxy-authorization: Basic " + expected).toLowerCase());
    }
  }

  @Test
  public void httpProxy_thatRefuses_failsTheConnection() throws Exception {
    try (TestConnectProxy proxy = TestConnectProxy.refusing()) {
      ManagedChannel channel =
          newChannel("grpc://127.0.0.1:" + server.getPort(), "http://127.0.0.1:" + proxy.port());

      assertThat(connect(channel)).isNotEqualTo(ConnectivityState.READY);
      assertThat(proxy.requests()).isNotEmpty();
    }
  }

  @Test
  public void noProxyFlag_usesTheJvmProxyProperties() throws Exception {
    // gRPC's implicit proxy settings still apply when --remote_proxy isn't set.
    try (TestConnectProxy proxy = TestConnectProxy.refusing()) {
      System.setProperty("https.proxyHost", "127.0.0.1");
      System.setProperty("https.proxyPort", String.valueOf(proxy.port()));
      // By default the JVM doesn't proxy localhost, which the server is on.
      System.setProperty("http.nonProxyHosts", "");

      ManagedChannel channel = newChannel("grpc://localhost:" + server.getPort(), null);

      assertThat(connect(channel)).isNotEqualTo(ConnectivityState.READY);
      assertThat(proxy.requests()).isNotEmpty();
    }
  }

  @Test
  public void httpProxy_takesPrecedenceOverTheJvmProxyProperties() throws Exception {
    try (TestConnectProxy implicit = TestConnectProxy.refusing();
        TestConnectProxy explicit = TestConnectProxy.tunnelingTo("127.0.0.1")) {
      System.setProperty("https.proxyHost", "127.0.0.1");
      System.setProperty("https.proxyPort", String.valueOf(implicit.port()));

      ManagedChannel channel =
          newChannel(
              "grpc://remote-cache.invalid:" + server.getPort(),
              "http://127.0.0.1:" + explicit.port());

      assertThat(connect(channel)).isEqualTo(ConnectivityState.READY);
      assertThat(implicit.requests()).isEmpty();
      assertThat(explicit.requests()).isNotEmpty();
    }
  }

  @Test
  public void httpProxyDetector_tunnelsToTheUnresolvedTarget() throws Exception {
    RemoteProxy.Http proxy = (RemoteProxy.Http) RemoteProxy.parse("http://alice:pw@127.0.0.1:3128");
    InetSocketAddress target = InetSocketAddress.createUnresolved("cache.example.com", 443);

    HttpConnectProxiedSocketAddress proxied =
        (HttpConnectProxiedSocketAddress) GoogleAuthUtils.httpProxyDetector(proxy).proxyFor(target);

    assertThat(proxied.getTargetAddress()).isEqualTo(target);
    assertThat(proxied.getTargetAddress().isUnresolved()).isTrue();
    assertThat(proxied.getProxyAddress()).isEqualTo(new InetSocketAddress("127.0.0.1", 3128));
    assertThat(proxied.getUsername()).isEqualTo("alice");
    assertThat(proxied.getPassword()).isEqualTo("pw");
  }
}
