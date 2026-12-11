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

package com.google.devtools.build.lib.remote.http;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;

import build.bazel.remote.execution.v2.Digest;
import com.google.common.collect.ImmutableList;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.authandtls.RemoteProxy;
import com.google.devtools.build.lib.authandtls.TestConnectProxy;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.remote.RemoteRetrier;
import com.google.devtools.build.lib.remote.Retrier;
import com.google.devtools.build.lib.remote.Retrier.ResultClassifier.Result;
import com.google.devtools.build.lib.remote.common.RemoteActionExecutionContext;
import com.google.devtools.build.lib.remote.util.DigestUtil;
import com.google.devtools.build.lib.remote.util.TracingMetadataUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.remote.worker.http.InMemoryHttpCacheServerHandler;
import com.google.devtools.common.options.Options;
import com.google.protobuf.ByteString;
import io.netty.bootstrap.ServerBootstrap;
import io.netty.channel.Channel;
import io.netty.channel.ChannelInitializer;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.ServerChannel;
import io.netty.channel.nio.NioEventLoopGroup;
import io.netty.channel.socket.nio.NioServerSocketChannel;
import io.netty.handler.codec.http.HttpObjectAggregator;
import io.netty.handler.codec.http.HttpServerCodec;
import java.io.ByteArrayOutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link HttpCacheClient} through an HTTP proxy, as set up by {@code --remote_proxy}. */
@RunWith(JUnit4.class)
public final class HttpCacheClientProxyTest {
  private static final DigestUtil DIGEST_UTIL =
      new DigestUtil(SyscallCache.NO_CACHE, DigestHashFunction.SHA256);

  private final ConcurrentHashMap<String, byte[]> cacheContents = new ConcurrentHashMap<>();
  private EventLoopGroup serverGroup;
  private ServerChannel server;
  private RemoteActionExecutionContext context;

  @Before
  public void setUp() throws Exception {
    serverGroup = new NioEventLoopGroup(1);
    server =
        (ServerChannel)
            new ServerBootstrap()
                .group(serverGroup)
                .channel(NioServerSocketChannel.class)
                .childHandler(
                    new ChannelInitializer<Channel>() {
                      @Override
                      protected void initChannel(Channel ch) {
                        ch.pipeline().addLast(new HttpServerCodec());
                        ch.pipeline().addLast(new HttpObjectAggregator(1000));
                        ch.pipeline().addLast(new InMemoryHttpCacheServerHandler(cacheContents));
                      }
                    })
                .bind(new InetSocketAddress("127.0.0.1", 0))
                .sync()
                .channel();
    context =
        RemoteActionExecutionContext.create(
            mock(Spawn.class),
            mock(SpawnExecutionContext.class),
            TracingMetadataUtils.buildMetadata(
                "none", "none", Digest.getDefaultInstance().getHash(), null));
  }

  @After
  public void tearDown() throws Exception {
    server.close().sync();
    serverGroup.shutdownGracefully().sync();
  }

  private HttpCacheClient client(String proxy) throws Exception {
    int port = ((InetSocketAddress) server.localAddress()).getPort();
    return HttpCacheClient.create(
        (RemoteProxy.Http) RemoteProxy.parse(proxy),
        // .invalid never resolves (RFC 6761), so this only works if the proxy resolves it.
        new URI("http://http-cache.invalid:" + port),
        /* timeoutSeconds= */ 5,
        /* remoteMaxConnections= */ 0,
        /* verifyDownloads= */ true,
        ImmutableList.of(),
        DIGEST_UTIL,
        new RemoteRetrier(
            () -> RemoteRetrier.RETRIES_DISABLED,
            e -> Result.SUCCESS,
            MoreExecutors.listeningDecorator(Executors.newScheduledThreadPool(1)),
            Retrier.ALLOW_ALL_CALLS),
        /* creds= */ null,
        Options.getDefaults(AuthAndTLSOptions.class));
  }

  @Test
  public void uploadAndDownload_goThroughTheProxy() throws Exception {
    try (TestConnectProxy proxy = TestConnectProxy.tunnelingTo("127.0.0.1")) {
      HttpCacheClient client = client("http://alice:pw@127.0.0.1:" + proxy.port());
      ByteString data = ByteString.copyFrom("through the tunnel", UTF_8);
      Digest digest = DIGEST_UTIL.compute(data.toByteArray());

      client.uploadBlob(context, digest, data, /* force= */ false).get();
      ByteArrayOutputStream downloaded = new ByteArrayOutputStream();
      client.downloadBlob(context, digest, downloaded).get();

      assertThat(cacheContents).containsKey("/cas/" + digest.getHash());
      assertThat(downloaded.toByteArray()).isEqualTo(data.toByteArray());
      int port = ((InetSocketAddress) server.localAddress()).getPort();
      assertThat(proxy.requests()).isNotEmpty();
      assertThat(proxy.requests().get(0))
          .startsWith("CONNECT http-cache.invalid:" + port + " HTTP/1.1");
      assertThat(proxy.requests().get(0).toLowerCase()).contains("proxy-authorization: basic ");
    }
  }

  @Test
  public void proxyThatRefuses_failsTheUpload() throws Exception {
    try (TestConnectProxy proxy = TestConnectProxy.refusing()) {
      HttpCacheClient client = client("http://127.0.0.1:" + proxy.port());
      ByteString data = ByteString.copyFrom("refused", UTF_8);
      Digest digest = DIGEST_UTIL.compute(data.toByteArray());

      assertThrows(
          ExecutionException.class,
          () -> client.uploadBlob(context, digest, data, /* force= */ false).get());
      assertThat(cacheContents).isEmpty();
      assertThat(proxy.requests()).isNotEmpty();
    }
  }
}
