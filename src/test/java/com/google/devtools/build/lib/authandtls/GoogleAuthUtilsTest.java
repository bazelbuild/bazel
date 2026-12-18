// Copyright 2022 The Bazel Authors. All rights reserved.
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
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.auth.Credentials;
import com.google.common.base.Preconditions;
import com.google.common.base.Splitter;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperEnvironment;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperProvider;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.remote.zstd.ZstdGrpcCodec;
import com.google.devtools.build.lib.runtime.CommandLinePathFactory;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsParsingException;
import io.grpc.CallOptions;
import io.grpc.Channel;
import io.grpc.ClientCall;
import io.grpc.ClientInterceptor;
import io.grpc.CompressorRegistry;
import io.grpc.ForwardingClientCall.SimpleForwardingClientCall;
import io.grpc.ForwardingClientCallListener.SimpleForwardingClientCallListener;
import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerServiceDefinition;
import io.grpc.Status;
import io.grpc.StatusRuntimeException;
import io.grpc.netty.NettyServerBuilder;
import io.grpc.stub.ClientCalls;
import io.grpc.stub.ServerCalls;
import io.netty.channel.EventLoopGroup;
import io.netty.channel.epoll.Epoll;
import io.netty.channel.epoll.EpollEventLoopGroup;
import io.netty.channel.epoll.EpollServerDomainSocketChannel;
import io.netty.channel.kqueue.KQueue;
import io.netty.channel.kqueue.KQueueEventLoopGroup;
import io.netty.channel.kqueue.KQueueServerDomainSocketChannel;
import io.netty.channel.unix.DomainSocketAddress;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public class GoogleAuthUtilsTest {
  private static final MethodDescriptor<byte[], byte[]> UNARY_METHOD =
      MethodDescriptor.<byte[], byte[]>newBuilder()
          .setType(MethodDescriptor.MethodType.UNARY)
          .setFullMethodName("test.Service/Method")
          .setRequestMarshaller(BytesMarshaller.INSTANCE)
          .setResponseMarshaller(BytesMarshaller.INSTANCE)
          .build();

  private enum BytesMarshaller implements MethodDescriptor.Marshaller<byte[]> {
    INSTANCE;

    @Override
    public InputStream stream(byte[] value) {
      return new ByteArrayInputStream(value);
    }

    @Override
    public byte[] parse(InputStream stream) {
      try {
        return stream.readAllBytes();
      } catch (IOException e) {
        throw new IllegalStateException(e);
      }
    }
  }

  @Test
  public void testNewChannel_keepAliveEnabled() throws Exception {
    AuthAndTLSOptions options = Options.getDefaults(AuthAndTLSOptions.class);
    ManagedChannel channel =
        GoogleAuthUtils.newChannel(
            /* executor= */ null,
            "localhost:12345",
            /* proxy= */ null,
            options,
            /* interceptors= */ null,
            /* serviceConfig= */ null);
    assertThat(channel).isNotNull();
    channel.shutdownNow();
  }

  @Test
  public void testNewChannel_acceptsZstdCompressedResponses() throws Exception {
    byte[] response = "response ".repeat(10000).getBytes(UTF_8);
    Metadata.Key<String> messageAcceptEncodingKey =
        Metadata.Key.of("grpc-accept-encoding", Metadata.ASCII_STRING_MARSHALLER);
    Metadata.Key<String> messageEncodingKey =
        Metadata.Key.of("grpc-encoding", Metadata.ASCII_STRING_MARSHALLER);
    AtomicReference<String> acceptEncoding = new AtomicReference<>();
    CompressorRegistry compressorRegistry = CompressorRegistry.newEmptyInstance();
    compressorRegistry.register(ZstdGrpcCodec.INSTANCE);
    InetAddress loopback = InetAddress.getLoopbackAddress();
    String host =
        loopback instanceof Inet6Address
            ? "[" + loopback.getHostAddress() + "]"
            : loopback.getHostAddress();
    Server server =
        NettyServerBuilder.forAddress(new InetSocketAddress(loopback, 0))
            .compressorRegistry(compressorRegistry)
            .intercept(
                new ServerInterceptor() {
                  @Override
                  public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                      ServerCall<ReqT, RespT> call,
                      Metadata headers,
                      ServerCallHandler<ReqT, RespT> next) {
                    acceptEncoding.set(headers.get(messageAcceptEncodingKey));
                    call.setCompression("zstd");
                    return next.startCall(call, headers);
                  }
                })
            .addService(
                ServerServiceDefinition.builder("test.Service")
                    .addMethod(
                        UNARY_METHOD,
                        ServerCalls.asyncUnaryCall((request, responseObserver) -> {
                          responseObserver.onNext(response);
                          responseObserver.onCompleted();
                        }))
                    .build())
            .build()
            .start();
    AtomicReference<String> responseEncoding = new AtomicReference<>();
    ManagedChannel channel = null;
    try {
      channel =
          GoogleAuthUtils.newChannel(
              /* executor= */ null,
              "grpc://" + host + ":" + server.getPort(),
              /* proxy= */ null,
              Options.getDefaults(AuthAndTLSOptions.class),
              ImmutableList.of(
                  new ClientInterceptor() {
                    @Override
                    public <ReqT, RespT> ClientCall<ReqT, RespT> interceptCall(
                        MethodDescriptor<ReqT, RespT> method,
                        CallOptions callOptions,
                        Channel next) {
                      return new SimpleForwardingClientCall<>(next.newCall(method, callOptions)) {
                        @Override
                        public void start(Listener<RespT> responseListener, Metadata headers) {
                          super.start(
                              new SimpleForwardingClientCallListener<>(responseListener) {
                                @Override
                                public void onHeaders(Metadata headers) {
                                  responseEncoding.set(headers.get(messageEncodingKey));
                                  super.onHeaders(headers);
                                }
                              },
                              headers);
                        }
                      };
                    }
                  }),
              /* serviceConfig= */ null);
      assertThat(
              ClientCalls.blockingUnaryCall(
                  channel, UNARY_METHOD, CallOptions.DEFAULT, new byte[] {42}))
          .isEqualTo(response);
      assertThat(Splitter.on(',').split(acceptEncoding.get())).containsAtLeast("gzip", "zstd");
      assertThat(responseEncoding.get()).isEqualTo("zstd");
    } finally {
      if (channel != null) {
        channel.shutdownNow();
      }
      server.shutdownNow();
    }
  }

  @Test
  public void testNetrc_emptyEnv_shouldIgnore() throws Exception {
    ImmutableMap<String, String> clientEnv = ImmutableMap.of();
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);

    assertThat(GoogleAuthUtils.newCredentialsFromNetrc(clientEnv, fileSystem)).isEmpty();
  }

  @Test
  public void testNetrc_netrcNotExist_shouldIgnore() throws Exception {
    String home = "/home/foo";
    ImmutableMap<String, String> clientEnv = ImmutableMap.of("HOME", home);
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);

    assertThat(GoogleAuthUtils.newCredentialsFromNetrc(clientEnv, fileSystem)).isEmpty();
  }

  @Test
  public void testNetrc_netrcExist_shouldUse() throws Exception {
    String home = "/home/foo";
    ImmutableMap<String, String> clientEnv = ImmutableMap.of("HOME", home);
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Scratch scratch = new Scratch(fileSystem);
    scratch.file(home + "/.netrc", "machine foo.example.org login foouser password foopass");

    Optional<Credentials> credentials =
        GoogleAuthUtils.newCredentialsFromNetrc(clientEnv, fileSystem);

    assertThat(credentials).isPresent();
    assertRequestMetadata(
        credentials.get().getRequestMetadata(URI.create("https://foo.example.org")),
        "foouser",
        "foopass");
  }

  @Test
  public void testNetrc_netrcFromNetrcEnvExist_shouldUse() throws Exception {
    String home = "/home/foo";
    String netrc = "/.netrc";
    ImmutableMap<String, String> clientEnv = ImmutableMap.of("HOME", home, "NETRC", netrc);
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Scratch scratch = new Scratch(fileSystem);
    scratch.file(home + "/.netrc", "machine foo.example.org login foouser password foopass");
    scratch.file(netrc, "machine foo.example.org login baruser password barpass");

    Optional<Credentials> credentials =
        GoogleAuthUtils.newCredentialsFromNetrc(clientEnv, fileSystem);

    assertThat(credentials).isPresent();
    assertRequestMetadata(
        credentials.get().getRequestMetadata(URI.create("https://foo.example.org")),
        "baruser",
        "barpass");
  }

  @Test
  public void testNetrc_netrcFromNetrcEnvNotExist_shouldIgnore() throws Exception {
    String home = "/home/foo";
    String netrc = "/.netrc";
    ImmutableMap<String, String> clientEnv = ImmutableMap.of("HOME", home, "NETRC", netrc);
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Scratch scratch = new Scratch(fileSystem);
    scratch.file(home + "/.netrc", "machine foo.example.org login foouser password foopass");

    assertThat(GoogleAuthUtils.newCredentialsFromNetrc(clientEnv, fileSystem)).isEmpty();
  }

  @Test
  public void testCredentialHelperProvider() throws Exception {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);

    Path workspace = fileSystem.getPath("/workspace");
    Path pathValue = fileSystem.getPath("/usr/local/bin");
    pathValue.createDirectoryAndParents();

    CredentialHelperEnvironment credentialHelperEnvironment =
        CredentialHelperEnvironment.newBuilder()
            .setEventReporter(new Reporter(EventBusEventHandler.createWithNewEventBus()))
            .setWorkspacePath(workspace)
            .setClientEnvironment(() -> ImmutableMap.of("PATH", pathValue.getPathString()))
            .setHelperExecutionTimeout(Duration.ZERO)
            .build();
    CommandLinePathFactory commandLinePathFactory =
        new CommandLinePathFactory(fileSystem, ImmutableMap.of("workspace", workspace));

    Path unusedHelper = createExecutable(fileSystem, "/unused/helper");

    Path defaultHelper = createExecutable(fileSystem, "/default/helper");
    Path exampleComHelper = createExecutable(fileSystem, "/example/com/helper");
    Path fooExampleComHelper = createExecutable(fileSystem, "/foo/example/com/helper");
    Path exampleComWildcardHelper = createExecutable(fileSystem, "/example/com/wildcard/helper");

    Path exampleOrgHelper = createExecutable(workspace.getRelative("helpers/example-org"));

    // No helpers.
    CredentialHelperProvider credentialHelperProvider1 =
        newCredentialHelperProvider(
            credentialHelperEnvironment, commandLinePathFactory, ImmutableList.of());
    assertThat(credentialHelperProvider1.findCredentialHelper(URI.create("https://example.com")))
        .isEmpty();
    assertThat(
            credentialHelperProvider1.findCredentialHelper(URI.create("https://foo.example.com")))
        .isEmpty();

    // Default helper only.
    CredentialHelperProvider credentialHelperProvider2 =
        newCredentialHelperProvider(
            credentialHelperEnvironment,
            commandLinePathFactory,
            ImmutableList.of(defaultHelper.getPathString()));
    assertThat(
            credentialHelperProvider2
                .findCredentialHelper(URI.create("https://example.com"))
                .get()
                .getPath())
        .isEqualTo(defaultHelper);
    assertThat(
            credentialHelperProvider2
                .findCredentialHelper(URI.create("https://foo.example.com"))
                .get()
                .getPath())
        .isEqualTo(defaultHelper);

    // Default and exact match.
    CredentialHelperProvider credentialHelperProvider3 =
        newCredentialHelperProvider(
            credentialHelperEnvironment,
            commandLinePathFactory,
            ImmutableList.of(
                defaultHelper.getPathString(), "example.com=" + exampleComHelper.getPathString()));
    assertThat(
            credentialHelperProvider3
                .findCredentialHelper(URI.create("https://example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComHelper);
    assertThat(
            credentialHelperProvider3
                .findCredentialHelper(URI.create("https://foo.example.com"))
                .get()
                .getPath())
        .isEqualTo(defaultHelper);

    // Exact match without default.
    CredentialHelperProvider credentialHelperProvider4 =
        newCredentialHelperProvider(
            credentialHelperEnvironment,
            commandLinePathFactory,
            ImmutableList.of("example.com=" + exampleComHelper.getPathString()));
    assertThat(
            credentialHelperProvider4
                .findCredentialHelper(URI.create("https://example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComHelper);
    assertThat(
            credentialHelperProvider4.findCredentialHelper(URI.create("https://foo.example.com")))
        .isEmpty();

    // Multiple scoped helpers with default.
    CredentialHelperProvider credentialHelperProvider5 =
        newCredentialHelperProvider(
            credentialHelperEnvironment,
            commandLinePathFactory,
            ImmutableList.of(
                defaultHelper.getPathString(),
                "example.com=" + exampleComHelper.getPathString(),
                "*.foo.example.com=" + fooExampleComHelper.getPathString(),
                "*.example.com=" + exampleComWildcardHelper.getPathString(),
                "example.org=%workspace%/helpers/example-org"));
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://anotherdomain.com"))
                .get()
                .getPath())
        .isEqualTo(defaultHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://foo.example.com"))
                .get()
                .getPath())
        .isEqualTo(fooExampleComHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://abc.foo.example.com"))
                .get()
                .getPath())
        .isEqualTo(fooExampleComHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://bar.example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComWildcardHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://abc.bar.example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComWildcardHelper);
    assertThat(
            credentialHelperProvider5
                .findCredentialHelper(URI.create("https://example.org"))
                .get()
                .getPath())
        .isEqualTo(exampleOrgHelper);

    // Helpers override.
    CredentialHelperProvider credentialHelperProvider6 =
        newCredentialHelperProvider(
            credentialHelperEnvironment,
            commandLinePathFactory,
            ImmutableList.of(
                // <system .bazelrc>
                unusedHelper.getPathString(),

                // <user .bazelrc>
                defaultHelper.getPathString(),
                "example.com=" + unusedHelper.getPathString(),
                "*.example.com=" + unusedHelper.getPathString(),
                "example.org=" + unusedHelper.getPathString(),
                "*.example.org=" + exampleOrgHelper.getPathString(),

                // <workspace .bazelrc>
                "*.example.com=" + exampleComWildcardHelper.getPathString(),
                "example.org=" + exampleOrgHelper.getPathString(),
                "*.foo.example.com=" + unusedHelper.getPathString(),

                // <command-line>
                "example.com=" + exampleComHelper.getPathString(),
                "*.foo.example.com=" + fooExampleComHelper.getPathString()));
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://anotherdomain.com"))
                .get()
                .getPath())
        .isEqualTo(defaultHelper);
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComHelper);
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://foo.example.com"))
                .get()
                .getPath())
        .isEqualTo(fooExampleComHelper);
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://bar.example.com"))
                .get()
                .getPath())
        .isEqualTo(exampleComWildcardHelper);
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://example.org"))
                .get()
                .getPath())
        .isEqualTo(exampleOrgHelper);
    assertThat(
            credentialHelperProvider6
                .findCredentialHelper(URI.create("https://foo.example.org"))
                .get()
                .getPath())
        .isEqualTo(exampleOrgHelper);
  }

  @Test
  public void testNewChannel_unixSocket_authorityIsLocalhost() throws Exception {
    assumeTrue(Epoll.isAvailable() || KQueue.isAvailable());
    AuthAndTLSOptions authAndTlsOptions = Options.getDefaults(AuthAndTLSOptions.class);
    ManagedChannel channel =
        GoogleAuthUtils.newChannel(
            /* executor= */ null,
            "unix:///tmp/test.sock",
            /* proxy= */ null,
            authAndTlsOptions,
            /* interceptors= */ null,
            /* serviceConfig= */ null);
    assertThat(channel.authority()).isEqualTo("localhost");
  }

  @Test
  public void testNewChannel_unixSocketProxy_authorityIsTargetUrl() throws Exception {
    assumeTrue(Epoll.isAvailable() || KQueue.isAvailable());
    AuthAndTLSOptions authAndTlsOptions = Options.getDefaults(AuthAndTLSOptions.class);
    ManagedChannel channel =
        GoogleAuthUtils.newChannel(
            /* executor= */ null,
            "grpc://remote.example.com",
            /* proxy= */ "unix:///tmp/proxy.sock",
            authAndTlsOptions,
            /* interceptors= */ null,
            /* serviceConfig= */ null);
    assertThat(channel.authority()).isEqualTo("remote.example.com");
  }

  @Test
  public void testNewChannel_grpcUnixSocketProxy_connectsWithoutTls() throws Exception {
    assumeTrue(Epoll.isAvailable() || KQueue.isAvailable());
    AtomicReference<String> authority = new AtomicReference<>();

    assertThat(callThroughUnixSocketProxy("grpcs://remote.example.com", "grpc+unix:", authority))
        .isEqualTo(new byte[] {42});
    assertThat(authority.get()).isEqualTo("remote.example.com");
  }

  @Test
  public void testNewChannel_unixSocketProxy_connectsWithTls() throws Exception {
    assumeTrue(Epoll.isAvailable() || KQueue.isAvailable());

    StatusRuntimeException e =
        assertThrows(
            StatusRuntimeException.class,
            () ->
                callThroughUnixSocketProxy(
                    "grpcs://remote.example.com", "unix:", new AtomicReference<>()));
    assertThat(e.getStatus().getCode()).isEqualTo(Status.Code.UNAVAILABLE);
  }

  /**
   * Calls a method on {@code target} through a proxy listening on a Unix domain socket, which
   * serves it in plaintext and records the authority of the call. The proxy is passed to Bazel as
   * {@code proxyScheme} followed by the path of the socket.
   */
  private static byte[] callThroughUnixSocketProxy(
      String target, String proxyScheme, AtomicReference<String> authority) throws Exception {
    // Keep the socket path short enough for macOS.
    java.nio.file.Path socketDir = Files.createTempDirectory(Paths.get("/tmp"), "proxy");
    String socketPath = socketDir.resolve("proxy.sock").toString();
    EventLoopGroup eventLoopGroup =
        KQueue.isAvailable() ? new KQueueEventLoopGroup(1) : new EpollEventLoopGroup(1);
    Server server =
        NettyServerBuilder.forAddress(new DomainSocketAddress(socketPath))
            .channelType(
                KQueue.isAvailable()
                    ? KQueueServerDomainSocketChannel.class
                    : EpollServerDomainSocketChannel.class)
            .bossEventLoopGroup(eventLoopGroup)
            .workerEventLoopGroup(eventLoopGroup)
            .intercept(
                new ServerInterceptor() {
                  @Override
                  public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                      ServerCall<ReqT, RespT> call,
                      Metadata headers,
                      ServerCallHandler<ReqT, RespT> next) {
                    authority.set(call.getAuthority());
                    return next.startCall(call, headers);
                  }
                })
            .addService(
                ServerServiceDefinition.builder("test.Service")
                    .addMethod(
                        UNARY_METHOD,
                        ServerCalls.asyncUnaryCall(
                            (request, responseObserver) -> {
                              responseObserver.onNext(request);
                              responseObserver.onCompleted();
                            }))
                    .build())
            .build()
            .start();
    ManagedChannel channel = null;
    try {
      channel =
          GoogleAuthUtils.newChannel(
              /* executor= */ null,
              target,
              proxyScheme + socketPath,
              Options.getDefaults(AuthAndTLSOptions.class),
              /* interceptors= */ null,
              /* serviceConfig= */ null);
      return ClientCalls.blockingUnaryCall(
          channel,
          UNARY_METHOD,
          CallOptions.DEFAULT.withDeadlineAfter(Duration.ofSeconds(30)),
          new byte[] {42});
    } finally {
      if (channel != null) {
        channel.shutdownNow();
      }
      server.shutdownNow().awaitTermination();
      eventLoopGroup.shutdownGracefully(0, 5, SECONDS).sync();
      Files.deleteIfExists(Paths.get(socketPath));
      Files.delete(socketDir);
    }
  }

  private static Path createExecutable(FileSystem fileSystem, String path) throws IOException {
    Preconditions.checkNotNull(fileSystem);
    Preconditions.checkNotNull(path);

    return createExecutable(fileSystem.getPath(path));
  }

  private static Path createExecutable(Path path) throws IOException {
    Preconditions.checkNotNull(path);

    path.getParentDirectory().createDirectoryAndParents();
    try (OutputStream unused = path.getOutputStream()) {
      // Nothing to do.
    }
    path.setExecutable(true);

    return path;
  }

  private static void assertRequestMetadata(
      Map<String, List<String>> requestMetadata, String username, String password) {
    assertThat(requestMetadata.keySet()).containsExactly("Authorization");
    assertThat(Iterables.getOnlyElement(requestMetadata.values()))
        .containsExactly(BasicHttpAuthenticationEncoder.encode(username, password));
  }

  private static CredentialHelperProvider newCredentialHelperProvider(
      CredentialHelperEnvironment credentialHelperEnvironment,
      CommandLinePathFactory commandLinePathFactory,
      ImmutableList<String> inputs)
      throws Exception {
    Preconditions.checkNotNull(credentialHelperEnvironment);
    Preconditions.checkNotNull(commandLinePathFactory);
    Preconditions.checkNotNull(inputs);

    return GoogleAuthUtils.newCredentialHelperProvider(
        credentialHelperEnvironment,
        commandLinePathFactory,
        ImmutableList.copyOf(Iterables.transform(inputs, s -> createCredentialHelperOption(s))));
  }

  private static AuthAndTLSOptions.CredentialHelperOption createCredentialHelperOption(
      String input) {
    Preconditions.checkNotNull(input);

    try {
      return AuthAndTLSOptions.CredentialHelperOptionConverter.INSTANCE.convert(input);
    } catch (OptionsParsingException e) {
      throw new IllegalStateException(e);
    }
  }
}
