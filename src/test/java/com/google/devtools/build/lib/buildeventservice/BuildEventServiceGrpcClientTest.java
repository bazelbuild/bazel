// Copyright 2017 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.buildeventservice;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.auth.Credentials;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.authandtls.CallCredentialsProvider;
import com.google.devtools.build.lib.authandtls.GoogleAuthCallCredentialsProvider;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperException;
import com.google.devtools.build.lib.buildeventservice.client.BuildEventServiceClient.StreamContext;
import com.google.devtools.build.lib.buildeventservice.client.BuildEventServiceClient.StreamException;
import com.google.devtools.build.lib.buildeventservice.client.BuildEventServiceClient.StreamStatus;
import com.google.devtools.build.lib.buildeventservice.client.BuildEventServiceGrpcClient;
import com.google.devtools.build.lib.buildeventservice.client.CommandContext;
import com.google.devtools.build.lib.buildeventservice.client.LifecycleEvent;
import com.google.devtools.build.v1.PublishBuildEventGrpc;
import com.google.devtools.build.v1.PublishBuildToolEventStreamRequest;
import com.google.devtools.build.v1.PublishBuildToolEventStreamResponse;
import com.google.devtools.build.v1.PublishLifecycleEventRequest;
import com.google.protobuf.Empty;
import io.grpc.CallCredentials;
import io.grpc.CallOptions;
import io.grpc.Channel;
import io.grpc.ClientCall;
import io.grpc.ClientInterceptor;
import io.grpc.ForwardingClientCall;
import io.grpc.ManagedChannel;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.Server;
import io.grpc.ServerCall;
import io.grpc.ServerCallHandler;
import io.grpc.ServerInterceptor;
import io.grpc.ServerInterceptors;
import io.grpc.ServerServiceDefinition;
import io.grpc.Status;
import io.grpc.StatusException;
import io.grpc.inprocess.InProcessChannelBuilder;
import io.grpc.inprocess.InProcessServerBuilder;
import io.grpc.stub.MetadataUtils;
import io.grpc.stub.StreamObserver;
import java.io.IOException;
import java.net.URI;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.LongStream;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link BuildEventServiceGrpcClient}. */
@RunWith(JUnit4.class)
public class BuildEventServiceGrpcClientTest {

  private static final CommandContext COMMAND_CONTEXT =
      CommandContext.builder()
          .setBuildId(UUID.randomUUID().toString())
          .setInvocationId(UUID.randomUUID().toString())
          .setAttemptNumber(1)
          .setKeywords(ImmutableSet.of())
          .setProjectId(null)
          .setCheckPrecedingLifecycleEvents(false)
          .build();

  private static final PublishBuildEventGrpc.PublishBuildEventImplBase NOOP_SERVER =
      new PublishBuildEventGrpc.PublishBuildEventImplBase() {
        @Override
        public StreamObserver<PublishBuildToolEventStreamRequest> publishBuildToolEventStream(
            StreamObserver<PublishBuildToolEventStreamResponse> responseObserver) {
          responseObserver.onCompleted();
          return NULL_OBSERVER;
        }
      };

  private static final StreamObserver<PublishBuildToolEventStreamRequest> NULL_OBSERVER =
      new StreamObserver<PublishBuildToolEventStreamRequest>() {
        @Override
        public void onNext(PublishBuildToolEventStreamRequest value) {}

        @Override
        public void onError(Throwable t) {}

        @Override
        public void onCompleted() {}
      };

  private static final class TestServer implements AutoCloseable {
    private final Server server;
    private final ManagedChannel channel;

    TestServer(Server server, ManagedChannel channel) {
      this.server = server;
      this.channel = channel;
    }

    ManagedChannel getChannel() {
      return channel;
    }

    @Override
    public void close() {
      channel.shutdown();
      server.shutdown();
    }
  }

  private static final Metadata.Key<String> TOKEN =
      Metadata.Key.of("token", Metadata.ASCII_STRING_MARSHALLER);

  /** Sends the number of times it has been refreshed as the token. */
  private static final class RefreshCountingCredentialsProvider implements CallCredentialsProvider {
    private final AtomicInteger refreshes = new AtomicInteger();

    @Override
    public CallCredentials getCallCredentials() {
      return new CallCredentials() {
        @Override
        public void applyRequestMetadata(
            RequestInfo requestInfo, Executor appExecutor, MetadataApplier applier) {
          Metadata headers = new Metadata();
          headers.put(TOKEN, Integer.toString(refreshes.get()));
          applier.apply(headers);
        }
      };
    }

    @Override
    public void refresh() {
      refreshes.incrementAndGet();
    }
  }

  /** Rejects calls with the given status unless the credentials have been refreshed. */
  private static ServerInterceptor rejectUnrefreshedCredentials(Status status) {
    return new ServerInterceptor() {
      @Override
      public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
          ServerCall<ReqT, RespT> call, Metadata headers, ServerCallHandler<ReqT, RespT> next) {
        if (headers.get(TOKEN).equals("0")) {
          call.close(status, new Metadata());
          return new ServerCall.Listener<>() {};
        }
        return next.startCall(call, headers);
      }
    };
  }

  /** Test helper that sets up a in-process test server. */
  private static TestServer startTestServer(ServerServiceDefinition service) throws Exception {
    String uniqueName = UUID.randomUUID().toString();
    Server server =
        InProcessServerBuilder.forName(uniqueName).directExecutor().addService(service).build();
    server.start();
    return new TestServer(
        server, InProcessChannelBuilder.forName(uniqueName).directExecutor().build());
  }

  @Test
  public void besHeaders() throws Exception {
    ArrayList<Metadata> seenHeaders = new ArrayList<>();
    try (TestServer server =
        startTestServer(
            ServerInterceptors.intercept(
                NOOP_SERVER,
                new ServerInterceptor() {
                  @Override
                  public <ReqT, RespT> ServerCall.Listener<ReqT> interceptCall(
                      ServerCall<ReqT, RespT> call,
                      Metadata headers,
                      ServerCallHandler<ReqT, RespT> next) {
                    synchronized (seenHeaders) {
                      seenHeaders.add(headers);
                    }
                    return next.startCall(call, headers);
                  }
                }))) {
      Metadata extraHeaders = new Metadata();
      extraHeaders.put(Metadata.Key.of("metadata-foo", Metadata.ASCII_STRING_MARSHALLER), "bar");
      ClientInterceptor interceptor = MetadataUtils.newAttachHeadersInterceptor(extraHeaders);
      BuildEventServiceGrpcClient grpcClient =
          new BuildEventServiceGrpcClient(
              server.getChannel(), CallCredentialsProvider.NO_CREDENTIALS, interceptor);
      assertThat(grpcClient.openStream(COMMAND_CONTEXT, ack -> {}).getStatus().get().isOk())
          .isTrue();
      assertThat(seenHeaders).hasSize(1);
      Metadata headers = seenHeaders.get(0);
      assertThat(headers.get(Metadata.Key.of("metadata-foo", Metadata.ASCII_STRING_MARSHALLER)))
          .isEqualTo("bar");
    }
  }

  @Test
  public void immediateSuccess() throws Exception {
    try (TestServer server = startTestServer(NOOP_SERVER.bindService())) {
      assertThat(
              new BuildEventServiceGrpcClient(
                      server.getChannel(), CallCredentialsProvider.NO_CREDENTIALS, null)
                  .openStream(COMMAND_CONTEXT, ack -> {})
                  .getStatus()
                  .get()
                  .isOk())
          .isTrue();
    }
  }

  @Test
  public void acksAreRequestedInBatches() throws Exception {
    ArrayList<Integer> requests = new ArrayList<>();
    ClientInterceptor recordRequests =
        new ClientInterceptor() {
          @Override
          public <ReqT, RespT> ClientCall<ReqT, RespT> interceptCall(
              MethodDescriptor<ReqT, RespT> method, CallOptions callOptions, Channel next) {
            return new ForwardingClientCall.SimpleForwardingClientCall<ReqT, RespT>(
                next.newCall(method, callOptions)) {
              @Override
              public void request(int numMessages) {
                synchronized (requests) {
                  requests.add(numMessages);
                }
                super.request(numMessages);
              }
            };
          }
        };
    try (TestServer server =
        startTestServer(
            new PublishBuildEventGrpc.PublishBuildEventImplBase() {
              @Override
              public StreamObserver<PublishBuildToolEventStreamRequest> publishBuildToolEventStream(
                  StreamObserver<PublishBuildToolEventStreamResponse> responseObserver) {
                for (long seq = 1; seq <= 5000; seq++) {
                  responseObserver.onNext(
                      PublishBuildToolEventStreamResponse.newBuilder()
                          .setSequenceNumber(seq)
                          .build());
                }
                responseObserver.onCompleted();
                return NULL_OBSERVER;
              }
            }.bindService())) {
      ArrayList<Long> acks = new ArrayList<>();
      BuildEventServiceGrpcClient grpcClient =
          new BuildEventServiceGrpcClient(
              server.getChannel(), CallCredentialsProvider.NO_CREDENTIALS, recordRequests);
      assertThat(grpcClient.openStream(COMMAND_CONTEXT, acks::add).getStatus().get().isOk())
          .isTrue();
      assertThat(acks)
          .containsExactlyElementsIn(LongStream.rangeClosed(1, 5000).boxed().toList())
          .inOrder();
      // A request per ACK would make each one wait for a round trip to the transport thread, and
      // an unbounded request would turn off flow control.
      assertThat(requests).containsExactly(4096, 2048, 2048).inOrder();
    }
  }

  @Test
  public void immediateFailure() throws Exception {
    try (TestServer server =
        startTestServer(
            new PublishBuildEventGrpc.PublishBuildEventImplBase() {
              @Override
              public StreamObserver<PublishBuildToolEventStreamRequest> publishBuildToolEventStream(
                  StreamObserver<PublishBuildToolEventStreamResponse> responseObserver) {
                responseObserver.onError(new StatusException(Status.INTERNAL));
                return NULL_OBSERVER;
              }
            }.bindService())) {
      assertThat(
              new BuildEventServiceGrpcClient(
                      server.getChannel(), CallCredentialsProvider.NO_CREDENTIALS, null)
                  .openStream(COMMAND_CONTEXT, ack -> {})
                  .getStatus()
                  .get()
                  .getErrorMessage())
          .contains("INTERNAL");
    }
  }

  @Test
  public void credentialHelperFailure() throws Exception {
    Credentials credentials =
        new Credentials() {
          @Override
          public String getAuthenticationType() {
            return "test";
          }

          @Override
          public Map<String, List<String>> getRequestMetadata(URI uri) throws IOException {
            throw new CredentialHelperException("stderr: Run 'helper login' first");
          }

          @Override
          public boolean hasRequestMetadata() {
            return true;
          }

          @Override
          public boolean hasRequestMetadataOnly() {
            return true;
          }

          @Override
          public void refresh() {}
        };
    try (TestServer server = startTestServer(NOOP_SERVER.bindService())) {
      String errorMessage =
          new BuildEventServiceGrpcClient(
                  server.getChannel(), new GoogleAuthCallCredentialsProvider(credentials), null)
              .openStream(COMMAND_CONTEXT, ack -> {})
              .getStatus()
              .get()
              .getErrorMessage();
      assertThat(errorMessage).startsWith("UNAUTHENTICATED: ");
      assertThat(errorMessage).endsWith(": stderr: Run 'helper login' first");
    }
  }

  @Test
  public void streamRefreshesRejectedCredentials() throws Exception {
    var credentialsProvider = new RefreshCountingCredentialsProvider();
    try (TestServer server =
        startTestServer(
            ServerInterceptors.intercept(
                NOOP_SERVER, rejectUnrefreshedCredentials(Status.UNAUTHENTICATED)))) {
      var client = new BuildEventServiceGrpcClient(server.getChannel(), credentialsProvider, null);

      StreamStatus status = client.openStream(COMMAND_CONTEXT, ack -> {}).getStatus().get();
      assertThat(status.getErrorMessage()).isEqualTo("UNAUTHENTICATED");
      assertThat(status.isRetriable()).isTrue();
      assertThat(credentialsProvider.refreshes.get()).isEqualTo(1);

      StreamContext retry = client.openStream(COMMAND_CONTEXT, ack -> {});
      assertThat(retry.getStatus().get().isOk()).isTrue();
      assertThat(credentialsProvider.refreshes.get()).isEqualTo(1);
    }
  }

  @Test
  public void publishRefreshesRejectedCredentials() throws Exception {
    var credentialsProvider = new RefreshCountingCredentialsProvider();
    try (TestServer server =
        startTestServer(
            ServerInterceptors.intercept(
                new PublishBuildEventGrpc.PublishBuildEventImplBase() {
                  @Override
                  public void publishLifecycleEvent(
                      PublishLifecycleEventRequest request,
                      StreamObserver<Empty> responseObserver) {
                    responseObserver.onNext(Empty.getDefaultInstance());
                    responseObserver.onCompleted();
                  }
                },
                rejectUnrefreshedCredentials(Status.PERMISSION_DENIED)))) {
      var client = new BuildEventServiceGrpcClient(server.getChannel(), credentialsProvider, null);

      StreamException e =
          assertThrows(
              StreamException.class,
              () ->
                  client.publish(COMMAND_CONTEXT, new LifecycleEvent.BuildEnqueued(Instant.now())));
      assertThat(e.getStatus().getErrorMessage()).isEqualTo("PERMISSION_DENIED");
      assertThat(credentialsProvider.refreshes.get()).isEqualTo(1);

      client.publish(COMMAND_CONTEXT, new LifecycleEvent.BuildEnqueued(Instant.now()));
      assertThat(credentialsProvider.refreshes.get()).isEqualTo(1);
    }
  }

  @Test
  public void otherFailureKeepsCredentials() throws Exception {
    var credentialsProvider = new RefreshCountingCredentialsProvider();
    try (TestServer server =
        startTestServer(
            new PublishBuildEventGrpc.PublishBuildEventImplBase() {
              @Override
              public StreamObserver<PublishBuildToolEventStreamRequest> publishBuildToolEventStream(
                  StreamObserver<PublishBuildToolEventStreamResponse> responseObserver) {
                responseObserver.onError(new StatusException(Status.UNAVAILABLE));
                return NULL_OBSERVER;
              }
            }.bindService())) {
      var client = new BuildEventServiceGrpcClient(server.getChannel(), credentialsProvider, null);

      assertThat(client.openStream(COMMAND_CONTEXT, ack -> {}).getStatus().get().isOk()).isFalse();
      assertThat(credentialsProvider.refreshes.get()).isEqualTo(0);
    }
  }
}
