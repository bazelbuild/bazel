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

import com.google.auth.Credentials;
import com.google.auth.RequestMetadataCallback;
import com.google.auth.Retryable;
import com.google.auth.oauth2.AccessToken;
import com.google.auth.oauth2.GoogleCredentials;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import io.grpc.Attributes;
import io.grpc.CallCredentials;
import io.grpc.CallCredentials.MetadataApplier;
import io.grpc.CallCredentials.RequestInfo;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.MethodDescriptor.Marshaller;
import io.grpc.MethodDescriptor.MethodType;
import io.grpc.SecurityLevel;
import io.grpc.Status;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Date;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicReference;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link LockFreeGoogleAuthCallCredentials}. */
@RunWith(JUnit4.class)
public final class LockFreeGoogleAuthCallCredentialsTest {

  private static final Marshaller<byte[]> NOOP_MARSHALLER =
      new Marshaller<>() {
        @Override
        public InputStream stream(byte[] value) {
          return new ByteArrayInputStream(value);
        }

        @Override
        public byte[] parse(InputStream stream) {
          return new byte[0];
        }
      };

  private static final MethodDescriptor<byte[], byte[]> TEST_METHOD =
      MethodDescriptor.<byte[], byte[]>newBuilder()
          .setType(MethodType.UNARY)
          .setFullMethodName("build.bazel.remote.execution.v2.ContentAddressableStorage/Read")
          .setRequestMarshaller(NOOP_MARSHALLER)
          .setResponseMarshaller(NOOP_MARSHALLER)
          .build();

  private static final Executor DIRECT_EXECUTOR = Runnable::run;

  private static RequestInfo requestInfo(@Nullable String authority, SecurityLevel securityLevel) {
    return new RequestInfo() {
      @Override
      public MethodDescriptor<?, ?> getMethodDescriptor() {
        return TEST_METHOD;
      }

      @Override
      public SecurityLevel getSecurityLevel() {
        return securityLevel;
      }

      @Override
      public String getAuthority() {
        return authority;
      }

      @Override
      public Attributes getTransportAttrs() {
        return Attributes.EMPTY;
      }
    };
  }

  private static final class CapturingApplier extends MetadataApplier {
    @Nullable Metadata applied;
    @Nullable Status failed;

    @Override
    public void apply(Metadata headers) {
      this.applied = headers;
    }

    @Override
    public void fail(Status status) {
      this.failed = status;
    }
  }

  private static final class FakeCredentials extends Credentials {
    private final AtomicReference<Map<String, List<String>>> headersRef;
    @Nullable private final Throwable failure;
    @Nullable URI lastUri;

    FakeCredentials(Map<String, List<String>> headers) {
      this.headersRef = new AtomicReference<>(headers);
      this.failure = null;
    }

    FakeCredentials(Throwable failure) {
      this.headersRef = new AtomicReference<>(ImmutableMap.of());
      this.failure = failure;
    }

    void setHeaders(Map<String, List<String>> headers) {
      headersRef.set(headers);
    }

    @Override
    public String getAuthenticationType() {
      return "Fake";
    }

    @Override
    public Map<String, List<String>> getRequestMetadata(URI uri) {
      lastUri = uri;
      return headersRef.get();
    }

    @Override
    public void getRequestMetadata(
        URI uri, Executor executor, RequestMetadataCallback callback) {
      lastUri = uri;
      if (failure != null) {
        callback.onFailure(failure);
      } else {
        callback.onSuccess(headersRef.get());
      }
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
  }

  private static final class RetryableException extends IOException implements Retryable {
    private final boolean retryable;

    RetryableException(boolean retryable) {
      super("auth failed");
      this.retryable = retryable;
    }

    @Override
    public boolean isRetryable() {
      return retryable;
    }

    @Override
    public int getRetryCount() {
      return 0;
    }
  }

  @Test
  public void applyRequestMetadata_asciiAndBinaryHeadersAndCachesByIdentity() {
    byte[] binaryPayload = "secret-bytes".getBytes(UTF_8);
    String encodedBinary = Base64.getEncoder().encodeToString(binaryPayload);
    ImmutableMap<String, List<String>> map1 =
        ImmutableMap.of(
            "authorization", ImmutableList.of("Bearer token-1"),
            "custom-bin", ImmutableList.of(encodedBinary));
    FakeCredentials fakeCreds = new FakeCredentials(map1);
    CallCredentials callCreds = GoogleAuthUtils.newCallCredentials(fakeCreds);

    CapturingApplier first = new CapturingApplier();
    callCreds.applyRequestMetadata(
        requestInfo("cache.example.com:443", SecurityLevel.NONE), DIRECT_EXECUTOR, first);
    assertThat(first.failed).isNull();
    assertThat(first.applied).isNotNull();
    assertThat(
            first.applied.get(Metadata.Key.of("authorization", Metadata.ASCII_STRING_MARSHALLER)))
        .isEqualTo("Bearer token-1");
    assertThat(
            first.applied.get(Metadata.Key.of("custom-bin", Metadata.BINARY_BYTE_MARSHALLER)))
        .isEqualTo(binaryPayload);
    // Default port 443 must be stripped from the service URI.
    assertThat(fakeCreds.lastUri)
        .isEqualTo(
            URI.create(
                "https://cache.example.com/build.bazel.remote.execution.v2.ContentAddressableStorage"));

    // Same metadata map instance reuses the cached Metadata instance lock-free.
    CapturingApplier second = new CapturingApplier();
    callCreds.applyRequestMetadata(
        requestInfo("cache.example.com:8443", SecurityLevel.NONE), DIRECT_EXECUTOR, second);
    assertThat(second.applied).isSameInstanceAs(first.applied);
    // Non-443 port must be preserved.
    assertThat(fakeCreds.lastUri)
        .isEqualTo(
            URI.create(
                "https://cache.example.com:8443/build.bazel.remote.execution.v2.ContentAddressableStorage"));

    // Rotating to a new map instance immediately refreshes cached headers.
    fakeCreds.setHeaders(ImmutableMap.of("authorization", ImmutableList.of("Bearer token-2")));
    CapturingApplier third = new CapturingApplier();
    callCreds.applyRequestMetadata(
        requestInfo("cache.example.com:443", SecurityLevel.NONE), DIRECT_EXECUTOR, third);
    assertThat(third.applied).isNotSameInstanceAs(first.applied);
    assertThat(
            third.applied.get(Metadata.Key.of("authorization", Metadata.ASCII_STRING_MARSHALLER)))
        .isEqualTo("Bearer token-2");
  }

  @Test
  public void applyRequestMetadata_googleCredentialsRequirePrivacyAndIntegrity() {
    GoogleCredentials googleCreds =
        GoogleCredentials.create(new AccessToken("tok", new Date(System.currentTimeMillis() + 3_600_000L)));
    CallCredentials callCreds = GoogleAuthUtils.newCallCredentials(googleCreds);

    CapturingApplier insecure = new CapturingApplier();
    callCreds.applyRequestMetadata(
        requestInfo("cache.example.com", SecurityLevel.INTEGRITY), DIRECT_EXECUTOR, insecure);
    assertThat(insecure.applied).isNull();
    assertThat(insecure.failed.getCode()).isEqualTo(Status.Code.UNAUTHENTICATED);

    CapturingApplier secure = new CapturingApplier();
    callCreds.applyRequestMetadata(
        requestInfo("cache.example.com", SecurityLevel.PRIVACY_AND_INTEGRITY),
        DIRECT_EXECUTOR,
        secure);
    assertThat(secure.failed).isNull();
    assertThat(
            secure.applied.get(Metadata.Key.of("Authorization", Metadata.ASCII_STRING_MARSHALLER)))
        .isEqualTo("Bearer tok");
  }

  @Test
  public void applyRequestMetadata_failureStatusMapping() {
    CallCredentials retryableCreds =
        GoogleAuthUtils.newCallCredentials(new FakeCredentials(new RetryableException(true)));
    CapturingApplier retryableApplier = new CapturingApplier();
    retryableCreds.applyRequestMetadata(
        requestInfo("cache.example.com", SecurityLevel.NONE), DIRECT_EXECUTOR, retryableApplier);
    assertThat(retryableApplier.failed.getCode()).isEqualTo(Status.Code.UNAVAILABLE);

    CallCredentials nonRetryableCreds =
        GoogleAuthUtils.newCallCredentials(new FakeCredentials(new RetryableException(false)));
    CapturingApplier nonRetryableApplier = new CapturingApplier();
    nonRetryableCreds.applyRequestMetadata(
        requestInfo("cache.example.com", SecurityLevel.NONE), DIRECT_EXECUTOR, nonRetryableApplier);
    assertThat(nonRetryableApplier.failed.getCode()).isEqualTo(Status.Code.UNAUTHENTICATED);

    CallCredentials nullAuthCreds =
        GoogleAuthUtils.newCallCredentials(new FakeCredentials(ImmutableMap.of()));
    CapturingApplier nullAuthApplier = new CapturingApplier();
    nullAuthCreds.applyRequestMetadata(
        requestInfo(null, SecurityLevel.NONE), DIRECT_EXECUTOR, nullAuthApplier);
    assertThat(nullAuthApplier.failed.getCode()).isEqualTo(Status.Code.UNAUTHENTICATED);
  }

  @Test
  public void applyRequestMetadata_concurrentCallsAndRotation() throws Exception {
    ImmutableMap<String, List<String>> initial =
        ImmutableMap.of("authorization", ImmutableList.of("Bearer v0"));
    FakeCredentials fakeCreds = new FakeCredentials(initial);
    CallCredentials callCreds = GoogleAuthUtils.newCallCredentials(fakeCreds);
    Metadata.Key<String> authKey =
        Metadata.Key.of("authorization", Metadata.ASCII_STRING_MARSHALLER);

    int threads = 16;
    int iterations = 300;
    ExecutorService pool = Executors.newFixedThreadPool(threads);
    try {
      List<Callable<Void>> tasks = new ArrayList<>();
      for (int t = 0; t < threads; t++) {
        final int threadId = t;
        tasks.add(
            () -> {
              for (int i = 0; i < iterations; i++) {
                if (threadId == 0 && i % 25 == 0) {
                  fakeCreds.setHeaders(
                      ImmutableMap.of("authorization", ImmutableList.of("Bearer v" + i)));
                }
                CapturingApplier applier = new CapturingApplier();
                callCreds.applyRequestMetadata(
                    requestInfo("cache.example.com", SecurityLevel.NONE),
                    DIRECT_EXECUTOR,
                    applier);
                assertThat(applier.failed).isNull();
                // Merge into a per-call Metadata just like gRPC MetadataApplierImpl does.
                Metadata merged = new Metadata();
                merged.merge(applier.applied);
                assertThat(merged.get(authKey)).startsWith("Bearer v");
              }
              return null;
            });
      }
      for (Future<Void> future : pool.invokeAll(tasks)) {
        future.get();
      }
    } finally {
      pool.shutdownNow();
    }
  }
}
