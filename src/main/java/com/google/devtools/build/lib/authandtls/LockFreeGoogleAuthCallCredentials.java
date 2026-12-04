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

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.auth.Credentials;
import com.google.auth.RequestMetadataCallback;
import com.google.auth.Retryable;
import com.google.auth.oauth2.GoogleCredentials;
import com.google.auth.oauth2.ServiceAccountCredentials;
import com.google.auth.oauth2.ServiceAccountJwtAccessCredentials;
import io.grpc.CallCredentials;
import io.grpc.Metadata;
import io.grpc.MethodDescriptor;
import io.grpc.SecurityLevel;
import io.grpc.Status;
import io.grpc.StatusException;
import java.net.URI;
import java.net.URISyntaxException;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import javax.annotation.Nullable;

/**
 * Lock-free gRPC {@link CallCredentials} adapter for {@link Credentials}.
 *
 * <p>Unlike {@code io.grpc.auth.MoreCallCredentials#from(Credentials)}, whose internal {@code
 * GoogleAuthLibraryCallCredentials} synchronizes on {@code this} on every RPC's {@code
 * RequestMetadataCallback#onSuccess} to check its cached {@link Metadata}, this implementation
 * publishes the converted {@link Metadata} via a single {@code volatile} immutable pair. Because
 * gRPC's {@link Metadata#merge(Metadata)} only reads from the source {@link Metadata}, concurrent
 * RPCs sharing the same credential map reuse the cached {@link Metadata} with zero locking.
 */
final class LockFreeGoogleAuthCallCredentials extends CallCredentials {

  private static final Metadata EMPTY_METADATA = new Metadata();

  private record CachedHeaders(Map<String, List<String>> rawMetadata, Metadata headers) {}

  private final boolean requirePrivacy;
  private final Credentials creds;

  @Nullable private volatile CachedHeaders cachedHeaders;

  LockFreeGoogleAuthCallCredentials(Credentials creds) {
    checkNotNull(creds, "creds");
    // Preserve GoogleAuthLibraryCallCredentials behavior: check GoogleCredentials before converting
    // scope-less ServiceAccountCredentials to JWT access credentials.
    this.requirePrivacy = creds instanceof GoogleCredentials;
    if (creds instanceof ServiceAccountCredentials serviceAccount
        && serviceAccount.getScopes().isEmpty()) {
      creds = tryConvertToJwt(serviceAccount);
    }
    this.creds = creds;
  }

  private static Credentials tryConvertToJwt(ServiceAccountCredentials serviceAccount) {
    return ServiceAccountJwtAccessCredentials.newBuilder()
        .setClientId(serviceAccount.getClientId())
        .setClientEmail(serviceAccount.getClientEmail())
        .setPrivateKey(serviceAccount.getPrivateKey())
        .setPrivateKeyId(serviceAccount.getPrivateKeyId())
        .setQuotaProjectId(serviceAccount.getQuotaProjectId())
        .build();
  }

  @Override
  public void applyRequestMetadata(
      RequestInfo info, Executor appExecutor, MetadataApplier applier) {
    SecurityLevel security = info.getSecurityLevel();
    if (requirePrivacy && security != SecurityLevel.PRIVACY_AND_INTEGRITY) {
      applier.fail(
          Status.UNAUTHENTICATED.withDescription(
              "Credentials require channel with PRIVACY_AND_INTEGRITY security level. Observed"
                  + " security level: "
                  + security));
      return;
    }

    String authority = info.getAuthority();
    final URI uri;
    try {
      uri = serviceUri(authority, info.getMethodDescriptor());
    } catch (StatusException e) {
      applier.fail(e.getStatus());
      return;
    }

    creds.getRequestMetadata(
        uri,
        appExecutor,
        new RequestMetadataCallback() {
          @Override
          public void onSuccess(@Nullable Map<String, List<String>> metadata) {
            Metadata headers;
            try {
              if (metadata == null || metadata.isEmpty()) {
                headers = EMPTY_METADATA;
              } else {
                CachedHeaders cached = cachedHeaders;
                if (cached != null && cached.rawMetadata() == metadata) {
                  headers = cached.headers();
                } else {
                  headers = toHeaders(metadata);
                  cachedHeaders = new CachedHeaders(metadata, headers);
                }
              }
            } catch (Throwable t) {
              applier.fail(
                  Status.UNAUTHENTICATED
                      .withDescription("Failed to convert credential metadata")
                      .withCause(t));
              return;
            }
            applier.apply(headers);
          }

          @Override
          public void onFailure(Throwable e) {
            if (e instanceof Retryable retryable && retryable.isRetryable()) {
              applier.fail(
                  Status.UNAVAILABLE
                      .withDescription("Credentials failed to obtain metadata")
                      .withCause(e));
            } else {
              applier.fail(
                  Status.UNAUTHENTICATED
                      .withDescription("Credentials failed to obtain metadata")
                      .withCause(e));
            }
          }
        });
  }

  private static URI serviceUri(@Nullable String authority, MethodDescriptor<?, ?> method)
      throws StatusException {
    if (authority == null) {
      throw Status.UNAUTHENTICATED.withDescription("Channel has no authority").asException();
    }
    // Always use HTTPS, by definition.
    final String scheme = "https";
    final int defaultPort = 443;
    String path = "/" + method.getServiceName();
    URI uri;
    try {
      uri = new URI(scheme, authority, path, null, null);
    } catch (URISyntaxException e) {
      throw Status.UNAUTHENTICATED
          .withDescription("Unable to construct service URI for auth")
          .withCause(e)
          .asException();
    }
    // The default port must not be present. Alternative ports should be present.
    if (uri.getPort() == defaultPort) {
      uri = removePort(uri);
    }
    return uri;
  }

  private static URI removePort(URI uri) throws StatusException {
    try {
      return new URI(
          uri.getScheme(),
          uri.getUserInfo(),
          uri.getHost(),
          -1,
          uri.getPath(),
          uri.getQuery(),
          uri.getFragment());
    } catch (URISyntaxException e) {
      throw Status.UNAUTHENTICATED
          .withDescription("Unable to construct service URI after removing port")
          .withCause(e)
          .asException();
    }
  }

  private static Metadata toHeaders(Map<String, List<String>> metadata) {
    Metadata headers = new Metadata();
    for (Map.Entry<String, List<String>> entry : metadata.entrySet()) {
      String key = entry.getKey();
      if (key.endsWith("-bin")) {
        Metadata.Key<byte[]> headerKey = Metadata.Key.of(key, Metadata.BINARY_BYTE_MARSHALLER);
        for (String value : entry.getValue()) {
          headers.put(headerKey, Base64.getDecoder().decode(value));
        }
      } else {
        Metadata.Key<String> headerKey = Metadata.Key.of(key, Metadata.ASCII_STRING_MARSHALLER);
        for (String value : entry.getValue()) {
          headers.put(headerKey, value);
        }
      }
    }
    return headers;
  }
}
