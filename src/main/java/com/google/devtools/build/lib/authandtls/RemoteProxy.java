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

import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.base.Strings;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URLDecoder;
import javax.annotation.Nullable;

/**
 * The value of {@code --remote_proxy} or {@code --bes_proxy}: how to reach a remote service.
 *
 * <ul>
 *   <li>{@code unix:/path/to/socket}: connect to a Unix domain socket, which forwards the
 *       connection to the service.
 *   <li>{@code http://[user:password@]host[:port]}: an HTTP proxy. Bazel sends {@code CONNECT
 *       service-host:port} and talks to the service through the tunnel, so the proxy resolves the
 *       service's name. The port defaults to 80. Credentials in the URL are sent with Basic
 *       authentication.
 * </ul>
 */
public sealed interface RemoteProxy {

  /** Connect through a Unix domain socket. */
  record Unix(String path) implements RemoteProxy {}

  /** Tunnel through an HTTP proxy with {@code CONNECT}. */
  record Http(String host, int port, @Nullable String username, @Nullable String password)
      implements RemoteProxy {

    /** The proxy's address, resolved now. */
    public InetSocketAddress resolvedAddress() {
      return new InetSocketAddress(host, port);
    }

    @Override
    public String toString() {
      return String.format("http://%s%s:%d", username == null ? "" : "[redacted]@", host, port);
    }
  }

  /**
   * Parses a {@code --remote_proxy} or {@code --bes_proxy} value.
   *
   * @return null if {@code value} is null or empty, meaning no proxy was configured.
   * @throws IOException if {@code value} isn't one of the supported forms.
   */
  @Nullable
  static RemoteProxy parse(@Nullable String value) throws IOException {
    if (Strings.isNullOrEmpty(value)) {
      return null;
    }
    if (value.startsWith("unix:")) {
      return new Unix(value.replaceFirst("^unix:(//)?", ""));
    }
    URI uri;
    try {
      uri = new URI(value);
    } catch (URISyntaxException e) {
      // Not e.getMessage(), and not e as the cause: both contain the value, password included.
      throw new IOException(
          unsupported(value, String.format("%s at index %d", e.getReason(), e.getIndex())));
    }
    String scheme = uri.getScheme();
    if (scheme == null || uri.isOpaque()) {
      // E.g. "proxy:3128" or "user:password@proxy:3128", where what parses as the scheme may be a
      // user name, so don't print it.
      throw new IOException(unsupported(value, "missing 'http://'"));
    }
    if (!scheme.equalsIgnoreCase("http")) {
      throw new IOException(
          unsupported(value, "proxies with the '" + scheme + "' scheme are not supported"));
    }
    if (Strings.isNullOrEmpty(uri.getHost())) {
      throw new IOException(unsupported(value, "missing host"));
    }
    if ((!Strings.isNullOrEmpty(uri.getRawPath()) && !uri.getRawPath().equals("/"))
        || uri.getRawQuery() != null
        || uri.getRawFragment() != null) {
      throw new IOException(unsupported(value, "a proxy URL can't have a path, query or fragment"));
    }
    String username = null;
    String password = null;
    String userInfo = uri.getRawUserInfo();
    if (userInfo != null) {
      int colon = userInfo.indexOf(':');
      username = decode(colon < 0 ? userInfo : userInfo.substring(0, colon));
      password = colon < 0 ? null : decode(userInfo.substring(colon + 1));
    }
    return new Http(uri.getHost(), uri.getPort() == -1 ? 80 : uri.getPort(), username, password);
  }

  private static String decode(String value) {
    // URLDecoder would turn '+' into a space, which isn't how userinfo is encoded.
    return URLDecoder.decode(value.replace("+", "%2B"), UTF_8);
  }

  private static String unsupported(String value, String reason) {
    return String.format(
        "Remote proxy unsupported: '%s' (%s). Use unix:/path/to/socket or"
            + " http://[user:password@]host[:port].",
        redact(value), reason);
  }

  /** Returns {@code value} with any credentials in it replaced by {@code [redacted]}. */
  static String redact(String value) {
    if (value.indexOf('@') < 0) {
      return value;
    }
    try {
      URI uri = new URI(value);
      // The raw authority, unlike getRawUserInfo(), also has the credentials of a URI without a
      // host, such as "https://user:password@/".
      String authority = uri.getRawAuthority();
      if (!uri.isOpaque() && authority != null) {
        if (authority.indexOf('@') < 0) {
          return value;
        }
        return uri.getScheme()
            + "://[redacted]@"
            + authority.substring(authority.lastIndexOf('@') + 1)
            + Strings.nullToEmpty(uri.getRawPath())
            + (uri.getRawQuery() == null ? "" : "?" + uri.getRawQuery())
            + (uri.getRawFragment() == null ? "" : "#" + uri.getRawFragment());
      }
    } catch (URISyntaxException e) {
      // Fall through.
    }
    // A malformed value, or one without "scheme://", such as "user:password@host:port": hide
    // everything before the host.
    return "[redacted]@" + value.substring(value.lastIndexOf('@') + 1);
  }
}
