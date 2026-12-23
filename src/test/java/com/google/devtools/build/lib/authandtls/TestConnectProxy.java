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

import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.collect.ImmutableList;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import javax.annotation.Nullable;

/**
 * A minimal HTTP {@code CONNECT} proxy for tests. It records each request's head and tunnels every
 * {@code CONNECT host:port} to {@code upstreamHost:port}, so tests can use host names that don't
 * resolve and check that the proxy, not Bazel, resolved them. With a null {@code upstreamHost} it
 * refuses every request with 502.
 */
public final class TestConnectProxy implements AutoCloseable {
  private final ServerSocket server;
  @Nullable private final String upstreamHost;
  private final List<String> requests = new ArrayList<>();
  private final ExecutorService threads = Executors.newCachedThreadPool();

  private TestConnectProxy(@Nullable String upstreamHost) throws IOException {
    this.server = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
    this.upstreamHost = upstreamHost;
    threads.execute(this::acceptLoop);
  }

  /** Starts a proxy that tunnels every {@code CONNECT} to the same port on {@code upstreamHost}. */
  public static TestConnectProxy tunnelingTo(String upstreamHost) throws IOException {
    return new TestConnectProxy(upstreamHost);
  }

  /** Starts a proxy that refuses every request. */
  public static TestConnectProxy refusing() throws IOException {
    return new TestConnectProxy(null);
  }

  public int port() {
    return server.getLocalPort();
  }

  /** The heads of the requests received so far, with lines separated by "\n". */
  public synchronized ImmutableList<String> requests() {
    return ImmutableList.copyOf(requests);
  }

  private void acceptLoop() {
    while (!server.isClosed()) {
      try {
        Socket client = server.accept();
        threads.execute(() -> handle(client));
      } catch (IOException e) {
        return;
      }
    }
  }

  private void handle(Socket client) {
    try (client) {
      InputStream in = client.getInputStream();
      OutputStream out = client.getOutputStream();
      String head = readHead(in);
      synchronized (this) {
        requests.add(head);
      }
      String[] requestLine = head.split("\n", 2)[0].split(" ");
      if (upstreamHost == null || requestLine.length < 2 || !requestLine[0].equals("CONNECT")) {
        out.write("HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n".getBytes(ISO_8859_1));
        return;
      }
      int port = Integer.parseInt(requestLine[1].substring(requestLine[1].lastIndexOf(':') + 1));
      try (Socket upstream = new Socket(upstreamHost, port)) {
        out.write("HTTP/1.1 200 Connection Established\r\n\r\n".getBytes(ISO_8859_1));
        out.flush();
        threads.execute(() -> pipe(in, upstream));
        upstream.getInputStream().transferTo(out);
      }
    } catch (IOException e) {
      // The client or upstream went away.
    }
  }

  private static void pipe(InputStream in, Socket upstream) {
    try {
      in.transferTo(upstream.getOutputStream());
      upstream.shutdownOutput();
    } catch (IOException e) {
      // Closed.
    }
  }

  private static String readHead(InputStream in) throws IOException {
    ByteArrayOutputStream head = new ByteArrayOutputStream();
    int matched = 0;
    byte[] end = {'\r', '\n', '\r', '\n'};
    while (matched < end.length) {
      int b = in.read();
      if (b < 0) {
        break;
      }
      head.write(b);
      matched = b == end[matched] ? matched + 1 : (b == '\r' ? 1 : 0);
    }
    return head.toString(ISO_8859_1).strip().replace("\r\n", "\n");
  }

  @Override
  public void close() throws IOException {
    server.close();
    threads.shutdownNow();
  }
}
