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
package com.google.devtools.build.lib.skyframe;

import com.google.devtools.build.lib.util.StringEncoding;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import javax.annotation.Nullable;

/** Client for an already running Git built-in fsmonitor daemon's V2 simple IPC protocol. */
final class GitFsmonitor {
  private static final String INITIAL_TOKEN = "builtin:bazel:0";
  private static final int MAX_PACKET_LENGTH = 65520;
  private static final long QUERY_TIMEOUT_MILLIS = 5000;

  private final Path root;
  private final Path socket;
  private final long timeoutMillis;
  private String token = INITIAL_TOKEN;

  GitFsmonitor(Path root, Path socket, long timeoutMillis) {
    this.root = root;
    this.socket = socket;
    this.timeoutMillis = timeoutMillis;
  }

  @Nullable
  static GitFsmonitor open(Path root) {
    try {
      Path socket = socketPath(root);
      if (socket == null || !Files.exists(socket)) {
        return null;
      }
      var client = new GitFsmonitor(root, socket, QUERY_TIMEOUT_MILLIS);
      client.query();
      return client.token.equals(INITIAL_TOKEN) ? null : client;
    } catch (IOException | IllegalArgumentException | UnsupportedOperationException e) {
      return null;
    }
  }

  @Nullable
  private static Path socketPath(Path root) throws IOException {
    Path dotGit = root.resolve(".git");
    if (Files.isDirectory(dotGit, LinkOption.NOFOLLOW_LINKS)) {
      return dotGit.resolve("fsmonitor--daemon.ipc");
    }
    if (Files.isRegularFile(dotGit, LinkOption.NOFOLLOW_LINKS)) {
      String content = Files.readString(dotGit);
      if (content.startsWith("gitdir:")) {
        Path gitDir = Path.of(content.substring("gitdir:".length()).strip());
        return root.resolve(gitDir).normalize().resolve("fsmonitor--daemon.ipc");
      }
    }
    return null;
  }

  /** Returns changed absolute paths, or null when the caller must resume filesystem watching. */
  @Nullable
  synchronized Set<Path> query() {
    try (var channel = SocketChannel.open(StandardProtocolFamily.UNIX)) {
      byte[] request = token.getBytes(StandardCharsets.US_ASCII);
      var exchange = new FutureTask<>(() -> exchange(channel, request));
      Thread.ofVirtual().name("git-fsmonitor-query").start(exchange);
      try {
        return parseResponse(exchange.get(timeoutMillis, TimeUnit.MILLISECONDS));
      } catch (InterruptedException e) {
        exchange.cancel(true);
        Thread.currentThread().interrupt();
        return null;
      } catch (ExecutionException | TimeoutException e) {
        // Interrupting and closing the channel releases a query blocked on a daemon cookie.
        exchange.cancel(true);
        return null;
      }
    } catch (IOException | IllegalArgumentException | UnsupportedOperationException e) {
      return null;
    }
  }

  @Nullable
  private Set<Path> parseResponse(byte[] response) throws IOException {
    List<String> fields = splitNul(response);
    if (fields.isEmpty() || !fields.getFirst().startsWith("builtin:")) {
      throw new IOException("Invalid fsmonitor token");
    }
    Set<Path> changed = new HashSet<>();
    boolean reset = false;
    for (int i = 1; i < fields.size(); i++) {
      String relative = fields.get(i);
      if (relative.equals("/")) {
        reset = true;
        continue;
      }
      String platformPath = StringEncoding.internalToPlatform(relative);
      if (!StringEncoding.platformToInternal(platformPath).equals(relative)) {
        throw new IOException("Unrepresentable fsmonitor path");
      }
      Path suffix = Path.of(platformPath);
      Path path = root.resolve(suffix).normalize();
      if (relative.isEmpty()
          || suffix.isAbsolute()
          || !path.startsWith(root)
          || path.equals(root)) {
        throw new IOException("Invalid fsmonitor path");
      }
      // Directory notifications can invalidate a whole cone and retain stale rename prefixes.
      if (relative.endsWith("/") || !Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
        reset = true;
      }
      changed.add(path);
    }
    token = fields.getFirst();
    return reset ? null : changed;
  }

  private byte[] exchange(SocketChannel channel, byte[] request) throws IOException {
    channel.connect(UnixDomainSocketAddress.of(socket));
    var packet = new ByteArrayOutputStream();
    for (int offset = 0; offset < request.length; offset += MAX_PACKET_LENGTH - 4) {
      int count = Math.min(MAX_PACKET_LENGTH - 4, request.length - offset);
      packet.write(String.format("%04x", count + 4).getBytes(StandardCharsets.US_ASCII));
      packet.write(request, offset, count);
    }
    packet.write("0000".getBytes(StandardCharsets.US_ASCII));
    ByteBuffer buffer = ByteBuffer.wrap(packet.toByteArray());
    while (buffer.hasRemaining()) {
      channel.write(buffer);
    }
    var response = new ByteArrayOutputStream();
    byte[] header = new byte[4];
    while (true) {
      readFully(channel, header);
      int length;
      try {
        length = Integer.parseInt(new String(header, StandardCharsets.US_ASCII), 16);
      } catch (NumberFormatException e) {
        throw new IOException("Invalid fsmonitor packet length", e);
      }
      if (length == 0) {
        return response.toByteArray();
      }
      if (length < 4 || length > MAX_PACKET_LENGTH) {
        throw new IOException("Invalid fsmonitor packet length: " + length);
      }
      byte[] data = new byte[length - 4];
      readFully(channel, data);
      response.write(data);
    }
  }

  private static void readFully(SocketChannel channel, byte[] bytes) throws IOException {
    var buffer = ByteBuffer.wrap(bytes);
    while (buffer.hasRemaining()) {
      if (channel.read(buffer) < 0) {
        throw new IOException("Fsmonitor closed the connection");
      }
    }
  }

  private static List<String> splitNul(byte[] bytes) throws IOException {
    if (bytes.length == 0 || bytes[bytes.length - 1] != 0) {
      throw new IOException("Unterminated fsmonitor response");
    }
    var fields = new ArrayList<String>();
    int start = 0;
    for (int i = 0; i < bytes.length; i++) {
      if (bytes[i] == 0) {
        fields.add(new String(bytes, start, i - start, StandardCharsets.ISO_8859_1));
        start = i + 1;
      }
    }
    return fields;
  }
}
