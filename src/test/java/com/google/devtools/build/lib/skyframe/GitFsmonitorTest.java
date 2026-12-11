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

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.US_ASCII;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.testing.common.FakeOptions;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.common.options.Options;
import com.google.devtools.common.options.OptionsProvider;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import org.junit.After;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests Git's pkt-line protocol and integration with filesystem diff awareness. */
@RunWith(TestParameterInjector.class)
public final class GitFsmonitorTest {
  private static final String TOKEN = "builtin:test-daemon:1";
  private Path root;
  private Daemon daemon;
  private WatchServiceDiffAwareness awareness;

  @Before
  public void setUp() throws Exception {
    // Unix domain socket names must fit into sockaddr_un, including the test directory prefix.
    root = Files.createTempDirectory(Path.of("/tmp"), "bazel-fsmonitor-");
  }

  @After
  public void tearDown() throws Exception {
    if (awareness != null) {
      awareness.close();
    }
    if (daemon != null) {
      daemon.close();
    }
    try (var paths = Files.walk(root)) {
      for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
        Files.deleteIfExists(path);
      }
    }
  }

  @Test
  public void open_withoutRunningDaemonFallsBack() throws Exception {
    assertThat(GitFsmonitor.open(root)).isNull();
    Files.createDirectory(root.resolve(".git"));
    assertThat(GitFsmonitor.open(root)).isNull();
  }

  @Test
  public void open_malformedGitDirectoryFallsBack() throws Exception {
    Files.writeString(root.resolve(".git"), "gitdir: \0invalid\n");
    assertThat(GitFsmonitor.open(root)).isNull();
  }

  @Test
  public void query_preservesTokensAndReassemblesPackets() throws Exception {
    startDaemon();
    Path file = Files.createDirectories(root.resolve("src")).resolve("café.txt");
    Files.writeString(file, "contents");
    daemon.reply(TOKEN + "\0/\0");
    var client = GitFsmonitor.open(root);
    assertThat(client).isNotNull();

    daemon.reply("builtin:test-daemon:2\0src/café.txt\0src/café.txt\0");
    assertThat(client.query()).containsExactly(file);
    daemon.reply("builtin:test-daemon:3\0");
    assertThat(client.query()).isEmpty();
    assertThat(daemon.requests)
        .containsExactly("builtin:bazel:0", TOKEN, "builtin:test-daemon:2")
        .inOrder();
  }

  @Test
  public void open_linkedWorktreeResolvesRelativeGitDirectory() throws Exception {
    Path worktree = Files.createDirectory(root.resolve("worktree"));
    Path gitDir = Files.createDirectory(root.resolve("metadata"));
    Files.writeString(worktree.resolve(".git"), "gitdir: ../metadata\n");
    daemon = new Daemon(gitDir.resolve("fsmonitor--daemon.ipc"));
    daemon.reply(TOKEN + "\0/\0");

    assertThat(GitFsmonitor.open(worktree)).isNotNull();
  }

  @Test
  public void query_ambiguousPathsRequireFallback(
      @TestParameter({
            "/",
            "../outside",
            "/outside",
            ".",
            "",
            "directory/",
            "directory",
            "missing",
            "link"
          })
          String changedPath)
      throws Exception {
    startDaemon();
    Files.createDirectory(root.resolve("directory"));
    Path file = Files.writeString(root.resolve("file"), "contents");
    Files.createSymbolicLink(root.resolve("link"), file);
    daemon.reply(TOKEN + "\0" + changedPath + "\0");

    assertThat(client(1000).query()).isNull();
  }

  @Test
  public void query_rejectsMalformedPackets() throws Exception {
    startDaemon();
    for (String response : List.of("0001", "zzzz", "ffff", "0005x0000", "0008oops0000")) {
      daemon.rawReply(response);
      assertThat(client(1000).query()).isNull();
    }
  }

  @Test
  public void query_rejectsMalformedTokenAndUnterminatedFields() throws Exception {
    startDaemon();
    for (String response : List.of("not-git\0", "builtin:test-daemon:1", "")) {
      daemon.reply(response);
      assertThat(client(1000).query()).isNull();
    }
  }

  @Test
  public void query_timeoutFallsBack() throws Exception {
    startDaemon();
    assertThat(client(100).query()).isNull();
  }

  @Test
  public void query_preservesInterruption() throws Exception {
    startDaemon();
    Thread.currentThread().interrupt();
    try {
      assertThat(client(1000).query()).isNull();
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted();
    }
  }

  @Test
  public void watcher_usesDaemonForExistingNestedFiles() throws Exception {
    startDaemon();
    Path file = Files.createDirectories(root.resolve("src/nested")).resolve("file");
    Files.writeString(file, "before");
    daemon.reply(TOKEN + "\0/\0");
    awareness = new WatchServiceDiffAwareness(root, IgnoredSubdirectories.EMPTY);
    var options = watchOptions(true);
    var first = awareness.getCurrentView(options);
    Files.writeString(file, "after");
    daemon.reply("builtin:test-daemon:2\0src/nested/file\0");

    var second = awareness.getCurrentView(options);

    assertThat(awareness.getDiff(first, second).modifiedSourceFiles())
        .containsExactly(PathFragment.create("src/nested/file"));
    assertThat(daemon.requests).hasSize(2);
  }

  @Test
  public void watcher_keepsGitMetadataWatched() throws Exception {
    startDaemon();
    Path head = Files.writeString(root.resolve(".git/HEAD"), "before");
    daemon.reply(TOKEN + "\0/\0");
    awareness = new WatchServiceDiffAwareness(root, IgnoredSubdirectories.EMPTY);
    var options = watchOptions(true);
    var oldView = awareness.getCurrentView(options);
    Files.writeString(head, "after");

    for (int i = 0; i < 20; i++) {
      daemon.reply(TOKEN + "\0");
      Thread.sleep(25);
      var newView = awareness.getCurrentView(options);
      var diff = awareness.getDiff(oldView, newView);
      if (diff.treatEverythingAsModified()
          || diff.modifiedSourceFiles().contains(PathFragment.create(".git/HEAD"))) {
        return;
      }
      oldView = newView;
    }
    throw new AssertionError("Git metadata modification was missed");
  }

  @Test
  public void watcher_resetResumesFilesystemWatching() throws Exception {
    startDaemon();
    Path file = Files.createDirectories(root.resolve("src/nested")).resolve("file");
    Files.writeString(file, "before");
    daemon.reply(TOKEN + "\0/\0");
    awareness = new WatchServiceDiffAwareness(root, IgnoredSubdirectories.EMPTY);
    var options = watchOptions(true);
    var first = awareness.getCurrentView(options);
    daemon.reply("builtin:restarted:1\0/\0");
    var oldView = awareness.getCurrentView(options);
    assertThat(awareness.getDiff(first, oldView).treatEverythingAsModified()).isTrue();
    Files.writeString(file, "after");

    for (int i = 0; i < 20; i++) {
      Thread.sleep(25);
      var newView = awareness.getCurrentView(options);
      var diff = awareness.getDiff(oldView, newView);
      if (diff.modifiedSourceFiles().contains(PathFragment.create("src/nested/file"))) {
        assertThat(daemon.requests).hasSize(2);
        return;
      }
      oldView = newView;
    }
    throw new AssertionError("Filesystem watching did not resume");
  }

  @Test
  public void watcher_disabledWatchfsInvalidatesTheBackend() throws Exception {
    startDaemon();
    daemon.reply(TOKEN + "\0/\0");
    awareness = new WatchServiceDiffAwareness(root, IgnoredSubdirectories.EMPTY);
    awareness.getCurrentView(watchOptions(true));

    assertThrows(
        BrokenDiffAwarenessException.class, () -> awareness.getCurrentView(watchOptions(false)));
    assertThat(daemon.requests).hasSize(1);
  }

  @Test
  public void watcher_filtersIgnoredPaths() throws Exception {
    startDaemon();
    Files.writeString(Files.createDirectory(root.resolve("ignored")).resolve("file"), "contents");
    var ignored =
        IgnoredSubdirectories.of(
            ImmutableSet.of(
                PathFragment.create(
                        StringEncoding.platformToInternal(root.resolve("ignored").toString()))
                    .toRelative()));
    daemon.reply(TOKEN + "\0/\0");
    awareness = new WatchServiceDiffAwareness(root, ignored);
    var options = watchOptions(true);
    var first = awareness.getCurrentView(options);
    daemon.reply("builtin:test-daemon:2\0ignored/file\0");

    assertThat(awareness.getDiff(first, awareness.getCurrentView(options)).modifiedSourceFiles())
        .isEmpty();
  }

  private void startDaemon() throws Exception {
    Files.createDirectory(root.resolve(".git"));
    daemon = new Daemon(root.resolve(".git/fsmonitor--daemon.ipc"));
  }

  private GitFsmonitor client(long timeout) {
    return new GitFsmonitor(root, root.resolve(".git/fsmonitor--daemon.ipc"), timeout);
  }

  private static OptionsProvider watchOptions(boolean enabled) {
    // The factory uses FSEvents on macOS instead of the JDK's polling WatchService.
    Assume.assumeFalse(OS.DARWIN.equals(OS.getCurrent()));
    var options = Options.getDefaults(LocalDiffAwareness.Options.class);
    options.setWatchFS(enabled);
    return FakeOptions.of(options);
  }

  private static final class Daemon implements AutoCloseable {
    private record Reply(byte[] data, boolean raw) {}

    private final ServerSocketChannel server;
    private final BlockingQueue<Reply> replies = new LinkedBlockingQueue<>();
    private final ConcurrentLinkedQueue<String> requests = new ConcurrentLinkedQueue<>();
    private final Thread worker;

    Daemon(Path socket) throws IOException {
      server = ServerSocketChannel.open(StandardProtocolFamily.UNIX);
      server.bind(UnixDomainSocketAddress.of(socket));
      worker =
          Thread.ofVirtual()
              .start(
                  () -> {
                    try {
                      while (!Thread.currentThread().isInterrupted()) {
                        try (var channel = server.accept()) {
                          requests.add(readRequest(channel));
                          var reply = replies.take();
                          if (reply.raw()) {
                            write(channel, reply.data());
                          } else {
                            for (int start = 0; start < reply.data().length; start += 7) {
                              int length = Math.min(7, reply.data().length - start);
                              write(channel, String.format("%04x", length + 4).getBytes(US_ASCII));
                              write(
                                  channel,
                                  java.util.Arrays.copyOfRange(
                                      reply.data(), start, start + length));
                            }
                            write(channel, "0000".getBytes(US_ASCII));
                          }
                        }
                      }
                    } catch (IOException | InterruptedException e) {
                      // Closing the fixture interrupts either accept or a deliberately stalled
                      // response.
                    }
                  });
    }

    void reply(String data) {
      replies.add(new Reply(data.getBytes(UTF_8), false));
    }

    void rawReply(String data) {
      replies.add(new Reply(data.getBytes(US_ASCII), true));
    }

    private static String readRequest(SocketChannel channel) throws IOException {
      var result = new ByteArrayOutputStream();
      while (true) {
        byte[] header = read(channel, 4);
        int length = Integer.parseInt(new String(header, US_ASCII), 16);
        if (length == 0) {
          return result.toString(US_ASCII);
        }
        result.write(read(channel, length - 4));
      }
    }

    private static byte[] read(SocketChannel channel, int size) throws IOException {
      var buffer = ByteBuffer.allocate(size);
      while (buffer.hasRemaining()) {
        if (channel.read(buffer) < 0) {
          throw new IOException("Client closed the connection");
        }
      }
      return buffer.array();
    }

    private static void write(SocketChannel channel, byte[] bytes) throws IOException {
      var buffer = ByteBuffer.wrap(bytes);
      while (buffer.hasRemaining()) {
        channel.write(buffer);
      }
    }

    @Override
    public void close() throws Exception {
      worker.interrupt();
      server.close();
      worker.join(TimeUnit.SECONDS.toMillis(5));
      assertThat(worker.isAlive()).isFalse();
    }
  }
}
