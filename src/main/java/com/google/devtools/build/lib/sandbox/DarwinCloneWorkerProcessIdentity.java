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

package com.google.devtools.build.lib.sandbox;

import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.util.OS;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.SeekableByteChannel;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.time.Instant;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

/** Opt-in, bounded handoff from a privately launched process wrapper's exclusive PID file. */
public final class DarwinCloneWorkerProcessIdentity {
  private static final int MAX_PID_BYTES = 11; // Ten decimal digits and one newline.
  private static final long HANDOFF_NANOS = TimeUnit.SECONDS.toNanos(5);

  private DarwinCloneWorkerProcessIdentity() {}

  /**
   * Captures the direct child recorded by {@code wrapper}. The caller must have created and own
   * {@code privateParent}, passed a previously absent {@code pidFile} to the wrapper's
   * {@code --child_pid_file} (O_EXCL) option, and own the wrapper's lifecycle. Neither file
   * metadata nor a PID file alone proves that the wrapper created the file; same-UID interference
   * is outside this contract. This method does not discover children or enable worker routing.
   */
  public static DarwinCloneWorkerQuiescence.Identity capture(
      boolean enabled, Path privateParent, Path pidFile, Process wrapper) throws IOException {
    return capture(
        enabled,
        privateParent,
        pidFile,
        wrapper == null ? null : wrapper.pid(),
        wrapper == null ? null : wrapper::isAlive);
  }

  /** Captures the child of the Bazel subprocess that launched the private process wrapper. */
  public static DarwinCloneWorkerQuiescence.Identity captureSubprocess(
      boolean enabled, Path privateParent, Path pidFile, Subprocess wrapper) throws IOException {
    return capture(
        enabled,
        privateParent,
        pidFile,
        wrapper == null ? null : wrapper.getProcessId(),
        wrapper == null ? null : wrapper::isAlive);
  }

  private static DarwinCloneWorkerQuiescence.Identity capture(
      boolean enabled, Path privateParent, Path pidFile, Long wrapperPid,
      BooleanSupplier wrapperAlive) throws IOException {
    if (!enabled || OS.getCurrent() != OS.DARWIN) {
      throw new IOException("Darwin clone-private worker PID handoff is disabled or unsupported");
    }
    if (privateParent == null || pidFile == null || wrapperPid == null || wrapperAlive == null
        || wrapperPid <= 0 || wrapperPid > Integer.MAX_VALUE
        || !privateParent.isAbsolute() || !privateParent.normalize().equals(privateParent)
        || !pidFile.isAbsolute() || !pidFile.normalize().equals(pidFile)
        || !privateParent.equals(pidFile.getParent())) {
      throw new IOException("PID file is not directly inside its private parent");
    }
    checkParent(privateParent);
    ProcessHandle wrapperHandle = ProcessHandle.of(wrapperPid)
        .orElseThrow(() -> new IOException("Wrapper process is unavailable"));
    Instant wrapperStart = wrapperHandle.info().startInstant()
        .orElseThrow(() -> new IOException("Wrapper start time is unavailable"));
    long deadline = System.nanoTime() + HANDOFF_NANOS;
    while (wrapperAlive.getAsBoolean() && sameWrapper(wrapperHandle, wrapperStart)) {
      try {
        long pid = readPid(privateParent, pidFile, wrapperStart);
        if (pid > 0) {
          if (!wrapperAlive.getAsBoolean() || !sameWrapper(wrapperHandle, wrapperStart)) {
            break;
          }
          DarwinCloneWorkerQuiescence.Identity identity =
              DarwinCloneWorkerQuiescence.capture(true, pid, wrapperPid);
          if (!wrapperAlive.getAsBoolean() || !sameWrapper(wrapperHandle, wrapperStart)) {
            break;
          }
          return identity;
        }
      } catch (NoSuchFileException e) {
        // The wrapper may not have opened the exclusive file yet.
      }
      if (System.nanoTime() - deadline >= 0) {
        break;
      }
      try {
        Thread.sleep(10);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IOException("Interrupted waiting for wrapper PID handoff", e);
      }
    }
    throw new IOException("Wrapper did not hand off a live direct child within five seconds");
  }

  private static boolean sameWrapper(ProcessHandle wrapper, Instant start) {
    return wrapper.isAlive() && wrapper.info().startInstant().filter(start::equals).isPresent();
  }

  private static void checkParent(Path parent) throws IOException {
    if (!Files.isDirectory(parent, LinkOption.NOFOLLOW_LINKS)
        || !parent.toRealPath().equals(parent)
        || (number(Files.getAttribute(parent, "unix:mode", LinkOption.NOFOLLOW_LINKS)) & 0777)
            != 0700
        || !Files.getOwner(parent, LinkOption.NOFOLLOW_LINKS).getName().equals(
            ProcessHandle.current().info().user().orElse(""))) {
      throw new IOException("PID file parent is not a private, owned physical directory");
    }
  }

  // -1 means the wrapper has not finished writing an otherwise valid decimal prefix yet.
  private static long readPid(Path parent, Path file, Instant wrapperStart) throws IOException {
    BasicFileAttributes basic = Files.readAttributes(
        file, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
    Map<String, Object> before = attributes(file);
    if (!basic.isRegularFile() || number(before.get("nlink")) != 1
        || (number(before.get("mode")) & 0777) != 0600
        || number(before.get("uid"))
            != number(Files.getAttribute(parent, "unix:uid", LinkOption.NOFOLLOW_LINKS))
        || basic.creationTime().toInstant().plusSeconds(1).isBefore(wrapperStart)
        || basic.size() > MAX_PID_BYTES) {
      throw new IOException("Unsafe or stale wrapper PID file: " + file);
    }
    ByteBuffer bytes = ByteBuffer.allocate(MAX_PID_BYTES + 1);
    try (SeekableByteChannel channel = Files.newByteChannel(
        file, Set.of(StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS))) {
      while (bytes.hasRemaining() && channel.read(bytes) != -1) {
        // Read at most one byte beyond the largest valid PID line.
      }
    }
    Map<String, Object> after = attributes(file);
    if (bytes.position() > MAX_PID_BYTES) {
      throw new IOException("Wrapper PID file is oversized: " + file);
    }
    if (!before.equals(after)) {
      // A read can overlap the wrapper's single PID write; never accept this snapshot.
      return -1;
    }
    int length = bytes.position();
    byte[] text = bytes.array();
    if (length == 0 || (length <= MAX_PID_BYTES && text[length - 1] != '\n')) {
      for (int i = 0; i < length; i++) {
        if (text[i] < '0' || text[i] > '9') {
          throw new IOException("Malformed wrapper PID file: " + file);
        }
      }
      return -1;
    }
    long pid = 0;
    for (int i = 0; i < length - 1; i++) {
      if (text[i] < '0' || text[i] > '9') {
        throw new IOException("Malformed wrapper PID file: " + file);
      }
      pid = pid * 10 + text[i] - '0';
    }
    if (length < 2 || text[0] == '0' || pid <= 0 || pid > Integer.MAX_VALUE) {
      throw new IOException("Invalid wrapper child PID: " + file);
    }
    return pid;
  }

  private static Map<String, Object> attributes(Path file) throws IOException {
    return Files.readAttributes(file, "unix:dev,ino,uid,mode,nlink,size,ctime",
        LinkOption.NOFOLLOW_LINKS);
  }

  private static long number(Object value) {
    return ((Number) value).longValue();
  }
}
