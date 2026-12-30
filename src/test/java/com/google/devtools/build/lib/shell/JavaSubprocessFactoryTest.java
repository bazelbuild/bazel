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

package com.google.devtools.build.lib.shell;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.util.OS;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordedThread;
import jdk.jfr.consumer.RecordingFile;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public class JavaSubprocessFactoryTest {

  @Rule public final TemporaryFolder tempFolder = new TemporaryFolder();

  @Test
  public void createFromVirtualThreadForksOnPlatformThread() throws Exception {
    Path recordingPath = tempFolder.newFile("process-start.jfr").toPath();
    long pid;
    try (Recording recording = new Recording();
        ExecutorService virtualExecutor = Executors.newVirtualThreadPerTaskExecutor()) {
      recording.enable("jdk.ProcessStart");
      recording.start();

      pid =
          virtualExecutor
              .submit(() -> {
                assertThat(Thread.currentThread().isVirtual()).isTrue();
                SubprocessBuilder subprocessBuilder =
                    new SubprocessBuilder(ImmutableMap.of(), JavaSubprocessFactory.INSTANCE);
                subprocessBuilder.setArgv(
                    ImmutableList.of(OS.getCurrent() == OS.DARWIN ? "/usr/bin/true" : "/bin/true"));
                try (Subprocess subprocess = subprocessBuilder.start()) {
                  subprocess.waitFor();
                  assertThat(subprocess.exitValue()).isEqualTo(0);
                  return subprocess.getProcessId();
                }
              })
              .get();

      recording.stop();
      recording.dump(recordingPath);
    }

    ImmutableList<RecordedEvent> processStartEvents =
        RecordingFile.readAllEvents(recordingPath).stream()
            .filter(e -> e.getEventType().getName().equals("jdk.ProcessStart"))
            .filter(e -> e.getLong("pid") == pid)
            .collect(toImmutableList());
    assertThat(processStartEvents).hasSize(1);

    RecordedThread recordedForkThread = processStartEvents.get(0).getThread();
    assertThat(recordedForkThread).isNotNull();
    assertThat(recordedForkThread.getJavaName()).startsWith("subprocess-fork-");
    assertThat(recordedForkThread.isVirtual()).isFalse();

    Thread forkThread =
        Thread.getAllStackTraces().keySet().stream()
            .filter(t -> t.threadId() == recordedForkThread.getJavaThreadId())
            .collect(onlyElement());
    assertThat(forkThread.isDaemon()).isTrue();
  }

  /** Starts a thread that waits for the start in progress. Returns once it is blocked or done. */
  private static Thread startWaiter(StartInProgress startInProgress) throws Exception {
    Thread waiter =
        new Thread(
            () -> {
              try {
                startInProgress.await();
              } catch (InterruptedException e) {
                throw new IllegalStateException(e);
              }
            });
    waiter.start();
    while (waiter.getState() != Thread.State.WAITING
        && waiter.getState() != Thread.State.TERMINATED) {
      Thread.sleep(1);
    }
    return waiter;
  }

  @Test
  public void startInProgress_awaitBlocksUntilStartEnds_ignoresQueuedStart() throws Exception {
    StartInProgress startInProgress = new StartInProgress();
    CountDownLatch begun = new CountDownLatch(1);
    CountDownLatch released = new CountDownLatch(1);
    CountDownLatch queuedBegun = new CountDownLatch(1);
    CountDownLatch queuedReleased = new CountDownLatch(1);
    try (ExecutorService forkThread = Executors.newSingleThreadExecutor()) {
      Future<?> failingStart =
          forkThread.submit(
              () ->
                  startInProgress.run(
                      () -> {
                        begun.countDown();
                        released.await();
                        throw new IOException("cannot start");
                      }));
      Future<?> unused =
          forkThread.submit(
              () ->
                  startInProgress.run(
                      () -> {
                        queuedBegun.countDown();
                        queuedReleased.await();
                        return null;
                      }));
      begun.await();
      Thread waiter = startWaiter(startInProgress);
      Thread.State stateDuringStart = waiter.getState();

      released.countDown();
      queuedBegun.await();
      waiter.join(TimeUnit.SECONDS.toMillis(30));
      boolean waiterEnded = !waiter.isAlive();
      // Release everything before the assertions, as closing the executor waits for the starts.
      queuedReleased.countDown();

      assertThat(stateDuringStart).isEqualTo(Thread.State.WAITING);
      assertThat(waiterEnded).isTrue();
      assertThrows(ExecutionException.class, failingStart::get);
    }
  }

  /** Has a running shell execute new files. Returns how often that failed. */
  private static int countFailuresInRunningShell(Path dir, int files) throws Exception {
    // A file that takes longer to write is more likely to be open during a fork.
    byte[] script = ("#!/bin/sh\nexit 0\n" + "#".repeat(64 * 1024)).getBytes(UTF_8);
    int failures = 0;
    try (Subprocess shell =
        new SubprocessBuilder(ImmutableMap.of(), JavaSubprocessFactory.INSTANCE)
            .setArgv(
                ImmutableList.of(
                    "/bin/sh", "-c", "while read f; do \"$f\" 2>/dev/null; echo $?; done"))
            .start()) {
      BufferedReader exitCodes =
          new BufferedReader(new InputStreamReader(shell.getInputStream(), UTF_8));
      for (int i = 0; i < files; i++) {
        Path file = dir.resolve("tool" + i);
        Files.write(file, script);
        Files.setPosixFilePermissions(file, PosixFilePermissions.fromString("rwx------"));
        JavaSubprocessFactory.INSTANCE.awaitStartInProgress();
        shell.getOutputStream().write((file + "\n").getBytes(UTF_8));
        shell.getOutputStream().flush();
        if (!exitCodes.readLine().equals("0")) {
          failures++;
        }
      }
    }
    return failures;
  }

  @Test
  public void awaitStartInProgress_runningProcessCanExecuteNewFiles() throws Exception {
    // macOS doesn't fail with ETXTBSY.
    assumeTrue(OS.getCurrent() != OS.DARWIN);
    AtomicBoolean done = new AtomicBoolean();
    try (ExecutorService executor = Executors.newCachedThreadPool()) {
      List<Future<Integer>> failures = new ArrayList<>();
      try {
        for (int i = 0; i < 4; i++) {
          var _ =
              executor.submit(
                  () -> {
                    while (!done.get()) {
                      try (Subprocess process =
                          new SubprocessBuilder(ImmutableMap.of(), JavaSubprocessFactory.INSTANCE)
                              .setArgv(ImmutableList.of("/bin/true"))
                              .start()) {
                        process.waitFor();
                      }
                    }
                    return null;
                  });
          Path dir = tempFolder.newFolder().toPath();
          failures.add(executor.submit(() -> countFailuresInRunningShell(dir, 750)));
        }
        int totalFailures = 0;
        for (Future<Integer> failure : failures) {
          totalFailures += failure.get();
        }
        assertThat(totalFailures).isEqualTo(0);
      } finally {
        done.set(true);
      }
    }
  }
}
