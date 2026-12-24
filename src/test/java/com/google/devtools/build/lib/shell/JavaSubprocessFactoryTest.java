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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.shell.SubprocessBuilder.StreamAction;
import com.google.devtools.build.lib.util.OS;
import java.io.BufferedReader;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.file.Path;
import java.util.Collections;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.FutureTask;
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

  private Subprocess startUntilExit(String script) throws Exception {
    return new SubprocessBuilder(ImmutableMap.of(), JavaSubprocessFactory.INSTANCE)
        .setArgv(ImmutableList.of("/bin/sh", "-c", script))
        .setStdout(StreamAction.STREAM_UNTIL_EXIT)
        .start();
  }

  @Test
  public void streamUntilExit_childKeepsOutputOpen_ends() throws Exception {
    // The process only exits when its input is closed.
    try (Subprocess process = startUntilExit("/bin/sleep 100000 & echo $!; read x; echo last");
        BufferedReader output =
            new BufferedReader(new InputStreamReader(process.getInputStream(), UTF_8))) {
      String pid = output.readLine();
      FutureTask<String> rest = new FutureTask<>(output::readLine);
      new Thread(rest).start();
      process.getOutputStream().close();

      assertThat(rest.get()).isEqualTo("last");
      assertThat(output.readLine()).isNull();
      assertThat(ProcessHandle.of(Long.parseLong(pid)).orElseThrow().destroy()).isTrue();
    }
  }

  @Test
  public void streamUntilExit_readAfterExit_returnsAllOutput() throws Exception {
    // Fits into the buffer of a pipe, but not into that of the stream.
    String line = "x".repeat(50);
    try (Subprocess process =
        startUntilExit(
            "/bin/sleep 100000 & echo $!; i=0; while [ $i -lt 300 ]; do echo " + line
                + "; i=$((i+1)); done")) {
      process.waitFor();
      ImmutableList<String> lines =
          new String(process.getInputStream().readAllBytes(), UTF_8)
              .lines()
              .collect(toImmutableList());
      ProcessHandle.of(Long.parseLong(lines.get(0))).orElseThrow().destroy();

      assertThat(lines.subList(1, lines.size())).isEqualTo(Collections.nCopies(300, line));
    }
  }

  @Test
  public void streamUntilExit_childKeepsWriting_ends() throws Exception {
    // The child ends when it writes to the pipe after that has been closed.
    try (Subprocess process = startUntilExit("while :; do echo x; done & exit 0");
        InputStream output = process.getInputStream()) {
      output.skipNBytes(Long.MAX_VALUE);
    } catch (EOFException expected) {
      return;
    }
    throw new AssertionError("The output didn't end");
  }

  @Test
  public void streamUntilExit_withFifo_childKeepsOutputOpen_ends() throws Exception {
    // This is what the factory uses on systems without /dev/fd for all file descriptors.
    UntilExitInputStream stream = UntilExitInputStream.createWithFifo();
    Process process =
        new ProcessBuilder(
                "/bin/sh", "-c", "/bin/sleep 100000 & echo $!; read x; echo last")
            .redirectOutput(stream.getWriteEnd())
            .start();
    stream.closeWriteEnd();
    var _ = process.onExit().thenRun(stream::processExited);

    try (BufferedReader output = new BufferedReader(new InputStreamReader(stream, UTF_8))) {
      String pid = output.readLine();
      FutureTask<String> rest = new FutureTask<>(output::readLine);
      new Thread(rest).start();
      process.getOutputStream().close();

      assertThat(rest.get()).isEqualTo("last");
      assertThat(output.readLine()).isNull();
      assertThat(ProcessHandle.of(Long.parseLong(pid)).orElseThrow().destroy()).isTrue();
    }
    assertThat(stream.getWriteEnd().getParentFile().exists()).isFalse();
  }

  @Test
  public void streamUntilExit_closeWhileReading_readFails() throws Exception {
    try (UntilExitInputStream stream = UntilExitInputStream.create()) {
      FutureTask<Integer> read = new FutureTask<>(stream::read);
      new Thread(read).start();

      stream.close();

      ExecutionException e = assertThrows(ExecutionException.class, read::get);
      assertThat(e).hasCauseThat().isInstanceOf(IOException.class);
      stream.closeWriteEnd();
    }
  }

  @Test
  public void streamUntilExit_startFails_throws() throws Exception {
    SubprocessBuilder builder =
        new SubprocessBuilder(ImmutableMap.of(), JavaSubprocessFactory.INSTANCE)
            .setArgv(ImmutableList.of("/does/not/exist"))
            .setStdout(StreamAction.STREAM_UNTIL_EXIT);

    assertThrows(IOException.class, builder::start);
  }
}
