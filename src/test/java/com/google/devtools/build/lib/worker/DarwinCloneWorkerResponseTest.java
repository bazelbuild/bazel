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

package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.hash.HashCode;
import com.google.devtools.build.lib.actions.ExecutionRequirements.WorkerProtocolFormat;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import com.google.devtools.build.lib.worker.WorkerTestUtils.FakeSubprocess;
import com.google.devtools.build.lib.worker.WorkerTestUtils.TestWorker;
import com.google.devtools.common.options.Options;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** The clone-private reader is reserved; these tests do not enable worker routing. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerResponseTest {
  private final FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);

  private TestWorker worker(InputStream stdout) throws Exception {
    return worker(new FakeSubprocess(stdout));
  }

  private TestWorker worker(FakeSubprocess subprocess) throws Exception {
    WorkerKey key =
        new WorkerKey(
                ImmutableList.of("/bin/true"),
                ImmutableMap.of(),
                fs.getPath("/execroot"),
                "CloneTest",
                HashCode.fromInt(0),
                ImmutableSortedMap.of(),
                /* sandboxed= */ true,
                /* useInMemoryTracking= */ false,
                /* multiplex= */ false,
                /* cancellable= */ false,
                WorkerProtocolFormat.PROTO)
            .forClonePrivateTarget(Label.parseCanonical("//:target"), "configured-cohort");
    TestWorker worker =
        new TestWorker(
            key,
            1,
            fs.getPath("/workdir"),
            fs.getPath("/worker.log"),
            subprocess,
            Options.getDefaults(WorkerOptions.class));
    worker.prepareExecution(null, null, null, ImmutableMap.of());
    return worker;
  }

  private static final class RealPipeSubprocess extends FakeSubprocess {
    private final Process process;

    RealPipeSubprocess(Process process, CountDownLatch readStarted) throws IOException {
      super(
          new FilterInputStream(process.getInputStream()) {
            @Override
            public int read() throws IOException {
              readStarted.countDown();
              return super.read();
            }

            @Override
            public int read(byte[] bytes, int offset, int length) throws IOException {
              readStarted.countDown();
              return super.read(bytes, offset, length);
            }
          });
      this.process = process;
    }

    @Override
    public boolean destroy() {
      process.destroy();
      return true;
    }

    @Override
    public OutputStream getOutputStream() {
      return process.getOutputStream();
    }

    @Override
    public void close() {
      process.destroyForcibly();
    }

    @Override
    public boolean isAlive() {
      return process.isAlive();
    }

    @Override
    public long getProcessId() {
      return process.pid();
    }
  }

  private static Process startShell(String command) throws IOException {
    assumeTrue(
        "requires a POSIX /bin/sh", File.separatorChar == '/' && new File("/bin/sh").canExecute());
    return new ProcessBuilder("/bin/sh", "-c", command).start();
  }

  @Test
  public void readsBoundedReplyWithoutWaitingForAvailable() throws Exception {
    ByteArrayOutputStream framed = new ByteArrayOutputStream();
    WorkResponse.newBuilder().setExitCode(0).build().writeDelimitedTo(framed);
    InputStream stdout =
        new ByteArrayInputStream(framed.toByteArray()) {
          @Override
          public synchronized int available() {
            return 0;
          }
        };
    TestWorker worker = worker(stdout);
    var reader = Executors.newVirtualThreadPerTaskExecutor();
    try {
      assertThat(reader.submit(() -> worker.getResponse(0)).get(2, TimeUnit.SECONDS))
          .isEqualTo(WorkResponse.newBuilder().setExitCode(0).build());
    } finally {
      worker.destroy();
      reader.shutdownNow();
    }
  }

  @Test
  public void rejectsStaleOrUnsolicitedReplyBeforePublishingItsBytes() throws Exception {
    ByteArrayOutputStream framed = new ByteArrayOutputStream();
    WorkResponse.newBuilder()
        .setRequestId(7)
        .setInlineOutput(com.google.protobuf.ByteString.copyFromUtf8("stale"))
        .build()
        .writeDelimitedTo(framed);
    FakeSubprocess subprocess = new FakeSubprocess(new ByteArrayInputStream(framed.toByteArray()));
    TestWorker worker = worker(subprocess);
    try {
      IOException failure = assertThrows(IOException.class, () -> worker.getResponse(8));
      assertThat(failure).hasMessageThat().contains("unexpected response for request 8");
      assertThat(subprocess.isAlive()).isFalse();
    } finally {
      worker.destroy();
    }
  }

  @Test
  public void rejectsCancelledReplyBeforePublishingItsBytes() throws Exception {
    ByteArrayOutputStream framed = new ByteArrayOutputStream();
    WorkResponse.newBuilder().setRequestId(9).setWasCancelled(true).build().writeDelimitedTo(framed);
    FakeSubprocess subprocess = new FakeSubprocess(new ByteArrayInputStream(framed.toByteArray()));
    TestWorker worker = worker(subprocess);
    try {
      assertThrows(IOException.class, () -> worker.getResponse(9));
      assertThat(subprocess.isAlive()).isFalse();
    } finally {
      worker.destroy();
    }
  }

  @Test
  public void blockedReplyDoesNotPreventWorkerTeardown() throws Exception {
    CountDownLatch entered = new CountDownLatch(1);
    CountDownLatch closed = new CountDownLatch(1);
    InputStream stdout =
        new InputStream() {
          @Override
          public int read() throws IOException {
            entered.countDown();
            try {
              closed.await();
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
              throw new InterruptedIOException("Interrupted blocked worker read");
            }
            return -1;
          }

          @Override
          public void close() {
            closed.countDown();
          }
        };
    TestWorker worker = worker(stdout);
    var executor = Executors.newVirtualThreadPerTaskExecutor();
    try {
      var reply = executor.submit(() -> worker.getResponse(0));
      assertThat(entered.await(2, TimeUnit.SECONDS)).isTrue();
      executor.submit(worker::destroy).get(2, TimeUnit.SECONDS);
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> reply.get(2, TimeUnit.SECONDS));
      assertThat(failure).hasCauseThat().isInstanceOf(IOException.class);
    } finally {
      closed.countDown();
      worker.destroy();
      executor.shutdownNow();
    }
  }

  @Test
  public void interruptingRealPipeReadTerminatesWorker() throws Exception {
    Process process = startShell("trap '' TERM; exec sleep 30");
    CountDownLatch readStarted = new CountDownLatch(1);
    TestWorker worker = worker(new RealPipeSubprocess(process, readStarted));
    var executor = Executors.newSingleThreadExecutor();
    CountDownLatch started = new CountDownLatch(1);
    AtomicReference<Thread> readerThread = new AtomicReference<>();
    try {
      var reply =
          executor.submit(
              () -> {
                readerThread.set(Thread.currentThread());
                started.countDown();
                return worker.getResponse(0);
              });
      assertThat(started.await(2, TimeUnit.SECONDS)).isTrue();
      assertThat(readStarted.await(2, TimeUnit.SECONDS)).isTrue();
      readerThread.get().interrupt();
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> reply.get(2, TimeUnit.SECONDS));
      assertThat(failure).hasCauseThat().isInstanceOf(InterruptedException.class);
      assertThat(process.isAlive()).isFalse();
    } finally {
      process.destroyForcibly();
      worker.destroy();
      executor.shutdownNow();
    }
  }

  @Test
  public void interruptingBlockedRealPipeWriteTerminatesWorker() throws Exception {
    Process process = startShell("trap '' TERM; exec sleep 30");
    TestWorker worker = worker(new RealPipeSubprocess(process, new CountDownLatch(1)));
    var executor = Executors.newSingleThreadExecutor();
    CountDownLatch started = new CountDownLatch(1);
    AtomicReference<Thread> writerThread = new AtomicReference<>();
    try {
      var write =
          executor.submit(
              () -> {
                writerThread.set(Thread.currentThread());
                started.countDown();
                worker.putRequest(
                    WorkRequest.newBuilder().addArguments("x".repeat(8 * 1024 * 1024)).build());
                return null;
              });
      assertThat(started.await(2, TimeUnit.SECONDS)).isTrue();
      Thread.sleep(100);
      assertThat(write.isDone()).isFalse();
      writerThread.get().interrupt();
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> write.get(5, TimeUnit.SECONDS));
      assertThat(failure).hasCauseThat().isInstanceOf(InterruptedIOException.class);
      assertThat(process.isAlive()).isFalse();
    } finally {
      process.destroyForcibly();
      worker.destroy();
      executor.shutdownNow();
    }
  }

  @Test
  public void rejectsResponseFromExitedWorker() throws Exception {
    ByteArrayOutputStream framed = new ByteArrayOutputStream();
    WorkResponse.newBuilder().setExitCode(0).build().writeDelimitedTo(framed);
    FakeSubprocess exited =
        new FakeSubprocess(new ByteArrayInputStream(framed.toByteArray())) {
          @Override
          public boolean isAlive() {
            return false;
          }
        };
    TestWorker worker = worker(exited);
    try {
      IOException failure = assertThrows(IOException.class, () -> worker.getResponse(0));
      assertThat(failure).hasMessageThat().contains("Worker exited before its response");
    } finally {
      worker.destroy();
    }
  }

  @Test
  public void exitedWorkerWithInheritedStdoutDoesNotHoldResponseRead() throws Exception {
    Process process = startShell("read start; sleep 3 & exit 0");
    CountDownLatch readStarted = new CountDownLatch(1);
    TestWorker worker = worker(new RealPipeSubprocess(process, readStarted));
    var executor = Executors.newSingleThreadExecutor();
    try {
      var reply = executor.submit(() -> worker.getResponse(0));
      assertThat(readStarted.await(2, TimeUnit.SECONDS)).isTrue();
      process.getOutputStream().write('\n');
      process.getOutputStream().flush();
      assertThat(process.waitFor(2, TimeUnit.SECONDS)).isTrue();
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> reply.get(2, TimeUnit.SECONDS));
      assertThat(failure).hasCauseThat().isInstanceOf(IOException.class);
      assertThat(failure.getCause()).hasMessageThat().contains("stdout is still open");
      assertThat(executor.submit(worker::getRecordingStreamMessage).get(2, TimeUnit.SECONDS))
          .isEmpty();
    } finally {
      process.destroyForcibly();
      worker.destroy();
      executor.shutdownNow();
    }
  }

  @Test
  public void responseArrivingAfterDestroyIsRejected() throws Exception {
    ByteArrayOutputStream framed = new ByteArrayOutputStream();
    WorkResponse.newBuilder().setExitCode(0).build().writeDelimitedTo(framed);
    CountDownLatch entered = new CountDownLatch(1);
    CountDownLatch closed = new CountDownLatch(1);
    InputStream stdout =
        new InputStream() {
          final ByteArrayInputStream response = new ByteArrayInputStream(framed.toByteArray());

          @Override
          public int read() throws IOException {
            entered.countDown();
            try {
              closed.await();
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
              throw new InterruptedIOException("Interrupted blocked worker read");
            }
            return response.read();
          }

          @Override
          public void close() {
            closed.countDown();
          }
        };
    TestWorker worker = worker(stdout);
    var executor = Executors.newVirtualThreadPerTaskExecutor();
    try {
      var reply = executor.submit(() -> worker.getResponse(0));
      assertThat(entered.await(2, TimeUnit.SECONDS)).isTrue();
      worker.destroy();
      ExecutionException failure =
          assertThrows(ExecutionException.class, () -> reply.get(2, TimeUnit.SECONDS));
      assertThat(failure).hasCauseThat().isInstanceOf(IOException.class);
    } finally {
      closed.countDown();
      worker.destroy();
      executor.shutdownNow();
    }
  }
}
