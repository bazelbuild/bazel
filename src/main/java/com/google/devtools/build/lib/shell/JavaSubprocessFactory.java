// Copyright 2016 The Bazel Authors. All rights reserved.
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

import com.google.common.base.Preconditions;
import com.google.common.base.Throwables;
import com.google.common.collect.Lists;
import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.shell.SubprocessBuilder.StreamAction;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import java.io.BufferedInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.ProcessBuilder.Redirect;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/** A subprocess factory that uses {@link java.lang.ProcessBuilder}. */
public class JavaSubprocessFactory implements SubprocessFactory {

  /** A subprocess backed by a {@link java.lang.Process}. */
  private static class JavaSubprocess implements Subprocess {
    private final Process process;
    private final InputStream stdout;
    private final long deadlineMillis;
    private final AtomicBoolean deadlineExceeded = new AtomicBoolean();

    private JavaSubprocess(Process process, InputStream stdout, long deadlineMillis) {
      this.process = process;
      this.stdout = stdout;
      this.deadlineMillis = deadlineMillis;
    }

    @Override
    public boolean destroy() {
      process.destroy();
      return true;
    }

    @Override
    public int exitValue() {
      return process.exitValue();
    }

    @Override
    public boolean finished() {
      if (deadlineMillis > 0
          && System.currentTimeMillis() > deadlineMillis
          && deadlineExceeded.compareAndSet(false, true)) {
        // We use compareAndSet here to avoid calling destroy multiple times. Note that destroy
        // returns immediately, and we don't want to wait in this method.
        process.destroy();
      }
      // this seems to be the only non-blocking call for checking liveness
      return !process.isAlive();
    }

    @Override
    public boolean isAlive() {
      return process.isAlive();
    }

    @Override
    public boolean timedout() {
      return deadlineExceeded.get();
    }

    @Override
    public void waitFor() throws InterruptedException {
      var waitTimeMillis =
          (deadlineMillis > 0) ? deadlineMillis - System.currentTimeMillis() : Long.MAX_VALUE;
      var exitedInTime = process.waitFor(waitTimeMillis, TimeUnit.MILLISECONDS);
      if (!exitedInTime && deadlineExceeded.compareAndSet(false, true)) {
        process.destroy();
        // The destroy call returns immediately, so we still need to wait for the actual exit. The
        // sole caller assumes that waitFor only exits when the process is gone (or throws).
        process.waitFor();
      }
    }

    @Override
    public OutputStream getOutputStream() {
      return process.getOutputStream();
    }

    @Override
    public InputStream getErrorStream() {
      return process.getErrorStream();
    }

    @Override
    public InputStream getInputStream() {
      return stdout;
    }

    @Override
    public void close() {
      process.destroyForcibly();
    }

    @Override
    public long getProcessId() {
      return process.pid();
    }
  }

  // Subprocesses fork from platform threads. See the doc comment on startOnPlatformThread for more
  // details.
  private static final ThreadFactory FORK_THREAD_FACTORY =
      Thread.ofPlatform().daemon().name("subprocess-fork-", 0).factory();

  // Linux does not provide a safe API for a multi-threaded program to fork a subprocess.
  // Consider the case where two threads both write an executable file and then try to execute
  // it. It can happen that the first thread writes its executable file, with the file
  // descriptor still being open when the second thread forks, with the fork inheriting a copy
  // of the file descriptor. Then the first thread closes the original file descriptor, and
  // proceeds to execute the file. At that point Linux sees an open file descriptor to the file
  // and returns ETXTBSY (Text file busy) as an error. This race is inherent in the fork / exec
  // duality, with fork always inheriting a copy of the file descriptor table; if there was a
  // way to fork without copying the entire file descriptor table (e.g., only copy specific
  // entries), we could avoid this race.
  //
  // I was able to reproduce this problem reliably by running significantly more threads than
  // there are CPU cores on my workstation - the more threads the more likely it happens.
  //
  // As a workaround, we fork from a single thread.
  //
  // Most other Unixes also return ETXTBSY when executing a file that is open for writing, but macOS
  // doesn't.
  private static final ExecutorService FORK_EXECUTOR =
      switch (OS.getCurrent()) {
        case LINUX, FREEBSD, OPENBSD, UNKNOWN ->
            Executors.newSingleThreadExecutor(FORK_THREAD_FACTORY);
        case DARWIN -> Executors.newCachedThreadPool(FORK_THREAD_FACTORY);
        // Windows uses WindowsSubprocessFactory instead.
        case WINDOWS -> null;
      };

  public static final JavaSubprocessFactory INSTANCE = new JavaSubprocessFactory();

  private JavaSubprocessFactory() {}

  private Process start(ProcessBuilder builder) throws IOException {
    try {
      return startOnPlatformThread(builder);
    } catch (IOException e) {
      if (e.getMessage().contains("Failed to exec spawn helper")) {
        // Detect permanent failures due to an upgrade of the underlying JDK version,
        // see https://bugs.openjdk.org/browse/JDK-8325621.
        throw new IllegalStateException(
            "Subprocess creation has failed, the current JDK version is newer than the version"
                + " used at startup. Re-rerunning the blaze invocation should succeed.",
            e);
      }
      // The message contains the command line and working directory as platform strings.
      throw new IOException(StringEncoding.platformToInternal(e.getMessage()), e);
    }
  }

  /**
   * Starts a subprocess by forking from a platform thread, which avoids pinning the carrier thread
   * when using virtual threads. On Linux, the platform thread is also long-lived, which prevents
   * the parent thread from being killed.
   *
   * <p>A virtual thread forks from its carrier thread. The carrier thread is detached while the
   * virtual thread waits for the forked process to complete. If there isn't other work for the
   * carrier thread to do, then it is idle and can be killed due to inactivity. The parent carrier
   * thread being killed causes the linux-sandbox to die because it self destructs when its parent
   * dies.
   *
   * <p>The default virtual thread scheduler uses a {@link java.util.concurrent.ForkJoinPool} for
   * its carrier threads with an idle TTL of 30 seconds. Without a long-lived platform thread as the
   * parent, builds can fail unexpectedly when actions take longer than 30 seconds.
   */
  private Process startOnPlatformThread(ProcessBuilder builder) throws IOException {
    var started = new CountDownLatch(1);
    Future<Process> future =
        FORK_EXECUTOR.submit(() -> {
          started.countDown();
          return builder.start();
        });
    try (var _ = Profiler.instance().profile("wait for subprocess fork thread")) {
      Uninterruptibles.awaitUninterruptibly(started);
    }
    try {
      return Uninterruptibles.getUninterruptibly(future);
    } catch (ExecutionException e) {
      Throwables.throwIfInstanceOf(e.getCause(), IOException.class);
      Throwables.throwIfUnchecked(e.getCause());
      throw new IllegalStateException("Unexpected error starting subprocess", e.getCause());
    }
  }

  @Override
  public Subprocess create(SubprocessBuilder params) throws IOException {
    Preconditions.checkState(
        OS.getCurrent() != OS.WINDOWS,
        "attempting to use non-Windows subprocess factory on Windows - did you forget to call"
            + " WindowsSubprocessFactory.maybeInstallWindowsSubprocessFactory?");
    ProcessBuilder builder = new ProcessBuilder();
    builder.command(Lists.transform(params.getArgv(), StringEncoding::internalToPlatform));
    builder.environment().clear();
    (params.getEnv() != null ? params.getEnv() : params.getClientEnv())
        .forEach((key, value) ->
            builder
                .environment()
                .put(
                    StringEncoding.internalToPlatform(key),
                    StringEncoding.internalToPlatform(value)));

    builder.redirectOutput(getRedirect(params.getStdout(), params.getStdoutFile()));
    builder.redirectError(getRedirect(params.getStderr(), params.getStderrFile()));
    builder.redirectErrorStream(params.redirectErrorStream());
    builder.directory(params.getWorkingDirectory());

    UntilExitInputStream stdoutUntilExit =
        params.getStdout() == StreamAction.STREAM_UNTIL_EXIT ? UntilExitInputStream.create() : null;
    if (stdoutUntilExit != null) {
      builder.redirectOutput(stdoutUntilExit.getWriteEnd());
    }
    Process process;
    try {
      process = start(builder);
    } catch (Throwable t) {
      if (stdoutUntilExit != null) {
        stdoutUntilExit.closeWriteEnd();
        stdoutUntilExit.close();
      }
      throw t;
    }
    if (stdoutUntilExit != null) {
      stdoutUntilExit.closeWriteEnd();
      var _ = process.onExit().thenRun(stdoutUntilExit::processExited);
    }

    // Compute the deadline after starting the process so that time spent waiting for a fork thread
    // doesn't count towards the timeout.
    long deadlineMillis =
        params.getTimeoutMillis() > 0
            ? Math.addExact(System.currentTimeMillis(), params.getTimeoutMillis())
            : 0;
    return new JavaSubprocess(
        process,
        stdoutUntilExit != null
            ? new BufferedInputStream(stdoutUntilExit)
            : process.getInputStream(),
        deadlineMillis);
  }

  /**
   * Returns a {@link java.lang.ProcessBuilder.Redirect} appropriate for the parameters. If a file
   * redirected to exists, deletes the file before redirecting to it.
   */
  private Redirect getRedirect(StreamAction action, File file) {
    return switch (action) {
      case DISCARD -> Redirect.to(new File("/dev/null"));
      case REDIRECT -> {
        // We need to use Redirect.appendTo() here, because on older Linux kernels writes are
        // otherwise not atomic and might result in lost log messages:
        // https://lkml.org/lkml/2014/3/3/308
        if (file.exists()) {
          file.delete();
        }
        yield Redirect.appendTo(file);
      }
      case STREAM, STREAM_UNTIL_EXIT -> Redirect.PIPE;
    };
  }
}
