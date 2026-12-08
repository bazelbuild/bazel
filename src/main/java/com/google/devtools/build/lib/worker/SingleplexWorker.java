// Copyright 2015 The Bazel Authors. All rights reserved.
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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroupFactory;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import java.io.File;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.locks.LockSupport;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/**
 * Interface to a worker process running as a single child process.
 *
 * <p>A worker process must follow this protocol to be usable via this class: The worker process is
 * spawned on demand. The worker process is free to exit whenever necessary, as new instances will
 * be relaunched automatically. Communication happens via the WorkerProtocol protobuf, sent to and
 * received from the worker process via stdin / stdout.
 *
 * <p>Other code in Blaze can talk to the worker process via input / output streams provided by this
 * class.
 */
class SingleplexWorker extends Worker {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  private static final long RESPONSE_POLL_MILLIS = 25;
  private static final long EXITED_RESPONSE_GRACE_MILLIS = 200;
  private static final long CLONE_PRIVATE_TERMINATION_MILLIS = 2000;

  /** The execution root of the worker. */
  protected final Path workDir;

  /**
   * Stream for recording the WorkResponse as it's read, so that it can be printed in the case of
   * parsing failures.
   */
  @Nullable private RecordingInputStream recordingInputStream;

  /** The implementation of the worker protocol (JSON or Proto). */
  @GuardedBy("this")
  @Nullable
  private WorkerProtocolImpl workerProtocol;

  private Subprocess process;

  @Nullable private volatile Thread clonePrivateResponseReader;

  /** True if we deliberately destroyed this process. */
  private boolean wasDestroyed;

  /**
   * Shutdown hook to make sure we wait for the process to finish on JVM shutdown, to avoid creating
   * zombie processes. Unfortunately, shutdown hooks are not guaranteed to be called, but this is
   * the best we can do. This must be set when a process is created.
   */
  protected Thread shutdownHook;

  protected WorkerOptions options;
  protected final VirtualCgroupFactory cgroupFactory;

  SingleplexWorker(
      WorkerKey workerKey,
      int workerId,
      final Path workDir,
      Path logFile,
      WorkerOptions options,
      @Nullable VirtualCgroupFactory cgroupFactory) {
    super(workerKey, workerId, logFile, new WorkerProcessStatus());
    this.workDir = workDir;
    this.options = options;
    this.cgroupFactory = cgroupFactory;
  }

  protected Subprocess createProcess(ImmutableMap<String, String> clientEnv)
      throws IOException, UserExecException {
    ImmutableList<String> args = makeExecPathAbsolute(workerKey.getArgs());
    Subprocess process = createProcessBuilder(args, clientEnv).start();
    if (cgroupFactory != null) {
      cgroup = cgroupFactory.create(workerId, ImmutableMap.of());
    }
    if (cgroup != null && cgroup.exists()) {
      cgroup.addProcess(process.getProcessId());
    }
    return process;
  }

  protected SubprocessBuilder createProcessBuilder(
      ImmutableList<String> argv, ImmutableMap<String, String> clientEnv) {
    SubprocessBuilder processBuilder = new SubprocessBuilder(clientEnv);
    processBuilder.setArgv(argv);
    processBuilder.setWorkingDirectory(workDir.getPathFile());
    processBuilder.setStderr(logFile.getPathFile());
    processBuilder.setEnv(workerKey.getEnv());
    return processBuilder;
  }

  @Override
  public boolean isSandboxed() {
    return false;
  }

  @Override
  public void prepareExecution(
      SandboxInputs inputFiles,
      SandboxOutputs outputs,
      Set<PathFragment> workerFiles,
      ImmutableMap<String, String> clientEnv)
      throws IOException, InterruptedException, UserExecException {
    if (process == null) {
      addShutdownHook();
      process = createProcess(clientEnv);
      logger.atInfo().log(
          "Created worker process %s for worker id %d", process.getProcessId(), workerId);
      status.maybeUpdateStatus(WorkerProcessStatus.Status.ALIVE);
      recordingInputStream = new RecordingInputStream(process.getInputStream());
    }
    synchronized (this) {
      if (workerProtocol == null) {
        workerProtocol =
            switch (workerKey.getProtocolFormat()) {
              case JSON -> new JsonWorkerProtocol(process.getOutputStream(), recordingInputStream);
              case PROTO ->
                  workerKey.isClonePrivate()
                      ? ProtoWorkerProtocol.forClonePrivateWithMaxResponseBytes(
                          process.getOutputStream(), recordingInputStream, 1024 * 1024 + 65536)
                      : new ProtoWorkerProtocol(process.getOutputStream(), recordingInputStream);
            };
      }
    }
  }

  void addShutdownHook() {
    this.shutdownHook =
        new Thread(
            () -> {
              this.shutdownHook = null;
              this.destroy();
            });
    Runtime.getRuntime().addShutdownHook(shutdownHook);
  }

  /**
   * Makes sure that the executable (first element of argument list) is an absolute path. Necessary
   * on Windows (https://github.com/bazelbuild/bazel/commit/8efc3ef0)
   */
  protected ImmutableList<String> makeExecPathAbsolute(ImmutableList<String> args) {
    File executable = new File(args.get(0));
    if (!executable.isAbsolute() && executable.getParent() != null) {
      return ImmutableList.<String>builderWithExpectedSize(args.size())
          .add(new File(workDir.getPathFile(), args.get(0)).getAbsolutePath())
          .addAll(args.subList(1, args.size()))
          .build();
    } else {
      return args;
    }
  }

  @Override
  void putRequest(WorkRequest request) throws IOException {
    if (!workerKey.isClonePrivate()) {
      synchronized (this) {
        if (workerProtocol == null) {
          throw new IOException("Worker has been destroyed.");
        }
        workerProtocol.putRequest(request);
      }
      return;
    }
    putClonePrivateRequest(request);
  }

  private void putClonePrivateRequest(WorkRequest request) throws IOException {
    WorkerProtocolImpl protocol;
    synchronized (this) {
      if (workerProtocol == null) {
        throw new IOException("Worker has been destroyed.");
      }
      protocol = workerProtocol;
    }
    FutureTask<Void> write =
        new FutureTask<>(
            () -> {
              protocol.putRequest(request);
              return null;
            });
    Thread writer = new Thread(write, "ClonePrivateWorkerRequest-" + workerId);
    writer.setDaemon(true);
    writer.start();
    boolean completed = false;
    long exitedAt = 0;
    try {
      while (true) {
        synchronized (this) {
          if (workerProtocol != protocol) {
            throw new IOException("Worker has been destroyed.");
          }
        }
        try {
          write.get(RESPONSE_POLL_MILLIS, TimeUnit.MILLISECONDS);
          synchronized (this) {
            if (workerProtocol != protocol || !process.isAlive()) {
              throw new IOException("Worker exited while writing a request");
            }
            completed = true;
            return;
          }
        } catch (TimeoutException e) {
          if (!process.isAlive()) {
            if (exitedAt == 0) {
              exitedAt = System.nanoTime();
            } else if (System.nanoTime() - exitedAt
                >= TimeUnit.MILLISECONDS.toNanos(EXITED_RESPONSE_GRACE_MILLIS)) {
              throw new IOException("Worker exited with an incomplete request write");
            }
          }
        } catch (ExecutionException e) {
          if (e.getCause() instanceof IOException io) {
            throw io;
          }
          throw new IOException("Could not write worker request", e.getCause());
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          throw new InterruptedIOException("Interrupted while writing worker request");
        }
      }
    } finally {
      if (!completed) {
        write.cancel(true);
        destroy();
      }
    }
  }

  @Override
  WorkResponse getResponse(int requestId) throws IOException, InterruptedException {
    recordingInputStream.startRecording(4096);
    if (workerKey.isClonePrivate()) {
      WorkResponse response = getClonePrivateResponse();
      if (response == null || response.getRequestId() != requestId || response.getWasCancelled()) {
        destroy();
        throw new IOException("Clone-private worker returned an unexpected response for request "
            + requestId);
      }
      return response;
    }
    while (recordingInputStream.available() == 0) {
      Thread.sleep(10);
      if (!process.isAlive()) {
        break;
      }
    }
    // We only want to synchronize on the getResponse() call, and not in the loop above to avoid
    // locking this worker.
    synchronized (this) {
      if (workerProtocol == null) {
        throw new IOException("Worker has been destroyed.");
      }
      return workerProtocol.getResponse();
    }
  }

  private WorkResponse getClonePrivateResponse() throws IOException, InterruptedException {
    WorkerProtocolImpl protocol;
    synchronized (this) {
      if (workerProtocol == null) {
        throw new IOException("Worker has been destroyed.");
      }
      protocol = workerProtocol;
    }
    if (Thread.interrupted()) {
      destroy();
      throw new InterruptedException("Interrupted before reading worker response");
    }

    // A pipe read is not reliably interruptible, and EOF may never arrive if a descendant
    // inherited stdout. Keep the caller free to invalidate the worker in either case.
    FutureTask<WorkResponse> read = new FutureTask<>(protocol::getResponse);
    Thread reader = new Thread(read, "ClonePrivateWorkerResponse-" + workerId);
    reader.setDaemon(true);
    clonePrivateResponseReader = reader;
    reader.start();
    boolean completed = false;
    long exitedAt = 0;
    try {
      while (true) {
        synchronized (this) {
          if (workerProtocol != protocol) {
            throw new IOException("Worker has been destroyed.");
          }
        }
        try {
          WorkResponse response = read.get(RESPONSE_POLL_MILLIS, TimeUnit.MILLISECONDS);
          synchronized (this) {
            if (workerProtocol != protocol || !process.isAlive()) {
              throw new IOException("Worker exited before its response was accepted");
            }
            if (Thread.interrupted()) {
              throw new InterruptedException("Interrupted while reading worker response");
            }
            completed = true;
            return response;
          }
        } catch (TimeoutException e) {
          if (!process.isAlive()) {
            if (exitedAt == 0) {
              exitedAt = System.nanoTime();
            } else if (System.nanoTime() - exitedAt
                >= TimeUnit.MILLISECONDS.toNanos(EXITED_RESPONSE_GRACE_MILLIS)) {
              throw new IOException(
                  "Worker exited without a complete response; stdout is still open");
            }
          }
        } catch (ExecutionException e) {
          if (e.getCause() instanceof IOException io) {
            throw io;
          }
          if (e.getCause() instanceof RuntimeException runtime) {
            throw runtime;
          }
          throw new IOException("Could not read worker response", e.getCause());
        }
      }
    } finally {
      if (!completed) {
        read.cancel(true);
        destroy();
      }
    }
  }

  @Override
  synchronized void destroy() {
    if (workerProtocol != null) {
      try {
        workerProtocol.close();
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Caught IOException while closing worker protocol.");
      }
      workerProtocol = null;
    }
    if (shutdownHook != null) {
      try {
        Runtime.getRuntime().removeShutdownHook(shutdownHook);
      } catch (IllegalStateException e) {
        // Can only happen if we're already in shutdown, in which case we don't care.
      }
    }
    if (process != null) {
      if (workerKey.isClonePrivate()) {
        if (!wasDestroyed) {
          wasDestroyed = true;
          // JavaSubprocess termination closes its pipes and can block behind a concurrent write.
          // Never do that on the caller, which must remain able to fail closed on the deadline.
          Thread closer =
              new Thread(
                  () -> {
                    try {
                      process.close();
                      if (process.isAlive()) {
                        process.destroy();
                      }
                      recordingInputStream.close();
                    } catch (IOException e) {
                      logger.atWarning().withCause(e).log("Could not close clone-private streams.");
                    }
                  },
                  "ClonePrivateWorkerClose-" + workerId);
          closer.setDaemon(true);
          closer.start();
        }
        long deadline =
            System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(CLONE_PRIVATE_TERMINATION_MILLIS);
        boolean interrupted = Thread.interrupted();
        try {
          while (process.isAlive() && System.nanoTime() - deadline < 0) {
            LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(RESPONSE_POLL_MILLIS));
            interrupted |= Thread.interrupted();
          }
        } finally {
          if (interrupted) {
            Thread.currentThread().interrupt();
          }
        }
        if (process.isAlive()) {
          // Do not let a sandboxed subclass remove a tree while its worker can still write it.
          throw new IllegalStateException(
              "Clone-private worker did not terminate: " + process.getProcessId());
        }
      } else {
        wasDestroyed = true;
        process.destroyAndWait();
      }
    }
    if (cgroupFactory != null) {
      cgroupFactory.remove(workerId);
    }
    status.setKilled();
  }

  /** Returns true if this process is dead but we didn't deliberately kill it. */
  @Override
  boolean diedUnexpectedly() {
    return process != null && !wasDestroyed && !process.isAlive();
  }

  @Override
  public Optional<Integer> getExitValue() {
    return process != null && !process.isAlive()
        ? Optional.of(process.exitValue())
        : Optional.empty();
  }

  @Override
  String getRecordingStreamMessage() {
    if (workerKey.isClonePrivate()) {
      // The read may still be blocked in the daemon thread after cancellation. Both available()
      // and the recording buffer can race that read; do not wait for the pipe to close here.
      Thread reader = clonePrivateResponseReader;
      if (reader != null && reader.isAlive()) {
        return "";
      }
      return recordingInputStream.getRecordedDataAsString();
    }
    recordingInputStream.readRemaining();
    return recordingInputStream.getRecordedDataAsString();
  }

  @Override
  public String toString() {
    return workerKey.getMnemonic() + " worker #" + workerId;
  }

  @Override
  public long getProcessId() {
    if (process == null) {
      return -1;
    }

    return process.getProcessId();
  }
}
