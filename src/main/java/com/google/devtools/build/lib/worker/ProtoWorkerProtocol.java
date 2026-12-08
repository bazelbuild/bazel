// Copyright 2020 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkResponse;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/** An implementation of a Bazel worker using Proto to communicate with the worker process. */
final class ProtoWorkerProtocol implements WorkerProtocolImpl {

  /** The worker process's stdin, which we send requests to. */
  private final OutputStream workersStdin;

  /** The worker process's stdout, which we read responses from. */
  private final InputStream workersStdout;

  // Zero keeps the original parser for all existing workers.
  private final int maxResponseBytes;

  public ProtoWorkerProtocol(OutputStream workersStdin, InputStream workersStdout) {
    this(workersStdin, workersStdout, 0);
  }

  private ProtoWorkerProtocol(
      OutputStream workersStdin, InputStream workersStdout, int maxResponseBytes) {
    this.workersStdin = workersStdin;
    this.workersStdout = workersStdout;
    this.maxResponseBytes = maxResponseBytes;
  }

  /** Opt-in framing limit for a clone-private caller; does not enable worker routing. */
  static ProtoWorkerProtocol forClonePrivateWithMaxResponseBytes(
      OutputStream workersStdin, InputStream workersStdout, int maxResponseBytes) {
    if (maxResponseBytes <= 0) {
      throw new IllegalArgumentException("Clone-private response limit must be positive");
    }
    return new ProtoWorkerProtocol(workersStdin, workersStdout, maxResponseBytes);
  }

  @Override
  public void putRequest(WorkRequest request) throws IOException {
    request.writeDelimitedTo(workersStdin);
    workersStdin.flush();
  }

  @Override
  public WorkResponse getResponse() throws IOException {
    boolean interrupted = Thread.interrupted();
    try {
      return maxResponseBytes == 0
          ? WorkResponse.parseDelimitedFrom(workersStdout)
          : readBoundedResponse();
    } finally {
      if (interrupted) {
        Thread.currentThread().interrupt();
      }
    }
  }

  private WorkResponse readBoundedResponse() throws IOException {
    int first = workersStdout.read();
    if (first == -1) {
      return null;
    }
    long length = 0;
    for (int shift = 0; shift <= 28; shift += 7) {
      int next = shift == 0 ? first : workersStdout.read();
      if (next == -1) {
        throw new EOFException("Truncated worker response length");
      }
      if (shift == 28 && (next & 0xf0) != 0) {
        throw new IOException("Invalid worker response length");
      }
      length |= (long) (next & 0x7f) << shift;
      if ((next & 0x80) == 0) {
        if (length > maxResponseBytes) {
          throw new IOException(
              "Worker response frame exceeds clone-private limit of " + maxResponseBytes + " bytes");
        }
        byte[] frame = new byte[(int) length];
        if (workersStdout.readNBytes(frame, 0, frame.length) != frame.length) {
          throw new EOFException("Truncated worker response frame");
        }
        return WorkResponse.parseFrom(frame);
      }
    }
    throw new IOException("Invalid worker response length");
  }

  @Override
  public void close() {
    // Intentionally a no-op: ProtoWorkerProtocol holds no buffered streams of its own, and the
    // underlying process streams are owned by SingleplexWorker/WorkerMultiplexer (which poll
    // recordingInputStream.available() outside locks and read remaining crash output before
    // reaping the process via destroyAndWait()).
  }
}
