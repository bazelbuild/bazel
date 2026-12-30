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

package com.google.devtools.build.lib.unix;

import com.google.devtools.build.lib.jni.JniLoader;
import java.io.IOException;

/** Native calls for reading from a pipe, with a wait that another thread can end. */
public final class NativePosixPipe {

  static {
    JniLoader.loadJni();
  }

  private NativePosixPipe() {}

  /** Creates a pipe and returns the file descriptors of its read end and its write end. */
  public static native int[] create() throws IOException;

  /**
   * Creates a FIFO at the given path and returns the file descriptor of its read end. As that is
   * open, opening the write end doesn't block.
   */
  public static native int createFifo(String path) throws IOException;

  /**
   * Waits until there is data in the pipe {@code fd}, or no process has its write end open anymore,
   * or the same is true for {@code wakeFd}. Doesn't read anything.
   *
   * @return whether it is true for {@code wakeFd}
   */
  public static native boolean poll(int fd, int wakeFd) throws IOException;

  /** Returns the number of bytes that are in the pipe. */
  public static native int available(int fd) throws IOException;

  /**
   * Native wrapper around read(2).
   *
   * @return the number of bytes read, or 0 at the end of the stream
   */
  public static native int read(int fd, byte[] buffer, int offset, int length) throws IOException;

  /** Native wrapper around close(2). */
  public static native void close(int fd) throws IOException;
}
