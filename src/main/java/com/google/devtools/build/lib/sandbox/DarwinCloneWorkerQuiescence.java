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

import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.util.OS;
import java.io.IOException;
import java.util.Objects;

/** Opt-in stop/confirm/resume of one direct child of a known Darwin process wrapper. */
public final class DarwinCloneWorkerQuiescence {
  private DarwinCloneWorkerQuiescence() {}

  /** A captured PID, parent PID, and both process start times; not an authorization token. */
  public static final class Identity {
    private final int childPid;
    private final int wrapperPid;
    private final long[] stamps;

    private Identity(int childPid, int wrapperPid, long[] stamps) {
      this.childPid = childPid;
      this.wrapperPid = wrapperPid;
      this.stamps = stamps.clone();
    }

    /** The exact direct child confirmed during capture; not an authorization token by itself. */
    public long childPid() {
      return childPid;
    }
  }

  @FunctionalInterface
  public interface Operation<T> {
    T run() throws IOException;
  }

  /**
   * Captures the identity of a direct child of {@code wrapperPid}. The caller must already know
   * the exact PID of the child it launched, and must own the wrapper's lifecycle. This method does
   * not discover workers or enable worker routing. Capture immediately after launch, before reuse.
   */
  public static Identity capture(boolean enabled, long childPid, long wrapperPid)
      throws IOException {
    checkAvailable(enabled);
    if (childPid <= 0 || childPid > Integer.MAX_VALUE || wrapperPid <= 0
        || wrapperPid > Integer.MAX_VALUE || childPid == wrapperPid) {
      throw new IOException("Invalid clone-private worker PID or wrapper PID");
    }
    try {
      return new Identity((int) childPid, (int) wrapperPid,
          readIdentity((int) childPid, (int) wrapperPid));
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin worker quiescence JNI is unavailable", e);
    }
  }

  /**
   * Runs {@code operation} only after the exact child is confirmed stopped, then attempts to
   * resume it even if the operation fails. The response contract is external: the caller must
   * have consumed the complete response and independently established that the worker has no
   * outstanding asynchronous work before entering this method, and must not send the next request
   * until it returns. A protocol response alone does not prove quiescence. A separate no-fork
   * policy must prohibit descendants and helpers; stopping one PID does not stop its children.
   * This method creates no subprocesses.
   *
   * <p>This is not a security boundary against other same-UID processes: they can signal or race
   * this child. Darwin has no pidfd-like atomic check-and-signal here, so PID reuse between
   * proc_pidinfo and kill cannot be completely eliminated. If the identity cannot be verified
   * during cleanup, the method fails closed rather than signaling a possibly reused PID; the
   * original child could remain stopped and must be handled by the owner's teardown policy.
   */
  public static <T> T withStopped(boolean enabled, Identity identity, Operation<T> operation)
      throws IOException {
    checkAvailable(enabled);
    Objects.requireNonNull(identity);
    Objects.requireNonNull(operation);
    try {
      stopAndConfirm(identity.childPid, identity.wrapperPid, identity.stamps);
      try (ResumeOnExit ignored = new ResumeOnExit(identity)) {
        return operation.run();
      }
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin worker quiescence JNI is unavailable", e);
    }
  }

  /** Stops the child and never resumes it after an uncertain input or output operation. */
  public static <T> T withStoppedOrKillOnFailure(
      boolean enabled, Identity identity, Operation<T> operation) throws IOException {
    checkAvailable(enabled);
    Objects.requireNonNull(identity);
    Objects.requireNonNull(operation);
    try {
      stopAndConfirm(identity.childPid, identity.wrapperPid, identity.stamps);
      T result;
      try {
        result = operation.run();
        if (Thread.currentThread().isInterrupted()) {
          throw new IOException("Interrupted during stopped clone-private worker operation");
        }
      } catch (IOException | RuntimeException | Error failure) {
        try {
          killStopped(identity.childPid, identity.wrapperPid, identity.stamps);
        } catch (IOException cleanup) {
          failure.addSuppressed(cleanup);
        }
        throw failure;
      }
      resume(identity.childPid, identity.wrapperPid, identity.stamps);
      return result;
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin worker quiescence JNI is unavailable", e);
    }
  }

  /**
   * Stops and kills the captured direct child, then confirms its death before private-tree removal.
   * The caller must own the wrapper and rule out surviving descendants and helpers. On ANY failure,
   * including interruption, timeout, reparenting, or PID reuse, the caller must quarantine the
   * tree. A successful signal is not evidence of death. This does not eliminate the existing
   * verify-then-signal race with other same-UID processes on Darwin.
   */
  public static void terminateAndConfirm(boolean enabled, Identity identity) throws IOException {
    checkAvailable(enabled);
    Objects.requireNonNull(identity);
    if (Thread.currentThread().isInterrupted()) {
      throw new IOException("Interrupted before clone-private worker teardown; quarantine tree");
    }
    try {
      stopAndConfirm(identity.childPid, identity.wrapperPid, identity.stamps);
      killStopped(identity.childPid, identity.wrapperPid, identity.stamps);
      waitForTerminationNative(identity.childPid, identity.wrapperPid, identity.stamps, 5000);
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin worker quiescence JNI is unavailable; quarantine tree", e);
    }
    if (Thread.currentThread().isInterrupted()) {
      throw new IOException("Interrupted during clone-private worker teardown; quarantine tree");
    }
  }

  // Only for inspecting the native wait in tests; this does not stop or kill the child.
  static void waitForTermination(boolean enabled, Identity identity, int timeoutMillis)
      throws IOException {
    checkAvailable(enabled);
    Objects.requireNonNull(identity);
    try {
      waitForTerminationNative(
          identity.childPid, identity.wrapperPid, identity.stamps, timeoutMillis);
    } catch (UnsatisfiedLinkError e) {
      throw new IOException("Darwin worker quiescence JNI is unavailable", e);
    }
  }

  private static final class ResumeOnExit implements AutoCloseable {
    private final Identity identity;

    private ResumeOnExit(Identity identity) {
      this.identity = identity;
    }

    @Override
    public void close() throws IOException {
      resume(identity.childPid, identity.wrapperPid, identity.stamps);
    }
  }

  private static void checkAvailable(boolean enabled) throws IOException {
    if (!enabled || OS.getCurrent() != OS.DARWIN) {
      throw new IOException("Darwin clone-private worker quiescence is disabled or unsupported");
    }
    JniLoader.loadJni();
    if (JniLoader.getJniLoadError() != null) {
      throw new IOException("Darwin worker quiescence JNI is unavailable",
          JniLoader.getJniLoadError());
    }
  }

  private static native long[] readIdentity(int childPid, int wrapperPid) throws IOException;

  private static native void stopAndConfirm(int childPid, int wrapperPid, long[] stamps)
      throws IOException;

  private static native void resume(int childPid, int wrapperPid, long[] stamps)
      throws IOException;

  private static native void killStopped(int childPid, int wrapperPid, long[] stamps)
      throws IOException;

  private static native void waitForTerminationNative(
      int childPid, int wrapperPid, long[] stamps, int timeoutMillis) throws IOException;
}
