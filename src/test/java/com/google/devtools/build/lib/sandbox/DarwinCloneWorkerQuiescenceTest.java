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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.util.OS;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Focused process identity and SIGSTOP/SIGCONT tests; test helpers are not used per request. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerQuiescenceTest {
  @Test
  public void disabledNeverRunsCallback() {
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerQuiescence.capture(false, 1, 2));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerQuiescence.withStopped(false, null, () -> {
          throw new AssertionError("callback ran");
        }));
    assertThrows(
        IOException.class, () -> DarwinCloneWorkerQuiescence.terminateAndConfirm(false, null));
  }

  @Test(timeout = 30000)
  public void teardownWaitsForCapturedChildDeath() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    // Exercise the kill/reap transition repeatedly; Darwin does not expose a
    // deterministic way to force proc_pidinfo and kill(pid, 0) to disagree.
    for (int attempt = 0; attempt < 32; attempt++) {
      Process child = new ProcessBuilder("/bin/sleep", "30").start();
      try {
        var identity =
            DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
        DarwinCloneWorkerQuiescence.terminateAndConfirm(true, identity);
        assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
        assertThat(child.isAlive()).isFalse();
        DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 25);
        assertThrows(
            IOException.class, () -> DarwinCloneWorkerQuiescence.terminateAndConfirm(true, identity));
      } finally {
        child.destroyForcibly();
        child.waitFor(5, TimeUnit.SECONDS);
      }
    }
  }

  @Test(timeout = 30000)
  public void terminationWaitPollsFromLiveChildToConfirmedDeath() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    try (var terminator = Executors.newSingleThreadScheduledExecutor()) {
      for (int attempt = 0; attempt < 8; attempt++) {
        Process child = new ProcessBuilder("/bin/sleep", "30").start();
        try {
          var identity =
              DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
          assertThat(child.isAlive()).isTrue();
          var termination = terminator.schedule(child::destroy, 200, TimeUnit.MILLISECONDS);
          DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 5000);
          termination.get(5, TimeUnit.SECONDS);
          assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
          assertThat(child.isAlive()).isFalse();
        } finally {
          child.destroyForcibly();
          child.waitFor(5, TimeUnit.SECONDS);
        }
      }
    }
  }

  @Test(timeout = 15000)
  public void liveChildTimesOutWithoutClaimingItDied() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      assertThrows(
          IOException.class,
          () -> DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 5001));
      assertThat(
              assertThrows(
                  IOException.class,
                  () -> DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 25)))
          .hasMessageThat()
          .contains("Timed out");
      assertThat(child.isAlive()).isTrue();
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void changedMicrosecondStampRefusesLivePid() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      // Simulate a reused PID with a different native start stamp; forcing actual reuse is flaky.
      var field = DarwinCloneWorkerQuiescence.Identity.class.getDeclaredField("stamps");
      field.setAccessible(true);
      long[] stamps = (long[]) field.get(identity);
      stamps[1] = (stamps[1] + 1) % 1000000;
      assertThat(
              assertThrows(
                  IOException.class,
                  () -> DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 100)))
          .hasMessageThat()
          .contains("PID reused or identity changed");
      assertThat(child.isAlive()).isTrue();
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test(timeout = 15000)
  public void reparentedLiveChildCannotBeMistakenForTermination() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process wrapper =
        new ProcessBuilder(
                "/bin/sh", "-c", "/bin/sleep 4 & echo $!; /bin/sleep 1; exit 0")
            .start();
    try {
      BufferedReader output =
          new BufferedReader(new InputStreamReader(wrapper.getInputStream(), StandardCharsets.UTF_8));
      long childPid = Long.parseLong(output.readLine());
      var identity = DarwinCloneWorkerQuiescence.capture(true, childPid, wrapper.pid());
      ProcessHandle orphan = ProcessHandle.of(childPid).orElseThrow();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
      assertThat(
              assertThrows(
                  IOException.class,
                  () -> DarwinCloneWorkerQuiescence.waitForTermination(true, identity, 100)))
          .hasMessageThat()
          .contains("reparented while alive");
      // The orphan exits on its own; the test never signals a PID after the wrapper exits.
      orphan.onExit().get(5, TimeUnit.SECONDS);
    } finally {
      wrapper.destroyForcibly();
      wrapper.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void exitedIdentityCannotBeUsedForTeardown() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      child.destroyForcibly();
      assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
      assertThrows(
          IOException.class, () -> DarwinCloneWorkerQuiescence.terminateAndConfirm(true, identity));
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void interruptedTeardownDoesNotSignalChild() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      Thread.currentThread().interrupt();
      try {
        assertThrows(
            IOException.class, () -> DarwinCloneWorkerQuiescence.terminateAndConfirm(true, identity));
      } finally {
        Thread.interrupted();
      }
      assertThat(child.isAlive()).isTrue();
      assertThat(state(child).startsWith("T")).isFalse();
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void alreadyStoppedChildIsNotKilledByTeardown() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      DarwinCloneWorkerQuiescence.withStopped(
          true,
          identity,
          () -> {
            assertThrows(
                IOException.class,
                () -> DarwinCloneWorkerQuiescence.terminateAndConfirm(true, identity));
            assertThat(state(child)).startsWith("T");
            return null;
          });
      assertThat(child.isAlive()).isTrue();
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void stopsConfirmedChildAndResumesOnSuccessAndCallbackFailure() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> {
        assertThat(state(child)).startsWith("T");
        return null;
      });
      assertThat(state(child).startsWith("T")).isFalse();

      IOException failure = new IOException("callback failed");
      assertThat(assertThrows(IOException.class,
          () -> DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> {
            assertThat(state(child)).startsWith("T");
            throw failure;
          }))).isSameInstanceAs(failure);
      assertThat(state(child).startsWith("T")).isFalse();
    } finally {
      child.destroyForcibly();
      assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }

  @Test
  public void wrongParentAndExitedIdentityFailBeforeCallback() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      long wrapper = ProcessHandle.current().pid();
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerQuiescence.capture(true, child.pid(), wrapper + 1));
      var identity = DarwinCloneWorkerQuiescence.capture(true, child.pid(), wrapper);
      child.destroyForcibly();
      assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> {
            throw new AssertionError("stale PID reached callback");
          }));
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void exitedChildDuringCallbackPreservesFailureAndReportsUnsafeResume() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      IOException failure = new IOException("callback failed");
      IOException thrown = assertThrows(IOException.class,
          () -> DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> {
            child.destroyForcibly();
            try {
              assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
              throw new IOException("Interrupted waiting for killed child", e);
            }
            throw failure;
          }));
      assertThat(thrown).isSameInstanceAs(failure);
      assertThat(thrown.getSuppressed()).hasLength(1);
      assertThat(thrown.getSuppressed()[0]).isInstanceOf(IOException.class);
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void callbackFailureKillsStoppedChildInsteadOfResumingIt() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process child = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      var identity =
          DarwinCloneWorkerQuiescence.capture(true, child.pid(), ProcessHandle.current().pid());
      IOException failure = new IOException("unsafe input update");
      assertThat(assertThrows(IOException.class,
          () -> DarwinCloneWorkerQuiescence.withStoppedOrKillOnFailure(
              true, identity, () -> {
                assertThat(state(child)).startsWith("T");
                throw failure;
              }))).isSameInstanceAs(failure);
      assertThat(child.waitFor(5, TimeUnit.SECONDS)).isTrue();
      assertThat(child.isAlive()).isFalse();
    } finally {
      child.destroyForcibly();
      child.waitFor(5, TimeUnit.SECONDS);
    }
  }

  private static String state(Process child) throws IOException {
    Process ps = new ProcessBuilder("/bin/ps", "-o", "stat=", "-p",
        Long.toString(child.pid())).start();
    try {
      String result = new String(ps.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
      try {
        if (ps.waitFor() != 0) {
          throw new IOException("ps could not inspect the child");
        }
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IOException("Interrupted while inspecting the child", e);
      }
      return result;
    } finally {
      ps.destroyForcibly();
    }
  }
}
