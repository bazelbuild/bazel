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

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.OS;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests the opt-in wrapper PID file handoff without changing worker routing. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerProcessIdentityTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder(TestUtils.tmpDirFile());

  private Path privateParent() throws IOException {
    Path parent = temporaryFolder.newFolder("private").toPath().toRealPath();
    Files.setPosixFilePermissions(parent, PosixFilePermissions.fromString("rwx------"));
    return parent;
  }

  private static void writePid(Path file, String text) throws IOException {
    Files.writeString(file, text, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
    Files.setPosixFilePermissions(file, PosixFilePermissions.fromString("rw-------"));
  }

  @Test
  public void disabledDoesNotInspectFiles() throws Exception {
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerProcessIdentity.capture(false, null, null, null));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerProcessIdentity.captureSubprocess(false, null, null, null));
  }

  @Test(timeout = 15000)
  public void bazelSubprocessHandoffCapturesLiveDirectChild() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Subprocess wrapper =
        new SubprocessBuilder(Map.of())
            .setArgv(
                ImmutableList.of(
                    "/bin/sh", "-c",
                    "umask 077; set -C; /bin/sleep 30 & child=$!; "
                        + "printf '%s\\n' \"$child\" > \"$1\"; wait \"$child\"",
                    "sh", file.toString()))
            .start();
    try {
      DarwinCloneWorkerQuiescence.Identity identity =
          DarwinCloneWorkerProcessIdentity.captureSubprocess(true, parent, file, wrapper);
      assertThat(wrapper.isAlive()).isTrue();
      DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> null);
    } finally {
      if (Files.isRegularFile(file)) {
        String text = Files.readString(file).trim();
        if (text.matches("[1-9][0-9]*")) {
          ProcessHandle.of(Long.parseLong(text)).ifPresent(ProcessHandle::destroyForcibly);
        }
      }
      wrapper.destroy();
      wrapper.waitFor();
      wrapper.close();
    }
  }

  @Test(timeout = 10000)
  public void missingPidFileFromExitedWrapperFailsClosed() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Process wrapper = new ProcessBuilder("/usr/bin/true").start();
    assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerProcessIdentity.capture(
            true, parent, parent.resolve("missing.pid"), wrapper));
  }

  @Test(timeout = 15000)
  public void exclusivePidHandoffCapturesLiveDirectChild() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Process wrapper = new ProcessBuilder("/bin/sh", "-c",
        "umask 077; set -C; /bin/sleep 30 & child=$!; "
            + "printf '%s\\n' \"$child\" > \"$1\"; wait \"$child\"",
        "sh", file.toString()).start();
    try {
      DarwinCloneWorkerQuiescence.Identity identity =
          DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper);
      assertThat(wrapper.isAlive()).isTrue();
      DarwinCloneWorkerQuiescence.withStopped(true, identity, () -> null);
    } finally {
      if (Files.isRegularFile(file)) {
        String text = Files.readString(file).trim();
        if (text.matches("[1-9][0-9]*")) {
          ProcessHandle.of(Long.parseLong(text)).ifPresent(ProcessHandle::destroyForcibly);
        }
      }
      wrapper.destroyForcibly();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }

  @Test(timeout = 15000)
  public void waitsForIncompletePidWriteWithoutAcceptingItsPrefix() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Process wrapper = new ProcessBuilder("/bin/sh", "-c",
        "umask 077; set -C; /bin/sleep 30 & child=$!; "
            + "printf '%s' \"$child\" > \"$1\"; /bin/sleep 1; "
            + "printf '\\n' >> \"$1\"; wait \"$child\"",
        "sh", file.toString()).start();
    try {
      DarwinCloneWorkerQuiescence.Identity identity =
          DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper);
      assertThat(identity.childPid()).isGreaterThan(0);
    } finally {
      if (Files.isRegularFile(file)) {
        String text = Files.readString(file).trim();
        if (text.matches("[1-9][0-9]*")) {
          ProcessHandle.of(Long.parseLong(text)).ifPresent(ProcessHandle::destroyForcibly);
        }
      }
      wrapper.destroyForcibly();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }

  @Test(timeout = 15000)
  public void malformedAndOversizedPidFilesFailClosed() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Process wrapper = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      for (String text : new String[] {
          "\n", "0\n", "01\n", "-1\n", "+1\n", " 1\n", "1 \n", "1\n2\n", "1\r\n",
          "2147483648\n", "99999999999\n", "one\n"}) {
        writePid(file, text);
        assertThrows(IOException.class,
            () -> DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper));
        Files.delete(file);
      }
    } finally {
      wrapper.destroyForcibly();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }

  @Test(timeout = 15000)
  public void symlinkHardlinkAndWrongParentFailClosed() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Path target = parent.resolve("target");
    writePid(target, "1\n");
    Process wrapper = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      Files.createSymbolicLink(file, target);
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper));
      Files.delete(file);
      Files.createLink(file, target);
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper));
      Files.delete(file);
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerProcessIdentity.capture(true, parent, target.resolve("child.pid"),
              wrapper));
    } finally {
      wrapper.destroyForcibly();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }

  @Test(timeout = 15000)
  public void stalePidOfNonChildFailsWithoutDiscovery() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path parent = privateParent();
    Path file = parent.resolve("child.pid");
    Process wrapper = new ProcessBuilder("/bin/sleep", "30").start();
    try {
      writePid(file, ProcessHandle.current().pid() + "\n");
      assertThrows(IOException.class,
          () -> DarwinCloneWorkerProcessIdentity.capture(true, parent, file, wrapper));
    } finally {
      wrapper.destroyForcibly();
      assertThat(wrapper.waitFor(5, TimeUnit.SECONDS)).isTrue();
    }
  }
}
