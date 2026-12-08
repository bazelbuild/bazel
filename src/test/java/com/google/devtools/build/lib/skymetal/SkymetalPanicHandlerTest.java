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

package com.google.devtools.build.lib.skymetal;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.server.FailureDetails.Crash;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.runfiles.Runfiles;
import com.google.protobuf.ExtensionRegistry;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit and subprocess death tests for {@link SkymetalPanicHandler}. */
@RunWith(JUnit4.class)
public final class SkymetalPanicHandlerTest {

  private static final Duration CHILD_TIMEOUT = Duration.ofSeconds(30);

  @Rule public final TemporaryFolder tempFolder = new TemporaryFolder();

  @Test
  public void install_emptyPaths_throwsIllegalArgumentException() {
    assertThrows(
        IllegalArgumentException.class, () -> SkymetalPanicHandler.install("", "failure_detail"));
    assertThrows(IllegalArgumentException.class, () -> SkymetalPanicHandler.install("exit", ""));
  }

  @Test
  public void normalDowncallPanic_writesCrashFilesAndExits37() throws Exception {
    Path dir = tempFolder.newFolder("normal_panic").toPath();
    Path exitFile = dir.resolve("exit_code_to_use_on_abrupt_exit");
    Path failureDetailFile = dir.resolve("failure_detail.rawproto");

    ChildResult res = runPanickingChild("normal", exitFile, failureDetailFile);

    assertWithMessage(res.stderr).that(res.exitCode).isEqualTo(37);
    assertThat(res.stderr)
        .contains(
            "FATAL: Server crashed due to an internal error (Rust panic): "
                + "normal downcall invariant violated");
    assertThat(res.stderr).contains("panic_test_helper_ffi.rs:");

    assertThat(Files.readString(exitFile, UTF_8)).isEqualTo("37");

    FailureDetail failureDetail =
        FailureDetail.parseFrom(
            Files.readAllBytes(failureDetailFile), ExtensionRegistry.getEmptyRegistry());
    assertThat(failureDetail.getMessage()).contains("normal downcall invariant violated");
    assertThat(failureDetail.hasCrash()).isTrue();
    assertThat(failureDetail.getCrash().getCode()).isEqualTo(Crash.Code.CRASH_UNKNOWN);
  }

  @Test
  public void normalDowncallPanic_nonAsciiCrashFilePaths_writesCrashFilesAndExits37()
      throws Exception {
    String unicodeDirName = "panic_café";
    Charset sunJnuEncoding = Charset.forName(System.getProperty("sun.jnu.encoding"));
    assumeTrue(
        "Platform encoding " + sunJnuEncoding + " cannot encode " + unicodeDirName,
        sunJnuEncoding.newEncoder().canEncode(unicodeDirName));
    String platformDirName =
        StringEncoding.internalToPlatform(StringEncoding.unicodeToInternal(unicodeDirName));
    Path dir = tempFolder.newFolder(platformDirName).toPath();
    Path exitFile = dir.resolve("exit_code_to_use_on_abrupt_exit");
    Path failureDetailFile = dir.resolve("failure_detail.rawproto");

    ChildResult res = runPanickingChild("normal", exitFile, failureDetailFile);

    assertWithMessage(res.stderr).that(res.exitCode).isEqualTo(37);
    assertThat(Files.readString(exitFile, UTF_8)).isEqualTo("37");

    FailureDetail failureDetail =
        FailureDetail.parseFrom(
            Files.readAllBytes(failureDetailFile), ExtensionRegistry.getEmptyRegistry());
    assertThat(failureDetail.getMessage()).contains("normal downcall invariant violated");
    assertThat(failureDetail.hasCrash()).isTrue();
    assertThat(failureDetail.getCrash().getCode()).isEqualTo(Crash.Code.CRASH_UNKNOWN);
  }

  @Test
  public void criticalDowncallPanic_writesCrashFilesWithoutJvmDeadlockAndExits37()
      throws Exception {
    Path dir = tempFolder.newFolder("critical_panic").toPath();
    Path exitFile = dir.resolve("exit_code_to_use_on_abrupt_exit");
    Path failureDetailFile = dir.resolve("failure_detail.rawproto");

    ChildResult res = runPanickingChild("critical", exitFile, failureDetailFile);

    assertWithMessage(res.stderr).that(res.exitCode).isEqualTo(37);
    assertThat(res.stderr).contains("critical downcall invariant violated");
    assertThat(res.stderr).contains("panic_test_helper_ffi.rs:");
    assertThat(Files.readString(exitFile, UTF_8)).isEqualTo("37");

    FailureDetail failureDetail =
        FailureDetail.parseFrom(
            Files.readAllBytes(failureDetailFile), ExtensionRegistry.getEmptyRegistry());
    assertThat(failureDetail.getMessage()).contains("critical downcall invariant violated");
    assertThat(failureDetail.hasCrash()).isTrue();
    assertThat(failureDetail.getCrash().getCode()).isEqualTo(Crash.Code.CRASH_UNKNOWN);
  }

  private record ChildResult(int exitCode, String stderr) {}

  private static ChildResult runPanickingChild(String mode, Path exitFile, Path failureDetailFile)
      throws Exception {
    String helperPath =
        Runfiles.preload().unmapped().rlocation(System.getProperty("panic.handler.test.helper"));
    Path stderrFile = exitFile.resolveSibling("child_stderr.txt");
    Process proc =
        new ProcessBuilder(
                Path.of(helperPath).toAbsolutePath().toString(),
                mode,
                exitFile.toString(),
                failureDetailFile.toString())
            .redirectOutput(ProcessBuilder.Redirect.DISCARD)
            .redirectError(stderrFile.toFile())
            .start();
    if (!proc.waitFor(CHILD_TIMEOUT)) {
      proc.destroyForcibly();
      var _ = proc.waitFor(Duration.ofSeconds(5));
      String partialStderr = Files.exists(stderrFile) ? Files.readString(stderrFile, UTF_8) : "";
      throw new AssertionError(
          "Child process timed out after "
              + CHILD_TIMEOUT
              + " (mode="
              + mode
              + "). Partial stderr:\n"
              + partialStderr);
    }
    return new ChildResult(proc.exitValue(), Files.readString(stderrFile, UTF_8));
  }
}
