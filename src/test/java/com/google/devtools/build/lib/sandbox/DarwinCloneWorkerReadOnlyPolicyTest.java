// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.sandbox;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.nio.file.Files;
import java.util.List;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Real Seatbelt probes for the separate, default-off read-only worker policy. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerReadOnlyPolicyTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private Path root;
  private Path worker;
  private Path host;
  private Path sibling;
  private Path inputs;
  private Path tools;
  private Path out;
  private Path tmp;
  private Path logs;
  private Path execroot;
  private Path cwd;
  private Path executable;
  private Path policy;
  private Path stdout;
  private Path stderr;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    JavaIoFileSystem fs = new JavaIoFileSystem(DigestHashFunction.SHA256);
    root = fs.getPath(temporaryFolder.newFolder().getAbsolutePath()).resolveSymbolicLinks();
    worker = root.getChild("worker");
    host = root.getChild("host");
    sibling = root.getChild("sibling");
    for (Path directory : List.of(worker, host, sibling)) {
      directory.createDirectory();
    }
    inputs = worker.getChild("inputs");
    tools = worker.getChild("tools");
    out = worker.getChild("out");
    tmp = worker.getChild("tmp");
    logs = worker.getChild("logs");
    execroot = worker.getChild("execroot");
    for (Path directory : List.of(inputs, tools, out, tmp, logs, execroot)) {
      directory.createDirectory();
    }
    cwd = execroot.getChild("_main");
    cwd.createDirectory();
    executable = tools.getChild("worker-sh");
    FileSystemUtils.writeContentAsLatin1(executable, "#!/bin/sh\nexec /bin/sh \"$@\"\n");
    executable.setExecutable(true);
    policy = worker.getChild("worker.sb");
    stdout = logs.getChild("stdout");
    stderr = logs.getChild("stderr");
  }

  private void writePolicy() throws IOException {
    DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
        policy, worker, host, /* hostWorkspace= */ null,
        inputs, tools, out, tmp, logs, execroot, executable, stdout, stderr);
  }

  @Test
  public void optionalNoForkPolicyAddsDenyWithoutChangingDefault() throws Exception {
    writePolicy();
    assertThat(read(policy)).doesNotContain("(deny process-fork)");

    policy.delete();
    DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
        policy, worker, host, /* hostWorkspace= */ null,
        inputs, tools, out, tmp, logs, execroot, executable, stdout, stderr,
        /* denyFork= */ true);
    assertThat(read(policy)).contains("(deny process-fork)");
  }

  @Test
  public void noForkPolicyPreventsBackgroundAndForegroundChildren() throws Exception {
    Path background = out.getChild("background-child");
    Path foreground = out.getChild("foreground-child");
    writePolicy();
    runWorker(
        "(printf child > \"$1\") & wait; "
            + "/bin/sh -c 'printf child > \"$1\"' sh \"$2\"",
        background.getPathString(), foreground.getPathString());
    assertThat(read(background)).isEqualTo("child");
    assertThat(read(foreground)).isEqualTo("child");

    background.delete();
    foreground.delete();
    policy.delete();
    DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
        policy, worker, host, /* hostWorkspace= */ null,
        inputs, tools, out, tmp, logs, execroot, executable, stdout, stderr,
        /* denyFork= */ true);
    Path marker = out.getChild("worker-alive");
    runWorker("printf alive > \"$1\"", marker.getPathString());
    assertThat(read(marker)).isEqualTo("alive");
    assertThat(runWorkerExitCode("(printf escaped > \"$1\") & wait", background.getPathString()))
        .isNotEqualTo(0);
    assertThat(runWorkerExitCode(
            "if /bin/sh -c 'printf escaped > \"$1\"' sh \"$1\" 2>/dev/null; "
                + "then exit 0; else exit 41; fi",
            foreground.getPathString()))
        .isNotEqualTo(0);
    assertThat(background.exists()).isFalse();
    assertThat(foreground.exists()).isFalse();
  }

  private void runWorker(String script, String... args) throws Exception {
    int exitCode = runWorkerExitCode(script, args);
    assertWithMessage("Seatbelt stderr: %s", FileSystemUtils.readContent(stderr, UTF_8))
        .that(exitCode)
        .isEqualTo(0);
  }

  private int runWorkerExitCode(String script, String... args) throws Exception {
    String[] command = new String[7 + args.length];
    command[0] = "/usr/bin/sandbox-exec";
    command[1] = "-f";
    command[2] = policy.getPathString();
    command[3] = executable.getPathString();
    command[4] = "-c";
    command[5] = script;
    command[6] = "sh";
    System.arraycopy(args, 0, command, 7, args.length);
    Process process =
        new ProcessBuilder(command)
            .directory(cwd.getPathFile())
            .redirectOutput(stdout.getPathFile())
            .redirectError(stderr.getPathFile())
            .start();
    return process.waitFor();
  }

  private static String read(Path file) throws IOException {
    return FileSystemUtils.readContent(file, UTF_8);
  }

  @Test
  public void permitsOnlyDisjointPrivateWritesAndDeclaredInputReads() throws Exception {
    Path declared = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(declared, "declared\n");
    writePolicy();

    runWorker(
        "test \"$(/bin/cat \"$1\")\" = declared || exit 41; "
            + "printf out > \"$2\" || exit 42; "
            + "printf tmp > \"$3\" || exit 43; "
            + "printf log > \"$4\" || exit 44; "
            + "if printf bad > \"$1\" 2>/dev/null; then exit 45; fi; "
            + "if printf bad > \"$5\" 2>/dev/null; then exit 46; fi",
        declared.getPathString(), out.getChild("written").getPathString(),
        tmp.getChild("written").getPathString(), logs.getChild("written").getPathString(),
        executable.getPathString());

    assertThat(read(declared)).isEqualTo("declared\n");
    assertThat(read(out.getChild("written"))).isEqualTo("out");
    assertThat(read(tmp.getChild("written"))).isEqualTo("tmp");
  }

  @Test
  public void rejectsRuntimeSymlinkAndHardlinkWritesToInputs() throws Exception {
    Path declared = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(declared, "declared\n");
    writePolicy();

    runWorker(
        "/bin/ln -s \"$1\" \"$2\" || exit 41; "
            + "if printf bad > \"$2\" 2>/dev/null; then exit 42; fi; "
            + "if /bin/ln \"$1\" \"$3\" 2>/dev/null; then exit 43; fi",
        declared.getPathString(), out.getChild("alias").getPathString(),
        out.getChild("hardlink").getPathString());

    assertThat(read(declared)).isEqualTo("declared\n");
    assertThat(out.getChild("hardlink").exists()).isFalse();
  }

  @Test
  public void rejectsRenameAndUnlinkOfInputTree() throws Exception {
    Path declared = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(declared, "declared\n");
    Path empty = inputs.getChild("empty");
    empty.createDirectory();
    writePolicy();

    runWorker(
        "if /bin/rm -f \"$1\" 2>/dev/null; then exit 41; fi; "
            + "if /bin/mv \"$1\" \"$2\" 2>/dev/null; then exit 42; fi; "
            + "if /bin/rmdir \"$3\" 2>/dev/null; then exit 43; fi; "
            + "if /bin/mv \"$4\" \"$5\" 2>/dev/null; then exit 44; fi",
        declared.getPathString(), inputs.getChild("moved").getPathString(),
        empty.getPathString(), inputs.getPathString(), worker.getChild("renamed").getPathString());

    assertThat(read(declared)).isEqualTo("declared\n");
    assertThat(empty.isDirectory()).isTrue();
  }

  @Test
  public void deniesHostAndSiblingReadsEvenThroughWritableAlias() throws Exception {
    Path secret = host.getChild("secret");
    Path other = sibling.getChild("secret");
    FileSystemUtils.writeContentAsLatin1(secret, "host\n");
    FileSystemUtils.writeContentAsLatin1(other, "sibling\n");
    writePolicy();

    runWorker(
        "if /bin/cat \"$1\" >/dev/null 2>&1; then exit 41; fi; "
            + "if /bin/cat \"$2\" >/dev/null 2>&1; then exit 42; fi; "
            + "/bin/ln -s \"$1\" \"$3\" || exit 43; "
            + "if /bin/cat \"$3\" >/dev/null 2>&1; then exit 44; fi; "
            + "if printf bad > \"$3\" 2>/dev/null; then exit 45; fi; "
            + "if printf bad > \"$1\" 2>/dev/null; then exit 46; fi; "
            + "if printf bad > \"$2\" 2>/dev/null; then exit 47; fi",
        secret.getPathString(), other.getPathString(), out.getChild("host-alias").getPathString());
    assertThat(read(secret)).isEqualTo("host\n");
  }

  @Test
  public void deniesOutboundLoopback() throws Exception {
    writePolicy();
    try (ServerSocket listener = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
      Process control =
          new ProcessBuilder(
                  "/usr/bin/nc", "-G", "1", "-z", "-v", "127.0.0.1",
                  Integer.toString(listener.getLocalPort()))
              .start();
      assertThat(control.waitFor()).isEqualTo(0);
      listener.accept().close();
      runWorker(
          "if /usr/bin/nc -G 1 -z 127.0.0.1 \"$1\" >/dev/null 2>&1; "
              + "then exit 41; fi",
          Integer.toString(listener.getLocalPort()));
    }
  }

  @Test
  public void rejectsOverlapsSymlinksAndPreexistingHardlinksBeforeWritingPolicy()
      throws Exception {
    Path stray = worker.getChild("stray");
    FileSystemUtils.writeContentAsLatin1(stray, "previous-target\n");
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
    stray.delete();

    Path link = worker.getChild("linked");
    link.createSymbolicLink(inputs.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
            policy, worker, host, null, inputs, tools, link, tmp, logs, execroot,
            executable, stdout, stderr));
    assertThat(policy.exists()).isFalse();
    link.delete();

    Path hostAlias = root.getChild("host-alias");
    hostAlias.createSymbolicLink(worker.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
            policy, worker, hostAlias, null, inputs, tools, out, tmp, logs, execroot,
            executable, stdout, stderr));
    assertThat(policy.exists()).isFalse();

    Path symlink = out.getChild("alias");
    symlink.createSymbolicLink(host.asFragment());
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
    symlink.delete();

    Path source = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(source, "declared\n");
    Files.createLink(host.getChild("host-alias").getPathFile().toPath(), source.getPathFile().toPath());
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
  }

  private static void relativeLink(Path link, String target) throws IOException {
    Files.createSymbolicLink(link.getPathFile().toPath(), java.nio.file.Path.of(target));
  }

  @Test
  public void containedRunfileAndNpmLinksAreReadableButNotWritable() throws Exception {
    Path declared = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(declared, "input\n");
    Path packageDir = tools.getChild("package");
    packageDir.createDirectory();
    Path module = packageDir.getChild("module.js");
    FileSystemUtils.writeContentAsLatin1(module, "tool\n");
    Path nodeModules = cwd.getChild("node_modules");
    nodeModules.createDirectory();
    Path runfile = cwd.getChild("runfile");
    Path npm = nodeModules.getChild("package");
    relativeLink(runfile, "../../inputs/declared");
    relativeLink(npm, "../../../tools/package");
    writePolicy();

    runWorker(
        "test \"$(/bin/pwd)\" = \"$1\" || exit 40; "
            + "test \"$(/bin/cat runfile)\" = input || exit 41; "
            + "test \"$(/bin/cat node_modules/package/module.js)\" = tool || exit 42; "
            + "if printf bad > runfile 2>/dev/null; then exit 43; fi; "
            + "if printf bad > node_modules/package/module.js 2>/dev/null; then exit 44; fi; "
            + "if /bin/rm -f runfile 2>/dev/null; then exit 45; fi; "
            + "if /bin/mv node_modules/package \"$2\" 2>/dev/null; then exit 46; fi; "
            + "if /bin/mv \"$3\" \"$2\" 2>/dev/null; then exit 47; fi; "
            + "/bin/ln -s \"$4\" \"$5\" || exit 48; "
            + "if printf bad > \"$5\" 2>/dev/null; then exit 49; fi; "
            + "if /bin/ln \"$4\" \"$6\" 2>/dev/null; then exit 50; fi",
        cwd.getPathString(), out.getChild("moved").getPathString(),
        execroot.getPathString(), declared.getPathString(),
        out.getChild("runtime-alias").getPathString(),
        out.getChild("runtime-hardlink").getPathString());
    assertThat(read(declared)).isEqualTo("input\n");
    assertThat(read(module)).isEqualTo("tool\n");
    assertThat(out.getChild("runtime-hardlink").exists()).isFalse();
  }

  @Test
  public void rejectsEscapingCyclicAndWritableReadOnlyLinks() throws Exception {
    Path link = cwd.getChild("alias");
    FileSystemUtils.writeContentAsLatin1(host.getChild("secret"), "host\n");
    FileSystemUtils.writeContentAsLatin1(out.getChild("secret"), "out\n");
    for (String target :
        List.of(host.getChild("secret").getPathString(), "../../../host/secret",
            "../../out/secret", "alias", "../../inputs/missing")) {
      relativeLink(link, target);
      assertThrows(IOException.class, this::writePolicy);
      assertThat(policy.exists()).isFalse();
      link.delete();
    }
    Path intermediate = cwd.getChild("intermediate");
    relativeLink(intermediate, "../../tools");
    relativeLink(link, "intermediate/../../../host/secret");
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
    link.delete();
    intermediate.delete();

    Path input = inputs.getChild("file");
    FileSystemUtils.writeContentAsLatin1(input, "input");
    relativeLink(link, "../../inputs/file");
    Files.createLink(host.getChild("hardlink").getPathFile().toPath(), input.getPathFile().toPath());
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
  }

  @Test
  public void execrootCwdMustBePhysical() throws Exception {
    cwd.delete();
    relativeLink(cwd, "../..");
    assertThrows(IOException.class, this::writePolicy);
    assertThat(policy.exists()).isFalse();
  }
}
