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
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Path validation and real macOS Seatbelt tests for the opt-in worker policy. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerSandboxPolicyTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private Path root;
  private Path worker;
  private Path sibling;
  private Path host;
  private Path workspace;
  private Path executable;
  private Path policy;
  private Path stdout;
  private Path stderr;

  @Before
  public void setUp() throws Exception {
    JavaIoFileSystem fs = new JavaIoFileSystem(DigestHashFunction.SHA256);
    root = fs.getPath(temporaryFolder.newFolder().getAbsolutePath()).resolveSymbolicLinks();
    worker = root.getChild("worker");
    sibling = root.getChild("sibling");
    host = root.getChild("host");
    workspace = root.getChild("workspace");
    worker.createDirectory();
    sibling.createDirectory();
    host.createDirectory();
    workspace.createDirectory();
    executable = worker.getChild("worker-sh");
    FileSystemUtils.writeContentAsLatin1(executable, "#!/bin/sh\nexec /bin/sh \"$@\"\n");
    executable.setExecutable(true);
    policy = worker.getChild("worker.sb");
    stdout = worker.getChild("stdout");
    stderr = worker.getChild("stderr");
  }

  private void writePolicy() throws IOException {
    DarwinCloneWorkerSandboxPolicy.write(policy, worker, host, workspace, executable, stdout, stderr);
  }

  private void writeOneShotPolicy(Path config, boolean cloned, boolean allowNetwork)
      throws IOException {
    DarwinSandboxedSpawnRunner.writeConfig(
        config, Set.of(worker), Set.of(), allowNetwork,
        /* statisticsPath= */ null, cloned ? host : null, cloned ? workspace : null,
        cloned ? worker : null, cloned ? new FileOutErr(stdout, stderr) : null,
        cloned ? executable : null, root);
  }

  @Test
  public void oneShotNetworkPolicyPreservesLegacyAndExplicitNetworkAccess() throws Exception {
    Path legacy = worker.getChild("legacy.sb");
    Path cloned = worker.getChild("cloned.sb");
    Path enabled = worker.getChild("enabled.sb");
    writeOneShotPolicy(legacy, /* cloned= */ false, /* allowNetwork= */ false);
    writeOneShotPolicy(cloned, /* cloned= */ true, /* allowNetwork= */ false);
    writeOneShotPolicy(enabled, /* cloned= */ true, /* allowNetwork= */ true);

    String legacyText = FileSystemUtils.readContent(legacy, UTF_8);
    assertThat(legacyText).contains("(deny network*)");
    assertThat(legacyText).contains("(allow network* (remote ip \"localhost:*\"))");
    assertThat(legacyText).contains("(allow network* (local unix-socket))");
    assertThat(legacyText).contains("(allow network* (remote unix-socket))");
    String clonedText = FileSystemUtils.readContent(cloned, UTF_8);
    assertThat(clonedText).contains("(deny network*)");
    assertThat(clonedText).doesNotContain("(allow network");
    String enabledText = FileSystemUtils.readContent(enabled, UTF_8);
    assertThat(enabledText).doesNotContain("(deny network*)");
  }

  @Test
  public void clonedOneShotCannotReadUndeclaredFileThroughLoopbackServer() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path secret = host.getChild("undeclared-secret");
    FileSystemUtils.writeContentAsLatin1(secret, "host-only-secret\n");
    Path legacy = worker.getChild("legacy.sb");
    Path cloned = worker.getChild("cloned.sb");
    Path enabled = worker.getChild("enabled.sb");
    writeOneShotPolicy(legacy, /* cloned= */ false, /* allowNetwork= */ false);
    writeOneShotPolicy(cloned, /* cloned= */ true, /* allowNetwork= */ false);
    writeOneShotPolicy(enabled, /* cloned= */ true, /* allowNetwork= */ true);

    // Check that a policy/exec failure cannot be mistaken for a denied connection.
    Process bootstrap =
        new ProcessBuilder("/usr/bin/sandbox-exec", "-f", cloned.getPathString(),
            "/bin/sh", "-c", "exit 0")
            .redirectError(stderr.getPathFile())
            .start();
    int bootstrapExitCode = bootstrap.waitFor();
    assertWithMessage("sandbox-exec stderr: %s", FileSystemUtils.readContent(stderr, UTF_8))
        .that(bootstrapExitCode).isEqualTo(0);

    try (ServerSocket listener = new ServerSocket(0, 2, InetAddress.getLoopbackAddress())) {
      listener.setSoTimeout(5000);
      FutureTask<Void> server =
          new FutureTask<>(
              () -> {
                for (int i = 0; i < 2; i++) {
                  try (Socket client = listener.accept()) {
                    client.getOutputStream().write(FileSystemUtils.readContent(secret));
                  }
                }
                return null;
              });
      Thread serverThread = new Thread(server, "one-shot-loopback-file-server");
      serverThread.setDaemon(true);
      serverThread.start();

      String port = Integer.toString(listener.getLocalPort());
      for (Path config : List.of(legacy, cloned, enabled)) {
        Process probe =
            new ProcessBuilder(
                    "/usr/bin/sandbox-exec", "-f", config.getPathString(),
                    "/usr/bin/nc", "-v", "-G", "1", "-w", "2", "127.0.0.1", port)
                .redirectOutput(stdout.getPathFile())
                .redirectError(stderr.getPathFile())
                .start();
        int exitCode = probe.waitFor();
        if (config.equals(cloned)) {
          assertThat(exitCode).isNotEqualTo(0);
          assertThat(FileSystemUtils.readContent(stdout, UTF_8)).isEmpty();
          assertThat(FileSystemUtils.readContent(stderr, UTF_8))
              .contains("Operation not permitted");
        } else {
          assertWithMessage("sandbox-exec stderr: %s", FileSystemUtils.readContent(stderr, UTF_8))
              .that(exitCode).isEqualTo(0);
          assertThat(FileSystemUtils.readContent(stdout, UTF_8)).isEqualTo("host-only-secret\n");
        }
      }
      server.get(5, TimeUnit.SECONDS);
    }
  }

  @Test
  public void policyHasNoHostOrBroadTempGrantAndNoNetworkException() throws Exception {
    writePolicy();
    String text = FileSystemUtils.readContent(policy, UTF_8);
    assertThat(text).contains("(allow file-read* (literal \"" + executable + "\"))");
    assertThat(text).contains("(deny file-read* (subpath \"/\"))");
    assertThat(text).contains("(deny file-read*\n    (subpath \"" + host + "\")");
    assertThat(text).doesNotContain("(allow file-read* (subpath \"/private/tmp\"))");
    assertThat(text).doesNotContain("(allow network*");
    assertThat(text).doesNotContain("(allow network-bind");
    assertThat(text)
        .endsWith(
            "(deny network*)\n(deny process-exec (literal \"/bin/ps\"))\n"
                + "(deny file-write* (literal \"" + executable + "\"))\n");
  }

  @Test
  public void rejectsOverlappingHostRootsWithoutWritingPolicy() throws Exception {
    worker.getChild("nested").createDirectory();
    for (Path denied : new Path[] {worker, worker.getChild("nested"), root}) {
      assertThrows(
          IOException.class,
          () -> DarwinCloneWorkerSandboxPolicy.write(
              policy, worker, host, denied, executable, stdout, stderr));
      assertThat(policy.exists()).isFalse();
    }
    Path alias = root.getChild("host-alias");
    alias.createSymbolicLink(root.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            policy, worker, alias, workspace, executable, stdout, stderr));
    assertThat(policy.exists()).isFalse();
  }

  @Test
  public void rejectsSymlinkedRootExecutableLogsAndPolicy() throws Exception {
    Path alias = root.getChild("worker-alias");
    alias.createSymbolicLink(worker.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            alias.getChild("worker.sb"), alias, host, workspace,
            alias.getChild("worker-sh"), alias.getChild("stdout"), alias.getChild("stderr")));
    Path linkedExecutable = worker.getChild("linked-sh");
    linkedExecutable.createSymbolicLink(executable.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            policy, worker, host, workspace, linkedExecutable, stdout, stderr));
    Path linkedLog = worker.getChild("linked-log");
    linkedLog.createSymbolicLink(host.getChild("host-secret").asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            policy, worker, host, workspace, executable, linkedLog, stderr));
    policy.createSymbolicLink(host.getChild("host-secret").asFragment());
    assertThrows(IOException.class, this::writePolicy);
    assertThat(host.getChild("host-secret").exists()).isFalse();
  }

  @Test
  public void rejectsPathsOutsidePrivateRootOrThroughAliasedParent() throws Exception {
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            policy, worker, host, workspace, executable, host.getChild("stdout"), stderr));
    Path alias = worker.getChild("alias");
    alias.createSymbolicLink(sibling.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerSandboxPolicy.write(
            policy, worker, host, workspace, executable, alias.getChild("stdout"), stderr));
    assertThat(policy.exists()).isFalse();
  }

  @Test
  public void rejectsHardlinkedExecutableAndLogBeforeWritingPolicy() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path hostAlias = host.getChild("tool-alias").getPathFile().toPath();
    Files.createLink(hostAlias, executable.getPathFile().toPath());
    IOException executableFailure = assertThrows(IOException.class, this::writePolicy);
    assertThat(executableFailure).hasMessageThat().contains("hardlink alias");
    assertThat(policy.exists()).isFalse();
    Files.delete(hostAlias);

    Path hostLog = host.getChild("host-log");
    FileSystemUtils.writeContentAsLatin1(hostLog, "unchanged\n");
    Files.createLink(stdout.getPathFile().toPath(), hostLog.getPathFile().toPath());
    IOException logFailure = assertThrows(IOException.class, this::writePolicy);
    assertThat(logFailure).hasMessageThat().contains("hardlink alias");
    assertThat(policy.exists()).isFalse();
    assertThat(FileSystemUtils.readContent(hostLog, UTF_8)).isEqualTo("unchanged\n");
  }

  private void writeReadOnlyPolicy(
      Path inputs, Path tools, Path out, Path tmp, Path logs, Path execroot)
      throws IOException {
    writeReadOnlyPolicy(inputs, tools, out, tmp, logs, execroot, workspace);
  }

  private void writeReadOnlyPolicy(
      Path inputs, Path tools, Path out, Path tmp, Path logs, Path execroot,
      Path hostWorkspace) throws IOException {
    executable.delete();
    for (Path compartment : List.of(inputs, tools, out, tmp, logs, execroot)) {
      compartment.createDirectory();
    }
    execroot.getChild("_main").createDirectory();
    Path privateExecutable = tools.getChild("worker-sh");
    FileSystemUtils.writeContentAsLatin1(privateExecutable, "#!/bin/sh\nexit 0\n");
    privateExecutable.setExecutable(true);
    DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
        policy,
        worker,
        host,
        hostWorkspace,
        inputs,
        tools,
        out,
        tmp,
        logs,
        execroot,
        privateExecutable,
        logs.getChild("stdout"),
        logs.getChild("stderr"));
  }

  @Test
  public void readOnlyPolicyDeniesHostThroughDataVolumeAlias() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path secret = host.getChild("secret");
    FileSystemUtils.writeContentAsLatin1(secret, "host-secret\n");
    java.nio.file.Path dataAlias =
        java.nio.file.Path.of("/System/Volumes/Data" + secret.getPathString());
    assumeTrue(Files.exists(dataAlias));
    Path inputs = worker.getChild("inputs");
    Path tools = worker.getChild("tools");
    Path out = worker.getChild("out");
    Path tmp = worker.getChild("tmp");
    Path logs = worker.getChild("logs");
    Path execroot = worker.getChild("execroot");
    writeReadOnlyPolicy(inputs, tools, out, tmp, logs, execroot, null);
    Path privateFile = inputs.getChild("declared");
    FileSystemUtils.writeContentAsLatin1(privateFile, "private\n");

    Process allowed =
        new ProcessBuilder("/usr/bin/sandbox-exec", "-f", policy.getPathString(),
            "/bin/cat", privateFile.getPathString()).start();
    assertThat(allowed.waitFor()).isEqualTo(0);
    Process denied =
        new ProcessBuilder("/usr/bin/sandbox-exec", "-f", policy.getPathString(),
            "/bin/cat", dataAlias.toString()).start();
    assertThat(denied.waitFor()).isNotEqualTo(0);
    assertThat(new String(denied.getErrorStream().readAllBytes(), UTF_8))
        .contains("Operation not permitted");
  }

  @Test
  public void readOnlyPolicyDeniesDirectAndTmpSymlinkToolWrites() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path inputs = worker.getChild("inputs");
    Path tools = worker.getChild("tools");
    Path out = worker.getChild("out");
    Path tmp = worker.getChild("tmp");
    Path logs = worker.getChild("logs");
    Path execroot = worker.getChild("execroot");
    writeReadOnlyPolicy(inputs, tools, out, tmp, logs, execroot);
    Path tool = tools.getChild("data.txt");
    FileSystemUtils.writeContentAsLatin1(tool, "original\n");
    Path alias = tmp.getChild("tool-alias");
    alias.createSymbolicLink(tool.asFragment());
    Path allowed = tmp.getChild("allowed.txt");

    Process process =
        new ProcessBuilder(
                "/usr/bin/sandbox-exec", "-f", policy.getPathString(), "/bin/sh", "-c",
                "if printf bad >> \"$1\" 2>/dev/null; then exit 41; fi; "
                    + "if printf bad >> \"$2\" 2>/dev/null; then exit 42; fi; "
                    + "printf allowed > \"$3\"",
                "sh", tool.getPathString(), alias.getPathString(), allowed.getPathString())
            .start();
    int exitCode = process.waitFor();
    assertWithMessage(
            "sandbox-exec stderr: %s", new String(process.getErrorStream().readAllBytes(), UTF_8))
        .that(exitCode)
        .isEqualTo(0);
    assertThat(alias.isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContent(tool, UTF_8)).isEqualTo("original\n");
    assertThat(FileSystemUtils.readContent(allowed, UTF_8)).isEqualTo("allowed");
  }

  @Test
  public void readOnlyPolicyRejectsSwappedInputsAndOutBeforeWritingPolicy() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path inputs = worker.getChild("inputs");
    Path tools = worker.getChild("tools");
    Path out = worker.getChild("out");
    Path tmp = worker.getChild("tmp");
    Path logs = worker.getChild("logs");
    Path execroot = worker.getChild("execroot");
    writeReadOnlyPolicy(inputs, tools, out, tmp, logs, execroot);
    assertThat(policy.exists()).isTrue();
    policy.delete();

    IOException failure =
        assertThrows(
            IOException.class,
            () ->
                DarwinCloneWorkerSandboxPolicy.writeReadOnlyInputs(
                    policy, worker, host, workspace, out, tools, inputs, tmp, logs, execroot,
                    tools.getChild("worker-sh"), logs.getChild("stdout"), logs.getChild("stderr")));
    assertThat(failure).hasMessageThat().contains("inputs compartment");
    assertThat(policy.exists()).isFalse();
  }

  @Test
  public void readOnlyPolicyRejectsMisnamedTmpRootBeforeWritingPolicy() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path inputs = worker.getChild("inputs");
    Path tools = worker.getChild("tools");
    Path out = worker.getChild("out");
    Path logs = worker.getChild("logs");
    Path execroot = worker.getChild("execroot");
    Path scratch = worker.getChild("scratch");

    IOException failure =
        assertThrows(
            IOException.class,
            () -> writeReadOnlyPolicy(inputs, tools, out, scratch, logs, execroot));
    assertThat(failure).hasMessageThat().contains("tmp compartment");
    assertThat(policy.exists()).isFalse();
  }

  private void runWorker(String script, String... args) throws Exception {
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
            .directory(worker.getPathFile())
            .redirectOutput(stdout.getPathFile())
            .redirectError(stderr.getPathFile())
            .start();
    int exitCode = process.waitFor();
    // sandbox_apply failures (for example exit 71) must never count as a denied probe passing.
    assertWithMessage("sandbox-exec stderr: %s", FileSystemUtils.readContent(stderr, UTF_8))
        .that(exitCode)
        .isEqualTo(0);
  }

  @Test
  public void legacyPolicyDeniesPrivateCloneOutputStageDespiteWritableTemp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path privateStage = root.getRelative("darwin-clone-private/stage");
    privateStage.createDirectoryAndParents();
    Path stagedFile = privateStage.getChild("result.txt");
    FileSystemUtils.writeContentAsLatin1(stagedFile, "private\n");
    Path alias = worker.getChild("stage-alias");
    alias.createSymbolicLink(privateStage.asFragment());
    Path allowed = worker.getChild("allowed.txt");
    FileSystemUtils.writeContentAsLatin1(allowed, "allowed\n");
    Path moved = worker.getChild("moved.txt");
    DarwinSandboxedSpawnRunner.writeConfig(
        policy, Set.of(root), Set.of(), /* allowNetwork= */ false,
        /* statisticsPath= */ null, /* hostExecRoot= */ null,
        /* hostWorkspace= */ null, /* sandboxPath= */ null,
        /* outErr= */ null, /* cloneProcessWrapper= */ null, root);

    runWorker(
        "/bin/mv \"$4\" \"$5\" || exit 40; "
            + "if /bin/cat \"$1\" >/dev/null 2>&1; then exit 41; fi; "
            + "if /bin/cat \"$2\" >/dev/null 2>&1; then exit 42; fi; "
            + "if printf escaped > \"$1\" 2>/dev/null; then exit 43; fi; "
            + "if /bin/mv \"$3\" \"$6\" 2>/dev/null; then exit 44; fi; "
            + "test \"$(/bin/cat \"$5\")\" = allowed",
        stagedFile.getPathString(), alias.getRelative("result.txt").getPathString(),
        privateStage.getParentDirectory().getPathString(), allowed.getPathString(),
        moved.getPathString(), root.getChild("relocated").getPathString());
    assertThat(FileSystemUtils.readContent(stagedFile, UTF_8)).isEqualTo("private\n");
  }

  @Test
  public void clonePolicyDeniesSiblingPrivateOutputStage() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path privateRoot = root.getChild("darwin-clone-private");
    privateRoot.createDirectory();
    Path privateWorker = privateRoot.getChild("worker");
    worker.renameTo(privateWorker);
    worker = privateWorker;
    executable = worker.getChild("worker-sh");
    policy = worker.getChild("worker.sb");
    stdout = worker.getChild("stdout");
    stderr = worker.getChild("stderr");
    Path privateStage = privateRoot.getChild("stage");
    privateStage.createDirectoryAndParents();
    Path stagedFile = privateStage.getChild("result.txt");
    FileSystemUtils.writeContentAsLatin1(stagedFile, "private\n");
    Path alias = worker.getChild("stage-alias");
    alias.createSymbolicLink(privateStage.asFragment());
    Path allowed = worker.getChild("allowed.txt");
    DarwinSandboxedSpawnRunner.writeConfig(
        policy, Set.of(root), Set.of(), /* allowNetwork= */ false,
        /* statisticsPath= */ null, host, workspace, worker,
        new FileOutErr(stdout, stderr), executable, root);

    runWorker(
        "if /bin/cat \"$1\" >/dev/null 2>&1; then exit 41; fi; "
            + "if /bin/cat \"$2\" >/dev/null 2>&1; then exit 42; fi; "
            + "if printf escaped > \"$1\" 2>/dev/null; then exit 43; fi; "
            + "if /bin/mv \"$3\" \"$4\" 2>/dev/null; then exit 44; fi; "
            + "printf allowed > \"$5\"",
        stagedFile.getPathString(), alias.getRelative("result.txt").getPathString(),
        privateStage.getParentDirectory().getPathString(), root.getChild("relocated").getPathString(),
        allowed.getPathString());
    assertThat(FileSystemUtils.readContent(stagedFile, UTF_8)).isEqualTo("private\n");
    assertThat(FileSystemUtils.readContent(allowed, UTF_8)).isEqualTo("allowed");
  }

  @Test
  public void privateShellAndSeatbeltBootstrap() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Process plain = new ProcessBuilder(executable.getPathString(), "-c", "exit 0").start();
    assertThat(plain.waitFor()).isEqualTo(0);
    writePolicy();
    Process systemShell =
        new ProcessBuilder(
                "/usr/bin/sandbox-exec", "-f", policy.getPathString(),
                "/bin/sh", "-c", "exit 0")
            .redirectError(stderr.getPathFile())
            .start();
    int exitCode = systemShell.waitFor();
    assertWithMessage("system shell sandbox stderr: %s", FileSystemUtils.readContent(stderr, UTF_8))
        .that(exitCode)
        .isEqualTo(0);
    runWorker("exit 0");
  }

  @Test
  public void seatbeltBlocksLegacyUnsandboxedPsException() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    writePolicy();
    Process process =
        new ProcessBuilder(
                "/usr/bin/sandbox-exec", "-f", policy.getPathString(), "/bin/ps", "-p", "1")
            .redirectError(stderr.getPathFile())
            .start();
    assertThat(process.waitFor()).isNotEqualTo(0);
    assertThat(FileSystemUtils.readContent(stderr, UTF_8)).contains("execvp()");
  }

  @Test
  public void seatbeltDeniesOutboundLoopback() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    writePolicy();
    try (ServerSocket listener = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
      String port = Integer.toString(listener.getLocalPort());
      String[] nc = {"/usr/bin/nc", "-G", "1", "-z", "-v", "127.0.0.1", port};
      Process control = new ProcessBuilder(nc).start();
      assertThat(control.waitFor()).isEqualTo(0);
      listener.accept().close();

      List<String> command =
          new ArrayList<>(List.of("/usr/bin/sandbox-exec", "-f", policy.getPathString()));
      command.addAll(List.of(nc));
      Process denied =
          new ProcessBuilder(command)
              .redirectError(stderr.getPathFile())
              .start();
      assertThat(denied.waitFor()).isNotEqualTo(0);
      assertThat(FileSystemUtils.readContent(stderr, UTF_8)).contains("Operation not permitted");
    }
  }

  @Test
  public void seatbeltDeniesDirectAndRuntimeSymlinkHostReads() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path secret = host.getChild("secret");
    FileSystemUtils.writeContentAsLatin1(secret, "host-secret\n");
    Path link = worker.getChild("late-link");
    Path privateInput = privateFile();
    writePolicy();
    runWorker(
        "if /bin/cat \"$1\" >/dev/null 2>&1; then exit 41; fi; "
            + "/bin/ln -s \"$1\" \"$2\" || exit 44; "
            + "if /bin/cat \"$2\" >/dev/null 2>&1; then exit 42; fi; "
            + "test \"$(/bin/cat \"$3\")\" = private",
        secret.getPathString(), link.getPathString(), privateInput.getPathString());
    assertThat(link.isSymbolicLink()).isTrue();
  }

  private Path privateFile() throws IOException {
    Path file = worker.getChild("private-input");
    FileSystemUtils.writeContentAsLatin1(file, "private\n");
    return file;
  }

  @Test
  public void seatbeltDeniesSiblingReadAndHostOrSiblingWrites() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path other = sibling.getChild("secret");
    FileSystemUtils.writeContentAsLatin1(other, "sibling-secret\n");
    Path hostWrite = host.getChild("forbidden");
    Path siblingWrite = sibling.getChild("forbidden");
    Path privateWrite = worker.getChild("allowed");
    writePolicy();
    runWorker(
        "if /bin/cat \"$1\" >/dev/null 2>&1; then exit 41; fi; "
            + "if printf bad > \"$2\" 2>/dev/null; then exit 42; fi; "
            + "if printf bad > \"$3\" 2>/dev/null; then exit 43; fi; "
            + "printf good > \"$4\"",
        other.getPathString(), hostWrite.getPathString(), siblingWrite.getPathString(),
        privateWrite.getPathString());
    assertThat(hostWrite.exists()).isFalse();
    assertThat(siblingWrite.exists()).isFalse();
    assertThat(FileSystemUtils.readContent(privateWrite, UTF_8)).isEqualTo("good");
  }

  @Test
  public void seatbeltDeniesHostAndSiblingExecution() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path hostTool = host.getChild("tool");
    Path siblingTool = sibling.getChild("tool");
    FileSystemUtils.writeContentAsLatin1(hostTool, "#!/bin/sh\nexit 0\n");
    FileSystemUtils.writeContentAsLatin1(siblingTool, "#!/bin/sh\nexit 0\n");
    hostTool.setExecutable(true);
    siblingTool.setExecutable(true);
    writePolicy();
    runWorker(
        "if \"$1\" -c 'exit 0' 2>/dev/null; then exit 41; fi; "
            + "if \"$2\" -c 'exit 0' 2>/dev/null; then exit 42; fi; "
            + "\"$3\" -c 'exit 0'",
        hostTool.getPathString(), siblingTool.getPathString(), executable.getPathString());
  }

  @Test
  public void seatbeltProtectsWorkerExecutableFromDirectAndAliasWrites() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    byte[] original = FileSystemUtils.readContent(executable);
    Path symlink = worker.getChild("executable-link");
    Path hardlink = worker.getChild("executable-hardlink");
    writePolicy();
    runWorker(
        "if printf bad >> \"$1\" 2>/dev/null; then exit 41; fi; "
            + "/bin/ln -s \"$1\" \"$2\" || exit 44; "
            + "if printf bad >> \"$2\" 2>/dev/null; then exit 42; fi; "
            + "if /bin/ln \"$1\" \"$3\" 2>/dev/null; then "
            + "if printf bad >> \"$3\" 2>/dev/null; then exit 43; fi; fi",
        executable.getPathString(), symlink.getPathString(), hardlink.getPathString());
    assertThat(FileSystemUtils.readContent(executable)).isEqualTo(original);
  }
}
