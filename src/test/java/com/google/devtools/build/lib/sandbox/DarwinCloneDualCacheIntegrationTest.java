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
import static org.junit.Assume.assumeTrue;
import static org.mockito.AdditionalAnswers.delegatesTo;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SpawnRunnerTestUtil.SpawnExecutionContextForTesting;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import java.nio.file.Files;
import java.time.Duration;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** End-to-end Seatbelt coverage; this test must not run inside Bazel's Darwin sandbox. */
@RunWith(JUnit4.class)
public final class DarwinCloneDualCacheIntegrationTest extends SandboxedSpawnRunnerTestCase {
  private static final TreeDeleter treeDeleter = new SynchronousTreeDeleter();

  private String oldSandboxExec;

  @Before
  public void useRealSandboxExec() {
    oldSandboxExec = DarwinSandboxedSpawnRunner.sandboxExecBinary;
    DarwinSandboxedSpawnRunner.sandboxExecBinary = "/usr/bin/sandbox-exec";
  }

  @After
  public void restoreSandboxExec() {
    DarwinSandboxedSpawnRunner.sandboxExecBinary = oldSandboxExec;
  }

  @Test
  public void pairedCachedLauncherAndRuntimeExecuteUnderRealSandbox() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    assumeTrue(
        Files.getFileStore(testRoot.getPathFile().toPath()).type().equalsIgnoreCase("apfs"));
    addOptions("--experimental_darwin_sandbox_clone_inputs");
    CommandEnvironment commandEnvironment = runtimeWrapper.newCommand();
    commandEnvironment
        .getLocalResourceManager()
        .setAvailableResources(LocalHostCapacity.getLocalHostCapacity());
    Path execRoot = commandEnvironment.getExecRoot();
    execRoot.createDirectory();
    SpawnRunnerTestUtil.copyProcessWrapperIntoPath(execRoot);
    Path sandboxBase = testRoot.resolveSymbolicLinks().getChild("paired-cache-sandbox");
    sandboxBase.createDirectory();

    Path tools = execRoot.getChild("tools");
    tools.createDirectory();
    Path launcher = tools.getChild("launcher");
    FileSystemUtils.writeContentAsLatin1(
        launcher,
        "#!/bin/sh\n"
            + "set -eu\n"
            + "private_root=$(pwd -P)\n"
            + "if [ \"$3\" = paired ]; then\n"
            + "  [ \"${BAZEL_DARWIN_CLONE_ORIGINAL_EXECUTABLE:-}\" = \"$private_root/tools/launcher\" ] || exit 41\n"
            + "  [ -n \"${BAZEL_DARWIN_CLONE_CACHED_RUNTIME:-}\" ] || exit 42\n"
            + "  [ \"$BAZEL_DARWIN_CLONE_CACHED_RUNTIME\" != \"$private_root/tools/runtime\" ] || exit 43\n"
            + "  printf '%s\n' \"$BAZEL_DARWIN_CLONE_ORIGINAL_EXECUTABLE\" > \"$1.original\"\n"
            + "  printf '%s\n' \"$BAZEL_DARWIN_CLONE_CACHED_RUNTIME\" > \"$1.runtime\"\n"
            + "  printf '%s\n' \"$0\" > \"$1.executable\"\n"
            + "else\n"
            + "  [ -z \"${BAZEL_DARWIN_CLONE_ORIGINAL_EXECUTABLE:-}\" ] || exit 44\n"
            + "  [ -z \"${BAZEL_DARWIN_CLONE_CACHED_RUNTIME:-}\" ] || exit 45\n"
            + "  if [ \"$3\" = launcher-only ]; then printf '%s\n' \"$0\" > \"$1.executable\"; fi\n"
            + "fi\n"
            + "original=${BAZEL_DARWIN_CLONE_ORIGINAL_EXECUTABLE:-$private_root/tools/launcher}\n"
            + "runtime=${BAZEL_DARWIN_CLONE_CACHED_RUNTIME:-$private_root/tools/runtime}\n"
            + "\"$runtime\" \"$original.runfiles/payload.txt\" \"$1\" || exit 46\n"
            + "/bin/ln -s \"$2\" host-alias || exit 47\n"
            + "if /bin/cat host-alias/secret >/dev/null 2>&1; then exit 48; fi\n");
    launcher.setExecutable(true);
    Path runtime = tools.getChild("runtime");
    FileSystemUtils.writeContentAsLatin1(runtime, "#!/bin/sh\n/bin/cat \"$1\" > \"$2\"\n");
    runtime.setExecutable(true);
    Path runfiles = tools.getChild("launcher.runfiles");
    runfiles.createDirectory();
    Path payload = runfiles.getChild("payload.txt");
    FileSystemUtils.writeContentAsLatin1(payload, "declared payload\n");
    Path hostRoot = execRoot.getChild("undeclared-host-root");
    hostRoot.createDirectory();
    FileSystemUtils.writeContentAsLatin1(hostRoot.getChild("secret"), "host secret\n");

    ActionInput launcherInput = ActionInputHelper.fromPath("tools/launcher");
    ActionInput runtimeInput = ActionInputHelper.fromPath("tools/runtime");
    ActionInput payloadInput = ActionInputHelper.fromPath("tools/launcher.runfiles/payload.txt");
    InputMetadataProvider metadata = mock(InputMetadataProvider.class);
    when(metadata.getInputMetadata(launcherInput))
        .thenReturn(FileArtifactValue.createForTesting(launcher));
    when(metadata.getInputMetadata(runtimeInput))
        .thenReturn(FileArtifactValue.createForTesting(runtime));
    DarwinSandboxedSpawnRunner runner =
        new DarwinSandboxedSpawnRunner(commandEnvironment, sandboxBase, treeDeleter);

    Spawn ordinary =
        new SpawnBuilder("tools/launcher", "ordinary.out", hostRoot.getPathString(), "ordinary")
            .withInputs(launcherInput, runtimeInput, payloadInput)
            .withTools(launcherInput, runtimeInput)
            .withOutput("ordinary.out")
            .build();
    FileOutErr ordinaryOutErr =
        new FileOutErr(testRoot.getChild("ordinary-stdout"), testRoot.getChild("ordinary-stderr"));
    SpawnExecutionContext ordinaryContext =
        mock(
            SpawnExecutionContext.class,
            delegatesTo(
                new SpawnExecutionContextForTesting(
                    ordinary, ordinaryOutErr, Duration.ofMinutes(1))));
    doReturn(metadata).when(ordinaryContext).getInputMetadataProvider();
    doReturn(1).when(ordinaryContext).getId();
    SpawnResult ordinaryResult = runner.exec(ordinary, ordinaryContext);
    assertWithMessage(
            "ordinary exit=%s stderr=%s",
            ordinaryResult.exitCode(),
            FileSystemUtils.readContentAsLatin1(ordinaryOutErr.getErrorPath()))
        .that(ordinaryResult.status())
        .isEqualTo(Status.SUCCESS);

    Spawn paired =
        new SpawnBuilder("tools/launcher", "paired.out", hostRoot.getPathString(), "paired")
            .withInputs(launcherInput, runtimeInput, payloadInput)
            .withTools(launcherInput, runtimeInput)
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "tools/runtime")
            .withOutputs(
                "paired.out", "paired.out.original", "paired.out.runtime", "paired.out.executable")
            .build();
    FileOutErr pairedOutErr =
        new FileOutErr(testRoot.getChild("paired-stdout"), testRoot.getChild("paired-stderr"));
    SpawnExecutionContext pairedContext =
        mock(
            SpawnExecutionContext.class,
            delegatesTo(
                new SpawnExecutionContextForTesting(paired, pairedOutErr, Duration.ofMinutes(1))));
    doReturn(metadata).when(pairedContext).getInputMetadataProvider();
    doReturn(2).when(pairedContext).getId();
    SpawnResult pairedResult = runner.exec(paired, pairedContext);
    assertWithMessage(
            "paired exit=%s stderr=%s",
            pairedResult.exitCode(),
            FileSystemUtils.readContentAsLatin1(pairedOutErr.getErrorPath()))
        .that(pairedResult.status())
        .isEqualTo(Status.SUCCESS);

    Spawn launcherOnly =
        new SpawnBuilder(
                "tools/launcher", "launcher-only.out", hostRoot.getPathString(), "launcher-only")
            .withInputs(launcherInput, runtimeInput, payloadInput)
            .withTools(launcherInput, runtimeInput)
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .withOutputs("launcher-only.out", "launcher-only.out.executable")
            .build();
    FileOutErr launcherOnlyOutErr =
        new FileOutErr(
            testRoot.getChild("launcher-only-stdout"), testRoot.getChild("launcher-only-stderr"));
    SpawnExecutionContext launcherOnlyContext =
        mock(
            SpawnExecutionContext.class,
            delegatesTo(
                new SpawnExecutionContextForTesting(
                    launcherOnly, launcherOnlyOutErr, Duration.ofMinutes(1))));
    doReturn(metadata).when(launcherOnlyContext).getInputMetadataProvider();
    doReturn(3).when(launcherOnlyContext).getId();
    SpawnResult launcherOnlyResult = runner.exec(launcherOnly, launcherOnlyContext);
    assertWithMessage(
            "launcher-only exit=%s stderr=%s",
            launcherOnlyResult.exitCode(),
            FileSystemUtils.readContentAsLatin1(launcherOnlyOutErr.getErrorPath()))
        .that(launcherOnlyResult.status())
        .isEqualTo(Status.SUCCESS);

    assertThat(FileSystemUtils.readContentAsLatin1(execRoot.getChild("ordinary.out")))
        .isEqualTo("declared payload\n");
    assertThat(FileSystemUtils.readContentAsLatin1(execRoot.getChild("paired.out")))
        .isEqualTo(FileSystemUtils.readContentAsLatin1(execRoot.getChild("ordinary.out")));
    assertThat(FileSystemUtils.readContentAsLatin1(execRoot.getChild("launcher-only.out")))
        .isEqualTo(FileSystemUtils.readContentAsLatin1(execRoot.getChild("ordinary.out")));
    String cachePrefix =
        commandEnvironment.getOutputBase().resolveSymbolicLinks().getRelative(
            DarwinCloneExecutableCache.CACHE_DIR).getPathString() + "/";
    assertThat(FileSystemUtils.readContentAsLatin1(execRoot.getChild("launcher-only.out.executable")))
        .startsWith(cachePrefix);
    Path originalPath =
        sandboxBase.getRelative("darwin-sandbox/2/execroot/" + execRoot.getBaseName()
            + "/tools/launcher");
    assertThat(FileSystemUtils.readContentAsLatin1(execRoot.getChild("paired.out.original")))
        .isEqualTo(originalPath.getPathString() + "\n");
    String cachedLauncher =
        FileSystemUtils.readContentAsLatin1(execRoot.getChild("paired.out.executable")).trim();
    String cachedRuntime =
        FileSystemUtils.readContentAsLatin1(execRoot.getChild("paired.out.runtime")).trim();
    assertThat(cachedLauncher).startsWith(cachePrefix);
    assertThat(cachedLauncher).isNotEqualTo(originalPath.getPathString());
    assertThat(cachedRuntime).startsWith(cachePrefix);
    assertThat(cachedRuntime).isNotEqualTo(runtime.getPathString());
    assertThat(cachedLauncher).isNotEqualTo(cachedRuntime);
    assertThat(FileSystemUtils.readContentAsLatin1(hostRoot.getChild("secret")))
        .isEqualTo("host secret\n");
  }
}
