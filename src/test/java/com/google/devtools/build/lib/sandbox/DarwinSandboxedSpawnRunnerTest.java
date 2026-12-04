// Copyright 2022 The Bazel Authors. All rights reserved.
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
import com.google.common.collect.ImmutableSet;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.ParamFileActionInput;
import com.google.devtools.build.lib.actions.ParameterFile.ParameterFileType;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SpawnRunnerTestUtil.SpawnExecutionContextForTesting;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests for {@link DarwinSandboxedSpawnRunner}.
 *
 * <p>These tests do not require macOS to run because we have no easy means of expressing that
 * requirement. Instead, we just implement "unit-like" tests by mocking out the tools that this
 * spawn runner requires and rely on our shell-level integration tests to validate this properly.
 */
@RunWith(JUnit4.class)
public final class DarwinSandboxedSpawnRunnerTest extends SandboxedSpawnRunnerTestCase {

  /** Tree deleter to use by default for all tests. */
  private static final TreeDeleter treeDeleter = new SynchronousTreeDeleter();

  /** Environment for the running test. */
  private CommandEnvironment commandEnvironment;

  /** Path to the base of the sandbox to pass to the spawn runner. */
  private Path sandboxBase;

  /** Location of the real {@code sandbox-exec} binary; saved while the test is running. */
  private String oldSandboxExec;

  @Before
  public void setUp() throws Exception {
    commandEnvironment = runtimeWrapper.newCommand();
    commandEnvironment
        .getLocalResourceManager()
        .setAvailableResources(LocalHostCapacity.getLocalHostCapacity());

    Path execRoot = commandEnvironment.getExecRoot();
    execRoot.createDirectory();
    SpawnRunnerTestUtil.copyProcessWrapperIntoPath(execRoot);

    sandboxBase = execRoot.getRelative("sandbox");
    sandboxBase.createDirectory();

    // The mock sandbox-exec just executes the given command and returns its output.
    Path sandboxExec = execRoot.getRelative("sandbox-exec");
    FileSystemUtils.writeContentAsLatin1(sandboxExec,
        "#!/bin/sh\n"
        + "shift\n"  // Skip -f flag.
        + "shift\n"  // Skip target of -f flag.
        + "exec \"$@\"\n");  // Remaining arguments are the process-wrapper's ones.
    sandboxExec.setExecutable(true);
    oldSandboxExec = DarwinSandboxedSpawnRunner.sandboxExecBinary;
    DarwinSandboxedSpawnRunner.sandboxExecBinary = sandboxExec.toString();
  }

  @After
  public void tearDown() {
    DarwinSandboxedSpawnRunner.sandboxExecBinary = oldSandboxExec;
  }

  private void doSimpleExecutionTest(DarwinSandboxedSpawnRunner runner) throws Exception {
    Spawn spawn = new SpawnBuilder("/bin/sh", "-c", "exit 42").build();

    FileOutErr fileOutErr =
        new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));
    SpawnExecutionContextForTesting policy =
        new SpawnExecutionContextForTesting(spawn, fileOutErr, Duration.ofMinutes(1));

    SpawnResult spawnResult = runner.exec(spawn, policy);

    assertThat(spawnResult.status()).isEqualTo(SpawnResult.Status.NON_ZERO_EXIT);
    assertThat(spawnResult.exitCode()).isEqualTo(42);
  }

  @Test
  public void testSimpleExecution() throws Exception {
    DarwinSandboxedSpawnRunner runner =
        new DarwinSandboxedSpawnRunner(commandEnvironment, sandboxBase, treeDeleter);
    doSimpleExecutionTest(runner);
  }

  @Test
  public void testSupportsParamFiles() throws Exception {
    DarwinSandboxedSpawnRunner runner =
        new DarwinSandboxedSpawnRunner(commandEnvironment, sandboxBase, treeDeleter);
    Spawn spawn =
        new SpawnBuilder("cp", "params/param-file", "out")
            .withInput(
                new ParamFileActionInput(
                    PathFragment.create("params/param-file"),
                    ImmutableList.of("--foo", "--bar"),
                    ParameterFileType.UNQUOTED))
            .withOutput("out")
            .build();
    FileOutErr fileOutErr =
        new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));
    SpawnExecutionContextForTesting policy =
        new SpawnExecutionContextForTesting(spawn, fileOutErr, Duration.ofMinutes(1));
    SpawnResult spawnResult = runner.exec(spawn, policy);
    assertThat(spawnResult.status()).isEqualTo(Status.SUCCESS);
    Path paramFile = commandEnvironment.getExecRoot().getRelative("out");
    assertThat(paramFile.exists()).isTrue();
    try (InputStream inputStream = paramFile.getInputStream()) {
      assertThat(
              new String(ByteStreams.toByteArray(inputStream), StandardCharsets.UTF_8).split("\n"))
          .asList()
          .containsExactly("--foo", "--bar");
    }
  }

  @Test
  public void testCopyInputsDoesNotExposeHostSymlink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    addOptions("--experimental_darwin_sandbox_clone_inputs");
    commandEnvironment = runtimeWrapper.newCommand();
    commandEnvironment
        .getLocalResourceManager()
        .setAvailableResources(LocalHostCapacity.getLocalHostCapacity());
    sandboxBase = testRoot.getRelative("clone-sandbox");
    sandboxBase.createDirectory();

    DarwinSandboxedSpawnRunner runner =
        new DarwinSandboxedSpawnRunner(commandEnvironment, sandboxBase, treeDeleter);
    Spawn spawn =
        new SpawnBuilder("/bin/sh", "-c", "test ! -L params/param-file && cp params/param-file out")
            .withInput(
                new ParamFileActionInput(
                    PathFragment.create("params/param-file"),
                    ImmutableList.of("hello"),
                    ParameterFileType.UNQUOTED))
            .withOutput("out")
            .build();
    FileOutErr fileOutErr =
        new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));
    SpawnExecutionContextForTesting policy =
        new SpawnExecutionContextForTesting(spawn, fileOutErr, Duration.ofMinutes(1));

    assertThat(runner.exec(spawn, policy).status()).isEqualTo(Status.SUCCESS);
    Path output = commandEnvironment.getExecRoot().getRelative("out");
    try (InputStream inputStream = output.getInputStream()) {
      assertThat(new String(ByteStreams.toByteArray(inputStream), StandardCharsets.UTF_8))
          .isEqualTo("hello\n");
    }
  }

  @Test
  public void privateWorkerOptionOnlyClonesMarkedSpawns() throws Exception {
    Spawn marked =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "1")
            .build();
    Spawn ordinary = new SpawnBuilder("/bin/sh").build();
    Spawn staged =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("requires-darwin-clone-private-staging", "1")
            .build();
    Spawn cached =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .build();
    Spawn runtime =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "node/bin/node")
            .build();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, ordinary)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, marked)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, staged)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, cached)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, runtime)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, cached)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, runtime)).isFalse();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, staged));
    Spawn invalid =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("requires-darwin-clone-private-staging", "true")
            .build();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, invalid));
    Spawn invalidBootstrap =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("supports-darwin-clone-private-worker-bootstrap", "true")
            .build();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, invalidBootstrap));
    Spawn invalidCached =
        new SpawnBuilder("/bin/sh")
            .withExecutionInfo("supports-darwin-clone-cached-executable", "true")
            .build();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, invalidCached));
  }

  @Test
  public void cachedRuntimeRequiresUnambiguousDeclaredPathAndReservedEnvironment() throws Exception {
    for (String invalid : ImmutableList.of("", "/bin/node", "../node", "bin/../node",
        "bin//node", "./node")) {
      Spawn spawn =
          new SpawnBuilder("launcher.sh")
              .withExecutionInfo("supports-darwin-clone-cached-runtime", invalid)
              .build();
      assertThrows(
          java.io.IOException.class,
          () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, spawn));
    }
    Spawn conflicting =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "node/bin/node")
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .build();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(true, false, conflicting));
    Spawn hijacked =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "node/bin/node")
            .withEnvironment("BAZEL_DARWIN_CLONE_CACHED_RUNTIME", "/bin/sh")
            .build();
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, hijacked));
  }

  @Test
  public void cachedExecutablePolicyAllowsOnlyTheVerifiedLeaf() throws Exception {
    Path outputBase = testRoot.getChild("output-base");
    outputBase.createDirectory();
    Path cacheParent = outputBase.getChild(DarwinCloneExecutableCache.CACHE_DIR);
    cacheParent.createDirectory();
    Path cache = cacheParent.getChild("server-namespace");
    cache.createDirectory();
    Path executable = cache.getChild("node");
    FileSystemUtils.writeContentAsLatin1(executable, "tool");
    Path action = sandboxBase.getRelative("darwin-sandbox/1");
    action.createDirectoryAndParents();
    Path config = action.getChild("sandbox.sb");
    Path hostRoot = testRoot.getChild("host-root");
    hostRoot.createDirectory();

    DarwinSandboxedSpawnRunner.writeConfig(
        config,
        ImmutableSet.of(),
        ImmutableSet.of(),
        /* allowNetwork= */ false,
        /* statisticsPath= */ null,
        hostRoot,
        /* hostWorkspace= */ null,
        action,
        new FileOutErr(action.getChild("stdout"), action.getChild("stderr")),
        testRoot.getChild("process-wrapper"),
        sandboxBase,
        /* privateWorkerBase= */ null,
        outputBase,
        executable);

    String policy;
    try (InputStream input = config.getInputStream()) {
      policy = new String(input.readAllBytes(), StandardCharsets.UTF_8);
    }
    String leaf = "(literal \"" + executable.getPathString() + "\")";
    assertThat(policy).contains("(allow file-read-metadata (literal \"" + cacheParent + "\"))");
    assertThat(policy).contains("(allow file-read-metadata (literal \"" + cache + "\"))");
    assertThat(policy).contains("(allow file-read* " + leaf + ")");
    assertThat(policy).contains("(allow process-exec " + leaf + ")");
    assertThat(policy).contains("(deny file-write* " + leaf + ")");
    assertThat(policy).doesNotContain("(allow file-read* (subpath \"" + cache + "\"))");

    DarwinSandboxedSpawnRunner.writeConfig(
        config,
        ImmutableSet.of(testRoot),
        ImmutableSet.of(),
        false,
        null,
        /* hostExecRoot= */ null,
        /* hostWorkspace= */ null,
        /* sandboxPath= */ null,
        /* outErr= */ null,
        /* cloneProcessWrapper= */ null,
        sandboxBase,
        /* privateWorkerBase= */ null,
        outputBase,
        /* cachedExecutable= */ null);
    try (InputStream input = config.getInputStream()) {
      policy = new String(input.readAllBytes(), StandardCharsets.UTF_8);
    }
    String protectedCache = "(subpath \"" + cacheParent.getPathString() + "\")";
    assertThat(policy).contains("(deny file-read* " + protectedCache + ")");
    assertThat(policy).contains("(deny file-write* " + protectedCache + ")");
    assertThat(policy).contains("(deny process-exec " + protectedCache + ")");
    String protectedStage =
        "(subpath \"" + sandboxBase.getChild("darwin-clone-private").getPathString() + "\")";
    assertThat(policy).contains("(deny file-read* " + protectedStage + ")");
    assertThat(policy).contains("(deny file-write* " + protectedStage + ")");
    assertThat(policy).contains("(deny process-exec " + protectedStage + ")");

    Path deniedCacheBase = hostRoot.getChild("cache-base");
    Path deniedLeaf = deniedCacheBase.getRelative(
        DarwinCloneExecutableCache.CACHE_DIR + "/server-namespace/node");
    deniedLeaf.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(deniedLeaf, "tool");
    assertThrows(
        java.io.IOException.class,
        () ->
            DarwinSandboxedSpawnRunner.writeConfig(
                config, ImmutableSet.of(), ImmutableSet.of(), false, null, hostRoot, null,
                action, new FileOutErr(action.getChild("stdout"), action.getChild("stderr")),
                testRoot.getChild("process-wrapper"), sandboxBase, null, deniedCacheBase,
                deniedLeaf));

    Path outside = sandboxBase.getChild("unverified-node");
    FileSystemUtils.writeContentAsLatin1(outside, "tool");
    assertThrows(
        java.io.IOException.class,
        () ->
            DarwinSandboxedSpawnRunner.writeConfig(
                config,
                ImmutableSet.of(),
                ImmutableSet.of(),
                false,
                null,
                hostRoot,
                null,
                action,
                new FileOutErr(action.getChild("stdout"), action.getChild("stderr")),
                testRoot.getChild("process-wrapper"),
                sandboxBase,
                null,
                outputBase,
                outside));
  }
}
