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
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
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
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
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
    Spawn auxiliary =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    Spawn runtimeAndAuxiliary =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "node/bin/node")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, ordinary)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, marked)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, staged)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, cached)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, runtime)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, auxiliary)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, true, runtimeAndAuxiliary))
        .isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(true, false, auxiliary)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, cached)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, runtime)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, auxiliary)).isFalse();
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
  public void cachedAuxiliaryRejectsInvalidAndAmbiguousMarkersWithoutCloneOption()
      throws Exception {
    for (String invalid : ImmutableList.of("", "/bin/esbuild", "../esbuild", "bin/../esbuild",
        "bin//esbuild", "./esbuild")) {
      Spawn spawn =
          new SpawnBuilder("launcher.sh")
              .withExecutionInfo("supports-darwin-clone-cached-auxiliary", invalid)
              .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
              .build();
      assertThrows(
          java.io.IOException.class,
          () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, spawn));
    }
    for (String invalid : ImmutableList.of("", "PATH", "TMPDIR", "HOME", "DYLD_INSERT_LIBRARIES",
        "BAZEL_DARWIN_CLONE_CACHED_RUNTIME", "JS_BINARY__NODE_BINARY", "LD_PRELOAD",
        "bad-name", "9BAD", "lowercase")) {
      Spawn spawn =
          new SpawnBuilder("launcher.sh")
              .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
              .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", invalid)
              .build();
      assertThrows(
          java.io.IOException.class,
          () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, spawn));
    }
    Spawn missingEnvironment =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .build();
    Spawn missingTool =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    Spawn environmentCollision =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .withEnvironment("ESBUILD_BINARY_PATH", "/bin/sh")
            .build();
    Spawn sameRuntime =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-runtime", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    Spawn sameCommand =
        new SpawnBuilder("tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    Spawn sameMain =
        new SpawnBuilder("launcher.sh")
            .withExecutionInfo("supports-darwin-clone-cached-executable", "1")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary", "tools/esbuild")
            .withExecutionInfo("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")
            .build();
    for (Spawn spawn : ImmutableList.of(missingEnvironment, missingTool, environmentCollision,
        sameRuntime, sameCommand, sameMain)) {
      assertThrows(
          java.io.IOException.class,
          () -> DarwinSandboxedSpawnRunner.shouldCloneInputs(false, false, spawn));
    }
  }

  @Test
  public void cachedAuxiliaryEnvironmentIsActionLocalAndCannotOverrideExistingValue()
      throws Exception {
    Path executable = testRoot.getChild("verified-esbuild");
    ImmutableMap<String, String> original = ImmutableMap.of("PATH", "/bin");
    ImmutableMap<String, String> injected =
        DarwinSandboxedSpawnRunner.withCachedAuxiliaryEnvironment(
            original, "ESBUILD_BINARY_PATH", executable);
    assertThat(injected)
        .containsExactly("PATH", "/bin", "ESBUILD_BINARY_PATH", executable.getPathString());
    assertThat(original).containsExactly("PATH", "/bin");
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.withCachedAuxiliaryEnvironment(
            injected, "ESBUILD_BINARY_PATH", executable));
  }

  @Test
  public void workspaceExecutableAliasRequiresIndependentlyDeclaredSource() throws Exception {
    Path execRoot = commandEnvironment.getExecRoot();
    Path workspace = testRoot.getChild("physical-workspace");
    Path source = workspace.getRelative("pkg/tool");
    source.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(source, "tool");
    execRoot.getChild("pkg").createSymbolicLink(source.getParentDirectory().asFragment());
    PathFragment name = PathFragment.create("pkg/tool");
    SourceArtifact declared = mock(SourceArtifact.class);
    when(declared.getExecPath()).thenReturn(name);
    InputMetadataProvider metadata = mock(InputMetadataProvider.class);
    when(metadata.getInputMetadata(declared)).thenReturn(FileArtifactValue.createForTesting(source));
    SandboxInputs inputs = new SandboxInputs(
        ImmutableMap.of(name, execRoot.getRelative(name)), ImmutableMap.of(), ImmutableMap.of());

    assertThat(DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
        source, ImmutableMap.of(), inputs, metadata, execRoot, workspace)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
        source, ImmutableMap.of(name, declared), inputs, metadata, execRoot, workspace)).isTrue();
    PathFragment alternate = PathFragment.create("alias/tool");
    workspace.getChild("alias").createSymbolicLink(PathFragment.create("pkg"));
    execRoot.getChild("alias").createSymbolicLink(workspace.getChild("alias").asFragment());
    SourceArtifact alternateInput = mock(SourceArtifact.class);
    when(alternateInput.getExecPath()).thenReturn(alternate);
    when(metadata.getInputMetadata(alternateInput))
        .thenReturn(FileArtifactValue.createForTesting(source));
    SandboxInputs alternateMapping = new SandboxInputs(
        ImmutableMap.of(alternate, execRoot.getRelative(alternate)),
        ImmutableMap.of(), ImmutableMap.of());
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
        source, ImmutableMap.of(alternate, alternateInput), alternateMapping,
        metadata, execRoot, workspace)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
        source, ImmutableMap.of(PathFragment.create("runfiles/tool"), declared),
        inputs, metadata, execRoot, workspace)).isFalse();
    Path undeclared = workspace.getRelative("pkg/secret");
    FileSystemUtils.writeContentAsLatin1(undeclared, "secret");
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredWorkspaceReferent(
        undeclared, ImmutableMap.of(name, declared), inputs, metadata, execRoot, workspace))
        .isFalse();
  }

  @Test
  public void workspaceRunfilesGrantNeedsExactGeneratedMapping() throws Exception {
    Path execRoot = commandEnvironment.getExecRoot();
    PathFragment tree = PathFragment.create("bazel-out/config/bin/app/tool.runfiles");
    PathFragment member = tree.getRelative("pkg/tool");
    SandboxInputs declaredTree = new SandboxInputs(
        ImmutableMap.of(tree, execRoot.getRelative(tree)), ImmutableMap.of(), ImmutableMap.of());
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredGeneratedRunfilesMember(
        member, declaredTree, execRoot)).isTrue();
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredGeneratedRunfilesMember(
        tree.getRelative("pkg/neighbor"), declaredTree, execRoot)).isTrue();
    SandboxInputs declaredMember = new SandboxInputs(
        ImmutableMap.of(member, execRoot.getRelative(member)), ImmutableMap.of(), ImmutableMap.of());
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredGeneratedRunfilesMember(
        member, declaredMember, execRoot)).isTrue();
    SandboxInputs wrongSource = new SandboxInputs(
        ImmutableMap.of(tree, testRoot.getRelative("host-tree")), ImmutableMap.of(), ImmutableMap.of());
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredGeneratedRunfilesMember(
        member, wrongSource, execRoot)).isFalse();
    assertThat(DarwinSandboxedSpawnRunner.isDeclaredGeneratedRunfilesMember(
        PathFragment.create("bazel-out/config/bin/app/tool"), declaredTree, execRoot)).isFalse();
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

  @Test
  public void cachedAuxiliaryPolicyAllowsExactlyTwoVerifiedLeaves() throws Exception {
    Path outputBase = testRoot.getChild("output-base");
    Path cache = outputBase.getRelative(DarwinCloneExecutableCache.CACHE_DIR + "/server");
    cache.createDirectoryAndParents();
    Path node = cache.getChild("node");
    Path esbuild = cache.getChild("esbuild");
    Path sibling = cache.getChild("other");
    for (Path leaf : ImmutableList.of(node, esbuild, sibling)) {
      FileSystemUtils.writeContentAsLatin1(leaf, "tool");
    }
    Path action = sandboxBase.getRelative("darwin-sandbox/2");
    action.createDirectoryAndParents();
    Path config = action.getChild("sandbox.sb");
    Path hostRoot = testRoot.getChild("host-root");
    hostRoot.createDirectory();
    FileOutErr outErr = new FileOutErr(action.getChild("stdout"), action.getChild("stderr"));
    DarwinSandboxedSpawnRunner.writeConfig(
        config, ImmutableSet.of(), ImmutableSet.of(), false, null, hostRoot, null, action, outErr,
        testRoot.getChild("process-wrapper"), sandboxBase, null, outputBase, node, esbuild);
    String policy;
    try (InputStream input = config.getInputStream()) {
      policy = new String(input.readAllBytes(), StandardCharsets.UTF_8);
    }
    for (Path leaf : ImmutableList.of(node, esbuild)) {
      String literal = "(literal \"" + leaf.getPathString() + "\")";
      assertThat(policy).contains("(allow file-read* " + literal + ")");
      assertThat(policy).contains("(allow process-exec " + literal + ")");
      assertThat(policy).contains("(deny file-write* " + literal + ")");
    }
    assertThat(policy).doesNotContain("(allow file-read* (subpath \"" + cache + "\"))");
    assertThat(policy).doesNotContain("(allow file-read* (literal \"" + sibling + "\"))");
    assertThat(policy).doesNotContain("(allow process-exec (literal \"" + sibling + "\"))");

    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.writeConfig(
            config, ImmutableSet.of(), ImmutableSet.of(), false, null, hostRoot, null, action,
            outErr, testRoot.getChild("process-wrapper"), sandboxBase, null, outputBase,
            node, node));
    Path escaping = cache.getChild("escaping");
    escaping.createSymbolicLink(hostRoot.asFragment());
    assertThrows(
        java.io.IOException.class,
        () -> DarwinSandboxedSpawnRunner.writeConfig(
            config, ImmutableSet.of(), ImmutableSet.of(), false, null, hostRoot, null, action,
            outErr, testRoot.getChild("process-wrapper"), sandboxBase, null, outputBase,
            node, escaping));
  }

  @Test
  public void authorizedCloneSourcePinsOnlyRecognizedPhysicalRoots() throws Exception {
    Path fixture = testRoot.resolveSymbolicLinks().getChild("authorized-clone-roots");
    Path execRoot = fixture.getChild("execroot");
    Path workspace = fixture.getChild("workspace");
    Path outputBase = fixture.getChild("output-base");
    execRoot.createDirectoryAndParents();
    workspace.createDirectory();
    outputBase.createDirectory();
    workspace.getChild("repo").createDirectory();
    outputBase.getChild("external").createDirectory();
    execRoot.getChild("repo").createSymbolicLink(workspace.getChild("repo").asFragment());
    execRoot.getChild("external")
        .createSymbolicLink(outputBase.getChild("external").asFragment());

    DarwinSandboxedSpawnRunner.CloneSource repo =
        DarwinSandboxedSpawnRunner.authorizedCloneSource(
            execRoot.getRelative("repo/file"), execRoot, workspace, outputBase);
    assertThat(repo.root()).isEqualTo(workspace);
    assertThat(repo.relative()).isEqualTo(PathFragment.create("repo/file"));
    DarwinSandboxedSpawnRunner.CloneSource external =
        DarwinSandboxedSpawnRunner.authorizedCloneSource(
            execRoot.getRelative("external/file"), execRoot, workspace, outputBase);
    assertThat(external.root()).isEqualTo(outputBase);
    assertThat(external.relative()).isEqualTo(PathFragment.create("external/file"));
    Path physicalRepository = fixture.getChild("repository");
    physicalRepository.createDirectory();
    outputBase.getRelative("external/bazel_tools")
        .createSymbolicLink(physicalRepository.asFragment());
    DarwinSandboxedSpawnRunner.CloneSource builtInRepository =
        DarwinSandboxedSpawnRunner.authorizedCloneSource(
            execRoot.getRelative("external/bazel_tools/tools/genrule-setup.sh"),
            execRoot, workspace, outputBase);
    assertThat(builtInRepository.root()).isEqualTo(physicalRepository);
    assertThat(builtInRepository.relative())
        .isEqualTo(PathFragment.create("tools/genrule-setup.sh"));
    Path physicalExecRoot = fixture.getChild("physical-execroot");
    physicalExecRoot.getChild("external").createDirectoryAndParents();
    physicalExecRoot.getRelative("external/bazel_tools")
        .createSymbolicLink(physicalRepository.asFragment());
    DarwinSandboxedSpawnRunner.CloneSource physicalExternalRepository =
        DarwinSandboxedSpawnRunner.authorizedCloneSource(
            physicalExecRoot.getRelative("external/bazel_tools/tools/genrule-setup.sh"),
            physicalExecRoot, workspace, outputBase);
    assertThat(physicalExternalRepository).isEqualTo(builtInRepository);

    execRoot.getChild("untrusted").createSymbolicLink(workspace.getChild("repo").asFragment());
    assertThrows(
        java.io.IOException.class,
        () ->
            DarwinSandboxedSpawnRunner.authorizedCloneSource(
                execRoot.getRelative("untrusted/file"), execRoot, workspace, outputBase));
    Path execAlias = fixture.getChild("exec-alias");
    execAlias.createSymbolicLink(execRoot.asFragment());
    assertThrows(
        java.io.IOException.class,
        () ->
            DarwinSandboxedSpawnRunner.authorizedCloneSource(
                execAlias.getChild("file"), execAlias, workspace, outputBase));
  }

  @Test
  public void verifiedSourceRootRejectsLeafParentAndRootSymlinks() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path fixture = testRoot.resolveSymbolicLinks().getChild("verified-clone-symlinks");
    Path sourceRoot = fixture.getChild("source-root");
    Path sandboxRoot = fixture.getChild("sandbox-root");
    Path outside = fixture.getChild("outside");
    sourceRoot.createDirectoryAndParents();
    sandboxRoot.createDirectory();
    outside.createDirectory();
    Path source = sourceRoot.getChild("file");
    FileSystemUtils.writeContentAsLatin1(source, "declared");
    DarwinCloneFiles.Stat sourceStat = DarwinCloneFiles.stat(source.getPathString(), true);

    Path declared = sourceRoot.getChild("declared");
    declared.createDirectory();
    Path leaf = declared.getChild("leaf");
    leaf.createSymbolicLink(source.asFragment());
    assertThat(
            DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
                sourceRoot.getPathString(), "declared/leaf"))
        .isEqualTo(source.getPathString());
    assertThat(
            DarwinSandboxedSpawnRunner.authorizedCloneSource(
                    leaf, sourceRoot, /* workspace= */ null, /* outputBase= */ null)
                .relative())
        .isEqualTo(PathFragment.create("declared/leaf"));
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
                sourceRoot.getPathString(), "declared/leaf", sandboxRoot.getPathString(), "leaf",
                sourceStat));
    assertThat(sandboxRoot.getChild("leaf").exists()).isFalse();

    Path secret = outside.getChild("secret");
    FileSystemUtils.writeContentAsLatin1(secret, "not declared");
    Path parent = declared.getChild("parent");
    parent.createSymbolicLink(outside.asFragment());
    assertThat(
            DarwinSandboxedSpawnRunner.authorizedCloneSource(
                    parent.getChild("secret"), sourceRoot,
                    /* workspace= */ null, /* outputBase= */ null)
                .relative())
        .isEqualTo(PathFragment.create("declared/parent/secret"));
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
                sourceRoot.getPathString(), "declared/parent/secret", sandboxRoot.getPathString(),
                "parent", DarwinCloneFiles.stat(secret.getPathString(), true)));
    assertThrows(
        NativePosixFilesException.class,
        () -> DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
            sourceRoot.getPathString(), "declared/parent/secret"));
    assertThat(sandboxRoot.getChild("parent").exists()).isFalse();

    Path rootAlias = fixture.getChild("root-alias");
    rootAlias.createSymbolicLink(sourceRoot.asFragment());
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
                rootAlias.getPathString(), "file", sandboxRoot.getPathString(), "root-alias",
                sourceStat));
    assertThat(sandboxRoot.getChild("root-alias").exists()).isFalse();
  }

  @Test
  public void verifiedSourceRootRejectsLossyPathEncoding() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path fixture = testRoot.resolveSymbolicLinks().getChild("verified-clone-encoding");
    Path sourceRoot = fixture.getChild("source-root");
    Path sandboxRoot = fixture.getChild("sandbox-root");
    sourceRoot.createDirectoryAndParents();
    sandboxRoot.createDirectory();
    Path source = sourceRoot.getChild("source-?");
    FileSystemUtils.writeContentAsLatin1(source, "sibling");

    assertThrows(
        NativePosixFilesException.class,
        () -> DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
            sourceRoot.getPathString(), "source-\u0100", sandboxRoot.getPathString(), "staged",
            DarwinCloneFiles.stat(source.getPathString(), true)));
    assertThat(sandboxRoot.getChild("staged").exists()).isFalse();
  }

  @Test
  public void verifiedSourceRootTraversesOnlyContainedRelativeParentLinks() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path fixture = testRoot.resolveSymbolicLinks().getChild("verified-clone-nested-links");
    Path sourceRoot = fixture.getChild("source-root");
    Path sandboxRoot = fixture.getChild("sandbox-root");
    Path packages = sourceRoot.getChild("packages");
    Path modules = sourceRoot.getChild("node_modules");
    packages.createDirectoryAndParents();
    modules.createDirectory();
    sandboxRoot.createDirectory();
    Path file = packages.getChild("index.ts");
    FileSystemUtils.writeContentAsLatin1(file, "export const value = 1;");
    packages.getChild("alias.ts").createSymbolicLink(PathFragment.create("index.ts"));
    modules.getChild("pkg").createSymbolicLink(PathFragment.create("../packages"));
    modules.getChild("escape").createSymbolicLink(PathFragment.create("../../outside"));

    DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
        sourceRoot.getPathString(), "node_modules/pkg/index.ts", sandboxRoot.getPathString(),
        "index.ts", DarwinCloneFiles.stat(file.getPathString(), true));
    assertThat(FileSystemUtils.readContentAsLatin1(sandboxRoot.getChild("index.ts")))
        .isEqualTo("export const value = 1;");
    assertThat(
            DarwinCloneFiles.readlinkRawIntoVerifiedSourceRoot(
                sourceRoot.getPathString(), "node_modules/pkg/alias.ts"))
        .isEqualTo("index.ts");
    assertThrows(
        NativePosixFilesException.class,
        () -> DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
            sourceRoot.getPathString(), "node_modules/escape/index.ts",
            sandboxRoot.getPathString(), "escaped", DarwinCloneFiles.stat(file.getPathString(), true)));
    assertThat(sandboxRoot.getChild("escaped").exists()).isFalse();
  }

  @Test
  public void verifiedSourceRootClonesThroughAuthorizedTopLevelAliases() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path fixture = testRoot.resolveSymbolicLinks().getChild("verified-clone-root-aliases");
    Path execRoot = fixture.getChild("execroot");
    Path workspace = fixture.getChild("workspace");
    Path outputBase = fixture.getChild("output-base");
    Path sandboxRoot = fixture.getChild("sandbox-root");
    execRoot.createDirectoryAndParents();
    workspace.createDirectory();
    outputBase.createDirectory();
    sandboxRoot.createDirectory();

    for (Path root : ImmutableList.of(workspace, outputBase)) {
      String topLevel = root.equals(workspace) ? "repo" : "external";
      Path directory = root.getChild(topLevel);
      directory.createDirectory();
      Path source = directory.getChild("file");
      FileSystemUtils.writeContentAsLatin1(source, topLevel);
      execRoot.getChild(topLevel).createSymbolicLink(directory.asFragment());
      DarwinSandboxedSpawnRunner.CloneSource authorized =
          DarwinSandboxedSpawnRunner.authorizedCloneSource(
              execRoot.getRelative(topLevel + "/file"), execRoot, workspace, outputBase);
      DarwinCloneFiles.clonefileIntoVerifiedSourceRoot(
          authorized.root().getPathString(), authorized.relative().getPathString(),
          sandboxRoot.getPathString(), topLevel,
          DarwinCloneFiles.stat(source.getPathString(), true));
      assertThat(FileSystemUtils.readContentAsLatin1(sandboxRoot.getChild(topLevel)))
          .isEqualTo(topLevel);
    }
  }
}
