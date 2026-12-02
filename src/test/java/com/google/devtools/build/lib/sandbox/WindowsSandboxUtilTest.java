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
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.WindowsSandboxUtil.NetworkPolicy;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link WindowsSandboxUtil} and {@code windows-sandbox} argument spilling. */
@RunWith(JUnit4.class)
public final class WindowsSandboxUtilTest {
  private Path testRoot;

  @Before
  public void setUp() throws Exception {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    testRoot = fileSystem.getPath(TestUtils.tmpDir());
    testRoot.createDirectoryAndParents();
  }

  @Test
  public void commandLineBuilder_minimalArguments() {
    PathFragment sandboxBin = testRoot.getRelative("windows-sandbox.exe").asFragment();
    ImmutableList<String> command = ImmutableList.of("cmd.exe", "/c", "echo", "hi");

    ImmutableList<String> built =
        WindowsSandboxUtil.commandLineBuilder(sandboxBin, command).build();

    assertThat(built)
        .containsExactly(
            WindowsSandboxUtil.toWindowsPath(sandboxBin), "--", "cmd.exe", "/c", "echo", "hi")
        .inOrder();
  }

  @Test
  public void commandLineBuilder_allStandardFlagsAndNetworkPoliciesEmitWindowsBackslashPaths() {
    PathFragment sandboxBin = testRoot.getRelative("windows-sandbox.exe").asFragment();
    Path workDir = testRoot.getRelative("execroot");
    Path stdoutPath = testRoot.getRelative("stdout.log");
    Path stderrPath = testRoot.getRelative("stderr.log");
    Path writablePath = workDir.getRelative("bazel-out/out.txt");
    Path readableA = workDir.getRelative("pkg/in.txt");
    Path readableB = testRoot.getRelative("external/repo/dep.txt");
    Path blockedPath = testRoot.getRelative("blocked");
    Path debugPath = testRoot.getRelative("sandbox/1/debug.out");
    Path statsPath = testRoot.getRelative("sandbox/1/stats.out");
    ImmutableList<String> command = ImmutableList.of("tool.exe", "--arg");

    ImmutableList<String> loopbackCmd =
        WindowsSandboxUtil.commandLineBuilder(sandboxBin, command)
            .setWorkingDirectory(workDir)
            .setTimeout(Duration.ofSeconds(30))
            .setKillDelay(Duration.ofSeconds(5))
            .setStdoutPath(stdoutPath)
            .setStderrPath(stderrPath)
            .setWritableFilesAndDirectories(ImmutableSet.of(writablePath))
            .setReadableFilesAndDirectories(ImmutableSet.of(readableA, readableB))
            .setInaccessiblePaths(ImmutableSet.of(blockedPath))
            .setNetworkPolicy(NetworkPolicy.LOOPBACK_ONLY)
            .setSandboxDebugPath(debugPath)
            .setStatisticsPath(statsPath)
            .build();

    assertThat(loopbackCmd)
        .containsExactly(
            WindowsSandboxUtil.toWindowsPath(sandboxBin),
            "-W",
            WindowsSandboxUtil.toWindowsPath(workDir),
            "-T",
            "30",
            "-t",
            "5",
            "-l",
            WindowsSandboxUtil.toWindowsPath(stdoutPath),
            "-L",
            WindowsSandboxUtil.toWindowsPath(stderrPath),
            "-w",
            WindowsSandboxUtil.toWindowsPath(writablePath),
            "-r",
            WindowsSandboxUtil.toWindowsPath(readableA),
            "-r",
            WindowsSandboxUtil.toWindowsPath(readableB),
            "-b",
            WindowsSandboxUtil.toWindowsPath(blockedPath),
            "-N",
            "-D",
            WindowsSandboxUtil.toWindowsPath(debugPath),
            "-S",
            WindowsSandboxUtil.toWindowsPath(statsPath),
            "--",
            "tool.exe",
            "--arg")
        .inOrder();
    for (String flagVal :
        ImmutableList.of(
            loopbackCmd.get(0),
            loopbackCmd.get(2),
            loopbackCmd.get(8),
            loopbackCmd.get(10),
            loopbackCmd.get(12),
            loopbackCmd.get(14),
            loopbackCmd.get(16),
            loopbackCmd.get(18),
            loopbackCmd.get(21),
            loopbackCmd.get(23))) {
      assertThat(flagVal).doesNotContain("/");
    }

    ImmutableList<String> blockAllCmd =
        WindowsSandboxUtil.commandLineBuilder(sandboxBin, command)
            .setNetworkPolicy(NetworkPolicy.BLOCK_ALL)
            .build();
    assertThat(blockAllCmd)
        .containsExactly(
            WindowsSandboxUtil.toWindowsPath(sandboxBin), "-n", "--", "tool.exe", "--arg")
        .inOrder();
  }

  @Test
  public void maybeUseArgumentFile_keepsShortCommandInline() throws Exception {
    Path sandboxPath = testRoot.getRelative("sandbox/1");
    sandboxPath.createDirectoryAndParents();
    ImmutableList<String> args =
        ImmutableList.of("windows-sandbox.exe", "-W", "C:\\execroot", "--", "tool.exe");

    ImmutableList<String> result =
        WindowsSandboxedSpawnRunner.maybeUseArgumentFile(args, sandboxPath);

    assertThat(result).isEqualTo(args);
    assertThat(sandboxPath.getRelative("sandbox_args.txt").exists()).isFalse();
  }

  @Test
  public void maybeUseArgumentFile_spillsSandboxFlagsAndKeepsMultilineChildArgsInline()
      throws Exception {
    Path sandboxPath = testRoot.getRelative("sandbox/2");
    sandboxPath.createDirectoryAndParents();

    ImmutableList.Builder<String> longArgsBuilder = ImmutableList.builder();
    longArgsBuilder.add("windows-sandbox.exe");
    for (int i = 0; i < 600; i++) {
      longArgsBuilder.add(
          "-r", "C:\\workspace\\deeply\\nested\\package\\directory\\number_" + i + "\\input.cc");
    }
    String multilineScript = "echo line1\necho line2\n";
    longArgsBuilder.add("--", "bash.exe", "-c", multilineScript);
    ImmutableList<String> longArgs = longArgsBuilder.build();

    ImmutableList<String> spilled =
        WindowsSandboxedSpawnRunner.maybeUseArgumentFile(longArgs, sandboxPath);

    Path argFile = sandboxPath.getRelative("sandbox_args.txt");
    assertThat(argFile.exists()).isTrue();
    assertThat(spilled)
        .containsExactly(
            "windows-sandbox.exe",
            "@" + WindowsSandboxUtil.toWindowsPath(argFile),
            "--",
            "bash.exe",
            "-c",
            multilineScript)
        .inOrder();
    assertThat(spilled.get(1)).doesNotContain("/");

    String content = FileSystemUtils.readContent(argFile, StandardCharsets.UTF_8);
    assertThat(content).startsWith("-r\n");
    assertThat(content).doesNotContain("bash.exe");
    assertThat(content).doesNotContain("echo line1");
  }

  @Test
  public void maybeUseArgumentFile_accountsForWindowsBackslashAndQuoteEscaping() throws Exception {
    Path sandboxPath = testRoot.getRelative("sandbox/3");
    sandboxPath.createDirectoryAndParents();

    // 16,000 raw characters of `\"` expands to 32,002 characters under CommandLineToArgvW quoting
    // (`\\\"` per pair + surrounding quotes), exceeding MAX_INLINE_COMMAND_LINE_LENGTH (30,000)
    // even though naive `arg.length() + 3` would be ~16,000.
    String quoteHeavyChildArg = "\\\"".repeat(8000);
    ImmutableList<String> args =
        ImmutableList.of(
            "windows-sandbox.exe", "-r", "C:\\execroot\\in.txt", "--", "tool.exe", quoteHeavyChildArg);

    assertThat(WindowsSandboxedSpawnRunner.estimateWindowsCommandLineLength(args))
        .isGreaterThan(WindowsSandboxedSpawnRunner.MAX_INLINE_COMMAND_LINE_LENGTH);

    ImmutableList<String> spilled =
        WindowsSandboxedSpawnRunner.maybeUseArgumentFile(args, sandboxPath);
    Path argFile = sandboxPath.getRelative("sandbox_args.txt");
    assertThat(argFile.exists()).isTrue();
    assertThat(spilled.get(1)).isEqualTo("@" + WindowsSandboxUtil.toWindowsPath(argFile));
  }

  @Test
  public void maybeUseArgumentFile_encodesNonAsciiInternalStringsAsSingleUtf8() throws Exception {
    Path sandboxPath = testRoot.getRelative("sandbox/4");
    sandboxPath.createDirectoryAndParents();

    Path nonAsciiInput =
        testRoot.getRelative(unicodeToInternal("workspace/Jörg_日本語_🌱/input.cc"));
    ImmutableList.Builder<String> argsBuilder =
        ImmutableList.<String>builder()
            .add("windows-sandbox.exe")
            .add("-r")
            .add(WindowsSandboxUtil.toWindowsPath(nonAsciiInput));
    for (int i = 0; i < 600; i++) {
      argsBuilder.add("-r").add("C:\\workspace\\padding\\path_segment_" + i + "\\header.h");
    }
    argsBuilder.add("--", "clang-cl.exe");

    ImmutableList<String> spilled =
        WindowsSandboxedSpawnRunner.maybeUseArgumentFile(argsBuilder.build(), sandboxPath);
    Path argFile = sandboxPath.getRelative("sandbox_args.txt");
    assertThat(spilled.get(1)).isEqualTo("@" + WindowsSandboxUtil.toWindowsPath(argFile));

    String decodedUtf8 = FileSystemUtils.readContent(argFile, StandardCharsets.UTF_8);
    assertThat(decodedUtf8).contains("workspace\\Jörg_日本語_🌱\\input.cc\n");
  }

  @Test
  public void canExecSpawn_rejectsNoSandboxAndPathMappedSpawns() {
    Spawn normalSpawn = new SpawnBuilder("tool.exe").build();
    Spawn noSandboxSpawn = new SpawnBuilder("tool.exe").withExecutionInfo("no-sandbox", "").build();
    Spawn pathMappedSpawn =
        new SpawnBuilder("tool.exe").setPathMapper(execPath -> execPath).build();

    assertThat(WindowsSandboxedSpawnRunner.canExecSpawn(normalSpawn)).isTrue();
    assertThat(WindowsSandboxedSpawnRunner.canExecSpawn(noSandboxSpawn)).isFalse();
    assertThat(WindowsSandboxedSpawnRunner.canExecSpawn(pathMappedSpawn)).isFalse();
  }

  @Test
  public void collectReadablePaths_grantsLinksExternalTargetsSymlinksAndRunfilesManifests() {
    Path execRoot = testRoot.getRelative("execroot/_main");
    Path workspaceDir = testRoot.getRelative("workspace");
    ArtifactRoot sourceRoot = ArtifactRoot.asSourceRoot(Root.fromPath(workspaceDir));
    ArtifactRoot derivedRoot =
        ArtifactRoot.asDerivedRoot(execRoot, ArtifactRoot.RootType.OUTPUT, "bazel-out");
    Artifact mappedSourceRunfile = ActionsTestUtil.createArtifact(sourceRoot, "pkg/data.txt");
    Artifact directSourceInput = ActionsTestUtil.createArtifact(sourceRoot, "pkg/tool.exe");
    Artifact derivedInput =
        ActionsTestUtil.createArtifact(derivedRoot, "x64_windows-fastbuild/bin/pkg/gen.h");

    PathFragment mappedRunfileKey =
        PathFragment.create("bazel-out/x64_windows-fastbuild/bin/pkg/app.exe.runfiles/_main/data");
    Map<PathFragment, Path> files = new HashMap<>();
    // SandboxHelpers.processInputFiles maps keys to execRoot.getRelative(actionInput.getExecPath()).
    files.put(mappedRunfileKey, execRoot.getRelative(mappedSourceRunfile.getExecPath()));
    files.put(
        directSourceInput.getExecPath(), execRoot.getRelative(directSourceInput.getExecPath()));
    files.put(derivedInput.getExecPath(), execRoot.getRelative(derivedInput.getExecPath()));
    // EmptyActionInput materialized in-place has a null backing Path in SandboxInputs.
    files.put(PathFragment.create("pkg/virtual_empty.txt"), null);

    PathFragment mappedRunfilesSymlink =
        PathFragment.create(
            "bazel-out/x64_windows-fastbuild/bin/pkg/app.exe.runfiles/_main/node_modules/rxjs");
    ActionInput backingSymlinkArtifact =
        ActionInputHelper.fromPath(
            PathFragment.create("bazel-out/x64_windows-fastbuild/bin/node_modules/rxjs"));
    Map<PathFragment, ActionInput> inputMap = new HashMap<>();
    inputMap.put(mappedRunfileKey, mappedSourceRunfile);
    inputMap.put(directSourceInput.getExecPath(), directSourceInput);
    inputMap.put(derivedInput.getExecPath(), derivedInput);
    inputMap.put(mappedRunfilesSymlink, backingSymlinkArtifact);

    RunfilesTree customSymlinkTree = mock(RunfilesTree.class);
    when(customSymlinkTree.getExecPath())
        .thenReturn(PathFragment.create("bazel-out/x64_windows-fastbuild/bin/pkg/custom_tree"));

    SandboxInputs inputs =
        new SandboxInputs(
            files,
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("pkg/unresolved.lnk"),
                PathFragment.create("../target"),
                mappedRunfilesSymlink,
                PathFragment.create("../../.aspect_rules_js/rxjs@7.8.2/node_modules/rxjs")));

    ImmutableSet<Path> granted =
        WindowsSandboxedSpawnRunner.collectReadablePaths(
            execRoot, inputMap, inputs, ImmutableList.of(customSymlinkTree));

    // Source/external inputs emit both their execRoot junction path and backing Artifact.getPath(),
    // while derived bazel-out/... artifacts deduplicate to a single path.
    assertThat(granted)
        .containsExactly(
            execRoot.getRelative(mappedRunfileKey),
            execRoot.getRelative(mappedSourceRunfile.getExecPath()),
            mappedSourceRunfile.getPath(),
            execRoot.getRelative(directSourceInput.getExecPath()),
            directSourceInput.getPath(),
            execRoot.getRelative(derivedInput.getExecPath()),
            execRoot.getRelative("pkg/virtual_empty.txt"),
            execRoot.getRelative("pkg/unresolved.lnk"),
            execRoot.getRelative(mappedRunfilesSymlink),
            execRoot.getRelative(backingSymlinkArtifact.getExecPath()),
            execRoot.getRelative(
                "bazel-out/x64_windows-fastbuild/bin/pkg/app.exe.runfiles_manifest"),
            execRoot.getRelative(
                "bazel-out/x64_windows-fastbuild/bin/pkg/app.exe.runfiles.symlink_tree_manifest"),
            execRoot.getRelative(
                "bazel-out/x64_windows-fastbuild/bin/pkg/app.exe.runfiles/MANIFEST"),
            execRoot.getRelative(
                "bazel-out/x64_windows-fastbuild/bin/pkg/custom_tree.symlink_tree_manifest"),
            execRoot.getRelative(
                "bazel-out/x64_windows-fastbuild/bin/pkg/custom_tree/MANIFEST"));
  }

  @Test
  public void rewriteSpawnEnvironment_isolatesTmpDirsCaseInsensitively() {
    Path commandTmpDir = testRoot.getRelative("sandbox/windows-sandbox/42/work");
    Map<String, String> spawnEnv =
        ImmutableMap.of(
            "PATH", "C:\\Windows\\System32",
            "Tmp", "C:\\Users\\host\\AppData\\Local\\Temp",
            "Temp", "C:\\Users\\host\\AppData\\Local\\Temp",
            "tmpdir", "C:\\Users\\host\\AppData\\Local\\Temp");

    ImmutableMap<String, String> rewritten =
        WindowsSandboxedSpawnRunner.rewriteSpawnEnvironment(spawnEnv, commandTmpDir);

    String expectedTmp = WindowsSandboxUtil.toWindowsPath(commandTmpDir);
    assertThat(rewritten)
        .containsExactly(
            "PATH", "C:\\Windows\\System32",
            "TMP", expectedTmp,
            "TEMP", expectedTmp,
            "TMPDIR", expectedTmp);
  }

  @Test
  public void computeNetworkPolicy_honorsSpawnExecutionInfoAndLoopbackOption() throws Exception {
    SandboxOptions defaultOptions = Options.getDefaults(SandboxOptions.class);
    Spawn regularSpawn = new SpawnBuilder("tool.exe").build();
    Spawn testSpawn = new SpawnBuilder("test.exe").withExecutionInfo("block-network", "").build();
    Spawn requiresNetworkSpawn =
        new SpawnBuilder("tool.exe").withExecutionInfo("requires-network", "").build();

    // Under default --sandbox_default_allow_network=true, regular build spawns allow network while
    // block-network spawns (such as tests) get loopback-only isolation.
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ false, regularSpawn, defaultOptions))
        .isEqualTo(NetworkPolicy.ALLOW);
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ false, testSpawn, defaultOptions))
        .isEqualTo(NetworkPolicy.LOOPBACK_ONLY);
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ true, testSpawn, defaultOptions))
        .isEqualTo(NetworkPolicy.ALLOW);

    SandboxOptions strictNetworkOptions =
        Options.parse(SandboxOptions.class, "--nosandbox_default_allow_network").getOptions();
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ false, regularSpawn, strictNetworkOptions))
        .isEqualTo(NetworkPolicy.LOOPBACK_ONLY);
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ false, requiresNetworkSpawn, strictNetworkOptions))
        .isEqualTo(NetworkPolicy.ALLOW);

    SandboxOptions noLoopbackOptions =
        Options.parse(
                SandboxOptions.class,
                "--nosandbox_default_allow_network",
                "--nosandbox_enable_loopback_device")
            .getOptions();
    assertThat(
            WindowsSandboxedSpawnRunner.computeNetworkPolicy(
                /* allowNetworkByDefault= */ false, regularSpawn, noLoopbackOptions))
        .isEqualTo(NetworkPolicy.BLOCK_ALL);
  }
}
