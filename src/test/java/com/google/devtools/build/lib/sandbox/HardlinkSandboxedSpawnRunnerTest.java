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
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SpawnRunnerTestUtil.SpawnExecutionContextForTesting;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link HardlinkSandboxedSpawnRunner}. */
@RunWith(JUnit4.class)
public final class HardlinkSandboxedSpawnRunnerTest extends SandboxedSpawnRunnerTestCase {

  private static final PathFragment CONFIG_PREFIX = PathFragment.create("bazel-out/k8-opt");
  private static final PathFragment MAPPED_PREFIX = PathFragment.create("bazel-out/cfg");

  /** Maps the config segment of output paths away, like {@code --experimental_output_paths}. */
  private static final PathMapper STRIP_CONFIG =
      new PathMapper() {
        @Override
        public PathFragment map(PathFragment execPath) {
          return execPath.startsWith(CONFIG_PREFIX)
              ? MAPPED_PREFIX.getRelative(execPath.relativeTo(CONFIG_PREFIX))
              : execPath;
        }
      };

  private CommandEnvironment commandEnvironment;
  private Path execRoot;
  private Path sandboxBase;
  private HardlinkSandboxedSpawnRunner runner;

  @Before
  public void createRunner() throws Exception {
    commandEnvironment = runtimeWrapper.newCommand();
    commandEnvironment
        .getLocalResourceManager()
        .setAvailableResources(LocalHostCapacity.getLocalHostCapacity());
    execRoot = commandEnvironment.getExecRoot();
    execRoot.createDirectoryAndParents();
    sandboxBase = execRoot.getRelative("sandbox");
    sandboxBase.createDirectory();
    runner = createRunner(new SynchronousTreeDeleter());
  }

  private HardlinkSandboxedSpawnRunner createRunner(TreeDeleter treeDeleter) {
    return new HardlinkSandboxedSpawnRunner(commandEnvironment, sandboxBase, treeDeleter);
  }

  private SpawnResult exec(HardlinkSandboxedSpawnRunner runner, Spawn spawn) throws Exception {
    FileOutErr fileOutErr =
        new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));
    return runner.exec(
        spawn, new SpawnExecutionContextForTesting(spawn, fileOutErr, Duration.ofMinutes(1)));
  }

  private void createFile(String path, String content) throws Exception {
    Path file = execRoot.getRelative(path);
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(file, UTF_8, content);
  }

  private void createRelativeSymlink(String link, String target) throws Exception {
    // The VFS makes symlink targets absolute on Windows.
    Files.createSymbolicLink(execRoot.getRelative(link).getPathFile().toPath(), Paths.get(target));
  }

  private Artifact sourceArtifact(String path) {
    return ActionsTestUtil.createArtifact(ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)), path);
  }

  private void assertContent(String path, String content) throws Exception {
    assertThat(FileSystemUtils.readContent(execRoot.getRelative(path), UTF_8)).isEqualTo(content);
  }

  private static String[] copyCommand(String from, String to) {
    if (OS.getCurrent() == OS.WINDOWS) {
      return new String[] {
        System.getenv("SYSTEMROOT") + "\\System32\\cmd.exe",
        "/c",
        "copy",
        from.replace('/', '\\'),
        to.replace('/', '\\')
      };
    }
    return new String[] {"/bin/sh", "-c", "cp " + from + " " + to};
  }

  @Test
  public void pathMappedSpawn_runsAgainstMappedPathsAndMovesOutputsToExecPaths() throws Exception {
    Path input = execRoot.getRelative("bazel-out/k8-opt/bin/in.txt");
    input.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(input, UTF_8, "mapped");
    Spawn spawn =
        new SpawnBuilder(copyCommand("bazel-out/cfg/bin/in.txt", "bazel-out/cfg/bin/out.txt"))
            .withInput("bazel-out/k8-opt/bin/in.txt")
            .withOutput("bazel-out/k8-opt/bin/out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    assertThat(runner.canExec(spawn)).isTrue();
    SpawnResult result = exec(runner, spawn);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(
            FileSystemUtils.readContent(
                execRoot.getRelative("bazel-out/k8-opt/bin/out.txt"), UTF_8))
        .isEqualTo("mapped");
    assertThat(execRoot.getRelative("bazel-out/cfg").exists()).isFalse();
  }

  /** Runs the spawn and returns which of the paths in its execroot were symlinks. */
  private List<String> execAndGetSymlinks(Spawn spawn, String... paths) throws Exception {
    List<String> symlinks = new ArrayList<>();
    TreeDeleter recordingDeleter =
        new SynchronousTreeDeleter() {
          @Override
          public void deleteTree(Path path) throws IOException {
            Path sandboxExecRoot = path.getRelative("execroot").getRelative(execRoot.getBaseName());
            for (String candidate : paths) {
              if (sandboxExecRoot.getRelative(candidate).isSymbolicLink()) {
                symlinks.add(candidate);
              }
            }
            super.deleteTree(path);
          }
        };
    SpawnResult result = exec(createRunner(recordingDeleter), spawn);
    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    return symlinks;
  }

  @Test
  public void onlySourceDirectory_isStagedAsLink() throws Exception {
    createFile("bazel-out/k8-opt/bin/dir/sub/in.txt", "generated");
    createFile("pkg/dir/sub/in.txt", "source");
    Spawn spawn =
        new SpawnBuilder(
                copyCommand("bazel-out/cfg/bin/dir/sub/in.txt", "bazel-out/cfg/bin/out.txt"))
            .withInput("bazel-out/k8-opt/bin/dir")
            .withInput(sourceArtifact("pkg/dir"))
            .withOutput("bazel-out/k8-opt/bin/out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    List<String> symlinks = execAndGetSymlinks(spawn, "bazel-out/cfg/bin/dir", "pkg/dir");

    assertThat(symlinks).containsExactly("pkg/dir");
    assertContent("bazel-out/k8-opt/bin/out.txt", "generated");
  }

  @Test
  public void emptyTreeArtifact_receivesNoFilesFromSpawn() throws Exception {
    createFile("pkg/in.txt", "source");
    Path tree = execRoot.getRelative("bazel-out/k8-opt/bin/tree");
    tree.createDirectoryAndParents();
    ArtifactRoot binDir =
        ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, "bazel-out", "k8-opt", "bin");
    Spawn spawn =
        new SpawnBuilder(copyCommand("pkg/in.txt", "bazel-out/cfg/bin/tree/undeclared.txt"))
            .withInput(sourceArtifact("pkg/in.txt"))
            .withInput(ActionsTestUtil.createTreeArtifactWithGeneratingAction(binDir, "tree"))
            .setPathMapper(STRIP_CONFIG)
            .build();

    SpawnResult result = exec(runner, spawn);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(tree.getDirectoryEntries()).isEmpty();
  }

  private Spawn copyFromDirectory() {
    return new SpawnBuilder(copyCommand("pkg/dir/sub/in.txt", "out.txt"))
        .withInput(sourceArtifact("pkg/dir"))
        .withOutput("out.txt")
        .setPathMapper(STRIP_CONFIG)
        .build();
  }

  @Test
  public void sourceDirectory_survivesSynchronousDeletion() throws Exception {
    createFile("pkg/dir/sub/in.txt", "source");

    SpawnResult result = exec(runner, copyFromDirectory());

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(sandboxBase.getRelative("hardlink-sandbox/0").exists()).isFalse();
    assertContent("pkg/dir/sub/in.txt", "source");
  }

  @Test
  public void sourceDirectory_survivesAsynchronousDeletion() throws Exception {
    createFile("pkg/dir/sub/in.txt", "source");
    Path trash = sandboxBase.getRelative(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    AsynchronousTreeDeleter treeDeleter = new AsynchronousTreeDeleter(trash);

    SpawnResult result = exec(createRunner(treeDeleter), copyFromDirectory());
    treeDeleter.shutdown();

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(sandboxBase.getRelative("hardlink-sandbox/0").exists()).isFalse();
    assertThat(trash.getDirectoryEntries()).isEmpty();
    assertContent("pkg/dir/sub/in.txt", "source");
  }

  @Test
  public void sourceDirectory_survivesCleanupOfLeftoverSandboxAtServerStart() throws Exception {
    createFile("pkg/dir/sub/in.txt", "source");
    TreeDeleter keepingDeleter =
        new SynchronousTreeDeleter() {
          @Override
          public void deleteTree(Path path) {}
        };
    SpawnResult result = exec(createRunner(keepingDeleter), copyFromDirectory());
    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(sandboxBase.getRelative("hardlink-sandbox/0").exists()).isTrue();

    Path trash = sandboxBase.getRelative(AsynchronousTreeDeleter.MOVED_TRASH_DIR);
    SandboxModule sandboxModule = new SandboxModule();
    sandboxModule.treeDeleter = new AsynchronousTreeDeleter(trash);
    sandboxModule.cleanSandboxBaseOnFirstBuild(sandboxBase, trash, /* idleThreads= */ 4);
    sandboxModule.treeDeleter.shutdown();

    assertThat(sandboxBase.getDirectoryEntries()).containsExactly(trash);
    assertThat(trash.getDirectoryEntries()).isEmpty();
    assertContent("pkg/dir/sub/in.txt", "source");
  }

  @Test
  public void sourceDirectory_withNestedInput_leavesSourceUnchanged() throws Exception {
    createFile("pkg/dir/sub/in.txt", "source");
    Spawn spawn =
        new SpawnBuilder(copyCommand("pkg/dir/sub/in.txt", "out.txt"))
            .withInputs(
                sourceArtifact("pkg/dir/sub/in.txt"),
                sourceArtifact("pkg/dir"),
                sourceArtifact("pkg/dir/sub"))
            .withOutput("out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    SpawnResult result = exec(runner, spawn);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertContent("out.txt", "source");
    assertContent("pkg/dir/sub/in.txt", "source");
    assertThat(execRoot.getRelative("pkg/dir/sub").getDirectoryEntries()).hasSize(1);
  }

  @Test
  public void sourceDirectory_withNestedOutput_receivesOnlyDeclaredOutputs() throws Exception {
    createFile("pkg/dir/sub/in.txt", "source");
    String[] copyTwice =
        OS.getCurrent() == OS.WINDOWS
            ? new String[] {
              System.getenv("SYSTEMROOT") + "\\System32\\cmd.exe",
              "/c",
              "copy pkg\\dir\\sub\\in.txt pkg\\dir\\out.txt"
                  + " && copy pkg\\dir\\sub\\in.txt pkg\\dir\\undeclared.txt"
            }
            : new String[] {
              "/bin/sh",
              "-c",
              "cp pkg/dir/sub/in.txt pkg/dir/out.txt && cp pkg/dir/sub/in.txt"
                  + " pkg/dir/undeclared.txt"
            };
    Spawn spawn =
        new SpawnBuilder(copyTwice)
            .withInput(sourceArtifact("pkg/dir"))
            .withOutput("pkg/dir/out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    SpawnResult result = exec(runner, spawn);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertContent("pkg/dir/out.txt", "source");
    assertContent("pkg/dir/sub/in.txt", "source");
    assertThat(execRoot.getRelative("pkg/dir/undeclared.txt").exists()).isFalse();
  }

  @Test
  public void sourceDirectory_reachedThroughSymlink_keepsRelativeSymlinksInside() throws Exception {
    createFile("real/dir/sub/in.txt", "source");
    createRelativeSymlink("real/dir/sub/alias.txt", "../sub/in.txt");
    createRelativeSymlink("real/dir/dangling", "missing");
    createRelativeSymlink("pkg", "real");
    Spawn spawn =
        new SpawnBuilder(copyCommand("pkg/dir/sub/alias.txt", "out.txt"))
            .withInput(sourceArtifact("pkg/dir"))
            .withOutput("out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    assertThat(execAndGetSymlinks(spawn, "pkg/dir")).containsExactly("pkg/dir");
    assertContent("out.txt", "source");
    assertContent("real/dir/sub/alias.txt", "source");
  }

  @Test
  public void sourceDirectory_withSymlinkToOutside_isLinkedFileByFile() throws Exception {
    createFile("pkg/shared.txt", "shared");
    createFile("pkg/dir/sub/in.txt", "source");
    createRelativeSymlink("pkg/dir/sub/shared.txt", "../../shared.txt");
    Spawn spawn =
        new SpawnBuilder(copyCommand("pkg/dir/sub/shared.txt", "out.txt"))
            .withInput(sourceArtifact("pkg/dir"))
            .withOutput("out.txt")
            .setPathMapper(STRIP_CONFIG)
            .build();

    assertThat(execAndGetSymlinks(spawn, "pkg/dir")).isEmpty();
    assertContent("out.txt", "shared");
  }

  @Test
  public void spawnWithoutPathMapping_isRejected() {
    assertThat(runner.canExec(new SpawnBuilder("tool").build())).isFalse();
  }
}
