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

import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.sandbox.SpawnRunnerTestUtil.SpawnExecutionContextForTesting;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.time.Duration;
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
  private HardlinkSandboxedSpawnRunner runner;

  @Before
  public void createRunner() throws Exception {
    commandEnvironment = runtimeWrapper.newCommand();
    commandEnvironment
        .getLocalResourceManager()
        .setAvailableResources(LocalHostCapacity.getLocalHostCapacity());
    execRoot = commandEnvironment.getExecRoot();
    execRoot.createDirectoryAndParents();
    Path sandboxBase = execRoot.getRelative("sandbox");
    sandboxBase.createDirectory();
    runner =
        new HardlinkSandboxedSpawnRunner(
            commandEnvironment, sandboxBase, new SynchronousTreeDeleter());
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
    FileOutErr fileOutErr =
        new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));

    assertThat(runner.canExec(spawn)).isTrue();
    SpawnResult result =
        runner.exec(
            spawn, new SpawnExecutionContextForTesting(spawn, fileOutErr, Duration.ofMinutes(1)));

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(
            FileSystemUtils.readContent(
                execRoot.getRelative("bazel-out/k8-opt/bin/out.txt"), UTF_8))
        .isEqualTo("mapped");
    assertThat(execRoot.getRelative("bazel-out/cfg").exists()).isFalse();
  }

  @Test
  public void spawnWithoutPathMapping_isRejected() {
    assertThat(runner.canExec(new SpawnBuilder("tool").build())).isFalse();
  }
}
