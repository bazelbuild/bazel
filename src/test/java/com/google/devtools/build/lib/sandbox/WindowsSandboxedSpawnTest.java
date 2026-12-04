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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link WindowsSandboxedSpawn}. */
@RunWith(JUnit4.class)
public final class WindowsSandboxedSpawnTest {
  private Path testRoot;

  @Before
  public void setUp() throws Exception {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    testRoot = fileSystem.getPath(TestUtils.tmpDir());
    testRoot.createDirectoryAndParents();
  }

  @Test
  public void deleteRemovesPerSpawnSandboxDirectoryAndLeavesExecRootIntact() throws Exception {
    Path execRoot = testRoot.getRelative("execroot");
    Path execRootFile = execRoot.getRelative("pkg/out.txt");
    execRootFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.createEmptyFile(execRootFile);

    Path sandboxPath = testRoot.getRelative("sandbox/windows-sandbox/7");
    Path workFile = sandboxPath.getRelative("work/scratch.tmp");
    workFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.createEmptyFile(workFile);
    Path debugPath = sandboxPath.getRelative("debug.out");
    Path statsPath = sandboxPath.getRelative("stats.out");

    WindowsSandboxedSpawn spawn =
        new WindowsSandboxedSpawn(
            sandboxPath,
            execRoot,
            ImmutableMap.of("TMP", sandboxPath.getRelative("work").getPathString()),
            ImmutableList.of("windows-sandbox.exe", "--", "cmd.exe"),
            new SynchronousTreeDeleter(),
            debugPath,
            statsPath,
            "Genrule");

    assertThat(spawn.getSandboxExecRoot()).isEqualTo(execRoot);
    assertThat(spawn.writesOutputsInPlace()).isTrue();
    assertThat(spawn.getSandboxDebugPath()).isEqualTo(debugPath);
    assertThat(spawn.getStatisticsPath()).isEqualTo(statsPath);
    assertThat(sandboxPath.exists()).isTrue();

    spawn.delete();

    assertThat(sandboxPath.exists()).isFalse();
    assertThat(execRootFile.exists()).isTrue();
  }
}
