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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** APFS tests for swapping a retained worker's private inputs without changing its cwd. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerInputSwapTest {
  private Path base;
  private Path worker;
  private Path active;
  private Path stage;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    base =
        new UnixFileSystem(DigestHashFunction.SHA256, "")
            .getPath(Files.createTempDirectory(tmp, "worker-input-swap-").toString())
            .resolveSymbolicLinks();
    worker = base.getChild("worker-1");
    worker.createDirectory();
    active = worker.getChild("inputs");
    active.createDirectory();
    stage = base.getChild(".bazel-clone-worker-inputs-stage-1");
    stage.createDirectory();
  }

  private static void write(Path path, String contents) throws IOException {
    FileSystemUtils.writeContent(path, contents.getBytes(UTF_8));
  }

  private static String read(Path path) throws IOException {
    try (InputStream in = path.getInputStream()) {
      return new String(in.readAllBytes(), UTF_8);
    }
  }

  @Test
  public void swapsNonemptyTreesWithoutMovingWorkerCwdOrOldReadHandle() throws Exception {
    Path cwd = worker.getRelative("execroot/workspace");
    cwd.createDirectoryAndParents();
    write(active.getChild("input.txt"), "old");
    write(stage.getChild("input.txt"), "new");
    write(stage.getChild("additional.txt"), "added");

    try (InputStream retained = active.getChild("input.txt").getInputStream()) {
      DarwinCloneWorkerInputSwap.publish(base, worker, stage);
      assertThat(read(active.getChild("input.txt"))).isEqualTo("new");
      assertThat(read(active.getChild("additional.txt"))).isEqualTo("added");
      assertThat(read(stage.getChild("input.txt"))).isEqualTo("old");
      assertThat(cwd.isDirectory()).isTrue();
      DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
      assertThat(stage.exists(Symlinks.NOFOLLOW)).isFalse();
      assertThat(read(active.getChild("input.txt"))).isEqualTo("new");
      assertThat(new String(retained.readAllBytes(), UTF_8)).isEqualTo("old");
    }
  }

  @Test
  public void refusesSymlinkedStagingLeafWithoutTouchingItsTarget() throws Exception {
    Path outside = base.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("secret"), "keep");
    stage.delete();
    stage.createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerInputSwap.publish(base, worker, stage));
    assertThat(read(outside.getChild("secret"))).isEqualTo("keep");
    assertThat(active.isDirectory()).isTrue();
  }

  @Test
  public void refusesSymlinkedActiveLeafWithoutTouchingStaging() throws Exception {
    Path outside = base.getChild("outside");
    outside.createDirectory();
    write(stage.getChild("input.txt"), "new");
    active.delete();
    active.createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerInputSwap.publish(base, worker, stage));
    assertThat(read(stage.getChild("input.txt"))).isEqualTo("new");
    assertThat(outside.getChild("input.txt").exists()).isFalse();
  }

  @Test
  public void refusesStagingInsideWorkerOrOutsideExpectedSiblingName() throws Exception {
    Path nested = worker.getChild(".bazel-clone-worker-inputs-stage-nested");
    nested.createDirectory();
    Path unreserved = base.getChild("unreserved");
    unreserved.createDirectory();

    assertThrows(IOException.class, () -> DarwinCloneWorkerInputSwap.publish(base, worker, nested));
    assertThrows(
        IOException.class, () -> DarwinCloneWorkerInputSwap.publish(base, worker, unreserved));
    assertThat(active.isDirectory()).isTrue();
  }

  @Test
  public void disposingSubstitutedSymlinkDoesNotTouchOutsideTree() throws Exception {
    Path outside = base.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("secret"), "keep");
    stage.delete();
    stage.createSymbolicLink(outside.asFragment());

    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);

    assertThat(read(outside.getChild("secret"))).isEqualTo("keep");
    assertThat(stage.exists()).isFalse();
  }

  @Test
  public void disposingReplacedStageAfterPublicationDoesNotFollowSymlink() throws Exception {
    Path outside = base.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("secret"), "keep");
    write(active.getChild("input.txt"), "old");
    write(stage.getChild("input.txt"), "new");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage);

    Path savedOldInputs = base.getChild("saved-old-inputs");
    stage.renameTo(savedOldInputs);
    stage.createSymbolicLink(outside.asFragment());
    assertThat(stage.isSymbolicLink()).isTrue();

    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);

    assertThat(stage.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(outside.getChild("secret"))).isEqualTo("keep");
    assertThat(read(savedOldInputs.getChild("input.txt"))).isEqualTo("old");
    assertThat(read(active.getChild("input.txt"))).isEqualTo("new");
  }

  @Test
  public void disposingOldTreeDoesNotFollowReplacedNestedDirectory() throws Exception {
    Path outside = base.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("secret"), "keep");
    Path oldDirectory = active.getChild("nested");
    oldDirectory.createDirectory();
    write(oldDirectory.getChild("input.txt"), "old");
    write(stage.getChild("input.txt"), "new");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage);

    Path savedOldDirectory = base.getChild("saved-old-directory");
    stage.getChild("nested").renameTo(savedOldDirectory);
    stage.getChild("nested").createSymbolicLink(outside.asFragment());
    assertThat(stage.getChild("nested").isSymbolicLink()).isTrue();

    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);

    assertThat(stage.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(outside.getChild("secret"))).isEqualTo("keep");
    assertThat(read(savedOldDirectory.getChild("input.txt"))).isEqualTo("old");
    assertThat(read(active.getChild("input.txt"))).isEqualTo("new");
  }
}
