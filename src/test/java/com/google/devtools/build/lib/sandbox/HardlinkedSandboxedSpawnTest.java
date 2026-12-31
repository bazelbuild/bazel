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
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.TooManyHardLinksException;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.util.concurrent.CountDownLatch;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link HardlinkedSandboxedSpawn}. */
@RunWith(JUnit4.class)
public final class HardlinkedSandboxedSpawnTest {
  private static final PathFragment INPUT = PathFragment.create("input.txt");

  private final CountDownLatch firstDeletionStarted = new CountDownLatch(1);
  private final CountDownLatch releaseFirstDeletion = new CountDownLatch(1);

  /** Trees whose existence keeps new hard links from being created. */
  private ImmutableList<Path> treesWithLinks = ImmutableList.of();

  private IOException linkError = new TooManyHardLinksException("Too many links");

  private final Scratch scratch =
      new Scratch(
          new InMemoryFileSystem(DigestHashFunction.SHA256) {
            @Override
            public void createFSDependentHardLink(PathFragment link, PathFragment original)
                throws IOException {
              for (Path tree : treesWithLinks) {
                if (tree.exists()) {
                  throw linkError;
                }
              }
              super.createFSDependentHardLink(link, original);
            }

            @Override
            public void deleteTree(PathFragment path) throws IOException {
              if (path.getBaseName().equals("0")) {
                firstDeletionStarted.countDown();
                try {
                  releaseFirstDeletion.await();
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                  throw new IOException(e);
                }
              }
              super.deleteTree(path);
            }
          });

  @Test
  public void createFileSystem_tooManyLinks_deletesPendingTreesUntilLinkWorks() throws Exception {
    Path trashBase = scratch.dir("/trash");
    AsynchronousTreeDeleter deleter = deleterWithPendingTrees(trashBase);
    treesWithLinks = ImmutableList.of(trashBase.getChild("1"), trashBase.getChild("2"));
    Path source = scratch.file("/workspace/input.txt", "input");

    Path staged = stage(source, deleter);

    assertThat(staged.stat().getNodeId()).isEqualTo(source.stat().getNodeId());
    assertThat(trashBase.getChild("3").exists()).isTrue();
    releaseFirstDeletion.countDown();
    deleter.shutdown();
    assertThat(trashBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void createFileSystem_otherLinkError_copiesAndKeepsPendingTrees() throws Exception {
    Path trashBase = scratch.dir("/trash");
    AsynchronousTreeDeleter deleter = deleterWithPendingTrees(trashBase);
    Path source = scratch.file("/workspace/input.txt", "input");
    treesWithLinks = ImmutableList.of(source);
    linkError = new IOException("Operation not permitted");

    Path staged = stage(source, deleter);

    assertThat(staged.stat().getNodeId()).isNotEqualTo(source.stat().getNodeId());
    assertThat(trashBase.getDirectoryEntries()).hasSize(4);
    releaseFirstDeletion.countDown();
    deleter.shutdown();
  }

  @Test
  public void createFileSystem_linkFailsWithoutPendingTrees_copies() throws Exception {
    Path source = scratch.file("/workspace/input.txt", "input");
    treesWithLinks = ImmutableList.of(source);

    Path staged = stage(source, new AsynchronousTreeDeleter(scratch.dir("/trash")));

    assertThat(staged.stat().getNodeId()).isNotEqualTo(source.stat().getNodeId());
    assertThat(staged.stat().getSize()).isEqualTo(source.stat().getSize());
  }

  /** Returns a deleter with trees 1 to 3 waiting while its only worker blocks on tree 0. */
  private AsynchronousTreeDeleter deleterWithPendingTrees(Path trashBase) throws Exception {
    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(trashBase);
    deleter.deleteTree(scratch.dir("/old/0"));
    firstDeletionStarted.await();
    for (int i = 1; i <= 3; i++) {
      deleter.deleteTree(scratch.dir("/old/" + i));
    }
    return deleter;
  }

  private Path stage(Path source, TreeDeleter treeDeleter) throws Exception {
    Path sandboxPath = scratch.dir("/sandbox/1");
    Path sandboxExecRoot = scratch.dir("/sandbox/1/execroot");
    new HardlinkedSandboxedSpawn(
            sandboxPath,
            sandboxExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(INPUT, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            /* writableDirs= */ ImmutableSet.of(),
            treeDeleter,
            /* sandboxDebugPath= */ null,
            /* statisticsPath= */ null,
            /* sandboxDebug= */ false,
            /* interactiveDebugArguments= */ null,
            "SomeMnemonic")
        .createFileSystem();
    return sandboxExecRoot.getRelative(INPUT);
  }
}
