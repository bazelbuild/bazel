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
package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerInputStore.StoredFile;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CyclicBarrier;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link WorkerInputStore}. {@link WorkerExecRootTest} has more. */
@RunWith(TestParameterInjector.class)
public final class WorkerInputStoreTest {
  private final LimitedLinksFileSystem fileSystem = new LimitedLinksFileSystem();
  private final Path sources = fileSystem.getPath("/sources");
  private final Path sandbox = fileSystem.getPath("/sandbox");
  private final Path storeDir = fileSystem.getPath("/inputs");

  @Before
  public void createDirectories() throws IOException {
    sources.createDirectory();
    sandbox.createDirectory();
    storeDir.createDirectory();
  }

  @Test
  public void permissionsDoNotDependOnTheFirstSource(@TestParameter boolean readOnlyFirst)
      throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path readOnly = createSource("read_only", "same");
    readOnly.chmod(0444);
    Path writable = createSource("writable", "same");
    writable.chmod(0755);

    createLink(store, "first", readOnlyFirst ? readOnly : writable);
    createLink(store, "second", readOnlyFirst ? writable : readOnly);

    assertThat(storeDir.getDirectoryEntries()).hasSize(1);
    assertThat(sandbox.getChild("first").stat().getPermissions()).isEqualTo(0555);
    assertThat(sandbox.getChild("second").stat().getPermissions()).isEqualTo(0555);
    assertThat(readOnly.stat().getPermissions()).isEqualTo(0444);
    assertThat(writable.stat().getPermissions()).isEqualTo(0755);
  }

  @Test
  public void newLinkIsReadOnlyAfterAToolMadeAnotherOneWritable() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "contents");
    createLink(store, "first", source);
    sandbox.getChild("first").setWritable(true);

    createLink(store, "second", source);

    assertThat(storeDir.getDirectoryEntries()).hasSize(1);
    assertThat(sandbox.getChild("second").isWritable()).isFalse();
  }

  @Test
  public void doesNotLinkEmptyFiles() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);

    assertThat(createLink(store, "link", createSource("empty", ""))).isNull();

    assertThat(sandbox.getChild("link").exists()).isFalse();
    assertThat(storeDir.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void deletesUnusedFilesOnceTheyTakeUpTooMuchSpace() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir, /* maxUnusedBytes= */ 10);
    StoredFile first = createLink(store, "first", createSource("first", "first."));
    StoredFile second = createLink(store, "second", createSource("second", "second"));
    createLink(store, "used", createSource("used", "still used"));

    store.release(first);
    assertThat(storeDir.getDirectoryEntries()).hasSize(3);

    // A new link to an unused file takes it into use again.
    first = createLink(store, "first_again", sources.getChild("first"));
    store.release(second);
    assertThat(storeDir.getDirectoryEntries()).hasSize(3);

    store.release(first);
    assertThat(storeDir.getDirectoryEntries()).hasSize(1);
    assertThat(createLink(store, "used_again", sources.getChild("used"))).isNotNull();
    assertThat(storeDir.getDirectoryEntries()).hasSize(1);
  }

  @Test
  public void keepsNoUnusedCopyIfItsLinkFails() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir, /* maxUnusedBytes= */ 10);
    StoredFile used = createLink(store, "used", createSource("used", "used"));
    fileSystem.hardLinksFail = true;

    for (int i = 0; i < 3; i++) {
      assertThat(createLink(store, "link" + i, createSource("input" + i, "contents" + i))).isNull();
      assertThat(storeDir.getDirectoryEntries()).hasSize(1);
    }
    // As with too many links to a file, which stays for the workers that have one.
    assertThat(createLink(store, "used_again", sources.getChild("used"))).isNull();
    assertThat(storeDir.getDirectoryEntries()).hasSize(1);

    // The deleted files don't count as unused ones, so this one still fits.
    store.release(used);
    assertThat(storeDir.getDirectoryEntries()).hasSize(1);
  }

  @Test
  public void concurrentWorkersGetTheRightContents() throws Exception {
    int workers = 8;
    WorkerInputStore store = new WorkerInputStore(storeDir, /* maxUnusedBytes= */ 20);
    List<Path> inputs = new ArrayList<>();
    for (int i = 0; i < 5; i++) {
      inputs.add(createSource("input" + i, "contents" + i));
    }
    CyclicBarrier start = new CyclicBarrier(workers);
    List<TestThread> threads = new ArrayList<>();
    for (int i = 0; i < workers; i++) {
      int worker = i;
      threads.add(
          new TestThread(
              () -> {
                start.await();
                for (int request = 0; request < 200; request++) {
                  Path input = inputs.get((worker + request) % inputs.size());
                  String name = "worker" + worker;
                  StoredFile file = createLink(store, name, input);
                  assertThat(file).isNotNull();
                  if (request % 50 == worker) {
                    store.deleteUnusedFiles();
                  }
                  assertThat(file.wasModified()).isFalse();
                  assertThat(FileSystemUtils.readContent(sandbox.getChild(name), ISO_8859_1))
                      .isEqualTo(FileSystemUtils.readContent(input, ISO_8859_1));
                  sandbox.getChild(name).delete();
                  store.release(file);
                }
              }));
    }
    threads.forEach(Thread::start);
    for (TestThread thread : threads) {
      thread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    }

    store.deleteUnusedFiles();
    assertThat(storeDir.getDirectoryEntries()).isEmpty();
    // The size of the unused files is still right: two of them fit, and a third one doesn't.
    for (int i = 0; i < 3; i++) {
      store.release(createLink(store, "last" + i, inputs.get(i)));
      assertThat(storeDir.getDirectoryEntries()).hasSize(i < 2 ? i + 1 : 0);
    }
  }

  private Path createSource(String name, String contents) throws IOException {
    Path source = sources.getChild(name);
    FileSystemUtils.writeContentAsLatin1(source, contents);
    return source;
  }

  private StoredFile createLink(WorkerInputStore store, String name, Path source)
      throws IOException {
    return store.createLink(
        sandbox.getChild(name), source, FileArtifactValue.createForTesting(source));
  }

  private static final class LimitedLinksFileSystem extends InMemoryFileSystem {
    private boolean hardLinksFail = false;

    LimitedLinksFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
        throws IOException {
      if (hardLinksFail) {
        throw new IOException(linkPath + " (Too many links)");
      }
      super.createFSDependentHardLink(linkPath, originalPath);
    }
  }
}
