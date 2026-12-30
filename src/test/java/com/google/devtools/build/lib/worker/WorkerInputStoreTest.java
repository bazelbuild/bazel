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
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.EditTimestamp;
import com.google.devtools.build.lib.testutil.ManualClock;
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
  private static final PathFragment STORE_DIR = PathFragment.create("/inputs");

  private final ManualClock clock = new ManualClock();
  private final LimitedLinksFileSystem fileSystem = new LimitedLinksFileSystem(clock);
  private final Path sources = fileSystem.getPath("/sources");
  private final Path sandbox = fileSystem.getPath("/sandbox");
  private final Path storeDir = fileSystem.getPath(STORE_DIR);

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
  public void noticesEditBeforeAnotherLinkIsDeleted() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "old");
    clock.advanceMillis(1);
    StoredFile file = createLink(store, "first", source);
    createLink(store, "second", source);
    clock.advanceMillis(1);
    edit(sandbox.getChild("first"));

    assertThat(deleteLink(store, "second", file)).isFalse();

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  @Test
  public void noticesEditBetweenCheckAndNewLink() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "old");
    clock.advanceMillis(1);
    StoredFile file = createLink(store, "first", source);
    clock.advanceMillis(1);
    touch(sandbox.getChild("first"));
    clock.advanceMillis(1);
    fileSystem.afterNextDigest =
        () -> {
          clock.advanceMillis(1);
          edit(sandbox.getChild("first"));
          clock.advanceMillis(1);
        };
    createLink(store, "second", source);

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  @Test
  public void noticesEditInTheClockTickInWhichTheInputWasCreatedAndLinked() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    StoredFile file = createLink(store, "link", createSource("source", "old"));

    edit(sandbox.getChild("link"));

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  @Test
  public void noticesEditInTheClockTickOfTheModificationTimeRightAfterANewLink() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "old");
    fileSystem.afterNextHardLink =
        () -> {
          edit(sandbox.getChild("link"));
          clock.advanceMillis(1);
        };

    StoredFile file = createLink(store, "link", source);

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  @Test
  public void noticesEditWhileTheTimestampForALinkIsTaken(@TestParameter boolean newLink)
      throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "old");
    clock.advanceMillis(1);
    StoredFile file = createLink(store, "first", source);
    createLink(store, "second", source);
    clock.advanceMillis(1);
    fileSystem.beforeNextTimestamp =
        () -> {
          clock.advanceMillis(1);
          edit(sandbox.getChild("first"));
          clock.advanceMillis(1);
        };

    if (newLink) {
      createLink(store, "third", source);
    } else {
      deleteLink(store, "second", file);
    }

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  @Test
  public void noticesEditThatAnotherWorkerNoticesAtTheSameTime() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    Path source = createSource("source", "old");
    StoredFile file = createLink(store, "first", source);
    clock.advanceMillis(1);
    edit(sandbox.getChild("first"));
    // This deletes the edited file in the store.
    fileSystem.beforeNextDigest = () -> createLink(store, "second", source);

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();

    assertThat(FileSystemUtils.readContent(sandbox.getChild("second"), ISO_8859_1))
        .isEqualTo("old");
  }

  @Test
  public void doesNotDeleteAnotherFileInThePlaceOfALink() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    clock.advanceMillis(1);
    StoredFile file = createLink(store, "link", createSource("source", "contents"));
    Path link = sandbox.getChild("link");
    link.delete();
    FileSystemUtils.writeContentAsLatin1(link, "contents");

    assertThat(deleteLink(store, "link", file)).isFalse();

    assertThat(link.exists()).isTrue();
  }

  @Test
  public void readsAFileOnceForChecksThatBeganBeforeItsLastChange() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    StoredFile file = createLink(store, "link", createSource("source", "contents"));
    clock.advanceMillis(1);
    List<EditTimestamp> timestamps = new ArrayList<>();
    for (int i = 0; i < 3; i++) {
      EditTimestamp timestamp = new EditTimestamp(storeDir);
      assertThat(timestamp.isAfter(0)).isTrue();
      timestamps.add(timestamp);
    }
    clock.advanceMillis(1);
    touch(sandbox.getChild("link"));
    clock.advanceMillis(1);
    fileSystem.digests = 0;

    for (EditTimestamp timestamp : timestamps) {
      assertThat(file.wasModified(timestamp)).isFalse();
    }

    assertThat(fileSystem.digests).isEqualTo(1);
  }

  @Test
  public void noticesEditWhileTheFileIsReadInTheClockTickOfItsLastChange() throws Exception {
    WorkerInputStore store = new WorkerInputStore(storeDir);
    StoredFile file = createLink(store, "link", createSource("source", "old"));
    clock.advanceMillis(1);
    touch(sandbox.getChild("link"));
    fileSystem.afterNextDigest =
        () -> {
          edit(sandbox.getChild("link"));
          clock.advanceMillis(1);
        };

    // The edit came too late for this check.
    assertThat(file.wasModified(new EditTimestamp(storeDir))).isFalse();

    assertThat(file.wasModified(new EditTimestamp(storeDir))).isTrue();
  }

  /** Changes only the change time, like a tool that links or unlinks the file. */
  private static void touch(Path link) throws IOException {
    link.setLastModifiedTimeNanos(link.getLastModifiedTimeNanos());
  }

  private static void edit(Path link) throws IOException {
    long modificationTime = link.getLastModifiedTimeNanos();
    link.setWritable(true);
    FileSystemUtils.writeContentAsLatin1(link, "bad");
    link.setLastModifiedTimeNanos(modificationTime);
  }

  @Test
  public void concurrentWorkersGetTheRightContents() throws Exception {
    int workers = 8;
    WorkerInputStore store = new WorkerInputStore(storeDir, /* maxUnusedBytes= */ 20);
    List<Path> inputs = new ArrayList<>();
    for (int i = 0; i < 5; i++) {
      inputs.add(createSource("input" + i, "contents" + i));
    }
    clock.advanceMillis(1);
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
                  assertThat(file.wasModified(new EditTimestamp(storeDir))).isFalse();
                  assertThat(FileSystemUtils.readContent(sandbox.getChild(name), ISO_8859_1))
                      .isEqualTo(FileSystemUtils.readContent(input, ISO_8859_1));
                  if (request % 2 == 0 || !deleteLink(store, name, file)) {
                    sandbox.getChild(name).delete();
                    store.release(file);
                  }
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
        sandbox.getChild(name),
        source,
        FileArtifactValue.createForTesting(source),
        new EditTimestamp(storeDir));
  }

  private boolean deleteLink(WorkerInputStore store, String name, StoredFile file) {
    return store.deleteLink(file, sandbox.getChild(name), new EditTimestamp(storeDir));
  }

  private interface FileSystemAction {
    void run() throws IOException;
  }

  private static final class LimitedLinksFileSystem extends InMemoryFileSystem {
    private boolean hardLinksFail = false;
    private volatile int digests = 0;
    private FileSystemAction beforeNextDigest = () -> {};
    private FileSystemAction afterNextDigest = () -> {};
    private FileSystemAction afterNextHardLink = () -> {};
    private FileSystemAction beforeNextTimestamp = () -> {};

    LimitedLinksFileSystem(Clock clock) {
      super(clock, DigestHashFunction.SHA256);
    }

    @Override
    public byte[] getDigest(PathFragment path) throws IOException {
      if (!path.startsWith(STORE_DIR)) {
        return super.getDigest(path);
      }
      digests++;
      FileSystemAction before = beforeNextDigest;
      beforeNextDigest = () -> {};
      before.run();
      byte[] digest = super.getDigest(path);
      FileSystemAction after = afterNextDigest;
      afterNextDigest = () -> {};
      after.run();
      return digest;
    }

    @Override
    public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
        throws IOException {
      if (hardLinksFail) {
        throw new IOException(linkPath + " (Too many links)");
      }
      super.createFSDependentHardLink(linkPath, originalPath);
      FileSystemAction after = afterNextHardLink;
      afterNextHardLink = () -> {};
      after.run();
    }

    @Override
    public void setLastModifiedTimeNanos(PathFragment path, long newTime) throws IOException {
      if (path.equals(STORE_DIR)) {
        FileSystemAction before = beforeNextTimestamp;
        beforeNextTimestamp = () -> {};
        before.run();
      }
      super.setLastModifiedTimeNanos(path, newTime);
    }
  }
}
