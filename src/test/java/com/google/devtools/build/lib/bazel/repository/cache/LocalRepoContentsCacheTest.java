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
package com.google.devtools.build.lib.bazel.repository.cache;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeFalse;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;

import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.util.Collection;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link LocalRepoContentsCache}. */
@RunWith(JUnit4.class)
public final class LocalRepoContentsCacheTest {
  private static Path newCachePath() throws IOException {
    return TestUtils.createUniqueTmpDir(new JavaIoFileSystem(DigestHashFunction.SHA256));
  }

  private static LocalRepoContentsCache newCache(Path cachePath) {
    var cache = new LocalRepoContentsCache();
    cache.setPath(cachePath);
    return cache;
  }

  /** Creates a contents directory with a file in a subdirectory, all of them read-only if asked. */
  private static Path addContents(Path contentsDir, boolean readOnly) throws IOException {
    Path subDir = contentsDir.getChild("sub");
    subDir.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(subDir.getChild("file"), "contents");
    if (readOnly) {
      subDir.getChild("file").setWritable(false);
      subDir.setWritable(false);
      contentsDir.setWritable(false);
    }
    return contentsDir;
  }

  /** Returns a name of the form of an entry directory, that is, a predeclared inputs hash. */
  private static String hash(char c) {
    return String.valueOf(c).repeat(64);
  }

  /** Returns a name of the form of a contents directory below an entry directory. */
  private static String uuid() {
    return UUID.randomUUID().toString();
  }

  private static void assertTrashIsEmpty(Path cachePath) throws IOException {
    assertThat(cachePath.getChild(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
  }

  @Test
  public void gc_deletesEntryWithReadOnlyContents() throws Exception {
    // Windows has no read-only directories.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    Path cachePath = newCachePath();
    Path entryDir = cachePath.getChild(hash('a'));
    String name = uuid();
    Path contentsDir = addContents(entryDir.getChild(name), /* readOnly= */ true);
    Path recordedInputsFile = entryDir.getChild(name + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(recordedInputsFile, "inputs");
    recordedInputsFile.setLastModifiedTimeNanos(1);

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

    assertThat(recordedInputsFile.exists()).isFalse();
    assertThat(contentsDir.exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void gc_deletesOldContentsWithoutRecordedInputs() throws Exception {
    Path cachePath = newCachePath();
    Path entryDir = cachePath.getChild(hash('a'));
    // Left behind by a GC that deleted the recorded inputs file, but couldn't move the read-only
    // directory to the trash.
    Path orphan =
        addContents(entryDir.getChild(uuid()), /* readOnly= */ OS.getCurrent() != OS.WINDOWS);
    orphan.setLastModifiedTimeNanos(1);
    // Too recent to be sure that no server is still moving it into the cache.
    Path recentOrphan = addContents(entryDir.getChild(uuid()), /* readOnly= */ false);
    String usedName = uuid();
    Path used = addContents(entryDir.getChild(usedName), /* readOnly= */ false);
    used.setLastModifiedTimeNanos(1);
    FileSystemUtils.writeContentAsLatin1(entryDir.getChild(usedName + ".recorded_inputs"), "");

    newCache(cachePath).createGcIdleTask(Duration.ZERO, Duration.ZERO).run();

    assertThat(orphan.exists()).isFalse();
    assertThat(recentOrphan.exists()).isTrue();
    assertThat(used.exists()).isTrue();
    assertTrashIsEmpty(cachePath);
  }

  /** Root can read and write files and directories regardless of their permissions. */
  private static void assumeNotRoot() {
    assumeFalse(System.getProperty("user.name").equals("root"));
  }

  /** Creates a fetched repo below {@code outputBase} with its marker file. */
  private static Path addFetchedRepo(Path outputBase) throws IOException {
    Path repoDir = outputBase.getRelative("external/repo");
    repoDir.getRelative("sub").createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(repoDir.getChild("BUILD"), "");
    FileSystemUtils.writeContentAsLatin1(repoDir.getRelative("sub/data"), "data");
    Path tool = repoDir.getChild("tool.sh");
    FileSystemUtils.writeContentAsLatin1(tool, "#!/bin/sh");
    tool.setExecutable(true);
    FileSystemUtils.writeContentAsLatin1(outputBase.getRelative("external/@repo.marker"), "inputs");
    return repoDir;
  }

  private static LocalRepoContentsCache.CandidateRepo moveToCache(
      Path outputBase, boolean readOnly, StoredEventHandler eventHandler) throws IOException {
    var cache = newCache(outputBase.getChild("cache"));
    cache.setReadOnly(readOnly);
    return cache.moveToCache(
        outputBase.getRelative("external/repo"),
        outputBase.getRelative("external/@repo.marker"),
        hash('a'),
        eventHandler);
  }

  @Test
  public void moveToCache_readOnly_makesEntryReadOnly() throws Exception {
    // Windows has no link counts, so entries stay writable there.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    assumeNotRoot();
    Path outputBase = newCachePath();
    Path repoDir = addFetchedRepo(outputBase);
    var eventHandler = new StoredEventHandler();

    Path contentsDir = moveToCache(outputBase, /* readOnly= */ true, eventHandler).contentsDir();

    assertThat(eventHandler.getEvents()).isEmpty();
    assertThat(repoDir.isSymbolicLink()).isTrue();
    assertThat(contentsDir.isWritable()).isFalse();
    assertThat(contentsDir.getChild("sub").isWritable()).isFalse();
    assertThat(contentsDir.getChild("BUILD").isWritable()).isFalse();
    assertThat(contentsDir.getRelative("sub/data").isWritable()).isFalse();
    assertThat(contentsDir.getChild("tool.sh").isWritable()).isFalse();
    assertThat(contentsDir.getChild("tool.sh").isExecutable()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(repoDir.getRelative("sub/data")))
        .isEqualTo("data");
  }

  @Test
  public void moveToCache_readOnlyWithoutUnixPermissions_usesWritableEntry() throws Exception {
    // Its paths have no java.nio.file.Path, so there are no Unix permissions or link counts, as on
    // Windows.
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path outputBase = fs.getPath("/output_base");
    addFetchedRepo(outputBase);

    Path contentsDir =
        moveToCache(outputBase, /* readOnly= */ true, new StoredEventHandler()).contentsDir();

    // The same entry as without the flag, so turning it on doesn't refetch repos.
    assertThat(contentsDir.getParentDirectory())
        .isEqualTo(outputBase.getRelative("cache/" + hash('a')));
  }

  @Test
  public void moveToCache_notReadOnly_leavesEntryWritable() throws Exception {
    Path outputBase = newCachePath();
    addFetchedRepo(outputBase);

    Path contentsDir =
        moveToCache(outputBase, /* readOnly= */ false, new StoredEventHandler()).contentsDir();

    assertThat(contentsDir.isWritable()).isTrue();
    assertThat(contentsDir.getRelative("sub/data").isWritable()).isTrue();
  }

  @Test
  public void moveToCache_readOnlyAndWritableEntriesAreSeparate() throws Exception {
    // Without Unix permissions, as on Windows, there are no read-only entries.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    Path root = newCachePath();
    Path cachePath = root.getChild("cache");
    var readOnlyCache = newCache(cachePath);
    readOnlyCache.setReadOnly(true);
    var writableCache = newCache(cachePath);
    Path readOnlyOutputBase = root.getChild("read_only_output_base");
    addFetchedRepo(readOnlyOutputBase);
    Path writableOutputBase = root.getChild("writable_output_base");
    addFetchedRepo(writableOutputBase);

    var readOnlyEntry =
        readOnlyCache.moveToCache(
            readOnlyOutputBase.getRelative("external/repo"),
            readOnlyOutputBase.getRelative("external/@repo.marker"),
            hash('a'),
            new StoredEventHandler());
    // A workspace without the flag doesn't see the read-only entry, so it fetches the repo and
    // adds a writable entry.
    assertThat(writableCache.getCandidateRepos(hash('a'))).isEmpty();
    var writableEntry =
        writableCache.moveToCache(
            writableOutputBase.getRelative("external/repo"),
            writableOutputBase.getRelative("external/@repo.marker"),
            hash('a'),
            new StoredEventHandler());

    assertThat(readOnlyCache.getCandidateRepos(hash('a'))).containsExactly(readOnlyEntry);
    assertThat(writableCache.getCandidateRepos(hash('a'))).containsExactly(writableEntry);
    assertThat(writableEntry.contentsDir().isWritable()).isTrue();
    assertThat(writableEntry.contentsDir().getRelative("sub/data").isWritable()).isTrue();

    // GC deletes both, including the read-only one.
    readOnlyEntry.recordedInputsFile().setLastModifiedTimeNanos(1);
    writableEntry.recordedInputsFile().setLastModifiedTimeNanos(1);
    writableCache.createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

    assertThat(readOnlyEntry.contentsDir().exists()).isFalse();
    assertThat(writableEntry.contentsDir().exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void isLinkedToEntryWithOtherReadOnlySetting() throws Exception {
    // Without Unix permissions, as on Windows, there are no read-only entries.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    Path outputBase = newCachePath();
    Path repoDir = addFetchedRepo(outputBase);
    var cache = newCache(outputBase.getChild("cache"));
    cache.setReadOnly(true);

    assertThat(cache.isLinkedToEntryWithOtherReadOnlySetting(repoDir, hash('a'))).isFalse();
    cache.moveToCache(
        repoDir,
        outputBase.getRelative("external/@repo.marker"),
        hash('a'),
        new StoredEventHandler());

    assertThat(cache.isLinkedToEntryWithOtherReadOnlySetting(repoDir, hash('a'))).isFalse();
    assertThat(cache.isLinkedToEntryWithOtherReadOnlySetting(repoDir, hash('b'))).isFalse();
    cache.setReadOnly(false);
    assertThat(cache.isLinkedToEntryWithOtherReadOnlySetting(repoDir, hash('a'))).isTrue();
    assertThat(cache.isLinkedToEntryWithOtherReadOnlySetting(repoDir, hash('b'))).isFalse();
  }

  @Test
  public void moveToCache_readOnly_leavesSymlinkTargetsWritable() throws Exception {
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    Path outputBase = newCachePath();
    Path repoDir = addFetchedRepo(outputBase);
    Path outside = outputBase.getChild("outside");
    FileSystemUtils.writeContentAsLatin1(outside, "outside");
    repoDir.getChild("link").createSymbolicLink(outside);

    Path contentsDir =
        moveToCache(outputBase, /* readOnly= */ true, new StoredEventHandler()).contentsDir();

    assertThat(contentsDir.getChild("link").isSymbolicLink()).isTrue();
    assertThat(outside.isWritable()).isTrue();
  }

  @Test
  public void moveToCache_readOnly_leavesHardlinkedFilesWritable() throws Exception {
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    assumeNotRoot();
    Path outputBase = newCachePath();
    Path repoDir = addFetchedRepo(outputBase);
    // As linked from the repository cache by --experimental_repository_cache_hardlinks.
    Path downloadCacheFile = outputBase.getChild("download_cache_file");
    FileSystemUtils.writeContentAsLatin1(downloadCacheFile, "downloaded");
    downloadCacheFile.createHardLink(repoDir.getChild("downloaded"));

    Path contentsDir =
        moveToCache(outputBase, /* readOnly= */ true, new StoredEventHandler()).contentsDir();

    assertThat(downloadCacheFile.isWritable()).isTrue();
    assertThat(contentsDir.getChild("downloaded").isWritable()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(contentsDir.getChild("downloaded")))
        .isEqualTo("downloaded");
    assertThat(contentsDir.getChild("BUILD").isWritable()).isFalse();
  }

  @Test
  public void moveToCache_readOnlyFails_leavesEntryWritableAndWarns() throws Exception {
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    assumeNotRoot();
    // Lists directories in name order, so that the other files are made read-only before the
    // unreadable directory is reached.
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
            return ImmutableList.sortedCopyOf(super.getDirectoryEntries(path));
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    Path repoDir = addFetchedRepo(outputBase);
    Path unreadable = repoDir.getChild("z_unreadable");
    unreadable.createDirectory();
    unreadable.chmod(0300);
    var eventHandler = new StoredEventHandler();

    var entry = moveToCache(outputBase, /* readOnly= */ true, eventHandler);

    Path contentsDir = entry.contentsDir();
    assertThat(entry.recordedInputsFile().exists()).isTrue();
    assertThat(repoDir.isSymbolicLink()).isTrue();
    assertThat(contentsDir.isWritable()).isTrue();
    assertThat(contentsDir.getChild("sub").isWritable()).isTrue();
    assertThat(contentsDir.getChild("BUILD").isWritable()).isTrue();
    assertThat(contentsDir.getRelative("sub/data").isWritable()).isTrue();
    assertThat(contentsDir.getChild("tool.sh").isWritable()).isTrue();
    assertThat(eventHandler.getEvents()).hasSize(1);
    assertThat(eventHandler.getEvents().get(0).getKind()).isEqualTo(EventKind.WARNING);
    assertThat(eventHandler.getEvents().get(0).getMessage()).contains("It stays writable.");
    contentsDir.getChild("z_unreadable").chmod(0700);
  }

  @Test
  public void gc_deletesReadOnlyEntryThatAnOlderGcFailedToDelete() throws Exception {
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    assumeNotRoot();
    Path outputBase = newCachePath();
    addFetchedRepo(outputBase);
    var entry = moveToCache(outputBase, /* readOnly= */ true, new StoredEventHandler());
    Path contentsDir = entry.contentsDir();
    Path cachePath = outputBase.getChild("cache");
    // A GC that doesn't make the directory writable first deletes the recorded inputs file, and
    // then fails to move the directory to the trash, at least on Linux.
    entry.recordedInputsFile().delete();
    if (OS.getCurrent() == OS.LINUX) {
      Path trashDir = cachePath.getChild(LocalRepoContentsCache.TRASH_PATH);
      assertThrows(IOException.class, () -> contentsDir.renameTo(trashDir.getChild("old-gc")));
    }
    contentsDir.setLastModifiedTimeNanos(1);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, Duration.ZERO).run();

    assertThat(contentsDir.exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void gc_keepsDirectoriesItDidNotCreate() throws Exception {
    Path cachePath = newCachePath();
    Path orphan =
        addContents(cachePath.getRelative(hash('a') + "/" + uuid()), /* readOnly= */ false);
    // Directories of a different cache layout sharing this root, which have no recorded inputs
    // file next to them: entry, trash and lease directories in a versioned subdirectory.
    Path otherLayoutEntry =
        addContents(cachePath.getRelative("v2/" + hash('b') + "/" + uuid()), /* readOnly= */ false);
    Path otherLayoutTrash =
        addContents(cachePath.getRelative("v2/_trash/" + uuid()), /* readOnly= */ false);
    Path otherLayoutLeases =
        addContents(cachePath.getRelative("v2/_leases"), /* readOnly= */ false);
    // A directory not named like a contents directory, in an entry directory.
    Path notContents =
        addContents(cachePath.getRelative(hash('c') + "/not-a-uuid"), /* readOnly= */ false);
    // A contents directory in a directory not named like an entry directory.
    Path notInEntry =
        addContents(cachePath.getRelative("not-a-hash/" + uuid()), /* readOnly= */ false);
    for (Path dir :
        new Path[] {
          orphan,
          otherLayoutEntry,
          otherLayoutEntry.getParentDirectory(),
          otherLayoutTrash,
          otherLayoutTrash.getParentDirectory(),
          otherLayoutLeases,
          notContents,
          notInEntry
        }) {
      // Old enough to be collected if it were an orphan.
      dir.setLastModifiedTimeNanos(1);
    }

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

    assertThat(orphan.exists()).isFalse();
    assertThat(otherLayoutEntry.exists()).isTrue();
    assertThat(otherLayoutTrash.exists()).isTrue();
    assertThat(otherLayoutLeases.exists()).isTrue();
    assertThat(notContents.exists()).isTrue();
    assertThat(notInEntry.exists()).isTrue();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void gc_continuesPastDirectoriesItCannotMove() throws Exception {
    String stuckEntry = uuid();
    String stuckOrphan = uuid();
    Path cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // As for a directory owned by another user, which can't be made writable.
                String name = sourcePath.getBaseName();
                if (name.equals(stuckEntry) || name.equals(stuckOrphan)) {
                  throw new IOException(sourcePath + " (Permission denied)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    Path stuck =
        addContents(cachePath.getRelative(hash('a') + "/" + stuckEntry), /* readOnly= */ false);
    Path stuckInputs = cachePath.getRelative(hash('a') + "/" + stuckEntry + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(stuckInputs, "stuck");
    stuckInputs.setLastModifiedTimeNanos(1);
    Path stuck2 =
        addContents(cachePath.getRelative(hash('b') + "/" + stuckOrphan), /* readOnly= */ false);
    stuck2.setLastModifiedTimeNanos(1);
    Path orphan =
        addContents(cachePath.getRelative(hash('c') + "/" + uuid()), /* readOnly= */ false);
    orphan.setLastModifiedTimeNanos(1);
    String oldName = uuid();
    Path old = addContents(cachePath.getRelative(hash('d') + "/" + oldName), /* readOnly= */ false);
    Path recordedInputsFile = cachePath.getRelative(hash('d') + "/" + oldName + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(recordedInputsFile, "inputs");
    recordedInputsFile.setLastModifiedTimeNanos(1);

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

    assertThat(stuck.exists()).isTrue();
    assertThat(stuckInputs.exists()).isFalse();
    assertThat(stuck2.exists()).isTrue();
    assertThat(orphan.exists()).isFalse();
    assertThat(old.exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void gc_retriesADirectoryItCannotMoveAndWarnsOnce() throws Exception {
    String stuckName = uuid();
    var renames = new AtomicInteger();
    Path cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                if (sourcePath.getBaseName().equals(stuckName)) {
                  renames.incrementAndGet();
                  throw new IOException(sourcePath + " (Device or resource busy)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    // Recently changed, as if making it writable for the move had just updated its ctime
    // (JavaIoFileSystem reports the mtime as the ctime).
    Path stuck =
        addContents(cachePath.getRelative(hash('a') + "/" + stuckName), /* readOnly= */ false);
    Path stuckInputs = cachePath.getRelative(hash('a') + "/" + stuckName + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(stuckInputs, "stuck");
    stuckInputs.setLastModifiedTimeNanos(1);
    var warnings = new AtomicInteger();
    Logger logger = Logger.getLogger(LocalRepoContentsCache.class.getName());
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            if (record.getLevel().intValue() >= Level.WARNING.intValue()) {
              warnings.incrementAndGet();
            }
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      var cache = newCache(cachePath);
      cache.createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

      // The orphan pass retried the directory in the same run despite its recent ctime.
      assertThat(stuckInputs.exists()).isFalse();
      assertThat(renames.get()).isEqualTo(2);

      cache.createGcIdleTask(Duration.ofDays(1), Duration.ZERO).run();

      assertThat(renames.get()).isEqualTo(3);
      assertThat(warnings.get()).isEqualTo(1);
      assertThat(stuck.exists()).isTrue();
    } finally {
      logger.removeHandler(handler);
    }
  }

  @Test
  public void gc_releasesLockBetweenEntries() throws Exception {
    var root = TestUtils.createUniqueTmpDir(null).asFragment();
    var sharedLocksAcquired = new AtomicInteger();
    var fs =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            var entries = super.readdir(path, followSymlinks);
            if (!path.equals(root)) {
              return entries;
            }
            return Collections2.transform(
                entries,
                entry -> {
                  if (entry.getType() == Dirent.Type.DIRECTORY
                      && !entry.getName().equals(LocalRepoContentsCache.TRASH_PATH)) {
                    try (var lock =
                        FileSystemLock.tryGet(
                            getPath(root).getRelative(LocalRepoContentsCache.LOCK_PATH),
                            LockMode.SHARED)) {
                      sharedLocksAcquired.incrementAndGet();
                    } catch (IOException e) {
                      throw new UncheckedIOException(e);
                    }
                  }
                  return entry;
                });
          }
        };
    var cachePath = fs.getPath(root);
    for (String hash : new String[] {"first", "second"}) {
      var entry = cachePath.getRelative(hash);
      entry.getRelative("repo").createDirectoryAndParents();
      var inputs = entry.getRelative("repo.recorded_inputs");
      FileSystemUtils.writeContentAsLatin1(inputs, hash);
      inputs.setLastModifiedTimeNanos(1);
    }
    var cache = new LocalRepoContentsCache();
    cache.setPath(cachePath);

    cache.createGcIdleTask(Duration.ofMillis(1), Duration.ZERO).run();

    assertThat(sharedLocksAcquired.get()).isEqualTo(2);
    for (String hash : new String[] {"first", "second"}) {
      assertThat(cachePath.getRelative(hash).getDirectoryEntries()).isEmpty();
    }
    assertThat(cachePath.getRelative(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
  }

  @Test
  public void gc_preservesMarkerCreatedAfterUnlocking() throws Exception {
    var fileSystem = spy(new JavaIoFileSystem(DigestHashFunction.SHA256));
    Path cacheDir = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = new LocalRepoContentsCache();
    cache.setPath(cacheDir);
    Path trashDir = cacheDir.getChild(LocalRepoContentsCache.TRASH_PATH);
    Path oldRepo = trashDir.getChild(UUID.randomUUID().toString());
    oldRepo.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(oldRepo.getChild("file"), "old repo contents");
    Path abandonedMarker = trashDir.getChild(UUID.randomUUID().toString());
    FileSystemUtils.writeContentAsLatin1(abandonedMarker, "abandoned marker");
    Path liveMarker = trashDir.getChild(UUID.randomUUID().toString());
    var markerCreated = new AtomicBoolean();

    doAnswer(
            invocation -> {
              PathFragment dir = invocation.getArgument(0);
              if (dir.startsWith(trashDir.asFragment())
                  && markerCreated.compareAndSet(false, true)) {
                // Simulate another server staging a marker in moveToCache as deletion starts.
                // Acquiring the shared lock also checks that GC has released the exclusive lock.
                try (var lock =
                    FileSystemLock.tryGet(
                        cacheDir.getChild(LocalRepoContentsCache.LOCK_PATH), LockMode.SHARED)) {
                  FileSystemUtils.writeContentAsLatin1(liveMarker, "live marker");
                  return invocation.callRealMethod();
                }
              }
              return invocation.callRealMethod();
            })
        .when(fileSystem)
        .deleteTreesBelow(any());

    cache.createGcIdleTask(Duration.ZERO, Duration.ZERO).run();

    assertThat(markerCreated.get()).isTrue();
    assertThat(oldRepo.exists()).isFalse();
    assertThat(abandonedMarker.exists()).isFalse();
    assertThat(new String(FileSystemUtils.readContentAsLatin1(liveMarker)))
        .isEqualTo("live marker");
  }
}
