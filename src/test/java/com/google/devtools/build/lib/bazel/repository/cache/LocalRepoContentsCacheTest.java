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

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeFalse;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;

import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.CandidateRepo;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.LinkedEntry;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.testutil.ExternalFileSystemLock;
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
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.FileTime;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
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
  private static Path root(Path cachePath) {
    return cachePath.getChild(LocalRepoContentsCache.LAYOUT_DIR);
  }

  private static Path leases(Path cachePath) {
    return root(cachePath).getChild(LocalRepoContentsCache.LEASES_PATH);
  }

  /** Adds an entry named by {@link #id}. */
  private static Path addRepo(Path cachePath, String hashLabel, String name) throws IOException {
    var entry = root(cachePath).getRelative(hashOf(hashLabel));
    var repo = entry.getRelative(uuidOf(name));
    repo.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(repo.getRelative("data"), "data");
    var inputs =
        repo.replaceName(repo.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
    FileSystemUtils.writeContentAsLatin1(inputs, hashLabel + name);
    inputs.setLastModifiedTimeNanos(1);
    return repo;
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

  /** Returns the predeclared inputs hash that a test names {@code label}. */
  private static String hashOf(String label) {
    return Hashing.sha256().hashString(label, UTF_8).toString();
  }

  /** Returns the contents directory name that a test names {@code label}. */
  private static String uuidOf(String label) {
    return UUID.nameUUIDFromBytes(label.getBytes(UTF_8)).toString();
  }

  /** Returns the id of the entry that {@link #addRepo} adds for the given names. */
  private static String id(String hashLabel, String name) {
    return hashOf(hashLabel) + "/" + uuidOf(name);
  }

  /** Returns the entries listed in an entries file, without the empty lines that appends leave. */
  private static ImmutableList<String> entriesIn(Path entriesFile) throws IOException {
    return FileSystemUtils.readContentAsLatin1(entriesFile)
        .lines()
        .filter(line -> !line.isEmpty())
        .collect(toImmutableList());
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

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(recordedInputsFile.exists()).isFalse();
    assertThat(contentsDir.exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  @Test
  public void gc_deletesContentsWithoutRecordedInputs() throws Exception {
    Path cachePath = newCachePath();
    Path entryDir = cachePath.getChild(hash('a'));
    // Left behind by a GC that deleted the recorded inputs file, but couldn't move the read-only
    // directory to the trash.
    Path orphan =
        addContents(entryDir.getChild(uuid()), /* readOnly= */ OS.getCurrent() != OS.WINDOWS);
    orphan.setLastModifiedTimeNanos(1);
    // Left behind just now by a server that died while it moved a repo into the cache.
    Path recentOrphan = addContents(entryDir.getChild(uuid()), /* readOnly= */ false);
    String usedName = uuid();
    Path used = addContents(entryDir.getChild(usedName), /* readOnly= */ false);
    used.setLastModifiedTimeNanos(1);
    FileSystemUtils.writeContentAsLatin1(entryDir.getChild(usedName + ".recorded_inputs"), "");

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();

    assertThat(orphan.exists()).isFalse();
    assertThat(recentOrphan.exists()).isFalse();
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
      Path outputBase, boolean readOnly, StoredEventHandler eventHandler)
      throws IOException, InterruptedException {
    var cache = newCache(outputBase.getChild("cache"));
    cache.setReadOnly(readOnly);
    return cache.moveToCache(
        "repo",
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
  public void readOnlyWithoutUnixPermissions_usesWritableEntries() throws Exception {
    // Its paths have no java.nio.file.Path, so there are no Unix permissions or link counts, as on
    // Windows.
    var fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path cachePath = fs.getPath("/cache");
    Path recordedInputsFile =
        root(cachePath).getRelative(hash('a') + "/" + uuid() + ".recorded_inputs");
    recordedInputsFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(recordedInputsFile, "inputs");
    var cache = newCache(cachePath);
    cache.setReadOnly(true);

    // The same entries as without the flag, so turning it on doesn't refetch repos.
    assertThat(cache.getCandidateRepos(hash('a'))).hasSize(1);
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
            "repo",
            readOnlyOutputBase.getRelative("external/repo"),
            readOnlyOutputBase.getRelative("external/@repo.marker"),
            hash('a'),
            new StoredEventHandler());
    // A workspace without the flag doesn't see the read-only entry, so it fetches the repo and
    // adds a writable entry.
    assertThat(writableCache.getCandidateRepos(hash('a'))).isEmpty();
    var writableEntry =
        writableCache.moveToCache(
            "repo",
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
    writableCache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(readOnlyEntry.contentsDir().exists()).isFalse();
    assertThat(writableEntry.contentsDir().exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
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
        "repo",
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
      Path trashDir = root(cachePath).getChild(LocalRepoContentsCache.TRASH_PATH);
      assertThrows(IOException.class, () -> contentsDir.renameTo(trashDir.getChild("old-gc")));
    }
    contentsDir.setLastModifiedTimeNanos(1);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();

    assertThat(contentsDir.exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void gc_keepsDirectoriesItDidNotCreate() throws Exception {
    Path cachePath = newCachePath();
    Path orphan =
        addContents(cachePath.getRelative(hash('a') + "/" + uuid()), /* readOnly= */ false);
    // Directories of a different cache layout sharing this root, which have no recorded inputs
    // file next to them: entry, trash and lease directories in a versioned subdirectory.
    Path otherLayoutEntry =
        addContents(cachePath.getRelative("v3/" + hash('b') + "/" + uuid()), /* readOnly= */ false);
    Path otherLayoutTrash =
        addContents(cachePath.getRelative("v3/_trash/" + uuid()), /* readOnly= */ false);
    Path otherLayoutLeases =
        addContents(cachePath.getRelative("v3/_leases"), /* readOnly= */ false);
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

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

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

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(stuck.exists()).isTrue();
    assertThat(stuckInputs.exists()).isFalse();
    assertThat(stuck2.exists()).isTrue();
    assertThat(orphan.exists()).isFalse();
    assertThat(old.exists()).isFalse();
    assertTrashIsEmpty(cachePath);
  }

  private static Path newCachePath() throws IOException {
    return TestUtils.createUniqueTmpDir(new JavaIoFileSystem(DigestHashFunction.SHA256));
  }

  private static CandidateRepo candidate(
      LocalRepoContentsCache cache, String hashLabel, Path repoDir) {
    return cache.getCandidateRepos(hashOf(hashLabel)).stream()
        .filter(c -> c.contentsDir().equals(repoDir))
        .findFirst()
        .get();
  }

  private static void runGc(LocalRepoContentsCache cache) throws Exception {
    cache.createGcIdleTask(Duration.ofMillis(1), 0, Duration.ZERO).run();
  }

  @Test
  public void gc_retriesADirectoryItCannotMoveAndWarnsOnce() throws Exception {
    checkRetriesADirectoryItCannotMoveAndWarnsOnce(LocalRepoContentsCacheTest::root);
  }

  @Test
  public void gc_retriesAnOldLayoutDirectoryItCannotMoveAndWarnsOnce() throws Exception {
    checkRetriesADirectoryItCannotMoveAndWarnsOnce(cachePath -> cachePath);
  }

  /**
   * Checks that an entry whose contents can't be moved is retried by the orphan pass of the same
   * run and logged as a warning only once, with the entries in the directory {@code entriesDir}
   * returns for the cache directory.
   */
  private static void checkRetriesADirectoryItCannotMoveAndWarnsOnce(
      Function<Path, Path> entriesDir) throws Exception {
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
    Path entryDir = entriesDir.apply(cachePath).getChild(hash('a'));
    Path stuck = addContents(entryDir.getChild(stuckName), /* readOnly= */ false);
    Path stuckInputs = entryDir.getChild(stuckName + ".recorded_inputs");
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
      cache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

      // The orphan pass retried the directory in the same run.
      assertThat(stuckInputs.exists()).isFalse();
      assertThat(renames.get()).isEqualTo(2);

      cache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

      assertThat(renames.get()).isEqualTo(3);
      assertThat(warnings.get()).isEqualTo(1);
      assertThat(stuck.exists()).isTrue();
    } finally {
      logger.removeHandler(handler);
    }
  }

  @Test
  public void gc_releasesLockBetweenEntries() throws Exception {
    var tmp = TestUtils.createUniqueTmpDir(null).asFragment();
    var entriesRoot = tmp.getRelative(LocalRepoContentsCache.LAYOUT_DIR);
    var sharedLocksAcquired = new AtomicInteger();
    var fs =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            var entries = super.readdir(path, followSymlinks);
            if (!path.equals(entriesRoot)) {
              return entries;
            }
            return Collections2.transform(
                entries,
                entry -> {
                  if (entry.getType() == Dirent.Type.DIRECTORY
                      && !entry.getName().startsWith("_")) {
                    try (var lock =
                        FileSystemLock.tryGet(
                            getPath(entriesRoot).getRelative(LocalRepoContentsCache.LOCK_PATH),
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
    var cachePath = fs.getPath(tmp);
    var first = addRepo(cachePath, "first", "repo");
    var second = addRepo(cachePath, "second", "repo");

    var cache = newCache(cachePath);
    runGc(cache);

    assertThat(sharedLocksAcquired.get()).isEqualTo(2);
    assertThat(first.getParentDirectory().exists()).isFalse();
    assertThat(second.getParentDirectory().exists()).isFalse();
    assertThat(root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
  }

  @Test
  public void gc_keepsEntriesLeasedWhileItReleasedTheLock() throws Exception {
    var leaseReads = new AtomicInteger();
    var entriesFile = new AtomicReference<Path>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                // Garbage collection lists the leases first each time it takes the cache-wide
                // lock, so a lease changed here is one changed while the lock was released.
                if (path.getBaseName().equals(LocalRepoContentsCache.LEASES_PATH)
                    && leaseReads.incrementAndGet() == 2) {
                  FileSystemUtils.writeContentAsLatin1(
                      entriesFile.get(), id("first", "repo") + "\n" + id("second", "repo") + "\n");
                }
                return super.getDirectoryEntries(path);
              }
            });
    var first = addRepo(cachePath, "first", "repo");
    var second = addRepo(cachePath, "second", "repo");
    leases(cachePath).createDirectoryAndParents();
    entriesFile.set(leases(cachePath).getChild("other.entries"));
    FileSystemUtils.writeContentAsLatin1(entriesFile.get(), "");
    var cache = newCache(cachePath);

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      runGc(cache);
    }

    // The entry handled while nothing was leased is collected, the other one is kept.
    assertThat(leaseReads.get()).isEqualTo(2);
    assertThat(ImmutableList.of(first.exists(), second.exists())).containsExactly(false, true);
  }

  @Test
  public void gc_ignoresIncompleteAndMalformedLeaseLines() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    leases(cachePath).createDirectoryAndParents();

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("other.entries"),
          "\ngarbage\n"
              + hashOf("first")
              + "/not-a-uuid\n"
              + id("first", "used")
              + "\n"
              + hashOf("first").substring(0, 10));
      runGc(newCache(cachePath));
    }

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
  }

  @Test
  public void useEntry_neverJoinsALineThatAFailedAppendLeftIncomplete() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    var entriesFile =
        leases(cachePath).getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(".entries"))
            .collect(onlyElement());
    // For example, the disk was full.
    try (var out = entriesFile.getOutputStream(/* append= */ true)) {
      out.write(hashOf("other").substring(0, 10).getBytes(UTF_8));
    }

    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();

    assertThat(entriesIn(entriesFile)).contains(id("first", "used"));
    cache.endCommand();
  }

  @Test
  public void gc_collectsNoEntriesWhileALeaseCannotBeRead() throws Exception {
    // Windows has no file permissions of this kind.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    var cachePath = newCachePath();
    var unused = addRepo(cachePath, "first", "unused");
    var entriesFile = leases(cachePath).getChild("other.entries");
    leases(cachePath).createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(entriesFile, id("second", "used") + "\n");
    // For example, the lease of another user, who doesn't let others read their files.
    entriesFile.setReadable(false);
    assumeFalse("can read files without permission", entriesFile.isReadable());

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      runGc(newCache(cachePath));
    }

    assertThat(unused.exists()).isTrue();
    entriesFile.setReadable(true);
  }

  @Test
  public void gc_keepsEntriesLeasedByAnotherServer() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    var other = addRepo(cachePath, "second", "other");
    var lockFile = leases(cachePath).getChild("other.lock");
    var entriesFile = leases(cachePath).getChild("other.entries");
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(lockFile)) {
      FileSystemUtils.writeContentAsLatin1(entriesFile, id("first", "used") + "\n");
      runGc(newCache(cachePath));
    }

    assertThat(used.exists()).isTrue();
    assertThat(used.getParentDirectory().getChild(uuidOf("used") + ".recorded_inputs").exists())
        .isTrue();
    assertThat(unused.exists()).isFalse();
    assertThat(other.exists()).isFalse();
    assertThat(lockFile.exists()).isTrue();
    assertThat(entriesFile.exists()).isTrue();
    assertThat(root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
  }

  @Test
  public void gc_deletesLeasesOfDeadServers() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var lockFile = leases(cachePath).getChild("dead.lock");
    var entriesFile = leases(cachePath).getChild("dead.entries");
    leases(cachePath).createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(lockFile, "");
    FileSystemUtils.writeContentAsLatin1(entriesFile, id("first", "used") + "\n");

    runGc(newCache(cachePath));

    assertThat(used.exists()).isFalse();
    assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
  }

  @Test
  public void gc_keepsEntriesOfALeaseItCannotCheck() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    var lockFile = leases(cachePath).getChild("other.lock");
    var entriesFile = leases(cachePath).getChild("other.entries");
    leases(cachePath).createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(lockFile, "");
    FileSystemUtils.writeContentAsLatin1(entriesFile, id("first", "used") + "\n");
    // As if another user's server created it, so this one can't open it for writing.
    lockFile.setWritable(false);
    assumeFalse(lockFile.isWritable());

    runGc(newCache(cachePath));

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
    assertThat(lockFile.exists()).isTrue();
    assertThat(entriesFile.exists()).isTrue();
  }

  @Test
  public void gc_deletesEntriesFilesWithoutALockFile() throws Exception {
    var cachePath = newCachePath();
    var listed = addRepo(cachePath, "first", "listed");
    var entriesFile = leases(cachePath).getChild("ended.entries");
    leases(cachePath).createDirectoryAndParents();
    // Left by a command that couldn't take the cache-wide lock when it ended.
    FileSystemUtils.writeContentAsLatin1(entriesFile, id("first", "listed") + "\n");

    runGc(newCache(cachePath));

    assertThat(listed.exists()).isFalse();
    assertThat(entriesFile.exists()).isFalse();
  }

  @Test
  public void gc_keepsEntriesOfTheRunningCommand() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();

    runGc(cache);

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();

    cache.endCommand();
    assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
    runGc(cache);

    assertThat(used.exists()).isFalse();
  }

  @Test
  public void gc_keepsEntriesOfAHandedOverLeaseUntilNobodyLocksIt() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();
    var execLock = cache.handOverLease().stream().collect(onlyElement());
    cache.endCommand();

    // This server still holds the lock.
    runGc(cache);

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
    assertThrows(
        IOException.class, () -> ExternalFileSystemLock.getExclusive(execLock.file()).close());

    // The client locks the file before this server releases it.
    try (var clientLock = ExternalFileSystemLock.getShared(execLock.file())) {
      execLock.release();
      runGc(cache);
      runGc(newCache(cachePath));

      assertThat(used.exists()).isTrue();
    }

    // The program has exited.
    runGc(cache);

    assertThat(used.exists()).isFalse();
    assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
  }

  @Test
  public void startCommand_worksWhileALeaseIsHandedOver() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var usedLater = addRepo(cachePath, "second", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();
    var execLock = cache.handOverLease().stream().collect(onlyElement());
    cache.endCommand();

    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "second", usedLater))).isTrue();
    runGc(cache);

    assertThat(used.exists()).isTrue();
    assertThat(usedLater.exists()).isTrue();

    cache.endCommand();
    runGc(cache);

    assertThat(used.exists()).isTrue();
    assertThat(usedLater.exists()).isFalse();
    execLock.release();
  }

  @Test
  public void handOverLease_returnsNothingWithoutALease() throws Exception {
    assertThat(newCache(newCachePath()).handOverLease()).isEmpty();
  }

  @Test
  public void startCommand_leasesEntriesLinkedInEarlierCommands() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    var candidate = candidate(cache, "first", used);
    assertThat(cache.useEntry(candidate)).isTrue();
    cache.recordLink("repo", candidate);
    cache.endCommand();

    cache.startCommand();
    var entriesFiles =
        leases(cachePath).getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(".entries"))
            .toList();
    assertThat(entriesFiles).hasSize(1);
    assertThat(entriesIn(entriesFiles.get(0))).containsExactly(id("first", "used"));
    runGc(cache);
    cache.endCommand();

    assertThat(used.exists()).isTrue();
  }

  @Test
  public void startCommand_leasesLinkedEntriesAfterThePathChangedAndBack() throws Exception {
    var cachePath = newCachePath();
    var otherPath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    var candidate = candidate(cache, "first", used);
    assertThat(cache.useEntry(candidate)).isTrue();
    cache.recordLink("repo", candidate);
    cache.endCommand();

    // As BazelRepositoryModule does when --repo_contents_cache is set: the default path first.
    cache.setPath(otherPath);
    cache.setPath(cachePath);
    cache.startCommand();

    assertThat(leasedEntries(cachePath)).containsExactly(id("first", "used"));
    cache.endCommand();

    // A command with another cache doesn't lease the entry there.
    cache.setPath(otherPath);
    cache.startCommand();

    assertThat(leasedEntries(otherPath)).isEmpty();
    cache.endCommand();
  }

  @Test
  public void startCommand_doesNotLeaseAnEntryARepoNoLongerLinks() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    var candidate = candidate(cache, "first", used);
    assertThat(cache.useEntry(candidate)).isTrue();
    cache.recordLink("repo", candidate);
    cache.endCommand();
    // As RepositoryFetchFunction does before it sets up the repo again, for example by fetching it
    // without the cache.
    cache.forgetLink("repo");

    cache.startCommand();

    assertThat(leasedEntries(cachePath)).isEmpty();
    cache.endCommand();
  }

  @Test
  public void useEntry_failsForAnEntryThatWasCollected() throws Exception {
    var cachePath = newCachePath();
    addRepo(cachePath, "first", "repo");
    var cache = newCache(cachePath);
    var candidate = cache.getCandidateRepos(hashOf("first")).get(0);

    runGc(cache);
    cache.startCommand();

    assertThat(cache.useEntry(candidate)).isFalse();
    cache.endCommand();
  }

  @Test
  public void useLinkedEntry_leasesTheEntryARepoLinks() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var repoRoot = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("repo");
    repoRoot.createSymbolicLink(used);
    var cache = newCache(cachePath);
    cache.startCommand();

    assertThat(cache.useLinkedEntry("repo", repoRoot)).isEqualTo(LinkedEntry.USABLE);
    runGc(cache);

    assertThat(used.exists()).isTrue();
    cache.endCommand();
  }

  @Test
  public void endCommand_marksLinkedEntriesAsUsed() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var inputs = used.replaceName(uuidOf("used") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
    var repoRoot = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("repo");
    repoRoot.createSymbolicLink(used);
    // Not 1: NTFS stores timestamps in 100ns ticks, so 1ns would read back as 0.
    long oldMtimeNanos = Duration.ofSeconds(1).toNanos();
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useLinkedEntry("repo", repoRoot)).isEqualTo(LinkedEntry.USABLE);
    inputs.setLastModifiedTimeNanos(oldMtimeNanos);

    cache.endCommand();

    assertThat(inputs.getLastModifiedTimeNanos()).isGreaterThan(oldMtimeNanos);

    // Skyframe may reuse the repo in the next command without looking it up again.
    inputs.setLastModifiedTimeNanos(oldMtimeNanos);
    cache.startCommand();
    cache.endCommand();

    assertThat(inputs.getLastModifiedTimeNanos()).isGreaterThan(oldMtimeNanos);
  }

  /** Returns the entries listed in the lease of the running command. */
  private static ImmutableList<String> leasedEntries(Path cachePath) throws IOException {
    var entriesFiles =
        leases(cachePath).getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(".entries"))
            .toList();
    assertThat(entriesFiles).hasSize(1);
    return entriesIn(entriesFiles.get(0));
  }

  @Test
  public void useLinkedEntry_rejectsOldLayoutEntries() throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", Path.NOW_SENTINEL_TIME);
    var outputBase = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var oldLink = outputBase.getChild("old");
    oldLink.createSymbolicLink(old);
    var notInCache = outputBase.getChild("elsewhere");
    notInCache.createSymbolicLink(outputBase.getChild("dir"));
    var fetched = outputBase.getChild("fetched");
    fetched.createDirectory();
    var cache = newCache(cachePath);
    cache.startCommand();

    // An older Bazel's garbage collection only spares the entry while its own lock is held, which
    // this server doesn't hold, so the repo must be fetched again.
    assertThat(cache.useLinkedEntry("old", oldLink)).isEqualTo(LinkedEntry.OLD_LAYOUT);
    assertThat(cache.useLinkedEntry("elsewhere", notInCache)).isEqualTo(LinkedEntry.USABLE);
    assertThat(cache.useLinkedEntry("fetched", fetched)).isEqualTo(LinkedEntry.USABLE);

    assertThat(leasedEntries(cachePath)).isEmpty();
    cache.endCommand();
    // Nor does a later command lease it.
    cache.startCommand();
    assertThat(leasedEntries(cachePath)).isEmpty();
    cache.endCommand();
  }

  @Test
  public void useLinkedEntryWithoutFetching_keepsOldLayoutEntriesWhileCommandsRun()
      throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", 1);
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("old");
    link.createSymbolicLink(old);
    var cache = newCache(cachePath);
    // Garbage collection of any version needs this lock exclusively to delete the entry.
    var oldLock = cachePath.getChild(LocalRepoContentsCache.LOCK_PATH);

    cache.startCommand();
    assertThat(cache.useLinkedEntryWithoutFetching("old", link)).isTrue();
    assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(oldLock).close());
    cache.endCommand();
    ExternalFileSystemLock.getExclusive(oldLock).close();

    // A later command may reuse the repo without calling the cache.
    cache.startCommand();
    assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(oldLock).close());
    cache.endCommand();

    cache.forgetLink("old");
    cache.startCommand();
    ExternalFileSystemLock.getExclusive(oldLock).close();
    cache.endCommand();
  }

  @Test
  public void useLinkedEntryWithoutFetching_rejectsAnOldLayoutEntryThatWasCollected()
      throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", 1);
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("old");
    link.createSymbolicLink(old);
    old.deleteTree();
    var cache = newCache(cachePath);

    cache.startCommand();
    assertThat(cache.useLinkedEntryWithoutFetching("old", link)).isFalse();
    cache.endCommand();
  }

  @Test
  public void useLinkedEntry_rejectsAnEntryThatWasCollected() throws Exception {
    var cachePath = newCachePath();
    var collected = addRepo(cachePath, "first", "collected");
    var stuck = addRepo(cachePath, "first", "stuck");
    var repoRoots = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    repoRoots.getChild("collected").createSymbolicLink(collected);
    repoRoots.getChild("stuck").createSymbolicLink(stuck);
    var cache = newCache(cachePath);
    runGc(cache);
    // As if garbage collection deleted the recorded inputs file but couldn't move the contents.
    stuck.createDirectoryAndParents();
    cache.startCommand();

    assertThat(cache.useLinkedEntry("collected", repoRoots.getChild("collected")))
        .isEqualTo(LinkedEntry.UNUSABLE);
    assertThat(cache.useLinkedEntry("stuck", repoRoots.getChild("stuck")))
        .isEqualTo(LinkedEntry.UNUSABLE);

    assertThat(leasedEntries(cachePath)).isEmpty();
    cache.endCommand();
  }

  @Test
  public void gc_keepsTheLeaseOfTheRunningCommandLocked() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();
    var lockFile =
        leases(cachePath).getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(".lock"))
            .findFirst()
            .get();

    runGc(cache);

    // Garbage collection must not try to lock the lease of its own server: on POSIX, closing the
    // lock file afterwards would release the lock, and another server would then collect the
    // entries of the running command.
    assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(lockFile).close());
    assertThat(used.exists()).isTrue();
    cache.endCommand();
  }

  @Test
  public void moveToCache_leasesTheNewEntry() throws Exception {
    var cachePath = newCachePath();
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repoRoot.getChild("BUILD"), "");
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    cache.startCommand();

    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf("first"), new StoredEventHandler());
    entry.recordedInputsFile().setLastModifiedTimeNanos(1);
    runGc(cache);

    assertThat(entry.contentsDir().exists()).isTrue();
    assertThat(repoRoot.resolveSymbolicLinks()).isEqualTo(entry.contentsDir());
    cache.endCommand();
  }

  @Test
  public void moveToCache_keepsTheStagedMarkerDuringGc() throws Exception {
    var gc = new AtomicReference<IdleTask>();
    var gcRan = new AtomicBoolean();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // The last step of the move: the contents and the marker have no recorded inputs
                // file yet.
                if (targetPath
                        .getBaseName()
                        .endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
                    && gcRan.compareAndSet(false, true)) {
                  try {
                    gc.get().run();
                  } catch (InterruptedException | IdleTaskException e) {
                    throw new IOException(e);
                  }
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repoRoot.getChild("BUILD"), "");
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    gc.set(cache.createGcIdleTask(Duration.ofMillis(1), 0, Duration.ZERO));
    cache.startCommand();

    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf("first"), new StoredEventHandler());
    cache.endCommand();

    assertThat(gcRan.get()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(entry.recordedInputsFile())).isEqualTo("inputs");
    assertThat(entry.contentsDir().getChild("BUILD").exists()).isTrue();
  }

  @Test
  public void gc_deletesStagedFilesWithoutALeaseAndEverythingInTheTrash() throws Exception {
    var cachePath = newCachePath();
    var trashed = root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH + "/any-name");
    trashed.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(trashed.getChild("file"), "old repo contents");
    // Left behind just now by a server that died before it moved the contents.
    var abandoned = root(cachePath).getRelative(id("a", "repo") + ".recorded_inputs.staged");
    var staged = root(cachePath).getRelative(id("b", "repo") + ".recorded_inputs.staged");
    var foreign = root(cachePath).getRelative(hashOf("b") + "/foreign.staged");
    for (Path file : ImmutableList.of(abandoned, staged, foreign)) {
      file.getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(file, "inputs");
    }
    leases(cachePath).createDirectoryAndParents();

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("other.entries"), id("b", "repo") + "\n");
      newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();
    }

    assertThat(abandoned.getParentDirectory().exists()).isFalse();
    assertThat(staged.exists()).isTrue();
    assertThat(foreign.exists()).isTrue();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void gc_toleratesEntriesDeletedByAnotherGc() throws Exception {
    var fileSystem = spy(new JavaIoFileSystem(DigestHashFunction.SHA256));
    var cachePath = TestUtils.createUniqueTmpDir(fileSystem);
    var vanishing = addRepo(cachePath, "first", "vanishing");
    var renamedAway = addRepo(cachePath, "first", "renamed");
    var ordinary = addRepo(cachePath, "second", "ordinary");
    var vanishingInputs =
        vanishing
            .getParentDirectory()
            .getChild(uuidOf("vanishing") + ".recorded_inputs")
            .asFragment();
    doAnswer(
            invocation -> {
              if (invocation.getArgument(0).equals(vanishingInputs)) {
                throw new FileNotFoundException("deleted by another GC");
              }
              return invocation.callRealMethod();
            })
        .when(fileSystem)
        .getLastModifiedTimeNanos(any(), anyBoolean());
    doAnswer(
            invocation -> {
              if (invocation.getArgument(0).equals(renamedAway.asFragment())) {
                throw new FileNotFoundException("deleted by another GC");
              }
              return invocation.callRealMethod();
            })
        .when(fileSystem)
        .renameTo(any(), any());

    runGc(newCache(cachePath));

    assertThat(ordinary.exists()).isFalse();
  }

  /** An entry of a Bazel without {@link LocalRepoContentsCache#LAYOUT_DIR}, next to the layout. */
  private static Path addOldLayoutEntry(Path cachePath, String name, long mtimeNanos)
      throws IOException {
    var repo = cachePath.getRelative("first/" + name);
    repo.createDirectoryAndParents();
    var inputs = cachePath.getRelative("first/" + name + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(inputs, "inputs " + name);
    inputs.setLastModifiedTimeNanos(mtimeNanos);
    return repo;
  }

  @Test
  public void gc_collectsOldLayoutEntriesByAge() throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", 1);
    var recent = addOldLayoutEntry(cachePath, "recent", Path.NOW_SENTINEL_TIME);
    var oldTrash = cachePath.getRelative(LocalRepoContentsCache.TRASH_PATH);
    oldTrash.getRelative("leftover").createDirectoryAndParents();

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(old.exists()).isFalse();
    assertThat(old.getParentDirectory().getRelative("old.recorded_inputs").exists()).isFalse();
    assertThat(recent.exists()).isTrue();
    assertThat(oldTrash.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void gc_leavesOldLayoutEntriesWhileAnOldServerRunsACommand() throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", 1);

    try (var command =
        ExternalFileSystemLock.getShared(cachePath.getRelative(LocalRepoContentsCache.LOCK_PATH))) {
      newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();
    }

    assertThat(old.exists()).isTrue();
    assertThat(old.getParentDirectory().getRelative("old.recorded_inputs").exists()).isTrue();
  }

  @Test
  public void gc_keepsOldLayoutEntriesWithoutMaxAge() throws Exception {
    var cachePath = newCachePath();
    var old = addOldLayoutEntry(cachePath, "old", 1);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();

    assertThat(old.exists()).isTrue();
  }

  @Test
  public void gc_leavesNoOldLockInANewCache() throws Exception {
    var cachePath = newCachePath();
    addRepo(cachePath, "first", "repo");

    runGc(newCache(cachePath));

    assertThat(cachePath.getChild(LocalRepoContentsCache.LOCK_PATH).exists()).isFalse();
  }

  @Test
  public void gc_deletesAndMovesNothingThroughATrashThatIsASymlink() throws Exception {
    // Creating symlinks to directories needs a privilege on Windows.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    var cachePath = newCachePath();
    var repo = addRepo(cachePath, "first", "repo");
    var oldRepo = addOldLayoutEntry(cachePath, "old", 1);
    var outside = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var files = ImmutableList.of(outside.getChild("file"), outside.getChild("gc-file"));
    for (Path file : files) {
      FileSystemUtils.writeContentAsLatin1(file, "data");
      file.setLastModifiedTimeNanos(1);
    }
    for (Path parent : ImmutableList.of(cachePath, root(cachePath))) {
      parent.getChild(LocalRepoContentsCache.TRASH_PATH).createSymbolicLink(outside);
    }

    runGc(newCache(cachePath));

    assertThat(outside.getDirectoryEntries()).containsExactlyElementsIn(files);
    assertThat(repo.exists()).isTrue();
    assertThat(oldRepo.exists()).isTrue();
  }

  @Test
  public void endCommand_toleratesLeaseFilesThatCannotBeDeleted() throws Exception {
    var failDeletes = new AtomicBoolean(true);
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public boolean delete(PathFragment path) throws IOException {
                // As on Windows while another process reads the file.
                if (failDeletes.get()
                    && path.getParentDirectory()
                        .getBaseName()
                        .equals(LocalRepoContentsCache.LEASES_PATH)) {
                  throw new IOException(path + " (Access is denied)");
                }
                return super.delete(path);
              }
            });
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();

    cache.endCommand();
    failDeletes.set(false);

    // The lease is left behind, but released, so garbage collection deletes it and the entry.
    assertThat(leases(cachePath).getDirectoryEntries()).hasSize(2);
    runGc(newCache(cachePath));
    assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
    assertThat(used.exists()).isFalse();
  }

  private static Path addLeftover(Path cachePath, String hashLabel, String name, long mtimeNanos)
      throws IOException {
    var contents = root(cachePath).getRelative(hashOf(hashLabel)).getRelative(name);
    contents.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(contents.getChild("data"), "data");
    contents.setLastModifiedTimeNanos(mtimeNanos);
    return contents;
  }

  @Test
  public void gc_collectsUnleasedContentsWithoutRecordedInputs() throws Exception {
    var cachePath = newCachePath();
    var leftover = addLeftover(cachePath, "first", UUID.randomUUID().toString(), 1);
    // Left behind just now by a server that died while it moved a repo into the cache.
    var recent =
        addLeftover(cachePath, "first", UUID.randomUUID().toString(), Path.NOW_SENTINEL_TIME);
    // Not a directory the cache creates.
    var foreign = addLeftover(cachePath, "first", "foreign", 1);
    String leasedName = UUID.randomUUID().toString();
    var leased = addLeftover(cachePath, "first", leasedName, 1);
    leases(cachePath).createDirectoryAndParents();

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("other.entries"), hashOf("first") + "/" + leasedName + "\n");
      newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();
    }

    assertThat(leftover.exists()).isFalse();
    assertThat(recent.exists()).isFalse();
    assertThat(foreign.exists()).isTrue();
    assertThat(leased.exists()).isTrue();
    assertThat(root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
  }

  @Test
  public void gc_deletesEmptyEntryDirectoriesWithoutLeasedEntries() throws Exception {
    var cachePath = newCachePath();
    var empty = root(cachePath).getChild(hashOf("empty"));
    empty.createDirectoryAndParents();
    var leased = root(cachePath).getChild(hashOf("leased"));
    leased.createDirectoryAndParents();
    var used = addRepo(cachePath, "used", "repo");
    used.getParentDirectory()
        .getChild(used.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
        .setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    leases(cachePath).createDirectoryAndParents();

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      // A command that is about to move a repo into the cache.
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("other.entries"),
          hashOf("leased") + "/" + UUID.randomUUID() + "\n");
      newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();
    }

    assertThat(empty.exists()).isFalse();
    assertThat(leased.exists()).isTrue();
    assertThat(used.exists()).isTrue();
  }

  @Test
  public void moveToCache_leavesNoContentsWithoutRecordedInputs() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                if (targetPath
                    .getBaseName()
                    .endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)) {
                  throw new IOException(targetPath + " (Too many open files)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repoRoot.getChild("BUILD"), "");
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    cache.startCommand();

    assertThrows(
        IOException.class,
        () ->
            cache.moveToCache("repo", repoRoot, marker, hashOf("first"), new StoredEventHandler()));
    cache.endCommand();

    assertThat(root(cachePath).getChild(hashOf("first")).getDirectoryEntries()).isEmpty();
    assertThat(marker.exists()).isFalse();
  }

  @Test
  public void gc_deletesLayoutEntryWithReadOnlyContents() throws Exception {
    // Windows has no read-only directories.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    var cachePath = newCachePath();
    var repo = addContents(addRepo(cachePath, "first", "repo"), /* readOnly= */ true);

    runGc(newCache(cachePath));

    assertThat(repo.exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void gc_sortsEntriesThatOtherServersTouchMeanwhile() throws Exception {
    // With this seed, sorting by mtimes that are read for each comparison throws.
    var random = new Random(29);
    long now = TimeUnit.MILLISECONDS.toNanos(System.currentTimeMillis());
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public long getLastModifiedTimeNanos(PathFragment path, boolean followSymlinks)
                  throws IOException {
                return path.getBaseName().endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
                    ? now - random.nextInt(1000)
                    : super.getLastModifiedTimeNanos(path, followSymlinks);
              }
            });
    var repos = new ArrayList<Path>();
    for (int i = 0; i < 100; i++) {
      repos.add(addRepo(cachePath, "hash", "repo" + i));
    }

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    for (Path repo : repos) {
      assertThat(repo.exists()).isTrue();
    }
  }

  @Test
  public void gc_continuesPastAnEntryItCannotMove() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // As for a directory owned by another user, which can't be made writable.
                if (sourcePath.getBaseName().equals(uuidOf("stuck"))) {
                  throw new IOException(sourcePath + " (Permission denied)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var stuck = addRepo(cachePath, "first", "stuck");
    var other = addRepo(cachePath, "first", "other");
    var next = addRepo(cachePath, "second", "next");

    runGc(newCache(cachePath));

    assertThat(stuck.exists()).isTrue();
    assertThat(other.exists()).isFalse();
    assertThat(next.exists()).isFalse();
  }

  private static Path addSizedRepo(Path cachePath, String hashLabel, int size, long mtimeNanos)
      throws IOException {
    var repo = addRepo(cachePath, hashLabel, "repo");
    FileSystemUtils.writeContent(repo.getRelative("data"), new byte[size]);
    repo.getParentDirectory()
        .getRelative(repo.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
        .setLastModifiedTimeNanos(mtimeNanos);
    return repo;
  }

  @Test
  public void gc_maxSizeDeletesLeastRecentlyUsedFirst() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(oldest.exists()).isFalse();
    assertThat(middle.exists()).isTrue();
    assertThat(newest.exists()).isTrue();
  }

  /** Like {@link #addSizedRepo}, but in the layout of older Bazel versions. */
  private static Path addSizedOldLayoutEntry(
      Path cachePath, String hashLabel, int size, long mtimeNanos) throws IOException {
    var repo = cachePath.getRelative(hashOf(hashLabel)).getRelative(uuidOf("old"));
    repo.createDirectoryAndParents();
    FileSystemUtils.writeContent(repo.getChild("data"), new byte[size]);
    var inputs =
        repo.replaceName(repo.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
    FileSystemUtils.writeContentAsLatin1(inputs, "inputs " + hashLabel);
    inputs.setLastModifiedTimeNanos(mtimeNanos);
    return repo;
  }

  @Test
  public void gc_maxSizeCountsTheEntriesOfTheOldLayout() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var oldLayout = addSizedOldLayoutEntry(cachePath, "b", 1000, 200);
    var oldLayoutRecent = addSizedOldLayoutEntry(cachePath, "c", 1000, 300);
    var newest = addSizedRepo(cachePath, "d", 1000, 400);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(oldest.exists()).isFalse();
    assertThat(oldLayout.exists()).isFalse();
    assertThat(oldLayoutRecent.exists()).isTrue();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeLeavesOutTheOldLayoutWhileAnOldServerRunsACommand() throws Exception {
    var cachePath = newCachePath();
    var oldLayout = addSizedOldLayoutEntry(cachePath, "a", 1000, 100);
    var oldest = addSizedRepo(cachePath, "b", 1000, 200);
    var middle = addSizedRepo(cachePath, "c", 1000, 300);
    var newest = addSizedRepo(cachePath, "d", 1000, 400);

    try (var command =
        ExternalFileSystemLock.getShared(cachePath.getChild(LocalRepoContentsCache.LOCK_PATH))) {
      newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();
    }

    assertThat(oldLayout.exists()).isTrue();
    assertThat(oldest.exists()).isFalse();
    assertThat(middle.exists()).isTrue();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void sizeLimit_leavesOutTheOldLayoutIfItCannotBeLocked() throws Exception {
    var cachePath = newCachePath();
    var oldLayout = addSizedOldLayoutEntry(cachePath, "a", 1000, 100);
    var oldest = addSizedRepo(cachePath, "b", 1000, 200);
    // As if another user owns the lock, but this also fails for root and on Windows.
    cachePath.getChild(LocalRepoContentsCache.LOCK_PATH).createDirectory();
    var cache = newCache(cachePath);
    var fetched = addFetchedRepo(cache, cachePath, "c");

    cache.createSizeLimitIdleTask(1500).run();

    assertThat(oldLayout.exists()).isTrue();
    assertThat(oldest.exists()).isFalse();
    assertThat(fetched.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeKeepsLeasedEntriesAndDeletesTheNextOnes() throws Exception {
    var cachePath = newCachePath();
    var oldestLeased = addSizedRepo(cachePath, "a", 1000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();
    }

    assertThat(oldestLeased.exists()).isTrue();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeZeroDoesNotLimitTheCache() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();

    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeToleratesAnEntryDeletedWhileMeasuring() throws Exception {
    var fileSystem = spy(new JavaIoFileSystem(DigestHashFunction.SHA256));
    var cachePath = TestUtils.createUniqueTmpDir(fileSystem);
    var vanishing = addSizedRepo(cachePath, "a", 1000, 100);
    var kept = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);
    doAnswer(
            invocation -> {
              if (invocation.getArgument(0).equals(vanishing.asFragment())) {
                throw new FileNotFoundException("deleted by another GC");
              }
              return invocation.callRealMethod();
            })
        .when(fileSystem)
        .getDirectoryEntries(any());

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 1500, Duration.ZERO).run();

    assertThat(kept.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  private static Path sizeFile(Path repo) {
    return repo.replaceName(repo.getBaseName() + LocalRepoContentsCache.SIZE_SUFFIX);
  }

  @Test
  public void gc_maxSizeMeasuresEntriesOnceAndThenUsesTheStoredSize() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var newest = addSizedRepo(cachePath, "b", 1000, 200);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(FileSystemUtils.readContentAsLatin1(sizeFile(oldest))).isEqualTo("1000");
    assertThat(FileSystemUtils.readContentAsLatin1(sizeFile(newest))).isEqualTo("1000");

    // The entries are not measured again.
    FileSystemUtils.writeContentAsLatin1(sizeFile(newest), "2000");
    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(oldest.exists()).isFalse();
    assertThat(sizeFile(oldest).exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void moveToCache_storesTheSize() throws Exception {
    var cachePath = newCachePath();
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.getChild("sub").createDirectoryAndParents();
    FileSystemUtils.writeContent(repoRoot.getChild("BUILD"), new byte[100]);
    FileSystemUtils.writeContent(repoRoot.getRelative("sub/file"), new byte[23]);
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    cache.setMeasureNewEntries(true);
    cache.startCommand();

    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf("first"), new StoredEventHandler());
    cache.endCommand();

    assertThat(FileSystemUtils.readContentAsLatin1(sizeFile(entry.contentsDir()))).isEqualTo("123");
  }

  @Test
  public void moveToCache_doesNotMeasureWithoutASizeLimit() throws Exception {
    var cachePath = newCachePath();
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectoryAndParents();
    FileSystemUtils.writeContent(repoRoot.getChild("BUILD"), new byte[100]);
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    cache.startCommand();

    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf("first"), new StoredEventHandler());
    cache.endCommand();

    assertThat(sizeFile(entry.contentsDir()).exists()).isFalse();
  }

  /** Fetches a repo of 1000 bytes and moves it into the cache, as a command does. */
  private static Path addFetchedRepo(LocalRepoContentsCache cache, Path cachePath, String hashLabel)
      throws Exception {
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectoryAndParents();
    FileSystemUtils.writeContent(repoRoot.getChild("data"), new byte[1000]);
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    cache.startCommand();
    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf(hashLabel), new StoredEventHandler());
    cache.endCommand();
    return entry.contentsDir();
  }

  @Test
  public void sizeLimit_runsRightAfterACommandThatAddedAnEntry() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    var fetched = addFetchedRepo(cache, cachePath, "b");

    var task = cache.createSizeLimitIdleTask(1500);
    assertThat(task.delay()).isEqualTo(Duration.ZERO);
    task.run();

    assertThat(oldest.exists()).isFalse();
    assertThat(fetched.exists()).isTrue();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void sizeLimit_doesNotAccessTheCacheAfterACommandThatAddedNothing() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    addFetchedRepo(cache, cachePath, "b");
    cache.createSizeLimitIdleTask(1500).run();
    assertThat(oldest.exists()).isFalse();
    // Any access to the cache, even one that only checks whether there is something to do, fails.
    root(cachePath).deleteTree();
    FileSystemUtils.writeContentAsLatin1(root(cachePath), "not a directory");

    cache.createSizeLimitIdleTask(1500).run();
    newCache(cachePath).createSizeLimitIdleTask(1500).run();

    assertThat(root(cachePath).isFile()).isTrue();
  }

  @Test
  public void sizeLimit_runsAgainAfterAnInterruption() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    addFetchedRepo(cache, cachePath, "b");

    Thread.currentThread().interrupt();
    assertThrows(InterruptedException.class, () -> cache.createSizeLimitIdleTask(1500).run());
    assertThat(oldest.exists()).isTrue();

    cache.createSizeLimitIdleTask(1500).run();
    assertThat(oldest.exists()).isFalse();
  }

  @Test
  public void sizeLimit_runsAgainAfterTheEntriesItKeptAreNoLongerUsed() throws Exception {
    var cachePath = newCachePath();
    var used = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    leases(cachePath).createDirectoryAndParents();
    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      var fetched = addFetchedRepo(cache, cachePath, "b");

      cache.createSizeLimitIdleTask(500).run();

      assertThat(used.exists()).isTrue();
      assertThat(fetched.exists()).isFalse();
    }
    // A command that adds nothing.
    cache.startCommand();
    cache.endCommand();

    cache.createSizeLimitIdleTask(500).run();

    assertThat(used.exists()).isFalse();
  }

  @Test
  public void sizeLimit_runsAgainAfterTheProgramOfARunCommandExited() throws Exception {
    var cachePath = newCachePath();
    var cache = newCache(cachePath);
    var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectoryAndParents();
    FileSystemUtils.writeContent(repoRoot.getChild("data"), new byte[1000]);
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    cache.startCommand();
    var entry =
        cache.moveToCache("repo", repoRoot, marker, hashOf("a"), new StoredEventHandler());
    var programLock = Iterables.getOnlyElement(cache.handOverLease());
    cache.endCommand();

    cache.createSizeLimitIdleTask(500).run();

    assertThat(entry.contentsDir().exists()).isTrue();

    programLock.release();
    cache.createSizeLimitIdleTask(500).run();

    assertThat(entry.contentsDir().exists()).isFalse();
  }

  @Test
  public void gc_maxSizeLeavesNoSizeFileForAnEntryDeletedWhileMeasuring() throws Exception {
    var deleted = new AtomicReference<Path>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                Path repo = deleted.get();
                if (repo != null && path.equals(repo.asFragment())) {
                  // As another garbage collection does, which deletes the recorded inputs file
                  // first.
                  delete(
                      repo.replaceName(
                              uuidOf("repo") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
                          .asFragment());
                }
                return super.getDirectoryEntries(path);
              }
            });
    deleted.set(addSizedRepo(cachePath, "a", 1000, 100));
    var kept = addSizedRepo(cachePath, "b", 1000, 200);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 1_000_000, Duration.ZERO).run();

    assertThat(sizeFile(deleted.get()).exists()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(sizeFile(kept))).isEqualTo("1000");
    // Nor a staged one.
    for (Path file : deleted.get().getParentDirectory().getDirectoryEntries()) {
      assertThat(file.getBaseName()).doesNotContain(LocalRepoContentsCache.SIZE_SUFFIX);
    }
  }

  /**
   * Returns a file system that runs {@code action} once, the first time garbage collection reads
   * the leases after it has measured all {@code count} entries, which is just before it decides
   * whether to delete the least recently used one.
   */
  private static JavaIoFileSystem runAfterMeasuring(int count, Runnable action) {
    return new JavaIoFileSystem(DigestHashFunction.SHA256) {
      private boolean done;

      @Override
      public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
        if (!done && path.getBaseName().equals(LocalRepoContentsCache.LEASES_PATH)) {
          var sizeFiles = new ArrayList<String>();
          for (String hash : super.getDirectoryEntries(path.getParentDirectory())) {
            var entryDir = path.getParentDirectory().getChild(hash);
            if (!hash.startsWith("_") && isDirectory(entryDir, /* followSymlinks= */ false)) {
              for (String name : super.getDirectoryEntries(entryDir)) {
                if (name.endsWith(LocalRepoContentsCache.SIZE_SUFFIX)) {
                  sizeFiles.add(name);
                }
              }
            }
          }
          if (sizeFiles.size() == count) {
            done = true;
            action.run();
          }
        }
        return super.getDirectoryEntries(path);
      }
    };
  }

  @Test
  public void gc_maxSizeCountsAnEntryAnotherGcDeletedAsGone() throws Exception {
    var oldest = new AtomicReference<Path>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            runAfterMeasuring(
                3,
                () -> {
                  try {
                    // As another garbage collection does.
                    oldest
                        .get()
                        .replaceName(uuidOf("repo") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
                        .delete();
                    oldest.get().deleteTree();
                  } catch (IOException e) {
                    throw new UncheckedIOException(e);
                  }
                }));
    oldest.set(addSizedRepo(cachePath, "a", 1000, 100));
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(oldest.get().exists()).isFalse();
    assertThat(middle.exists()).isTrue();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeKeepsAnEntryUsedSinceItWasMeasured() throws Exception {
    var oldest = new AtomicReference<Path>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            runAfterMeasuring(
                3,
                () -> {
                  try {
                    // As a command that uses the entry does.
                    oldest
                        .get()
                        .replaceName(uuidOf("repo") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
                        .setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
                  } catch (IOException e) {
                    throw new UncheckedIOException(e);
                  }
                }));
    oldest.set(addSizedRepo(cachePath, "a", 1000, 100));
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(oldest.get().exists()).isTrue();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void gc_agesSizesAndOrphansTogether() throws Exception {
    var cachePath = newCachePath();
    long hourNanos = Duration.ofHours(1).toNanos();
    long now = System.currentTimeMillis() * 1_000_000;

    // The layout of older Bazel versions: an expired entry, an orphan, and a directory GC didn't
    // create.
    String oldName = uuid();
    var oldEntry =
        addContents(cachePath.getRelative(hash('a') + "/" + oldName), /* readOnly= */ false);
    var oldInputs = cachePath.getRelative(hash('a') + "/" + oldName + ".recorded_inputs");
    FileSystemUtils.writeContentAsLatin1(oldInputs, "old");
    oldInputs.setLastModifiedTimeNanos(1);
    var oldOrphan =
        addContents(cachePath.getRelative(hash('b') + "/" + uuid()), /* readOnly= */ false);
    oldOrphan.setLastModifiedTimeNanos(1);
    var notOurs = addContents(cachePath.getRelative("not-a-hash/" + uuid()), /* readOnly= */ false);
    notOurs.setLastModifiedTimeNanos(1);

    // Entries of the current layout, least recently used first. The leased one has expired and is
    // the least recently used, and has no size file yet.
    var leased = addSizedRepo(cachePath, "leased", 1000, 1);
    var lru = addSizedRepo(cachePath, "lru", 1000, now - 3 * hourNanos);
    var middle = addSizedRepo(cachePath, "middle", 1000, now - 2 * hourNanos);
    var newest = addSizedRepo(cachePath, "newest", 1000, now - hourNanos);
    for (Path repo : new Path[] {lru, middle, newest}) {
      FileSystemUtils.writeContentAsLatin1(sizeFile(repo), "1000");
    }
    // Left by a move into the cache that was interrupted after the size file was written.
    var interrupted = addLeftover(cachePath, "interrupted", uuid(), 1);
    FileSystemUtils.writeContentAsLatin1(sizeFile(interrupted), "4");
    // Left by a garbage collection that couldn't delete the size file of an entry it deleted.
    var orphanedSizeFile = sizeFile(root(cachePath).getRelative(hashOf("orphaned") + "/" + uuid()));
    orphanedSizeFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(orphanedSizeFile, "5");
    // Being moved into the cache by a running command.
    var moving = addLeftover(cachePath, "moving", uuid(), 1);
    FileSystemUtils.writeContentAsLatin1(sizeFile(moving), "6");

    leases(cachePath).createDirectoryAndParents();
    var leaseLock = leases(cachePath).getChild("x.lock");
    var leaseEntries = leases(cachePath).getChild("x.entries");
    try (var lease = ExternalFileSystemLock.getExclusive(leaseLock)) {
      FileSystemUtils.writeContentAsLatin1(
          leaseEntries,
          id("leased", "repo") + "\n" + hashOf("moving") + "/" + moving.getBaseName() + "\n");
      newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 3500, Duration.ZERO).run();

      assertThat(leaseLock.exists()).isTrue();
      assertThat(leaseEntries.exists()).isTrue();
    }

    assertThat(oldEntry.exists()).isFalse();
    assertThat(oldInputs.exists()).isFalse();
    assertThat(oldOrphan.exists()).isFalse();
    assertThat(notOurs.exists()).isTrue();
    assertTrashIsEmpty(cachePath);

    // The total was 4000 bytes, so only the least recently used unleased entry is deleted.
    assertThat(leased.exists()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(sizeFile(leased))).isEqualTo("1000");
    assertThat(lru.exists()).isFalse();
    assertThat(sizeFile(lru).exists()).isFalse();
    assertThat(lru.getParentDirectory().exists()).isFalse();
    assertThat(middle.exists()).isTrue();
    assertThat(newest.exists()).isTrue();

    assertThat(interrupted.exists()).isFalse();
    assertThat(sizeFile(interrupted).exists()).isFalse();
    assertThat(interrupted.getParentDirectory().exists()).isFalse();
    assertThat(orphanedSizeFile.getParentDirectory().exists()).isFalse();
    assertThat(moving.exists()).isTrue();
    assertThat(sizeFile(moving).exists()).isTrue();
    assertTrashIsEmpty(root(cachePath));
  }

  private static LocalRepoContentsCache newCache(Path cachePath, boolean readOnly) {
    var cache = newCache(cachePath);
    cache.setReadOnly(readOnly);
    return cache;
  }

  /** Changes a fetched repo before it is moved into the cache. */
  @FunctionalInterface
  private interface RepoEdit {
    void apply(Path repoDir) throws IOException;
  }

  /**
   * Fetches the repo of {@link #addFetchedRepo} again and moves it into the cache under the
   * predeclared inputs hash {@code hashLabel}, as after an edit to a .bzl file the repo rule loads.
   */
  private static CandidateRepo fetchIntoCache(
      LocalRepoContentsCache cache, Path outputBase, String hashLabel, RepoEdit edit)
      throws IOException, InterruptedException {
    Path repoDir = outputBase.getRelative("external/repo");
    if (repoDir.isSymbolicLink()) {
      repoDir.delete();
    }
    edit.apply(addFetchedRepo(outputBase));
    return cache.moveToCache(
        "repo",
        repoDir,
        outputBase.getRelative("external/@repo.marker"),
        hashOf(hashLabel),
        new StoredEventHandler());
  }

  private static CandidateRepo fetchIntoCache(
      LocalRepoContentsCache cache, Path outputBase, String hashLabel)
      throws IOException, InterruptedException {
    return fetchIntoCache(cache, outputBase, hashLabel, repoDir -> {});
  }

  /** Runs a garbage collection that only deletes what no entry needs. */
  private static void collectIdle(LocalRepoContentsCache cache) throws Exception {
    cache.createGcIdleTask(Duration.ZERO, 0, Duration.ZERO).run();
  }

  private static Path sharedContentsDir(Path outputBase) {
    return root(outputBase.getChild("cache")).getChild(LocalRepoContentsCache.SHARED_CONTENTS_DIR);
  }

  private static ImmutableList<Path> sharedContents(Path outputBase) throws IOException {
    Path dir = sharedContentsDir(outputBase);
    if (!dir.exists()) {
      return ImmutableList.of();
    }
    var shared = ImmutableList.<Path>builder();
    for (Path path : dir.getDirectoryEntries()) {
      if (path.isDirectory(Symlinks.NOFOLLOW)) {
        shared.add(path);
      }
    }
    return shared.build();
  }

  private static boolean ownsContents(CandidateRepo entry) throws IOException {
    return entry.contentsDir().isDirectory(Symlinks.NOFOLLOW);
  }

  private static void assumeUnixPermissions() {
    // Windows has no link counts, so entries stay writable there and are never shared.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    assumeNotRoot();
  }

  /** Sets all permissions of a path, which {@link Path#chmod} does only for the owner here. */
  private static void setMode(Path path, int mode) throws IOException {
    Files.setAttribute(
        path.getFileSystem().getNioPath(path.asFragment()),
        "unix:mode",
        mode,
        LinkOption.NOFOLLOW_LINKS);
  }

  /**
   * Changes the file of a read-only contents directory, as a user with write permission could,
   * without changing its size.
   */
  private static void overwriteData(Path contentsDir) throws IOException {
    Path data = contentsDir.getRelative("sub/data");
    do {
      data.setWritable(true);
      FileSystemUtils.writeContentAsLatin1(data, "DATA");
      data.setWritable(false);
      // File times can be coarser than the time since the contents were made read-only, which
      // changed the directory last.
    } while (changeTime(data).compareTo(changeTime(contentsDir)) <= 0);
  }

  /** Returns whether a path is a child of the directory of shared contents. */
  private static boolean isInSharedContentsDir(PathFragment path) {
    PathFragment parent = path.getParentDirectory();
    return parent != null
        && parent.getBaseName().equals(LocalRepoContentsCache.SHARED_CONTENTS_DIR);
  }

  /** Returns when a path itself last changed, which {@link JavaIoFileSystem} doesn't know. */
  private static FileTime changeTime(Path path) throws IOException {
    return (FileTime)
        Files.getAttribute(
            path.getFileSystem().getNioPath(path.asFragment()),
            "unix:ctime",
            LinkOption.NOFOLLOW_LINKS);
  }

  /** Asserts that every entry either owns its contents or links shared ones, intact. */
  private static void assertIntact(CandidateRepo... entries) throws IOException {
    for (var entry : entries) {
      assertThat(entry.recordedInputsFile().exists()).isTrue();
      assertThat(FileSystemUtils.readContentAsLatin1(entry.contentsDir().getRelative("sub/data")))
          .isEqualTo("data");
      assertThat(entry.contentsDir().getRelative("tool.sh").isExecutable()).isTrue();
      assertThat(entry.contentsDir().getRelative("sub/data").isWritable()).isFalse();
    }
  }

  @Test
  public void gc_readOnly_sharesTheContentsOfIdenticalEntries() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "before");
    var second = fetchIntoCache(cache, outputBase, "after");

    // Fetching doesn't hash.
    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
    assertThat(sharedContents(outputBase)).isEmpty();

    collectIdle(cache);

    assertThat(sharedContents(outputBase)).hasSize(1);
    Path shared = sharedContents(outputBase).get(0);
    assertThat(first.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertThat(second.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertIntact(first, second);
    Path repoDir = outputBase.getRelative("external/repo");
    assertThat(FileSystemUtils.readContentAsLatin1(repoDir.getRelative("sub/data")))
        .isEqualTo("data");
    assertThat(shared.isWritable()).isFalse();
    // The size counts once, for the shared contents.
    assertThat(sharedContentsDir(outputBase).getChild(shared.getBaseName() + ".size").exists())
        .isTrue();
    for (var entry : ImmutableList.of(first, second)) {
      assertThat(
              entry.contentsDir().getParentDirectory().getDirectoryEntries().stream()
                  .map(Path::getBaseName))
          .containsExactly(
              entry.contentsDir().getBaseName(), entry.recordedInputsFile().getBaseName());
    }
    assertTrashIsEmpty(root(outputBase.getChild("cache")));

    // A later identical entry links the shared contents too.
    var third = fetchIntoCache(cache, outputBase, "again");
    collectIdle(cache);

    assertThat(third.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertThat(sharedContents(outputBase)).containsExactly(shared);
    assertIntact(first, second, third);
    assertTrashIsEmpty(root(outputBase.getChild("cache")));
  }

  @Test
  public void gc_deletesNothingInASharedContentsDirThatIsASymlink() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var a = fetchIntoCache(cache, outputBase, "a");
    var b = fetchIntoCache(cache, outputBase, "b");
    collectIdle(cache);
    String name = sharedContents(outputBase).get(0).getBaseName();
    // As if two caches had the same directory: the other one may use the contents.
    Path outside = outputBase.getChild("outside");
    sharedContentsDir(outputBase).renameTo(outside);
    sharedContentsDir(outputBase).createSymbolicLink(outside);
    for (var entry : ImmutableList.of(a, b)) {
      entry.recordedInputsFile().setLastModifiedTimeNanos(1);
    }
    outside.getChild(name).setLastModifiedTimeNanos(1);

    cache.createGcIdleTask(Duration.ofDays(1), 1, Duration.ZERO).run();

    assertThat(outside.getChild(name).exists()).isTrue();
    assertIntact(a, b);
  }

  @Test
  public void gc_readOnly_hashesOnlyEntriesOfTheSameSizeAsAnother() throws Exception {
    assumeUnixPermissions();
    var reads = new ArrayList<PathFragment>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            reads.add(path);
            return super.getInputStream(path);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    var larger =
        fetchIntoCache(
            cache,
            outputBase,
            "larger",
            repoDir ->
                FileSystemUtils.writeContentAsLatin1(repoDir.getRelative("sub/data"), "more data"));

    collectIdle(cache);

    assertThat(ownsContents(first)).isFalse();
    assertThat(ownsContents(second)).isFalse();
    assertThat(ownsContents(larger)).isTrue();
    assertThat(reads.stream().filter(read -> read.getBaseName().equals("data"))).isNotEmpty();
    assertThat(reads.stream().filter(read -> read.startsWith(larger.contentsDir().asFragment())))
        .isEmpty();
  }

  @Test
  public void gc_readOnly_keepsEntriesThatDifferInPermissionsApart() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var executable =
        fetchIntoCache(
            cache,
            outputBase,
            "executable",
            repoDir -> {
              setMode(repoDir.getChild("tool.sh"), 0755);
              setMode(repoDir.getChild("sub"), 0755);
            });
    var notExecutable =
        fetchIntoCache(
            cache,
            outputBase,
            "not-executable",
            repoDir -> {
              setMode(repoDir.getChild("tool.sh"), 0644);
              setMode(repoDir.getChild("sub"), 0755);
            });
    var notExecutableByOthers =
        fetchIntoCache(
            cache,
            outputBase,
            "not-executable-by-others",
            repoDir -> {
              setMode(repoDir.getChild("tool.sh"), 0744);
              setMode(repoDir.getChild("sub"), 0755);
            });
    var privateDirectory =
        fetchIntoCache(
            cache,
            outputBase,
            "private-directory",
            repoDir -> {
              setMode(repoDir.getChild("tool.sh"), 0755);
              setMode(repoDir.getChild("sub"), 0700);
            });

    collectIdle(cache);

    assertThat(sharedContents(outputBase)).isEmpty();
    assertThat(ownsContents(executable)).isTrue();
    assertThat(ownsContents(notExecutable)).isTrue();
    assertThat(ownsContents(notExecutableByOthers)).isTrue();
    assertThat(ownsContents(privateDirectory)).isTrue();
  }

  @Test
  public void gc_readOnly_sharesEntriesWithTheSameSymlinksOnly() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    RepoEdit linkToA =
        repoDir -> repoDir.getChild("link").createSymbolicLink(PathFragment.create("a"));
    var first = fetchIntoCache(cache, outputBase, "first", linkToA);
    var second = fetchIntoCache(cache, outputBase, "second", linkToA);
    var otherTarget =
        fetchIntoCache(
            cache,
            outputBase,
            "other-target",
            repoDir -> repoDir.getChild("link").createSymbolicLink(PathFragment.create("b")));

    collectIdle(cache);

    assertThat(sharedContents(outputBase)).hasSize(1);
    assertThat(ownsContents(first)).isFalse();
    assertThat(ownsContents(second)).isFalse();
    assertThat(ownsContents(otherTarget)).isTrue();
    assertThat(first.contentsDir().getChild("link").readSymbolicLink())
        .isEqualTo(PathFragment.create("a"));
  }

  @Test
  public void gc_readOnly_neverSharesAnEntryWithANamedPipe() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    RepoEdit addPipe =
        repoDir -> {
          try {
            assertThat(
                    new ProcessBuilder("mkfifo", repoDir.getChild("pipe").getPathString())
                        .inheritIO()
                        .start()
                        .waitFor())
                .isEqualTo(0);
          } catch (InterruptedException e) {
            throw new IOException(e);
          }
        };
    var first = fetchIntoCache(cache, outputBase, "first", addPipe);
    var second = fetchIntoCache(cache, outputBase, "second", addPipe);

    collectIdle(cache);

    assertThat(sharedContents(outputBase)).isEmpty();
    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
  }

  @Test
  public void gc_readOnly_neverSharesAnEntryWithAHardlinkedFile() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    // As linked from the repository cache by --experimental_repository_cache_hardlinks, whose
    // files can be read-only, as here, so that a write through the other link still changes them.
    Path downloadCacheFile = outputBase.getChild("download_cache_file");
    FileSystemUtils.writeContentAsLatin1(downloadCacheFile, "downloaded");
    downloadCacheFile.chmod(0444);
    RepoEdit link = repoDir -> downloadCacheFile.createHardLink(repoDir.getChild("downloaded"));
    var first = fetchIntoCache(cache, outputBase, "first", link);
    var second = fetchIntoCache(cache, outputBase, "second", link);

    collectIdle(cache);

    assertThat(sharedContents(outputBase)).isEmpty();
    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
  }

  @Test
  public void gc_readOnly_neverSharesContentsThatOthersCanWrite() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    setMode(first.contentsDir().getRelative("sub/data"), 0464);
    setMode(second.contentsDir().getRelative("sub/data"), 0464);

    collectIdle(cache);

    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
    assertThat(sharedContents(outputBase)).isEmpty();
  }

  @Test
  public void gc_readOnly_sharesEntriesFetchedWithAGroupWritableUmask() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    RepoEdit umask002 =
        repoDir -> {
          setMode(repoDir, 0775);
          setMode(repoDir.getChild("sub"), 0775);
          setMode(repoDir.getChild("BUILD"), 0664);
          setMode(repoDir.getRelative("sub/data"), 0664);
          setMode(repoDir.getChild("tool.sh"), 0775);
        };
    var first = fetchIntoCache(cache, outputBase, "first", umask002);
    var second = fetchIntoCache(cache, outputBase, "second", umask002);

    collectIdle(cache);

    assertThat(ownsContents(first)).isFalse();
    assertThat(ownsContents(second)).isFalse();
    assertThat(sharedContents(outputBase)).hasSize(1);
    assertIntact(first, second);
  }

  @Test
  public void gc_notReadOnly_keepsTheContentsInTheEntry() throws Exception {
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ false);
    var first = fetchIntoCache(cache, outputBase, "before");
    var second = fetchIntoCache(cache, outputBase, "after");

    collectIdle(cache);

    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
    assertThat(sharedContents(outputBase)).isEmpty();
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfAnEntryThatACommandUses() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    Path cachePath = outputBase.getChild("cache");
    var cache = newCache(cachePath, /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    // The repo links this entry, which the next command leases.
    var used = fetchIntoCache(cache, outputBase, "used");
    cache.startCommand();

    collectIdle(cache);

    assertThat(ownsContents(used)).isTrue();
    assertThat(ownsContents(first)).isFalse();
    assertThat(ownsContents(second)).isFalse();

    cache.endCommand();
    collectIdle(cache);

    assertThat(ownsContents(used)).isFalse();
    assertThat(sharedContents(outputBase)).hasSize(1);
    assertIntact(used, first, second);
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfEntriesItCannotReadAndSharesTheOthers()
      throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    RepoEdit addUnreadable =
        repoDir -> {
          Path unreadable = repoDir.getChild("unreadable");
          FileSystemUtils.writeContentAsLatin1(unreadable, "secret");
          unreadable.chmod(0);
        };
    var unreadableFirst = fetchIntoCache(cache, outputBase, "unreadable-first", addUnreadable);
    var unreadableSecond = fetchIntoCache(cache, outputBase, "unreadable-second", addUnreadable);
    var readableFirst = fetchIntoCache(cache, outputBase, "readable-first");
    var readableSecond = fetchIntoCache(cache, outputBase, "readable-second");

    collectIdle(cache);

    assertThat(ownsContents(unreadableFirst)).isTrue();
    assertThat(ownsContents(unreadableSecond)).isTrue();
    assertThat(ownsContents(readableFirst)).isFalse();
    assertThat(ownsContents(readableSecond)).isFalse();
    assertThat(sharedContents(outputBase)).hasSize(1);
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfEntriesWhenSharedContentsCannotBeCreated()
      throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    FileSystemUtils.writeContentAsLatin1(sharedContentsDir(outputBase), "not a directory");

    collectIdle(cache);

    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
    assertIntact(first, second);
  }

  @Test
  public void gc_readOnly_neverSharesChangedContentsWithMoreEntries() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    fetchIntoCache(cache, outputBase, "second");
    collectIdle(cache);
    Path shared = sharedContents(outputBase).get(0);
    overwriteData(shared);
    var third = fetchIntoCache(cache, outputBase, "third");

    collectIdle(cache);

    assertThat(ownsContents(third)).isTrue();
    assertIntact(third);
    assertThat(first.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
  }

  @Test
  public void gc_readOnly_keepsAnEntryThatChangedAfterItWasHashed() throws Exception {
    assumeUnixPermissions();
    var hashed = new ArrayList<PathFragment>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            if (path.getBaseName().equals("data")) {
              hashed.add(path);
              if (hashed.size() == 2) {
                // As a user could while the garbage collection hashes the next entry.
                overwriteData(getPath(hashed.get(0)).getParentDirectory().getParentDirectory());
              }
            }
            return super.getInputStream(path);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");

    collectIdle(cache);

    assertThat(hashed).hasSize(2);
    var changed = hashed.get(0).startsWith(first.contentsDir().asFragment()) ? first : second;
    var unchanged = changed.equals(first) ? second : first;
    assertThat(ownsContents(changed)).isTrue();
    assertIntact(unchanged);
  }

  @Test
  public void gc_readOnly_neverLinksSharedContentsThatChangedAfterTheyWereHashed()
      throws Exception {
    assumeUnixPermissions();
    var toChange = new AtomicReference<Path>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void createDirectoryAndParents(PathFragment path) throws IOException {
            super.createDirectoryAndParents(path);
            if (path.getBaseName().equals(LocalRepoContentsCache.SHARED_CONTENTS_DIR)
                && toChange.get() != null) {
              // The garbage collection is about to link the contents that it hashed.
              overwriteData(toChange.getAndSet(null));
            }
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    fetchIntoCache(cache, outputBase, "first");
    fetchIntoCache(cache, outputBase, "second");
    collectIdle(cache);
    var third = fetchIntoCache(cache, outputBase, "third");
    toChange.set(sharedContents(outputBase).get(0));

    collectIdle(cache);

    assertThat(toChange.get()).isNull();
    assertThat(ownsContents(third)).isTrue();
    assertIntact(third);
  }

  @Test
  public void gc_readOnly_neverLinksSharedContentsThatChangedAfterItCreatedThem()
      throws Exception {
    assumeUnixPermissions();
    var creator = new AtomicReference<PathFragment>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void createSymbolicLink(
              PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
              throws IOException {
            super.createSymbolicLink(linkPath, targetFragment, type);
            if (isInSharedContentsDir(targetFragment) && creator.compareAndSet(null, linkPath)) {
              // As a user could before the garbage collection links the next entry.
              overwriteData(getPath(linkPath));
            }
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");

    collectIdle(cache);

    assertThat(creator.get()).isNotNull();
    var other = creator.get().equals(first.contentsDir().asFragment()) ? second : first;
    assertThat(ownsContents(other)).isTrue();
    assertIntact(other);
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfAnEntryWhenSharedContentsCannotBeTouched()
      throws Exception {
    assumeUnixPermissions();
    // As when the shared contents belong to another user.
    var sharedContentsOfOtherUser = new AtomicBoolean();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void setLastModifiedTimeNanos(PathFragment path, long newTime) throws IOException {
            if (sharedContentsOfOtherUser.get()
                && path.getParentDirectory()
                    .getBaseName()
                    .equals(LocalRepoContentsCache.SHARED_CONTENTS_DIR)) {
              throw new IOException(path + " (Operation not permitted)");
            }
            super.setLastModifiedTimeNanos(path, newTime);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    collectIdle(cache);
    Path shared = sharedContents(outputBase).get(0);
    var third = fetchIntoCache(cache, outputBase, "third");
    sharedContentsOfOtherUser.set(true);

    collectIdle(cache);

    assertThat(ownsContents(third)).isTrue();
    assertThat(third.contentsDir().isWritable()).isFalse();
    assertThat(first.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertThat(second.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertIntact(first, second, third);
    assertThat(
            third.contentsDir().getParentDirectory().getDirectoryEntries().stream()
                .filter(path -> path.getBaseName().endsWith(".unshared")))
        .isEmpty();
    assertTrashIsEmpty(root(outputBase.getChild("cache")));
  }

  @Test
  public void gc_readOnly_movesTheContentsBackWhenLinkingThemFails() throws Exception {
    assumeUnixPermissions();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void createSymbolicLink(
              PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
              throws IOException {
            if (targetFragment
                .getPathString()
                .contains(LocalRepoContentsCache.SHARED_CONTENTS_DIR)) {
              throw new IOException(linkPath + " (No space left on device)");
            }
            super.createSymbolicLink(linkPath, targetFragment, type);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");

    collectIdle(cache);

    assertThat(ownsContents(first)).isTrue();
    assertThat(ownsContents(second)).isTrue();
    assertThat(first.contentsDir().isWritable()).isFalse();
    assertThat(sharedContents(outputBase)).isEmpty();
    assertTrashIsEmpty(root(outputBase.getChild("cache")));
    assertIntact(first, second);
  }

  /** A file system on which the server dies when it next creates a symlink. */
  private static JavaIoFileSystem crashingWhileLinking(
      AtomicBoolean crash, AtomicReference<PathFragment> crashedLink) {
    return new JavaIoFileSystem(DigestHashFunction.SHA256) {
      @Override
      public void createSymbolicLink(
          PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
          throws IOException {
        if (crash.getAndSet(false)) {
          crashedLink.set(linkPath);
          throw new IllegalStateException("the server died");
        }
        super.createSymbolicLink(linkPath, targetFragment, type);
      }
    };
  }

  private static String predeclaredInputHash(CandidateRepo entry) {
    return entry.recordedInputsFile().getParentDirectory().getBaseName();
  }

  @Test
  public void gc_readOnly_recoversFromACrashBetweenMovingContentsAndLinkingThem() throws Exception {
    assumeUnixPermissions();
    var crash = new AtomicBoolean();
    var crashedLink = new AtomicReference<PathFragment>();
    Path outputBase = TestUtils.createUniqueTmpDir(crashingWhileLinking(crash, crashedLink));
    Path cachePath = outputBase.getChild("cache");
    var cache = newCache(cachePath, /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    crash.set(true);

    assertThrows(IllegalStateException.class, () -> collectIdle(cache));

    var broken = first.contentsDir().asFragment().equals(crashedLink.get()) ? first : second;
    var intact = broken.equals(first) ? second : first;
    assertThat(broken.contentsDir().exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(sharedContents(outputBase)).hasSize(1);
    Path shared = sharedContents(outputBase).get(0);
    // Lookups skip the entry, so the repo is fetched again.
    var otherServer = newCache(cachePath, /* readOnly= */ true);
    assertThat(otherServer.useEntry(broken)).isFalse();
    Path brokenRepo = outputBase.getRelative("external/broken");
    brokenRepo.createSymbolicLink(broken.contentsDir());
    assertThat(otherServer.useLinkedEntry("broken", brokenRepo)).isEqualTo(LinkedEntry.UNUSABLE);

    collectIdle(newCache(cachePath, /* readOnly= */ true));

    assertThat(broken.recordedInputsFile().exists()).isFalse();
    assertThat(intact.contentsDir().resolveSymbolicLinks()).isEqualTo(shared);
    assertThat(sharedContents(outputBase)).containsExactly(shared);
    assertIntact(intact);
  }

  @Test
  public void gc_readOnly_sweepsTheOwnContentsThatACrashLeftBeforeLinking() throws Exception {
    assumeUnixPermissions();
    var crash = new AtomicBoolean();
    var crashedLink = new AtomicReference<PathFragment>();
    Path outputBase = TestUtils.createUniqueTmpDir(crashingWhileLinking(crash, crashedLink));
    Path cachePath = outputBase.getChild("cache");
    var cache = newCache(cachePath, /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    collectIdle(cache);
    var third = fetchIntoCache(cache, outputBase, "third");
    crash.set(true);
    assertThrows(IllegalStateException.class, () -> collectIdle(cache));
    assertThat(crashedLink.get()).isEqualTo(third.contentsDir().asFragment());
    Path leftover =
        third.contentsDir().replaceName(third.contentsDir().getBaseName() + ".unshared");
    assertThat(leftover.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    var otherServer = newCache(cachePath, /* readOnly= */ true);
    assertThat(otherServer.useEntry(third)).isFalse();

    // Only a garbage collection that holds the cache-wide lock exclusively sets contents aside, and
    // it moves them on before it releases the lock, so the next one sweeps them however recent they
    // are.
    collectIdle(newCache(cachePath, /* readOnly= */ true));

    assertThat(leftover.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(third.recordedInputsFile().exists()).isFalse();
    assertThat(otherServer.getCandidateRepos(predeclaredInputHash(third))).isEmpty();
    assertThat(sharedContents(outputBase)).hasSize(1);
    assertIntact(first, second);
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void gc_deletesSharedContentsWithTheLastEntryThatLinksThem() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var old = fetchIntoCache(cache, outputBase, "old");
    var recent = fetchIntoCache(cache, outputBase, "recent");
    collectIdle(cache);
    Path shared = sharedContents(outputBase).get(0);
    old.recordedInputsFile().setLastModifiedTimeNanos(1);

    cache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(old.recordedInputsFile().exists()).isFalse();
    assertThat(old.contentsDir().exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(sharedContents(outputBase)).containsExactly(shared);
    assertIntact(recent);

    recent.recordedInputsFile().setLastModifiedTimeNanos(1);
    // Linked longer ago than the resolution of file times, unlike right after it was linked.
    shared.setLastModifiedTimeNanos(1);
    cache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(recent.recordedInputsFile().exists()).isFalse();
    assertThat(sharedContentsDir(outputBase).getDirectoryEntries()).isEmpty();
    assertTrashIsEmpty(root(outputBase.getChild("cache")));
  }

  @Test
  public void gc_keepsSharedContentsLinkedSinceItStartedToCountLinks() throws Exception {
    Path outputBase = newCachePath();
    Path unused = sharedContentsDir(outputBase).getChild("unused");
    unused.createDirectoryAndParents();
    unused.setLastModifiedTimeNanos(1);
    FileSystemUtils.writeContentAsLatin1(
        sharedContentsDir(outputBase).getChild("unused.size"), "0");
    FileSystemUtils.writeContentAsLatin1(sharedContentsDir(outputBase).getChild("gone.size"), "0");
    // Linked by another garbage collection after this one counted the links, so it sees none.
    Path justLinked = sharedContentsDir(outputBase).getChild("just-linked");
    justLinked.createDirectoryAndParents();
    justLinked.setLastModifiedTimeNanos(
        Instant.now().plus(Duration.ofHours(1)).toEpochMilli() * 1_000_000);

    collectIdle(newCache(outputBase.getChild("cache")));

    assertThat(sharedContentsDir(outputBase).getDirectoryEntries()).containsExactly(justLinked);
  }

  @Test
  public void gc_deletesTheLinksOfEntriesWithoutRecordedInputsAndThenTheirSharedContents()
      throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    collectIdle(cache);
    // As left by garbage collections that failed to move the links to the trash after deleting the
    // recorded inputs files. A link is only created for an entry with recorded inputs, so a recent
    // one is deleted too.
    first.recordedInputsFile().delete();
    second.recordedInputsFile().delete();
    // The staged file is as left by a server that died while it wrote a size file.
    Path staged = sharedContentsDir(outputBase).getChild("name.size.staged");
    FileSystemUtils.writeContentAsLatin1(staged, "1");
    staged.setLastModifiedTimeNanos(1);
    sharedContents(outputBase).get(0).setLastModifiedTimeNanos(1);

    collectIdle(cache);

    assertThat(first.contentsDir().exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(second.contentsDir().exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(sharedContentsDir(outputBase).getDirectoryEntries()).isEmpty();
  }

  @Test
  public void gc_maxSizeCountsSharedContentsOnce() throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    first.recordedInputsFile().setLastModifiedTimeNanos(100);
    second.recordedInputsFile().setLastModifiedTimeNanos(200);
    long contentsSize = "data".length() + "#!/bin/sh".length();

    // Shares the contents, which then fit once.
    cache.createGcIdleTask(Duration.ZERO, contentsSize, Duration.ZERO).run();

    assertThat(sharedContents(outputBase)).hasSize(1);
    assertIntact(first, second);

    // Deleting the least recently used entry frees nothing, so the other one goes as well, and the
    // shared contents with it.
    sharedContents(outputBase).get(0).setLastModifiedTimeNanos(1);
    cache.createGcIdleTask(Duration.ZERO, contentsSize - 1, Duration.ZERO).run();

    assertThat(first.recordedInputsFile().exists()).isFalse();
    assertThat(second.recordedInputsFile().exists()).isFalse();
    assertThat(sharedContentsDir(outputBase).getDirectoryEntries()).isEmpty();
  }

  /** A file system that records the reads of the files named "data", the file of each repo. */
  private static class DataReadsFileSystem extends JavaIoFileSystem {
    final List<PathFragment> reads = new ArrayList<>();

    DataReadsFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public InputStream getInputStream(PathFragment path) throws IOException {
      if (path.getBaseName().equals("data")) {
        reads.add(path);
      }
      return super.getInputStream(path);
    }
  }

  @Test
  public void gc_readOnly_hashesAnEntryOnceWhileItIsUnchanged() throws Exception {
    assumeUnixPermissions();
    var fileSystem = new DataReadsFileSystem();
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    // Of the same size, so both are hashed, but not identical.
    var second =
        fetchIntoCache(
            cache,
            outputBase,
            "second",
            repoDir ->
                FileSystemUtils.writeContentAsLatin1(repoDir.getRelative("sub/data"), "dat2"));
    collectIdle(cache);
    assertThat(fileSystem.reads).hasSize(2);
    assertThat(sharedContents(outputBase)).isEmpty();
    fileSystem.reads.clear();

    collectIdle(cache);

    assertThat(fileSystem.reads).isEmpty();

    var third = fetchIntoCache(cache, outputBase, "third");
    collectIdle(cache);

    assertThat(fileSystem.reads)
        .containsExactly(third.contentsDir().getRelative("sub/data").asFragment());
    assertThat(first.contentsDir().resolveSymbolicLinks())
        .isEqualTo(third.contentsDir().resolveSymbolicLinks());
    assertThat(ownsContents(second)).isTrue();
  }

  @Test
  public void gc_readOnly_hashesAnEntryAgainAfterItChanged() throws Exception {
    assumeUnixPermissions();
    var fileSystem = new DataReadsFileSystem();
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second =
        fetchIntoCache(
            cache,
            outputBase,
            "second",
            repoDir ->
                FileSystemUtils.writeContentAsLatin1(repoDir.getRelative("sub/data"), "dat2"));
    collectIdle(cache);
    // As a user with write permission could, without changing the size.
    Path data = second.contentsDir().getRelative("sub/data");
    data.setWritable(true);
    FileSystemUtils.writeContentAsLatin1(data, "data");
    data.setWritable(false);
    fileSystem.reads.clear();

    collectIdle(cache);

    assertThat(fileSystem.reads).contains(data.asFragment());
    assertThat(first.contentsDir().resolveSymbolicLinks())
        .isEqualTo(second.contentsDir().resolveSymbolicLinks());
  }

  @Test
  public void gc_readOnly_sharesTheLargestEntriesBeforeItIsInterrupted() throws Exception {
    assumeUnixPermissions();
    var interruptAt = new AtomicReference<PathFragment>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            if (path.equals(interruptAt.get())) {
              // As by the next command.
              Thread.currentThread().interrupt();
            }
            return super.getInputStream(path);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var small = fetchIntoCache(cache, outputBase, "small");
    var otherSmall = fetchIntoCache(cache, outputBase, "other-small");
    RepoEdit enlarge =
        repoDir ->
            FileSystemUtils.writeContentAsLatin1(repoDir.getRelative("sub/data"), "more data");
    var large = fetchIntoCache(cache, outputBase, "large", enlarge);
    var otherLarge = fetchIntoCache(cache, outputBase, "other-large", enlarge);
    interruptAt.set(small.contentsDir().getRelative("sub/data").asFragment());

    assertThrows(InterruptedException.class, () -> collectIdle(cache));

    assertThat(ownsContents(large)).isFalse();
    assertThat(ownsContents(otherLarge)).isFalse();
    assertThat(ownsContents(small)).isTrue();
    assertThat(ownsContents(otherSmall)).isTrue();

    interruptAt.set(null);
    collectIdle(cache);

    assertThat(ownsContents(small)).isFalse();
    assertThat(ownsContents(otherSmall)).isFalse();
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfAnEntryUntilTheProgramThatUsesItHasExited()
      throws Exception {
    assumeUnixPermissions();
    Path outputBase = newCachePath();
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");
    // The repo links this entry, which the next command leases.
    var used = fetchIntoCache(cache, outputBase, "used");
    cache.startCommand();
    var execLock = cache.handOverLease().stream().collect(onlyElement());
    cache.endCommand();

    collectIdle(cache);

    assertThat(ownsContents(used)).isTrue();
    assertThat(ownsContents(first)).isFalse();
    assertThat(ownsContents(second)).isFalse();

    execLock.release();
    collectIdle(cache);

    assertThat(ownsContents(used)).isFalse();
    assertThat(sharedContents(outputBase)).hasSize(1);
    assertIntact(first, second, used);
  }

  @Test
  public void gc_readOnly_keepsTheContentsOfAnEntryLeasedSinceItWasHashed() throws Exception {
    assumeUnixPermissions();
    var used = new AtomicReference<PathFragment>();
    var lease = new AtomicReference<ExternalFileSystemLock>();
    var fileSystem =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            if (path.getBaseName().equals("data")) {
              PathFragment contentsDir = path.getParentDirectory().getParentDirectory();
              if (used.compareAndSet(null, contentsDir)) {
                // As a command of another server that is still running when this entry is linked.
                Path leases =
                    leases(getPath(contentsDir.getParentDirectory()).getRelative("../.."));
                leases.createDirectoryAndParents();
                lease.set(ExternalFileSystemLock.getExclusive(leases.getChild("x.lock")));
                FileSystemUtils.writeContentAsLatin1(
                    leases.getChild("x.entries"),
                    contentsDir.getParentDirectory().getBaseName()
                        + "/"
                        + contentsDir.getBaseName()
                        + "\n");
              }
            }
            return super.getInputStream(path);
          }
        };
    Path outputBase = TestUtils.createUniqueTmpDir(fileSystem);
    var cache = newCache(outputBase.getChild("cache"), /* readOnly= */ true);
    var first = fetchIntoCache(cache, outputBase, "first");
    var second = fetchIntoCache(cache, outputBase, "second");

    collectIdle(cache);

    assertThat(used.get()).isNotNull();
    lease.get().close();
    var usedEntry = used.get().equals(first.contentsDir().asFragment()) ? first : second;
    assertThat(ownsContents(usedEntry)).isTrue();
    assertIntact(first, second);
  }
}
