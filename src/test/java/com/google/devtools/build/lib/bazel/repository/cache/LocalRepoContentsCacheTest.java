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
import static java.util.Comparator.comparingLong;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeFalse;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;

import com.google.common.collect.Collections2;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.common.hash.Hashing;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.CandidateRepo;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.LinkedEntry;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.UsableSpace;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.testutil.ExternalFileSystemLock;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Random;
import java.util.UUID;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.function.Predicate;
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

  /** Like {@link #newCachePath}, but the repos can't be listed while {@code isUnreadable}. */
  private static Path newCachePathWithUnreadableRepos(AtomicBoolean isUnreadable)
      throws IOException {
    return TestUtils.createUniqueTmpDir(
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
            if (isUnreadable.get() && path.getBaseName().equals("external")) {
              // As on Windows.
              throw new FileNotFoundException(path + " (Access is denied)");
            }
            return super.getDirectoryEntries(path);
          }
        });
  }

  private static LocalRepoContentsCache newCache(Path cachePath) {
    var cache = new LocalRepoContentsCache();
    cache.setPath(cachePath);
    cache.setExternalRepoDir(externalRepoDir(cachePath));
    return cache;
  }

  private static Path externalRepoDir(Path cachePath) {
    return cachePath.getChild("external");
  }

  /** Links a repo to an entry, as an earlier server with the same output base did. */
  private static Path linkRepo(Path cachePath, String repoName, Path target) throws IOException {
    Path repo = externalRepoDir(cachePath).getChild(repoName);
    externalRepoDir(cachePath).createDirectoryAndParents();
    repo.createSymbolicLink(target);
    return repo;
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
    assertThat(stuckInputs.exists()).isTrue();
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
   * Checks that an entry whose contents can't be moved is kept, retried by the next run and logged
   * as a warning only once, with the entries in the directory {@code entriesDir} returns for the
   * cache directory.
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

      assertThat(stuckInputs.exists()).isTrue();
      assertThat(renames.get()).isEqualTo(1);

      cache.createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

      assertThat(renames.get()).isEqualTo(2);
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

  /** Returns a cache in which {@code name} can't be opened or listed, as on Windows. */
  private static Path newCachePathWithInaccessible(String name) throws IOException {
    return TestUtils.createUniqueTmpDir(
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            checkAccess(path);
            return super.getInputStream(path);
          }

          @Override
          public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
            checkAccess(path);
            return super.getDirectoryEntries(path);
          }

          private void checkAccess(PathFragment path) throws IOException {
            if (path.getBaseName().equals(name)) {
              throw new FileNotFoundException(path + " (Access is denied)");
            }
          }
        });
  }

  @Test
  public void gc_keepsTheEntriesOfALeaseThatCannotBeOpened() throws Exception {
    for (String inaccessible : ImmutableList.of("x.entries", LocalRepoContentsCache.LEASES_PATH)) {
      var cachePath = newCachePathWithInaccessible(inaccessible);
      var used = addRepo(cachePath, "first", "used");
      leases(cachePath).createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("first", "used") + "\n");

      try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
        newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 1, Duration.ZERO).run();
      } catch (IdleTaskException e) {
        assertThat(inaccessible).isEqualTo(LocalRepoContentsCache.LEASES_PATH);
      }

      assertThat(used.exists()).isTrue();
    }
  }

  @Test
  public void gc_collectsEntriesWhileACommandThatDeletedItsEntriesFileEnds() throws Exception {
    var cachePath = newCachePath();
    var unused = addRepo(cachePath, "first", "unused");
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      runGc(newCache(cachePath));
    }

    assertThat(unused.exists()).isFalse();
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
    var execLock = cache.handOverLeases().stream().collect(onlyElement());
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
    var execLock = cache.handOverLeases().stream().collect(onlyElement());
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
  public void handOverLeases_returnsNothingWithoutALease() throws Exception {
    assertThat(newCache(newCachePath()).handOverLeases()).isEmpty();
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

    // A command with another cache leases the entry where it is.
    cache.setPath(otherPath);
    cache.startCommand();

    assertThat(leasedEntries(otherPath)).isEmpty();
    assertThat(leasedEntries(cachePath)).containsExactly(id("first", "used"));
    cache.endCommand();
    assertThat(leases(otherPath).getDirectoryEntries()).isEmpty();
    assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();

    cache.setPath(null);
    cache.startCommand();
    assertThat(leasedEntries(cachePath)).containsExactly(id("first", "used"));
    cache.endCommand();

    // A cache that was deleted isn't created again.
    cachePath.deleteTree();
    cache.startCommand();
    cache.endCommand();
    assertThat(cachePath.exists()).isFalse();
  }

  @Test
  public void startCommand_ignoresAnEarlierCacheThatCannotBeLocked() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.recordLink("repo", candidate(cache, "first", used));
    // As in a read-only cache, but this also fails for root and on Windows.
    root(cachePath).getChild(LocalRepoContentsCache.LOCK_PATH).createDirectory();

    var otherPath = newCachePath();
    cache.setPath(otherPath);
    cache.startCommand();

    assertThat(leasedEntries(otherPath)).isEmpty();
    cache.endCommand();
  }

  @Test
  public void gc_keepsTheLeaseInAnEarlierCacheThatIsThisOneUnderAnotherName() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var cache = newCache(cachePath);
    cache.recordLink("repo", candidate(cache, "first", used));
    var otherName = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("cache");
    otherName.createSymbolicLink(cachePath);

    cache.setPath(otherName);
    cache.startCommand();
    runGc(cache);

    assertThat(used.exists()).isTrue();
    var lockFiles =
        leases(cachePath).getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(".lock"))
            .toList();
    assertThat(lockFiles).hasSize(2);
    for (Path lockFile : lockFiles) {
      assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(lockFile).close());
    }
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
  public void useLinkedEntry_leasesAnEntryInAnotherCache() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var collected = addRepo(cachePath, "first", "collected");
    collected.deleteTree();
    var repoRoots = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    repoRoots.getChild("used").createSymbolicLink(used);
    repoRoots.getChild("collected").createSymbolicLink(collected);

    for (Path otherPath : Arrays.asList(newCachePath(), null)) {
      var cache = newCache(cachePath);
      cache.setPath(otherPath);
      cache.startCommand();

      assertThat(cache.useLinkedEntry("used", repoRoots.getChild("used")))
          .isEqualTo(LinkedEntry.USABLE);
      assertThat(cache.useLinkedEntry("collected", repoRoots.getChild("collected")))
          .isEqualTo(LinkedEntry.UNUSABLE);

      assertThat(leasedEntries(cachePath)).containsExactly(id("first", "used"));
      cache.endCommand();
      assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
    }
  }

  @Test
  public void useLinkedEntry_usesAnEntryInAnotherCacheThatCannotBeLocked() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    // As in a read-only cache, but this also fails for root and on Windows.
    root(cachePath).getChild(LocalRepoContentsCache.LOCK_PATH).createDirectory();
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("used");
    link.createSymbolicLink(used);
    var cache = newCache(newCachePath());
    cache.startCommand();

    assertThat(cache.useLinkedEntry("used", link)).isEqualTo(LinkedEntry.USABLE);
    cache.endCommand();
    assertThat(newCache(cachePath).useLinkedEntry("used", link)).isEqualTo(LinkedEntry.UNUSABLE);
  }

  @Test
  public void useLinkedEntry_rejectsAMissingEntryInAnotherCacheThatCannotBeLocked()
      throws Exception {
    var cachePath = newCachePath();
    var collected = addRepo(cachePath, "first", "collected");
    collected.deleteTree();
    root(cachePath).getChild(LocalRepoContentsCache.LOCK_PATH).createDirectory();
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("collected");
    link.createSymbolicLink(collected);
    var cache = newCache(newCachePath());
    cache.startCommand();

    assertThat(cache.useLinkedEntry("collected", link)).isEqualTo(LinkedEntry.UNUSABLE);
    cache.endCommand();
  }

  @Test
  public void useLinkedEntry_doesNotCreateAnotherCacheThatWasDeleted() throws Exception {
    var cachePath = newCachePath();
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("used");
    link.createSymbolicLink(addRepo(cachePath, "first", "used"));
    cachePath.deleteTree();
    var cache = newCache(newCachePath());
    cache.startCommand();

    assertThat(cache.useLinkedEntry("used", link)).isEqualTo(LinkedEntry.UNUSABLE);

    assertThat(cachePath.exists()).isFalse();
    cache.endCommand();
  }

  @Test
  public void useLinkedEntry_leasesAnEntryInACacheInsideThisOne() throws Exception {
    var cachePath = newCachePath();
    var innerPath = cachePath.getChild("contents");
    var used = addRepo(innerPath, "first", "used");
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("used");
    link.createSymbolicLink(used);
    var cache = newCache(cachePath);
    cache.startCommand();

    assertThat(cache.useLinkedEntryWithoutFetching("used", link)).isTrue();

    assertThat(leasedEntries(innerPath)).containsExactly(id("first", "used"));
    cache.endCommand();
    assertThat(leases(innerPath).getDirectoryEntries()).isEmpty();
  }

  @Test
  public void useLinkedEntry_rejectsOldLayoutEntriesIfThePathEndsInV2() throws Exception {
    var outerPath = newCachePath();
    var old = addRepo(outerPath, "first", "old");
    var link = TestUtils.createUniqueTmpDir(outerPath.getFileSystem()).getChild("old");
    link.createSymbolicLink(old);
    var cache = newCache(root(outerPath));
    cache.startCommand();

    assertThat(cache.useLinkedEntry("old", link)).isEqualTo(LinkedEntry.OLD_LAYOUT);

    assertThat(leases(outerPath).exists()).isFalse();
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

    // Skyframe may reuse the repo in later commands without looking it up again.
    for (Path laterPath : Arrays.asList(cachePath, newCachePath(), null)) {
      inputs.setLastModifiedTimeNanos(oldMtimeNanos);
      cache.setPath(laterPath);
      cache.startCommand();
      cache.endCommand();

      assertThat(inputs.getLastModifiedTimeNanos()).isGreaterThan(oldMtimeNanos);
    }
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
  public void useLinkedEntryWithoutFetching_keepsOldLayoutEntriesLinkedByAnotherName()
      throws Exception {
    var cachePath = newCachePath();
    var old = cachePath.getRelative(id("first", "old"));
    addContents(old, /* readOnly= */ false);
    FileSystemUtils.writeContentAsLatin1(
        old.replaceName(old.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX), "old");
    var tmpDir = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var otherName = tmpDir.getChild("other-name");
    otherName.createSymbolicLink(cachePath);
    var link = tmpDir.getChild("old");
    link.createSymbolicLink(otherName.getRelative(id("first", "old")));
    var cache = newCache(cachePath);
    var oldLock = cachePath.getChild(LocalRepoContentsCache.LOCK_PATH);
    cache.startCommand();

    assertThat(cache.useLinkedEntry("old", link)).isEqualTo(LinkedEntry.OLD_LAYOUT);
    assertThat(cache.useLinkedEntryWithoutFetching("old", link)).isTrue();

    assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(oldLock).close());
    cache.endCommand();
  }

  @Test
  public void startCommand_leasesAnOldLayoutEntryThatIsInTheCurrentLayoutOfAnotherPath()
      throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var link = TestUtils.createUniqueTmpDir(cachePath.getFileSystem()).getChild("used");
    link.createSymbolicLink(used);
    var cache = newCache(root(cachePath));
    cache.startCommand();
    assertThat(cache.useLinkedEntryWithoutFetching("used", link)).isTrue();
    cache.endCommand();

    for (Path laterPath : Arrays.asList(cachePath, newCachePath(), null)) {
      cache.setPath(laterPath);
      cache.startCommand();
      assertThat(leasedEntries(cachePath)).containsExactly(id("first", "used"));
      cache.endCommand();
    }
  }

  @Test
  public void useLinkedEntryWithoutFetching_locksTheOldLayoutOnceForDifferentPaths()
      throws Exception {
    // The real paths differ too, as with a bind mount.
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Path resolveSymbolicLinks(PathFragment path) {
                return getPath(path);
              }
            });
    var first = addRepo(cachePath, "first", "repo");
    addRepo(cachePath, "second", "repo");
    var tmpDir = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var otherName = tmpDir.getChild("other-name");
    otherName.createSymbolicLink(cachePath);
    tmpDir.getChild("first").createSymbolicLink(first);
    tmpDir.getChild("second").createSymbolicLink(root(otherName).getRelative(id("second", "repo")));
    var cache = newCache(root(cachePath));
    var oldLock = root(cachePath).getChild(LocalRepoContentsCache.LOCK_PATH);

    cache.startCommand();
    for (String name : ImmutableList.of("first", "second")) {
      assertThat(cache.useLinkedEntryWithoutFetching(name, tmpDir.getChild(name))).isTrue();
      assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(oldLock).close());
    }
    cache.endCommand();

    cache.forgetLink("first");
    cache.startCommand();
    assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(oldLock).close());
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

    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("first"));
    entry.recordedInputsFile().setLastModifiedTimeNanos(1);
    runGc(cache);

    assertThat(entry.contentsDir().exists()).isTrue();
    assertThat(repoRoot.resolveSymbolicLinks()).isEqualTo(entry.contentsDir());
    cache.endCommand();
  }

  @Test
  public void moveToCache_leasesTheNewEntryIfTheLeaseWasDeleted() throws Exception {
    // Windows can't delete the open lock file of the lease.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    for (boolean onlyLeaseFiles : new boolean[] {true, false}) {
      var cachePath = newCachePath();
      var used = addRepo(cachePath, "first", "used");
      var fetched = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
      var repoRoot = fetched.getChild("repo");
      repoRoot.createDirectory();
      var marker = fetched.getChild("@repo.marker");
      FileSystemUtils.writeContentAsLatin1(marker, "inputs");
      var cache = newCache(cachePath);
      cache.startCommand();
      assertThat(cache.useEntry(candidate(cache, "first", used))).isTrue();
      if (onlyLeaseFiles) {
        leases(cachePath).deleteTreesBelow();
      } else {
        cachePath.deleteTree();
      }

      var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("second"));

      assertThat(entry.contentsDir().exists()).isTrue();
      assertThat(leasedEntries(cachePath))
          .containsExactly(
              id("first", "used"), hashOf("second") + "/" + entry.contentsDir().getBaseName());
      var lockFile =
          leases(cachePath).getDirectoryEntries().stream()
              .filter(file -> file.getBaseName().endsWith(".lock"))
              .collect(onlyElement());
      assertThrows(IOException.class, () -> ExternalFileSystemLock.getExclusive(lockFile).close());
      cache.endCommand();
      assertThat(leases(cachePath).getDirectoryEntries()).isEmpty();
    }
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

    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("first"));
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
  public void gc_deletesOldLayoutTrashExceptForWhatItCannotDelete() throws Exception {
    var stuck = new AtomicReference<PathFragment>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void deleteTree(PathFragment path) throws IOException {
                // Whichever comes first, so that the cleanup has to go on.
                String parent = path.getParentDirectory().getBaseName();
                if (parent.equals(LocalRepoContentsCache.TRASH_PATH)
                    && (stuck.compareAndSet(null, path) || path.equals(stuck.get()))) {
                  throw new IOException("in use");
                }
                super.deleteTree(path);
              }
            });
    var oldTrash = cachePath.getChild(LocalRepoContentsCache.TRASH_PATH);
    oldTrash.getChild("first").createDirectoryAndParents();
    oldTrash.getChild("second").createDirectoryAndParents();

    newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 0, Duration.ZERO).run();

    assertThat(oldTrash.getDirectoryEntries())
        .containsExactly(cachePath.getFileSystem().getPath(stuck.get()));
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

  /** Like {@link #newCachePath}, but counts how often the cache directory itself is listed. */
  private static Path newCachePathCountingListings(AtomicInteger listings) throws IOException {
    var cachePath = new AtomicReference<PathFragment>();
    var result =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                if (path.equals(cachePath.get())) {
                  listings.incrementAndGet();
                }
                return super.getDirectoryEntries(path);
              }
            });
    cachePath.set(result.asFragment());
    return result;
  }

  @Test
  public void gc_listsTheOldLayoutOnce() throws Exception {
    var listings = new AtomicInteger();
    var cachePath = newCachePathCountingListings(listings);
    for (char c : new char[] {'a', 'b', 'c'}) {
      cachePath.getRelative(hash(c)).createDirectoryAndParents();
    }

    runGc(newCache(cachePath));

    assertThat(listings.get()).isEqualTo(1);
  }

  @Test
  public void gc_keepsLeasedEntriesOfTheCacheInTheParentDirectory() throws Exception {
    var cachePath = newCachePath();
    var used = addRepo(cachePath, "first", "used");
    var unused = addRepo(cachePath, "first", "unused");
    // Another server is moving a repo into the cache.
    var moving = root(cachePath).getRelative(id("first", "moving"));
    moving.createDirectoryAndParents();
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"),
          id("first", "used") + "\n" + id("first", "moving") + "\n");
      runGc(newCache(root(cachePath)));
    }

    assertThat(used.exists()).isTrue();
    assertThat(moving.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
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

    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 0);

    runGc(cache);
    cache.createFreeSpaceIdleTask(1).run();

    assertThat(outside.getDirectoryEntries()).containsExactlyElementsIn(files);
    assertThat(repo.exists()).isTrue();
    assertThat(oldRepo.exists()).isTrue();
  }

  @Test
  public void endCommand_doesNotCreateACacheThatWasDeleted() throws Exception {
    // Windows can't delete the open lock file of the lease.
    assumeFalse(OS.getCurrent() == OS.WINDOWS);
    var cachePath = newCachePath();
    var cache = newCache(cachePath);
    cache.startCommand();
    cachePath.deleteTree();

    cache.endCommand();

    assertThat(cachePath.exists()).isFalse();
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
        IOException.class, () -> cache.moveToCache("repo", repoRoot, marker, hashOf("first")));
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

  /** Returns a cache path where the contents "stuck" are read-only and can't be moved. */
  private static Path newCachePathWithStuckReadOnlyContents(AtomicBoolean isStuck)
      throws IOException {
    var isWritable = new AtomicBoolean();
    return TestUtils.createUniqueTmpDir(
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public boolean isWritable(PathFragment path) throws IOException {
            return isStuck(path) ? isWritable.get() : super.isWritable(path);
          }

          @Override
          public void setWritable(PathFragment path, boolean writable) throws IOException {
            if (!isStuck(path)) {
              super.setWritable(path, writable);
            } else if (writable) {
              isWritable.set(true);
            } else {
              throw new IOException("restore");
            }
          }

          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            if (isStuck(sourcePath)) {
              throw new IOException("move");
            }
            super.renameTo(sourcePath, targetPath);
          }

          private boolean isStuck(PathFragment path) {
            return isStuck.get() && path.getBaseName().equals(uuidOf("stuck"));
          }
        });
  }

  @Test
  public void gc_logsWhyItCannotMoveAnEntryIfItStaysWritableToo() throws Exception {
    var cachePath = newCachePathWithStuckReadOnlyContents(new AtomicBoolean(true));
    addRepo(cachePath, "first", "stuck");
    var failures = new ArrayList<Throwable>();
    Logger logger = Logger.getLogger(LocalRepoContentsCache.class.getName());
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            if (record.getLevel().intValue() >= Level.WARNING.intValue()) {
              failures.add(record.getThrown());
            }
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      runGc(newCache(cachePath));
    } finally {
      logger.removeHandler(handler);
    }

    assertThat(failures).hasSize(1);
    assertThat(failures.get(0)).hasMessageThat().isEqualTo("move");
    assertThat(failures.get(0).getSuppressed()).hasLength(1);
    assertThat(failures.get(0).getSuppressed()[0]).hasMessageThat().isEqualTo("restore");
  }

  @Test
  public void gc_continuesPastRecordedInputsItCannotRead() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public InputStream getInputStream(PathFragment path) throws IOException {
                if (path.getBaseName()
                    .equals(uuidOf("foreign") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)) {
                  throw new IOException(path + " (Permission denied)");
                }
                return super.getInputStream(path);
              }
            });
    var foreign = addRepo(cachePath, "first", "foreign");
    var other = addRepo(cachePath, "first", "other");
    foreign
        .replaceName(foreign.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
        .setLastModifiedTimeNanos(200);
    other
        .replaceName(other.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
        .setLastModifiedTimeNanos(100);

    runGc(newCache(cachePath));

    assertThat(foreign.exists()).isTrue();
    assertThat(other.exists()).isFalse();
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
  public void gc_maxSizeDeletesNoEntryBecauseOfNewerOnesInTheOldLayoutInUse() throws Exception {
    var cachePath = newCachePath();
    var older = addSizedRepo(cachePath, "a", 1000, 100);
    var oldLayout = addSizedOldLayoutEntry(cachePath, "b", 5000, 200);
    var smallOldLayout = addSizedOldLayoutEntry(cachePath, "c", 2000, 300);

    try (var command =
        ExternalFileSystemLock.getShared(cachePath.getChild(LocalRepoContentsCache.LOCK_PATH))) {
      newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();
    }

    assertThat(older.exists()).isTrue();
    assertThat(oldLayout.exists()).isTrue();
    assertThat(smallOldLayout.exists()).isTrue();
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
  public void sizeLimit_listsTheOldLayoutOnce() throws Exception {
    var listings = new AtomicInteger();
    var cachePath = newCachePathCountingListings(listings);
    var cache = newCache(cachePath);
    var fetched = addFetchedRepo(cache, cachePath, "d");
    var first = addSizedOldLayoutEntry(cachePath, "a", 1000, 100);
    var second = addSizedOldLayoutEntry(cachePath, "b", 1000, 200);
    var third = addSizedOldLayoutEntry(cachePath, "c", 1000, 300);
    listings.set(0);

    cache.createSizeLimitIdleTask(1500).run();

    assertThat(fetched.exists()).isTrue();
    for (Path deleted : ImmutableList.of(first, second, third)) {
      assertThat(deleted.exists()).isFalse();
    }
    assertThat(listings.get()).isEqualTo(1);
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
  public void gc_maxSizeKeepsLeasedEntriesOfTheCacheInTheParentDirectory() throws Exception {
    var cachePath = newCachePath();
    var leased = addSizedRepo(cachePath, "a", 1000, 100);
    var unused = addSizedRepo(cachePath, "b", 1000, 200);
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      newCache(root(cachePath)).createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();
    }

    assertThat(leased.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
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

    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("first"));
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

    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("first"));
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
    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf(hashLabel));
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
    checkRunsAgainAfterTheLeaseEnds(newCachePath());
  }

  @Test
  public void sizeLimit_runsAgainAfterALeaseItCouldNotReadIsGone() throws Exception {
    checkRunsAgainAfterTheLeaseEnds(newCachePathWithInaccessible("x.entries"));
  }

  private static void checkRunsAgainAfterTheLeaseEnds(Path cachePath) throws Exception {
    var used = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    leases(cachePath).createDirectoryAndParents();
    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      var fetched = addFetchedRepo(cache, cachePath, "b");

      cache.createSizeLimitIdleTask(500).run();

      assertThat(used.exists()).isTrue();
      // The server links what it fetched.
      assertThat(fetched.exists()).isTrue();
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
    var entry = cache.moveToCache("repo", repoRoot, marker, hashOf("a"));
    var programLock = Iterables.getOnlyElement(cache.handOverLeases());
    cache.endCommand();

    cache.createSizeLimitIdleTask(500).run();

    assertThat(entry.contentsDir().exists()).isTrue();

    programLock.release();
    cache.forgetLink("repo");
    cache.createSizeLimitIdleTask(500).run();

    assertThat(entry.contentsDir().exists()).isFalse();
  }

  @Test
  public void sizeLimit_keepsTheEntriesTheReposOfThisServerLinkAndWarnsOnce() throws Exception {
    var cachePath = newCachePath();
    var unlinked = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    var fetched = addFetchedRepo(cache, cachePath, "b");
    assertThat(cache.sizeLimitWarning(500)).isNull();

    cache.createSizeLimitIdleTask(500).run();

    assertThat(unlinked.exists()).isFalse();
    assertThat(fetched.exists()).isTrue();
    assertThat(cache.sizeLimitWarning(500)).contains("--repo_contents_cache_gc_max_size");
    assertThat(cache.sizeLimitWarning(500)).isNull();
    assertThat(cache.sizeLimitWarning(600)).isNull();
  }

  @Test
  public void sizeLimit_doesNotWarnIfEntriesOfAnotherServerAreTheReason() throws Exception {
    var cachePath = newCachePath();
    var used = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    leases(cachePath).createDirectoryAndParents();
    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      var linked = addFetchedRepo(cache, cachePath, "b");

      cache.createSizeLimitIdleTask(1500).run();

      assertThat(used.exists()).isTrue();
      assertThat(linked.exists()).isTrue();
      assertThat(cache.sizeLimitWarning(1500)).isNull();
    }
  }

  @Test
  public void sizeLimit_keepsTheEntriesTheReposOfAnEarlierServerLink() throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var unlinked = addSizedRepo(cachePath, "b", 1000, 200);
    linkRepo(cachePath, "linked", linked);
    linkRepo(cachePath, "dangling", linked.replaceName(uuid()));
    linkRepo(cachePath, "in_entry", unlinked.getChild("data"));
    linkRepo(cachePath, "not_an_entry", unlinked.getParentDirectory());
    linkRepo(cachePath, "outside", cachePath.getChild("elsewhere"));
    externalRepoDir(cachePath).getChild("not_cached").createDirectory();
    FileSystemUtils.writeContentAsLatin1(
        externalRepoDir(cachePath).getChild("@linked.marker"), "marker");
    var cache = newCache(cachePath);
    var fetched = addFetchedRepo(cache, cachePath, "c");

    cache.createSizeLimitIdleTask(1500).run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();
    assertThat(fetched.exists()).isTrue();
    assertThat(cache.getReposWithLinks()).containsExactly("linked", "dangling", "repo");
    assertThat(cache.sizeLimitWarning(1500)).contains("--repo_contents_cache_gc_max_size");

    cache.forgetLinkOnDisk("linked");
    cache.forgetLinkOnDisk("dangling");
    assertThat(cache.getReposWithLinks()).containsExactly("repo");
    cache.createSizeLimitIdleTask(1500).run();

    assertThat(linked.exists()).isFalse();
    assertThat(fetched.exists()).isTrue();
    assertThat(cache.sizeLimitWarning(1500)).isNull();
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
  public void gc_maxSizeKeepsOlderEntriesIfTheOneThatDoesNotFitIsGone() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var gone = addSizedRepo(cachePath, "b", 0, 200);
    FileSystemUtils.writeContentAsLatin1(sizeFile(gone), "5000");
    gone.deleteTree();
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 2500, Duration.ZERO).run();

    assertThat(sizeFile(gone).exists()).isFalse();
    assertThat(oldest.exists()).isTrue();
    assertThat(newest.exists()).isTrue();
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

  /** Runs the free space check with 500 bytes free, which don't change as entries are deleted. */
  private static void freeSpace(Path cachePath, long minFreeSpace) throws Exception {
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.createFreeSpaceIdleTask(minFreeSpace).run();
  }

  @Test
  public void freeSpace_deletesLeastRecentlyUsedUntilEnoughIsFree() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 1000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    freeSpace(cachePath, 2000);

    assertThat(oldest.exists()).isFalse();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void freeSpace_keepsEntriesWhileEnoughIsFree() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    freeSpace(cachePath, 500);

    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void freeSpace_keepsLeasedEntriesAndDeletesTheNextOnes() throws Exception {
    var cachePath = newCachePath();
    var oldestLeased = addSizedRepo(cachePath, "a", 1000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);
    leases(cachePath).createDirectoryAndParents();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      freeSpace(cachePath, 1000);
    }

    assertThat(oldestLeased.exists()).isTrue();
    // It isn't measured in vain.
    assertThat(sizeFile(oldestLeased).exists()).isFalse();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void freeSpace_keepsTheEntriesOfALeaseThatCannotBeOpened() throws Exception {
    for (String inaccessible : ImmutableList.of("x.entries", LocalRepoContentsCache.LEASES_PATH)) {
      var cachePath = newCachePathWithInaccessible(inaccessible);
      var used = addRepo(cachePath, "first", "used");
      leases(cachePath).createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("first", "used") + "\n");

      try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
        freeSpace(cachePath, 1000);
      } catch (IdleTaskException e) {
        assertThat(inaccessible).isEqualTo(LocalRepoContentsCache.LEASES_PATH);
      }

      assertThat(used.exists()).isTrue();
    }
  }

  @Test
  public void freeSpace_keepsTheEntriesTheReposOfThisServerLink() throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var unlinked = addSizedRepo(cachePath, "b", 1000, 200);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.recordLink("repo", candidate(cache, "a", linked));

    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();

    cache.forgetLink("repo");
    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(linked.exists()).isFalse();
  }

  @Test
  public void freeSpace_keepsTheEntriesTheReposOfAnEarlierServerLink() throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var unlinked = addSizedRepo(cachePath, "b", 1000, 200);
    linkRepo(cachePath, "linked", linked);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);

    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(linked.exists()).isTrue();
    // It isn't measured in vain.
    assertThat(sizeFile(linked).exists()).isFalse();
    assertThat(unlinked.exists()).isFalse();

    cache.forgetLinkOnDisk("linked");
    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(linked.exists()).isFalse();
  }

  @Test
  public void gc_maxSizeDoesNotMarkAnEntryAsUsedThatItKeepsForItsLink() throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, Duration.ofSeconds(1).toNanos());
    linkRepo(cachePath, "repo", linked);
    var inputs = linked.replaceName(uuidOf("repo") + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
    long mtimeNanos = inputs.getLastModifiedTimeNanos();
    var cache = newCache(cachePath);

    cache.startCommand();
    assertThat(leasedEntries(cachePath)).isEmpty();
    cache.endCommand();
    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linked.exists()).isTrue();
    assertThat(inputs.getLastModifiedTimeNanos()).isEqualTo(mtimeNanos);
    // Garbage collection by age doesn't look at the links.
    runGc(cache);
    assertThat(linked.exists()).isFalse();
  }

  @Test
  public void gc_maxSizeKeepsTheLinkedEntriesOfEachCachePath() throws Exception {
    var dir = newCachePath();
    var cachePath = dir.getChild("cache");
    var otherCachePath = dir.getChild("other");
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var linkedInOther = addSizedRepo(otherCachePath, "b", 1000, 100);
    linkRepo(cachePath, "repo", linked);
    linkRepo(cachePath, "repo_in_other", linkedInOther);
    var cache = newCache(cachePath);

    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();
    cache.setPath(otherCachePath);
    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linked.exists()).isTrue();
    assertThat(linkedInOther.exists()).isTrue();
  }

  @Test
  public void gc_maxSizeKeepsEntriesLinkedByAnotherNameOfTheCache() throws Exception {
    var cachePath = newCachePath();
    var linkedEarlier = addSizedRepo(cachePath, "a", 1000, 100);
    var linkedNow = addSizedRepo(cachePath, "b", 1000, 200);
    var unlinked = addSizedRepo(cachePath, "c", 1000, 300);
    var tmpDir = TestUtils.createUniqueTmpDir(cachePath.getFileSystem());
    var otherName = tmpDir.getChild("other-name");
    otherName.createSymbolicLink(cachePath);
    linkRepo(cachePath, "earlier", otherName.getRelative(linkedEarlier.relativeTo(cachePath)));
    var link = tmpDir.getChild("now");
    link.createSymbolicLink(otherName.getRelative(linkedNow.relativeTo(cachePath)));
    var cache = newCache(cachePath);
    cache.startCommand();
    assertThat(cache.useLinkedEntry("now", link)).isEqualTo(LinkedEntry.USABLE);
    cache.endCommand();

    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linkedEarlier.exists()).isTrue();
    assertThat(linkedNow.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();
  }

  @Test
  public void gc_deletesOldEntriesButIgnoresTheSizeLimitIfTheReposCannotBeListed()
      throws Exception {
    var isUnreadable = new AtomicBoolean(true);
    var cachePath = newCachePathWithUnreadableRepos(isUnreadable);
    var old = addSizedRepo(cachePath, "a", 1000, 100);
    var oldLayout = addSizedOldLayoutEntry(cachePath, "b", 1000, 100);
    long now = Instant.now().toEpochMilli() * 1_000_000;
    var linked = addSizedRepo(cachePath, "c", 1000, now);
    var unlinked = addSizedRepo(cachePath, "d", 1000, now);
    linkRepo(cachePath, "repo", linked);
    var task = newCache(cachePath).createGcIdleTask(Duration.ofDays(1), 500, Duration.ZERO);

    task.run();

    assertThat(old.exists()).isFalse();
    assertThat(oldLayout.exists()).isFalse();
    assertThat(root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getDirectoryEntries())
        .isEmpty();
    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isTrue();

    isUnreadable.set(false);
    task.run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();
  }

  @Test
  public void gc_maxSizeKeepsTheEntriesOfTheOldLayoutTheReposOfAnEarlierServerLink()
      throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedOldLayoutEntry(cachePath, "a", 1000, 100);
    var unlinked = addSizedOldLayoutEntry(cachePath, "b", 1000, 200);
    linkRepo(cachePath, "repo", linked);
    var cache = newCache(cachePath);

    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();

    cache.forgetLinkOnDisk("repo");
    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linked.exists()).isFalse();
  }

  @Test
  public void freeSpace_deletesNothingIfTheReposCannotBeListed() throws Exception {
    var isUnreadable = new AtomicBoolean(true);
    var cachePath = newCachePathWithUnreadableRepos(isUnreadable);
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var unlinked = addSizedRepo(cachePath, "b", 1000, 200);
    linkRepo(cachePath, "repo", linked);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    var task = cache.createFreeSpaceIdleTask(1_000_000);

    cache.startCommand();
    cache.endCommand();
    assertThrows(IdleTaskException.class, task::run);

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isTrue();

    isUnreadable.set(false);
    task.run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();
  }

  @Test
  public void gc_maxSizeSkipsOnlyALinkThatCannotBeRead() throws Exception {
    var isUnreadable = new AtomicBoolean(true);
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public PathFragment readSymbolicLink(PathFragment path) throws IOException {
                if (isUnreadable.get() && path.getBaseName().equals("unreadable")) {
                  throw new IOException(path + " (Permission denied)");
                }
                return super.readSymbolicLink(path);
              }
            });
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var unlinked = addSizedRepo(cachePath, "b", 1000, 200);
    linkRepo(cachePath, "repo", linked);
    var unreadable = linkRepo(cachePath, "unreadable", addSizedRepo(cachePath, "c", 1000, 300));
    var cache = newCache(cachePath);

    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(linked.exists()).isTrue();
    assertThat(unlinked.exists()).isFalse();
    // Its repo is fetched again.
    isUnreadable.set(false);
    cache.startCommand();
    assertThat(cache.useLinkedEntry("unreadable", unreadable)).isEqualTo(LinkedEntry.UNUSABLE);
    cache.endCommand();
  }

  @Test
  public void startCommand_readsTheLinksOnce() throws Exception {
    var listings = new AtomicInteger();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                if (path.getBaseName().equals("external")) {
                  listings.incrementAndGet();
                }
                return super.getDirectoryEntries(path);
              }
            });
    linkRepo(cachePath, "repo", addSizedRepo(cachePath, "a", 1000, 100));
    var cache = newCache(cachePath);

    cache.startCommand();
    assertThat(cache.getReposWithLinks()).containsExactly("repo");
    cache.endCommand();
    cache.createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();
    cache.startCommand();
    cache.endCommand();

    assertThat(listings.get()).isEqualTo(1);
  }

  @Test
  public void freeSpace_deletesTheTrashBeforeAnyEntry() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    var trashed =
        root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getChild("gc-interrupted");
    addContents(trashed, /* readOnly= */ false);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> trashed.exists() ? 0 : 1000);

    cache.createFreeSpaceIdleTask(1000).run();

    assertThat(trashed.exists()).isFalse();
    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void freeSpace_deletesTheTrashWhileALeaseCannotBeRead() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public InputStream getInputStream(PathFragment path) throws IOException {
                if (path.getBaseName().equals("other.entries")) {
                  throw new IOException(path + " (Permission denied)");
                }
                return super.getInputStream(path);
              }
            });
    var orphan =
        addContents(root(cachePath).getRelative(id("a", "orphan")), /* readOnly= */ false);
    var trashed =
        root(cachePath).getRelative(LocalRepoContentsCache.TRASH_PATH).getChild("gc-interrupted");
    addContents(trashed, /* readOnly= */ false);
    leases(cachePath).createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(
        leases(cachePath).getChild("other.entries"), id("a", "orphan") + "\n");

    try (var lease =
        ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("other.lock"))) {
      freeSpace(cachePath, 1000);
    }

    assertThat(orphan.exists()).isTrue();
    assertThat(trashed.exists()).isFalse();
  }

  @Test
  public void freeSpace_freesTheSpaceOfEachEntryBeforeTheNext() throws Exception {
    var trashedEntries = new ArrayList<PathFragment>();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                super.renameTo(sourcePath, targetPath);
                if (sourcePath.getBaseName().equals(uuidOf("repo"))) {
                  trashedEntries.add(targetPath);
                  if (trashedEntries.size() == 2) {
                    // As a new command does.
                    Thread.currentThread().interrupt();
                  }
                }
              }
            });
    addSizedRepo(cachePath, "a", 1000, 100);
    addSizedRepo(cachePath, "b", 1000, 200);

    assertThrows(InterruptedException.class, () -> freeSpace(cachePath, 2500));

    assertThat(trashedEntries).hasSize(2);
    assertThat(cachePath.getFileSystem().getPath(trashedEntries.get(0)).exists()).isFalse();
  }

  @Test
  public void freeSpace_doesNotCountAnEntryItCouldNotMoveAsFreed() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // As on Windows while another process has a file in it open.
                if (sourcePath.getBaseName().equals(uuidOf("repo"))
                    && sourcePath.getParentDirectory().getBaseName().equals(hashOf("a"))) {
                  throw new IOException("in use");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var inUse = addSizedRepo(cachePath, "a", 1000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);

    freeSpace(cachePath, 1500);

    assertThat(inUse.exists()).isTrue();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  /**
   * Returns a cache in which the contents of the entry "a" can't be moved while {@code fileIsOpen},
   * as on Windows.
   */
  private static Path newCachePathWithOpenFile(AtomicBoolean fileIsOpen) throws IOException {
    return TestUtils.createUniqueTmpDir(
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            if (fileIsOpen.get()
                && sourcePath.getBaseName().equals(uuidOf("repo"))
                && sourcePath.getParentDirectory().getBaseName().equals(hashOf("a"))) {
              throw new IOException("in use");
            }
            super.renameTo(sourcePath, targetPath);
          }
        });
  }

  @Test
  public void freeSpace_retriesAnEntryItCouldNotMove() throws Exception {
    var fileIsOpen = new AtomicBoolean(true);
    var cachePath = newCachePathWithOpenFile(fileIsOpen);
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    freeSpace(cachePath, 1000);

    assertThat(newCache(cachePath).getCandidateRepos(hashOf("a"))).hasSize(1);
    assertThat(repo.exists()).isTrue();

    fileIsOpen.set(false);
    freeSpace(cachePath, 1000);

    assertThat(repo.getParentDirectory().exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void sizeLimit_retriesAnEntryItCouldNotMove() throws Exception {
    var fileIsOpen = new AtomicBoolean(true);
    var cachePath = newCachePathWithOpenFile(fileIsOpen);
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    if (OS.getCurrent() != OS.WINDOWS) {
      repo.setWritable(false);
    }
    boolean writable = repo.isWritable();
    var cache = newCache(cachePath);
    var added = addFetchedRepo(cache, cachePath, "b");

    cache.createSizeLimitIdleTask(500).run();

    assertThat(repo.exists()).isTrue();
    assertThat(repo.isWritable()).isEqualTo(writable);

    fileIsOpen.set(false);
    cache.createSizeLimitIdleTask(500).run();

    assertThat(repo.getParentDirectory().exists()).isFalse();
    assertThat(added.exists()).isTrue();
  }

  @Test
  public void sizeLimit_leavesWhatItCouldNotDeleteToTheNextAddedEntry() throws Exception {
    var fileIsOpen = new AtomicBoolean(true);
    var accesses = new AtomicInteger();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                accesses.incrementAndGet();
                return super.getDirectoryEntries(path);
              }

              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                if (fileIsOpen.get() && sourcePath.getBaseName().equals(uuidOf("orphan"))) {
                  throw new IOException("in use");
                }
                super.renameTo(sourcePath, targetPath);
              }

              @Override
              public void deleteTree(PathFragment path) throws IOException {
                if (fileIsOpen.get() && path.getBaseName().equals("leftover")) {
                  throw new IOException("in use");
                }
                super.deleteTree(path);
              }
            });
    var orphan =
        addContents(root(cachePath).getRelative(id("a", "orphan")), /* readOnly= */ false);
    var trash = root(cachePath).getChild(LocalRepoContentsCache.TRASH_PATH);
    trash.getChild("leftover").createDirectoryAndParents();
    var cache = newCache(cachePath);
    addFetchedRepo(cache, cachePath, "b");
    cache.createSizeLimitIdleTask(5000).run();
    assertThat(orphan.exists()).isTrue();
    assertThat(trash.getDirectoryEntries()).hasSize(1);

    // Otherwise each command would cause a full pass for as long as they are there.
    accesses.set(0);
    cache.createSizeLimitIdleTask(5000).run();

    assertThat(accesses.get()).isEqualTo(0);

    fileIsOpen.set(false);
    addFetchedRepo(cache, cachePath, "c");
    cache.createSizeLimitIdleTask(5000).run();

    assertThat(orphan.exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void sizeLimit_keepsNewerEntriesThanOneItCannotMove() throws Exception {
    var fileIsOpen = new AtomicBoolean(true);
    var cachePath = newCachePathWithOpenFile(fileIsOpen);
    var inUse = addSizedRepo(cachePath, "a", 5000, 100);
    var middle = addSizedRepo(cachePath, "b", 1000, 200);
    var newest = addSizedRepo(cachePath, "c", 1000, 300);
    var cache = newCache(cachePath);
    var unused = addFetchedRepo(cache, cachePath, "d");

    cache.createSizeLimitIdleTask(2500).run();

    assertThat(inUse.exists()).isTrue();
    assertThat(middle.exists()).isFalse();
    assertThat(newest.exists()).isTrue();

    fileIsOpen.set(false);
    cache.createSizeLimitIdleTask(2500).run();

    assertThat(inUse.exists()).isFalse();
    assertThat(newest.exists()).isTrue();
  }

  @Test
  public void sizeLimit_deletesNoEntryBecauseOfOneItCannotMove() throws Exception {
    for (long mtimeNanos : new long[] {100, 300, 500}) {
      var cachePath = newCachePathWithOpenFile(new AtomicBoolean(true));
      var inUse = addSizedRepo(cachePath, "a", 5000, mtimeNanos);
      var older = addSizedRepo(cachePath, "b", 1000, 200);
      var newer = addSizedRepo(cachePath, "c", 1000, 400);
      var cache = newCache(cachePath);
      var added = addFetchedRepo(cache, cachePath, "d");

      cache.createSizeLimitIdleTask(3500).run();

      assertThat(older.exists()).isTrue();

      for (int i = 0; i < 2; i++) {
        cache.createSizeLimitIdleTask(2500).run();

        assertThat(inUse.exists()).isTrue();
        assertThat(older.exists()).isFalse();
        assertThat(newer.exists()).isTrue();
        assertThat(added.exists()).isTrue();
      }
    }
  }

  @Test
  public void sizeLimit_deletesAllEntriesOlderThanTheFirstOneThatDoesNotFit() throws Exception {
    var cachePath = newCachePath();
    var oldest = addSizedRepo(cachePath, "a", 500, 100);
    var large = addSizedRepo(cachePath, "b", 2000, 200);
    var cache = newCache(cachePath);
    var added = addFetchedRepo(cache, cachePath, "c");

    cache.createSizeLimitIdleTask(2500).run();

    assertThat(oldest.exists()).isFalse();
    assertThat(large.exists()).isFalse();
    assertThat(added.exists()).isTrue();
  }

  @Test
  public void sizeLimit_finishesAfterAnInterruptionAtEachDeletion() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                super.renameTo(sourcePath, targetPath);
                if (sourcePath.getBaseName().equals(uuidOf("repo"))) {
                  // As a new command does.
                  Thread.currentThread().interrupt();
                }
              }
            });
    var repos = new ArrayList<Path>();
    for (int i = 1; i <= 3; i++) {
      repos.add(addSizedRepo(cachePath, "" + i, 1000, 100 * i));
    }
    var cache = newCache(cachePath);
    addFetchedRepo(cache, cachePath, "added");

    // Each run deletes the newest of these, which doesn't fit.
    for (var repo : Lists.reverse(repos)) {
      assertThat(repo.exists()).isTrue();
      assertThrows(InterruptedException.class, () -> cache.createSizeLimitIdleTask(1500).run());
      assertThat(repo.exists()).isFalse();
    }
    cache.createSizeLimitIdleTask(1500).run();

    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void sizeLimit_deletesTheFirstThatDoesNotFitAndThenAllOlderOnes() throws Exception {
    for (int seed = 0; seed < 300; seed++) {
      var test = new RandomSizeLimitTest(seed);
      try {
        test.run();
      } catch (Exception | AssertionError e) {
        throw new AssertionError("seed " + seed + ", " + test, e);
      }
    }
  }

  private static final class RandomSizeLimitTest extends JavaIoFileSystem {
    private static final class Entry {
      Path contentsDir;
      int size;
      long lastUse;

      boolean open;
      boolean deleted;

      // These only hold for the current run.
      long lastUseAtStart;
      boolean foundOpen;
      boolean inUse;
      boolean deletedByThisRun;

      Path recordedInputsFile() {
        return contentsDir.replaceName(
            contentsDir.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX);
      }

      @Override
      public String toString() {
        return "%d@%d%s%s%s"
            .formatted(
                size,
                lastUse,
                open ? " open" : "",
                inUse ? " in use" : "",
                deleted ? " deleted" : "");
      }
    }

    private final Random random;
    private final int limit;
    private final ArrayList<Entry> entries = new ArrayList<>();
    private Path cachePath;
    private long now;
    private boolean running;

    RandomSizeLimitTest(int seed) {
      super(DigestHashFunction.SHA256);
      random = new Random(seed);
      limit = 1000 + 100 * random.nextInt(50);
    }

    void run() throws Exception {
      cachePath = TestUtils.createUniqueTmpDir(this);
      int count = 2 + random.nextInt(6);
      for (int i = 0; i < count; i++) {
        var entry = new Entry();
        entry.size = 100 * (1 + random.nextInt(25));
        entry.lastUse = now += 100;
        entry.open = random.nextInt(4) == 0;
        entry.contentsDir =
            random.nextInt(4) == 0
                ? addSizedOldLayoutEntry(cachePath, "" + i, entry.size, entry.lastUse)
                : addSizedRepo(cachePath, "" + i, entry.size, entry.lastUse);
        entries.add(entry);
      }
      var cache = newCache(cachePath);
      var linked = new Entry();
      linked.contentsDir = addFetchedRepo(cache, cachePath, "linked");
      linked.size = 1000;
      linked.lastUse = Long.MAX_VALUE;
      entries.add(linked);

      boolean interrupted;
      do {
        for (Entry entry : entries) {
          entry.lastUseAtStart = entry.lastUse;
          entry.foundOpen = false;
          entry.inUse = entry == linked;
          entry.deletedByThisRun = false;
        }
        running = true;
        try {
          cache.createSizeLimitIdleTask(limit).run();
          interrupted = false;
        } catch (InterruptedException e) {
          interrupted = true;
        }
        // The run doesn't notice an interruption after its last deletion.
        Thread.interrupted();
        running = false;
        for (Entry entry : entries) {
          assertThat(entry.contentsDir.exists()).isEqualTo(!entry.deleted);
          assertThat(entry.recordedInputsFile().exists()).isEqualTo(!entry.deleted);
          if (!entry.deleted) {
            // The contents, the recorded inputs and maybe the size.
            assertThat(entry.contentsDir.getParentDirectory().getDirectoryEntries().size())
                .isAtMost(3);
          }
        }
      } while (interrupted);
      assertThat(entries.stream().filter(entry -> !entry.foundOpen && isOlderThanADeleted(entry)))
          .isEmpty();
      if (countedSize() > limit) {
        assertThat(entries.stream().filter(entry -> !entry.foundOpen && canGo(entry))).isEmpty();
      }
    }

    private static boolean canGo(Entry entry) {
      return !entry.deleted && !entry.inUse;
    }

    private boolean isOlderThanADeleted(Entry entry) {
      return canGo(entry)
          && entries.stream()
              .anyMatch(
                  other ->
                      other.deletedByThisRun && other.lastUseAtStart > entry.lastUseAtStart);
    }

    private long countedSize() {
      return countedSize(entry -> true);
    }

    private long countedSize(Predicate<Entry> filter) {
      return entries.stream()
          .filter(entry -> !entry.deleted && !entry.foundOpen)
          .filter(filter)
          .mapToLong(entry -> entry.size)
          .sum();
    }

    private void checkIsNextToDelete(Entry entry) {
      if (isOlderThanADeleted(entry)) {
        for (Entry other : entries) {
          if (other.lastUseAtStart < entry.lastUseAtStart && canGo(other)) {
            assertThat(other.foundOpen).isTrue();
          }
        }
        return;
      }
      assertThat(
              countedSize(
                  other -> other.inUse || other.lastUseAtStart >= entry.lastUseAtStart))
          .isGreaterThan(limit);
      for (Entry newer : entries) {
        if (newer.lastUseAtStart > entry.lastUseAtStart && canGo(newer) && !newer.foundOpen) {
          assertThat(countedSize(other -> other.lastUseAtStart >= newer.lastUseAtStart))
              .isAtMost(limit);
        }
      }
    }

    @Override
    public void renameTo(PathFragment sourcePath, PathFragment targetPath) throws IOException {
      for (Entry entry : entries) {
        if (!running || !entry.contentsDir.asFragment().equals(sourcePath)) {
          continue;
        }
        assertThat(canGo(entry)).isTrue();
        if (entry.open) {
          entry.foundOpen = true;
          throw new IOException("in use");
        }
        checkIsNextToDelete(entry);
        entry.deleted = true;
        entry.deletedByThisRun = true;
        if (random.nextInt(4) == 0) {
          Thread.currentThread().interrupt();
        }
      }
      super.renameTo(sourcePath, targetPath);
    }

    @Override
    public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
      // Garbage collection reads the leases before it decides about an entry.
      if (running && path.getBaseName().equals(LocalRepoContentsCache.LEASES_PATH)) {
        actAsAnotherServer();
      }
      return super.getDirectoryEntries(path);
    }

    private void actAsAnotherServer() throws IOException {
      Entry entry = entries.get(random.nextInt(entries.size()));
      if (!canGo(entry)) {
        return;
      }
      switch (random.nextInt(8)) {
        case 0 -> {
          // Another server uses it in a command that ended.
          entry.lastUse = now += 100;
          entry.recordedInputsFile().setLastModifiedTimeNanos(entry.lastUse);
          entry.inUse = true;
        }
        case 1 -> {
          // The size limit of another server deletes the oldest entry.
          Entry oldest =
              entries.stream()
                  .filter(other -> canGo(other) && !other.open)
                  .min(comparingLong(other -> other.lastUse))
                  .orElse(null);
          if (oldest != null && countedSize() > limit) {
            oldest.recordedInputsFile().delete();
            oldest.contentsDir.deleteTree();
            oldest.deleted = true;
          }
        }
        default -> {}
      }
    }

    @Override
    public String toString() {
      return "limit " + limit + ": " + entries;
    }
  }

  @Test
  public void gc_keepsAnEntryIfTheTrashWasDeleted() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                if (targetPath
                    .getParentDirectory()
                    .getBaseName()
                    .equals(LocalRepoContentsCache.TRASH_PATH)) {
                  throw new FileNotFoundException(targetPath + " (No such file or directory)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var repo = addRepo(cachePath, "first", "repo");

    runGc(newCache(cachePath));

    assertThat(repo.exists()).isTrue();
    assertThat(newCache(cachePath).getCandidateRepos(hashOf("first"))).hasSize(1);
  }

  @Test
  public void gc_keepsAnEntryWhoseContentsCannotBeAccessed() throws Exception {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public FileStatus stat(PathFragment path, boolean followSymlinks)
                  throws IOException {
                if (path.getBaseName().equals(uuidOf("repo"))) {
                  // As on Windows, whatever the reason is.
                  throw new FileNotFoundException(path + " (No such file or directory)");
                }
                return super.stat(path, followSymlinks);
              }

              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                if (sourcePath.getBaseName().equals(uuidOf("repo"))) {
                  throw new IOException(sourcePath + " (Access is denied)");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    addRepo(cachePath, "first", "repo");

    runGc(newCache(cachePath));

    assertThat(newCache(cachePath).getCandidateRepos(hashOf("first"))).hasSize(1);
  }

  /**
   * Returns a cache with entries "a", which can't be deleted, "b", which can't be deleted or kept
   * either, "c", whose directory can't be listed, and "d". The last one was used last.
   */
  private static Path newCachePathWithForeignEntries() throws IOException {
    var added = new AtomicBoolean();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                String hash = sourcePath.getParentDirectory().getBaseName();
                String name = sourcePath.getBaseName();
                if ((hash.equals(hashOf("a"))
                        && name.endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX))
                    || (hash.equals(hashOf("b"))
                        && !name.endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX))) {
                  throw new IOException(sourcePath + " (Permission denied)");
                }
                super.renameTo(sourcePath, targetPath);
              }

              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                if (added.get() && path.getBaseName().equals(hashOf("c"))) {
                  throw new IOException(path + " (Permission denied)");
                }
                return super.getDirectoryEntries(path);
              }
            });
    addSizedRepo(cachePath, "a", 1000, 100);
    addSizedRepo(cachePath, "b", 1000, 200);
    addSizedRepo(cachePath, "c", 1000, 300);
    addSizedRepo(cachePath, "d", 1000, 400);
    added.set(true);
    return cachePath;
  }

  @Test
  public void freeSpace_continuesPastEntriesOfAnotherUser() throws Exception {
    var cachePath = newCachePathWithForeignEntries();

    freeSpace(cachePath, 1000);

    assertThat(newCache(cachePath).getCandidateRepos(hashOf("a"))).hasSize(1);
    assertThat(root(cachePath).getRelative(id("d", "repo")).exists()).isFalse();
  }

  @Test
  public void sizeLimit_continuesPastEntriesOfAnotherUser() throws Exception {
    var cachePath = newCachePathWithForeignEntries();
    var cache = newCache(cachePath);
    var unused = addFetchedRepo(cache, cachePath, "e");

    cache.createSizeLimitIdleTask(500).run();

    assertThat(cache.getCandidateRepos(hashOf("a"))).hasSize(1);
    assertThat(root(cachePath).getRelative(id("d", "repo")).exists()).isFalse();
  }

  @Test
  public void gc_maxSizeContinuesPastEntriesOfAnotherUser() throws Exception {
    var cachePath = newCachePathWithForeignEntries();

    newCache(cachePath).createGcIdleTask(Duration.ZERO, 500, Duration.ZERO).run();

    assertThat(root(cachePath).getRelative(id("d", "repo")).exists()).isFalse();
  }

  @Test
  public void sizeLimit_deletesWhatADeadServerLeft() throws Exception {
    var serverDies = new AtomicBoolean(true);
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // After the first step of the deletion.
                if (serverDies.get() && sourcePath.getBaseName().equals(uuidOf("repo"))) {
                  throw new AssertionError("killed");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    var task = newCache(cachePath).createGcIdleTask(Duration.ZERO, 500, Duration.ZERO);
    assertThrows(AssertionError.class, task::run);
    assertThat(repo.exists()).isTrue();
    assertThat(newCache(cachePath).getCandidateRepos(hashOf("a"))).isEmpty();
    serverDies.set(false);
    var cache = newCache(cachePath);
    var unused = addFetchedRepo(cache, cachePath, "b");

    cache.createSizeLimitIdleTask(1_000_000).run();

    assertThat(repo.getParentDirectory().exists()).isFalse();
  }

  @Test
  public void freeSpace_deletesWhatADeadServerLeft() throws Exception {
    var serverDies = new AtomicBoolean(true);
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public void renameTo(PathFragment sourcePath, PathFragment targetPath)
                  throws IOException {
                // After the first step of the deletion.
                if (serverDies.get() && sourcePath.getBaseName().equals(uuidOf("repo"))) {
                  throw new AssertionError("killed");
                }
                super.renameTo(sourcePath, targetPath);
              }
            });
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    assertThrows(AssertionError.class, () -> freeSpace(cachePath, 1000));
    assertThat(repo.exists()).isTrue();
    assertThat(newCache(cachePath).getCandidateRepos(hashOf("a"))).isEmpty();
    serverDies.set(false);

    freeSpace(cachePath, 1000);

    assertThat(repo.getParentDirectory().exists()).isFalse();
  }

  @Test
  public void usableSpaceOf_tellsAFullDiskFromUnknownSpace() throws Exception {
    assertThat(LocalRepoContentsCache.usableSpaceOf(fileOnDisk(/* usable= */ 0, /* total= */ 9)))
        .isEqualTo(0);
    // As a full disk, this would delete every entry that isn't in use.
    var unknown = fileOnDisk(/* usable= */ 0, /* total= */ 0);
    assertThrows(IOException.class, () -> LocalRepoContentsCache.usableSpaceOf(unknown));
  }

  private static File fileOnDisk(long usable, long total) {
    return new File("file") {
      @Override
      public long getUsableSpace() {
        return usable;
      }

      @Override
      public long getTotalSpace() {
        return total;
      }
    };
  }

  @Test
  public void freeSpace_stopsOnceOtherFilesWereDeleted() throws Exception {
    var cachePath = newCachePath();
    var older = addSizedRepo(cachePath, "a", 1000, 100);
    var newer = addSizedRepo(cachePath, "b", 1000, 200);
    var cache = newCache(cachePath);
    // Meanwhile, another process deletes far more than the entry.
    cache.setUsableSpace(path -> older.exists() ? 500 : 10_000);

    cache.createFreeSpaceIdleTask(10_000).run();

    assertThat(older.exists()).isFalse();
    assertThat(newer.exists()).isTrue();
  }

  @Test
  public void moveToCache_freesSpaceButKeepsTheEntriesOfTheCommand() throws Exception {
    var cachePath = newCachePath();
    var unused = addSizedRepo(cachePath, "a", 1000, 100);
    var fetched = cachePath.getChild("fetched");
    var repoRoot = fetched.getChild("repo");
    repoRoot.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(repoRoot.getChild("BUILD"), "");
    var marker = fetched.getChild("@repo.marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.setMinFreeSpace(1_000_000);
    cache.startCommand();

    var added = cache.moveToCache("repo", repoRoot, marker, hashOf("first"));

    assertThat(unused.exists()).isFalse();
    assertThat(added.contentsDir().exists()).isTrue();
    cache.endCommand();
  }

  @Test
  public void freeSpaceDuringCommand_deletesEntriesBeforeAnyIsAdded() throws Exception {
    var cachePath = newCachePath();
    var older = addSizedRepo(cachePath, "a", 1000, 100);
    var newer = addSizedRepo(cachePath, "b", 1000, 200);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> older.exists() ? 0 : 1000);
    cache.setMinFreeSpace(1000);
    cache.startCommand();

    cache.freeSpaceDuringCommand();

    assertThat(older.exists()).isFalse();
    assertThat(newer.exists()).isTrue();
    cache.endCommand();
  }

  @Test
  public void freeSpaceDuringCommand_keepsTheEntryOfARepoThatIsAboutToBeReused() throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    var repo = linkRepo(cachePath, "repo", linked);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.setMinFreeSpace(1_000_000);
    cache.startCommand();

    // Another repo is fetched while this one is checked.
    cache.forgetLink("repo");
    cache.freeSpaceDuringCommand();

    assertThat(cache.useLinkedEntry("repo", repo)).isEqualTo(LinkedEntry.USABLE);
    cache.endCommand();
  }

  @Test
  public void freeSpaceDuringCommand_deletesTheEntryOfAnEarlierServerOnceItsRepoIsReplaced()
      throws Exception {
    var cachePath = newCachePath();
    var linked = addSizedRepo(cachePath, "a", 1000, 100);
    linkRepo(cachePath, "repo", linked);
    linkRepo(cachePath, "same_entry", linked);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.setMinFreeSpace(1_000_000);
    cache.startCommand();
    cache.freeSpaceDuringCommand();

    cache.forgetLinkOnDisk("repo");
    cache.freeSpaceDuringCommand();
    assertThat(linked.exists()).isTrue();

    cache.forgetLinkOnDisk("same_entry");
    cache.freeSpaceDuringCommand();
    assertThat(linked.exists()).isFalse();
    cache.endCommand();
  }

  @Test
  public void freeSpaceDuringCommand_deletesTheEntryOfAnEarlierServerOnceItsRepoLinksAnother()
      throws Exception {
    var cachePath = newCachePath();
    var earlier = addSizedRepo(cachePath, "a", 1000, 100);
    linkRepo(cachePath, "repo", earlier);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 0);
    cache.setMinFreeSpace(1_000_000);
    cache.freeSpaceDuringCommand();
    var linked = addSizedRepo(cachePath, "b", 1000, 200);

    cache.recordLink("repo", candidate(cache, "b", linked));
    cache.forgetLinkOnDisk("repo");
    cache.freeSpaceDuringCommand();

    assertThat(earlier.exists()).isFalse();
    assertThat(linked.exists()).isTrue();
  }

  @Test
  public void freeSpaceDuringCommand_givesUpUntilTheNextCommandIfNothingIsLeft()
      throws Exception {
    var cachePath = newCachePath();
    var reused = linkRepo(cachePath, "reused", addSizedRepo(cachePath, "b", 1000, 100));
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 0);
    cache.setMinFreeSpace(1000);
    cache.freeSpaceDuringCommand();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    assertThat(cache.useLinkedEntry("reused", reused)).isEqualTo(LinkedEntry.USABLE);
    cache.forgetLinkOnDisk("reused");
    cache.freeSpaceDuringCommand();
    assertThat(repo.exists()).isTrue();

    cache.setMinFreeSpace(1000);
    cache.freeSpaceDuringCommand();
    assertThat(repo.exists()).isFalse();
  }

  @Test
  public void freeSpaceDuringCommand_checksAgainOnceAnotherCommandEnds() throws Exception {
    var listings = new AtomicInteger();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
                if (path.getBaseName().equals(hashOf("a"))) {
                  listings.incrementAndGet();
                }
                return super.getDirectoryEntries(path);
              }
            });
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    leases(cachePath).createDirectoryAndParents();
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 0);
    cache.setMinFreeSpace(1000);
    cache.startCommand();

    try (var lease = ExternalFileSystemLock.getExclusive(leases(cachePath).getChild("x.lock"))) {
      FileSystemUtils.writeContentAsLatin1(
          leases(cachePath).getChild("x.entries"), id("a", "repo") + "\n");
      cache.freeSpaceDuringCommand();
      int listingsOfOneCheck = listings.get();
      cache.freeSpaceDuringCommand();
      assertThat(listings.get()).isEqualTo(listingsOfOneCheck);
      assertThat(repo.exists()).isTrue();
    }

    cache.freeSpaceDuringCommand();
    assertThat(repo.exists()).isFalse();
    cache.endCommand();
  }

  /** Returns a cache with a directory that stays in the trash, as any with a file "open" does. */
  private static Path newCachePathWithStuckTrash() throws IOException {
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              @Override
              public boolean delete(PathFragment path) throws IOException {
                if (path.getBaseName().equals("open")) {
                  throw new IOException(path + " (in use)");
                }
                return super.delete(path);
              }
            });
    var trash = root(cachePath).getChild(LocalRepoContentsCache.TRASH_PATH);
    addContents(trash.getChild("earlier"), /* readOnly= */ false);
    FileSystemUtils.writeContentAsLatin1(trash.getRelative("earlier/open"), "");
    return cachePath;
  }

  @Test
  public void freeSpace_countsAnEntryAlthoughOtherFilesStayInTheTrash() throws Exception {
    var cachePath = newCachePathWithStuckTrash();
    var older = addSizedRepo(cachePath, "a", 1000, 100);
    var newer = addSizedRepo(cachePath, "b", 1000, 200);

    freeSpace(cachePath, 1000);

    assertThat(older.exists()).isFalse();
    assertThat(newer.exists()).isTrue();
  }

  @Test
  public void freeSpace_doesNotCountAnEntryThatStaysInTheTrash() throws Exception {
    var cachePath = newCachePathWithStuckTrash();
    var stuck = addSizedRepo(cachePath, "a", 1000, 100);
    FileSystemUtils.writeContentAsLatin1(stuck.getChild("open"), "");
    var second = addSizedRepo(cachePath, "b", 1000, 200);
    var third = addSizedRepo(cachePath, "c", 1000, 300);

    freeSpace(cachePath, 1000);

    assertThat(stuck.exists()).isFalse();
    assertThat(second.exists()).isFalse();
    assertThat(third.exists()).isTrue();
  }

  @Test
  public void freeSpace_deletesAnEmptyEntryFromTheTrash() throws Exception {
    var cachePath = newCachePath();
    var empty = addSizedRepo(cachePath, "a", 0, 100);
    for (Path file : empty.getDirectoryEntries()) {
      file.deleteTree();
    }

    freeSpace(cachePath, 1000);

    assertThat(empty.exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  @Test
  public void freeSpace_deletesEntriesAndOrphansIfNoFileCanBeCreated() throws Exception {
    var isFull = new AtomicBoolean();
    var cachePath =
        TestUtils.createUniqueTmpDir(
            new JavaIoFileSystem(DigestHashFunction.SHA256) {
              private void checkSpace(PathFragment path) throws IOException {
                if (isFull.get() && !exists(path, /* followSymlinks= */ false)) {
                  throw new IOException(path + " (No space left on device)");
                }
              }

              @Override
              public boolean createDirectory(PathFragment path) throws IOException {
                checkSpace(path);
                return super.createDirectory(path);
              }

              @Override
              public void createDirectoryAndParents(PathFragment path) throws IOException {
                checkSpace(path);
                super.createDirectoryAndParents(path);
              }

              @Override
              public OutputStream getOutputStream(
                  PathFragment path, boolean append, boolean internal) throws IOException {
                checkSpace(path);
                return super.getOutputStream(path, append, internal);
              }
            });
    var orphan =
        addContents(root(cachePath).getRelative(id("a", "orphan")), /* readOnly= */ false);
    var repo = addSizedRepo(cachePath, "b", 1000, 100);
    var cache = newCache(cachePath);
    cache.startCommand();
    cache.endCommand();
    var usable = new AtomicLong(1000);
    cache.setUsableSpace(path -> usable.get());
    var task = cache.createFreeSpaceIdleTask(1000);
    task.run();
    assertThat(repo.exists()).isTrue();
    assertThat(root(cachePath).getChild(LocalRepoContentsCache.FREE_SPACE_LOCK_PATH).exists())
        .isTrue();

    isFull.set(true);
    usable.set(0);
    task.run();

    assertThat(orphan.exists()).isFalse();
    assertThat(repo.exists()).isFalse();
    assertTrashIsEmpty(root(cachePath));
  }

  /** Returns a cache in which the file or directory with this name can't be created. */
  private static Path newCachePathWithout(String name) throws IOException {
    return TestUtils.createUniqueTmpDir(
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          private void check(PathFragment path) throws IOException {
            if (path.getBaseName().equals(name)) {
              throw new IOException(path + " (No space left on device)");
            }
          }

          @Override
          public void createDirectoryAndParents(PathFragment path) throws IOException {
            check(path);
            super.createDirectoryAndParents(path);
          }

          @Override
          public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
              throws IOException {
            check(path);
            return super.getOutputStream(path, append, internal);
          }
        });
  }

  @Test
  public void freeSpace_failsWithoutTheTrashOnlyIfSpaceIsMissing() throws Exception {
    var cachePath = newCachePathWithout(LocalRepoContentsCache.TRASH_PATH);
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.setMinFreeSpace(1000);

    cache.createFreeSpaceIdleTask(500).run();
    cache.freeSpaceDuringCommand();
    assertThrows(IdleTaskException.class, () -> cache.createFreeSpaceIdleTask(1000).run());

    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void freeSpace_createsTheLockFileAgainWhenSpaceIsMissing() throws Exception {
    var cachePath = newCachePathWithout(LocalRepoContentsCache.FREE_SPACE_LOCK_PATH);
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    freeSpace(cachePath, 500);
    assertThat(repo.exists()).isTrue();

    freeSpace(cachePath, 1000);
    assertThat(repo.exists()).isFalse();
  }

  @Test
  public void freeSpace_deletesNothingWithoutTheLockFile() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    root(cachePath)
        .getChild(LocalRepoContentsCache.FREE_SPACE_LOCK_PATH)
        .createDirectoryAndParents();

    assertThrows(IdleTaskException.class, () -> freeSpace(cachePath, 1000));

    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void freeSpace_deletesNothingIfTheTrashIsAFile() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);
    FileSystemUtils.writeContentAsLatin1(
        root(cachePath).getChild(LocalRepoContentsCache.TRASH_PATH), "");

    freeSpace(cachePath, 1000);

    assertThat(repo.exists()).isTrue();
  }

  @Test
  public void freeSpaceDuringCommand_doesNotDeleteAgainForSpaceThatIsFreedLate()
      throws Exception {
    var cachePath = newCachePath();
    var first = addSizedRepo(cachePath, "a", 1000, 100);
    var second = addSizedRepo(cachePath, "b", 1000, 200);
    var third = addSizedRepo(cachePath, "c", 1000, 300);
    var cache = newCache(cachePath);
    var usable = new AtomicLong(1000);
    cache.setUsableSpace(path -> usable.get());
    cache.setMinFreeSpace(2000);

    cache.freeSpaceDuringCommand();
    cache.freeSpaceDuringCommand();
    assertThat(first.exists()).isFalse();
    assertThat(second.exists()).isTrue();

    // The command used up more space.
    usable.set(500);
    cache.freeSpaceDuringCommand();
    cache.createFreeSpaceIdleTask(2000).run();
    assertThat(second.exists()).isFalse();
    assertThat(third.exists()).isTrue();

    // The next command starts over.
    cache.setMinFreeSpace(2000);
    cache.freeSpaceDuringCommand();
    assertThat(third.exists()).isFalse();
  }

  @Test
  public void freeSpaceDuringCommand_doesNotDeleteAgainIfLessThanHalfOfTheSpaceIsFree()
      throws Exception {
    var cachePath = newCachePath();
    addSizedRepo(cachePath, "a", 1000, 100);
    addSizedRepo(cachePath, "b", 1000, 200);
    addSizedRepo(cachePath, "c", 1000, 300);
    var fourth = addSizedRepo(cachePath, "d", 1000, 400);
    var fifth = addSizedRepo(cachePath, "e", 1000, 500);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 1000);
    cache.setMinFreeSpace(5000);

    cache.freeSpaceDuringCommand();
    cache.freeSpaceDuringCommand();

    assertThat(fourth.exists()).isFalse();
    assertThat(fifth.exists()).isTrue();
  }

  @Test
  public void freeSpaceDuringCommand_deletesMoreIfTheSpaceIsFreedAtOnceButUsedUp()
      throws Exception {
    var cachePath = newCachePath();
    var first = addSizedRepo(cachePath, "a", 1000, 100);
    var second = addSizedRepo(cachePath, "b", 1000, 200);
    var third = addSizedRepo(cachePath, "c", 1000, 300);
    var fourth = addSizedRepo(cachePath, "d", 1000, 400);
    var cache = newCache(cachePath);
    // The space of the first two is free at once, but another process writes 1000 bytes meanwhile.
    cache.setUsableSpace(path -> second.exists() ? 8000 : 9000);
    cache.setMinFreeSpace(10_000);

    cache.freeSpaceDuringCommand();
    assertThat(first.exists()).isFalse();
    assertThat(second.exists()).isFalse();
    assertThat(third.exists()).isTrue();

    cache.freeSpaceDuringCommand();
    assertThat(third.exists()).isFalse();
    assertThat(fourth.exists()).isTrue();
  }

  @Test
  public void freeSpaceDuringCommand_deletesMoreForWhatWasWrittenDuringTheLastCheck()
      throws Exception {
    var cachePath = newCachePath();
    var first = addSizedRepo(cachePath, "a", 1000, 100);
    var second = addSizedRepo(cachePath, "b", 1000, 200);
    var third = addSizedRepo(cachePath, "c", 1000, 300);
    var fourth = addSizedRepo(cachePath, "d", 1000, 400);
    var cache = newCache(cachePath);
    // Another process writes 3000 bytes while the first entry is deleted.
    cache.setUsableSpace(path -> first.exists() ? 9000 : 7000);
    cache.setMinFreeSpace(10_000);

    cache.freeSpaceDuringCommand();
    assertThat(first.exists()).isFalse();
    assertThat(second.exists()).isTrue();

    cache.freeSpaceDuringCommand();
    assertThat(second.exists()).isFalse();
    assertThat(third.exists()).isFalse();
    assertThat(fourth.exists()).isTrue();
  }

  @Test
  public void freeSpace_keepsTheEntriesOfAProgramHoweverLongItRuns() throws Exception {
    var cachePath = newCachePath();
    var used = addSizedRepo(cachePath, "a", 1000, 100);
    // Only a lease keeps an entry, not that it was used just now.
    var unused = addSizedRepo(cachePath, "b", 1000, System.currentTimeMillis() * 1_000_000);
    var cache = newCache(cachePath);
    cache.setUsableSpace(path -> 500);
    cache.startCommand();
    assertThat(cache.useEntry(candidate(cache, "a", used))).isTrue();
    var execLock = cache.handOverLeases().stream().collect(onlyElement());
    cache.endCommand();
    // As if the program had been running for years.
    used.replaceName(used.getBaseName() + LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)
        .setLastModifiedTimeNanos(100);

    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();

    execLock.release();
    cache.createFreeSpaceIdleTask(1_000_000).run();

    assertThat(used.exists()).isFalse();
  }

  @Test
  public void freeSpace_keepsTheSpaceFreeWhileOtherProcessesUseIt() throws Exception {
    var cachePath = newCachePath();
    var repos = new ArrayList<Path>();
    for (int i = 0; i < 40; i++) {
      repos.add(addSizedRepo(cachePath, "repo" + i, 1000, 100 * (i + 1)));
    }
    var writtenBetweenChecks = new AtomicLong();
    // While an entry is deleted, others write 60% of its size.
    UsableSpace usableSpace =
        path -> {
          long usable = 5000 - writtenBetweenChecks.get();
          for (Path repo : repos) {
            usable += repo.exists() ? 0 : 400;
          }
          return usable;
        };
    var cache = newCache(cachePath);
    cache.setUsableSpace(usableSpace);

    for (int check = 0; check < 10; check++) {
      writtenBetweenChecks.addAndGet(1000);
      cache.createFreeSpaceIdleTask(5000).run();

      // Each check deletes what is missing, so what others write meanwhile doesn't add up.
      assertThat(usableSpace.of(cachePath)).isAtLeast(3500);
    }
  }

  @Test
  public void freeSpace_leavesItToAServerThatIsFreeingSpace() throws Exception {
    var cachePath = newCachePath();
    var repo = addSizedRepo(cachePath, "a", 1000, 100);

    try (var lock =
        ExternalFileSystemLock.getExclusive(
            root(cachePath).getChild(LocalRepoContentsCache.FREE_SPACE_LOCK_PATH))) {
      freeSpace(cachePath, 1000);
    }

    assertThat(repo.exists()).isTrue();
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
}
