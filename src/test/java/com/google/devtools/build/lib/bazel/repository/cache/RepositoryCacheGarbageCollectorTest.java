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

import com.google.devtools.build.lib.testutil.ExternalFileSystemLock;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Consumer;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RepositoryCacheGarbageCollector}. */
@RunWith(JUnit4.class)
public final class RepositoryCacheGarbageCollectorTest {
  private static final long KB = 1024;

  /** A filesystem that runs a callback when the contents of a directory are read. */
  private static final class TestFileSystem extends JavaIoFileSystem {
    private final Map<PathFragment, Integer> readdirCalls = new HashMap<>();
    private final Map<PathFragment, Consumer<Integer>> onReaddir = new HashMap<>();

    TestFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
        throws IOException {
      int calls = readdirCalls.merge(path, 1, Integer::sum);
      if (onReaddir.containsKey(path)) {
        onReaddir.get(path).accept(calls);
      }
      return super.readdir(path, followSymlinks);
    }
  }

  private TestFileSystem fs;
  private Path root;
  private int nextHash;

  @Before
  public void setUp() throws Exception {
    fs = new TestFileSystem();
    root = TestUtils.createUniqueTmpDir(fs);
  }

  private void runGc(long maxSizeBytes, Duration maxAge) throws Exception {
    new RepositoryCacheGarbageCollector(root, maxSizeBytes, maxAge).run();
  }

  private Path nextEntryPath() {
    String hash = String.format("%064x", nextHash++);
    return DownloadCache.KeyType.SHA256.getCachePath(root).getChild(hash);
  }

  private Path newEntry() throws IOException {
    Path entry = nextEntryPath();
    entry.createDirectoryAndParents();
    return entry;
  }

  private static void writeFile(Path file, long size, Duration age) throws IOException {
    FileSystemUtils.writeContent(file, new byte[(int) size]);
    setAge(file, age);
  }

  private static void setAge(Path path, Duration age) throws IOException {
    Instant mtime = Instant.now().minus(age);
    path.setLastModifiedTimeNanos(mtime.getEpochSecond() * 1_000_000_000L + mtime.getNano());
  }

  private Path completeEntry(long size, Duration lastUse) throws IOException {
    Path entry = newEntry();
    writeFile(entry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME), size, lastUse);
    return entry;
  }

  private Collection<Path> trashEntries() throws IOException {
    return root.getChild(DownloadCache.TRASH_PATH).getDirectoryEntries();
  }

  @Test
  public void removesWholeEntries() throws Exception {
    Path old = completeEntry(KB, Duration.ofDays(10));
    writeFile(old.getChild(DownloadCache.ID_PREFIX + "abc"), 0, Duration.ofDays(1));
    Path recent = completeEntry(KB, Duration.ofDays(1));
    writeFile(recent.getChild(DownloadCache.ID_PREFIX + "abc"), 0, Duration.ofDays(10));

    runGc(0, Duration.ofDays(7));

    assertThat(old.exists()).isFalse();
    assertThat(recent.getDirectoryEntries())
        .containsExactly(
            recent.getChild(DownloadCache.DEFAULT_CACHE_FILENAME),
            recent.getChild(DownloadCache.ID_PREFIX + "abc"));
    assertThat(trashEntries()).isEmpty();
  }

  @Test
  public void sizeLimit_removesLeastRecentlyUsedFirst() throws Exception {
    Path first = completeEntry(KB, Duration.ofDays(4));
    Path second = completeEntry(KB, Duration.ofDays(3));
    Path third = completeEntry(KB, Duration.ofDays(2));
    Path fourth = completeEntry(KB, Duration.ofDays(1));

    runGc(2 * KB, Duration.ZERO);

    assertThat(first.exists()).isFalse();
    assertThat(second.exists()).isFalse();
    assertThat(third.exists()).isTrue();
    assertThat(fourth.exists()).isTrue();
  }

  @Test
  public void ageLimit_removesEntriesNotUsedSince() throws Exception {
    Path old = completeEntry(KB, Duration.ofDays(8));
    Path recent = completeEntry(KB, Duration.ofDays(6));

    runGc(0, Duration.ofDays(7));

    assertThat(old.exists()).isFalse();
    assertThat(recent.exists()).isTrue();
  }

  @Test
  public void gracePeriod_appliesToTemporaryFilesAndIncompleteEntries() throws Exception {
    Path freshIncomplete = newEntry();
    writeFile(freshIncomplete.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofHours(1));
    setAge(freshIncomplete, Duration.ofDays(2));
    Path staleIncomplete = newEntry();
    writeFile(staleIncomplete.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofDays(2));
    setAge(staleIncomplete, Duration.ofDays(2));
    Path oldWithFreshTmp = completeEntry(KB, Duration.ofDays(10));
    writeFile(oldWithFreshTmp.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofHours(1));
    Path recentWithStaleTmp = completeEntry(KB, Duration.ofDays(1));
    writeFile(recentWithStaleTmp.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofDays(2));
    setAge(recentWithStaleTmp, Duration.ofDays(2));

    runGc(0, Duration.ofDays(7));

    assertThat(freshIncomplete.getChild(DownloadCache.TMP_PREFIX + "a").exists()).isTrue();
    assertThat(staleIncomplete.exists()).isFalse();
    assertThat(oldWithFreshTmp.getDirectoryEntries()).hasSize(2);
    assertThat(recentWithStaleTmp.getDirectoryEntries())
        .containsExactly(recentWithStaleTmp.getChild(DownloadCache.DEFAULT_CACHE_FILENAME));
  }

  @Test
  public void gracePeriod_usesEntryDirectoryForCopiedTemporaryFiles() throws Exception {
    // An older Bazel copying a file from --distdir may preserve its mtime, but creating the
    // temporary file updates the mtime of the entry directory.
    Path recent = completeEntry(KB, Duration.ofDays(1));
    writeFile(recent.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofDays(365));
    Path old = completeEntry(KB, Duration.ofDays(10));
    writeFile(old.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofDays(365));

    runGc(0, Duration.ofDays(7));

    assertThat(recent.getChild(DownloadCache.TMP_PREFIX + "a").exists()).isTrue();
    assertThat(old.getChild(DownloadCache.TMP_PREFIX + "a").exists()).isTrue();
    assertThat(old.getChild(DownloadCache.DEFAULT_CACHE_FILENAME).exists()).isTrue();
  }

  @Test
  public void entryCompletedAfterScan_isKept() throws Exception {
    Path entry = newEntry();
    writeFile(entry.getChild(DownloadCache.TMP_PREFIX + "a"), KB, Duration.ofDays(2));
    setAge(entry, Duration.ofDays(2));
    fs.onReaddir.put(
        entry.asFragment(),
        calls -> {
          if (calls == 2) {
            try {
              entry
                  .getChild(DownloadCache.TMP_PREFIX + "a")
                  .renameTo(entry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME));
            } catch (IOException e) {
              throw new IllegalStateException(e);
            }
          }
        });

    runGc(0, Duration.ofDays(7));

    assertThat(entry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME).exists()).isTrue();
  }

  @Test
  public void entryUsedAfterScan_isKept() throws Exception {
    Path used = completeEntry(KB, Duration.ofDays(10));
    Path unused = completeEntry(KB, Duration.ofDays(10));
    fs.onReaddir.put(
        used.asFragment(),
        calls -> {
          if (calls == 2) {
            try {
              used.getChild(DownloadCache.DEFAULT_CACHE_FILENAME)
                  .setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
            } catch (IOException e) {
              throw new IllegalStateException(e);
            }
          }
        });

    runGc(0, Duration.ofDays(7));

    assertThat(used.exists()).isTrue();
    assertThat(unused.exists()).isFalse();
  }

  @Test
  public void cacheInUse_entriesNotInUseAreRemoved() throws Exception {
    Path used = completeEntry(KB, Duration.ofDays(10));
    Path unused = completeEntry(KB, Duration.ofDays(10));
    Path trashEntry = root.getChild(DownloadCache.TRASH_PATH).getChild("leftover");
    trashEntry.createDirectoryAndParents();

    try (var cacheLock = ExternalFileSystemLock.getShared(root.getChild(DownloadCache.LOCK_PATH));
        var entryLock = ExternalFileSystemLock.getShared(DownloadCache.entryLockPath(used))) {
      runGc(0, Duration.ofDays(7));
    }

    assertThat(used.getChild(DownloadCache.DEFAULT_CACHE_FILENAME).exists()).isTrue();
    assertThat(unused.exists()).isFalse();
    assertThat(DownloadCache.entryLockPath(unused).exists()).isFalse();
    assertThat(trashEntries()).isEmpty();

    runGc(0, Duration.ofDays(7));

    assertThat(used.exists()).isFalse();
    assertThat(DownloadCache.entryLockPath(used).exists()).isFalse();
  }

  @Test
  public void orphanLockFiles_oldOnesAreDeleted() throws Exception {
    Path entry = completeEntry(KB, Duration.ofDays(1));
    Path entryLock = DownloadCache.entryLockPath(entry);
    writeFile(entryLock, 0, Duration.ofDays(10));
    Path oldOrphan = DownloadCache.entryLockPath(nextEntryPath());
    writeFile(oldOrphan, 0, Duration.ofDays(10));
    Path recentOrphan = DownloadCache.entryLockPath(nextEntryPath());
    writeFile(recentOrphan, 0, Duration.ofHours(1));

    runGc(0, Duration.ofDays(7));

    assertThat(entryLock.exists()).isTrue();
    assertThat(oldOrphan.exists()).isFalse();
    assertThat(recentOrphan.exists()).isTrue();
  }

  @Test
  public void renameFails_entryIsKeptAndOthersAreRemoved() throws Exception {
    var failingFs =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            if (sourcePath.getBaseName().equals(String.format("%064x", 0))) {
              throw new IOException("simulated failure, e.g. due to an open file on Windows");
            }
            super.renameTo(sourcePath, targetPath);
          }
        };
    root = failingFs.getPath(root.asFragment());
    Path held = completeEntry(KB, Duration.ofDays(10));
    Path other = completeEntry(KB, Duration.ofDays(10));

    runGc(0, Duration.ofDays(7));

    assertThat(held.getChild(DownloadCache.DEFAULT_CACHE_FILENAME).exists()).isTrue();
    assertThat(other.exists()).isFalse();
    assertThat(trashEntries()).isEmpty();
  }

  @Test
  public void trashDeletionFails_otherTrashIsDeleted() throws Exception {
    Path trashDir = root.getChild(DownloadCache.TRASH_PATH);
    var failingFs =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public boolean delete(PathFragment path) throws IOException {
            if (path.equals(trashDir.getChild("undeletable").asFragment())) {
              throw new IOException("simulated failure");
            }
            return super.delete(path);
          }
        };
    root = failingFs.getPath(root.asFragment());
    Path undeletable = root.getRelative(DownloadCache.TRASH_PATH + "/undeletable");
    Path deletable = root.getRelative(DownloadCache.TRASH_PATH + "/deletable");
    undeletable.createDirectoryAndParents();
    deletable.createDirectoryAndParents();
    FileSystemUtils.writeContent(deletable.getChild("file"), new byte[1]);

    runGc(0, Duration.ofDays(7));

    assertThat(undeletable.exists()).isTrue();
    assertThat(deletable.exists()).isFalse();
  }
}
