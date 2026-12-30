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
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;

import com.google.common.collect.Collections2;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache.CandidateRepo;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.time.Duration;
import java.util.Collection;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link LocalRepoContentsCache}. */
@RunWith(JUnit4.class)
public final class LocalRepoContentsCacheTest {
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

  private static long recordedInputsMtime(CandidateRepo entry) throws IOException {
    return entry.recordedInputsFile().getLastModifiedTimeNanos();
  }

  /**
   * An old mtime for the recorded inputs file. A whole second, because NTFS stores mtimes in 100ns
   * ticks and would read back a smaller value as 0.
   */
  private static final long OLD_MTIME_NANOS = 1_000_000_000L;

  /** Creates an entry whose recorded inputs file has an mtime of {@link #OLD_MTIME_NANOS}. */
  private static CandidateRepo createOldEntry(
      LocalRepoContentsCache cache, Path cacheDir, String hash) throws IOException {
    Path fetchedRepo = cacheDir.getRelative("fetched-" + hash);
    fetchedRepo.createDirectoryAndParents();
    Path marker = cacheDir.getRelative("fetched-" + hash + ".marker");
    FileSystemUtils.writeContentAsLatin1(marker, hash);
    CandidateRepo entry = cache.moveToCache(fetchedRepo, marker, hash);
    entry.recordedInputsFile().setLastModifiedTimeNanos(OLD_MTIME_NANOS);
    return entry;
  }

  @Test
  public void recordHit_inACommandThatAnalyzes_refreshesTheEntry() throws Exception {
    Path cacheDir = TestUtils.createUniqueTmpDir(null);
    var cache = new LocalRepoContentsCache();
    cache.setPath(cacheDir);
    CandidateRepo entry = createOldEntry(cache, cacheDir, "hash");

    cache.setCommandAnalyzes(true);
    cache.recordHit("repo", entry);

    assertThat(recordedInputsMtime(entry)).isGreaterThan(OLD_MTIME_NANOS);
  }

  @Test
  public void recordHit_inAQuery_refreshesOnlyTheEntriesOfReposThatAnalysisUses()
      throws Exception {
    Path cacheDir = TestUtils.createUniqueTmpDir(null);
    var cache = new LocalRepoContentsCache();
    cache.setPath(cacheDir);
    CandidateRepo hostEntry = createOldEntry(cache, cacheDir, "host");
    CandidateRepo otherEntry = createOldEntry(cache, cacheDir, "other");

    // A query loads the repos of every select() branch.
    cache.setCommandAnalyzes(false);
    cache.recordHit("host_tool", hostEntry);
    cache.recordHit("other_tool", otherEntry);

    assertThat(recordedInputsMtime(hostEntry)).isEqualTo(OLD_MTIME_NANOS);
    assertThat(recordedInputsMtime(otherEntry)).isEqualTo(OLD_MTIME_NANOS);

    // A later build of the same server only analyzes targets that depend on host_tool.
    cache.setCommandAnalyzes(true);
    cache.refreshEntriesUsedBy("host_tool"::equals);

    assertThat(recordedInputsMtime(hostEntry)).isGreaterThan(OLD_MTIME_NANOS);
    assertThat(recordedInputsMtime(otherEntry)).isEqualTo(OLD_MTIME_NANOS);
  }

  @Test
  public void refreshEntriesUsedBy_skipsAnEntryTheRepoNoLongerLinks() throws Exception {
    Path cacheDir = TestUtils.createUniqueTmpDir(null);
    var cache = new LocalRepoContentsCache();
    cache.setPath(cacheDir);
    CandidateRepo oldEntry = createOldEntry(cache, cacheDir, "old");
    CandidateRepo newEntry = createOldEntry(cache, cacheDir, "new");

    cache.setCommandAnalyzes(false);
    cache.recordHit("repo", oldEntry);
    // The repo's inputs changed, so a later command links another entry.
    cache.recordHit("repo", newEntry);
    cache.refreshEntriesUsedBy(repoName -> true);

    assertThat(recordedInputsMtime(oldEntry)).isEqualTo(OLD_MTIME_NANOS);
    assertThat(recordedInputsMtime(newEntry)).isGreaterThan(OLD_MTIME_NANOS);
  }

  private static Path queryOnlyFile(CandidateRepo entry) {
    Path contentsDir = entry.contentsDir();
    return contentsDir.replaceName(
        contentsDir.getBaseName() + LocalRepoContentsCache.QUERY_ONLY_SUFFIX);
  }

  /** Runs a command that fetches a repo and adds it to the cache. */
  private static CandidateRepo fetchRepo(
      LocalRepoContentsCache cache, String name, boolean commandAnalyzes) throws IOException {
    Path externalDir = TestUtils.createUniqueTmpDir(cache.getPath().getFileSystem());
    Path fetchedRepo = externalDir.getChild(name);
    fetchedRepo.createDirectoryAndParents();
    Path marker = externalDir.getChild("@" + name + ".marker");
    FileSystemUtils.writeContentAsLatin1(marker, "inputs");
    cache.setCommandAnalyzes(commandAnalyzes);
    CandidateRepo entry = cache.moveToCache(fetchedRepo, marker, "hash");
    cache.recordHit(name, entry);
    return entry;
  }

  private static LocalRepoContentsCache newCache() throws IOException {
    var cache = new LocalRepoContentsCache();
    cache.setPath(TestUtils.createUniqueTmpDir(null));
    return cache;
  }

  /** Makes the files that record the use of an entry older. */
  private static void letTimePass(CandidateRepo entry, Duration duration) throws IOException {
    for (Path file : new Path[] {entry.recordedInputsFile(), queryOnlyFile(entry)}) {
      if (file.exists()) {
        file.setLastModifiedTimeNanos(file.getLastModifiedTimeNanos() - duration.toNanos());
      }
    }
  }

  private static void runGc(LocalRepoContentsCache cache) throws Exception {
    cache.createGcIdleTask(Duration.ofDays(14), Duration.ZERO).run();
  }

  @Test
  public void gc_deletesAnEntryThatOnlyQueriesUsedAfterADay() throws Exception {
    var cache = newCache();
    CandidateRepo entry = fetchRepo(cache, "repo", /* commandAnalyzes= */ false);

    letTimePass(entry, Duration.ofHours(23));
    runGc(cache);
    assertThat(entry.contentsDir().exists()).isTrue();

    // Another query uses it.
    cache.recordHit("repo", entry);
    letTimePass(entry, Duration.ofHours(23));
    runGc(cache);
    assertThat(entry.contentsDir().exists()).isTrue();

    letTimePass(entry, Duration.ofHours(2));
    runGc(cache);
    assertThat(entry.contentsDir().getParentDirectory().getDirectoryEntries()).isEmpty();
  }

  @Test
  public void gc_withoutMaxAge_keepsAnEntryThatOnlyQueriesUsed() throws Exception {
    var cache = newCache();
    CandidateRepo entry = fetchRepo(cache, "repo", /* commandAnalyzes= */ false);
    letTimePass(entry, Duration.ofDays(2));

    cache.createGcIdleTask(Duration.ZERO, Duration.ZERO).run();

    assertThat(entry.contentsDir().exists()).isTrue();
  }

  @Test
  public void gc_keepsAnEntryThatABuildFetchedForMaxAge() throws Exception {
    var cache = newCache();
    CandidateRepo entry = fetchRepo(cache, "repo", /* commandAnalyzes= */ true);
    // A later query doesn't change that.
    cache.setCommandAnalyzes(false);
    cache.recordHit("repo", entry);
    letTimePass(entry, Duration.ofDays(2));

    runGc(cache);

    assertThat(entry.contentsDir().exists()).isTrue();
  }

  @Test
  public void gc_keepsAnEntryOfAQueryThatABuildUsedForMaxAge() throws Exception {
    var cache = newCache();
    CandidateRepo hitEntry = fetchRepo(cache, "hit", /* commandAnalyzes= */ false);
    cache.setCommandAnalyzes(true);
    cache.recordHit("hit", hitEntry);
    letTimePass(hitEntry, Duration.ofDays(2));
    runGc(cache);
    assertThat(hitEntry.contentsDir().exists()).isTrue();

    // A build of the same server uses the linked repo without looking it up again.
    cache = newCache();
    CandidateRepo linkedEntry = fetchRepo(cache, "linked", /* commandAnalyzes= */ false);
    cache.setCommandAnalyzes(true);
    cache.refreshEntriesUsedBy("linked"::equals);
    letTimePass(linkedEntry, Duration.ofDays(2));
    runGc(cache);
    assertThat(linkedEntry.contentsDir().exists()).isTrue();
  }

  @Test
  public void gc_keepsAnEntryOfAQueryThatAnotherBazelVersionUsedForMaxAge() throws Exception {
    var cache = newCache();
    CandidateRepo entry = fetchRepo(cache, "repo", /* commandAnalyzes= */ false);
    letTimePass(entry, Duration.ofDays(2));
    // A version that doesn't know the query-only file updates only the recorded inputs file.
    entry.recordedInputsFile().setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);

    runGc(cache);
    assertThat(entry.contentsDir().exists()).isTrue();

    // A later query doesn't change that.
    cache.recordHit("repo", entry);
    letTimePass(entry, Duration.ofDays(2));
    runGc(cache);
    assertThat(entry.contentsDir().exists()).isTrue();
  }

  @Test
  public void gc_keepsTheEntryABuildUsedInsteadOfANewerIdenticalOneOfAQuery() throws Exception {
    var cache = newCache();
    CandidateRepo builtEntry = fetchRepo(cache, "built", /* commandAnalyzes= */ true);
    letTimePass(builtEntry, Duration.ofHours(1));
    CandidateRepo queriedEntry = fetchRepo(cache, "queried", /* commandAnalyzes= */ false);

    runGc(cache);

    assertThat(queriedEntry.contentsDir().exists()).isFalse();
    assertThat(builtEntry.contentsDir().exists()).isTrue();
  }
}
