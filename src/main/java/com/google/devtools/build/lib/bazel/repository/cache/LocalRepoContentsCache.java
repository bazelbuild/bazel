// Copyright 2025 The Bazel Authors. All rights reserved.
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
import static java.util.Comparator.comparing;
import static java.util.Comparator.comparingLong;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.UUID;
import java.util.function.Predicate;
import javax.annotation.Nullable;

/**
 * A cache directory that stores the contents of fetched repos across different workspaces.
 *
 * <p>The repo contents cache is laid out in two layers. The first layer is a lookup by "predeclared
 * inputs hash", which is defined as the hash of all predeclared inputs of a repo (such as
 * transitive bzl digest, repo attrs, starlark semantics, etc). Each distinct predeclared inputs
 * hash is its own entry directory in the first layer.
 *
 * <p>Inside each entry directory are pairs of directories and files {@code <UUID,
 * UUID.recorded_inputs>}. The file {@code UUID.recorded_inputs} contains the recorded inputs and
 * their values of a cached repo, and the directory {@code UUID} contains the cached repo contents.
 *
 * <p>On a cache hit (that is, the predeclared inputs hash matches, and recorded inputs are
 * up-to-date) in a command that analyzes, the recorded inputs file has its mtime updated. Commands
 * that only load packages, such as queries, load those of every {@code select()} branch, so their
 * hits are updated only once a later command of the same server analyzes a target that depends on
 * the repo (see {@link #refreshEntriesUsedBy}). Cached repos whose recorded inputs file is older
 * than {@code --repo_contents_cache_gc_max_age} are garbage collected.
 *
 * <p>A cached repo that no command that analyzes has used yet also has an empty file {@code
 * UUID.query_only}, whose mtime is updated by the hits of other commands. It is garbage collected
 * a day after that mtime, as the toolchains of other platforms that a query fetched may never be
 * needed. The first command that analyzes and uses the repo deletes the file. If the recorded inputs
 * file has a newer mtime than this file, a Bazel version that doesn't know this file used the repo,
 * so garbage collection ignores the file.
 */
public final class LocalRepoContentsCache {
  public static final String RECORDED_INPUTS_SUFFIX = ".recorded_inputs";

  /** The suffix of the file that marks an entry that only commands without analysis used. */
  static final String QUERY_ONLY_SUFFIX = ".query_only";

  /** How long garbage collection keeps an entry that only commands without analysis used. */
  private static final Duration QUERY_ONLY_MAX_AGE = Duration.ofDays(1);

  /**
   * How much newer than its query-only file the recorded inputs file of an entry can be although
   * nothing used the entry. A query writes both at about the same time, but file systems and the
   * JDK round mtimes, to two seconds at most.
   */
  private static final Duration MTIME_TOLERANCE = Duration.ofSeconds(2);

  /**
   * The path to a "lock" file, relative to the root of the repo contents cache. While a shared lock
   * is held, no garbage collection should happen. While an exclusive lock is held, no reads should
   * happen.
   */
  public static final String LOCK_PATH = "gc_lock";

  /**
   * The path to a trash directory relative to the root of the repo contents cache.
   *
   * <p>Since deleting entire directories could take a bit of time, we create a trash directory
   * where we move the garbage directories to (which should be very fast). Then we can delete this
   * trash directory altogether at the end. This makes the GC process safe against being interrupted
   * in the middle (any undeleted trash will get deleted by the next GC). Also be sure to name this
   * trashDir something that couldn't ever be a predeclared inputs hash (starting with an underscore
   * should suffice).
   */
  public static final String TRASH_PATH = "_trash";

  @Nullable private Path path;
  @Nullable private FileSystemLock sharedLock;

  /** Whether the current command analyzes, which makes its cache hits update the entry's mtime. */
  private boolean commandAnalyzes = true;

  /**
   * The entries that repos of this process link after a cache hit in a command that doesn't
   * analyze, and whose mtime no command has updated since.
   */
  private final Map<String, CandidateRepo> notRefreshedEntryOfRepo = new HashMap<>();

  public void setPath(@Nullable Path path) {
    this.path = path;
  }

  @Nullable
  public Path getPath() {
    return path;
  }

  public boolean isEnabled() {
    return path != null;
  }

  /** Sets whether the current command analyzes, see {@link #recordHit}. */
  public synchronized void setCommandAnalyzes(boolean commandAnalyzes) {
    this.commandAnalyzes = commandAnalyzes;
  }

  /** A candidate repo in the repo contents cache for one predeclared input hash. */
  public record CandidateRepo(Path recordedInputsFile, Path contentsDir) {
    private static CandidateRepo fromRecordedInputsFile(Path recordedInputsFile) {
      String recordedInputsFileBaseName = recordedInputsFile.getBaseName();
      String contentsDirBaseName =
          recordedInputsFileBaseName.substring(
              0, recordedInputsFileBaseName.length() - RECORDED_INPUTS_SUFFIX.length());
      return new CandidateRepo(
          recordedInputsFile, recordedInputsFile.replaceName(contentsDirBaseName));
    }

    private Path queryOnlyFile() {
      return contentsDir.replaceName(contentsDir.getBaseName() + QUERY_ONLY_SUFFIX);
    }

    /** Updates the mtime of the recorded inputs file, to delay GC for this entry. */
    private void touch() {
      try {
        recordedInputsFile.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
        queryOnlyFile().delete();
      } catch (IOException e) {
        // swallow the exception. it's not a huge deal.
      }
    }

    /**
     * Returns whether only commands without analysis used this entry. A Bazel version that doesn't
     * know the {@link #queryOnlyFile} leaves it, but updates the mtime of the recorded inputs file.
     */
    private boolean isQueryOnly() throws IOException {
      FileStatus queryOnly = queryOnlyFile().statIfFound();
      if (queryOnly == null) {
        return false;
      }
      FileStatus recordedInputs = recordedInputsFile.statIfFound();
      return recordedInputs == null
          || recordedInputs.getLastModifiedTimeNanos() - queryOnly.getLastModifiedTimeNanos()
              <= MTIME_TOLERANCE.toNanos();
    }

    /** Delays GC for this entry if no command that analyzes has used it yet. */
    private void touchIfQueryOnly() {
      try {
        if (isQueryOnly()) {
          queryOnlyFile().setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
        } else {
          // Updating its mtime would hide that another Bazel version used the entry.
          queryOnlyFile().delete();
        }
      } catch (IOException e) {
        // swallow the exception. it's not a huge deal.
      }
    }
  }

  /** Returns the list of candidate repos for the given predeclared input hash. */
  public ImmutableList<CandidateRepo> getCandidateRepos(String predeclaredInputHash) {
    Preconditions.checkState(path != null);
    Path entryDir = path.getRelative(predeclaredInputHash);
    try {
      // Prefer more recently used cache entries over older ones. They're more likely to be
      // up-to-date; plus, if a repo is force-fetched, we want to use the new repo instead of always
      // being stuck with the old one. Since the inputs file is touched on use, we can just sort by
      // mtime. This is slightly more complex than in runGc below as the files may be touched
      // concurrently and we need to ensure that the equality relation is consistent.
      var mtimes = new HashMap<Path, Long>();
      return entryDir.getDirectoryEntries().stream()
          .filter(path -> path.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX))
          .sorted(
              Comparator.comparingLong(
                      (Path path) ->
                          mtimes.computeIfAbsent(
                              path, LocalRepoContentsCache::getLastModifiedTimeOrZero))
                  .reversed())
          .map(CandidateRepo::fromRecordedInputsFile)
          .collect(toImmutableList());
    } catch (IOException e) {
      // This should only happen if `entryDir` doesn't exist yet or is not a directory. Either way,
      // don't outright fail; just treat it as if the cache is empty.
      return ImmutableList.of();
    }
  }

  /**
   * Records that the repo {@code repoName} links the entry it got from a cache hit. A command that
   * analyzes updates the entry's mtime, which garbage collection goes by. Other commands leave that
   * to {@link #refreshEntriesUsedBy}, since a query loads the repos of every {@code select()}
   * branch, including those of other platforms. They only delay the garbage collection of an entry
   * that no command that analyzes has used yet.
   */
  public synchronized void recordHit(String repoName, CandidateRepo entry) {
    if (commandAnalyzes) {
      entry.touch();
      notRefreshedEntryOfRepo.remove(repoName);
    } else {
      entry.touchIfQueryOnly();
      notRefreshedEntryOfRepo.put(repoName, entry);
    }
  }

  /**
   * Updates the mtime of the entries that only commands without analysis got from the cache, whose
   * repo {@code isUsed} accepts. Called at the end of a command that analyzes, as it may use a repo
   * that an earlier command of the same server already linked.
   */
  public synchronized void refreshEntriesUsedBy(Predicate<String> isUsed) {
    notRefreshedEntryOfRepo
        .entrySet()
        .removeIf(
            repoAndEntry -> {
              if (!isUsed.test(repoAndEntry.getKey())) {
                return false;
              }
              repoAndEntry.getValue().touch();
              return true;
            });
  }

  private Path ensureTrashDir() throws IOException {
    Preconditions.checkState(path != null);
    Path trashDir = path.getChild(TRASH_PATH);
    trashDir.createDirectoryAndParents();
    return trashDir;
  }

  private synchronized boolean commandAnalyzes() {
    return commandAnalyzes;
  }

  /**
   * Moves a freshly fetched repo into the contents cache.
   *
   * @return the new cache entry
   */
  public CandidateRepo moveToCache(
      Path fetchedRepoDir, Path fetchedRepoMarkerFile, String predeclaredInputHash)
      throws IOException {
    Preconditions.checkState(path != null);

    Path entryDir = path.getRelative(predeclaredInputHash);
    String uniqueEntryName = UUID.randomUUID().toString();
    Path cacheRecordedInputsFile = entryDir.getChild(uniqueEntryName + RECORDED_INPUTS_SUFFIX);
    Path cacheRepoDir = entryDir.getChild(uniqueEntryName);
    var newEntry = new CandidateRepo(cacheRecordedInputsFile, cacheRepoDir);

    cacheRepoDir.deleteTree();
    cacheRepoDir.getParentDirectory().createDirectoryAndParents();
    if (!commandAnalyzes()) {
      // Other servers can't use the entry before it has a recorded inputs file, so a build can't
      // miss the file that it has to delete.
      FileSystemUtils.createEmptyFile(newEntry.queryOnlyFile());
    }
    // Move the fetched marker file to a temp location, so that if following operations fail, both
    // the fetched repo and the cache locations are considered out-of-date.
    Path temporaryMarker = ensureTrashDir().getChild(UUID.randomUUID().toString());
    FileSystemUtils.moveFile(fetchedRepoMarkerFile, temporaryMarker);
    // Now perform the move, and afterwards, restore the marker file.
    try {
      fetchedRepoDir.renameTo(cacheRepoDir);
    } catch (IOException e) {
      cacheRepoDir.createDirectoryAndParents();
      FileSystemUtils.moveTreesBelow(fetchedRepoDir, cacheRepoDir);
    }
    temporaryMarker.renameTo(cacheRecordedInputsFile);
    // Set up a symlink at the original fetched repo dir path.
    fetchedRepoDir.deleteTree();
    FileSystemUtils.ensureSymbolicLink(fetchedRepoDir, cacheRepoDir);
    return newEntry;
  }

  public void acquireSharedLock() throws IOException, InterruptedException {
    Preconditions.checkState(path != null);
    Preconditions.checkState(sharedLock == null, "this process already has the shared lock");
    sharedLock = FileSystemLock.get(path.getRelative(LOCK_PATH), LockMode.SHARED);
  }

  public boolean holdsSharedLock() {
    return sharedLock != null;
  }

  public void releaseSharedLock() throws IOException {
    Preconditions.checkState(sharedLock != null);
    sharedLock.close();
    sharedLock = null;
  }

  /**
   * Creates a garbage collection {@link IdleTask} that deletes cached repos who are last accessed
   * more than {@code maxAge} ago, or more than a day ago if only commands without analysis used
   * them, as well as duplicated repos, with an idle delay of {@code idleDelay}.
   *
   * @param maxAge the maximum age of cached repos to keep in the cache. If zero, no repo will be
   *     garbage collected due to age.
   */
  public IdleTask createGcIdleTask(Duration maxAge, Duration idleDelay) {
    Preconditions.checkState(path != null);
    return new IdleTask() {
      @Override
      public String displayName() {
        return "Repo contents cache garbage collection";
      }

      @Override
      public Duration delay() {
        return idleDelay;
      }

      @Override
      public void run() throws InterruptedException, IdleTaskException {
        try {
          Preconditions.checkState(path != null);
          runGc(maxAge);
          // Another server may stage the marker file of a repo in the trash dir while moving the
          // repo into the cache, which only requires the shared lock. Trash entries have unique
          // names, so deleting only those listed under the exclusive lock leaves such a marker
          // file alone.
          Collection<Path> trashEntries;
          try (var lock = FileSystemLock.tryGet(path.getRelative(LOCK_PATH), LockMode.EXCLUSIVE)) {
            trashEntries = path.getChild(TRASH_PATH).getDirectoryEntries();
          }
          for (Path trashEntry : trashEntries) {
            if (Thread.interrupted()) {
              throw new InterruptedException();
            }
            trashEntry.deleteTree();
          }
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  private void runGc(Duration maxAge) throws InterruptedException, IOException {
    path.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    Instant now = Instant.ofEpochSecond(0, path.getLastModifiedTimeNanos());
    Instant cutoff = maxAge.isZero() ? Instant.MIN : now.minus(maxAge);
    Instant queryOnlyCutoff =
        maxAge.isZero()
            ? Instant.MIN
            : now.minus(maxAge.compareTo(QUERY_ONLY_MAX_AGE) < 0 ? maxAge : QUERY_ONLY_MAX_AGE);
    Path trashDir = ensureTrashDir();
    HashFunction sha256 = DigestHashFunction.SHA256.getHashFunction();

    for (Dirent dirent : path.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().equals(TRASH_PATH)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      // Yield between input hashes so commands in other servers can acquire the shared lock
      // without waiting for the entire cache scan. If the lock is busy, abort GC as before.
      try (var lock = FileSystemLock.tryGet(path.getRelative(LOCK_PATH), LockMode.EXCLUSIVE)) {
        // Sort all entries by descending mtime of the recorded inputs file, so that deduplication
        // keeps around the most recent entry. But prefer entries that a build used, as the others
        // are deleted sooner.
        var entries = new ArrayList<CandidateRepo>();
        var queryOnlyEntries = new HashSet<CandidateRepo>();
        for (Path file : path.getChild(dirent.getName()).getDirectoryEntries()) {
          if (file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
            CandidateRepo entry = CandidateRepo.fromRecordedInputsFile(file);
            entries.add(entry);
            if (entry.isQueryOnly()) {
              queryOnlyEntries.add(entry);
            }
          }
        }
        entries.sort(
            comparing((CandidateRepo entry) -> queryOnlyEntries.contains(entry))
                .thenComparing(
                    comparingLong(
                            (CandidateRepo entry) ->
                                getLastModifiedTimeOrZero(entry.recordedInputsFile()))
                        .reversed()));
        var seen = new HashSet<HashCode>();
        for (CandidateRepo entry : entries) {
          if (Thread.interrupted()) {
            throw new InterruptedException();
          }

          Path recordedInputsFile = entry.recordedInputsFile();
          Path queryOnlyFile = entry.queryOnlyFile();
          boolean queryOnly = queryOnlyEntries.contains(entry);
          Instant lastUse =
              Instant.ofEpochSecond(
                  0,
                  (queryOnly ? queryOnlyFile : recordedInputsFile).getLastModifiedTimeNanos());
          // In addition to deleting old entries, also remove identical entries. These may be
          // created
          // when multiple Bazel servers fetch the same repo at the same time. The servers that have
          // their referenced entry deleted will roll over to the next entry on the next build.
          if (lastUse.isBefore(queryOnly ? queryOnlyCutoff : cutoff)
              || !seen.add(sha256.hashBytes(FileSystemUtils.readContent(recordedInputsFile)))) {
            queryOnlyFile.delete();
            recordedInputsFile.delete();
            // Use a UUID to avoid clashes.
            entry.contentsDir().renameTo(trashDir.getChild(UUID.randomUUID().toString()));
          }
        }
      }
    }
  }

  private static long getLastModifiedTimeOrZero(Path path) {
    try {
      return path.getLastModifiedTimeNanos();
    } catch (IOException e) {
      // If we can't read the mtime from the entry, it's broken and treated as outdated.
      return 0L;
    }
  }
}
