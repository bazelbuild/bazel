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
import static java.util.Comparator.comparingLong;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockAlreadyHeldException;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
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
 * up-to-date), the recorded inputs file has its mtime updated. Cached repos whose recorded inputs
 * file is older than {@code --repo_contents_cache_gc_max_age} are garbage collected, and so are the
 * least recently used ones while the cache is larger than {@code
 * --repo_contents_cache_gc_max_size}.
 *
 * <p>A server that links an entry into its external directory holds a shared lock on the entry's
 * lock file {@code UUID.lock} until it exits, since the repo may be read at any later command.
 * Garbage collection deletes an entry only while holding the exclusive lock, so it skips the
 * entries in use by a live server and collects the others, whatever the other servers are doing.
 */
public final class LocalRepoContentsCache {
  public static final String RECORDED_INPUTS_SUFFIX = ".recorded_inputs";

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

  /** The suffix of the lock file of an entry, in place of {@link #RECORDED_INPUTS_SUFFIX}. */
  private static final String ENTRY_LOCK_SUFFIX = ".lock";

  /**
   * The prefix of the trash entries that garbage collection created. They hold deleted repos and
   * can be deleted at any time; the other trash entries may be the marker file of a repo that is
   * being moved into the cache.
   */
  private static final String GC_TRASH_PREFIX = "gc-";

  /** The age after which a lock file without an entry is garbage. */
  private static final Duration ORPHAN_LOCK_MIN_AGE = Duration.ofHours(1);

  /**
   * The directory below the cache path that holds everything this class manages. A server without
   * entry locks (any Bazel without this layout) does not know that the entries here are held by
   * other servers, so the two must never share entries. Such a server only looks at the directories
   * next to this one, none of which contains a recorded inputs file.
   */
  public static final String LAYOUT_DIR = "v2";

  @Nullable private Path path;

  /** {@link #path} plus {@link #LAYOUT_DIR}; where entries, trash and the global lock live. */
  @Nullable private Path root;

  @Nullable private FileSystemLock sharedLock;

  /** A shared lock on an entry, with the number of repos of this process that link the entry. */
  private static final class UsedEntry {
    final FileSystemLock lock;
    int repos = 0;

    UsedEntry(FileSystemLock lock) {
      this.lock = lock;
    }
  }

  /**
   * The entries this process uses, by lock file. The JVM does not allow overlapping locks on a
   * file, so a lock is taken at most once per process, and shared between the repos that link the
   * entry.
   */
  private final Map<Path, UsedEntry> usedEntries = new HashMap<>();

  /** The lock file of the entry each repo of this process currently links. */
  private final Map<String, Path> entryOfRepo = new HashMap<>();

  public void setPath(@Nullable Path path) {
    this.path = path;
    this.root = path == null ? null : path.getChild(LAYOUT_DIR);
  }

  @Nullable
  public Path getPath() {
    return path;
  }

  /**
   * The directory whose subdirectories are the cache entries by predeclared inputs hash, or null
   * if the cache is disabled. This is {@link #getPath} plus {@link #LAYOUT_DIR}.
   */
  @Nullable
  public Path getEntriesPath() {
    return root;
  }

  public boolean isEnabled() {
    return path != null;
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

    /** Updates the mtime of the recorded inputs file, to delay GC for this entry. */
    public void touch() {
      try {
        recordedInputsFile.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
      } catch (IOException e) {
        // swallow the exception. it's not a huge deal.
      }
    }
  }

  /** Returns the list of candidate repos for the given predeclared input hash. */
  public ImmutableList<CandidateRepo> getCandidateRepos(String predeclaredInputHash) {
    Preconditions.checkState(path != null);
    Path entryDir = root.getRelative(predeclaredInputHash);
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

  private static Path entryLockPath(Path recordedInputsFile) {
    String baseName = recordedInputsFile.getBaseName();
    return recordedInputsFile.replaceName(
        baseName.substring(0, baseName.length() - RECORDED_INPUTS_SUFFIX.length())
            + ENTRY_LOCK_SUFFIX);
  }

  /**
   * Marks an entry as in use by the repo {@code repoName} of this process, which keeps garbage
   * collection from deleting it while the repo links it. Must be called before the entry is linked.
   * Releases the entry the repo linked before, if no other repo of this process links it.
   *
   * @return false if the entry is being deleted, has been deleted, or cannot be locked (for example
   *     because the process is out of file descriptors); the caller must treat it as a cache miss
   *     and not use it
   */
  public synchronized boolean useEntry(String repoName, CandidateRepo entry) {
    Preconditions.checkState(path != null);
    Path lockPath = entryLockPath(entry.recordedInputsFile());
    UsedEntry used = usedEntries.get(lockPath);
    if (used == null) {
      FileSystemLock lock;
      try {
        lock = FileSystemLock.tryGet(lockPath, LockMode.SHARED);
      } catch (IOException e) {
        // Includes LockAlreadyHeldException, a garbage collection in progress.
        return false;
      }
      // Garbage collection deletes the recorded inputs file while holding the exclusive lock, so
      // the entry is intact if it still exists now that the shared lock is held.
      boolean intact = false;
      try {
        intact = entry.recordedInputsFile().exists();
      } catch (IOException e) {
        // Treated as gone.
      }
      if (!intact) {
        closeQuietly(lock);
        return false;
      }
      used = new UsedEntry(lock);
      usedEntries.put(lockPath, used);
    }
    claim(repoName, lockPath, used);
    return true;
  }

  /** Makes {@code repoName} the user of the entry, and releases the entry it used before. */
  private void claim(String repoName, Path lockPath, UsedEntry used) {
    usedEntries.putIfAbsent(lockPath, used);
    Path previous = entryOfRepo.put(repoName, lockPath);
    if (lockPath.equals(previous)) {
      return;
    }
    used.repos++;
    if (previous != null) {
      UsedEntry old = usedEntries.get(previous);
      if (--old.repos == 0) {
        usedEntries.remove(previous);
        closeQuietly(old.lock);
      }
    }
  }

  private static void closeQuietly(FileSystemLock lock) {
    try {
      lock.close();
    } catch (IOException e) {
      // Nothing to do: the lock is released when the process exits.
    }
  }

  private Path ensureTrashDir() throws IOException {
    Preconditions.checkState(path != null);
    Path trashDir = root.getChild(TRASH_PATH);
    trashDir.createDirectoryAndParents();
    return trashDir;
  }

  /**
   * Moves the freshly fetched repo {@code repoName} into the contents cache, where this process
   * uses it from then on.
   *
   * @return the new cache entry
   */
  public CandidateRepo moveToCache(
      String repoName, Path fetchedRepoDir, Path fetchedRepoMarkerFile, String predeclaredInputHash)
      throws IOException {
    Preconditions.checkState(path != null);

    Path entryDir = root.getRelative(predeclaredInputHash);
    String uniqueEntryName = UUID.randomUUID().toString();
    Path cacheRecordedInputsFile = entryDir.getChild(uniqueEntryName + RECORDED_INPUTS_SUFFIX);
    Path cacheRepoDir = entryDir.getChild(uniqueEntryName);

    cacheRepoDir.deleteTree();
    cacheRepoDir.getParentDirectory().createDirectoryAndParents();
    // The entry is used by this process from the moment it becomes visible.
    useNewEntry(repoName, entryLockPath(cacheRecordedInputsFile));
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
    return new CandidateRepo(cacheRecordedInputsFile, cacheRepoDir);
  }

  private synchronized void useNewEntry(String repoName, Path lockPath) throws IOException {
    try {
      claim(repoName, lockPath, new UsedEntry(FileSystemLock.tryGet(lockPath, LockMode.SHARED)));
    } catch (LockAlreadyHeldException e) {
      // The name is a fresh UUID, so nobody else can hold this lock.
      throw new IOException(e);
    }
  }

  public void acquireSharedLock() throws IOException, InterruptedException {
    Preconditions.checkState(path != null);
    Preconditions.checkState(sharedLock == null, "this process already has the shared lock");
    root.createDirectoryAndParents();
    sharedLock = FileSystemLock.get(root.getRelative(LOCK_PATH), LockMode.SHARED);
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
   * more than {@code maxAge} ago as well as duplicated repos, with an idle delay of {@code
   * idleDelay}.
   *
   * @param maxAge the maximum age of cached repos to keep in the cache. If zero, no repo will be
   *     garbage collected due to age.
   * @param maxSize the maximum size in bytes of the cache after garbage collection, which then
   *     deletes the least recently used repos. If zero, the size of the cache is not limited.
   */
  public IdleTask createGcIdleTask(Duration maxAge, long maxSize, Duration idleDelay) {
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
          runGc(maxAge, maxSize);
          emptyTrash();
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  private void runGc(Duration maxAge, long maxSize) throws InterruptedException, IOException {
    root.createDirectoryAndParents();
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    Instant cutoff =
        maxAge.isZero()
            ? Instant.MIN
            : Instant.ofEpochSecond(0, root.getLastModifiedTimeNanos()).minus(maxAge);
    Path trashDir = ensureTrashDir();
    HashFunction sha256 = DigestHashFunction.SHA256.getHashFunction();

    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().equals(TRASH_PATH)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path entryDir = root.getChild(dirent.getName());
      // Sort all recorded input files by descending mtime, so that deduplication keeps around the
      // most recent entry.
      var recordedInputsFiles =
          entryDir.getDirectoryEntries().stream()
              .filter(file -> file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX))
              .sorted(comparingLong(LocalRepoContentsCache::getLastModifiedTimeOrZero).reversed())
              .collect(toImmutableList());
      var seen = new HashSet<HashCode>();
      for (Path recordedInputsFile : recordedInputsFiles) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }

        // In addition to deleting old entries, also remove identical entries. These may be
        // created when multiple Bazel servers fetch the same repo at the same time. The servers
        // that have their referenced entry deleted will roll over to the next entry on the next
        // build.
        //
        // Another server may collect garbage at the same time and delete the entry from under us,
        // in which case there is nothing left to do for it.
        try {
          if (Instant.ofEpochSecond(0, recordedInputsFile.getLastModifiedTimeNanos())
                  .isBefore(cutoff)
              || !seen.add(sha256.hashBytes(FileSystemUtils.readContent(recordedInputsFile)))) {
            deleteEntry(recordedInputsFile, trashDir, file -> true);
          }
        } catch (FileNotFoundException e) {
          // Deleted by another server.
        }
      }
      deleteOrphanLocks(entryDir);
    }
    if (!maxAge.isZero()) {
      collectOldLayout(cutoff, trashDir);
    }
    if (maxSize > 0) {
      deleteLeastRecentlyUsed(maxSize, trashDir);
    }
  }

  /**
   * Deletes the entries that a Bazel without {@link #LAYOUT_DIR} left directly below the cache
   * path, which nothing reads any more, once they are older than the cutoff. Such a server keeps
   * using an entry between commands without holding a lock, so this follows its rules: an entry is
   * only touched while holding the exclusive global lock {@link #LOCK_PATH} of that layout, which
   * no such server holds while it runs a command.
   */
  private void collectOldLayout(Instant cutoff, Path trashDir)
      throws InterruptedException, IOException {
    Path oldLock = path.getChild(LOCK_PATH);
    for (Dirent dirent : path.readdir(Symlinks.NOFOLLOW)) {
      String name = dirent.getName();
      if (dirent.getType() != Dirent.Type.DIRECTORY
          || name.equals(TRASH_PATH)
          || name.equals(LAYOUT_DIR)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try (var lock = FileSystemLock.tryGet(oldLock, LockMode.EXCLUSIVE)) {
        for (Path recordedInputsFile : path.getChild(name).getDirectoryEntries()) {
          if (recordedInputsFile.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)
              && Instant.ofEpochSecond(0, getLastModifiedTimeOrZero(recordedInputsFile))
                  .isBefore(cutoff)) {
            recordedInputsFile.delete();
            try {
              CandidateRepo.fromRecordedInputsFile(recordedInputsFile)
                  .contentsDir
                  .renameTo(trashDir.getChild(GC_TRASH_PREFIX + UUID.randomUUID()));
            } catch (FileNotFoundException e) {
              // The entry had no contents.
            }
          }
        }
      } catch (LockAlreadyHeldException e) {
        // A server of the old layout is running a command; try again at the next collection.
        return;
      }
    }
    // The trash of the old layout, which only servers that held the lock put things into.
    Path oldTrash = path.getChild(TRASH_PATH);
    try (var lock = FileSystemLock.tryGet(oldLock, LockMode.EXCLUSIVE)) {
      if (oldTrash.isDirectory()) {
        for (Path trashEntry : oldTrash.getDirectoryEntries()) {
          trashEntry.renameTo(trashDir.getChild(GC_TRASH_PREFIX + UUID.randomUUID()));
        }
      }
    } catch (LockAlreadyHeldException e) {
      // Same as above.
    }
  }

  /**
   * Moves an entry to the trash, unless a live server uses it or {@code stillGarbage}, which is
   * checked while the entry is locked, rejects it.
   *
   * @return whether the entry was deleted
   */
  private synchronized boolean deleteEntry(
      Path recordedInputsFile, Path trashDir, Predicate<Path> stillGarbage) throws IOException {
    Path lockPath = entryLockPath(recordedInputsFile);
    if (usedEntries.containsKey(lockPath)) {
      return false;
    }
    try (var lock = FileSystemLock.tryGet(lockPath, LockMode.EXCLUSIVE)) {
      // Another server may have deleted the entry between listing it and getting the lock.
      if (!recordedInputsFile.exists() || !stillGarbage.test(recordedInputsFile)) {
        return false;
      }
      boolean existed = recordedInputsFile.delete();
      var repoDir = CandidateRepo.fromRecordedInputsFile(recordedInputsFile).contentsDir;
      try {
        // Use a UUID to avoid clashes.
        repoDir.renameTo(trashDir.getChild(GC_TRASH_PREFIX + UUID.randomUUID()));
      } catch (FileNotFoundException e) {
        existed = false;
      }
      // Deleted while the lock is held: a server that opened the old file and gets the lock later
      // finds the recorded inputs file gone.
      lockPath.delete();
      return existed;
    } catch (LockAlreadyHeldException e) {
      return false;
    }
  }

  /**
   * Deletes the lock files of entries that no longer exist, left by servers that found their entry
   * deleted. A lock file is also there before its entry is, so only old ones are deleted.
   */
  private synchronized void deleteOrphanLocks(Path entryDir) throws IOException {
    for (Path file : entryDir.getDirectoryEntries()) {
      String name = file.getBaseName();
      if (!name.endsWith(ENTRY_LOCK_SUFFIX)
          || usedEntries.containsKey(file)
          || entryDir
              .getChild(
                  name.substring(0, name.length() - ENTRY_LOCK_SUFFIX.length())
                      + RECORDED_INPUTS_SUFFIX)
              .exists()
          || Instant.ofEpochSecond(0, getLastModifiedTimeOrZero(file))
              .isAfter(Instant.now().minus(ORPHAN_LOCK_MIN_AGE))) {
        continue;
      }
      try (var lock = FileSystemLock.tryGet(file, LockMode.EXCLUSIVE)) {
        file.delete();
      } catch (LockAlreadyHeldException e) {
        // Someone is about to create the entry.
      }
    }
  }

  private record SizedEntry(Path recordedInputsFile, long mtimeNanos, long size) {}

  /**
   * Deletes the least recently used entries until the cache is at most {@code maxSize} bytes. An
   * entry that a server uses, or that was used since it was measured, is kept, and so is one that
   * another GC deleted meanwhile.
   */
  private void deleteLeastRecentlyUsed(long maxSize, Path trashDir)
      throws InterruptedException, IOException {
    var entries = new ArrayList<SizedEntry>();
    long total = 0;
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().equals(TRASH_PATH)) {
        continue;
      }
      for (Path file : root.getChild(dirent.getName()).getDirectoryEntries()) {
        if (!file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
          continue;
        }
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        long size;
        try {
          size = treeSize(CandidateRepo.fromRecordedInputsFile(file).contentsDir);
        } catch (IOException e) {
          // Deleted by another server's GC while walking it.
          continue;
        }
        total += size;
        entries.add(new SizedEntry(file, getLastModifiedTimeOrZero(file), size));
      }
    }
    entries.sort(comparingLong(SizedEntry::mtimeNanos));
    for (SizedEntry entry : entries) {
      if (total <= maxSize) {
        return;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      if (deleteEntry(
          entry.recordedInputsFile(),
          trashDir,
          file -> getLastModifiedTimeOrZero(file) == entry.mtimeNanos())) {
        total -= entry.size();
      }
    }
  }

  /** Returns the total size of the files below {@code dir}, without following symlinks. */
  private static long treeSize(Path dir) throws IOException {
    long size = 0;
    var pending = new ArrayDeque<Path>();
    pending.add(dir);
    while (!pending.isEmpty()) {
      Path current = pending.remove();
      FileStatus status = current.statIfFound(Symlinks.NOFOLLOW);
      if (status == null) {
        continue;
      }
      if (status.isDirectory()) {
        pending.addAll(current.getDirectoryEntries());
      } else {
        size += status.getSize();
      }
    }
    return size;
  }

  private void emptyTrash() throws InterruptedException, IOException {
    Path trashDir = root.getChild(TRASH_PATH);
    // What garbage collection put in the trash can go without a lock.
    for (Path trashEntry : trashDir.getDirectoryEntries()) {
      if (trashEntry.getBaseName().startsWith(GC_TRASH_PREFIX)) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        trashEntry.deleteTree();
      }
    }
    // Another server may stage the marker file of a repo in the trash dir while moving the repo
    // into the cache, which only requires the shared lock. Trash entries have unique names, so
    // deleting only those listed under the exclusive lock leaves such a marker file alone. The
    // remaining entries are markers abandoned by a failed move, which are rare, so they wait for
    // a time when no command runs.
    Collection<Path> trashEntries;
    try (var lock = FileSystemLock.tryGet(root.getRelative(LOCK_PATH), LockMode.EXCLUSIVE)) {
      trashEntries = trashDir.getDirectoryEntries();
    } catch (LockAlreadyHeldException e) {
      return;
    }
    for (Path trashEntry : trashEntries) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      trashEntry.deleteTree();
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
