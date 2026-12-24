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

import static java.util.Comparator.comparingLong;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockAlreadyHeldException;
import com.google.devtools.build.lib.util.FileSystemLock.LockFailedException;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.channels.ClosedByInterruptException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.UUID;
import javax.annotation.Nullable;

/**
 * Garbage collects a {@link DownloadCache}.
 *
 * <p>Every {@code <key type>/<hash>} directory is one entry, which is either kept or removed as a
 * whole. The mtime of its {@code file} is the time of its last use. An entry is removed by renaming
 * it into {@link DownloadCache#TRASH_PATH} while holding an exclusive lock on its {@code
 * <hash>.lock} file, which processes hold in shared mode while they read or write the entry. The
 * trash is deleted at the end of a run and, in case an earlier run was interrupted, at the start.
 * Entries that are in use are skipped, so the others are collected even while other servers are
 * busy. Entries that can't be read or whose lock file can't be opened, e.g. ones created by another
 * user in a cache shared by several users, are skipped as well. But if a lock file is opened and
 * can't be locked, e.g. on a filesystem without locking support, the run fails.
 *
 * <p>The lock file of an entry is only deleted together with the entry, while it is held, see
 * {@link FileSystemLock#deleteLockFile}. On Windows, where a file that is deleted while open keeps
 * its path until it is closed, lock files are never deleted.
 *
 * <p>Bazel versions that predate the lock may be writing to the cache at any time, so temporary
 * files and incomplete entries are only removed once they haven't changed for {@link
 * #GRACE_PERIOD}, and an entry with a more recent temporary file is never removed. Since copying a
 * file may preserve the mtime of its source, a temporary file is only as old as its entry
 * directory, whose mtime changes when the file is created.
 */
final class RepositoryCacheGarbageCollector {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  static final Duration GRACE_PERIOD = Duration.ofHours(24);

  private final Path root;
  private final long maxSizeBytes;
  private final Duration maxAge;
  private final boolean deleteLockFiles;
  private final EntryLocker entryLocker;

  /** Locks an entry exclusively, see {@link DownloadCache#lockEntry}. */
  interface EntryLocker {
    FileSystemLock lock(Path lockPath) throws IOException;
  }

  /**
   * @param root the root directory of the download cache
   * @param maxSizeBytes the maximum total size of all entries, or zero for no size limit
   * @param maxAge the maximum time since the last use of an entry, or zero for no age limit
   */
  RepositoryCacheGarbageCollector(Path root, long maxSizeBytes, Duration maxAge) {
    this(root, maxSizeBytes, maxAge, /* deleteLockFiles= */ OS.getCurrent() != OS.WINDOWS);
  }

  @VisibleForTesting
  RepositoryCacheGarbageCollector(
      Path root, long maxSizeBytes, Duration maxAge, boolean deleteLockFiles) {
    this(
        root,
        maxSizeBytes,
        maxAge,
        deleteLockFiles,
        lockPath -> DownloadCache.lockEntry(lockPath, LockMode.EXCLUSIVE));
  }

  @VisibleForTesting
  RepositoryCacheGarbageCollector(
      Path root,
      long maxSizeBytes,
      Duration maxAge,
      boolean deleteLockFiles,
      EntryLocker entryLocker) {
    this.root = root;
    this.maxSizeBytes = maxSizeBytes;
    this.maxAge = maxAge;
    this.deleteLockFiles = deleteLockFiles;
    this.entryLocker = entryLocker;
  }

  /**
   * The state of an entry at the time it was scanned.
   *
   * @param size the total size of all files in the entry
   * @param lastUse the mtime of the entry's {@code file}, if it is complete
   * @param newest the newest mtime of the entry directory and the files in it
   * @param newestTmp the latest write to a temporary file in the entry as returned by {@link
   *     #tmpFileLastWrite}, or {@link Long#MIN_VALUE}
   * @param staleTmpSize the total size of the temporary files older than the grace period
   */
  private record Entry(
      Path dir,
      long size,
      boolean complete,
      long lastUse,
      long newest,
      long newestTmp,
      long staleTmpSize) {}

  void run() throws IOException, InterruptedException {
    try {
      // Also checks that the cache is writable: a server that can only read the cache can't lock
      // its entries, so it leaves garbage collection to the servers that can.
      root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    } catch (FileNotFoundException e) {
      // Nothing has been cached yet.
      return;
    } catch (IOException e) {
      logger.atInfo().withCause(e).log(
          "Repository cache garbage collection skipped, %s isn't writable", root);
      return;
    }
    Path trashDir = root.getChild(DownloadCache.TRASH_PATH);
    trashDir.createDirectoryAndParents();
    if (!trashDir.isDirectory(Symlinks.NOFOLLOW)) {
      // Everything in the trash is deleted, so never follow a link to a directory elsewhere.
      logger.atWarning().log(
          "Repository cache garbage collection skipped, %s isn't a directory", trashDir);
      return;
    }
    // Frees the space of an interrupted run right away, even if this one is interrupted as well
    // before it is done with the entries.
    deleteTrash(trashDir);
    long now = root.getLastModifiedTimeNanos();
    long ageCutoff = maxAge.isPositive() ? now - maxAge.toNanos() : Long.MIN_VALUE;
    long graceCutoff = now - GRACE_PERIOD.toNanos();

    List<Entry> victims = new ArrayList<>();
    List<Entry> kept = new ArrayList<>();
    List<Entry> candidates = new ArrayList<>();
    long totalSize = 0;
    for (Entry entry : scanEntries(graceCutoff)) {
      if (entry.newestTmp() < graceCutoff
          && (entry.complete() ? entry.lastUse() < ageCutoff : entry.newest() < graceCutoff)) {
        victims.add(entry);
        continue;
      }
      if (entry.complete() && entry.newestTmp() < graceCutoff) {
        candidates.add(entry);
      } else {
        kept.add(entry);
      }
      totalSize += entry.size() - entry.staleTmpSize();
    }
    candidates.sort(comparingLong(Entry::lastUse));
    int evicted = 0;
    if (maxSizeBytes > 0) {
      while (totalSize > maxSizeBytes && evicted < candidates.size()) {
        Entry entry = candidates.get(evicted++);
        victims.add(entry);
        totalSize -= entry.size() - entry.staleTmpSize();
      }
    }
    kept.addAll(candidates.subList(evicted, candidates.size()));

    int inUse = 0;
    for (Entry victim : victims) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path lockPath = DownloadCache.entryLockPath(victim.dir());
      boolean locked =
          withEntryLock(
              lockPath,
              lock -> {
                Entry current = scanEntry(victim.dir(), graceCutoff);
                if (current == null
                    || (isStillVictim(victim, current, graceCutoff)
                        && moveToTrash(victim.dir(), trashDir))) {
                  deleteLockFile(lock, lockPath);
                }
              });
      if (!locked) {
        inUse++;
      }
    }
    for (Entry entry : kept) {
      if (entry.staleTmpSize() == 0) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      // If the entry is in use, its temporary files are deleted by a later run.
      withEntryLock(
          DownloadCache.entryLockPath(entry.dir()),
          lock -> deleteStaleTmpFiles(entry.dir(), graceCutoff));
    }
    if (inUse > 0) {
      logger.atInfo().log(
          "Repository cache garbage collection skipped %d entries that are in use", inUse);
    }
    if (deleteLockFiles) {
      deleteOrphanLockFiles(graceCutoff);
    }
    deleteTrash(trashDir);
  }

  /** Deletes the trash that interrupted runs left, without looking at the entries. */
  void deleteLeftoverTrash() throws IOException, InterruptedException {
    Path trashDir = root.getChild(DownloadCache.TRASH_PATH);
    // Everything in the trash is deleted, so never follow a link to a directory elsewhere.
    if (trashDir.isDirectory(Symlinks.NOFOLLOW)) {
      deleteTrash(trashDir);
    }
  }

  /**
   * Deletes everything in the trash. Nothing uses an entry once it has been renamed into the trash,
   * so this needs no locks.
   */
  private static void deleteTrash(Path trashDir) throws IOException, InterruptedException {
    // Another server collecting garbage at the same time may delete the same trash entries.
    for (Path trashEntry : trashDir.getDirectoryEntries()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try {
        trashEntry.deleteTree();
      } catch (FileNotFoundException e) {
        // Deleted by another server.
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Failed to delete %s", trashEntry);
      }
    }
  }

  /**
   * Deletes the lock files of entries that no longer exist, e.g. left by processes that found their
   * entry removed or failed to store it. Recent ones are kept, since they may be about to be used.
   */
  private void deleteOrphanLockFiles(long graceCutoff) throws IOException, InterruptedException {
    for (KeyType keyType : KeyType.values()) {
      Path keyTypeDir = keyType.getCachePath(root);
      if (!keyTypeDir.isDirectory(Symlinks.NOFOLLOW)) {
        continue;
      }
      for (Dirent dirent : readdirOrLog(keyTypeDir)) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        String name = dirent.getName();
        if (dirent.getType() != Dirent.Type.FILE
            || !name.endsWith(DownloadCache.ENTRY_LOCK_SUFFIX)) {
          continue;
        }
        Path entryDir =
            keyTypeDir.getChild(
                name.substring(0, name.length() - DownloadCache.ENTRY_LOCK_SUFFIX.length()));
        Path lockPath = keyTypeDir.getChild(name);
        FileStatus stat;
        try {
          stat = lockPath.statIfFound(Symlinks.NOFOLLOW);
        } catch (IOException e) {
          logger.atWarning().withCause(e).log("Failed to stat %s", lockPath);
          continue;
        }
        if (stat == null
            || stat.getLastModifiedTimeNanos() >= graceCutoff
            || entryDir.exists(Symlinks.NOFOLLOW)) {
          continue;
        }
        // If the lock is held, a process is about to create the entry.
        withEntryLock(
            lockPath,
            lock -> {
              if (!entryDir.exists(Symlinks.NOFOLLOW)) {
                deleteLockFile(lock, lockPath);
              }
            });
      }
    }
  }

  /** An action on an entry that runs while its lock is held exclusively. */
  private interface LockedAction {
    void run(FileSystemLock lock) throws IOException, InterruptedException;
  }

  /**
   * Runs an action while holding the lock of an entry exclusively. Errors other than an interrupt
   * or a failure to lock an open lock file are logged, so that one entry that can't be collected,
   * e.g. one whose lock file was created by another user in a cache shared by several users or a
   * directory, doesn't stop the collection of the others.
   *
   * @return false if the lock is held by another process, true otherwise
   * @throws IOException if a lock file was opened but couldn't be locked, which suggests that the
   *     filesystem doesn't support locking, so that no entry could ever be collected
   */
  private boolean withEntryLock(Path lockPath, LockedAction action)
      throws IOException, InterruptedException {
    FileSystemLock lock;
    try {
      lock = entryLocker.lock(lockPath);
    } catch (LockAlreadyHeldException e) {
      return false;
    } catch (LockFailedException e) {
      throw new IOException(
          ("Repository cache garbage collection needs a filesystem that supports file locks: %s")
              .formatted(e.getMessage()),
          e);
    } catch (ClosedByInterruptException e) {
      throw asInterruptedException(e);
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to lock %s", lockPath);
      return true;
    }
    try (lock) {
      action.run(lock);
    } catch (ClosedByInterruptException e) {
      throw asInterruptedException(e);
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to garbage collect %s", lockPath);
    }
    return true;
  }

  /** Returns the entries of a directory, or none if it can't be read, e.g. another user's. */
  private static Collection<Dirent> readdirOrLog(Path dir) {
    try {
      return dir.readdir(Symlinks.NOFOLLOW);
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to read %s", dir);
      return ImmutableList.of();
    }
  }

  /** Deletes the lock file of an entry that no longer exists while holding it exclusively. */
  private void deleteLockFile(FileSystemLock lock, Path lockPath) throws InterruptedException {
    if (!deleteLockFiles) {
      return;
    }
    try {
      lock.deleteLockFile();
    } catch (ClosedByInterruptException e) {
      throw asInterruptedException(e);
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to delete %s", lockPath);
    }
  }

  /**
   * Returns the exception to throw for an interrupt that closed a channel, e.g. one that {@link
   * FileSystemLock} couldn't make uninterruptible, instead of treating it as an I/O error.
   */
  private static InterruptedException asInterruptedException(ClosedByInterruptException e) {
    // As usual for a thrown InterruptedException, the interrupt is cleared.
    Thread.interrupted();
    var interrupted = new InterruptedException("interrupted");
    interrupted.initCause(e);
    return interrupted;
  }

  private List<Entry> scanEntries(long graceCutoff) throws IOException, InterruptedException {
    List<Entry> entries = new ArrayList<>();
    for (KeyType keyType : KeyType.values()) {
      Path keyTypeDir = keyType.getCachePath(root);
      if (!keyTypeDir.isDirectory(Symlinks.NOFOLLOW)) {
        continue;
      }
      for (Dirent dirent : readdirOrLog(keyTypeDir)) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        if (dirent.getType() != Dirent.Type.DIRECTORY || !keyType.isValid(dirent.getName())) {
          continue;
        }
        Path dir = keyTypeDir.getChild(dirent.getName());
        Entry entry;
        try {
          entry = scanEntry(dir, graceCutoff);
        } catch (ClosedByInterruptException e) {
          throw asInterruptedException(e);
        } catch (IOException e) {
          // E.g. an entry directory created by another user with a restrictive umask.
          logger.atWarning().withCause(e).log("Failed to scan %s", dir);
          continue;
        }
        if (entry != null) {
          entries.add(entry);
        }
      }
    }
    return entries;
  }

  /** Returns the current state of an entry, or null if it no longer exists. */
  @Nullable
  private static Entry scanEntry(Path dir, long graceCutoff) throws IOException {
    try {
      long size = 0;
      boolean complete = false;
      long lastUse = 0;
      long dirMtime = dir.getLastModifiedTimeNanos(Symlinks.NOFOLLOW);
      long newest = dirMtime;
      long newestTmp = Long.MIN_VALUE;
      long staleTmpSize = 0;
      for (Dirent dirent : dir.readdir(Symlinks.NOFOLLOW)) {
        FileStatus stat = dir.getChild(dirent.getName()).statIfFound(Symlinks.NOFOLLOW);
        if (stat == null) {
          continue;
        }
        long mtime = stat.getLastModifiedTimeNanos();
        size += stat.getSize();
        newest = Math.max(newest, mtime);
        if (dirent.getName().equals(DownloadCache.DEFAULT_CACHE_FILENAME)) {
          complete = true;
          lastUse = mtime;
        } else if (dirent.getName().startsWith(DownloadCache.TMP_PREFIX)) {
          long tmpLastWrite = tmpFileLastWrite(mtime, dirMtime);
          newestTmp = Math.max(newestTmp, tmpLastWrite);
          if (tmpLastWrite < graceCutoff) {
            staleTmpSize += stat.getSize();
          }
        }
      }
      return new Entry(dir, size, complete, lastUse, newest, newestTmp, staleTmpSize);
    } catch (FileNotFoundException e) {
      return null;
    }
  }

  /**
   * Returns whether an entry that was chosen for removal when it was scanned still qualifies, i.e.,
   * it hasn't been completed, used or written to since.
   */
  private static boolean isStillVictim(Entry scanned, Entry current, long graceCutoff) {
    if (current.newestTmp() >= graceCutoff) {
      return false;
    }
    if (!current.complete()) {
      return current.newest() < graceCutoff;
    }
    return scanned.complete() && current.lastUse() <= scanned.lastUse();
  }

  private static boolean moveToTrash(Path dir, Path trashDir) {
    try {
      dir.renameTo(trashDir.getChild(UUID.randomUUID().toString()));
      return true;
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to garbage collect %s", dir);
      return false;
    }
  }

  /** Returns the time a temporary file was last written to, as far as it can be told. */
  private static long tmpFileLastWrite(long mtime, long dirMtime) {
    return Math.max(mtime, dirMtime);
  }

  private static void deleteStaleTmpFiles(Path dir, long graceCutoff) {
    try {
      long dirMtime = dir.getLastModifiedTimeNanos(Symlinks.NOFOLLOW);
      for (Path child : dir.getDirectoryEntries()) {
        if (child.getBaseName().startsWith(DownloadCache.TMP_PREFIX)
            && tmpFileLastWrite(child.getLastModifiedTimeNanos(Symlinks.NOFOLLOW), dirMtime)
                < graceCutoff) {
          child.delete();
        }
      }
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Failed to delete temporary files in %s", dir);
    }
  }
}
