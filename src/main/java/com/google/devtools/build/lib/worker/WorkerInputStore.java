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

import com.google.common.annotations.VisibleForTesting;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.common.util.concurrent.Striped;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.EditTimestamp;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.util.Arrays;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Lock;
import javax.annotation.Nullable;

/**
 * One copy of each input file, which the sandboxes of all workers have hard links to. Used where a
 * symlink to a file is emulated with a copy (Windows without {@code --windows_enable_symlinks}).
 *
 * <p>Sandboxes never link to the original file, since a tool could edit it. Thread-safe.
 */
final class WorkerInputStore {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /** The same for all files, since inputs with the same contents share one. */
  private static final int PERMISSIONS = OutputPermissions.READONLY.getPermissionsMode();

  /** Files without links are kept during a command, since later requests often need them again. */
  private static final long MAX_UNUSED_BYTES = 4L << 30;

  private static final AtomicBoolean warnedAboutCopies = new AtomicBoolean(false);

  private final Path dir;
  private final ConcurrentMap<HashCode, StoredFile> files = new ConcurrentHashMap<>();

  /** Held for a digest while its entry in {@link #files} is used or changed. */
  private final Striped<Lock> locks = Striped.lock(64);

  /** The total size of those {@link #files} that have no links. */
  private final AtomicLong unusedBytes = new AtomicLong();

  private final long maxUnusedBytes;

  /** Gives each file its own name, so that a file in the store is never replaced. */
  private final AtomicLong nextFile = new AtomicLong();

  private boolean deletedLeftovers = false;

  /**
   * @param dir a directory that only this class uses, in the file system of the sandboxes
   */
  WorkerInputStore(Path dir) {
    this(dir, MAX_UNUSED_BYTES);
  }

  @VisibleForTesting
  WorkerInputStore(Path dir, long maxUnusedBytes) {
    this.dir = dir;
    this.maxUnusedBytes = maxUnusedBytes;
  }

  /**
   * Creates {@code link} as a hard link to a file with the contents that {@code metadata}
   * describes, copied from {@code source} if needed.
   *
   * @return the linked file, which the caller must {@link #release}, or null if it wasn't linked
   */
  @Nullable
  StoredFile createLink(
      Path link, Path source, @Nullable FileArtifactValue metadata, EditTimestamp timestamp)
      throws IOException {
    byte[] digest = metadata == null ? null : metadata.getDigest();
    // All empty inputs would use up the links of one file and save nothing.
    if (digest == null || digest.length == 0 || metadata.getSize() == 0) {
      return null;
    }
    HashCode key = HashCode.fromBytes(digest);
    Lock lock = locks.get(key);
    lock.lock();
    try {
      StoredFile file = files.get(key);
      if (file != null) {
        boolean unmodified;
        try {
          unmodified = file.hasRightContents(file.path, timestamp);
        } catch (IOException e) {
          // Another worker couldn't read a link to it either.
          return null;
        }
        if (!unmodified) {
          remove(file);
          file = null;
        }
      }
      if (file == null) {
        file = copy(source, key);
        if (file == null) {
          return null;
        }
        files.put(key, file);
        unusedBytes.addAndGet(file.size());
      }
      try {
        file.createLink(link, timestamp);
      } catch (IOException e) {
        // NTFS allows 1024 links per file.
        if (warnedAboutCopies.compareAndSet(false, true)) {
          logger.atWarning().withCause(e).log(
              "Staging files in the sandbox of a worker (e.g. %s as %s) had to be done with a file"
                  + " copy instead of a hard link, which is detrimental to performance",
              source, link);
        }
        if (file.links == 0) {
          // On a volume without hard links, no release() would ever delete it.
          remove(file);
        }
        return null;
      }
      if (file.links++ == 0) {
        unusedBytes.addAndGet(-file.size());
      }
      return file;
    } finally {
      lock.unlock();
    }
  }

  /**
   * Deletes {@code link} and releases {@code file}.
   *
   * @return false if the caller has to delete whatever is there and call {@link #release}
   */
  boolean deleteLink(StoredFile file, Path link, EditTimestamp timestamp) {
    Lock lock = locks.get(file.key);
    lock.lock();
    try {
      if (!file.deleteLink(link, timestamp)) {
        return false;
      }
    } catch (IOException e) {
      return false;
    } finally {
      lock.unlock();
    }
    release(file);
    return true;
  }

  /** Must be called once for each deleted link, unless {@link #deleteLink} deleted it. */
  void release(StoredFile file) {
    Lock lock = locks.get(file.key);
    lock.lock();
    try {
      // A modified file isn't in the store anymore.
      if (--file.links == 0 && files.get(file.key) == file) {
        unusedBytes.addAndGet(file.size());
      }
    } finally {
      lock.unlock();
    }
    if (unusedBytes.get() > maxUnusedBytes) {
      deleteUnusedFiles();
    }
  }

  /** Returns null if {@code source} isn't a file with the digest {@code key}. */
  @Nullable
  private StoredFile copy(Path source, HashCode key) throws IOException {
    FileStatus stat = source.statIfFound();
    if (stat == null || !stat.isFile()) {
      return null;
    }
    dir.createDirectoryAndParents();
    deleteLeftovers();
    Path path;
    do {
      path = dir.getChild(Long.toString(nextFile.getAndIncrement()));
      // On Windows, a leftover stays if a process still has it open.
    } while (path.exists(Symlinks.NOFOLLOW));
    boolean stored = false;
    try {
      FileSystemUtils.copyFile(source, path);
      if (!Arrays.equals(path.getDigest(), key.asBytes())) {
        return null;
      }
      path.chmod(PERMISSIONS);
      StoredFile file = new StoredFile(path, key, path.stat());
      stored = true;
      return file;
    } finally {
      if (!stored) {
        path.delete();
      }
    }
  }

  /**
   * Deletes what an earlier server, or a store whose workers have ended, left in {@link #dir}. Must
   * run before this store has any files there.
   */
  private synchronized void deleteLeftovers() throws IOException {
    if (deletedLeftovers) {
      return;
    }
    for (Path leftover : dir.getDirectoryEntries()) {
      delete(leftover);
    }
    deletedLeftovers = true;
  }

  private static void delete(Path file) {
    try {
      file.delete();
    } catch (IOException e) {
      // On Windows, a process may have it open. The next server deletes it.
      logger.atWarning().withCause(e).log("Could not delete a worker input");
    }
  }

  /** Deletes the files that no sandbox has a link to. */
  void deleteUnusedFiles() {
    for (HashCode key : files.keySet()) {
      Lock lock = locks.get(key);
      lock.lock();
      try {
        StoredFile file = files.get(key);
        if (file != null && file.links == 0) {
          remove(file);
        }
      } finally {
        lock.unlock();
      }
    }
  }

  /** Removes {@code file} from the store. The caller holds the lock for its digest. */
  private void remove(StoredFile file) {
    files.remove(file.key);
    if (file.links == 0) {
      unusedBytes.addAndGet(-file.size());
    }
    delete(file.path);
  }

  /** A file in the store. */
  static final class StoredFile {
    private final Path path;
    private final HashCode key;
    private final FileVersion version;

    /** Guarded by the lock for {@link #key}. */
    private int links = 0;

    /** The change time with which the contents are known to be right, if any. */
    @Nullable private Long checkedChangeTime;

    /** The file must have the right contents and no links yet. */
    private StoredFile(Path path, HashCode key, FileStatus stat) throws IOException {
      this.path = path;
      this.key = key;
      this.version = FileVersion.of(stat);
      this.checkedChangeTime = stat.getLastChangeTimeNanos();
    }

    private long size() {
      return version.size();
    }

    FileVersion version() {
      return version;
    }

    /** Returns whether the file was changed through one of its links. */
    boolean wasModified(EditTimestamp timestamp) throws IOException {
      return !isUnmodifiedLink(path, timestamp);
    }

    /**
     * Returns whether {@code link}, which was created for this file, still leads to it. Its size
     * and modification time have to be enough while a tool has the file open exclusively.
     */
    boolean isUnmodifiedLink(Path link, EditTimestamp timestamp) throws IOException {
      try {
        return hasRightContents(link, timestamp);
      } catch (IOException e) {
        // Another worker may have found an edit and deleted the file in the store.
        return hasVersion(link.statIfFound(Symlinks.NOFOLLOW));
      }
    }

    private boolean hasVersion(@Nullable FileStatus stat) throws IOException {
      return stat != null && stat.isFile() && version.equals(FileVersion.of(stat));
    }

    private boolean isChecked(@Nullable FileStatus stat) throws IOException {
      return hasVersion(stat)
          && checkedChangeTime != null
          && checkedChangeTime == stat.getLastChangeTimeNanos();
    }

    /** Reads the file again if only its change time differs, which few edits can keep. */
    private synchronized boolean hasRightContents(Path link, EditTimestamp timestamp)
        throws IOException {
      FileStatus stat = link.statIfFound(Symlinks.NOFOLLOW);
      if (!hasVersion(stat)) {
        return false;
      }
      long changeTime = stat.getLastChangeTimeNanos();
      if (checkedChangeTime != null && checkedChangeTime == changeTime) {
        return true;
      }
      boolean remember = timestamp.isAfter(changeTime);
      if (!Arrays.equals(link.getDigest(), key.asBytes())) {
        return false;
      }
      if (remember) {
        checkedChangeTime = changeTime;
      }
      return true;
    }

    /**
     * Returns whether later edits change the modification time, unless they set it back. One in the
     * clock tick of the last edit may not, and Windows guarantees it only once the file is closed.
     */
    private boolean editsChangeVersion(EditTimestamp timestamp) throws IOException {
      return timestamp.isAfter(version.lastModifiedTimeNanos());
    }

    private synchronized void createLink(Path link, EditTimestamp timestamp) throws IOException {
      boolean isUnedited = editsChangeVersion(timestamp);
      FileStatus stat = path.stat();
      isUnedited &= isChecked(stat);
      if ((stat.getPermissions() & 0200) != 0) {
        // A tool made all links writable through its own.
        path.chmod(PERMISSIONS);
      }
      path.createHardLink(link);
      checkedChangeTime = isUnedited ? changeTimeAfterOwnChange() : null;
    }

    private synchronized boolean deleteLink(Path link, EditTimestamp timestamp)
        throws IOException {
      if (!editsChangeVersion(timestamp)
          || !isChecked(link.statIfFound(Symlinks.NOFOLLOW))
          || !link.delete()) {
        return false;
      }
      checkedChangeTime = changeTimeAfterOwnChange();
      return true;
    }

    /**
     * Returns the change time after this class created or deleted a link, which saves reading the
     * file again. Only the size and modification time show edits since the check before that.
     */
    @Nullable
    private Long changeTimeAfterOwnChange() {
      try {
        FileStatus stat = path.statIfFound(Symlinks.NOFOLLOW);
        return hasVersion(stat) ? stat.getLastChangeTimeNanos() : null;
      } catch (IOException e) {
        // The next check reads the file.
        return null;
      }
    }

    boolean hasContents(@Nullable FileArtifactValue metadata) {
      return metadata != null && Arrays.equals(metadata.getDigest(), key.asBytes());
    }
  }

  /**
   * What most edits of a file change, unlike the creation or deletion of a hard link to it. The
   * node ID is always the same on Windows.
   */
  record FileVersion(long nodeId, long size, long lastModifiedTimeNanos) {
    static FileVersion of(FileStatus stat) throws IOException {
      return new FileVersion(stat.getNodeId(), stat.getSize(), stat.getLastModifiedTimeNanos());
    }
  }
}
