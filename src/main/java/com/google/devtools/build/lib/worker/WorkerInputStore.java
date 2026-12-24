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
 * One copy of each input file, which the sandboxes of all workers have hard links to.
 *
 * <p>This is for file systems that emulate a symlink to a file with a copy (Windows without {@code
 * --windows_enable_symlinks}). Each worker has its own sandbox, so without this, copies of large
 * tools can keep the disk busy for minutes.
 *
 * <p>The sandboxes don't have hard links to the original files, since a tool that edits its input
 * would change the original. Nothing repairs a file of the user or in the repo contents cache.
 *
 * <p>This class is thread-safe.
 */
final class WorkerInputStore {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  /**
   * The permissions of all files, whatever those of the originals are, since inputs with the same
   * contents share a file. As for the outputs of actions, they are read-only and executable.
   */
  private static final int PERMISSIONS = OutputPermissions.READONLY.getPermissionsMode();

  /**
   * How many bytes of files without links to keep during a command, since a later request often
   * needs the same tools again.
   */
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
   * describes, which are copied from {@code source} if they aren't in the store yet.
   *
   * @return the file that {@code link} leads to, to be passed to {@link #release} by the caller, or
   *     null if there is no link, because {@code source} is empty, isn't such a file or can't be
   *     linked
   */
  @Nullable
  StoredFile createLink(Path link, Path source, @Nullable FileArtifactValue metadata)
      throws IOException {
    byte[] digest = metadata == null ? null : metadata.getDigest();
    // A link to an empty file saves nothing, but all empty inputs would share one file and its
    // limited number of links.
    if (digest == null || digest.length == 0 || metadata.getSize() == 0) {
      return null;
    }
    HashCode key = HashCode.fromBytes(digest);
    Lock lock = locks.get(key);
    lock.lock();
    try {
      StoredFile file = files.get(key);
      FileStatus stat = file == null ? null : file.path.statIfFound(Symlinks.NOFOLLOW);
      if (file != null && !file.isUnmodified(stat)) {
        remove(file);
        file = null;
      }
      if (file == null) {
        file = copy(source, key);
        if (file == null) {
          return null;
        }
        files.put(key, file);
        unusedBytes.addAndGet(file.size());
      } else if ((stat.getPermissions() & 0200) != 0) {
        // A tool made all links writable through its own.
        file.path.chmod(PERMISSIONS);
      }
      try {
        file.path.createHardLink(link);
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
   * Must be called once for each link that isn't needed anymore.
   *
   * <p>Deletes all files without links if they take up too much space.
   */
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
      StoredFile file = new StoredFile(path, key, FileVersion.of(path.stat()));
      stored = true;
      return file;
    } finally {
      if (!stored) {
        path.delete();
      }
    }
  }

  /**
   * Deletes what an earlier server left in {@link #dir}, before this store has any files there.
   *
   * <p>A server doesn't delete the files that its workers use until it exits. Another store of this
   * server, whose workers have ended, can have left files here too.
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

    private StoredFile(Path path, HashCode key, FileVersion version) {
      this.path = path;
      this.key = key;
      this.version = version;
    }

    private long size() {
      return version.size();
    }

    FileVersion version() {
      return version;
    }

    /** Returns whether the file was changed through one of its links. */
    boolean wasModified() throws IOException {
      return !isUnmodifiedLink(path);
    }

    /** Returns whether {@code link}, which was created for this file, still leads to it. */
    boolean isUnmodifiedLink(Path link) throws IOException {
      return isUnmodified(link.statIfFound(Symlinks.NOFOLLOW));
    }

    private boolean isUnmodified(@Nullable FileStatus stat) throws IOException {
      return stat != null && stat.isFile() && version.equals(FileVersion.of(stat));
    }

    boolean hasContents(@Nullable FileArtifactValue metadata) {
      return metadata != null && Arrays.equals(metadata.getDigest(), key.asBytes());
    }
  }

  /**
   * What an edit of a file changes, unlike the creation or deletion of a hard link to it. The node
   * ID is always the same on Windows.
   */
  record FileVersion(long nodeId, long size, long lastModifiedTimeNanos) {
    static FileVersion of(FileStatus stat) throws IOException {
      return new FileVersion(stat.getNodeId(), stat.getSize(), stat.getLastModifiedTimeNanos());
    }
  }
}
