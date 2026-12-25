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
package com.google.devtools.build.lib.exec;

import static java.util.concurrent.TimeUnit.MINUTES;

import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.Striped;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.Arrays;
import java.util.Collection;
import java.util.HexFormat;
import java.util.concurrent.locks.Lock;

/**
 * Lets the runfiles trees share one copy of a file on file systems that emulate symlinks to files
 * with copies (Windows without {@code --windows_enable_symlinks}).
 *
 * <p>The copies are in a directory of their own, and the entries of the trees are hard links to
 * them. They are never hard links to the original file, for two reasons:
 *
 * <ul>
 *   <li>A program that writes to a runfile would change a source file, an external repository or an
 *       action output.
 *   <li>Creating a hard link changes the ChangeTime of the file, by which Bazel notices that a file
 *       may have been modified, so the next build would check all these files again.
 * </ul>
 *
 * <p>The name of a copy consists of the digest and the modification time of the original, which an
 * emulated symlink has in common with its target. So there is nothing to keep track of: a copy is
 * right for an original if its name is, no matter which tree or server needed it first. As a
 * program may still write to a copy through one of the trees, its digest is checked before each
 * use. {@link DigestUtils} caches it, so that this only reads files that may have changed.
 *
 * <p>The copies are read-only, so that a program can't change the runfiles of others by accident.
 *
 * <p>A copy that no tree uses any longer is deleted by {@link #deleteUnusedCopies}.
 *
 * <p>This class is thread-safe, but there must only be one instance per directory at a time.
 */
public final class SharedRunfilesCopies {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final int PERMISSIONS = OutputPermissions.READONLY.getPermissionsMode();

  private final Path directory;

  /** Held for a digest and modification time, so that concurrent trees wait for the copy. */
  private final Striped<Lock> locks = Striped.lock(64);

  /**
   * @param directory where the copies are, on the same volume as the runfiles trees. Must not
   *     contain anything else.
   */
  public SharedRunfilesCopies(Path directory) {
    // For the same reasons as the runfiles trees, see SymlinkTreeHelper.
    this.directory = directory.forHostFileSystem();
  }

  /**
   * Creates {@code entry}, which must not exist, with the contents of {@code originalPath}.
   *
   * <p>If {@code originalPath} isn't an existing regular file, this is the same as creating a
   * symlink.
   *
   * @param digestCacheKey the key under which {@link DigestUtils} caches the digest of the original
   */
  void create(Path entry, PathFragment originalPath, PathFragment digestCacheKey)
      throws IOException {
    Path original = entry.getFileSystem().getPath(originalPath);
    FileStatus originalStat = original.statIfFound();
    // Links to empty files save nothing.
    if (originalStat == null
        || !originalStat.isFile()
        || originalStat.isSpecialFile()
        || originalStat.getSize() == 0) {
      entry.createSymbolicLink(originalPath);
      return;
    }
    // Some file systems only read the ChangeTime when it is asked for. It has to be older than the
    // digest and the copy, to notice if the original changes meanwhile.
    long changeTime = originalStat.getLastChangeTimeNanos();
    byte[] digest = DigestUtils.manuallyComputeDigest(digestCacheKey, original, originalStat);
    String name =
        HexFormat.of().formatHex(digest) + "-" + originalStat.getLastModifiedTimeNanos();

    Lock lock = locks.get(name);
    lock.lock();
    try {
      // The number of hard links to a file is limited (NTFS allows 1024), so there may be several
      // copies. All but the last one are usually full. A copy that can't be used and can't be
      // replaced either, because a program has it open, is skipped in the same way.
      for (int i = 0; ; i++) {
        Path copy = directory.getChild(name + "-" + i);
        if (isUsable(copy, originalStat, digest)) {
          if (link(copy, entry, digest)) {
            return;
          }
          continue;
        }
        if (!deleteUnusable(copy)) {
          continue;
        }
        if (!copyOriginal(original, originalStat, changeTime, copy)) {
          // The original is being modified, so the digest may not be that of the copy.
          entry.createSymbolicLink(originalPath);
        } else if (!link(copy, entry, digest)) {
          // The file system doesn't support hard links.
          copy.renameTo(entry);
        }
        return;
      }
    } finally {
      lock.unlock();
    }
  }

  /**
   * Returns whether {@code copy} exists and still is a copy of the original. A copy that can't be
   * read isn't usable, since it is unknown what it contains. On Windows, this happens while a
   * program has it open, through any of the trees, without sharing it.
   */
  private static boolean isUsable(Path copy, FileStatus originalStat, byte[] digest)
      throws IOException {
    FileStatus stat = copy.statIfFound(Symlinks.NOFOLLOW);
    if (stat == null
        || !stat.isFile()
        || stat.getSize() != originalStat.getSize()
        || stat.getLastModifiedTimeNanos() != originalStat.getLastModifiedTimeNanos()) {
      return false;
    }
    byte[] copyDigest;
    try {
      copyDigest = DigestUtils.manuallyComputeDigest(copy, stat);
    } catch (IOException e) {
      logger.atInfo().atMostEvery(1, MINUTES).withCause(e).log("Can't read runfile copy %s", copy);
      return false;
    }
    if (!Arrays.equals(copyDigest, digest)) {
      return false;
    }
    if ((stat.getPermissions() & 0200) != 0) {
      // A program made the runfile writable in one of the trees, and thereby in all of them.
      copy.chmod(PERMISSIONS);
    }
    return true;
  }

  /**
   * Deletes {@code copy} if it exists. Trees that have links to it keep the file until they are
   * updated. Returns false if that isn't possible, usually because a program has it open.
   */
  private static boolean deleteUnusable(Path copy) {
    try {
      copy.delete();
      return true;
    } catch (IOException e) {
      logger.atInfo().atMostEvery(1, MINUTES).withCause(e).log(
          "Can't delete runfile copy %s", copy);
      return false;
    }
  }

  /**
   * Creates {@code copy}, which must not exist. Returns false, without a copy, if the original
   * isn't what {@code originalStat} and {@code originalChangeTime} describe anymore.
   */
  private boolean copyOriginal(
      Path original, FileStatus originalStat, long originalChangeTime, Path copy)
      throws IOException {
    directory.createDirectoryAndParents();
    // Renamed when it is complete, as the server may be killed at any time.
    Path incompleteCopy = directory.getChild(copy.getBaseName() + ".tmp");
    incompleteCopy.delete();
    incompleteCopy.createSymbolicLink(original);
    FileStatus newStat = original.statIfFound();
    if (newStat == null
        || newStat.getSize() != originalStat.getSize()
        || newStat.getLastChangeTimeNanos() != originalChangeTime
        || newStat.getNodeId() != originalStat.getNodeId()) {
      incompleteCopy.delete();
      return false;
    }
    incompleteCopy.chmod(PERMISSIONS);
    incompleteCopy.renameTo(copy);
    return true;
  }

  /**
   * Creates {@code entry} as a hard link to {@code copy}, whose digest must be the given one.
   * Returns false if that isn't possible, usually because there are too many links already.
   */
  private static boolean link(Path copy, Path entry, byte[] digest) throws IOException {
    FileStatus oldStat = copy.stat(Symlinks.NOFOLLOW);
    long size = oldStat.getSize();
    long mtime = oldStat.getLastModifiedTimeNanos();
    try {
      copy.createHardLink(entry);
    } catch (IOException e) {
      logger.atInfo().atMostEvery(1, MINUTES).withCause(e).log(
          "Can't link runfile %s to %s", entry, copy);
      return false;
    }
    // The link changed the ChangeTime, but not the contents. Without this, each link would cause
    // the file to be read again.
    FileStatus newStat = copy.stat(Symlinks.NOFOLLOW);
    if (newStat.getSize() == size && newStat.getLastModifiedTimeNanos() == mtime) {
      DigestUtils.cacheDigest(copy, newStat, digest);
    }
    return true;
  }

  /**
   * Deletes the copies that aren't linked from any runfiles tree. Must not be called while runfiles
   * trees are created.
   */
  void deleteUnusedCopies() throws IOException, InterruptedException {
    Collection<Path> copies;
    try {
      copies = directory.getDirectoryEntries();
    } catch (FileNotFoundException e) {
      return;
    }
    for (Path copy : copies) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try {
        if (copy.stat(Symlinks.NOFOLLOW).getHardLinkCount() == 1) {
          copy.delete();
        }
      } catch (IOException e) {
        // Retried after the next build. A virus scanner may have the file open, for example.
        logger.atInfo().withCause(e).log("Can't delete unused runfile copy %s", copy);
      }
    }
  }
}
