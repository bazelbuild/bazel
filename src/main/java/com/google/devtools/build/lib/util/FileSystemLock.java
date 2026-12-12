// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.util;

import com.google.common.annotations.VisibleForTesting;
import com.google.devtools.build.lib.concurrent.ThreadSafety;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.FileLockInterruptionException;
import java.nio.file.AccessDeniedException;
import java.nio.file.FileSystemException;
import java.nio.file.StandardOpenOption;

/**
 * Manages shared or exclusive access to the filesystem by concurrent processes through a lock file.
 */
public final class FileSystemLock implements AutoCloseable {
  private final Path path;
  private final FileChannel channel;
  private final FileLock lock;

  /**
   * The exception thrown when a lock cannot be acquired because it is already exclusively held by
   * another process.
   */
  public static class LockAlreadyHeldException extends IOException {
    LockAlreadyHeldException(LockMode mode, Path path) {
      super("failed to acquire %s filesystem lock on %s".formatted(mode, path));
    }
  }

  /**
   * The exception thrown when a lock file could be opened but not locked, e.g. because its
   * filesystem doesn't support locking.
   */
  public static class LockFailedException extends IOException {
    public LockFailedException(LockMode mode, Path path, IOException cause) {
      super(
          "failed to acquire %s filesystem lock on %s: %s"
              .formatted(mode, path, cause.getMessage()),
          cause);
    }
  }

  /** The mode of a lock. */
  public enum LockMode {
    SHARED,
    EXCLUSIVE;

    @Override
    public String toString() {
      return switch (this) {
        case SHARED -> "shared";
        case EXCLUSIVE -> "exclusive";
      };
    }
  }

  private FileSystemLock(Path path, FileChannel channel, FileLock lock) {
    this.path = path;
    this.channel = channel;
    this.lock = lock;
  }

  private static FileChannel prepareChannel(Path path, LockMode mode) throws IOException {
    path.getParentDirectory().createDirectoryAndParents();
    // Correctly handle non-ASCII paths by converting from the internal string encoding.
    java.nio.file.Path nioPath =
        java.nio.file.Path.of(StringEncoding.internalToPlatform(path.getPathString()));
    try {
      try {
        return FileChannel.open(
            nioPath, StandardOpenOption.READ, StandardOpenOption.WRITE, StandardOpenOption.CREATE);
      } catch (AccessDeniedException e) {
        if (mode != LockMode.SHARED) {
          throw e;
        }
        // A shared lock only needs read access, e.g. to a lock file that another user created in a
        // cache shared by several users.
        try {
          return FileChannel.open(nioPath, StandardOpenOption.READ);
        } catch (IOException readOnlyException) {
          e.addSuppressed(readOnlyException);
          throw e;
        }
      }
    } catch (FileSystemException e) {
      throw new IOException(StringEncoding.platformToInternal(e.getMessage()), e);
    }
  }

  /**
   * Tries to acquires a lock on the given path with the given mode. Throws an exception if the lock
   * is already held by another process.
   *
   * <p>This method must not be called concurrently from multiple threads with the same path.
   *
   * @throws LockAlreadyHeldException if the lock is already exclusively held by another process
   * @throws LockFailedException if the lock file was opened but couldn't be locked
   * @throws IOException if another error occurred, e.g. while opening the lock file
   */
  @ThreadSafety.ThreadHostile
  public static FileSystemLock tryGet(Path path, LockMode mode) throws IOException {
    FileChannel channel = prepareChannel(path, mode);
    // Nothing on it blocks, so it doesn't need to be interruptible. An interrupt would close the
    // channel and with it the lock, e.g. between deleting and marking the file in deleteLockFile.
    FileChannels.setUninterruptible(channel);
    FileLock lock;
    try {
      try {
        lock = channel.tryLock(0, Long.MAX_VALUE, mode == LockMode.SHARED);
      } catch (IOException e) {
        throw new LockFailedException(mode, path, e);
      }
      if (lock == null) {
        throw new LockAlreadyHeldException(mode, path);
      }
    } catch (IOException e) {
      closeAfterFailure(channel, e);
      throw e;
    }
    return new FileSystemLock(path, channel, lock);
  }

  /**
   * Acquires a lock on the given path with the given mode. Blocks until the lock is acquired.
   *
   * <p>This method must not be called concurrently from multiple threads with the same path.
   */
  @ThreadSafety.ThreadHostile
  public static FileSystemLock get(Path path, LockMode mode)
      throws IOException, InterruptedException {
    FileChannel channel = prepareChannel(path, mode);
    FileLock lock;
    try {
      lock = channel.lock(0, Long.MAX_VALUE, mode == LockMode.SHARED);
    } catch (FileLockInterruptionException e) {
      Thread.interrupted(); // clear interrupt bit
      channel.close();
      throw new InterruptedException();
    } catch (IOException e) {
      closeAfterFailure(channel, e);
      throw e;
    }
    return new FileSystemLock(path, channel, lock);
  }

  /**
   * Closes a channel on which no lock was acquired.
   *
   * <p>The channel must not be left to be closed by the garbage collector: On POSIX systems,
   * closing any file descriptor of a file releases all locks the process holds on it, which would
   * include locks acquired in the meantime through other channels.
   */
  private static void closeAfterFailure(FileChannel channel, IOException e) {
    try {
      channel.close();
    } catch (IOException closeException) {
      e.addSuppressed(closeException);
    }
  }

  /**
   * Deletes the lock file while this lock is held exclusively, and marks the deleted file so that
   * {@link #isLockFileDeleted} returns true for a lock acquired on it later.
   *
   * <p>A process that opened the lock file before it was deleted can still lock it afterwards, but
   * such a lock excludes nobody who opens the path later. Callers that delete lock files this way
   * must check {@link #isLockFileDeleted} after acquiring a lock on them. This only works for lock
   * files that are otherwise empty, and only on filesystems that free the path of a file when it is
   * deleted while open, which Windows doesn't. The lock must have been acquired with {@link
   * #tryGet}, so that an interrupt can't close it between deleting and marking the file.
   */
  public void deleteLockFile() throws IOException {
    path.delete();
    // Marked after it is deleted, so that a marked file is never found at the path, even if this
    // process dies in between. Other processes can only lock the file once this lock is released.
    channel.write(ByteBuffer.wrap(new byte[] {1}), 0);
  }

  /** Returns whether the locked file was deleted with {@link #deleteLockFile}. */
  public boolean isLockFileDeleted() throws IOException {
    return channel.size() > 0;
  }

  @VisibleForTesting
  boolean isShared() {
    return lock.isShared();
  }

  @VisibleForTesting
  boolean isExclusive() {
    return !isShared();
  }

  /** Releases access to the lock file. */
  @Override
  public void close() throws IOException {
    try {
      lock.release();
    } finally {
      channel.close();
    }
  }
}
