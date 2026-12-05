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
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.FileLockInterruptionException;
import java.nio.file.FileSystemException;
import java.nio.file.StandardOpenOption;

/**
 * Manages shared or exclusive access to the filesystem by concurrent processes through a lock file.
 */
public final class FileSystemLock implements AutoCloseable {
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

  private FileSystemLock(FileChannel channel, FileLock lock) {
    this.channel = channel;
    this.lock = lock;
  }

  private static FileChannel prepareChannel(Path path) throws IOException {
    path.getParentDirectory().createDirectoryAndParents();
    return openChannel(
        path, StandardOpenOption.READ, StandardOpenOption.WRITE, StandardOpenOption.CREATE);
  }

  private static FileChannel openChannel(Path path, StandardOpenOption... options)
      throws IOException {
    try {
      return FileChannel.open(
          // Correctly handle non-ASCII paths by converting from the internal string encoding.
          java.nio.file.Path.of(StringEncoding.internalToPlatform(path.getPathString())), options);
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
   * @throws IOException if another error occurred
   */
  @ThreadSafety.ThreadHostile
  public static FileSystemLock tryGet(Path path, LockMode mode) throws IOException {
    FileChannel channel = prepareChannel(path);
    FileLock lock;
    try {
      lock = channel.tryLock(0, Long.MAX_VALUE, mode == LockMode.SHARED);
      if (lock == null) {
        throw new LockAlreadyHeldException(mode, path);
      }
    } catch (IOException e) {
      closeAfterFailure(channel, e);
      throw e;
    }
    return new FileSystemLock(channel, lock);
  }

  /**
   * Acquires a lock on the given path with the given mode. Blocks until the lock is acquired.
   *
   * <p>This method must not be called concurrently from multiple threads with the same path.
   */
  @ThreadSafety.ThreadHostile
  public static FileSystemLock get(Path path, LockMode mode)
      throws IOException, InterruptedException {
    return lock(prepareChannel(path), mode);
  }

  /**
   * Acquires a shared lock on an existing file without opening it for writing, which allows locking
   * a file on a read-only filesystem. Blocks until the lock is acquired.
   *
   * <p>This method must not be called concurrently from multiple threads with the same path.
   */
  @ThreadSafety.ThreadHostile
  public static FileSystemLock getSharedReadOnly(Path path)
      throws IOException, InterruptedException {
    return lock(openChannel(path, StandardOpenOption.READ), LockMode.SHARED);
  }

  private static FileSystemLock lock(FileChannel channel, LockMode mode)
      throws IOException, InterruptedException {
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
    return new FileSystemLock(channel, lock);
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
