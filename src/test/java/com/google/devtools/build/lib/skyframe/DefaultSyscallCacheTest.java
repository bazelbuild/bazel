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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache.DirentTypeWithSkip;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.util.Collection;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link DefaultSyscallCache}. */
@RunWith(JUnit4.class)
public final class DefaultSyscallCacheTest {

  private FileSystem fs;
  private DefaultSyscallCache cache;

  @Before
  public void setUp() {
    fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    cache = DefaultSyscallCache.newBuilder().build();
  }

  @Test
  public void statIfFound_regularFile() throws Exception {
    Path file = fs.getPath("/test/file.txt");
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(file, "hello");

    FileStatus nofollow = cache.statIfFound(file, Symlinks.NOFOLLOW);
    assertThat(nofollow).isNotNull();
    assertThat(nofollow.isFile()).isTrue();
    assertThat(nofollow.isSymbolicLink()).isFalse();

    FileStatus follow = cache.statIfFound(file, Symlinks.FOLLOW);
    assertThat(follow).isNotNull();
    assertThat(follow.isFile()).isTrue();
  }

  @Test
  public void statIfFound_directory() throws Exception {
    Path dir = fs.getPath("/test/dir");
    dir.createDirectoryAndParents();

    FileStatus nofollow = cache.statIfFound(dir, Symlinks.NOFOLLOW);
    assertThat(nofollow).isNotNull();
    assertThat(nofollow.isDirectory()).isTrue();

    FileStatus follow = cache.statIfFound(dir, Symlinks.FOLLOW);
    assertThat(follow).isNotNull();
    assertThat(follow.isDirectory()).isTrue();
  }

  @Test
  public void statIfFound_nonExistentPath() throws Exception {
    Path missing = fs.getPath("/test/missing.txt");
    assertThat(cache.statIfFound(missing, Symlinks.NOFOLLOW)).isNull();
    assertThat(cache.statIfFound(missing, Symlinks.FOLLOW)).isNull();
  }

  @Test
  public void statIfFound_validSymlink() throws Exception {
    Path target = fs.getPath("/test/target.txt");
    target.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(target, "content");

    Path link = fs.getPath("/test/link.txt");
    link.createSymbolicLink(PathFragment.create("target.txt"));

    FileStatus nofollow = cache.statIfFound(link, Symlinks.NOFOLLOW);
    assertThat(nofollow).isNotNull();
    assertThat(nofollow.isSymbolicLink()).isTrue();

    FileStatus follow = cache.statIfFound(link, Symlinks.FOLLOW);
    assertThat(follow).isNotNull();
    assertThat(follow.isSymbolicLink()).isFalse();
    assertThat(follow.isFile()).isTrue();
  }

  @Test
  public void statIfFound_danglingSymlink() throws Exception {
    Path link = fs.getPath("/test/dangling.txt");
    link.getParentDirectory().createDirectoryAndParents();
    link.createSymbolicLink(PathFragment.create("nonexistent.txt"));

    FileStatus nofollow = cache.statIfFound(link, Symlinks.NOFOLLOW);
    assertThat(nofollow).isNotNull();
    assertThat(nofollow.isSymbolicLink()).isTrue();

    FileStatus follow = cache.statIfFound(link, Symlinks.FOLLOW);
    assertThat(follow).isNull();
  }

  @Test
  public void getType_resolvesCorrectly() throws Exception {
    Path dir = fs.getPath("/test/dir");
    dir.createDirectoryAndParents();
    Path file = dir.getChild("sub.txt");
    FileSystemUtils.writeContentAsLatin1(file, "content");

    // Populate readdir cache
    Collection<Dirent> dirents = cache.readdir(dir);
    assertThat(dirents).hasSize(1);

    DirentTypeWithSkip type = cache.getType(file, Symlinks.NOFOLLOW);
    assertThat(type).isNotNull();
    assertThat(type.getType()).isEqualTo(Dirent.Type.FILE);
  }

  @Test
  public void getType_withFollow_cachedEntries() throws Exception {
    Path file = fs.getPath("/test/target.txt");
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(file, "target");

    Path link = fs.getPath("/test/link.txt");
    link.createSymbolicLink(PathFragment.create("target.txt"));

    // 1. Regular file cached in statCache
    assertThat(cache.statIfFound(file, Symlinks.FOLLOW)).isNotNull();
    DirentTypeWithSkip fileType = cache.getType(file, Symlinks.FOLLOW);
    assertThat(fileType).isNotNull();
    assertThat(fileType.getType()).isEqualTo(Dirent.Type.FILE);

    // 2. Symlink with followStatus cached in SymlinkEntry
    assertThat(cache.statIfFound(link, Symlinks.FOLLOW)).isNotNull();
    DirentTypeWithSkip linkTypeFollow = cache.getType(link, Symlinks.FOLLOW);
    assertThat(linkTypeFollow).isNotNull();
    assertThat(linkTypeFollow.getType()).isEqualTo(Dirent.Type.FILE);

    // 3. NO_STATUS cached for missing file
    Path missing = fs.getPath("/test/missing.txt");
    assertThat(cache.statIfFound(missing, Symlinks.FOLLOW)).isNull();
    assertThat(cache.getType(missing, Symlinks.FOLLOW)).isNull();
  }

  @Test
  public void clear_resetsCache() throws Exception {
    Path file = fs.getPath("/test/file.txt");
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(file, "v1");

    FileStatus status1 = cache.statIfFound(file, Symlinks.NOFOLLOW);
    assertThat(status1).isNotNull();

    cache.clear();

    FileStatus status2 = cache.statIfFound(file, Symlinks.NOFOLLOW);
    assertThat(status2).isNotNull();
  }

  @Test
  public void clear_concurrentWithReads_isThreadSafe() throws Exception {
    Path dir = fs.getPath("/test/dir");
    dir.createDirectoryAndParents();
    Path file = dir.getChild("file.txt");
    FileSystemUtils.writeContentAsLatin1(file, "content");

    int iterations = 1_000;
    CountDownLatch start = new CountDownLatch(1);
    try (ExecutorService executor = Executors.newFixedThreadPool(2)) {
      Future<Void> clearer =
          executor.submit(() -> {
            start.await();
            for (int i = 0; i < iterations; i++) {
              cache.clear();
            }
            return null;
          });
      Future<Void> reader =
          executor.submit(() -> {
            start.await();
            for (int i = 0; i < iterations; i++) {
              assertThat(cache.readdir(dir)).hasSize(1);
              assertThat(cache.getType(file, Symlinks.NOFOLLOW)).isEqualTo(DirentTypeWithSkip.FILE);
              assertThat(cache.getType(file, Symlinks.FOLLOW)).isEqualTo(DirentTypeWithSkip.FILE);
              assertThat(cache.statIfFound(file, Symlinks.FOLLOW)).isNotNull();
            }
            return null;
          });
      start.countDown();
      assertThat(clearer.get()).isNull();
      assertThat(reader.get()).isNull();
    }
  }

  @Test
  public void boundedReaddir_doesNotBlockEvictionOnSlowSyscall() throws Exception {
    CountDownLatch enteredSlowReaddir = new CountDownLatch(1);
    CountDownLatch releaseSlowReaddir = new CountDownLatch(1);
    AtomicReference<PathFragment> slowFragmentRef = new AtomicReference<>();

    FileSystem slowFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.equals(slowFragmentRef.get())) {
              enteredSlowReaddir.countDown();
              try {
                if (!releaseSlowReaddir.await(10, SECONDS)) {
                  throw new AssertionError("Timed out waiting to release slow readdir");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted during slow readdir", e);
              }
            }
            return super.readdir(path, followSymlinks);
          }
        };

    Path victimDir = slowFs.getPath("/test/victim");
    victimDir.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(victimDir.getChild("a.txt"), "a");

    Path slowDir = findCollidingPath(slowFs, victimDir, "/test/slow_");
    slowFragmentRef.set(slowDir.asFragment());
    slowDir.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(slowDir.getChild("b.txt"), "b");

    DefaultSyscallCache boundedCache =
        DefaultSyscallCache.newBuilder().setInitialCapacity(16).setMaxReaddirs(2).build();
    assertThat(boundedCache.readdir(victimDir)).hasSize(1);

    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      Future<Collection<Dirent>> slowFuture = executor.submit(() -> boundedCache.readdir(slowDir));
      assertThat(enteredSlowReaddir.await(10, SECONDS)).isTrue();

      // Exceed maxReaddirs=2 and Caffeine's write buffer while slowDir's readdir is blocked in the
      // same hash bin as victimDir, forcing eviction maintenance while slowDir is in flight.
      Future<Void> floodFuture =
          executor.submit(() -> {
            for (int i = 0; i < 256; i++) {
              Path dir = slowFs.getPath("/test/other_" + i);
              dir.createDirectoryAndParents();
              assertThat(boundedCache.readdir(dir)).isEmpty();
            }
            return null;
          });

      floodFuture.get(10, SECONDS);
      releaseSlowReaddir.countDown();
      assertThat(slowFuture.get(10, SECONDS)).hasSize(1);
    } finally {
      releaseSlowReaddir.countDown();
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }
  }

  @Test
  public void boundedStat_doesNotBlockEvictionOnSlowSyscall() throws Exception {
    CountDownLatch enteredSlowStat = new CountDownLatch(1);
    CountDownLatch releaseSlowStat = new CountDownLatch(1);
    AtomicReference<PathFragment> slowFragmentRef = new AtomicReference<>();

    FileSystem slowFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public FileStatus statIfFound(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.equals(slowFragmentRef.get())) {
              enteredSlowStat.countDown();
              try {
                if (!releaseSlowStat.await(10, SECONDS)) {
                  throw new AssertionError("Timed out waiting to release slow stat");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted during slow stat", e);
              }
            }
            return super.statIfFound(path, followSymlinks);
          }
        };

    Path victimFile = slowFs.getPath("/test/victim.txt");
    victimFile.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(victimFile, "victim");

    Path slowFile = findCollidingPath(slowFs, victimFile, "/test/slow_");
    slowFragmentRef.set(slowFile.asFragment());
    FileSystemUtils.writeContentAsLatin1(slowFile, "slow");

    DefaultSyscallCache boundedCache =
        DefaultSyscallCache.newBuilder().setInitialCapacity(16).setMaxStats(2).build();
    assertThat(boundedCache.statIfFound(victimFile, Symlinks.NOFOLLOW)).isNotNull();

    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      Future<FileStatus> slowFuture =
          executor.submit(() -> boundedCache.statIfFound(slowFile, Symlinks.NOFOLLOW));
      assertThat(enteredSlowStat.await(10, SECONDS)).isTrue();

      Future<Void> floodFuture =
          executor.submit(() -> {
            for (int i = 0; i < 256; i++) {
              Path file = slowFs.getPath("/test/other_" + i + ".txt");
              FileSystemUtils.writeContentAsLatin1(file, "x");
              assertThat(boundedCache.statIfFound(file, Symlinks.NOFOLLOW)).isNotNull();
            }
            return null;
          });

      floodFuture.get(10, SECONDS);
      releaseSlowStat.countDown();
      assertThat(slowFuture.get(10, SECONDS)).isNotNull();
    } finally {
      releaseSlowStat.countDown();
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }
  }

  @Test
  public void concurrentLookups_deduplicateInFlightSyscall() throws Exception {
    for (boolean bounded : new boolean[] {false, true}) {
      AtomicInteger statCalls = new AtomicInteger();
      AtomicInteger readdirCalls = new AtomicInteger();
      CountDownLatch enteredStat = new CountDownLatch(1);
      CountDownLatch releaseStat = new CountDownLatch(1);
      CountDownLatch enteredReaddir = new CountDownLatch(1);
      CountDownLatch releaseReaddir = new CountDownLatch(1);

      FileSystem countingFs =
          new InMemoryFileSystem(DigestHashFunction.SHA256) {
            @Override
            public FileStatus statIfFound(PathFragment path, boolean followSymlinks)
                throws IOException {
              if (path.getPathString().equals("/test/file.txt")) {
                statCalls.incrementAndGet();
                enteredStat.countDown();
                try {
                  if (!releaseStat.await(10, SECONDS)) {
                    throw new AssertionError("Timed out waiting for stat");
                  }
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                  throw new IOException(e);
                }
              }
              return super.statIfFound(path, followSymlinks);
            }

            @Override
            public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
                throws IOException {
              if (path.getPathString().equals("/test")) {
                readdirCalls.incrementAndGet();
                enteredReaddir.countDown();
                try {
                  if (!releaseReaddir.await(10, SECONDS)) {
                    throw new AssertionError("Timed out waiting for readdir");
                  }
                } catch (InterruptedException e) {
                  Thread.currentThread().interrupt();
                  throw new IOException(e);
                }
              }
              return super.readdir(path, followSymlinks);
            }
          };

      Path dir = countingFs.getPath("/test");
      dir.createDirectoryAndParents();
      Path file = dir.getChild("file.txt");
      FileSystemUtils.writeContentAsLatin1(file, "hello");

      DefaultSyscallCache.Builder builder = DefaultSyscallCache.newBuilder();
      if (bounded) {
        builder.setMaxStats(100).setMaxReaddirs(100);
      }
      DefaultSyscallCache testCache = builder.build();

      ExecutorService executor = Executors.newSingleThreadExecutor();
      try {
        Future<FileStatus> s1 =
            executor.submit(() -> testCache.statIfFound(file, Symlinks.NOFOLLOW));
        assertThat(enteredStat.await(10, SECONDS)).isTrue();
        FutureTask<FileStatus> s2Task =
            new FutureTask<>(() -> testCache.statIfFound(file, Symlinks.NOFOLLOW));
        Thread s2Thread = new Thread(s2Task, "stat-waiter");
        s2Thread.start();
        try {
          awaitWaiting(s2Thread);
        } finally {
          releaseStat.countDown();
        }
        assertThat(s1.get(10, SECONDS)).isNotNull();
        assertThat(s2Task.get(10, SECONDS)).isSameInstanceAs(s1.get(10, SECONDS));
        s2Thread.join(10_000);
        assertThat(s2Thread.isAlive()).isFalse();
        assertThat(statCalls.get()).isEqualTo(1);

        Future<Collection<Dirent>> r1 = executor.submit(() -> testCache.readdir(dir));
        assertThat(enteredReaddir.await(10, SECONDS)).isTrue();
        FutureTask<Collection<Dirent>> r2Task = new FutureTask<>(() -> testCache.readdir(dir));
        Thread r2Thread = new Thread(r2Task, "readdir-waiter");
        r2Thread.start();
        try {
          awaitWaiting(r2Thread);
        } finally {
          releaseReaddir.countDown();
        }
        assertThat(r1.get(10, SECONDS)).hasSize(1);
        assertThat(r2Task.get(10, SECONDS)).isSameInstanceAs(r1.get(10, SECONDS));
        r2Thread.join(10_000);
        assertThat(r2Thread.isAlive()).isFalse();
        assertThat(readdirCalls.get()).isEqualTo(1);
      } finally {
        releaseStat.countDown();
        releaseReaddir.countDown();
        executor.shutdownNow();
        assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
      }
    }
  }

  @Test
  public void getType_doesNotBlockOnInFlightParentReaddir() throws Exception {
    CountDownLatch enteredReaddir = new CountDownLatch(1);
    CountDownLatch releaseReaddir = new CountDownLatch(1);

    FileSystem slowFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getPathString().equals("/test/dir")) {
              enteredReaddir.countDown();
              try {
                if (!releaseReaddir.await(10, SECONDS)) {
                  throw new AssertionError("Timed out waiting for readdir");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException(e);
              }
            }
            return super.readdir(path, followSymlinks);
          }
        };

    Path dir = slowFs.getPath("/test/dir");
    dir.createDirectoryAndParents();
    Path file = dir.getChild("file.txt");
    FileSystemUtils.writeContentAsLatin1(file, "content");

    DefaultSyscallCache testCache = DefaultSyscallCache.newBuilder().setMaxReaddirs(100).build();
    ExecutorService executor = Executors.newSingleThreadExecutor();
    try {
      Future<Collection<Dirent>> readdirFuture = executor.submit(() -> testCache.readdir(dir));
      assertThat(enteredReaddir.await(10, SECONDS)).isTrue();

      DirentTypeWithSkip type = testCache.getType(file, Symlinks.NOFOLLOW);
      assertThat(type).isNotNull();
      assertThat(type.getType()).isEqualTo(Dirent.Type.FILE);

      releaseReaddir.countDown();
      assertThat(readdirFuture.get(10, SECONDS)).hasSize(1);
    } finally {
      releaseReaddir.countDown();
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }
  }

  @Test
  public void uncheckedException_cleansUpPlaceholderAndAllowsRetry() throws Exception {
    AtomicBoolean shouldThrow = new AtomicBoolean(true);
    AtomicInteger statCalls = new AtomicInteger();
    CountDownLatch enteredStat = new CountDownLatch(1);
    CountDownLatch releaseStat = new CountDownLatch(1);

    FileSystem failingFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public FileStatus statIfFound(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getPathString().equals("/test/file.txt") && shouldThrow.get()) {
              statCalls.incrementAndGet();
              enteredStat.countDown();
              try {
                if (!releaseStat.await(10, SECONDS)) {
                  throw new AssertionError("Timed out waiting for stat");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException(e);
              }
              throw new IllegalStateException("boom");
            }
            return super.statIfFound(path, followSymlinks);
          }
        };

    Path file = failingFs.getPath("/test/file.txt");
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(file, "hello");

    DefaultSyscallCache testCache = DefaultSyscallCache.newBuilder().setMaxStats(100).build();
    ExecutorService executor = Executors.newSingleThreadExecutor();
    try {
      Future<Throwable> f1 =
          executor.submit(() -> {
            try {
              FileStatus status = testCache.statIfFound(file, Symlinks.NOFOLLOW);
              return new AssertionError("Expected exception, got " + status);
            } catch (Throwable t) {
              return t;
            }
          });
      assertThat(enteredStat.await(10, SECONDS)).isTrue();
      FutureTask<Throwable> f2Task =
          new FutureTask<>(() -> {
            try {
              FileStatus status = testCache.statIfFound(file, Symlinks.NOFOLLOW);
              return new AssertionError("Expected exception, got " + status);
            } catch (Throwable t) {
              return t;
            }
          });
      Thread f2Thread = new Thread(f2Task, "exception-waiter");
      f2Thread.start();
      try {
        awaitWaiting(f2Thread);
      } finally {
        releaseStat.countDown();
      }

      assertThat(f1.get(10, SECONDS)).isInstanceOf(IllegalStateException.class);
      assertThat(f2Task.get(10, SECONDS)).isInstanceOf(IllegalStateException.class);
      f2Thread.join(10_000);
      assertThat(f2Thread.isAlive()).isFalse();
      assertThat(statCalls.get()).isEqualTo(1);

      shouldThrow.set(false);
      FileStatus status = testCache.statIfFound(file, Symlinks.NOFOLLOW);
      assertThat(status).isNotNull();
      assertThat(status.isFile()).isTrue();
    } finally {
      releaseStat.countDown();
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }
  }

  @Test
  public void ioException_isCachedAndRethrown() throws Exception {
    AtomicInteger statCalls = new AtomicInteger();
    AtomicInteger readdirCalls = new AtomicInteger();

    FileSystem failingFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public FileStatus statIfFound(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getPathString().equals("/test/badfile")) {
              statCalls.incrementAndGet();
              throw new IOException("stat failed");
            }
            return super.statIfFound(path, followSymlinks);
          }

          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getPathString().equals("/test/baddir")) {
              readdirCalls.incrementAndGet();
              throw new IOException("readdir failed");
            }
            return super.readdir(path, followSymlinks);
          }
        };

    DefaultSyscallCache testCache = DefaultSyscallCache.newBuilder().build();
    Path badFile = failingFs.getPath("/test/badfile");
    Path badDir = failingFs.getPath("/test/baddir");

    assertThrows(IOException.class, () -> testCache.statIfFound(badFile, Symlinks.NOFOLLOW));
    assertThrows(IOException.class, () -> testCache.statIfFound(badFile, Symlinks.NOFOLLOW));
    assertThat(statCalls.get()).isEqualTo(1);

    assertThrows(IOException.class, () -> testCache.readdir(badDir));
    assertThrows(IOException.class, () -> testCache.readdir(badDir));
    assertThat(readdirCalls.get()).isEqualTo(1);
  }

  @Test
  public void interruptedWaiter_preservesInterruptStatus() throws Exception {
    CountDownLatch enteredReaddir = new CountDownLatch(1);
    CountDownLatch releaseReaddir = new CountDownLatch(1);

    FileSystem slowFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            if (path.getPathString().equals("/test/dir")) {
              enteredReaddir.countDown();
              try {
                if (!releaseReaddir.await(10, SECONDS)) {
                  throw new AssertionError("Timed out waiting for readdir");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException(e);
              }
            }
            return super.readdir(path, followSymlinks);
          }
        };

    Path dir = slowFs.getPath("/test/dir");
    dir.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(dir.getChild("file.txt"), "hello");

    DefaultSyscallCache testCache = DefaultSyscallCache.newBuilder().build();
    ExecutorService executor = Executors.newSingleThreadExecutor();
    AtomicReference<Collection<Dirent>> waiterResult = new AtomicReference<>();
    AtomicBoolean waiterInterrupted = new AtomicBoolean();
    AtomicReference<Throwable> waiterError = new AtomicReference<>();

    Thread waiter =
        new Thread(
            () -> {
              try {
                waiterResult.set(testCache.readdir(dir));
                waiterInterrupted.set(Thread.currentThread().isInterrupted());
              } catch (Throwable t) {
                waiterError.set(t);
              }
            },
            "interrupted-waiter");
    try {
      Future<Collection<Dirent>> leader = executor.submit(() -> testCache.readdir(dir));
      assertThat(enteredReaddir.await(10, SECONDS)).isTrue();

      waiter.start();
      awaitWaiting(waiter);
      waiter.interrupt();
      releaseReaddir.countDown();

      assertThat(leader.get(10, SECONDS)).hasSize(1);
      waiter.join(10_000);
      assertThat(waiter.isAlive()).isFalse();
      assertThat(waiterError.get()).isNull();
      assertThat(waiterResult.get()).hasSize(1);
      assertThat(waiterInterrupted.get()).isTrue();
    } finally {
      releaseReaddir.countDown();
      executor.shutdownNow();
      assertThat(executor.awaitTermination(10, SECONDS)).isTrue();
    }
  }

  private static void awaitWaiting(Thread thread) {
    long deadlineNanos = System.nanoTime() + SECONDS.toNanos(10);
    while (thread.getState() != Thread.State.WAITING
        && thread.getState() != Thread.State.TIMED_WAITING) {
      if (System.nanoTime() > deadlineNanos) {
        throw new AssertionError("Waiter thread did not block on future");
      }
      Thread.onSpinWait();
    }
  }

  private static Path findCollidingPath(FileSystem fs, Path target, String prefix) {
    int targetBin = spreadHash(target.hashCode()) & 0xFF;
    for (int i = 0; ; i++) {
      Path candidate = fs.getPath(prefix + i);
      if ((spreadHash(candidate.hashCode()) & 0xFF) == targetBin) {
        return candidate;
      }
    }
  }

  private static int spreadHash(int h) {
    return (h ^ (h >>> 16)) & 0x7FFFFFFF;
  }
}
