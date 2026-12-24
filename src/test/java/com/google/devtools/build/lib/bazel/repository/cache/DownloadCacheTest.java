// Copyright 2016 The Bazel Authors. All rights reserved.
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
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.spy;

import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache.KeyType;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.testutil.ExternalFileSystemLock;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.bazel.BazelHashFunctions;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.Charset;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.ExpectedException;
import org.junit.runner.RunWith;
import org.junit.runners.Parameterized;
import org.junit.runners.Parameterized.Parameters;

/** Tests for {@link DownloadCache}. */
@RunWith(Parameterized.class)
public class DownloadCacheTest {

  private static final Duration IDLE_DELAY = Duration.ofHours(1);

  @Rule public ExpectedException thrown = ExpectedException.none();

  private Scratch scratch;
  private DownloadCache downloadCache;
  private Path repositoryCachePath;
  private Path downloadedFile;

  private final DigestHashFunction digestHashFunction;
  private final KeyType keyType;
  private final String hash;

  @Parameters
  public static List<Object[]> getKeyType() {
    List<Object[]> keyTypes = new ArrayList<>();
    keyTypes.add(
        new Object[] {
          // digestHashFunction
          DigestHashFunction.SHA256,
          // keyType
          KeyType.SHA256,
          // hash
          "bfe5ed57e6e323555b379c660aa8d35b70c2f8f07cf03ad6747266495ac13be0",
          // echo 'contents' | sha256sum
        });
    if (TestConstants.BLAKE3_AVAILABLE) {
      keyTypes.add(
          new Object[] {
            // digestHashFunction
            BazelHashFunctions.BLAKE3,
            // keyType
            KeyType.BLAKE3,
            // hash
            "54e00265e2516f168096da17059a6109563d9ba64a0b77cdc4b33e44600c2a39",
            // echo 'contents' | b3sum
          });
    }
    return keyTypes;
  }

  public DownloadCacheTest(DigestHashFunction digestHashFunction, KeyType keyType, String hash) {
    this.digestHashFunction = digestHashFunction;
    this.keyType = keyType;
    this.hash = hash;
  }

  @Before
  public void setUp() throws Exception {
    scratch = new Scratch("/");
    repositoryCachePath = scratch.dir("/repository_cache");
    downloadCache = new DownloadCache();
    downloadCache.setPath(repositoryCachePath);

    downloadedFile = scratch.file("file.tmp", Charset.defaultCharset(), "contents");
  }

  @After
  public void tearDown() throws IOException {
    repositoryCachePath.deleteTree();
  }

  @Test
  public void testNonExistentCacheValue() throws Exception {
    String fakeHash = "a".repeat(64);
    assertThat(downloadCache.exists(fakeHash, keyType)).isFalse();
  }

  /** Test that the put method correctly stores the downloaded file into the cache. */
  @Test
  public void testPutCacheValue() throws Exception {
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    Path cacheEntry = keyType.getCachePath(repositoryCachePath).getChild(hash);
    Path cacheValue = cacheEntry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME);

    assertThat(FileSystemUtils.readContent(downloadedFile, Charset.defaultCharset()))
        .isEqualTo(FileSystemUtils.readContent(cacheValue, Charset.defaultCharset()));
  }

  /**
   * Test that the put method without cache key correctly stores the downloaded file into the cache.
   */
  @Test
  public void testPutCacheValueWithoutHash() throws Exception {
    String cacheKey = downloadCache.put(downloadedFile, keyType, /* canonicalId= */ null);
    assertThat(cacheKey).isEqualTo(hash);

    Path cacheEntry = keyType.getCachePath(repositoryCachePath).getChild(hash);
    Path cacheValue = cacheEntry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME);

    assertThat(FileSystemUtils.readContent(downloadedFile, Charset.defaultCharset()))
        .isEqualTo(FileSystemUtils.readContent(cacheValue, Charset.defaultCharset()));
  }

  /**
   * Test that the put method is idempotent, i.e. two successive put calls should not affect the
   * final state in the cache.
   */
  @Test
  public void testPutCacheValueIdempotent() throws Exception {
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    Path cacheEntry = keyType.getCachePath(repositoryCachePath).getChild(hash);
    Path cacheValue = cacheEntry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME);

    assertThat(FileSystemUtils.readContent(downloadedFile, Charset.defaultCharset()))
        .isEqualTo(FileSystemUtils.readContent(cacheValue, Charset.defaultCharset()));
  }

  /** Test that the put method is safe to call concurrently. */
  @Test
  public void testPutCacheValueConcurrent() throws Exception {
    var exceptions = new ConcurrentLinkedQueue<Throwable>();
    try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
      for (int i = 0; i < 100; i++) {
        var unused =
            executor.submit(
                () -> {
                  try {
                    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
                  } catch (Throwable t) {
                    exceptions.add(t);
                  }
                });
      }
    }
    if (!exceptions.isEmpty()) {
      var combined = new AssertionError("Exceptions occurred during concurrent puts");
      for (Throwable t : exceptions) {
        combined.addSuppressed(t);
      }
      throw combined;
    }

    Path cacheEntry = keyType.getCachePath(repositoryCachePath).getChild(hash);
    Path cacheValue = cacheEntry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME);

    assertThat(FileSystemUtils.readContent(downloadedFile, Charset.defaultCharset()))
        .isEqualTo(FileSystemUtils.readContent(cacheValue, Charset.defaultCharset()));
  }

  /** Test that the get method correctly retrieves the cached file from the cache. */
  @Test
  public void testGetCacheValue() throws Exception {
    // Inject file into cache
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    Path targetDirectory = scratch.dir("/external");
    Path targetPath = targetDirectory.getChild(downloadedFile.getBaseName());
    Path actualTargetPath =
        downloadCache.get(
            hash, targetPath, keyType, /* canonicalId= */ null, /* mayHardlink= */ true);

    // Check that the contents are the same.
    assertThat(FileSystemUtils.readContent(downloadedFile, Charset.defaultCharset()))
        .isEqualTo(FileSystemUtils.readContent(actualTargetPath, Charset.defaultCharset()));

    // Check that the returned value is stored under outputBaseExternal.
    assertThat((Object) actualTargetPath).isEqualTo(targetPath);
  }

  /** Test that the get method retrieves a null if the value is not cached. */
  @Test
  public void testGetNullCacheValue() throws Exception {
    Path targetDirectory = scratch.dir("/external");
    Path targetPath = targetDirectory.getChild(downloadedFile.getBaseName());
    Path actualTargetPath =
        downloadCache.get(
            hash, targetPath, keyType, /* canonicalId= */ null, /* mayHardlink= */ true);

    assertThat(actualTargetPath).isNull();
  }

  @Test
  public void testInvalidSha256Throws() throws Exception {
    String invalidSha = "foo";
    thrown.expect(IOException.class);
    thrown.expectMessage("Invalid key \"foo\" of type " + keyType);
    downloadCache.put(invalidSha, downloadedFile, keyType, /* canonicalId= */ null);
  }

  @Test
  public void testPoisonedCache() throws Exception {
    Path poisonedEntry = keyType.getCachePath(repositoryCachePath).getChild(hash);
    Path poisonedValue = poisonedEntry.getChild(DownloadCache.DEFAULT_CACHE_FILENAME);
    scratch.file(poisonedValue.getPathString(), Charset.defaultCharset(), "poisoned");

    Path targetDirectory = scratch.dir("/external");
    Path targetPath = targetDirectory.getChild(downloadedFile.getBaseName());

    thrown.expect(IOException.class);
    thrown.expectMessage("does not match expected");
    thrown.expectMessage("Please delete the directory");

    downloadCache.get(hash, targetPath, keyType, /* canonicalId= */ null, /* mayHardlink= */ true);
  }

  @Test
  public void testGetChecksum() throws Exception {
    String actualChecksum = DownloadCache.getChecksum(keyType, downloadedFile);
    assertThat(actualChecksum).isEqualTo(hash);
  }

  @Test
  public void testGetChecksumWithFastDigest() throws Exception {
    var fastDigestChecksum = "cfe5ed57e6e323555b379c660aa8d35b70c2f8f07cf03ad6747266495ac13be0";
    var fs = new InMemoryFileSystem(new JavaClock(), digestHashFunction);
    downloadedFile = spy(downloadedFile);
    doReturn(BaseEncoding.base16().lowerCase().decode(fastDigestChecksum))
        .when(downloadedFile)
        .getFastDigest();
    doReturn(fs).when(downloadedFile).getFileSystem();

    String actualChecksum = DownloadCache.getChecksum(keyType, downloadedFile);
    assertThat(actualChecksum).isEqualTo(fastDigestChecksum);
  }

  @Test
  public void testAssertFileChecksumPass() throws Exception {
    DownloadCache.assertFileChecksum(hash, downloadedFile, keyType);
  }

  @Test
  public void testAssertFileChecksumFail() throws Exception {
    thrown.expect(IOException.class);
    thrown.expectMessage("does not match expected");
    DownloadCache.assertFileChecksum(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        downloadedFile,
        keyType);
  }

  @Test
  public void testCanonicalId() throws Exception {
    downloadCache.put(hash, downloadedFile, keyType, "fooid");
    Path targetDirectory = scratch.dir("/external");
    Path targetPath = targetDirectory.getChild(downloadedFile.getBaseName());

    Path lookupWithSameId =
        downloadCache.get(hash, targetPath, keyType, "fooid", /* mayHardlink= */ true);
    assertThat(lookupWithSameId).isEqualTo(targetPath);

    Path lookupOtherId =
        downloadCache.get(hash, targetPath, keyType, "barid", /* mayHardlink= */ true);
    assertThat(lookupOtherId).isNull();

    Path lookupNoId =
        downloadCache.get(
            hash, targetPath, keyType, /* canonicalId= */ null, /* mayHardlink= */ true);
    assertThat(lookupNoId).isEqualTo(targetPath);
  }

  @Test
  public void testCanonicalIdCheckedBeforeChecksum() throws Exception {
    downloadCache.put(hash, downloadedFile, keyType, "fooid");
    Path cacheValue =
        keyType
            .getCachePath(repositoryCachePath)
            .getChild(hash)
            .getChild(DownloadCache.DEFAULT_CACHE_FILENAME);
    FileSystemUtils.writeContent(cacheValue, Charset.defaultCharset(), "poisoned");
    Path targetPath = scratch.dir("/external").getChild(downloadedFile.getBaseName());

    assertThat(downloadCache.get(hash, targetPath, keyType, "barid", /* mayHardlink= */ false))
        .isNull();
  }

  @Test
  public void testGetDoesNotRecreateValueDeletedAfterChecksum() throws Exception {
    var deleteAfterChecksum = new AtomicBoolean();
    var fs =
        new InMemoryFileSystem(new JavaClock(), digestHashFunction) {
          @Override
          public byte[] getFastDigest(PathFragment path) {
            return null;
          }

          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            InputStream in = super.getInputStream(path);
            if (!path.getBaseName().equals(DownloadCache.DEFAULT_CACHE_FILENAME)
                || !deleteAfterChecksum.getAndSet(false)) {
              return in;
            }
            return new FilterInputStream(in) {
              @Override
              public void close() throws IOException {
                super.close();
                delete(path);
              }
            };
          }
        };
    Path cachePath = fs.getPath("/repository_cache");
    downloadCache.setPath(cachePath);
    Path sourceFile = fs.getPath("/file.tmp");
    FileSystemUtils.writeContent(sourceFile, Charset.defaultCharset(), "contents\n");
    downloadCache.put(hash, sourceFile, keyType, "fooid");
    Path cacheValue =
        keyType
            .getCachePath(cachePath)
            .getChild(hash)
            .getChild(DownloadCache.DEFAULT_CACHE_FILENAME);
    deleteAfterChecksum.set(true);

    Path targetPath = fs.getPath("/external").getChild(sourceFile.getBaseName());
    assertThrows(
        IOException.class,
        () -> downloadCache.get(hash, targetPath, keyType, "fooid", /* mayHardlink= */ false));

    assertThat(cacheValue.exists()).isFalse();
  }

  @Test
  public void testPutStoresCurrentMtime() throws Exception {
    downloadedFile.setLastModifiedTimeNanos(1000L);

    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    Path cacheValue =
        keyType
            .getCachePath(repositoryCachePath)
            .getChild(hash)
            .getChild(DownloadCache.DEFAULT_CACHE_FILENAME);
    assertThat(cacheValue.getLastModifiedTimeNanos()).isGreaterThan(1000L);
  }

  @Test
  public void testEntryBeingCollectedIsMissed() throws Exception {
    Path cachePath = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(cachePath);
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    Path entryLock = DownloadCache.entryLockPath(keyType.getCachePath(cachePath).getChild(hash));
    Path target = cachePath.getRelative("target");

    try (var gcLock = ExternalFileSystemLock.getExclusive(entryLock)) {
      assertThat(downloadCache.get(hash, target, keyType, null, false)).isNull();
      assertThat(downloadCache.getBytes(hash, keyType)).isNull();
    }

    assertThat(downloadCache.get(hash, target, keyType, null, false)).isEqualTo(target);
    assertThat(downloadCache.getBytes(hash, keyType)).isNotNull();
    ExternalFileSystemLock.getExclusive(entryLock).close();
  }

  @Test
  public void testEntryBeingCollectedIsNotStored() throws Exception {
    Path cachePath = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(cachePath);
    Path entryLock = DownloadCache.entryLockPath(keyType.getCachePath(cachePath).getChild(hash));
    entryLock.getParentDirectory().createDirectoryAndParents();

    try (var gcLock = ExternalFileSystemLock.getExclusive(entryLock)) {
      downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    }
    assertThat(downloadCache.exists(hash, keyType)).isFalse();

    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    assertThat(downloadCache.exists(hash, keyType)).isTrue();
    ExternalFileSystemLock.getExclusive(entryLock).close();
  }

  /** Returns the given directory on a filesystem that fails to create files in it. */
  private static Path asReadOnly(Path dir) {
    PathFragment cacheDir = dir.asFragment();
    var fs =
        new JavaIoFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void createDirectoryAndParents(PathFragment path) throws IOException {
            if (path.startsWith(cacheDir)) {
              throw new IOException(path + " (Read-only file system)");
            }
            super.createDirectoryAndParents(path);
          }
        };
    return fs.getPath(cacheDir);
  }

  @Test
  public void testReadOnlyCacheIsUsedWithoutEntryLocks() throws Exception {
    Path writableCachePath = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(writableCachePath);
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    DownloadCache.entryLockPath(keyType.getCachePath(writableCachePath).getChild(hash)).delete();
    Path cachePath = asReadOnly(writableCachePath);
    downloadCache.setPath(cachePath);

    assertThat(downloadCache.getBytes(hash, keyType)).isNotNull();
  }

  @Test
  public void testEntryIsLockedWhileInUse() throws Exception {
    var entryLock = new AtomicReference<Path>();
    var lockedWhileRead = new AtomicReference<Boolean>();
    var fs =
        new JavaIoFileSystem(digestHashFunction) {
          @Override
          public InputStream getInputStream(PathFragment path) throws IOException {
            if (path.getBaseName().equals(DownloadCache.DEFAULT_CACHE_FILENAME)
                && entryLock.get() != null) {
              try {
                ExternalFileSystemLock.getExclusive(entryLock.get()).close();
                lockedWhileRead.set(false);
              } catch (IOException e) {
                lockedWhileRead.set(true);
              }
            }
            return super.getInputStream(path);
          }
        };
    Path cachePath = fs.getPath(TestUtils.createUniqueTmpDir(null).asFragment());
    downloadCache.setPath(cachePath);
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    Path lockPath = DownloadCache.entryLockPath(keyType.getCachePath(cachePath).getChild(hash));
    // An entry stored by a Bazel version that didn't lock entries has no lock file yet.
    lockPath.delete();
    entryLock.set(lockPath);

    assertThat(downloadCache.getBytes(hash, keyType)).isNotNull();

    assertThat(lockedWhileRead.get()).isTrue();
    ExternalFileSystemLock.getExclusive(lockPath).close();
  }

  @Test
  public void testGcIdleTasksRequireLimit() throws Exception {
    assertThat(downloadCache.createGcIdleTasks(0, Duration.ZERO, Duration.ZERO)).isEmpty();
    assertThat(downloadCache.createGcIdleTasks(1024, Duration.ZERO, Duration.ZERO)).isNotEmpty();
    assertThat(downloadCache.createGcIdleTasks(0, Duration.ofDays(1), Duration.ZERO)).isNotEmpty();
  }

  @Test
  public void testGcAfterCommand_onlyIfAnEntryWasStored() throws Exception {
    Path root = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(root);
    var otherServer = new DownloadCache();
    otherServer.setPath(root);
    otherServer.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    var tasks = gcTasks(downloadCache, 1, Duration.ZERO);
    assertThat(tasks.stream().map(IdleTask::delay))
        .containsExactly(Duration.ZERO, IDLE_DELAY)
        .inOrder();
    tasks.get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isTrue();

    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    tasks.get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isFalse();

    // That run is complete, so only the task with the idle delay looks at the entries again.
    otherServer.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    tasks.get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isTrue();
    tasks.get(1).run();
    assertThat(downloadCache.exists(hash, keyType)).isFalse();
  }

  @Test
  public void testGcAfterCommand_interruptedRunIsDueAfterCommandThatStoresNothing()
      throws Exception {
    downloadCache.setPath(TestUtils.createUniqueTmpDir(null));
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    // The next command interrupts the run.
    Thread.currentThread().interrupt();
    assertThrows(
        InterruptedException.class,
        () -> gcTasks(downloadCache, 1, Duration.ZERO).get(0).run());
    assertThat(downloadCache.exists(hash, keyType)).isTrue();

    gcTasks(downloadCache, 1, Duration.ZERO).get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isFalse();
  }

  @Test
  public void testGcAfterCommand_interruptedIdleRunIsDueAfterCommandThatStoresNothing()
      throws Exception {
    downloadCache.setPath(TestUtils.createUniqueTmpDir(null));
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    // Completes, so the stored entry is no longer a reason for another run.
    gcTasks(downloadCache, Long.MAX_VALUE, Duration.ZERO).get(0).run();

    Thread.currentThread().interrupt();
    assertThrows(
        InterruptedException.class,
        () -> gcTasks(downloadCache, 1, Duration.ZERO).get(1).run());
    assertThat(downloadCache.exists(hash, keyType)).isTrue();

    gcTasks(downloadCache, 1, Duration.ZERO).get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isFalse();
  }

  @Test
  public void testGcAfterCommand_deletesLeftoverTrash() throws Exception {
    Path root = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(root);
    var otherServer = new DownloadCache();
    otherServer.setPath(root);
    otherServer.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    Path trashDir = root.getChild(DownloadCache.TRASH_PATH);
    Path leftover = trashDir.getChild("leftover");
    leftover.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(leftover.getChild("file"), "contents");

    gcTasks(downloadCache, 1, Duration.ZERO).get(0).run();

    assertThat(trashDir.getDirectoryEntries()).isEmpty();
    assertThat(downloadCache.exists(hash, keyType)).isTrue();
  }

  @Test
  public void testGcAfterCommand_runOfServerWithOtherLimitDoesNotReplaceIt() throws Exception {
    Path root = TestUtils.createUniqueTmpDir(null);
    downloadCache.setPath(root);
    var serverWithMaxAge = new DownloadCache();
    serverWithMaxAge.setPath(root);
    downloadCache.put(hash, downloadedFile, keyType, /* canonicalId= */ null);
    serverWithMaxAge.put(hash, downloadedFile, keyType, /* canonicalId= */ null);

    gcTasks(serverWithMaxAge, 0, Duration.ofDays(7)).get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isTrue();

    gcTasks(downloadCache, 1, Duration.ZERO).get(0).run();
    assertThat(downloadCache.exists(hash, keyType)).isFalse();
  }

  private static List<IdleTask> gcTasks(DownloadCache cache, long maxSizeBytes, Duration maxAge) {
    return cache.createGcIdleTasks(maxSizeBytes, maxAge, IDLE_DELAY);
  }
}
