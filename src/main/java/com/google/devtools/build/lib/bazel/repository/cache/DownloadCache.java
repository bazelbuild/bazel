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

import com.google.common.base.Preconditions;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.hash.HashFunction;
import com.google.common.hash.Hasher;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.unsafe.StringUnsafe;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockAlreadyHeldException;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import java.io.IOException;
import java.io.InputStream;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;

/**
 * The cache implementation to store download artifacts from external repositories.
 *
 * <p>Operations performed by this class are atomic on the file system level under the assumption
 * that the cache directory is not subject to concurrent file deletion.
 */
public class DownloadCache {

  /** The types of cache keys used. */
  public enum KeyType {
    SHA256("SHA-256", "\\p{XDigit}{64}", "sha256"),
    SHA384("SHA-384", "\\p{XDigit}{96}", "sha384"),
    SHA512("SHA-512", "\\p{XDigit}{128}", "sha512"),
    BLAKE3("BLAKE3", "\\p{XDigit}{64}", "blake3");

    private final String stringRepr;
    private final String regexp;
    private final String hashName;

    KeyType(String stringRepr, String regexp, String hashName) {
      this.stringRepr = stringRepr;
      this.regexp = regexp;
      this.hashName = hashName;
    }

    public boolean isValid(@Nullable String checksum) {
      return !Strings.isNullOrEmpty(checksum) && checksum.matches(regexp);
    }

    public Path getCachePath(Path parentDirectory) {
      return parentDirectory.getChild(hashName);
    }

    public Hasher newHasher() {
      return getHashFunction().newHasher();
    }

    public HashFunction getHashFunction() {
      // stringRepr is the canonical name for the hash function. See {@link DigestHashFunction}.
      return DigestHashFunction.getHashFunctionFromName(stringRepr);
    }

    public String getHashName() {
      return hashName;
    }

    @Override
    public String toString() {
      return stringRepr;
    }
  }

  private static final int BUFFER_SIZE = 32 * 1024;

  // Rename cached files to this value to simplify lookup.
  public static final String DEFAULT_CACHE_FILENAME = "file";
  public static final String TMP_PREFIX = "tmp-";
  public static final String ID_PREFIX = "id-";

  /**
   * The suffix of the lock file next to each entry directory. Reading or writing an entry holds a
   * shared lock on it, and garbage collection holds an exclusive lock while it removes the entry,
   * so it skips just the entries in use instead of waiting for all other servers to be idle.
   */
  static final String ENTRY_LOCK_SUFFIX = ".lock";

  private static final int MAX_ENTRY_LOCK_ATTEMPTS = 3;

  /**
   * The path to a trash directory, relative to the root of the download cache. Garbage collected
   * entries are moved there with a single rename and deleted afterwards.
   */
  public static final String TRASH_PATH = "_trash";

  @Nullable private Path path;
  private boolean useHardlinks;

  /**
   * The entry locks held by this process, by lock path. A process can't lock the same file twice,
   * and on POSIX systems closing one channel to a file releases all locks of the process on it, so
   * concurrent uses of an entry share one lock. An {@link EntryLock} stays in the map until its
   * lock is closed, so the file is never opened again before that.
   *
   * <p>Guarded by {@code this}, which is only held for map operations. Opening, locking and closing
   * a lock file happens under the monitor of its {@link EntryLock}, so it only delays other uses of
   * the same entry.
   */
  private final Map<Path, EntryLock> entryLocks = new HashMap<>();

  /**
   * The cache paths to garbage collect after the next command: this server has stored a value there
   * since it last started a garbage collection, or its last one was interrupted. One that failed
   * isn't repeated until then, since it would likely fail after every command. Kept in memory
   * rather than in the cache, since servers that share a cache may have different limits, so a run
   * of one of them doesn't replace that of another.
   */
  private final Set<Path> gcDue = ConcurrentHashMap.newKeySet();

  private static final class EntryLock {
    /** Null if the entry couldn't be locked, for example because the cache is read-only. */
    @Nullable private FileSystemLock lock;

    private int users;

    /** Whether this was removed from {@link #entryLocks}, so a new one must be used. */
    private boolean released;
  }

  /** A use of an entry, which keeps garbage collection from removing it until closed. */
  private interface EntryUse extends AutoCloseable {
    @Override
    void close() throws IOException;
  }

  public void setPath(@Nullable Path path) {
    this.path = path;
  }

  public void setHardlink(boolean useHardlinks) {
    this.useHardlinks = useHardlinks;
  }

  /** Returns true iff the cache path is set. */
  public boolean isEnabled() {
    return path != null;
  }

  /**
   * Creates the {@link IdleTask}s that garbage collect the cache, or none if neither limit is set.
   *
   * <p>The first one has no idle delay, since servers that run one command after the other are
   * never idle for {@code idleDelay}. To not look at all entries after every command, it only does
   * so if this server has stored one since it last started to collect garbage, or was interrupted
   * then. If not, it just deletes the trash that a killed server may have left. The second one runs
   * after {@code idleDelay} and always looks at the entries. It also handles what the first one
   * doesn't notice: entries that have become too old, a lowered limit, and entries stored by
   * servers that have no limits.
   *
   * @param maxSizeBytes the maximum total size of the cache, or zero for no size limit
   * @param maxAge the maximum time since an entry was last used, or zero for no age limit
   * @param idleDelay how long the server must be idle before the second task runs
   */
  public ImmutableList<IdleTask> createGcIdleTasks(
      long maxSizeBytes, Duration maxAge, Duration idleDelay) {
    Preconditions.checkState(isEnabled());
    if (maxSizeBytes <= 0 && !maxAge.isPositive()) {
      return ImmutableList.of();
    }
    Path root = path;
    var gc = new RepositoryCacheGarbageCollector(root, maxSizeBytes, maxAge);
    GcRun fullRun =
        () -> {
          gcDue.remove(root);
          try {
            gc.run();
          } catch (InterruptedException e) {
            gcDue.add(root);
            throw e;
          }
        };
    GcRun runIfDue =
        () -> {
          if (gcDue.contains(root)) {
            fullRun.run();
          } else {
            gc.deleteLeftoverTrash();
          }
        };
    return ImmutableList.of(
        createGcIdleTask(
            "Repository cache garbage collection after a command", Duration.ZERO, runIfDue),
        createGcIdleTask("Repository cache garbage collection", idleDelay, fullRun));
  }

  /** A run of a {@link RepositoryCacheGarbageCollector}. */
  private interface GcRun {
    void run() throws IOException, InterruptedException;
  }

  private static IdleTask createGcIdleTask(String displayName, Duration delay, GcRun gcRun) {
    return new IdleTask() {
      @Override
      public String displayName() {
        return displayName;
      }

      @Override
      public Duration delay() {
        return delay;
      }

      @Override
      public void run() throws InterruptedException, IdleTaskException {
        try {
          gcRun.run();
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  static Path entryLockPath(Path entryDir) {
    return entryDir.replaceName(entryDir.getBaseName() + ENTRY_LOCK_SUFFIX);
  }

  /**
   * Marks an entry as used by this process until the returned {@link EntryUse} is closed. The entry
   * may have been removed before it was locked, so callers must check that it still exists.
   *
   * @return null if garbage collection is removing the entry
   */
  @Nullable
  private EntryUse useEntry(Path entryDir) {
    Path lockPath = entryLockPath(entryDir);
    while (true) {
      EntryLock entryLock;
      synchronized (this) {
        entryLock = entryLocks.computeIfAbsent(lockPath, unused -> new EntryLock());
      }
      synchronized (entryLock) {
        if (entryLock.released) {
          // Its last use ended or it couldn't be locked; it's no longer in the map.
          continue;
        }
        if (entryLock.users == 0) {
          try {
            entryLock.lock = lockEntry(lockPath, LockMode.SHARED);
          } catch (LockAlreadyHeldException e) {
            removeEntryLock(lockPath, entryLock);
            return null;
          } catch (IOException e) {
            // The cache may be read-only or on a filesystem without locking support. The entry is
            // used without a lock, so this process doesn't keep garbage collection from removing
            // it.
          }
        }
        entryLock.users++;
        return () -> releaseEntry(lockPath, entryLock);
      }
    }
  }

  /**
   * Tries to lock the lock file of an entry. Garbage collection may delete a lock file while it
   * holds it exclusively, so a lock acquired on a file opened before that is released and acquired
   * again on the file now at the path.
   *
   * @throws LockAlreadyHeldException if another process holds a conflicting lock
   * @throws IOException if the lock file is deleted on every attempt, or another error occurred
   */
  static FileSystemLock lockEntry(Path lockPath, LockMode mode) throws IOException {
    for (int attempt = 0; attempt < MAX_ENTRY_LOCK_ATTEMPTS; attempt++) {
      FileSystemLock lock = FileSystemLock.tryGet(lockPath, mode);
      boolean deleted = true;
      try {
        deleted = lock.isLockFileDeleted();
      } finally {
        if (deleted) {
          lock.close();
        }
      }
      if (!deleted) {
        return lock;
      }
    }
    throw new IOException("lock file " + lockPath + " was deleted on every attempt to lock it");
  }

  private void releaseEntry(Path lockPath, EntryLock entryLock) throws IOException {
    synchronized (entryLock) {
      if (--entryLock.users > 0) {
        return;
      }
      try {
        if (entryLock.lock != null) {
          entryLock.lock.close();
        }
      } finally {
        removeEntryLock(lockPath, entryLock);
      }
    }
  }

  /** Must be called while holding the monitor of {@code entryLock}. */
  private void removeEntryLock(Path lockPath, EntryLock entryLock) {
    entryLock.released = true;
    synchronized (this) {
      entryLocks.remove(lockPath);
    }
  }

  /**
   * Like {@link #useEntry}, but returns null without creating a lock file if the entry doesn't
   * exist.
   */
  @Nullable
  private EntryUse useExistingEntry(String cacheKey, KeyType keyType) throws IOException {
    Preconditions.checkState(isEnabled());
    assertKeyIsValid(cacheKey, keyType);
    if (!exists(cacheKey, keyType)) {
      return null;
    }
    return useEntry(keyType.getCachePath(path).getChild(cacheKey));
  }

  /**
   * Determine if a cache entry exist, given a cache key.
   *
   * @param cacheKey The string key to cache the value by.
   * @param keyType The type of key used. See: KeyType
   * @return true if the cache entry exist, false otherwise.
   */
  public boolean exists(String cacheKey, KeyType keyType) throws IOException {
    Preconditions.checkState(isEnabled());
    return keyType.getCachePath(path).getChild(cacheKey).getChild(DEFAULT_CACHE_FILENAME).exists();
  }

  private static String hashCanonicalId(KeyType keyType, String canonicalId) {
    return keyType
        .getHashFunction()
        .hashBytes(StringUnsafe.getInternalStringBytes(canonicalId))
        .toString();
  }

  boolean hasCanonicalId(String cacheKey, KeyType keyType, String canonicalId) throws IOException {
    Preconditions.checkState(isEnabled());
    String idHash = hashCanonicalId(keyType, canonicalId);
    return keyType.getCachePath(path).getChild(cacheKey).getChild(ID_PREFIX + idHash).exists();
  }

  /**
   * Copy or hardlink cached value to a specified directory, if it exists.
   *
   * <p>We're using hardlinking instead of symlinking because symlinking require weird checks to
   * verify that the symlink still points to an existing artifact. e.g. cleaning up the central
   * cache but not the workspace cache.
   *
   * @param cacheKey The string key to cache the value by.
   * @param targetPath The path where the cache value should be copied to.
   * @param keyType The type of key used. See: KeyType
   * @param canonicalId If set to a non-empty string, restrict cache hits to those cases, where the
   *     entry with the given cacheKey was added with this String given.
   * @return The Path value where the cache value has been copied to. If cache value does not exist,
   *     return null.
   */
  @Nullable
  public Path get(
      String cacheKey, Path targetPath, KeyType keyType, String canonicalId, boolean mayHardlink)
      throws IOException, InterruptedException {
    try (EntryUse use = useExistingEntry(cacheKey, keyType)) {
      if (use == null) {
        return null;
      }
      Path cacheValue = findCacheValue(cacheKey, keyType, canonicalId);
      if (cacheValue == null) {
        return null;
      }

      targetPath.getParentDirectory().createDirectoryAndParents();
      if (useHardlinks && mayHardlink) {
        FileSystemUtils.createHardLink(targetPath, cacheValue);
      } else {
        FileSystemUtils.copyFile(cacheValue, targetPath);
      }

      return targetPath;
    }
  }

  /**
   * Get the content of a cached value, if it exists.
   *
   * @param cacheKey The string key to cache the value by.
   * @param keyType The type of key used. See: KeyType
   * @return The bytes of the cache value. If cache value does not exist, returns null.
   */
  @Nullable
  public byte[] getBytes(String cacheKey, KeyType keyType)
      throws IOException, InterruptedException {
    try (EntryUse use = useExistingEntry(cacheKey, keyType)) {
      if (use == null) {
        return null;
      }
      Path cacheValue = findCacheValue(cacheKey, keyType, /* canonicalId= */ null);
      if (cacheValue == null) {
        return null;
      }

      return FileSystemUtils.readContent(cacheValue);
    }
  }

  @Nullable
  private Path findCacheValue(String cacheKey, KeyType keyType, String canonicalId)
      throws IOException, InterruptedException {
    Preconditions.checkState(isEnabled());

    assertKeyIsValid(cacheKey, keyType);
    if (!exists(cacheKey, keyType)) {
      return null;
    }

    Path cacheEntry = keyType.getCachePath(path).getRelative(cacheKey);
    Path cacheValue = cacheEntry.getRelative(DEFAULT_CACHE_FILENAME);

    if (!Strings.isNullOrEmpty(canonicalId) && !hasCanonicalId(cacheKey, keyType, canonicalId)) {
      return null;
    }

    try {
      assertFileChecksum(cacheKey, cacheValue, keyType);
    } catch (IOException e) {
      // New lines because this error message gets large printing multiple absolute filepaths.
      throw new IOException(
          e.getMessage()
              + "\n\n"
              + "Please delete the directory "
              + cacheEntry
              + " and try again.");
    }

    try {
      // Unlike FileSystemUtils#touchFile, this doesn't recreate the file if it was deleted
      // concurrently.
      cacheValue.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    } catch (IOException e) {
      // Ignore, because the cache might be on a read-only volume.
    }

    return cacheValue;
  }

  interface FileWriter {
    void writeTo(Path name) throws IOException;
  }

  /**
   * Copies a value from a specified path into the cache.
   *
   * @param cacheKey The string key to cache the value by.
   * @param fileWriter A function that writes the value to a given file.
   * @param keyType The type of key used. See: KeyType
   * @param canonicalId If set to a non-empty String associate the file with this name, allowing
   *     restricted cache lookups later.
   */
  private void storeCacheValue(
      String cacheKey, FileWriter fileWriter, KeyType keyType, String canonicalId)
      throws IOException {
    Preconditions.checkState(isEnabled());

    assertKeyIsValid(cacheKey, keyType);
    ensureCacheDirectoryExists(keyType);

    Path cacheEntry = keyType.getCachePath(path).getRelative(cacheKey);
    Path cacheValue = cacheEntry.getRelative(DEFAULT_CACHE_FILENAME);
    Path tmpName = cacheEntry.getRelative(TMP_PREFIX + UUID.randomUUID());
    try (EntryUse use = useEntry(cacheEntry)) {
      if (use == null) {
        // Garbage collection is removing an old copy of the entry, so the value isn't cached this
        // time.
        return;
      }
      cacheEntry.createDirectoryAndParents();
      fileWriter.writeTo(tmpName);
      // Copying may preserve the mtime of the source, but the mtime of an entry is its last use.
      tmpName.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
      FileSystemUtils.renameToleratingConcurrentCreation(tmpName, cacheValue);
      gcDue.add(path);

      if (!Strings.isNullOrEmpty(canonicalId)) {
        String idHash = hashCanonicalId(keyType, canonicalId);
        FileSystemUtils.touchFile(cacheEntry.getRelative(ID_PREFIX + idHash));
      }
    }
  }

  /**
   * Copies a value from a specified path into the cache.
   *
   * @param cacheKey The string key to cache the value by.
   * @param sourcePath The path of the value to be cached.
   * @param keyType The type of key used. See: KeyType
   * @param canonicalId If set to a non-empty String associate the file with this name, allowing
   *     restricted cache lookups later.
   */
  public void put(String cacheKey, Path sourcePath, KeyType keyType, String canonicalId)
      throws IOException {
    storeCacheValue(
        cacheKey, tmpName -> FileSystemUtils.copyFile(sourcePath, tmpName), keyType, canonicalId);
  }

  /**
   * Adds an in-memory value to the cache.
   *
   * @param content The byte content of the value to be cached.
   * @param keyType The type of key used. See: KeyType
   */
  public void put(String cacheKey, byte[] content, KeyType keyType) throws IOException {
    storeCacheValue(
        cacheKey,
        tmpName -> FileSystemUtils.writeContent(tmpName, content),
        keyType,
        /* canonicalId= */ null);
  }

  /**
   * Adds an in-memory value to the cache.
   *
   * @param content The byte content of the value to be cached.
   * @param keyType The type of key used. See: KeyType
   */
  public void put(byte[] content, KeyType keyType) throws IOException {
    String cacheKey = keyType.newHasher().putBytes(content).hash().toString();
    put(cacheKey, content, keyType);
  }

  /**
   * Copies a value from a specified path into the cache, computing the cache key itself.
   *
   * @param sourcePath The path of the value to be cached.
   * @param keyType The type of key to be used.
   * @param canonicalId If set to a non-empty String associate the file with this name, allowing
   *     restricted cache lookups later.
   * @return The key for the cached entry.
   */
  public String put(Path sourcePath, KeyType keyType, String canonicalId)
      throws IOException, InterruptedException {
    String cacheKey = getChecksum(keyType, sourcePath);
    put(cacheKey, sourcePath, keyType, canonicalId);
    return cacheKey;
  }

  private void ensureCacheDirectoryExists(KeyType keyType) throws IOException {
    Path directoryPath = keyType.getCachePath(path);
    if (!directoryPath.exists()) {
      directoryPath.createDirectoryAndParents();
    }
  }

  /**
   * Assert that a file has an expected checksum.
   *
   * @param expectedChecksum The expected checksum of the file.
   * @param filePath The path to the file.
   * @param keyType The type of hash function. e.g. SHA-256, SHA-512
   * @throws IOException If the checksum does not match or the file cannot be hashed, an exception
   *     is thrown.
   */
  public static void assertFileChecksum(String expectedChecksum, Path filePath, KeyType keyType)
      throws IOException, InterruptedException {
    Preconditions.checkArgument(!expectedChecksum.isEmpty());

    String actualChecksum;
    try {
      actualChecksum = getChecksum(keyType, filePath);
    } catch (IOException e) {
      throw new IOException(
          "Could not hash file "
              + filePath
              + ": "
              + e.getMessage()
              + ", expected "
              + keyType
              + " of "
              + expectedChecksum
              + ". ");
    }
    if (!actualChecksum.equalsIgnoreCase(expectedChecksum)) {
      throw new IOException(
          "Downloaded file at "
              + filePath
              + " has "
              + keyType
              + " of "
              + actualChecksum
              + ", does not match expected "
              + keyType
              + " ("
              + expectedChecksum
              + ")");
    }
  }

  /**
   * Obtain the checksum of a file.
   *
   * @param keyType The type of hash function. e.g. SHA-256, SHA-512.
   * @param path The path to the file.
   */
  public static String getChecksum(KeyType keyType, Path path)
      throws IOException, InterruptedException {
    // Attempt to use the fast digest if the hash function of the filesystem
    // matches `keyType` and it's available.
    if (path.getFileSystem()
        .getDigestFunction()
        .getHashFunction()
        .equals(keyType.getHashFunction())) {
      byte[] digest = path.getFastDigest();
      if (digest != null) {
        return BaseEncoding.base16().lowerCase().encode(digest);
      }
    }

    Hasher hasher = keyType.newHasher();
    byte[] byteBuffer = new byte[BUFFER_SIZE];
    try (InputStream stream = path.getInputStream()) {
      int numBytesRead = stream.read(byteBuffer);
      while (numBytesRead != -1) {
        if (numBytesRead != 0) {
          // If more than 0 bytes were read, add them to the hash.
          hasher.putBytes(byteBuffer, 0, numBytesRead);
        }
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        numBytesRead = stream.read(byteBuffer);
      }
    }
    return hasher.hash().toString();
  }

  private void assertKeyIsValid(String key, KeyType keyType) throws IOException {
    if (!keyType.isValid(key)) {
      throw new IOException("Invalid key \"" + key + "\" of type " + keyType + ". ");
    }
  }
}
