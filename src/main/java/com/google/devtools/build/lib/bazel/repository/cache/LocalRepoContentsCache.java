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
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.util.Comparator.comparingLong;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Pattern;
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
 * file is older than {@code --repo_contents_cache_gc_max_age} are garbage collected, and so are
 * contents directories that have no recorded inputs file.
 *
 * <p>With {@code --experimental_repo_contents_cache_read_only}, the directories and files of a repo
 * are made read-only when it is moved into the cache. Such entries are kept in their own entry
 * directories, apart from writable ones.
 */
public final class LocalRepoContentsCache {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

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

  /**
   * The age after which a contents directory without a recorded inputs file is garbage. Such a
   * directory is left behind when a server dies while moving a repo into the cache, or when garbage
   * collection fails to move it to the trash after deleting its recorded inputs file.
   */
  private static final Duration ORPHAN_MIN_AGE = Duration.ofHours(1);

  /**
   * Matches the names of entry directories, which are hex-encoded SHA-256 predeclared inputs
   * hashes.
   */
  private static final Pattern ENTRY_DIR_NAME = Pattern.compile("[0-9a-f]{64}");

  @Nullable private Path path;
  @Nullable private FileSystemLock sharedLock;
  private boolean readOnlyRequested;

  /**
   * Whether read-only entries are used: they were requested and the cache's file system can make
   * them read-only. Otherwise a change of the flag would only refetch repos into a second, equally
   * writable entry.
   */
  private boolean readOnly;

  /**
   * The contents directories this server failed to move to the trash, so that a failure that
   * repeats in every garbage collection is logged as a warning only once.
   */
  private final Set<Path> unmovableDirs = ConcurrentHashMap.newKeySet();

  public void setPath(@Nullable Path path) {
    this.path = path;
    updateReadOnly();
  }

  /**
   * Sets whether repos moved into the cache from now on are made read-only, and whether to look up
   * read-only or writable entries. Has no effect if the cache's filesystem has no Unix file
   * permissions and link counts, as on Windows.
   */
  public void setReadOnly(boolean readOnly) {
    this.readOnlyRequested = readOnly;
    updateReadOnly();
  }

  private void updateReadOnly() {
    readOnly = readOnlyRequested && path != null && supportsReadOnlyEntries(path);
  }

  private static boolean supportsReadOnlyEntries(Path path) {
    java.nio.file.Path nioPath = path.getFileSystem().getNioPath(path.asFragment());
    // makeReadOnly needs link counts, which aren't available on Windows.
    return nioPath != null
        && nioPath.getFileSystem().supportedFileAttributeViews().contains("unix");
  }

  /**
   * Returns the entry directory for a predeclared inputs hash.
   *
   * <p>Read-only entries are kept in a different entry directory than writable ones, so that a
   * workspace that doesn't ask for read-only entries never gets one from a workspace that does. Its
   * name is a hash as well, so that garbage collection treats it like any other entry directory.
   */
  private Path getEntryDir(String predeclaredInputHash) {
    return getEntryDir(predeclaredInputHash, readOnly);
  }

  private Path getEntryDir(String predeclaredInputHash, boolean readOnly) {
    if (!readOnly) {
      return path.getChild(predeclaredInputHash);
    }
    return path.getChild(
        DigestHashFunction.SHA256
            .getHashFunction()
            .hashString(predeclaredInputHash + "\nread-only", ISO_8859_1)
            .toString());
  }

  /**
   * Returns whether {@code repoDir} is a symlink to a cached repo for the given predeclared inputs
   * hash that was made read-only if this cache isn't set to make repos read-only, or vice versa.
   * Such a repo must be looked up again to honor a change of {@code
   * --experimental_repo_contents_cache_read_only}.
   */
  public boolean isLinkedToEntryWithOtherReadOnlySetting(
      Path repoDir, String predeclaredInputHash) {
    Preconditions.checkState(path != null);
    PathFragment target;
    try {
      target = repoDir.readSymbolicLink();
    } catch (IOException e) {
      // Not a symlink, so not a cached repo.
      return false;
    }
    return repoDir
        .getParentDirectory()
        .getRelative(target)
        .getParentDirectory()
        .equals(getEntryDir(predeclaredInputHash, !readOnly));
  }

  @Nullable
  public Path getPath() {
    return path;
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
    Path entryDir = getEntryDir(predeclaredInputHash);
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

  private Path ensureTrashDir() throws IOException {
    Preconditions.checkState(path != null);
    Path trashDir = path.getChild(TRASH_PATH);
    trashDir.createDirectoryAndParents();
    return trashDir;
  }

  /**
   * Moves a freshly fetched repo into the contents cache.
   *
   * @param eventHandler receives a warning if the repo should be made read-only but can't be
   * @return the new cache entry
   */
  public CandidateRepo moveToCache(
      Path fetchedRepoDir,
      Path fetchedRepoMarkerFile,
      String predeclaredInputHash,
      EventHandler eventHandler)
      throws IOException {
    Preconditions.checkState(path != null);

    Path entryDir = getEntryDir(predeclaredInputHash);
    String uniqueEntryName = UUID.randomUUID().toString();
    Path cacheRecordedInputsFile = entryDir.getChild(uniqueEntryName + RECORDED_INPUTS_SUFFIX);
    Path cacheRepoDir = entryDir.getChild(uniqueEntryName);

    cacheRepoDir.deleteTree();
    cacheRepoDir.getParentDirectory().createDirectoryAndParents();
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
    if (readOnly) {
      // Before the marker file makes the entry visible to other servers.
      makeReadOnly(cacheRepoDir, fetchedRepoDir.getBaseName(), eventHandler);
    }
    temporaryMarker.renameTo(cacheRecordedInputsFile);
    // Set up a symlink at the original fetched repo dir path.
    fetchedRepoDir.deleteTree();
    FileSystemUtils.ensureSymbolicLink(fetchedRepoDir, cacheRepoDir);
    return new CandidateRepo(cacheRecordedInputsFile, cacheRepoDir);
  }

  /**
   * Removes the owner's write permission from the directories and files of a new cache entry, so
   * that writes through the symlink to it fail instead of changing it for every workspace. If that
   * fails, restores the permissions it changed and reports a warning: the entry is still correct,
   * just not protected.
   */
  private static void makeReadOnly(Path contentsDir, String repoName, EventHandler eventHandler) {
    var changed = new ArrayList<Path>();
    try {
      makeTreeReadOnly(contentsDir, changed);
    } catch (IOException e) {
      int stillReadOnly = 0;
      for (Path path : changed) {
        try {
          path.setWritable(true);
        } catch (IOException restoreError) {
          stillReadOnly++;
        }
      }
      String problem =
          "Could not make the repo contents cache entry %s of %s read-only: %s"
              .formatted(contentsDir, repoName, e.getMessage());
      eventHandler.handle(
          Event.warn(
              stillReadOnly == 0
                  ? problem + ". It stays writable."
                  : problem
                      + ". %d of the paths made read-only so far could not be made writable again."
                          .formatted(stillReadOnly)));
    }
  }

  private static void makeTreeReadOnly(Path dir, List<Path> changed) throws IOException {
    for (Dirent dirent : dir.readdir(Symlinks.NOFOLLOW)) {
      Path child = dir.getChild(dirent.getName());
      switch (dirent.getType()) {
        case DIRECTORY -> makeTreeReadOnly(child, changed);
        case FILE -> clearWritable(child, /* isFile= */ true, changed);
        // A symlink has the permissions of its target.
        case SYMLINK, UNKNOWN -> {}
      }
    }
    clearWritable(dir, /* isFile= */ false, changed);
  }

  private static void clearWritable(Path path, boolean isFile, List<Path> changed)
      throws IOException {
    Map<String, Object> attributes =
        Files.readAttributes(
            path.getFileSystem().getNioPath(path.asFragment()),
            "unix:mode,nlink",
            LinkOption.NOFOLLOW_LINKS);
    int mode = (int) attributes.get("mode") & 07777;
    // A file with other links, such as one that --experimental_repository_cache_hardlinks linked
    // from the repository cache, shares its permissions with them.
    if ((mode & 0200) == 0 || (isFile && (int) attributes.get("nlink") > 1)) {
      return;
    }
    path.chmod(mode & ~0200);
    changed.add(path);
  }

  /**
   * Adds the owner's write permission to the directories and files below and including {@code dir}.
   */
  public static void makeTreeWritable(Path dir) throws IOException {
    for (Dirent dirent : dir.readdir(Symlinks.NOFOLLOW)) {
      Path child = dir.getChild(dirent.getName());
      switch (dirent.getType()) {
        case DIRECTORY -> makeTreeWritable(child);
        case FILE -> child.setWritable(true);
        case SYMLINK, UNKNOWN -> {}
      }
    }
    dir.setWritable(true);
  }

  public void acquireSharedLock() throws IOException, InterruptedException {
    Preconditions.checkState(path != null);
    Preconditions.checkState(sharedLock == null, "this process already has the shared lock");
    sharedLock = FileSystemLock.get(path.getRelative(LOCK_PATH), LockMode.SHARED);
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
   */
  public IdleTask createGcIdleTask(Duration maxAge, Duration idleDelay) {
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
          runGc(maxAge);
          // Another server may stage the marker file of a repo in the trash dir while moving the
          // repo into the cache, which only requires the shared lock. Trash entries have unique
          // names, so deleting only those listed under the exclusive lock leaves such a marker
          // file alone.
          Collection<Path> trashEntries;
          try (var lock = FileSystemLock.tryGet(path.getRelative(LOCK_PATH), LockMode.EXCLUSIVE)) {
            trashEntries = path.getChild(TRASH_PATH).getDirectoryEntries();
          }
          for (Path trashEntry : trashEntries) {
            if (Thread.interrupted()) {
              throw new InterruptedException();
            }
            trashEntry.deleteTree();
          }
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  private void runGc(Duration maxAge) throws InterruptedException, IOException {
    path.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    Instant now = Instant.ofEpochSecond(0, path.getLastModifiedTimeNanos());
    Instant cutoff = maxAge.isZero() ? Instant.MIN : now.minus(maxAge);
    Path trashDir = ensureTrashDir();
    HashFunction sha256 = DigestHashFunction.SHA256.getHashFunction();

    for (Dirent dirent : path.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().equals(TRASH_PATH)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      // Yield between input hashes so commands in other servers can acquire the shared lock
      // without waiting for the entire cache scan. If the lock is busy, abort GC as before.
      try (var lock = FileSystemLock.tryGet(path.getRelative(LOCK_PATH), LockMode.EXCLUSIVE)) {
        Path entryDir = path.getChild(dirent.getName());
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
          // created
          // when multiple Bazel servers fetch the same repo at the same time. The servers that have
          // their referenced entry deleted will roll over to the next entry on the next build.
          if (Instant.ofEpochSecond(0, recordedInputsFile.getLastModifiedTimeNanos())
                  .isBefore(cutoff)
              || !seen.add(sha256.hashBytes(FileSystemUtils.readContent(recordedInputsFile)))) {
            recordedInputsFile.delete();
            Path contentsDir = CandidateRepo.fromRecordedInputsFile(recordedInputsFile).contentsDir;
            try {
              moveToTrash(contentsDir, trashDir);
            } catch (IOException e) {
              // The directory has no recorded inputs file anymore, so the orphan pass below
              // retries it, in this run or a later one.
              logMoveFailure(contentsDir, e);
            }
          }
        }
        // Only look for orphans in directories that this layout creates. Any other directory, such
        // as one created by a different cache layout sharing this root, is not ours to delete.
        if (ENTRY_DIR_NAME.matcher(dirent.getName()).matches()) {
          deleteOrphanedContents(entryDir, now.minus(ORPHAN_MIN_AGE), trashDir);
        }
      }
    }
  }

  /**
   * Moves the contents directories below {@code entryDir} that have no recorded inputs file and
   * haven't changed since {@code cutoff} to the trash. The caller must hold the exclusive lock, so
   * that no server is moving a repo into the cache meanwhile. Only directories named like the ones
   * {@link #moveToCache} creates are considered.
   *
   * <p>A directory that can't be moved is logged and left behind, so that it doesn't stop the rest
   * of the garbage collection.
   */
  private void deleteOrphanedContents(Path entryDir, Instant cutoff, Path trashDir)
      throws InterruptedException, IOException {
    for (Dirent dirent : entryDir.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY
          || !isContentsDirName(dirent.getName())
          || entryDir.getChild(dirent.getName() + RECORDED_INPUTS_SUFFIX).exists()) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path contentsDir = entryDir.getChild(dirent.getName());
      try {
        FileStatus status = contentsDir.stat(Symlinks.NOFOLLOW);
        // Moving a repo into the cache renames its directory, which updates the ctime but not the
        // mtime. A directory this server already failed to move is known to be garbage, and its
        // ctime may only be recent because moveToTrash made it writable.
        long lastChangedNanos =
            Math.max(status.getLastModifiedTimeNanos(), status.getLastChangeTimeNanos());
        if (unmovableDirs.contains(contentsDir)
            || Instant.ofEpochSecond(0, lastChangedNanos).isBefore(cutoff)) {
          moveToTrash(contentsDir, trashDir);
        }
      } catch (IOException e) {
        logMoveFailure(contentsDir, e);
      }
    }
  }

  /** Returns whether {@code name} is a UUID in the form {@link #moveToCache} names entries. */
  private static boolean isContentsDirName(String name) {
    try {
      return UUID.fromString(name).toString().equals(name);
    } catch (IllegalArgumentException e) {
      return false;
    }
  }

  private void moveToTrash(Path contentsDir, Path trashDir) throws IOException {
    // Moving a directory to another parent directory updates its ".." entry, which requires write
    // permission on it on Unix. Deleting the trash handles read-only directories below it.
    if (!contentsDir.isWritable()) {
      contentsDir.setWritable(true);
    }
    // Use a UUID to avoid clashes.
    contentsDir.renameTo(trashDir.getChild(UUID.randomUUID().toString()));
    unmovableDirs.remove(contentsDir);
  }

  private void logMoveFailure(Path contentsDir, IOException e) {
    if (unmovableDirs.add(contentsDir)) {
      logger.atWarning().withCause(e).log(
          "Could not move repo contents cache directory %s to the trash", contentsDir);
    } else {
      logger.atInfo().withCause(e).log(
          "Could not move repo contents cache directory %s to the trash again", contentsDir);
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
