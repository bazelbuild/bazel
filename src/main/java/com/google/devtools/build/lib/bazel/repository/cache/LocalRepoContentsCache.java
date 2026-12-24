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
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.util.Comparator.comparingLong;
import static java.util.concurrent.TimeUnit.HOURS;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.devtools.build.lib.server.ExecLock;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockAlreadyHeldException;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.OutputStream;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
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
import javax.annotation.concurrent.GuardedBy;

/**
 * A cache directory that stores the contents of fetched repos across different workspaces.
 *
 * <p>The repo contents cache is laid out in two layers below {@link #LAYOUT_DIR}. The first layer
 * is a lookup by "predeclared inputs hash", which is defined as the hash of all predeclared inputs
 * of a repo (such as transitive bzl digest, repo attrs, starlark semantics, etc). Each distinct
 * predeclared inputs hash is its own entry directory in the first layer.
 *
 * <p>Inside each entry directory are pairs of directories and files {@code <UUID,
 * UUID.recorded_inputs>}. The file {@code UUID.recorded_inputs} contains the recorded inputs and
 * their values of a cached repo, and the directory {@code UUID} contains the cached repo contents.
 *
 * <p>On a cache hit (that is, the predeclared inputs hash matches, and recorded inputs are
 * up-to-date), the recorded inputs file has its mtime updated. Cached repos whose recorded inputs
 * file is older than {@code --repo_contents_cache_gc_max_age} are garbage collected, and so are the
 * least recently used ones while the cache is larger than {@code --repo_contents_cache_gc_max_size}
 * or its file system has less free space than {@code --repo_contents_cache_gc_min_free_space}, and
 * contents directories that have no recorded inputs file.
 *
 * <p>While a command runs, its server lists the entries it uses in a lease file in {@link
 * #LEASES_PATH} and holds a shared lock on the lease's lock file. For {@code bazel run}, the lock
 * is then handed over to the client and the program it executes, so the lease lives as long as the
 * program. Garbage collection skips the entries listed in the leases whose lock file is locked.
 * Commands hold the cache-wide lock {@link #LOCK_PATH} shared only while they add to their lease or
 * publish a new entry, and garbage collection holds it shared while it writes a size file. Garbage
 * collection holds it exclusively for one predeclared inputs hash, or in the size pass one
 * deletion, at a time.
 */
public final class LocalRepoContentsCache {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  public static final String RECORDED_INPUTS_SUFFIX = ".recorded_inputs";

  /**
   * The suffix of the file next to a cache entry that holds the total size in bytes of the files in
   * its contents directory. Entries never change once they are in the cache, so garbage collection
   * reads their size from this file instead of walking their contents every time.
   */
  public static final String SIZE_SUFFIX = ".size";

  /**
   * The path to a "lock" file, relative to {@link #LAYOUT_DIR}. Commands hold it shared while they
   * add an entry to their lease or publish a new entry. Garbage collection holds it shared while it
   * writes a size file, and exclusively while it reads the leases and deletes entries.
   */
  public static final String LOCK_PATH = "gc_lock";

  /**
   * The path to a trash directory relative to {@link #LAYOUT_DIR}.
   *
   * <p>Since deleting entire directories could take a bit of time, we create a trash directory
   * where we move the garbage directories to (which should be very fast). Then we can delete this
   * trash directory altogether at the end. Nothing in it is needed any more. This makes the GC
   * process safe against being interrupted in the middle (any undeleted trash will get deleted by
   * the next GC). Also be sure to name this trashDir something that couldn't ever be a predeclared
   * inputs hash (starting with an underscore should suffice).
   */
  public static final String TRASH_PATH = "_trash";

  /**
   * The directory of the leases of running commands, relative to {@link #LAYOUT_DIR}. A lease
   * {@code <ID>} consists of the lock file {@code <ID>.lock}, which everyone who needs the entries
   * holds shared, and the file {@code <ID>.entries}, which lists the entries the command uses as
   * {@code <predeclared inputs hash>/<UUID>}, one per line.
   */
  public static final String LEASES_PATH = "_leases";

  /**
   * The directory below the cache path that holds the entries, the trash, the leases and the lock.
   * A Bazel version without leases would delete entries leased by running commands, so it must not
   * see these entries. It only looks at the directories next to this one, which none of its entries
   * are.
   *
   * <p>Builds that mark the entries in use differently must never share this directory, since each
   * one's garbage collection deletes the entries the other uses. So it is named anew whenever that
   * protocol changes. The layout without such a directory is the first one.
   */
  public static final String LAYOUT_DIR = "v2";

  /**
   * The path to a "lock" file, relative to {@link #LAYOUT_DIR}, that a server holds exclusively
   * while it deletes entries to free disk space. Servers that found the disk low at the same time
   * would otherwise each delete as much as is missing.
   */
  @VisibleForTesting static final String FREE_SPACE_LOCK_PATH = "free_space_lock";

  private static final String LEASE_LOCK_SUFFIX = ".lock";
  private static final String LEASE_ENTRIES_SUFFIX = ".entries";

  /**
   * The suffix that is added to the name of a file next to a cache entry while its content isn't
   * final. The entry's lease protects such a file, so without a lease it is left over from a server
   * that died.
   */
  private static final String STAGED_SUFFIX = ".staged";

  /**
   * Matches the names of entry directories, which are hex-encoded SHA-256 predeclared inputs
   * hashes.
   */
  private static final Pattern ENTRY_DIR_NAME = Pattern.compile("[0-9a-f]{64}");

  @Nullable private Path path;

  /** {@link #path} plus {@link #LAYOUT_DIR}. */
  @Nullable private Path root;

  /** The lease of the running command, if any. */
  @GuardedBy("this")
  @Nullable
  private Lease lease;

  /**
   * The entries of each lease that {@link #handOverLease} returned and that this server still holds
   * the lock of, by the ID of the lease.
   */
  @GuardedBy("this")
  private final Map<String, ImmutableSet<String>> handedOverLeases = new HashMap<>();

  /**
   * The contents directory of the entry that each repo of this server linked the last time it was
   * set up from the cache. This survives changes of the cache path, since Skyframe keeps repos that
   * link into the cache of an earlier path, and a command may set the path more than once.
   */
  private final Map<String, Path> entryOfRepo = new ConcurrentHashMap<>();

  /**
   * Like {@link #entryOfRepo}, but for repos that link to an entry in the layout of older Bazel
   * versions, which has no leases.
   */
  private final Map<String, Path> oldLayoutEntryOfRepo = new ConcurrentHashMap<>();

  /**
   * The cache-wide lock of older Bazel versions, which the running command holds shared, as
   * commands of these versions do, if it uses an entry in their layout. Their garbage collection
   * and that of this version only delete such entries while no command holds the lock.
   */
  @GuardedBy("this")
  @Nullable
  private FileSystemLock oldLayoutLock;

  /**
   * The contents directories this server failed to move to the trash, so that a failure that
   * repeats in every garbage collection is logged as a warning only once.
   */
  private final Set<Path> unmovableDirs = ConcurrentHashMap.newKeySet();

  /**
   * Whether {@link #moveToCache} measures new entries, which only a limit on the cache size or the
   * free disk space needs.
   */
  private volatile boolean measureNewEntries;

  /** Returns how many bytes this process can still write to the file system of a path. */
  @FunctionalInterface
  @VisibleForTesting
  interface UsableSpace {
    long of(Path path) throws IOException;
  }

  private UsableSpace usableSpace = path -> usableSpaceOf(path.getPathFile());

  /**
   * The {@linkplain #root roots} of the caches that {@link #createSizeLimitIdleTask} has to check:
   * those this server added an entry to since their size was last limited, and those that it could
   * not bring below the limit, since running commands or programs used the entries.
   */
  private final Set<Path> cachesToLimit = ConcurrentHashMap.newKeySet();

  /** The lease files of one command, and the entries listed in them. */
  private record Lease(
      String id, Path lockFile, Path entriesFile, FileSystemLock lock, Set<String> entries) {}

  @VisibleForTesting
  void setUsableSpace(UsableSpace usableSpace) {
    this.usableSpace = usableSpace;
  }

  public void setPath(@Nullable Path path) {
    this.path = path;
    this.root = path == null ? null : path.getChild(LAYOUT_DIR);
  }

  @Nullable
  public Path getPath() {
    return path;
  }

  /**
   * Sets whether {@link #moveToCache} measures the size of new entries. Garbage collection measures
   * entries without a stored size when it needs it, so this only saves that work when a limit on
   * the cache size or the free disk space is set.
   */
  public void setMeasureNewEntries(boolean measureNewEntries) {
    this.measureNewEntries = measureNewEntries;
  }

  /** Returns the directory that contains the entries, or null if the cache is disabled. */
  @Nullable
  public Path getEntriesPath() {
    return root;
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

    /** Returns the entry as {@code <predeclared inputs hash>/<UUID>}. */
    private String id() {
      return contentsDir.getParentDirectory().getBaseName() + "/" + contentsDir.getBaseName();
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
    Preconditions.checkState(root != null);
    Path entryDir = root.getRelative(predeclaredInputHash);
    try {
      // Prefer more recently used cache entries over older ones. They're more likely to be
      // up-to-date; plus, if a repo is force-fetched, we want to use the new repo instead of always
      // being stuck with the old one. Since the inputs file is touched on use, we can just sort by
      // mtime. The files may be touched concurrently, so read each mtime once to ensure that the
      // equality relation is consistent.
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
    Preconditions.checkState(root != null);
    Path trashDir = root.getChild(TRASH_PATH);
    trashDir.createDirectoryAndParents();
    return trashDir;
  }

  /**
   * Starts the lease of a command. It lists the entries in this cache that the repos of this server
   * linked in earlier commands, so that garbage collection keeps them while the command runs, since
   * Skyframe may reuse those repos without looking them up again.
   */
  public synchronized void startCommand() throws IOException, InterruptedException {
    Preconditions.checkState(root != null);
    Preconditions.checkState(lease == null, "a command is already running");
    String id = UUID.randomUUID().toString();
    Path leasesDir = root.getChild(LEASES_PATH);
    Path lockFile = leasesDir.getChild(id + LEASE_LOCK_SUFFIX);
    Path entriesFile = leasesDir.getChild(id + LEASE_ENTRIES_SUFFIX);
    Set<String> entries = new HashSet<>();
    for (Path contentsDir : entryOfRepo.values()) {
      if (contentsDir.startsWith(root)) {
        entries.add(contentsDir.relativeTo(root).getPathString());
      }
    }
    try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
      // No other process knows the new lock file yet.
      var lock = FileSystemLock.tryGet(lockFile, LockMode.SHARED);
      try {
        appendLines(entriesFile, entries);
      } catch (IOException e) {
        try {
          lock.close();
          lockFile.delete();
        } catch (IOException cleanupFailure) {
          e.addSuppressed(cleanupFailure);
        }
        throw e;
      }
      lease = new Lease(id, lockFile, entriesFile, lock, entries);
    }
    if (oldLayoutEntryOfRepo.values().stream().anyMatch(dir -> dir.startsWith(path))) {
      lockOldLayout();
    }
  }

  /**
   * Keeps the entries in the layout of older Bazel versions until the running command ends.
   *
   * <p>If that isn't possible, for example since the cache is read-only, the repos still use these
   * entries, since they can't be set up again.
   */
  @GuardedBy("this")
  private void lockOldLayout() throws InterruptedException {
    // Locking it twice fails, and on POSIX this would release the lock this process holds.
    if (lease == null || oldLayoutLock != null) {
      return;
    }
    try {
      oldLayoutLock = FileSystemLock.get(path.getChild(LOCK_PATH), LockMode.SHARED);
    } catch (IOException e) {
      logger.atWarning().withCause(e).log(
          "Could not lock the old layout of the repo contents cache %s", path);
    }
  }

  /**
   * Hands over the lease of the running command, if any, to the program that the client executes
   * after the command. {@link #endCommand}, which must run before the lock is released, then leaves
   * it alone.
   *
   * <p>The returned lock only keeps the lease alive until the client has locked the file. The lease
   * files stay when it is released, since the client and the program don't know about them. Garbage
   * collection deletes them once nobody holds the lock.
   */
  public synchronized ImmutableList<ExecLock> handOverLease() {
    if (lease == null) {
      return ImmutableList.of();
    }
    Lease handedOver = lease;
    handedOverLeases.put(handedOver.id(), ImmutableSet.copyOf(handedOver.entries()));
    return ImmutableList.of(
        new ExecLock() {
          @Override
          public Path file() {
            return handedOver.lockFile();
          }

          @Override
          public void release() {
            // Garbage collection must not open the lock file while this process holds the lock, see
            // LeaseReader, so forget the lease only after the lock is released.
            synchronized (LocalRepoContentsCache.this) {
              closeLeaseLock(handedOver);
              handedOverLeases.remove(handedOver.id());
            }
          }
        });
  }

  private static void closeLeaseLock(Lease lease) {
    try {
      lease.lock().close();
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Could not release the lease %s", lease.lockFile());
    }
  }

  /**
   * Ends the lease of the running command, if any, and marks the entries that the repos of this
   * server link as used.
   *
   * <p>Failing to delete the lease files doesn't fail the command: once the lease lock is released,
   * garbage collection deletes the lease as one of a dead server.
   */
  public synchronized void endCommand() {
    if (lease == null) {
      return;
    }
    // While the lease is live, so that garbage collection always finds the entries either leased or
    // recently used.
    touchLinkedEntries();
    Lease ending = lease;
    lease = null;
    if (oldLayoutLock != null) {
      try {
        oldLayoutLock.close();
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Could not unlock the old repo contents cache layout");
      }
      oldLayoutLock = null;
    }
    if (handedOverLeases.containsKey(ending.id())) {
      return;
    }
    // Garbage collection reads the entries file while it holds the cache-wide lock exclusively. On
    // Windows, a file another process has open can't be deleted, so delete it under the shared
    // lock.
    try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
      deleteLeaseFile(ending.entriesFile());
    } catch (IOException e) {
      logger.atInfo().withCause(e).log("Could not lock the repo contents cache to end the lease");
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    }
    closeLeaseLock(ending);
    // A garbage collection that checks whether the lease is live may have the lock file open.
    deleteLeaseFile(ending.lockFile());
  }

  /**
   * Updates the mtime of the recorded inputs file of each entry in this cache that a repo of this
   * server links. Skyframe reuses these repos without looking them up in the cache again, and
   * garbage collection by size deletes the entries with the oldest mtime first.
   */
  private void touchLinkedEntries() {
    for (Path contentsDir : entryOfRepo.values()) {
      if (contentsDir.startsWith(root)) {
        entryWithContents(contentsDir).touch();
      }
    }
    for (Path contentsDir : oldLayoutEntryOfRepo.values()) {
      if (contentsDir.startsWith(path)) {
        entryWithContents(contentsDir).touch();
      }
    }
  }

  private static void deleteLeaseFile(Path file) {
    try {
      file.delete();
    } catch (IOException e) {
      logger.atInfo().withCause(e).log("Could not delete %s", file);
    }
  }

  /**
   * Adds a cache entry to the lease of the running command, so that garbage collection keeps it
   * until the command ends.
   *
   * @return false if the entry is gone or can't be leased; the caller must then treat it as a miss
   */
  public synchronized boolean useEntry(CandidateRepo candidate) throws InterruptedException {
    Preconditions.checkState(root != null);
    try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
      if (!candidate.recordedInputsFile().exists()) {
        return false;
      }
      addToLease(candidate.id());
      return true;
    } catch (IOException e) {
      logger.atWarning().withCause(e).log(
          "Could not lease repo contents cache entry %s", candidate.contentsDir());
      return false;
    }
  }

  /** Records that a repo of this server links the given cache entry, which the caller leased. */
  public void recordLink(String repoName, CandidateRepo candidate) {
    entryOfRepo.put(repoName, candidate.contentsDir());
  }

  /**
   * Forgets the entry a repo of this server linked, before the repo is set up again, so that later
   * commands don't lease an entry the repo no longer links.
   */
  public void forgetLink(String repoName) {
    entryOfRepo.remove(repoName);
    oldLayoutEntryOfRepo.remove(repoName);
  }

  private static CandidateRepo entryWithContents(Path contentsDir) {
    return CandidateRepo.fromRecordedInputsFile(
        contentsDir.replaceName(contentsDir.getBaseName() + RECORDED_INPUTS_SUFFIX));
  }

  /** Whether a repo can use what it links to in the cache. */
  public enum LinkedEntry {
    /** The repo links to an entry that is now leased, or doesn't link into the cache. */
    USABLE,
    /**
     * The repo links to an entry in the layout of older Bazel versions. It isn't kept from garbage
     * collection, so the repo should be set up again. If that isn't possible, see {@link
     * #useLinkedEntryWithoutFetching}.
     */
    OLD_LAYOUT,
    /**
     * The repo links to an entry that garbage collection deleted or that can't be leased, so it
     * must be set up again.
     */
    UNUSABLE,
  }

  /**
   * Adds the cache entry that {@code repoRoot} links to, if any, to the lease of the running
   * command. This keeps an entry that an earlier server linked and that this server reuses without
   * looking it up.
   */
  public LinkedEntry useLinkedEntry(String repoName, Path repoRoot) throws InterruptedException {
    if (root == null) {
      return LinkedEntry.USABLE;
    }
    PathFragment target;
    try {
      target = repoRoot.readSymbolicLink();
    } catch (IOException e) {
      // Not a symlink, so not a cache entry.
      return LinkedEntry.USABLE;
    }
    if (!target.startsWith(path.asFragment())) {
      return LinkedEntry.USABLE;
    }
    if (!target.startsWith(root.asFragment())) {
      return LinkedEntry.OLD_LAYOUT;
    }
    PathFragment entry = target.relativeTo(root.asFragment());
    if (entry.segmentCount() != 2) {
      return LinkedEntry.UNUSABLE;
    }
    Path contentsDir = root.getRelative(entry);
    var candidate = entryWithContents(contentsDir);
    synchronized (this) {
      try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        // Garbage collection deletes entries while it holds the lock exclusively, so an entry
        // that exists now stays until the lease ends.
        if (!candidate.recordedInputsFile().exists()
            || !contentsDir.isDirectory(Symlinks.NOFOLLOW)) {
          return LinkedEntry.UNUSABLE;
        }
        addToLease(candidate.id());
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Could not lease repo contents cache entry %s", target);
        return LinkedEntry.UNUSABLE;
      }
    }
    entryOfRepo.put(repoName, candidate.contentsDir());
    return LinkedEntry.USABLE;
  }

  /**
   * Like {@link #useLinkedEntry}, but for a repo that can't be set up again because fetching is
   * disabled, so that it also uses an entry in the layout of older Bazel versions. That entry is
   * kept until the running command ends, and during later commands until {@link #forgetLink}.
   *
   * @return whether the repo can use what it links to
   */
  public boolean useLinkedEntryWithoutFetching(String repoName, Path repoRoot)
      throws InterruptedException {
    LinkedEntry linkedEntry = useLinkedEntry(repoName, repoRoot);
    if (linkedEntry != LinkedEntry.OLD_LAYOUT) {
      return linkedEntry == LinkedEntry.USABLE;
    }
    try {
      Path contentsDir = path.getRelative(repoRoot.readSymbolicLink());
      var candidate = entryWithContents(contentsDir);
      synchronized (this) {
        lockOldLayout();
        // Garbage collection may have deleted the entry before the lock was taken.
        if (!candidate.recordedInputsFile().exists() || !contentsDir.isDirectory()) {
          return false;
        }
      }
      oldLayoutEntryOfRepo.put(repoName, contentsDir);
      return true;
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Could not read the link of repo %s", repoName);
      return false;
    }
  }

  /** Adds an entry to the lease. The caller must hold the cache-wide lock shared. */
  @GuardedBy("this")
  private void addToLease(String id) throws IOException {
    if (lease != null && !lease.entries().contains(id)) {
      appendLines(lease.entriesFile(), ImmutableList.of(id));
      lease.entries().add(id);
    }
  }

  private static void appendLines(Path file, Collection<String> lines) throws IOException {
    // Start with a line break, so that a line that a failed append left incomplete never joins
    // the first line of this one. Readers skip empty and incomplete lines.
    var content = new StringBuilder("\n");
    for (String line : lines) {
      content.append(line).append('\n');
    }
    try (OutputStream out = file.getOutputStream(/* append= */ true)) {
      out.write(content.toString().getBytes(ISO_8859_1));
    }
  }

  /**
   * Moves a freshly fetched repo into the contents cache and adds it to the lease of the running
   * command.
   *
   * @return the new cache entry
   */
  public CandidateRepo moveToCache(
      String repoName, Path fetchedRepoDir, Path fetchedRepoMarkerFile, String predeclaredInputHash)
      throws IOException, InterruptedException {
    Preconditions.checkState(root != null);

    Path entryDir = root.getRelative(predeclaredInputHash);
    String uniqueEntryName = UUID.randomUUID().toString();
    Path cacheRecordedInputsFile = entryDir.getChild(uniqueEntryName + RECORDED_INPUTS_SUFFIX);
    Path cacheRepoDir = entryDir.getChild(uniqueEntryName);
    var newEntry = new CandidateRepo(cacheRecordedInputsFile, cacheRepoDir);
    // Measure the repo before changing anything, since this can be interrupted. Without a limit on
    // the cache size or the free disk space, garbage collection doesn't need the size, and measures
    // the entry if a later command sets one.
    long size = -1;
    if (measureNewEntries) {
      try {
        size = treeSize(fetchedRepoDir);
      } catch (IOException e) {
        // Garbage collection measures it.
      }
    }

    // Lease the entry before its contents appear, so that garbage collection neither deletes the
    // entry directory nor collects the contents as left over before the recorded inputs file is in
    // place. Garbage collection deletes empty entry directories only while it holds the lock
    // exclusively.
    synchronized (this) {
      try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        entryDir.createDirectoryAndParents();
        addToLease(newEntry.id());
      }
    }
    // Move the fetched marker file to a temp location, so that if following operations fail, both
    // the fetched repo and the cache locations are considered out-of-date.
    Path temporaryMarker = stagedFile(cacheRecordedInputsFile);
    FileSystemUtils.moveFile(fetchedRepoMarkerFile, temporaryMarker);
    cachesToLimit.add(root);
    try {
      // Now perform the move, and afterwards, restore the marker file.
      try {
        fetchedRepoDir.renameTo(cacheRepoDir);
      } catch (IOException e) {
        cacheRepoDir.createDirectoryAndParents();
        FileSystemUtils.moveTreesBelow(fetchedRepoDir, cacheRepoDir);
      }
      if (size >= 0) {
        try {
          writeSize(newEntry, size);
        } catch (IOException e) {
          // Garbage collection measures it.
          logger.atInfo().withCause(e).log("Could not write %s", sizeFile(newEntry));
        }
      }
      temporaryMarker.renameTo(cacheRecordedInputsFile);
    } catch (IOException e) {
      // Don't keep contents without recorded inputs. If this fails too, garbage collection collects
      // them once the lease has ended.
      try {
        if (cacheRepoDir.exists(Symlinks.NOFOLLOW)) {
          moveToTrash(cacheRepoDir, ensureTrashDir());
        }
        sizeFile(newEntry).delete();
        temporaryMarker.delete();
      } catch (IOException suppressed) {
        e.addSuppressed(suppressed);
      }
      throw e;
    }
    // Set up a symlink at the original fetched repo dir path.
    fetchedRepoDir.deleteTree();
    FileSystemUtils.ensureSymbolicLink(fetchedRepoDir, cacheRepoDir);
    recordLink(repoName, newEntry);
    return newEntry;
  }

  private static Path stagedFile(Path file) {
    return file.replaceName(file.getBaseName() + STAGED_SUFFIX);
  }

  /**
   * Creates a garbage collection {@link IdleTask} that deletes cached repos who are last accessed
   * more than {@code maxAge} ago as well as duplicated repos, with an idle delay of {@code
   * idleDelay}. Repos leased by running commands are kept.
   *
   * @param maxAge the maximum age of cached repos to keep in the cache. If zero, no repo will be
   *     garbage collected due to age.
   * @param maxSize the maximum size in bytes of the cache after garbage collection, which then
   *     deletes the least recently used repos. If zero, the size of the cache is not limited.
   */
  public IdleTask createGcIdleTask(Duration maxAge, long maxSize, Duration idleDelay) {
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
          runGc(maxAge, maxSize);
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  /**
   * Creates an {@link IdleTask} that deletes the least recently used repos until the cache is at
   * most {@code maxSize} bytes, if this server added a repo to it since it last did so, or if it
   * didn't get that far because running commands or programs used the repos.
   *
   * <p>It has no idle delay: servers that run one command after the other or are shut down soon
   * after a command are never idle for long enough to run {@link #createGcIdleTask}. After a
   * command that added nothing to a cache within the limit, it doesn't access the file system.
   * {@link #createGcIdleTask} handles what this can't know about, such as a limit that was lowered.
   */
  public IdleTask createSizeLimitIdleTask(long maxSize) {
    Preconditions.checkState(path != null);
    return new IdleTask() {
      @Override
      public String displayName() {
        return "Repo contents cache size limit";
      }

      @Override
      public Duration delay() {
        return Duration.ZERO;
      }

      @Override
      public void run() throws InterruptedException, IdleTaskException {
        try {
          limitSizeIfNeeded(maxSize);
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  private void limitSizeIfNeeded(long maxSize) throws InterruptedException, IOException {
    if (!cachesToLimit.contains(root)) {
      return;
    }
    Path trashDir = ensureTrashDir();
    if (!isOwnDirectory(trashDir)) {
      return;
    }
    boolean limited =
        collectLeastRecentlyUsed(maxSize, new LeaseReader(root.getChild(LEASES_PATH)), trashDir);
    deleteTrash(trashDir);
    // Only now, so that a run that a new command interrupts is repeated after that command. No
    // command of this server adds entries while its idle tasks run.
    if (limited) {
      cachesToLimit.remove(root);
    }
  }

  /**
   * Creates an {@link IdleTask} that deletes the least recently used repos while the file system of
   * the cache has less than {@code minFreeSpace} bytes left. Repos leased by running commands or
   * by programs that {@code bazel run} started are kept, so the space may stay below that.
   *
   * <p>It has no idle delay: many busy servers can fill a disk within minutes without any of them
   * being idle for long. While enough space is free, it only reads the free space.
   */
  public IdleTask createFreeSpaceIdleTask(long minFreeSpace) {
    Preconditions.checkState(path != null);
    return new IdleTask() {
      @Override
      public String displayName() {
        return "Repo contents cache free disk space check";
      }

      @Override
      public Duration delay() {
        return Duration.ZERO;
      }

      @Override
      public void run() throws InterruptedException, IdleTaskException {
        try {
          freeSpace(minFreeSpace);
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  /**
   * Returns how many bytes this process can still write to the file system of an existing file.
   *
   * <p>This doesn't use {@link java.nio.file.Files#getFileStore}, which fails with "Mount point not
   * found" if the mount of the file isn't listed, as in some containers and chroots.
   *
   * @throws IOException if that is unknown, which must not look like a full disk
   */
  @VisibleForTesting
  static long usableSpaceOf(File file) throws IOException {
    long usable = file.getUsableSpace();
    // Both return 0 on failure.
    if (usable == 0 && file.getTotalSpace() == 0) {
      throw new IOException("Could not determine the free disk space of " + file);
    }
    return usable;
  }

  private void freeSpace(long minFreeSpace) throws InterruptedException, IOException {
    root.createDirectoryAndParents();
    if (usableSpace.of(root) >= minFreeSpace) {
      return;
    }
    try (var freeSpaceLock =
        FileSystemLock.tryGet(root.getChild(FREE_SPACE_LOCK_PATH), LockMode.EXCLUSIVE)) {
      Path trashDir = ensureTrashDir();
      if (!isOwnDirectory(trashDir)) {
        return;
      }
      // An interrupted garbage collection may have left enough there.
      deleteTrash(trashDir);
      long usableAtStart = usableSpace.of(root);
      long missing = missingSpace(minFreeSpace, usableAtStart, usableAtStart, /* deleted= */ 0);
      if (missing == 0) {
        return;
      }
      logger.atInfo().log(
          "Deleting %d bytes of least recently used repo contents cache entries, since less than %d"
              + " bytes are free",
          missing, minFreeSpace);
      long deleted = 0;
      var leases = new LeaseReader(root.getChild(LEASES_PATH));
      for (UsedEntry entry : entriesByLastUse()) {
        long size = collectIfUnused(entry, leases, trashDir);
        if (size == 0) {
          continue;
        }
        // A new command interrupts this, so free the space of each entry before the next one.
        deleteTrash(trashDir);
        deleted += size;
        missing = missingSpace(minFreeSpace, usableAtStart, usableSpace.of(root), deleted);
        if (missing == 0) {
          return;
        }
      }
      logger.atWarning().log(
          "No other repo contents cache entry can be deleted, but %d more bytes are missing to"
              + " have %d bytes free",
          missing, minFreeSpace);
    } catch (LockAlreadyHeldException e) {
      // Another server is freeing space.
    } catch (UnreadableLeaseException e) {
      logger.atWarning().withCause(e).log(
          "Not deleting repo contents cache entries to free disk space, since a lease can't be"
              + " read");
    }
  }

  /**
   * Returns how many more bytes a check for free disk space has to delete.
   *
   * <p>The size of the entries it deleted counts as free even if the free space didn't grow by as
   * much, or a check could delete every entry on a file system that frees space late. The space may
   * also be missing because other processes used it, and the two look the same. So this doesn't
   * carry over to the next check, which starts from the space that is really free. On a file system
   * that frees space late, checks in quick succession thus each delete what is missing.
   *
   * @param usableAtStart the free space before the check deleted entries
   * @param usable the free space now
   * @param deleted the size of the entries the check deleted
   */
  private static long missingSpace(
      long minFreeSpace, long usableAtStart, long usable, long deleted) {
    return usable >= minFreeSpace ? 0 : Math.max(0, minFreeSpace - usableAtStart - deleted);
  }

  /** Returns the current time of the clock that sets the mtimes of the files in the cache. */
  private Instant fileSystemNow() throws IOException {
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    return Instant.ofEpochSecond(0, root.getLastModifiedTimeNanos());
  }

  private void runGc(Duration maxAge, long maxSize) throws InterruptedException, IOException {
    root.createDirectoryAndParents();
    Instant now = fileSystemNow();
    Instant cutoff = maxAge.isZero() ? Instant.MIN : now.minus(maxAge);
    Path trashDir = ensureTrashDir();
    if (!isOwnDirectory(trashDir)) {
      return;
    }
    var leases = new LeaseReader(root.getChild(LEASES_PATH));
    boolean leasesUnreadable = false;
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().startsWith("_")) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path entryDir = root.getChild(dirent.getName());
      // Hold the lock for one predeclared inputs hash only, so that commands never wait long.
      // Commands lease entries while the lock is released, so read the leases each time it is
      // taken.
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          Set<String> leased = leases.read();
          collect(entryDir, cutoff, leased, trashDir);
          deleteOrphans(entryDir, leased, trashDir);
          deleteIfUnused(entryDir, leases.leasedHashes());
        } catch (UnreadableLeaseException e) {
          // Any entry may be in use, so don't collect any in this run.
          logger.atWarning().withCause(e).log(
              "Not collecting repo contents cache entries, since a lease can't be read");
          leasesUnreadable = true;
          break;
        } catch (FileNotFoundException e) {
          // Another garbage collection deleted the empty entry directory.
        }
      }
    }
    if (maxSize > 0 && !leasesUnreadable) {
      collectLeastRecentlyUsed(maxSize, leases, trashDir);
    }
    deleteTrash(trashDir);
    collectOldLayout(cutoff);
  }

  /**
   * Moves the old and duplicate entries of one predeclared inputs hash to the trash, except those
   * in {@code leased}. The caller must hold the cache-wide lock exclusively.
   */
  private void collect(Path entryDir, Instant cutoff, Set<String> leased, Path trashDir)
      throws InterruptedException, IOException {
    HashFunction sha256 = DigestHashFunction.SHA256.getHashFunction();
    // Sort all recorded input files by descending mtime, so that deduplication keeps around the
    // most recent entry. Read each mtime once: the commands of other servers touch entries they use
    // without holding the lock, and sorting by keys that change can throw.
    var mtimes = new HashMap<Path, Long>();
    var recordedInputsFiles =
        entryDir.getDirectoryEntries().stream()
            .filter(file -> file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX))
            .sorted(
                comparingLong(
                        (Path file) ->
                            mtimes.computeIfAbsent(
                                file, LocalRepoContentsCache::getLastModifiedTimeOrZero))
                    .reversed())
            .collect(toImmutableList());
    var seen = new HashSet<HashCode>();
    for (Path recordedInputsFile : recordedInputsFiles) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      var candidate = CandidateRepo.fromRecordedInputsFile(recordedInputsFile);
      // In addition to deleting old entries, also remove identical entries. These may be created
      // when multiple Bazel servers fetch the same repo at the same time. The servers that have
      // their referenced entry deleted will roll over to the next entry on the next build.
      boolean duplicate;
      try {
        duplicate = !seen.add(sha256.hashBytes(FileSystemUtils.readContent(recordedInputsFile)));
      } catch (FileNotFoundException e) {
        continue;
      }
      if (leased.contains(candidate.id())) {
        continue;
      }
      if (Instant.ofEpochSecond(0, getLastModifiedTimeOrZero(recordedInputsFile)).isBefore(cutoff)
          || duplicate) {
        deleteEntry(candidate, trashDir);
      }
    }
  }

  /**
   * Deletes an entry. The caller must hold the cache-wide lock exclusively.
   *
   * @return whether this moved the contents to the trash; if not, they may still take up space
   */
  @CanIgnoreReturnValue
  private boolean deleteEntry(CandidateRepo candidate, Path trashDir) throws IOException {
    candidate.recordedInputsFile().delete();
    try {
      sizeFile(candidate).delete();
    } catch (IOException e) {
      // The orphan pass deletes it later.
      logger.atInfo().withCause(e).log("Could not delete %s", sizeFile(candidate));
    }
    try {
      moveToTrash(candidate.contentsDir(), trashDir);
      return true;
    } catch (FileNotFoundException e) {
      // Already deleted.
    } catch (IOException e) {
      // Don't stop the garbage collection. The orphan pass collects the contents later.
      logMoveFailure(candidate.contentsDir(), e);
    }
    return false;
  }

  /**
   * Moves the contents directories of one predeclared inputs hash that have no recorded inputs file
   * to the trash and deletes staged files and size files without an entry, except those of the
   * entries in {@code leased}. They are left behind by a move into the cache that failed or whose
   * server died, or by a garbage collection that couldn't move the contents to the trash: {@link
   * #moveToCache} leases an entry before it creates anything. Only files and directories named like
   * those {@link #moveToCache} creates are considered. The caller must hold the cache-wide lock
   * exclusively.
   */
  private void deleteOrphans(Path entryDir, Set<String> leased, Path trashDir)
      throws InterruptedException, IOException {
    for (Dirent dirent : entryDir.readdir(Symlinks.NOFOLLOW)) {
      String name = dirent.getName();
      // The name of a UUID directory has no extension, that of a file next to it has.
      int extension = name.indexOf('.');
      String uuid = extension < 0 ? name : name.substring(0, extension);
      if (!isContentsDirName(uuid) || leased.contains(entryDir.getBaseName() + "/" + uuid)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path orphan = entryDir.getChild(name);
      boolean hasEntry = entryDir.getChild(uuid + RECORDED_INPUTS_SUFFIX).exists();
      if (dirent.getType() == Dirent.Type.FILE
          && (name.endsWith(STAGED_SUFFIX) || (name.endsWith(SIZE_SUFFIX) && !hasEntry))) {
        try {
          orphan.delete();
        } catch (IOException e) {
          logger.atInfo().withCause(e).log("Could not delete %s", orphan);
        }
      } else if (dirent.getType() == Dirent.Type.DIRECTORY && extension < 0 && !hasEntry) {
        try {
          moveToTrash(orphan, trashDir);
        } catch (FileNotFoundException e) {
          // Already deleted.
        } catch (IOException e) {
          logMoveFailure(orphan, e);
        }
      }
    }
  }

  /**
   * Deletes the directory of one predeclared inputs hash if it is empty and no entry in it is
   * leased. A command leases an entry while it holds the cache-wide lock shared, in the same
   * critical section in which it creates the directory, so the caller must hold that lock
   * exclusively.
   */
  private static void deleteIfUnused(Path entryDir, Set<String> leasedHashes) {
    if (leasedHashes.contains(entryDir.getBaseName())) {
      return;
    }
    try {
      if (entryDir.getDirectoryEntries().isEmpty()) {
        entryDir.delete();
      }
    } catch (IOException e) {
      logger.atInfo().withCause(e).log("Could not delete %s", entryDir);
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

  /**
   * Moves a contents directory to the trash. Moving a directory to another parent directory updates
   * its ".." entry, which requires write permission on it on Unix, so make it writable first.
   * Deleting the trash handles read-only directories below it.
   */
  private void moveToTrash(Path contentsDir, Path trashDir) throws IOException {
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

  /** Deletes the entries garbage collection moved to the trash. */
  private static void deleteTrash(Path trashDir) throws InterruptedException, IOException {
    for (Path trashEntry : trashDir.getDirectoryEntries()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try {
        trashEntry.deleteTree();
      } catch (IOException e) {
        // Another garbage collection may be deleting it.
        logger.atInfo().withCause(e).log("Could not delete %s", trashEntry);
      }
    }
  }

  /**
   * Returns whether garbage collection may move files to and delete files from a directory of the
   * cache, or creates it as it doesn't exist. If it is a symlink, what is in it may be someone
   * else's, and moving entries there may not free any space in the cache.
   */
  private static boolean isOwnDirectory(Path dir) throws IOException {
    if (!dir.exists(Symlinks.NOFOLLOW) || dir.isDirectory(Symlinks.NOFOLLOW)) {
      return true;
    }
    logger.atWarning().atMostEvery(1, HOURS).log(
        "Not collecting repo contents cache entries, since %s isn't a directory", dir);
    return false;
  }

  /**
   * Deletes the entries of the layout older Bazel versions use, next to {@link #LAYOUT_DIR}, by
   * age, and their contents directories without recorded inputs. As they do, it holds the old
   * cache-wide lock exclusively, which their commands hold shared from start to end.
   */
  private void collectOldLayout(Instant cutoff) throws InterruptedException, IOException {
    List<String> oldEntryDirs = new ArrayList<>();
    for (Dirent dirent : path.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() == Dirent.Type.DIRECTORY && !dirent.getName().equals(LAYOUT_DIR)) {
        oldEntryDirs.add(dirent.getName());
      }
    }
    if (oldEntryDirs.isEmpty()) {
      return;
    }
    Path oldLock = path.getChild(LOCK_PATH);
    Path oldTrash = path.getChild(TRASH_PATH);
    if (!isOwnDirectory(oldTrash)) {
      return;
    }
    for (String name : oldEntryDirs) {
      if (name.equals(TRASH_PATH)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try (var lock = FileSystemLock.tryGet(oldLock, LockMode.EXCLUSIVE)) {
        oldTrash.createDirectoryAndParents();
        Path entryDir = path.getChild(name);
        if (!cutoff.equals(Instant.MIN)) {
          collect(entryDir, cutoff, ImmutableSet.of(), oldTrash);
        }
        // Only look for orphans in directories that the old layout creates. Any other directory,
        // such as one of a different layout sharing this root, is not ours to delete.
        if (ENTRY_DIR_NAME.matcher(name).matches()) {
          deleteOrphans(entryDir, ImmutableSet.of(), oldTrash);
        }
      } catch (LockAlreadyHeldException e) {
        // An older server is running a command, or a newer one that uses an old entry.
        return;
      }
    }
    if (!oldTrash.exists()) {
      return;
    }
    Collection<Path> trashEntries;
    try (var lock = FileSystemLock.tryGet(oldLock, LockMode.EXCLUSIVE)) {
      // Older servers stage marker files in the trash during a command, so only delete what is
      // there while none runs one.
      trashEntries = oldTrash.getDirectoryEntries();
    } catch (LockAlreadyHeldException e) {
      return;
    }
    for (Path trashEntry : trashEntries) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      trashEntry.deleteTree();
    }
  }

  /**
   * Reads the entries of the live leases. A lease whose lock file isn't held belongs to a dead
   * server, or to a program that has exited, and is deleted.
   */
  private final class LeaseReader {
    private final Path leasesDir;
    private final Map<String, Long> sizes = new HashMap<>();
    private final Map<String, ImmutableSet<String>> entries = new HashMap<>();

    /**
     * The entries of each live lease that {@link #leased} was built from. Each set is cached until
     * its entries file changes, so comparing them by identity tells whether the union changed.
     */
    private List<ImmutableSet<String>> sources = ImmutableList.of();

    /** All leased entries, and the predeclared inputs hashes they belong to. */
    private ImmutableSet<String> leased = ImmutableSet.of();

    private ImmutableSet<String> leasedHashes = ImmutableSet.of();

    /** The entries of this server's lease, cached while it doesn't change. */
    @Nullable private String ownId;

    private ImmutableSet<String> ownEntries = ImmutableSet.of();

    LeaseReader(Path leasesDir) {
      this.leasesDir = leasesDir;
    }

    /**
     * Returns the entries of the live leases. Must be called with the cache-wide lock held
     * exclusively. Under that lock, commands can't add to their leases, so the result stays valid
     * until the lock is released.
     */
    Set<String> read() throws IOException, UnreadableLeaseException {
      var current = new ArrayList<ImmutableSet<String>>();
      var ownIds = new HashSet<String>();
      synchronized (LocalRepoContentsCache.this) {
        ownIds.addAll(handedOverLeases.keySet());
        current.addAll(handedOverLeases.values());
        if (lease == null) {
          ownId = null;
          ownEntries = ImmutableSet.of();
        } else if (!lease.id().equals(ownId) || lease.entries().size() != ownEntries.size()) {
          // Entries are only ever added to a lease.
          ownId = lease.id();
          ownEntries = ImmutableSet.copyOf(lease.entries());
        }
      }
      if (ownId != null) {
        ownIds.add(ownId);
      }
      current.add(ownEntries);
      readLiveLeases(ownIds, current);
      if (!sameSets(current, sources)) {
        var union = ImmutableSet.<String>builder();
        current.forEach(union::addAll);
        leased = union.build();
        leasedHashes =
            leased.stream().map(id -> id.substring(0, id.indexOf('/'))).collect(toImmutableSet());
        sources = current;
      }
      return leased;
    }

    /** Returns the predeclared inputs hashes of the entries {@link #read} returned last. */
    Set<String> leasedHashes() {
      return leasedHashes;
    }

    private static boolean sameSets(List<ImmutableSet<String>> a, List<ImmutableSet<String>> b) {
      if (a.size() != b.size()) {
        return false;
      }
      for (int i = 0; i < a.size(); i++) {
        if (a.get(i) != b.get(i)) {
          return false;
        }
      }
      return true;
    }

    /** Adds the entries of each live lease that isn't in {@code ownIds} to {@code leased}. */
    private void readLiveLeases(Set<String> ownIds, List<ImmutableSet<String>> leased)
        throws IOException, UnreadableLeaseException {
      Collection<Path> files;
      try {
        files = leasesDir.getDirectoryEntries();
      } catch (FileNotFoundException e) {
        return;
      }
      var ids = new HashSet<String>();
      for (Path file : files) {
        String name = file.getBaseName();
        if (name.endsWith(LEASE_LOCK_SUFFIX)) {
          ids.add(name.substring(0, name.length() - LEASE_LOCK_SUFFIX.length()));
        }
      }
      for (Path file : files) {
        String name = file.getBaseName();
        // A command creates the lock file before the entries file, and deletes the entries file
        // first under the cache-wide lock shared. An entries file without a lock file is left
        // behind by a command that couldn't take that lock when it ended.
        if (name.endsWith(LEASE_ENTRIES_SUFFIX)
            && !ids.contains(name.substring(0, name.length() - LEASE_ENTRIES_SUFFIX.length()))) {
          try {
            file.delete();
          } catch (IOException e) {
            logger.atInfo().withCause(e).log("Could not delete the lease %s", file);
          }
        }
      }
      for (String id : ids) {
        Path lockFile = leasesDir.getChild(id + LEASE_LOCK_SUFFIX);
        if (ownIds.contains(id)) {
          // This process holds the lock. Trying to take it again fails, and on POSIX closing the
          // lock file afterwards would release the lock this process holds, so other servers
          // would take the lease for a dead one and collect its entries.
          continue;
        }
        Path entriesFile = leasesDir.getChild(id + LEASE_ENTRIES_SUFFIX);
        try (var lock = FileSystemLock.tryGet(lockFile, LockMode.EXCLUSIVE)) {
          // Nobody uses the lease any more.
        } catch (LockAlreadyHeldException e) {
          leased.add(readEntries(id, entriesFile));
          continue;
        } catch (IOException e) {
          // For example, the lock file belongs to another user and can't be opened for writing.
          // Whether the lease is in use is unknown, so keep its entries.
          logger.atInfo().withCause(e).log("Could not check the lease %s", lockFile);
          leased.add(readEntries(id, entriesFile));
          continue;
        }
        try {
          entriesFile.delete();
          lockFile.delete();
        } catch (IOException e) {
          logger.atInfo().withCause(e).log("Could not delete the lease %s", lockFile);
        }
      }
    }

    /** Reads an entries file, which only grows while its lease is live. */
    private ImmutableSet<String> readEntries(String id, Path entriesFile)
        throws UnreadableLeaseException {
      try {
        long size = entriesFile.getFileSize();
        if (!Long.valueOf(size).equals(sizes.get(id))) {
          String content = new String(FileSystemUtils.readContent(entriesFile), ISO_8859_1);
          // A failed append can leave an incomplete line.
          entries.put(id, content.lines().filter(LeaseReader::isEntryId).collect(toImmutableSet()));
          sizes.put(id, size);
        }
        return entries.get(id);
      } catch (FileNotFoundException e) {
        // The command is ending.
        return ImmutableSet.of();
      } catch (IOException e) {
        throw new UnreadableLeaseException(entriesFile, e);
      }
    }

    /** Returns whether a line of an entries file is a whole {@code <hash>/<UUID>}. */
    private static boolean isEntryId(String line) {
      int slash = line.indexOf('/');
      return slash >= 0
          && ENTRY_DIR_NAME.matcher(line.substring(0, slash)).matches()
          && isContentsDirName(line.substring(slash + 1));
    }
  }

  /**
   * Thrown when the entries of a lease that may be live can't be read, for example because another
   * user created it without read permission for others. Garbage collection then can't tell which
   * entries are in use, so the safe choice is to collect none while the lease exists. A lease whose
   * lock file can't be opened either is kept until its owner or an administrator deletes it.
   */
  private static final class UnreadableLeaseException extends Exception {
    UnreadableLeaseException(Path entriesFile, IOException cause) {
      super("Could not read the lease " + entriesFile, cause);
    }
  }

  /** An entry and when it was last used. */
  private record UsedEntry(CandidateRepo candidate, long mtimeNanos) {}

  /** Returns the entries, least recently used first. */
  private List<UsedEntry> entriesByLastUse() throws InterruptedException, IOException {
    var entries = new ArrayList<UsedEntry>();
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().startsWith("_")) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Collection<Path> files;
      try {
        files = root.getChild(dirent.getName()).getDirectoryEntries();
      } catch (FileNotFoundException e) {
        continue;
      }
      for (Path file : files) {
        if (file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
          entries.add(
              new UsedEntry(
                  CandidateRepo.fromRecordedInputsFile(file), getLastModifiedTimeOrZero(file)));
        }
      }
    }
    entries.sort(comparingLong(UsedEntry::mtimeNanos));
    return entries;
  }

  /**
   * Moves an entry to the trash, unless a running command leases it or it was used since it was
   * listed.
   *
   * @return the size of the entry, or 0 if this didn't move it
   */
  private long collectIfUnused(UsedEntry entry, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException, UnreadableLeaseException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    long size;
    try {
      size = getSize(entry.candidate());
    } catch (IOException e) {
      // Deleted by another garbage collection while measuring it.
      return 0;
    }
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
        if (!entry.candidate().recordedInputsFile().exists()) {
          // Another garbage collection deleted it.
          return 0;
        }
        return deleteIfUnleasedAndUnused(
            new SizedEntry(
                entry.candidate(), entry.mtimeNanos(), size, /* oldLayout= */ false),
            leases.read(),
            leases,
            trashDir);
      }
    }
  }

  private record SizedEntry(
      CandidateRepo candidate, long mtimeNanos, long size, boolean oldLayout) {}

  /**
   * Moves the least recently used entries to the trash until the cache is at most {@code maxSize}
   * bytes. Entries leased by running commands are kept, and so are entries used since they were
   * measured.
   *
   * <p>The entries that older Bazel versions keep next to {@link #LAYOUT_DIR} count too. As in
   * {@link #collectOldLayout}, they are only deleted while no command holds the old lock.
   *
   * @return whether the cache is within the limit now. If not, entries were in use, and running
   *     this again after that may delete them.
   */
  private boolean collectLeastRecentlyUsed(long maxSize, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    var entries = new ArrayList<SizedEntry>();
    addSizedEntries(root, /* oldLayout= */ false, entries);
    addSizedEntries(path, /* oldLayout= */ true, entries);
    long total = entries.stream().mapToLong(SizedEntry::size).sum();
    entries.sort(comparingLong(SizedEntry::mtimeNanos));
    // What the entries of the old layout that weren't deleted add to the total.
    long oldLayoutTotal =
        entries.stream().filter(SizedEntry::oldLayout).mapToLong(SizedEntry::size).sum();
    boolean oldLayoutInUse = false;
    Set<String> leased = ImmutableSet.of();
    for (SizedEntry entry : entries) {
      if (total <= maxSize) {
        break;
      }
      // Leases only end while the lock is released, so an entry that was leased when the lock was
      // last held may only be kept for longer by skipping it.
      if (leased.contains(entry.candidate().id()) || (entry.oldLayout() && oldLayoutInUse)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      // As in runGc, release the lock after each deletion.
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          leased = leases.read();
          FileSystemLock oldLock = null;
          if (entry.oldLayout()) {
            try {
              oldLock = FileSystemLock.tryGet(path.getChild(LOCK_PATH), LockMode.EXCLUSIVE);
            } catch (IOException e) {
              // A command uses the old layout, or the lock can't be used, for example since it
              // belongs to another user. So these entries stay for now. Don't count them, or
              // newer entries of the current layout would be deleted in their place.
              if (!(e instanceof LockAlreadyHeldException)) {
                logger.atInfo().withCause(e).log(
                    "Not limiting the size of the old layout of the repo contents cache %s", path);
              }
              oldLayoutInUse = true;
              total -= oldLayoutTotal;
              continue;
            }
          }
          try (var heldOldLock = oldLock) {
            long freed = deleteIfUnleasedAndUnused(entry, leased, leases, trashDir);
            total -= freed;
            if (entry.oldLayout()) {
              oldLayoutTotal -= freed;
            }
          }
        } catch (UnreadableLeaseException e) {
          logger.atWarning().withCause(e).log(
              "Not limiting the repo contents cache size, since a lease can't be read");
          return false;
        }
      }
    }
    return total <= maxSize && !oldLayoutInUse;
  }

  /** Measures the entries in {@code layoutDir}, which is {@link #root} or {@link #path}. */
  private void addSizedEntries(
      Path layoutDir, boolean oldLayout, List<SizedEntry> entries)
      throws InterruptedException, IOException {
    for (Dirent dirent : layoutDir.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY
          || !ENTRY_DIR_NAME.matcher(dirent.getName()).matches()) {
        continue;
      }
      Collection<Path> files;
      try {
        files = layoutDir.getChild(dirent.getName()).getDirectoryEntries();
      } catch (FileNotFoundException e) {
        continue;
      }
      for (Path file : files) {
        if (!file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
          continue;
        }
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        var candidate = CandidateRepo.fromRecordedInputsFile(file);
        long mtimeNanos = getLastModifiedTimeOrZero(file);
        try {
          entries.add(
              new SizedEntry(candidate, mtimeNanos, getSize(candidate), oldLayout));
        } catch (IOException e) {
          // Deleted by another garbage collection while measuring it.
        }
      }
    }
  }

  /**
   * Deletes an entry that no lease lists and that wasn't used since it was measured. The caller
   * must hold the cache-wide lock exclusively.
   *
   * @return by how much the size of the cache went down
   */
  private long deleteIfUnleasedAndUnused(
      SizedEntry entry, Set<String> leased, LeaseReader leases, Path trashDir) throws IOException {
    var candidate = entry.candidate();
    if (leased.contains(candidate.id())) {
      return 0;
    }
    FileStatus status = candidate.recordedInputsFile().statIfFound();
    if (status == null) {
      // Another garbage collection deleted it, so its size no longer counts.
      return entry.size();
    }
    if (status.getLastModifiedTimeNanos() != entry.mtimeNanos()) {
      // Used since it was measured.
      return 0;
    }
    boolean moved = deleteEntry(candidate, trashDir);
    deleteIfUnused(candidate.contentsDir().getParentDirectory(), leases.leasedHashes());
    return moved ? entry.size() : 0;
  }

  private static Path sizeFile(CandidateRepo candidate) {
    return candidate.contentsDir().replaceName(candidate.contentsDir().getBaseName() + SIZE_SUFFIX);
  }

  /**
   * Returns the size of an entry from its size file. An entry without one, such as one an older
   * version of this cache created, is measured once and the size file written.
   */
  private long getSize(CandidateRepo candidate)
      throws InterruptedException, IOException {
    try {
      return Long.parseLong(
          new String(FileSystemUtils.readContent(sizeFile(candidate)), ISO_8859_1).trim());
    } catch (IOException | NumberFormatException e) {
      // Not written yet.
    }
    long size = treeSize(candidate.contentsDir());
    // Garbage collection deletes the size file with its entry while it holds the cache-wide lock
    // exclusively, so writing it under the lock shared, only while the entry exists, leaves no size
    // file behind.
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        if (candidate.recordedInputsFile().exists()) {
          writeSize(candidate, size);
        }
      } catch (IOException e) {
        logger.atInfo().withCause(e).log("Could not write %s", sizeFile(candidate));
      }
    }
    return size;
  }

  /**
   * Writes the size file of an entry. Readers don't hold the cache-wide lock, so the file is
   * staged next to it and then renamed into place. The caller must hold that lock shared or have
   * leased the entry, so that garbage collection doesn't delete the staged file meanwhile. Servers
   * that measure the same entry at the same time write the same content.
   */
  private static void writeSize(CandidateRepo candidate, long size) throws IOException {
    Path staged = stagedFile(sizeFile(candidate));
    FileSystemUtils.writeContentAsLatin1(staged, Long.toString(size));
    try {
      staged.renameTo(sizeFile(candidate));
    } catch (IOException e) {
      try {
        staged.delete();
      } catch (IOException suppressed) {
        e.addSuppressed(suppressed);
      }
      throw e;
    }
  }

  /**
   * Returns the total size of the files below {@code dir}, without following symlinks. Hard-linked
   * files are counted in full.
   */
  private static long treeSize(Path dir) throws InterruptedException, IOException {
    long size = 0;
    var pending = new ArrayDeque<Path>();
    pending.add(dir);
    while (!pending.isEmpty()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path current = pending.remove();
      FileStatus status = current.statIfFound(Symlinks.NOFOLLOW);
      if (status == null) {
        continue;
      }
      if (status.isDirectory()) {
        pending.addAll(current.getDirectoryEntries());
      } else {
        size += status.getSize();
      }
    }
    return size;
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
