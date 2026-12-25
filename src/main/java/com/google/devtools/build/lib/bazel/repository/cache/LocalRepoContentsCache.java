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

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.common.hash.HashFunction;
import com.google.common.hash.Hasher;
import com.google.common.io.ByteArrayDataOutput;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventHandler;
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
import com.google.devtools.build.lib.vfs.bazel.BazelHashFunctions;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.FileTime;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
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
 * least recently used ones while the cache is larger than {@code
 * --repo_contents_cache_gc_max_size}, and contents directories that have no recorded inputs file.
 *
 * <p>While a command runs, its server lists the entries it uses in a lease file in {@link
 * #LEASES_PATH} and holds a shared lock on the lease's lock file. For {@code bazel run}, the lock
 * is then handed over to the client and the program it executes, so the lease lives as long as the
 * program. Garbage collection skips the entries listed in the leases whose lock file is locked.
 * Commands hold the cache-wide lock {@link #LOCK_PATH} shared only while they add to their lease or
 * publish a new entry, and garbage collection holds it shared while it writes a size file. Garbage
 * collection holds it exclusively for one predeclared inputs hash, or in the size pass one
 * deletion, at a time.
 *
 * <p>With {@code --experimental_repo_contents_cache_read_only}, the directories and files of a repo
 * are made read-only when it is moved into the cache. Such entries are kept in their own entry
 * directories, apart from writable ones. Garbage collection then makes entries with identical
 * read-only contents share one copy in {@link #SHARED_CONTENTS_DIR}, which their contents directory
 * becomes a symlink to: a change to a .bzl file that a repo rule loads changes the predeclared
 * inputs hash of its repos, even if it doesn't change what they contain. Leased entries keep their
 * own contents until the lease ends. A shared copy is deleted once no entry links it.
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
   * The directory, relative to {@link #LAYOUT_DIR}, of the contents that entries share, each named
   * after the digest of what it contains, and the size file of each.
   */
  public static final String SHARED_CONTENTS_DIR = "_shared";

  /**
   * The suffix of the file next to a cache entry that remembers the digest of its read-only
   * contents; see {@link #hashContents}.
   */
  private static final String CONTENTS_DIGEST_SUFFIX = ".contents_digest";

  /**
   * The suffix of the name that garbage collection gives to the contents directory of an entry
   * while it replaces it with a symlink to identical shared contents.
   */
  private static final String UNSHARED_CONTENTS_SUFFIX = ".unshared";

  /** The hash function that names shared contents: BLAKE3, unless this Bazel was built without. */
  private static final DigestHashFunction CONTENTS_HASH =
      BazelHashFunctions.BLAKE3 != null ? BazelHashFunctions.BLAKE3 : DigestHashFunction.SHA256;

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

  private boolean readOnlyRequested;

  /**
   * Whether read-only entries are used: they were requested and the cache's file system can make
   * them read-only. Otherwise a change of the flag would only refetch repos into a second, equally
   * writable entry.
   */
  private boolean readOnly;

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

  /** Whether {@link #moveToCache} measures new entries, which only a size limit needs. */
  private volatile boolean measureNewEntries;

  /**
   * The {@linkplain #root roots} of the caches that {@link #createSizeLimitIdleTask} has to check:
   * those this server added an entry to since their size was last limited, and those that it could
   * not bring below the limit, since running commands or programs used the entries.
   */
  private final Set<Path> cachesToLimit = ConcurrentHashMap.newKeySet();

  /** The lease files of one command, and the entries listed in them. */
  private record Lease(
      String id, Path lockFile, Path entriesFile, FileSystemLock lock, Set<String> entries) {}

  public void setPath(@Nullable Path path) {
    this.path = path;
    this.root = path == null ? null : path.getChild(LAYOUT_DIR);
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
      return root.getChild(predeclaredInputHash);
    }
    return root.getChild(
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
    Preconditions.checkState(root != null);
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

  /**
   * Sets whether {@link #moveToCache} measures the size of new entries. Garbage collection measures
   * entries without a stored size when it needs it, so this only saves that work when a size limit
   * is set.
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
    Path entryDir = getEntryDir(predeclaredInputHash);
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
      // An entry without contents, or whose contents link shared contents that are gone, is left
      // by a garbage collection that died while it made the entry share its contents. Garbage
      // collection deletes it.
      if (!candidate.recordedInputsFile().exists() || !candidate.contentsDir().isDirectory()) {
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
        // that exists now stays until the lease ends. Its contents may be a symlink to shared
        // contents, which are kept while an entry links them.
        if (!candidate.recordedInputsFile().exists() || !contentsDir.isDirectory()) {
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
   * @param eventHandler receives a warning if the repo should be made read-only but can't be
   * @return the new cache entry
   */
  public CandidateRepo moveToCache(
      String repoName,
      Path fetchedRepoDir,
      Path fetchedRepoMarkerFile,
      String predeclaredInputHash,
      EventHandler eventHandler)
      throws IOException, InterruptedException {
    Preconditions.checkState(root != null);

    Path entryDir = getEntryDir(predeclaredInputHash);
    String uniqueEntryName = UUID.randomUUID().toString();
    Path cacheRecordedInputsFile = entryDir.getChild(uniqueEntryName + RECORDED_INPUTS_SUFFIX);
    Path cacheRepoDir = entryDir.getChild(uniqueEntryName);
    var newEntry = new CandidateRepo(cacheRecordedInputsFile, cacheRepoDir);
    // Measure the repo before changing anything, since this can be interrupted. Without a size
    // limit, garbage collection doesn't need the size, and measures the entry if a later command
    // sets one.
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
      if (readOnly) {
        // Before the marker file makes the entry visible to other servers.
        makeReadOnly(cacheRepoDir, fetchedRepoDir.getBaseName(), eventHandler);
      }
      if (size >= 0) {
        try {
          writeSideFile(sizeFile(newEntry), Long.toString(size));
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
   * Removes every write permission from the directories and files of a new cache entry, so that
   * writes through the symlink to it fail instead of changing it for every workspace, and so that
   * garbage collection can share its contents with identical entries. If that fails, restores the
   * permissions it changed and reports a warning: the entry is still correct, just not protected.
   */
  private static void makeReadOnly(Path contentsDir, String repoName, EventHandler eventHandler) {
    var changed = new LinkedHashMap<Path, Integer>();
    try {
      makeTreeReadOnly(contentsDir, changed);
    } catch (IOException e) {
      int stillReadOnly = 0;
      for (var pathAndMode : changed.entrySet()) {
        try {
          setUnixMode(pathAndMode.getKey(), pathAndMode.getValue());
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

  private static void makeTreeReadOnly(Path dir, Map<Path, Integer> changed) throws IOException {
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

  private static void clearWritable(Path path, boolean isFile, Map<Path, Integer> changed)
      throws IOException {
    Map<String, Object> attributes =
        Files.readAttributes(
            path.getFileSystem().getNioPath(path.asFragment()),
            "unix:mode,nlink",
            LinkOption.NOFOLLOW_LINKS);
    int mode = (int) attributes.get("mode") & 07777;
    // A file with other links, such as one that --experimental_repository_cache_hardlinks linked
    // from the repository cache, shares its permissions with them.
    if ((mode & 0222) == 0 || (isFile && (int) attributes.get("nlink") > 1)) {
      return;
    }
    setUnixMode(path, mode & ~0222);
    changed.put(path, mode);
  }

  /**
   * Sets all permissions of a path. {@link Path#chmod} sets only those of the owner on file systems
   * without native support, such as {@link com.google.devtools.build.lib.vfs.JavaIoFileSystem}.
   */
  private static void setUnixMode(Path path, int mode) throws IOException {
    Files.setAttribute(
        path.getFileSystem().getNioPath(path.asFragment()),
        "unix:mode",
        mode,
        LinkOption.NOFOLLOW_LINKS);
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
    if (!isOwnDirectory(trashDir) || !isOwnDirectory(sharedContentsDir())) {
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

  private void runGc(Duration maxAge, long maxSize) throws InterruptedException, IOException {
    root.createDirectoryAndParents();
    Instant now = fileSystemNow();
    Instant cutoff = maxAge.isZero() ? Instant.MIN : now.minus(maxAge);
    Path trashDir = ensureTrashDir();
    if (!isOwnDirectory(trashDir) || !isOwnDirectory(sharedContentsDir())) {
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
    if (!leasesUnreadable) {
      if (readOnly) {
        shareIdenticalContents(leases, trashDir);
      }
      deleteUnusedSharedContents(leases, trashDir);
    }
    if (maxSize > 0 && !leasesUnreadable) {
      collectLeastRecentlyUsed(maxSize, leases, trashDir);
    }
    deleteTrash(trashDir);
    collectOldLayout(cutoff);
  }

  /**
   * Returns the current time of the file system of the cache, which may differ from that of this
   * host, as the mtime of {@link #root} after touching it.
   */
  private Instant fileSystemNow() throws IOException {
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    return Instant.ofEpochSecond(0, root.getLastModifiedTimeNanos());
  }

  /**
   * Returns the time to pass to {@link #deleteSharedContents} for a count of links that starts now.
   * It is read under the cache-wide lock, which a garbage collection holds exclusively to update
   * the mtime of shared contents and link them: either the count sees the link, or the mtime is at
   * least this time.
   */
  private Instant linkCountStart() throws InterruptedException, IOException {
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        return fileSystemNow();
      }
    }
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
      // An entry without contents is left by a garbage collection that died while it made the
      // entry share its contents.
      if (Instant.ofEpochSecond(0, getLastModifiedTimeOrZero(recordedInputsFile)).isBefore(cutoff)
          || duplicate
          || !candidate.contentsDir().isDirectory()) {
        deleteEntry(candidate, trashDir);
      }
    }
  }

  /** Deletes an entry. The caller must hold the cache-wide lock exclusively. */
  private void deleteEntry(CandidateRepo candidate, Path trashDir) throws IOException {
    candidate.recordedInputsFile().delete();
    for (Path file :
        ImmutableList.of(sizeFile(candidate), contentsDigestFile(candidate.contentsDir()))) {
      try {
        file.delete();
      } catch (IOException e) {
        // The orphan pass deletes it later.
        logger.atInfo().withCause(e).log("Could not delete %s", file);
      }
    }
    try {
      moveToTrash(candidate.contentsDir(), trashDir);
    } catch (FileNotFoundException e) {
      // Already deleted.
    } catch (IOException e) {
      // Don't stop the garbage collection. The orphan pass collects the contents later.
      logMoveFailure(candidate.contentsDir(), e);
    }
  }

  /**
   * Moves the contents of one predeclared inputs hash that have no recorded inputs file to the
   * trash and deletes staged files and size and contents digest files without an entry, except
   * those of the entries in {@code leased}. They are left behind by a move into the cache that
   * failed or whose server died, or by a garbage collection that couldn't move the contents to the
   * trash: {@link #moveToCache} leases an entry before it creates anything. So is the own contents
   * directory of an entry that {@link #linkSharedContents} set aside, if the server died before it
   * moved that to the trash. Only files and directories named like those {@link #moveToCache} and
   * garbage collection create are considered. The caller must hold the cache-wide lock exclusively.
   */
  private void deleteOrphans(Path entryDir, Set<String> leased, Path trashDir)
      throws InterruptedException, IOException {
    for (Dirent dirent : entryDir.readdir(Symlinks.NOFOLLOW)) {
      String name = dirent.getName();
      // The name of a contents directory has no extension, that of a file next to it has.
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
      boolean sideFile = name.endsWith(SIZE_SUFFIX) || name.endsWith(CONTENTS_DIGEST_SUFFIX);
      if (dirent.getType() == Dirent.Type.FILE
          && (name.endsWith(STAGED_SUFFIX) || (sideFile && !hasEntry))) {
        try {
          orphan.delete();
        } catch (IOException e) {
          logger.atInfo().withCause(e).log("Could not delete %s", orphan);
        }
      } else if ((dirent.getType() == Dirent.Type.DIRECTORY
              && name.endsWith(UNSHARED_CONTENTS_SUFFIX))
          || ((dirent.getType() == Dirent.Type.DIRECTORY
                  || dirent.getType() == Dirent.Type.SYMLINK)
              && extension < 0
              && !hasEntry)) {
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
   * Moves contents to the trash. Moving a directory to another parent directory updates its ".."
   * entry, which requires write permission on it on Unix, so make it writable first. Deleting the
   * trash handles read-only directories below it.
   */
  private void moveToTrash(Path contentsDir, Path trashDir) throws IOException {
    // The contents of an entry that links shared contents are a symlink, whose target must stay
    // read-only.
    if (contentsDir.isDirectory(Symlinks.NOFOLLOW) && !contentsDir.isWritable()) {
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

  private Path sharedContentsDir() {
    return root.getChild(SHARED_CONTENTS_DIR);
  }

  /** The symlink target of the contents directory of an entry that links shared contents. */
  private static PathFragment sharedContentsTarget(String name) {
    return PathFragment.create("..").getRelative(SHARED_CONTENTS_DIR).getRelative(name);
  }

  /** Returns the name of the shared contents that a contents directory links, or null. */
  @Nullable
  private static String sharedContentsName(Path contentsDir) {
    PathFragment target;
    try {
      target = contentsDir.readSymbolicLink();
    } catch (IOException e) {
      // Not a symlink, or deleted meanwhile.
      return null;
    }
    return target.equals(sharedContentsTarget(target.getBaseName())) ? target.getBaseName() : null;
  }

  /**
   * An entry that owns its contents.
   *
   * @param key the {@link TreeMetadata#key} of the contents that were hashed
   */
  private record HashedEntry(CandidateRepo candidate, String key) {}

  /** Shared contents that entries are about to link, the first of which may have to create them. */
  private static final class SharedContents {
    final String name;

    /**
     * The {@link TreeMetadata#key} of the contents whose digest is {@link #name}. Null while this
     * garbage collection has neither hashed the shared contents nor moved those of an entry there.
     */
    @Nullable String key;

    SharedContents(String name, @Nullable String key) {
      this.name = name;
      this.key = key;
    }
  }

  /** An entry and the shared contents that are identical to its own. */
  private record Sharing(HashedEntry entry, SharedContents shared) {}

  /**
   * Makes the read-only entries whose contents are identical to those of other entries or to shared
   * contents share them. Only the entries whose contents have the size of others are hashed, and
   * their files are read only once while they are unchanged. The fetch that creates an entry
   * doesn't hash it, since it is the first of its kind more often than not.
   *
   * <p>The next command interrupts this, and hashing a large cache for the first time can take
   * longer than a server is ever idle. So the entries of one size are linked before those of the
   * next are hashed, starting with the largest, which free the most space.
   */
  private void shareIdenticalContents(LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    var entriesBySize = new TreeMap<Long, List<CandidateRepo>>(Comparator.reverseOrder());
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().startsWith("_")) {
        continue;
      }
      Collection<Path> files;
      try {
        files = root.getChild(dirent.getName()).getDirectoryEntries();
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
        try {
          // Writable contents can't be shared, so they aren't measured.
          if (candidate.contentsDir().isDirectory(Symlinks.NOFOLLOW)
              && ((int) unixAttributes(candidate.contentsDir()).get("mode") & 0222) == 0) {
            entriesBySize
                .computeIfAbsent(getSize(candidate), size -> new ArrayList<>())
                .add(candidate);
          }
        } catch (IOException e) {
          // Deleted by another garbage collection meanwhile.
        }
      }
    }
    var sharedSizes = new HashSet<Long>();
    if (!entriesBySize.isEmpty() && sharedContentsDir().isDirectory(Symlinks.NOFOLLOW)) {
      for (Dirent dirent : sharedContentsDir().readdir(Symlinks.NOFOLLOW)) {
        if (dirent.getType() == Dirent.Type.DIRECTORY) {
          try {
            sharedSizes.add(getSharedSize(dirent.getName()));
          } catch (IOException e) {
            // Deleted by another garbage collection meanwhile.
          }
        }
      }
    }
    for (var sameSize : entriesBySize.entrySet()) {
      if (sameSize.getValue().size() < 2 && !sharedSizes.contains(sameSize.getKey())) {
        continue;
      }
      forEachUnderGcLock(
          sharingsAmong(sameSize.getValue()),
          leases,
          (sharing, leased) -> {
            // A running command, or a program that `bazel run` started, may read the contents,
            // which would move away.
            if (!leased.contains(sharing.entry().candidate().id())) {
              linkSharedContents(sharing.entry(), sharing.shared(), trashDir);
            }
          });
    }
  }

  /**
   * Hashes entries whose contents have the same size, and returns those that are identical to
   * another one or to shared contents.
   */
  private List<Sharing> sharingsAmong(List<CandidateRepo> candidates)
      throws InterruptedException, IOException {
    var entriesByDigest = new HashMap<String, List<HashedEntry>>();
    for (CandidateRepo candidate : candidates) {
      try {
        HashedContents hashed =
            hashContents(candidate.contentsDir(), candidate.recordedInputsFile());
        if (hashed != null) {
          entriesByDigest
              .computeIfAbsent(hashed.digest(), digest -> new ArrayList<>())
              .add(new HashedEntry(candidate, hashed.key()));
        }
      } catch (IOException e) {
        logger.atInfo().withCause(e).log(
            "Could not hash the repo contents cache entry %s; it keeps its own contents",
            candidate.contentsDir());
      }
    }
    var sharings = new ArrayList<Sharing>();
    for (var identical : entriesByDigest.entrySet()) {
      String name = identical.getKey();
      String key = null;
      if (sharedContentsDir().getChild(name).isDirectory(Symlinks.NOFOLLOW)) {
        key = keyIfUnchanged(name);
        if (key == null) {
          continue;
        }
      } else if (identical.getValue().size() < 2) {
        continue;
      }
      var shared = new SharedContents(name, key);
      for (HashedEntry entry : identical.getValue()) {
        sharings.add(new Sharing(entry, shared));
      }
    }
    return sharings;
  }

  /**
   * Returns the {@link TreeMetadata#key} of shared contents, or null if they aren't read-only or no
   * longer what they are named after, because a user or a process running as root wrote to them.
   * Entries that link them already keep them, but no others may get the change.
   */
  @Nullable
  private String keyIfUnchanged(String name) throws InterruptedException {
    Path shared = sharedContentsDir().getChild(name);
    try {
      HashedContents hashed = hashContents(shared, shared);
      if (hashed != null && hashed.digest().equals(name)) {
        return hashed.key();
      }
      logger.atWarning().log("Not sharing the changed repo contents %s with more entries", shared);
    } catch (IOException e) {
      logger.atInfo().withCause(e).log("Could not hash the shared repo contents %s", shared);
    }
    return null;
  }

  /** A step of garbage collection that the cache-wide lock must be held exclusively for. */
  @FunctionalInterface
  private interface LockedStep<T> {
    void run(T item, Set<String> leased) throws InterruptedException, IOException;
  }

  /**
   * Runs {@code step} for each of {@code items} while holding the cache-wide lock exclusively. As
   * in {@link #runGc}, the lock is released after each item.
   */
  private <T> void forEachUnderGcLock(List<T> items, LeaseReader leases, LockedStep<T> step)
      throws InterruptedException, IOException {
    for (T item : items) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          step.run(item, leases.read());
        } catch (UnreadableLeaseException e) {
          logger.atWarning().withCause(e).log(
              "Not changing shared repo contents, since a lease can't be read");
          return;
        }
      }
    }
  }

  /**
   * Replaces the contents directory of an entry with a symlink to the shared contents, after moving
   * the directory there if they aren't there yet, or else aside and then to the trash. If that
   * fails, as when the shared contents belong to another user, the entry keeps its own contents. A
   * server that dies in between leaves an entry without contents, which lookups skip and
   * {@link #collect} deletes; or its own contents set aside, which {@link #deleteOrphanedContents}
   * deletes; or shared contents that no entry links, which {@link #deleteUnusedSharedContents}
   * deletes.
   *
   * <p>Does nothing if the entry or the shared contents changed since they were hashed. That can be
   * long ago, since all entries of one size are hashed before the first of them is linked. A write
   * after this comparison goes unnoticed.
   *
   * <p>The caller must hold the cache-wide lock exclusively. Then no other server links or deletes
   * shared contents, or leases this entry, meanwhile.
   */
  private void linkSharedContents(HashedEntry entry, SharedContents sharedContents, Path trashDir)
      throws InterruptedException {
    CandidateRepo candidate = entry.candidate();
    Path contentsDir = candidate.contentsDir();
    Path shared = sharedContentsDir().getChild(sharedContents.name);
    boolean create;
    Path ownContents;
    try {
      // Another garbage collection may have deleted the entry or shared its contents since it was
      // hashed.
      if (!candidate.recordedInputsFile().exists() || !contentsDir.isDirectory(Symlinks.NOFOLLOW)) {
        return;
      }
      if (!hasKey(contentsDir, entry.key())) {
        return;
      }
      sharedContentsDir().createDirectoryAndParents();
      create = !shared.exists(Symlinks.NOFOLLOW);
      // If another server moved contents there since this one looked, the next garbage collection
      // hashes and links them.
      if (!create && (sharedContents.key == null || !hasKey(shared, sharedContents.key))) {
        return;
      }
      ownContents =
          create
              ? shared
              : contentsDir.replaceName(contentsDir.getBaseName() + UNSHARED_CONTENTS_SUFFIX);
      moveReadOnlyDirectory(contentsDir, ownContents);
      if (create) {
        sharedContents.key = entry.key();
      }
    } catch (IOException e) {
      logger.atWarning().withCause(e).log(
          "Could not share the contents of the repo contents cache entry %s; it keeps its own",
          contentsDir);
      return;
    }
    try {
      // Tells a garbage collection that counted the links to the shared contents before this one
      // that they are used; see deleteSharedContents.
      shared.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
      contentsDir.createSymbolicLink(sharedContentsTarget(sharedContents.name));
    } catch (IOException e) {
      try {
        if (contentsDir.isSymbolicLink()) {
          contentsDir.delete();
        }
        moveReadOnlyDirectory(ownContents, contentsDir);
      } catch (IOException restoreFailure) {
        // Lookups skip the entry, and the next garbage collection deletes it.
        e.addSuppressed(restoreFailure);
      }
      logger.atWarning().withCause(e).log(
          "Could not share the contents of the repo contents cache entry %s; it keeps its own",
          contentsDir);
      return;
    }
    try {
      // The size of the contents now counts once, as that of the shared contents.
      moveOrDelete(sizeFile(candidate), sharedSizeFile(sharedContents.name), create);
      moveOrDelete(contentsDigestFile(contentsDir), contentsDigestFile(shared), create);
      if (!create) {
        moveToTrash(ownContents, trashDir);
      }
    } catch (IOException e) {
      // The orphan pass deletes what is left.
      logger.atInfo().withCause(e).log("Could not clean up after sharing %s", contentsDir);
    }
  }

  private static void moveOrDelete(Path file, Path target, boolean move) throws IOException {
    if (move && file.exists()) {
      file.renameTo(target);
    } else {
      file.delete();
    }
  }

  /**
   * Renames a read-only directory, which on Unix needs write permission on it to update its ".."
   * entry, and leaves it read-only wherever it is afterwards.
   */
  private static void moveReadOnlyDirectory(Path dir, Path target) throws IOException {
    dir.setWritable(true);
    boolean moved = false;
    try {
      dir.renameTo(target);
      moved = true;
    } finally {
      (moved ? target : dir).setWritable(false);
    }
  }

  /**
   * Moves the shared contents that no entry links to the trash, with their size and digest files,
   * and deletes those files of shared contents that are gone and staged ones. The links are counted
   * without the cache-wide lock, so shared contents that a garbage collection linked since the
   * count started are kept: linking updates their mtime.
   */
  private void deleteUnusedSharedContents(LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    if (!sharedContentsDir().isDirectory(Symlinks.NOFOLLOW)) {
      return;
    }
    Collection<Dirent> dirents = sharedContentsDir().readdir(Symlinks.NOFOLLOW);
    if (dirents.isEmpty()) {
      return;
    }
    Instant countStart = linkCountStart();
    Map<String, Integer> links = countSharedContentsLinks();
    var unused = new LinkedHashSet<String>();
    for (Dirent dirent : dirents) {
      String name = dirent.getName();
      if (dirent.getType() == Dirent.Type.FILE && name.endsWith(STAGED_SUFFIX)) {
        // Such a file is only staged under the lock, so this one's server died.
        unused.add(name);
        continue;
      }
      if (dirent.getType() == Dirent.Type.FILE
          && (name.endsWith(SIZE_SUFFIX) || name.endsWith(CONTENTS_DIGEST_SUFFIX))) {
        name = name.substring(0, name.lastIndexOf('.'));
      } else if (dirent.getType() != Dirent.Type.DIRECTORY) {
        continue;
      }
      if (!links.containsKey(name)) {
        unused.add(name);
      }
    }
    forEachUnderGcLock(
        ImmutableList.copyOf(unused),
        leases,
        (name, leased) -> {
          try {
            deleteSharedContents(name, countStart, trashDir);
          } catch (IOException e) {
            logMoveFailure(sharedContentsDir().getChild(name), e);
          }
        });
  }

  /** Counts the entries that link each shared contents, including those without recorded inputs. */
  private Map<String, Integer> countSharedContentsLinks() throws InterruptedException, IOException {
    var links = new HashMap<String, Integer>();
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().startsWith("_")) {
        continue;
      }
      Path entryDir = root.getChild(dirent.getName());
      Collection<Dirent> entries;
      try {
        entries = entryDir.readdir(Symlinks.NOFOLLOW);
      } catch (FileNotFoundException e) {
        continue;
      }
      for (Dirent entry : entries) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        if (entry.getType() == Dirent.Type.SYMLINK) {
          String shared = sharedContentsName(entryDir.getChild(entry.getName()));
          if (shared != null) {
            links.merge(shared, 1, Integer::sum);
          }
        }
      }
    }
    return links;
  }

  /**
   * Moves shared contents to the trash and deletes their size and digest files, unless a garbage
   * collection linked them after {@code countStart}, when the caller started to count their links
   * and found none. The caller must hold the cache-wide lock exclusively.
   *
   * @return whether the shared contents were there and are deleted
   */
  private boolean deleteSharedContents(String name, Instant countStart, Path trashDir)
      throws IOException {
    Path shared = sharedContentsDir().getChild(name);
    FileStatus status = shared.statIfFound(Symlinks.NOFOLLOW);
    if (status != null) {
      if (!Instant.ofEpochSecond(0, status.getLastModifiedTimeNanos()).isBefore(countStart)) {
        return false;
      }
      moveToTrash(shared, trashDir);
    }
    sharedSizeFile(name).delete();
    contentsDigestFile(shared).delete();
    return status != null;
  }

  /**
   * The digest of the contents of an entry or of shared contents, and the {@link TreeMetadata#key}
   * that they had before their files were read.
   */
  private record HashedContents(String digest, String key) {}

  /**
   * Returns the digest of the read-only contents of an entry or of shared contents, which are named
   * after it: of the names, types, permissions other than write permissions, file contents and
   * symlink targets below and including {@code contentsDir}. Returns null if a write to the tree
   * could change it, through a write permission of anyone, which {@link #makeReadOnly} removes, or
   * a file with other links, as from {@code --experimental_repository_cache_hardlinks}, or if it
   * holds anything but directories, files and symlinks, such as a named pipe. All of that is
   * checked before any file is read.
   *
   * <p>The digest is remembered in a file next to the contents while {@code mustExist} exists,
   * along with the key, and the files are only read again once that changed.
   */
  @Nullable
  private HashedContents hashContents(Path contentsDir, Path mustExist)
      throws InterruptedException, IOException {
    TreeMetadata tree = readTreeMetadata(contentsDir);
    if (tree == null) {
      return null;
    }
    Path digestFile = contentsDigestFile(contentsDir);
    int digestLength = CONTENTS_HASH.getHashFunction().bits() / 4;
    try {
      List<String> lines =
          new String(FileSystemUtils.readContent(digestFile), ISO_8859_1).lines().toList();
      if (lines.size() == 2
          && lines.get(0).equals(tree.key())
          && lines.get(1).length() == digestLength) {
        return new HashedContents(lines.get(1), tree.key());
      }
    } catch (FileNotFoundException e) {
      // Not hashed yet.
    }
    Hasher hasher =
        CONTENTS_HASH.getHashFunction().newHasher().putBytes(tree.metadata().asBytes());
    byte[] buffer = new byte[1 << 16];
    for (Path file : tree.files()) {
      try (InputStream in = file.getInputStream()) {
        for (int read; (read = in.read(buffer)) != -1; ) {
          if (Thread.interrupted()) {
            throw new InterruptedException();
          }
          hasher.putBytes(buffer, 0, read);
        }
      }
    }
    String digest = hasher.hash().toString();
    // As with size files, garbage collection deletes this file with the contents while it holds the
    // cache-wide lock exclusively.
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        if (mustExist.exists()) {
          writeSideFile(digestFile, tree.key() + "\n" + digest);
        }
      } catch (IOException e) {
        logger.atInfo().withCause(e).log("Could not write %s", digestFile);
      }
    }
    return new HashedContents(digest, tree.key());
  }

  private static Path contentsDigestFile(Path contentsDir) {
    return contentsDir.replaceName(contentsDir.getBaseName() + CONTENTS_DIGEST_SUFFIX);
  }

  /**
   * The metadata of a tree that can be shared.
   *
   * @param metadata the digest of everything but the contents of the files
   * @param key differs after any change to the tree, but not after moving it. Any change to a file
   *     or directory sets its ctime to the current time, and no process can set it back.
   * @param files the files whose contents follow in the digest, in that order
   */
  private record TreeMetadata(HashCode metadata, String key, List<Path> files) {}

  /**
   * Reads the metadata of a tree, but no file contents. Returns null if the tree can't be shared;
   * see {@link #hashContents}.
   */
  @Nullable
  private static TreeMetadata readTreeMetadata(Path contentsDir)
      throws InterruptedException, IOException {
    var tree = new DigestedTree(contentsDir);
    if (!addTreeToDigest(contentsDir, tree)) {
      return null;
    }
    HashCode metadata = tree.metadata.hash();
    return new TreeMetadata(metadata, metadata + " " + tree.changeTimes.hash(), tree.files);
  }

  /** Returns whether a tree can be shared and still has the {@link TreeMetadata#key} it had. */
  private static boolean hasKey(Path contentsDir, String key)
      throws InterruptedException, IOException {
    TreeMetadata tree = readTreeMetadata(contentsDir);
    return tree != null && tree.key().equals(key);
  }

  /** What {@link #addTreeToDigest} found below a tree so far. */
  private static final class DigestedTree {
    final Path root;

    /** Hashes everything but the contents of {@link #files}. */
    final Hasher metadata = CONTENTS_HASH.getHashFunction().newHasher();

    /**
     * Hashes the ctimes of all files and directories below {@link #root}, whose own ctime changes
     * when it is moved. The newest one isn't enough: a change that sets an older one goes unnoticed
     * then, as after the clock was set back, or if a directory replaces another.
     */
    final Hasher changeTimes = CONTENTS_HASH.getHashFunction().newHasher();

    /** The files whose contents follow in the digest, in that order. */
    final List<Path> files = new ArrayList<>();

    DigestedTree(Path root) {
      this.root = root;
    }
  }

  /**
   * Adds the names, types, permissions, file sizes and symlink targets below and including {@code
   * dir} to the digest, and the files whose contents follow to {@link DigestedTree#files}.
   *
   * @return false if the tree can't be shared; see {@link #hashContents}
   */
  private static boolean addTreeToDigest(Path dir, DigestedTree tree)
      throws InterruptedException, IOException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    Map<String, Object> dirAttributes = unixAttributes(dir);
    int dirMode = (int) dirAttributes.get("mode");
    if ((dirMode & 0222) != 0) {
      return false;
    }
    if (!dir.equals(tree.root)) {
      tree.changeTimes.putLong(changeTimeNanos(dirAttributes));
    }
    var metadata = ByteStreams.newDataOutput();
    metadata.writeShort(dirMode & 07555);
    var dirents = new ArrayList<>(dir.readdir(Symlinks.NOFOLLOW));
    dirents.sort(null);
    metadata.writeInt(dirents.size());
    var subdirs = new ArrayList<Path>();
    for (Dirent dirent : dirents) {
      Path child = dir.getChild(dirent.getName());
      writeString(metadata, dirent.getName());
      switch (dirent.getType()) {
        case DIRECTORY -> {
          metadata.writeByte('d');
          subdirs.add(child);
        }
        case FILE -> {
          Map<String, Object> attributes = unixAttributes(child);
          int mode = (int) attributes.get("mode");
          if ((mode & 0222) != 0 || (int) attributes.get("nlink") > 1) {
            return false;
          }
          tree.changeTimes.putLong(changeTimeNanos(attributes));
          metadata.writeByte('f');
          metadata.writeShort(mode & 07555);
          metadata.writeLong((long) attributes.get("size"));
          tree.files.add(child);
        }
        case SYMLINK -> {
          metadata.writeByte('l');
          writeString(metadata, child.readSymbolicLink().getPathString());
        }
        case UNKNOWN -> {
          return false;
        }
      }
    }
    tree.metadata.putBytes(metadata.toByteArray());
    for (Path subdir : subdirs) {
      if (!addTreeToDigest(subdir, tree)) {
        return false;
      }
    }
    return true;
  }

  private static long changeTimeNanos(Map<String, Object> attributes) {
    return ((FileTime) attributes.get("ctime")).to(TimeUnit.NANOSECONDS);
  }

  private static Map<String, Object> unixAttributes(Path path) throws IOException {
    return Files.readAttributes(
        path.getFileSystem().getNioPath(path.asFragment()),
        "unix:mode,nlink,size,ctime",
        LinkOption.NOFOLLOW_LINKS);
  }

  /** Writes a string of Bazel's internal encoding, whose chars are the bytes of a name on disk. */
  private static void writeString(ByteArrayDataOutput out, String string) {
    out.writeInt(string.length());
    out.write(string.getBytes(ISO_8859_1));
  }

  /**
   * An entry measured for {@link #collectLeastRecentlyUsed}. The size of one that links shared
   * contents leaves them out, since they count once for all entries that link them.
   */
  private record SizedEntry(
      CandidateRepo candidate,
      long mtimeNanos,
      long size,
      @Nullable String sharedContents,
      boolean oldLayout) {}

  /**
   * Moves the least recently used entries to the trash until the cache is at most {@code maxSize}
   * bytes. Entries leased by running commands are kept, and so are entries used since they were
   * measured. Shared contents count once, and are deleted with the last entry that links them.
   *
   * <p>The entries that older Bazel versions keep next to {@link #LAYOUT_DIR} count too. As in
   * {@link #collectOldLayout}, they are only deleted while no command holds the old lock.
   *
   * @return whether the cache is within the limit now. If not, entries were in use, and running
   *     this again after that may delete them.
   */
  private boolean collectLeastRecentlyUsed(long maxSize, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    Instant countStart = linkCountStart();
    var entries = new ArrayList<SizedEntry>();
    addSizedEntries(root, /* oldLayout= */ false, entries);
    addSizedEntries(path, /* oldLayout= */ true, entries);
    long total = entries.stream().mapToLong(SizedEntry::size).sum();
    var sharedLinks = new HashMap<String, Integer>();
    for (SizedEntry entry : entries) {
      if (entry.sharedContents() != null) {
        sharedLinks.merge(entry.sharedContents(), 1, Integer::sum);
      }
    }
    var sharedSizes = new HashMap<String, Long>();
    for (String shared : sharedLinks.keySet()) {
      long size;
      try {
        size = getSharedSize(shared);
      } catch (IOException e) {
        // Deleted by another garbage collection, so the entries that link them get deleted too.
        size = 0;
      }
      sharedSizes.put(shared, size);
      total += size;
    }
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
            if (deleteIfUnleasedAndUnused(entry, leased, leases, trashDir)) {
              total -= entry.size();
              if (entry.oldLayout()) {
                oldLayoutTotal -= entry.size();
              }
              String shared = entry.sharedContents();
              if (shared != null
                  && sharedLinks.merge(shared, -1, Integer::sum) == 0
                  && deleteSharedContents(shared, countStart, trashDir)) {
                total -= sharedSizes.get(shared);
              }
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
        String shared = sharedContentsName(candidate.contentsDir());
        try {
          long size = shared == null ? getSize(candidate) : 0;
          entries.add(new SizedEntry(candidate, mtimeNanos, size, shared, oldLayout));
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
   * @return whether the entry is gone, so that its size no longer counts
   */
  private boolean deleteIfUnleasedAndUnused(
      SizedEntry entry, Set<String> leased, LeaseReader leases, Path trashDir) throws IOException {
    var candidate = entry.candidate();
    if (leased.contains(candidate.id())) {
      return false;
    }
    FileStatus status = candidate.recordedInputsFile().statIfFound();
    if (status == null) {
      // Deleted by another garbage collection.
      return true;
    }
    if (status.getLastModifiedTimeNanos() != entry.mtimeNanos()) {
      // Used since it was measured.
      return false;
    }
    deleteEntry(candidate, trashDir);
    deleteIfUnused(candidate.contentsDir().getParentDirectory(), leases.leasedHashes());
    return true;
  }

  private static Path sizeFile(CandidateRepo candidate) {
    return candidate.contentsDir().replaceName(candidate.contentsDir().getBaseName() + SIZE_SUFFIX);
  }

  /**
   * Returns the size of an entry from its size file. An entry without one, such as one an older
   * version of this cache created, is measured once and the size file written.
   */
  private long getSize(CandidateRepo candidate) throws InterruptedException, IOException {
    return getStoredSize(
        candidate.contentsDir(), sizeFile(candidate), candidate.recordedInputsFile());
  }

  /** Returns the size of shared contents, as {@link #getSize} does for an entry. */
  private long getSharedSize(String name) throws InterruptedException, IOException {
    Path shared = sharedContentsDir().getChild(name);
    return getStoredSize(shared, sharedSizeFile(name), shared);
  }

  private Path sharedSizeFile(String name) {
    return sharedContentsDir().getChild(name + SIZE_SUFFIX);
  }

  /**
   * Returns the size of the files below {@code dir} from {@code sizeFile}, or measures it and
   * writes {@code sizeFile}. Garbage collection deletes the size file with what it measures while
   * it holds the cache-wide lock exclusively, so writing it under the lock shared, only while
   * {@code mustExist} exists, leaves no size file behind.
   */
  private long getStoredSize(Path dir, Path sizeFile, Path mustExist)
      throws InterruptedException, IOException {
    try {
      return Long.parseLong(new String(FileSystemUtils.readContent(sizeFile), ISO_8859_1).trim());
    } catch (IOException | NumberFormatException e) {
      // Not written yet.
    }
    long size = treeSize(dir);
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        if (mustExist.exists(Symlinks.NOFOLLOW)) {
          writeSideFile(sizeFile, Long.toString(size));
        }
      } catch (IOException e) {
        logger.atInfo().withCause(e).log("Could not write %s", sizeFile);
      }
    }
    return size;
  }

  /**
   * Writes a file next to an entry or shared contents. Readers don't hold the cache-wide lock, so
   * the file is staged next to it and then renamed into place. The caller must hold that lock
   * shared or have leased the entry, so that garbage collection doesn't delete the staged file
   * meanwhile. Servers that write the same file at the same time write the same content.
   */
  private static void writeSideFile(Path file, String content) throws IOException {
    Path staged = stagedFile(file);
    FileSystemUtils.writeContentAsLatin1(staged, content);
    try {
      staged.renameTo(file);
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
