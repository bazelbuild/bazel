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
import com.google.common.collect.Iterables;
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
import com.google.devtools.build.lib.util.StringUtilities;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.bazel.BazelHashFunctions;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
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
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;
import java.util.stream.Stream;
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
 * Commands hold the cache-wide lock {@link #LOCK_PATH} shared only while they change a lease or
 * create an entry's directory, or if a lookup finds an entry being moved. Garbage collection holds
 * it shared while it writes a size file, and exclusively for one predeclared inputs hash, or in the
 * size pass one deletion, or one entry to share, at a time.
 *
 * <p>With {@code --experimental_repo_contents_cache_read_only}, the directories and files of a repo
 * are made read-only when it is moved into the cache. Such entries are kept in their own entry
 * directories, apart from writable ones. Garbage collection replaces identical contents with
 * symlinks to one copy in {@link #SHARED_CONTENTS_DIR}.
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
   * change a lease or create an entry's directory, or if a lookup finds an entry being moved.
   * Garbage collection holds it shared while it writes a size file, and exclusively while it reads
   * the leases and deletes or shares entries.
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

  /** The contents that entries share, named by digest, relative to {@link #LAYOUT_DIR}. */
  public static final String SHARED_CONTENTS_DIR = "_shared";

  private static final String CONTENTS_DIGEST_SUFFIX = ".contents_digest";

  /** The suffix of an entry's own contents until a link has replaced them. */
  private static final String UNSHARED_CONTENTS_SUFFIX = ".unshared";

  private static final DigestHashFunction CONTENTS_HASH =
      BazelHashFunctions.BLAKE3 != null ? BazelHashFunctions.BLAKE3 : DigestHashFunction.SHA256;

  private static final String LEASE_LOCK_SUFFIX = ".lock";
  private static final String LEASE_ENTRIES_SUFFIX = ".entries";

  /**
   * The suffix that is added to the name of a file next to a cache entry while its content isn't
   * final, and to that of the recorded inputs while the entry is deleted or moved. Without a
   * lease, such a file is left over from a server that died.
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

  /**
   * The leases of the running command by the {@link #LAYOUT_DIR} of their cache, or null if no
   * command is running. Repos can still link into the cache of an earlier path.
   */
  @GuardedBy("this")
  @Nullable
  private Map<Path, Lease> commandLeases;

  /**
   * The entries of each lease that {@link #handOverLeases} returned and that this server still
   * holds the lock of, by the ID of the lease.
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

  /** The directory with the repos of this server, some of which an earlier server set up. */
  private Path externalRepoDir;

  /**
   * The contents directory of the entry in any cache that each repo linked on disk when this server
   * first used a cache, unless the repo was set up or found to be undefined since. An earlier
   * server with the same output base created these links. Garbage collection by size keeps the
   * entries, but they only count as used once a command uses the repos.
   */
  private final Map<String, Path> linksOnDisk = new ConcurrentHashMap<>();

  @GuardedBy("this")
  private boolean linksOnDiskRead;

  /**
   * The cache-wide lock of older Bazel versions, which the running command holds shared, as
   * commands of these versions do, if it uses an entry in their layout. Their garbage collection
   * and that of this version only delete such entries while no command holds the lock.
   */
  @GuardedBy("this")
  @Nullable
  private FileSystemLock oldLayoutLock;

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

  /** Whether {@link #moveToCache} measures new entries, which only a limit on the size needs. */
  private volatile boolean measureNewEntries;

  /**
   * The {@linkplain #root roots} of the caches that {@link #createSizeLimitIdleTask} has to check:
   * those this server added an entry to since their size was last limited, and those that it could
   * not bring below the limit, since running commands or programs used the entries.
   */
  private final Set<Path> cachesToLimit = ConcurrentHashMap.newKeySet();

  /** How large the cache stayed after the size limit kept entries that repos link. */
  private record SizeExcess(Path path, long maxSize, long total) {}

  /** What the last size pass found, or null if linked entries alone fit into the limit. */
  @Nullable private volatile SizeExcess sizeExcess;

  /** The path and limit {@link #sizeLimitWarning} last warned about, with a total of zero. */
  @Nullable private volatile SizeExcess lastSizeWarning;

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

  /** Sets the directory that contains the repos of this server. It doesn't need to exist. */
  public void setExternalRepoDir(Path externalRepoDir) {
    this.externalRepoDir = externalRepoDir;
  }

  /**
   * Sets whether {@link #moveToCache} measures the size of new entries. Garbage collection measures
   * entries without a stored size when it needs it, so this only saves that work when a limit on
   * the cache size is set.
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

    /** Returns whether the entry is there, or false if that can't be checked. */
    private boolean exists() {
      try {
        // Follows the link to shared contents, which can dangle after a crash.
        return recordedInputsFile.exists() && contentsDir.isDirectory();
      } catch (IOException e) {
        return false;
      }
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
  public ImmutableList<CandidateRepo> getCandidateRepos(String predeclaredInputHash)
      throws InterruptedException {
    Preconditions.checkState(root != null);
    Path entryDir = getEntryDir(predeclaredInputHash);
    try {
      // Prefer more recently used cache entries over older ones. They're more likely to be
      // up-to-date; plus, if a repo is force-fetched, we want to use the new repo instead of always
      // being stuck with the old one. Since the inputs file is touched on use, we can just sort by
      // mtime. The files may be touched concurrently, so read each mtime once to ensure that the
      // equality relation is consistent.
      var mtimes = new HashMap<Path, Long>();
      Collection<Path> files = entryDir.getDirectoryEntries();
      if (files.stream()
          .anyMatch(
              path -> path.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX + STAGED_SUFFIX))) {
        // Garbage collection may be sharing the contents, so look again once it is done.
        synchronized (this) {
          try (var gcLock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
            files = entryDir.getDirectoryEntries();
          }
        }
      }
      return files.stream()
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
      // This should only happen if `entryDir` doesn't exist yet or is not a directory, or if the
      // lock can't be taken. Don't outright fail; just treat it as if the cache is empty.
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
   * Starts the leases of a command. They list the entries that the repos of this server linked in
   * earlier commands, so that garbage collection keeps them while the command runs. Some may be in
   * the cache of an earlier path, also if the cache is disabled now.
   */
  public synchronized void startCommand() throws IOException, InterruptedException {
    Preconditions.checkState(commandLeases == null, "a command is already running");
    if (root != null) {
      try {
        // Before any repo is set up, which can replace its link.
        readLinksOnDisk();
      } catch (IOException e) {
        // Garbage collection tries this again and deletes nothing if it fails.
        logger.atWarning().withCause(e).log("Could not read the links of the repos on disk");
      }
    }
    var linkedEntries = new HashMap<Path, Set<String>>();
    if (root != null) {
      linkedEntries.put(root, new HashSet<>());
    }
    for (Path contentsDir :
        Iterables.concat(
            entryOfRepo.values(),
            Iterables.filter(
                oldLayoutEntryOfRepo.values(),
                dir -> isContentsDir(dir) && !isInOldLayout(dir)))) {
      linkedEntries
          .computeIfAbsent(entriesPathOf(contentsDir), unused -> new HashSet<>())
          .add(entryWithContents(contentsDir).id());
    }
    var leases = new HashMap<Path, Lease>();
    if (root != null) {
      leases.put(root, startLease(root, linkedEntries.remove(root)));
    }
    commandLeases = leases;
    for (var earlier : linkedEntries.entrySet()) {
      Path entriesPath = earlier.getKey();
      try {
        // Don't create a cache that was deleted.
        if (entriesPath.exists()) {
          leases.put(entriesPath, startLease(entriesPath, earlier.getValue()));
        }
      } catch (IOException e) {
        // The command may not need these repos.
        logger.atWarning().withCause(e).log(
            "Could not lease the entries in use in the repo contents cache %s", entriesPath);
      }
    }
    if (oldLayoutEntryOfRepo.values().stream().anyMatch(this::isInOldLayout)) {
      lockOldLayout();
    }
  }

  private static Lease startLease(Path entriesPath, Set<String> entries)
      throws IOException, InterruptedException {
    try (var gcLock = FileSystemLock.get(entriesPath.getChild(LOCK_PATH), LockMode.SHARED)) {
      return createLease(entriesPath, entries);
    }
  }

  /** Creates a lease in the given cache. The caller must hold its cache-wide lock shared. */
  private static Lease createLease(Path entriesPath, Set<String> entries) throws IOException {
    String id = UUID.randomUUID().toString();
    Path leasesDir = entriesPath.getChild(LEASES_PATH);
    Path lockFile = leasesDir.getChild(id + LEASE_LOCK_SUFFIX);
    Path entriesFile = leasesDir.getChild(id + LEASE_ENTRIES_SUFFIX);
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
    return new Lease(id, lockFile, entriesFile, lock, entries);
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
    if (commandLeases == null || oldLayoutLock != null) {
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
   * Hands over the leases of the running command, if any, to the program that the client executes
   * after the command. {@link #endCommand}, which must run before the locks are released, then
   * leaves them alone.
   *
   * <p>The returned locks only keep the leases alive until the client has locked the files. The
   * lease files stay when they are released, since the client and the program don't know about
   * them. Garbage collection deletes them once nobody holds the lock.
   */
  public synchronized ImmutableList<ExecLock> handOverLeases() {
    if (commandLeases == null) {
      return ImmutableList.of();
    }
    var locks = ImmutableList.<ExecLock>builder();
    for (Lease lease : commandLeases.values()) {
      locks.add(handOver(lease));
    }
    return locks.build();
  }

  @GuardedBy("this")
  private ExecLock handOver(Lease lease) {
    handedOverLeases.put(lease.id(), ImmutableSet.copyOf(lease.entries()));
    return new ExecLock() {
      @Override
      public Path file() {
        return lease.lockFile();
      }

      @Override
      public void release() {
        // Garbage collection must not open the lock file while this process holds the lock, see
        // LeaseReader, so forget the lease only after the lock is released.
        synchronized (LocalRepoContentsCache.this) {
          closeLeaseLock(lease);
          handedOverLeases.remove(lease.id());
        }
      }
    };
  }

  private static void closeLeaseLock(Lease lease) {
    try {
      lease.lock().close();
    } catch (IOException e) {
      logger.atWarning().withCause(e).log("Could not release the lease %s", lease.lockFile());
    }
  }

  /**
   * Ends the leases of the running command, if any, and marks the entries that the repos of this
   * server link as used.
   *
   * <p>Failing to delete the lease files doesn't fail the command: once the lease lock is released,
   * garbage collection deletes the lease as one of a dead server.
   */
  public synchronized void endCommand() {
    if (commandLeases == null) {
      return;
    }
    // While the leases are live, so that garbage collection always finds the entries either leased
    // or recently used.
    touchLinkedEntries();
    Map<Path, Lease> ending = commandLeases;
    commandLeases = null;
    if (oldLayoutLock != null) {
      try {
        oldLayoutLock.close();
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Could not unlock the old repo contents cache layout");
      }
      oldLayoutLock = null;
    }
    for (var entriesPathAndLease : ending.entrySet()) {
      Lease lease = entriesPathAndLease.getValue();
      if (!handedOverLeases.containsKey(lease.id())) {
        endLease(entriesPathAndLease.getKey(), lease);
      }
    }
  }

  private static void endLease(Path entriesPath, Lease ending) {
    // Garbage collection reads the entries file while it holds the cache-wide lock exclusively. On
    // Windows, a file another process has open can't be deleted, so delete it under the shared
    // lock.
    try {
      // Taking the lock would create a cache that was deleted.
      if (ending.entriesFile().exists()) {
        try (var gcLock = FileSystemLock.get(entriesPath.getChild(LOCK_PATH), LockMode.SHARED)) {
          deleteLeaseFile(ending.entriesFile());
        }
      }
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
   * Updates the mtime of the recorded inputs file of each entry that a repo of this server links.
   * Skyframe reuses these repos without looking them up in the cache again, and garbage collection
   * by size deletes the entries with the oldest mtime first.
   */
  private void touchLinkedEntries() {
    for (Path contentsDir : Iterables.concat(entryOfRepo.values(), oldLayoutEntryOfRepo.values())) {
      entryWithContents(contentsDir).touch();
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
      if (!candidate.exists()) {
        return false;
      }
      addToLease(candidate);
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
   * Forgets the entry a repo of this server linked, before the repo is set up again or once it no
   * longer exists, so that later commands don't lease an entry the repo no longer links.
   */
  public void forgetLink(String repoName) {
    entryOfRepo.remove(repoName);
    oldLayoutEntryOfRepo.remove(repoName);
  }

  /**
   * Forgets the link that an earlier server created for a repo, once the repo no longer uses it. In
   * contrast to {@link #forgetLink}, this isn't called while the repo may still turn out to be
   * up-to-date, since the command could end before it is set up.
   */
  public void forgetLinkOnDisk(String repoName) {
    linksOnDisk.remove(repoName);
  }

  /** Returns the names of the repos that link an entry, as far as this server knows. */
  public ImmutableSet<String> getReposWithLinks() {
    return ImmutableSet.<String>builder()
        .addAll(entryOfRepo.keySet())
        .addAll(oldLayoutEntryOfRepo.keySet())
        .addAll(linksOnDisk.keySet())
        .build();
  }

  /** Returns the {@link #LAYOUT_DIR} of the cache that has an entry with these contents. */
  private static Path entriesPathOf(Path contentsDir) {
    return contentsDir.getParentDirectory().getParentDirectory();
  }

  /** Returns whether a path has the form of the contents directory of an entry in any cache. */
  private static boolean isContentsDirInAnyLayout(Path dir) {
    PathFragment path = dir.asFragment();
    int hash = path.segmentCount() - 2;
    return hash > 0
        && ENTRY_DIR_NAME.matcher(path.getSegment(hash)).matches()
        && isContentsDirName(path.getBaseName());
  }

  /** Like {@link #isContentsDirInAnyLayout}, but only for entries in this layout. */
  private static boolean isContentsDir(Path dir) {
    return isContentsDirInAnyLayout(dir) && entriesPathOf(dir).getBaseName().equals(LAYOUT_DIR);
  }

  /**
   * Returns whether a linked directory is in the old layout of this cache. If the path of the cache
   * ends in v2, that looks like the current layout of a cache in the parent directory.
   */
  private boolean isInOldLayout(Path dir) {
    if (path == null || dir.startsWith(root)) {
      return false;
    }
    if (!isContentsDirInAnyLayout(dir)) {
      return dir.startsWith(path);
    }
    Path entriesPath = entriesPathOf(dir);
    try {
      // Don't compare paths: locking the same file under two names crashes.
      return Files.isSameFile(entriesPath.getPathFile().toPath(), path.getPathFile().toPath());
    } catch (IOException e) {
      // One of them is missing or can't be accessed.
      return false;
    }
  }

  private static CandidateRepo entryWithContents(Path contentsDir) {
    return CandidateRepo.fromRecordedInputsFile(
        contentsDir.replaceName(contentsDir.getBaseName() + RECORDED_INPUTS_SUFFIX));
  }

  /** Whether a repo can use what it links to in the cache. */
  public enum LinkedEntry {
    /**
     * The repo links to an entry that is now leased, or to one in another cache, which is only
     * leased if possible, or doesn't link into a cache.
     */
    USABLE,
    /**
     * The repo links to an entry of the current cache in the layout of older Bazel versions. It
     * isn't kept from garbage collection, so the repo should be set up again. If that isn't
     * possible, see {@link #useLinkedEntryWithoutFetching}.
     */
    OLD_LAYOUT,
    /**
     * The repo links to an entry that garbage collection deleted or, in the current cache, that
     * can't be leased, so it must be set up again.
     */
    UNUSABLE,
  }

  /**
   * Adds the cache entry that {@code repoRoot} links to, if any, to the lease of the running
   * command. This keeps an entry that an earlier server linked and that this server reuses without
   * looking it up.
   */
  public LinkedEntry useLinkedEntry(String repoName, Path repoRoot) throws InterruptedException {
    Path contentsDir;
    try {
      contentsDir = repoRoot.getParentDirectory().getRelative(repoRoot.readSymbolicLink());
    } catch (IOException e) {
      // Not a symlink, so not a cache entry.
      return LinkedEntry.USABLE;
    }
    if (isInOldLayout(contentsDir)) {
      return LinkedEntry.OLD_LAYOUT;
    }
    // Another cache can be in a subdirectory of this one.
    if (!isContentsDir(contentsDir)) {
      return path != null && contentsDir.startsWith(root)
          ? LinkedEntry.UNUSABLE
          : LinkedEntry.USABLE;
    }
    var candidate = entryWithContents(contentsDir);
    synchronized (this) {
      // Taking the lock would create a cache that was deleted.
      // Check the entry only under the lock, since its files can be moving.
      if (!isExistingDirectory(entriesPathOf(contentsDir))) {
        return LinkedEntry.UNUSABLE;
      }
      try (var gcLock =
          FileSystemLock.get(entriesPathOf(contentsDir).getChild(LOCK_PATH), LockMode.SHARED)) {
        // Garbage collection deletes entries while it holds the lock exclusively, so an entry
        // that exists now stays until the lease ends.
        if (!candidate.exists()) {
          return LinkedEntry.UNUSABLE;
        }
        addToLease(candidate);
      } catch (IOException e) {
        logger.atWarning().withCause(e).log(
            "Could not lease repo contents cache entry %s", contentsDir);
        // Another cache may be read-only, and with --nofetch the repo can't be set up again.
        if (entriesPathOf(contentsDir).equals(root) || !candidate.exists()) {
          return LinkedEntry.UNUSABLE;
        }
      }
    }
    entryOfRepo.put(repoName, contentsDir);
    return LinkedEntry.USABLE;
  }

  /**
   * Like {@link #useLinkedEntry}, but for a repo that can't be set up again because fetching is
   * disabled, so that it also uses an entry in the layout of older Bazel versions. That entry is
   * kept until the running command ends, and during later commands until {@link #forgetLink}.
   *
   * @return whether the repo exists and can use what it links to
   */
  public boolean useLinkedEntryWithoutFetching(String repoName, Path repoRoot)
      throws IOException, InterruptedException {
    LinkedEntry linkedEntry = useLinkedEntry(repoName, repoRoot);
    if (linkedEntry != LinkedEntry.OLD_LAYOUT) {
      // Only now: the contents can be missing for a moment before the entry is leased.
      return linkedEntry == LinkedEntry.USABLE && repoRoot.exists();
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

  /**
   * Adds an entry to the lease in its cache. The caller must hold the cache-wide lock of that cache
   * shared.
   */
  @GuardedBy("this")
  private void addToLease(CandidateRepo candidate) throws IOException {
    if (commandLeases == null) {
      return;
    }
    Path entriesPath = entriesPathOf(candidate.contentsDir());
    Lease lease = commandLeases.get(entriesPath);
    if (lease != null && lease.entries().contains(candidate.id())) {
      return;
    }
    // The cache may have been deleted during the command, and with it the lease.
    if (lease == null || !lease.lockFile().exists() || !lease.entriesFile().exists()) {
      Lease deleted = lease;
      lease = createLease(entriesPath, deleted == null ? new HashSet<>() : deleted.entries());
      commandLeases.put(entriesPath, lease);
      if (deleted != null) {
        closeLeaseLock(deleted);
        deleteLeaseFile(deleted.entriesFile());
        deleteLeaseFile(deleted.lockFile());
      }
    }
    appendLines(lease.entriesFile(), ImmutableList.of(candidate.id()));
    lease.entries().add(candidate.id());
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
    // Measure the repo before changing anything, since this can be interrupted.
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
        addToLease(newEntry);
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
          writeSideFile(sizeFile(cacheRepoDir), Long.toString(size));
        } catch (IOException e) {
          // Garbage collection measures it.
          logger.atInfo().withCause(e).log("Could not write %s", sizeFile(cacheRepoDir));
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
        sizeFile(cacheRepoDir).delete();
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
   * writes through the symlink to it fail instead of changing it for every workspace. If that
   * fails, restores the permissions it changed and reports a warning: the entry is still correct,
   * just not protected.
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
    // The other links of a file share its permissions and can be outside of the cache.
    if ((mode & 0222) == 0 || (isFile && (int) attributes.get("nlink") > 1)) {
      return;
    }
    setUnixMode(path, mode & ~0222);
    changed.put(path, mode);
  }

  /** {@link Path#chmod} sets only the owner's permissions on some file systems. */
  private static void setUnixMode(Path path, int mode) throws IOException {
    Files.setAttribute(path.getFileSystem().getNioPath(path.asFragment()), "unix:mode", mode);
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
   * was interrupted or couldn't delete enough, for example because entries were in use.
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
    var leases = new LeaseReader(root.getChild(LEASES_PATH));
    deleteAllOrphans(leases, trashDir);
    boolean limited = collectLeastRecentlyUsed(maxSize, leases, trashDir);
    deleteUnusedSharedContents(trashDir);
    deleteTrash(trashDir);
    // Only now, so that a run that a new command interrupts is repeated after that command. No
    // command of this server adds entries while its idle tasks run.
    if (limited) {
      cachesToLimit.remove(root);
    }
  }

  /**
   * Fills {@link #linksOnDisk}, unless that was already done.
   *
   * @throws IOException if the repos can't be listed, so that their entries don't look unused
   */
  private synchronized void readLinksOnDisk() throws IOException {
    if (linksOnDiskRead) {
      return;
    }
    Collection<Dirent> dirents;
    try {
      dirents = externalRepoDir.readdir(Symlinks.NOFOLLOW);
    } catch (FileNotFoundException e) {
      if (!isGone(externalRepoDir)) {
        throw e;
      }
      dirents = ImmutableList.of();
    }
    for (Dirent dirent : dirents) {
      if (dirent.getType() != Dirent.Type.SYMLINK) {
        continue;
      }
      try {
        Path target =
            externalRepoDir.getRelative(
                externalRepoDir.getChild(dirent.getName()).readSymbolicLink());
        if (isContentsDirInAnyLayout(target)) {
          linksOnDisk.put(dirent.getName(), target);
        }
      } catch (IOException e) {
        // If this deletes the entry of the repo, useLinkedEntry has the repo fetched again.
        logger.atInfo().withCause(e).log("Could not read the link of repo %s", dirent.getName());
      }
    }
    linksOnDiskRead = true;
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
        }
      }
    }
    if (readOnly && !leasesUnreadable) {
      // Free space first: hashing takes long, and a new command interrupts it.
      deleteTrash(trashDir);
      shareIdenticalContents(leases, trashDir);
    }
    if (maxSize > 0 && !leasesUnreadable) {
      collectLeastRecentlyUsed(maxSize, leases, trashDir);
    }
    deleteUnusedSharedContents(trashDir);
    deleteTrash(trashDir);
    collectOldLayout(cutoff);
  }

  /**
   * Moves the old and duplicate entries of one predeclared inputs hash to the trash, except those
   * in {@code leased}. The caller must hold the cache-wide lock exclusively.
   */
  private void collect(Path entryDir, Instant cutoff, Set<String> leased, Path trashDir)
      throws InterruptedException {
    HashFunction sha256 = DigestHashFunction.SHA256.getHashFunction();
    // Sort all recorded input files by descending mtime, so that deduplication keeps around the
    // most recent entry. Read each mtime once: the commands of other servers touch entries they use
    // without holding the lock, and sorting by keys that change can throw.
    var mtimes = new HashMap<Path, Long>();
    var recordedInputsFiles =
        filesOf(entryDir).stream()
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
      boolean unusable;
      try {
        // A crash while sharing can leave an entry without contents.
        unusable =
            !candidate.contentsDir().isDirectory()
                || !seen.add(sha256.hashBytes(FileSystemUtils.readContent(recordedInputsFile)));
      } catch (IOException e) {
        logger.atInfo().log("Could not read %s: %s", recordedInputsFile, e);
        continue;
      }
      if (leased.contains(candidate.id())) {
        continue;
      }
      if (Instant.ofEpochSecond(0, getLastModifiedTimeOrZero(recordedInputsFile)).isBefore(cutoff)
          || unusable) {
        deleteEntry(candidate, trashDir);
      }
    }
  }

  /** The result of trying to delete an entry. */
  private enum Deletion {
    /** The contents are in the trash. */
    MOVED,
    /** Another garbage collection had deleted the entry or its contents. */
    GONE,
    /** Kept, since a command leases the entry or used it since it was listed. */
    IN_USE,
    /** Kept, since its files can't be moved, or a command of an older Bazel version runs. */
    UNMOVABLE,
  }

  /**
   * Deletes an entry, or keeps it whole if its contents can't be moved to the trash, as on Windows
   * while a file in them is open. The caller must hold the cache-wide lock exclusively.
   */
  @CanIgnoreReturnValue
  private Deletion deleteEntry(CandidateRepo candidate, Path trashDir) {
    // Recorded inputs without contents would look like an entry. If the server dies in between, the
    // orphan pass deletes what is left.
    Path stagedInputs = stagedFile(candidate.recordedInputsFile());
    try {
      candidate.recordedInputsFile().renameTo(stagedInputs);
    } catch (IOException e) {
      logMoveFailure(candidate.contentsDir(), e);
      return Deletion.UNMOVABLE;
    }
    boolean moved = false;
    boolean wasReadOnly = false;
    try {
      // Moving contents that are gone fails in the same way as moving them if the trash is gone.
      if (!isGone(candidate.contentsDir())) {
        wasReadOnly =
            candidate.contentsDir().isDirectory(Symlinks.NOFOLLOW)
                && !candidate.contentsDir().isWritable();
        moveToTrash(candidate.contentsDir(), trashDir);
        moved = true;
      }
    } catch (IOException e) {
      logMoveFailure(candidate.contentsDir(), e);
      try {
        // If a read-only entry stays writable, leave it to the orphan pass.
        if (!wasReadOnly || !candidate.contentsDir().isWritable()) {
          stagedInputs.renameTo(candidate.recordedInputsFile());
        }
      } catch (IOException e2) {
        logger.atInfo().withCause(e2).log("Could not keep %s", candidate.contentsDir());
      }
      return Deletion.UNMOVABLE;
    }
    try {
      stagedInputs.delete();
      sizeFile(candidate.contentsDir()).delete();
      contentsDigestFile(candidate.contentsDir()).delete();
    } catch (IOException e) {
      logger.atInfo().withCause(e).log(
          "Could not delete the files next to %s", candidate.contentsDir());
    }
    return moved ? Deletion.MOVED : Deletion.GONE;
  }

  /**
   * Runs the orphan pass on all entries. The size limit doesn't count contents without recorded
   * inputs, and a busy server may never run a garbage collection.
   */
  private void deleteAllOrphans(LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY || dirent.getName().startsWith("_")) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path entryDir = root.getChild(dirent.getName());
      // Without the lock, this also finds entries that are being added or deleted.
      if (!mayHaveOrphans(entryDir)) {
        continue;
      }
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          deleteOrphans(entryDir, leases.read(), trashDir);
          deleteIfUnused(entryDir, leases.leasedHashes());
        } catch (UnreadableLeaseException e) {
          logger.atInfo().withCause(e).log(
              "Not deleting repo contents without recorded inputs, since a lease can't be read");
          return;
        }
      }
    }
  }

  private static boolean mayHaveOrphans(Path entryDir) {
    Set<String> names =
        filesOf(entryDir).stream().map(Path::getBaseName).collect(toImmutableSet());
    return names.stream()
        .anyMatch(
            name ->
                name.endsWith(UNSHARED_CONTENTS_SUFFIX)
                    || (isContentsDirName(name)
                        && !names.contains(name + RECORDED_INPUTS_SUFFIX)));
  }

  private static boolean isExistingDirectory(Path dir) {
    try {
      return dir.isDirectory();
    } catch (IOException e) {
      return false;
    }
  }

  /** Returns the files of one predeclared inputs hash, or none if they can't be listed. */
  private static Collection<Path> filesOf(Path entryDir) {
    try {
      return entryDir.getDirectoryEntries();
    } catch (IOException e) {
      logListFailure(entryDir, e);
      return ImmutableList.of();
    }
  }

  private static void logListFailure(Path entryDir, IOException e) {
    // Every run lists such a directory more than once, so don't log the stack trace.
    logger.atInfo().log("Could not list %s: %s", entryDir, e);
  }

  /**
   * Moves the contents directories and symlinks of one predeclared inputs hash that have no
   * recorded inputs file to the trash and deletes staged files and size and contents digest files
   * without an entry, except those of the entries in {@code leased}. They are left behind by a move
   * into the cache or a {@link #deleteEntry} that failed or whose server died: {@link #moveToCache}
   * leases an entry before it creates anything. Also moves the contents that {@link
   * #linkSharedContents} set aside to the trash. Only files, directories and symlinks named like
   * those {@link #moveToCache} and garbage collection create are considered. The caller must hold
   * the cache-wide lock exclusively.
   */
  private void deleteOrphans(Path entryDir, Set<String> leased, Path trashDir)
      throws InterruptedException {
    Collection<Dirent> dirents;
    try {
      dirents = entryDir.readdir(Symlinks.NOFOLLOW);
    } catch (IOException e) {
      logListFailure(entryDir, e);
      return;
    }
    Set<String> names = dirents.stream().map(Dirent::getName).collect(toImmutableSet());
    for (Dirent dirent : dirents) {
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
      boolean hasEntry = names.contains(uuid + RECORDED_INPUTS_SUFFIX);
      boolean isDirectory = dirent.getType() == Dirent.Type.DIRECTORY;
      boolean isContents =
          extension < 0 && (isDirectory || dirent.getType() == Dirent.Type.SYMLINK);
      boolean isSideFile = name.endsWith(SIZE_SUFFIX) || name.endsWith(CONTENTS_DIGEST_SUFFIX);
      if (dirent.getType() == Dirent.Type.FILE
          && (name.endsWith(STAGED_SUFFIX) || (isSideFile && !hasEntry))) {
        try {
          orphan.delete();
        } catch (IOException e) {
          logger.atInfo().withCause(e).log("Could not delete %s", orphan);
        }
      } else if ((isContents && !hasEntry)
          // Set aside by a garbage collection that died.
          || (isDirectory && name.endsWith(UNSHARED_CONTENTS_SUFFIX))) {
        try {
          moveToTrash(orphan, trashDir);
        } catch (FileNotFoundException e) {
          // Already deleted, or the trash was.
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

  /**
   * Returns whether a file or directory doesn't exist. A {@link FileNotFoundException} doesn't
   * tell, since failures such as too many open files throw it too.
   */
  private static boolean isGone(Path file) throws IOException {
    return !file.getParentDirectory().getDirectoryEntries().contains(file);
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
    // Not through a symlink: the shared contents must stay read-only.
    boolean makeWritable =
        contentsDir.isDirectory(Symlinks.NOFOLLOW) && !contentsDir.isWritable();
    if (makeWritable) {
      contentsDir.setWritable(true);
    }
    try {
      // Use a UUID to avoid clashes.
      contentsDir.renameTo(trashDir.getChild(UUID.randomUUID().toString()));
    } catch (IOException e) {
      if (makeWritable) {
        try {
          contentsDir.setWritable(false);
        } catch (IOException restoreFailure) {
          e.addSuppressed(restoreFailure);
        }
      }
      throw e;
    }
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
    deleteTrash(trashDir.getDirectoryEntries());
  }

  private static void deleteTrash(Collection<Path> trashEntries) throws InterruptedException {
    for (Path trashEntry : trashEntries) {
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
    // There are some if this is also the current layout of a cache in the parent directory.
    var leases = new LeaseReader(path.getChild(LEASES_PATH));
    for (String name : oldEntryDirs) {
      if (name.equals(TRASH_PATH)) {
        continue;
      }
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      try (var lock = FileSystemLock.tryGet(oldLock, LockMode.EXCLUSIVE)) {
        Set<String> leased = leases.read();
        oldTrash.createDirectoryAndParents();
        Path entryDir = path.getChild(name);
        if (!cutoff.equals(Instant.MIN)) {
          collect(entryDir, cutoff, leased, oldTrash);
        }
        // Only look for orphans in directories that the old layout creates. Any other directory,
        // such as one of a different layout sharing this root, is not ours to delete.
        if (ENTRY_DIR_NAME.matcher(name).matches()) {
          deleteOrphans(entryDir, leased, oldTrash);
        }
      } catch (LockAlreadyHeldException e) {
        // An older server is running a command, or a newer one that uses an old entry.
        return;
      } catch (UnreadableLeaseException e) {
        logger.atWarning().withCause(e).log(
            "Not collecting old repo contents cache entries, since a lease can't be read");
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
    deleteTrash(trashEntries);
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

    /** The entries of each lease of the running command, cached while the lease doesn't change. */
    private final Map<String, ImmutableSet<String>> ownEntries = new HashMap<>();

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
        if (commandLeases != null) {
          // The cache of an earlier path can be this one under another name, so include all.
          for (Lease lease : commandLeases.values()) {
            ownIds.add(lease.id());
            // Entries are only ever added to a lease.
            current.add(
                ownEntries.compute(
                    lease.id(),
                    (id, cached) ->
                        cached != null && cached.size() == lease.entries().size()
                            ? cached
                            : ImmutableSet.copyOf(lease.entries())));
          }
        }
      }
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
      // Telling that it doesn't exist would take listing all entries next to it.
      leasesDir.createDirectoryAndParents();
      Collection<Path> files = leasesDir.getDirectoryEntries();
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
      } catch (IOException e) {
        try {
          if (e instanceof FileNotFoundException && isGone(entriesFile)) {
            // The command is ending.
            return ImmutableSet.of();
          }
        } catch (IOException e2) {
          e.addSuppressed(e2);
        }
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

  private static void logMeasureFailure(Path contentsDir, IOException e) {
    logger.atInfo().log("Could not measure %s: %s", contentsDir, e);
  }

  private Path sharedContentsDir() {
    return root.getChild(SHARED_CONTENTS_DIR);
  }

  private static PathFragment sharedContentsTarget(String name) {
    return PathFragment.create("..").getRelative(SHARED_CONTENTS_DIR).getRelative(name);
  }

  @Nullable
  private static String sharedContentsName(Path contentsDir) throws IOException {
    if (!contentsDir.isSymbolicLink()) {
      return null;
    }
    PathFragment target = contentsDir.readSymbolicLink();
    String name = target.getBaseName();
    return target.equals(sharedContentsTarget(name)) ? name : null;
  }

  private List<Path> entryDirs() throws IOException {
    return root.readdir(Symlinks.NOFOLLOW).stream()
        .filter(dirent -> dirent.getType() == Dirent.Type.DIRECTORY)
        .filter(dirent -> !dirent.getName().startsWith("_"))
        .map(dirent -> root.getChild(dirent.getName()))
        .toList();
  }

  private record HashedEntry(CandidateRepo candidate, String key) {}

  private void shareIdenticalContents(LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    // Largest first, one size at a time, since a new command can interrupt this at any point.
    var entriesBySize = new TreeMap<Long, List<CandidateRepo>>(Comparator.reverseOrder());
    for (Path entryDir : entryDirs()) {
      for (Path file : filesOf(entryDir)) {
        if (!file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
          continue;
        }
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        var candidate = CandidateRepo.fromRecordedInputsFile(file);
        Path contentsDir = candidate.contentsDir();
        try {
          if (contentsDir.isDirectory(Symlinks.NOFOLLOW) && isReadOnly(contentsDir)) {
            entriesBySize
                .computeIfAbsent(getSize(contentsDir), size -> new ArrayList<>())
                .add(candidate);
          }
        } catch (IOException e) {
          logMeasureFailure(contentsDir, e);
        }
      }
    }
    var sharedSizes = new HashSet<Long>();
    if (!entriesBySize.isEmpty() && sharedContentsDir().isDirectory(Symlinks.NOFOLLOW)) {
      for (Dirent dirent : sharedContentsDir().readdir(Symlinks.NOFOLLOW)) {
        if (dirent.getType() == Dirent.Type.DIRECTORY) {
          Path shared = sharedContentsDir().getChild(dirent.getName());
          try {
            sharedSizes.add(getSize(shared));
          } catch (IOException e) {
            logMeasureFailure(shared, e);
          }
        }
      }
    }
    for (var sameSize : entriesBySize.entrySet()) {
      if (sameSize.getValue().size() < 2 && !sharedSizes.contains(sameSize.getKey())) {
        continue;
      }
      for (var identical : byDigest(sameSize.getValue()).entrySet()) {
        share(identical.getKey(), identical.getValue(), leases, trashDir);
      }
    }
  }

  private Map<String, List<HashedEntry>> byDigest(List<CandidateRepo> candidates)
      throws InterruptedException {
    var entriesByDigest = new HashMap<String, List<HashedEntry>>();
    for (CandidateRepo candidate : candidates) {
      try {
        HashedContents hashed = hashContents(candidate.contentsDir());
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
    return entriesByDigest;
  }

  private void share(String digest, List<HashedEntry> entries, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    Path shared = sharedContentsDir().getChild(digest);
    String sharedKey = null;
    if (shared.isDirectory(Symlinks.NOFOLLOW)) {
      sharedKey = keyIfUnchanged(shared);
      if (sharedKey == null) {
        return;
      }
    } else if (entries.size() < 2) {
      return;
    }
    for (HashedEntry entry : entries) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          if (!leases.read().contains(entry.candidate().id())) {
            sharedKey = linkSharedContents(entry, shared, sharedKey, trashDir);
          }
        } catch (UnreadableLeaseException e) {
          logger.atWarning().withCause(e).log(
              "Not sharing repo contents, since a lease can't be read");
          return;
        }
      }
    }
  }

  @Nullable
  private String keyIfUnchanged(Path shared) throws InterruptedException {
    try {
      HashedContents hashed = hashContents(shared);
      if (hashed != null && hashed.digest().equals(shared.getBaseName())) {
        return hashed.key();
      }
      logger.atWarning().log("Not sharing the changed repo contents %s with more entries", shared);
    } catch (IOException e) {
      logger.atInfo().withCause(e).log("Could not hash the shared repo contents %s", shared);
    }
    return null;
  }

  /** The caller must hold the cache-wide lock exclusively. */
  @Nullable
  private String linkSharedContents(
      HashedEntry entry, Path shared, @Nullable String sharedKey, Path trashDir)
      throws InterruptedException {
    Path contentsDir = entry.candidate().contentsDir();
    Path ownContents =
        contentsDir.replaceName(contentsDir.getBaseName() + UNSHARED_CONTENTS_SUFFIX);
    boolean create;
    try {
      // The entry was hashed without the lock.
      if (!entry.candidate().recordedInputsFile().exists()
          || !contentsDir.isDirectory(Symlinks.NOFOLLOW)
          || !hasKey(contentsDir, entry.key())) {
        return sharedKey;
      }
      sharedContentsDir().createDirectoryAndParents();
      create = !shared.exists(Symlinks.NOFOLLOW);
      // The next garbage collection hashes contents that another server moved there meanwhile.
      if (!create && (sharedKey == null || !hasKey(shared, sharedKey))) {
        return sharedKey;
      }
      // A deleteUnusedSharedContents that already looked for links then keeps them.
      (create ? contentsDir : shared).setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    } catch (IOException e) {
      logShareFailure(contentsDir, e);
      return sharedKey;
    }
    try {
      // From here until the link exists, a crash leaves an entry that lookups skip and the next
      // garbage collection deletes.
      moveContents(entry.candidate(), contentsDir, ownContents);
      if (create) {
        moveReadOnlyDirectory(ownContents, shared);
      }
      contentsDir.createSymbolicLink(sharedContentsTarget(shared.getBaseName()));
    } catch (IOException e) {
      try {
        if (contentsDir.isSymbolicLink()) {
          contentsDir.delete();
        }
        if (create && shared.exists(Symlinks.NOFOLLOW)) {
          moveReadOnlyDirectory(shared, ownContents);
        }
        if (ownContents.exists(Symlinks.NOFOLLOW)) {
          moveContents(entry.candidate(), ownContents, contentsDir);
        }
      } catch (IOException restoreFailure) {
        e.addSuppressed(restoreFailure);
      }
      logShareFailure(contentsDir, e);
      return sharedKey;
    }
    try {
      moveOrDelete(sizeFile(contentsDir), sizeFile(shared), create);
      moveOrDelete(contentsDigestFile(contentsDir), contentsDigestFile(shared), create);
      if (!create) {
        moveToTrash(ownContents, trashDir);
      }
    } catch (IOException e) {
      // The orphan pass deletes what is left.
      logger.atInfo().withCause(e).log("Could not clean up after sharing %s", contentsDir);
    }
    return create ? entry.key() : sharedKey;
  }

  private static void logShareFailure(Path contentsDir, IOException e) {
    logger.atWarning().withCause(e).log(
        "Could not share the contents of the repo contents cache entry %s", contentsDir);
  }

  private static void moveOrDelete(Path file, Path target, boolean move) throws IOException {
    if (move && file.exists()) {
      file.renameTo(target);
    } else {
      file.delete();
    }
  }

  private static void moveContents(CandidateRepo candidate, Path contents, Path target)
      throws IOException {
    Path recordedInputs = candidate.recordedInputsFile();
    Path stagedInputs = stagedFile(recordedInputs);
    // They are still staged if this undoes a move that failed.
    if (recordedInputs.exists()) {
      recordedInputs.renameTo(stagedInputs);
    }
    try {
      moveReadOnlyDirectory(contents, target);
    } catch (IOException e) {
      try {
        // With its recorded inputs, the entry is usable, so it must not be writable.
        if (contents.isDirectory(Symlinks.NOFOLLOW) && isReadOnly(contents)) {
          stagedInputs.renameTo(recordedInputs);
        }
      } catch (IOException restoreFailure) {
        e.addSuppressed(restoreFailure);
      }
      throw e;
    }
    stagedInputs.renameTo(recordedInputs);
  }

  /** On macOS, every rename of a directory needs write permission on it. */
  private static void moveReadOnlyDirectory(Path dir, Path target) throws IOException {
    dir.setWritable(true);
    try {
      dir.renameTo(target);
    } catch (IOException e) {
      try {
        dir.setWritable(false);
      } catch (IOException restoreFailure) {
        e.addSuppressed(restoreFailure);
      }
      throw e;
    }
    target.setWritable(false);
  }

  private void deleteUnusedSharedContents(Path trashDir) throws InterruptedException, IOException {
    if (!sharedContentsDir().isDirectory(Symlinks.NOFOLLOW)) {
      return;
    }
    var filesByName = new HashMap<String, List<Path>>();
    for (Path file : sharedContentsDir().getDirectoryEntries()) {
      String name = file.getBaseName();
      int extension = name.indexOf('.');
      filesByName
          .computeIfAbsent(
              extension < 0 ? name : name.substring(0, extension), unused -> new ArrayList<>())
          .add(file);
    }
    if (filesByName.isEmpty()) {
      return;
    }
    Instant start;
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        start = fileSystemNow();
      }
    }
    try {
      filesByName.keySet().removeAll(linkedSharedContents());
    } catch (IOException e) {
      logger.atInfo().withCause(e).log(
          "Not deleting shared repo contents, since the links to them can't be read");
      return;
    }
    for (var unused : filesByName.entrySet()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path shared = sharedContentsDir().getChild(unused.getKey());
      synchronized (this) {
        try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
          FileStatus status = shared.statIfFound(Symlinks.NOFOLLOW);
          if (status != null) {
            // Another garbage collection may have linked them after this one looked for links.
            if (!Instant.ofEpochSecond(0, status.getLastModifiedTimeNanos()).isBefore(start)) {
              continue;
            }
            moveToTrash(shared, trashDir);
          }
          for (Path file : unused.getValue()) {
            if (!file.equals(shared)) {
              file.delete();
            }
          }
        } catch (IOException e) {
          logMoveFailure(shared, e);
        }
      }
    }
  }

  /** Counts entries without recorded inputs too, since those can be put back. */
  private Set<String> linkedSharedContents() throws InterruptedException, IOException {
    var linked = new HashSet<String>();
    for (Path entryDir : entryDirs()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      for (Dirent dirent : entryDir.readdir(Symlinks.NOFOLLOW)) {
        if (dirent.getType() == Dirent.Type.SYMLINK) {
          String shared = sharedContentsName(entryDir.getChild(dirent.getName()));
          if (shared != null) {
            linked.add(shared);
          }
        }
      }
    }
    return linked;
  }

  private record HashedContents(String digest, String key) {}

  @Nullable
  private HashedContents hashContents(Path contentsDir) throws InterruptedException, IOException {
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
    writeSideFileIfPresent(contentsDir, digestFile, tree.key() + "\n" + digest);
    return new HashedContents(digest, tree.key());
  }

  private static Path contentsDigestFile(Path contentsDir) {
    return contentsDir.replaceName(contentsDir.getBaseName() + CONTENTS_DIGEST_SUFFIX);
  }

  /** The key covers ctimes, which every change updates and nobody can set back. */
  private record TreeMetadata(HashCode metadata, String key, List<Path> files) {}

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

  private static boolean hasKey(Path contentsDir, String key)
      throws InterruptedException, IOException {
    TreeMetadata tree = readTreeMetadata(contentsDir);
    return tree != null && tree.key().equals(key);
  }

  private static final class DigestedTree {
    final Path root;
    final Hasher metadata = CONTENTS_HASH.getHashFunction().newHasher();
    final Hasher changeTimes = CONTENTS_HASH.getHashFunction().newHasher();
    final List<Path> files = new ArrayList<>();

    DigestedTree(Path root) {
      this.root = root;
    }
  }

  /** Returns false if the tree can't be shared, since a write could still change it. */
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
    // Moving the root changes its ctime.
    if (!dir.equals(tree.root)) {
      tree.changeTimes.putLong(changeTimeNanos(dirAttributes));
    }
    var metadata = ByteStreams.newDataOutput();
    // Path#setWritable, used to move the root, can clear its setgid and sticky bits.
    metadata.writeShort(dirMode & 0555);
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
          // Not normalized: `a/../x` and `x` differ if `a` is missing or a symlink.
          writeString(metadata, child.readSymbolicLinkRaw());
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

  private static boolean isReadOnly(Path path) throws IOException {
    return ((int) unixAttributes(path).get("mode") & 0222) == 0;
  }

  private static Map<String, Object> unixAttributes(Path path) throws IOException {
    return Files.readAttributes(
        path.getFileSystem().getNioPath(path.asFragment()),
        "unix:mode,nlink,size,ctime",
        LinkOption.NOFOLLOW_LINKS);
  }

  private static void writeString(ByteArrayDataOutput out, String string) {
    out.writeInt(string.length());
    out.write(string.getBytes(ISO_8859_1));
  }

  private record SizedEntry(
      CandidateRepo candidate,
      long mtimeNanos,
      long size,
      @Nullable String sharedContents,
      boolean oldLayout) {
    long sizeOnce(Set<String> counted) {
      return sharedContents == null || counted.add(sharedContents) ? size : 0;
    }
  }

  /**
   * Moves the least recently used entries to the trash until the cache is at most {@code maxSize}
   * bytes. Entries that repos of this server link and entries leased by running commands are kept,
   * and so are entries used since they were measured.
   *
   * <p>The entries that older Bazel versions keep next to {@link #LAYOUT_DIR} count too, unless a
   * command holds the old lock. As in {@link #collectOldLayout}, they can't be deleted then.
   *
   * <p>The most recently used entry that doesn't fit into the limit is deleted, and then all older
   * ones, oldest first. An entry that can't be moved doesn't count, or every run would delete all
   * older ones in vain.
   *
   * @return whether the cache is within the limit now. If not, entries were in use or couldn't be
   *     deleted, and running this again after that may delete them.
   */
  private boolean collectLeastRecentlyUsed(long maxSize, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException {
    try {
      readLinksOnDisk();
    } catch (IOException e) {
      logger.atWarning().withCause(e).log(
          "Not limiting the repo contents cache size, since the repos on disk can't be listed");
      return false;
    }
    var entries = new ArrayList<SizedEntry>();
    addSizedEntries(root, /* oldLayout= */ false, entries);
    addSizedEntries(path, /* oldLayout= */ true, entries);
    var oldLeases = new LeaseReader(path.getChild(LEASES_PATH));
    long undeletable = 0;
    var counted = new HashSet<String>();
    if (entries.stream().mapToLong(entry -> entry.sizeOnce(counted)).sum() > maxSize
        && entries.stream().anyMatch(SizedEntry::oldLayout)) {
      try (var oldLock = tryLockOldLayout()) {
        if (oldLock == null) {
          undeletable =
              entries.stream().filter(SizedEntry::oldLayout).mapToLong(SizedEntry::size).sum();
          entries.removeIf(SizedEntry::oldLayout);
        }
      }
    }
    long inUse = 0;
    var sharedInUse = new HashSet<String>();
    Set<String> linked = linkedEntries();
    var candidates = new ArrayList<SizedEntry>();
    for (SizedEntry entry : entries) {
      if (linked.contains(entry.candidate().id())) {
        inUse += entry.sizeOnce(sharedInUse);
      } else {
        candidates.add(entry);
      }
    }
    long linkedSize = inUse;
    candidates.sort(comparingLong(SizedEntry::mtimeNanos).reversed());
    long kept = 0;
    int firstToDelete = 0;
    boolean deleteOlder = false;
    while (true) {
      if (!deleteOlder || firstToDelete == candidates.size()) {
        deleteOlder = false;
        kept = inUse;
        firstToDelete = 0;
        var sharedKept = new HashSet<String>(sharedInUse);
        while (firstToDelete < candidates.size()) {
          long size = candidates.get(firstToDelete).sizeOnce(sharedKept);
          if (kept + size > maxSize) {
            break;
          }
          kept += size;
          firstToDelete++;
        }
        if (firstToDelete == candidates.size()) {
          break;
        }
      }
      SizedEntry entry = candidates.remove(deleteOlder ? candidates.size() - 1 : firstToDelete);
      try {
        switch (deleteSizedEntry(entry, entry.oldLayout() ? oldLeases : leases, trashDir)) {
          case MOVED -> deleteOlder = true;
          case IN_USE -> inUse += entry.sizeOnce(sharedInUse);
          case UNMOVABLE -> undeletable += entry.sizeOnce(sharedInUse);
          case GONE -> {}
        }
      } catch (UnreadableLeaseException e) {
        logger.atWarning().withCause(e).log(
            "Not limiting the repo contents cache size, since a lease can't be read");
        return false;
      }
    }
    if (linkedSize > maxSize) {
      sizeExcess = new SizeExcess(path, maxSize, kept + undeletable);
    } else {
      sizeExcess = null;
      lastSizeWarning = null;
    }
    return kept + undeletable <= maxSize;
  }

  private Deletion deleteSizedEntry(SizedEntry entry, LeaseReader leases, Path trashDir)
      throws InterruptedException, IOException, UnreadableLeaseException {
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    // As in runGc, the lock is released after each deletion.
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.EXCLUSIVE)) {
        if (!entry.oldLayout()) {
          return deleteIfUnleasedAndUnused(
              entry.candidate(), entry.mtimeNanos(), leases.read(), leases, trashDir);
        }
        try (var oldLock = tryLockOldLayout()) {
          return oldLock == null
              ? Deletion.UNMOVABLE
              : deleteIfUnleasedAndUnused(
                  entry.candidate(), entry.mtimeNanos(), leases.read(), leases, trashDir);
        }
      }
    }
  }

  /**
   * Takes the lock that allows to delete entries of the old layout, or returns null if that isn't
   * possible.
   */
  @Nullable
  private FileSystemLock tryLockOldLayout() throws IOException {
    try {
      return FileSystemLock.tryGet(path.getChild(LOCK_PATH), LockMode.EXCLUSIVE);
    } catch (LockAlreadyHeldException e) {
      return null;
    } catch (IOException e) {
      logger.atInfo().withCause(e).log(
          "Not limiting the size of the old layout of the repo contents cache %s", path);
      return null;
    }
  }

  /**
   * Returns the {@linkplain CandidateRepo#id IDs} of the entries that repos of this server link.
   * They still do after the command that leased the entries has ended, so deleting such an entry
   * would leave a dangling link, and the next command would fetch the repo again. With a limit that
   * the workspace alone exceeds, that would happen after every command.
   *
   * <p>These are IDs since links can lead to the cache by another path.
   */
  private Set<String> linkedEntries() {
    return Stream.of(entryOfRepo, oldLayoutEntryOfRepo, linksOnDisk)
        .flatMap(contentsDirs -> contentsDirs.values().stream())
        .map(contentsDir -> entryWithContents(contentsDir).id())
        .collect(toImmutableSet());
  }

  /**
   * Returns a warning for the user if the cache was left larger than {@code maxSize} because repos
   * of this server link its entries, or null. It returns each such warning once.
   */
  @Nullable
  public String sizeLimitWarning(long maxSize) {
    SizeExcess excess = sizeExcess;
    var warning = new SizeExcess(path, maxSize, /* total= */ 0);
    if (excess == null
        || !excess.path().equals(path)
        || excess.maxSize() != maxSize
        || warning.equals(lastSizeWarning)) {
      return null;
    }
    lastSizeWarning = warning;
    return """
    The repo contents cache [%s] holds %s, more than the %s that \
    --repo_contents_cache_gc_max_size allows, since repos in this output base link its entries. \
    Raise the limit to avoid this warning.\
    """
        .formatted(
            path,
            StringUtilities.bytesCountToDisplayString(excess.total()),
            StringUtilities.bytesCountToDisplayString(maxSize));
  }

  /** Measures the entries in {@code layoutDir}, which is {@link #root} or {@link #path}. */
  private void addSizedEntries(Path layoutDir, boolean oldLayout, List<SizedEntry> entries)
      throws InterruptedException, IOException {
    for (Dirent dirent : layoutDir.readdir(Symlinks.NOFOLLOW)) {
      if (dirent.getType() != Dirent.Type.DIRECTORY
          || !ENTRY_DIR_NAME.matcher(dirent.getName()).matches()) {
        continue;
      }
      for (Path file : filesOf(layoutDir.getChild(dirent.getName()))) {
        if (!file.getBaseName().endsWith(RECORDED_INPUTS_SUFFIX)) {
          continue;
        }
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        var candidate = CandidateRepo.fromRecordedInputsFile(file);
        Path contentsDir = candidate.contentsDir();
        long mtimeNanos = getLastModifiedTimeOrZero(file);
        try {
          String shared = oldLayout ? null : sharedContentsName(contentsDir);
          long size = getSize(shared == null ? contentsDir : sharedContentsDir().getChild(shared));
          entries.add(new SizedEntry(candidate, mtimeNanos, size, shared, oldLayout));
        } catch (IOException e) {
          logMeasureFailure(contentsDir, e);
        }
      }
    }
  }

  /**
   * Deletes an entry that no lease lists and that wasn't used since it was listed with the given
   * mtime. The caller must hold the cache-wide lock exclusively.
   */
  private Deletion deleteIfUnleasedAndUnused(
      CandidateRepo candidate,
      long mtimeNanos,
      Set<String> leased,
      LeaseReader leases,
      Path trashDir)
      throws IOException {
    if (leased.contains(candidate.id())) {
      return Deletion.IN_USE;
    }
    FileStatus status = candidate.recordedInputsFile().statIfFound();
    if (status == null) {
      return Deletion.GONE;
    }
    if (status.getLastModifiedTimeNanos() != mtimeNanos) {
      return Deletion.IN_USE;
    }
    Deletion deletion = deleteEntry(candidate, trashDir);
    deleteIfUnused(candidate.contentsDir().getParentDirectory(), leases.leasedHashes());
    return deletion;
  }

  private static Path sizeFile(Path contentsDir) {
    return contentsDir.replaceName(contentsDir.getBaseName() + SIZE_SUFFIX);
  }

  /**
   * Returns the size of an entry from its size file. An entry without one, such as one an older
   * version of this cache created, is measured once and the size file written.
   */
  private long getSize(Path contentsDir) throws InterruptedException, IOException {
    Path sizeFile = sizeFile(contentsDir);
    try {
      return Long.parseLong(new String(FileSystemUtils.readContent(sizeFile), ISO_8859_1).trim());
    } catch (IOException | NumberFormatException e) {
      // Not written yet.
    }
    long size = treeSize(contentsDir);
    writeSideFileIfPresent(contentsDir, sizeFile, Long.toString(size));
    return size;
  }

  private void writeSideFileIfPresent(Path contentsDir, Path file, String content)
      throws InterruptedException {
    // Garbage collection can't delete the entry meanwhile, which would leave the file behind.
    synchronized (this) {
      try (var lock = FileSystemLock.get(root.getChild(LOCK_PATH), LockMode.SHARED)) {
        if (contentsDir.isDirectory(Symlinks.NOFOLLOW)) {
          writeSideFile(file, content);
        }
      } catch (IOException e) {
        logger.atInfo().withCause(e).log("Could not write %s", file);
      }
    }
  }

  /**
   * Writes a file next to an entry. Readers don't hold the cache-wide lock, so the file is
   * staged next to it and then renamed into place. The caller must hold that lock shared or have
   * leased the entry, so that garbage collection doesn't delete the staged file meanwhile. Servers
   * that measure the same entry at the same time write the same content.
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
