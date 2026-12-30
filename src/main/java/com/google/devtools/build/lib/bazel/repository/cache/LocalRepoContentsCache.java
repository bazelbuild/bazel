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
import com.google.devtools.build.lib.server.ExecLock;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.IdleTaskException;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockAlreadyHeldException;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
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
 * file is older than {@code --repo_contents_cache_gc_max_age} are garbage collected, and so are
 * contents directories that have no recorded inputs file.
 *
 * <p>While a command runs, its server lists the entries it uses in a lease file in {@link
 * #LEASES_PATH} and holds a shared lock on the lease's lock file. For {@code bazel run}, the lock
 * is then handed over to the client and the program it executes, so the lease lives as long as the
 * program. Garbage collection skips the entries listed in the leases whose lock file is locked.
 * Commands hold the cache-wide lock {@link #LOCK_PATH} shared only while they change a lease or
 * create an entry's directory, and garbage collection holds it exclusively for one predeclared
 * inputs hash at a time.
 */
public final class LocalRepoContentsCache {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  public static final String RECORDED_INPUTS_SUFFIX = ".recorded_inputs";

  /**
   * The path to a "lock" file, relative to {@link #LAYOUT_DIR}. Commands hold it shared while they
   * change a lease or create an entry's directory. Garbage collection holds it exclusively while it
   * reads the leases and deletes entries.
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

  /** The lease files of one command, and the entries listed in them. */
  private record Lease(
      String id, Path lockFile, Path entriesFile, FileSystemLock lock, Set<String> entries) {}

  public void setPath(@Nullable Path path) {
    this.path = path;
    this.root = path == null ? null : path.getChild(LAYOUT_DIR);
  }

  @Nullable
  public Path getPath() {
    return path;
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
        return recordedInputsFile.exists() && contentsDir.isDirectory(Symlinks.NOFOLLOW);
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
   * Starts the leases of a command. They list the entries that the repos of this server linked in
   * earlier commands, so that garbage collection keeps them while the command runs. Some may be in
   * the cache of an earlier path, also if the cache is disabled now.
   */
  public synchronized void startCommand() throws IOException, InterruptedException {
    Preconditions.checkState(commandLeases == null, "a command is already running");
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
   * Ends the leases of the running command, if any.
   *
   * <p>Failing to delete the lease files doesn't fail the command: once the lease lock is released,
   * garbage collection deletes the lease as one of a dead server.
   */
  public synchronized void endCommand() {
    if (commandLeases == null) {
      return;
    }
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
   * Forgets the entry a repo of this server linked, before the repo is set up again, so that later
   * commands don't lease an entry the repo no longer links.
   */
  public void forgetLink(String repoName) {
    entryOfRepo.remove(repoName);
    oldLayoutEntryOfRepo.remove(repoName);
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
      if (!candidate.exists()) {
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
        if (entriesPathOf(contentsDir).equals(root)) {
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
    try {
      // Now perform the move, and afterwards, restore the marker file.
      try {
        fetchedRepoDir.renameTo(cacheRepoDir);
      } catch (IOException e) {
        cacheRepoDir.createDirectoryAndParents();
        FileSystemUtils.moveTreesBelow(fetchedRepoDir, cacheRepoDir);
      }
      temporaryMarker.renameTo(cacheRecordedInputsFile);
    } catch (IOException e) {
      // Don't keep contents without recorded inputs. If this fails too, garbage collection collects
      // them once the lease has ended.
      try {
        if (cacheRepoDir.exists(Symlinks.NOFOLLOW)) {
          moveToTrash(cacheRepoDir, ensureTrashDir());
        }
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
        } catch (IOException e) {
          throw new IdleTaskException(e);
        }
      }
    };
  }

  private void runGc(Duration maxAge) throws InterruptedException, IOException {
    root.createDirectoryAndParents();
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    Instant now = Instant.ofEpochSecond(0, root.getLastModifiedTimeNanos());
    Instant cutoff = maxAge.isZero() ? Instant.MIN : now.minus(maxAge);
    Path trashDir = ensureTrashDir();
    if (!isOwnDirectory(trashDir)) {
      return;
    }
    var leases = new LeaseReader(root.getChild(LEASES_PATH));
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
          break;
        } catch (FileNotFoundException e) {
          // Another garbage collection deleted the empty entry directory.
        }
      }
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
        recordedInputsFile.delete();
        try {
          moveToTrash(candidate.contentsDir(), trashDir);
        } catch (FileNotFoundException e) {
          // Already deleted.
        } catch (IOException e) {
          // Don't stop the garbage collection. The orphan pass collects the contents later.
          logMoveFailure(candidate.contentsDir(), e);
        }
      }
    }
  }

  /**
   * Moves the contents directories of one predeclared inputs hash that have no recorded inputs file
   * to the trash and deletes staged files, except those of the entries in {@code leased}. They are
   * left behind by a move into the cache that failed or whose server died, or by a garbage
   * collection that couldn't move the contents to the trash: {@link #moveToCache} leases an entry
   * before it creates anything. Only files and directories named like those {@link #moveToCache}
   * creates are considered. The caller must hold the cache-wide lock exclusively.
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
      if (dirent.getType() == Dirent.Type.FILE && name.endsWith(STAGED_SUFFIX)) {
        try {
          orphan.delete();
        } catch (IOException e) {
          logger.atInfo().withCause(e).log("Could not delete %s", orphan);
        }
      } else if (dirent.getType() == Dirent.Type.DIRECTORY
          && extension < 0
          && !entryDir.getChild(uuid + RECORDED_INPUTS_SUFFIX).exists()) {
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

  private static long getLastModifiedTimeOrZero(Path path) {
    try {
      return path.getLastModifiedTimeNanos();
    } catch (IOException e) {
      // If we can't read the mtime from the entry, it's broken and treated as outdated.
      return 0L;
    }
  }
}
