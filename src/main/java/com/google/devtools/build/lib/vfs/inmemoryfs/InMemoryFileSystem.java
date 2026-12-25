// Copyright 2019 The Bazel Authors. All rights reserved.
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
//
package com.google.devtools.build.lib.vfs.inmemoryfs;

import static com.google.common.base.MoreObjects.firstNonNull;
import static com.google.devtools.build.lib.collect.CollectionUtils.isNullOrEmpty;

import com.google.common.base.Preconditions;
import com.google.common.collect.Iterators;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.clock.JavaClock;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileAccessException;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSymlinkLoopException;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.errorprone.annotations.CheckReturnValue;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.channels.SeekableByteChannel;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Deque;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import javax.annotation.Nullable;

/**
 * This class provides a complete in-memory file system.
 *
 * <p>Naming convention: we use "path" for all {@link Path} variables, since these represent *names*
 * and we use "node" or "inode" for InMemoryContentInfo variables, since these correspond to inodes
 * in the UNIX file system.
 *
 * <p>The code is structured to be as similar to the implementation of UNIX "namei" as is reasonably
 * possibly. This provides a firm reference point for many concepts and makes compatibility easier
 * to achieve.
 *
 * <p>Although this filesystem stores all 9 permission bits (user, group and other), only the user
 * bits are considered for the purpose of determining whether a file is accessible.
 */
@ThreadSafe
public class InMemoryFileSystem extends FileSystem {

  protected final Clock clock;

  // The root inode (a directory).
  private final InMemoryDirectoryInfo rootInode;

  // Read-write lock protecting directory tree structure. Read operations (stat, readdir, etc.)
  // acquire the read lock concurrently; mutations acquire the write lock.
  private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

  // Maximum number of traversals before ELOOP is thrown.
  private static final int MAX_SYMLINKS_FOLLOWED = 256;

  /**
   * Creates a new {@code InMemoryFileSystem} with default clock and given hash function.
   *
   * @param hashFunction the function to use for calculating digests.
   */
  public InMemoryFileSystem(DigestHashFunction hashFunction) {
    this(new JavaClock(), hashFunction);
  }

  /** Creates a new {@code InMemoryFileSystem} with the given clock and hash function. */
  public InMemoryFileSystem(Clock clock, DigestHashFunction hashFunction) {
    super(hashFunction);
    this.clock = clock;
    this.rootInode = new InMemoryDirectoryInfo(clock);
  }

  /** The errors that {@link InMemoryFileSystem} might issue for different sorts of IO failures. */
  protected enum Errno implements InodeOrErrno {
    ENOENT("No such file or directory"),
    EACCES("Permission denied"),
    ENOTDIR("Not a directory"),
    EEXIST("File exists"),
    EBUSY("Device or resource busy"),
    ENOTEMPTY("Directory not empty"),
    EISDIR("Is a directory"),
    ELOOP("Too many levels of symbolic links");

    private final String message;

    Errno(String message) {
      this.message = message;
    }

    @Override
    public InMemoryContentInfo inodeOrThrow(PathFragment path) throws IOException {
      throw exception(path);
    }

    @Override
    public String toString() {
      return message;
    }

    /**
     * Throws a new {@link IOException} for this error. The exception message contains {@code path},
     * and is consistent with the messages returned by {@link
     * com.google.devtools.build.lib.vfs.FileSystemUtils}.
     */
    public IOException exception(PathFragment path) throws IOException {
      String m = path + " (" + message + ")";
      switch (this) {
        case EACCES -> throw new FileAccessException(m);
        case ENOENT -> throw new FileNotFoundException(m);
        case ELOOP -> throw new FileSymlinkLoopException(m);
        default -> throw new IOException(m);
      }
    }
  }

  /**
   * {@inheritDoc}
   *
   * <p>If <code>/proc/mounts</code> does not exist return {@code "inmemoryfs"}.
   */
  @Override
  public String getFileSystemType(PathFragment path) {
    boolean procMountExists;
    try {
      procMountExists = exists(path.getRelative("/proc/mounts"));
    } catch (IOException e) {
      // TODO(tjgq): Propagate exception.
      procMountExists = false;
    }
    return procMountExists ? super.getFileSystemType(path) : "inmemoryfs";
  }

  /*
   ***************************************************************************
   * "Kernel" primitives: basic directory lookup primitives, in topological order.
   */

  /**
   * Unlinks the entry 'child' from its existing parent directory 'dir'. Dual to insert. This
   * succeeds even if 'child' names a non-empty directory; we need that for renameTo. 'child' must
   * be a member of its parent directory, however. Fails if the directory was read-only.
   */
  private static void unlink(InMemoryDirectoryInfo dir, String child, PathFragment errorPath)
      throws IOException {
    if (!dir.isExecutable() || !dir.isWritable()) {
      throw Errno.EACCES.exception(errorPath);
    }
    dir.removeChild(child);
  }

  /**
   * Inserts inode 'childInode' into the existing directory 'dir' under the specified 'name'. Dual
   * to unlink. Fails if the directory was read-only.
   */
  @Nullable
  @CheckReturnValue
  private static Errno insert(
      InMemoryDirectoryInfo dir, String child, InMemoryContentInfo childInode) {
    if (!dir.isWritable()) {
      return Errno.EACCES;
    }
    dir.addChild(child, childInode);
    return null;
  }

  private static void insert(
      InMemoryDirectoryInfo dir,
      String child,
      InMemoryContentInfo childInode,
      PathFragment errorPath)
      throws IOException {
    Errno error = insert(dir, child, childInode);
    if (error != null) {
      throw error.exception(errorPath);
    }
  }

  /**
   * Given an existing directory 'dir', looks up 'name' within it and returns its inode. May fail
   * with ENOTDIR, EACCES, ENOENT. Error messages will be reported against file 'path'.
   */
  private static InodeOrErrno directoryLookupErrno(InMemoryContentInfo dir, String name) {
    if (!dir.isDirectory()) {
      return Errno.ENOTDIR;
    }
    if (!dir.isExecutable()) {
      return Errno.EACCES;
    }
    return firstNonNull(dir.asDirectory().getChild(name), Errno.ENOENT);
  }

  protected FileInfo newFile(Clock clock, PathFragment path) {
    return new InMemoryFileInfo(clock);
  }

  /**
   * Returns the write lock guarding directory tree mutations, allowing subclasses to atomically
   * create and initialize inodes before making them visible to concurrent readers.
   */
  protected final Lock writeLock() {
    return lock.writeLock();
  }

  /** How to handle {@link Errno#ENOENT} during {@link #pathWalkErrno}. */
  private enum OnEnoent {
    /** Halt the walk with {@link Errno#ENOENT}. */
    HALT,
    /**
     * Create a file node if at the last segment of the walk, otherwise halt with {@link
     * Errno#ENOENT}.
     */
    CREATE_FILE,
    /** Create a directory node. */
    CREATE_DIRECTORY_AND_PARENTS
  }

  /**
   * Low-level path-to-inode lookup routine. Analogous to path_walk() in many UNIX kernels. Given
   * 'path', walks the directory tree from the root, resolving all symbolic links, and returns the
   * designated inode.
   *
   * <p>ENOENT along the walk is handled according to the given {@link OnEnoent}.
   *
   * <p>May fail with ENOTDIR, ENOENT, EACCES, ELOOP.
   */
  private InodeOrErrno pathWalkErrno(PathFragment path, OnEnoent behavior) {
    Lock l = behavior == OnEnoent.HALT ? lock.readLock() : lock.writeLock();
    l.lock();
    try {
      return pathWalkErrnoLocked(path, behavior);
    } finally {
      l.unlock();
    }
  }

  private InodeOrErrno pathWalkErrnoLocked(PathFragment path, OnEnoent behavior) {
    Iterator<String> it = path.segments().iterator();

    // Prepend the Windows drive if there is one.
    if (path.getDriveStrLength() > 1) {
      it = Iterators.concat(Iterators.singletonIterator(path.getDriveStr()), it);
    }

    InMemoryContentInfo inode = rootInode;
    int depth = 0;
    int symlinksFollowed = 0;

    // Stacks of symlink targets and traversed parent directories. Lazily initialized because we
    // probably won't see any symlinks (and normalized PathFragments only contain ".." in relative
    // symlink targets).
    Deque<String> symlinks = null;
    Deque<InMemoryDirectoryInfo> parents = null;

    while (it.hasNext() || !isNullOrEmpty(symlinks)) {
      String name = !isNullOrEmpty(symlinks) ? symlinks.pop() : it.next();

      if (name.equals("..")) {
        if (!inode.isDirectory()) {
          return Errno.ENOTDIR;
        }
        if (!inode.isExecutable()) {
          return Errno.EACCES;
        }
        if (!isNullOrEmpty(parents)) {
          inode = parents.pop();
        }
        continue;
      }

      InodeOrErrno childOrError = directoryLookupErrno(inode, name);

      InMemoryContentInfo child;
      if (childOrError instanceof InMemoryContentInfo childInode) {
        child = childInode;
      } else if (childOrError == Errno.ENOENT && behavior != OnEnoent.HALT) {
        InMemoryDirectoryInfo parent = inode.asDirectory();
        Errno error;
        if (behavior == OnEnoent.CREATE_DIRECTORY_AND_PARENTS) {
          // ENOENT anywhere with Create.DIRECTORY_AND_PARENTS => create a new directory.
          InMemoryDirectoryInfo newDir = new InMemoryDirectoryInfo(clock);
          error = insert(parent, name, newDir);
          child = newDir;
        } else if (!it.hasNext() && isNullOrEmpty(symlinks)) {
          // ENOENT on last segment with Create.FILE => create a new file.
          child = newFile(clock, path);
          error = insert(parent, name, child);
        } else {
          return childOrError;
        }
        if (error != null) {
          return error;
        }
      } else {
        return childOrError;
      }

      if (!child.isSymbolicLink()) {
        // Don't record rootInode as the parent of a Windows drive root (e.g. "C:/").
        if (!name.endsWith("/")) {
          if (parents != null) {
            parents.push(inode.asDirectory());
          } else {
            depth++;
          }
        }
        inode = child;
      } else {
        if (++symlinksFollowed > MAX_SYMLINKS_FOLLOWED) {
          return Errno.ELOOP;
        }
        PathFragment linkTarget = ((InMemoryLinkInfo) child).getNormalizedLinkContent();
        if (linkTarget.isAbsolute()) {
          inode = rootInode;
          depth = 0;
          if (parents != null) {
            parents.clear();
          }
        }
        if (parents == null) {
          parents = replayParents(path, depth);
        }

        List<String> segments = linkTarget.splitToListOfSegments(); // May include ".." segments.
        if (symlinks == null) {
          symlinks = new ArrayDeque<>(segments);
        } else {
          for (int ii = segments.size() - 1; ii >= 0; --ii) {
            symlinks.push(segments.get(ii));
          }
        }
        // Push Windows drive if there is one.
        if (linkTarget.getDriveStrLength() > 1) {
          symlinks.push(linkTarget.getDriveStr());
        }
      }
    }
    return inode;
  }

  private Deque<InMemoryDirectoryInfo> replayParents(PathFragment path, int depth) {
    Deque<InMemoryDirectoryInfo> parents = new ArrayDeque<>(depth);
    InMemoryDirectoryInfo dir =
        path.getDriveStrLength() > 1
            ? rootInode.getChild(path.getDriveStr()).asDirectory()
            : rootInode;
    Iterator<String> it = path.segments().iterator();
    for (int i = 0; i < depth; i++) {
      parents.push(dir);
      dir = dir.getChild(it.next()).asDirectory();
    }
    return parents;
  }

  /**
   * Given 'path', returns the existing directory inode it designates, following symbolic links.
   * Caller must hold at least the read lock.
   *
   * <p>May fail with ENOTDIR, or any exception from pathWalk.
   */
  private InodeOrErrno getDirectoryErrnoLocked(PathFragment path) {
    return switch (pathWalkErrnoLocked(path, OnEnoent.HALT)) {
      case Errno error -> error;
      case InMemoryContentInfo dirInfo -> dirInfo.isDirectory() ? dirInfo : Errno.ENOTDIR;
    };
  }

  /**
   * Given 'path', returns the existing directory inode it designates, following symbolic links.
   * Caller must hold at least the read lock.
   *
   * <p>May fail with ENOTDIR, or any exception from pathWalk.
   */
  private InMemoryDirectoryInfo getDirectoryLocked(PathFragment path) throws IOException {
    return getDirectoryErrnoLocked(path).inodeOrThrow(path).asDirectory();
  }

  /** Helper method for stat and inodeStat: return the path's (no symlink-followed) stat. */
  private InodeOrErrno noFollowStatErrno(PathFragment path) {
    lock.readLock().lock();
    try {
      return noFollowStatErrnoLocked(path);
    } finally {
      lock.readLock().unlock();
    }
  }

  private InodeOrErrno noFollowStatErrnoLocked(PathFragment path) {
    return switch (getDirectoryErrnoLocked(path.getParentDirectory())) {
      case Errno error -> error;
      case InMemoryContentInfo dirInfo ->
          directoryLookupErrno(dirInfo, baseNameOrWindowsDrive(path));
    };
  }

  /**
   * Given 'path', returns the existing inode it designates, optionally following symbolic links.
   * Analogous to UNIX stat(2)/lstat(2), except that it returns a mutable inode we can modify
   * directly.
   */
  @Override
  public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
    return inodeStatErrno(path, followSymlinks).inodeOrThrow(path);
  }

  @Override
  @Nullable
  public FileStatus statIfFound(PathFragment path, boolean followSymlinks) throws IOException {
    return switch (inodeStatErrno(path, followSymlinks)) {
      case InMemoryContentInfo inode -> inode;
      case Errno.ENOENT, Errno.ENOTDIR -> null;
      case Errno error -> throw error.exception(path);
    };
  }

  /** Version of stat that returns an InodeOrErrno of the input path. */
  @CheckReturnValue
  protected InodeOrErrno inodeStatErrno(PathFragment path, boolean followSymlinks) {
    if (followSymlinks) {
      return pathWalkErrno(path, OnEnoent.HALT);
    }
    return isRootDirectory(path) ? rootInode : noFollowStatErrno(path);
  }

  private InodeOrErrno inodeStatErrnoLocked(PathFragment path, boolean followSymlinks) {
    if (followSymlinks) {
      return pathWalkErrnoLocked(path, OnEnoent.HALT);
    }
    return isRootDirectory(path) ? rootInode : noFollowStatErrnoLocked(path);
  }

  private InMemoryContentInfo inodeStat(PathFragment path, boolean followSymlinks)
      throws IOException {
    return inodeStatErrno(path, followSymlinks).inodeOrThrow(path);
  }

  private InMemoryContentInfo inodeStatLocked(PathFragment path, boolean followSymlinks)
      throws IOException {
    return inodeStatErrnoLocked(path, followSymlinks).inodeOrThrow(path);
  }

  /*
   ***************************************************************************
   * FileSystem methods
   */

  /**
   * This is a helper routing for {@link #resolveSymbolicLinks(PathFragment)}, i.e. the "user-mode"
   * routing for canonicalizing paths. It is analogous to the code in glibc's realpath(3).
   *
   * <p>Just like realpath, resolveSymbolicLinks requires a quadratic number of directory lookups: n
   * path segments are statted, and each stat requires a linear amount of work in the "kernel"
   * routine.
   */
  @Nullable
  @Override
  public PathFragment resolveOneLink(PathFragment path) throws IOException {
    // Beware, this seemingly simple code belies the complex specification of
    // FileSystem.resolveOneLink().
    InMemoryContentInfo status = inodeStat(path, false);
    return status.isSymbolicLink() ? ((InMemoryLinkInfo) status).getLinkContent() : null;
  }

  @Override
  public void chmod(PathFragment path, int permissions) throws IOException {
    InMemoryContentInfo status = inodeStat(path, true);
    status.chmod(permissions);
  }

  @Override
  public boolean isReadable(PathFragment path) throws IOException {
    InMemoryContentInfo status = inodeStat(path, true);
    return status.isReadable();
  }

  @Override
  public void setReadable(PathFragment path, boolean readable) throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = inodeStatLocked(path, true);
      status.setReadable(readable);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public boolean isWritable(PathFragment path) throws IOException {
    InMemoryContentInfo status = inodeStat(path, true);
    return status.isWritable();
  }

  @Override
  public void setWritable(PathFragment path, boolean writable) throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = inodeStatLocked(path, true);
      status.setWritable(writable);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public boolean isExecutable(PathFragment path) throws IOException {
    InMemoryContentInfo status = inodeStat(path, true);
    return status.isExecutable();
  }

  @Override
  public void setExecutable(PathFragment path, boolean executable) throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = inodeStatLocked(path, true);
      status.setExecutable(executable);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public boolean supportsModifications(PathFragment path) {
    return true;
  }

  @Override
  public boolean supportsSymbolicLinksNatively(PathFragment path) {
    return true;
  }

  @Override
  public boolean supportsHardLinksNatively(PathFragment path) {
    return true;
  }

  @Override
  public boolean mayBeCaseOrNormalizationInsensitive() {
    return false;
  }

  @Override
  public boolean createDirectory(PathFragment path) throws IOException {
    return createDirectory(path, /* expectedChildCount= */ 0);
  }

  /**
   * Like {@link #createDirectory(PathFragment)}, but if the directory is created, presizes its
   * entry map for that number of children.
   */
  public boolean createDirectory(PathFragment path, int expectedChildCount) throws IOException {
    if (isRootDirectory(path)) {
      throw Errno.EACCES.exception(path);
    }

    PathFragment parentDir = path.getParentDirectory();
    String name = baseNameOrWindowsDrive(path);
    Errno error;
    lock.writeLock().lock();
    try {
      InMemoryDirectoryInfo parent = getDirectoryLocked(parentDir);
      InMemoryContentInfo child = parent.getChild(name);
      if (child != null) { // already exists
        if (!child.isDirectory()) {
          throw Errno.EEXIST.exception(path);
        }
        return false;
      }
      error = insert(parent, name, new InMemoryDirectoryInfo(clock, expectedChildCount));
    } finally {
      lock.writeLock().unlock();
    }
    if (error != null) {
      throw error.exception(path);
    }
    return true;
  }

  @Override
  public void createDirectoryAndParents(PathFragment path) throws IOException {
    InMemoryContentInfo result =
        pathWalkErrno(path, OnEnoent.CREATE_DIRECTORY_AND_PARENTS).inodeOrThrow(path);
    if (!result.isDirectory()) {
      throw new IOException("Not a directory: " + path);
    }
  }

  @Override
  public void createSymbolicLink(
      PathFragment path, PathFragment targetFragment, SymlinkTargetType type) throws IOException {
    if (isRootDirectory(path)) {
      throw Errno.EACCES.exception(path);
    }

    lock.writeLock().lock();
    try {
      InMemoryDirectoryInfo parent = getDirectoryLocked(path.getParentDirectory());
      if (parent.getChild(baseNameOrWindowsDrive(path)) != null) {
        throw Errno.EEXIST.exception(path);
      }
      insert(
          parent, baseNameOrWindowsDrive(path), new InMemoryLinkInfo(clock, targetFragment), path);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public PathFragment readSymbolicLink(PathFragment path) throws IOException {
    InMemoryContentInfo status = inodeStat(path, false);
    if (status.isSymbolicLink()) {
      Preconditions.checkState(status instanceof InMemoryLinkInfo, status);
      return ((InMemoryLinkInfo) status).getLinkContent();
    }
    throw new NotASymlinkException(path);
  }

  @Override
  public long getFileSize(PathFragment path, boolean followSymlinks) throws IOException {
    return stat(path, followSymlinks).getSize();
  }

  @Override
  public Collection<String> getDirectoryEntries(PathFragment path) throws IOException {
    lock.readLock().lock();
    try {
      InMemoryDirectoryInfo dirInfo = getDirectoryLocked(path);
      if (!dirInfo.isReadable()) {
        throw Errno.EACCES.exception(path);
      }

      return new ArrayList<>(dirInfo.getAllChildren());
    } finally {
      lock.readLock().unlock();
    }
  }

  @Override
  public boolean delete(PathFragment path) throws IOException {
    if (isRootDirectory(path)) {
      throw Errno.EBUSY.exception(path);
    }

    lock.writeLock().lock();
    try {
      switch (getDirectoryErrnoLocked(path.getParentDirectory())) {
        case InMemoryDirectoryInfo parent -> {
          InMemoryContentInfo child = parent.getChild(baseNameOrWindowsDrive(path));
          if (child == null) {
            return false;
          }
          if (child.isDirectory() && child.getSize() > 0) {
            throw Errno.ENOTEMPTY.exception(path);
          }
          unlink(parent, baseNameOrWindowsDrive(path), path);
          return true;
        }
        case InMemoryContentInfo ignored -> {
          return false;
        }
        case Errno.ENOENT, Errno.ENOTDIR -> {
          return false;
        }
        case Errno error -> {
          throw error.exception(path);
        }
      }
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public long getLastModifiedTimeNanos(PathFragment path, boolean followSymlinks)
      throws IOException {
    return stat(path, followSymlinks).getLastModifiedTimeNanos();
  }

  @Override
  public void setLastModifiedTimeNanos(PathFragment path, long newTime) throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = inodeStatLocked(path, true);
      status.setLastModifiedTimeNanos(
          newTime == Path.NOW_SENTINEL_TIME ? clock.currentTimeMillis() * 1_000_000 : newTime);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public InputStream getInputStream(PathFragment path) throws IOException {
    lock.readLock().lock();
    try {
      return statFileLocked(path).getInputStream();
    } finally {
      lock.readLock().unlock();
    }
  }

  @Override
  public SeekableByteChannel createReadWriteByteChannel(PathFragment path) throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = getOrCreateWritableInode(path);
      return ((FileInfo) status).createReadWriteByteChannel();
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public byte[] getFastDigest(PathFragment path) throws IOException {
    lock.readLock().lock();
    try {
      return statFileLocked(path).getFastDigest();
    } finally {
      lock.readLock().unlock();
    }
  }

  private FileInfo statFileLocked(PathFragment path) throws IOException {
    InMemoryContentInfo status = inodeStatLocked(path, /* followSymlinks= */ true);
    if (status.isDirectory()) {
      throw Errno.EISDIR.exception(path);
    }
    if (!status.isReadable()) {
      throw Errno.EACCES.exception(path);
    }
    Preconditions.checkState(status instanceof FileInfo, status);
    return (FileInfo) status;
  }

  @Override
  @Nullable
  public byte[] getxattr(PathFragment path, String name, boolean followSymlinks)
      throws IOException {
    lock.readLock().lock();
    try {
      InMemoryContentInfo status = inodeStatLocked(path, followSymlinks);
      if (status.isDirectory()) {
        throw Errno.EISDIR.exception(path);
      }
      if (!isReadable(path)) {
        throw Errno.EACCES.exception(path);
      }
      if (!followSymlinks && status.isSymbolicLink()) {
        return null; // xattr on symlinks not supported.
      }
      Preconditions.checkState(status instanceof FileInfo, status);
      return ((FileInfo) status).getxattr(name);
    } finally {
      lock.readLock().unlock();
    }
  }

  /** Creates a new file at the given path and returns its inode. */
  protected InMemoryContentInfo getOrCreateWritableInode(PathFragment path) throws IOException {
    // open(WR_ONLY) of a dangling link writes through the link.  That means
    // that the usual path lookup operations have to behave differently when
    // resolving a path with the intent to create it: instead of failing with
    // ENOENT they have to return an open file.  This is exactly how UNIX
    // kernels do it, which is what we're trying to emulate.
    InMemoryContentInfo child = pathWalkErrno(path, OnEnoent.CREATE_FILE).inodeOrThrow(path);
    if (child.isDirectory()) {
      throw Errno.EISDIR.exception(path);
    }
    if (!child.isWritable()) {
      throw Errno.EACCES.exception(path);
    }
    return child;
  }

  @Override
  public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
      throws IOException {
    lock.writeLock().lock();
    try {
      InMemoryContentInfo status = getOrCreateWritableInode(path);
      return ((FileInfo) status).getOutputStream(append);
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public void renameTo(PathFragment sourcePath, PathFragment targetPath) throws IOException {
    if (isRootDirectory(sourcePath)) {
      throw Errno.EACCES.exception(sourcePath);
    }
    if (isRootDirectory(targetPath)) {
      throw Errno.EACCES.exception(targetPath);
    }
    lock.writeLock().lock();
    try {
      InMemoryDirectoryInfo sourceParent = getDirectoryLocked(sourcePath.getParentDirectory());
      InMemoryDirectoryInfo targetParent = getDirectoryLocked(targetPath.getParentDirectory());

      InMemoryContentInfo sourceInode = sourceParent.getChild(baseNameOrWindowsDrive(sourcePath));
      if (sourceInode == null) {
        throw Errno.ENOENT.exception(sourcePath);
      }
      InMemoryContentInfo targetInode = targetParent.getChild(baseNameOrWindowsDrive(targetPath));

      unlink(sourceParent, baseNameOrWindowsDrive(sourcePath), sourcePath);
      try {
        // TODO(bazel-team): (2009) test with symbolic links.

        // Precondition checks:
        if (targetInode != null) { // already exists
          if (targetInode.isDirectory()) {
            if (!sourceInode.isDirectory()) {
              throw new IOException(sourcePath + " -> " + targetPath + " (" + Errno.EISDIR + ")");
            }
            if (targetInode.getSize() > 0) {
              throw Errno.ENOTEMPTY.exception(targetPath);
            }
          } else if (sourceInode.isDirectory()) {
            throw new IOException(sourcePath + " -> " + targetPath + " (" + Errno.ENOTDIR + ")");
          }
          unlink(targetParent, baseNameOrWindowsDrive(targetPath), targetPath);
        }
        insert(targetParent, baseNameOrWindowsDrive(targetPath), sourceInode, targetPath);
      } catch (IOException e) {
        insert(
            sourceParent,
            baseNameOrWindowsDrive(sourcePath),
            sourceInode,
            sourcePath); // restore source
        throw e;
      }
    } finally {
      lock.writeLock().unlock();
    }
  }

  @Override
  public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
      throws IOException {

    // Same check used when creating a symbolic link
    if (isRootDirectory(originalPath)) {
      throw Errno.EACCES.exception(originalPath);
    }

    lock.writeLock().lock();
    try {
      InMemoryDirectoryInfo linkParent = getDirectoryLocked(linkPath.getParentDirectory());
      // Same check used when creating a symbolic link
      if (linkParent.getChild(baseNameOrWindowsDrive(linkPath)) != null) {
        throw Errno.EEXIST.exception(linkPath);
      }
      insert(
          linkParent,
          baseNameOrWindowsDrive(linkPath),
          getDirectoryLocked(originalPath.getParentDirectory())
              .getChild(baseNameOrWindowsDrive(originalPath)),
          linkPath);
    } finally {
      lock.writeLock().unlock();
    }
  }

  /**
   * On Unix the root directory is "/". On Windows there isn't one, so we reach null from
   * getParentDirectory.
   */
  private static boolean isRootDirectory(@Nullable PathFragment path) {
    return path == null || path.getPathString().equals("/");
  }

  /**
   * Returns either the base name of the path, or the drive (if referring to a Windows drive).
   *
   * <p>This allows the file system to treat windows drives much like directories.
   */
  private static String baseNameOrWindowsDrive(PathFragment path) {
    String name = path.getBaseName();
    return !name.isEmpty() ? name : path.getDriveStr();
  }

  /** Represents either an {@link Errno} or an {@link InMemoryContentInfo}. */
  protected sealed interface InodeOrErrno permits Errno, InMemoryContentInfo {
    /**
     * Returns the underlying {@link InMemoryContentInfo} unless this is an {@link Errno}, in which
     * case {@link IOException} is thrown, using the given path to construct an error message.
     */
    InMemoryContentInfo inodeOrThrow(PathFragment path) throws IOException;
  }
}
