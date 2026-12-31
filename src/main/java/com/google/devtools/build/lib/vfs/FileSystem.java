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

package com.google.devtools.build.lib.vfs;

import static com.google.common.base.Preconditions.checkArgument;
import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Lists;
import com.google.common.io.CharStreams;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.util.StringEncoding;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.nio.channels.SeekableByteChannel;
import java.nio.file.AccessDeniedException;
import java.nio.file.DirectoryNotEmptyException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.FileSystemException;
import java.nio.file.NoSuchFileException;
import java.nio.file.NotDirectoryException;
import java.nio.file.NotLinkException;
import java.security.SecureRandom;
import java.util.Collection;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReferenceArray;
import javax.annotation.Nullable;

/**
 * Models a file system and provides a base implementation for subclasses.
 *
 * <p>The base implementation defaults to a read-only file system: {@link #supportsModifications}
 * returns {@code false} and mutating operations throw an {@link IOException}. A read-only subclass
 * only needs to implement the {@code abstract} methods, whereas a read-write one must override
 * {@link #supportsModifications} and the mutating methods.
 *
 * <p>Subclasses also inherit generic implementations of several higher-level operations built on
 * top of the primitive methods, including existence and file-type queries, typed directory listings
 * ({@link #readdir}), symbolic link resolution ({@link #resolveSymbolicLinks}), digest computation
 * ({@link #getDigest}), and composite mutations (such as {@link #deleteTree} and {@link #chmod}).
 * Subclasses should consider overriding these methods when the underlying file system can provide
 * better performance or more accurate semantics.
 */
@ThreadSafe
public abstract class FileSystem {

  // The maximum number of symbolic links that may be traversed by resolveSymbolicLinks() while
  // canonicalizing a path before it gives up and throws a FileSymlinkLoopException.
  public static final int MAX_SYMLINKS = 32;

  // Standard error message suffixes to be used for consistency across different FileSystem
  // implementations.
  protected static final String ERR_DIRECTORY_NOT_EMPTY = " (Directory not empty)";
  protected static final String ERR_FILE_EXISTS = " (File exists)";
  protected static final String ERR_IS_DIRECTORY = " (Is a directory)";
  protected static final String ERR_PERMISSION_DENIED = " (Permission denied)";
  public static final String ERR_NOT_A_DIRECTORY = " (Not a directory)";
  public static final String ERR_NO_SUCH_FILE_OR_DIR = " (No such file or directory)";
  public static final String ERR_TOO_MANY_SYMLINKS = " (Too many levels of symbolic links)";

  // Avoid eager initialization of digestBuffers if no FileSystem implementation ever calls the
  // default implementation of getDigest.
  private static final class DigestBuffersHolder {
    private static final int DIGEST_BUFFER_SIZE = 64 * 1024;

    /**
     * A bounded pool of buffers for {@link #getDigest}, meant to reduce allocations while also
     * supporting virtual threads.
     */
    static final AtomicReferenceArray<byte[]> digestBuffers =
        new AtomicReferenceArray<>(
            Integer.highestOneBit(Runtime.getRuntime().availableProcessors() * 4 - 1));

    static {
      for (int i = 0; i < digestBuffers.length(); i++) {
        digestBuffers.set(i, new byte[DIGEST_BUFFER_SIZE]);
      }
    }
  }

  private final DigestHashFunction digestFunction;

  public FileSystem(DigestHashFunction digestFunction) {
    this.digestFunction = Preconditions.checkNotNull(digestFunction);
  }

  public DigestHashFunction getDigestFunction() {
    return digestFunction;
  }

  /** An exception thrown when attempting to resolve an ordinary file as a symlink. */
  public static final class NotASymlinkException extends IOException {
    public NotASymlinkException(PathFragment path) {
      super(path.getPathString() + " is not a symlink");
    }

    public NotASymlinkException(PathFragment path, Throwable cause) {
      super(path.getPathString() + " is not a symlink", cause);
    }
  }

  private final Root absoluteRoot = new Root.AbsoluteRoot(this);

  /**
   * Returns an absolute path instance, given an absolute path name, without double slashes, .., or
   * . segments. While this method will normalize the path representation by creating a
   * structured/parsed representation, it will not cause any IO. (e.g., it will not resolve symbolic
   * links if it's a Unix file system.
   */
  public Path getPath(String path) {
    return Path.create(path, this);
  }

  /** Returns an absolute path instance, given an absolute path fragment. */
  public Path getPath(PathFragment pathFragment) {
    return Path.create(pathFragment, this);
  }

  final Root getAbsoluteRoot() {
    return absoluteRoot;
  }

  /**
   * Returns the file system that the current file system is based on, if any, otherwise returns
   * this.
   *
   * <p>For an action file system, this should return the on-disk component (or the result of
   * getHostFileSystem() on that component if it is itself a composite file system).
   *
   * <p>Note that the returned file system may still be an in-memory file system (in tests, for
   * example), but should be treated as the "native" file system for the host machine.
   */
  public FileSystem getHostFileSystem() {
    return this;
  }

  /**
   * Returns whether or not the FileSystem supports modifications of files and file entries.
   *
   * <p>The default implementation returns {@code false}. Writable {@link FileSystem}
   * implementations should override this method along with the mutating methods. On a {@link
   * FileSystem} where this method returns {@code false}, mutating operations (such as {@link
   * #setWritable(PathFragment, boolean)}, {@link #setExecutable(PathFragment, boolean)}, {@link
   * #deleteTree(PathFragment)}, {@link #deleteTreesBelow(PathFragment)}, and {@link
   * #createHardLink(PathFragment, PathFragment)}) are unsupported and may throw an {@link
   * IOException} or {@link UnsupportedOperationException}.
   */
  public boolean supportsModifications(PathFragment path) {
    return false;
  }

  /**
   * Returns whether or not the FileSystem supports symbolic links.
   *
   * <p>Returns true if FileSystem supports the following:
   *
   * <ul>
   *   <li>{@link #createSymbolicLink(PathFragment, PathFragment)}
   *   <li>{@link #getFileSize(PathFragment, boolean)} where {@code followSymlinks=false}
   *   <li>{@link #getLastModifiedTimeNanos(PathFragment, boolean)} where {@code
   *       followSymlinks=false}
   *   <li>{@link #readSymbolicLink(PathFragment)} where the link points to a non-existent file
   * </ul>
   *
   * The default implementation returns {@code false}. The above calls may result in an {@link
   * UnsupportedOperationException} or {@link IOException} on a FileSystem where this method returns
   * {@code false}. The implementation can try to emulate these calls at its own discretion.
   */
  public boolean supportsSymbolicLinksNatively(PathFragment path) {
    return false;
  }

  /**
   * Returns whether or not the FileSystem supports hard links.
   *
   * <p>Returns true if FileSystem supports the following:
   *
   * <ul>
   *   <li>{@link #createFSDependentHardLink(PathFragment, PathFragment)}
   * </ul>
   *
   * The default implementation returns {@code false}. The above calls may result in an {@link
   * UnsupportedOperationException} or {@link IOException} on a FileSystem where this method returns
   * {@code false}. The implementation can try to emulate these calls at its own discretion.
   */
  public boolean supportsHardLinksNatively(PathFragment path) {
    return false;
  }

  /***
   * Returns true if file paths that differ as raw byte strings may refer to the same file system
   * entry because of case insensitivity or Unicode normalization.
   *
   * <p>Note that common file systems on Windows and macOS that are case-insensitive by default
   * can be configured to be case-sensitive, possibly even on a per-directory basis. Since it is not
   * feasible for Bazel to detect this, these file systems must still return true.
   */
  public abstract boolean mayBeCaseOrNormalizationInsensitive();

  /**
   * Returns the type of the file system path belongs to.
   *
   * <p>The string returned is obtained directly from the operating system, so it's a best guess in
   * absence of a guaranteed api.
   *
   * <p>This implementation uses <code>/proc/mounts</code> to determine the file system type.
   */
  public String getFileSystemType(PathFragment path) {
    String fileSystem = "unknown";
    int bestMountPointSegmentCount = -1;
    try {
      Path canonicalPath = resolveSymbolicLinks(path);
      PathFragment mountTable = PathFragment.createAlreadyNormalized("/proc/mounts");
      try (InputStreamReader reader =
          new InputStreamReader(getInputStream(mountTable), ISO_8859_1)) {
        for (String line : CharStreams.readLines(reader)) {
          String[] words = line.split("\\s+");
          if (words.length >= 3) {
            if (!words[1].startsWith("/")) {
              continue;
            }
            PathFragment mountPoint = PathFragment.create(words[1]);
            int segmentCount = mountPoint.segmentCount();
            if (canonicalPath.startsWith(mountPoint) && segmentCount > bestMountPointSegmentCount) {
              bestMountPointSegmentCount = segmentCount;
              fileSystem = words[2];
            }
          }
        }
      }
    } catch (IOException e) {
      // pass
    }
    return fileSystem;
  }

  /**
   * Creates a directory with the name of the current path. See {@link Path#createDirectory} for
   * specification.
   *
   * <p>The default implementation throws an {@link IOException}.
   */
  public boolean createDirectory(PathFragment path) throws IOException {
    throw modificationException();
  }

  /**
   * Creates all directories up to the path. See {@link Path#createDirectoryAndParents} for
   * specification.
   *
   * <p>The default implementation throws an {@link IOException}.
   */
  public void createDirectoryAndParents(PathFragment path) throws IOException {
    throw modificationException();
  }

  /**
   * Returns the size in bytes of the file denoted by {@code path}. See {@link
   * Path#getFileSize(Symlinks)} for specification.
   *
   * <p>Note: for <@link FileSystem>s where {@link #supportsSymbolicLinksNatively(PathFragment)}
   * returns false, this method will throw an {@link UnsupportedOperationException} if {@code
   * followSymLinks=false}.
   */
  public abstract long getFileSize(PathFragment path, boolean followSymlinks) throws IOException;

  /**
   * Deletes the file denoted by {@code path}. See {@link Path#delete} for specification.
   *
   * <p>The default implementation throws an {@link IOException}.
   */
  public boolean delete(PathFragment path) throws IOException {
    throw modificationException();
  }

  /**
   * Deletes all directory trees recursively beneath the given path and removes that path as well.
   *
   * @param path the directory hierarchy to remove
   * @throws IOException if the hierarchy cannot be removed successfully
   */
  public void deleteTree(PathFragment path) throws IOException {
    if (!supportsModifications(path)) {
      throw modificationException();
    }
    deleteTreesBelow(path);
    delete(path);
  }

  /**
   * Deletes all directory trees recursively beneath the given path. Does nothing if the given path
   * is not a directory.
   *
   * <p>This generic implementation is not as efficient as it could be: for example, we issue
   * separate stats for each directory entry to determine if they are directories or not (instead of
   * reusing the information that readdir returns), and we issue separate operations to toggle
   * different permissions while they could be done at once via chmod. Subclasses can optimize this
   * by taking advantage of platform-specific features.
   *
   * @param dir the directory hierarchy to remove
   * @throws IOException if the hierarchy cannot be removed successfully
   */
  public void deleteTreesBelow(PathFragment dir) throws IOException {
    if (!supportsModifications(dir)) {
      throw modificationException();
    }
    if (isDirectory(dir, /* followSymlinks= */ false)) {
      Collection<String> entries;
      try {
        entries = getDirectoryEntries(dir);
      } catch (IOException e) {
        // If we couldn't read the directory, it may be because it's not readable or executable.
        // Try granting these permissions and retry. If the retry also fails, give up.
        setReadable(dir, true);
        setExecutable(dir, true);
        entries = getDirectoryEntries(dir);
      }
      Iterator<String> iterator = entries.iterator();
      if (iterator.hasNext()) {
        PathFragment first = dir.getChild(iterator.next());
        try {
          deleteTreesBelow(first);
          delete(first);
        } catch (IOException e) {
          // If we couldn't delete the first entry in a directory, it may be because the directory
          // (not the entry!) is not writable or executable. Try granting this permission and retry.
          // If the retry also fails, give up.
          setWritable(dir, true);
          setExecutable(dir, true);
          deleteTreesBelow(first);
          delete(first);
        }
      }
      while (iterator.hasNext()) {
        PathFragment path = dir.getChild(iterator.next());
        deleteTreesBelow(path);
        // No need to retry here: if needed, we already unprotected the directory earlier.
        delete(path);
      }
    }
  }

  /**
   * Returns the last modification time of the file, in nanoseconds since the UNIX epoch, of the
   * file denoted by {@code path}. See {@link Path#getLastModifiedTimeNanos(Symlinks)} for
   * specification.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsSymbolicLinksNatively(PathFragment)}
   * returns false, this method will throw an {@link UnsupportedOperationException} if {@code
   * followSymLinks=false}.
   */
  @SuppressWarnings("GoodTime") // performance-sensitive
  public abstract long getLastModifiedTimeNanos(PathFragment path, boolean followSymlinks)
      throws IOException;

  /**
   * Sets the last modification time of the file, in nanoseconds since the UNIX epoch, of the file
   * denoted by {@code path}. See {@link Path#setLastModifiedTimeNanos} for specification.
   *
   * <p>The default implementation throws an {@link IOException}.
   */
  @SuppressWarnings("GoodTime") // performance-sensitive
  public void setLastModifiedTimeNanos(PathFragment path, long newTime) throws IOException {
    throw modificationException();
  }

  /**
   * Returns value of the given extended attribute name or null if attribute does not exist or file
   * system does not support extended attributes.
   *
   * <p>Default implementation assumes that file system does not support extended attributes and
   * always returns null. Specific file system implementations should override this method if they
   * do provide support for extended attributes.
   *
   * @param path the file whose extended attribute is to be returned.
   * @param name the name of the extended attribute key.
   * @param followSymlinks whether to follow symlinks or not; if false, returns the xattr of the
   *     link itself, not its target.
   * @return the value of the extended attribute associated with 'path', if any, or null if no such
   *     attribute is defined (ENODATA) or file system does not support extended attributes at all.
   * @throws IOException if the call failed for any other reason.
   */
  public byte[] getxattr(PathFragment path, String name, boolean followSymlinks)
      throws IOException {
    return null;
  }

  /**
   * Gets a fast digest for the given path, or {@code null} if there isn't one available or the
   * filesystem doesn't support them. This digest should be suitable for detecting changes to the
   * file.
   */
  @Nullable
  public byte[] getFastDigest(PathFragment path) throws IOException {
    return null;
  }

  /**
   * Returns the digest of the file denoted by the path, following symbolic links.
   *
   * <p>Prefer {@link #getDigest(PathFragment, long)} if the size of the file is already known.
   *
   * @return a new byte array containing the file's digest
   * @throws IOException if the digest could not be computed for any reason
   */
  public final byte[] getDigest(PathFragment path) throws IOException {
    return getDigest(path, getFileSize(path, /* followSymlinks= */ true));
  }

  /**
   * Returns the digest of the file denoted by the path, following symbolic links.
   *
   * <p>Subclasses may (and do) optimize this computation for a particular digest functions.
   *
   * @param size the size of the file, usually from a recent stat. Implementations may digest only
   *     this many bytes.
   * @return a new byte array containing the file's digest
   * @throws IOException if the digest could not be computed for any reason
   */
  public byte[] getDigest(PathFragment path, long size) throws IOException {
    var hasher = digestFunction.getHashFunction().newHasher();
    int slot =
        (int) Thread.currentThread().threadId() & (DigestBuffersHolder.digestBuffers.length() - 1);
    // Only reuse the buffers created during initialization to avoid promoting newly allocated
    // buffers to the old gen.
    byte[] pooled = DigestBuffersHolder.digestBuffers.getAndSet(slot, null);
    byte[] buffer = pooled != null ? pooled : new byte[DigestBuffersHolder.DIGEST_BUFFER_SIZE];
    try (var in = getInputStream(path)) {
      // Requesting only the remaining bytes saves the read that would detect the end of the file.
      // Since FileInputStream allocates a native buffer of the requested length for reads of more
      // than 8 KiB, it also keeps small files from causing an allocation.
      long remaining = size;
      while (remaining > 0) {
        int read = in.read(buffer, 0, (int) Math.min(buffer.length, remaining));
        if (read == -1) {
          break;
        }
        hasher.putBytes(buffer, 0, read);
        remaining -= read;
      }
    } finally {
      if (pooled != null) {
        DigestBuffersHolder.digestBuffers.set(slot, pooled);
      }
    }
    return hasher.hash().asBytes();
  }

  /**
   * Appends a single regular path segment 'child' to 'dir', recursively resolving symbolic links in
   * 'child'. 'dir' must be canonical. 'maxLinks' is the maximum number of symbolic links that may
   * be traversed before it gives up.
   *
   * <p>(This method does not need to be synchronized; but the result may be stale in the case of
   * concurrent modification.)
   *
   * @throws IOException if 'dir' is not an existing directory; or if stat(child) fails for any
   *     reason, or if 'child' is a symlink and readlink(child) fails for any reason (e.g. ENOENT,
   *     EACCES), or if the chain of symbolic links exceeds 'maxLinks'.
   */
  protected final PathFragment appendSegment(PathFragment dir, String child, int maxLinks)
      throws IOException {
    PathFragment naive = dir.getChild(child);

    PathFragment linkTarget = resolveOneLink(naive);
    if (linkTarget == null) {
      return naive; // regular file or directory
    }

    if (maxLinks-- == 0) {
      throw new FileSymlinkLoopException(naive.getPathString() + ERR_TOO_MANY_SYMLINKS);
    }
    if (linkTarget.isAbsolute()) {
      dir = PathFragment.createAlreadyNormalized(linkTarget.getDriveStr());
    }
    for (String name : linkTarget.segments()) {
      if (name.equals(".") || name.isEmpty()) {
        // no-op
      } else if (name.equals("..")) {
        PathFragment parent = dir.getParentDirectory();
        // root's parent is root, when canonicalizing, so this is a no-op.
        if (parent != null) {
          dir = parent;
        }
      } else {
        dir = appendSegment(dir, name, maxLinks);
      }
    }
    return dir;
  }

  /**
   * Helper method of {@link #resolveSymbolicLinks(PathFragment)}. This method encapsulates the I/O
   * component of a full canonicalization operation. Subclasses can (and do) provide more efficient
   * implementations.
   *
   * <p>(This method does not need to be synchronized; but the result may be stale in the case of
   * concurrent modification.)
   *
   * @param path a path, of which all but the last segment is guaranteed to be canonical
   * @return {@link #readSymbolicLink} iff path is a symlink or null iff path exists but is not a
   *     symlink
   * @throws IOException if the file did not exist, or a parent directory could not be searched
   */
  @Nullable
  public PathFragment resolveOneLink(PathFragment path) throws IOException {
    try {
      return readSymbolicLink(path);
    } catch (NotASymlinkException e) {
      // Not a symbolic link.  Check it exists.

      // (A simple call to lstat would replace all of this.)
      if (!exists(path, false)) {
        throw new FileNotFoundException(path + " (No such file or directory)");
      }

      // TODO(bazel-team): (2009) ideally, throw ENOTDIR if dir is not a dir, but that
      // would require twice as many stats, or a much more convoluted
      // implementation (like glibc's canonicalize.c).

      return null; //  exists.
    }
  }

  /**
   * Returns the canonical path for the given path, which must be absolute. See {@link
   * Path#resolveSymbolicLinks} for specification.
   */
  public Path resolveSymbolicLinks(PathFragment path) throws IOException {
    checkArgument(path.isAbsolute());
    PathFragment parentNode = path.getParentDirectory();
    return parentNode == null
        ? getPath(path) // (root)
        : getPath(
            appendSegment(
                resolveSymbolicLinks(parentNode).asFragment(), path.getBaseName(), MAX_SYMLINKS));
  }

  /** Returns the status of a file. See {@link Path#stat(Symlinks)} for specification. */
  public abstract FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException;

  /**
   * Like {@link #stat}, but returns null if the file is not found (corresponding to {@code ENOENT}
   * or {@code ENOTDIR} in Unix's stat(2) function) instead of throwing. Note that this
   * implementation does <i>not</i> successfully catch {@code ENOTDIR} exceptions. If the
   * instantiated filesystem can catch such errors, it should override this method to do so.
   */
  @Nullable
  public FileStatus statIfFound(PathFragment path, boolean followSymlinks) throws IOException {
    try {
      return stat(path, followSymlinks);
    } catch (FileNotFoundException e) {
      return null;
    }
  }

  /**
   * Returns true iff {@code path} denotes an existing regular or special file. See {@link
   * Path#isFile(Symlinks)} for specification.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean isFile(PathFragment path, boolean followSymlinks) throws IOException {
    FileStatus stat = statIfFound(path, followSymlinks);
    return stat != null && stat.isFile();
  }

  /**
   * Returns true iff {@code path} denotes an existing special file. See {@link
   * Path#isSpecialFile(Symlinks)} for specification.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean isSpecialFile(PathFragment path, boolean followSymlinks) throws IOException {
    FileStatus stat = statIfFound(path, followSymlinks);
    return stat != null && stat.isSpecialFile();
  }

  /**
   * Returns true iff {@code path} denotes an existing symbolic link. See {@link
   * Path#isSymbolicLink()} for specification.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean isSymbolicLink(PathFragment path) throws IOException {
    FileStatus stat = statIfFound(path, false);
    return stat != null && stat.isSymbolicLink();
  }

  /**
   * Returns true iff {@code path} denotes an existing directory. See {@link
   * Path#isDirectory(Symlinks)} for specification.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean isDirectory(PathFragment path, boolean followSymlinks) throws IOException {
    FileStatus stat = statIfFound(path, followSymlinks);
    return stat != null && stat.isDirectory();
  }

  /**
   * Creates a symbolic link. See {@link Path#createSymbolicLink(Path, SymlinkTargetType)} for
   * specification.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsSymbolicLinksNatively(PathFragment)}
   * returns {@code false}, this method will throw an {@link IOException} or {@link
   * UnsupportedOperationException}. The default implementation throws an {@link IOException}.
   */
  public void createSymbolicLink(
      PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType hint)
      throws IOException {
    throw modificationException();
  }

  /**
   * Creates a symbolic link. See {@link Path#createSymbolicLink(Path)} for specification.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsSymbolicLinksNatively(PathFragment)}
   * returns false, this method will throw an {@link UnsupportedOperationException}
   */
  public final void createSymbolicLink(PathFragment linkPath, PathFragment targetFragment)
      throws IOException {
    createSymbolicLink(linkPath, targetFragment, SymlinkTargetType.UNSPECIFIED);
  }

  /**
   * Returns the target of a symbolic link. See {@link Path#readSymbolicLink} for specification.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsSymbolicLinksNatively(PathFragment)}
   * returns false, this method will throw an {@link UnsupportedOperationException} if the link
   * points to a non-existent file.
   *
   * @throws NotASymlinkException if the current path is not a symbolic link
   * @throws IOException if the contents of the link could not be read for any reason.
   */
  public abstract PathFragment readSymbolicLink(PathFragment path) throws IOException;

  /**
   * Returns the raw, unnormalized target string of a symbolic link without collapsing {@code ..}
   * components. Defaults to {@link #readSymbolicLink(PathFragment)} for virtual filesystems that
   * only store normalized {@link PathFragment} targets.
   */
  public String readSymbolicLinkRaw(PathFragment path) throws IOException {
    return readSymbolicLink(path).getPathString();
  }

  /**
   * Returns the target of a symbolic link, under the assumption that the given path is indeed a
   * symbolic link (this assumption permits efficient implementations). See {@link
   * Path#readSymbolicLinkUnchecked} for specification.
   *
   * @throws IOException if the contents of the link could not be read for any reason.
   */
  public PathFragment readSymbolicLinkUnchecked(PathFragment path) throws IOException {
    return readSymbolicLink(path);
  }

  /**
   * Returns true iff this path denotes an existing file of any kind. Follows symbolic links.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean exists(PathFragment path) throws IOException {
    return exists(path, true);
  }

  /**
   * Returns true iff {@code path} denotes an existing file of any kind. See {@link
   * Path#exists(Symlinks)} for specification.
   *
   * @throws IOException if an error occurs while determining existence
   */
  public boolean exists(PathFragment path, boolean followSymlinks) throws IOException {
    return statIfFound(path, followSymlinks) != null;
  }

  /**
   * Returns a collection containing the names of all entities within the directory denoted by the
   * {@code path}. Symlinks are followed when resolving the directory whose entries are to be read.
   *
   * @throws IOException if there was an error reading the directory entries
   */
  public abstract Collection<String> getDirectoryEntries(PathFragment path) throws IOException;

  protected static Dirent.Type direntFromStat(@Nullable FileStatus stat) {
    if (stat == null) {
      return Dirent.Type.UNKNOWN;
    } else if (stat.isSpecialFile()) {
      return Dirent.Type.UNKNOWN;
    } else if (stat.isFile()) {
      return Dirent.Type.FILE;
    } else if (stat.isDirectory()) {
      return Dirent.Type.DIRECTORY;
    } else if (stat.isSymbolicLink()) {
      return Dirent.Type.SYMLINK;
    } else {
      return Dirent.Type.UNKNOWN;
    }
  }

  /**
   * Returns a Dirents structure, listing the names of all entries within the directory {@code
   * path}, plus their types (file, directory, other).
   *
   * @param followSymlinks whether to follow symlinks when determining the file types of individual
   *     directory entries. No matter the value of this parameter, symlinks are followed when
   *     resolving the directory whose entries are to be read.
   * @throws IOException if there was an error reading the directory entries
   */
  public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks) throws IOException {
    Collection<String> children = getDirectoryEntries(path);
    List<Dirent> dirents = Lists.newArrayListWithCapacity(children.size());
    for (String child : children) {
      Dirent.Type type = Dirent.Type.UNKNOWN;
      try {
        FileStatus stat = statIfFound(path.getChild(child), followSymlinks);
        if (stat != null) {
          type = direntFromStat(stat);
        }
      } catch (FileSymlinkLoopException e) {
        // Intentionally ignored - report looping symlinks as UNKNOWN.
      }
      dirents.add(new Dirent(child, type));
    }
    return dirents;
  }

  /**
   * Returns true iff the file represented by {@code path} is readable.
   *
   * @throws IOException if there was an error reading the file's metadata
   */
  public abstract boolean isReadable(PathFragment path) throws IOException;

  /**
   * Sets the file to readable (if the argument is true) or non-readable (if the argument is false)
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsModifications(PathFragment)} returns
   * {@code false} or which do not support unreadable files, this method will throw an {@link
   * IOException} or {@link UnsupportedOperationException}. The default implementation throws an
   * {@link IOException}.
   *
   * @throws IOException if there was an error reading or writing the file's metadata
   */
  public void setReadable(PathFragment path, boolean readable) throws IOException {
    throw modificationException();
  }

  /**
   * Returns true iff the file represented by {@code path} is writable.
   *
   * @throws IOException if there was an error reading the file's metadata
   */
  public abstract boolean isWritable(PathFragment path) throws IOException;

  /**
   * Sets the file to writable (if the argument is true) or non-writable (if the argument is false)
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsModifications(PathFragment)} returns
   * {@code false}, this method will throw an {@link IOException} or {@link
   * UnsupportedOperationException}. The default implementation throws an {@link IOException}.
   *
   * @throws IOException if there was an error reading or writing the file's metadata
   */
  public void setWritable(PathFragment path, boolean writable) throws IOException {
    throw modificationException();
  }

  /**
   * Returns true iff the file represented by the path is executable.
   *
   * @throws IOException if there was an error reading the file's metadata
   */
  public abstract boolean isExecutable(PathFragment path) throws IOException;

  /**
   * Sets the file to executable, if the argument is true. It is currently not supported to unset
   * the executable status of a file, so {@code executable=false} yields an {@link
   * UnsupportedOperationException}.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsModifications(PathFragment)} returns
   * {@code false}, this method will throw an {@link IOException} or {@link
   * UnsupportedOperationException}. The default implementation throws an {@link IOException}.
   *
   * @throws IOException if there was an error reading or writing the file's metadata
   */
  public void setExecutable(PathFragment path, boolean executable) throws IOException {
    throw modificationException();
  }

  /**
   * Sets the file permissions. If permission changes on this {@link FileSystem} are slow (e.g. one
   * syscall per change), this method should aim to be faster than setting each permission
   * individually. If this {@link FileSystem} does not support group or others permissions, those
   * bits will be ignored.
   *
   * <p>Note: for {@link FileSystem}s where {@link #supportsModifications(PathFragment)} returns
   * {@code false}, this method will throw an {@link IOException} or {@link
   * UnsupportedOperationException}.
   *
   * @throws IOException if there was an error reading or writing the file's metadata
   */
  public void chmod(PathFragment path, int mode) throws IOException {
    setReadable(path, (mode & 0400) != 0);
    setWritable(path, (mode & 0200) != 0);
    setExecutable(path, (mode & 0100) != 0);
  }

  /**
   * Creates an {@link InputStream}.
   *
   * @param path the path to open
   * @throws FileNotFoundException if the file does not exist
   * @throws IOException if there was an error opening the file for reading
   */
  public abstract InputStream getInputStream(PathFragment path) throws IOException;

  /**
   * Creates an {@link OutputStream}.
   *
   * @param path the path to open
   * @throws IOException if there was an error opening the file for writing
   */
  protected final OutputStream getOutputStream(PathFragment path) throws IOException {
    return getOutputStream(path, /* append= */ false);
  }

  /**
   * Creates an {@link OutputStream}.
   *
   * @param path the path to open
   * @param append whether to open the file in append mode
   * @throws IOException if there was an error opening the file for writing
   */
  protected final OutputStream getOutputStream(PathFragment path, boolean append)
      throws IOException {
    return getOutputStream(path, append, /* internal= */ false);
  }

  /**
   * Creates an {@link OutputStream}.
   *
   * <p>The default implementation throws an {@link IOException}.
   *
   * @param path the path to open
   * @param append whether to open the file in append mode
   * @param internal whether the file is an internal file whose I/O should not be profiled
   * @throws IOException if there was an error opening the file for writing
   */
  public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
      throws IOException {
    throw modificationException();
  }

  /**
   * Creates a {@link SeekableByteChannel}, truncating the file if it already exists.
   *
   * <p>The default implementation throws an {@link IOException}.
   *
   * @param path the path to open
   * @throws IOException if there was an error opening the file for reading
   */
  public SeekableByteChannel createReadWriteByteChannel(PathFragment path) throws IOException {
    throw modificationException();
  }

  /**
   * Renames the file denoted by "sourceNode" to the location "targetNode". See {@link
   * Path#renameTo} for specification.
   *
   * <p>Implementations must be atomic.
   *
   * <p>The default implementation throws an {@link IOException}.
   */
  public void renameTo(PathFragment sourcePath, PathFragment targetPath) throws IOException {
    throw modificationException();
  }

  /**
   * Create a new hard link file at "linkPath" for file at "originalPath".
   *
   * @param linkPath The path of the new link file to be created
   * @param originalPath The path of the original file
   * @throws IOException if the original file does not exist or the link file already exists
   */
  public void createHardLink(PathFragment linkPath, PathFragment originalPath) throws IOException {
    if (!supportsModifications(linkPath)) {
      throw modificationException();
    }

    if (!exists(originalPath)) {
      throw new FileNotFoundException(
          "File \""
              + originalPath.getBaseName()
              + "\" linked from \""
              + linkPath.getBaseName()
              + "\" does not exist");
    }

    if (exists(linkPath)) {
      throw new FileAlreadyExistsException(
          "New link file \"" + linkPath.getBaseName() + "\" already exists");
    }

    createFSDependentHardLink(linkPath, originalPath);
  }

  /**
   * Create a new hard link file at "linkPath" for file at "originalPath".
   *
   * <p>The default implementation throws an {@link IOException}.
   *
   * @param linkPath The path of the new link file to be created
   * @param originalPath The path of the original file
   * @throws IOException if there was an I/O error
   */
  public void createFSDependentHardLink(PathFragment linkPath, PathFragment originalPath)
      throws IOException {
    throw modificationException();
  }

  /**
   * Prefetch all directories and symlinks within the package rooted at "path". Enter at most
   * "maxDirs" total directories. Specializations for high-latency remote filesystems may wish to
   * implement this in order to warm the filesystem's internal caches.
   */
  public void prefetchPackageAsync(PathFragment path, int maxDirs) {}

  /**
   * Returns a {@link File} object for the given path or null if this file system implementation is
   * not backed by the local file system.
   */
  @Nullable
  public File getIoFile(PathFragment path) {
    return null;
  }

  /**
   * Returns a {@link java.nio.file.Path} object for the given path or null if this file system
   * implementation is not backed by the local file system.
   */
  @Nullable
  public java.nio.file.Path getNioPath(PathFragment path) {
    return null;
  }

  // Mapping from FileSystemException reason strings on various platforms to the corresponding Unix
  // error message that Bazel's own filesystem implementations produce. Bazel forces the root locale
  // for the JVM, so the error messages should be stable per OS.
  // This map is best-effort and almost certainly incomplete, especially on Windows.
  private static final Map<String, String> reasonToUnixError =
      ImmutableMap.of(
          // Unix
          "Is a directory",
          ERR_IS_DIRECTORY,
          "Not a directory",
          ERR_NOT_A_DIRECTORY,
          "Directory not empty",
          ERR_DIRECTORY_NOT_EMPTY,
          // Windows
          // https://github.com/bazelbuild/bazel/pull/27458#discussion_r2478544279
          // https://learn.microsoft.com/en-us/windows/win32/debug/system-error-codes--0-499-
          "The directory is not empty.",
          ERR_DIRECTORY_NOT_EMPTY);

  /**
   * Translates common java.nio.file IOExceptions into the equivalent java.io IOExceptions with
   * consistent error messages.
   */
  protected static IOException translateNioToIoException(PathFragment path, IOException e) {
    if (!(e instanceof FileSystemException fileSystemException)) {
      return e;
    }
    String prefix = "";
    if (fileSystemException.getFile() != null) {
      prefix = StringEncoding.platformToInternal(fileSystemException.getFile());
    }
    if (fileSystemException.getOtherFile() != null) {
      prefix += " -> " + StringEncoding.platformToInternal(fileSystemException.getOtherFile());
    }
    return switch (e) {
      case AccessDeniedException unused -> {
        FileAccessException newException = new FileAccessException(prefix + ERR_PERMISSION_DENIED);
        newException.initCause(e);
        yield newException;
      }
      case DirectoryNotEmptyException unused ->
          new IOException(prefix + ERR_DIRECTORY_NOT_EMPTY, e);
      case FileAlreadyExistsException unused -> new IOException(prefix + ERR_FILE_EXISTS, e);
      case NoSuchFileException unused -> {
        FileNotFoundException newException =
            new FileNotFoundException(prefix + ERR_NO_SUCH_FILE_OR_DIR);
        newException.initCause(e);
        yield newException;
      }
      case NotDirectoryException unused -> new IOException(prefix + ERR_NOT_A_DIRECTORY, e);
      case NotLinkException unused -> new NotASymlinkException(path, e);
      // Rewrite exception messages to be identical to the ones produced by the native Unix
      // filesystem implementation. Some of the exceptions caught above can also appear as untyped
      // FileSystemExceptions and are thus included in reasonToUnixError.
      case FileSystemException fse -> {
        String unixError = reasonToUnixError.get(fse.getReason());
        if (unixError != null) {
          yield new IOException(prefix + unixError, e);
        }
        yield fse.getMessage() != null
            ? new IOException(StringEncoding.platformToInternal(fse.getMessage()), e)
            : fileSystemException;
      }
      default -> fileSystemException;
    };
  }

  /**
   * Returns the path of a new temporary directory with the given prefix created under the given
   * parent path, but <b>not</b> necessarily with secure permissions.
   */
  public PathFragment createTempDirectory(PathFragment parent, String prefix) throws IOException {
    SecureRandom rand = new SecureRandom();
    while (true) {
      PathFragment candidate = parent.getRelative(prefix + Long.toUnsignedString(rand.nextLong()));
      if (createDirectory(candidate)) {
        chmod(candidate, 0700);
        return candidate;
      }
    }
  }

  private IOException modificationException() {
    String longname = getClass().getName();
    String shortname = longname.substring(longname.lastIndexOf('.') + 1);
    return new IOException(shortname + " does not support mutating operations");
  }
}
