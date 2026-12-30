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
package com.google.devtools.build.lib.windows;

import com.google.common.annotations.VisibleForTesting;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.LinkOption;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.attribute.DosFileAttributes;
import java.util.concurrent.TimeUnit;
import javax.annotation.Nullable;

/** File system implementation for Windows. */
@ThreadSafe
public class WindowsFileSystem extends JavaIoFileSystem {

  public static final LinkOption[] NO_OPTIONS = new LinkOption[0];
  public static final LinkOption[] NO_FOLLOW = new LinkOption[] {LinkOption.NOFOLLOW_LINKS};

  private final boolean createSymbolicLinks;
  private final boolean createDirectorySymbolicLinks;

  public WindowsFileSystem(
      DigestHashFunction hashFunction,
      boolean createSymbolicLinks,
      boolean createDirectorySymbolicLinks) {
    super(hashFunction);
    this.createSymbolicLinks = createSymbolicLinks;
    this.createDirectorySymbolicLinks = createDirectorySymbolicLinks;
  }

  @Override
  public String getFileSystemType(PathFragment path) {
    // TODO(laszlocsomor): implement this properly, i.e. actually query this information from
    // somewhere (java.nio.Filesystem? System.getProperty? implement JNI method and use WinAPI?).
    return "ntfs";
  }

  @Override
  public boolean delete(PathFragment path) throws IOException {
    Path nioPath;
    try {
      nioPath = getNioPath(path);
    } catch (InvalidPathException e) {
      return false;
    }

    long startTime = Profiler.instance().nanoTimeMaybe();
    try {
      return WindowsFileOperations.deletePath(nioPath.toString());
    } catch (java.nio.file.DirectoryNotEmptyException e) {
      throw new IOException(path.getPathString() + ERR_DIRECTORY_NOT_EMPTY, e);
    } catch (java.nio.file.AccessDeniedException e) {
      throw new IOException(path.getPathString() + ERR_PERMISSION_DENIED, e);
    } finally {
      Profiler.instance().logSimpleTask(startTime, ProfilerTask.VFS_DELETE, path.getPathString());
    }
  }

  @Override
  public void createSymbolicLink(
      PathFragment linkPath, PathFragment targetFragment, SymlinkTargetType type)
      throws IOException {
    PathFragment targetPath =
        targetFragment.isAbsolute()
            ? targetFragment
            : (linkPath.getParentDirectory() != null
                ? linkPath.getParentDirectory().getRelative(targetFragment)
                : targetFragment);

    FileStatus stat = statIfFound(targetPath, /* followSymlinks= */ true);
    boolean existingFile = stat != null && stat.isFile();
    boolean existingDirectory = stat != null && stat.isDirectory();
    // Prefer the existing target's type over the hint for dangling links.
    boolean directory = existingDirectory || (!existingFile && type == SymlinkTargetType.DIRECTORY);

    try {
      Path link = getNioPath(linkPath);
      Path target = getNioPath(targetPath);

      if (!createSymbolicLinks && existingFile) {
        // If symlinks aren't enabled and the target is an existing file, fall back to a copy.
        copyInsteadOfSymlink(targetPath, target, linkPath, link);
      } else if (createSymbolicLinks && (!directory || createDirectorySymbolicLinks)) {
        WindowsFileOperations.createSymlink(link.toString(), target.toString(), directory);
      } else {
        // Otherwise, create a junction.
        WindowsFileOperations.createJunction(link.toString(), target.toString());
      }
    } catch (IOException e) {
      throw translateNioToIoException(linkPath, e);
    } catch (InvalidPathException e) {
      throw new IOException(linkPath.getPathString() + ERR_NO_SUCH_FILE_OR_DIR, e);
    }
  }

  /**
   * Copies {@code target} to {@code link} in place of a symlink.
   *
   * <p>{@link Files#copy} reports both a missing source and a missing parent directory of the
   * destination as a {@link NoSuchFileException} naming both paths, which doesn't tell which of
   * them is missing nor that a copy was attempted, so check and say so.
   */
  private void copyInsteadOfSymlink(
      PathFragment targetPath, Path target, PathFragment linkPath, Path link) throws IOException {
    try {
      Files.copy(target, link);
    } catch (NoSuchFileException e) {
      String reason;
      try {
        reason = describeCopyFailure(targetPath, linkPath);
      } catch (IOException statError) {
        e.addSuppressed(statError);
        throw e;
      }
      FileNotFoundException fnfe =
          new FileNotFoundException(
              String.format(
                  "cannot copy %s to %s in place of a symlink (symlinks are disabled): %s",
                  targetPath, linkPath, reason));
      fnfe.initCause(e);
      throw fnfe;
    }
  }

  private String describeCopyFailure(PathFragment targetPath, PathFragment linkPath)
      throws IOException {
    if (statIfFound(targetPath, /* followSymlinks= */ true) == null) {
      // The target existed when createSymbolicLink checked whether it is a file.
      return targetPath + " no longer exists";
    }
    PathFragment linkParent = linkPath.getParentDirectory();
    if (linkParent != null) {
      FileStatus parentStat = statIfFound(linkParent, /* followSymlinks= */ true);
      if (parentStat == null) {
        return "parent directory " + linkParent + " does not exist";
      }
      if (!parentStat.isDirectory()) {
        return "parent " + linkParent + " is not a directory";
      }
    }
    return "neither path is missing now, so one of them was modified concurrently";
  }

  @Override
  public PathFragment readSymbolicLink(PathFragment path) throws IOException {
    return PathFragment.create(readSymbolicLinkRaw(path));
  }

  @Override
  public String readSymbolicLinkRaw(PathFragment path) throws IOException {
    try {
      Path nioPath = getNioPath(path);
      return StringEncoding.platformToInternal(
          WindowsFileOperations.readSymlinkOrJunctionRaw(nioPath.toString()));
    } catch (InvalidPathException e) {
      FileNotFoundException fnfe = new FileNotFoundException(path + ERR_NO_SUCH_FILE_OR_DIR);
      fnfe.initCause(e);
      throw fnfe;
    }
  }

  @Override
  public boolean supportsSymbolicLinksNatively(PathFragment path) {
    return createSymbolicLinks;
  }

  @Override
  public boolean mayBeCaseOrNormalizationInsensitive() {
    return true;
  }

  @Override
  protected boolean fileIsSymbolicLink(Path file) {
    try {
      if (isSymlinkOrJunction(file)) {
        return true;
      }
    } catch (IOException | InvalidPathException e) {
      // Did not work, try in another way
    }
    return super.fileIsSymbolicLink(file);
  }

  public static LinkOption[] symlinkOpts(boolean followSymlinks) {
    return followSymlinks ? NO_OPTIONS : NO_FOLLOW;
  }

  @Override
  public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
    final Path nioPath;
    final DosFileAttributes attributes;
    try {
      nioPath = getNioPath(path);
      attributes = getAttribs(nioPath, followSymlinks);
    } catch (IOException | InvalidPathException e) {
      FileNotFoundException fnfe = new FileNotFoundException(path + ERR_NO_SUCH_FILE_OR_DIR);
      fnfe.initCause(e);
      throw fnfe;
    }

    FileStatus status =
        new FileStatus() {
          @Nullable volatile Boolean isSymbolicLink; // null if not yet known
          volatile long lastChangeTimeNanos = -1;

          @Override
          public boolean isFile() {
            return !isSymbolicLink() && (attributes.isRegularFile() || isSpecialFile());
          }

          @Override
          public boolean isSpecialFile() {
            // attributes.isOther() returns false for symlinks but returns true for junctions.
            // Bazel treats junctions like symlinks. So let's return false here for junctions.
            // This fixes https://github.com/bazelbuild/bazel/issues/9176
            return !isSymbolicLink() && attributes.isOther();
          }

          @Override
          public boolean isDirectory() {
            return !isSymbolicLink() && attributes.isDirectory();
          }

          @Override
          public boolean isSymbolicLink() {
            if (isSymbolicLink == null) {
              isSymbolicLink = !followSymlinks && fileIsSymbolicLink(nioPath);
            }
            return isSymbolicLink;
          }

          @Override
          public long getSize() {
            return attributes.size();
          }

          @Override
          public long getLastModifiedTimeNanos() {
            return attributes.lastModifiedTime().to(TimeUnit.NANOSECONDS);
          }

          @Override
          public long getLastChangeTimeNanos() throws IOException {
            if (lastChangeTimeNanos == -1) {
              lastChangeTimeNanos =
                  WindowsFileOperations.getLastChangeTimeNanos(nioPath.toString(), followSymlinks);
            }
            return lastChangeTimeNanos;
          }

          @Override
          public long getNodeId() {
            // TODO(bazel-team): Consider making use of attributes.fileKey().
            return -1;
          }

          @Override
          public int getPermissions() {
            // Files on Windows are implicitly readable and executable.
            return 0555 | (attributes.isReadOnly() ? 0 : 0200);
          }
        };

    return status;
  }

  @Override
  public boolean isSymbolicLink(PathFragment path) throws IOException {
    try {
      return fileIsSymbolicLink(getNioPath(path));
    } catch (InvalidPathException e) {
      return false;
    }
  }

  @Override
  public boolean isDirectory(PathFragment path, boolean followSymlinks) throws IOException {
    if (!followSymlinks) {
      try {
        if (isSymlinkOrJunction(getNioPath(path))) {
          return false;
        }
      } catch (FileNotFoundException | InvalidPathException e) {
        return false;
      }
    }
    return super.isDirectory(path, followSymlinks);
  }

  @Override
  public void setReadable(PathFragment path, boolean readable) {
    // Windows does not have a notion of readable files.
    // https://github.com/openjdk/jdk/blob/e52a2aeeacaeb26c801b6e31f8e67e61b1ea2de3/src/java.base/windows/native/libjava/WinNTFileSystem_md.c#L473-L476
  }

  @Override
  public void setExecutable(PathFragment path, boolean executable) {
    // Windows does not have a notion of executable files.
    // https://github.com/openjdk/jdk/blob/e52a2aeeacaeb26c801b6e31f8e67e61b1ea2de3/src/java.base/windows/native/libjava/WinNTFileSystem_md.c#L473-L476
  }

  @Override
  public void setWritable(PathFragment path, boolean writable) throws IOException {
    // Windows does not have a notion of read-only directories.
    // See https://learn.microsoft.com/en-us/windows/win32/fileio/file-attribute-constants.
    // JavaIoFileSystem#setWritable(dir, true) would throw, so reimplement it here as a no-op.
    if (isDirectory(path, /* followSymlinks= */ true)) {
      return;
    }
    super.setWritable(path, writable);
  }

  /**
   * Returns true if the path refers to a junction, directory symlink, or file symlink, even if its
   * target does not exist.
   *
   * <p>Junctions ("mklink /J") require no special privileges. Directory symlinks ("mklink /D") and
   * file symlinks ("mklink") require Developer Mode or administrator privileges. The symlink type
   * must match the target's type for the link to be usable.
   */
  @VisibleForTesting
  static boolean isSymlinkOrJunction(Path file) throws IOException {
    return WindowsFileOperations.isSymlinkOrJunction(file.toString());
  }

  private static DosFileAttributes getAttribs(Path file, boolean followSymlinks)
      throws IOException {
    return Files.readAttributes(file, DosFileAttributes.class, symlinkOpts(followSymlinks));
  }
}
