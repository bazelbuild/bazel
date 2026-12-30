// Copyright 2016 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.sandbox;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.devtools.build.lib.vfs.Dirent.Type.DIRECTORY;
import static com.google.devtools.build.lib.vfs.Dirent.Type.FILE;
import static com.google.devtools.build.lib.vfs.Dirent.Type.SYMLINK;
import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;
import static java.util.Objects.requireNonNull;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Maps;
import com.google.common.flogger.GoogleLogger;
import com.google.common.io.ByteStreams;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.actions.VirtualActionInput.EmptyActionInput;
import com.google.devtools.build.lib.analysis.test.TestConfiguration;
import com.google.devtools.build.lib.collect.compacthashmap.CompactHashMap;
import com.google.devtools.build.lib.concurrent.AbstractQueueVisitor;
import com.google.devtools.build.lib.concurrent.ErrorClassifier;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Sandbox;
import com.google.devtools.build.lib.server.FailureDetails.Sandbox.Code;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileAccessException;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;
import javax.annotation.Nullable;

/**
 * Helper methods that are shared by the different sandboxing strategies.
 *
 * <p>All sandboxed strategies within a build should share the same instance of this object.
 */
public final class SandboxHelpers {

  private SandboxHelpers() {}

  public static final String INACCESSIBLE_HELPER_DIR = "inaccessibleHelperDir";
  public static final String INACCESSIBLE_HELPER_FILE = "inaccessibleHelperFile";

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private static final AtomicBoolean warnedAboutMovesBeingCopies = new AtomicBoolean(false);

  private static final ExecutorService VISITOR_POOL =
      Executors.newThreadPerTaskExecutor(
          Thread.ofVirtual().name("sandbox-directory-visitor-").factory());

  private static class DirectoryCopier extends AbstractQueueVisitor {
    private final Path sourceRoot;
    private final Path targetRoot;

    private DirectoryCopier(Path sourceRoot, Path targetRoot) {
      super(
          VISITOR_POOL,
          ExecutorOwnership.SHARED,
          ExceptionHandlingMode.FAIL_FAST,
          ErrorClassifier.DEFAULT);
      this.sourceRoot = checkNotNull(sourceRoot);
      this.targetRoot = checkNotNull(targetRoot);
    }

    private void run() throws IOException, InterruptedException {
      try {
        visitDirectory(sourceRoot, targetRoot);
        awaitQuiescence(true);
      } catch (UncheckedIOException e) {
        throw e.getCause();
      }
    }

    private void visitDirectory(Path sourceDir, Path targetDir) {
      Collection<Dirent> dirents;
      try {
        try {
          dirents = sourceDir.readdir(Symlinks.NOFOLLOW);
        } catch (FileAccessException e) {
          // Make the source directory readable and try again (but only once).
          // Don't check the permissions upfront to optimize for the typical case.
          sourceDir.chmod(0755);
          dirents = sourceDir.readdir(Symlinks.NOFOLLOW);
        }
        targetDir.createDirectory();
        for (Dirent dirent : dirents) {
          Path sourceChild = sourceDir.getChild(dirent.getName());
          Path targetChild = targetDir.getChild(dirent.getName());
          switch (dirent.getType()) {
            case DIRECTORY -> execute(() -> visitDirectory(sourceChild, targetChild));
            case FILE -> execute(() -> visitFile(sourceChild, targetChild));
            case SYMLINK -> execute(() -> visitSymlink(sourceChild, targetChild));
            case UNKNOWN ->
                throw new IOException(
                    "Don't know how to copy %s to %s".formatted(sourceChild, targetChild));
          }
        }
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
    }

    private void visitFile(Path sourceFile, Path targetFile) {
      try {
        copyFile(sourceFile, targetFile);
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
    }

    private void visitSymlink(Path sourceSymlink, Path targetSymlink) {
      try {
        copySymlink(sourceSymlink, targetSymlink);
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
    }
  }

  /**
   * Moves or copies all given outputs from a root to another.
   *
   * <p>Moves if possible, otherwise makes a copy. It is unspecified whether the source files still
   * exist after this method returns.
   *
   * @param outputs outputs to move/copy as relative paths to a root
   * @param sourceRoot root directory to copy from
   * @param targetRoot root directory to copy to
   * @throws IOException if moving/copying fails
   */
  public static void moveOutputs(SandboxOutputs outputs, Path sourceRoot, Path targetRoot)
      throws IOException, InterruptedException {
    moveOutputs(outputs, sourceRoot, targetRoot, SharedFileChecker.NONE_SHARED);
  }

  /** Tells whether a file in a sandbox may be a hard link to a file outside of it. */
  @FunctionalInterface
  public interface SharedFileChecker {
    /** The checker for sandboxes without hard links to files outside of them. */
    SharedFileChecker NONE_SHARED = stat -> false;

    boolean mayBeShared(FileStatus stat) throws IOException;
  }

  /**
   * Like {@link #moveOutputs(SandboxOutputs, Path, Path)}, but always copies an output that is or
   * contains a file that {@code sharedFileChecker} accepts. Moving a hard link to an input would
   * make the output and the input the same file, so making the output read-only would do the same
   * to the input.
   */
  public static void moveOutputs(
      SandboxOutputs outputs,
      Path sourceRoot,
      Path targetRoot,
      SharedFileChecker sharedFileChecker)
      throws IOException, InterruptedException {
    for (Entry<PathFragment, PathFragment> output :
        Iterables.concat(outputs.files().entrySet(), outputs.dirs().entrySet())) {
      Path source = sourceRoot.getRelative(output.getValue());
      Path target = targetRoot.getRelative(output.getKey());

      FileStatus stat = source.statIfFound(Symlinks.NOFOLLOW);
      if (stat == null) {
        // The correct thing to do here would be to delete the target path.
        // Unfortunately, this breaks streamed test output, which causes the test log to be written
        // directly to the target path even when sandboxing is enabled. Until we either fix streamed
        // test output or create a way to reliably detect it, just skip the deletion.
        continue;
      }

      // Delete the target if it already exists.
      // Some test spawn outputs aren't action outputs, so they aren't deleted before action
      // execution.
      target.deleteTree();

      // Create the target's parent directory if it doesn't already exist.
      // Some test spawn outputs aren't action outputs, so their parent directories aren't created
      // before action execution.
      target.getParentDirectory().createDirectoryAndParents();

      if (sharedFileChecker != SharedFileChecker.NONE_SHARED
          && mayContainSharedFile(source, stat, sharedFileChecker)) {
        copyOutput(source, stat, target);
        continue;
      }

      try {
        // Prefer to move outputs through a rename, avoiding a more expensive copy.
        source.renameTo(target);
      } catch (IOException unused) {
        // Assume that the rename failed because it was cross-device.
        // TODO(tjgq): Distinguish a cross-device rename from other errors.
        if (warnedAboutMovesBeingCopies.compareAndSet(false, true)) {
          logger.atWarning().log(
              "Moving files out of the sandbox (e.g. from %s to %s) had to be done with a file"
                  + " copy, which is detrimental to performance; are the two trees in different"
                  + " file systems?",
              source, target);
        }

        copyOutput(source, stat, target);
      }
    }
  }

  private static boolean mayContainSharedFile(
      Path path, FileStatus stat, SharedFileChecker sharedFileChecker)
      throws IOException, InterruptedException {
    if (stat.isFile()) {
      return sharedFileChecker.mayBeShared(stat);
    }
    if (!stat.isDirectory()) {
      return false;
    }
    if (Thread.interrupted()) {
      throw new InterruptedException();
    }
    Collection<Path> children;
    try {
      children = path.getDirectoryEntries();
    } catch (FileAccessException e) {
      // Actions may create unreadable output directories.
      path.chmod(0755);
      children = path.getDirectoryEntries();
    }
    for (Path child : children) {
      FileStatus childStat = child.statIfFound(Symlinks.NOFOLLOW);
      if (childStat != null && mayContainSharedFile(child, childStat, sharedFileChecker)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Copies the output {@code source}, whose status is {@code stat}, to {@code target}.
   *
   * <p>Does as little work as possible, as any overhead adds up for large trees. In particular,
   * avoids FileSystemUtils, which spends time deleting preexisting files and preserving attributes:
   * we know output directories start out empty, and don't care about attributes. Speeds up copying
   * of large directory trees by parallelizing over files. Doesn't delete the original; leaves it to
   * the sandbox to clean up after itself.
   */
  private static void copyOutput(Path source, FileStatus stat, Path target)
      throws IOException, InterruptedException {
    if (stat.isFile()) {
      copyFile(source, target);
    } else if (stat.isDirectory()) {
      DirectoryCopier copier = new DirectoryCopier(source, target);
      copier.run();
    } else if (stat.isSymbolicLink()) {
      copySymlink(source, target);
    } else {
      throw new IOException(
          "Don't know how to copy %s into %s because it has an unsupported type"
              .formatted(source, target));
    }
  }

  private static void copyFile(Path source, Path target) throws IOException {
    try (InputStream in = source.getInputStream();
        OutputStream out = target.getOutputStream()) {
      ByteStreams.copy(in, out);
    } catch (FileAccessException e) {
      // Actions may create unreadable output files.
      // Make the source file readable and try again (but only once).
      // Don't check the permissions upfront to optimize for the typical case.
      source.chmod(0644);
      try (InputStream in = source.getInputStream();
          OutputStream out = target.getOutputStream()) {
        ByteStreams.copy(in, out);
      }
    }
  }

  private static void copySymlink(Path source, Path target) throws IOException {
    target.createSymbolicLink(source.readSymbolicLink());
  }

  /**
   * Cleans the existing sandbox at {@code root} to match the {@code inputs}, updating {@code
   * inputsToCreate} and {@code dirsToCreate} to not contain existing inputs and dir. Existing
   * directories or files that are either not needed {@code inputs} or doesn't have the right
   * content or symlink target path are removed.
   */
  public static void cleanExisting(
      Path root,
      SandboxInputs inputs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Path workDir,
      TreeDeleter treeDeleter)
      throws IOException, InterruptedException {
    cleanExisting(
        root,
        inputs,
        inputsToCreate,
        dirsToCreate,
        workDir,
        treeDeleter,
        /* execRoot= */ null,
        /* sandboxContents= */ null);
  }

  /**
   * Like {@link #cleanExisting(Path, SandboxInputs, Set, Set, Path, TreeDeleter)}, but uses {@code
   * sandboxContents} instead of reading the sandbox if it is non-null. It must have been created by
   * {@link #createContentMap} for {@code execRoot}.
   */
  public static void cleanExisting(
      Path root,
      SandboxInputs inputs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Path workDir,
      TreeDeleter treeDeleter,
      @Nullable Path execRoot,
      @Nullable SandboxContents sandboxContents)
      throws IOException, InterruptedException {
    EditTimestamp timestamp = new EditTimestamp(root);
    cleanExisting(
        root,
        inputs,
        inputsToCreate,
        dirsToCreate,
        workDir,
        treeDeleter,
        execRoot,
        sandboxContents,
        (copy, input, target) ->
            isUnchangedCopy(
                copy, input, target, inputs, /* workerFiles= */ ImmutableSet.of(), timestamp));
  }

  /** Decides whether a regular file that was staged for an input can stay for the next request. */
  @FunctionalInterface
  public interface StagedCopyChecker {
    /**
     * Returns whether {@code copy}, staged for the input {@code input} whose source is {@code
     * target}, still has the contents of that input.
     */
    boolean isUnchanged(Path copy, PathFragment input, PathFragment target) throws IOException;
  }

  /**
   * Like {@link #cleanExisting(Path, SandboxInputs, Set, Set, Path, TreeDeleter, Path,
   * SandboxContents)}, but also keeps a regular file staged for an input if it is still an
   * unchanged copy of it.
   *
   * <p>Without symlink support (the default on Windows), inputs are staged as copies, and the
   * running worker holds files open: its own files (its executable, the JDK's DLLs, its jars) and
   * often the previous request's inputs (e.g. classpath jars that a compiler caches). Windows does
   * not allow deleting an open file, so an unchanged copy must be kept rather than recopied.
   *
   * <p>A copy is kept if {@code stagedCopyChecker} accepts it. Any other copy is deleted and copied
   * again.
   */
  public static void cleanExisting(
      Path root,
      SandboxInputs inputs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Path workDir,
      TreeDeleter treeDeleter,
      @Nullable Path execRoot,
      @Nullable SandboxContents sandboxContents,
      StagedCopyChecker stagedCopyChecker)
      throws IOException, InterruptedException {
    Path inaccessibleHelperDir = workDir.getRelative(INACCESSIBLE_HELPER_DIR);
    // Setting the permissions is necessary when we are using an asynchronous tree deleter in order
    // to move the directory first. This is not necessary for a synchronous tree deleter because the
    // permissions are only needed in the parent directory in that case.
    if (inaccessibleHelperDir.exists()) {
      inaccessibleHelperDir.setExecutable(true);
      inaccessibleHelperDir.setWritable(true);
      inaccessibleHelperDir.setReadable(true);
    }

    // To avoid excessive scanning of dirsToCreate for prefix dirs, we prepopulate this set of
    // prefixes.
    Set<PathFragment> prefixDirs = new HashSet<>();
    for (PathFragment dir : dirsToCreate) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      PathFragment parent = dir.getParentDirectory();
      while (parent != null && !prefixDirs.contains(parent)) {
        prefixDirs.add(parent);
        parent = parent.getParentDirectory();
      }
    }
    if (sandboxContents == null) {
      cleanRecursively(
          root,
          inputs,
          inputsToCreate,
          dirsToCreate,
          workDir,
          prefixDirs,
          treeDeleter,
          stagedCopyChecker);
    } else {
      cleanRecursivelyWithInMemoryContents(
          root,
          inputs,
          inputsToCreate,
          dirsToCreate,
          workDir,
          checkNotNull(execRoot),
          prefixDirs,
          treeDeleter,
          sandboxContents,
          stagedCopyChecker);
    }
  }

  /**
   * Deletes unnecessary files/directories and updates the sets if something on disk is already
   * correct and doesn't need any changes.
   */
  private static void cleanRecursivelyWithInMemoryContents(
      Path root,
      SandboxInputs inputs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Path workDir,
      Path execRoot,
      Set<PathFragment> prefixDirs,
      TreeDeleter treeDeleter,
      SandboxContents stashContents,
      StagedCopyChecker stagedCopyChecker)
      throws IOException, InterruptedException {
    Preconditions.checkNotNull(stashContents);
    for (var dirent : stashContents.fileMap().entrySet()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path absPath = root.getChild(dirent.getKey());
      if (!absPath.startsWith(workDir)) {
        // Nothing outside of workDir can be an input, so leave it alone.
        continue;
      }
      PathFragment pathRelativeToWorkDir = absPath.relativeTo(workDir);
      Path expectedTarget = inputs.getFiles().get(pathRelativeToWorkDir);
      PathFragment stashedTarget = dirent.getValue();
      boolean shouldKeep =
          stashedTarget == null
              ? expectedTarget == null && inputs.getFiles().containsKey(pathRelativeToWorkDir)
              : expectedTarget != null
                  && (stashedTarget.isAbsolute()
                      ? stashedTarget.equals(expectedTarget.asFragment())
                      : isRelativeTo(expectedTarget, execRoot, stashedTarget));
      if (shouldKeep
          && stashedTarget != null
          && !absPath.getFileSystem().supportsSymbolicLinksNatively(absPath.asFragment())
          && absPath.isFile(Symlinks.NOFOLLOW)) {
        // The input was staged as a copy, whose source may have changed; see cleanExisting.
        shouldKeep =
            stagedCopyChecker.isUnchanged(
                absPath, pathRelativeToWorkDir, expectedTarget.asFragment());
      }
      if (shouldKeep) {
        Preconditions.checkState(inputsToCreate.remove(pathRelativeToWorkDir));
      } else {
        absPath.delete();
      }
    }
    for (var dirent : stashContents.symlinkMap().entrySet()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path absPath = root.getChild(dirent.getKey());
      if (!absPath.startsWith(workDir)) {
        // Nothing outside of workDir can be an input, so leave it alone.
        continue;
      }
      PathFragment pathRelativeToWorkDir = absPath.relativeTo(workDir);
      if (dirent.getValue().equals(inputs.getSymlinks().get(pathRelativeToWorkDir))) {
        Preconditions.checkState(inputsToCreate.remove(pathRelativeToWorkDir));
      } else {
        absPath.delete();
      }
    }
    for (var dirent : stashContents.dirMap().entrySet()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path absPath = root.getChild(dirent.getKey());
      if (!absPath.startsWith(workDir)) {
        // Nothing outside of workDir can be an input, so leave it alone.
        continue;
      }
      PathFragment pathRelativeToWorkDir = absPath.relativeTo(workDir);
      if (dirsToCreate.contains(pathRelativeToWorkDir)
          || prefixDirs.contains(pathRelativeToWorkDir)) {
        cleanRecursivelyWithInMemoryContents(
            absPath,
            inputs,
            inputsToCreate,
            dirsToCreate,
            workDir,
            execRoot,
            prefixDirs,
            treeDeleter,
            dirent.getValue(),
            stagedCopyChecker);
        dirsToCreate.remove(pathRelativeToWorkDir);
      } else {
        treeDeleter.deleteTree(absPath);
      }
    }
  }

  /** Returns whether {@code path} is {@code root.getRelative(relativePath)}. */
  private static boolean isRelativeTo(Path path, Path root, PathFragment relativePath) {
    // This runs for every input, so it avoids allocating the joined path.
    String pathString = path.getPathString();
    return pathString.length()
            == root.getPathString().length() + 1 + relativePath.getPathString().length()
        && path.startsWith(root)
        && path.asFragment().endsWith(relativePath);
  }

  /**
   * Deletes unnecessary files/directories and updates the sets if something on disk is already
   * correct and doesn't need any changes.
   */
  private static void cleanRecursively(
      Path root,
      SandboxInputs inputs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Path workDir,
      Set<PathFragment> prefixDirs,
      @Nullable TreeDeleter treeDeleter,
      StagedCopyChecker stagedCopyChecker)
      throws IOException, InterruptedException {
    for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      Path absPath = root.getChild(dirent.getName());
      if (!absPath.startsWith(workDir)) {
        // Nothing outside of workDir can be an input, so leave it alone.
        continue;
      }
      PathFragment pathRelativeToWorkDir = absPath.relativeTo(workDir);
      Optional<PathFragment> targetPath =
          getExpectedSymlinkTargetPath(pathRelativeToWorkDir, inputs);
      if (targetPath.isPresent()) {
        if (SYMLINK.equals(dirent.getType())
            && absPath.readSymbolicLink().equals(targetPath.get())) {
          inputsToCreate.remove(pathRelativeToWorkDir);
        } else if (FILE.equals(dirent.getType())
            && stagedCopyChecker.isUnchanged(
                absPath, pathRelativeToWorkDir, targetPath.get())) {
          // An unchanged copy that the running worker may hold open; see cleanExisting.
          inputsToCreate.remove(pathRelativeToWorkDir);
        } else if (DIRECTORY.equals(dirent.getType())) {
          if (treeDeleter == null) {
            // TODO(bazel-team): Use async tree deleter for workers too
            absPath.deleteTree();
          } else {
            treeDeleter.deleteTree(absPath);
          }
        } else {
          absPath.delete();
        }
      } else if (DIRECTORY.equals(dirent.getType())) {
        if (dirsToCreate.contains(pathRelativeToWorkDir)
            || prefixDirs.contains(pathRelativeToWorkDir)) {
          cleanRecursively(
              absPath,
              inputs,
              inputsToCreate,
              dirsToCreate,
              workDir,
              prefixDirs,
              treeDeleter,
              stagedCopyChecker);
          dirsToCreate.remove(pathRelativeToWorkDir);
        } else {
          if (treeDeleter == null) {
            // TODO(bazel-team): Use async tree deleter for workers too
            absPath.deleteTree();
          } else {
            treeDeleter.deleteTree(absPath);
          }
        }
      } else if (!inputsToCreate.contains(pathRelativeToWorkDir)) {
        absPath.delete();
      }
    }
  }

  /**
   * Returns whether the regular file {@code copy}, staged for the input {@code input} whose source
   * is {@code target}, is still an unchanged copy of that input.
   *
   * <p>It is if its size and digest match the input's metadata from {@link
   * SandboxInputs#getInputMetadata}. If a copy of one of the worker's own {@code workerFiles} can't
   * be read, because the worker has it open exclusively, its size and modification time have to
   * match its source instead, since a new worker would open it like that again.
   */
  public static boolean isUnchangedCopy(
      Path copy,
      PathFragment input,
      PathFragment target,
      SandboxInputs inputs,
      Set<PathFragment> workerFiles,
      EditTimestamp timestamp)
      throws IOException {
    try {
      return hasSizeAndDigestOfInput(copy, input, inputs, timestamp);
    } catch (IOException e) {
      if (workerFiles.contains(input) && hasSameSizeAndModificationTime(copy, target)) {
        return true;
      }
      throw e;
    }
  }

  /**
   * Returns whether {@code copy} has the same size and modification time as the file {@code
   * target}. The copies that the Windows file system makes in place of symlinks keep the
   * modification time of their source.
   */
  private static boolean hasSameSizeAndModificationTime(Path copy, PathFragment target)
      throws IOException {
    FileStatus targetStat =
        copy.getParentDirectory().getRelative(target).statIfFound(Symlinks.FOLLOW);
    if (targetStat == null || !targetStat.isFile()) {
      return false;
    }
    FileStatus copyStat = copy.stat(Symlinks.NOFOLLOW);
    return copyStat.getSize() == targetStat.getSize()
        && copyStat.getLastModifiedTimeNanos() == targetStat.getLastModifiedTimeNanos();
  }

  /**
   * Returns whether {@code copy} is a regular file with the size and digest that {@code inputs}
   * knows for {@code input}. The copy is usually only read once as long as it doesn't change, since
   * {@link DigestUtils} remembers its digest.
   */
  private static boolean hasSizeAndDigestOfInput(
      Path copy, PathFragment input, SandboxInputs inputs, EditTimestamp timestamp)
      throws IOException {
    FileArtifactValue metadata = inputs.getInputMetadata(input);
    byte[] digest = metadata == null ? null : metadata.getDigest();
    if (digest == null || digest.length == 0) {
      return false;
    }
    FileStatus stat = copy.statIfFound(Symlinks.NOFOLLOW);
    if (stat == null || !stat.isFile() || stat.getSize() != metadata.getSize()) {
      return false;
    }
    return Arrays.equals(
        timestamp.isAfter(stat.getLastChangeTimeNanos())
            ? DigestUtils.getDigestWithManualFallback(copy, SyscallCache.NO_CACHE, stat)
            : copy.getDigest(),
        digest);
  }

  /**
   * Tells whether the contents of a file can be remembered for its change time.
   *
   * <p>An edit in the same tick of the file system's clock as the last change can leave the change
   * time as it is. So the last change must be older than a timestamp, which is only taken when none
   * is known that is late enough. Any edit after that gives the file times at or after it.
   */
  public static final class EditTimestamp {
    private final Path dir;
    private long timestamp = Long.MIN_VALUE;

    /** See {@link #takeContentMapTimestamp} for {@code dir}. */
    public EditTimestamp(Path dir) {
      this.dir = dir;
    }

    /** Returns whether every later edit of a file gives it a time after {@code fileTime}. */
    public boolean isAfter(long fileTime) throws IOException {
      if (fileTime >= timestamp) {
        timestamp = takeContentMapTimestamp(dir);
      }
      return fileTime < timestamp;
    }
  }

  /**
   * Returns what the target path of the symlink {@code path} should be according to {@code inputs}.
   */
  private static Optional<PathFragment> getExpectedSymlinkTargetPath(
      PathFragment path, SandboxInputs inputs) {
    Path file = inputs.getFiles().get(path);
    if (file != null) {
      return Optional.of(file.asFragment());
    }
    return Optional.ofNullable(inputs.getSymlinks().get(path));
  }

  /** Populates the provided sets with the inputs and directories that need to be created. */
  public static void populateInputsAndDirsToCreate(
      Set<PathFragment> writableDirs,
      Set<PathFragment> inputsToCreate,
      Set<PathFragment> dirsToCreate,
      Iterable<PathFragment> inputFiles,
      SandboxOutputs outputs) {
    // Add all worker files, input files, and the parent directories.
    for (PathFragment input : inputFiles) {
      inputsToCreate.add(input);
      dirsToCreate.add(input.getParentDirectory());
    }

    // And all parent directories of output files. Note that we don't add the files themselves --
    // any pre-existing files that have the same path as an output should get deleted.
    for (PathFragment file : outputs.files().values()) {
      dirsToCreate.add(file.getParentDirectory());
    }

    // Add all output directories.
    dirsToCreate.addAll(outputs.dirs().values());

    // Add some directories that should be writable, and thus exist.
    dirsToCreate.addAll(writableDirs);
  }

  /**
   * Creates directory and all ancestors for it at a given path.
   *
   * <p>This method uses (and updates) the set of already known directories in order to minimize the
   * I/O involved with creating directories. For example a path of {@code 1/2/3/4} created after
   * {@code 1/2/3/5} only calls for creating {@code 1/2/3/5}. We can use the set of known
   * directories to discover that {@code 1/2/3} already exists instead of deferring to the
   * filesystem for it.
   */
  public static void createDirectoryAndParentsInSandboxRoot(
      Path path, Set<Path> knownDirectories, Path sandboxExecRoot) throws IOException {
    if (knownDirectories.contains(path)) {
      return;
    }
    createDirectoryAndParentsInSandboxRoot(
        checkNotNull(
            path.getParentDirectory(),
            "Path %s is not under sandboxExecRoot: %s",
            path,
            sandboxExecRoot),
        knownDirectories,
        sandboxExecRoot);
    path.createDirectory();
    knownDirectories.add(path);
  }

  /**
   * Creates all directories needed for the sandbox.
   *
   * <p>No input can be a child of another input, because otherwise we might try to create a symlink
   * below another symlink we created earlier - which means we'd actually end up writing somewhere
   * in the workspace.
   *
   * <p>If all inputs were regular files, this situation could naturally not happen - but
   * unfortunately, we might get the occasional action that has directories in its inputs.
   *
   * <p>Creating all parent directories first ensures that we can safely create symlinks to
   * directories, too, because we'll get an IOException with EEXIST if inputs happen to be nested
   * once we start creating the symlinks for all inputs.
   *
   * @param strict If true, absolute directories or directories with multiple up-level references
   *     are disallowed, for stricter sandboxing.
   */
  public static void createDirectories(
      Iterable<PathFragment> dirsToCreate, Path dir, boolean strict)
      throws IOException, InterruptedException {
    Set<Path> knownDirectories = new HashSet<>();
    // Add sandboxExecRoot -- all paths fall under it and we know that it exists. This stops the
    // recursion in createDirectoryAndParentsInSandboxRoot.
    knownDirectories.add(dir);
    knownDirectories.add(getTmpDirPath(dir));

    for (PathFragment path : dirsToCreate) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      if (strict) {
        Preconditions.checkArgument(!path.isAbsolute(), path);
        Preconditions.checkArgument(
            !path.containsUplevelReferences(), "%s escapes the sandbox exec root.", path);
      }

      createDirectoryAndParentsInSandboxRoot(dir.getRelative(path), knownDirectories, dir);
    }
  }

  static FailureDetail createFailureDetail(String message, Code detailedCode) {
    return FailureDetail.newBuilder()
        .setMessage(message)
        .setSandbox(Sandbox.newBuilder().setCode(detailedCode))
        .build();
  }

  /** Adds additional bind mounts entries from {@code paths} to {@code bindMounts}. */
  public static void mountAdditionalPaths(
      ImmutableMap<String, String> paths, Path sandboxExecRoot, SortedMap<Path, Path> bindMounts)
      throws UserExecException {
    FileSystem fs = sandboxExecRoot.getFileSystem();
    for (Map.Entry<String, String> additionalMountPath : paths.entrySet()) {
      try {
        final Path mountTarget = fs.getPath(additionalMountPath.getValue());
        // If source path is relative, treat it as a relative path inside the execution root
        final Path mountSource = sandboxExecRoot.getRelative(additionalMountPath.getKey());
        // If a target has more than one source path, the latter one will take effect.
        bindMounts.put(mountTarget, mountSource);
      } catch (IllegalArgumentException e) {
        throw new UserExecException(
            createFailureDetail(
                String.format("Error occurred when analyzing bind mount pairs. %s", e.getMessage()),
                Code.BIND_MOUNT_ANALYSIS_FAILURE));
      }
    }
  }

  /** Wrapper class for the inputs of a sandbox. */
  public static final class SandboxInputs {
    private final Map<PathFragment, Path> files;
    private final Map<VirtualActionInput, byte[]> virtualInputs;
    private final Map<PathFragment, PathFragment> symlinks;
    private final InputMetadata inputMetadata;

    /** Looks up the current metadata of an input, keyed like {@link #getFiles}. */
    @FunctionalInterface
    public interface InputMetadata {
      /** Returns the input's metadata, or null if it isn't known. */
      @Nullable
      FileArtifactValue get(PathFragment input) throws IOException;
    }

    private static final SandboxInputs EMPTY_INPUTS =
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of());

    public SandboxInputs(
        Map<PathFragment, Path> files,
        Map<VirtualActionInput, byte[]> virtualInputs,
        Map<PathFragment, PathFragment> symlinks) {
      this(files, virtualInputs, symlinks, input -> null);
    }

    private SandboxInputs(
        Map<PathFragment, Path> files,
        Map<VirtualActionInput, byte[]> virtualInputs,
        Map<PathFragment, PathFragment> symlinks,
        InputMetadata inputMetadata) {
      this.files = files;
      this.virtualInputs = virtualInputs;
      this.symlinks = symlinks;
      this.inputMetadata = inputMetadata;
    }

    /**
     * Returns a copy of these inputs whose {@link #getInputMetadata} uses {@code inputMetadata}.
     * This lets an existing sandbox keep unchanged copies of inputs; see {@link
     * SandboxHelpers#cleanExisting}.
     */
    public SandboxInputs withInputMetadata(InputMetadata inputMetadata) {
      return new SandboxInputs(files, virtualInputs, symlinks, inputMetadata);
    }

    /** Returns the current metadata of the input at {@code input}, or null if it isn't known. */
    @Nullable
    public FileArtifactValue getInputMetadata(PathFragment input) throws IOException {
      return inputMetadata.get(input);
    }

    public static SandboxInputs getEmptyInputs() {
      return EMPTY_INPUTS;
    }

    public Map<PathFragment, Path> getFiles() {
      return files;
    }

    public Map<PathFragment, PathFragment> getSymlinks() {
      return symlinks;
    }

    public ImmutableMap<VirtualActionInput, byte[]> getVirtualInputDigests() {
      return ImmutableMap.copyOf(virtualInputs);
    }

    /**
     * Returns a new SandboxInputs instance with only the inputs/symlinks listed in {@code allowed}
     * included.
     */
    public SandboxInputs limitedCopy(Set<PathFragment> allowed) {
      return new SandboxInputs(
          Maps.filterKeys(files, allowed::contains),
          ImmutableMap.of(),
          Maps.filterKeys(symlinks, allowed::contains),
          inputMetadata);
    }

    @Override
    public String toString() {
      return "Files: " + files + "\nVirtualInputs: " + virtualInputs + "\nSymlinks: " + symlinks;
    }
  }

  /**
   * Returns the inputs of a Spawn as a map of PathFragments relative to an execRoot to paths in the
   * host filesystem where the input files can be found.
   *
   * <p>Inputs nested under an input that isn't a symlink are omitted: a file can't contain other
   * paths, so such an input is a directory (e.g. a source directory artifact) that already provides
   * the nested paths. Creating them separately would require creating the directory input as a real
   * directory in the sandbox, which clashes with creating it as a symlink or copy. This matches how
   * {@code MerkleTreeComputer} stages such inputs for remote execution. Inputs nested under an
   * input symlink are retained and fail when the sandbox is created.
   *
   * @param inputMap the map of action inputs and where they should be visible in the action, sorted
   *     by {@link PathFragment#HIERARCHICAL_COMPARATOR}
   * @param execRoot the exec root
   * @throws IOException if processing symlinks fails
   */
  @CanIgnoreReturnValue
  public static SandboxInputs processInputFiles(
      SortedMap<PathFragment, ActionInput> inputMap, Path execRoot)
      throws IOException, InterruptedException {
    Preconditions.checkArgument(
        Objects.equals(inputMap.comparator(), HIERARCHICAL_COMPARATOR),
        "inputMap must be sorted by PathFragment.HIERARCHICAL_COMPARATOR");
    Map<PathFragment, Path> inputFiles = new TreeMap<>();
    Map<PathFragment, PathFragment> inputSymlinks = new TreeMap<>();
    Map<VirtualActionInput, byte[]> virtualInputs = new HashMap<>();

    // The last input that isn't a symlink. Any inputs nested under it directly follow it.
    PathFragment lastFile = null;
    for (Map.Entry<PathFragment, ActionInput> e : inputMap.entrySet()) {
      if (Thread.interrupted()) {
        throw new InterruptedException();
      }
      PathFragment pathFragment = e.getKey();
      if (lastFile != null && pathFragment.startsWith(lastFile)) {
        continue;
      }
      ActionInput actionInput = e.getValue();
      if (actionInput instanceof VirtualActionInput input) {
        byte[] digest = input.atomicallyWriteRelativeTo(execRoot);
        virtualInputs.put(input, digest);
      }

      if (actionInput.isSymlink()) {
        lastFile = null;
        Path inputPath = execRoot.getRelative(actionInput.getExecPath());
        inputSymlinks.put(pathFragment, inputPath.readSymbolicLink());
      } else {
        lastFile = pathFragment;
        Path inputPath =
            actionInput instanceof EmptyActionInput
                ? null
                : execRoot.getRelative(actionInput.getExecPath());
        inputFiles.put(pathFragment, inputPath);
      }
    }
    return new SandboxInputs(inputFiles, virtualInputs, inputSymlinks);
  }

  /**
   * The file and directory outputs of a sandboxed spawn.
   *
   * @param files A map from output file exec paths to paths in the sandbox.
   * @param dirs A map from output directory exec paths to paths in the sandbox.
   */
  public record SandboxOutputs(
      ImmutableMap<PathFragment, PathFragment> files,
      ImmutableMap<PathFragment, PathFragment> dirs) {
    public SandboxOutputs {
      requireNonNull(files, "files");
      requireNonNull(dirs, "dirs");
    }

    private static final SandboxOutputs EMPTY_OUTPUTS =
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of());

    public static SandboxOutputs create(
        ImmutableMap<PathFragment, PathFragment> files,
        ImmutableMap<PathFragment, PathFragment> dirs) {
      return new SandboxOutputs(files, dirs);
    }

    public static SandboxOutputs create(
        ImmutableSet<PathFragment> files, ImmutableSet<PathFragment> dirs) {
      return new SandboxOutputs(
          files.stream().collect(toImmutableMap(f -> f, f -> f)),
          dirs.stream().collect(toImmutableMap(d -> d, d -> d)));
    }

    public static SandboxOutputs getEmptyInstance() {
      return EMPTY_OUTPUTS;
    }
  }

  public static SandboxOutputs getOutputs(Spawn spawn) {
    ImmutableMap.Builder<PathFragment, PathFragment> files = ImmutableMap.builder();
    ImmutableMap.Builder<PathFragment, PathFragment> dirs = ImmutableMap.builder();
    for (ActionInput output : spawn.getOutputFiles()) {
      PathFragment mappedPath = spawn.getPathMapper().map(output.getExecPath());
      if (output instanceof Artifact && ((Artifact) output).isTreeArtifact()) {
        dirs.put(output.getExecPath(), mappedPath);
      } else {
        files.put(output.getExecPath(), mappedPath);
      }
    }
    return SandboxOutputs.create(files.build(), dirs.build());
  }

  /**
   * Returns the path to the tmp directory of the given workDir of worker.
   *
   * <p>The structure of the worker directories should look like this: <outputBase>/
   * |__bazel-workers/ |__worker-<id>-<mnemonic>/ |__worker-<id>-<mnemonic>-tmp/
   */
  public static Path getTmpDirPath(Path workDir) {
    return workDir
        .getParentDirectory()
        .getParentDirectory()
        .getChild(workDir.getParentDirectory().getBaseName() + "-tmp");
  }

  /**
   * Returns true if the build options are set in a way that requires network access for all
   * actions. This is separate from {@link
   * com.google.devtools.build.lib.actions.Spawns#requiresNetwork} to avoid having to keep a
   * reference to the full set of build options (and also for performance, since this only needs to
   * be checked once-per-build).
   */
  static boolean shouldAllowNetwork(OptionsParsingResult buildOptions) {
    // Allow network access, when --java_debug is specified, otherwise we can't connect to the
    // remote debug server of the test. This intentionally overrides the "block-network" execution
    // tag.
    return buildOptions
        .getOptions(TestConfiguration.TestOptions.class)
        .getTestArguments()
        .contains("--wrapper_script_flag=--debug");
  }

  /**
   * In-memory representation of the set of paths known to be present in a sandbox directory.
   *
   * <p>Used to minimize the amount of I/O required to prepare a sandbox for reuse.
   *
   * <p>The map keys are individual path segments.
   */
  public static final class SandboxContents {
    private final Map<String, PathFragment> fileMap = CompactHashMap.create();
    // Created on first use since most directories don't contain input symlinks.
    @Nullable private Map<String, PathFragment> symlinkMap;
    private final Map<String, SandboxContents> dirMap = CompactHashMap.create();

    /**
     * Maps names of known symlinks to input files to their target paths, relative to the exec root
     * if they are below it, and names of empty files to null.
     */
    public Map<String, PathFragment> fileMap() {
      return fileMap;
    }

    /** Maps names of known input symlinks to their target paths. */
    public Map<String, PathFragment> symlinkMap() {
      return symlinkMap != null ? symlinkMap : Collections.emptyMap();
    }

    /** Maps names of known subdirectories to their contents. */
    public Map<String, SandboxContents> dirMap() {
      return dirMap;
    }
  }

  /**
   * Computes a {@link SandboxContents} for the filesystem hierarchy rooted at {@code workDir}'s
   * parent directory, reflecting the expected inputs and outputs for a spawn whose inputs are below
   * {@code execRoot}.
   *
   * <p>This may be used in conjunction with {@link #updateContentMap} to speed up the sandbox setup
   * for a subsequent execution.
   */
  public static SandboxContents createContentMap(
      Path workDir, Path execRoot, SandboxInputs inputs, SandboxOutputs outputs) {
    Map<PathFragment, SandboxContents> contentsMap = CompactHashMap.create();
    for (Map.Entry<PathFragment, Path> entry : inputs.getFiles().entrySet()) {
      PathFragment parent = entry.getKey().getParentDirectory();
      boolean parentWasPresent = !addParent(contentsMap, parent);
      Path target = entry.getValue();
      PathFragment stashedTarget;
      if (target == null) {
        stashedTarget = null;
      } else if (isRelativeTo(target, execRoot, entry.getKey())) {
        // The input's path is usually its exec path, which its artifact retains anyway.
        stashedTarget = entry.getKey();
      } else if (target.startsWith(execRoot)) {
        stashedTarget = target.relativeTo(execRoot);
      } else {
        stashedTarget = target.asFragment();
      }
      contentsMap.get(parent).fileMap().put(entry.getKey().getBaseName(), stashedTarget);
      addAllParents(contentsMap, parentWasPresent, parent);
    }
    for (Map.Entry<PathFragment, PathFragment> entry : inputs.getSymlinks().entrySet()) {
      if (entry.getValue() == null) {
        continue;
      }
      PathFragment parent = entry.getKey().getParentDirectory();
      boolean parentWasPresent = !addParent(contentsMap, parent);
      SandboxContents parentContents = contentsMap.get(parent);
      if (parentContents.symlinkMap == null) {
        parentContents.symlinkMap = CompactHashMap.create();
      }
      parentContents.symlinkMap.put(entry.getKey().getBaseName(), entry.getValue());
      addAllParents(contentsMap, parentWasPresent, parent);
    }

    for (var outputDir :
        Stream.concat(
                outputs.files().values().stream().map(PathFragment::getParentDirectory),
                outputs.dirs().values().stream())
            .distinct()
            .collect(toImmutableList())) {
      PathFragment parent = outputDir;
      boolean parentWasPresent = !addParent(contentsMap, parent);
      addAllParents(contentsMap, parentWasPresent, parent);
    }
    SandboxContents root = new SandboxContents();
    root.dirMap().put(workDir.getBaseName(), contentsMap.get(PathFragment.EMPTY_FRAGMENT));
    return root;
  }

  /**
   * Returns a timestamp for {@link #updateContentMap}. Every modification below {@code root} after
   * this call results in a change time at or after the timestamp.
   */
  public static long takeContentMapTimestamp(Path root) throws IOException {
    // The file system may stamp files from a clock that is coarser than or lags behind the system
    // clock, so the timestamp is read back from the file system itself.
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    // Files modified in the same tick of a coarse clock as the root share its change time and are
    // thus considered modified. Linux file systems with multigrain timestamps give a change made
    // after reading the previous change time within the same tick a fine-grained timestamp, which
    // is later than all timestamps handed out before and no later than any handed out after it.
    // Touching the root again after reading its change time thus avoids these false positives.
    var unused = root.stat();
    root.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
    return root.stat().getLastChangeTimeNanos();
  }

  /**
   * Updates a {@link SandboxContents} previously created by {@link #createContentMap} to reflect
   * any filesystem modifications that occurred after the given timestamp, which must have been
   * returned by {@link #takeContentMapTimestamp}.
   *
   * <p>This is necessary because an action may delete some of its inputs or create additional
   * declared outputs. We assume that a ctime check on directories is sufficient to detect such
   * modifications and avoid a full filesystem traversal.
   */
  public static void updateContentMap(Path root, long timestamp, SandboxContents stashContents)
      throws IOException, InterruptedException {
    if (root.stat().getLastChangeTimeNanos() >= timestamp) {
      Set<String> dirsToKeep = new HashSet<>();
      Set<String> filesAndSymlinksToKeep = new HashSet<>();
      for (Dirent dirent : root.readdir(Symlinks.NOFOLLOW)) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        Path absPath = root.getChild(dirent.getName());
        if (dirent.getType().equals(SYMLINK)) {
          if (stashContents.fileMap().get(dirent.getName()) != null
              || stashContents.symlinkMap().containsKey(dirent.getName())) {
            filesAndSymlinksToKeep.add(dirent.getName());
          } else {
            absPath.delete();
          }
        } else if (dirent.getType().equals(DIRECTORY)) {
          if (stashContents.dirMap().containsKey(dirent.getName())) {
            dirsToKeep.add(dirent.getName());
            updateContentMap(absPath, timestamp, stashContents.dirMap().get(dirent.getName()));
          } else {
            absPath.deleteTree();
            stashContents.dirMap().remove(dirent.getName());
          }
        } else if (dirent.getType().equals(FILE)) {
          // A file mapped to a symlink target is an input staged as a copy, which
          // cleanRecursivelyWithInMemoryContents checks before keeping it. Its change time doesn't
          // matter: a copy staged in the same tick as the timestamp would look modified, but the
          // worker may hold it open.
          if (stashContents.fileMap().containsKey(dirent.getName())
              && (stashContents.fileMap().get(dirent.getName()) == null
                  ? absPath.stat().getLastChangeTimeNanos() < timestamp
                  : !absPath.getFileSystem().supportsSymbolicLinksNatively(absPath.asFragment()))) {
            filesAndSymlinksToKeep.add(dirent.getName());
          } else {
            absPath.delete();
          }
        } else {
          absPath.delete();
        }
      }
      stashContents.dirMap().keySet().retainAll(dirsToKeep);
      stashContents.fileMap().keySet().retainAll(filesAndSymlinksToKeep);
      stashContents.symlinkMap().keySet().retainAll(filesAndSymlinksToKeep);
    } else {
      for (var entry : stashContents.dirMap().entrySet()) {
        Path absPath = root.getChild(entry.getKey());
        updateContentMap(absPath, timestamp, entry.getValue());
      }
    }
  }

  @VisibleForTesting
  static void resetWarnedAboutMovesBeingCopiesForTesting() {
    warnedAboutMovesBeingCopies.set(false);
  }

  private static boolean addParent(
      Map<PathFragment, SandboxContents> contentsMap, PathFragment parent) {
    boolean parentWasPresent = true;
    if (!contentsMap.containsKey(parent)) {
      contentsMap.put(parent, new SandboxContents());
      parentWasPresent = false;
    }
    return !parentWasPresent;
  }

  private static void addAllParents(
      Map<PathFragment, SandboxContents> contentsMap,
      boolean parentWasPresent,
      PathFragment parent) {
    PathFragment grandparent;
    while (!parentWasPresent && (grandparent = parent.getParentDirectory()) != null) {
      SandboxContents grandparentContents = contentsMap.get(grandparent);
      if (grandparentContents != null) {
        parentWasPresent = true;
      } else {
        grandparentContents = new SandboxContents();
        contentsMap.put(grandparent, grandparentContents);
      }
      grandparentContents.dirMap().putIfAbsent(parent.getBaseName(), contentsMap.get(parent));
      parent = grandparent;
    }
  }
}
