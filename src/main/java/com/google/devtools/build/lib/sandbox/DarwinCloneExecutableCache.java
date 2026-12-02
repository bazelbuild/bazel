// Copyright 2026 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

/** A disabled-by-default, server-local cache of independently cloned executable inodes. */
public final class DarwinCloneExecutableCache {
  public static final String CACHE_DIR = "darwin-clone-executable-cache";

  private static final Map<Path, CacheState> caches = new HashMap<>();
  private static long digestCalls;
  private static boolean failAfterCloneForTesting;
  private static boolean substituteStagedInodeForTesting;

  private record Stamp(long dev, long ino, long mode, long size, long ctime, long nlink) {}

  private record CachedExecutable(Stamp published, Path verifiedSource, Stamp sourceStamp) {}

  private static final class CacheState {
    final Stamp base;
    Stamp parent;
    final Path rootPath;
    Stamp root;
    final Map<String, CachedExecutable> files = new HashMap<>();

    CacheState(Stamp base, Stamp parent, Path rootPath, Stamp root) {
      this.base = base;
      this.parent = parent;
      this.rootPath = rootPath;
      this.root = root;
    }
  }

  private DarwinCloneExecutableCache() {}

  private static native void checkNoAcl(String absolutePath, long dev, long ino)
      throws NativePosixFilesException;

  private static native void checkProtectedAncestors(String absolutePath, long dev, long ino)
      throws NativePosixFilesException;

  static native boolean protectedAncestorModeForTesting(long owner, long effectiveUid, long mode);

  static native boolean protectedAncestorAclForTesting(String absolutePath)
      throws NativePosixFilesException;

  /**
   * Returns a private executable clone after verifying both source and cache against the supplied
   * trusted SHA-256. Subsequent calls with unchanged physical paths and full inode stamps reuse
   * those initial content proofs without reading either file. This does not authorize execution,
   * install a Seatbelt exception, or prevent another same-UID process from changing the cache;
   * callers must own and protect its directory and ensure no writable cache descriptors reach an
   * action.
   *
   * <p>Each server creates its own unguessable namespace under a protected output-base parent.
   * A prior server's executable namespace is never adopted, repaired, or deleted: an action from
   * that server might still need to look up its executable path. Expunging the output base removes
   * old namespaces. Concurrent same-UID mutation of the protected cache is outside this boundary,
   * as for cache publication.
   */
  public static synchronized Path stage(
      Path outputBase, Path sandboxBase, Path physicalSource, byte[] expectedSha256)
      throws IOException {
    if (OS.getCurrent() != OS.DARWIN || outputBase == null || sandboxBase == null
        || physicalSource == null
        || expectedSha256 == null || expectedSha256.length != 32
        || !(outputBase.getFileSystem() instanceof UnixFileSystem)
        || outputBase.getFileSystem() != sandboxBase.getFileSystem()
        || outputBase.getFileSystem() != physicalSource.getFileSystem()
        || !physicalDirectory(outputBase)
        || !physicalDirectory(sandboxBase)
        || !physicalDirectory(physicalSource.getParentDirectory())
        || physicalSource.startsWith(sandboxBase)
        || !physicalSource.isFile(Symlinks.NOFOLLOW)
        || !physicalSource.equals(physicalSource.resolveSymbolicLinks())
        || !physicalSource.isExecutable()
        || !Files.getFileStore(outputBase.getPathFile().toPath()).type().equalsIgnoreCase("apfs")
        || !Files.getFileStore(physicalSource.getPathFile().toPath())
            .type().equalsIgnoreCase("apfs")) {
      throw new IOException("Executable cache requires physical output, sandbox, and APFS source paths");
    }
    Path parent = outputBase.getChild(CACHE_DIR);
    if (parent.startsWith(sandboxBase) || sandboxBase.startsWith(parent)
        || physicalSource.startsWith(parent)) {
      throw new IOException("Executable cache parent must be outside sandbox and source paths");
    }
    Stamp sourceBefore = stamp(physicalSource);
    String name = HexFormat.of().formatHex(expectedSha256);
    CacheState state = caches.get(outputBase);
    CachedExecutable saved = state == null ? null : state.files.get(name);
    boolean sourceProven = saved != null && physicalSource.equals(saved.verifiedSource())
        && sourceBefore.equals(saved.sourceStamp());
    if (sourceBefore.nlink() != 1
        || (!sourceProven && !Arrays.equals(digest(physicalSource), expectedSha256))
        || !sourceBefore.equals(stamp(physicalSource))) {
      throw new IOException("Executable source does not match trusted digest or identity");
    }

    Path root;
    if (state == null) {
      // The fixed parent is only a namespace; never reuse an unknown executable subtree.
      Stamp baseBeforeCreation = stamp(outputBase);
      if ((baseBeforeCreation.mode() & 0022) != 0) {
        throw new IOException("Executable cache output base is writable by another user");
      }
      try {
        // Pin and verify the entire path once; later stages recheck the owned cache inodes.
        checkProtectedAncestors(
            outputBase.getPathString(), baseBeforeCreation.dev(), baseBeforeCreation.ino());
      } catch (NativePosixFilesException e) {
        throw new IOException("Executable cache output base has an unsafe ancestor: " + outputBase, e);
      }
      requireNoAcl(outputBase, baseBeforeCreation);
      boolean createdParent = false;
      try {
        Files.createDirectory(parent.getPathFile().toPath());
        createdParent = true;
      } catch (FileAlreadyExistsException e) {
        // A previous server may have left the protected parent behind.
      }
      if (createdParent) {
        Files.setAttribute(
            parent.getPathFile().toPath(), "unix:mode", 0700, LinkOption.NOFOLLOW_LINKS);
      }
      Stamp parentBefore = stamp(parent);
      Stamp baseBefore = stamp(outputBase);
      if (!physicalDirectory(parent) || parentBefore.dev() != baseBefore.dev()
          || !sameAncestorDirectory(baseBeforeCreation, baseBefore)
          || (parentBefore.mode() & 0777) != 0700
          || !sameOwner(outputBase, parent)) {
        throw new IOException("Executable cache parent is not a private physical APFS directory");
      }
      requireNoAcl(outputBase, baseBefore);
      requireNoAcl(parent, parentBefore);
      root = parent.getChild(UUID.randomUUID().toString());
      Files.createDirectory(root.getPathFile().toPath());
      Files.setAttribute(root.getPathFile().toPath(), "unix:mode", 0700, LinkOption.NOFOLLOW_LINKS);
      Stamp parentAfter = stamp(parent);
      Stamp rootStamp = stamp(root);
      if (!physicalDirectory(parent) || !physicalDirectory(root)
          || !sameDirectoryWithNewEntry(parentBefore, parentAfter)
          || rootStamp.dev() != parentAfter.dev()
          || (rootStamp.mode() & 0777) != 0700
          || !sameOwner(parent, root)) {
        throw new IOException("Executable cache namespace changed during creation");
      }
      requireNoAcl(root, rootStamp);
      state = new CacheState(stamp(outputBase), parentAfter, root, rootStamp);
      caches.put(outputBase, state);
    } else {
      root = state.rootPath;
    }
    if (!physicalDirectory(outputBase) || !physicalDirectory(sandboxBase)
        || !physicalDirectory(parent) || !physicalDirectory(root)
        || !root.getParentDirectory().equals(parent)
        || !sameAncestorDirectory(state.base, stamp(outputBase))
        || (state.base.mode() & 0022) != 0
        || !state.parent.equals(stamp(parent))
        || !state.root.equals(stamp(root))
        || (state.root.mode() & 0777) != 0700) {
      throw new IOException("Executable cache root changed");
    }
    requireNoAcl(outputBase, state.base);
    requireNoAcl(parent, state.parent);
    requireNoAcl(root, state.root);

    Path result = root.getChild(name);
    if (saved != null) {
      if (!saved.published().equals(stamp(result)) || !validExecutable(result)
          || !saved.published().equals(stamp(result))
          || !sourceBefore.equals(stamp(physicalSource))
          || !sameAncestorDirectory(state.base, stamp(outputBase))
          || !state.parent.equals(stamp(parent))
          || !state.root.equals(stamp(root))) {
        throw new IOException("Previously published executable cache entry changed");
      }
      requireNoAcl(outputBase, state.base);
      requireNoAcl(result, saved.published());
      if (!sourceProven) {
        state.files.put(name, new CachedExecutable(saved.published(), physicalSource, sourceBefore));
      }
      return result;
    }
    String stageName = ".staging-" + UUID.randomUUID();
    Path staged = root.getChild(stageName);
    boolean cloningStarted = false;
    boolean publishedSuccessfully = false;
    try {
      if (result.exists(Symlinks.NOFOLLOW)) {
        throw new IOException("Unowned executable cache entry already exists");
      }
      cloningStarted = true;
      DarwinCloneWorkerInputs.cloneDeclaredPhysicalFile(physicalSource, root, stageName);
      if (failAfterCloneForTesting) {
        failAfterCloneForTesting = false;
        throw new IOException("Injected executable cache publication failure");
      }
      if (!sourceBefore.equals(stamp(physicalSource))) {
        throw new IOException("Executable source changed during cloning");
      }
      if (!staged.isFile(Symlinks.NOFOLLOW)) {
        throw new IOException("Native clone did not produce a regular staged executable");
      }
      Files.setAttribute(staged.getPathFile().toPath(), "unix:mode", 0555,
          LinkOption.NOFOLLOW_LINKS);
      Stamp prepared = stamp(staged);
      requireNoAcl(staged, prepared);
      if (!validExecutable(staged) || !Arrays.equals(digest(staged), expectedSha256)
          || !prepared.equals(stamp(staged)) || !sourceBefore.equals(stamp(physicalSource))) {
        throw new IOException("Staged executable does not match trusted source");
      }
      if (substituteStagedInodeForTesting) {
        substituteStagedInodeForTesting = false;
        Path displaced = root.getChild(stageName + "-displaced");
        Files.move(staged.getPathFile().toPath(), displaced.getPathFile().toPath());
        Files.copy(displaced.getPathFile().toPath(), staged.getPathFile().toPath());
        Files.setAttribute(staged.getPathFile().toPath(), "unix:mode", 0555,
            LinkOption.NOFOLLOW_LINKS);
        Files.delete(displaced.getPathFile().toPath());
      }
      // createLink fails if the digest name already exists; unlike rename, it cannot replace it.
      Files.createLink(result.getPathFile().toPath(), staged.getPathFile().toPath());
      Files.delete(staged.getPathFile().toPath());
      Stamp published = stamp(result);
      boolean valid = validExecutable(result);
      Stamp publishedAfterRead = stamp(result);
      Stamp sourceAfterRead = stamp(physicalSource);
      Stamp baseAfterRead = stamp(outputBase);
      Stamp parentAfterRead = stamp(parent);
      Stamp rootAfterRead = stamp(root);
      if (!physicalDirectory(parent) || !physicalDirectory(root)
          || !valid
          || published.dev() != prepared.dev() || published.ino() != prepared.ino()
          || published.size() != prepared.size() || published.mode() != prepared.mode()
          || !published.equals(publishedAfterRead)
          || !sourceBefore.equals(sourceAfterRead)
          || !sameAncestorDirectory(state.base, baseAfterRead)
          || !state.parent.equals(parentAfterRead)
          || !sameDirectoryWithNewEntry(state.root, rootAfterRead)) {
        throw new IOException(
            "Published executable cache entry changed: valid=" + valid
                + ", entry=" + published + " -> " + publishedAfterRead
                + ", source=" + sourceBefore + " -> " + sourceAfterRead
                + ", base=" + state.base + " -> " + baseAfterRead
                + ", parent=" + state.parent + " -> " + parentAfterRead
                + ", root=" + state.root + " -> " + rootAfterRead);
      }
      requireNoAcl(outputBase, state.base);
      requireNoAcl(result, published);
      state.root = rootAfterRead;
      state.files.put(name, new CachedExecutable(published, physicalSource, sourceBefore));
      publishedSuccessfully = true;
      return result;
    } finally {
      if (!publishedSuccessfully) {
        // Staging may have changed the root stamp, and a published name may be untrusted.
        // Retire the whole namespace even if staging cleanup fails.
        caches.remove(outputBase);
        if (cloningStarted) {
          try {
            Files.deleteIfExists(staged.getPathFile().toPath());
          } catch (IOException ignored) {
            // A fresh namespace on the next call never adopts this staging leaf.
          }
        }
      }
    }
  }

  private static boolean physicalDirectory(Path path) throws IOException {
    return path.asFragment().isAbsolute() && path.isDirectory(Symlinks.NOFOLLOW)
        && path.equals(path.resolveSymbolicLinks());
  }

  private static void requireNoAcl(Path path, Stamp expected) throws IOException {
    try {
      checkNoAcl(path.getPathString(), expected.dev(), expected.ino());
    } catch (NativePosixFilesException e) {
      throw new IOException("Executable cache path has an ACL or changed: " + path, e);
    }
  }

  private static boolean sameAncestorDirectory(Stamp expected, Stamp actual) {
    // Bazel itself may add and remove unrelated output-base children between actions.
    return expected.dev() == actual.dev() && expected.ino() == actual.ino()
        && expected.mode() == actual.mode();
  }

  private static boolean sameDirectoryWithNewEntry(Stamp expected, Stamp actual) {
    // APFS includes directory entries in nlink; adding one name increases it by exactly one.
    return expected.dev() == actual.dev() && expected.ino() == actual.ino()
        && expected.mode() == actual.mode() && actual.nlink() == expected.nlink() + 1;
  }

  private static boolean sameOwner(Path first, Path second) throws IOException {
    return Files.getAttribute(first.getPathFile().toPath(), "unix:uid", LinkOption.NOFOLLOW_LINKS)
        .equals(
            Files.getAttribute(
                second.getPathFile().toPath(), "unix:uid", LinkOption.NOFOLLOW_LINKS));
  }

  private static boolean validExecutable(Path path) throws IOException {
    return path.isFile(Symlinks.NOFOLLOW) && path.isExecutable()
        && (stamp(path).mode() & 0777) == 0555 && stamp(path).nlink() == 1;
  }

  private static Stamp stamp(Path path) throws IOException {
    java.nio.file.Path nio = path.getPathFile().toPath();
    Map<String, Object> attributes = Files.readAttributes(
        nio, "unix:dev,ino,mode,size,ctime,nlink", LinkOption.NOFOLLOW_LINKS);
    return new Stamp(
        ((Number) attributes.get("dev")).longValue(),
        ((Number) attributes.get("ino")).longValue(),
        ((Number) attributes.get("mode")).longValue(),
        ((Number) attributes.get("size")).longValue(),
        ((FileTime) attributes.get("ctime")).to(TimeUnit.NANOSECONDS),
        ((Number) attributes.get("nlink")).longValue());
  }

  private static byte[] digest(Path path) throws IOException {
    digestCalls++;
    MessageDigest hash;
    try {
      hash = MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
    try (InputStream input = Files.newInputStream(
        path.getPathFile().toPath(), LinkOption.NOFOLLOW_LINKS)) {
      byte[] bytes = new byte[65536];
      for (int length; (length = input.read(bytes)) != -1; ) {
        hash.update(bytes, 0, length);
      }
    }
    return hash.digest();
  }

  static synchronized long digestCallsForTesting() {
    return digestCalls;
  }

  static synchronized void forgetCacheForTesting(Path outputBase) {
    caches.remove(outputBase);
  }

  static synchronized void setFailAfterCloneForTesting(boolean fail) {
    failAfterCloneForTesting = fail;
  }

  static synchronized void setSubstituteStagedInodeForTesting(boolean substitute) {
    substituteStagedInodeForTesting = substitute;
  }
}
