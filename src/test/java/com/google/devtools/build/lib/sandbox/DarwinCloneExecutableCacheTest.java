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

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.UUID;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** File-system proof tests only: no action is routed to the cache. */
@RunWith(JUnit4.class)
public final class DarwinCloneExecutableCacheTest {
  private Path base;
  private Path sandboxBase;
  private Path source;
  private byte[] expected;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path parent = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-executable-cache-").toString())
        .resolveSymbolicLinks();
    base = parent.getChild("base");
    base.createDirectory();
    sandboxBase = parent.getChild("sandboxes");
    sandboxBase.createDirectory();
    source = parent.getChild("node");
    Files.writeString(source.getPathFile().toPath(), "sample executable", UTF_8);
    Files.setPosixFilePermissions(
        source.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    expected = MessageDigest.getInstance("SHA-256").digest("sample executable".getBytes(UTF_8));
  }

  private Path stage(Path physicalSource, byte[] digest) throws IOException {
    return DarwinCloneExecutableCache.stage(base, sandboxBase, physicalSource, digest);
  }

  private static void chmod(String... arguments) throws Exception {
    Process process = new ProcessBuilder(arguments).start();
    String error = new String(process.getErrorStream().readAllBytes(), UTF_8);
    assertThat(process.waitFor()).isEqualTo(0);
    assertThat(error).isEmpty();
  }

  @Test
  public void stagesExactDigestOnceWithoutHardlinkingSource() throws Exception {
    Path cached = stage(source, expected);
    assertThat(cached.getParentDirectory().getParentDirectory())
        .isEqualTo(base.getChild(DarwinCloneExecutableCache.CACHE_DIR));
    UUID.fromString(cached.getParentDirectory().getBaseName());
    assertThat(cached.getBaseName()).isEqualTo(HexFormat.of().formatHex(expected));
    assertThat(Files.getPosixFilePermissions(cached.getParentDirectory().getPathFile().toPath()))
        .isEqualTo(PosixFilePermissions.fromString("rwx------"));
    assertThat(Files.getPosixFilePermissions(
        cached.getParentDirectory().getParentDirectory().getPathFile().toPath()))
        .isEqualTo(PosixFilePermissions.fromString("rwx------"));
    assertThat(Files.readString(cached.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(cached.isExecutable()).isTrue();
    assertThat(((Number) Files.getAttribute(cached.getPathFile().toPath(), "unix:nlink",
        LinkOption.NOFOLLOW_LINKS)).longValue()).isEqualTo(1L);
    assertThat(Files.getAttribute(source.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(cached.getPathFile().toPath(), "unix:ino"));
    assertThat(cached.getParentDirectory().getDirectoryEntries()).containsExactly(cached);
    assertThat(stage(source, expected)).isEqualTo(cached);
    assertThat(cached.getParentDirectory().getDirectoryEntries()).containsExactly(cached);
  }

  @Test
  public void unchangedSourceAndCacheRequireNoMoreContentReads() throws Exception {
    long before = DarwinCloneExecutableCache.digestCallsForTesting();
    Path cached = stage(source, expected);
    long afterPublication = DarwinCloneExecutableCache.digestCallsForTesting();
    assertThat(afterPublication).isEqualTo(before + 2);

    assertThat(stage(source, expected.clone())).isEqualTo(cached);
    assertThat(stage(source, expected)).isEqualTo(cached);
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(afterPublication);
  }

  @Test
  public void anotherSourceWithSameDigestIsVerifiedOnceBeforeReuse() throws Exception {
    Path cached = stage(source, expected);
    Path other = source.getParentDirectory().getChild("other-node");
    Files.copy(source.getPathFile().toPath(), other.getPathFile().toPath());
    Files.setPosixFilePermissions(
        other.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    long afterFirst = DarwinCloneExecutableCache.digestCallsForTesting();

    assertThat(stage(other, expected)).isEqualTo(cached);
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(afterFirst + 1);
    assertThat(stage(other, expected)).isEqualTo(cached);
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(afterFirst + 1);
  }

  @Test
  public void changedSourceStampRehashesEvenWhenContentMatches() throws Exception {
    Path cached = stage(source, expected);
    Path old = source.getParentDirectory().getChild("old-node");
    Files.move(source.getPathFile().toPath(), old.getPathFile().toPath());
    Files.copy(old.getPathFile().toPath(), source.getPathFile().toPath());
    Files.setPosixFilePermissions(
        source.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    long before = DarwinCloneExecutableCache.digestCallsForTesting();

    assertThat(stage(source, expected)).isEqualTo(cached);
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(before + 1);
    assertThat(stage(source, expected)).isEqualTo(cached);
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(before + 1);
  }

  @Test
  public void changedSourceContentFailsWithoutUpdatingItsProof() throws Exception {
    Path cached = stage(source, expected);
    Files.setPosixFilePermissions(
        source.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));
    Files.writeString(source.getPathFile().toPath(), "sample executablE", UTF_8);
    Files.setPosixFilePermissions(
        source.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    long before = DarwinCloneExecutableCache.digestCallsForTesting();

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(before + 1);
    assertThat(Files.readString(cached.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
  }

  @Test
  public void rootMutationWithRestoredLinkCountFailsClosed() throws Exception {
    Path root = stage(source, expected).getParentDirectory();
    Path extra = root.getChild("extra");
    Files.writeString(extra.getPathFile().toPath(), "extra", UTF_8);
    extra.delete();

    assertThrows(IOException.class, () -> stage(source, expected));
  }

  @Test
  public void preexistingSecureParentDoesNotAdoptOldExecutables() throws Exception {
    Path parent = base.getChild(DarwinCloneExecutableCache.CACHE_DIR);
    parent.createDirectory();
    Files.setPosixFilePermissions(
        parent.getPathFile().toPath(), PosixFilePermissions.fromString("rwx------"));
    Path oldNamespace = parent.getChild("old-server");
    oldNamespace.createDirectory();
    Path stale = oldNamespace.getChild(HexFormat.of().formatHex(expected));
    Files.writeString(stale.getPathFile().toPath(), "untrusted", UTF_8);

    Path cached = stage(source, expected);
    assertThat(cached.getParentDirectory()).isNotEqualTo(oldNamespace);
    assertThat(parent.getDirectoryEntries()).containsExactly(oldNamespace, cached.getParentDirectory());
    assertThat(Files.readString(cached.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(Files.readString(stale.getPathFile().toPath(), UTF_8)).isEqualTo("untrusted");
  }

  @Test
  public void newServerRetainsOldNamespaceForInFlightActions() throws Exception {
    Path original = stage(source, expected);
    Path oldRoot = original.getParentDirectory();
    Object originalInode = Files.getAttribute(original.getPathFile().toPath(), "unix:ino");
    DarwinCloneExecutableCache.forgetCacheForTesting(base);

    Path cached = stage(source, expected);
    assertThat(cached.getParentDirectory()).isNotEqualTo(oldRoot);
    assertThat(cached.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(original.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(oldRoot.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(Files.getAttribute(original.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(originalInode);
    assertThat(Files.readString(original.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(original.isExecutable()).isTrue();
    assertThat(stage(source, expected)).isEqualTo(cached);
  }

  @Test
  public void failedDigestRetainsOldNamespace() throws Exception {
    Path original = stage(source, expected);
    Path oldRoot = original.getParentDirectory();
    DarwinCloneExecutableCache.forgetCacheForTesting(base);
    byte[] wrong = expected.clone();
    wrong[0] ^= 1;

    assertThrows(IOException.class, () -> stage(source, wrong));
    assertThat(original.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(stage(source, expected).getParentDirectory()).isNotEqualTo(oldRoot);
    assertThat(oldRoot.exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void suspiciousOldNamespacesAreNotAdoptedOrDeleted() throws Exception {
    Path original = stage(source, expected);
    Path oldRoot = original.getParentDirectory();
    Path unexpected = oldRoot.getChild("unexpected");
    Files.writeString(unexpected.getPathFile().toPath(), "keep", UTF_8);
    DarwinCloneExecutableCache.forgetCacheForTesting(base);

    Path cached = stage(source, expected);
    assertThat(cached.getParentDirectory()).isNotEqualTo(oldRoot);
    assertThat(Files.readString(original.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(Files.readString(unexpected.getPathFile().toPath(), UTF_8)).isEqualTo("keep");
  }

  @Test
  public void newServerNamespaceDoesNotAdoptTamperedOldLeaf() throws Exception {
    Path original = stage(source, expected);
    DarwinCloneExecutableCache.forgetCacheForTesting(base);
    Files.setPosixFilePermissions(
        original.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));
    Files.writeString(original.getPathFile().toPath(), "tampered", UTF_8);

    Path cached = stage(source, expected);
    assertThat(cached.getParentDirectory()).isNotEqualTo(original.getParentDirectory());
    assertThat(cached.getParentDirectory().getParentDirectory())
        .isEqualTo(original.getParentDirectory().getParentDirectory());
    assertThat(Files.readString(cached.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(Files.readString(original.getPathFile().toPath(), UTF_8)).isEqualTo("tampered");
  }

  @Test
  public void rejectsPreexistingSymlinkParentAndCacheInsideSandboxBase() throws Exception {
    Path redirect = base.getChild("redirect");
    redirect.createDirectory();
    base.getChild(DarwinCloneExecutableCache.CACHE_DIR)
        .createSymbolicLink(redirect.asFragment());
    assertThrows(IOException.class, () -> stage(source, expected));

    assertThrows(
        IOException.class,
        () -> DarwinCloneExecutableCache.stage(base, base, source, expected));
  }

  @Test
  public void supportsSourceUnderOutputBaseButRejectsSandboxUnderCacheParent() throws Exception {
    Path tool = base.getChild("tool");
    Files.copy(source.getPathFile().toPath(), tool.getPathFile().toPath());
    Files.setPosixFilePermissions(
        tool.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    Path cached = stage(tool, expected);
    assertThat(cached.getParentDirectory().getParentDirectory())
        .isEqualTo(base.getChild(DarwinCloneExecutableCache.CACHE_DIR));

    Path unsafeSandboxBase = base.getChild(DarwinCloneExecutableCache.CACHE_DIR).getChild("action");
    unsafeSandboxBase.createDirectory();
    assertThrows(
        IOException.class,
        () -> DarwinCloneExecutableCache.stage(base, unsafeSandboxBase, tool, expected));
  }

  @Test
  public void stagesMultipleExecutablesAndRetainsRootLinkCountProof() throws Exception {
    Path first = stage(source, expected);
    Path root = first.getParentDirectory();
    long linksAfterFirst =
        ((Number)
                Files.getAttribute(
                    root.getPathFile().toPath(), "unix:nlink", LinkOption.NOFOLLOW_LINKS))
            .longValue();
    Path secondSource = source.getParentDirectory().getChild("second-node");
    Files.writeString(secondSource.getPathFile().toPath(), "second executable", UTF_8);
    Files.setPosixFilePermissions(
        secondSource.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    byte[] secondDigest =
        MessageDigest.getInstance("SHA-256").digest("second executable".getBytes(UTF_8));

    Path second = stage(secondSource, secondDigest);
    assertThat(second).isNotEqualTo(first);
    assertThat(root.getDirectoryEntries()).containsExactly(first, second);
    assertThat(
            ((Number)
                    Files.getAttribute(
                        root.getPathFile().toPath(), "unix:nlink", LinkOption.NOFOLLOW_LINKS))
                .longValue())
        .isEqualTo(linksAfterFirst + 1);
    assertThat(stage(source, expected)).isEqualTo(first);
    assertThat(stage(secondSource, secondDigest)).isEqualTo(second);
  }

  @Test
  public void failedPublicationRetiresNamespaceWithoutAdoptingPreviousLeaves() throws Exception {
    Path first = stage(source, expected);
    Path oldNamespace = first.getParentDirectory();
    Object firstInode = Files.getAttribute(first.getPathFile().toPath(), "unix:ino");
    Path secondSource = source.getParentDirectory().getChild("second-node");
    Files.writeString(secondSource.getPathFile().toPath(), "second executable", UTF_8);
    Files.setPosixFilePermissions(
        secondSource.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    byte[] secondDigest =
        MessageDigest.getInstance("SHA-256").digest("second executable".getBytes(UTF_8));

    DarwinCloneExecutableCache.setFailAfterCloneForTesting(true);
    try {
      assertThat(assertThrows(IOException.class, () -> stage(secondSource, secondDigest)))
          .hasMessageThat()
          .isEqualTo("Injected executable cache publication failure");
    } finally {
      DarwinCloneExecutableCache.setFailAfterCloneForTesting(false);
    }
    assertThat(oldNamespace.getDirectoryEntries()).containsExactly(first);

    Path second = stage(secondSource, secondDigest);
    assertThat(second.getParentDirectory()).isNotEqualTo(oldNamespace);
    assertThat(stage(source, expected).getParentDirectory()).isEqualTo(second.getParentDirectory());
    assertThat(oldNamespace.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(first.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(Files.getAttribute(first.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(firstInode);
    assertThat(Files.readString(first.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
  }

  @Test
  public void substitutedStagedInodeAfterDigestRetiresNamespaceWithoutChangingOldLeaf()
      throws Exception {
    Path first = stage(source, expected);
    Path oldNamespace = first.getParentDirectory();
    Object firstInode = Files.getAttribute(first.getPathFile().toPath(), "unix:ino");
    Path secondSource = source.getParentDirectory().getChild("second-node");
    Files.writeString(secondSource.getPathFile().toPath(), "second executable", UTF_8);
    Files.setPosixFilePermissions(
        secondSource.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));
    byte[] secondDigest =
        MessageDigest.getInstance("SHA-256").digest("second executable".getBytes(UTF_8));

    DarwinCloneExecutableCache.setSubstituteStagedInodeForTesting(true);
    try {
      assertThat(assertThrows(IOException.class, () -> stage(secondSource, secondDigest)))
          .hasMessageThat()
          .contains("Published executable cache entry changed");
    } finally {
      DarwinCloneExecutableCache.setSubstituteStagedInodeForTesting(false);
    }
    assertThat(Files.getAttribute(first.getPathFile().toPath(), "unix:ino"))
        .isEqualTo(firstInode);
    assertThat(Files.readString(first.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
    assertThat(oldNamespace.exists(Symlinks.NOFOLLOW)).isTrue();
    assertThat(first.isExecutable()).isTrue();

    Path second = stage(secondSource, secondDigest);
    assertThat(second.getParentDirectory()).isNotEqualTo(oldNamespace);
    assertThat(stage(source, expected).getParentDirectory()).isEqualTo(second.getParentDirectory());
    assertThat(first.exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void refusesUnexpectedRootEntryAfterPublication() throws Exception {
    Path first = stage(source, expected);
    Files.writeString(
        first.getParentDirectory().getChild("unowned").getPathFile().toPath(), "unowned", UTF_8);

    assertThrows(IOException.class, () -> stage(source, expected));
  }

  @Test
  public void refusesBadDigestWithoutCreatingCache() throws Exception {
    byte[] wrong = expected.clone();
    wrong[0] ^= 1;
    assertThrows(IOException.class, () -> stage(source, wrong));
    assertThat(base.getChild(DarwinCloneExecutableCache.CACHE_DIR).exists(Symlinks.NOFOLLOW))
        .isFalse();
  }

  @Test
  public void refusesSourceLinksAndNonExecutable() throws Exception {
    Path leafAlias = source.getParentDirectory().getChild("node-alias");
    leafAlias.createSymbolicLink(source.asFragment());
    assertThrows(IOException.class, () -> stage(leafAlias, expected));

    Path dirAlias = source.getParentDirectory().getChild("directory-alias");
    dirAlias.createSymbolicLink(source.getParentDirectory().asFragment());
    assertThrows(IOException.class, () -> stage(dirAlias.getChild(source.getBaseName()), expected));

    Files.setPosixFilePermissions(
        source.getPathFile().toPath(), PosixFilePermissions.fromString("rw-------"));
    assertThrows(IOException.class, () -> stage(source, expected));
  }

  @Test
  public void refusesHardlinkedSourceAndInsecureParent() throws Exception {
    Path alias = source.getParentDirectory().getChild("hardlink");
    Files.createLink(alias.getPathFile().toPath(), source.getPathFile().toPath());
    assertThrows(IOException.class, () -> stage(source, expected));
    alias.delete();

    base.getChild(DarwinCloneExecutableCache.CACHE_DIR).createDirectory();
    Files.setPosixFilePermissions(
        base.getChild(DarwinCloneExecutableCache.CACHE_DIR).getPathFile().toPath(),
        PosixFilePermissions.fromString("rwxrwxrwx"));
    assertThrows(IOException.class, () -> stage(source, expected));
  }

  @Test
  public void refusesAclBearingParentEvenWithPrivateMode() throws Exception {
    Path parent = base.getChild(DarwinCloneExecutableCache.CACHE_DIR);
    parent.createDirectory();
    Files.setPosixFilePermissions(
        parent.getPathFile().toPath(), PosixFilePermissions.fromString("rwx------"));
    chmod("/bin/chmod", "+a", "everyone allow read", parent.getPathString());

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(parent.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void sourceAclIsNotClonedIntoPublishedExecutable() throws Exception {
    chmod("/bin/chmod", "+a", "everyone allow read", source.getPathString());
    Process sourceListing = new ProcessBuilder("/bin/ls", "-lde", source.getPathString()).start();
    String sourceAcl = new String(sourceListing.getInputStream().readAllBytes(), UTF_8);
    assertThat(sourceListing.waitFor()).isEqualTo(0);
    assertThat(sourceAcl).contains(" 0: ");

    Path cached = stage(source, expected);
    Process cachedListing = new ProcessBuilder("/bin/ls", "-lde", cached.getPathString()).start();
    String cachedAcl = new String(cachedListing.getInputStream().readAllBytes(), UTF_8);
    assertThat(cachedListing.waitFor()).isEqualTo(0);
    assertThat(cachedAcl).doesNotContain(" 0: ");
  }

  @Test
  public void refusesAclInheritedFromOutputBase() throws Exception {
    chmod(
        "/bin/chmod",
        "+a",
        "everyone allow read,readattr,readextattr,readsecurity,file_inherit,directory_inherit",
        base.getPathString());
    Path parent = base.getChild(DarwinCloneExecutableCache.CACHE_DIR);
    parent.createDirectory();
    Files.setPosixFilePermissions(
        parent.getPathFile().toPath(), PosixFilePermissions.fromString("rwx------"));
    chmod("/bin/chmod", "-N", base.getPathString());
    Process ls = new ProcessBuilder("/bin/ls", "-lde", parent.getPathString()).start();
    String listing = new String(ls.getInputStream().readAllBytes(), UTF_8);
    assertThat(ls.waitFor()).isEqualTo(0);
    assertThat(listing).contains(" 0: ");

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(parent.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void refusesOutputBaseAclGrantingReplacementRightsBeforeCreatingCache() throws Exception {
    chmod(
        "/bin/chmod",
        "+a",
        "everyone allow add_file,add_subdirectory,delete_child",
        base.getPathString());

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(base.getChild(DarwinCloneExecutableCache.CACHE_DIR).exists(Symlinks.NOFOLLOW))
        .isFalse();
  }

  @Test
  public void refusesOutputBaseAclAddedAfterPublication() throws Exception {
    Path cached = stage(source, expected);
    long before = DarwinCloneExecutableCache.digestCallsForTesting();
    chmod(
        "/bin/chmod",
        "+a",
        "everyone allow add_file,add_subdirectory,delete_child",
        base.getPathString());

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(DarwinCloneExecutableCache.digestCallsForTesting()).isEqualTo(before);
    assertThat(Files.readString(cached.getPathFile().toPath(), UTF_8))
        .isEqualTo("sample executable");
  }

  @Test
  public void refusesGroupWritableOutputBaseBeforeCreatingCache() throws Exception {
    Files.setPosixFilePermissions(
        base.getPathFile().toPath(), PosixFilePermissions.fromString("rwxrwxr-x"));

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(base.getChild(DarwinCloneExecutableCache.CACHE_DIR).exists(Symlinks.NOFOLLOW))
        .isFalse();
  }

  @Test
  public void ancestorOwnershipAndStickyModeRequireRootOrCurrentUser() {
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(0, 501, 01777))
        .isTrue();
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(501, 501, 0700))
        .isTrue();
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(502, 501, 0555))
        .isFalse();
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(501, 501, 01777))
        .isFalse();
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(0, 501, 0777))
        .isFalse();
    assertThat(DarwinCloneExecutableCache.protectedAncestorModeForTesting(501, 501, 0775))
        .isFalse();
  }

  @Test
  public void rootOwnedStickyTmpAncestorAllowsCache() throws Exception {
    java.nio.file.Path tmp = java.nio.file.Path.of("/private/tmp");
    assumeTrue(((Number) Files.getAttribute(tmp, "unix:uid")).longValue() == 0);
    assumeTrue((((Number) Files.getAttribute(tmp, "unix:mode")).longValue() & 01000) != 0);
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    java.nio.file.Path temporary = Files.createTempDirectory(tmp, "clone-cache-sticky-");
    Path root = base.getFileSystem().getPath(temporary.toString()).resolveSymbolicLinks();
    try {
      Path outputBase = root.getChild("base");
      outputBase.createDirectory();
      Path sandboxes = root.getChild("sandboxes");
      sandboxes.createDirectory();
      assumeTrue(Files.getAttribute(source.getPathFile().toPath(), "unix:dev")
          .equals(Files.getAttribute(temporary, "unix:dev")));
      assertThat(DarwinCloneExecutableCache.stage(outputBase, sandboxes, source, expected)
          .isExecutable()).isTrue();
    } finally {
      root.deleteTree();
    }
  }

  @Test
  public void refusesWritableAncestorBeforeCreatingCache() throws Exception {
    Path ancestor = base.getParentDirectory();
    Files.setPosixFilePermissions(
        ancestor.getPathFile().toPath(), PosixFilePermissions.fromString("rwxrwxr-x"));

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(base.getChild(DarwinCloneExecutableCache.CACHE_DIR).exists(Symlinks.NOFOLLOW))
        .isFalse();
  }

  @Test
  public void denyOnlyAncestorAclDoesNotBlockCache() throws Exception {
    Path ancestor = base.getParentDirectory();
    chmod("/bin/chmod", "+a", "everyone deny delete", ancestor.getPathString());

    assertThat(stage(source, expected).isExecutable()).isTrue();
  }

  @Test
  public void standardHomeDenyDeleteAclIsSafeForCacheAncestor() throws Exception {
    java.nio.file.Path homeDirectory = java.nio.file.Path.of(System.getProperty("user.home"));
    Path home = base.getFileSystem().getPath(homeDirectory.toString()).resolveSymbolicLinks();
    Process listing = new ProcessBuilder("/bin/ls", "-lde", home.getPathString()).start();
    String acl = new String(listing.getInputStream().readAllBytes(), UTF_8);
    assumeTrue(listing.waitFor() == 0 && acl.contains("deny delete"));
    assertThat(DarwinCloneExecutableCache.protectedAncestorAclForTesting(home.getPathString()))
        .isTrue();
  }

  @Test
  public void ancestorAclGrantingRenameIsRejectedBeforeCreatingCache() throws Exception {
    Path ancestor = base.getParentDirectory();
    chmod("/bin/chmod", "+a", "everyone allow add_subdirectory,delete_child",
        ancestor.getPathString());

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(base.getChild(DarwinCloneExecutableCache.CACHE_DIR).exists(Symlinks.NOFOLLOW))
        .isFalse();
  }

  @Test
  public void refusesAclAddedToPublishedExecutable() throws Exception {
    Path cached = stage(source, expected);
    chmod("/bin/chmod", "+a", "everyone allow read", cached.getPathString());

    assertThrows(IOException.class, () -> stage(source, expected));
  }

  @Test
  public void refusesModifiedCacheWithoutReplacingItsInode() throws Exception {
    Path cached = stage(source, expected);
    Object ino = Files.getAttribute(cached.getPathFile().toPath(), "unix:ino");
    Files.setPosixFilePermissions(
        cached.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));
    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(Files.getAttribute(cached.getPathFile().toPath(), "unix:ino")).isEqualTo(ino);
  }

  @Test
  public void refusesReplacedCacheLeafEvenIfContentAndModeMatch() throws Exception {
    Path cached = stage(source, expected);
    Path original = base.getChild("old-cached-inode");
    Files.move(cached.getPathFile().toPath(), original.getPathFile().toPath());
    Files.copy(original.getPathFile().toPath(), cached.getPathFile().toPath());
    Files.setPosixFilePermissions(
        cached.getPathFile().toPath(), PosixFilePermissions.fromString("r-xr-xr-x"));

    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(Files.getAttribute(cached.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(original.getPathFile().toPath(), "unix:ino"));
  }

  @Test
  public void refusesHardlinkedCachedExecutable() throws Exception {
    Path cached = stage(source, expected);
    Path alias = base.getChild("alias");
    Files.createLink(alias.getPathFile().toPath(), cached.getPathFile().toPath());
    assertThrows(IOException.class, () -> stage(source, expected));
    assertThat(((Number) Files.getAttribute(cached.getPathFile().toPath(), "unix:nlink",
        LinkOption.NOFOLLOW_LINKS)).longValue()).isEqualTo(2L);
  }
}
