// Copyright 2026 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.sandbox;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInlineOutputs.PairPublication;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.nio.file.Files;
import java.nio.file.attribute.PosixFilePermissions;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** APFS-only adversarial tests for direct CSS/source-map inline publication. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerInlinePairTest {
  private Path root;
  private Path host;
  private Path worker;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    root = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "inline-pair-").toString())
        .resolveSymbolicLinks();
    host = root.getChild("host");
    worker = root.getChild("worker");
    host.createDirectory();
    worker.createDirectory();
  }

  private static PathFragment fragment(String name) {
    return PathFragment.create(name);
  }

  private static SandboxOutputs files(String... names) {
    ImmutableMap.Builder<PathFragment, PathFragment> declared = ImmutableMap.builder();
    for (String name : names) {
      declared.put(fragment(name), fragment(name));
    }
    return SandboxOutputs.create(declared.buildOrThrow(), ImmutableMap.of());
  }

  private PairPublication publish(String path, String css, String map) throws Exception {
    return DarwinCloneWorkerInlineOutputs.tryPublishPair(
        true, worker, host, files(path, path + ".map"), fragment(path),
        css.getBytes(UTF_8), map.getBytes(UTF_8));
  }

  private static void write(Path path, String contents) throws Exception {
    FileSystemUtils.writeContent(path, contents.getBytes(UTF_8));
  }

  private static String read(Path path) throws Exception {
    return Files.readString(path.getPathFile().toPath(), UTF_8);
  }

  private static void chmod(String... arguments) throws Exception {
    Process process = new ProcessBuilder(arguments).start();
    String error = new String(process.getErrorStream().readAllBytes(), UTF_8);
    assertThat(process.waitFor()).isEqualTo(0);
    assertThat(error).isEmpty();
  }

  private java.nio.file.Path stage(Path parent) throws Exception {
    try (var entries = Files.list(parent.getPathFile().toPath())) {
      return entries.filter(p -> p.getFileName().toString().startsWith(".bazel-inline-output-"))
          .findFirst().orElseThrow();
    }
  }

  @Test
  public void twoExistingOutputsRollBackTogetherAndDispose() throws Exception {
    Path css = host.getChild("main.css");
    Path map = host.getChild("main.css.map");
    write(css, "old css");
    write(map, "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    assertThat(read(css)).isEqualTo("new css");
    assertThat(read(map)).isEqualTo("new map");
    assertThat(Files.readString(stage(host).resolve("output"))).isEqualTo("old css");
    assertThat(Files.readString(stage(host).resolve("output.map"))).isEqualTo("old map");
    publication.rollback();
    assertThat(read(css)).isEqualTo("old css");
    assertThat(read(map)).isEqualTo("old map");
    publication.discardRolledBack();
    assertThrows(java.io.IOException.class, publication::commit);
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(2);
    }
  }

  @Test
  public void oldModesArePreservedIndependentlyForCssAndMap() throws Exception {
    Path css = host.getChild("main.css");
    Path map = host.getChild("main.css.map");
    write(css, "old css");
    write(map, "old map");
    var cssMode = PosixFilePermissions.fromString("rw-r--r--");
    var mapMode = PosixFilePermissions.fromString("rw-------");
    Files.setPosixFilePermissions(css.getPathFile().toPath(), cssMode);
    Files.setPosixFilePermissions(map.getPathFile().toPath(), mapMode);
    PairPublication publication = publish("main.css", "new css", "new map");
    assertThat(Files.getPosixFilePermissions(css.getPathFile().toPath())).isEqualTo(cssMode);
    assertThat(Files.getPosixFilePermissions(map.getPathFile().toPath())).isEqualTo(mapMode);
    publication.rollback();
    assertThat(Files.getPosixFilePermissions(css.getPathFile().toPath())).isEqualTo(cssMode);
    assertThat(Files.getPosixFilePermissions(map.getPathFile().toPath())).isEqualTo(mapMode);
    publication.discardRolledBack();
  }

  @Test
  public void mixedOldAndAbsentOutputsRollbackToOriginalAbsence() throws Exception {
    Path css = host.getChild("main.css");
    write(css, "old css");
    PairPublication publication = publish("main.css", "new css", "new map");
    publication.rollback();
    assertThat(read(css)).isEqualTo("old css");
    assertThat(host.getChild("main.css.map").exists(Symlinks.NOFOLLOW)).isFalse();
    publication.discardRolledBack();
  }

  @Test
  public void freshPairCommitsAndDiscardsStage() throws Exception {
    PairPublication publication = publish("main.css", "body{}", "{}");
    java.nio.file.Path stage = stage(host);
    publication.commit();
    assertThat(read(host.getChild("main.css"))).isEqualTo("body{}");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("{}");
    assertThat(Files.exists(stage)).isFalse();
    assertThrows(java.io.IOException.class, publication::rollback);
  }

  @Test
  public void entirelyFreshPairRollsBackToTwoAbsentLeaves() throws Exception {
    PairPublication publication = publish("main.css", "new css", "new map");
    publication.rollback();
    assertThat(host.getChild("main.css").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(host.getChild("main.css.map").exists(Symlinks.NOFOLLOW)).isFalse();
    publication.discardRolledBack();
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(0);
    }
  }

  @Test
  public void failedSecondRenameAutomaticallyRestoresBothOldOutputs() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    assertThrows(java.io.IOException.class, () -> DarwinCloneWorkerInlineOutputs
        .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
            fragment("main.css"), "new css".getBytes(UTF_8), "new map".getBytes(UTF_8), 3));
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(2);
    }
  }

  @Test
  public void failedAutomaticRollbackReturnsHandleForExplicitRecovery() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication.RecoveryException failure = assertThrows(
        PairPublication.RecoveryException.class, () -> DarwinCloneWorkerInlineOutputs
            .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
                fragment("main.css"), "new css".getBytes(UTF_8),
                "new map".getBytes(UTF_8), 4));
    assertThat(read(host.getChild("main.css"))).isEqualTo("new css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    PairPublication recovery = failure.publication();
    assertThrows(java.io.IOException.class, recovery::commit);
    recovery.rollback();
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    recovery.discardRolledBack();
  }

  @Test
  public void successfulAutomaticRollbackWithFailedDisposalCanRetryDiscard() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication.RecoveryException failure = assertThrows(
        PairPublication.RecoveryException.class, () -> DarwinCloneWorkerInlineOutputs
            .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
                fragment("main.css"), "new css".getBytes(UTF_8),
                "new map".getBytes(UTF_8), 5));
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    PairPublication recovery = failure.publication();
    assertThrows(java.io.IOException.class, recovery::rollback);
    assertThrows(java.io.IOException.class, recovery::discardRolledBack);
    java.nio.file.Path stage = stage(host);
    Files.delete(stage.resolve("obstruction"));
    recovery.discardRolledBack();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void failedPrepublicationDisposalLeavesOnlyPrivateOrphan() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    assertThrows(java.io.IOException.class, () -> DarwinCloneWorkerInlineOutputs
        .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
            fragment("main.css"), "new css".getBytes(UTF_8),
            "new map".getBytes(UTF_8), 6));
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    java.nio.file.Path orphan = stage(host);
    assertThat(Files.getPosixFilePermissions(orphan))
        .isEqualTo(PosixFilePermissions.fromString("rwx------"));
    try (var entries = Files.list(orphan)) {
      assertThat(entries.map(p -> p.getFileName().toString()).toList())
          .containsExactly("obstruction");
    }
    Files.delete(orphan.resolve("obstruction"));
    Files.delete(orphan);
  }

  @Test
  public void interruptionBeforeFirstRenameLeavesBothOldOutputs() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    try {
      assertThrows(InterruptedException.class, () -> DarwinCloneWorkerInlineOutputs
          .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
              fragment("main.css"), new byte[1], new byte[1], 1));
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted();
    }
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
  }

  @Test
  public void interruptionBetweenRenamesRestoresBothOldOutputs() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    try {
      assertThrows(InterruptedException.class, () -> DarwinCloneWorkerInlineOutputs
          .publishPairWithFaultForTesting(worker, host, files("main.css", "main.css.map"),
              fragment("main.css"), new byte[1], new byte[1], 2));
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted();
    }
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
  }

  @Test
  public void failedCommitCleanupCannotPermitRollbackAndCanBeRetried() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    java.nio.file.Path stage = stage(host);
    java.nio.file.Path obstruction = Files.createFile(stage.resolve("obstruction"));
    assertThrows(PairPublication.CommittedCleanupException.class, publication::commit);
    assertThrows(java.io.IOException.class, publication::rollback);
    assertThat(read(host.getChild("main.css"))).isEqualTo("new css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("new map");
    Files.delete(obstruction);
    publication.commit();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void failedFreshPairCommitCleanupStillForbidsRollback() throws Exception {
    PairPublication publication = publish("main.css", "new css", "new map");
    java.nio.file.Path stage = stage(host);
    java.nio.file.Path obstruction = Files.createFile(stage.resolve("obstruction"));
    assertThrows(PairPublication.CommittedCleanupException.class, publication::commit);
    assertThrows(java.io.IOException.class, publication::rollback);
    Files.delete(obstruction);
    publication.commit();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void failedRollbackDisposalRetriesWithoutTouchingRestoredPair() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    publication.rollback();
    java.nio.file.Path stage = stage(host);
    java.nio.file.Path obstruction = Files.createFile(stage.resolve("obstruction"));
    assertThrows(java.io.IOException.class, publication::discardRolledBack);
    assertThat(Files.exists(stage.resolve("output"))).isFalse();
    assertThat(Files.exists(stage.resolve("output.map"))).isFalse();
    assertThat(read(host.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
    Files.delete(obstruction);
    publication.discardRolledBack();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void mapSymlinkAndParentSymlinkRefusedBeforeEitherOutputChanges() throws Exception {
    Path css = host.getChild("main.css");
    write(css, "old css");
    Path secret = root.getChild("secret");
    write(secret, "secret");
    host.getChild("main.css.map").createSymbolicLink(secret.asFragment());
    assertThrows(java.io.IOException.class, () -> publish("main.css", "new", "map"));
    assertThat(read(css)).isEqualTo("old css");
    assertThat(read(secret)).isEqualTo("secret");
    Path dir = host.getChild("real");
    dir.createDirectory();
    write(dir.getChild("main.css"), "old nested css");
    host.getChild("alias").createSymbolicLink(dir.asFragment());
    assertThrows(java.io.IOException.class, () -> publish("alias/main.css", "new", "map"));
    assertThat(read(dir.getChild("main.css"))).isEqualTo("old nested css");
  }

  @Test
  public void hardlinkedPriorOutputIsRejectedBeforePublishingEitherLeaf() throws Exception {
    Path css = host.getChild("main.css");
    write(css, "old css");
    write(host.getChild("main.css.map"), "old map");
    Files.createLink(host.getChild("alias").getPathFile().toPath(), css.getPathFile().toPath());
    assertThrows(java.io.IOException.class, () -> publish("main.css", "new css", "new map"));
    assertThat(read(css)).isEqualTo("old css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
  }

  @Test
  public void replacedParentCannotRedirectEitherRollbackOrCommit() throws Exception {
    Path dir = host.getChild("nested");
    dir.createDirectory();
    write(dir.getChild("main.css"), "old css");
    write(dir.getChild("main.css.map"), "old map");
    PairPublication publication = publish("nested/main.css", "new css", "new map");
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("main.css"), "secret");
    Path displaced = host.getChild("displaced");
    Files.move(dir.getPathFile().toPath(), displaced.getPathFile().toPath());
    dir.createSymbolicLink(outside.asFragment());
    assertThrows(java.io.IOException.class, publication::rollback);
    assertThrows(java.io.IOException.class, publication::commit);
    assertThat(read(outside.getChild("main.css"))).isEqualTo("secret");
    dir.delete();
    Files.move(displaced.getPathFile().toPath(), dir.getPathFile().toPath());
    publication.rollback();
    assertThat(read(dir.getChild("main.css"))).isEqualTo("old css");
    assertThat(read(dir.getChild("main.css.map"))).isEqualTo("old map");
    publication.discardRolledBack();
  }

  @Test
  public void substitutedMapBackupCannotBeDiscardedOrRolledBack() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    java.nio.file.Path backup = stage(host).resolve("output.map");
    java.nio.file.Path displaced = host.getChild("displaced").getPathFile().toPath();
    Files.move(backup, displaced);
    Path outside = root.getChild("secret");
    write(outside, "secret");
    Files.createSymbolicLink(backup, outside.getPathFile().toPath());
    assertThrows(java.io.IOException.class, publication::rollback);
    assertThrows(java.io.IOException.class, publication::commit);
    assertThat(read(outside)).isEqualTo("secret");
    assertThat(read(host.getChild("main.css"))).isEqualTo("new css");
    Files.delete(backup);
    Files.move(displaced, backup);
    publication.rollback();
    publication.discardRolledBack();
  }

  @Test
  public void changedBackupModeRefusesRollbackAndCommitUntilRestored() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    java.nio.file.Path backup = stage(host).resolve("output.map");
    var original = Files.getPosixFilePermissions(backup);
    Files.setPosixFilePermissions(backup, PosixFilePermissions.fromString("r--------"));
    assertThrows(java.io.IOException.class, publication::rollback);
    assertThrows(java.io.IOException.class, publication::commit);
    assertThat(read(host.getChild("main.css"))).isEqualTo("new css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("new map");
    Files.setPosixFilePermissions(backup, original);
    publication.rollback();
    publication.discardRolledBack();
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
  }

  @Test
  public void addedBackupAclRefusesRollbackAndCommitUntilRemoved() throws Exception {
    write(host.getChild("main.css"), "old css");
    write(host.getChild("main.css.map"), "old map");
    PairPublication publication = publish("main.css", "new css", "new map");
    java.nio.file.Path backup = stage(host).resolve("output.map");
    chmod("/bin/chmod", "+a", "everyone allow read", backup.toString());
    assertThrows(java.io.IOException.class, publication::rollback);
    assertThrows(java.io.IOException.class, publication::commit);
    assertThat(read(host.getChild("main.css"))).isEqualTo("new css");
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("new map");
    chmod("/bin/chmod", "-N", backup.toString());
    publication.rollback();
    publication.discardRolledBack();
    assertThat(read(host.getChild("main.css.map"))).isEqualTo("old map");
  }

  @Test
  public void exactlyOneMiBCombinedIsEligible() throws Exception {
    byte[] css = new byte[1024 * 1024 - 1];
    byte[] map = new byte[] {42};
    PairPublication publication = DarwinCloneWorkerInlineOutputs.tryPublishPair(
        true, worker, host, files("main.css", "main.css.map"), fragment("main.css"), css, map);
    assertThat(host.getChild("main.css").getFileSize()).isEqualTo(css.length);
    assertThat(host.getChild("main.css.map").getFileSize()).isEqualTo(map.length);
    publication.commit();
  }

  @Test
  public void mappedUndeclaredAndAggregateOversizePairsAreIneligible() throws Exception {
    byte[] empty = new byte[0];
    byte[] huge = new byte[1024 * 1024];
    assertThat(DarwinCloneWorkerInlineOutputs.tryPublishPair(
        false, worker, host, files("main.css", "main.css.map"), fragment("main.css"),
        empty, empty)).isNull();
    assertThat(DarwinCloneWorkerInlineOutputs.tryPublishPair(
        true, worker, host, files("main.css", "other"), fragment("main.css"),
        empty, empty)).isNull();
    assertThat(DarwinCloneWorkerInlineOutputs.tryPublishPair(
        true, worker, host, files("main.css", "main.css.map"), fragment("main.css"),
        huge, new byte[1])).isNull();
    SandboxOutputs mapped = SandboxOutputs.create(
        ImmutableMap.of(fragment("main.css"), fragment("elsewhere"),
            fragment("main.css.map"), fragment("main.css.map")), ImmutableMap.of());
    assertThat(DarwinCloneWorkerInlineOutputs.tryPublishPair(
        true, worker, host, mapped, fragment("main.css"), empty, empty)).isNull();
  }
}
