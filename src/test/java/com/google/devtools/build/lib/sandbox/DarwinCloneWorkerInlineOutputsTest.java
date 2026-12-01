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
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInlineOutputs.Publication;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.attribute.PosixFilePermissions;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** APFS-only tests for publishing response bytes without opening worker output paths. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerInlineOutputsTest {
  private Path root;
  private Path worker;
  private Path host;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    root =
        new UnixFileSystem(DigestHashFunction.SHA256, "")
            .getPath(Files.createTempDirectory(tmp, "inline-output-").toString())
            .resolveSymbolicLinks();
    worker = root.getChild("worker");
    worker.createDirectory();
    host = root.getChild("host");
    host.createDirectory();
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

  private Publication publish(SandboxOutputs outputs, String name, byte[] bytes)
      throws IOException, InterruptedException {
    return DarwinCloneWorkerInlineOutputs.tryPublish(
        true, worker, host, outputs, fragment(name), bytes);
  }

  private static void write(Path file, String content) throws IOException {
    FileSystemUtils.writeContent(file, content.getBytes(UTF_8));
  }

  private static String read(Path file) throws IOException {
    try (var stream = file.getInputStream()) {
      return new String(stream.readAllBytes(), UTF_8);
    }
  }

  private static java.nio.file.Path privateStage(Path directory) throws IOException {
    try (var entries = Files.list(directory.getPathFile().toPath())) {
      return entries
          .filter(entry -> entry.getFileName().toString().startsWith(".bazel-inline-output-"))
          .findFirst()
          .orElseThrow();
    }
  }

  private static void addAcl(Path path, String entry) throws Exception {
    Process chmod = new ProcessBuilder("/bin/chmod", "+a", entry, path.getPathString()).start();
    String error = new String(chmod.getErrorStream().readAllBytes(), UTF_8);
    assertThat(chmod.waitFor()).isEqualTo(0);
    assertThat(error).isEmpty();
  }

  private static void assertNoAcl(java.nio.file.Path directory) throws Exception {
    Process ls = new ProcessBuilder("/bin/ls", "-lde", directory.toString()).start();
    String listing = new String(ls.getInputStream().readAllBytes(), UTF_8);
    assertThat(ls.waitFor()).isEqualTo(0);
    assertThat(listing.split("\\s+", 2)[0]).doesNotContain("+");
    assertThat(listing).doesNotContain(" 0: ");
  }

  private static void assertHasAcl(java.nio.file.Path path) throws Exception {
    Process ls = new ProcessBuilder("/bin/ls", "-lde", path.toString()).start();
    String listing = new String(ls.getInputStream().readAllBytes(), UTF_8);
    assertThat(ls.waitFor()).isEqualTo(0);
    assertThat(listing).contains(" 0: ");
  }

  @Test
  public void emptyResponseReplacesFileAndLeavesPreviousOutputRecoverable() throws Exception {
    Path dir = host.getChild("bin");
    dir.createDirectory();
    Path result = dir.getChild("result");
    write(result, "old");
    Path out = worker.getChild("out");
    out.createDirectory();
    write(out.getChild("result"), "not the response");

    Publication publication = publish(files("bin/result"), "bin/result", new byte[0]);

    assertThat(publication.hadPrevious()).isTrue();
    assertThat(result.getFileSize()).isEqualTo(0);
    assertThat(read(out.getChild("result"))).isEqualTo("not the response");
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
    assertThrows(IOException.class, publication::commit);
  }

  @Test
  public void absentLeafPublishesOnlyInlineBytes() throws Exception {
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));

    assertThat(publication.hadPrevious()).isFalse();
    assertThat(read(host.getChild("result"))).isEqualTo("new");
    publication.rollback();
    assertThat(host.getChild("result").exists(Symlinks.NOFOLLOW)).isFalse();
    publication.discardRolledBack();
  }

  @Test
  public void freshOutputUsesKernelCreatedModeUnderInheritedUmask() throws Exception {
    Path reference = host.getChild("reference");
    Files.createFile(reference.getPathFile().toPath());
    var expected = Files.getPosixFilePermissions(reference.getPathFile().toPath());

    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));

    assertThat(Files.getPosixFilePermissions(host.getChild("result").getPathFile().toPath()))
        .isEqualTo(expected);
    publication.commit();
  }

  @Test
  public void warmReplacementPreservesExisting0644Mode() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    var expected = PosixFilePermissions.fromString("rw-r--r--");
    Files.setPosixFilePermissions(result.getPathFile().toPath(), expected);

    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));

    assertThat(read(result)).isEqualTo("new");
    assertThat(Files.getPosixFilePermissions(result.getPathFile().toPath())).isEqualTo(expected);
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    assertThat(Files.getPosixFilePermissions(result.getPathFile().toPath())).isEqualTo(expected);
    publication.discardRolledBack();
  }

  @Test
  public void aclBearingSearchableParentIsRejectedBeforeStagingAndPreservesOldMode()
      throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    var expected = PosixFilePermissions.fromString("rw-r--r--");
    Files.setPosixFilePermissions(result.getPathFile().toPath(), expected);
    Files.setPosixFilePermissions(
        host.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));
    addAcl(host, "everyone allow search,file_inherit,directory_inherit");
    assertHasAcl(host.getPathFile().toPath());

    assertThrows(
        IOException.class, () -> publish(files("result"), "result", "new".getBytes(UTF_8)));

    assertThat(read(result)).isEqualTo("old");
    assertThat(Files.getPosixFilePermissions(result.getPathFile().toPath())).isEqualTo(expected);
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(1);
    }
  }

  @Test
  public void searchable0755ParentAllowsPrivateAclFreeStage() throws Exception {
    Files.setPosixFilePermissions(
        host.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));

    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));

    java.nio.file.Path stage = privateStage(host);
    assertThat(Files.getPosixFilePermissions(stage))
        .isEqualTo(PosixFilePermissions.fromString("rwx------"));
    assertNoAcl(stage);
    assertThat(read(host.getChild("result"))).isEqualTo("new");
    publication.commit();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void failedStageCleanupCannotRollBackCommittedOutputAndCanBeRetried() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    java.nio.file.Path stage = privateStage(host);
    java.nio.file.Path obstruction = Files.writeString(stage.resolve("obstruction"), "not output");

    assertThat(assertThrows(Publication.CommittedCleanupException.class, publication::commit))
        .hasMessageThat().contains("committed");
    assertThat(read(result)).isEqualTo("new");
    assertThrows(IOException.class, publication::rollback);
    Files.delete(obstruction);

    publication.commit();
    assertThat(Files.exists(stage)).isFalse();
    assertThat(read(result)).isEqualTo("new");
  }

  @Test
  public void aclBearingParentRejectsFreshOutputWithoutCreatingStage() throws Exception {
    Files.setPosixFilePermissions(
        host.getPathFile().toPath(), PosixFilePermissions.fromString("rwxr-xr-x"));
    addAcl(host, "everyone allow search,file_inherit,directory_inherit");
    assertHasAcl(host.getPathFile().toPath());

    assertThrows(
        IOException.class, () -> publish(files("result"), "result", "new".getBytes(UTF_8)));

    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(0);
    }
  }

  @Test
  public void aclBearingOldFileIsRejectedWithoutLosingPreviousBytes() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    addAcl(result, "everyone allow read");
    assertHasAcl(result.getPathFile().toPath());

    assertThrows(
        IOException.class, () -> publish(files("result"), "result", "new".getBytes(UTF_8)));

    assertThat(read(result)).isEqualTo("old");
    assertHasAcl(result.getPathFile().toPath());
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(1);
    }
  }

  @Test
  public void exactOneMiBIsEligible() throws Exception {
    byte[] bytes = new byte[1024 * 1024];
    bytes[bytes.length - 1] = 42;

    Publication publication = publish(files("result"), "result", bytes);

    assertThat(host.getChild("result").getFileSize()).isEqualTo(bytes.length);
    assertThat(Files.readAllBytes(host.getChild("result").getPathFile().toPath())).isEqualTo(bytes);
    publication.commit();
    assertThrows(IOException.class, publication::rollback);
  }

  @Test
  public void commitDiscardsPriorFileWithoutTouchingPublishedBytes() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));

    publication.commit();

    assertThat(read(result)).isEqualTo("new");
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(1);
    }
  }

  @Test
  public void commitRetriesDirectoryRemovalWithoutAllowingRollback() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    java.nio.file.Path stage = privateStage(host);
    java.nio.file.Path obstruction = Files.createFile(stage.resolve("obstruction"));

    assertThrows(IOException.class, publication::commit);
    assertThrows(IOException.class, publication::rollback);
    assertThat(read(result)).isEqualTo("new");
    assertThat(Files.exists(stage.resolve("output"))).isFalse();

    Files.delete(obstruction);
    publication.commit();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void rollbackDisposalRetriesDirectoryRemoval() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    publication.rollback();
    java.nio.file.Path stage = privateStage(host);
    java.nio.file.Path obstruction = Files.createFile(stage.resolve("obstruction"));

    assertThrows(IOException.class, publication::discardRolledBack);
    assertThat(read(result)).isEqualTo("old");
    assertThat(Files.exists(stage.resolve("output"))).isFalse();

    Files.delete(obstruction);
    publication.discardRolledBack();
    assertThat(Files.exists(stage)).isFalse();
  }

  @Test
  public void substitutedParentCannotRedirectCommitOrRollback() throws Exception {
    Path dir = host.getChild("bin");
    dir.createDirectory();
    Path result = dir.getChild("result");
    write(result, "old");
    Publication publication = publish(files("bin/result"), "bin/result", "new".getBytes(UTF_8));
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("result"), "secret");
    Path displaced = host.getChild("displaced");
    Files.move(dir.getPathFile().toPath(), displaced.getPathFile().toPath());
    dir.createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, publication::rollback);
    assertThrows(IOException.class, publication::commit);
    assertThat(read(outside.getChild("result"))).isEqualTo("secret");
    assertThat(read(displaced.getChild("result"))).isEqualTo("new");

    dir.delete();
    Files.move(displaced.getPathFile().toPath(), dir.getPathFile().toPath());
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
  }

  @Test
  public void substitutedLeafDoesNotDestroyRecoverablePreviousFile() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    Path outside = root.getChild("outside");
    write(outside, "secret");
    Path displaced = host.getChild("displaced");
    Files.move(result.getPathFile().toPath(), displaced.getPathFile().toPath());
    result.createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, publication::rollback);
    assertThat(read(outside)).isEqualTo("secret");
    result.delete();
    Files.move(displaced.getPathFile().toPath(), result.getPathFile().toPath());
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
  }

  @Test
  public void substitutedSavedLeafCannotBeCommittedOrRolledBack() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    java.nio.file.Path backup = privateStage(host).resolve("output");
    Path outside = root.getChild("outside");
    write(outside, "secret");
    java.nio.file.Path displaced = host.getChild("displaced").getPathFile().toPath();
    Files.move(backup, displaced);
    Files.createSymbolicLink(backup, outside.getPathFile().toPath());

    assertThrows(IOException.class, publication::commit);
    assertThrows(IOException.class, publication::rollback);
    assertThat(read(outside)).isEqualTo("secret");
    assertThat(read(result)).isEqualTo("new");

    Files.delete(backup);
    Files.move(displaced, backup);
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
  }

  @Test
  public void missingSavedLeafCannotBeMistakenForCompletedCleanup() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    java.nio.file.Path backup = privateStage(host).resolve("output");
    java.nio.file.Path displaced = host.getChild("displaced").getPathFile().toPath();
    Files.move(backup, displaced);

    assertThrows(IOException.class, publication::commit);
    assertThrows(IOException.class, publication::rollback);
    assertThat(read(result)).isEqualTo("new");

    Files.move(displaced, backup);
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
  }

  @Test
  public void substitutedPrivateStageDirectoryCannotRedirectRecovery() throws Exception {
    Path result = host.getChild("result");
    write(result, "old");
    Publication publication = publish(files("result"), "result", "new".getBytes(UTF_8));
    java.nio.file.Path stage = privateStage(host);
    java.nio.file.Path displaced = host.getChild("displaced").getPathFile().toPath();
    Files.move(stage, displaced);
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("output"), "secret");
    Files.createSymbolicLink(stage, outside.getPathFile().toPath());

    assertThrows(IOException.class, publication::rollback);
    assertThrows(IOException.class, publication::commit);
    assertThat(read(outside.getChild("output"))).isEqualTo("secret");
    assertThat(read(result)).isEqualTo("new");

    Files.delete(stage);
    Files.move(displaced, stage);
    publication.rollback();
    assertThat(read(result)).isEqualTo("old");
    publication.discardRolledBack();
  }

  @Test
  public void missingParentIsNeverCreated() throws Exception {
    assertThrows(
        IOException.class,
        () -> publish(files("missing/result"), "missing/result", new byte[0]));

    assertThat(host.getChild("missing").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void symlinkedParentFailsWithoutModifyingPreviousOutput() throws Exception {
    Path real = host.getChild("real");
    real.createDirectory();
    write(real.getChild("result"), "old");
    host.getChild("alias").createSymbolicLink(real.asFragment());

    assertThrows(
        IOException.class, () -> publish(files("alias/result"), "alias/result", new byte[0]));

    assertThat(read(real.getChild("result"))).isEqualTo("old");
  }

  @Test
  public void symlinkedOrDirectoryLeafIsRefusedBeforePublication() throws Exception {
    Path previous = host.getChild("previous");
    write(previous, "old");
    Path link = host.getChild("link");
    link.createSymbolicLink(previous.asFragment());
    Path directory = host.getChild("directory");
    directory.createDirectory();

    assertThrows(IOException.class, () -> publish(files("link"), "link", new byte[0]));
    assertThrows(IOException.class, () -> publish(files("directory"), "directory", new byte[0]));

    assertThat(link.isSymbolicLink()).isTrue();
    assertThat(read(previous)).isEqualTo("old");
    assertThat(directory.isDirectory(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void undeclaredMultipleMappedAndOversizeResponsesAreIneligible() throws Exception {
    Path previous = host.getChild("result");
    write(previous, "old");
    assertThat(publish(files("other"), "result", new byte[0])).isNull();
    assertThat(publish(files("result", "other"), "result", new byte[0])).isNull();
    assertThat(publish(files("result"), "result", new byte[1024 * 1024 + 1])).isNull();
    assertThat(
            publish(
                SandboxOutputs.create(
                    ImmutableMap.of(fragment("result"), fragment("mapped")),
                    ImmutableMap.of()),
                "result",
                new byte[0]))
        .isNull();
    assertThat(
            DarwinCloneWorkerInlineOutputs.tryPublish(
                false, worker, host, files("result"), fragment("result"), new byte[0]))
        .isNull();
    assertThat(read(previous)).isEqualTo("old");
  }

  @Test
  public void interruptionBeforePublicationPreservesOldFile() throws Exception {
    Path previous = host.getChild("result");
    write(previous, "old");
    Thread.currentThread().interrupt();
    try {
      assertThrows(
          InterruptedException.class,
          () -> publish(files("result"), "result", "new".getBytes(UTF_8)));
    } finally {
      Thread.interrupted();
    }
    assertThat(read(previous)).isEqualTo("old");
  }

  @Test
  public void nativePrecommitInterruptionIsInterruptedExceptionAndLeavesNoStage() throws Exception {
    Path previous = host.getChild("result");
    write(previous, "old");
    try {
      assertThrows(
          InterruptedException.class,
          () ->
              DarwinCloneWorkerInlineOutputs.interruptBeforeCommitForTesting(
                  worker, host, files("result"), fragment("result"), new byte[1024 * 1024]));
      assertThat(Thread.currentThread().isInterrupted()).isTrue();
    } finally {
      Thread.interrupted();
    }
    assertThat(read(previous)).isEqualTo("old");
    try (var entries = Files.list(host.getPathFile().toPath())) {
      assertThat(entries.count()).isEqualTo(1);
    }
  }
}
