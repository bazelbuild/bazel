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
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedOutputStream;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInlineOutputs.Publication;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Map;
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

  private boolean publishMany(SandboxOutputs outputs, Map<PathFragment, byte[]> response)
      throws IOException, InterruptedException {
    return DarwinCloneWorkerInlineOutputs.tryPublishMany(true, worker, host, outputs, response);
  }

  private static ByteString encodedEntries(String... namesAndContents) throws IOException {
    ByteArrayOutputStream message = new ByteArrayOutputStream();
    CodedOutputStream output = CodedOutputStream.newInstance(message);
    for (int i = 0; i < namesAndContents.length; i += 2) {
      ByteArrayOutputStream rawEntry = new ByteArrayOutputStream();
      CodedOutputStream entry = CodedOutputStream.newInstance(rawEntry);
      entry.writeString(1, namesAndContents[i]);
      entry.writeByteArray(2, namesAndContents[i + 1].getBytes(UTF_8));
      entry.flush();
      output.writeByteArray(1, rawEntry.toByteArray());
    }
    output.flush();
    return ByteString.copyFrom(message.toByteArray());
  }

  @Test
  public void manyDecoderRequiresExactDirectOutputsAndRejectsMalformedFrames() throws Exception {
    SandboxOutputs outputs = files("a", "b");
    ImmutableMap<PathFragment, byte[]> decoded =
        DarwinCloneWorkerInlineOutputs.decodeMany(
            encodedEntries("a", "", "b", "second"), outputs);
    assertThat(decoded.keySet()).containsExactly(fragment("a"), fragment("b"));
    assertThat(decoded.get(fragment("a"))).isEmpty();
    assertThat(new String(decoded.get(fragment("b")), UTF_8)).isEqualTo("second");

    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        encodedEntries("a", "first"), outputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        encodedEntries("a", "first", "a", "second"), outputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        encodedEntries("a", "first", "../b", "second"), outputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        encodedEntries("a", "first", "c", "second"), outputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        ByteString.copyFrom(new byte[] {16, 0}), outputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        ByteString.copyFrom(new byte[] {10, 2, 10, 0}), files("a")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerInlineOutputs.decodeMany(
        ByteString.copyFrom(new byte[1024 * 1024 + 1]), outputs));
    assertThat(host.getChild("a").exists(Symlinks.NOFOLLOW)).isFalse();
    assertNoMultiStage();
  }

  @Test
  public void manyDecoderAcceptsDeclaredUtf8Path() throws Exception {
    String name = "caf\u00e9.js";
    PathFragment path = fragment(StringEncoding.unicodeToInternal(name));
    SandboxOutputs outputs = SandboxOutputs.create(ImmutableMap.of(path, path), ImmutableMap.of());

    ImmutableMap<PathFragment, byte[]> decoded =
        DarwinCloneWorkerInlineOutputs.decodeMany(encodedEntries(name, "contents"), outputs);

    assertThat(decoded.keySet()).containsExactly(path);
    assertThat(new String(decoded.get(path), UTF_8)).isEqualTo("contents");
  }

  private static Map<PathFragment, byte[]> response(String... namesAndContents) {
    ImmutableMap.Builder<PathFragment, byte[]> bytes = ImmutableMap.builder();
    for (int i = 0; i < namesAndContents.length; i += 2) {
      bytes.put(fragment(namesAndContents[i]), namesAndContents[i + 1].getBytes(UTF_8));
    }
    return bytes.buildOrThrow();
  }

  private void assertNoMultiStage() throws IOException {
    try (var entries = Files.list(root.getPathFile().toPath())) {
      assertThat(
              entries.anyMatch(
                  entry ->
                      entry.getFileName().toString().startsWith(".bazel-inline-multi-stage-")
                          || entry.getFileName().toString().startsWith(".bazel-clone-output-stage-")))
          .isFalse();
    }
  }

  @Test
  public void fourDirectFilesPublishOnlyResponseBytesAndCleanPrivateStages() throws Exception {
    host.getChild("bin").createDirectory();
    write(host.getRelative("bin/a"), "old a");
    write(host.getRelative("bin/c"), "old c");
    worker.getChild("out").createDirectory();
    write(worker.getRelative("out/a"), "not response bytes");
    SandboxOutputs outputs = files("bin/a", "bin/b", "bin/c", "d");

    assertThat(
            publishMany(
                outputs,
                response("bin/a", "new a", "bin/b", "", "bin/c", "new c", "d", "new d")))
        .isTrue();

    assertThat(read(host.getRelative("bin/a"))).isEqualTo("new a");
    assertThat(read(host.getRelative("bin/b"))).isEmpty();
    assertThat(read(host.getRelative("bin/c"))).isEqualTo("new c");
    assertThat(read(host.getChild("d"))).isEqualTo("new d");
    assertThat(read(worker.getRelative("out/a"))).isEqualTo("not response bytes");
    assertNoMultiStage();
  }

  @Test
  public void manyCreatesMissingPhysicalHostParents() throws Exception {
    SandboxOutputs outputs = files("new/deep/first", "new/deep/second");

    assertThat(publishMany(outputs, response("new/deep/first", "first", "new/deep/second", "second")))
        .isTrue();

    assertThat(read(host.getRelative("new/deep/first"))).isEqualTo("first");
    assertThat(read(host.getRelative("new/deep/second"))).isEqualTo("second");
    assertNoMultiStage();
  }

  @Test
  public void manyRenamesDetachedPrivateFilesWithoutAnExtraClone() throws Exception {
    SandboxOutputs outputs = files("dist/file.d.ts", "dist/file.d.ts.map");
    long[] stagedInode = {-1};
    assertThat(
            DarwinCloneWorkerInlineOutputs.publishManyWithHookForTesting(
                worker,
                host,
                outputs,
                response("dist/file.d.ts", "declaration", "dist/file.d.ts.map", "map"),
                () -> {
                  for (var entry : root.readdir(Symlinks.NOFOLLOW)) {
                    if (entry.getName().startsWith(".bazel-inline-multi-stage-")) {
                      stagedInode[0] =
                          root.getChild(entry.getName())
                              .getRelative("dist/file.d.ts")
                              .stat(Symlinks.NOFOLLOW)
                              .getNodeId();
                    }
                  }
                  assertThat(stagedInode[0]).isGreaterThan(0);
                }))
        .isTrue();

    assertThat(host.getRelative("dist/file.d.ts").stat(Symlinks.NOFOLLOW).getNodeId())
        .isEqualTo(stagedInode[0]);
    assertThat(read(host.getRelative("dist/file.d.ts.map"))).isEqualTo("map");
    assertNoMultiStage();
  }

  @Test
  public void manyClonesRatherThanRenamingAStagedFileWithAnOutsideHardlink() throws Exception {
    Path outsideAlias = root.getChild("outside-alias");
    SandboxOutputs outputs = files("dist/file.d.ts");
    assertThat(
            DarwinCloneWorkerInlineOutputs.publishManyWithHookForTesting(
                worker,
                host,
                outputs,
                response("dist/file.d.ts", "declaration"),
                () -> {
                  for (var entry : root.readdir(Symlinks.NOFOLLOW)) {
                    if (entry.getName().startsWith(".bazel-inline-multi-stage-")) {
                      Files.createLink(
                          outsideAlias.getPathFile().toPath(),
                          root.getChild(entry.getName())
                              .getRelative("dist/file.d.ts")
                              .getPathFile().toPath());
                    }
                  }
                  assertThat(outsideAlias.exists(Symlinks.NOFOLLOW)).isTrue();
                }))
        .isTrue();

    Path published = host.getRelative("dist/file.d.ts");
    assertThat(published.stat(Symlinks.NOFOLLOW).getNodeId())
        .isNotEqualTo(outsideAlias.stat(Symlinks.NOFOLLOW).getNodeId());
    assertThat(read(published)).isEqualTo("declaration");
    assertThat(read(outsideAlias)).isEqualTo("declaration");
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsCaseInsensitiveAliasesBeforePublication() throws Exception {
    assumeTrue(Files.exists(root.getChild("HOST").getPathFile().toPath()));
    write(host.getChild("old"), "untouched");

    assertThrows(
        IOException.class,
        () -> publishMany(files("Foo", "foo"), response("Foo", "first", "foo", "second")));

    assertThat(read(host.getChild("old"))).isEqualTo("untouched");
    assertThat(host.getChild("Foo").exists(Symlinks.NOFOLLOW)).isFalse();
    assertNoMultiStage();
  }

  @Test
  public void manyPreservesExistingRegularFilePermissions() throws Exception {
    write(host.getChild("private"), "old");
    host.getChild("private").chmod(0600);
    write(host.getChild("executable"), "old");
    host.getChild("executable").chmod(0755);

    assertThat(
            publishMany(
                files("private", "executable"),
                response("private", "new private", "executable", "new executable")))
        .isTrue();

    assertThat(host.getChild("private").stat(Symlinks.NOFOLLOW).getPermissions()).isEqualTo(0600);
    assertThat(host.getChild("executable").stat(Symlinks.NOFOLLOW).getPermissions())
        .isEqualTo(0755);
    assertThat(read(host.getChild("private"))).isEqualTo("new private");
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsUnreadableExistingFileBeforeStaging() throws Exception {
    write(host.getChild("first"), "old first");
    write(host.getChild("write-only"), "old second");
    host.getChild("write-only").chmod(0200);

    assertThrows(
        IOException.class,
        () -> publishMany(files("first", "write-only"), response("first", "new", "write-only", "new")));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(host.getChild("write-only").stat(Symlinks.NOFOLLOW).getPermissions())
        .isEqualTo(0200);
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsExistingHardlinkOutsideOutputRootBeforeStaging() throws Exception {
    Path previous = host.getChild("first");
    write(previous, "old first");
    Path outsideAlias = root.getChild("outside-alias");
    Files.createLink(outsideAlias.getPathFile().toPath(), previous.getPathFile().toPath());

    assertThrows(
        IOException.class,
        () -> publishMany(files("first", "second"), response("first", "new", "second", "new")));

    assertThat(read(previous)).isEqualTo("old first");
    assertThat(read(outsideAlias)).isEqualTo("old first");
    assertThat(host.getChild("second").exists(Symlinks.NOFOLLOW)).isFalse();
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsAclBearingExistingFileBeforeStaging() throws Exception {
    write(host.getChild("first"), "old first");
    Path protectedFile = host.getChild("protected");
    write(protectedFile, "old protected");
    addAcl(protectedFile, "everyone allow read");
    assertHasAcl(protectedFile.getPathFile().toPath());

    assertThrows(
        IOException.class,
        () -> publishMany(files("first", "protected"), response("first", "new", "protected", "new")));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(read(protectedFile)).isEqualTo("old protected");
    assertHasAcl(protectedFile.getPathFile().toPath());
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsSpecialExistingFileModeBeforeStaging() throws Exception {
    Path special = host.getChild("special");
    write(special, "old");
    special.chmod(04755);
    assumeTrue((DarwinCloneFiles.stat(special.getPathString(), false).mode() & 04000) != 0);

    assertThrows(IOException.class, () -> publishMany(files("special"), response("special", "new")));

    assertThat(read(special)).isEqualTo("old");
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsAclBearingStageParentBeforeWriting() throws Exception {
    write(host.getChild("first"), "old");
    addAcl(root, "everyone allow search,file_inherit,directory_inherit");
    assertHasAcl(root.getPathFile().toPath());

    assertThrows(IOException.class, () -> publishMany(files("first"), response("first", "new")));

    assertThat(read(host.getChild("first"))).isEqualTo("old");
    assertNoMultiStage();
  }

  @Test
  public void stageCheckRejectsAclOnStageWithTrustedParent() throws Exception {
    Path stage = root.getChild(".bazel-inline-multi-stage-acl-test");
    stage.createDirectory();
    stage.chmod(0700);
    addAcl(stage, "everyone allow search,file_inherit,directory_inherit");
    assertHasAcl(stage.getPathFile().toPath());

    try {
      assertThrows(
          NativePosixFilesException.class,
          () -> DarwinCloneWorkerInlineOutputs.checkPrivateStage(root.getPathString(), stage.getBaseName()));
    } finally {
      stage.deleteTree();
    }
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsSymlinkedDestinationParentAndKeepsOldFiles() throws Exception {
    Path real = host.getChild("real");
    real.createDirectory();
    write(host.getChild("first"), "old first");
    write(real.getChild("second"), "old second");
    host.getChild("alias").createSymbolicLink(real.asFragment());

    assertThrows(
        IOException.class,
        () ->
            publishMany(
                files("first", "alias/second"),
                response("first", "new first", "alias/second", "new second")));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(read(real.getChild("second"))).isEqualTo("old second");
    assertNoMultiStage();
  }

  @Test
  public void manyRequiresExactDirectRegularSetWithinBounds() throws Exception {
    write(host.getChild("first"), "old first");
    SandboxOutputs declared = files("first", "second");
    assertThat(publishMany(declared, response("first", "new"))).isFalse();
    assertThat(publishMany(declared, response("first", "new", "second", "ok", "extra", "x")))
        .isFalse();
    assertThat(publishMany(files("first"), response("first", "new", "extra", "x"))).isFalse();
    assertThat(publishMany(files("first"), Map.of(fragment("first"), new byte[1024 * 1024 + 1])))
        .isFalse();
    assertThat(
            publishMany(
                declared,
                Map.of(fragment("first"), new byte[1024 * 1024], fragment("second"), new byte[1])))
        .isFalse();
    assertThat(
            publishMany(
                SandboxOutputs.create(
                    ImmutableMap.of(fragment("first"), fragment("mapped")), ImmutableMap.of()),
                response("first", "new")))
        .isFalse();
    assertThat(publishMany(files("first", "first/child"), response("first", "a", "first/child", "b")))
        .isFalse();
    ImmutableMap.Builder<PathFragment, PathFragment> tooManyFiles = ImmutableMap.builder();
    ImmutableMap.Builder<PathFragment, byte[]> tooManyBytes = ImmutableMap.builder();
    for (int i = 0; i < 257; i++) {
      PathFragment name = fragment("file-" + i);
      tooManyFiles.put(name, name);
      tooManyBytes.put(name, new byte[0]);
    }
    assertThat(
            publishMany(
                SandboxOutputs.create(tooManyFiles.buildOrThrow(), ImmutableMap.of()),
                tooManyBytes.buildOrThrow()))
        .isFalse();
    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertNoMultiStage();
  }

  @Test
  public void manyPublishesTwoHundredSixDirectFiles() throws Exception {
    ImmutableMap.Builder<PathFragment, PathFragment> declared = ImmutableMap.builder();
    ImmutableMap.Builder<PathFragment, byte[]> bytes = ImmutableMap.builder();
    for (int i = 0; i < 103; i++) {
      for (String suffix : new String[] {".d.ts", ".d.ts.map"}) {
        PathFragment path = fragment("dist/file-" + i + suffix);
        declared.put(path, path);
        bytes.put(path, ("new-" + i + suffix).getBytes(UTF_8));
      }
    }
    host.getChild("dist").createDirectory();
    write(host.getRelative("dist/file-0.d.ts"), "old");

    assertThat(
            publishMany(
                SandboxOutputs.create(declared.buildOrThrow(), ImmutableMap.of()),
                bytes.buildOrThrow()))
        .isTrue();

    assertThat(read(host.getRelative("dist/file-0.d.ts"))).isEqualTo("new-0.d.ts");
    assertThat(read(host.getRelative("dist/file-102.d.ts.map")))
        .isEqualTo("new-102.d.ts.map");
    assertNoMultiStage();
  }

  @Test
  public void manyRollsBackTwoHundredSixFilesOnLateParentEscape() throws Exception {
    ImmutableMap.Builder<PathFragment, PathFragment> declared = ImmutableMap.builder();
    ImmutableMap.Builder<PathFragment, byte[]> bytes = ImmutableMap.builder();
    for (int i = 0; i < 205; i++) {
      PathFragment path = fragment("dist/file-" + i + ".d.ts");
      declared.put(path, path);
      bytes.put(path, ("new-" + i).getBytes(UTF_8));
    }
    PathFragment last = fragment("late/last.d.ts");
    declared.put(last, last);
    bytes.put(last, "new last".getBytes(UTF_8));
    SandboxOutputs outputs =
        SandboxOutputs.create(declared.buildOrThrow(), ImmutableMap.of());
    host.getChild("dist").createDirectory();
    write(host.getRelative("dist/file-0.d.ts"), "old first");
    Path late = host.getChild("late");
    late.createDirectory();
    write(late.getChild("last.d.ts"), "old last");
    Path displaced = host.getChild("displaced");
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("last.d.ts"), "secret");

    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInlineOutputs.publishManyWithHookForTesting(
                worker,
                host,
                outputs,
                bytes.buildOrThrow(),
                () -> {
                  late.renameTo(displaced);
                  late.createSymbolicLink(outside.asFragment());
                }));

    assertThat(read(host.getRelative("dist/file-0.d.ts"))).isEqualTo("old first");
    assertThat(host.getRelative("dist/file-204.d.ts").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(displaced.getChild("last.d.ts"))).isEqualTo("old last");
    assertThat(read(outside.getChild("last.d.ts"))).isEqualTo("secret");
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsNonregularOldLeafWithoutChangingOtherOutputs() throws Exception {
    write(host.getChild("first"), "old first");
    write(root.getChild("outside"), "secret");
    host.getChild("second").createSymbolicLink(root.getChild("outside").asFragment());

    assertThrows(
        IOException.class,
        () -> publishMany(files("first", "second"), response("first", "new", "second", "new")));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(read(root.getChild("outside"))).isEqualTo("secret");
    assertThat(host.getChild("second").isSymbolicLink()).isTrue();
    assertNoMultiStage();
  }

  @Test
  public void manyRollsBackFirstPromotionIfSecondParentChangesAfterStaging() throws Exception {
    write(host.getChild("first"), "old first");
    Path secondParent = host.getChild("second-parent");
    secondParent.createDirectory();
    write(secondParent.getChild("second"), "old second");
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("second"), "secret");
    Path displaced = host.getChild("displaced");

    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInlineOutputs.publishManyWithHookForTesting(
                worker,
                host,
                files("first", "second-parent/second"),
                response("first", "new first", "second-parent/second", "new second"),
                () -> {
                  secondParent.renameTo(displaced);
                  secondParent.createSymbolicLink(outside.asFragment());
                }));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(read(displaced.getChild("second"))).isEqualTo("old second");
    assertThat(read(outside.getChild("second"))).isEqualTo("secret");
    assertNoMultiStage();
  }

  @Test
  public void manyInterruptsBeforeAndAfterStagingWithoutPublication() throws Exception {
    write(host.getChild("first"), "old first");
    SandboxOutputs declared = files("first", "second");
    Map<PathFragment, byte[]> bytes = response("first", "new", "second", "new");
    Thread.currentThread().interrupt();
    try {
      assertThrows(InterruptedException.class, () -> publishMany(declared, bytes));
    } finally {
      Thread.interrupted();
    }
    try {
      assertThrows(
          InterruptedException.class,
          () ->
              DarwinCloneWorkerInlineOutputs.interruptStagedManyForTesting(
                  worker, host, declared, bytes));
    } finally {
      Thread.interrupted();
    }
    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertThat(host.getChild("second").exists(Symlinks.NOFOLLOW)).isFalse();
    assertNoMultiStage();
  }

  @Test
  public void manyRejectsRootAliasesAndOverlappingRoots() throws Exception {
    write(host.getChild("first"), "old first");
    Path workerAlias = root.getChild("worker-alias");
    workerAlias.createSymbolicLink(worker.asFragment());
    Path hostAlias = root.getChild("host-alias");
    hostAlias.createSymbolicLink(host.asFragment());
    SandboxOutputs declared = files("first");
    Map<PathFragment, byte[]> bytes = response("first", "new");

    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInlineOutputs.tryPublishMany(
                true, workerAlias, host, declared, bytes));
    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInlineOutputs.tryPublishMany(
                true, worker, hostAlias, declared, bytes));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerInlineOutputs.tryPublishMany(true, worker, worker, declared, bytes));

    assertThat(read(host.getChild("first"))).isEqualTo("old first");
    assertNoMultiStage();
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
