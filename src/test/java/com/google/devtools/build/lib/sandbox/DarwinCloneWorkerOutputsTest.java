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
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Native output promotion through the clone-private worker adapter. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerOutputsTest {
  private Path root;
  private Path workerRoot;
  private Path privateExecRoot;
  private Path hostExecRoot;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    root =
        new UnixFileSystem(DigestHashFunction.SHA256, "")
            .getPath(Files.createTempDirectory(tmp, "clone-worker-output-").toString())
            .resolveSymbolicLinks();
    workerRoot = root.getChild("worker");
    privateExecRoot = workerRoot.getRelative("execroot/workspace");
    privateExecRoot.createDirectoryAndParents();
    hostExecRoot = root.getChild("host");
    hostExecRoot.createDirectory();
  }

  private void promote(SandboxInputs inputs, SandboxOutputs outputs)
      throws IOException, InterruptedException {
    DarwinCloneWorkerOutputs.promote(workerRoot, privateExecRoot, hostExecRoot, inputs, outputs);
  }

  private static SandboxOutputs files(String... names) {
    ImmutableMap.Builder<PathFragment, PathFragment> paths = ImmutableMap.builder();
    for (String name : names) {
      PathFragment path = PathFragment.create(name);
      paths.put(path, path);
    }
    return SandboxOutputs.create(paths.buildOrThrow(), ImmutableMap.of());
  }

  private static SandboxOutputs tree(String name) {
    PathFragment path = PathFragment.create(name);
    return SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(path, path));
  }

  private static void write(Path path, String text) throws IOException {
    FileSystemUtils.writeContent(path, text.getBytes(UTF_8));
  }

  private static String read(Path path) throws IOException {
    return new String(path.getInputStream().readAllBytes(), UTF_8);
  }

  @Test
  public void promotesAndReplacesExistingFile() throws Exception {
    write(privateExecRoot.getChild("result.txt"), "new");
    Path old = hostExecRoot.getChild("result.txt");
    write(old, "old");

    promote(SandboxInputs.getEmptyInputs(), files("result.txt"));

    assertThat(read(old)).isEqualTo("new");
    assertThat(privateExecRoot.getChild("result.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void retainedSourceFileDescriptorCannotMutatePromotedClone() throws Exception {
    Path source = privateExecRoot.getChild("result.txt");
    write(source, "new");
    try (OutputStream retained =
        Files.newOutputStream(source.getPathFile().toPath(), StandardOpenOption.APPEND)) {
      promote(SandboxInputs.getEmptyInputs(), files("result.txt"));
      retained.write("poison".getBytes(UTF_8));
      retained.flush();
      assertThat(read(hostExecRoot.getChild("result.txt"))).isEqualTo("new");
    }
  }

  @Test
  public void promotesOnlySeparateOutCompartmentWithoutTouchingWorkerCwd() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    write(out.getChild("result.txt"), "new");
    write(privateExecRoot.getChild("input.txt"), "declared");
    write(privateExecRoot.getChild("result.txt"), "do not publish");
    write(hostExecRoot.getChild("result.txt"), "old");

    DarwinCloneWorkerOutputs.promoteFromOutRoot(
        workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), files("result.txt"));

    assertThat(read(hostExecRoot.getChild("result.txt"))).isEqualTo("new");
    assertThat(out.getChild("result.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(privateExecRoot.getChild("input.txt"))).isEqualTo("declared");
    assertThat(read(privateExecRoot.getChild("result.txt"))).isEqualTo("do not publish");
  }

  @Test
  public void missingDeclaredWorkerOutputDoesNotLeaveStaleHostResult() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    write(out.getChild("present.txt"), "new");
    Path stale = hostExecRoot.getChild("missing.txt");
    write(stale, "old");

    IOException failure = assertThrows(IOException.class,
        () -> DarwinCloneWorkerOutputs.promoteFromOutRoot(
            workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(),
            files("present.txt", "missing.txt")));

    assertThat(failure).hasMessageThat().contains("Missing declared clone-private worker output");
    assertThat(read(stale)).isEqualTo("old");
    assertThat(hostExecRoot.getChild("present.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void directFilesRequireExactRegularUnaliasedOutputTree() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    Path js = out.getRelative("dist/app.js");
    js.getParentDirectory().createDirectory();
    write(js, "bundle");
    SandboxOutputs declared = files("dist/app.js");
    DarwinCloneWorkerOutputs.validateDirectFiles(workerRoot, declared);

    Path extra = out.getChild("extra.txt");
    write(extra, "undeclared");
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectFiles(workerRoot, declared));
    extra.delete();

    Path alias = workerRoot.getChild("alias.txt");
    Files.createLink(alias.getPathFile().toPath(), js.getPathFile().toPath());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectFiles(workerRoot, declared));
    alias.delete();

    js.delete();
    js.createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectFiles(workerRoot, declared));
  }

  @Test
  public void directOutputCleanupRequiresOnlyPhysicalEmptyDirectories() throws Exception {
    Path out = workerRoot.getChild("out");
    out.getChild("dist").createDirectoryAndParents();
    DarwinCloneWorkerOutputs.clearOut(workerRoot);
    assertThat(out.isDirectory(Symlinks.NOFOLLOW)).isTrue();

    out.getChild("escape").createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(IOException.class, () -> DarwinCloneWorkerOutputs.clearOut(workerRoot));
    assertThat(out.getChild("escape").exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void failedDiskWriteMayLeaveOnlySubsetOfDeclaredFiles() throws Exception {
    Path out = workerRoot.getChild("out");
    Path partial = out.getRelative("dist/app.js");
    partial.getParentDirectory().createDirectoryAndParents();
    write(partial, "partial");

    DarwinCloneWorkerOutputs.clearPublishedOut(
        workerRoot, files("dist/app.js", "dist/app.js.map"));

    assertThat(out.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(partial.exists(Symlinks.NOFOLLOW)).isFalse();
    Path next = out.getRelative("dist/next.js");
    next.getParentDirectory().createDirectoryAndParents();
    write(next, "next");
    write(out.getRelative("dist/next.js.map"), "map");
    DarwinCloneWorkerOutputs.validateDirectFiles(
        workerRoot, files("dist/next.js", "dist/next.js.map"));
  }

  @Test
  public void publishedDiskFilesPreserveExistingModeAndCleanupRetainedSources()
      throws Exception {
    Path out = workerRoot.getChild("out");
    Path source = out.getRelative("dist/app.js");
    source.getParentDirectory().createDirectoryAndParents();
    write(source, "bundle");
    SandboxOutputs declared = files("dist/app.js");
    Path old = hostExecRoot.getRelative("dist/app.js");
    old.getParentDirectory().createDirectoryAndParents();
    write(old, "old");
    old.chmod(0755);

    DarwinCloneWorkerOutputs.prepareDirectFileModes(workerRoot, hostExecRoot, declared);
    assertThat(source.isExecutable()).isTrue();
    DarwinCloneWorkerOutputs.promoteFromOutRoot(
        workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared);
    assertThat(old.isExecutable()).isTrue();
    // Promotion may leave its source behind if unlink fails after the clone is published.
    write(source, "retained");
    Path unexpected = out.getChild("unexpected");
    unexpected.createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared));
    assertThat(read(old)).isEqualTo("bundle");
    unexpected.delete();
    DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared);
    assertThat(out.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(old.isExecutable()).isTrue();
    assertThat(read(old)).isEqualTo("bundle");
  }

  @Test
  public void promotesEmptyDirectTreeAndReplacesStaleHostTree() throws Exception {
    Path out = workerRoot.getChild("out");
    out.getChild("dist").createDirectoryAndParents();
    Path hostTree = hostExecRoot.getChild("dist");
    hostTree.createDirectory();
    write(hostTree.getChild("stale.txt"), "old");
    SandboxOutputs declared = tree("dist");

    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);
    DarwinCloneWorkerOutputs.prepareDirectFileModes(workerRoot, hostExecRoot, declared);
    DarwinCloneWorkerOutputs.promoteFromOutRoot(
        workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared);

    assertThat(hostTree.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(hostTree.readdir(Symlinks.NOFOLLOW)).isEmpty();
    assertThat(out.getChild("dist").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void promotesNestedDirectTreeAndReplacesExistingLeafMode() throws Exception {
    Path out = workerRoot.getChild("out");
    Path source = out.getRelative("dist/assets/app.js");
    source.getParentDirectory().createDirectoryAndParents();
    write(source, "bundle");
    out.getRelative("dist/empty").createDirectory();
    Path nested = out.getRelative("dist/assets/nested/map.txt");
    nested.getParentDirectory().createDirectory();
    write(nested, "map");
    Path hostTree = hostExecRoot.getChild("dist");
    Path old = hostTree.getRelative("assets/app.js");
    old.getParentDirectory().createDirectoryAndParents();
    write(old, "old");
    old.chmod(0755);
    write(hostTree.getChild("stale.txt"), "stale");
    SandboxOutputs declared = tree("dist");

    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);
    DarwinCloneWorkerOutputs.prepareDirectFileModes(workerRoot, hostExecRoot, declared);
    assertThat(source.isExecutable()).isFalse();
    DarwinCloneWorkerOutputs.promoteFromOutRoot(
        workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared);

    assertThat(read(old)).isEqualTo("bundle");
    assertThat(old.isExecutable()).isFalse();
    assertThat(read(hostTree.getRelative("assets/nested/map.txt"))).isEqualTo("map");
    assertThat(hostTree.getChild("empty").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(hostTree.getChild("stale.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(out.getChild("dist").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void directTreeReplacesOldDirectoryWithFileWithoutFollowingOldLinks() throws Exception {
    Path out = workerRoot.getChild("out");
    Path replacement = out.getRelative("dist/assets");
    replacement.getParentDirectory().createDirectoryAndParents();
    write(replacement, "new assets");
    Path oldAssets = hostExecRoot.getRelative("dist/assets");
    oldAssets.createDirectoryAndParents();
    write(oldAssets.getChild("old.js"), "old");
    Path secret = hostExecRoot.getChild("secret.txt");
    write(secret, "secret");
    oldAssets.getChild("escape").createSymbolicLink(secret.asFragment());
    SandboxOutputs declared = tree("dist");

    DarwinCloneWorkerOutputs.prepareDirectFileModes(workerRoot, hostExecRoot, declared);
    DarwinCloneWorkerOutputs.promoteFromOutRoot(
        workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared);

    assertThat(read(oldAssets)).isEqualTo("new assets");
    assertThat(read(secret)).isEqualTo("secret");
    assertThat(replacement.exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void missingDirectTreeDoesNotRemoveStaleHostTree() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    Path hostTree = hostExecRoot.getChild("dist");
    hostTree.createDirectory();
    write(hostTree.getChild("old.txt"), "old");
    SandboxOutputs declared = tree("dist");

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerOutputs.promoteFromOutRoot(
                workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared));

    assertThat(read(hostTree.getChild("old.txt"))).isEqualTo("old");
  }

  @Test
  public void directTreeRejectsSymlinksHardlinksSpecialNodesAndExtraSiblings() throws Exception {
    Path out = workerRoot.getChild("out");
    Path treeRoot = out.getChild("dist");
    treeRoot.createDirectoryAndParents();
    Path leaf = treeRoot.getChild("app.js");
    write(leaf, "bundle");
    SandboxOutputs declared = tree("dist");
    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);

    Path extra = out.getChild("undeclared.txt");
    write(extra, "extra");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
    extra.delete();

    Path link = treeRoot.getChild("escape");
    link.createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
    link.delete();

    Path alias = workerRoot.getChild("alias.js");
    Files.createLink(alias.getPathFile().toPath(), leaf.getPathFile().toPath());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
    alias.delete();

    Path fifo = treeRoot.getChild("pipe");
    assertThat(new ProcessBuilder("/usr/bin/mkfifo", fifo.getPathString()).start().waitFor())
        .isEqualTo(0);
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
  }

  @Test
  public void directTreeEnforcesLeafAndByteBounds() throws Exception {
    Path out = workerRoot.getChild("out");
    Path treeRoot = out.getChild("dist");
    treeRoot.createDirectoryAndParents();
    for (int i = 0; i < 256; i++) {
      write(treeRoot.getChild("leaf-" + i), "");
    }
    SandboxOutputs declared = tree("dist");
    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);
    Path excess = treeRoot.getChild("leaf-256");
    write(excess, "");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
    excess.delete();

    PathFragment standalone = PathFragment.create("manifest.txt");
    Path manifest = out.getChild("manifest.txt");
    write(manifest, "");
    SandboxOutputs mixed =
        SandboxOutputs.create(ImmutableMap.of(standalone, standalone), declared.dirs());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, mixed));
    treeRoot.getChild("leaf-255").delete();
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, mixed));
    manifest.delete();

    Path large = treeRoot.getChild("leaf-0");
    try (RandomAccessFile file = new RandomAccessFile(large.getPathString(), "rw")) {
      file.setLength(512L * 1024 * 1024);
    }
    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);
    write(treeRoot.getChild("leaf-1"), "one byte too many");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared));
  }

  @Test
  public void directTreeRejectsExcessiveDirectoryDepth() throws Exception {
    Path out = workerRoot.getChild("out");
    Path nested = out.getChild("dist");
    nested.createDirectoryAndParents();
    for (int i = 0; i < 129; i++) {
      nested = nested.getChild("d");
      nested.createDirectory();
    }

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, tree("dist")));
  }

  @Test
  public void directTreeStopsNativeScanAtEntryBound() throws Exception {
    Path treeRoot = workerRoot.getRelative("out/dist");
    treeRoot.createDirectoryAndParents();
    for (int i = 0; i < 256; i++) {
      Path directory = treeRoot.getChild("dir-" + i);
      directory.createDirectory();
      write(directory.getChild("leaf.js"), "");
    }
    DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, tree("dist"));

    treeRoot.getChild("too-many").createDirectory();
    IOException failure =
        assertThrows(
            IOException.class,
            () -> DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, tree("dist")));
    assertThat(failure).hasMessageThat().contains("scan exceeds limits");
  }

  @Test
  public void retainedTreeLeafDescriptorCannotMutatePromotedClone() throws Exception {
    Path out = workerRoot.getChild("out");
    Path source = out.getRelative("dist/nested/result.txt");
    source.getParentDirectory().createDirectoryAndParents();
    write(source, "new");
    SandboxOutputs declared = tree("dist");
    try (OutputStream retained =
        Files.newOutputStream(source.getPathFile().toPath(), StandardOpenOption.APPEND)) {
      DarwinCloneWorkerOutputs.validateDirectOutputs(workerRoot, declared);
      DarwinCloneWorkerOutputs.promoteFromOutRoot(
          workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), declared);
      retained.write("poison".getBytes(UTF_8));
      retained.flush();
      assertThat(read(hostExecRoot.getRelative("dist/nested/result.txt"))).isEqualTo("new");
    }
  }

  @Test
  public void publishedDirectTreeCleanupAcceptsAbsentOrPartialTreeButRejectsExtraNodes()
      throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    SandboxOutputs declared = tree("dist");
    DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared);
    Path partial = out.getRelative("dist/nested/retained.txt");
    partial.getParentDirectory().createDirectoryAndParents();
    write(partial, "retained");
    out.getRelative("dist/empty").createDirectory();
    Path unexpected = out.getChild("unexpected.txt");
    write(unexpected, "extra");

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared));
    assertThat(read(partial)).isEqualTo("retained");
    assertThat(read(unexpected)).isEqualTo("extra");
    unexpected.delete();
    Path unsafe = out.getRelative("dist/nested/unsafe");
    unsafe.createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared));
    assertThat(read(partial)).isEqualTo("retained");
    unsafe.delete();
    DarwinCloneWorkerOutputs.clearPublishedOut(workerRoot, declared);
    assertThat(out.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(out.readdir(Symlinks.NOFOLLOW)).isEmpty();
  }

  @Test
  public void retainedOutDescriptorCannotMutatePromotedClone() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    Path source = out.getChild("result.txt");
    write(source, "new");
    try (OutputStream retained =
        Files.newOutputStream(source.getPathFile().toPath(), StandardOpenOption.APPEND)) {
      DarwinCloneWorkerOutputs.promoteFromOutRoot(
          workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), files("result.txt"));
      retained.write("poison".getBytes(UTF_8));
      retained.flush();
      assertThat(read(hostExecRoot.getChild("result.txt"))).isEqualTo("new");
    }
  }

  @Test
  public void rejectsFifoOutputWithoutPublishingIt() throws Exception {
    Path source = privateExecRoot.getChild("result.txt");
    assertThat(new ProcessBuilder("/usr/bin/mkfifo", source.getPathString()).start().waitFor())
        .isEqualTo(0);

    IOException failure =
        assertThrows(IOException.class, () -> promote(SandboxInputs.getEmptyInputs(), files("result.txt")));

    assertThat(failure).hasMessageThat().contains("unsupported cloned sandbox output type");
    assertThat(hostExecRoot.getChild("result.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void laterUnsupportedOutputDoesNotPublishEarlierFile() throws Exception {
    write(privateExecRoot.getChild("first.txt"), "new");
    Path previous = hostExecRoot.getChild("first.txt");
    write(previous, "old");
    Path fifo = privateExecRoot.getChild("second.txt");
    assertThat(new ProcessBuilder("/usr/bin/mkfifo", fifo.getPathString()).start().waitFor())
        .isEqualTo(0);

    assertThrows(
        IOException.class,
        () -> promote(SandboxInputs.getEmptyInputs(), files("first.txt", "second.txt")));

    assertThat(read(previous)).isEqualTo("old");
    assertThat(hostExecRoot.getChild("second.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void rejectsAliasedOrWrongOutputCompartment() throws Exception {
    Path out = workerRoot.getChild("out");
    out.createDirectory();
    Path alias = workerRoot.getChild("out-alias");
    alias.createSymbolicLink(out.asFragment());

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.promoteFromOutRoot(
            workerRoot, alias, hostExecRoot, SandboxInputs.getEmptyInputs(), files("result.txt")));
    out.delete();
    out.createSymbolicLink(hostExecRoot.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.promoteFromOutRoot(
            workerRoot, out, hostExecRoot, SandboxInputs.getEmptyInputs(), files("result.txt")));
  }

  @Test
  public void rejectsUndeclaredOutputSymlinkWithoutPublishingEarlierFile() throws Exception {
    write(privateExecRoot.getChild("first.txt"), "new");
    Path previous = hostExecRoot.getChild("first.txt");
    write(previous, "old");
    Path secret = root.getChild("secret.txt");
    write(secret, "secret");
    privateExecRoot.getChild("second.txt").createSymbolicLink(secret.asFragment());

    IOException failure =
        assertThrows(
            IOException.class,
            () -> promote(SandboxInputs.getEmptyInputs(), files("first.txt", "second.txt")));

    assertThat(failure).hasMessageThat().contains("undeclared target");
    assertThat(read(previous)).isEqualTo("old");
    assertThat(hostExecRoot.getChild("second.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void rejectsRunfileLinkThroughHostInsteadOfTreatingItAsAnOutput() throws Exception {
    Path runfiles = privateExecRoot.getChild("runfiles");
    runfiles.createDirectory();
    Path secret = root.getChild("secret.txt");
    write(secret, "secret");
    runfiles.getChild("escape").createSymbolicLink(secret.asFragment());
    privateExecRoot.getChild("result.txt").createSymbolicLink(
        PathFragment.create("runfiles/escape"));

    assertThrows(
        IOException.class,
        () -> promote(SandboxInputs.getEmptyInputs(), files("result.txt")));
    assertThat(hostExecRoot.getChild("result.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void rejectsEscapingSymlinkInsideDeclaredRunfilesTree() throws Exception {
    Path runfiles = privateExecRoot.getChild("tool.runfiles");
    runfiles.createDirectory();
    Path secret = root.getChild("secret.txt");
    write(secret, "secret");
    runfiles.getChild("escape").createSymbolicLink(secret.asFragment());
    PathFragment runfilesPath = PathFragment.create("tool.runfiles");
    SandboxOutputs outputs =
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of(runfilesPath, runfilesPath));

    assertThrows(IOException.class, () -> promote(SandboxInputs.getEmptyInputs(), outputs));

    assertThat(hostExecRoot.getChild("tool.runfiles").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void acceptsOutputSymlinkToDeclaredInput() throws Exception {
    Path input = hostExecRoot.getChild("input.txt");
    write(input, "declared");
    privateExecRoot.getChild("result.txt").createSymbolicLink(
        PathFragment.create("input.txt"));
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("input.txt"), input),
            ImmutableMap.of(),
            ImmutableMap.of());

    promote(inputs, files("result.txt"));

    assertThat(hostExecRoot.getChild("result.txt").readSymbolicLink())
        .isEqualTo(PathFragment.create("input.txt"));
    assertThat(read(hostExecRoot.getChild("result.txt"))).isEqualTo("declared");
  }

  @Test
  public void laterPromotionFailureRestoresPreviousDirectory() throws Exception {
    Path tree = privateExecRoot.getChild("tree");
    tree.createDirectory();
    write(tree.getChild("new.txt"), "new");
    Path previous = hostExecRoot.getChild("tree");
    previous.createDirectory();
    write(previous.getChild("old.txt"), "old");
    Path later = privateExecRoot.getRelative("blocked/result");
    later.getParentDirectory().createDirectoryAndParents();
    write(later, "new");
    Path outside = root.getChild("outside");
    outside.createDirectory();
    hostExecRoot.getChild("blocked").createSymbolicLink(outside.asFragment());
    SandboxOutputs outputs =
        SandboxOutputs.create(
            ImmutableMap.of(),
            ImmutableMap.<PathFragment, PathFragment>builder()
                .put(PathFragment.create("tree"), PathFragment.create("tree"))
                .put(PathFragment.create("blocked/result"), PathFragment.create("blocked/result"))
                .buildOrThrow());

    assertThrows(IOException.class, () -> promote(SandboxInputs.getEmptyInputs(), outputs));

    assertThat(read(previous.getChild("old.txt"))).isEqualTo("old");
    assertThat(previous.getChild("new.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(outside.getChild("result").exists(Symlinks.NOFOLLOW)).isFalse();
    for (Dirent entry : hostExecRoot.readdir(Symlinks.NOFOLLOW)) {
      assertThat(entry.getName().startsWith(".bazel-clone-output-backup-")).isFalse();
    }
  }

  @Test
  public void rejectsAliasedOrOverlappingRootsBeforePromotion() throws Exception {
    Path alias = root.getChild("alias");
    alias.createSymbolicLink(workerRoot.asFragment());
    SandboxOutputs outputs = files("result.txt");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.promote(
            alias, alias.getRelative("execroot/workspace"), hostExecRoot,
            SandboxInputs.getEmptyInputs(), outputs));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.promote(
            workerRoot, privateExecRoot, privateExecRoot,
            SandboxInputs.getEmptyInputs(), outputs));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerOutputs.promote(
            workerRoot, workerRoot, hostExecRoot, SandboxInputs.getEmptyInputs(), outputs));
  }

  @Test
  public void rejectsUnsafeOutputPathsBeforePromotion() throws Exception {
    SandboxOutputs outputs =
        SandboxOutputs.create(
            ImmutableMap.of(PathFragment.create("result.txt"), PathFragment.create("../escape")),
            ImmutableMap.of());
    assertThrows(IOException.class, () -> promote(SandboxInputs.getEmptyInputs(), outputs));
  }
}
