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
