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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.DarwinCloneFiles;
import com.google.devtools.build.lib.unix.NativePosixFilesException;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public class ContainedCopyingSandboxedSpawnTest {
  private Path workspace;
  private Path sandbox;
  private Path sandboxExecRoot;
  private volatile CountDownLatch parallelClones;

  @Before
  public void setUp() throws IOException {
    FileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path root = fs.getPath(TestUtils.tmpDir());
    workspace = root.getRelative("workspace");
    workspace.createDirectoryAndParents();
    sandbox = root.getRelative("sandbox");
    sandbox.createDirectory();
    sandboxExecRoot = sandbox.getRelative("execroot");
  }

  private ContainedCopyingSandboxedSpawn spawn(
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks) {
    return spawn(files, symlinks, ImmutableMap.of());
  }

  private ContainedCopyingSandboxedSpawn spawn(
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks,
      ImmutableMap<String, String> rawLinks) {
    return spawn(
        files,
        symlinks,
        link -> rawLinks.getOrDefault(link.getBaseName(), link.readSymbolicLink().getPathString()));
  }

  private interface LinkReader {
    String read(Path link) throws IOException;
  }

  private ContainedCopyingSandboxedSpawn spawn(
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks,
      LinkReader linkReader) {
    return new ContainedCopyingSandboxedSpawn(
        sandbox,
        sandboxExecRoot,
        ImmutableList.of("/bin/true"),
        ImmutableMap.of(),
        new SandboxInputs(files, ImmutableMap.of(), symlinks),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
        ImmutableSet.of(),
        new SynchronousTreeDeleter(),
        /* statisticsPath= */ null,
        "Test",
        /* targetLabel= */ null) {
      @Override
      protected void cloneFile(Path source, Path target, FileStamp expected) throws IOException {
        CountDownLatch barrier = parallelClones;
        if (barrier != null) {
          barrier.countDown();
          try {
            if (!barrier.await(5, TimeUnit.SECONDS)) {
              throw new IOException("Input clones did not run concurrently");
            }
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted waiting for parallel input clones", e);
          }
        }
        if (source.isDirectory()) {
          target.createDirectory();
          FileSystemUtils.copyTreesBelow(source, target);
        } else {
          FileSystemUtils.copyFile(source, target);
        }
      }

      @Override
      protected String readLink(Path link) throws IOException {
        return linkReader.read(link);
      }
    };
  }

  @Test
  public void markedStagingOutputLinksResolveOnlyToStagedOutputs() throws Exception {
    PathFragment result = PathFragment.create("result.txt");
    PathFragment actual = PathFragment.create("actual.txt");
    Path source = workspace.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "host input".getBytes(UTF_8));
    Path stageRoot = sandbox.getRelative("stage");
    stageRoot.createDirectory();
    Path link = stageRoot.getRelative(result);
    link.createSymbolicLink(PathFragment.create("source.txt"));
    ContainedCopyingSandboxedSpawn marked =
        new ContainedCopyingSandboxedSpawn(
            sandbox,
            sandboxExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(PathFragment.create("source.txt"), source),
                ImmutableMap.of(),
                ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(result, actual), ImmutableSet.of()),
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "Test",
            /* targetLabel= */ null,
            /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected String readLink(Path path) throws IOException {
            return path.readSymbolicLink().getPathString();
          }
        };

    assertThat(
            marked.isDeclaredOutputLink(
                link, workspace.getRelative(result), workspace, stageRoot, ImmutableSet.of(result)))
        .isFalse();

    link.delete();
    FileSystemUtils.writeContent(stageRoot.getRelative(actual), "staged".getBytes(UTF_8));
    link.createSymbolicLink(actual);
    assertThat(
            marked.isDeclaredOutputLink(
                link,
                workspace.getRelative(result),
                workspace,
                stageRoot,
                ImmutableSet.of(result, actual)))
        .isTrue();

    Path hostRedirect = workspace.getRelative("redirect.txt");
    hostRedirect.createSymbolicLink(actual);
    link.delete();
    link.createSymbolicLink(PathFragment.create("redirect.txt"));
    assertThat(
            marked.isDeclaredOutputLink(
                link,
                workspace.getRelative(result),
                workspace,
                stageRoot,
                ImmutableSet.of(result, actual)))
        .isFalse();
  }

  @Test
  public void copiesFilesWithoutLinkingToHost() throws Exception {
    Path source = workspace.getRelative("input.txt");
    FileSystemUtils.writeContent(source, "original".getBytes(UTF_8));
    spawn(ImmutableMap.of(PathFragment.create("input.txt"), source), ImmutableMap.of())
        .createFileSystem();

    Path copy = sandboxExecRoot.getRelative("input.txt");
    assertThat(copy.isSymbolicLink()).isFalse();
    assertThat(new String(copy.getInputStream().readAllBytes(), UTF_8)).isEqualTo("original");
    FileSystemUtils.writeContent(copy, "changed".getBytes(UTF_8));
    assertThat(new String(source.getInputStream().readAllBytes(), UTF_8)).isEqualTo("original");
  }

  @Test
  public void copiesLargeInputSetInParallel() throws Exception {
    ImmutableMap.Builder<PathFragment, Path> files = ImmutableMap.builder();
    for (int i = 0; i < 215; i++) {
      String name = "file-" + i;
      Path source = workspace.getRelative(name);
      FileSystemUtils.writeContent(source, name.getBytes(UTF_8));
      files.put(PathFragment.create(name), source);
    }

    parallelClones = new CountDownLatch(2);
    spawn(files.buildOrThrow(), ImmutableMap.of()).createFileSystem();
    assertThat(parallelClones.getCount()).isEqualTo(0);

    for (int i = 0; i < 215; i++) {
      String name = "file-" + i;
      assertThat(new String(sandboxExecRoot.getRelative(name).getInputStream().readAllBytes(), UTF_8))
          .isEqualTo(name);
    }
  }

  @Test
  public void parallelCloneFailureFailsSandboxSetup() throws Exception {
    ImmutableMap.Builder<PathFragment, Path> files = ImmutableMap.builder();
    for (int i = 0; i < 215; i++) {
      String name = "file-" + i;
      Path source = workspace.getRelative(name);
      if (i != 160) {
        FileSystemUtils.writeContent(source, name.getBytes(UTF_8));
      }
      files.put(PathFragment.create(name), source);
    }

    assertThrows(
        IOException.class, () -> spawn(files.buildOrThrow(), ImmutableMap.of()).createFileSystem());
  }

  @Test
  public void parallelDirectoryCloneStillChecksSymlinkContainment() throws Exception {
    ImmutableMap.Builder<PathFragment, Path> files = ImmutableMap.builder();
    for (int i = 0; i < 215; i++) {
      String name = "file-" + i;
      Path source = workspace.getRelative(name);
      FileSystemUtils.writeContent(source, name.getBytes(UTF_8));
      files.put(PathFragment.create(name), source);
    }
    Path tree = workspace.getRelative("tree");
    tree.createDirectory();
    tree.getRelative("escape").createSymbolicLink(PathFragment.create("../../workspace"));
    files.put(PathFragment.create("tree"), tree);

    IOException e =
        assertThrows(
            IOException.class,
            () -> spawn(files.buildOrThrow(), ImmutableMap.of()).createFileSystem());
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void preservesContainedSourceAliasWithoutReadingHostReferent() throws Exception {
    Path source = workspace.getRelative("input.txt");
    FileSystemUtils.writeContent(source, "original".getBytes(UTF_8));
    Path alias = workspace.getRelative("alias.txt");
    alias.createSymbolicLink(PathFragment.create("input.txt"));
    spawn(ImmutableMap.of(
        PathFragment.create("input.txt"), source,
        PathFragment.create("alias.txt"), alias), ImmutableMap.of())
        .createFileSystem();

    Path copy = sandboxExecRoot.getRelative("alias.txt");
    assertThat(copy.isSymbolicLink()).isTrue();
    assertThat(new String(copy.getInputStream().readAllBytes(), UTF_8)).isEqualTo("original");
  }

  @Test
  public void sourceLeafStopsBeingSymlinkDuringReadFailsClosed() throws Exception {
    Path source = workspace.getRelative("alias.txt");
    source.createSymbolicLink(PathFragment.create("input.txt"));
    PathFragment staged = PathFragment.create("bazel-out/darwin_arm64-fastbuild/bin/pkg/alias.txt");

    IOException error =
        assertThrows(
            IOException.class,
            () ->
                spawn(ImmutableMap.of(staged, source), ImmutableMap.of(), link -> null)
                    .createFileSystem());

    assertThat(error).hasMessageThat().contains("Sandbox input symlink changed while staging");
    assertThat(sandboxExecRoot.getRelative(staged).exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void declaredRelativeSourceLeafCannotEscapePrivateExecroot() throws Exception {
    Path source = workspace.getChild("alias.txt");
    source.createSymbolicLink(PathFragment.create("../../../secret"));
    FileSystemUtils.writeContentAsLatin1(sandbox.getChild("secret"), "host secret");
    PathFragment staged = PathFragment.create("styles/theme/alias.txt");

    IOException error = assertThrows(
        IOException.class,
        () -> spawn(ImmutableMap.of(staged, source), ImmutableMap.of()).createFileSystem());

    assertThat(error).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void sourceTreeLinkStopsBeingSymlinkDuringReadFailsClosed() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-tree-link-race-").toString())
        .resolveSymbolicLinks();
    Path tree = root.getChild("tree");
    tree.createDirectory();
    FileSystemUtils.writeContentAsLatin1(tree.getChild("input.txt"), "declared");
    Path alias = tree.getChild("alias.txt");
    alias.createSymbolicLink(PathFragment.create("input.txt"));
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn staged =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(PathFragment.create("tree"), tree),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false) {
          @Override
          protected String readSourceLink(Path source) throws IOException {
            if (source.equals(alias)) {
              source.delete();
              FileSystemUtils.writeContentAsLatin1(source, "replaced");
            }
            try {
              return DarwinCloneFiles.readlink(source.getPathString());
            } catch (NativePosixFilesException e) {
              throw new IOException(e);
            }
          }
        };

    IOException error = assertThrows(IOException.class, staged::createFileSystem);

    assertThat(error).hasMessageThat().contains("Sandbox input symlink changed while staging");
    assertThat(privateExecRoot.getRelative("tree/alias.txt").isSymbolicLink()).isTrue();
  }

  @Test
  public void nativeCloneRejectsSwappedSymlinkDestinationParent() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("clone-parent-swap-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "input".getBytes(UTF_8));
    DarwinCloneFiles.Stat sourceStat = DarwinCloneFiles.stat(source.getPathString(), true);
    Path execRoot = root.getRelative("execroot");
    execRoot.createDirectory();
    Path parent = execRoot.getRelative("nested");
    parent.createDirectory();
    Path outside = root.getRelative("outside");
    outside.createDirectory();

    parent.renameTo(execRoot.getRelative("moved-parent"));
    parent.createSymbolicLink(PathFragment.create("../outside"));
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerified(
                source.getPathString(), execRoot.getPathString(), "nested/stolen.txt", sourceStat));
    assertThat(outside.getRelative("stolen.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void nativeCloneRejectsLeafAliasButPreservesContainedTreeSymlinks() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("clone-source-alias-test");
    root.createDirectoryAndParents();
    Path tree = root.getRelative("tree");
    tree.createDirectory();
    FileSystemUtils.writeContent(tree.getRelative("file"), "input".getBytes(UTF_8));
    tree.getRelative("link").createSymbolicLink(PathFragment.create("file"));
    Path alias = root.getRelative("alias");
    alias.createSymbolicLink(PathFragment.create("tree"));
    Path execRoot = root.getRelative("execroot");
    execRoot.createDirectory();

    DarwinCloneFiles.Stat aliasStat = DarwinCloneFiles.stat(alias.getPathString(), true);
    assertThrows(
        NativePosixFilesException.class,
        () -> DarwinCloneFiles.clonefileIntoVerified(
            alias.getPathString(), execRoot.getPathString(), "rejected", aliasStat));
    DarwinCloneFiles.clonefileIntoVerified(
        tree.getPathString(), execRoot.getPathString(), "cloned",
        DarwinCloneFiles.stat(tree.getPathString(), true));
    Path cloned = execRoot.getRelative("cloned");
    assertThat(cloned.getRelative("link").isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContent(cloned.getRelative("link"), UTF_8)).isEqualTo("input");

    Path parentAlias = root.getRelative("parent-alias");
    parentAlias.createSymbolicLink(PathFragment.create("tree"));
    Path parentSource = parentAlias.getRelative("file");
    DarwinCloneFiles.Stat fileStat = DarwinCloneFiles.stat(parentSource.getPathString(), true);
    DarwinCloneFiles.clonefileIntoVerified(
        parentSource.getPathString(), execRoot.getPathString(), "from-parent", fileStat);
    assertThat(FileSystemUtils.readContent(execRoot.getRelative("from-parent"), UTF_8))
        .isEqualTo("input");
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerified(
                alias.getPathString(), execRoot.getPathString(), "../outside/escaped", aliasStat));
    assertThat(root.getRelative("outside/escaped").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThrows(
        NativePosixFilesException.class,
        () ->
            DarwinCloneFiles.clonefileIntoVerified(
                tree.getRelative("file").getPathString(),
                execRoot.getPathString() + "/../outside",
                "escaped", fileStat));
    assertThat(root.getRelative("outside/escaped").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void verifiedStagingPreservesDeclaredLeafAliases() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-verified-alias-").toString())
        .resolveSymbolicLinks();
    Path workspace = root.getChild("workspace");
    workspace.createDirectory();
    FileSystemUtils.writeContentAsLatin1(workspace.getChild("source.txt"), "declared");
    Path alias = workspace.getChild("alias.txt");
    alias.createSymbolicLink(PathFragment.create("source.txt"));
    Path parentAlias = root.getChild("parent-alias");
    parentAlias.createSymbolicLink(workspace.asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(
                    PathFragment.create("source.txt"), workspace.getChild("source.txt"),
                    PathFragment.create("alias.txt"), alias,
                    PathFragment.create("from-parent.txt"), parentAlias.getChild("source.txt")),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false)
        .createFileSystem();

    assertThat(privateExecRoot.getChild("alias.txt").isSymbolicLink()).isTrue();
    for (String name : ImmutableList.of("source.txt", "from-parent.txt")) {
      Path staged = privateExecRoot.getChild(name);
      assertThat(staged.isSymbolicLink()).isFalse();
      assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("declared");
    }
    assertThat(FileSystemUtils.readContentAsLatin1(privateExecRoot.getChild("alias.txt")))
        .isEqualTo("declared");
  }

  @Test
  public void sourceLeafLinkToOutsideIsRejectedWithoutCloningItsContents() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-outside-leaf-").toString())
        .resolveSymbolicLinks();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "host secret");
    Path source = root.getChild("source.txt");
    source.createSymbolicLink(secret.asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");

    IOException error = assertThrows(
        IOException.class,
        () -> nativeSpawn(
            privateRoot,
            ImmutableMap.of(PathFragment.create("source.txt"), source), ImmutableMap.of())
            .createFileSystem());
    assertThat(error).hasMessageThat().contains("escapes execroot");
    assertThat(privateExecRoot.getChild("source.txt").isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(secret)).isEqualTo("host secret");
  }

  @Test
  public void sourceLeafLinkPreservesRawDotDotTarget() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-raw-leaf-").toString())
        .resolveSymbolicLinks();
    Path source = root.getChild("source.txt");
    FileSystemUtils.writeContentAsLatin1(source, "declared");
    Path directory = root.getChild("dir");
    directory.createDirectory();
    Path link = root.getChild("alias.txt");
    Files.createSymbolicLink(
        java.nio.file.Path.of(link.getPathString()), java.nio.file.Path.of("dir/../source.txt"));
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    nativeSpawn(
        privateRoot,
        ImmutableMap.of(
            PathFragment.create("source.txt"), source,
            PathFragment.create("dir/keep"), source,
            PathFragment.create("alias.txt"), link), ImmutableMap.of())
        .createFileSystem();

    Path staged = privateExecRoot.getChild("alias.txt");
    assertThat(staged.isSymbolicLink()).isTrue();
    assertThat(DarwinCloneFiles.readlink(staged.getPathString())).isEqualTo("dir/../source.txt");
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("declared");
  }

  @Test
  public void sourceLeafLinkCannotStageThroughSwappedDestinationParent() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-link-parent-swap-").toString())
        .resolveSymbolicLinks();
    Path source = root.getChild("source-link");
    source.createSymbolicLink(PathFragment.create("inside.txt"));
    Path outside = root.getChild("outside");
    outside.createDirectory();
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    AtomicBoolean swapped = new AtomicBoolean();
    ContainedCopyingSandboxedSpawn staged =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(PathFragment.create("dir/alias.txt"), source),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false) {
          @Override
          protected String readLink(Path link) throws IOException {
            if (link.equals(source) && swapped.compareAndSet(false, true)) {
              Path parent = privateExecRoot.getChild("dir");
              parent.renameTo(privateExecRoot.getChild("moved-dir"));
              parent.createSymbolicLink(outside.asFragment());
            }
            return super.readLink(link);
          }
        };

    assertThrows(IOException.class, staged::createFileSystem);
    assertThat(swapped.get()).isTrue();
    assertThat(outside.getChild("alias.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void verifiedStagingClonesDirectoryAliasWithContainedSymlinks() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-verified-tree-").toString())
        .resolveSymbolicLinks();
    Path tree = root.getChild("tree");
    tree.createDirectory();
    FileSystemUtils.writeContentAsLatin1(tree.getChild("file.txt"), "declared");
    tree.getChild("link.txt").createSymbolicLink(PathFragment.create("file.txt"));
    Path alias = root.getChild("alias");
    alias.createSymbolicLink(PathFragment.create("tree"));
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(PathFragment.create("tree"), tree),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false)
        .createFileSystem();

    Path cloned = privateExecRoot.getChild("tree");
    assertThat(cloned.getChild("link.txt").isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(cloned.getChild("link.txt")))
        .isEqualTo("declared");

    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "undeclared");
    tree.getChild("escape.txt").createSymbolicLink(secret.asFragment());
    Path rejectedRoot = root.getChild("rejected-sandbox");
    rejectedRoot.createDirectory();
    ContainedCopyingSandboxedSpawn rejected =
        new ContainedCopyingSandboxedSpawn(
            rejectedRoot, rejectedRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(PathFragment.create("tree"), tree),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false);
    IOException error = assertThrows(IOException.class, rejected::createFileSystem);
    assertThat(error).hasMessageThat().contains("escapes execroot");
    assertThat(FileSystemUtils.readContentAsLatin1(secret)).isEqualTo("undeclared");
  }

  @Test
  public void outputLinkCannotReadReplacedHostInput() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-input-link-").toString())
        .resolveSymbolicLinks();
    Path host = root.getChild("host");
    host.createDirectory();
    Path input = host.getChild("source.txt");
    FileSystemUtils.writeContentAsLatin1(input, "declared");
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(PathFragment.create("source.txt"), input),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(PathFragment.create("result.txt")),
                ImmutableSet.of()),
            ImmutableSet.of(), new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true);
    clone.createFileSystem();
    input.delete();
    FileSystemUtils.writeContentAsLatin1(input, "undeclared");
    privateExecRoot.getChild("result.txt").createSymbolicLink(PathFragment.create("source.txt"));

    assertThrows(IOException.class, () -> clone.copyOutputs(host));
    assertThat(host.getChild("result.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(input)).isEqualTo("undeclared");
  }

  @Test
  public void generatedExternalToolAliasIsMaterializedWithoutPublishingItsHostLink()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-external-tool-").toString())
        .resolveSymbolicLinks();
    Path outputBase = root.getChild("output-base");
    Path external = outputBase.getChild("external");
    external.createDirectoryAndParents();
    Path repo = root.getChild("repo");
    repo.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(repo.getChild("tool"), "tool");
    external.getChild("tool_repo").createSymbolicLink(repo.asFragment());
    PathFragment name = PathFragment.create("bazel-out/config/bin/external/pkg/tool");
    PathFragment runfile = PathFragment.create(name.getPathString() + ".runfiles/pkg/tool");
    Path source = outputBase.getRelative("execroot/_main").getRelative(name);
    source.getParentDirectory().createDirectoryAndParents();
    source.createSymbolicLink(external.getRelative("tool_repo/tool").asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(name, source, runfile, source),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
            return referent.resolveSymbolicLinks().equals(repo.getChild("tool"));
          }
        };
    clone.createFileSystem();

    Path staged = privateExecRoot.getRelative(name);
    assertThat(staged.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("tool");
    Path stagedRunfile = privateExecRoot.getRelative(runfile);
    assertThat(stagedRunfile.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(stagedRunfile)).isEqualTo("tool");
    assertThat(source.isSymbolicLink()).isTrue();
  }

  @Test
  public void generatedRunfilesTreeMaterializesExternalToolLink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-external-runfiles-").toString())
        .resolveSymbolicLinks();
    Path outputBase = root.getChild("output-base");
    Path external = outputBase.getChild("external");
    external.createDirectoryAndParents();
    Path repo = root.getChild("repo");
    repo.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repo.getChild("tool"), "tool");
    external.getChild("tool_repo").createSymbolicLink(repo.asFragment());
    PathFragment tree = PathFragment.create("bazel-out/config/bin/external/pkg/tool.runfiles");
    Path source = outputBase.getRelative("execroot/_main").getRelative(tree);
    Path linked = source.getRelative("pkg/tool");
    linked.getParentDirectory().createDirectoryAndParents();
    linked.createSymbolicLink(external.getRelative("tool_repo/tool").asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(tree, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
            return referent.resolveSymbolicLinks().equals(repo.getChild("tool"));
          }
        };
    clone.createFileSystem();

    Path staged = privateExecRoot.getRelative(tree).getRelative("pkg/tool");
    assertThat(staged.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("tool");
    assertThat(linked.isSymbolicLink()).isTrue();

    FileSystemUtils.writeContentAsLatin1(repo.getChild("secret"), "undeclared");
    source.getRelative("pkg/secret")
        .createSymbolicLink(external.getRelative("tool_repo/secret").asFragment());
    Path deniedRoot = root.getChild("denied-sandbox");
    deniedRoot.createDirectory();
    ContainedCopyingSandboxedSpawn denied =
        new ContainedCopyingSandboxedSpawn(
            deniedRoot, deniedRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(tree, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
            return referent.resolveSymbolicLinks().equals(repo.getChild("tool"));
          }
        };
    assertThat(assertThrows(IOException.class, denied::createFileSystem))
        .hasMessageThat().contains("escapes execroot");
    assertThat(FileSystemUtils.readContentAsLatin1(repo.getChild("secret")))
        .isEqualTo("undeclared");
  }

  @Test
  public void mainWorkspaceRunfilesTreeMaterializesDeclaredExternalToolLink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-main-runfiles-").toString())
        .resolveSymbolicLinks();
    Path external = root.getRelative("output-base/external");
    external.createDirectoryAndParents();
    Path repo = root.getChild("repo");
    repo.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repo.getChild("tool"), "declared tool");
    external.getChild("tool_repo").createSymbolicLink(repo.asFragment());
    PathFragment tree = PathFragment.create("bazel-out/config/bin/pkg/app.runfiles");
    Path source = root.getRelative("output-base/execroot/_main").getRelative(tree);
    Path linked = source.getRelative("external/tool_repo/tool");
    linked.getParentDirectory().createDirectoryAndParents();
    linked.createSymbolicLink(external.getRelative("tool_repo/tool").asFragment());
    PathFragment alias = PathFragment.create("alias-to-runfile");
    Path aliasSource = root.getRelative("output-base/execroot/_main").getRelative(alias);
    aliasSource.createSymbolicLink(tree.getRelative("external/tool_repo/tool"));
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(tree, source, alias, aliasSource),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
            return referent.resolveSymbolicLinks().equals(repo.getChild("tool"));
          }
        };
    clone.createFileSystem();

    Path staged = privateExecRoot.getRelative(tree).getRelative("external/tool_repo/tool");
    assertThat(staged.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("declared tool");
    Path stagedAlias = privateExecRoot.getRelative(alias);
    assertThat(stagedAlias.isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(stagedAlias)).isEqualTo("declared tool");
    assertThat(linked.isSymbolicLink()).isTrue();
  }

  @Test
  public void mainWorkspaceRunfilesTreeRejectsUndeclaredExternalNeighbor() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-main-runfiles-denied-").toString())
        .resolveSymbolicLinks();
    Path external = root.getRelative("output-base/external");
    external.createDirectoryAndParents();
    Path repo = root.getChild("repo");
    repo.createDirectory();
    FileSystemUtils.writeContentAsLatin1(repo.getChild("tool"), "declared tool");
    FileSystemUtils.writeContentAsLatin1(repo.getChild("secret"), "undeclared");
    external.getChild("tool_repo").createSymbolicLink(repo.asFragment());
    PathFragment tree = PathFragment.create("bazel-out/config/bin/pkg/app.runfiles");
    Path source = root.getRelative("output-base/execroot/_main").getRelative(tree);
    Path links = source.getRelative("external/tool_repo");
    links.createDirectoryAndParents();
    links.getChild("tool").createSymbolicLink(external.getRelative("tool_repo/tool").asFragment());
    links.getChild("secret")
        .createSymbolicLink(external.getRelative("tool_repo/secret").asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(tree, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected boolean isDeclaredExternalReferent(Path referent) throws IOException {
            return referent.resolveSymbolicLinks().equals(repo.getChild("tool"));
          }
        };

    assertThat(assertThrows(IOException.class, clone::createFileSystem))
        .hasMessageThat().contains("escapes execroot");
    assertThat(FileSystemUtils.readContentAsLatin1(repo.getChild("secret")))
        .isEqualTo("undeclared");
  }

  @Test
  public void mainWorkspaceRunfilesTreeClonesOnlyDeclaredWorkspaceReferent() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-workspace-runfiles-").toString())
        .resolveSymbolicLinks();
    Path workspaceRoot = root.getChild("workspace");
    Path tool = workspaceRoot.getRelative("pkg/tool.sh");
    tool.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(tool, "declared tool");
    PathFragment tree = PathFragment.create("bazel-out/config/bin/pkg/app.runfiles");
    PathFragment member = tree.getRelative("pkg/tool.sh");
    Path source = root.getRelative("output-base/execroot/_main").getRelative(tree);
    Path link = source.getRelative("pkg/tool.sh");
    link.getParentDirectory().createDirectoryAndParents();
    link.createSymbolicLink(tool.asFragment());
    Path sandboxRoot = root.getChild("sandbox");
    sandboxRoot.createDirectory();
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            sandboxRoot, sandboxRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(), new SandboxInputs(ImmutableMap.of(tree, source),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
            return staged.equals(member) ? workspaceRoot : null;
          }

          @Override
          protected boolean isDeclaredWorkspaceReferent(Path referent) {
            return referent.equals(tool);
          }
        };
    clone.createFileSystem();
    Path staged = sandboxRoot.getRelative("execroot").getRelative(member);
    assertThat(staged.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("declared tool");

    Path deniedRoot = root.getChild("denied-sandbox");
    deniedRoot.createDirectory();
    ContainedCopyingSandboxedSpawn denied =
        new ContainedCopyingSandboxedSpawn(
            deniedRoot, deniedRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(), new SandboxInputs(ImmutableMap.of(tree, source),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
            return staged.equals(member) ? workspaceRoot : null;
          }
        };
    assertThat(assertThrows(IOException.class, denied::createFileSystem))
        .hasMessageThat().contains("escapes execroot");
    assertThat(link.isSymbolicLink()).isTrue();
  }

  @Test
  public void generatedWorkspaceToolAliasIsMaterializedFromPhysicalWorkspace()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-workspace-tool-").toString())
        .resolveSymbolicLinks();
    Path workspaceRoot = root.getChild("workspace");
    Path tool = workspaceRoot.getRelative("pkg/tool.sh");
    tool.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(tool, "declared tool");
    PathFragment name = PathFragment.create("bazel-out/config/bin/pkg/tool.link");
    Path source = root.getRelative("output-base/execroot/_main").getRelative(name);
    source.getParentDirectory().createDirectoryAndParents();
    source.createSymbolicLink(tool.asFragment());
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
            return staged.equals(name) ? workspaceRoot : null;
          }

          @Override
          protected boolean isDeclaredWorkspaceReferent(Path referent) {
            return referent.equals(tool);
          }
        };
    clone.createFileSystem();

    Path staged = privateExecRoot.getRelative(name);
    assertThat(staged.isSymbolicLink()).isFalse();
    assertThat(FileSystemUtils.readContentAsLatin1(staged)).isEqualTo("declared tool");
    assertThat(source.isSymbolicLink()).isTrue();

    Path unprovenRoot = root.getChild("unproven-sandbox");
    unprovenRoot.createDirectory();
    ContainedCopyingSandboxedSpawn unproven =
        new ContainedCopyingSandboxedSpawn(
            unprovenRoot, unprovenRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(), new SandboxInputs(ImmutableMap.of(name, source),
                ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true) {
          @Override
          protected Path workspaceRootForGeneratedAlias(PathFragment staged) {
            return staged.equals(name) ? workspaceRoot : null;
          }
        };
    assertThat(assertThrows(IOException.class, unproven::createFileSystem))
        .hasMessageThat().contains("escapes execroot");

    Path unmarkedRoot = root.getChild("unmarked-sandbox");
    unmarkedRoot.createDirectory();
    ContainedCopyingSandboxedSpawn unmarked =
        new ContainedCopyingSandboxedSpawn(
            unmarkedRoot, unmarkedRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
            new SynchronousTreeDeleter(), null, "Test", null,
            /* allowStash= */ false, /* restrictOutputLinksToStagedOutputs= */ true);
    assertThat(assertThrows(IOException.class, unmarked::createFileSystem))
        .hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void sourceSwappedToUndeclaredSymlinkBeforeCloningIsRejected() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-source-swap-").toString())
        .resolveSymbolicLinks();
    Path original = root.getRelative("workspace/source.txt");
    original.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(original, "declared");
    Path secret = root.getRelative("outside/secret.txt");
    secret.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(secret, "undeclared");
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    Path privateExecRoot = privateRoot.getChild("execroot");
    ContainedCopyingSandboxedSpawn swapped = new ContainedCopyingSandboxedSpawn(
        privateRoot, privateExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
        new SandboxInputs(ImmutableMap.of(PathFragment.create("source.txt"), original),
            ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
        new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false) {
      @Override
      protected void cloneFile(Path source, Path target, FileStamp expected) throws IOException {
        original.delete();
        original.createSymbolicLink(secret.asFragment());
        super.cloneFile(source, target, expected);
      }
    };

    assertThrows(IOException.class, swapped::createFileSystem);
    assertThat(FileSystemUtils.readContentAsLatin1(secret)).isEqualTo("undeclared");
  }

  @Test
  public void sourceSwappedAndRestoredDuringCloningIsRejected() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-source-aba-").toString())
        .resolveSymbolicLinks();
    Path source = root.getRelative("workspace/source.txt");
    source.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(source, "declared");
    Path secret = root.getRelative("outside/secret.txt");
    secret.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(secret, "undeclared");
    Path held = root.getChild("held-source");
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    ContainedCopyingSandboxedSpawn swapped = new ContainedCopyingSandboxedSpawn(
        privateRoot, privateRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
        ImmutableMap.of(),
        new SandboxInputs(ImmutableMap.of(PathFragment.create("source.txt"), source),
            ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
        new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false) {
      @Override
      protected void cloneFile(Path original, Path target, FileStamp expected) throws IOException {
        source.renameTo(held);
        source.createSymbolicLink(secret.asFragment());
        try {
          super.cloneFile(original, target, expected);
        } finally {
          source.delete();
          held.renameTo(source);
        }
      }
    };

    assertThrows(IOException.class, swapped::createFileSystem);
    assertThat(FileSystemUtils.readContentAsLatin1(source)).isEqualTo("declared");
  }

  @Test
  public void sourceParentSwappedAndRestoredDuringCloningIsRejected() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-source-parent-aba-").toString())
        .resolveSymbolicLinks();
    Path source = root.getRelative("workspace/dir/source.txt");
    source.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(source, "declared");
    Path outside = root.getChild("outside");
    outside.createDirectory();
    FileSystemUtils.writeContentAsLatin1(outside.getChild("source.txt"), "undeclared");
    Path held = root.getChild("held-dir");
    Path parent = source.getParentDirectory();
    Path privateRoot = root.getChild("sandbox");
    privateRoot.createDirectory();
    ContainedCopyingSandboxedSpawn swapped = new ContainedCopyingSandboxedSpawn(
        privateRoot, privateRoot.getChild("execroot"), ImmutableList.of("/bin/true"),
        ImmutableMap.of(),
        new SandboxInputs(ImmutableMap.of(PathFragment.create("source.txt"), source),
            ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()), ImmutableSet.of(),
        new SynchronousTreeDeleter(), null, "Test", null, /* allowStash= */ false) {
      @Override
      protected void cloneFile(Path original, Path target, FileStamp expected) throws IOException {
        parent.renameTo(held);
        parent.createSymbolicLink(outside.asFragment());
        try {
          super.cloneFile(original, target, expected);
        } finally {
          parent.delete();
          held.renameTo(parent);
        }
      }
    };

    assertThrows(IOException.class, swapped::createFileSystem);
    assertThat(FileSystemUtils.readContentAsLatin1(source)).isEqualTo("declared");
  }

  @Test
  public void copiesDirectoryWithContainedRelativeSymlink() throws Exception {
    Path tree = workspace.getRelative("tree");
    tree.createDirectory();
    FileSystemUtils.writeContent(tree.getRelative("file.txt"), "ok".getBytes(UTF_8));
    tree.getRelative("link.txt").createSymbolicLink(PathFragment.create("file.txt"));
    spawn(ImmutableMap.of(PathFragment.create("tree"), tree), ImmutableMap.of())
        .createFileSystem();

    Path copy = sandboxExecRoot.getRelative("tree");
    assertThat(copy.getRelative("link.txt").resolveSymbolicLinks())
        .isEqualTo(copy.getRelative("file.txt"));
    assertThat(copy.getRelative("file.txt").isSymbolicLink()).isFalse();
  }

  @Test
  public void rejectsDeclaredSymlinkEscapingExecroot() {
    var symlinks =
        ImmutableMap.of(PathFragment.create("link"), PathFragment.create("../../workspace"));
    IOException e =
        assertThrows(
            IOException.class,
            () -> spawn(ImmutableMap.of(), symlinks).createFileSystem());
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void rejectsDirectorySymlinkEscapingExecroot() throws Exception {
    Path tree = workspace.getRelative("tree");
    tree.createDirectory();
    tree.getRelative("link").createSymbolicLink(PathFragment.create("../../workspace"));
    IOException e =
        assertThrows(
            IOException.class,
            () ->
                spawn(ImmutableMap.of(PathFragment.create("tree"), tree), ImmutableMap.of())
                    .createFileSystem());
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void rejectsAbsoluteDirectorySymlinkToHostWorkspace() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path tree = workspace.getRelative("tree");
    tree.createDirectory();
    tree.getRelative("link").createSymbolicLink(workspace.asFragment());

    IOException e =
        assertThrows(
            IOException.class,
            () ->
                spawn(ImmutableMap.of(PathFragment.create("tree"), tree), ImmutableMap.of())
                    .createFileSystem());
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void validatesClonedDirectoryEvenIfSourceAppearsToBeAFile() throws Exception {
    Path source = workspace.getRelative("input");
    FileSystemUtils.writeContent(source, "original".getBytes(UTF_8));
    ContainedCopyingSandboxedSpawn changingSource =
        new ContainedCopyingSandboxedSpawn(
            sandbox,
            sandboxExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(PathFragment.create("input"), source),
                ImmutableMap.of(),
                ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "Test",
            /* targetLabel= */ null) {
          @Override
          protected void cloneFile(Path ignoredSource, Path target, FileStamp expected)
              throws IOException {
            target.createDirectory();
            target.getRelative("escape").createSymbolicLink(PathFragment.create("../../workspace"));
          }

          @Override
          protected String readLink(Path link) throws IOException {
            return link.readSymbolicLink().getPathString();
          }
        };

    IOException e = assertThrows(IOException.class, changingSource::createFileSystem);
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void rejectsDirectorySymlinkEscapingThroughAnotherLink() throws Exception {
    Path tree = workspace.getRelative("tree");
    tree.createDirectory();
    tree.getRelative("alias").createSymbolicLink(PathFragment.create(".."));
    // PathFragment normalizes alias/..; a native readlink preserves the raw target instead.
    tree.getRelative("tricky").createSymbolicLink(PathFragment.create("alias/../outside"));

    IOException e =
        assertThrows(
            IOException.class,
            () ->
                spawn(
                        ImmutableMap.of(PathFragment.create("tree"), tree),
                        ImmutableMap.of(),
                        ImmutableMap.of("tricky", "alias/../outside"))
                    .createFileSystem());
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void rejectsRawClonedDirectoryLinkEscapingThroughAnotherLink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, /* hashAttributeName= */ "");
    Path root = fs.getPath(TestUtils.tmpDir());
    Path tree = root.getRelative("nativeTree");
    tree.createDirectory();
    Files.createSymbolicLink(
        java.nio.file.Path.of(tree.getRelative("alias").getPathString()),
        java.nio.file.Path.of(".."));
    Files.createSymbolicLink(
        java.nio.file.Path.of(tree.getRelative("tricky").getPathString()),
        java.nio.file.Path.of("alias/../outside"));
    Path nativeSandbox = root.getRelative("nativeSandbox");
    nativeSandbox.createDirectory();
    Path nativeExecRoot = nativeSandbox.getRelative("execroot");
    ContainedCopyingSandboxedSpawn nativeSpawn =
        new ContainedCopyingSandboxedSpawn(
            nativeSandbox,
            nativeExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(
                ImmutableMap.of(PathFragment.create("tree"), tree),
                ImmutableMap.of(),
                ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "Test",
            /* targetLabel= */ null);

    IOException e = assertThrows(IOException.class, nativeSpawn::createFileSystem);
    assertThat(e).hasMessageThat().contains("escapes execroot");
  }

  @Test
  public void reusesOnlyUnmodifiedClonesWithCurrentSources() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("clone-stash-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "first".getBytes(UTF_8));
    Path stableSource = root.getRelative("stable.txt");
    FileSystemUtils.writeContent(stableSource, "stable".getBytes(UTF_8));
    Path stashBase = root.getRelative("stashes");
    stashBase.createDirectory();
    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(root.getRelative("trash"));
    SandboxStash.initialize(
        stashBase,
        Options.parse(SandboxOptions.class, "--reuse_sandbox_directories").getOptions(),
        new SynchronousTreeDeleter());
    try {
      ImmutableMap<PathFragment, Path> files =
          ImmutableMap.of(
              PathFragment.create("input.txt"), source,
              PathFragment.create("stable.txt"), stableSource);
      Path firstPath = root.getRelative("first");
      firstPath.createDirectory();
      ContainedCopyingSandboxedSpawn first =
          nativeSpawn(firstPath, files, ImmutableMap.of(), deleter);
      first.createFileSystem();
      long originalInode = inode(firstPath.getRelative("execroot/input.txt"));
      long stableInode = inode(firstPath.getRelative("execroot/stable.txt"));
      first.delete();

      Path secondPath = root.getRelative("second");
      secondPath.createDirectory();
      ContainedCopyingSandboxedSpawn second =
          nativeSpawn(secondPath, files, ImmutableMap.of(), deleter);
      second.createFileSystem();
      assertThat(inode(secondPath.getRelative("execroot/input.txt")))
          .isEqualTo(originalInode);
      FileSystemUtils.writeContent(
          secondPath.getRelative("execroot/scratch.tmp"), "disposable".getBytes(UTF_8));
      secondPath.getRelative("execroot/scratch-link").createSymbolicLink(source.asFragment());
      secondPath
          .getRelative("execroot/scratch-link-dangling")
          .createSymbolicLink(PathFragment.create("missing-target"));
      second.delete();

      Path thirdPath = root.getRelative("third");
      thirdPath.createDirectory();
      ContainedCopyingSandboxedSpawn third =
          nativeSpawn(thirdPath, files, ImmutableMap.of(), deleter);
      third.createFileSystem();
      assertThat(thirdPath.getRelative("execroot/scratch.tmp").exists()).isFalse();
      assertThat(thirdPath.getRelative("execroot/scratch-link").exists()).isFalse();
      assertThat(thirdPath.getRelative("execroot/scratch-link-dangling").exists(Symlinks.NOFOLLOW))
          .isFalse();
      assertThat(new String(source.getInputStream().readAllBytes(), UTF_8)).isEqualTo("first");
      assertThat(inode(thirdPath.getRelative("execroot/input.txt")))
          .isEqualTo(originalInode);
      third.delete();

      FileSystemUtils.writeContent(source, "updated".getBytes(UTF_8));
      Path fourthPath = root.getRelative("fourth");
      fourthPath.createDirectory();
      ContainedCopyingSandboxedSpawn fourth =
          nativeSpawn(fourthPath, files, ImmutableMap.of(), deleter);
      fourth.createFileSystem();
      Path fourthCopy = fourthPath.getRelative("execroot/input.txt");
      assertThat(new String(fourthCopy.getInputStream().readAllBytes(), UTF_8))
          .isEqualTo("updated");
      assertThat(inode(fourthPath.getRelative("execroot/stable.txt")))
          .isEqualTo(stableInode);
      var originalMtime =
          Files.getLastModifiedTime(java.nio.file.Path.of(fourthCopy.getPathString()));
      FileSystemUtils.writeContent(fourthCopy, "tampered".getBytes(UTF_8));
      Files.setLastModifiedTime(
          java.nio.file.Path.of(fourthCopy.getPathString()), originalMtime);
      fourth.delete();

      Path fifthPath = root.getRelative("fifth");
      fifthPath.createDirectory();
      ContainedCopyingSandboxedSpawn fifth =
          nativeSpawn(fifthPath, files, ImmutableMap.of(), deleter);
      fifth.createFileSystem();
      assertThat(
              new String(
                  fifthPath.getRelative("execroot/input.txt").getInputStream().readAllBytes(),
                  UTF_8))
          .isEqualTo("updated");
      fifth.delete();
    } finally {
      deleter.shutdown();
      SandboxStash.initialize(
          stashBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          new SynchronousTreeDeleter());
    }
  }

  @Test
  public void directoryInputsAreNotStashed() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("clone-directory-stash-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source");
    source.createDirectory();
    Path child = source.getRelative("child.txt");
    FileSystemUtils.writeContent(child, "old".getBytes(UTF_8));
    Path stashBase = root.getRelative("stashes");
    stashBase.createDirectory();
    SandboxStash.initialize(
        stashBase,
        Options.parse(SandboxOptions.class, "--reuse_sandbox_directories").getOptions(),
        new SynchronousTreeDeleter());
    try {
      ImmutableMap<PathFragment, Path> files =
          ImmutableMap.of(PathFragment.create("input"), source);
      Path firstPath = root.getRelative("first");
      firstPath.createDirectory();
      ContainedCopyingSandboxedSpawn first = nativeSpawn(firstPath, files, ImmutableMap.of());
      first.createFileSystem();
      first.delete();
      assertThat(stashBase.getChild(SandboxStash.CLONE_SANDBOX_STASH_BASE).exists()).isFalse();

      FileSystemUtils.writeContent(child, "new".getBytes(UTF_8));
      Path secondPath = root.getRelative("second");
      secondPath.createDirectory();
      ContainedCopyingSandboxedSpawn second = nativeSpawn(secondPath, files, ImmutableMap.of());
      second.createFileSystem();
      assertThat(
              new String(
                  secondPath.getRelative("execroot/input/child.txt").getInputStream().readAllBytes(),
                  UTF_8))
          .isEqualTo("new");
      second.delete();
    } finally {
      SandboxStash.initialize(
          stashBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          new SynchronousTreeDeleter());
    }
  }

  @Test
  public void recreatesMovedOutputDirectoryWithoutRecloningInputs() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("clone-output-stash-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "input".getBytes(UTF_8));
    Path stashBase = root.getRelative("stashes");
    stashBase.createDirectory();
    SandboxStash.initialize(
        stashBase,
        Options.parse(SandboxOptions.class, "--reuse_sandbox_directories").getOptions(),
        new SynchronousTreeDeleter());
    try {
      ImmutableMap<PathFragment, Path> files =
          ImmutableMap.of(PathFragment.create("input.txt"), source);
      SandboxOutputs outputs =
          SandboxOutputs.create(
              ImmutableSet.of(), ImmutableSet.of(PathFragment.create("test.outputs")));
      Path firstPath = root.getRelative("first");
      firstPath.createDirectory();
      ContainedCopyingSandboxedSpawn first =
          nativeSpawn(firstPath, files, ImmutableMap.of(), outputs);
      first.createFileSystem();
      long originalInode = inode(firstPath.getRelative("execroot/input.txt"));
      firstPath.getRelative("execroot/test.outputs").renameTo(root.getRelative("moved-output"));
      first.delete();

      Path secondPath = root.getRelative("second");
      secondPath.createDirectory();
      ContainedCopyingSandboxedSpawn second =
          nativeSpawn(secondPath, files, ImmutableMap.of(), outputs);
      second.createFileSystem();
      assertThat(secondPath.getRelative("execroot/test.outputs").isDirectory()).isTrue();
      assertThat(inode(secondPath.getRelative("execroot/input.txt")))
          .isEqualTo(originalInode);
      second.delete();
    } finally {
      SandboxStash.initialize(
          stashBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          new SynchronousTreeDeleter());
    }
  }

  @Test
  public void failedSetupDoesNotReturnClaimedCloneToStash() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("failed-clone-stash-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "input".getBytes(UTF_8));
    Path stashBase = root.getRelative("stashes");
    stashBase.createDirectory();
    SandboxStash.initialize(
        stashBase,
        Options.parse(SandboxOptions.class, "--reuse_sandbox_directories").getOptions(),
        new SynchronousTreeDeleter());
    try {
      ImmutableMap<PathFragment, Path> files =
          ImmutableMap.of(PathFragment.create("input.txt"), source);
      Path firstPath = root.getRelative("first");
      firstPath.createDirectory();
      ContainedCopyingSandboxedSpawn first = nativeSpawn(firstPath, files, ImmutableMap.of());
      first.createFileSystem();
      long originalInode = inode(firstPath.getRelative("execroot/input.txt"));
      first.delete();

      Path failedPath = root.getRelative("failed");
      failedPath.createDirectory();
      ContainedCopyingSandboxedSpawn failed =
          new ContainedCopyingSandboxedSpawn(
              failedPath,
              failedPath.getRelative("execroot"),
              ImmutableList.of("/bin/true"),
              ImmutableMap.of(),
              new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of()),
              SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
              ImmutableSet.of(),
              new SynchronousTreeDeleter(),
              /* statisticsPath= */ null,
              "Test",
              /* targetLabel= */ null) {
            @Override
            void createInputs(Iterable<PathFragment> inputsToCreate, SandboxInputs inputs)
                throws IOException, InterruptedException {
              super.createInputs(inputsToCreate, inputs);
              throw new IOException("simulated failure after claiming a clone stash");
            }
          };
      assertThrows(IOException.class, failed::createFileSystem);
      failed.delete();

      Path nextPath = root.getRelative("next");
      nextPath.createDirectory();
      ContainedCopyingSandboxedSpawn next = nativeSpawn(nextPath, files, ImmutableMap.of());
      next.createFileSystem();
      assertThat(inode(nextPath.getRelative("execroot/input.txt")))
          .isNotEqualTo(originalInode);
      next.delete();
    } finally {
      SandboxStash.initialize(
          stashBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          new SynchronousTreeDeleter());
    }
  }

  @Test
  public void reusedCloneCreatesNewOutputParentsAfterRemovingScratch() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(TestUtils.tmpDir()).getRelative("changed-clone-outputs-test");
    root.createDirectoryAndParents();
    Path source = root.getRelative("source.txt");
    FileSystemUtils.writeContent(source, "input".getBytes(UTF_8));
    Path stashBase = root.getRelative("stashes");
    stashBase.createDirectory();
    SandboxStash.initialize(
        stashBase,
        Options.parse(SandboxOptions.class, "--reuse_sandbox_directories").getOptions(),
        new SynchronousTreeDeleter());
    try {
      ImmutableMap<PathFragment, Path> files =
          ImmutableMap.of(PathFragment.create("input.txt"), source);
      Path firstPath = root.getRelative("first");
      firstPath.createDirectory();
      ContainedCopyingSandboxedSpawn first =
          nativeSpawn(
              firstPath,
              files,
              ImmutableMap.of(),
              SandboxOutputs.create(
                  ImmutableSet.of(PathFragment.create("old/out.txt")), ImmutableSet.of()));
      first.createFileSystem();
      long originalInode = inode(firstPath.getRelative("execroot/input.txt"));
      firstPath.getRelative("execroot/new/child").createDirectoryAndParents();
      first.delete();

      Path secondPath = root.getRelative("second");
      secondPath.createDirectory();
      ContainedCopyingSandboxedSpawn second =
          nativeSpawn(
              secondPath,
              files,
              ImmutableMap.of(),
              SandboxOutputs.create(
                  ImmutableSet.of(PathFragment.create("new/child/out.txt")), ImmutableSet.of()));
      second.createFileSystem();
      assertThat(secondPath.getRelative("execroot/new/child").isDirectory()).isTrue();
      assertThat(inode(secondPath.getRelative("execroot/input.txt")))
          .isEqualTo(originalInode);
      second.delete();
    } finally {
      SandboxStash.initialize(
          stashBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          new SynchronousTreeDeleter());
    }
  }

  private static long inode(Path path)
      throws NativePosixFilesException {
    return DarwinCloneFiles.stat(path.getPathString(), /* follow= */ false).ino();
  }

  @Test
  public void cloneAllOutputStageUsesPhysicalPrivateBase() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-private-stage-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    actionExecRoot.createDirectoryAndParents();
    PathFragment output = PathFragment.create("result.txt");
    FileSystemUtils.writeContent(actionExecRoot.getRelative(output), "cloned".getBytes(UTF_8));
    Path hostExecRoot = root.getChild("host");
    hostExecRoot.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    Path unrelated = root.getChild("unrelated");
    unrelated.createDirectory();
    privateBase.createSymbolicLink(unrelated.asFragment());
    ContainedCopyingSandboxedSpawn clone = new ContainedCopyingSandboxedSpawn(
        action, actionExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(output), ImmutableSet.of()), ImmutableSet.of(),
        new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
        /* targetLabel= */ null, /* allowStash= */ false,
        /* restrictOutputLinksToStagedOutputs= */ false, privateBase);

    assertThrows(IOException.class, () -> clone.copyOutputs(hostExecRoot));
    assertThat(hostExecRoot.getRelative(output).exists()).isFalse();
    privateBase.delete();
    clone.copyOutputs(hostExecRoot);
    assertThat(FileSystemUtils.readContent(hostExecRoot.getRelative(output), UTF_8))
        .isEqualTo("cloned");
    assertThat(privateBase.isDirectory()).isTrue();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void retainedActionOutputDescriptorCannotMutatePrivatePromotedFile() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-retained-fd-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    actionExecRoot.createDirectoryAndParents();
    PathFragment output = PathFragment.create("result.txt");
    Path source = actionExecRoot.getRelative(output);
    FileSystemUtils.writeContentAsLatin1(source, "cloned\n");
    long sourceInode = inode(source);
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action,
            actionExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(output), ImmutableSet.of()),
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "Test",
            /* targetLabel= */ null,
            /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false,
            privateBase);

    try (OutputStream retained =
        Files.newOutputStream(source.getPathFile().toPath(), StandardOpenOption.APPEND)) {
      clone.copyOutputs(host);
      retained.write("poison".getBytes(UTF_8));
      retained.flush();
      Path published = host.getRelative(output);
      assertThat(inode(published)).isNotEqualTo(sourceInode);
      assertThat(FileSystemUtils.readContent(published, UTF_8)).isEqualTo("cloned\n");
    }
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void actionWritableOutputCannotUsePrivateInlineRename() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-inline-source-guard-").toString())
        .resolveSymbolicLinks();
    Path worker = root.getChild("worker");
    worker.createDirectory();
    Path actionOutput = worker.getChild("out");
    actionOutput.createDirectory();

    assertThrows(
        IllegalArgumentException.class,
        () ->
            new ContainedCopyingSandboxedSpawn(
                worker,
                actionOutput,
                ImmutableList.of(),
                ImmutableMap.of(),
                new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
                SandboxOutputs.create(ImmutableSet.of(PathFragment.create("result.txt")),
                    ImmutableSet.of()),
                ImmutableSet.of(),
                new SynchronousTreeDeleter(),
                /* statisticsPath= */ null,
                "Test",
                /* targetLabel= */ null,
                /* allowStash= */ false,
                /* restrictOutputLinksToStagedOutputs= */ true,
                root,
                /* privateInlineSource= */ true));
  }

  @Test
  public void privateRegularOutputRenameReplacesLeafWithoutFollowingHostSymlink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-rename-").toString())
        .resolveSymbolicLinks();
    Path privateStage = root.getRelative("darwin-clone-private/stage");
    privateStage.createDirectoryAndParents();
    Path staged = privateStage.getChild("result.txt");
    FileSystemUtils.writeContentAsLatin1(staged, "cloned\n");
    long stagedInode = inode(staged);
    Path host = root.getChild("host");
    host.createDirectory();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "host-secret\n");
    Path output = host.getChild("result.txt");
    output.createSymbolicLink(secret.asFragment());

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        privateStage.getPathString(), "result.txt", host.getPathString(), "result.txt"))
        .isTrue();
    assertThat(staged.exists()).isFalse();
    assertThat(output.isSymbolicLink()).isFalse();
    assertThat(inode(output)).isEqualTo(stagedInode);
    assertThat(FileSystemUtils.readContent(output, UTF_8)).isEqualTo("cloned\n");
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("host-secret\n");
  }

  @Test
  public void privateRegularOutputRenameNeverFollowsSourceParents() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-rename-parent-").toString())
        .resolveSymbolicLinks();
    Path privateStage = root.getRelative("darwin-clone-private/stage");
    privateStage.createDirectoryAndParents();
    Path secretParent = root.getChild("secret-parent");
    secretParent.createDirectory();
    FileSystemUtils.writeContentAsLatin1(secretParent.getChild("secret.txt"), "host-secret\n");
    privateStage.getChild("alias").createSymbolicLink(secretParent.asFragment());
    Path host = root.getChild("host");
    host.createDirectory();

    assertThrows(NativePosixFilesException.class,
        () -> ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
            privateStage.getPathString(), "alias/secret.txt", host.getPathString(), "out.txt"));
    assertThat(host.getChild("out.txt").exists()).isFalse();
    assertThat(FileSystemUtils.readContent(secretParent.getChild("secret.txt"), UTF_8))
        .isEqualTo("host-secret\n");
  }

  @Test
  public void privateRegularOutputRenameRejectsSymlinkedStageRoot() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-stage-alias-").toString())
        .resolveSymbolicLinks();
    Path realStage = root.getChild("real-stage");
    realStage.createDirectory();
    FileSystemUtils.writeContentAsLatin1(realStage.getChild("result.txt"), "secret\n");
    Path alias = root.getChild("stage-alias");
    alias.createSymbolicLink(realStage.asFragment());
    Path host = root.getChild("host");
    host.createDirectory();

    assertThrows(NativePosixFilesException.class,
        () -> ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
            alias.getPathString(), "result.txt", host.getPathString(), "result.txt"));
    assertThat(host.getChild("result.txt").exists()).isFalse();
    assertThat(realStage.getChild("result.txt").exists()).isTrue();
  }

  @Test
  public void privateRegularOutputRenameFallsBackWithoutChangingTypeConflict() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-type-conflict-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    stage.createDirectory();
    Path staged = stage.getChild("result");
    FileSystemUtils.writeContentAsLatin1(staged, "cloned\n");
    Path host = root.getChild("host");
    Path directory = host.getChild("result");
    directory.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(directory.getChild("old.txt"), "old\n");

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        stage.getPathString(), "result", host.getPathString(), "result"))
        .isFalse();
    assertThat(FileSystemUtils.readContent(staged, UTF_8)).isEqualTo("cloned\n");
    assertThat(FileSystemUtils.readContent(directory.getChild("old.txt"), UTF_8)).isEqualTo("old\n");
  }

  @Test
  public void privateRegularOutputRenameRejectsLinkedSources() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-linked-source-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    stage.createDirectory();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "host-secret\n");
    Files.createLink(
        java.nio.file.Path.of(stage.getRelative("hardlink.txt").getPathString()),
        java.nio.file.Path.of(secret.getPathString()));
    stage.getChild("symlink.txt").createSymbolicLink(secret.asFragment());
    Path host = root.getChild("host");
    host.createDirectory();

    for (String source : ImmutableList.of("hardlink.txt", "symlink.txt")) {
      assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
          stage.getPathString(), source, host.getPathString(), "output.txt"))
          .isFalse();
      assertThat(host.getChild("output.txt").exists()).isFalse();
    }
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("host-secret\n");
  }

  @Test
  public void privateDirectoryRenameConsumesStagedTree() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-directory-rename-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    Path staged = stage.getRelative("results/nested/file.txt");
    staged.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(staged, "new\n");
    long directoryInode = inode(stage.getChild("results"));
    Path host = root.getChild("host");
    host.createDirectory();

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        stage.getPathString(), "results", host.getPathString(), "results"))
        .isTrue();
    assertThat(stage.getChild("results").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(inode(host.getChild("results"))).isEqualTo(directoryInode);
    assertThat(FileSystemUtils.readContent(host.getRelative("results/nested/file.txt"), UTF_8))
        .isEqualTo("new\n");
    assertThat(stage.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void privateDirectoryRenameRejectsNestedSymlink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-directory-rename-link-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    Path nested = stage.getRelative("results/nested");
    nested.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(nested.getChild("file.txt"), "new\n");
    nested.getChild("link.txt").createSymbolicLink(PathFragment.create("file.txt"));
    Path host = root.getChild("host");
    host.createDirectory();

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        stage.getPathString(), "results", host.getPathString(), "results"))
        .isFalse();
    assertThat(nested.getChild("link.txt").isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContent(nested.getChild("file.txt"), UTF_8)).isEqualTo("new\n");
    assertThat(host.getChild("results").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void privateDirectoryRenameRejectsHardlinkToHostFile() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-directory-rename-hardlink-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    Path staged = stage.getRelative("results/nested/file.txt");
    staged.getParentDirectory().createDirectoryAndParents();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "secret\n");
    Files.createLink(staged.getPathFile().toPath(), secret.getPathFile().toPath());
    Path host = root.getChild("host");
    host.createDirectory();

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        stage.getPathString(), "results", host.getPathString(), "results"))
        .isFalse();
    assertThat(inode(staged)).isEqualTo(inode(secret));
    assertThat(host.getChild("results").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("secret\n");
  }

  @Test
  public void privateDirectoryPromotionConsumesSourceAndStageTree() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-directory-move-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path source = action.getRelative("execroot/results");
    Path nested = source.getRelative("nested/child.txt");
    nested.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(nested, "new\n");
    Path host = root.getChild("host");
    Path old = host.getRelative("results/old.txt");
    old.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(old, "old\n");
    Path privateBase = root.getChild("darwin-clone-private");

    directorySpawn(action, privateBase).copyOutputs(host);

    assertThat(FileSystemUtils.readContent(host.getRelative("results/nested/child.txt"), UTF_8))
        .isEqualTo("new\n");
    assertThat(old.exists()).isFalse();
    assertThat(source.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
    assertThat(host.getDirectoryEntries()).hasSize(1);
  }

  @Test
  public void privateDirectoryPromotionRejectsSymlinkInsideTree() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-directory-link-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path source = action.getRelative("execroot/results");
    source.createDirectoryAndParents();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "secret\n");
    source.getChild("escape").createSymbolicLink(secret.asFragment());
    Path host = root.getChild("host");
    Path old = host.getRelative("results/old.txt");
    old.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(old, "old\n");
    Path privateBase = root.getChild("darwin-clone-private");

    assertThrows(IOException.class, () -> directorySpawn(action, privateBase).copyOutputs(host));

    assertThat(FileSystemUtils.readContent(old, UTF_8)).isEqualTo("old\n");
    assertThat(host.getRelative("results/escape").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(source.getChild("escape").isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("secret\n");
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void privateDirectoryPromotionPreservesInternalHardlinksWithoutHostAliases()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-directory-links-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path source = action.getRelative("execroot/results");
    Path first = source.getChild("first.txt");
    first.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(first, "original\n");
    Path second = source.getRelative("nested/second.txt");
    second.getParentDirectory().createDirectory();
    Files.createLink(second.getPathFile().toPath(), first.getPathFile().toPath());
    Path external = root.getChild("external.txt");
    Files.createLink(external.getPathFile().toPath(), first.getPathFile().toPath());
    long sourceInode = inode(first);
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");

    directorySpawn(action, privateBase).copyOutputs(host);

    Path publishedFirst = host.getRelative("results/first.txt");
    Path publishedSecond = host.getRelative("results/nested/second.txt");
    assertThat(inode(publishedFirst)).isEqualTo(inode(publishedSecond));
    assertThat(inode(publishedFirst)).isNotEqualTo(sourceInode);
    assertThat(inode(external)).isEqualTo(sourceInode);
    FileSystemUtils.writeContentAsLatin1(publishedFirst, "changed\n");
    assertThat(FileSystemUtils.readContent(publishedSecond, UTF_8)).isEqualTo("changed\n");
    assertThat(FileSystemUtils.readContent(external, UTF_8)).isEqualTo("original\n");
    assertThat(source.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void privateDirectoryFallbackMatchesOrdinaryPromotionForContainedSymlink()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-directory-parity-").toString())
        .resolveSymbolicLinks();
    for (boolean protectedStage : new boolean[] {false, true}) {
      String name = protectedStage ? "private" : "ordinary";
      Path action = root.getRelative(name + "/darwin-sandbox/1");
      Path source = action.getRelative("execroot/results");
      Path nested = source.getRelative("nested/file.txt");
      nested.getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(nested, "new\n");
      source.getRelative("nested/link.txt").createSymbolicLink(PathFragment.create("file.txt"));
      source.getChild("empty").createDirectory();
      Path host = root.getRelative(name + "/host");
      Path old = host.getRelative("results/old.txt");
      old.getParentDirectory().createDirectoryAndParents();
      FileSystemUtils.writeContentAsLatin1(old, "old\n");
      Path privateBase = protectedStage ? root.getRelative(name + "/private-stage") : null;
      directorySpawn(action, privateBase).copyOutputs(host);

      assertThat(FileSystemUtils.readContent(host.getRelative("results/nested/file.txt"), UTF_8))
          .isEqualTo("new\n");
      assertThat(host.getRelative("results/nested/link.txt").readSymbolicLink())
          .isEqualTo(PathFragment.create("file.txt"));
      assertThat(host.getRelative("results/empty").isDirectory()).isTrue();
      assertThat(old.exists()).isFalse();
      assertThat(source.exists(Symlinks.NOFOLLOW)).isFalse();
      if (privateBase != null) {
        assertThat(privateBase.getDirectoryEntries()).isEmpty();
      }
    }
  }

  @Test
  public void privateDirectoryFallbackPublishesLateNestedSymlink() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-late-symlink-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path source = action.getRelative("execroot/results");
    Path nested = source.getChild("nested");
    nested.createDirectoryAndParents();
    for (int i = 0; i < 256; i++) {
      FileSystemUtils.writeContentAsLatin1(nested.getChild("file-" + i + ".txt"), "new\n");
    }
    nested.getChild("link.txt").createSymbolicLink(PathFragment.create("file-255.txt"));
    Path host = root.getChild("host");
    host.createDirectory();

    assertThat(ContainedCopyingSandboxedSpawn.promotePrivateStagedOutput(
        source.getParentDirectory().getPathString(), "results", host.getPathString(), "results"))
        .isFalse();
    assertThat(host.getChild("results").exists(Symlinks.NOFOLLOW)).isFalse();
    directorySpawn(action, root.getChild("private-stage")).copyOutputs(host);

    assertThat(FileSystemUtils.readContent(host.getRelative("results/nested/file-0.txt"), UTF_8))
        .isEqualTo("new\n");
    assertThat(host.getRelative("results/nested/link.txt").readSymbolicLink())
        .isEqualTo(PathFragment.create("file-255.txt"));
    assertThat(source.exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void rollbackMovesPublishedOutputAsideWhenOriginalStagePathIsOccupied()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-rollback-collision-").toString())
        .resolveSymbolicLinks();
    Path stage = root.getChild("stage");
    Path surviving = stage.getChild("first");
    surviving.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(surviving.getChild("source.txt"), "source\n");
    Path host = root.getChild("host");
    Path published = host.getChild("first");
    published.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(published.getChild("output.txt"), "published\n");

    assertThrows(NativePosixFilesException.class, () ->
        ContainedCopyingSandboxedSpawn.movePromotedOutput(
            host.getPathString(), "first", stage.getPathString(), "first"));
    assertThat(ContainedCopyingSandboxedSpawn.movePromotedOutput(
        host.getPathString(), "first", stage.getPathString(), ".rollback-first"))
        .isTrue();
    assertThat(published.exists()).isFalse();
    assertThat(FileSystemUtils.readContent(surviving.getChild("source.txt"), UTF_8))
        .isEqualTo("source\n");
    assertThat(FileSystemUtils.readContent(stage.getRelative(".rollback-first/output.txt"), UTF_8))
        .isEqualTo("published\n");
    assertThat(stage.getDirectoryEntries()).hasSize(2);
  }

  @Test
  public void outputMoveRejectsLossyPathEncoding() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-encoding-").toString())
        .resolveSymbolicLinks();
    Path host = root.getChild("host");
    Path stage = root.getChild("stage");
    host.createDirectory();
    stage.createDirectory();
    FileSystemUtils.writeContentAsLatin1(host.getChild("a?"), "untouched");

    Exception error = assertThrows(Exception.class, () ->
        ContainedCopyingSandboxedSpawn.movePromotedOutput(
            host.getPathString(), "a\u0100", stage.getPathString(), "a?"));
    assertThat(error.getMessage().contains("Latin-1 coder")
        || error.getMessage().contains("invalid output path encoding")).isTrue();
    assertThat(FileSystemUtils.readContentAsLatin1(host.getChild("a?"))).isEqualTo("untouched");
    assertThat(stage.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void failedPromotionRestoresClonedOutputForRetry() throws Exception {
    assertPromotedOutputSurvivesFailedCopy(/* protectedStage= */ false);
  }

  @Test
  public void failedPrivatePromotionRestoresClonedOutputForRetry() throws Exception {
    assertPromotedOutputSurvivesFailedCopy(/* protectedStage= */ true);
  }

  @Test
  public void failedRestoreRetainsPrivateStageAndReportsRecoveryPaths() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-retain-stage-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    PathFragment result = PathFragment.create("nested/result.txt");
    PathFragment invalid = PathFragment.create("invalid.txt");
    Path sourceParent = actionExecRoot.getChild("nested");
    sourceParent.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(actionExecRoot.getRelative(result), "new output\n");
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "secret\n");
    actionExecRoot.getRelative(invalid).createSymbolicLink(secret.asFragment());
    Path outside = root.getChild("outside");
    outside.createDirectory();
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, actionExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(result, invalid), ImmutableSet.of()),
            ImmutableSet.of(), new SynchronousTreeDeleter(), /* statisticsPath= */ null,
            "Test", /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          protected String readLink(Path link) throws IOException {
            sourceParent.renameTo(root.getChild("displaced"));
            sourceParent.createSymbolicLink(outside.asFragment());
            return super.readLink(link);
          }
        };

    IOException error = assertThrows(IOException.class, () -> clone.copyOutputs(host));

    assertThat(privateBase.getDirectoryEntries()).hasSize(1);
    Path retained = privateBase.getDirectoryEntries().iterator().next();
    Path stagedResult = retained.getRelative(result);
    assertThat(FileSystemUtils.readContent(stagedResult, UTF_8)).isEqualTo("new output\n");
    assertThat(actionExecRoot.getRelative(invalid).isSymbolicLink()).isTrue();
    assertThat(host.getDirectoryEntries()).isEmpty();
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("secret\n");
    assertThat(error.getSuppressed()).hasLength(2);
    assertThat(error.getSuppressed()[0]).hasMessageThat().contains(stagedResult.getPathString());
    assertThat(error.getSuppressed()[0]).hasMessageThat()
        .contains(actionExecRoot.getRelative(result).getPathString());
    assertThat(error.getSuppressed()[0].getCause())
        .isInstanceOf(NativePosixFilesException.class);
    assertThat(error.getSuppressed()[1]).hasMessageThat().contains(retained.getPathString());
  }

  @Test
  public void missingStagedOutputDuringRestoreRetainsStage() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-missing-stage-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    actionExecRoot.createDirectoryAndParents();
    PathFragment output = PathFragment.create("invalid.txt");
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "secret\n");
    actionExecRoot.getRelative(output).createSymbolicLink(secret.asFragment());
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, actionExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(output), ImmutableSet.of()),
            ImmutableSet.of(), new SynchronousTreeDeleter(), /* statisticsPath= */ null,
            "Test", /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          protected String readLink(Path link) throws IOException {
            link.delete();
            return secret.getPathString();
          }
        };

    IOException error = assertThrows(IOException.class, () -> clone.copyOutputs(host));

    assertThat(privateBase.getDirectoryEntries()).hasSize(1);
    Path retained = privateBase.getDirectoryEntries().iterator().next();
    assertThat(error.getSuppressed()).hasLength(2);
    assertThat(error.getSuppressed()[0]).hasMessageThat().contains("staged output missing");
    assertThat(error.getSuppressed()[0]).hasMessageThat()
        .contains(retained.getRelative(output).getPathString());
    assertThat(error.getSuppressed()[1]).hasMessageThat().contains(retained.getPathString());
    assertThat(host.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void independentOutputsStageConcurrentlyAndPublish() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-parallel-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    SandboxOutputs declared = eightOutputFiles(action.getChild("execroot"));
    Path host = root.getChild("host");
    host.createDirectory();
    FileSystemUtils.writeContentAsLatin1(host.getChild("out-0.txt"), "old\n");
    Path privateBase = root.getChild("darwin-clone-private");
    CountDownLatch started = new CountDownLatch(2);
    CountDownLatch release = new CountDownLatch(1);
    AtomicInteger active = new AtomicInteger();
    AtomicInteger peak = new AtomicInteger();
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, action.getChild("execroot"), ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          boolean stageClonedOutput(
              String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
              throws IOException {
            int count = active.incrementAndGet();
            peak.accumulateAndGet(count, Math::max);
            started.countDown();
            try {
              awaitRelease(release);
              return super.stageClonedOutput(sourceRoot, stageRoot, output);
            } finally {
              active.decrementAndGet();
            }
          }
        };
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread publisher = Thread.startVirtualThread(() -> {
      try {
        clone.copyOutputs(host);
      } catch (Throwable e) {
        failure.set(e);
      }
    });
    try {
      assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();
      assertThat(peak.get()).isAtLeast(2);
    } finally {
      release.countDown();
      publisher.join(10000);
    }
    assertThat(publisher.isAlive()).isFalse();
    assertThat(failure.get()).isNull();
    for (int i = 0; i < 8; i++) {
      PathFragment name = PathFragment.create("out-" + i + ".txt");
      assertThat(FileSystemUtils.readContent(host.getRelative(name), UTF_8))
          .isEqualTo("new " + i + "\n");
    }
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void parallelStageErrorWaitsForWorkerBeforeRestoringEveryOutput() throws Exception {
    assertParallelStageFailureWaitsForWorker(/* fatal= */ false);
  }

  @Test
  public void parallelStageFatalErrorWaitsForWorkerBeforeRestoringEveryOutput() throws Exception {
    assertParallelStageFailureWaitsForWorker(/* fatal= */ true);
  }

  private static void assertParallelStageFailureWaitsForWorker(boolean fatal) throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-parallel-fail-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    SandboxOutputs declared = eightOutputFiles(action.getChild("execroot"));
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    CountDownLatch slowStarted = new CountDownLatch(1);
    CountDownLatch failureReached = new CountDownLatch(1);
    CountDownLatch release = new CountDownLatch(1);
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, action.getChild("execroot"), ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          boolean stageClonedOutput(
              String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
              throws IOException {
            if (output.getKey().getPathString().equals("out-0.txt")) {
              slowStarted.countDown();
              awaitRelease(release);
            } else if (output.getKey().getPathString().equals("out-1.txt")) {
              try {
                if (!slowStarted.await(5, TimeUnit.SECONDS)) {
                  throw new IOException("Slow stage never started");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted waiting for slow stage", e);
              }
              failureReached.countDown();
              if (fatal) {
                throw new AssertionError("Injected parallel stage failure");
              }
              throw new IOException("Injected parallel stage failure");
            }
            return super.stageClonedOutput(sourceRoot, stageRoot, output);
          }
        };
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread publisher = Thread.startVirtualThread(() -> {
      try {
        clone.copyOutputs(host);
      } catch (Throwable e) {
        failure.set(e);
      }
    });
    try {
      assertThat(failureReached.await(5, TimeUnit.SECONDS)).isTrue();
      assertThat(publisher.isAlive()).isTrue();
    } finally {
      release.countDown();
      publisher.join(10000);
    }
    assertThat(publisher.isAlive()).isFalse();
    assertThat(failure.get()).isInstanceOf(fatal ? AssertionError.class : IOException.class);
    assertThat(failure.get()).hasMessageThat().contains("Injected parallel stage failure");
    assertAllOriginalOutputsRestored(action.getChild("execroot"), host, privateBase);
  }

  @Test
  public void parallelStagingFinishesBeforeValidationFailureAndRestoresOutputs() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-parallel-validate-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    SandboxOutputs declared = eightOutputFiles(actionExecRoot);
    Path invalid = actionExecRoot.getChild("out-7.txt");
    invalid.delete();
    Path secret = root.getChild("secret.txt");
    FileSystemUtils.writeContentAsLatin1(secret, "secret\n");
    invalid.createSymbolicLink(secret.asFragment());
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, actionExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase);

    assertThrows(IOException.class, () -> clone.copyOutputs(host));

    for (int i = 0; i < 7; i++) {
      assertThat(FileSystemUtils.readContent(actionExecRoot.getChild("out-" + i + ".txt"), UTF_8))
          .isEqualTo("new " + i + "\n");
    }
    assertThat(invalid.isSymbolicLink()).isTrue();
    assertThat(FileSystemUtils.readContent(secret, UTF_8)).isEqualTo("secret\n");
    assertThat(host.getDirectoryEntries()).isEmpty();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void parallelStageInterruptionWaitsForWorkersBeforeRollback() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-parallel-interrupt-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    SandboxOutputs declared = eightOutputFiles(action.getChild("execroot"));
    Path host = root.getChild("host");
    host.createDirectory();
    Path privateBase = root.getChild("darwin-clone-private");
    CountDownLatch started = new CountDownLatch(2);
    CountDownLatch release = new CountDownLatch(1);
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, action.getChild("execroot"), ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          boolean stageClonedOutput(
              String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
              throws IOException {
            started.countDown();
            awaitRelease(release);
            return super.stageClonedOutput(sourceRoot, stageRoot, output);
          }
        };
    AtomicReference<Throwable> failure = new AtomicReference<>();
    AtomicBoolean interrupted = new AtomicBoolean();
    Thread publisher = Thread.startVirtualThread(() -> {
      try {
        clone.copyOutputs(host);
      } catch (Throwable e) {
        failure.set(e);
        interrupted.set(Thread.currentThread().isInterrupted());
      }
    });
    try {
      assertThat(started.await(5, TimeUnit.SECONDS)).isTrue();
      publisher.interrupt();
      assertThat(publisher.isAlive()).isTrue();
    } finally {
      release.countDown();
      publisher.join(10000);
    }
    assertThat(publisher.isAlive()).isFalse();
    assertThat(failure.get()).isInstanceOf(InterruptedException.class);
    assertThat(interrupted.get()).isTrue();
    assertAllOriginalOutputsRestored(action.getChild("execroot"), host, privateBase);
  }

  @Test
  public void parallelPublicationFailureWaitsForWorkerAndRestoresEveryBackup() throws Exception {
    assertParallelPublicationFailureWaitsForWorker(/* fatal= */ false);
  }

  @Test
  public void parallelPublicationRestoresBackupWhenPromotionHasNotStarted() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-publish-backup-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path execRoot = action.getChild("execroot");
    SandboxOutputs declared = eightOutputFiles(execRoot);
    Path host = root.getChild("host");
    host.createDirectory();
    writePreviousOutputs(host);
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, execRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          void beforeOutputPromotion(PathFragment path) throws IOException {
            if (path.getPathString().equals("out-1.txt")) {
              assertThat(host.getChild("out-1.txt").exists()).isFalse();
              throw new IOException("Injected failure after backup");
            }
          }
        };

    IOException failure = assertThrows(IOException.class, () -> clone.copyOutputs(host));

    assertThat(failure).hasMessageThat().contains("Injected failure after backup");
    assertPreviousOutputsAndSourcesRestored(execRoot, host, privateBase);
  }

  @Test
  public void committedOutputSurvivesBackupCleanupFailure() throws Exception {
    assertCommittedOutputSurvivesCleanupFailure(/* failBackup= */ true);
  }

  @Test
  public void committedOutputSurvivesStageCleanupFailure() throws Exception {
    assertCommittedOutputSurvivesCleanupFailure(/* failBackup= */ false);
  }

  private static void assertCommittedOutputSurvivesCleanupFailure(boolean failBackup)
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-committed-cleanup-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path execRoot = action.getChild("execroot");
    execRoot.createDirectoryAndParents();
    PathFragment output = PathFragment.create("result.txt");
    FileSystemUtils.writeContentAsLatin1(execRoot.getRelative(output), "new\n");
    Path host = root.getChild("host");
    host.createDirectory();
    FileSystemUtils.writeContentAsLatin1(host.getRelative(output), "old\n");
    Path privateBase = root.getChild("darwin-clone-private");
    AtomicReference<Path> retained = new AtomicReference<>();
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, execRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(),
            SandboxOutputs.create(ImmutableSet.of(output), ImmutableSet.of()),
            ImmutableSet.of(), new SynchronousTreeDeleter(), /* statisticsPath= */ null,
            "Test", /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          void cleanupPublishedBackup(String targetRoot, PathFragment backupRoot)
              throws NativePosixFilesException {
            if (!failBackup) {
              super.cleanupPublishedBackup(targetRoot, backupRoot);
              return;
            }
            retained.set(host.getRelative(backupRoot));
            throw new NativePosixFilesException(
                "Injected backup cleanup failure", NativePosixFilesException.PosixError.OTHER);
          }

          @Override
          void cleanupPublishedStage(Path stageRoot) throws NativePosixFilesException {
            if (failBackup) {
              super.cleanupPublishedStage(stageRoot);
              return;
            }
            retained.set(stageRoot);
            throw new NativePosixFilesException(
                "Injected stage cleanup failure", NativePosixFilesException.PosixError.OTHER);
          }
        };

    clone.copyOutputs(host);

    assertThat(FileSystemUtils.readContent(host.getRelative(output), UTF_8)).isEqualTo("new\n");
    assertThat(retained.get().exists(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void parallelPublicationFallsBackForExternallyLinkedStageFile() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-publish-link-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path execRoot = action.getChild("execroot");
    SandboxOutputs declared = eightOutputFiles(execRoot);
    Path host = root.getChild("host");
    host.createDirectory();
    writePreviousOutputs(host);
    Path privateBase = root.getChild("darwin-clone-private");
    Path external = root.getChild("external.txt");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, execRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          boolean stageClonedOutput(
              String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
              throws IOException {
            boolean staged = super.stageClonedOutput(sourceRoot, stageRoot, output);
            if (staged && output.getKey().getPathString().equals("out-0.txt")) {
              Files.createLink(
                  external.getPathFile().toPath(),
                  stageRoot.getRelative(output.getKey()).getPathFile().toPath());
            }
            return staged;
          }
        };

    clone.copyOutputs(host);

    assertThat(inode(host.getChild("out-0.txt"))).isNotEqualTo(inode(external));
    FileSystemUtils.writeContentAsLatin1(host.getChild("out-0.txt"), "changed\n");
    assertThat(FileSystemUtils.readContent(external, UTF_8)).isEqualTo("new 0\n");
    for (int i = 1; i < 8; i++) {
      assertThat(FileSystemUtils.readContent(host.getChild("out-" + i + ".txt"), UTF_8))
          .isEqualTo("new " + i + "\n");
    }
    assertThat(host.getDirectoryEntries()).hasSize(8);
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void parallelPublicationFatalErrorWaitsForWorkerAndRestoresEveryBackup()
      throws Exception {
    assertParallelPublicationFailureWaitsForWorker(/* fatal= */ true);
  }

  private static void assertParallelPublicationFailureWaitsForWorker(boolean fatal)
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-publish-fail-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path execRoot = action.getChild("execroot");
    SandboxOutputs declared = eightOutputFiles(execRoot);
    Path host = root.getChild("host");
    host.createDirectory();
    writePreviousOutputs(host);
    Path privateBase = root.getChild("darwin-clone-private");
    CountDownLatch slowPublished = new CountDownLatch(1);
    CountDownLatch failureReached = new CountDownLatch(1);
    CountDownLatch release = new CountDownLatch(1);
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, execRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          void afterOutputPublished(PathFragment path) throws IOException {
            if (path.getPathString().equals("out-0.txt")) {
              slowPublished.countDown();
              awaitRelease(release);
            } else if (path.getPathString().equals("out-1.txt")) {
              try {
                if (!slowPublished.await(5, TimeUnit.SECONDS)) {
                  throw new IOException("Slow publication never started");
                }
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted waiting for slow publication", e);
              }
              failureReached.countDown();
              if (fatal) {
                throw new AssertionError("Injected publication failure");
              }
              throw new IOException("Injected publication failure");
            }
          }
        };
    AtomicReference<Throwable> failure = new AtomicReference<>();
    Thread publisher = Thread.startVirtualThread(() -> {
      try {
        clone.copyOutputs(host);
      } catch (Throwable e) {
        failure.set(e);
      }
    });
    try {
      assertThat(failureReached.await(5, TimeUnit.SECONDS)).isTrue();
      assertThat(publisher.isAlive()).isTrue();
      assertThat(privateBase.getDirectoryEntries()).hasSize(1);
    } finally {
      release.countDown();
      publisher.join(10000);
    }
    assertThat(publisher.isAlive()).isFalse();
    assertThat(failure.get()).isInstanceOf(fatal ? AssertionError.class : IOException.class);
    assertThat(failure.get()).hasMessageThat().contains("Injected publication failure");
    assertPreviousOutputsAndSourcesRestored(execRoot, host, privateBase);
  }

  @Test
  public void parallelPublicationInterruptionWaitsForWorkerAndRestoresEveryBackup()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-publish-interrupt-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path execRoot = action.getChild("execroot");
    SandboxOutputs declared = eightOutputFiles(execRoot);
    Path host = root.getChild("host");
    host.createDirectory();
    writePreviousOutputs(host);
    Path privateBase = root.getChild("darwin-clone-private");
    CountDownLatch published = new CountDownLatch(1);
    CountDownLatch release = new CountDownLatch(1);
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, execRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
            new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
            /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
          @Override
          void afterOutputPublished(PathFragment path) throws IOException {
            if (path.getPathString().equals("out-0.txt")) {
              published.countDown();
              awaitRelease(release);
            }
          }
        };
    AtomicReference<Throwable> failure = new AtomicReference<>();
    AtomicBoolean interrupted = new AtomicBoolean();
    Thread publisher = Thread.startVirtualThread(() -> {
      try {
        clone.copyOutputs(host);
      } catch (Throwable e) {
        failure.set(e);
        interrupted.set(Thread.currentThread().isInterrupted());
      }
    });
    try {
      assertThat(published.await(5, TimeUnit.SECONDS)).isTrue();
      publisher.interrupt();
      assertThat(publisher.isAlive()).isTrue();
      assertThat(privateBase.getDirectoryEntries()).hasSize(1);
    } finally {
      release.countDown();
      publisher.join(10000);
    }
    assertThat(publisher.isAlive()).isFalse();
    assertThat(failure.get()).isInstanceOf(InterruptedException.class);
    assertThat(interrupted.get()).isTrue();
    assertPreviousOutputsAndSourcesRestored(execRoot, host, privateBase);
  }

  private static void writePreviousOutputs(Path host) throws IOException {
    for (int i = 0; i < 8; i++) {
      FileSystemUtils.writeContentAsLatin1(host.getChild("out-" + i + ".txt"), "old " + i + "\n");
    }
  }

  private static void assertPreviousOutputsAndSourcesRestored(
      Path execRoot, Path host, Path privateBase) throws IOException {
    for (int i = 0; i < 8; i++) {
      assertThat(FileSystemUtils.readContent(execRoot.getChild("out-" + i + ".txt"), UTF_8))
          .isEqualTo("new " + i + "\n");
      assertThat(FileSystemUtils.readContent(host.getChild("out-" + i + ".txt"), UTF_8))
          .isEqualTo("old " + i + "\n");
    }
    assertThat(host.getDirectoryEntries()).hasSize(8);
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void overlappingOrSmallOutputSetsStageSequentially() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    for (String overlap : ImmutableList.of("source", "destination", "case", "small")) {
      Path root = fs.getPath(Files.createTempDirectory("clone-output-overlap-").toString())
          .resolveSymbolicLinks();
      Path action = root.getRelative("darwin-sandbox/1");
      ImmutableMap.Builder<PathFragment, PathFragment> paths = ImmutableMap.builder();
      for (int i = 0; i < (overlap.equals("small") ? 2 : 8); i++) {
        String destination =
            i == 1 && overlap.equals("destination")
                ? "out-0/child"
                : i == 1 && overlap.equals("case") ? "OUT-0" : "out-" + i;
        String source = i == 1 && overlap.equals("source") ? "src-0/child" : "src-" + i;
        paths.put(PathFragment.create(destination), PathFragment.create(source));
      }
      SandboxOutputs declared = SandboxOutputs.create(paths.buildOrThrow(), ImmutableMap.of());
      Path host = root.getChild("host");
      host.createDirectory();
      Path privateBase = root.getChild("darwin-clone-private");
      AtomicReference<Thread> stagingThread = new AtomicReference<>();
      ContainedCopyingSandboxedSpawn clone =
          new ContainedCopyingSandboxedSpawn(
              action, action.getChild("execroot"), ImmutableList.of("/bin/true"), ImmutableMap.of(),
              SandboxInputs.getEmptyInputs(), declared, ImmutableSet.of(),
              new SynchronousTreeDeleter(), /* statisticsPath= */ null, "Test",
              /* targetLabel= */ null, /* allowStash= */ false,
              /* restrictOutputLinksToStagedOutputs= */ false, privateBase) {
            @Override
            boolean stageClonedOutput(
                String sourceRoot, Path stageRoot, Map.Entry<PathFragment, PathFragment> output)
                throws IOException {
              stagingThread.set(Thread.currentThread());
              throw new IOException("Sequential staging probe");
            }
          };

      IOException error = assertThrows(IOException.class, () -> clone.copyOutputs(host));
      assertThat(error).hasMessageThat().contains("Sequential staging probe");
      assertThat(stagingThread.get()).isSameInstanceAs(Thread.currentThread());
      assertThat(privateBase.getDirectoryEntries()).isEmpty();
    }
  }

  private static SandboxOutputs eightOutputFiles(Path execRoot) throws IOException {
    execRoot.createDirectoryAndParents();
    ImmutableSet.Builder<PathFragment> paths = ImmutableSet.builder();
    for (int i = 0; i < 8; i++) {
      PathFragment output = PathFragment.create("out-" + i + ".txt");
      FileSystemUtils.writeContentAsLatin1(execRoot.getRelative(output), "new " + i + "\n");
      paths.add(output);
    }
    return SandboxOutputs.create(paths.build(), ImmutableSet.of());
  }

  private static void assertAllOriginalOutputsRestored(Path execRoot, Path host, Path privateBase)
      throws IOException {
    for (int i = 0; i < 8; i++) {
      assertThat(FileSystemUtils.readContent(execRoot.getChild("out-" + i + ".txt"), UTF_8))
          .isEqualTo("new " + i + "\n");
    }
    assertThat(host.getDirectoryEntries()).isEmpty();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  private static void awaitRelease(CountDownLatch release) throws IOException {
    try {
      if (!release.await(10, TimeUnit.SECONDS)) {
        throw new IOException("Timed out waiting to finish staging");
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IOException("Interrupted waiting to finish staging", e);
    }
  }

  @Test
  public void failedDirectoryPromotionRestoresOldOutputForRetry()
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-directory-retry-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    actionExecRoot.createDirectoryAndParents();
    PathFragment first = PathFragment.create("first");
    PathFragment second = PathFragment.create("bad/second");
    Path source = actionExecRoot.getRelative(first);
    Path locked = source.getChild("locked");
    locked.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(locked.getChild("new.txt"), "new\n");
    locked.setWritable(false);
    actionExecRoot.getRelative(second).createDirectoryAndParents();
    Path host = root.getChild("host");
    Path old = host.getRelative("first/old.txt");
    old.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(old, "old\n");
    Path secret = root.getChild("secret");
    secret.createDirectory();
    host.getChild("bad").createSymbolicLink(secret.asFragment());
    Path privateBase = root.getChild("darwin-clone-private");
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action, actionExecRoot, ImmutableList.of("/bin/true"), ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(
                ImmutableMap.of(), ImmutableMap.<PathFragment, PathFragment>builder()
                    .put(first, first).put(second, second).buildOrThrow()),
            ImmutableSet.of(), new SynchronousTreeDeleter(), /* statisticsPath= */ null,
            "Test", /* targetLabel= */ null, /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false, privateBase);

    assertThrows(IOException.class, () -> clone.copyOutputs(host));
    assertThat(FileSystemUtils.readContent(old, UTF_8)).isEqualTo("old\n");
    assertThat(FileSystemUtils.readContent(source.getRelative("locked/new.txt"), UTF_8))
        .isEqualTo("new\n");
    assertThat(secret.getDirectoryEntries()).isEmpty();
    locked.setWritable(true);
    for (Path stage : privateBase.getDirectoryEntries()) {
      Path stagedLocked = stage.getRelative("first/locked");
      if (stagedLocked.isDirectory()) {
        stagedLocked.setWritable(true);
      }
      stage.deleteTree();
    }
    host.getChild("bad").delete();
    clone.copyOutputs(host);
    assertThat(FileSystemUtils.readContent(host.getRelative("first/locked/new.txt"), UTF_8))
        .isEqualTo("new\n");
    assertThat(old.exists()).isFalse();
    assertThat(source.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(privateBase.getDirectoryEntries()).isEmpty();
  }

  private static ContainedCopyingSandboxedSpawn directorySpawn(Path action, Path privateBase) {
    PathFragment output = PathFragment.create("results");
    return new ContainedCopyingSandboxedSpawn(
        action,
        action.getChild("execroot"),
        ImmutableList.of("/bin/true"),
        ImmutableMap.of(),
        new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of(output)),
        ImmutableSet.of(),
        new SynchronousTreeDeleter(),
        /* statisticsPath= */ null,
        "Test",
        /* targetLabel= */ null,
        /* allowStash= */ false,
        /* restrictOutputLinksToStagedOutputs= */ false,
        privateBase);
  }

  private static void assertPromotedOutputSurvivesFailedCopy(boolean protectedStage)
      throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    FileSystem fs = new UnixFileSystem(DigestHashFunction.SHA256, "");
    Path root = fs.getPath(Files.createTempDirectory("clone-output-retry-").toString())
        .resolveSymbolicLinks();
    Path action = root.getRelative("darwin-sandbox/1");
    Path actionExecRoot = action.getChild("execroot");
    actionExecRoot.createDirectoryAndParents();
    PathFragment first = PathFragment.create("first.txt");
    PathFragment second = PathFragment.create("bad/second.txt");
    FileSystemUtils.writeContentAsLatin1(actionExecRoot.getRelative(first), "new-first\n");
    actionExecRoot.getChild("bad").createDirectory();
    FileSystemUtils.writeContentAsLatin1(actionExecRoot.getRelative(second), "new-second\n");
    Path host = root.getChild("host");
    host.createDirectory();
    FileSystemUtils.writeContentAsLatin1(host.getRelative(first), "old-first\n");
    Path secret = root.getChild("secret");
    secret.createDirectory();
    host.getChild("bad").createSymbolicLink(secret.asFragment());
    Path privateBase = protectedStage ? root.getChild("darwin-clone-private") : null;
    ContainedCopyingSandboxedSpawn clone =
        new ContainedCopyingSandboxedSpawn(
            action,
            actionExecRoot,
            ImmutableList.of("/bin/true"),
            ImmutableMap.of(),
            new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
            SandboxOutputs.create(ImmutableSet.of(first, second), ImmutableSet.of()),
            ImmutableSet.of(),
            new SynchronousTreeDeleter(),
            /* statisticsPath= */ null,
            "Test",
            /* targetLabel= */ null,
            /* allowStash= */ false,
            /* restrictOutputLinksToStagedOutputs= */ false,
            privateBase);

    assertThrows(IOException.class, () -> clone.copyOutputs(host));
    assertThat(FileSystemUtils.readContent(host.getRelative(first), UTF_8)).isEqualTo("old-first\n");
    assertThat(FileSystemUtils.readContent(actionExecRoot.getRelative(first), UTF_8))
        .isEqualTo("new-first\n");
    assertThat(FileSystemUtils.readContent(actionExecRoot.getRelative(second), UTF_8))
        .isEqualTo("new-second\n");
    assertThat(secret.getDirectoryEntries()).isEmpty();
    assertThat(host.getDirectoryEntries()).hasSize(2);

    host.getChild("bad").delete();
    clone.copyOutputs(host);
    assertThat(FileSystemUtils.readContent(host.getRelative(first), UTF_8)).isEqualTo("new-first\n");
    assertThat(FileSystemUtils.readContent(host.getRelative(second), UTF_8))
        .isEqualTo("new-second\n");
    assertThat(host.getDirectoryEntries()).hasSize(2);
    if (privateBase != null) {
      assertThat(privateBase.getDirectoryEntries()).isEmpty();
    }
  }

  private static ContainedCopyingSandboxedSpawn nativeSpawn(
      Path path,
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks) {
    return nativeSpawn(path, files, symlinks, new SynchronousTreeDeleter());
  }

  private static ContainedCopyingSandboxedSpawn nativeSpawn(
      Path path,
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks,
      TreeDeleter treeDeleter) {
    return nativeSpawn(
        path,
        files,
        symlinks,
        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
        treeDeleter);
  }

  private static ContainedCopyingSandboxedSpawn nativeSpawn(
      Path path,
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks,
      SandboxOutputs outputs) {
    return nativeSpawn(path, files, symlinks, outputs, new SynchronousTreeDeleter());
  }

  private static ContainedCopyingSandboxedSpawn nativeSpawn(
      Path path,
      ImmutableMap<PathFragment, Path> files,
      ImmutableMap<PathFragment, PathFragment> symlinks,
      SandboxOutputs outputs,
      TreeDeleter treeDeleter) {
    return new ContainedCopyingSandboxedSpawn(
        path,
        path.getRelative("execroot"),
        ImmutableList.of("/bin/true"),
        ImmutableMap.of(),
        new SandboxInputs(files, ImmutableMap.of(), symlinks),
        outputs,
        ImmutableSet.of(),
        treeDeleter,
        /* statisticsPath= */ null,
        "Test",
        /* targetLabel= */ null);
  }
}
