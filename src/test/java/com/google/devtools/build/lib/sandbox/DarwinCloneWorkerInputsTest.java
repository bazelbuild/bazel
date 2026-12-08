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

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputs.WorkspaceSource;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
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
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Native input replacement tests on APFS, with no live worker. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerInputsTest {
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
            .getPath(Files.createTempDirectory(tmp, "clone-worker-inputs-").toString())
            .resolveSymbolicLinks();
    workerRoot = root.getChild("worker");
    workerRoot.createDirectory();
    privateExecRoot = workerRoot.getRelative("execroot/workspace");
    hostExecRoot = root.getChild("host");
    hostExecRoot.createDirectory();
  }

  private void refresh(SandboxInputs inputs) throws IOException, InterruptedException {
    refresh(inputs, true);
  }

  private void refresh(SandboxInputs inputs, boolean workerStoppedAndReaped)
      throws IOException, InterruptedException {
    DarwinCloneWorkerInputs.refreshAfterWorkerExit(
        workerRoot,
        privateExecRoot,
        hostExecRoot,
        inputs,
        SandboxOutputs.create(ImmutableMap.of(), ImmutableMap.of()),
        workerStoppedAndReaped);
  }

  private static SandboxInputs files(PathFragment name, Path source) {
    return new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
  }

  @Test
  public void trustedStageRejectsLinksBeforeSkippingGenericScan() throws Exception {
    Path worker = liveWorker();
    SandboxInputs inputs = new SandboxInputs(
        ImmutableMap.of(), ImmutableMap.of(),
        ImmutableMap.of(PathFragment.create("alias"), PathFragment.create("../outside")));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerInputs.stageForTrustedWorkerWithWorkspaceSources(
            worker.getParentDirectory(), worker, hostExecRoot, inputs, ImmutableMap.of()));
    assertThat(stages(worker)).isEmpty();
  }

  @Test
  public void trustedStageRejectsVirtualInputsBeforeSkippingGenericScan() throws Exception {
    Path worker = liveWorker();
    VirtualActionInput virtual = new VirtualActionInput() {
      @Override
      public String getExecPathString() {
        return "virtual.txt";
      }

      @Override
      public PathFragment getExecPath() {
        return PathFragment.create(getExecPathString());
      }

      @Override
      public void writeTo(OutputStream out) throws IOException {
        out.write(1);
      }
    };
    SandboxInputs inputs = new SandboxInputs(
        ImmutableMap.of(), ImmutableMap.of(virtual, new byte[32]), ImmutableMap.of());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerInputs.stageForTrustedWorkerWithWorkspaceSources(
            worker.getParentDirectory(), worker, hostExecRoot, inputs, ImmutableMap.of()));
    assertThat(stages(worker)).isEmpty();
  }

  private Path liveWorker() throws IOException {
    Path worker = root.getChild("live-worker-base").getChild("worker-1");
    worker.createDirectoryAndParents();
    worker.getChild("inputs").createDirectory();
    return worker;
  }

  private Path stage(Path worker, SandboxInputs inputs) throws IOException, InterruptedException {
    return DarwinCloneWorkerInputs.stageForLiveWorker(
        worker.getParentDirectory(), worker, hostExecRoot, inputs);
  }

  private Path snapshot(Path worker) throws IOException, InterruptedException {
    return DarwinCloneWorkerInputs.stageSnapshotOfPrivateInputs(
        true, worker.getParentDirectory(), worker);
  }

  private static List<Path> stages(Path worker) throws IOException {
    return worker.getParentDirectory().getDirectoryEntries().stream()
        .filter(path -> path.getBaseName().startsWith(".bazel-clone-worker-inputs-stage-"))
        .toList();
  }

  private static void write(Path path, String content) throws IOException {
    FileSystemUtils.writeContent(path, content.getBytes(UTF_8));
  }

  private static String read(Path path) throws IOException {
    return new String(path.getInputStream().readAllBytes(), UTF_8);
  }

  @Test
  public void privateSnapshotClonesIndependentInodesWithoutPublishingOrReadingHost() throws Exception {
    Path worker = liveWorker();
    Path inputs = worker.getChild("inputs");
    Path source = inputs.getRelative("data/input.txt");
    source.getParentDirectory().createDirectory();
    write(source, "private");
    inputs.getRelative("data/alias.txt").createSymbolicLink(PathFragment.create("input.txt"));
    write(hostExecRoot.getChild("input.txt"), "changed host input");

    Path staged = snapshot(worker);
    assertThat(staged.getParentDirectory()).isEqualTo(worker.getParentDirectory());
    assertThat(staged.getBaseName()).startsWith(".bazel-clone-worker-inputs-stage-");
    assertThat(read(staged.getRelative("data/alias.txt"))).isEqualTo("private");
    assertThat(read(staged.getRelative("data/input.txt"))).isEqualTo("private");
    assertThat(Files.getAttribute(staged.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(inputs.getPathFile().toPath(), "unix:ino"));
    assertThat(
            Files.getAttribute(
                staged.getRelative("data/input.txt").getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(source.getPathFile().toPath(), "unix:ino"));
    assertThat(
            Files.getAttribute(
                staged.getRelative("data/input.txt").getPathFile().toPath(),
                "unix:nlink",
                LinkOption.NOFOLLOW_LINKS))
        .isEqualTo(1);
    write(staged.getRelative("data/input.txt"), "stage-only");
    assertThat(read(source)).isEqualTo("private");
    write(source, "source-only");
    assertThat(read(staged.getRelative("data/input.txt"))).isEqualTo("stage-only");
    assertThat(read(hostExecRoot.getChild("input.txt"))).isEqualTo("changed host input");
    assertThat(stages(worker)).containsExactly(staged);
  }

  @Test
  public void privateSnapshotIsDisabledByDefaultAndDoesNotPublish() throws Exception {
    Path worker = liveWorker();
    write(worker.getRelative("inputs/keep"), "active");

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerInputs.stageSnapshotOfPrivateInputs(
            false, worker.getParentDirectory(), worker));

    assertThat(stages(worker)).isEmpty();
    assertThat(read(worker.getRelative("inputs/keep"))).isEqualTo("active");
  }

  @Test
  public void privateSnapshotRejectsEscapingAndAbsoluteSourceLinksWithoutCreatingStage()
      throws Exception {
    Path worker = liveWorker();
    Path inputs = worker.getChild("inputs");
    write(inputs.getChild("keep"), "active");
    Path secret = root.getChild("secret");
    write(secret, "secret");
    Path link = inputs.getChild("unsafe");
    link.createSymbolicLink(PathFragment.create("../../../../secret"));

    assertThrows(IOException.class, () -> snapshot(worker));
    link.delete();
    link.createSymbolicLink(secret.asFragment());
    assertThrows(IOException.class, () -> snapshot(worker));

    assertThat(stages(worker)).isEmpty();
    assertThat(read(inputs.getChild("keep"))).isEqualTo("active");
    assertThat(read(secret)).isEqualTo("secret");
  }

  @Test
  public void privateSnapshotRejectsHardlinksAndInputsSymlink() throws Exception {
    Path worker = liveWorker();
    Path inputs = worker.getChild("inputs");
    Path source = inputs.getChild("first");
    write(source, "active");
    java.nio.file.Path other = inputs.getChild("second").getPathFile().toPath();
    Files.createLink(other, source.getPathFile().toPath());

    assertThrows(IOException.class, () -> snapshot(worker));
    Files.delete(other);
    Path oldInputs = worker.getChild("old-inputs");
    inputs.renameTo(oldInputs);
    inputs.createSymbolicLink(oldInputs.asFragment());
    assertThrows(IOException.class, () -> snapshot(worker));

    assertThat(stages(worker)).isEmpty();
    assertThat(read(oldInputs.getChild("first"))).isEqualTo("active");
  }

  @Test
  public void replacesEvenUnchangedHostInputAfterPrivateMutation() throws Exception {
    Path source = hostExecRoot.getChild("input.txt");
    write(source, "original");
    PathFragment name = PathFragment.create("input.txt");
    SandboxInputs inputs = files(name, source);

    refresh(inputs);
    Path cloned = privateExecRoot.getChild("input.txt");
    write(cloned, "tampered");
    assertThat(read(source)).isEqualTo("original");
    write(privateExecRoot.getChild("unexpected-output"), "stale");

    refresh(inputs);

    assertThat(read(cloned)).isEqualTo("original");
    assertThat(privateExecRoot.getChild("unexpected-output").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(source)).isEqualTo("original");
  }

  @Test
  public void revokesDroppedInputsBeforeNextRequest() throws Exception {
    Path source = hostExecRoot.getChild("old.txt");
    write(source, "declared");
    refresh(files(PathFragment.create("old.txt"), source));

    refresh(SandboxInputs.getEmptyInputs());

    assertThat(privateExecRoot.getChild("old.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(source)).isEqualTo("declared");
  }

  @Test
  public void stagesNullValuedEmptyFileAndRevokesItOnNextRequest() throws Exception {
    PathFragment name = PathFragment.create("empty.txt");
    LinkedHashMap<PathFragment, Path> files = new LinkedHashMap<>();
    files.put(name, null);

    refresh(new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of()));
    assertThat(read(privateExecRoot.getChild("empty.txt"))).isEmpty();

    refresh(SandboxInputs.getEmptyInputs());
    assertThat(privateExecRoot.getChild("empty.txt").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void rejectsDirectorySourceBeforeDeletingPreviousInputs() throws Exception {
    Path previous = hostExecRoot.getChild("previous.txt");
    write(previous, "keep");
    refresh(files(PathFragment.create("previous.txt"), previous));
    Path tree = hostExecRoot.getChild("tree");
    tree.createDirectory();
    write(tree.getChild("unchanged.txt"), "original");

    IOException failure =
        assertThrows(
            IOException.class, () -> refresh(files(PathFragment.create("runfiles"), tree)));

    assertThat(failure).hasMessageThat().contains("must be a regular file");
    assertThat(read(privateExecRoot.getChild("previous.txt"))).isEqualTo("keep");
    assertThat(read(tree.getChild("unchanged.txt"))).isEqualTo("original");
  }

  @Test
  public void containedRunfileLinkIsPrivateAndDroppedOnNextRequest() throws Exception {
    Path source = hostExecRoot.getChild("data.txt");
    write(source, "declared");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("runfiles/data.txt"), source),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("runfiles/alias.txt"), PathFragment.create("data.txt")));

    refresh(inputs);

    assertThat(read(privateExecRoot.getRelative("runfiles/alias.txt"))).isEqualTo("declared");
    assertThat(privateExecRoot.getRelative("runfiles/alias.txt").isSymbolicLink()).isTrue();

    refresh(files(PathFragment.create("runfiles/data.txt"), source));

    assertThat(privateExecRoot.getRelative("runfiles/alias.txt").exists(Symlinks.NOFOLLOW))
        .isFalse();
    assertThat(read(privateExecRoot.getRelative("runfiles/data.txt"))).isEqualTo("declared");
  }

  @Test
  public void rejectsEscapingRunfileSymlinkChainAndInvalidatesPrivateTree() throws Exception {
    Path secret = root.getChild("secret");
    write(secret, "secret");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("runfiles/first"), PathFragment.create("second"),
                PathFragment.create("runfiles/second"), secret.asFragment()));

    IOException failure = assertThrows(IOException.class, () -> refresh(inputs));

    assertThat(failure).hasMessageThat().contains("escapes execroot");
    assertThat(workerRoot.getChild("execroot").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(secret)).isEqualTo("secret");
  }

  @Test
  public void rejectsDirectoryInputEvenWhenItContainsEscapingSymlinks() throws Exception {
    Path tree = hostExecRoot.getChild("tree");
    tree.createDirectory();
    Path secret = root.getChild("secret");
    write(secret, "secret");
    tree.getChild("escape").createSymbolicLink(secret.asFragment());

    IOException failure =
        assertThrows(
            IOException.class, () -> refresh(files(PathFragment.create("runfiles"), tree)));

    assertThat(failure).hasMessageThat().contains("must be a regular file");
    assertThat(workerRoot.getChild("execroot").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(secret)).isEqualTo("secret");
  }

  @Test
  public void removesSwappedExecrootSymlinkWithoutTouchingItsTarget() throws Exception {
    Path outside = root.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("keep"), "untouched");
    workerRoot.getChild("execroot").createSymbolicLink(outside.asFragment());

    refresh(SandboxInputs.getEmptyInputs());

    assertThat(read(outside.getChild("keep"))).isEqualTo("untouched");
    assertThat(privateExecRoot.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(privateExecRoot.getChild("keep").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void refusesLiveWorkerAndUnsafePathsBeforeDeletingOldInputs() throws Exception {
    Path source = hostExecRoot.getChild("old.txt");
    write(source, "declared");
    refresh(files(PathFragment.create("old.txt"), source));

    assertThrows(
        IOException.class, () -> refresh(SandboxInputs.getEmptyInputs(), false));
    assertThrows(
        IOException.class, () -> refresh(files(PathFragment.create("../outside"), source)));

    assertThat(read(privateExecRoot.getChild("old.txt"))).isEqualTo("declared");
  }

  @Test
  public void refusesPrivateSourceEvenThroughAliasBeforeDeletingExecroot() throws Exception {
    Path source = hostExecRoot.getChild("old.txt");
    write(source, "declared");
    refresh(files(PathFragment.create("old.txt"), source));
    Path alias = root.getChild("alias-to-private");
    alias.createSymbolicLink(privateExecRoot.asFragment());

    assertThrows(
        IOException.class,
        () -> refresh(files(PathFragment.create("next.txt"), alias.getChild("old.txt"))));

    assertThat(read(privateExecRoot.getChild("old.txt"))).isEqualTo("declared");
  }

  @Test
  public void interruptionBeforeRefreshLeavesPreviousTreeUntouched() throws Exception {
    Path source = hostExecRoot.getChild("old.txt");
    write(source, "declared");
    refresh(files(PathFragment.create("old.txt"), source));

    Thread.currentThread().interrupt();
    try {
      assertThrows(InterruptedException.class, () -> refresh(SandboxInputs.getEmptyInputs()));
    } finally {
      Thread.interrupted();
    }

    assertThat(read(privateExecRoot.getChild("old.txt"))).isEqualTo("declared");
  }

  @Test
  public void stagesCompleteIndependentTreeAcrossRepeatedSourceMutations() throws Exception {
    Path worker = liveWorker();
    Path active = worker.getChild("inputs");
    write(active.getChild("input.txt"), "active");
    Path source = hostExecRoot.getChild("input.txt");
    write(source, "first");
    PathFragment name = PathFragment.create("data/input.txt");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(name, source),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("data/alias.txt"), PathFragment.create("input.txt")));

    Path first = stage(worker, inputs);
    assertThat(first.getParentDirectory()).isEqualTo(worker.getParentDirectory());
    assertThat(first.getBaseName()).startsWith(".bazel-clone-worker-inputs-stage-");
    assertThat(first.equals(first.resolveSymbolicLinks())).isTrue();
    assertThat(read(first.getRelative("data/alias.txt"))).isEqualTo("first");
    write(first.getRelative("data/input.txt"), "tampered");
    write(source, "second");
    Path second = stage(worker, inputs);
    assertThat(read(second.getRelative("data/input.txt"))).isEqualTo("second");
    write(source, "third");
    Path third = stage(worker, files(name, source));
    assertThat(read(third.getRelative("data/input.txt"))).isEqualTo("third");
    assertThat(third.getRelative("data/alias.txt").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(second.getRelative("data/input.txt"))).isEqualTo("second");
    assertThat(read(active.getChild("input.txt"))).isEqualTo("active");
    assertThat(stages(worker)).containsExactly(first, second, third);

    DarwinCloneWorkerInputSwap.publish(worker.getParentDirectory(), worker, third);
    assertThat(read(active.getRelative("data/input.txt"))).isEqualTo("third");
    assertThat(read(third.getChild("input.txt"))).isEqualTo("active");
    DarwinCloneWorkerInputSwap.disposeOldInputs(worker.getParentDirectory(), third);
  }

  @Test
  public void rejectsDirectoryAndPrivateAliasWithoutChangingActiveInputs() throws Exception {
    Path worker = liveWorker();
    Path active = worker.getChild("inputs");
    write(active.getChild("keep"), "active");
    Path tree = hostExecRoot.getChild("tree");
    tree.createDirectory();
    tree.getChild("escape").createSymbolicLink(root.asFragment());
    Path alias = root.getChild("alias-to-active");
    alias.createSymbolicLink(active.asFragment());

    assertThrows(IOException.class, () -> stage(worker, files(PathFragment.create("tree"), tree)));
    assertThrows(
        IOException.class,
        () -> stage(worker, files(PathFragment.create("keep"), alias.getChild("keep"))));
    assertThat(stages(worker)).isEmpty();
    assertThat(read(active.getChild("keep"))).isEqualTo("active");
  }

  @Test
  public void rejectsEscapingAndAbsoluteLinksAndCleansFailedStage() throws Exception {
    Path worker = liveWorker();
    Path active = worker.getChild("inputs");
    write(active.getChild("keep"), "active");
    Path secret = root.getChild("secret");
    write(secret, "secret");
    SandboxInputs escaping =
        new SandboxInputs(
            ImmutableMap.of(),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("links/first"), PathFragment.create("second"),
                PathFragment.create("links/second"), PathFragment.create("../../../../secret")));
    SandboxInputs absolute =
        new SandboxInputs(
            ImmutableMap.of(),
            ImmutableMap.of(),
            ImmutableMap.of(PathFragment.create("link"), secret.asFragment()));

    assertThrows(IOException.class, () -> stage(worker, escaping));
    assertThrows(IOException.class, () -> stage(worker, absolute));
    assertThat(stages(worker)).isEmpty();
    assertThat(read(secret)).isEqualTo("secret");
    assertThat(read(active.getChild("keep"))).isEqualTo("active");
  }

  @Test
  public void rejectsDanglingLinksAfterCloningAndCleansOnlyTheStage() throws Exception {
    Path worker = liveWorker();
    Path active = worker.getChild("inputs");
    write(active.getChild("keep"), "active");
    Path source = hostExecRoot.getChild("valid.txt");
    write(source, "cloned before validation fails");
    SandboxInputs dangling =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("valid.txt"), source),
            ImmutableMap.of(),
            ImmutableMap.of(PathFragment.create("alias"), PathFragment.create("missing")));

    assertThrows(IOException.class, () -> stage(worker, dangling));
    assertThat(stages(worker)).isEmpty();
    assertThat(read(active.getChild("keep"))).isEqualTo("active");
  }

  @Test
  public void parallelPhysicalClonesKeepBytesContainedAndCleanUpRejectedSources()
      throws Exception {
    Path worker = liveWorker();
    write(worker.getRelative("inputs/keep"), "active");
    Path sourceDirectory = hostExecRoot.getChild("physical");
    sourceDirectory.createDirectory();
    LinkedHashMap<PathFragment, Path> files = new LinkedHashMap<>();
    for (int i = 0; i < 128; i++) {
      Path source = sourceDirectory.getChild("input_" + i + ".bin");
      write(source, "input-" + i + "\0payload-" + (i * 17));
      files.put(PathFragment.create("mapped/shard_" + (i % 8) + "/input_" + i + ".bin"), source);
    }
    SandboxInputs inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
    Path staged =
        DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            worker.getParentDirectory(), worker, hostExecRoot, inputs, ImmutableMap.of());
    for (var entry : files.entrySet()) {
      Path destination = staged.getRelative(entry.getKey());
      assertThat(destination.isFile(Symlinks.NOFOLLOW)).isTrue();
      assertThat(destination.resolveSymbolicLinks().startsWith(staged)).isTrue();
      assertThat(Files.readAllBytes(destination.getPathFile().toPath()))
          .isEqualTo(Files.readAllBytes(entry.getValue().getPathFile().toPath()));
    }

    Path unsafeSource = sourceDirectory.getChild("input_127.bin");
    Path outside = root.getChild("outside-secret");
    write(outside, "never cloned");
    unsafeSource.delete();
    unsafeSource.createSymbolicLink(outside.asFragment());
    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
                worker.getParentDirectory(), worker, hostExecRoot, inputs, ImmutableMap.of()));
    assertThat(stages(worker)).containsExactly(staged);
    assertThat(read(outside)).isEqualTo("never cloned");

    unsafeSource.delete();
    write(unsafeSource, "mutated input");
    Path extraLink = sourceDirectory.getChild("extra-hardlink.bin");
    Files.createLink(extraLink.getPathFile().toPath(), unsafeSource.getPathFile().toPath());
    assertThrows(
        IOException.class,
        () ->
            DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
                worker.getParentDirectory(), worker, hostExecRoot, inputs, ImmutableMap.of()));
    assertThat(stages(worker)).containsExactly(staged);
    assertThat(read(worker.getRelative("inputs/keep"))).isEqualTo("active");
    assertThat(read(staged.getRelative("mapped/shard_7/input_127.bin")))
        .isEqualTo("input-127\0payload-" + (127 * 17));
  }

  @Test
  public void deferredWorkspaceCloneCompletesBeforeLinkTargetValidation() throws Exception {
    Path worker = liveWorker();
    Path workspace = root.getChild("workspace");
    PathFragment sourceName = PathFragment.create("sources/entry.txt");
    Path source = workspace.getRelative(sourceName);
    source.getParentDirectory().createDirectoryAndParents();
    write(source, "workspace input");
    hostExecRoot.getChild("sources")
        .createSymbolicLink(workspace.getChild("sources").asFragment());
    WorkspaceSource proof = WorkspaceSource.capture(hostExecRoot, workspace, sourceName, source);
    PathFragment destination = PathFragment.create("mapped/entry.txt");
    ImmutableMap<PathFragment, WorkspaceSource> proofs = ImmutableMap.of(destination, proof);
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(destination, source),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("mapped/alias.txt"), PathFragment.create("entry.txt")));

    Path staged = DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
        worker.getParentDirectory(), worker, hostExecRoot, inputs, proofs);
    assertThat(read(staged.getRelative("mapped/alias.txt"))).isEqualTo("workspace input");

    SandboxInputs dangling =
        new SandboxInputs(
            ImmutableMap.of(destination, source),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("mapped/alias.txt"), PathFragment.create("missing.txt")));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            worker.getParentDirectory(), worker, hostExecRoot, dangling, proofs));
    assertThat(read(staged.getRelative("mapped/entry.txt"))).isEqualTo("workspace input");
    assertThat(stages(worker)).containsExactly(staged);
  }

  @Test
  public void interruptionBeforeStagingDoesNotChangeActiveInputs() throws Exception {
    Path worker = liveWorker();
    write(worker.getRelative("inputs/keep"), "active");

    Thread.currentThread().interrupt();
    try {
      assertThrows(InterruptedException.class, () -> stage(worker, SandboxInputs.getEmptyInputs()));
    } finally {
      Thread.interrupted();
    }

    assertThat(stages(worker)).isEmpty();
    assertThat(read(worker.getRelative("inputs/keep"))).isEqualTo("active");
  }

  @Test
  public void workspaceSourceStagingSerializesOnlyWithinOneWorkerBase() throws Exception {
    Path first = liveWorker();
    Path second = root.getRelative("another-worker-base/worker-2");
    second.createDirectoryAndParents();
    second.getChild("inputs").createDirectory();
    Path workspace = root.getChild("workspace");
    PathFragment sourceName = PathFragment.create("sources/entry.txt");
    Path source = workspace.getRelative(sourceName);
    source.getParentDirectory().createDirectoryAndParents();
    write(source, "workspace input");
    hostExecRoot
        .getChild("sources")
        .createSymbolicLink(workspace.getChild("sources").asFragment());
    WorkspaceSource proof = WorkspaceSource.capture(hostExecRoot, workspace, sourceName, source);
    PathFragment destination = PathFragment.create("mapped/entry.txt");
    SandboxInputs inputs = files(destination, source);
    ImmutableMap<PathFragment, WorkspaceSource> proofs = ImmutableMap.of(destination, proof);

    ExecutorService executor = Executors.newFixedThreadPool(2);
    try {
      Future<Path> sameBase;
      try (var held = DarwinCloneWorkerInputs.acquireStageLock(first.getParentDirectory())) {
        CountDownLatch started = new CountDownLatch(1);
        sameBase =
            executor.submit(
                () -> {
                  started.countDown();
                  return DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
                      first.getParentDirectory(), first, hostExecRoot, inputs, proofs);
                });
        assertThat(started.await(10, TimeUnit.SECONDS)).isTrue();
        Future<Path> otherBase =
            executor.submit(
                () ->
                    DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
                        second.getParentDirectory(), second, hostExecRoot, inputs, proofs));
        Path independent = otherBase.get(15, TimeUnit.SECONDS);
        assertThat(read(independent.getRelative(destination))).isEqualTo("workspace input");
        assertThrows(TimeoutException.class, () -> sameBase.get(200, TimeUnit.MILLISECONDS));
        assertThat(stages(first)).isEmpty();
      }
      Path staged = sameBase.get(15, TimeUnit.SECONDS);
      assertThat(read(staged.getRelative(destination))).isEqualTo("workspace input");
    } finally {
      executor.shutdownNow();
    }
  }
}
