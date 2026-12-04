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
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerInputs.WorkspaceSource;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerIncrementalInputs.PreparedStage;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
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
import java.security.MessageDigest;
import java.util.Map;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Focused APFS staging checks; no persistent worker is started. */
@RunWith(JUnit4.class)
public final class DarwinCloneWorkerIncrementalInputsTest {
  private Path base;
  private Path worker;
  private Path host;

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path root = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "incremental-worker-").toString())
        .resolveSymbolicLinks();
    base = root.getChild("base");
    base.createDirectory();
    worker = base.getChild("worker");
    worker.createDirectory();
    worker.getChild("inputs").createDirectory();
    host = root.getChild("host");
    host.createDirectory();
  }

  private static SandboxInputs files(Map<PathFragment, Path> paths) {
    return new SandboxInputs(paths, ImmutableMap.of(), ImmutableMap.of());
  }

  private static void write(Path path, String value) throws IOException {
    path.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(path, value.getBytes(UTF_8));
  }

  private static String read(Path path) throws IOException {
    return new String(path.getInputStream().readAllBytes(), UTF_8);
  }

  private PreparedStage full(SandboxInputs inputs) throws Exception {
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        true, base, worker, host, inputs);
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    return stage;
  }

  private PreparedStage next(PreparedStage previous, SandboxInputs inputs) throws Exception {
    return DarwinCloneWorkerIncrementalInputs.stageIncrementally(
        true, base, worker, host, previous.manifest(), inputs);
  }

  private static byte[] sha256(String value) throws Exception {
    return MessageDigest.getInstance("SHA-256").digest(value.getBytes(UTF_8));
  }

  private PreparedStage trustedFull(SandboxInputs inputs, Map<PathFragment, byte[]> digests)
      throws Exception {
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, digests);
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    return stage;
  }

  private PreparedStage trustedNext(
      PreparedStage previous, SandboxInputs inputs, Map<PathFragment, byte[]> digests)
      throws Exception {
    return DarwinCloneWorkerIncrementalInputs.stageIncrementallyWithTrustedDigests(
        true, base, worker, host, previous.manifest(), inputs, digests);
  }

  @Test
  public void trustedWorkspaceSourceClonesDirectlyAndReplacesEditedBytes() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "old");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("old");

    write(source, "new");
    host.getChild("sources").delete();
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource refreshed = WorkspaceSource.capture(host, workspace, name, source);
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, refreshed));
    assertThat(updated).isNotNull();
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("new");
    assertThat(source.isSymbolicLink()).isFalse();
  }

  @Test
  public void trustedWorkspaceSourceRejectsDigestMismatchAndSwappedAlias() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "old");
    Path alias = host.getChild("sources");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, inputs, ImmutableMap.of(name, sha256("wrong")),
            ImmutableMap.of(name, proof)));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    write(source, "new");
    alias.delete();
    Path other = host.getParentDirectory().getChild("other");
    write(other.getRelative(name), "host-only");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), other.getChild("sources").getPathFile().toPath());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, proof)));
    assertThat(read(worker.getRelative("inputs/sources/entry.ts"))).isEqualTo("old");
    assertThat(read(other.getRelative(name))).isEqualTo("host-only");
  }

  @Test
  public void rootWorkspaceSourceClonesAndRefreshesWithoutFollowingHostLinks() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create(".swcrc");
    Path source = workspace.getChild(".swcrc");
    Path alias = host.getChild(".swcrc");
    write(source, "old");
    Files.createSymbolicLink(alias.getPathFile().toPath(), source.getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, name, source);
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")),
        ImmutableMap.of(name, proof));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());
    Path privateConfig = worker.getRelative("inputs/.swcrc");
    assertThat(privateConfig.isSymbolicLink()).isFalse();
    assertThat(read(privateConfig)).isEqualTo("old");
    assertThat(Files.getAttribute(privateConfig.getPathFile().toPath(), "unix:ino"))
        .isNotEqualTo(Files.getAttribute(source.getPathFile().toPath(), "unix:ino"));

    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("wrong")), ImmutableMap.of(name, proof)));
    assertThat(read(privateConfig)).isEqualTo("old");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(name, sha256("new")), ImmutableMap.of(name, proof));
    assertThat(updated).isNotNull();
    assertThat(read(privateConfig)).isEqualTo("new");

    Path secret = host.getParentDirectory().getChild("secret");
    write(secret, "host-only");
    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), secret.getPathFile().toPath());
    assertThrows(IOException.class, proof::verify);
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
    assertThat(read(privateConfig)).isEqualTo("new");
    assertThat(read(secret)).isEqualTo("host-only");

    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), source.getPathFile().toPath());
    source.delete();
    Files.createSymbolicLink(source.getPathFile().toPath(), secret.getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
    assertThat(read(privateConfig)).isEqualTo("new");
  }

  @Test
  public void workspaceSourceRejectsNestedAndHostFileLinks() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment name = PathFragment.create("sources/nested/entry.ts");
    Path source = workspace.getRelative(name);
    write(source, "original");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    assertThat(WorkspaceSource.capture(host, workspace, name, source)).isNotNull();
    Path nested = workspace.getRelative("sources/nested");
    nested.getRelative("entry.ts").delete();
    nested.delete();
    Path outside = host.getParentDirectory().getChild("outside");
    write(outside.getChild("entry.ts"), "secret");
    Files.createSymbolicLink(nested.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(
        host, workspace, name, source));
    nested.delete();
    nested.createDirectory();
    Files.createSymbolicLink(
        source.getPathFile().toPath(), outside.getChild("entry.ts").getPathFile().toPath());
    assertThrows(IOException.class, () -> WorkspaceSource.capture(host, workspace, name, source));
  }

  @Test
  public void workspaceSourceSupportsDistinctMappedDestination() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment sourceName = PathFragment.create("sources/entry.ts");
    PathFragment destination = PathFragment.create("mapped/entry.ts");
    Path source = workspace.getRelative(sourceName);
    write(source, "mapped");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, sourceName, source);
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, files(ImmutableMap.of(destination, source)),
        ImmutableMap.of(destination, sha256("mapped")), ImmutableMap.of(destination, proof));
    assertThat(read(stage.stagedInputs().getRelative(destination))).isEqualTo("mapped");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
  }

  @Test
  public void largeWorkspaceStageChecksAllParallelClonesAndCleansUpOnBadDigest()
      throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    workspace.getChild("sources").createDirectory();
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    var group = DarwinCloneWorkerInputs.WorkspaceSource.CaptureGroup.capture(
        host, workspace, PathFragment.create("sources/input_0.ts"));
    var files = ImmutableMap.<PathFragment, Path>builderWithExpectedSize(1024);
    var proofs = ImmutableMap.<PathFragment, WorkspaceSource>builderWithExpectedSize(1024);
    var digests = ImmutableMap.<PathFragment, byte[]>builderWithExpectedSize(1024);
    for (int i = 0; i < 1024; i++) {
      PathFragment sourceName = PathFragment.create("sources/input_" + i + ".ts");
      PathFragment destination = PathFragment.create("mapped/input_" + i + ".ts");
      Path source = workspace.getRelative(sourceName);
      write(source, "value-" + i);
      files.put(destination, source);
      proofs.put(destination, group.captureSource(sourceName, source));
      digests.put(destination, sha256("value-" + i));
    }
    SandboxInputs inputs = files(files.buildOrThrow());
    ImmutableMap<PathFragment, WorkspaceSource> workspaceSources = proofs.buildOrThrow();
    ImmutableMap<PathFragment, byte[]> expected = digests.buildOrThrow();
    PreparedStage stage = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, expected, workspaceSources);
    assertThat(read(stage.stagedInputs().getRelative("mapped/input_0.ts"))).isEqualTo("value-0");
    assertThat(read(stage.stagedInputs().getRelative("mapped/input_1023.ts")))
        .isEqualTo("value-1023");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());

    Path extraLink = workspace.getRelative("sources/extra-hardlink.ts");
    Files.createLink(
        extraLink.getPathFile().toPath(),
        workspace.getRelative("sources/input_0.ts").getPathFile().toPath());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            base, worker, host, inputs, workspaceSources));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
    extraLink.delete();

    var wrong = ImmutableMap.<PathFragment, byte[]>builderWithExpectedSize(1024);
    for (var item : expected.entrySet()) {
      wrong.put(item.getKey(), item.getKey().equals(PathFragment.create("mapped/input_0.ts"))
          ? sha256("incorrect") : item.getValue());
    }
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, inputs, wrong.buildOrThrow(), workspaceSources));
    assertThat(base.getDirectoryEntries()).containsExactly(worker);
  }

  @Test
  public void sharedWorkspaceAliasRejectsNestedLinksAndRechecksAlias() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment firstName = PathFragment.create("sources/first.ts");
    PathFragment secondName = PathFragment.create("sources/nested/second.ts");
    Path first = workspace.getRelative(firstName);
    Path second = workspace.getRelative(secondName);
    write(first, "first");
    write(second, "second");
    Path alias = host.getChild("sources");
    Files.createSymbolicLink(
        alias.getPathFile().toPath(), workspace.getChild("sources").getPathFile().toPath());

    var group = DarwinCloneWorkerInputs.WorkspaceSource.CaptureGroup.capture(
        host, workspace, firstName);
    WorkspaceSource firstProof = group.captureSource(firstName, first);
    WorkspaceSource secondProof = group.captureSource(secondName, second);
    assertThat(firstProof.aliasIno()).isEqualTo(secondProof.aliasIno());
    group.verify();

    Path nested = workspace.getRelative("sources/nested");
    second.delete();
    nested.delete();
    Path outside = host.getParentDirectory().getChild("outside");
    write(outside.getChild("second.ts"), "host-only");
    Files.createSymbolicLink(nested.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, () -> group.captureSource(secondName, second));

    alias.delete();
    Files.createSymbolicLink(alias.getPathFile().toPath(), outside.getPathFile().toPath());
    assertThrows(IOException.class, group::verify);
  }

  @Test
  public void workspaceSourceCannotCloneFromWorkerBase() throws Exception {
    PathFragment name = PathFragment.create("sources/entry.ts");
    Path source = worker.getRelative(name);
    write(source, "private");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        worker.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, worker, name, source);
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerInputs.stageForLiveWorkerWithWorkspaceSources(
            base, worker, host, files(ImmutableMap.of(name, source)),
            ImmutableMap.of(name, proof)));
    assertThat(read(source)).isEqualTo("private");
  }

  @Test
  public void siblingWorkspaceSourcesRejectInconsistentAliasIdentity() throws Exception {
    Path workspace = host.getParentDirectory().getChild("workspace");
    workspace.createDirectory();
    PathFragment firstName = PathFragment.create("sources/first.ts");
    PathFragment secondName = PathFragment.create("sources/second.ts");
    Path first = workspace.getRelative(firstName);
    Path second = workspace.getRelative(secondName);
    write(first, "first");
    write(second, "second");
    Files.createSymbolicLink(
        host.getChild("sources").getPathFile().toPath(),
        workspace.getChild("sources").getPathFile().toPath());
    WorkspaceSource proof = WorkspaceSource.capture(host, workspace, firstName, first);
    WorkspaceSource sibling = WorkspaceSource.capture(host, workspace, secondName, second);
    WorkspaceSource forged = new WorkspaceSource(
        sibling.workspaceRoot(), sibling.relative(), sibling.alias(), sibling.physical(),
        sibling.rootDev(), sibling.rootIno(), sibling.aliasDev(), sibling.aliasIno() + 1,
        sibling.aliasCtime());
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host,
            files(ImmutableMap.of(firstName, first, secondName, second)),
            ImmutableMap.of(firstName, sha256("first"), secondName, sha256("second")),
            ImmutableMap.of(firstName, proof, secondName, forged)));
  }

  @Test
  public void stoppedUpdateReplacesOnlyChangedFilesAndBindsTheActiveTree() throws Exception {
    Path changed = host.getChild("changed");
    Path stable = host.getChild("stable");
    write(changed, "old");
    write(stable, "stable");
    PathFragment changedName = PathFragment.create("dir/changed");
    PathFragment stableName = PathFragment.create("dir/stable");
    SandboxInputs inputs = files(ImmutableMap.of(changedName, changed, stableName, stable));
    PreparedStage first = trustedFull(
        inputs, ImmutableMap.of(changedName, sha256("old"), stableName, sha256("stable")));
    Object stableNode = Files.getAttribute(
        worker.getRelative("inputs/dir/stable").getPathFile().toPath(), "unix:ino");

    write(changed, "new");
    var updated = DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, first.manifest(), inputs,
        ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable")));
    assertThat(read(worker.getRelative("inputs/dir/changed"))).isEqualTo("new");
    assertThat(Files.getAttribute(
        worker.getRelative("inputs/dir/stable").getPathFile().toPath(), "unix:ino"))
        .isEqualTo(stableNode);
    assertThat(DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
        true, base, worker, host, updated, inputs,
        ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))))
        .isNotNull();
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(changedName, sha256("new"), stableName, sha256("stable"))));
  }

  @Test
  public void stoppedUpdateRejectsIncorrectDigestWithoutChangingPublishedInputs() throws Exception {
    Path changed = host.getChild("changed");
    write(changed, "old");
    PathFragment name = PathFragment.create("dir/changed");
    SandboxInputs inputs = files(ImmutableMap.of(name, changed));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));

    write(changed, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("incorrect"))));
    assertThat(read(worker.getRelative("inputs/dir/changed"))).isEqualTo("old");
  }

  @Test
  public void stoppedUpdateRejectsPrivateInputLinkWithoutTouchingHostFile() throws Exception {
    Path source = host.getChild("source");
    Path secret = host.getChild("secret");
    write(source, "old");
    write(secret, "host-only");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("old")));
    Path privateFile = worker.getRelative("inputs/dir/input");
    privateFile.delete();
    Files.createSymbolicLink(privateFile.getPathFile().toPath(), secret.getPathFile().toPath());

    write(source, "new");
    assertThrows(IOException.class, () ->
        DarwinCloneWorkerIncrementalInputs.updateStoppedInputsWithTrustedDigests(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("new"))));
    assertThat(read(secret)).isEqualTo("host-only");
    assertThat(privateFile.isSymbolicLink()).isTrue();
  }

  @Test
  public void trustedStageRejectsHardlinkedSource() throws Exception {
    Path source = host.getChild("input");
    write(source, "declared");
    Files.createLink(host.getChild("alias").getPathFile().toPath(), source.getPathFile().toPath());
    PathFragment name = PathFragment.create("input");

    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
            true, base, worker, host, files(ImmutableMap.of(name, source)),
            ImmutableMap.of(name, sha256("declared"))));
  }

  @Test
  public void publishPreparedBindsTheExactStageAndPreviousActiveTree() throws Exception {
    Path source = host.getChild("input");
    write(source, "old");
    PathFragment name = PathFragment.create("input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")));
    PreparedStage other = DarwinCloneWorkerIncrementalInputs.stageFullWithTrustedDigests(
        true, base, worker, host, inputs, ImmutableMap.of(name, sha256("old")));

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, null, new PreparedStage(other.stagedInputs(), first.manifest())));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(true, base, worker, null, first);
    assertThat(read(worker.getRelative("inputs/input"))).isEqualTo("old");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, first.stagedInputs());

    write(source, "new");
    PreparedStage changed = trustedNext(
        first, inputs, ImmutableMap.of(name, sha256("new")));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, other.manifest(), changed));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, first.manifest(), changed);
    assertThat(read(worker.getRelative("inputs/input"))).isEqualTo("new");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, changed.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, other.stagedInputs());
  }

  @Test
  public void trustedSameStampReusesImmutableInput() throws Exception {
    Path source = host.getChild("input");
    write(source, "unchanged");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("unchanged"));
    PreparedStage previous = trustedFull(inputs, digests);

    PreparedStage stage = trustedNext(previous, inputs, digests);
    assertThat(read(stage.stagedInputs().getRelative(name))).isEqualTo("unchanged");
    assertThat(read(worker.getRelative("inputs/dir/input"))).isEqualTo("unchanged");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage.stagedInputs());
    assertThat(read(trustedNext(stage, inputs, digests).stagedInputs().getRelative(name)))
        .isEqualTo("unchanged");
  }

  @Test
  public void conservativeTrustedSnapshotStillChecksAndBindsForNextRequest() throws Exception {
    Path source = host.getChild("input");
    write(source, "original");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    PreparedStage first = trustedFull(inputs, ImmutableMap.of(name, sha256("original")));

    PreparedStage conservative =
        DarwinCloneWorkerIncrementalInputs.stageIncrementallyWithTrustedDigestsConservative(
            true, base, worker, host, first.manifest(), inputs,
            ImmutableMap.of(name, sha256("original")));
    DarwinCloneWorkerIncrementalInputs.publishPrepared(
        true, base, worker, first.manifest(), conservative);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, conservative.stagedInputs());

    write(source, "changed");
    PreparedStage next = trustedNext(
        conservative, inputs, ImmutableMap.of(name, sha256("changed")));
    assertThat(read(next.stagedInputs().getRelative(name))).isEqualTo("changed");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, next.stagedInputs());
  }

  @Test
  public void trustedChangedDigestAndSourceMustCloneAndMatchMetadata() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "original");
    write(second, "new data");
    PathFragment name = PathFragment.create("input");
    PreparedStage previous = trustedFull(
        files(ImmutableMap.of(name, first)), ImmutableMap.of(name, sha256("original")));
    SandboxInputs switched = files(ImmutableMap.of(name, second));

    assertThrows(IOException.class, () -> trustedNext(
        previous, files(ImmutableMap.of(name, first)),
        ImmutableMap.of(name, sha256("different"))));
    assertThrows(IOException.class, () -> trustedNext(
        previous, switched, ImmutableMap.of(name, sha256("original"))));
    PreparedStage replaced = trustedNext(
        previous, switched, ImmutableMap.of(name, sha256("new data")));
    assertThat(read(replaced.stagedInputs().getChild("input"))).isEqualTo("new data");
    DarwinCloneWorkerInputSwap.publish(base, worker, replaced.stagedInputs());
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, replaced.stagedInputs());
    write(second, "updated!");
    assertThrows(IOException.class, () -> trustedNext(
        replaced, switched, ImmutableMap.of(name, sha256("new data"))));
    assertThat(read(trustedNext(
        replaced, switched, ImmutableMap.of(name, sha256("updated!")))
        .stagedInputs().getChild("input"))).isEqualTo("updated!");
  }

  @Test
  public void trustedDroppedPathRemovesFileAndParent() throws Exception {
    Path source = host.getChild("input");
    write(source, "old");
    PathFragment name = PathFragment.create("gone/input");
    PreparedStage previous = trustedFull(
        files(ImmutableMap.of(name, source)), ImmutableMap.of(name, sha256("old")));

    PreparedStage stage = trustedNext(previous, SandboxInputs.getEmptyInputs(), ImmutableMap.of());
    assertThat(stage.stagedInputs().getChild("gone").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(worker.getRelative("inputs/gone/input"))).isEqualTo("old");
  }

  @Test
  public void trustedAddedPathRequiresMatchingPrivateBytes() throws Exception {
    PreparedStage previous = trustedFull(SandboxInputs.getEmptyInputs(), ImmutableMap.of());
    Path source = host.getChild("added");
    write(source, "added");
    PathFragment name = PathFragment.create("new/added");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    assertThrows(IOException.class, () -> trustedNext(
        previous, inputs, ImmutableMap.of(name, sha256("wrong"))));
    assertThat(read(trustedNext(previous, inputs, ImmutableMap.of(name, sha256("added")))
        .stagedInputs().getRelative(name))).isEqualTo("added");
  }

  @Test
  public void trustedRejectsSourceSymlinkAndPrivateMutation() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("trusted"));
    PreparedStage previous = trustedFull(inputs, digests);
    Path alias = host.getChild("alias");
    alias.createSymbolicLink(source.asFragment());
    assertThrows(IOException.class, () -> trustedNext(
        previous, files(ImmutableMap.of(name, alias)), digests));

    write(worker.getRelative("inputs/dir/input"), "tamper!");
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    assertThat(read(source)).isEqualTo("trusted");
  }

  @Test
  public void trustedRejectsPrivateTopologyAndMissingDigest() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    PathFragment name = PathFragment.create("dir/input");
    SandboxInputs inputs = files(ImmutableMap.of(name, source));
    Map<PathFragment, byte[]> digests = ImmutableMap.of(name, sha256("trusted"));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, inputs, ImmutableMap.of()));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs
        .stageFullWithTrustedDigests(true, base, worker, host, inputs,
            ImmutableMap.of(name, sha256("not trusted"))));
    PreparedStage previous = trustedFull(inputs, digests);
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, ImmutableMap.of()));
    write(worker.getRelative("inputs/dir/extra"), "extra");
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    worker.getRelative("inputs/dir/extra").delete();
    Path secret = host.getChild("secret");
    write(secret, "secret");
    worker.getRelative("inputs/dir/input").delete();
    worker.getRelative("inputs/dir/input").createSymbolicLink(secret.asFragment());
    assertThrows(IOException.class, () -> trustedNext(previous, inputs, digests));
    assertThat(read(secret)).isEqualTo("secret");
  }

  @Test
  public void editsOneFileWithoutRecloningUnchangedInput() throws Exception {
    Path first = host.getChild("first");
    Path second = host.getChild("second");
    write(first, "old");
    write(second, "keep");
    SandboxInputs inputs = files(ImmutableMap.of(
        PathFragment.create("dir/first"), first, PathFragment.create("dir/second"), second));
    PreparedStage previous = full(inputs);
    long oldInode = ((Number) Files.getAttribute(
        worker.getRelative("inputs/dir/second").getPathFile().toPath(), "unix:ino")).longValue();
    write(first, "new");

    PreparedStage next = next(previous, inputs);
    Path stage = next.stagedInputs();
    assertThat(read(stage.getRelative("dir/first"))).isEqualTo("new");
    assertThat(read(stage.getRelative("dir/second"))).isEqualTo("keep");
    assertThat(((Number) Files.getAttribute(
        stage.getRelative("dir/second").getPathFile().toPath(), "unix:ino")).longValue())
        .isNotEqualTo(oldInode);
    assertThat(read(worker.getRelative("inputs/dir/first"))).isEqualTo("old");
    DarwinCloneWorkerInputSwap.publish(base, worker, stage);
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    Path repeated = next(next, inputs).stagedInputs();
    assertThat(read(repeated.getRelative("dir/first"))).isEqualTo("new");
  }

  @Test
  public void removesDroppedInputAndItsEmptyParent() throws Exception {
    Path old = host.getChild("old");
    write(old, "old");
    PreparedStage previous = full(files(ImmutableMap.of(PathFragment.create("gone/old"), old)));

    Path stage = next(previous, SandboxInputs.getEmptyInputs()).stagedInputs();
    assertThat(stage.getChild("gone").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(read(worker.getRelative("inputs/gone/old"))).isEqualTo("old");
  }

  @Test
  public void addsNewFileUnderNewParent() throws Exception {
    PreparedStage previous = full(SandboxInputs.getEmptyInputs());
    Path added = host.getChild("added");
    write(added, "new");

    Path stage = next(previous, files(ImmutableMap.of(
        PathFragment.create("new-parent/added"), added))).stagedInputs();
    assertThat(read(stage.getRelative("new-parent/added"))).isEqualTo("new");
    assertThat(worker.getRelative("inputs/new-parent").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void moveRejectsSubstitutedStageParent() throws Exception {
    Path donor = base.getChild(".bazel-clone-worker-inputs-stage-donor");
    Path stage = base.getChild(".bazel-clone-worker-inputs-stage-target");
    donor.createDirectory();
    stage.createDirectory();
    write(donor.getRelative("dir/input"), "private");
    Path outside = host.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("input"), "outside");
    stage.getChild("dir").createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.moveNofollow(
        base, donor, stage, PathFragment.create("dir/input")));
    assertThat(read(outside.getChild("input"))).isEqualTo("outside");
    assertThat(read(donor.getRelative("dir/input"))).isEqualTo("private");
    assertThat(stage.getChild("dir").isSymbolicLink()).isTrue();
  }

  @Test
  public void moveRejectsSubstitutedDonorParent() throws Exception {
    Path donor = base.getChild(".bazel-clone-worker-inputs-stage-donor");
    Path stage = base.getChild(".bazel-clone-worker-inputs-stage-target");
    donor.createDirectory();
    stage.createDirectory();
    stage.getChild("dir").createDirectory();
    Path outside = host.getChild("outside");
    outside.createDirectory();
    write(outside.getChild("input"), "outside");
    donor.getChild("dir").createSymbolicLink(outside.asFragment());

    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.moveNofollow(
        base, donor, stage, PathFragment.create("dir/input")));
    assertThat(read(outside.getChild("input"))).isEqualTo("outside");
    assertThat(stage.getRelative("dir/input").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(donor.getChild("dir").isSymbolicLink()).isTrue();
  }

  @Test
  public void unchangedInputStillRequiresPrivateByteProof() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    Path stage = next(previous, inputs).stagedInputs();
    assertThat(read(stage.getChild("input"))).isEqualTo("trusted");
    DarwinCloneWorkerInputSwap.disposeOldInputs(base, stage);
    write(worker.getRelative("inputs/input"), "tampered");

    assertThrows(IOException.class, () -> next(previous, inputs));
  }

  @Test
  public void rejectsInvalidPrivateStampEvenWithUnchangedBytes() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    java.nio.file.Path active = worker.getRelative("inputs/input").getPathFile().toPath();
    Files.setPosixFilePermissions(active, java.nio.file.attribute.PosixFilePermissions.fromString("r--r--r--"));

    assertThrows(IOException.class, () -> next(previous, inputs));
    assertThat(read(source)).isEqualTo("trusted");
  }

  @Test
  public void rejectsSymlinkEscapeBeforeSnapshot() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    PreparedStage previous = full(inputs);
    Path secret = host.getChild("secret");
    write(secret, "private");
    worker.getRelative("inputs/input").delete();
    worker.getRelative("inputs/input").createSymbolicLink(secret.asFragment());

    assertThrows(IOException.class, () -> next(previous, inputs));
    assertThat(read(secret)).isEqualTo("private");
    assertThat(worker.getRelative("inputs/input").isSymbolicLink()).isTrue();
  }

  @Test
  public void rejectsMissingManifestAndWrongPublishedStage() throws Exception {
    Path source = host.getChild("input");
    write(source, "trusted");
    SandboxInputs inputs = files(ImmutableMap.of(PathFragment.create("input"), source));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.stageIncrementally(
        true, base, worker, host, null, inputs));
    assertThrows(IOException.class, () -> DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        false, base, worker, host, inputs));
    PreparedStage unexchanged = DarwinCloneWorkerIncrementalInputs.stageFullWithManifest(
        true, base, worker, host, inputs);

    assertThrows(IOException.class, () -> next(unexchanged, inputs));
    assertThat(read(host.getChild("input"))).isEqualTo("trusted");
  }
}
