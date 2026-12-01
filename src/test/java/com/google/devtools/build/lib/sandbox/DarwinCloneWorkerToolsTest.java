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
import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.reset;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import java.io.IOException;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class DarwinCloneWorkerToolsTest {
  private Path base;
  private Path worker;
  private Path host;
  private final InputMetadataProvider metadata = mock(InputMetadataProvider.class);
  private final SortedMap<PathFragment, ActionInput> mapping = new TreeMap<>(HIERARCHICAL_COMPARATOR);

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path root = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-worker-tools-").toString())
        .resolveSymbolicLinks();
    base = root.getChild("base");
    base.createDirectory();
    worker = base.getChild("worker");
    worker.createDirectory();
    host = root.getChild("host");
    host.createDirectory();
  }

  private static PathFragment path(String name) {
    return PathFragment.create(name);
  }

  private Path file(String name, String contents) throws IOException {
    Path source = host.getRelative(name);
    source.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContent(source, contents.getBytes(UTF_8));
    return source;
  }

  private static FileArtifactValue value(Path source) throws IOException {
    return FileArtifactValue.createForNormalFile(source.getDigest(), null, source.getFileSize());
  }

  private Path stage(Spawn spawn, ImmutableMap<PathFragment, Path> files)
      throws IOException, InterruptedException {
    return stage(spawn, files, ImmutableMap.of());
  }

  private Path stage(
      Spawn spawn, Map<PathFragment, Path> files, Map<PathFragment, PathFragment> links)
      throws IOException, InterruptedException {
    return DarwinCloneWorkerTools.stageBeforeLaunch(
        true, base, worker, host, spawn, mapping,
        new SandboxInputs(files, ImmutableMap.of(), links), metadata);
  }

  private Path stageDetached(Path execRoot, ToolBootstrapSnapshot snapshot, WarmToolProof proof)
      throws IOException, InterruptedException {
    return DarwinCloneWorkerTools.stageBeforeLaunch(
        true, base, worker, execRoot, snapshot, proof, proof.selectionKey());
  }

  @Test
  public void detachedReceiptStagesOnlyVerifiedToolsWithoutActionMetadata() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    ActionInput ordinary = ActionInputHelper.fromPath("data/secret");
    Path source = file("bin/compiler", "original");
    Path secret = file("data/secret", "secret");
    host.getRelative("bin/alias").createSymbolicLink(path("compiler"));
    PathFragment name = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    PathFragment secretName = path("mapped/secret");
    mapping.put(name, tool);
    mapping.put(aliasName, alias);
    mapping.put(secretName, ordinary);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder("tool").withTools(tool, alias).build(),
            mapping,
            new SandboxInputs(
                ImmutableMap.of(name, source, secretName, secret),
                ImmutableMap.of(),
                ImmutableMap.of(aliasName, path("compiler"))),
            metadata,
            host);

    mapping.clear();
    reset(metadata);
    Path tools = stageDetached(host, proof.snapshot(), proof);
    assertThat(tools.getRelative(name).isFile(Symlinks.NOFOLLOW)).isTrue();
    assertThat(tools.getRelative(aliasName).resolveSymbolicLinks())
        .isEqualTo(tools.getRelative(name));
    assertThat(tools.getRelative(secretName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(Files.isSameFile(source.getPathFile().toPath(),
        tools.getRelative(name).getPathFile().toPath())).isFalse();
  }

  @Test
  public void detachedReceiptRequiresExactSelectionManifestModesAndExecRoot() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder("tool").withTool(tool).build(),
            mapping,
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
            metadata,
            host);

    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(
            false, base, worker, host, proof.snapshot(), proof, proof.selectionKey()));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(
            true, base, worker, host, proof.snapshot(), null, proof.selectionKey()));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(
            true, base, worker, host, proof.snapshot(), proof, null));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(
            true, base, worker, host, proof.snapshot(), proof, "other-selection"));
    ToolBootstrapSnapshot missingModes = new ToolBootstrapSnapshot(proof.snapshot().tools());
    assertThrows(IOException.class, () -> stageDetached(host, missingModes, proof));
    ToolBootstrapSnapshot differentMode =
        new ToolBootstrapSnapshot(
            proof.snapshot().tools(),
            ImmutableMap.of(name, proof.snapshot().fileModes().get(name) ^ 0100));
    assertThrows(IOException.class, () -> stageDetached(host, differentMode, proof));
    Path otherHost = host.getParentDirectory().getChild("other-host");
    otherHost.createDirectory();
    assertThrows(IOException.class, () -> stageDetached(otherHost, proof.snapshot(), proof));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void detachedReceiptRejectsSameByteReplacementAndChangedBytes() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder("tool").withTool(tool).build(),
            mapping,
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
            metadata,
            host);

    Files.move(source.getPathFile().toPath(), host.getRelative("bin/old").getPathFile().toPath());
    file("bin/compiler", "original");
    assertThrows(IOException.class, () -> stageDetached(host, proof.snapshot(), proof));
    FileSystemUtils.writeContent(source, "changed!".getBytes(UTF_8));
    assertThrows(IOException.class, () -> stageDetached(host, proof.snapshot(), proof));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void detachedReceiptRejectsRetargetedLinkBeforePublishing() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    Path source = file("bin/compiler", "original");
    Path link = host.getRelative("bin/alias");
    link.createSymbolicLink(path("compiler"));
    PathFragment name = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    mapping.put(name, tool);
    mapping.put(aliasName, alias);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder("tool").withTools(tool, alias).build(),
            mapping,
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(),
                ImmutableMap.of(aliasName, path("compiler"))),
            metadata,
            host);

    link.delete();
    link.createSymbolicLink(path("../../secret"));
    assertThrows(IOException.class, () -> stageDetached(host, proof.snapshot(), proof));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void warmProofRejectsStaleBytesAndMetadataAndRehashesChangedSource() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());

    WarmToolProof cold =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);
    WarmToolProof warm =
        DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, cold);
    assertThat(warm.snapshot().sameManifest(cold.snapshot())).isTrue();

    FileSystemUtils.writeContent(source, "changed!".getBytes(UTF_8));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, warm));
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    WarmToolProof updated =
        DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, warm);
    assertThat(updated.snapshot().sameManifest(warm.snapshot())).isFalse();

    when(metadata.getInputMetadata(tool)).thenReturn(value(file("bin/other", "invalid!")));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, updated));
  }

  @Test
  public void warmProofFallsBackAfterSameByteInodeReplacement() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof cold =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    Files.move(source.getPathFile().toPath(), host.getRelative("bin/old").getPathFile().toPath());
    file("bin/compiler", "original");
    WarmToolProof replaced =
        DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, cold);
    assertThat(replaced.snapshot().sameManifest(cold.snapshot())).isTrue();
    assertThat(
            DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, replaced)
                .snapshot().sameManifest(replaced.snapshot()))
        .isTrue();
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, base, cold));
  }

  @Test
  public void warmProofRechecksRelocatedDeclaredToolAndChangesManifest() throws Exception {
    ActionInput original = ActionInputHelper.fromPath("bin/compiler");
    ActionInput replacement = ActionInputHelper.fromPath("bin/replacement");
    Path source = file("bin/compiler", "original");
    Path relocated = file("bin/replacement", "replaced");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, original);
    when(metadata.getInputMetadata(original)).thenReturn(value(source));
    WarmToolProof cold =
        DarwinCloneWorkerTools.captureColdVerified(
            new SpawnBuilder("tool").withTool(original).build(),
            mapping,
            new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
            metadata,
            host);

    mapping.put(name, replacement);
    when(metadata.getInputMetadata(replacement)).thenReturn(value(relocated));
    WarmToolProof updated =
        DarwinCloneWorkerTools.verifyWarm(
            new SpawnBuilder("tool").withTool(replacement).build(),
            mapping,
            new SandboxInputs(
                ImmutableMap.of(name, relocated), ImmutableMap.of(), ImmutableMap.of()),
            metadata,
            host,
            cold);

    assertThat(updated.snapshot().sameManifest(cold.snapshot())).isFalse();
    assertThat(updated.snapshot().tools().get(name).source())
        .isEqualTo(path("bin/replacement"));
    source.delete();
    assertThrows(IOException.class, () -> stageDetached(host, cold.snapshot(), cold));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void modeOnlyChangeInvalidatesCapturedManifestAndColdStage() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());

    WarmToolProof original =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);
    source.setExecutable(!source.isExecutable());
    WarmToolProof changed =
        DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, original);

    assertThat(changed.snapshot().sameManifest(original.snapshot())).isFalse();
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(
            true, base, worker, host, original.snapshot()));
    assertThat(worker.getChild("tools").exists()).isFalse();
  }

  @Test
  public void warmProofInvalidatesManifestOnExecutableModeDrift() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof cold =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    Files.setPosixFilePermissions(
        source.getPathFile().toPath(),
        java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x"));
    assertThat(
            DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, cold)
                .snapshot().sameManifest(cold.snapshot()))
        .isFalse();
  }

  @Test
  public void snapshotStagesOnlyDeclaredToolsWithoutRetainingMetadata() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    ActionInput ordinary = ActionInputHelper.fromPath("data/secret");
    Path source = file("bin/compiler", "original");
    Path secret = file("data/secret", "secret");
    PathFragment name = path("mapped/compiler");
    PathFragment secretName = path("mapped/secret");
    mapping.put(name, tool);
    mapping.put(secretName, ordinary);
    byte[] digest = source.getDigest();
    when(metadata.getInputMetadata(tool))
        .thenReturn(FileArtifactValue.createForNormalFile(digest, null, source.getFileSize()));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs allInputs =
        new SandboxInputs(ImmutableMap.of(name, source, secretName, secret),
            ImmutableMap.of(), ImmutableMap.of());

    ToolBootstrapSnapshot snapshot =
        DarwinCloneWorkerTools.capture(spawn, mapping, allInputs, metadata, host);
    mapping.clear();
    digest[0] ^= 1;
    Path tools = DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot);

    assertThat(tools.getRelative(name).isFile(Symlinks.NOFOLLOW)).isTrue();
    assertThat(tools.getRelative(secretName).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(Files.isSameFile(source.getPathFile().toPath(),
        tools.getRelative(name).getPathFile().toPath())).isFalse();
  }

  @Test
  public void snapshotRejectsSourceReplacementAndLinkRetargetBeforePublishing() throws Exception {
    ActionInput original = ActionInputHelper.fromPath("bin/compiler");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    Path source = file("bin/compiler", "original");
    Path link = host.getRelative("bin/alias");
    link.createSymbolicLink(path("compiler"));
    PathFragment name = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    mapping.put(name, original);
    mapping.put(aliasName, alias);
    when(metadata.getInputMetadata(original)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTools(original, alias).build();
    SandboxInputs allInputs = new SandboxInputs(ImmutableMap.of(name, source),
        ImmutableMap.of(), ImmutableMap.of(aliasName, path("compiler")));
    ToolBootstrapSnapshot snapshot =
        DarwinCloneWorkerTools.capture(spawn, mapping, allInputs, metadata, host);

    link.delete();
    link.createSymbolicLink(path("../../secret"));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    link.delete();
    link.createSymbolicLink(path("compiler"));
    FileSystemUtils.writeContent(source, "changed".getBytes(UTF_8));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void snapshotRejectsMissingOrForgedMappingBeforeCapture() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();

    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.capture(
        spawn, mapping, new SandboxInputs(ImmutableMap.of(), ImmutableMap.of(), ImmutableMap.of()),
        metadata, host));
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.capture(
        spawn, mapping, new SandboxInputs(ImmutableMap.of(name, host.getRelative("other")),
            ImmutableMap.of(), ImmutableMap.of()), metadata, host));
  }

  @Test
  public void snapshotRejectsNewHardlinkAndSymlinkedParentAfterCapture() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    ToolBootstrapSnapshot snapshot = DarwinCloneWorkerTools.capture(
        new SpawnBuilder("tool").withTool(tool).build(), mapping,
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of()),
        metadata, host);

    java.nio.file.Path sibling = host.getRelative("bin/peer").getPathFile().toPath();
    Files.createLink(sibling, source.getPathFile().toPath());
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    Files.delete(sibling);
    Files.move(host.getChild("bin").getPathFile().toPath(),
        host.getChild("real-bin").getPathFile().toPath());
    host.getChild("bin").createSymbolicLink(path("real-bin"));
    assertThrows(IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void privatePhysicalToolIsNotHostInodeAndDisabledByDefault() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs = new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());

    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.stageBeforeLaunch(
        false, base, worker, host, spawn, mapping, inputs, metadata));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();

    Path privateFile = stage(spawn, ImmutableMap.of(name, source)).getRelative(name);
    assertThat(Files.isSameFile(source.getPathFile().toPath(), privateFile.getPathFile().toPath()))
        .isFalse();
    FileSystemUtils.writeContent(privateFile, "private".getBytes(UTF_8));
    assertThat(new String(Files.readAllBytes(source.getPathFile().toPath()), UTF_8))
        .isEqualTo("original");
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(name, source)));
  }

  @Test
  public void changedSourceAndMismatchedDestinationFailBeforePublishing() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    FileArtifactValue expected = value(source);
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(expected);
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();

    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(path("other"), source)));
    FileSystemUtils.writeContent(source, "changed".getBytes(UTF_8));
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(name, source)));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void symlinkEscapeAndSymlinkedParentAreRejected() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path inside = file("real/compiler", "outside");
    Path outside = host.getParentDirectory().getRelative("outside/compiler");
    outside.getParentDirectory().createDirectory();
    FileSystemUtils.writeContent(outside, "outside".getBytes(UTF_8));
    Path source = host.getRelative("bin/compiler");
    source.getParentDirectory().createDirectory();
    source.createSymbolicLink(path("../../real/compiler"));
    PathFragment name = path("mapped/compiler");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(outside));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();

    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(name, source)));
    source.delete();
    source.getParentDirectory().delete();
    host.getChild("bin").createSymbolicLink(path("real"));
    when(metadata.getInputMetadata(tool)).thenReturn(value(inside));
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(name, source)));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void toolAndMultipleRunfilesInstallAtExactMappedLocations() throws Exception {
    ActionInput launcher = ActionInputHelper.fromPath("bin/launcher");
    Path launcherFile = file("bin/launcher", "launcher");
    mapping.put(path("alias/launcher"), launcher);
    when(metadata.getInputMetadata(launcher)).thenReturn(value(launcherFile));

    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact first = mock(SourceArtifact.class);
    SourceArtifact second = mock(SourceArtifact.class);
    when(first.getExecPath()).thenReturn(path("data/one"));
    when(second.getExecPath()).thenReturn(path("data/two"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/launcher.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("pkg/one"), first);
    layout.put(path("pkg/two"), second);
    when(tree.getMapping()).thenReturn(layout);
    Path one = file("data/one", "one");
    Path two = file("data/two", "two");
    RunfilesArtifactValue runfilesValue =
        new RunfilesArtifactValue(
            tree, ImmutableList.of(first, second), ImmutableList.of(value(one), value(two)),
            ImmutableList.of(), ImmutableList.of(), ImmutableList.of(), ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    PathFragment oneName = path("bin/launcher.runfiles/pkg/one");
    PathFragment twoName = path("bin/launcher.runfiles/pkg/two");
    mapping.put(oneName, first);
    mapping.put(twoName, second);
    Spawn spawn = new SpawnBuilder("tool").withTools(launcher, runfiles).build();

    mapping.remove(twoName);
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(
        path("alias/launcher"), launcherFile, oneName, one)));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
    mapping.put(twoName, second);

    Path tools = stage(spawn, ImmutableMap.of(
        path("alias/launcher"), launcherFile, oneName, one, twoName, two));
    assertThat(new String(Files.readAllBytes(tools.getRelative(oneName).getPathFile().toPath()), UTF_8))
        .isEqualTo("one");
    assertThat(new String(Files.readAllBytes(tools.getRelative(twoName).getPathFile().toPath()), UTF_8))
        .isEqualTo("two");
    assertThat(Files.isSameFile(one.getPathFile().toPath(), tools.getRelative(oneName).getPathFile().toPath()))
        .isFalse();
    assertThat(tools.getRelative("alias/launcher").isFile(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void containedDirectAliasUsesOnlyDeclaredPrivateTarget() throws Exception {
    ActionInput original = ActionInputHelper.fromPath("bin/compiler");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    Path source = file("bin/compiler", "original");
    Path link = host.getRelative("bin/alias");
    link.createSymbolicLink(path("compiler"));
    PathFragment originalName = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    mapping.put(originalName, original);
    mapping.put(aliasName, alias);
    when(metadata.getInputMetadata(original)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTools(original, alias).build();

    Path tools = stage(spawn, ImmutableMap.of(originalName, source),
        ImmutableMap.of(aliasName, path("compiler")));
    Path privateFile = tools.getRelative(originalName);
    Path privateAlias = tools.getRelative(aliasName);
    assertThat(privateAlias.isSymbolicLink()).isTrue();
    assertThat(privateAlias.readSymbolicLinkUnchecked()).isEqualTo(path("compiler"));
    assertThat(privateAlias.resolveSymbolicLinks()).isEqualTo(privateFile);
    assertThat(Files.isSameFile(source.getPathFile().toPath(), privateFile.getPathFile().toPath()))
        .isFalse();
    FileSystemUtils.writeContent(privateFile, "private".getBytes(UTF_8));
    assertThat(new String(Files.readAllBytes(source.getPathFile().toPath()), UTF_8))
        .isEqualTo("original");
  }

  @Test
  public void runfilesAliasAndImplicitEmptyEntryArePrivatelyStaged() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact original = mock(SourceArtifact.class);
    SourceArtifact alias = mock(SourceArtifact.class);
    when(original.getExecPath()).thenReturn(path("data/original"));
    when(alias.getExecPath()).thenReturn(path("data/alias"));
    Path source = file("data/original", "original");
    host.getRelative("data/alias").createSymbolicLink(path("original"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("pkg/original"), original);
    layout.put(path("pkg/alias"), alias);
    layout.put(path("pkg/empty"), null);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue runfilesValue =
        new RunfilesArtifactValue(tree, ImmutableList.of(original, alias),
            ImmutableList.of(value(source), value(source)), ImmutableList.of(),
            ImmutableList.of(), ImmutableList.of(), ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    PathFragment originalName = path("bin/tool.runfiles/pkg/original");
    PathFragment aliasName = path("bin/tool.runfiles/pkg/alias");
    PathFragment emptyName = path("bin/tool.runfiles/pkg/empty");
    mapping.put(originalName, original);
    mapping.put(aliasName, alias);
    mapping.put(emptyName, VirtualActionInput.EMPTY_MARKER);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(originalName, source);
    files.put(emptyName, null);

    ToolBootstrapSnapshot snapshot = DarwinCloneWorkerTools.capture(
        spawn, mapping,
        new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of(aliasName, path("original"))),
        metadata, host);
    Path otherWorker = base.getChild("other-worker");
    otherWorker.createDirectory();
    Path snapshotTools = DarwinCloneWorkerTools.stageBeforeLaunch(
        true, base, otherWorker, host, snapshot);
    assertThat(snapshotTools.getRelative(aliasName).resolveSymbolicLinks())
        .isEqualTo(snapshotTools.getRelative(originalName));
    assertThat(snapshotTools.getRelative(emptyName).getFileSize()).isEqualTo(0);
    assertThat(Files.isSameFile(source.getPathFile().toPath(),
        snapshotTools.getRelative(originalName).getPathFile().toPath())).isFalse();

    Path tools = stage(spawn, files, ImmutableMap.of(aliasName, path("original")));
    assertThat(tools.getRelative(aliasName).resolveSymbolicLinks())
        .isEqualTo(tools.getRelative(originalName));
    assertThat(tools.getRelative(emptyName).getFileSize()).isEqualTo(0);
    assertThat(Files.isSameFile(source.getPathFile().toPath(),
        tools.getRelative(originalName).getPathFile().toPath())).isFalse();
  }

  @Test
  public void treeBackedDirectoryAliasesStageOnlyTheDeclaredPrivatePackage() throws Exception {
    ArtifactRoot output = ArtifactRoot.asDerivedRoot(host, RootType.OUTPUT, path("out"));
    TreeArtifact packageTree =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(output, path("out/pkg"));
    TreeFileArtifact child = TreeFileArtifact.createTreeOutput(packageTree, "index.js");
    Path source = file("out/pkg/index.js", "module.exports = 1");
    TreeArtifactValue treeValue =
        TreeArtifactValue.newBuilder(packageTree).putChild(child, value(source)).build();
    SourceArtifact alias = mock(SourceArtifact.class);
    when(alias.getExecPath()).thenReturn(path("out/alias"));
    when(alias.isSymlink()).thenReturn(true);
    SourceArtifact secondAlias = mock(SourceArtifact.class);
    when(secondAlias.getExecPath()).thenReturn(path("out/second_alias"));
    when(secondAlias.isSymlink()).thenReturn(true);
    Path hostAlias = host.getRelative("out/alias");
    Path hostSecondAlias = host.getRelative("out/second_alias");
    PathFragment hostTarget = host.getRelative("out/pkg").asFragment();
    hostAlias.createSymbolicLink(hostTarget);
    hostSecondAlias.createSymbolicLink(hostTarget);

    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree layout = mock(RunfilesTree.class);
    when(layout.getExecPath()).thenReturn(path("bin/worker.runfiles"));
    SortedMap<PathFragment, Artifact> members = new TreeMap<>();
    members.put(path("deps/pkg"), packageTree);
    members.put(path("deps/alias"), alias);
    members.put(path("deps/second_alias"), secondAlias);
    when(layout.getMapping()).thenReturn(members);
    RunfilesArtifactValue runfilesValue =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(alias, secondAlias),
            ImmutableList.of(value(source), value(source)),
            ImmutableList.of(packageTree),
            ImmutableList.of(treeValue),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    PathFragment childName = path("bin/worker.runfiles/deps/pkg/index.js");
    PathFragment aliasName = path("bin/worker.runfiles/deps/alias");
    PathFragment secondAliasName = path("bin/worker.runfiles/deps/second_alias");
    mapping.put(childName, child);
    mapping.put(aliasName, alias);
    mapping.put(secondAliasName, secondAlias);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(childName, source),
            ImmutableMap.of(),
            ImmutableMap.of(aliasName, hostTarget, secondAliasName, hostTarget));

    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);
    ToolBootstrapSnapshot snapshot = proof.snapshot();
    assertThat(
            DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof)
                .snapshot().sameManifest(snapshot))
        .isTrue();
    assertThat(snapshot.tools().get(aliasName).kind())
        .isEqualTo(ToolBootstrapSnapshot.Kind.DIR_LINK);
    assertThat(snapshot.tools().get(secondAliasName).kind())
        .isEqualTo(ToolBootstrapSnapshot.Kind.DIR_LINK);
    SourceArtifact mixed = mock(SourceArtifact.class);
    when(mixed.getExecPath()).thenReturn(path("out/unrelated.js"));
    Path mixedSource = file("out/unrelated.js", "not in package tree");
    members.put(path("deps/pkg/mixed.js"), mixed);
    RunfilesArtifactValue mixedRunfiles =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(alias, secondAlias, mixed),
            ImmutableList.of(value(source), value(source), value(mixedSource)),
            ImmutableList.of(packageTree),
            ImmutableList.of(treeValue),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(mixedRunfiles);
    PathFragment mixedName = path("bin/worker.runfiles/deps/pkg/mixed.js");
    mapping.put(mixedName, mixed);
    Map<PathFragment, Path> mixedFiles = new HashMap<>(inputs.getFiles());
    mixedFiles.put(mixedName, mixedSource);
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.capture(
            spawn,
            mapping,
            new SandboxInputs(mixedFiles, ImmutableMap.of(), inputs.getSymlinks()),
            metadata,
            host));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(
            spawn,
            mapping,
            new SandboxInputs(mixedFiles, ImmutableMap.of(), inputs.getSymlinks()),
            metadata,
            host,
            proof));
    mapping.remove(mixedName);
    members.remove(path("deps/pkg/mixed.js"));
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    file("out/pkg/undeclared.js", "extra");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.capture(spawn, mapping, inputs, metadata, host));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof));
    host.getRelative("out/pkg/undeclared.js").delete();
    file("out/pkg/undeclared.js", "extra");
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof));
    host.getRelative("out/pkg/undeclared.js").delete();
    source.delete();
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.capture(spawn, mapping, inputs, metadata, host));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof));
    file("out/pkg/index.js", "module.exports = 1");
    hostSecondAlias.delete();
    hostSecondAlias.createSymbolicLink(path("pkg"));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof));
    hostSecondAlias.delete();
    hostSecondAlias.createSymbolicLink(hostTarget);
    hostAlias.delete();
    hostAlias.createSymbolicLink(path("other"));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(spawn, mapping, inputs, metadata, host, proof));
    hostAlias.delete();
    hostAlias.createSymbolicLink(hostTarget);
    Path tools = DarwinCloneWorkerTools.stageBeforeLaunch(true, base, worker, host, snapshot);
    assertThat(tools.getRelative(aliasName).resolveSymbolicLinks())
        .isEqualTo(tools.getRelative("bin/worker.runfiles/deps/pkg"));
    assertThat(tools.getRelative(secondAliasName).resolveSymbolicLinks())
        .isEqualTo(tools.getRelative("bin/worker.runfiles/deps/pkg"));
    assertThat(Files.isSameFile(source.getPathFile().toPath(),
        tools.getRelative(childName).getPathFile().toPath())).isFalse();
  }

  @Test
  public void declaredFileInBazelExternalRepositoryIsClonedFromPhysicalSource()
      throws Exception {
    Path root = base.getParentDirectory();
    Path execRoot = root.getRelative("execroot/_main");
    execRoot.createDirectoryAndParents();
    Path contents = root.getRelative("cache/repos/v1/contents");
    Path physicalRepo = contents.getRelative(
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            + "/12345678-1234-1234-1234-123456789abc");
    physicalRepo.createDirectoryAndParents();
    Path physicalFile = physicalRepo.getChild("fs.cjs");
    FileSystemUtils.writeContent(physicalFile, "patch".getBytes(UTF_8));
    Path external = root.getChild("external");
    external.createDirectory();
    external.getChild("repo").createSymbolicLink(physicalRepo.asFragment());
    Path execExternal = execRoot.getChild("external");
    execExternal.createDirectory();
    Path repoAlias = execExternal.getChild("repo");
    repoAlias.createSymbolicLink(external.getChild("repo").asFragment());

    PathFragment name = path("runfiles/patch/fs.cjs");
    ActionInput tool = ActionInputHelper.fromPath("external/repo/fs.cjs");
    Path spelled = execRoot.getRelative(tool.getExecPath());
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(physicalFile));
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, spelled), ImmutableMap.of(), ImmutableMap.of());
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    Path hostileRepo = root.getChild("vendor");
    hostileRepo.createDirectory();
    FileSystemUtils.writeContent(hostileRepo.getChild("fs.cjs"), "patch".getBytes(UTF_8));
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(hostileRepo.asFragment());
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.captureColdVerified(
        spawn, mapping, inputs, metadata, execRoot, contents));
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.isVerifiedToolFileSource(
        execRoot, tool.getExecPath(), contents));
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(physicalRepo.asFragment());
    repoAlias.delete();
    repoAlias.createDirectory();
    FileSystemUtils.writeContent(repoAlias.getChild("fs.cjs"), "patch".getBytes(UTF_8));
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.captureColdVerified(
        spawn, mapping, inputs, metadata, execRoot, contents));
    repoAlias.getChild("fs.cjs").delete();
    repoAlias.delete();
    repoAlias.createSymbolicLink(external.getChild("repo").asFragment());
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.captureColdVerified(
        spawn, mapping, inputs, metadata, execRoot));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(
            spawn, mapping, inputs, metadata, execRoot, contents);
    assertThat(proof.matchesTrustedRepoContentsRoot(contents)).isTrue();
    assertThat(proof.matchesTrustedRepoContentsRoot(root.getChild("other-cache"))).isFalse();
    assertThat(proof.matchesTrustedRepoContentsRoot(null)).isFalse();
    ToolBootstrapSnapshot snapshot = proof.snapshot();
    assertThat(
            DarwinCloneWorkerTools.verifyWarm(
                spawn, mapping, inputs, metadata, execRoot, contents, proof)
                .snapshot().sameManifest(snapshot))
        .isTrue();
    assertThrows(IOException.class, () -> DarwinCloneWorkerTools.verifyWarm(
        spawn, mapping, inputs, metadata, execRoot, null, proof));
    repoAlias.delete();
    repoAlias.createSymbolicLink(physicalRepo.asFragment());
    assertThrows(
        IOException.class,
        () -> stageDetached(execRoot, snapshot, proof));
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(
            spawn, mapping, inputs, metadata, execRoot, contents, proof));
    repoAlias.delete();
    repoAlias.createSymbolicLink(external.getChild("repo").asFragment());
    Path alternateRepo = root.getChild("alternate-vendor");
    alternateRepo.createDirectory();
    FileSystemUtils.writeContent(alternateRepo.getChild("fs.cjs"), "patch".getBytes(UTF_8));
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(alternateRepo.asFragment());
    assertThrows(
        IOException.class,
        () -> DarwinCloneWorkerTools.verifyWarm(
            spawn, mapping, inputs, metadata, execRoot, contents, proof));
    assertThrows(IOException.class, () -> stageDetached(execRoot, snapshot, proof));
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(physicalRepo.asFragment());
    Path secondCachedRepo = contents.getRelative(
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            + "/12345678-1234-1234-1234-123456789abd");
    secondCachedRepo.createDirectoryAndParents();
    FileSystemUtils.writeContent(secondCachedRepo.getChild("fs.cjs"), "patch".getBytes(UTF_8));
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(secondCachedRepo.asFragment());
    assertThrows(IOException.class, () -> stageDetached(execRoot, snapshot, proof));
    WarmToolProof refetched = DarwinCloneWorkerTools.verifyWarm(
        spawn, mapping, inputs, metadata, execRoot, contents, proof);
    assertThat(refetched.snapshot().sameManifest(snapshot)).isTrue();
    Path refreshedWorker = base.getChild("refetched-worker");
    refreshedWorker.createDirectory();
    Path refreshedTools = DarwinCloneWorkerTools.stageBeforeLaunch(
        true, base, refreshedWorker, execRoot, refetched.snapshot(), refetched,
        refetched.selectionKey());
    assertThat(refreshedTools.getRelative(name).getDigest()).isEqualTo(physicalFile.getDigest());
    external.getChild("repo").delete();
    external.getChild("repo").createSymbolicLink(physicalRepo.asFragment());
    Path tools = stageDetached(execRoot, snapshot, proof);
    assertThat(Files.isSameFile(
        physicalFile.getPathFile().toPath(), tools.getRelative(name).getPathFile().toPath()))
        .isFalse();
    FileSystemUtils.writeContent(tools.getRelative(name), "private".getBytes(UTF_8));
    assertThat(new String(Files.readAllBytes(physicalFile.getPathFile().toPath()), UTF_8))
        .isEqualTo("patch");
  }

  @Test
  public void unsafeAliasesFailBeforePublishing() throws Exception {
    ActionInput original = ActionInputHelper.fromPath("bin/compiler");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    Path source = file("bin/compiler", "original");
    Path link = host.getRelative("bin/alias");
    file("bin/undeclared", "secret");
    PathFragment originalName = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    mapping.put(originalName, original);
    mapping.put(aliasName, alias);
    when(metadata.getInputMetadata(original)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTools(original, alias).build();
    for (String text : new String[] {
        source.getPathString(), "../../outside", "missing", "alias", "undeclared"}) {
      link.createSymbolicLink(path(text));
      assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(originalName, source),
          ImmutableMap.of(aliasName, path(text))));
      assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
      link.delete();
    }
    link.createSymbolicLink(path("compiler"));
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(originalName, source),
        ImmutableMap.of(aliasName, path("undeclared"))));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void symlinkedSourceParentIsRejected() throws Exception {
    ActionInput original = ActionInputHelper.fromPath("linked/compiler");
    ActionInput alias = ActionInputHelper.fromPath("linked/alias");
    Path physicalSource = file("bin/compiler", "original");
    host.getChild("linked").createSymbolicLink(path("bin"));
    host.getRelative("bin/alias").createSymbolicLink(path("compiler"));
    Path source = host.getRelative("linked/compiler");
    PathFragment originalName = path("mapped/compiler");
    PathFragment aliasName = path("mapped/alias");
    mapping.put(originalName, original);
    mapping.put(aliasName, alias);
    when(metadata.getInputMetadata(original)).thenReturn(value(physicalSource));
    Spawn spawn = new SpawnBuilder("tool").withTools(original, alias).build();
    assertThrows(IOException.class, () -> stage(spawn, ImmutableMap.of(originalName, source),
        ImmutableMap.of(aliasName, path("compiler"))));
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }
}
