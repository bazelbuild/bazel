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
import static org.junit.Assume.assumeTrue;
import static org.mockito.Mockito.mock;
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
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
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
public final class DarwinSealedWorkerToolCandidateTest {
  private Path host;
  private Path worker;
  private final InputMetadataProvider metadata = mock(InputMetadataProvider.class);
  private final SortedMap<PathFragment, ActionInput> mapping =
      new TreeMap<>(HIERARCHICAL_COMPARATOR);

  @Before
  public void setUp() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path root =
        new UnixFileSystem(DigestHashFunction.SHA256, "")
            .getPath(Files.createTempDirectory(tmp, "sealed-tool-candidate-").toString())
            .resolveSymbolicLinks();
    host = root.getChild("host");
    host.createDirectory();
    worker = root.getChild("worker");
    worker.createDirectory();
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

  private boolean matches(
      boolean enabled,
      Spawn spawn,
      SandboxInputs inputs,
      WarmToolProof proof,
      ToolBootstrapSnapshot sealed) {
    return DarwinSealedWorkerToolCandidate.matches(
        enabled, spawn, mapping, inputs, metadata, host, proof, sealed);
  }

  @Test
  public void unchangedOnlyMatchesWhenEnabledAndDoesNotStageOrLaunch() throws Exception {
    PathFragment name = path("mapped/pkg/index.js");
    ActionInput tool = ActionInputHelper.fromPath("bin/index.js");
    Path source = file("bin/index.js", "module.exports = 1");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    assertThat(matches(false, spawn, inputs, proof, proof.snapshot())).isFalse();
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isTrue();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void implicitEmptyRunfileMatchesOnlyItsColdVerifiedInventory() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact original = mock(SourceArtifact.class);
    SourceArtifact alias = mock(SourceArtifact.class);
    when(original.getExecPath()).thenReturn(path("data/original"));
    when(alias.getExecPath()).thenReturn(path("data/alias"));
    when(alias.isSymlink()).thenReturn(true);
    Path source = file("data/original", "original");
    host.getRelative("data/alias").createSymbolicLink(path("original"));

    RunfilesTree layout = mock(RunfilesTree.class);
    when(layout.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> members = new TreeMap<>();
    members.put(path("pkg/original"), original);
    members.put(path("pkg/alias"), alias);
    members.put(path("pkg/empty"), null);
    when(layout.getMapping()).thenReturn(members);
    RunfilesArtifactValue runfilesValue =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(original, alias),
            ImmutableList.of(value(source), value(source)),
            ImmutableList.of(), ImmutableList.of(), ImmutableList.of(), ImmutableList.of());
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
    SandboxInputs inputs =
        new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of(aliasName, path("original")));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);
    assertThat(proof.snapshot().tools().get(emptyName).kind())
        .isEqualTo(ToolBootstrapSnapshot.Kind.EMPTY);

    assertThat(matches(false, spawn, inputs, proof, proof.snapshot())).isFalse();
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isTrue();

    files.remove(emptyName);
    assertThat(
            matches(
                true,
                spawn,
                new SandboxInputs(
                    files, ImmutableMap.of(), ImmutableMap.of(aliasName, path("original"))),
                proof,
                proof.snapshot()))
        .isFalse();
    files.put(emptyName, source);
    assertThat(
            matches(
                true,
                spawn,
                new SandboxInputs(
                    files, ImmutableMap.of(), ImmutableMap.of(aliasName, path("original"))),
                proof,
                proof.snapshot()))
        .isFalse();
    files.put(emptyName, null);
    assertThat(
            matches(
                true,
                spawn,
                new SandboxInputs(
                    files,
                    ImmutableMap.of(),
                    ImmutableMap.of(aliasName, path("original"), emptyName, path("original"))),
                proof,
                proof.snapshot()))
        .isFalse();

    Tool empty = proof.snapshot().tools().get(emptyName);
    Map<PathFragment, Tool> forged = new HashMap<>(proof.snapshot().tools());
    forged.put(
        emptyName,
        new Tool(
            ToolBootstrapSnapshot.Kind.EMPTY,
            null,
            null,
            empty.digest().substring(1).concat(empty.digest().substring(0, 1))));
    assertThat(
            matches(
                true,
                spawn,
                inputs,
                proof,
                new ToolBootstrapSnapshot(forged, proof.snapshot().fileModes())))
        .isFalse();

    mapping.remove(emptyName);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    mapping.put(emptyName, ActionInputHelper.fromPath("data/empty"));
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    mapping.put(emptyName, VirtualActionInput.EMPTY_MARKER);
    members.remove(path("pkg/empty"));
    RunfilesArtifactValue omitted =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(original, alias),
            ImmutableList.of(value(source), value(source)),
            ImmutableList.of(), ImmutableList.of(), ImmutableList.of(), ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(omitted);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    members.put(path("pkg/empty"), null);
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isTrue();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void changedDigestMissingMetadataAndModeAreNotEquivalent() throws Exception {
    PathFragment name = path("mapped/compiler");
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    when(metadata.getInputMetadata(tool))
        .thenReturn(
            FileArtifactValue.createForNormalFile(new byte[32], null, source.getFileSize()));
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    when(metadata.getInputMetadata(tool)).thenReturn(null);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    when(metadata.getInputMetadata(tool))
        .thenReturn(
            FileArtifactValue.createForRemoteFile(source.getDigest(), source.getFileSize(), 1));
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    source.setExecutable(!source.isExecutable());
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void sameSizeSourceReplacementWithStaleDigestIsNotEquivalent() throws Exception {
    PathFragment name = path("mapped/compiler");
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    Files.move(
        source.getPathFile().toPath(), host.getRelative("bin/old").getPathFile().toPath());
    file("bin/compiler", "changed!");
    assertThat(source.getFileSize()).isEqualTo(8);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void changedMappingAndAddedChildAreNotEquivalent() throws Exception {
    PathFragment name = path("mapped/pkg/index.js");
    ActionInput tool = ActionInputHelper.fromPath("bin/index.js");
    Path source = file("bin/index.js", "original");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    ActionInput replacement = ActionInputHelper.fromPath("bin/other.js");
    Path other = file("bin/other.js", "original");
    when(metadata.getInputMetadata(replacement)).thenReturn(value(other));
    mapping.put(name, replacement);
    assertThat(
            matches(
                true,
                new SpawnBuilder("tool").withTool(replacement).build(),
                new SandboxInputs(
                    ImmutableMap.of(name, other), ImmutableMap.of(), ImmutableMap.of()),
                proof,
                proof.snapshot()))
        .isFalse();

    mapping.put(name, tool);
    PathFragment childName = path("mapped/pkg/added.js");
    ActionInput child = ActionInputHelper.fromPath("bin/added.js");
    Path childSource = file("bin/added.js", "extra");
    when(metadata.getInputMetadata(child)).thenReturn(value(childSource));
    mapping.put(childName, child);
    Spawn addedSpawn = new SpawnBuilder("tool").withTools(tool, child).build();
    assertThat(
            matches(
                true,
                addedSpawn,
                new SandboxInputs(
                    ImmutableMap.of(name, source, childName, childSource),
                    ImmutableMap.of(),
                    ImmutableMap.of()),
                proof,
                proof.snapshot()))
        .isFalse();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void relativeLinkMustRetainItsDeclaredTopologyAndSealedSnapshot() throws Exception {
    PathFragment name = path("mapped/compiler");
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Path source = file("bin/compiler", "original");
    mapping.put(name, tool);
    when(metadata.getInputMetadata(tool)).thenReturn(value(source));
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SandboxInputs inputs =
        new SandboxInputs(ImmutableMap.of(name, source), ImmutableMap.of(), ImmutableMap.of());
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);

    Tool old = proof.snapshot().tools().get(name);
    ToolBootstrapSnapshot fake =
        new ToolBootstrapSnapshot(
            Map.of(name, new Tool(old.kind(), path("bin/fake"), null, old.digest())),
            proof.snapshot().fileModes());
    assertThat(matches(true, spawn, inputs, proof, fake)).isFalse();
    assertThat(
            matches(
                true, spawn, inputs, proof, new ToolBootstrapSnapshot(proof.snapshot().tools())))
        .isFalse();
    assertThat(
            DarwinSealedWorkerToolCandidate.matches(
                true, spawn, mapping, inputs, metadata, worker, proof, proof.snapshot()))
        .isFalse();

    PathFragment linkName = path("mapped/alias");
    ActionInput alias = ActionInputHelper.fromPath("bin/alias");
    host.getRelative("bin/alias").createSymbolicLink(path("compiler"));
    mapping.put(linkName, alias);
    Spawn withLink = new SpawnBuilder("tool").withTools(tool, alias).build();
    SandboxInputs linkedInputs =
        new SandboxInputs(
            ImmutableMap.of(name, source),
            ImmutableMap.of(),
            ImmutableMap.of(linkName, path("compiler")));
    WarmToolProof linked =
        DarwinCloneWorkerTools.captureColdVerified(withLink, mapping, linkedInputs, metadata, host);
    assertThat(matches(true, withLink, linkedInputs, linked, linked.snapshot())).isTrue();
    Path hostLink = host.getRelative("bin/alias");
    hostLink.delete();
    hostLink.createSymbolicLink(path("elsewhere"));
    assertThat(matches(true, withLink, linkedInputs, linked, linked.snapshot())).isFalse();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }

  @Test
  public void completeTreeArtifactDirectoryAliasMatchesOnlySealedManifest() throws Exception {
    ArtifactRoot output = ArtifactRoot.asDerivedRoot(host, RootType.OUTPUT, path("out"));
    TreeArtifact tree =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(output, path("out/pkg"));
    TreeFileArtifact child = TreeFileArtifact.createTreeOutput(tree, "index.js");
    Path source = file("out/pkg/index.js", "module.exports = 1");
    TreeArtifactValue treeValue =
        TreeArtifactValue.newBuilder(tree).putChild(child, value(source)).build();
    SourceArtifact alias = mock(SourceArtifact.class);
    when(alias.getExecPath()).thenReturn(path("out/alias"));
    when(alias.isSymlink()).thenReturn(true);
    Path bridge = host.getRelative("out/bridge");
    bridge.createSymbolicLink(path("pkg"));
    PathFragment hostTarget = bridge.asFragment();
    Path hostAlias = host.getRelative("out/alias");
    hostAlias.createSymbolicLink(hostTarget);

    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree layout = mock(RunfilesTree.class);
    when(layout.getExecPath()).thenReturn(path("bin/worker.runfiles"));
    SortedMap<PathFragment, Artifact> members = new TreeMap<>();
    members.put(path("deps/pkg"), tree);
    members.put(path("deps/alias"), alias);
    when(layout.getMapping()).thenReturn(members);
    RunfilesArtifactValue runfilesValue =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(alias),
            ImmutableList.of(value(source)),
            ImmutableList.of(tree),
            ImmutableList.of(treeValue),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(runfilesValue);
    PathFragment childName = path("bin/worker.runfiles/deps/pkg/index.js");
    PathFragment aliasName = path("bin/worker.runfiles/deps/alias");
    mapping.put(childName, child);
    mapping.put(aliasName, alias);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(childName, source),
            ImmutableMap.of(),
            ImmutableMap.of(aliasName, hostTarget));
    WarmToolProof proof =
        DarwinCloneWorkerTools.captureColdVerified(spawn, mapping, inputs, metadata, host);
    assertThat(proof.snapshot().tools().get(aliasName).kind())
        .isEqualTo(ToolBootstrapSnapshot.Kind.DIR_LINK);
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isTrue();

    file("out/other/index.js", "module.exports = 1");
    bridge.delete();
    bridge.createSymbolicLink(path("other"));
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    bridge.delete();
    bridge.createSymbolicLink(path("pkg"));

    hostAlias.delete();
    hostAlias.createSymbolicLink(path("elsewhere"));
    assertThat(matches(true, spawn, inputs, proof, proof.snapshot())).isFalse();
    hostAlias.delete();
    hostAlias.createSymbolicLink(hostTarget);
    TreeFileArtifact added = TreeFileArtifact.createTreeOutput(tree, "new.js");
    Path addedSource = file("out/pkg/new.js", "new");
    TreeArtifactValue expandedTree =
        TreeArtifactValue.newBuilder(tree)
            .putChild(child, value(source))
            .putChild(added, value(addedSource))
            .build();
    RunfilesArtifactValue expandedRunfiles =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(alias),
            ImmutableList.of(value(source)),
            ImmutableList.of(tree),
            ImmutableList.of(expandedTree),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadata.getRunfilesMetadata(runfiles)).thenReturn(expandedRunfiles);
    PathFragment newName = path("bin/worker.runfiles/deps/pkg/new.js");
    mapping.put(newName, added);
    assertThat(
            matches(
                true,
                spawn,
                new SandboxInputs(
                    ImmutableMap.of(childName, source, newName, addedSource),
                    ImmutableMap.of(),
                    ImmutableMap.of(aliasName, hostTarget)),
                proof,
                proof.snapshot()))
        .isFalse();
    assertThat(worker.getChild("tools").exists(Symlinks.NOFOLLOW)).isFalse();
  }
}
