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

package com.google.devtools.build.lib.worker;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactOwner;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class DarwinCloneWorkerMappedInputsTest {
  private final InMemoryFileSystem fs = new InMemoryFileSystem(DigestHashFunction.SHA256);
  private final Path root = fs.getPath("/exec");
  private final PathFragment destination = PathFragment.create("mapped/data");
  private final ActionInput input = ActionInputHelper.fromPath("pkg/data");
  private final InputMetadataProvider metadata = mock(InputMetadataProvider.class);
  private final byte[] digest = new byte[32];

  private SortedMap<PathFragment, ActionInput> mapping() {
    SortedMap<PathFragment, ActionInput> mapping =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    mapping.put(destination, input);
    return mapping;
  }

  private SandboxInputs inputs(Map<PathFragment, Path> files) {
    return new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
  }

  private Path source() throws IOException {
    Path source = root.getRelative(input.getExecPath());
    source.getParentDirectory().createDirectoryAndParents();
    try (var out = source.getOutputStream()) {
      out.write(1);
    }
    return source;
  }

  private void goodMetadata() throws Exception {
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(digest);
    when(metadata.getInputMetadataChecked(input)).thenReturn(value);
  }

  private FileArtifactValue flagMetadata(ActionInput flag, String contents) throws Exception {
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(
        MessageDigest.getInstance("SHA-256").digest(contents.getBytes(StandardCharsets.UTF_8)));
    when(metadata.getInputMetadataChecked(flag)).thenReturn(value);
    return value;
  }

  private Path declaredLink(ActionInput input, String raw) throws Exception {
    Path source = root.getRelative(input.getExecPath());
    source.getParentDirectory().createDirectoryAndParents();
    source.createSymbolicLink(PathFragment.create(raw));
    when(metadata.getInputMetadataChecked(input))
        .thenReturn(FileArtifactValue.createForUnresolvedSymlink(source));
    return source;
  }

  private ToolBootstrapSnapshot tools(Map<PathFragment, Tool> entries) {
    ToolBootstrapSnapshot snapshot = mock(ToolBootstrapSnapshot.class);
    when(snapshot.tools()).thenReturn(ImmutableMap.copyOf(entries));
    return snapshot;
  }

  private Tool tool(Kind kind, String source, String link) {
    Tool tool = mock(Tool.class);
    when(tool.kind()).thenReturn(kind);
    when(tool.source()).thenReturn(PathFragment.create(source));
    if (link != null) {
      when(tool.link()).thenReturn(PathFragment.create(link));
    }
    return tool;
  }

  private SortedMap<PathFragment, ActionInput> mapped(Object... pairs) {
    SortedMap<PathFragment, ActionInput> result =
        new TreeMap<>(PathFragment.HIERARCHICAL_COMPARATOR);
    for (int i = 0; i < pairs.length; i += 2) {
      result.put(PathFragment.create((String) pairs[i]), (ActionInput) pairs[i + 1]);
    }
    return result;
  }

  private Path write(String name, String contents) throws IOException {
    Path path = root.getRelative(name);
    path.getParentDirectory().createDirectoryAndParents();
    try (var out = path.getOutputStream()) {
      out.write(contents.getBytes(StandardCharsets.UTF_8));
    }
    return path;
  }

  @Test
  public void generatedInputIsMaterializedBeforeClonePrivateSelection() throws Exception {
    Path execRoot = fs.getPath("/output/execroot/_main");
    execRoot.createDirectoryAndParents();
    Path generated = execRoot.getRelative("bazel-out/config.json");
    PathFragment generatedName = PathFragment.create("bazel-out/config.json");
    Path repository = fs.getPath("/output/external/native");
    repository.createDirectoryAndParents();
    Path toolFile = repository.getChild("swcx-worker");
    try (var out = toolFile.getOutputStream()) {
      out.write(1);
    }
    Path alias = execRoot.getRelative("external/native");
    alias.getParentDirectory().createDirectoryAndParents();
    alias.createSymbolicLink(repository.asFragment());
    PathFragment toolName = PathFragment.create("external/native/swcx-worker");
    var mapped = mapped(toolName.getPathString(), ActionInputHelper.fromPath(toolName),
        generatedName.getPathString(), ActionInputHelper.fromPath(generatedName));
    var inputs = inputs(Map.of(toolName, execRoot.getRelative(toolName), generatedName, generated));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, toolName.getPathString(), null)));
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(MessageDigest.getInstance("SHA-256").digest(new byte[] {1}));
    when(value.isRemote()).thenReturn(true);
    when(metadata.getInputMetadataChecked(mapped.get(generatedName))).thenReturn(value);

    SpawnExecutionContext context = mock(SpawnExecutionContext.class);
    doAnswer(invocation -> {
      generated.getParentDirectory().createDirectoryAndParents();
      try (var out = generated.getOutputStream()) {
        out.write(1);
      }
      return null;
    }).when(context).prefetchInputsAndWait();

    assertThat(generated.exists()).isFalse();
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of(), null)
        .inputs()).isPresent();
    verify(context).prefetchInputsAndWait();

    generated.delete();
    generated.createSymbolicLink(toolFile.asFragment());
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void structuralIneligibilityDoesNotPrefetchClonePrivateInputs() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    ActionInput toolInput = ActionInputHelper.fromPath("bin/node");
    Path toolSource = write("bin/node", "tool");
    Path regularSource = write("pkg/data", "data");
    ToolBootstrapSnapshot snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);

    // A tool missing from the mapping cannot be supplied by materializing regular inputs.
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapping(), inputs(Map.of(destination, regularSource)), metadata, root,
        snapshot, Set.of(), List.of(), null).inputs()).isEmpty();

    var validMapping = mapped("tools/node", toolInput, "mapped/data", input);
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, validMapping,
        inputs(Map.of(toolName, toolSource, destination, root.getRelative("other/data"))),
        metadata, root, snapshot, Set.of(), List.of(), null).inputs()).isEmpty();

    PathFragment flagName = PathFragment.create("pkg/flags");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(flagName);
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapped("tools/node", toolInput, "pkg/flags", flag),
        new SandboxInputs(Map.of(toolName, toolSource, flagName, root.getRelative(flagName)),
            Map.of(flag, new byte[20]), Map.of()),
        metadata, root, snapshot, Set.of(flagName), List.of("@pkg/flags"), null).inputs()).isEmpty();

    verify(context, never()).prefetchInputsAndWait();
  }

  @Test
  public void mismatchedToolSnapshotDoesNotPrefetchRemoteRegularInput() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path wrongSource = write("bin/other", "wrong tool");
    write("bin/node", "verified tool");
    PathFragment remoteName = PathFragment.create("bazel-out/remote.json");
    Path remoteSource = root.getRelative(remoteName);
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);

    assertThat(remoteSource.exists()).isFalse();
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context,
        mapped("tools/node", ActionInputHelper.fromPath("bin/other"),
            remoteName.getPathString(), ActionInputHelper.fromPath(remoteName)),
        inputs(Map.of(toolName, wrongSource, remoteName, remoteSource)), metadata, root,
        tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null))), Set.of(), List.of(), null)
        .inputs()).isEmpty();
    verify(context, never()).prefetchInputsAndWait();
  }

  @Test
  public void unconsumedVirtualFlagDoesNotPrefetchRemoteRegularInput() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment flagName = PathFragment.create("pkg/flags");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(flagName);
    PathFragment remoteName = PathFragment.create("bazel-out/remote.json");
    Path remoteSource = root.getRelative(remoteName);
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        "pkg/flags", flag, remoteName.getPathString(), ActionInputHelper.fromPath(remoteName));
    var inputs = new SandboxInputs(
        Map.of(toolName, toolSource, flagName, root.getRelative(flagName),
            remoteName, remoteSource), Map.of(flag, new byte[32]), Map.of());
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);

    assertThat(remoteSource.exists()).isFalse();
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapping, inputs, metadata, root, snapshot, Set.of(flagName),
        List.of("--flagfile=pkg/flags"), null).inputs()).isEmpty();
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapping, inputs, metadata, root, snapshot, Set.of(flagName),
        List.of("@unmapped"), null).inputs()).isEmpty();
    verify(context, never()).prefetchInputsAndWait();
  }

  @Test
  public void nestedVirtualFlagCanStillPrefetchAndSplit() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment outerName = PathFragment.create("pkg/outer.params");
    ActionInput outer = ActionInputHelper.fromPath(outerName);
    Path outerSource = write("pkg/outer.params", "@pkg/flags\n");
    flagMetadata(outer, "@pkg/flags\n");
    PathFragment flagName = PathFragment.create("pkg/flags");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(flagName);
    Path flagSource = write("pkg/flags", "--opt=value\n");
    byte[] flagDigest = MessageDigest.getInstance("SHA-256")
        .digest("--opt=value\n".getBytes(StandardCharsets.UTF_8));
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);

    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context,
        mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
            "pkg/outer.params", outer, "pkg/flags", flag),
        new SandboxInputs(Map.of(toolName, toolSource, outerName, outerSource,
            flagName, flagSource), Map.of(flag, flagDigest), Map.of()),
        metadata, root, tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null))),
        Set.of(flagName), List.of("@pkg/outer.params"), null).inputs()).isPresent();
    verify(context).prefetchInputsAndWait();
  }

  @Test
  public void validLocalClonePrivateInputsStillPrefetchOnce() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    ActionInput toolInput = ActionInputHelper.fromPath("bin/node");
    Path toolSource = write("bin/node", "tool");
    Path regularSource = source();
    goodMetadata();
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);

    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapped("tools/node", toolInput, "mapped/data", input),
        inputs(Map.of(toolName, toolSource, destination, regularSource)), metadata, root,
        tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null))), Set.of(), List.of(), null)
        .inputs()).isPresent();
    verify(context).prefetchInputsAndWait();
  }

  @Test
  public void sparseSelectionDefersPhysicalAdmissionButStrictSelectionRejectsIt() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    Path outside = write("outside/secret", "private");
    Path alias = root.getChild("alias");
    alias.createSymbolicLink(outside.getParentDirectory().asFragment());
    PathFragment name = PathFragment.create("mapped/secret");
    ActionInput declared = ActionInputHelper.fromPath("alias/secret");
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(outside.getDigest());
    when(metadata.getInputMetadataChecked(declared)).thenReturn(value);
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        name.getPathString(), declared);
    var all = inputs(Map.of(toolName, toolSource, name, root.getRelative(declared.getExecPath())));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
    var sparse = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of(), null, true).orElseThrow();
    assertThat(sparse.regular().inputs().getFiles())
        .containsEntry(name, root.getRelative(declared.getExecPath()));
    assertThat(sparse.regular().copyDigestsForStager().get(name))
        .isEqualTo(outside.getDigest());
  }

  @Test
  public void physicalExternalRepositoryToolNeedsNoTrustedContentsRoot() throws Exception {
    Path execRoot = fs.getPath("/output/execroot/_main");
    execRoot.createDirectoryAndParents();
    Path ordinary = execRoot.getRelative("pkg/data");
    ordinary.getParentDirectory().createDirectoryAndParents();
    try (var out = ordinary.getOutputStream()) {
      out.write(1);
    }
    goodMetadata();

    Path repository = fs.getPath("/output/external/native");
    repository.createDirectoryAndParents();
    Path toolFile = repository.getChild("swcx-worker");
    try (var out = toolFile.getOutputStream()) {
      out.write(1);
    }
    Path alias = execRoot.getRelative("external/native");
    alias.getParentDirectory().createDirectoryAndParents();
    alias.createSymbolicLink(repository.asFragment());
    PathFragment toolName = PathFragment.create("external/native/swcx-worker");
    ActionInput toolInput = ActionInputHelper.fromPath(toolName);
    var mapped = mapped(toolName.getPathString(), toolInput, "mapped/data", input);
    var inputs = inputs(Map.of(toolName, execRoot.getRelative(toolName), destination, ordinary));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, toolName.getPathString(), null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of())).isPresent();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of(), repository)).isPresent();

    alias.delete();
    alias.createSymbolicLink(PathFragment.create("/untrusted"));
    assertThrows(IOException.class, () -> DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of(), repository));

    alias.delete();
    alias.createSymbolicLink(repository.asFragment());
    toolFile.delete();
    toolFile.createSymbolicLink(PathFragment.create("/untrusted"));
    assertThrows(IOException.class, () -> DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of(), repository));
  }

  @Test
  public void linkedExternalRepositoryToolStillNeedsTrustedContentsRoot() throws Exception {
    Path execRoot = fs.getPath("/output/execroot/_main");
    execRoot.createDirectoryAndParents();
    Path ordinary = execRoot.getRelative("pkg/data");
    ordinary.getParentDirectory().createDirectoryAndParents();
    try (var out = ordinary.getOutputStream()) {
      out.write(1);
    }
    goodMetadata();

    Path trustedRoot = fs.getPath("/trusted");
    Path contents = trustedRoot.getRelative(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
            + "00000000-0000-0000-0000-000000000000");
    contents.createDirectoryAndParents();
    try (var out = contents.getChild("swcx-worker").getOutputStream()) {
      out.write(1);
    }
    Path repository = fs.getPath("/output/external/native");
    repository.getParentDirectory().createDirectoryAndParents();
    repository.createSymbolicLink(contents.asFragment());
    Path alias = execRoot.getRelative("external/native");
    alias.getParentDirectory().createDirectoryAndParents();
    alias.createSymbolicLink(repository.asFragment());
    PathFragment toolName = PathFragment.create("external/native/swcx-worker");
    var mapped = mapped(toolName.getPathString(), ActionInputHelper.fromPath(toolName),
        "mapped/data", input);
    var inputs = inputs(Map.of(toolName, execRoot.getRelative(toolName), destination, ordinary));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, toolName.getPathString(), null)));

    assertThrows(IOException.class, () -> DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of()));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, execRoot, snapshot, Set.of(), List.of(), trustedRoot))
        .isPresent();
  }

  @Test
  public void exactMappedDestinationAndDigestAreDefensivelyCopied() throws Exception {
    Path source = source();
    goodMetadata();
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(destination, source);
    var eligible =
        DarwinCloneWorkerMappedInputs.select(mapping(), inputs(files), metadata, root).orElseThrow();

    files.clear();
    digest[0] = 42;
    assertThat(eligible.inputs().getFiles()).containsExactly(destination, source);
    byte[] first = eligible.copyDigestsForStager().get(destination);
    assertThat(first).hasLength(32);
    assertThat(first[0]).isEqualTo((byte) 0);
    first[0] = 99;
    assertThat(eligible.copyDigestsForStager().get(destination)[0]).isEqualTo((byte) 0);
  }

  @Test
  public void refusesMissingExtraOrMisboundMappedSources() throws Exception {
    Path source = source();
    goodMetadata();
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs(Map.of()), metadata, root))
        .isEmpty();
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                mapping(), inputs(Map.of(PathFragment.create("pkg/data"), source)), metadata, root))
        .isEmpty();
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                mapping(),
                inputs(Map.of(destination, source, PathFragment.create("extra"), source)),
                metadata,
                root))
        .isEmpty();
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                mapping(), inputs(Map.of(destination, root.getChild("other"))), metadata, root))
        .isEmpty();
    Map<PathFragment, Path> emptyInput = new HashMap<>();
    emptyInput.put(destination, null);
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs(emptyInput), metadata, root))
        .isEmpty();
  }

  @Test
  public void refusesSymlinksVirtualInputsAndNonphysicalParents() throws Exception {
    Path source = source();
    goodMetadata();
    SandboxInputs linked =
        new SandboxInputs(
            Map.of(destination, source),
            ImmutableMap.of(),
            ImmutableMap.of(PathFragment.create("link"), PathFragment.create("data")));
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), linked, metadata, root)).isEmpty();
    SandboxInputs virtual =
        new SandboxInputs(
            Map.of(destination, source),
            ImmutableMap.of(VirtualActionInput.EMPTY_MARKER, new byte[32]),
            ImmutableMap.of());
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), virtual, metadata, root)).isEmpty();
    SortedMap<PathFragment, ActionInput> virtualMapping = mapping();
    virtualMapping.put(destination, VirtualActionInput.EMPTY_MARKER);
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                virtualMapping, inputs(Map.of(destination, source)), metadata, root))
        .isEmpty();

    Path alias = root.getChild("alias");
    alias.createSymbolicLink(PathFragment.create("pkg"));
    ActionInput aliasedInput = ActionInputHelper.fromPath("alias/data");
    FileArtifactValue value = metadata.getInputMetadataChecked(input);
    when(metadata.getInputMetadataChecked(aliasedInput)).thenReturn(value);
    SortedMap<PathFragment, ActionInput> aliasedMapping = mapping();
    aliasedMapping.put(destination, aliasedInput);
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                aliasedMapping, inputs(Map.of(destination, root.getRelative("alias/data"))),
                metadata, root))
        .isEmpty();

    Path link = source.getParentDirectory().getChild("link");
    link.createSymbolicLink(PathFragment.create("data"));
    ActionInput linkedInput = ActionInputHelper.fromPath("pkg/link");
    when(metadata.getInputMetadataChecked(linkedInput)).thenReturn(value);
    aliasedMapping.put(destination, linkedInput);
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                aliasedMapping, inputs(Map.of(destination, link)), metadata, root))
        .isEmpty();

    Path rootAlias = fs.getPath("/exec-alias");
    rootAlias.createSymbolicLink(PathFragment.create("/exec"));
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                mapping(), inputs(Map.of(destination, rootAlias.getRelative("pkg/data"))),
                metadata, rootAlias))
        .isEmpty();
  }

  @Test
  public void refusesMissingRemoteAndNonSha256Metadata() throws Exception {
    Path source = source();
    SandboxInputs inputs = inputs(Map.of(destination, source));
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();

    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(new byte[20]);
    when(metadata.getInputMetadataChecked(input)).thenReturn(value);
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();
    when(value.getDigest()).thenReturn(null);
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();
    when(value.getDigest()).thenReturn(new byte[32]);
    when(value.isRemote()).thenReturn(true);
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();
    when(value.isRemote()).thenReturn(false);
    when(value.getResolvedPath()).thenReturn(PathFragment.create("other"));
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();
    when(value.getResolvedPath()).thenReturn(null);
    when(value.getType()).thenReturn(FileStateType.DIRECTORY);
    assertThat(DarwinCloneWorkerMappedInputs.select(mapping(), inputs, metadata, root)).isEmpty();
  }

  @Test
  public void refusesNonSha256Filesystem() throws Exception {
    InMemoryFileSystem sha1 = new InMemoryFileSystem(DigestHashFunction.SHA1);
    Path otherRoot = sha1.getPath("/exec");
    otherRoot.createDirectory();
    assertThat(
            DarwinCloneWorkerMappedInputs.select(
                mapping(), inputs(Map.of(destination, otherRoot.getRelative("pkg/data"))),
                metadata, otherRoot))
        .isEmpty();
  }

  @Test
  public void expandedTreeToolChildrenSplitWithoutAcceptingTheDirectory() throws Exception {
    PathFragment childPath = PathFragment.create("out/npm/node_modules/@swc/core/index.js");
    Path childSource = write(childPath.getPathString(), "tool");
    TreeFileArtifact child = mock(TreeFileArtifact.class);
    when(child.getExecPath()).thenReturn(childPath);
    PathFragment mappedChild = PathFragment.create("mapped/npm/node_modules/@swc/core/index.js");
    Path ordinarySource = source();
    goodMetadata();
    ToolBootstrapSnapshot snapshot =
        tools(Map.of(mappedChild, tool(Kind.FILE, childPath.getPathString(), null)));

    var split =
        DarwinCloneWorkerMappedInputs.split(
                mapped(mappedChild.getPathString(), child, "mapped/data", input),
                inputs(Map.of(mappedChild, childSource, destination, ordinarySource)),
                metadata,
                root,
                snapshot,
                Set.of(),
                List.of())
            .orElseThrow();
    assertThat(split.tools().getFiles()).containsExactly(mappedChild, childSource);
    assertThat(split.regular().inputs().getFiles()).containsExactly(destination, ordinarySource);

    TreeArtifact directory = mock(TreeArtifact.class);
    when(directory.getExecPath()).thenReturn(PathFragment.create("out/npm"));
    when(directory.isDirectory()).thenReturn(true);
    PathFragment mappedDirectory = PathFragment.create("mapped/npm");
    assertThat(
            DarwinCloneWorkerMappedInputs.split(
                mapped(mappedDirectory.getPathString(), directory, "mapped/data", input),
                inputs(Map.of(mappedDirectory, root.getRelative("out/npm"), destination, ordinarySource)),
                metadata,
                root,
                tools(Map.of(mappedDirectory, tool(Kind.FILE, "out/npm", null))),
                Set.of(),
                List.of()))
        .isEmpty();
  }

  @Test
  public void splitsExactToolFileAliasesAndDeclaredToolLinkFromOrdinaryInput() throws Exception {
    Path toolSource = write("bin/data", "tool");
    Path linkSource = root.getRelative("bin/link");
    linkSource.createSymbolicLink(PathFragment.create("data"));
    Path dataSource = source();
    goodMetadata();
    ActionInput toolInput = ActionInputHelper.fromPath("bin/data");
    ActionInput linkInput = ActionInputHelper.fromPath("bin/link");
    PathFragment real = PathFragment.create("tools/data");
    PathFragment alias = PathFragment.create("tools/alias");
    PathFragment link = PathFragment.create("tools/link");
    ToolBootstrapSnapshot snapshot =
        tools(Map.of(
            real, tool(Kind.FILE, "bin/data", null),
            alias, tool(Kind.FILE, "bin/data", null),
            link, tool(Kind.LINK, "bin/link", "data")));
    assertThat(linkSource.isSymbolicLink()).isTrue();
    assertThat(linkSource.readSymbolicLink()).isEqualTo(PathFragment.create("data"));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped("tools/data", toolInput, "tools/alias", toolInput, "mapped/data", input),
        inputs(Map.of(real, toolSource, alias, toolSource, destination, dataSource)),
        metadata, root, tools(Map.of(real, tool(Kind.FILE, "bin/data", null),
            alias, tool(Kind.FILE, "bin/data", null))), Set.of(), List.of())).isPresent();
    var result =
        DarwinCloneWorkerMappedInputs.split(
                mapped("tools/data", toolInput, "tools/alias", toolInput,
                    "tools/link", linkInput, "mapped/data", input),
                new SandboxInputs(Map.of(real, toolSource, alias, toolSource, destination, dataSource),
                    Map.of(), Map.of(link, PathFragment.create("data"))),
                metadata, root, snapshot, Set.of(), List.of())
            .orElseThrow();

    assertThat(result.tools().getFiles()).containsExactly(real, toolSource, alias, toolSource);
    assertThat(result.tools().getSymlinks()).containsExactly(link, PathFragment.create("data"));
    assertThat(result.regular().inputs().getFiles()).containsExactly(destination, dataSource);
    assertThat(result.requestFlagFiles().getFiles()).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped("tools/data", toolInput, "tools/alias", toolInput,
            "tools/link", linkInput, "mapped/data", input),
        new SandboxInputs(Map.of(real, toolSource, alias, toolSource, destination, dataSource),
            Map.of(), Map.of(link, PathFragment.create("data"))),
        metadata, root,
        tools(Map.of(real, tool(Kind.FILE, "bin/data", null),
            alias, tool(Kind.FILE, "bin/data", null),
            link, tool(Kind.LINK, "bin/link", "alias"))), Set.of(), List.of())).isEmpty();
  }

  @Test
  public void nestedNpmAliasesAreDetachedFromRegularFilesWithTrustedDigests() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment fileName = PathFragment.create("store/pkg/index.d.ts");
    Path fileSource = write(fileName.getPathString(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue fileValue = mock(FileArtifactValue.class);
    when(fileValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(fileValue.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(file)).thenReturn(fileValue);
    PathFragment publicName = PathFragment.create("npm/pkg");
    PathFragment nestedName = PathFragment.create("npm/.aspect/pkg");
    ActionInput publicLink = ActionInputHelper.fromPath(publicName);
    TreeFileArtifact nestedLink = mock(TreeFileArtifact.class);
    when(nestedLink.getExecPath()).thenReturn(nestedName);
    declaredLink(publicLink, ".aspect/pkg");
    declaredLink(nestedLink, "../../store/pkg");
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, publicName.getPathString(), publicLink,
        nestedName.getPathString(), nestedLink);
    Map<PathFragment, PathFragment> links = Map.of(
        publicName, PathFragment.create(".aspect/pkg"),
        nestedName, PathFragment.create("../../store/pkg"));
    var all = new SandboxInputs(Map.of(toolName, toolSource, fileName, fileSource),
        Map.of(), links);
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.maySplitBeforePrefetch(
        mapped, all, root, snapshot, Set.of(), List.of())).isTrue();
    var split = DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, root, snapshot, Set.of(), List.of()).orElseThrow();
    assertThat(split.regular().inputs().getFiles()).containsExactly(fileName, fileSource);
    assertThat(split.regular().inputs().getSymlinks()).containsExactlyEntriesIn(links);
    byte[] captured = split.regular().copyLinkDigestsForRequest().get(publicName);
    assertThat(captured).isEqualTo(metadata.getInputMetadataChecked(publicLink).getDigest());
    captured[0] ^= 1;
    assertThat(split.regular().copyLinkDigestsForRequest().get(publicName)[0])
        .isNotEqualTo(captured[0]);
    assertThat(split.regular().copyDigestsForStager()).containsKey(fileName);
    assertThat(split.regular().copyLinkDigestsForRequest().keySet())
        .containsExactly(publicName, nestedName);

    // The public select API remains file-only.
    assertThat(DarwinCloneWorkerMappedInputs.select(mapped, all, metadata, root)).isEmpty();
    FileArtifactValue trusted = metadata.getInputMetadataChecked(publicLink);
    FileArtifactValue forged = mock(FileArtifactValue.class);
    when(forged.getType()).thenReturn(FileStateType.SYMLINK);
    when(forged.getUnresolvedSymlinkTarget()).thenReturn(".aspect/pkg");
    byte[] wrongDigest = trusted.getDigest().clone();
    wrongDigest[0] ^= 1;
    when(forged.getDigest()).thenReturn(wrongDigest);
    when(metadata.getInputMetadataChecked(publicLink)).thenReturn(forged);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
    when(metadata.getInputMetadataChecked(publicLink)).thenReturn(trusted);
    root.getRelative(publicLink.getExecPath()).delete();
    root.getRelative(publicLink.getExecPath()).createSymbolicLink(PathFragment.create("../store/pkg"));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void ordinaryLinkDigestMatchesMetadataForNonAsciiTargetAndRejectsForgery()
      throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment fileName = PathFragment.create("store/caf\u00e9/index.d.ts");
    Path fileSource = write(fileName.getPathString(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue fileValue = mock(FileArtifactValue.class);
    when(fileValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(fileValue.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(file)).thenReturn(fileValue);
    PathFragment linkName = PathFragment.create("npm/pkg");
    ActionInput link = ActionInputHelper.fromPath(linkName);
    String raw = "../store/caf\u00e9";
    Path linkSource = declaredLink(link, raw);
    FileArtifactValue trusted = metadata.getInputMetadataChecked(link);
    assertThat(FileArtifactValue.computeUnresolvedSymlinkDigest(linkSource, raw))
        .isEqualTo(trusted.getDigest());
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link);
    var all = new SandboxInputs(Map.of(toolName, toolSource, fileName, fileSource), Map.of(),
        Map.of(linkName, PathFragment.create(raw)));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, root, snapshot, Set.of(), List.of())).isPresent();

    FileArtifactValue forged = mock(FileArtifactValue.class);
    when(forged.getType()).thenReturn(FileStateType.SYMLINK);
    when(forged.getUnresolvedSymlinkTarget()).thenReturn(raw);
    byte[] wrongDigest = trusted.getDigest().clone();
    wrongDigest[0] ^= 1;
    when(forged.getDigest()).thenReturn(wrongDigest);
    when(metadata.getInputMetadataChecked(link)).thenReturn(forged);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void ordinaryLinksRequireAnExactDeclaredFileOrDirectoryPrefix() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment fileName = PathFragment.create("store/pkg/index.d.ts");
    Path fileSource = write(fileName.getPathString(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(file)).thenReturn(value);
    PathFragment directoryName = PathFragment.create("npm/dir");
    PathFragment leafName = PathFragment.create("npm/leaf");
    PathFragment siblingName = PathFragment.create("npm/sibling");
    ActionInput directory = ActionInputHelper.fromPath(directoryName);
    ActionInput leaf = ActionInputHelper.fromPath(leafName);
    ActionInput sibling = ActionInputHelper.fromPath(siblingName);
    declaredLink(directory, "../store/pkg");
    declaredLink(leaf, "../store/pkg/index.d.ts");
    declaredLink(sibling, "../store/pk");
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, directoryName.getPathString(), directory,
        leafName.getPathString(), leaf);
    Map<PathFragment, Path> files = Map.of(toolName, toolSource, fileName, fileSource);
    Map<PathFragment, PathFragment> links = Map.of(
        directoryName, PathFragment.create("../store/pkg"),
        leafName, PathFragment.create("../store/pkg/index.d.ts"));

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, new SandboxInputs(files, Map.of(), links), metadata, root,
        snapshot, Set.of(), List.of())).isPresent();
    mapped.put(siblingName, sibling);
    var withSibling = new HashMap<>(links);
    withSibling.put(siblingName, PathFragment.create("../store/pk"));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, new SandboxInputs(files, Map.of(), withSibling), metadata, root,
        snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void physicalParentSwappedForSymlinkDuringSelectionIsRejected() throws Exception {
    Path toolSource = write("bin/node", "tool");
    Path dataSource = source();
    ActionInput second = ActionInputHelper.fromPath("pkg/other");
    PathFragment secondDestination = PathFragment.create("mapped/other");
    Path secondSource = write("pkg/other", "data");
    Path parent = dataSource.getParentDirectory();
    Path moved = root.getChild("relocated");
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(digest);
    AtomicInteger checked = new AtomicInteger();
    org.mockito.stubbing.Answer<FileArtifactValue> swapOnLastLookup = invocation -> {
      if (checked.incrementAndGet() == 2) {
        parent.renameTo(moved);
        parent.createSymbolicLink(PathFragment.create("relocated"));
      }
      return value;
    };
    doAnswer(swapOnLastLookup).when(metadata).getInputMetadataChecked(input);
    doAnswer(swapOnLastLookup).when(metadata).getInputMetadataChecked(second);
    PathFragment toolName = PathFragment.create("tools/node");
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        destination.getPathString(), input, secondDestination.getPathString(), second);
    var inputs = inputs(Map.of(toolName, toolSource, destination, dataSource,
        secondDestination, secondSource));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
    assertThat(checked.get()).isEqualTo(2);
    parent.delete();
    moved.renameTo(parent);
    doAnswer(invocation -> value).when(metadata).getInputMetadataChecked(input);
    doAnswer(invocation -> value).when(metadata).getInputMetadataChecked(second);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, inputs, metadata, root, snapshot, Set.of(), List.of())).isPresent();
  }

  @Test
  public void ordinaryLinksRejectUnmappedAbsoluteNoncanonicalAndCycles() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment fileName = PathFragment.create("store/pkg/index.d.ts");
    Path fileSource = write(fileName.getPathString(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue fileValue = mock(FileArtifactValue.class);
    when(fileValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(fileValue.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(file)).thenReturn(fileValue);
    PathFragment linkName = PathFragment.create("npm/pkg");
    ActionInput link = ActionInputHelper.fromPath(linkName);
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link);
    Map<PathFragment, Path> files = Map.of(toolName, toolSource, fileName, fileSource);
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    for (String raw : List.of("missing", "../../outside", "/store/pkg")) {
      Path source = root.getRelative(linkName);
      if (source.isSymbolicLink()) {
        source.delete();
      }
      declaredLink(link, raw);
      var all = new SandboxInputs(files, Map.of(), Map.of(linkName, PathFragment.create(raw)));
      if (!raw.equals("missing")) {
        assertThat(DarwinCloneWorkerMappedInputs.maySplitBeforePrefetch(
            mapped, all, root, snapshot, Set.of(), List.of())).isFalse();
      }
      assertThat(DarwinCloneWorkerMappedInputs.split(
          mapped, all, metadata, root, snapshot, Set.of(), List.of())).isEmpty();
    }
    root.getRelative(linkName).delete();
    declaredLink(link, "../store/pkg");
    FileArtifactValue noncanonical = mock(FileArtifactValue.class);
    when(noncanonical.getType()).thenReturn(FileStateType.SYMLINK);
    when(noncanonical.getUnresolvedSymlinkTarget()).thenReturn(".././store/pkg");
    when(noncanonical.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(link)).thenReturn(noncanonical);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, new SandboxInputs(files, Map.of(),
            Map.of(linkName, PathFragment.create("../store/pkg"))), metadata, root,
        snapshot, Set.of(), List.of())).isEmpty();

    root.getRelative(linkName).delete();
    declaredLink(link, "other");
    PathFragment otherName = PathFragment.create("npm/other");
    ActionInput other = ActionInputHelper.fromPath(otherName);
    declaredLink(other, "pkg");
    var cycle = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link,
        otherName.getPathString(), other);
    assertThat(DarwinCloneWorkerMappedInputs.split(cycle,
        new SandboxInputs(files, Map.of(), Map.of(linkName, PathFragment.create("other"),
            otherName, PathFragment.create("pkg"))), metadata, root,
        snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void ordinaryLinkCycleGraphMatchesQuadraticPrefixGraph() {
    List<PathFragment> names = List.of(
        PathFragment.create("npm/a"), PathFragment.create("npm/b"),
        PathFragment.create("store/pkg"), PathFragment.create("store/pkg/sub"),
        PathFragment.create("store/pkg2"), PathFragment.create("tools/node"));
    List<PathFragment> targets = List.of(
        PathFragment.create("../store/pkg"), PathFragment.create("../store/pkg2"),
        PathFragment.create("../npm/a"), PathFragment.create("../npm/b"),
        PathFragment.create("../store/pkg/sub"), PathFragment.create("../unrelated"));
    Random random = new Random(0x8230);
    for (int attempt = 0; attempt < 256; attempt++) {
      Map<PathFragment, PathFragment> links = new HashMap<>();
      for (PathFragment name : names) {
        if (random.nextBoolean()) {
          links.put(name, targets.get(random.nextInt(targets.size())));
        }
      }
      assertThat(DarwinCloneWorkerMappedInputs.hasLinkCycle(links))
          .isEqualTo(hasLinkCycleQuadratic(links));
    }
    assertThat(DarwinCloneWorkerMappedInputs.hasLinkCycle(Map.of(
        PathFragment.create("npm/a"), PathFragment.create("../store/pkg"),
        PathFragment.create("store/pkg/sub"), PathFragment.create("../../npm/a"))))
        .isTrue();
    assertThat(DarwinCloneWorkerMappedInputs.hasLinkCycle(Map.of(
        PathFragment.create("npm/a"), PathFragment.create("../store/pkg"),
        PathFragment.create("store/pkg2"), PathFragment.create("../../elsewhere"))))
        .isFalse();
    // split rejects absolute targets before reaching the graph, but the helper stays bounded.
    assertThat(DarwinCloneWorkerMappedInputs.hasLinkCycle(Map.of(
        PathFragment.create("npm/a"), PathFragment.create("/outside"))))
        .isFalse();
  }

  @Test
  public void ordinaryLinkCycleGraphHandlesDenseAcyclicDirectoryAliases() {
    Map<PathFragment, PathFragment> links = new HashMap<>();
    for (int i = 0; i < 2048; i++) {
      links.put(PathFragment.create("a/link-" + i), PathFragment.create("../b"));
      links.put(PathFragment.create("b/link-" + i), PathFragment.create("../c"));
    }
    assertThat(DarwinCloneWorkerMappedInputs.hasLinkCycle(links)).isFalse();
  }

  private static boolean hasLinkCycleQuadratic(Map<PathFragment, PathFragment> links) {
    Map<PathFragment, Integer> indegree = new HashMap<>();
    Map<PathFragment, List<PathFragment>> edges = new HashMap<>();
    for (PathFragment name : links.keySet()) {
      indegree.put(name, 0);
    }
    for (var entry : links.entrySet()) {
      PathFragment target = entry.getKey().getParentDirectory().getRelative(entry.getValue());
      List<PathFragment> nextLinks = new ArrayList<>();
      for (PathFragment next : links.keySet()) {
        if (target.startsWith(next) || next.startsWith(target)) {
          nextLinks.add(next);
          indegree.put(next, indegree.get(next) + 1);
        }
      }
      edges.put(entry.getKey(), nextLinks);
    }
    ArrayDeque<PathFragment> ready = new ArrayDeque<>();
    indegree.forEach((name, degree) -> {
      if (degree == 0) {
        ready.add(name);
      }
    });
    int visited = 0;
    while (!ready.isEmpty()) {
      PathFragment name = ready.removeFirst();
      visited++;
      for (PathFragment next : edges.get(name)) {
        int degree = indegree.merge(next, -1, Integer::sum);
        if (degree == 0) {
          ready.addLast(next);
        }
      }
    }
    return visited != links.size();
  }

  @Test
  public void noncanonicalHostLinkIsRejectedEvenIfBazelMetadataNormalizesIt() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path execRoot = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-raw-link-").toString())
        .resolveSymbolicLinks();
    Path toolSource = execRoot.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(toolSource.getPathFile().toPath(), "tool");
    PathFragment fileName = PathFragment.create("store/pkg/index.d.ts");
    Path fileSource = execRoot.getRelative(fileName);
    fileSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(fileSource.getPathFile().toPath(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue fileValue = mock(FileArtifactValue.class);
    when(fileValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(fileValue.getDigest()).thenReturn(fileSource.getDigest());
    when(metadata.getInputMetadataChecked(file)).thenReturn(fileValue);
    PathFragment linkName = PathFragment.create("npm/pkg");
    ActionInput link = ActionInputHelper.fromPath(linkName);
    Path linkSource = execRoot.getRelative(linkName);
    linkSource.getParentDirectory().createDirectoryAndParents();
    linkSource.createSymbolicLink(PathFragment.create("../store/pkg"));
    when(metadata.getInputMetadataChecked(link))
        .thenReturn(FileArtifactValue.createForUnresolvedSymlink(linkSource));
    PathFragment toolName = PathFragment.create("tools/node");
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link);
    var all = new SandboxInputs(Map.of(toolName, toolSource, fileName, fileSource), Map.of(),
        Map.of(linkName, PathFragment.create("../store/pkg")));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, execRoot, snapshot, Set.of(), List.of())).isPresent();

    linkSource.delete();
    Files.createSymbolicLink(linkSource.getPathFile().toPath(),
        java.nio.file.Path.of(".././store/pkg"));
    assertThat(linkSource.readSymbolicLinkRaw()).isEqualTo(".././store/pkg");
    when(metadata.getInputMetadataChecked(link))
        .thenReturn(FileArtifactValue.createForUnresolvedSymlink(linkSource));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped, all, metadata, execRoot, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void ordinaryLinksCannotTargetToolsFlagsOrSymlinkedParents() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    PathFragment fileName = PathFragment.create("store/index.d.ts");
    Path fileSource = write(fileName.getPathString(), "export {};");
    ActionInput file = ActionInputHelper.fromPath(fileName);
    FileArtifactValue fileValue = mock(FileArtifactValue.class);
    when(fileValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(fileValue.getDigest()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(file)).thenReturn(fileValue);
    PathFragment linkName = PathFragment.create("npm/pkg");
    ActionInput link = ActionInputHelper.fromPath(linkName);
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link);
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));
    Map<PathFragment, Path> files = Map.of(toolName, toolSource, fileName, fileSource);
    PathFragment toolSiblingName = PathFragment.create("tools/readme.d.ts");
    Path toolSiblingSource = write(toolSiblingName.getPathString(), "export {};");
    ActionInput toolSibling = ActionInputHelper.fromPath(toolSiblingName);
    when(metadata.getInputMetadataChecked(toolSibling)).thenReturn(fileValue);
    var withToolSibling = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, toolSiblingName.getPathString(), toolSibling,
        linkName.getPathString(), link);
    Map<PathFragment, Path> withToolSiblingFiles = new HashMap<>(files);
    withToolSiblingFiles.put(toolSiblingName, toolSiblingSource);
    declaredLink(link, "../tools");
    assertThat(DarwinCloneWorkerMappedInputs.split(withToolSibling,
        new SandboxInputs(withToolSiblingFiles, Map.of(),
            Map.of(linkName, PathFragment.create("../tools"))),
        metadata, root, snapshot, Set.of(), List.of())).isEmpty();

    root.getRelative(linkName).delete();
    declaredLink(link, "../store");
    PathFragment flagName = PathFragment.create("store/flags.params");
    Path flagSource = write(flagName.getPathString(), "--opt=value\n");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(flagName);
    byte[] flagDigest = MessageDigest.getInstance("SHA-256")
        .digest("--opt=value\n".getBytes(StandardCharsets.UTF_8));
    var withFlag = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        fileName.getPathString(), file, linkName.getPathString(), link,
        flagName.getPathString(), flag);
    Map<PathFragment, Path> withFlagFiles = new HashMap<>(files);
    withFlagFiles.put(flagName, flagSource);
    assertThat(DarwinCloneWorkerMappedInputs.split(withFlag,
        new SandboxInputs(withFlagFiles, Map.of(flag, flagDigest),
            Map.of(linkName, PathFragment.create("../store"))),
        metadata, root, snapshot, Set.of(flagName), List.of("@store/flags.params"))).isEmpty();

    root.getRelative(linkName).delete();
    root.getRelative("npm").delete();
    root.getRelative("npm").createSymbolicLink(PathFragment.create("store"));
    Path storeLink = root.getRelative("store/pkg");
    storeLink.createSymbolicLink(PathFragment.create("../store"));
    when(metadata.getInputMetadataChecked(link))
        .thenReturn(FileArtifactValue.createForUnresolvedSymlink(storeLink));
    assertThat(DarwinCloneWorkerMappedInputs.split(mapped,
        new SandboxInputs(files, Map.of(), Map.of(linkName, PathFragment.create("../store"))),
        metadata, root, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void ordinaryLinkLaneIsBoundedBeforePrefetch() throws Exception {
    PathFragment toolName = PathFragment.create("tools/node");
    Path toolSource = write("bin/node", "tool");
    var mapped = mapped("tools/node", ActionInputHelper.fromPath("bin/node"));
    Map<PathFragment, PathFragment> links = new HashMap<>();
    for (int i = 0; i < 8193; i++) {
      PathFragment name = PathFragment.create("npm/link-" + i);
      mapped.put(name, ActionInputHelper.fromPath(name));
      links.put(name, PathFragment.create("../store"));
    }
    var all = new SandboxInputs(Map.of(toolName, toolSource), Map.of(), links);
    assertThat(DarwinCloneWorkerMappedInputs.maySplitBeforePrefetch(mapped, all, root,
        tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null))), Set.of(), List.of()))
        .isFalse();
  }

  @Test
  public void generatedFlagFileMustBeExplicitAndConsumedByRequestExpansion() throws Exception {
    Path toolSource = write("bin/node", "tool");
    Path flagSource = write("pkg/flags", "--opt=value\n");
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment flagPath = PathFragment.create("pkg/flags");
    ActionInput toolInput = ActionInputHelper.fromPath("bin/node");
    VirtualActionInput flag = mock(VirtualActionInput.class);
    when(flag.getExecPath()).thenReturn(flagPath);
    byte[] flagDigest = MessageDigest.getInstance("SHA-256").digest("--opt=value\n".getBytes(StandardCharsets.UTF_8));
    SortedMap<PathFragment, ActionInput> mapping =
        mapped("tools/node", toolInput, "pkg/flags", flag);
    SandboxInputs all = new SandboxInputs(
        Map.of(toolPath, toolSource, flagPath, flagSource), Map.of(flag, flagDigest), Map.of());
    ToolBootstrapSnapshot snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));

    var result = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(flagPath), List.of("@pkg/flags"))
        .orElseThrow();
    assertThat(result.requestFlagFiles().getFiles()).containsExactly(flagPath, flagSource);
    assertThat(result.requestFlagFiles().getVirtualInputDigests()).containsKey(flag);
    assertThat(result.regular().inputs().getFiles()).isEmpty();
    assertThat(result.expandedArguments()).containsExactly("--opt=value");
    SpawnExecutionContext context = mock(SpawnExecutionContext.class);
    assertThat(WorkerSpawnRunner.prefetchAndSplitClonePrivateInputs(
        context, mapping, all, metadata, root, snapshot, Set.of(flagPath),
        List.of("@pkg/flags"), null).inputs()).isPresent();
    verify(context).prefetchInputsAndWait();

    write("pkg/flags", "--opt=changed\n");
    assertThat(result.expandedArguments()).containsExactly("--opt=value");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(flagPath), List.of("@pkg/flags")))
        .isEmpty();
    flagDigest[0] ^= 1;
    assertThat(result.requestFlagFiles().getVirtualInputDigests().get(flag)[0])
        .isNotEqualTo(flagDigest[0]);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(flagPath), List.of("@pkg/flags")))
        .isEmpty();

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(flagPath), List.of("--flagfile=pkg/flags")))
        .isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@pkg/flags")))
        .isEmpty();
  }

  @Test
  public void capturedNestedVirtualFlagsNeverReadStaleHostFiles() throws Exception {
    Path toolSource = write("bin/node", "tool");
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment outerPath = PathFragment.create("flags/outer.params");
    PathFragment innerPath = PathFragment.create("flags/inner.params");
    VirtualActionInput outer = mock(VirtualActionInput.class);
    VirtualActionInput inner = mock(VirtualActionInput.class);
    when(outer.getExecPath()).thenReturn(outerPath);
    when(inner.getExecPath()).thenReturn(innerPath);
    byte[] outerBytes = "@flags/inner.params\n".getBytes(StandardCharsets.UTF_8);
    byte[] innerBytes = "--safe\n".getBytes(StandardCharsets.UTF_8);
    byte[] outerDigest = MessageDigest.getInstance("SHA-256").digest(outerBytes);
    byte[] innerDigest = MessageDigest.getInstance("SHA-256").digest(innerBytes);
    var mapping = mapped(toolPath.getPathString(), ActionInputHelper.fromPath("bin/node"),
        outerPath.getPathString(), outer, innerPath.getPathString(), inner);
    var all = new SandboxInputs(Map.of(
        toolPath, toolSource, outerPath, root.getRelative(outerPath),
        innerPath, root.getRelative(innerPath)),
        Map.of(outer, outerDigest, inner, innerDigest), Map.of());
    var tools = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));
    var contents = Map.of(outer, outerBytes, inner, innerBytes);

    var split = DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, tools,
        Set.of(outerPath, innerPath), List.of("@flags/outer.params"), null, true, contents)
        .orElseThrow();
    assertThat(split.expandedArguments()).containsExactly("--safe");
    assertThat(split.requestFlagFiles().getVirtualInputDigests().get(outer))
        .isEqualTo(outerDigest);
    assertThat(split.requestFlagFiles().getVirtualInputDigests().get(inner))
        .isEqualTo(innerDigest);
    assertThat(root.getRelative(outerPath).exists()).isFalse();
    assertThat(root.getRelative(innerPath).exists()).isFalse();
    outerBytes[0] = '!';
    innerBytes[0] = '!';
    assertThat(split.capturedFlagContents().get(outerPath)[0]).isEqualTo((byte) '@');
    assertThat(split.capturedFlagContents().get(innerPath)[0]).isEqualTo((byte) '-');
    write("flags/inner.params", "--host-only\n");
    var capturedBytes = Map.of(
        outer, split.capturedFlagContents().get(outerPath),
        inner, split.capturedFlagContents().get(innerPath));
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, tools,
        Set.of(outerPath, innerPath), List.of("@flags/outer.params"), null, true,
        capturedBytes).orElseThrow().expandedArguments())
        .containsExactly("--safe");
  }

  @Test
  public void resolvedSourceLeafLinkOnlyQualifiesForExplicitCliFallback() throws Exception {
    Path tool = write("bin/node", "tool");
    Path target = write("pkg/target.ts", "same");
    Path link = root.getRelative("pkg/link.ts");
    link.createSymbolicLink(PathFragment.create("target.ts"));
    PathFragment linkName = PathFragment.create("pkg/link.ts");
    SourceArtifact source = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(root)), linkName, ArtifactOwner.NULL_OWNER);
    ActionInput targetInput = ActionInputHelper.fromPath("pkg/target.ts");
    FileArtifactValue resolved = mock(FileArtifactValue.class);
    when(resolved.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(resolved.getDigest()).thenReturn(digest);
    when(resolved.getSourceSymlinkProvenance()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(source)).thenReturn(resolved);
    when(metadata.getInputMetadataChecked(targetInput)).thenReturn(resolved);
    PathFragment toolName = PathFragment.create("tools/node");
    PathFragment targetName = PathFragment.create("pkg/target.ts");
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        linkName.getPathString(), source, targetName.getPathString(), targetInput);
    var all = inputs(Map.of(toolName, tool, linkName, link, targetName, target));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=pkg/link.ts"))).isEmpty();
    var fallback = DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=pkg/link.ts"), null, false, Map.of(), true).orElseThrow();
    assertThat(fallback.requiresResolvedSourceLinkFallback()).isTrue();
    assertThat(fallback.expandedArguments()).containsExactly("--input=pkg/link.ts");
    assertThat(fallback.regular().inputs().getFiles()).containsExactly(targetName, target);

    when(resolved.getSourceSymlinkProvenance()).thenReturn(null);
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=pkg/link.ts"), null, false, Map.of(), true)).isEmpty();
    when(resolved.getSourceSymlinkProvenance()).thenReturn(new byte[32]);
    var notSource = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        linkName.getPathString(), ActionInputHelper.fromPath("pkg/link.ts"),
        targetName.getPathString(), targetInput);
    assertThat(DarwinCloneWorkerMappedInputs.split(notSource, all, metadata, root, snapshot,
        Set.of(), List.of("--input=pkg/link.ts"), null, false, Map.of(), true)).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("@missing.params"), null, false, Map.of(), true)).isEmpty();
    when(resolved.getDigest()).thenReturn(
        MessageDigest.getInstance("SHA-256").digest("same".getBytes(StandardCharsets.UTF_8)));
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("@pkg/target.ts"), null, false, Map.of(), true)).isEmpty();
  }

  @Test
  public void resolvedSourceLinkFallbackRejectsNestedCapturedFlagfile() throws Exception {
    Path tool = write("bin/node", "tool");
    write("pkg/target.ts", "same");
    Path link = root.getRelative("pkg/link.ts");
    link.createSymbolicLink(PathFragment.create("target.ts"));
    PathFragment linkName = PathFragment.create("pkg/link.ts");
    SourceArtifact source = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(root)), linkName, ArtifactOwner.NULL_OWNER);
    FileArtifactValue resolved = mock(FileArtifactValue.class);
    when(resolved.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(resolved.getDigest()).thenReturn(digest);
    when(resolved.getSourceSymlinkProvenance()).thenReturn(new byte[32]);
    when(metadata.getInputMetadataChecked(source)).thenReturn(resolved);
    PathFragment toolName = PathFragment.create("tools/node");
    PathFragment outerPath = PathFragment.create("flags/outer.params");
    PathFragment innerPath = PathFragment.create("flags/inner.params");
    VirtualActionInput outer = mock(VirtualActionInput.class);
    VirtualActionInput inner = mock(VirtualActionInput.class);
    when(outer.getExecPath()).thenReturn(outerPath);
    when(inner.getExecPath()).thenReturn(innerPath);
    byte[] outerBytes = "@flags/inner.params\n".getBytes(StandardCharsets.UTF_8);
    byte[] innerBytes = "--input=pkg/link.ts\n".getBytes(StandardCharsets.UTF_8);
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        linkName.getPathString(), source, outerPath.getPathString(), outer,
        innerPath.getPathString(), inner);
    var all = new SandboxInputs(Map.of(toolName, tool, linkName, link,
        outerPath, root.getRelative(outerPath), innerPath, root.getRelative(innerPath)),
        Map.of(outer, MessageDigest.getInstance("SHA-256").digest(outerBytes),
            inner, MessageDigest.getInstance("SHA-256").digest(innerBytes)), Map.of());
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(outerPath, innerPath), List.of("@flags/outer.params"), null, false,
        Map.of(outer, outerBytes, inner, innerBytes), true)).isEmpty();
    byte[] flat = "--input=pkg/link.ts\n".getBytes(StandardCharsets.UTF_8);
    var flatInputs = new SandboxInputs(Map.of(toolName, tool, linkName, link,
        outerPath, root.getRelative(outerPath)),
        Map.of(outer, MessageDigest.getInstance("SHA-256").digest(flat)), Map.of());
    var flatMapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        linkName.getPathString(), source, outerPath.getPathString(), outer);
    assertThat(DarwinCloneWorkerMappedInputs.split(flatMapping, flatInputs, metadata, root,
        snapshot, Set.of(outerPath), List.of("@flags/outer.params"), null, false,
        Map.of(outer, flat), true).orElseThrow().expandedArguments())
        .containsExactly("--input=pkg/link.ts");
    assertThat(root.getRelative(outerPath).exists()).isFalse();
  }

  @Test
  public void resolvedSourceLinkFallbackAcceptsTrustedTopLevelWorkspaceAlias() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    Path base = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(java.nio.file.Path.of(TestUtils.tmpDir()),
            "oxc-source-alias-").toString()).resolveSymbolicLinks();
    Path execRoot = base.getChild("execroot");
    execRoot.createDirectory();
    Path workspace = base.getChild("workspace");
    Path pkgs = workspace.getChild("pkgs");
    pkgs.createDirectoryAndParents();
    Path target = pkgs.getChild("target.ts");
    Files.writeString(target.getPathFile().toPath(), "same");
    Path link = pkgs.getChild("alias.ts");
    link.createSymbolicLink(PathFragment.create("target.ts"));
    Path alias = execRoot.getChild("pkgs");
    alias.createSymbolicLink(pkgs.asFragment());
    Path toolSource = execRoot.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(toolSource.getPathFile().toPath(), "tool");
    PathFragment linkName = PathFragment.create("pkgs/alias.ts");
    PathFragment targetName = PathFragment.create("pkgs/target.ts");
    var artifactRoot = ArtifactRoot.asSourceRoot(Root.fromPath(workspace));
    SourceArtifact source = new SourceArtifact(artifactRoot, linkName, ArtifactOwner.NULL_OWNER);
    SourceArtifact targetInput =
        new SourceArtifact(artifactRoot, targetName, ArtifactOwner.NULL_OWNER);
    FileArtifactValue targetValue = FileArtifactValue.createForTesting(target);
    FileValue fileValue = mock(FileValue.class);
    when(fileValue.getSymlinkProvenance()).thenReturn(new byte[32]);
    FileArtifactValue linkedValue =
        FileArtifactValue.withSourceSymlinkProvenance(targetValue, fileValue);
    when(metadata.getInputMetadataChecked(source)).thenReturn(linkedValue);
    when(metadata.getInputMetadataChecked(targetInput)).thenReturn(targetValue);
    PathFragment toolName = PathFragment.create("tools/node");
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        linkName.getPathString(), source, targetName.getPathString(), targetInput);
    var inputs = inputs(Map.of(toolName, toolSource,
        linkName, execRoot.getRelative(linkName), targetName, execRoot.getRelative(targetName)));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(linkedValue.getDigest()).isEqualTo(targetValue.getDigest());
    assertThat(linkedValue.getSourceSymlinkProvenance()).isNotNull();
    byte[] retargetedProvenance = new byte[32];
    retargetedProvenance[0] = 1;
    when(fileValue.getSymlinkProvenance()).thenReturn(retargetedProvenance);
    FileArtifactValue retargeted =
        FileArtifactValue.withSourceSymlinkProvenance(targetValue, fileValue);
    assertThat(retargeted.getDigest()).isEqualTo(linkedValue.getDigest());
    assertThat(retargeted).isNotEqualTo(linkedValue);
    assertThat(retargeted.couldBeModifiedSince(linkedValue)).isTrue();
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, inputs, metadata, execRoot, snapshot,
        Set.of(), List.of("--input=pkgs/alias.ts"))).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, inputs, metadata, execRoot, snapshot,
        Set.of(), List.of("--input=pkgs/alias.ts"), null, false, Map.of(), true)
        .orElseThrow().requiresResolvedSourceLinkFallback()).isTrue();

    Path untrusted = base.getRelative("untrusted/pkgs");
    untrusted.createDirectoryAndParents();
    Files.writeString(untrusted.getChild("target.ts").getPathFile().toPath(), "same");
    untrusted.getChild("alias.ts").createSymbolicLink(PathFragment.create("target.ts"));
    alias.delete();
    alias.createSymbolicLink(untrusted.asFragment());
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, inputs, metadata, execRoot, snapshot,
        Set.of(), List.of("--input=pkgs/alias.ts"), null, false, Map.of(), true)).isEmpty();
  }

  @Test
  public void resolvedSourceLinkFallbackAcceptsContainedNestedParentOfRegularLeaf()
      throws Exception {
    Path tool = write("bin/node", "tool");
    Path target = write("packages/file.ts", "same");
    Path nested = root.getRelative("node_modules/pkg");
    nested.getParentDirectory().createDirectoryAndParents();
    nested.createSymbolicLink(PathFragment.create("../packages"));
    PathFragment sourceName = PathFragment.create("node_modules/pkg/file.ts");
    SourceArtifact source = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(root)), sourceName, ArtifactOwner.NULL_OWNER);
    ActionInput targetInput = ActionInputHelper.fromPath("packages/file.ts");
    FileArtifactValue regular = mock(FileArtifactValue.class);
    when(regular.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(regular.getDigest()).thenReturn(digest);
    FileValue resolved = mock(FileValue.class);
    when(resolved.getSymlinkProvenance()).thenReturn(new byte[32]);
    FileArtifactValue withProvenance =
        FileArtifactValue.withSourceSymlinkProvenance(regular, resolved);
    when(metadata.getInputMetadataChecked(source)).thenReturn(withProvenance);
    when(metadata.getInputMetadataChecked(targetInput)).thenReturn(regular);
    PathFragment toolName = PathFragment.create("tools/node");
    PathFragment targetName = PathFragment.create("packages/file.ts");
    Path leaf = root.getRelative(sourceName);
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        sourceName.getPathString(), source, targetName.getPathString(), targetInput);
    var all = inputs(Map.of(toolName, tool, sourceName, leaf, targetName, target));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(leaf.isSymbolicLink()).isFalse();
    assertThat(leaf.isFile(Symlinks.NOFOLLOW)).isTrue();
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=node_modules/pkg/file.ts"))).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=node_modules/pkg/file.ts"), null, false, Map.of(), true)
        .orElseThrow().requiresResolvedSourceLinkFallback()).isTrue();
    when(metadata.getInputMetadataChecked(source)).thenReturn(regular);
    assertThat(DarwinCloneWorkerMappedInputs.split(mapping, all, metadata, root, snapshot,
        Set.of(), List.of("--input=node_modules/pkg/file.ts"), null, false, Map.of(), true))
        .isEmpty();
  }

  @Test
  public void regularFlagBytesMustMatchTheDigestPassedToStaging() throws Exception {
    Path toolSource = write("bin/node", "tool");
    Path flagSource = write("pkg/flags", "--validated=value\n");
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment flagPath = PathFragment.create("mapped/flags");
    ActionInput flag = ActionInputHelper.fromPath("pkg/flags");
    FileArtifactValue value = flagMetadata(flag, "--validated=value\n");
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        "mapped/flags", flag);
    var all = inputs(Map.of(toolPath, toolSource, flagPath, flagSource));
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));

    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@mapped/flags"))
        .orElseThrow();
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
    assertThat(split.regular().inputs().getFiles()).containsExactly(flagPath, flagSource);
    assertThat(split.regular().copyDigestsForStager().get(flagPath)).isEqualTo(value.getDigest());

    write("pkg/flags", "--validated=other\n");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@mapped/flags")))
        .isEmpty();
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
    write("pkg/flags", "--validated=value\n");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@mapped/flags")))
        .isPresent();
  }

  @Test(timeout = 10000)
  public void unixFlagReadRejectsFifoLeafAndSymlinkedParent() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path base = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-flag-fifo-").toString())
        .resolveSymbolicLinks();
    Path parent = base.getChild("flags");
    parent.createDirectory();
    Path flag = parent.getChild("input.params");
    Files.writeString(flag.getPathFile().toPath(), "--safe\n");
    Files.setPosixFilePermissions(flag.getPathFile().toPath(), Set.of(PosixFilePermission.OWNER_READ));
    assertThat(DarwinCloneWorkerMappedInputs.readFlagNofollow(flag, 4))
        .isEqualTo("--sa".getBytes(StandardCharsets.UTF_8));
    assertThat(flag.isFile(Symlinks.NOFOLLOW)).isTrue();

    // Replace the regular leaf after the ordinary input's Java preflight, before the native open.
    Files.delete(flag.getPathFile().toPath());
    assertThat(new ProcessBuilder("/usr/bin/mkfifo", flag.getPathString()).start().waitFor())
        .isEqualTo(0);
    assertThrows(IOException.class, () -> DarwinCloneWorkerMappedInputs.readFlagNofollow(flag, 8));

    Path outside = base.getChild("outside");
    outside.createDirectory();
    Files.writeString(outside.getChild("input.params").getPathFile().toPath(), "--outside\n");
    Path parked = base.getChild("parked-flags");
    parent.renameTo(parked);
    parent.createSymbolicLink(outside.asFragment());
    assertThrows(IOException.class, () -> DarwinCloneWorkerMappedInputs.readFlagNofollow(flag, 8));
  }

  @Test
  public void scopedModuleValueIsNotExpandedAsAFlagFile() throws Exception {
    Path toolSource = write("bin/node", "tool");
    String flags = "--helpers-module\n@/runtime\n--jsx-import-source\n@scope/jsx\n"
        + "--source-root\n@scope/assets\n";
    Path flagSource = write("pkg/flags", flags);
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment flagPath = PathFragment.create("mapped/flags");
    ActionInput flag = ActionInputHelper.fromPath("pkg/flags");
    flagMetadata(flag, flags);
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        "mapped/flags", flag);
    var all = inputs(Map.of(toolPath, toolSource, flagPath, flagSource));
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));
    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@mapped/flags"))
        .orElseThrow();
    assertThat(split.expandedArguments()).containsExactly(
        "--helpers-module", "@/runtime", "--jsx-import-source", "@scope/jsx",
        "--source-root", "@scope/assets")
        .inOrder();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(), List.of("@oxc-project/runtime")))
        .isEmpty();
  }

  @Test
  public void regularNestedFlagRewriteBetweenMetadataAndExpansionIsRejected() throws Exception {
    Path toolSource = write("bin/node", "tool");
    Path outerSource = write("pkg/outer.params", "@mapped/nested.params\n");
    Path nestedSource = write("pkg/nested.params", "--validated=value\n");
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment outerPath = PathFragment.create("pkg/outer.params");
    PathFragment nestedPath = PathFragment.create("mapped/nested.params");
    VirtualActionInput outer = mock(VirtualActionInput.class);
    when(outer.getExecPath()).thenReturn(outerPath);
    ActionInput nested = ActionInputHelper.fromPath("pkg/nested.params");
    FileArtifactValue value = flagMetadata(nested, "--validated=value\n");
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        "pkg/outer.params", outer, "mapped/nested.params", nested);
    var all = new SandboxInputs(
        Map.of(toolPath, toolSource, outerPath, outerSource, nestedPath, nestedSource),
        Map.of(outer, MessageDigest.getInstance("SHA-256").digest(
            "@mapped/nested.params\n".getBytes(StandardCharsets.UTF_8))), Map.of());
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));

    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(outerPath), List.of("@pkg/outer.params"))
        .orElseThrow();
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
    assertThat(split.regular().copyDigestsForStager().get(nestedPath))
        .isEqualTo(value.getDigest());

    when(metadata.getInputMetadataChecked(nested)).thenAnswer(invocation -> {
      write("pkg/nested.params", "--rewritten=value\n");
      return value;
    });
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(outerPath), List.of("@pkg/outer.params")))
        .isEmpty();
    write("pkg/nested.params", "--validated=value\n");
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
  }

  @Test
  public void nestedFlagExpansionIsCapturedBeforeHostFilesChange() throws Exception {
    Path toolSource = write("bin/node", "tool");
    Path outerSource = write("pkg/outer.params", "@pkg/nested.params\n");
    Path nestedSource = write("pkg/nested.params", "--validated=value\n");
    PathFragment toolPath = PathFragment.create("tools/node");
    PathFragment outerPath = PathFragment.create("pkg/outer.params");
    PathFragment nestedPath = PathFragment.create("pkg/nested.params");
    VirtualActionInput outer = mock(VirtualActionInput.class);
    VirtualActionInput nested = mock(VirtualActionInput.class);
    when(outer.getExecPath()).thenReturn(outerPath);
    when(nested.getExecPath()).thenReturn(nestedPath);
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        "pkg/outer.params", outer, "pkg/nested.params", nested);
    MessageDigest hash = MessageDigest.getInstance("SHA-256");
    var all = new SandboxInputs(
        Map.of(toolPath, toolSource, outerPath, outerSource, nestedPath, nestedSource),
        Map.of(outer, hash.digest("@pkg/nested.params\n".getBytes(StandardCharsets.UTF_8)),
            nested, hash.digest("--validated=value\n".getBytes(StandardCharsets.UTF_8))),
        Map.of());
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));
    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(outerPath, nestedPath),
        List.of("@pkg/outer.params")).orElseThrow();
    write("pkg/nested.params", "--changed=value\n");
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, root, snapshot, Set.of(outerPath, nestedPath),
        List.of("@pkg/outer.params"))).isEmpty();
  }

  @Test
  public void workspaceAliasedRegularFlagUsesValidatedPhysicalSource() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path parent = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-workspace-flag-").toString())
        .resolveSymbolicLinks();
    Path execRoot = parent.getRelative("execroot/_main");
    execRoot.createDirectoryAndParents();
    Path workspace = parent.getChild("workspace");
    Path physicalFlag = workspace.getRelative("pkg/flags.params");
    physicalFlag.getParentDirectory().createDirectoryAndParents();
    Files.writeString(physicalFlag.getPathFile().toPath(), "--validated=value\n");
    execRoot.getChild("pkg").createSymbolicLink(workspace.getChild("pkg").asFragment());
    Path toolSource = execRoot.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(toolSource.getPathFile().toPath(), "tool");
    PathFragment flagPath = PathFragment.create("pkg/flags.params");
    PathFragment toolPath = PathFragment.create("tools/node");
    SourceArtifact flag = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(workspace)), flagPath, ArtifactOwner.NULL_OWNER);
    FileArtifactValue value = mock(FileArtifactValue.class);
    when(value.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(value.getDigest()).thenReturn(physicalFlag.getDigest());
    when(metadata.getInputMetadataChecked(flag)).thenReturn(value);
    var mapping = mapped("tools/node", ActionInputHelper.fromPath("bin/node"),
        flagPath.getPathString(), flag);
    var all = new SandboxInputs(
        Map.of(toolPath, toolSource, flagPath, execRoot.getRelative(flagPath)),
        Map.of(), Map.of());
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));
    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of("@pkg/flags.params"))
        .orElseThrow();
    assertThat(split.expandedArguments()).containsExactly("--validated=value");
    assertThat(split.regular().inputs().getFiles()).containsEntry(flagPath, physicalFlag);
    Files.writeString(physicalFlag.getPathFile().toPath(), "--changed=value\n");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of("@pkg/flags.params")))
        .isEmpty();
  }

  @Test
  public void sparseFlagExpansionRejectsDirectAndNestedSymlinkedParents() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path parent = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-flag-parent-").toString())
        .resolveSymbolicLinks();
    Path execRoot = parent.getChild("execroot");
    execRoot.createDirectory();
    Path toolSource = execRoot.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(toolSource.getPathFile().toPath(), "tool");
    Path flags = execRoot.getChild("flags");
    flags.createDirectory();
    Path direct = flags.getChild("direct.params");
    Path nested = flags.getChild("nested.params");
    Files.writeString(direct.getPathFile().toPath(), "@flags/nested.params\n");
    Files.writeString(nested.getPathFile().toPath(), "--safe\n");
    Path outside = parent.getChild("outside");
    outside.createDirectory();
    Files.writeString(outside.getChild("direct.params").getPathFile().toPath(),
        "@flags/nested.params\n");
    Files.writeString(outside.getChild("nested.params").getPathFile().toPath(), "--safe\n");
    PathFragment toolName = PathFragment.create("tools/node");
    PathFragment directName = PathFragment.create("flags/direct.params");
    PathFragment nestedName = PathFragment.create("flags/nested.params");
    ActionInput directInput = ActionInputHelper.fromPath(directName);
    ActionInput nestedInput = ActionInputHelper.fromPath(nestedName);
    FileArtifactValue directValue = mock(FileArtifactValue.class);
    FileArtifactValue nestedValue = mock(FileArtifactValue.class);
    when(directValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(nestedValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(directValue.getDigest()).thenReturn(direct.getDigest());
    when(nestedValue.getDigest()).thenReturn(nested.getDigest());
    when(metadata.getInputMetadataChecked(directInput)).thenReturn(directValue);
    when(metadata.getInputMetadataChecked(nestedInput)).thenReturn(nestedValue);
    var mapping = mapped(toolName.getPathString(), ActionInputHelper.fromPath("bin/node"),
        directName.getPathString(), directInput, nestedName.getPathString(), nestedInput);
    var inputs = inputs(Map.of(toolName, toolSource, directName, direct, nestedName, nested));
    var snapshot = tools(Map.of(toolName, tool(Kind.FILE, "bin/node", null)));

    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, inputs, metadata, execRoot, snapshot, Set.of(),
        List.of("@flags/direct.params"), null, true).orElseThrow().expandedArguments())
        .containsExactly("--safe");
    Path parked = parent.getChild("parked-flags");
    flags.renameTo(parked);
    flags.createSymbolicLink(outside.asFragment());
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, inputs, metadata, execRoot, snapshot, Set.of(),
        List.of("@flags/direct.params"), null, true)).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, inputs, metadata, execRoot, snapshot, Set.of(),
        List.of("@flags/nested.params"), null, true)).isEmpty();
  }

  @Test
  public void sharedWorkspaceAliasRechecksAfterMappedSelection() throws Exception {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    java.nio.file.Path tmp = java.nio.file.Path.of(TestUtils.tmpDir());
    assumeTrue(Files.getFileStore(tmp).type().equalsIgnoreCase("apfs"));
    Path parent = new UnixFileSystem(DigestHashFunction.SHA256, "")
        .getPath(Files.createTempDirectory(tmp, "clone-workspace-group-").toString())
        .resolveSymbolicLinks();
    Path execRoot = parent.getRelative("execroot/_main");
    execRoot.createDirectoryAndParents();
    Path workspace = parent.getChild("workspace");
    PathFragment firstName = PathFragment.create("sources/first.ts");
    PathFragment secondName = PathFragment.create("sources/second.ts");
    PathFragment directName = PathFragment.create("local/direct.ts");
    Path first = workspace.getRelative(firstName);
    Path second = workspace.getRelative(secondName);
    first.getParentDirectory().createDirectoryAndParents();
    Files.writeString(first.getPathFile().toPath(), "first");
    Files.writeString(second.getPathFile().toPath(), "second");
    Path alias = execRoot.getChild("sources");
    alias.createSymbolicLink(workspace.getChild("sources").asFragment());
    Path direct = execRoot.getRelative(directName);
    direct.getParentDirectory().createDirectoryAndParents();
    Files.writeString(direct.getPathFile().toPath(), "direct");
    Path toolSource = execRoot.getRelative("bin/node");
    toolSource.getParentDirectory().createDirectoryAndParents();
    Files.writeString(toolSource.getPathFile().toPath(), "tool");
    SourceArtifact firstInput = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(workspace)), firstName, ArtifactOwner.NULL_OWNER);
    SourceArtifact secondInput = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(workspace)), secondName, ArtifactOwner.NULL_OWNER);
    SourceArtifact directInput = new SourceArtifact(
        ArtifactRoot.asSourceRoot(Root.fromPath(execRoot)), directName, ArtifactOwner.NULL_OWNER);
    FileArtifactValue firstValue = mock(FileArtifactValue.class);
    FileArtifactValue secondValue = mock(FileArtifactValue.class);
    FileArtifactValue directValue = mock(FileArtifactValue.class);
    when(firstValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(secondValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(directValue.getType()).thenReturn(FileStateType.REGULAR_FILE);
    when(firstValue.getDigest()).thenReturn(first.getDigest());
    when(secondValue.getDigest()).thenReturn(second.getDigest());
    when(directValue.getDigest()).thenReturn(direct.getDigest());
    when(metadata.getInputMetadataChecked(firstInput)).thenReturn(firstValue);
    when(metadata.getInputMetadataChecked(secondInput)).thenReturn(secondValue);
    when(metadata.getInputMetadataChecked(directInput)).thenReturn(directValue);
    PathFragment toolPath = PathFragment.create("tools/node");
    var mapping = mapped(toolPath.getPathString(), ActionInputHelper.fromPath("bin/node"),
        firstName.getPathString(), firstInput, secondName.getPathString(), secondInput,
        directName.getPathString(), directInput);
    var all = inputs(Map.of(toolPath, toolSource, firstName, execRoot.getRelative(firstName),
        secondName, execRoot.getRelative(secondName), directName, direct));
    var snapshot = tools(Map.of(toolPath, tool(Kind.FILE, "bin/node", null)));
    var split = DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of()).orElseThrow();
    assertThat(split.regular().inputs().getFiles()).containsExactly(
        firstName, first, secondName, second, directName, direct);

    Path outside = parent.getChild("outside");
    outside.createDirectory();
    Files.writeString(outside.getChild("first.ts").getPathFile().toPath(), "first");
    Files.writeString(outside.getChild("second.ts").getPathFile().toPath(), "second");
    Path sourceParent = first.getParentDirectory();
    Path moved = workspace.getChild("moved-sources");
    AtomicInteger workspaceReads = new AtomicInteger();
    org.mockito.stubbing.Answer<FileArtifactValue> swapWorkspaceParent = invocation -> {
      if (workspaceReads.incrementAndGet() == 2) {
        sourceParent.renameTo(moved);
        sourceParent.createSymbolicLink(outside.asFragment());
      }
      return invocation.getArgument(0).equals(firstInput) ? firstValue : secondValue;
    };
    doAnswer(swapWorkspaceParent).when(metadata).getInputMetadataChecked(firstInput);
    doAnswer(swapWorkspaceParent).when(metadata).getInputMetadataChecked(secondInput);
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of())).isEmpty();
    assertThat(workspaceReads.get()).isEqualTo(2);
    sourceParent.delete();
    moved.renameTo(sourceParent);
    doAnswer(invocation -> firstValue).when(metadata).getInputMetadataChecked(firstInput);
    doAnswer(invocation -> secondValue).when(metadata).getInputMetadataChecked(secondInput);

    second.delete();
    second.createSymbolicLink(outside.getChild("second.ts").asFragment());
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of())).isEmpty();
    second.delete();
    Files.writeString(second.getPathFile().toPath(), "second");

    AtomicInteger metadataReads = new AtomicInteger();
    when(metadata.getInputMetadataChecked(firstInput)).thenAnswer(invocation -> {
      if (metadataReads.incrementAndGet() == 2) {
        alias.delete();
        alias.createSymbolicLink(outside.asFragment());
      }
      return firstValue;
    });
    when(metadata.getInputMetadataChecked(secondInput)).thenAnswer(invocation -> {
      if (metadataReads.incrementAndGet() == 2) {
        alias.delete();
        alias.createSymbolicLink(outside.asFragment());
      }
      return secondValue;
    });
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping, all, metadata, execRoot, snapshot, Set.of(), List.of())).isEmpty();
  }

  @Test
  public void forgedToolOrFlagExclusionAndOverlapsFailClosed() throws Exception {
    Path dataSource = source();
    goodMetadata();
    ToolBootstrapSnapshot genuine = tools(Map.of(
        destination, tool(Kind.FILE, "pkg/data", null)));
    ToolBootstrapSnapshot forged = tools(Map.of(
        destination, tool(Kind.FILE, "pkg/other", null)));
    SandboxInputs all = inputs(Map.of(destination, dataSource));
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping(), all, metadata, root, forged, Set.of(), List.of())).isEmpty();
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapping(), all, metadata, root, genuine, Set.of(destination), List.of("@mapped/data")))
        .isEmpty();

    PathFragment toolPath = PathFragment.create("tools/data");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped("tools/data", input, "mapped/data", input),
        inputs(Map.of(toolPath, dataSource, destination, dataSource)), metadata, root,
        tools(Map.of(toolPath, tool(Kind.FILE, "pkg/data", null))), Set.of(), List.of()))
        .isEmpty();

    ActionInput child = ActionInputHelper.fromPath("pkg/data");
    PathFragment nested = PathFragment.create("mapped/data/child");
    assertThat(DarwinCloneWorkerMappedInputs.split(
        mapped("mapped/data", input, "mapped/data/child", child),
        inputs(Map.of(destination, dataSource, nested, dataSource)), metadata, root,
        genuine, Set.of(), List.of())).isEmpty();
  }
}
