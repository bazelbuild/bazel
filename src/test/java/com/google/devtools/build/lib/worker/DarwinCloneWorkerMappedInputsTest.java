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
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Tool;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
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
