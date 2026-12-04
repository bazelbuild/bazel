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
import static org.mockito.Mockito.clearInvocations;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionInputHelper;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.ArtifactOwner;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.JavaIoFileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadMXBean;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.LongAdder;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class DarwinDeclaredToolInputsTest {
  private final Path execRoot;
  private final InputMetadataProvider metadataProvider = mock(InputMetadataProvider.class);

  private record ResolveCost(long calls, long wallNanos, long cpuNanos) {}

  private record ParallelCost(long wallNanos, long cpuNanos) {}

  private static final class ProfiledUnixFileSystem extends UnixFileSystem {
    private final ThreadLocal<Boolean> insideResolution = new ThreadLocal<>();
    private final ThreadMXBean threads = ManagementFactory.getThreadMXBean();
    private final LongAdder calls = new LongAdder();
    private final LongAdder wallNanos = new LongAdder();
    private final LongAdder cpuNanos = new LongAdder();
    private volatile boolean bypassResolution;

    private ProfiledUnixFileSystem() {
      super(DigestHashFunction.SHA256, "");
    }

    @Override
    public Path resolveSymbolicLinks(PathFragment path) throws IOException {
      if (bypassResolution) {
        return getPath(path);
      }
      if (insideResolution.get() != null) {
        return super.resolveSymbolicLinks(path);
      }
      insideResolution.set(true);
      long start = System.nanoTime();
      long cpuStart = threads.getCurrentThreadCpuTime();
      try {
        return super.resolveSymbolicLinks(path);
      } finally {
        wallNanos.add(System.nanoTime() - start);
        cpuNanos.add(threads.getCurrentThreadCpuTime() - cpuStart);
        calls.increment();
        insideResolution.remove();
      }
    }

    private ResolveCost measureAndReset() {
      return new ResolveCost(
          calls.sumThenReset(), wallNanos.sumThenReset(), cpuNanos.sumThenReset());
    }
  }

  public DarwinDeclaredToolInputsTest() {
    this(new InMemoryFileSystem(DigestHashFunction.SHA256), "/execroot");
  }

  private DarwinDeclaredToolInputsTest(FileSystem fs, String directory) {
    execRoot = fs.getPath(directory);
  }

  private static PathFragment path(String value) {
    return PathFragment.create(value);
  }

  private static SortedMap<PathFragment, ActionInput> mapping() {
    return new TreeMap<>(HIERARCHICAL_COMPARATOR);
  }

  @Test
  public void privateToolLinkRejectsNormalizationThatChangesResolution() {
    assertThat(DarwinDeclaredToolInputs.canonicalPrivateLinkText("../lib/npm-cli.js"))
        .hasValue(path("../lib/npm-cli.js"));
    assertThat(DarwinDeclaredToolInputs.canonicalPrivateLinkText("alias/../npm-cli.js"))
        .isEmpty();
    assertThat(DarwinDeclaredToolInputs.canonicalPrivateLinkText(null)).isEmpty();
  }

  private void write(String name) throws Exception {
    Path file = execRoot.getRelative(name);
    file.getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(file, "tool contents");
  }

  private static FileArtifactValue content(byte[] digest) {
    return FileArtifactValue.createForNormalFile(digest, null, 13L);
  }

  @Test
  public void selectsExactMappedPathsAndTreeChildren() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    TreeFileArtifact child = mock(TreeFileArtifact.class);
    TreeArtifact parent = mock(TreeArtifact.class);
    when(child.getParent()).thenReturn(parent);
    when(child.getExecPath()).thenReturn(path("tree/helper"));
    Spawn spawn = new SpawnBuilder("tool").withTools(tool, parent).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("aliases/compiler"), tool);
    inputs.put(path("tree-mapped/helper"), child);
    inputs.put(path("aliases/compiler-extra"), ActionInputHelper.fromPath("other"));

    assertThat(DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot))
        .containsExactly(
            path("aliases/compiler"), execRoot.getRelative("bin/compiler"),
            path("tree-mapped/helper"), execRoot.getRelative("tree/helper"));
  }

  @Test
  public void combinedSelectionMapsOnlyCurrentDeclaredTools() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    ActionInput ordinary = ActionInputHelper.fromPath("data/ordinary");
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("aliases/compiler"), tool);
    inputs.put(path("aliases/ordinary"), ordinary);
    write("bin/compiler");
    when(metadataProvider.getInputMetadata(tool)).thenReturn(content(new byte[] {1}));

    DarwinDeclaredToolInputs.MappedPartialSelection combined =
        DarwinDeclaredToolInputs.partialSelectionWithMappedPaths(
                spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(combined.mappedPaths())
        .containsExactly(path("aliases/compiler"), execRoot.getRelative("bin/compiler"));
    assertThat(combined.selection().eligibleMappedPaths())
        .containsExactly(path("aliases/compiler"));
    assertThat(combined.selection().contentKey())
        .isEqualTo(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .contentKey());
  }

  @Test
  public void versionKeyIsStableButChangesWithContentAndMappedPath() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("aliases/compiler"), tool);
    write("bin/compiler");
    FileArtifactValue firstMetadata = content(new byte[] {1});
    when(metadataProvider.getInputMetadata(tool)).thenReturn(firstMetadata);

    String first =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .hasValue(first);
    inputs.put(path("aliases/another"), inputs.remove(path("aliases/compiler")));
    String relocated =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(relocated).isNotEqualTo(first);
    FileArtifactValue secondMetadata = content(new byte[] {2});
    when(metadataProvider.getInputMetadata(tool)).thenReturn(secondMetadata);
    assertThat(
            DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow())
        .isNotEqualTo(relocated);
  }

  @Test
  public void versionKeyNoticesSourceParentRetargetBetweenInputs() throws Exception {
    ActionInput first = ActionInputHelper.fromPath("mapped/first");
    ActionInput second = ActionInputHelper.fromPath("mapped/second");
    Spawn spawn = new SpawnBuilder("tool").withTools(first, second).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("tools/first"), first);
    inputs.put(path("tools/second"), second);
    for (String directory : List.of("one", "two")) {
      write(directory + "/first");
      write(directory + "/second");
    }
    Path parent = execRoot.getRelative("mapped");
    parent.createSymbolicLink(path("one"));
    FileArtifactValue value = content(new byte[] {1});
    when(metadataProvider.getInputMetadata(first)).thenReturn(value);
    when(metadataProvider.getInputMetadata(second)).thenReturn(value);
    String original =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();

    AtomicBoolean switched = new AtomicBoolean();
    when(metadataProvider.getInputMetadata(first))
        .thenAnswer(
            ignored -> {
              if (switched.compareAndSet(false, true)) {
                parent.delete();
                parent.createSymbolicLink(path("two"));
              }
              return value;
            });
    String mixed =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    String retargeted =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(switched.get()).isTrue();
    assertThat(mixed).isNotEqualTo(original);
    assertThat(mixed).isNotEqualTo(retargeted);
  }

  @Test
  public void rejectsMissingDigestAndConstantMetadata() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/compiler"), tool);
    write("bin/compiler");

    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    FileArtifactValue missingDigest = content(null);
    when(metadataProvider.getInputMetadata(tool)).thenReturn(missingDigest);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    SourceArtifact constantTool = mock(SourceArtifact.class);
    when(constantTool.getExecPath()).thenReturn(path("bin/compiler"));
    when(constantTool.isConstantMetadata()).thenReturn(true);
    FileArtifactValue constantMetadata = content(new byte[] {1});
    when(metadataProvider.getInputMetadata(constantTool)).thenReturn(constantMetadata);
    inputs.put(path("bin/compiler"), constantTool);
    Spawn constantSpawn = new SpawnBuilder("tool").withTool(constantTool).build();
    assertThat(
            DarwinDeclaredToolInputs.versionKey(
                constantSpawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void runfilesAreClassifiedByDirectoryAndEmptyMarkerCannotBeKeyed() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    when(tree.getMapping()).thenReturn(new TreeMap<>());
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    ActionInput file = ActionInputHelper.fromPath("data/file");
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/data/file"), file);
    inputs.put(path("bin/tool.runfiles/data/empty"), VirtualActionInput.EMPTY_MARKER);
    inputs.put(path("bin/tool.runfiles-extra/data/file"), file);

    SortedMap<PathFragment, Path> selected =
        DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot);
    assertThat(selected).containsKey(path("bin/tool.runfiles/data/file"));
    assertThat(selected).containsKey(path("bin/tool.runfiles/data/empty"));
    assertThat(selected.get(path("bin/tool.runfiles/data/empty"))).isNull();
    assertThat(selected).doesNotContainKey(path("bin/tool.runfiles-extra/data/file"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void runfilesEmptyMarkerIsKeyedOnlyWithMatchingProvenance() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact member = mock(SourceArtifact.class);
    when(member.getExecPath()).thenReturn(path("data/file"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("data/file"), member);
    layout.put(path("_main/.runfile"), null);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {1})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/data/file"), member);
    inputs.put(path("bin/tool.runfiles/_main/.runfile"), VirtualActionInput.EMPTY_MARKER);
    write("data/file");

    String original =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    DarwinDeclaredToolInputs.PartialSelection partial =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(partial.eligibleMappedPaths())
        .containsExactly(
            path("bin/tool.runfiles/data/file"), path("bin/tool.runfiles/_main/.runfile"));
    assertThat(partial.excludedMappedPaths()).isEmpty();
    clearInvocations(metadataProvider);
    DarwinDeclaredToolInputs.MappedPartialSelection combined =
        DarwinDeclaredToolInputs.partialSelectionWithMappedPaths(
                spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    verify(metadataProvider).getRunfilesMetadata(runfiles);
    assertThat(combined.selection()).isEqualTo(partial);
    assertThat(combined.mappedPaths()).hasSize(2);
    assertThat(combined.mappedPaths())
        .containsEntry(path("bin/tool.runfiles/data/file"), execRoot.getRelative("data/file"));
    assertThat(combined.mappedPaths()).containsKey(path("bin/tool.runfiles/_main/.runfile"));
    assertThat(combined.mappedPaths().get(path("bin/tool.runfiles/_main/.runfile"))).isNull();
    assertThat(combined.mappedPaths())
        .isEqualTo(DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot));
    RunfilesArtifactValue changed =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {2})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(changed);
    String updated =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(updated).isNotEqualTo(original);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .hasValue(updated);
    inputs.remove(path("bin/tool.runfiles/data/file"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelectionWithMappedPaths(
                spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("bin/tool.runfiles/data/file"), member);
    inputs.remove(path("bin/tool.runfiles/_main/.runfile"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("bin/tool.runfiles/_main/.runfile"), VirtualActionInput.EMPTY_MARKER);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .hasValue(updated);
    inputs.put(path("bin/tool.runfiles/overlap"), ActionInputHelper.fromPath("unrelated"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.remove(path("bin/tool.runfiles/overlap"));
    inputs.put(path("bin/tool.runfiles/data/file"), ActionInputHelper.fromPath("other"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void rejectsRunfilesLayoutMemberWithoutContentMetadata() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact orphan = mock(SourceArtifact.class);
    when(orphan.getExecPath()).thenReturn(path("data/orphan"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("data/orphan"), orphan);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/data/orphan"), orphan);
    write("data/orphan");

    assertThat(
            DarwinDeclaredToolInputs.versionKey(
                new SpawnBuilder("tool").withTool(runfiles).build(),
                inputs,
                metadataProvider,
                execRoot))
        .isEmpty();
  }

  @Test
  public void cachedRunfilesMetadataStillDetectsParentSymlinkRetarget() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact member = mock(SourceArtifact.class);
    when(member.getExecPath()).thenReturn(path("link/file"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("data/file"), member);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {1})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/data/file"), member);
    write("v1/file");
    write("v2/file");
    Path parent = execRoot.getRelative("link");
    parent.createSymbolicLink(path("v1"));
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    String first =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    parent.delete();
    parent.createSymbolicLink(path("v2"));

    assertThat(
            DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow())
        .isNotEqualTo(first);
  }

  @Test
  public void directFilesetCannotBeKeyed() throws Exception {
    SourceArtifact fileset = mock(SourceArtifact.class);
    when(fileset.isFileset()).thenReturn(true);
    when(fileset.getExecPath()).thenReturn(path("fileset"));
    Spawn spawn = new SpawnBuilder("tool").withTool(fileset).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("fileset"), fileset);

    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void directToolParentSymlinkRetargetChangesKey() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/compiler"), tool);
    write("v1/compiler");
    write("v2/compiler");
    FileArtifactValue metadata = content(new byte[] {1});
    when(metadataProvider.getInputMetadata(tool)).thenReturn(metadata);
    Path parent = execRoot.getRelative("bin");
    parent.createSymbolicLink(path("v1"));

    String first =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    String partial =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();
    parent.delete();
    parent.createSymbolicLink(path("v2"));
    assertThat(
            DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow())
        .isNotEqualTo(first);
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .contentKey())
        .isNotEqualTo(partial);
  }

  @Test
  public void genuineDirectSourceLeafSymlinkIsRejected() throws Exception {
    ActionInput tool = ActionInputHelper.fromPath("bin/compiler");
    Spawn spawn = new SpawnBuilder("tool").withTool(tool).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("mapped/compiler"), tool);
    write("real/first");
    write("real/second");
    when(metadataProvider.getInputMetadata(tool)).thenReturn(content(new byte[] {1}));
    Path source = execRoot.getRelative("bin/compiler");
    source.getParentDirectory().createDirectoryAndParents();
    source.createSymbolicLink(path("../real/first"));

    assertThat(DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot))
        .containsExactly(path("mapped/compiler"), source);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    source.delete();
    source.createSymbolicLink(path("../real/second"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void directSymlinkToolIsExcludedAndItsTargetChangesPartialKey() throws Exception {
    ActionInput launcher = ActionInputHelper.fromPath("bin/compiler");
    ActionInput helper = ActionInputHelper.fromPath("bin/helper");
    Spawn spawn = new SpawnBuilder("tool").withTools(launcher, helper).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("mapped/compiler"), launcher);
    inputs.put(path("mapped/helper"), helper);
    write("bin/helper");
    write("real/first");
    write("real/second");
    when(metadataProvider.getInputMetadata(helper)).thenReturn(content(new byte[] {1}));
    Path source = execRoot.getRelative("bin/compiler");
    source.createSymbolicLink(path("../real/first"));

    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    DarwinDeclaredToolInputs.PartialSelection first =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(first.eligibleMappedPaths()).containsExactly(path("mapped/helper"));
    assertThat(first.excludedMappedPaths()).containsExactly(path("mapped/compiler"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .contentKey())
        .isEqualTo(first.contentKey());

    source.delete();
    source.createSymbolicLink(path("../real/second"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .contentKey())
        .isNotEqualTo(first.contentKey());
    String retargetedKey =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();
    inputs.put(path("mapped/renamed"), inputs.remove(path("mapped/compiler")));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .contentKey())
        .isNotEqualTo(retargetedKey);
    inputs.put(path("mapped/compiler"), inputs.remove(path("mapped/renamed")));

    SourceArtifact declaredSymlink = mock(SourceArtifact.class);
    when(declaredSymlink.getExecPath()).thenReturn(path("bin/compiler"));
    when(declaredSymlink.isSymlink()).thenReturn(true);
    Spawn declaredSpawn = new SpawnBuilder("tool").withTools(declaredSymlink, helper).build();
    inputs.put(path("mapped/compiler"), declaredSymlink);
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                    declaredSpawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .excludedMappedPaths())
        .containsExactly(path("mapped/compiler"));
    assertThat(
            DarwinDeclaredToolInputs.versionKey(declaredSpawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    source.delete();
    write("bin/compiler");
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                declaredSpawn, inputs, metadataProvider, execRoot))
        .isEmpty();

    source.delete();
    source.createSymbolicLink(path("../real/second"));
    inputs.remove(path("mapped/compiler"));
    assertThat(DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("mapped/compiler"), ActionInputHelper.fromPath("other"));
    assertThat(DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("mapped/compiler"), launcher);
    inputs.remove(path("mapped/helper"));
    assertThat(DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void partialSelectionIncludesOnlyLinksToExactlyMappedPrivateFiles() throws Exception {
    ActionInput launcher = ActionInputHelper.fromPath("bin/launcher");
    ActionInput helper = ActionInputHelper.fromPath("bin/helper");
    Spawn spawn = new SpawnBuilder("tool").withTools(launcher, helper).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("mapped/launcher"), launcher);
    inputs.put(path("mapped/helper"), helper);
    write("bin/helper");
    when(metadataProvider.getInputMetadata(helper)).thenReturn(content(new byte[] {1}));
    Path source = execRoot.getRelative("bin/launcher");
    source.createSymbolicLink(path("helper"));

    DarwinDeclaredToolInputs.PartialSelection relative =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(relative.eligibleMappedPaths())
        .containsExactly(path("mapped/launcher"), path("mapped/helper"));
    assertThat(relative.symlinkTargets()).containsExactly(path("mapped/launcher"), path("helper"));
    assertThat(relative.excludedMappedPaths()).isEmpty();

    source.delete();
    source.createSymbolicLink(execRoot.getRelative("bin/helper").asFragment());
    DarwinDeclaredToolInputs.PartialSelection absolute =
        DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(absolute.symlinkTargets()).containsExactly(path("mapped/launcher"), path("helper"));
    assertThat(absolute.contentKey()).isNotEqualTo(relative.contentKey());

    source.delete();
    source.createSymbolicLink(path("../secret"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .excludedMappedPaths())
        .containsExactly(path("mapped/launcher"));
    source.delete();
    source.createSymbolicLink(path("../../../secret"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(spawn, inputs, metadataProvider, execRoot)
                .orElseThrow()
                .symlinkTargets())
        .isEmpty();
  }

  @Test
  public void partialSelectionRejectsLexicalReferentThroughSymlinkedSourceParent()
      throws Exception {
    ActionInput link = ActionInputHelper.fromPath("alias/link");
    ActionInput mappedTarget = ActionInputHelper.fromPath("target");
    write("target");
    write("real/target");
    execRoot.getRelative("real/sub").createDirectoryAndParents();
    execRoot.getRelative("real/sub/link").createSymbolicLink(path("../target"));
    execRoot.getRelative("alias").createSymbolicLink(path("real/sub"));
    when(metadataProvider.getInputMetadata(mappedTarget)).thenReturn(content(new byte[] {1}));
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("private/link"), link);
    inputs.put(path("target"), mappedTarget);

    DarwinDeclaredToolInputs.PartialSelection selected =
        DarwinDeclaredToolInputs.partialSelection(
                new SpawnBuilder("tool").withTools(link, mappedTarget).build(),
                inputs,
                metadataProvider,
                execRoot)
            .orElseThrow();
    assertThat(selected.eligibleMappedPaths()).containsExactly(path("target"));
    assertThat(selected.excludedMappedPaths()).containsExactly(path("private/link"));
  }

  @Test
  public void genuineRunfilesSourceLeafSymlinkIsRejected() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact member = mock(SourceArtifact.class);
    when(member.getExecPath()).thenReturn(path("data/member"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("file"), member);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {1})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/file"), member);
    write("real/first");
    write("real/second");
    Path source = execRoot.getRelative("data/member");
    source.getParentDirectory().createDirectoryAndParents();
    source.createSymbolicLink(path("../real/first"));

    assertThat(DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot))
        .containsExactly(path("bin/tool.runfiles/file"), source);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    source.delete();
    source.createSymbolicLink(path("../real/second"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  private record PartialRunfilesFixture(
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputs,
      SourceArtifact regular,
      SourceArtifact link,
      SourceArtifact runfiles,
      RunfilesTree tree) {}

  private PartialRunfilesFixture partialRunfilesFixture() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact regular = mock(SourceArtifact.class);
    SourceArtifact link = mock(SourceArtifact.class);
    when(regular.getExecPath()).thenReturn(path("data/regular"));
    when(link.getExecPath()).thenReturn(path("data/link"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("pkg/regular"), regular);
    layout.put(path("pkg/link"), link);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(regular, link),
            ImmutableList.of(content(new byte[] {1}), content(new byte[] {2})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/pkg/regular"), regular);
    inputs.put(path("bin/tool.runfiles/pkg/link"), link);
    write("data/regular");
    write("data/target1");
    write("data/target2");
    execRoot.getRelative("data/link").createSymbolicLink(path("target1"));
    return new PartialRunfilesFixture(
        new SpawnBuilder("tool").withTool(runfiles).build(), inputs, regular, link, runfiles, tree);
  }

  @Test
  public void partialWarmHitSkipsLayoutExpansionButChecksCurrentMode() throws Exception {
    PartialRunfilesFixture fixture = partialRunfilesFixture();
    String initial =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();
    clearInvocations(fixture.tree());

    Path regular = execRoot.getRelative("data/regular");
    regular.chmod(0600);
    String changed =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();

    assertThat(changed).isNotEqualTo(initial);
    verify(fixture.tree(), never()).getMapping();
  }

  @Test
  public void partialSelectionKeepsRegularPeerAndBindsSymlinkHoleTarget() throws Exception {
    PartialRunfilesFixture fixture = partialRunfilesFixture();
    assertThat(
            DarwinDeclaredToolInputs.versionKey(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
    DarwinDeclaredToolInputs.PartialSelection first =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow();
    assertThat(first.eligibleMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/regular"));
    assertThat(first.excludedMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/link"));
    DarwinDeclaredToolInputs.MappedPartialSelection combined =
        DarwinDeclaredToolInputs.partialSelectionWithMappedPaths(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow();
    assertThat(combined.selection()).isEqualTo(first);
    assertThat(combined.mappedPaths())
        .containsExactly(
            path("bin/tool.runfiles/pkg/regular"), execRoot.getRelative("data/regular"),
            path("bin/tool.runfiles/pkg/link"), execRoot.getRelative("data/link"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey())
        .isEqualTo(first.contentKey());
    Path link = execRoot.getRelative("data/link");
    link.delete();
    link.createSymbolicLink(path("target2"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey())
        .isNotEqualTo(first.contentKey());
    link.delete();
    write("data/link");
    DarwinDeclaredToolInputs.PartialSelection allRegular =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow();
    assertThat(allRegular.excludedMappedPaths()).isEmpty();
    assertThat(allRegular.contentKey()).isNotEqualTo(first.contentKey());
  }

  @Test
  public void partialSelectionAllowsRunfileAlsoDeclaredAsDirectTool() throws Exception {
    PartialRunfilesFixture fixture = partialRunfilesFixture();
    SourceArtifact direct = mock(SourceArtifact.class);
    PathFragment sourcePath = fixture.regular().getExecPath();
    when(direct.getExecPath()).thenReturn(sourcePath);
    when(metadataProvider.getInputMetadata(direct)).thenReturn(content(new byte[] {1}));
    fixture.inputs().put(path("bin/tool.runfiles/pkg/regular"), direct);
    Spawn spawn = new SpawnBuilder("tool").withTools(fixture.runfiles(), direct).build();
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
    DarwinDeclaredToolInputs.PartialSelection selected =
        DarwinDeclaredToolInputs.partialSelection(spawn, fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow();
    assertThat(selected.eligibleMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/regular"));
    assertThat(selected.excludedMappedPaths()).containsExactly(path("bin/tool.runfiles/pkg/link"));
    assertThat(selected.aliasedMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/regular"));

    when(metadataProvider.getInputMetadata(direct)).thenReturn(content(new byte[] {3}));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                spawn, fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void partialSelectionRejectsMissingRunfileBeforeExcludingHole() throws Exception {
    PartialRunfilesFixture fixture = partialRunfilesFixture();
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot))
        .isPresent();
    fixture.inputs().remove(path("bin/tool.runfiles/pkg/regular"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
    fixture.inputs().put(path("bin/tool.runfiles/pkg/regular"), fixture.link());
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void partialSelectionBindsMetadataModeAndUnsupportedLeaves() throws Exception {
    PartialRunfilesFixture fixture = partialRunfilesFixture();
    Path regular = execRoot.getRelative("data/regular");
    String first =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();
    regular.chmod(0600);
    String changedMode =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow()
            .contentKey();
    assertThat(changedMode).isNotEqualTo(first);
    RunfilesArtifactValue changedMetadata =
        new RunfilesArtifactValue(
            fixture.tree(),
            ImmutableList.of(fixture.regular(), fixture.link()),
            ImmutableList.of(
                content(new byte[] {3}),
                FileArtifactValue.createForDirectoryWithHash(new byte[] {4})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(fixture.runfiles())).thenReturn(changedMetadata);
    DarwinDeclaredToolInputs.PartialSelection changed =
        DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
            .orElseThrow();
    assertThat(changed.excludedMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/link"));
    assertThat(changed.contentKey()).isNotEqualTo(changedMode);
    Path link = execRoot.getRelative("data/link");
    link.delete();
    write("data/link");
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                    fixture.spawn(), fixture.inputs(), metadataProvider, execRoot)
                .orElseThrow()
                .excludedMappedPaths())
        .containsExactly(path("bin/tool.runfiles/pkg/link"));
    regular.delete();
    regular.createSymbolicLink(path("target1"));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                fixture.spawn(), fixture.inputs(), metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void partialSelectionRejectsCaseAndUnicodeMappedAliases() throws Exception {
    ActionInput first = ActionInputHelper.fromPath("data/first");
    ActionInput second = ActionInputHelper.fromPath("data/second");
    write("data/first");
    write("data/second");
    when(metadataProvider.getInputMetadata(first)).thenReturn(content(new byte[] {1}));
    when(metadataProvider.getInputMetadata(second)).thenReturn(content(new byte[] {2}));
    Spawn spawn = new SpawnBuilder("tool").withTools(first, second).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("pkg/file"), first);
    inputs.put(path("pkg/other"), second);
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                spawn, inputs, metadataProvider, execRoot))
        .isPresent();
    inputs.put(path("pkg/FILE"), inputs.remove(path("pkg/other")));
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.clear();
    // HIERARCHICAL_COMPARATOR requires Latin-1; decomposed accents fail before selection.
    inputs.put(path("pkg/caf\u00e9"), first);
    inputs.put(path("pkg/CAF\u00c9"), second);
    assertThat(inputs).hasSize(2);
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.clear();
    inputs.put(path("pkg/caf\u00e9"), first);
    inputs.put(path("pkg/other"), second);
    assertThat(
            DarwinDeclaredToolInputs.partialSelection(
                spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
  }

  @Test
  public void mappedRunfilesSymlinkDoesNotMakeRegularSourceIneligible() throws Exception {
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact member = mock(SourceArtifact.class);
    when(member.getExecPath()).thenReturn(path("data/member"));
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("file"), member);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {1})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/file"), member);
    write("data/member");
    write("data/other");
    Path mapped = execRoot.getRelative("bin/tool.runfiles/file");
    mapped.getParentDirectory().createDirectoryAndParents();
    mapped.createSymbolicLink(path("../../data/member"));

    assertThat(DarwinDeclaredToolInputs.mappedPaths(spawn, inputs, metadataProvider, execRoot))
        .containsExactly(path("bin/tool.runfiles/file"), execRoot.getRelative("data/member"));
    String key =
        DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    mapped.delete();
    mapped.createSymbolicLink(path("../../data/other"));
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .hasValue(key);
  }

  @Test
  public void directTreeRequiresEveryChild() throws Exception {
    ArtifactRoot root =
        ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, path("out"));
    TreeArtifact parent =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(root, path("out/tree"));
    TreeFileArtifact first = TreeFileArtifact.createTreeOutput(parent, "first");
    TreeFileArtifact second = TreeFileArtifact.createTreeOutput(parent, "second");
    TreeArtifactValue tree =
        TreeArtifactValue.newBuilder(parent)
            .putChild(first, content(new byte[] {1}))
            .putChild(second, content(new byte[] {2}))
            .build();
    when(metadataProvider.getTreeMetadata(parent)).thenReturn(tree);
    when(metadataProvider.getInputMetadata(first)).thenReturn(content(new byte[] {1}));
    when(metadataProvider.getInputMetadata(second)).thenReturn(content(new byte[] {2}));
    write(first.getExecPathString());
    write(second.getExecPathString());
    Spawn spawn = new SpawnBuilder("tool").withTool(parent).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("mapped/first"), first);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("mapped/second"), second);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isPresent();
  }

  @Test
  public void expandedRunfilesTreeRequiresEveryChild() throws Exception {
    ArtifactRoot root = ArtifactRoot.asDerivedRoot(execRoot, RootType.OUTPUT, path("out"));
    TreeArtifact parent =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(root, path("out/tree"));
    TreeFileArtifact first = TreeFileArtifact.createTreeOutput(parent, "first");
    TreeFileArtifact second = TreeFileArtifact.createTreeOutput(parent, "second");
    TreeArtifactValue treeValue =
        TreeArtifactValue.newBuilder(parent)
            .putChild(first, content(new byte[] {1}))
            .putChild(second, content(new byte[] {2}))
            .build();
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree layout = mock(RunfilesTree.class);
    when(layout.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> members = new TreeMap<>();
    members.put(path("data/tree"), parent);
    when(layout.getMapping()).thenReturn(members);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(parent),
            ImmutableList.of(treeValue),
            ImmutableList.of(),
            ImmutableList.of());
    Map<PathFragment, ActionInput> bounded = new TreeMap<>(HIERARCHICAL_COMPARATOR);
    assertThat(DarwinDeclaredToolInputs.addExpectedRunfiles(value, bounded, 1)).isFalse();
    assertThat(bounded).isEmpty();
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    write(first.getExecPathString());
    write(second.getExecPathString());
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/data/tree/first"), first);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isEmpty();
    inputs.put(path("bin/tool.runfiles/data/tree/second"), second);
    assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
        .isPresent();
  }

  @Test
  public void chmodChangesKeysWithoutContentMetadataChange() throws Exception {
    ActionInput direct = ActionInputHelper.fromPath("bin/direct");
    write("bin/direct");
    when(metadataProvider.getInputMetadata(direct)).thenReturn(content(new byte[] {1}));
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/direct"), direct);
    Spawn directSpawn = new SpawnBuilder("tool").withTool(direct).build();
    Path directPath = execRoot.getRelative("bin/direct");
    directPath.chmod(0644);
    String directKey =
        DarwinDeclaredToolInputs.versionKey(directSpawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    directPath.chmod(0600);
    String changedDirectKey =
        DarwinDeclaredToolInputs.versionKey(directSpawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(changedDirectKey).isNotEqualTo(directKey);

    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    SourceArtifact member = mock(SourceArtifact.class);
    when(member.getExecPath()).thenReturn(path("data/file"));
    RunfilesTree layout = mock(RunfilesTree.class);
    when(layout.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> memberLayout = new TreeMap<>();
    memberLayout.put(path("file"), member);
    when(layout.getMapping()).thenReturn(memberLayout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            layout,
            ImmutableList.of(member),
            ImmutableList.of(content(new byte[] {3})),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    write("data/file");
    Path memberPath = execRoot.getRelative("data/file");
    memberPath.chmod(0644);
    inputs.clear();
    inputs.put(path("bin/tool.runfiles/file"), member);
    Spawn runfilesSpawn = new SpawnBuilder("tool").withTool(runfiles).build();
    String runfilesKey =
        DarwinDeclaredToolInputs.versionKey(runfilesSpawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    memberPath.chmod(0600);
    String changedRunfilesKey =
        DarwinDeclaredToolInputs.versionKey(runfilesSpawn, inputs, metadataProvider, execRoot)
            .orElseThrow();
    assertThat(changedRunfilesKey).isNotEqualTo(runfilesKey);
  }

  @Test
  public void preparedRunfilesEvictsOneIdentityInsteadOfClearingOnChurn() throws Exception {
    var field = DarwinDeclaredToolInputs.class.getDeclaredField("PREPARED");
    field.setAccessible(true);
    Map<?, ?> prepared = (Map<?, ?>) field.get(null);
    synchronized (prepared) {
      prepared.clear();
    }
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    layout.put(path("_main/.runfile"), null);
    when(tree.getMapping()).thenReturn(layout);
    SortedMap<PathFragment, ActionInput> inputs = mapping();
    inputs.put(path("bin/tool.runfiles/_main/.runfile"), VirtualActionInput.EMPTY_MARKER);
    Spawn spawn = new SpawnBuilder("tool").withTool(runfiles).build();
    for (int i = 0; i < 24; i++) {
      RunfilesArtifactValue value =
          new RunfilesArtifactValue(
              tree,
              ImmutableList.of(),
              ImmutableList.of(),
              ImmutableList.of(),
              ImmutableList.of(),
              ImmutableList.of(),
              ImmutableList.of());
      when(metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
      assertThat(DarwinDeclaredToolInputs.versionKey(spawn, inputs, metadataProvider, execRoot))
          .isPresent();
      synchronized (prepared) {
        assertThat(prepared.size()).isEqualTo(Math.min(i + 1, 16));
      }
    }
  }

  /** Synthetic metadata/mapping only; not a live provider or a sandbox setup benchmark. */
  public static void main(String[] args) throws Exception {
    if (args.length == 1 && args[0].equals("--native-only")) {
      nativeBenchmark();
      return;
    }
    benchmark(new DarwinDeclaredToolInputsTest(), "in-memory");
    diskBenchmark(new JavaIoFileSystem(DigestHashFunction.SHA256), "JavaIo disk");
    if (args.length == 1 && args[0].equals("--native")) {
      nativeBenchmark();
    }
  }

  private static void nativeBenchmark() throws Exception {
    System.load(
        java.nio.file.Path.of("bazel-bin/src/main/native/libunix_jni.dylib")
            .toAbsolutePath()
            .toString());
    diskBenchmark(new ProfiledUnixFileSystem(), "native Unix disk");
  }

  private static void diskBenchmark(FileSystem fs, String kind) throws Exception {
    java.nio.file.Path directory = Files.createTempDirectory("declared-tool-inputs-bench-");
    try {
      benchmark(new DarwinDeclaredToolInputsTest(fs, directory.toRealPath().toString()), kind);
    } finally {
      try (var paths = Files.walk(directory)) {
        for (java.nio.file.Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
          Files.delete(path);
        }
      }
    }
  }

  private static void benchmark(DarwinDeclaredToolInputsTest fixture, String kind)
      throws Exception {
    ArtifactRoot artifactRoot = ArtifactRoot.asSourceRoot(Root.fromPath(fixture.execRoot));
    SourceArtifact runfiles = mock(SourceArtifact.class);
    when(runfiles.isRunfilesTree()).thenReturn(true);
    RunfilesTree tree = mock(RunfilesTree.class);
    when(tree.getExecPath()).thenReturn(path("bin/tool.runfiles"));
    SortedMap<PathFragment, Artifact> layout = new TreeMap<>();
    ImmutableList.Builder<Artifact> members = ImmutableList.builder();
    ImmutableList.Builder<FileArtifactValue> values = ImmutableList.builder();
    FileArtifactValue[] metadata = new FileArtifactValue[3023];
    for (int i = 0; i < metadata.length; i++) {
      byte[] digest = new byte[32];
      digest[0] = (byte) (i >> 8);
      digest[1] = (byte) i;
      metadata[i] = content(digest);
    }
    SortedMap<PathFragment, ActionInput> base = mapping();
    for (int i = 0; i < 7503; i++) {
      String relative = "tools/dir%04d/file%05d".formatted(i % 1083, i);
      SourceArtifact member =
          new SourceArtifact(artifactRoot, path(relative), ArtifactOwner.NULL_OWNER);
      layout.put(path(relative), member);
      members.add(member);
      values.add(metadata[i % metadata.length]);
      base.put(path("bin/tool.runfiles/" + relative), member);
      fixture.write(relative);
    }
    layout.put(path("_main/.runfile"), null);
    base.put(path("bin/tool.runfiles/_main/.runfile"), VirtualActionInput.EMPTY_MARKER);
    when(tree.getMapping()).thenReturn(layout);
    RunfilesArtifactValue value =
        new RunfilesArtifactValue(
            tree,
            members.build(),
            values.build(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of(),
            ImmutableList.of());
    when(fixture.metadataProvider.getRunfilesMetadata(runfiles)).thenReturn(value);
    ActionInput[] directTools = {
      ActionInputHelper.fromPath("bin/sass"),
      ActionInputHelper.fromPath("bin/sass_bin.sh"),
      ActionInputHelper.fromPath("bin/sass_bin_loader.js"),
      ActionInputHelper.fromPath("external/node")
    };
    for (int i = 0; i < directTools.length; i++) {
      ActionInput tool = directTools[i];
      base.put(tool.getExecPath(), tool);
      fixture.write(tool.getExecPathString());
      when(fixture.metadataProvider.getInputMetadata(tool)).thenReturn(metadata[i]);
    }
    Spawn spawn =
        new SpawnBuilder("tool")
            .withTools(runfiles, directTools[0], directTools[1], directTools[2], directTools[3])
            .build();
    List<SortedMap<PathFragment, ActionInput>> mappings = new ArrayList<>();
    for (int i = 0; i < 40; i++) {
      SortedMap<PathFragment, ActionInput> inputs = mapping();
      inputs.putAll(base);
      inputs.put(path("src/input" + i + ".scss"), ActionInputHelper.fromPath("src/input" + i));
      inputs.put(path("src/replay.txt"), ActionInputHelper.fromPath("src/replay.txt"));
      mappings.add(inputs);
    }
    long coldStart = System.nanoTime();
    String baselineKey =
        DarwinDeclaredToolInputs.versionKey(
                spawn, mappings.get(0), fixture.metadataProvider, fixture.execRoot)
            .orElseThrow();
    long cold = System.nanoTime() - coldStart;
    ProfiledUnixFileSystem nativeFs =
        fixture.execRoot.getFileSystem() instanceof ProfiledUnixFileSystem profile ? profile : null;
    if (nativeFs != null) {
      nativeFs.measureAndReset();
    }
    ThreadMXBean threads = ManagementFactory.getThreadMXBean();
    boolean cpuEnabled =
        threads.isCurrentThreadCpuTimeSupported() && threads.isThreadCpuTimeEnabled();
    long sequentialCpuStart = cpuEnabled ? threads.getCurrentThreadCpuTime() : 0;
    long sequentialStart = System.nanoTime();
    long[] nanos = new long[40];
    for (int i = 0; i < 40; i++) {
      long start = System.nanoTime();
      if (DarwinDeclaredToolInputs.versionKey(
              spawn, mappings.get(i), fixture.metadataProvider, fixture.execRoot)
          .isEmpty()) {
        throw new AssertionError("Synthetic runfiles key unexpectedly unavailable");
      }
      nanos[i] = System.nanoTime() - start;
    }
    long sequentialWall = System.nanoTime() - sequentialStart;
    long sequentialCpu =
        cpuEnabled ? threads.getCurrentThreadCpuTime() - sequentialCpuStart : -1;
    ResolveCost sequentialResolve = nativeFs != null ? nativeFs.measureAndReset() : null;
    ParallelCost parallel = eightWay(fixture, spawn, mappings, baselineKey, threads, cpuEnabled);
    ResolveCost parallelResolve = nativeFs != null ? nativeFs.measureAndReset() : null;
    Arrays.sort(nanos);
    System.out.printf(
        "%s, 7508 tools (7504 runfiles, 4 direct), ~1083 parents: cold %.1f ms,"
            + " hot median %.1f ms, p95 %.1f ms; 40 sequential wall %.1f ms / CPU %.1f ms;"
            + " 40 eight-way wall %.1f ms / worker CPU %.1f ms%n",
        kind,
        cold / 1e6,
        nanos[20] / 1e6,
        nanos[37] / 1e6,
        sequentialWall / 1e6,
        sequentialCpu / 1e6,
        parallel.wallNanos() / 1e6,
        parallel.cpuNanos() / 1e6);
    if (nativeFs != null) {
      System.out.printf(
          "native resolution: 40 sequential calls %d top-level resolves, %.1f ms cumulative"
              + " wall / %.1f ms CPU; eight-way %d resolves, %.1f ms summed wall / %.1f ms CPU%n",
          sequentialResolve.calls(),
          sequentialResolve.wallNanos() / 1e6,
          sequentialResolve.cpuNanos() / 1e6,
          parallelResolve.calls(),
          parallelResolve.wallNanos() / 1e6,
          parallelResolve.cpuNanos() / 1e6);
      nativeFs.bypassResolution = true;
      long bypassStart = System.nanoTime();
      for (SortedMap<PathFragment, ActionInput> inputs : mappings) {
        String bypassKey =
            DarwinDeclaredToolInputs.versionKey(
                    spawn, inputs, fixture.metadataProvider, fixture.execRoot)
                .orElseThrow();
        if (!bypassKey.equals(baselineKey)) {
          throw new AssertionError("Fixture contains a source parent needing resolution");
        }
      }
      long bypassSequential = System.nanoTime() - bypassStart;
      ParallelCost bypassParallel =
          eightWay(fixture, spawn, mappings, baselineKey, threads, cpuEnabled);
      System.out.printf(
          "test-only no-resolve ablation: 40 sequential %.1f ms wall;"
              + " 40 eight-way %.1f ms wall / %.1f ms CPU (same key on symlink-free fixture)%n",
          bypassSequential / 1e6,
          bypassParallel.wallNanos() / 1e6,
          bypassParallel.cpuNanos() / 1e6);
    }
  }

  private static ParallelCost eightWay(
      DarwinDeclaredToolInputsTest fixture,
      Spawn spawn,
      List<SortedMap<PathFragment, ActionInput>> mappings,
      String expectedKey,
      ThreadMXBean threads,
      boolean cpuEnabled)
      throws Exception {
    CountDownLatch ready = new CountDownLatch(8);
    CountDownLatch go = new CountDownLatch(1);
    List<Future<Long>> workers = new ArrayList<>();
    try (var pool = Executors.newFixedThreadPool(8)) {
      for (int worker = 0; worker < 8; worker++) {
        int first = worker * 5;
        workers.add(
            pool.submit(
                () -> {
                  ready.countDown();
                  go.await();
                  long cpuStart = cpuEnabled ? threads.getCurrentThreadCpuTime() : 0;
                  for (int i = first; i < first + 5; i++) {
                    String key =
                        DarwinDeclaredToolInputs.versionKey(
                                spawn, mappings.get(i), fixture.metadataProvider, fixture.execRoot)
                            .orElseThrow();
                    if (!key.equals(expectedKey)) {
                      throw new AssertionError("Parallel runfiles key changed");
                    }
                  }
                  return cpuEnabled ? threads.getCurrentThreadCpuTime() - cpuStart : -1L;
                }));
      }
      ready.await();
      long start = System.nanoTime();
      go.countDown();
      long cpu = 0;
      for (Future<Long> worker : workers) {
        cpu += worker.get();
      }
      return new ParallelCost(System.nanoTime() - start, cpu);
    }
  }
}
