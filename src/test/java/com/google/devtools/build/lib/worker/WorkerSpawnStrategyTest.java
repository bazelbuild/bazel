// Copyright 2017 The Bazel Authors. All rights reserved.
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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionMetadata;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.SandboxedSpawnStrategy;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.SpawnStrategy;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.exec.SpawnStrategyRegistry;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import com.google.devtools.build.lib.worker.WorkerProtocol.WorkRequest;
import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import org.mockito.ArgumentCaptor;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for the {@link WorkerSpawnStrategy}. */
@RunWith(JUnit4.class)
public class WorkerSpawnStrategyTest {

  @Rule public TemporaryFolder folder = new TemporaryFolder();
  private final FileSystem fs = FileSystems.getNativeFileSystem();

  @Test
  public void expandArgumentsPreservesEmptyLines() throws Exception {
    File flagfile = folder.newFile("flagfile.txt");

    ImmutableList<String> flags = ImmutableList.of("--hello", "", "--world");

    try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(flagfile.toPath(), UTF_8))) {
      flags.forEach(pw::println);
    }

    Path path = fs.getPath(flagfile.getAbsolutePath());
    WorkRequest.Builder requestBuilder = WorkRequest.newBuilder();
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(PathFragment.create("flagfile.txt"), path),
            ImmutableMap.of(),
            ImmutableMap.of());
    WorkerSpawnRunner.expandArgument(inputs, "@flagfile.txt", requestBuilder);

    assertThat(requestBuilder.getArgumentsList()).containsExactlyElementsIn(flags);
  }

  private static Spawn oxcSpawn() throws Exception {
    Spawn spawn = mock(Spawn.class);
    ActionExecutionMetadata owner = mock(ActionExecutionMetadata.class);
    when(owner.getMnemonic()).thenReturn("OXCTranspile");
    when(spawn.getResourceOwner()).thenReturn(owner);
    when(spawn.getArguments()).thenReturn(ImmutableList.of("tools/transpiler_bin", "--persistent_worker"));
    when(spawn.getEnvironment()).thenReturn(ImmutableMap.of());
    when(spawn.getExecutionInfo()).thenReturn(ImmutableMap.of(
        "supports-darwin-clone-private-worker-bootstrap", "1",
        "supports-darwin-clone-private-inline-multi", "1",
        "supports-workers", "1", "requires-worker-protocol", "proto"));
    when(spawn.getInputFiles()).thenReturn(SpawnInputs.empty());
    when(spawn.getToolFiles()).thenReturn(NestedSetBuilder.emptySet(Order.STABLE_ORDER));
    when(spawn.getOutputFiles()).thenReturn(ImmutableList.of());
    when(spawn.getLocalResources()).thenReturn(ResourceSet.createWithRamCpu(100, 1));
    when(spawn.getPathMapper()).thenReturn(PathMapper.NOOP);
    return spawn;
  }

  @Test
  public void oxcFallbackUsesOnlyMarkedDarwinStaging() throws Exception {
    Spawn spawn = oxcSpawn();
    ActionExecutionContext context = mock(ActionExecutionContext.class);
    SpawnStrategyRegistry registry = mock(SpawnStrategyRegistry.class);
    SpawnStrategy darwin = mock(SpawnStrategy.class);
    when(context.getContext(SpawnStrategyRegistry.class)).thenReturn(registry);
    when(registry.getMarkedDarwinCloneStagingStrategy(eq(spawn), any(Spawn.class), isNull()))
        .thenReturn(darwin);
    when(darwin.canExec(any(Spawn.class), eq(context))).thenReturn(true);
    ClonePrivateCliFallbackException fallback = new ClonePrivateCliFallbackException(
        ImmutableList.of("--input=src/a.ts", "--output=dist/a.js"));

    WorkerSpawnStrategy.execClonePrivateCliFallback(spawn, context, null, fallback);

    ArgumentCaptor<Spawn> staged = ArgumentCaptor.forClass(Spawn.class);
    verify(registry).getMarkedDarwinCloneStagingStrategy(eq(spawn), staged.capture(), isNull());
    assertThat(staged.getValue().getArguments()).containsExactly(
        "tools/transpiler_bin", "--input=src/a.ts", "--output=dist/a.js").inOrder();
    assertThat(staged.getValue().getExecutionInfo().get("requires-darwin-clone-private-staging"))
        .isEqualTo("1");
    assertThat(staged.getValue().getExecutionInfo())
        .doesNotContainKey("supports-darwin-clone-private-inline-multi");
    verify(darwin).exec(staged.getValue(), context);
  }

  @Test
  public void oxcFallbackWithoutStagingStrategyFailsClosed() throws Exception {
    Spawn spawn = oxcSpawn();
    ActionExecutionContext context = mock(ActionExecutionContext.class);
    SpawnStrategyRegistry workerOnly = mock(SpawnStrategyRegistry.class);
    when(context.getContext(SpawnStrategyRegistry.class)).thenReturn(workerOnly);
    ClonePrivateCliFallbackException fallback =
        new ClonePrivateCliFallbackException(ImmutableList.of("--input=src/a.ts"));

    assertThat(assertThrows(ClonePrivateCliFallbackException.class,
        () -> WorkerSpawnStrategy.execClonePrivateCliFallback(spawn, context, null, fallback)))
        .isSameInstanceAs(fallback);
    verify(workerOnly).getMarkedDarwinCloneStagingStrategy(eq(spawn), any(Spawn.class), isNull());
    verify(workerOnly, never()).getStrategies(any(Spawn.class), any());

    SandboxedSpawnStrategy.StopConcurrentSpawns speculative =
        mock(SandboxedSpawnStrategy.StopConcurrentSpawns.class);
    assertThat(assertThrows(ClonePrivateCliFallbackException.class,
        () -> WorkerSpawnStrategy.execClonePrivateCliFallback(spawn, context, speculative,
            fallback))).isSameInstanceAs(fallback);
  }
}
