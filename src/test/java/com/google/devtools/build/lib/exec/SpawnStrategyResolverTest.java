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
package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ObjectArrays;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnStrategy;
import com.google.devtools.build.lib.actions.Spawns;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.server.FailureDetails.Spawn.Code;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.util.function.Predicate;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link SpawnStrategyResolver}. */
@RunWith(JUnit4.class)
public final class SpawnStrategyResolverTest {

  private static final PathMapper PATH_MAPPER =
      new PathMapper() {
        @Override
        public PathFragment map(PathFragment execPath) {
          return PathFragment.create("mapped").getRelative(execPath);
        }
      };

  private static final String RUN_UNMAPPED_ADVICE =
      "To run the spawn without path mapping, pass"
          + " --modify_execution_info=Mnemonic=-supports-path-mapping and allow the local"
          + " strategy.";

  // These accept the same spawns as the strategies of the same name.
  private final SpawnStrategy local =
      createStrategy("local", spawn -> !Spawns.usesPathMapping(spawn));
  private final SpawnStrategy sandboxed = createStrategy("sandboxed", Spawns::mayBeSandboxed);
  private final SpawnStrategy worker = createStrategy("worker", Spawns::supportsWorkers);
  private final SpawnStrategy remote = createStrategy("remote", Spawns::mayBeExecutedRemotely);

  @Test
  public void pathMappedSpawn_skipsLocal() throws Exception {
    Spawn spawn = createSpawnBuilder().setPathMapper(PATH_MAPPER).build();

    assertThat(new SpawnStrategyResolver().resolve(spawn, createContext(local, sandboxed)))
        .containsExactly(sandboxed);
  }

  @Test
  public void pathMappedSpawn_onlyLocal_errorNamesStrategyAndPathMappingFlags() throws Exception {
    Spawn spawn = createSpawnBuilder().setPathMapper(PATH_MAPPER).build();

    UserExecException e = assertNoUsableStrategy(spawn, local);

    assertThat(e)
        .hasMessageThat()
        .contains(
            "Mnemonic spawn, which requires sandboxing due to path mapping, cannot be executed"
                + " with any of the available strategies: [local].");
    assertThat(e)
        .hasMessageThat()
        .contains(
            "Path mapping is enabled by --experimental_output_paths=strip and needs a strategy of"
                + " one of these kinds: sandboxed, remote. If one of them is available, allow it"
                + " with --spawn_strategy");
    assertThat(e).hasMessageThat().contains(RUN_UNMAPPED_ADVICE);
    // These can be the default strategies, so the flags needn't be at fault.
    assertThat(e).hasMessageThat().doesNotContain("too strict");
  }

  @Test
  public void pathMappedNoSandboxSpawn_errorDoesNotSuggestSandboxedStrategy() throws Exception {
    Spawn spawn =
        createSpawnBuilder()
            .withExecutionInfo("no-sandbox", "")
            .withExecutionInfo("supports-workers", "1")
            .setPathMapper(PATH_MAPPER)
            .build();

    UserExecException e = assertNoUsableStrategy(spawn, sandboxed, local);

    assertThat(e).hasMessageThat().contains("strategies: [sandboxed, local].");
    assertThat(e)
        .hasMessageThat()
        .contains("needs a strategy of one of these kinds: worker, remote. If");
    assertThat(e).hasMessageThat().contains(RUN_UNMAPPED_ADVICE);
    assertThat(e).hasMessageThat().doesNotContain("too strict");
  }

  @Test
  public void pathMappedSpawn_supportsNoStrategyWithMapping_errorOnlySuggestsUnmapped()
      throws Exception {
    Spawn spawn =
        createSpawnBuilder()
            .withExecutionInfo("no-sandbox", "")
            .withExecutionInfo("no-remote-exec", "")
            .setPathMapper(PATH_MAPPER)
            .build();

    UserExecException e = assertNoUsableStrategy(spawn, remote, worker, sandboxed, local);

    assertThat(e)
        .hasMessageThat()
        .contains(
            "but the spawn's execution requirements rule out every strategy that supports it.");
    assertThat(e).hasMessageThat().doesNotContain("--spawn_strategy");
    assertThat(e).hasMessageThat().contains(RUN_UNMAPPED_ADVICE);
  }

  @Test
  public void pathMappedNoSandboxSpawn_onlySandboxed_errorNamesLocalStrategy() throws Exception {
    assertNeedsLocalStrategyWithoutPathMapping(
        createSpawnBuilder().withExecutionInfo("no-sandbox", ""), sandboxed);
  }

  @Test
  public void pathMappedSpawnWithoutWorkerSupport_onlyWorker_errorNamesLocalStrategy()
      throws Exception {
    assertNeedsLocalStrategyWithoutPathMapping(createSpawnBuilder(), worker);
  }

  @Test
  public void pathMappedNoRemoteSpawn_onlyRemote_errorNamesLocalStrategy() throws Exception {
    assertNeedsLocalStrategyWithoutPathMapping(
        createSpawnBuilder().withExecutionInfo("no-remote", ""), remote);
  }

  @Test
  public void pathMappedSpawn_noAvailableStrategies_errorNamesLocalStrategy() throws Exception {
    assertNeedsLocalStrategyWithoutPathMapping(createSpawnBuilder());
  }

  @Test
  public void unmappedSpawn_errorDoesNotNamePathMappingFlag() throws Exception {
    Spawn spawn = createSpawnBuilder().withExecutionInfo("no-sandbox", "").build();

    UserExecException e = assertNoUsableStrategy(spawn, sandboxed);

    assertThat(e)
        .hasMessageThat()
        .contains(
            "Mnemonic spawn cannot be executed with any of the available strategies: [sandboxed]."
                + " Your --spawn_strategy, --genrule_strategy, --strategy and/or"
                + " --allowed_strategies_by_exec_platform flags are probably too strict. Visit ");
    assertThat(e).hasMessageThat().doesNotContain("--experimental_output_paths");
  }

  private static UserExecException assertNoUsableStrategy(Spawn spawn, SpawnStrategy... strategies)
      throws Exception {
    ActionExecutionContext context = createContext(strategies);
    UserExecException e =
        assertThrows(
            UserExecException.class, () -> new SpawnStrategyResolver().resolve(spawn, context));
    assertThat(e.getFailureDetail().getSpawn().getCode()).isEqualTo(Code.NO_USABLE_STRATEGY_FOUND);
    return e;
  }

  /**
   * Checks that the given strategies can't run the spawn without path mapping either, that the
   * local strategy can, and that the error for the path mapped spawn says to allow it.
   */
  private void assertNeedsLocalStrategyWithoutPathMapping(
      SpawnBuilder spawnBuilder, SpawnStrategy... strategies) throws Exception {
    Spawn unmappedSpawn = spawnBuilder.build();
    assertNoUsableStrategy(unmappedSpawn, strategies);
    assertThat(
            new SpawnStrategyResolver()
                .resolve(unmappedSpawn, createContext(ObjectArrays.concat(strategies, local))))
        .containsExactly(local);

    UserExecException e =
        assertNoUsableStrategy(spawnBuilder.setPathMapper(PATH_MAPPER).build(), strategies);
    assertThat(e).hasMessageThat().contains(RUN_UNMAPPED_ADVICE);
  }

  private static SpawnBuilder createSpawnBuilder() {
    // The registry rejects spawns without an execution platform.
    return new SpawnBuilder()
        .withExecutionInfo("supports-path-mapping", "")
        .withPlatform(PlatformInfo.EMPTY_PLATFORM_INFO);
  }

  /** Returns a context in which only the given strategies are available, in this order. */
  private static ActionExecutionContext createContext(SpawnStrategy... strategies)
      throws Exception {
    SpawnStrategyRegistry.Builder builder = SpawnStrategyRegistry.builder();
    // Strategies registered later come first.
    for (SpawnStrategy strategy : ImmutableList.copyOf(strategies).reverse()) {
      builder.registerStrategy(strategy, strategy.toString());
    }
    SpawnStrategyRegistry registry = builder.build();
    ActionExecutionContext context = mock(ActionExecutionContext.class);
    when(context.getContext(SpawnStrategyRegistry.class)).thenReturn(registry);
    return context;
  }

  private static SpawnStrategy createStrategy(String name, Predicate<Spawn> canExec) {
    SpawnStrategy strategy = mock(SpawnStrategy.class, name);
    when(strategy.canExec(any(), any()))
        .thenAnswer(invocation -> canExec.test(invocation.getArgument(0)));
    return strategy;
  }
}
