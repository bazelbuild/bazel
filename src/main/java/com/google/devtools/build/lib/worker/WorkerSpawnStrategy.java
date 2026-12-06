// Copyright 2015 The Bazel Authors. All rights reserved.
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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.SandboxedSpawnStrategy;
import com.google.devtools.build.lib.actions.SimpleSpawn;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnStrategy;
import com.google.devtools.build.lib.exec.AbstractSpawnStrategy;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.SpawnStrategyRegistry;
import javax.annotation.Nullable;

/**
 * A spawn action context that launches Spawns the first time they are used in a persistent mode and
 * then shards work over all the processes.
 */
public final class WorkerSpawnStrategy extends AbstractSpawnStrategy {

  public WorkerSpawnStrategy(WorkerSpawnRunner spawnRunner, ExecutionOptions executionOptions) {
    super(spawnRunner, executionOptions);
  }

  @Override
  public ImmutableList<SpawnResult> exec(
      Spawn spawn,
      ActionExecutionContext context,
      @Nullable SandboxedSpawnStrategy.StopConcurrentSpawns stopConcurrentSpawns)
      throws ExecException, InterruptedException {
    try {
      return super.exec(spawn, context, stopConcurrentSpawns);
    } catch (ClonePrivateCliFallbackException fallback) {
      return execClonePrivateCliFallback(spawn, context, stopConcurrentSpawns, fallback);
    }
  }

  static ImmutableList<SpawnResult> execClonePrivateCliFallback(
      Spawn spawn,
      ActionExecutionContext context,
      @Nullable SandboxedSpawnStrategy.StopConcurrentSpawns stopConcurrentSpawns,
      ClonePrivateCliFallbackException fallback)
      throws ExecException, InterruptedException {
    if (stopConcurrentSpawns != null || spawn.getArguments().isEmpty()) {
      throw fallback;
    }
    ImmutableMap.Builder<String, String> executionInfo = ImmutableMap.builder();
    spawn.getExecutionInfo().forEach((key, value) -> {
      if (!key.equals("supports-darwin-clone-private-worker-bootstrap")
          && !key.equals("supports-darwin-clone-private-inline-multi")
          && !key.equals("supports-workers")
          && !key.equals("supports-multiplex-workers")
          && !key.equals("requires-worker-protocol")
          && !key.equals("no-remote")
          && !key.equals("requires-darwin-clone-private-staging")) {
        executionInfo.put(key, value);
      }
    });
    executionInfo.put("requires-darwin-clone-private-staging", "1");
    executionInfo.put("no-remote", "1");
    Spawn cliSpawn = new SimpleSpawn(
        spawn.getResourceOwner(),
        ImmutableList.<String>builder()
            .add(spawn.getArguments().get(0))
            .addAll(fallback.cliArguments())
            .build(),
        spawn.getEnvironment(),
        executionInfo.buildOrThrow(),
        spawn.getInputFiles(),
        spawn.getToolFiles(),
        spawn.getOutputFiles(),
        /* mandatoryOutputs= */ null,
        spawn.getLocalResources(),
        spawn.getPathMapper());
    SpawnStrategyRegistry registry = context.getContext(SpawnStrategyRegistry.class);
    SpawnStrategy darwin = registry == null ? null
        : registry.getMarkedDarwinCloneStagingStrategy(
            spawn, cliSpawn, context.getEventHandler());
    if (darwin == null || !darwin.canExec(cliSpawn, context)) {
      throw fallback;
    }
    return darwin.exec(cliSpawn, context);
  }

  @Override
  public String toString() {
    return "worker";
  }
}
