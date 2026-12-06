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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.Action;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class SkyframeActionExecutorClonePrivateSaltTest {
  private static Action action(ImmutableMap<String, String> executionInfo) {
    Action action = mock(Action.class);
    when(action.getExecutionInfo()).thenReturn(executionInfo);
    return action;
  }

  @Test
  public void presentBootstrapAndStagingMarkersDependOnOption() {
    assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(action(ImmutableMap.of())))
        .isFalse();
    assertThat(
            SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(
                action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "0"))))
        .isTrue();
    assertThat(
            SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(
                action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1"))))
        .isTrue();
    assertThat(
            SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(
                action(ImmutableMap.of("requires-darwin-clone-private-staging", "1"))))
        .isTrue();
    assertThat(
            SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(
                action(ImmutableMap.of("requires-darwin-clone-private-staging", "0"))))
        .isTrue();
  }

  @Test
  public void offOnOffChangesOnlyMarkedActionCacheSalts() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action unmarked = action(ImmutableMap.of());
    Action bootstrap =
        action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1"));
    Action invalidBootstrap =
        action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "0"));
    Action staging = action(ImmutableMap.of("requires-darwin-clone-private-staging", "1"));

    assertThat(off).isNotEqualTo(on);
    assertThat(off).isNotEqualTo(global);
    assertThat(on).isNotEqualTo(global);
    for (String privateSalt : ImmutableList.of(off, on, off)) {
      assertThat(SkyframeActionExecutor.actionExecutionSalt(unmarked, global, privateSalt))
          .isEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalidBootstrap, global, privateSalt))
          .isNotEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalidBootstrap, global, privateSalt))
          .isNotEqualTo(privateSalt);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(bootstrap, global, privateSalt))
          .isEqualTo(privateSalt);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(staging, global, privateSalt))
          .isEqualTo(privateSalt);
    }
    assertThat(SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false))
        .isEqualTo(off);
    assertThat(SkyframeActionExecutor.clonePrivateActionExecutionSalt("other-module-2", true))
        .isNotEqualTo(on);
  }

  @Test
  public void workersOnlyTogglePreservesUnmarkedKeysWithOrWithoutCloneInputs() {
    Action unmarked = action(ImmutableMap.of());
    Action marked = action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1"));
    // SandboxModule contributes a global salt only for clone inputs, not for private workers.
    for (String global : ImmutableList.of("", "darwin-sandbox-clone-inputs-v2")) {
      String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
      String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(unmarked, global, off))
          .isEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(unmarked, global, on))
          .isEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(marked, global, off)).isEqualTo(off);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(marked, global, on)).isEqualTo(on);
      assertThat(off).isNotEqualTo(on);
    }
  }

  @Test
  public void cachedExecutableToggleChangesOnlyMarkedKeys() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action marked = action(ImmutableMap.of("supports-darwin-clone-cached-executable", "1"));
    Action unmarked = action(ImmutableMap.of());
    assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(marked)).isTrue();
    for (String salt : ImmutableList.of(off, on, off)) {
      assertThat(SkyframeActionExecutor.actionExecutionSalt(marked, global, salt)).isEqualTo(salt);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(unmarked, global, salt))
          .isEqualTo(global);
    }
    assertThat(off).isNotEqualTo(on);
    Action malformed = action(ImmutableMap.of("supports-darwin-clone-cached-executable", "true"));
    assertThat(SkyframeActionExecutor.actionExecutionSalt(malformed, global, off))
        .isNotEqualTo(off);
    assertThat(SkyframeActionExecutor.actionExecutionSalt(malformed, global, on))
        .isNotEqualTo(on);
  }

  @Test
  public void cachedRuntimeToggleAndInvalidPathsHaveDistinctKeys() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action valid = action(ImmutableMap.of("supports-darwin-clone-cached-runtime", "node/bin/node"));
    assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(valid)).isTrue();
    assertThat(SkyframeActionExecutor.actionExecutionSalt(valid, global, off)).isEqualTo(off);
    assertThat(SkyframeActionExecutor.actionExecutionSalt(valid, global, on)).isEqualTo(on);
    Action paired = action(ImmutableMap.of(
        "supports-darwin-clone-cached-runtime", "node/bin/node",
        "supports-darwin-clone-cached-executable", "1"));
    assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(paired)).isTrue();
    assertThat(SkyframeActionExecutor.actionExecutionSalt(paired, global, off)).isEqualTo(off);
    assertThat(SkyframeActionExecutor.actionExecutionSalt(paired, global, on)).isEqualTo(on);
    Action invalidPair = action(ImmutableMap.of(
        "supports-darwin-clone-cached-runtime", "../node",
        "supports-darwin-clone-cached-executable", "1"));
    assertThat(SkyframeActionExecutor.actionExecutionSalt(invalidPair, global, off))
        .isNotEqualTo(off);
    Action invalidExecutable = action(ImmutableMap.of(
        "supports-darwin-clone-cached-runtime", "node/bin/node",
        "supports-darwin-clone-cached-executable", "true"));
    assertThat(SkyframeActionExecutor.actionExecutionSalt(invalidExecutable, global, off))
        .isNotEqualTo(off);
    for (String path : ImmutableList.of("", "/bin/node", "../node", "bin/../node",
        "bin//node", "./node")) {
      Action invalid = action(ImmutableMap.of("supports-darwin-clone-cached-runtime", path));
      assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(invalid)).isTrue();
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, off))
          .isNotEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, off))
          .isNotEqualTo(off);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, on))
          .isNotEqualTo(on);
    }
  }

  @Test
  public void auxiliaryOnlyToggleAndInvalidMarkersHaveDistinctKeys() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action valid = action(ImmutableMap.of(
        "supports-darwin-clone-cached-auxiliary", "tools/esbuild",
        "supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH"));
    assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(valid)).isTrue();
    assertThat(SkyframeActionExecutor.actionExecutionSalt(valid, global, off)).isEqualTo(off);
    assertThat(SkyframeActionExecutor.actionExecutionSalt(valid, global, on)).isEqualTo(on);
    assertThat(off).isNotEqualTo(on);
    Action runtimeAndAuxiliary = action(ImmutableMap.of(
        "supports-darwin-clone-cached-runtime", "node/bin/node",
        "supports-darwin-clone-cached-auxiliary", "tools/esbuild",
        "supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH"));
    assertThat(SkyframeActionExecutor.actionExecutionSalt(runtimeAndAuxiliary, global, on))
        .isEqualTo(on);
    Action threeCachedTools = action(ImmutableMap.of(
        "supports-darwin-clone-cached-executable", "1",
        "supports-darwin-clone-cached-runtime", "node/bin/node",
        "supports-darwin-clone-cached-auxiliary", "tools/esbuild",
        "supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH"));
    assertThat(SkyframeActionExecutor.actionExecutionSalt(threeCachedTools, global, on))
        .isNotEqualTo(on);
    for (Action invalid : ImmutableList.of(
        action(ImmutableMap.of("supports-darwin-clone-cached-auxiliary", "../esbuild",
            "supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")),
        action(ImmutableMap.of("supports-darwin-clone-cached-auxiliary", "tools/esbuild")),
        action(ImmutableMap.of("supports-darwin-clone-cached-auxiliary-env", "ESBUILD_BINARY_PATH")),
        action(ImmutableMap.of("supports-darwin-clone-cached-auxiliary", "tools/esbuild",
            "supports-darwin-clone-cached-auxiliary-env", "DYLD_INSERT_LIBRARIES")))) {
      assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(invalid)).isTrue();
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, off))
          .isNotEqualTo(global);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, off))
          .isNotEqualTo(off);
      assertThat(SkyframeActionExecutor.actionExecutionSalt(invalid, global, on))
          .isNotEqualTo(on);
    }
  }

  @Test
  public void malformedStagingValuesHaveDistinctActionCacheSalts() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action valid = action(ImmutableMap.of("requires-darwin-clone-private-staging", "1"));
    ImmutableSet.Builder<String> offSalts = ImmutableSet.builder();
    ImmutableSet.Builder<String> onSalts = ImmutableSet.builder();
    for (String value : ImmutableList.of("true", "0", "")) {
      Action invalid = action(ImmutableMap.of("requires-darwin-clone-private-staging", value));
      assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(invalid)).isTrue();
      String invalidOff = SkyframeActionExecutor.actionExecutionSalt(invalid, global, off);
      String invalidOn = SkyframeActionExecutor.actionExecutionSalt(invalid, global, on);
      assertThat(invalidOff).isNotEqualTo(global);
      assertThat(invalidOff).isNotEqualTo(
          SkyframeActionExecutor.actionExecutionSalt(valid, global, off));
      assertThat(invalidOn).isNotEqualTo(global);
      assertThat(invalidOn).isNotEqualTo(
          SkyframeActionExecutor.actionExecutionSalt(valid, global, on));
      assertThat(invalidOff).isNotEqualTo(invalidOn);
      offSalts.add(invalidOff);
      onSalts.add(invalidOn);
    }
    assertThat(offSalts.build()).hasSize(3);
    assertThat(onSalts.build()).hasSize(3);
  }

  @Test
  public void malformedBootstrapValuesHaveDistinctActionCacheSalts() {
    String global = "other-module";
    String off = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, false);
    String on = SkyframeActionExecutor.clonePrivateActionExecutionSalt(global, true);
    Action valid = action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", "1"));
    ImmutableSet.Builder<String> salts = ImmutableSet.builder();
    for (String value : ImmutableList.of("false", "0", "")) {
      Action invalid = action(ImmutableMap.of("supports-darwin-clone-private-worker-bootstrap", value));
      assertThat(SkyframeActionExecutor.isDarwinClonePrivateWorkerAction(invalid)).isTrue();
      String invalidOff = SkyframeActionExecutor.actionExecutionSalt(invalid, global, off);
      String invalidOn = SkyframeActionExecutor.actionExecutionSalt(invalid, global, on);
      assertThat(invalidOff).isNotEqualTo(global);
      assertThat(invalidOff).isNotEqualTo(
          SkyframeActionExecutor.actionExecutionSalt(valid, global, off));
      assertThat(invalidOff).isNotEqualTo(invalidOn);
      salts.add(invalidOff);
    }
    assertThat(salts.build()).hasSize(3);
  }
}
