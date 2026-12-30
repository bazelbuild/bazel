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

package com.google.devtools.build.lib.buildtool;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.eventbus.AllowConcurrentEvents;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.ActionExecutedEvent;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@code --keep_going_max_action_failures}. */
@RunWith(TestParameterInjector.class)
public class ActionFailureLimitTest extends BuildIntegrationTestCase {
  @TestParameter private boolean skymeld;

  private final Set<String> failedActions = ConcurrentHashMap.newKeySet();

  @Before
  public void setUp() throws Exception {
    addOptions(
        "--keep_going",
        "--experimental_merged_skyframe_analysis_execution=" + skymeld,
        // Makes the order of failures predictable enough to assert on what isn't run.
        "--jobs=1");
    runtimeWrapper.registerSubscriber(
        new Object() {
          @Subscribe
          @AllowConcurrentEvents
          @SuppressWarnings("unused")
          public void actionExecuted(ActionExecutedEvent event) {
            if (event.getException() != null) {
              failedActions.add(event.getAction().getOwner().getLabel().getName());
            }
          }
        });
    write(
        "foo/BUILD",
        """
        [genrule(
            name = "fail%d" % i,
            outs = ["fail%d.out" % i],
            cmd = "echo output of %d >&2; exit 1" % i,
        ) for i in range(5)]

        [genrule(
            name = "dependent%d" % i,
            srcs = ["fail0"],
            outs = ["dependent%d.out" % i],
            cmd = "touch $@",
        ) for i in range(5)]

        genrule(
            name = "missing",
            outs = ["missing.out"],
            cmd = "true",
        )

        genrule(
            name = "good",
            outs = ["good.out"],
            cmd = "touch $@",
        )
        """);
  }

  private BuildFailedException buildFails(String... targets) {
    failedActions.clear();
    events.clear();
    return assertThrows(BuildFailedException.class, () -> buildTarget(targets));
  }

  private static final String[] ALL_FAILING = {
    "//foo:fail0", "//foo:fail1", "//foo:fail2", "//foo:fail3", "//foo:fail4"
  };

  @Test
  public void belowLimit_buildsEverything() throws Exception {
    addOptions("--keep_going_max_action_failures=6");

    buildFails(ALL_FAILING);

    assertThat(failedActions).hasSize(5);
    events.assertDoesNotContainEvent("Stopping:");
    assertThat(getResult().getStopOnFailure()).isFalse();
  }

  @Test
  public void noLimit_buildsEverything() throws Exception {
    buildFails(ALL_FAILING);

    assertThat(failedActions).hasSize(5);
    events.assertDoesNotContainEvent("Stopping:");
    assertThat(getResult().getStopOnFailure()).isFalse();
  }

  @Test
  public void atLimit_stops() throws Exception {
    addOptions("--keep_going_max_action_failures=2");

    BuildFailedException e = buildFails(ALL_FAILING);

    assertThat(failedActions).hasSize(2);
    events.assertContainsError(
        "Stopping: 2 actions failed (--keep_going_max_action_failures=2). Results are"
            + " incomplete.");
    // The output of the failure that reached the limit must not be suppressed.
    for (String failed : failedActions) {
      events.assertContainsError("Executing genrule //foo:" + failed + " failed");
    }
    assertThat(e.isCatastrophic()).isFalse();
    assertThat(e.getDetailedExitCode().getExitCode()).isEqualTo(ExitCode.BUILD_FAILURE);
    assertThat(getResult().wasCatastrophe()).isFalse();
    assertThat(getResult().getStopOnFailure()).isTrue();
  }

  @Test
  public void failedDependency_countsOnce() throws Exception {
    addOptions("--keep_going_max_action_failures=2");

    buildFails(
        "//foo:dependent0",
        "//foo:dependent1",
        "//foo:dependent2",
        "//foo:dependent3",
        "//foo:dependent4",
        "//foo:good");

    assertThat(failedActions).containsExactly("fail0");
    events.assertDoesNotContainEvent("Stopping:");
    assertThat(getResult().getStopOnFailure()).isFalse();
  }

  @Test
  public void missingOutput_counts() throws Exception {
    addOptions("--keep_going_max_action_failures=1");

    buildFails("//foo:missing");

    assertThat(failedActions).containsExactly("missing");
    events.assertContainsError("Stopping: 1 action failed");
  }

  @Test
  public void withoutKeepGoing_isIgnored() throws Exception {
    addOptions("--nokeep_going", "--keep_going_max_action_failures=2");

    buildFails(ALL_FAILING);

    assertThat(failedActions).hasSize(1);
    events.assertDoesNotContainEvent("Stopping:");
  }

  @Test
  public void secondBuild_startsFromZeroAndRerunsFailures() throws Exception {
    addOptions("--keep_going_max_action_failures=2");

    buildFails(ALL_FAILING);
    assertThat(failedActions).hasSize(2);
    buildFails(ALL_FAILING);
    assertThat(failedActions).hasSize(2);
    events.assertContainsError("Stopping: 2 actions failed");

    addOptions("--keep_going_max_action_failures=0");
    buildFails(ALL_FAILING);
    assertThat(failedActions).hasSize(5);
  }

  @Test
  public void successfulBuild_isUnaffected() throws Exception {
    addOptions("--keep_going_max_action_failures=1");

    buildTarget("//foo:good");

    assertThat(getResult().getSuccess()).isTrue();
    assertThat(getResult().getStopOnFailure()).isFalse();
  }
}
