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

package com.google.devtools.build.lib.exec;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.atLeastOnce;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Iterables;
import com.google.common.collect.MoreCollectors;
import com.google.devtools.build.lib.actions.AbstractAction;
import com.google.devtools.build.lib.actions.ActionContext;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionInputPrefetcher;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.DiscoveredModulesPruner;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.OutputMetadataStore;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.SpawnResult.Status;
import com.google.devtools.build.lib.actions.SpawnStrategy;
import com.google.devtools.build.lib.actions.ThreadStateReceiver;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.test.TestActionContext;
import com.google.devtools.build.lib.analysis.test.TestActionContext.AttemptGroup;
import com.google.devtools.build.lib.analysis.test.TestActionContext.ProcessedAttemptResult;
import com.google.devtools.build.lib.analysis.test.TestActionContext.TestRunnerSpawn;
import com.google.devtools.build.lib.analysis.test.TestAttempt;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions.CancelConcurrentTests;
import com.google.devtools.build.lib.analysis.test.TestProvider;
import com.google.devtools.build.lib.analysis.test.TestResult;
import com.google.devtools.build.lib.analysis.test.TestRunnerAction;
import com.google.devtools.build.lib.analysis.test.TestStrategy;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.TestResult.ExecutionInfo;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.TestStatus;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.exec.StandaloneTestStrategy.StandaloneProcessedAttemptResult;
import com.google.devtools.build.lib.exec.util.FakeActionInputFileCache;
import com.google.devtools.build.lib.exec.util.TestExecutorBuilder;
import com.google.devtools.build.lib.runtime.TestSummaryOptions;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Spawn.Code;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.view.test.TestStatus.BlazeTestStatus;
import com.google.devtools.build.lib.view.test.TestStatus.TestResultData;
import com.google.devtools.common.options.Options;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.mockito.Mock;
import org.mockito.junit.MockitoJUnit;
import org.mockito.junit.MockitoRule;

/** Unit tests for {@link StandaloneTestStrategy}. */
@RunWith(TestParameterInjector.class)
public final class StandaloneTestStrategyTest extends BuildViewTestCase {
  private static final FailureDetail NON_ZERO_EXIT_DETAILS =
      FailureDetail.newBuilder()
          .setSpawn(FailureDetails.Spawn.newBuilder().setCode(Code.NON_ZERO_EXIT))
          .build();
  private static final SpawnResult FAILED_TEST_SPAWN =
      new SpawnResult.Builder()
          .setStatus(Status.NON_ZERO_EXIT)
          .setExitCode(1)
          .setFailureDetail(NON_ZERO_EXIT_DETAILS)
          .setRunnerName("test")
          .build();
  private static final SpawnResult PASSED_TEST_SPAWN =
      new SpawnResult.Builder().setStatus(Status.SUCCESS).setRunnerName("test").build();

  private static class TestedStandaloneTestStrategy extends StandaloneTestStrategy {
    TestResult postedResult = null;

    TestedStandaloneTestStrategy(
        ExecutionOptions executionOptions, TestSummaryOptions testSummaryOptions, Path tmpDirRoot) {
      super(executionOptions, testSummaryOptions, tmpDirRoot);
    }

    @Override
    protected void postTestResult(
        ActionExecutionContext actionExecutionContext, TestResult result) {
      postedResult = result;
    }
  }

  private static ActionContext.ActionContextRegistry toContextRegistry(
      SpawnStrategy spawnStrategy, FileSystem fileSystem, BlazeDirectories directories) {
    try {
      return new TestExecutorBuilder(fileSystem, directories)
          .addStrategy(spawnStrategy, "mock")
          .setDefaultStrategies("mock")
          .build();
    } catch (AbruptExitException e) {
      throw new AssertionError(e);
    }
  }

  private class FakeActionExecutionContext extends ActionExecutionContext {
    private final ActionContext.ActionContextRegistry actionContextRegistry;

    FakeActionExecutionContext(
        FileOutErr fileOutErr,
        InputMetadataProvider inputMetadataProvider,
        SpawnStrategy spawnStrategy) {
      this(
          fileOutErr,
          toContextRegistry(spawnStrategy, fileSystem, directories),
          inputMetadataProvider,
          org.mockito.Mockito.mock(OutputMetadataStore.class));
    }

    FakeActionExecutionContext(
        FileOutErr fileOutErr,
        ActionContext.ActionContextRegistry actionContextRegistry,
        InputMetadataProvider inputMetadataProvider,
        OutputMetadataStore outputMetadataStore) {
      super(
          /* executor= */ null,
          inputMetadataProvider,
          ActionInputPrefetcher.NONE,
          new ActionKeyContext(),
          /* outputMetadataStore= */ outputMetadataStore,
          /* rewindingEnabled= */ false,
          LostInputsCheck.NONE,
          fileOutErr,
          /* eventHandler= */ null,
          /* clientEnv= */ ImmutableMap.of("PATH", "/usr/bin:/bin"),
          /* actionFileSystem= */ null,
          DiscoveredModulesPruner.DEFAULT,
          SyscallCache.NO_CACHE,
          ThreadStateReceiver.NULL_INSTANCE);
      this.actionContextRegistry = actionContextRegistry;
    }

    @Override
    public Clock getClock() {
      return BlazeClock.instance();
    }

    @Override
    @Nullable
    public <T extends ActionContext> T getContext(Class<T> type) {
      return actionContextRegistry.getContext(type);
    }

    @Override
    public ExtendedEventHandler getEventHandler() {
      return storedEvents;
    }

    @Override
    public Path getExecRoot() {
      return StandaloneTestStrategyTest.this.getExecRoot();
    }

    @Override
    public ActionExecutionContext withOutputsAsInputs(Iterable<Artifact> outputs) {
      return this;
    }

    @Override
    public ActionExecutionContext withFileOutErr(FileOutErr fileOutErr) {
      return new FakeActionExecutionContext(
          fileOutErr, actionContextRegistry, getInputMetadataProvider(), getOutputMetadataStore());
    }
  }

  @Rule public final MockitoRule mocks = MockitoJUnit.rule();

  @Mock private SpawnStrategy spawnStrategy;

  private final StoredEventHandler storedEvents = new StoredEventHandler();

  @Before
  public void setUp() throws Exception {
    when(spawnStrategy.canExec(any(), any())).thenReturn(true);
  }

  private static FileOutErr createTempOutErr(Path tmpDirRoot) {
    Path outPath = tmpDirRoot.getRelative("test-out.txt");
    Path errPath = tmpDirRoot.getRelative("test-err.txt");
    return new FileOutErr(outPath, errPath);
  }

  private TestRunnerAction getTestAction(String target) throws Exception {
    ConfiguredTarget configuredTarget = getConfiguredTarget(target);
    ImmutableList<Artifact.DerivedArtifact> testStatusArtifacts =
        configuredTarget.getProvider(TestProvider.class).getTestParams().getTestStatusArtifacts();
    Artifact testStatusArtifact = Iterables.getOnlyElement(testStatusArtifacts);
    TestRunnerAction action = (TestRunnerAction) getGeneratingAction(testStatusArtifact);
    action.getTestLog().getPath().getParentDirectory().createDirectoryAndParents();
    return action;
  }

  private ImmutableList<TestRunnerAction> getTestActions(String target) throws Exception {
    ConfiguredTarget configuredTarget = getConfiguredTarget(target);
    ImmutableList<Artifact.DerivedArtifact> testStatusArtifacts =
        configuredTarget.getProvider(TestProvider.class).getTestParams().getTestStatusArtifacts();
    return testStatusArtifacts.stream()
        .map(
            (a) -> {
              TestRunnerAction action = (TestRunnerAction) getGeneratingAction(a);
              try {
                action.getTestLog().getPath().getParentDirectory().createDirectoryAndParents();
              } catch (IOException e) {
                throw new IllegalStateException(e);
              }
              return action;
            })
        .collect(toImmutableList());
  }

  private static ImmutableList<SpawnResult> execute(
      TestRunnerAction testRunnerAction,
      ActionExecutionContext actionExecutionContext,
      TestActionContext testActionContext)
      throws ActionExecutionException, InterruptedException {
    return testRunnerAction.execute(actionExecutionContext, testActionContext).spawnResults();
  }

  @Test
  public void testCreateTmpDirForTest() throws Exception {
    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    String tmpDirName = TestStrategy.getTmpDirName(testRunnerAction, PathMapper.NOOP);
    // Make sure the length of tmpDirName doesn't change unexpectedy: it cannot be too long
    // because Windows and macOS have limitations on file path length.
    // Note: It's OK to update 32 to a smaller number if tmpDirName gets shorter.
    assertThat(tmpDirName.length()).isEqualTo(32);
  }

  @Test
  public void testRunTestOnce() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = TestSummaryOptions.DEFAULTS;
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    SpawnResult expectedSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.SUCCESS)
            .setWallTimeInMs(10)
            .setRunnerName("test")
            .build();
    when(spawnStrategy.exec(any(), any())).thenReturn(ImmutableList.of(expectedSpawnResult));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    assertThat(spawnResults).contains(expectedSpawnResult);
    TestResult result = standaloneTestStrategy.postedResult;
    assertThat(result).isNotNull();
    assertThat(result.isCached()).isFalse();
    assertThat(result.getTestAction()).isSameInstanceAs(testRunnerAction);
    assertThat(result.getData().getTestPassed()).isTrue();
    assertThat(result.getData().getExitCode()).isEqualTo(0);
    assertThat(result.getData().getRemotelyCached()).isFalse();
    assertThat(result.getData().getIsRemoteStrategy()).isFalse();
    assertThat(result.getData().getRunDurationMillis()).isEqualTo(10);
    assertThat(result.getData().getTestTimesList()).containsExactly(10L);
    TestAttempt attempt =
        storedEvents.getPosts().stream()
            .filter(TestAttempt.class::isInstance)
            .map(TestAttempt.class::cast)
            .collect(MoreCollectors.onlyElement());
    assertThat(attempt.getExecutionInfo().getStrategy()).isEqualTo("test");
    assertThat(attempt.getExecutionInfo().getHostname()).isEqualTo("");
  }

  @Test
  public void testRunFlakyTest() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);

    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
            flaky = True,
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    SpawnResult failSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.NON_ZERO_EXIT)
            .setExitCode(1)
            .setFailureDetail(NON_ZERO_EXIT_DETAILS)
            .setWallTimeInMs(10)
            .setRunnerName("test")
            .build();
    SpawnResult passSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.SUCCESS)
            .setWallTimeInMs(15)
            .setRunnerName("test")
            .build();
    when(spawnStrategy.exec(any(), any()))
        .thenThrow(new SpawnExecException("test failed", failSpawnResult, false))
        // XML generation
        .thenReturn(ImmutableList.of(passSpawnResult))
        .thenReturn(ImmutableList.of(passSpawnResult))
        // XML generation
        .thenReturn(ImmutableList.of(passSpawnResult));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    assertThat(spawnResults)
        .containsExactly(failSpawnResult, passSpawnResult, passSpawnResult, passSpawnResult)
        .inOrder();

    TestResult result = standaloneTestStrategy.postedResult;
    assertThat(result).isNotNull();
    assertThat(result.isCached()).isFalse();
    assertThat(result.getTestAction()).isSameInstanceAs(testRunnerAction);
    assertThat(result.getData().getStatus()).isEqualTo(BlazeTestStatus.FLAKY);
    assertThat(result.getData().getTestPassed()).isTrue();
    assertThat(result.getData().getExitCode()).isEqualTo(0);
    assertThat(result.getData().getRemotelyCached()).isFalse();
    assertThat(result.getData().getIsRemoteStrategy()).isFalse();
    assertThat(result.getData().getRunDurationMillis()).isEqualTo(15L);
    assertThat(result.getData().getTestTimesList()).containsExactly(10L, 15L);
    ImmutableList<TestAttempt> attempts =
        storedEvents.getPosts().stream()
            .filter(TestAttempt.class::isInstance)
            .map(TestAttempt.class::cast)
            .collect(ImmutableList.toImmutableList());
    assertThat(attempts).hasSize(2);
    TestAttempt failedAttempt = attempts.get(0);
    assertThat(failedAttempt.getExecutionInfo().getStrategy()).isEqualTo("test");
    assertThat(failedAttempt.getExecutionInfo().getHostname()).isEqualTo("");
    assertThat(failedAttempt.getStatus()).isEqualTo(TestStatus.FAILED);
    assertThat(failedAttempt.getExecutionInfo().getExitCode()).isEqualTo(1);
    assertThat(failedAttempt.getExecutionInfo().getCachedRemotely()).isFalse();
    TestAttempt okAttempt = attempts.get(1);
    assertThat(okAttempt.getStatus()).isEqualTo(TestStatus.PASSED);
    assertThat(okAttempt.getExecutionInfo().getExitCode()).isEqualTo(0);
    assertThat(okAttempt.getExecutionInfo().getStrategy()).isEqualTo("test");
    assertThat(okAttempt.getExecutionInfo().getHostname()).isEqualTo("");
  }

  @Test
  public void testRunTestRemotely() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = TestSummaryOptions.DEFAULTS;
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    SpawnResult expectedSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.SUCCESS)
            .setWallTimeInMs(10)
            .setRunnerName("remote")
            .setExecutorHostname("a-remote-host")
            .build();
    when(spawnStrategy.exec(any(), any())).thenReturn(ImmutableList.of(expectedSpawnResult));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    assertThat(spawnResults).contains(expectedSpawnResult);

    TestResult result = standaloneTestStrategy.postedResult;
    assertThat(result).isNotNull();
    assertThat(result.isCached()).isFalse();
    assertThat(result.getTestAction()).isSameInstanceAs(testRunnerAction);
    assertThat(result.getData().getTestPassed()).isTrue();
    assertThat(result.getData().getExitCode()).isEqualTo(0);
    assertThat(result.getData().getRemotelyCached()).isFalse();
    assertThat(result.getData().getIsRemoteStrategy()).isTrue();
    assertThat(result.getData().getRunDurationMillis()).isEqualTo(10);
    assertThat(result.getData().getTestTimesList()).containsExactly(10L);
    TestAttempt attempt =
        storedEvents.getPosts().stream()
            .filter(TestAttempt.class::isInstance)
            .map(TestAttempt.class::cast)
            .collect(MoreCollectors.onlyElement());
    assertThat(attempt.getStatus()).isEqualTo(TestStatus.PASSED);
    assertThat(attempt.getExecutionInfo().getExitCode()).isEqualTo(0);
    assertThat(attempt.getExecutionInfo().getStrategy()).isEqualTo("remote");
    assertThat(attempt.getExecutionInfo().getHostname()).isEqualTo("a-remote-host");
  }

  @Test
  public void testRunRemotelyCachedTest() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = TestSummaryOptions.DEFAULTS;
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    SpawnResult expectedSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.SUCCESS)
            .setCacheHit(true)
            .setWallTimeInMs(10)
            .setRunnerName("remote cache")
            .build();
    when(spawnStrategy.exec(any(), any())).thenReturn(ImmutableList.of(expectedSpawnResult));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    // check that the rigged SpawnResult was returned
    assertThat(spawnResults).contains(expectedSpawnResult);

    TestResult result = standaloneTestStrategy.postedResult;
    assertThat(result).isNotNull();
    assertThat(result.isCached()).isFalse();
    assertThat(result.getTestAction()).isSameInstanceAs(testRunnerAction);
    assertThat(result.getData().getTestPassed()).isTrue();
    assertThat(result.getData().getExitCode()).isEqualTo(0);
    assertThat(result.getData().getRemotelyCached()).isTrue();
    assertThat(result.getData().getIsRemoteStrategy()).isFalse();
    assertThat(result.getData().getRunDurationMillis()).isEqualTo(10);
    assertThat(result.getData().getTestTimesList()).containsExactly(10L);
    TestAttempt attempt =
        storedEvents.getPosts().stream()
            .filter(TestAttempt.class::isInstance)
            .map(TestAttempt.class::cast)
            .collect(MoreCollectors.onlyElement());
    assertThat(attempt.getExecutionInfo().getStrategy()).isEqualTo("remote cache");
    assertThat(attempt.getExecutionInfo().getHostname()).isEqualTo("");
  }

  @Test
  public void testThatTestLogAndOutputAreReturned() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    executionOptions.setTestOutput(ExecutionOptions.TestOutputFormat.ERRORS);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/failing_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "failing_test",
            size = "small",
            srcs = ["failing_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:failing_test");

    SpawnResult expectedSpawnResult = FAILED_TEST_SPAWN;
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(
            (invocation) -> {
              Spawn spawn = invocation.getArgument(0);
              if (spawn.getOutputFiles().size() != 1) {
                ActionExecutionContext context = invocation.getArgument(1);
                FileOutErr outErr = context.getFileOutErr();
                try (OutputStream stream = outErr.getOutputStream()) {
                  stream.write("This will not appear in the test output: bla\n".getBytes(UTF_8));
                  stream.write((TestLogHelper.HEADER_DELIMITER + "\n").getBytes(UTF_8));
                  stream.write("This will appear in the test output: foo\n".getBytes(UTF_8));
                }
                throw new SpawnExecException(
                    "Failure!!",
                    expectedSpawnResult,
                    /* forciblyRunRemotely= */ false,
                    /* catastrophe= */ false);
              } else {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              }
            });

    FileOutErr outErr = createTempOutErr(tmpDirRoot);
    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(outErr, inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    // check that the rigged SpawnResult was returned
    assertThat(spawnResults).contains(expectedSpawnResult);
    // check that the test log contains all the output
    String logData = FileSystemUtils.readContent(testRunnerAction.getTestLog().getPath(), UTF_8);
    assertThat(logData).contains("bla");
    assertThat(logData).contains(TestLogHelper.HEADER_DELIMITER);
    assertThat(logData).contains("foo");
    // check that the test stdout contains all the expected output
    outErr.close(); // Create the output files.

    String outData = FileSystemUtils.readContent(outErr.getOutputPath(), UTF_8);
    assertThat(outData).contains("==================== Test output for //standalone:failing_test:");
    assertThat(outData).doesNotContain("bla");
    assertThat(outData).doesNotContain(TestLogHelper.HEADER_DELIMITER);
    assertThat(outData).contains("foo");
    assertThat(outData)
        .contains(
            "================================================================================");
    assertThat(outErr.getErrorPath().exists()).isFalse();
  }

  @Test
  public void testThatTestLogAndOutputAreReturnedWithSplitXmlGeneration() throws Exception {
    useConfiguration("--incompatible_separate_test_spawn_mnemonics");
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    executionOptions.setTestOutput(ExecutionOptions.TestOutputFormat.ERRORS);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/failing_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "failing_test",
            size = "small",
            srcs = ["failing_test.sh"],
            tags = ["local"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:failing_test");

    SpawnResult testSpawnResult = FAILED_TEST_SPAWN;
    SpawnResult xmlGeneratorSpawnResult = PASSED_TEST_SPAWN;
    List<FileOutErr> called = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(invocation -> {
          Spawn spawn = invocation.getArgument(0);
          // Test that both spawns have the local tag attached as a execution info
          assertThat(spawn.getExecutionInfo()).containsKey("local");
          ActionExecutionContext context = invocation.getArgument(1);
          FileOutErr outErr = context.getFileOutErr();
          called.add(outErr);
          if (spawn.getOutputFiles().size() != 1) {
            assertThat(spawn.getMnemonic()).isEqualTo(TestRunnerAction.MNEMONIC);
            try (OutputStream stream = outErr.getOutputStream()) {
              stream.write("This will not appear in the test output: bla\n".getBytes(UTF_8));
              stream.write((TestLogHelper.HEADER_DELIMITER + "\n").getBytes(UTF_8));
              stream.write("This will appear in the test output: foo\n".getBytes(UTF_8));
            }
            throw new SpawnExecException(
                "Failure!!",
                testSpawnResult,
                /* forciblyRunRemotely= */ false,
                /* catastrophe= */ false);
          } else {
            String testName = "standalone/failing_test";
            assertThat(spawn.getEnvironment()).containsEntry("TEST_BINARY", testName);
            assertThat(spawn.getMnemonic())
                .isEqualTo(TestRunnerAction.TEST_XML_GENERATION_MNEMONIC);
            return ImmutableList.of(xmlGeneratorSpawnResult);
          }
        });

    FileOutErr outErr = createTempOutErr(tmpDirRoot);
    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(outErr, inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    // check that the rigged SpawnResult was returned
    assertThat(spawnResults).containsExactly(testSpawnResult, xmlGeneratorSpawnResult);
    // check that the test log contains all the output
    String logData = FileSystemUtils.readContent(testRunnerAction.getTestLog().getPath(), UTF_8);
    assertThat(logData).contains("bla");
    assertThat(logData).contains(TestLogHelper.HEADER_DELIMITER);
    assertThat(logData).contains("foo");
    // check that the test stdout contains all the expected output
    outErr.close(); // Create the output files.
    String outData = FileSystemUtils.readContent(outErr.getOutputPath(), UTF_8);
    assertThat(outData).contains("==================== Test output for //standalone:failing_test:");
    assertThat(outData).doesNotContain("bla");
    assertThat(outData).doesNotContain(TestLogHelper.HEADER_DELIMITER);
    assertThat(outData).contains("foo");
    assertThat(outData)
        .contains(
            "================================================================================");
    assertThat(outErr.getErrorPath().exists()).isFalse();
    assertThat(called).hasSize(2);
    assertThat(called).containsNoDuplicates();
  }

  @Test
  public void xmlGeneratingSpawnDoesNotInheritTestResourceDeclarations() throws Exception {
    useConfiguration("--incompatible_separate_test_spawn_mnemonics");
    assertXmlGeneratingSpawnResources(TestRunnerAction.TEST_XML_GENERATION_MNEMONIC);
  }

  @Test
  public void xmlGeneratingSpawnWithLegacyMnemonicDoesNotInheritTestResourceDeclarations()
      throws Exception {
    useConfiguration("--noincompatible_separate_test_spawn_mnemonics");
    assertXmlGeneratingSpawnResources(TestRunnerAction.MNEMONIC);
  }

  private void assertXmlGeneratingSpawnResources(String expectedMnemonic) throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // The test declares a large resource footprint both via tags and via exec_properties; the
    // test.xml generator must not be charged for either.
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
            tags = ["resources:cpu:4"],
            exec_properties = {"resources:memory": "8000"},
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");

    List<Spawn> spawns = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(
            (invocation) -> {
              spawns.add(invocation.getArgument(0));
              return ImmutableList.of(PASSED_TEST_SPAWN);
            });

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    assertThat(spawns).hasSize(2);
    Spawn testSpawn = spawns.get(0);
    Spawn xmlGeneratingSpawn = spawns.get(1);
    assertThat(xmlGeneratingSpawn.getMnemonic()).isEqualTo(expectedMnemonic);
    assertThat(xmlGeneratingSpawn.getOutputFiles()).containsExactly(testRunnerAction.getTestXml());

    // The test spawn honours the declared resources...
    assertThat(testSpawn.getLocalResources().getCpuUsage()).isEqualTo(4.0);
    assertThat(testSpawn.getLocalResources().getMemoryMb()).isEqualTo(8000.0);

    // ...but the injected test.xml generator keeps its own modest, fixed footprint. Both
    // declarations still reach it as execution info, so strategy selection is unaffected.
    assertThat(xmlGeneratingSpawn.getLocalResources())
        .isEqualTo(AbstractAction.DEFAULT_RESOURCE_SET);
    assertThat(xmlGeneratingSpawn.getExecutionInfo()).containsKey("resources:cpu:4");
  }

  @Test
  public void testEmptyOutputCreatesEmptyLogFile() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    executionOptions.setTestOutput(ExecutionOptions.TestOutputFormat.ALL);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/empty_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "empty_test",
            size = "small",
            srcs = ["empty_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:empty_test");

    SpawnResult expectedSpawnResult = PASSED_TEST_SPAWN;
    when(spawnStrategy.exec(any(), any())).thenReturn(ImmutableList.of(expectedSpawnResult));

    FileOutErr outErr = createTempOutErr(tmpDirRoot);
    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(outErr, inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    ImmutableList<SpawnResult> spawnResults =
        execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    // check that the rigged SpawnResult was returned
    assertThat(spawnResults).contains(expectedSpawnResult);
    // check that the test log contains all the output
    String logData = FileSystemUtils.readContent(testRunnerAction.getTestLog().getPath(), UTF_8);
    assertThat(logData).isEmpty();
    // check that the test stdout contains all the expected output
    outErr.close(); // Create the output files.
    String outData = FileSystemUtils.readContent(outErr.getOutputPath(), UTF_8);
    String emptyOutput =
        "==================== Test output for"
            + " //standalone:empty_test:(\\s)*================================================================================(\\s)*";
    assertThat(outData).matches(emptyOutput);
    assertThat(outErr.getErrorPath().exists()).isFalse();
  }

  @Test
  public void testAppendStdErrDoesNotBusyLoop() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    executionOptions.setTestOutput(ExecutionOptions.TestOutputFormat.ALL);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/empty_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "empty_test",
            size = "small",
            srcs = ["empty_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:empty_test");

    when(spawnStrategy.exec(any(), any()))
        .then(
            (invocation) -> {
              ((ActionExecutionContext) invocation.getArgument(1)).getFileOutErr().printErr("Foo");
              return ImmutableList.of(PASSED_TEST_SPAWN);
            });

    FileOutErr outErr = createTempOutErr(tmpDirRoot);
    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(outErr, inputMetadataFor(testRunnerAction), spawnStrategy);

    // actual StandaloneTestStrategy execution
    execute(testRunnerAction, actionExecutionContext, standaloneTestStrategy);

    // check that the test stdout contains all the expected output
    String outData = FileSystemUtils.readContent(outErr.getOutputPath(), UTF_8);
    assertThat(outData).contains("Foo");
  }

  @Test
  public void testExperimentalCancelConcurrentTests(
      @TestParameter({"ON_PASSED", "ON_FAILED"}) CancelConcurrentTests cancelConcurrentTests)
      throws Exception {
    useConfiguration(
        "--runs_per_test=2",
        "--runs_per_test_detects_flakes",
        "--experimental_cancel_concurrent_tests=" + cancelConcurrentTests);
    boolean testOnPassed = cancelConcurrentTests == CancelConcurrentTests.ON_PASSED;
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/empty_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "empty_test",
            size = "small",
            srcs = ["empty_test.sh"],
        )
        """);
    ImmutableList<TestRunnerAction> testRunnerActions = getTestActions("//standalone:empty_test");
    assertThat(testRunnerActions).hasSize(2);

    TestRunnerAction actionA = testRunnerActions.get(0);
    TestRunnerAction actionB = testRunnerActions.get(1);
    AttemptGroup attemptGroup =
        standaloneTestStrategy.getAttemptGroup(actionA.getOwner(), actionA.getShardNum());
    assertThat(attemptGroup)
        .isSameInstanceAs(
            standaloneTestStrategy.getAttemptGroup(actionB.getOwner(), actionB.getShardNum()));

    when(spawnStrategy.exec(any(), any()))
        .then(
            (invocation) -> {
              // Avoid triggering split XML generation by creating an empty XML file.
              FileSystemUtils.touchFile(actionA.resolve(getExecRoot()).getXmlOutputPath());
              if (testOnPassed) {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              } else {
                throw new SpawnExecException("", FAILED_TEST_SPAWN, false);
              }
            })
        .thenThrow(new AssertionError("failure: this should not have been called"));

    FakeActionInputFileCache inputMetadataProvider = new FakeActionInputFileCache();
    inputMetadataProvider.putRunfilesTree(actionA.getRunfilesTree(), runfilesTreeFor(actionA));
    inputMetadataProvider.putRunfilesTree(actionB.getRunfilesTree(), runfilesTreeFor(actionB));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataProvider, spawnStrategy);
    ImmutableList<SpawnResult> resultA =
        execute(actionA, actionExecutionContext, standaloneTestStrategy);
    assertThat(attemptGroup.cancelled()).isTrue();
    verify(spawnStrategy).exec(any(), any());
    assertThat(resultA).hasSize(1);
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(testOnPassed ? BlazeTestStatus.PASSED : BlazeTestStatus.FAILED);
    assertThat(standaloneTestStrategy.postedResult.getData().getExitCode())
        .isEqualTo(testOnPassed ? 0 : 1);
    assertContainsPrefixedEvent(
        storedEvents.getEvents(),
        Event.of(
            testOnPassed ? EventKind.PASS : EventKind.FAIL,
            null,
            "//standalone:empty_test (run 1 of 2)"));
    // Reset postedResult.
    standaloneTestStrategy.postedResult = null;

    ImmutableList<SpawnResult> resultB =
        execute(actionB, actionExecutionContext, standaloneTestStrategy);
    assertThat(resultB).isEmpty();
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(BlazeTestStatus.INCOMPLETE);
    assertThat(storedEvents.getEvents())
        .contains(Event.of(EventKind.CANCELLED, null, "//standalone:empty_test (run 2 of 2)"));
    // Check that there are no ERROR events.
    assertThat(
            storedEvents.getEvents().stream()
                .filter((e) -> e.getKind() == EventKind.ERROR)
                .collect(Collectors.toList()))
        .isEmpty();
  }

  @Test
  public void testExperimentalCancelConcurrentTestsDoesNotTriggerOnUnexpectedResult(
      @TestParameter({"ON_PASSED", "ON_FAILED"}) CancelConcurrentTests cancelConcurrentTests)
      throws Exception {
    useConfiguration(
        "--runs_per_test=2",
        "--runs_per_test_detects_flakes",
        "--experimental_cancel_concurrent_tests=" + cancelConcurrentTests);
    boolean testOnPassed = cancelConcurrentTests == CancelConcurrentTests.ON_PASSED;
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/empty_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "empty_test",
            size = "small",
            srcs = ["empty_test.sh"],
        )
        """);
    ImmutableList<TestRunnerAction> testRunnerActions = getTestActions("//standalone:empty_test");
    assertThat(testRunnerActions).hasSize(2);

    TestRunnerAction actionA = testRunnerActions.get(0);
    TestRunnerAction actionB = testRunnerActions.get(1);
    AttemptGroup attemptGroup =
        standaloneTestStrategy.getAttemptGroup(actionA.getOwner(), actionA.getShardNum());
    assertThat(attemptGroup)
        .isSameInstanceAs(
            standaloneTestStrategy.getAttemptGroup(actionB.getOwner(), actionB.getShardNum()));
    assertThat(attemptGroup.cancelled()).isFalse();

    when(spawnStrategy.exec(any(), any()))
        .then(
            (invocation) -> {
              // Avoid triggering split XML generation by creating an empty XML file.
              FileSystemUtils.touchFile(actionA.resolve(getExecRoot()).getXmlOutputPath());
              if (testOnPassed) {
                throw new SpawnExecException("", FAILED_TEST_SPAWN, false);
              } else {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              }
            })
        .then(
            (invocation) -> {
              // Avoid triggering split XML generation by creating an empty XML file.
              FileSystemUtils.touchFile(actionB.resolve(getExecRoot()).getXmlOutputPath());
              if (testOnPassed) {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              } else {
                throw new SpawnExecException("", FAILED_TEST_SPAWN, false);
              }
            });

    FakeActionInputFileCache inputMetadataProvider = new FakeActionInputFileCache();
    inputMetadataProvider.putRunfilesTree(actionA.getRunfilesTree(), runfilesTreeFor(actionA));
    inputMetadataProvider.putRunfilesTree(actionB.getRunfilesTree(), runfilesTreeFor(actionB));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataProvider, spawnStrategy);
    ImmutableList<SpawnResult> resultA =
        execute(actionA, actionExecutionContext, standaloneTestStrategy);
    assertThat(attemptGroup.cancelled()).isFalse();
    verify(spawnStrategy).exec(any(), any());
    assertThat(resultA).hasSize(1);
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(testOnPassed ? BlazeTestStatus.FAILED : BlazeTestStatus.PASSED);
    assertThat(standaloneTestStrategy.postedResult.getData().getExitCode())
        .isEqualTo(testOnPassed ? 1 : 0);
    assertContainsPrefixedEvent(
        storedEvents.getEvents(),
        Event.of(
            testOnPassed ? EventKind.FAIL : EventKind.PASS,
            null,
            "//standalone:empty_test (run 1 of 2)"));
    // Reset postedResult.
    standaloneTestStrategy.postedResult = null;

    ImmutableList<SpawnResult> resultB =
        execute(actionB, actionExecutionContext, standaloneTestStrategy);
    assertThat(attemptGroup.cancelled()).isTrue();
    assertThat(resultB).hasSize(1);
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(testOnPassed ? BlazeTestStatus.PASSED : BlazeTestStatus.FAILED);
    assertThat(standaloneTestStrategy.postedResult.getData().getExitCode())
        .isEqualTo(testOnPassed ? 0 : 1);
    assertContainsPrefixedEvent(
        storedEvents.getEvents(),
        Event.of(
            testOnPassed ? EventKind.PASS : EventKind.FAIL,
            null,
            "//standalone:empty_test (run 2 of 2)"));
  }

  private static void assertContainsPrefixedEvent(Iterable<Event> events, Event event) {
    for (Event e : events) {
      if (e.getKind() == event.getKind() && e.getMessage().startsWith(event.getMessage())) {
        return;
      }
    }
    assertThat(events).contains(event);
  }

  @Test
  public void testExperimentalCancelConcurrentTestsAllUnexpected(
      @TestParameter({"ON_PASSED", "ON_FAILED"}) CancelConcurrentTests cancelConcurrentTests)
      throws Exception {
    useConfiguration(
        "--runs_per_test=2",
        "--runs_per_test_detects_flakes",
        "--experimental_cancel_concurrent_tests=" + cancelConcurrentTests);
    boolean testOnPassed = cancelConcurrentTests == CancelConcurrentTests.ON_PASSED;
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/empty_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "empty_test",
            size = "small",
            srcs = ["empty_test.sh"],
        )
        """);
    ImmutableList<TestRunnerAction> testRunnerActions = getTestActions("//standalone:empty_test");
    assertThat(testRunnerActions).hasSize(2);

    TestRunnerAction actionA = testRunnerActions.get(0);
    TestRunnerAction actionB = testRunnerActions.get(1);
    AttemptGroup attemptGroup =
        standaloneTestStrategy.getAttemptGroup(actionA.getOwner(), actionA.getShardNum());
    assertThat(attemptGroup)
        .isSameInstanceAs(
            standaloneTestStrategy.getAttemptGroup(actionB.getOwner(), actionB.getShardNum()));
    assertThat(attemptGroup.cancelled()).isFalse();

    when(spawnStrategy.exec(any(), any()))
        .then(
            (invocation) -> {
              // Avoid triggering split XML generation by creating an empty XML file.
              FileSystemUtils.touchFile(actionA.resolve(getExecRoot()).getXmlOutputPath());
              if (testOnPassed) {
                throw new SpawnExecException("", FAILED_TEST_SPAWN, false);
              } else {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              }
            })
        .then(
            (invocation) -> {
              // Avoid triggering split XML generation by creating an empty XML file.
              FileSystemUtils.touchFile(actionB.resolve(getExecRoot()).getXmlOutputPath());
              if (testOnPassed) {
                throw new SpawnExecException("", FAILED_TEST_SPAWN, false);
              } else {
                return ImmutableList.of(PASSED_TEST_SPAWN);
              }
            });

    FakeActionInputFileCache inputMetadataProvider = new FakeActionInputFileCache();
    inputMetadataProvider.putRunfilesTree(actionA.getRunfilesTree(), runfilesTreeFor(actionA));
    inputMetadataProvider.putRunfilesTree(actionB.getRunfilesTree(), runfilesTreeFor(actionB));

    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataProvider, spawnStrategy);
    ImmutableList<SpawnResult> resultA =
        execute(actionA, actionExecutionContext, standaloneTestStrategy);
    assertThat(attemptGroup.cancelled()).isFalse();
    verify(spawnStrategy).exec(any(), any());
    assertThat(resultA).hasSize(1);
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(testOnPassed ? BlazeTestStatus.FAILED : BlazeTestStatus.PASSED);
    assertThat(standaloneTestStrategy.postedResult.getData().getExitCode())
        .isEqualTo(testOnPassed ? 1 : 0);
    assertContainsPrefixedEvent(
        storedEvents.getEvents(),
        Event.of(
            testOnPassed ? EventKind.FAIL : EventKind.PASS,
            null,
            "//standalone:empty_test (run 1 of 2)"));
    // Reset postedResult.
    standaloneTestStrategy.postedResult = null;

    ImmutableList<SpawnResult> resultB =
        execute(actionB, actionExecutionContext, standaloneTestStrategy);
    assertThat(attemptGroup.cancelled()).isFalse();
    assertThat(resultB).hasSize(1);
    assertThat(standaloneTestStrategy.postedResult).isNotNull();
    assertThat(standaloneTestStrategy.postedResult.getData().getStatus())
        .isEqualTo(testOnPassed ? BlazeTestStatus.FAILED : BlazeTestStatus.PASSED);
    assertContainsPrefixedEvent(
        storedEvents.getEvents(),
        Event.of(
            testOnPassed ? EventKind.FAIL : EventKind.PASS,
            null,
            "//standalone:empty_test (run 2 of 2)"));
  }

  @Test
  public void missingTestLogSpawnTestResultIsIncomplete() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = TestSummaryOptions.DEFAULTS;
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    // setup a test action
    scratch.file("standalone/simple_test.sh", "this does not get executed, it is mocked out");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "simple_test",
            size = "small",
            srcs = ["simple_test.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:simple_test");
    ActionExecutionContext actionExecutionContext =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);
    TestRunnerSpawn spawn =
        standaloneTestStrategy.createTestRunnerSpawn(testRunnerAction, actionExecutionContext);

    TestResultData.Builder builder =
        TestResultData.newBuilder().setTestPassed(true).setStatus(BlazeTestStatus.PASSED);
    StandaloneTestResult result =
        StandaloneTestResult.builder()
            .setSpawnResults(ImmutableList.of())
            .setTestResultDataBuilder(builder)
            .setExecutionInfo(ExecutionInfo.getDefaultInstance())
            .build();
    ProcessedAttemptResult failedResult = spawn.finalizeFailedTestAttempt(result, 0);

    assertThat(failedResult).isInstanceOf(StandaloneProcessedAttemptResult.class);
    TestResultData data = ((StandaloneProcessedAttemptResult) failedResult).testResultData();
    assertThat(data.getStatus()).isEqualTo(BlazeTestStatus.INCOMPLETE);
    assertThat(data.getExitCode()).isEqualTo(0);
  }

  @Test
  public void testMetadataResetOnRetry() throws Exception {
    scratch.file("standalone/flaky_test.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "flaky_test",
            srcs = ["flaky_test.sh"],
            flaky = True,
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:flaky_test");

    OutputMetadataStore outputMetadataStore = org.mockito.Mockito.mock(OutputMetadataStore.class);
    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(outputBase),
            toContextRegistry(spawnStrategy, fileSystem, directories),
            inputMetadataFor(testRunnerAction),
            outputMetadataStore);

    when(spawnStrategy.exec(any(), any()))
        .thenThrow(new SpawnExecException("failed", FAILED_TEST_SPAWN, false))
        .thenReturn(ImmutableList.of(PASSED_TEST_SPAWN)) // attempt 2 pass
        .thenReturn(ImmutableList.of(PASSED_TEST_SPAWN)); // XML generation

    execute(
        testRunnerAction,
        context,
        new TestedStandaloneTestStrategy(
            Options.getDefaults(ExecutionOptions.class),
            Options.getDefaults(TestSummaryOptions.class),
            outputBase));

    verify(outputMetadataStore, atLeastOnce()).resetOutputs(any());
  }

  /**
   * Runs a passing test with coverage and split post-processing and returns the mnemonics of its
   * spawns.
   *
   * @param coverageFromTest what the test itself writes to the coverage file, or null
   */
  private List<String> runPassingTestWithSplitCoverage(
      TestRunnerAction testRunnerAction, @Nullable String coverageFromTest) throws Exception {
    Path coverageData = testRunnerAction.getCoverageData().getPath();
    List<String> mnemonics = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(
            invocation -> {
              Spawn spawn = invocation.getArgument(0);
              mnemonics.add(spawn.getMnemonic());
              if (spawn.getMnemonic().equals(TestRunnerAction.MNEMONIC)
                  && coverageFromTest != null) {
                FileSystemUtils.writeContentAsLatin1(coverageData, coverageFromTest);
              } else if (spawn
                  .getMnemonic()
                  .equals(TestRunnerAction.TEST_COVERAGE_POST_PROCESSING_MNEMONIC)) {
                FileSystemUtils.writeContentAsLatin1(coverageData, "merged");
              }
              return ImmutableList.of(PASSED_TEST_SPAWN);
            });
    OutputMetadataStore outputMetadataStore = org.mockito.Mockito.mock(OutputMetadataStore.class);
    when(outputMetadataStore.getTreeArtifactValue(any())).thenReturn(TreeArtifactValue.empty());
    TestedStandaloneTestStrategy strategy =
        new TestedStandaloneTestStrategy(
            Options.getDefaults(ExecutionOptions.class),
            Options.getDefaults(TestSummaryOptions.class),
            outputBase);

    execute(
        testRunnerAction,
        new FakeActionExecutionContext(
            createTempOutErr(outputBase),
            toContextRegistry(spawnStrategy, fileSystem, directories),
            inputMetadataFor(testRunnerAction),
            outputMetadataStore),
        strategy);

    assertThat(strategy.postedResult.getData().getStatus()).isEqualTo(BlazeTestStatus.PASSED);
    return mnemonics;
  }

  private void writeCoverageTest() throws Exception {
    scratch.file("standalone/coverage_test.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "coverage_test",
            srcs = ["coverage_test.sh"],
        )
        """);
  }

  private enum NothingToPostProcess {
    NO_VARIABLES,
    EMPTY_MERGER("--test_env=LCOV_MERGER="),
    LLVM_WITHOUT_COLLECTOR("--test_env=GENERATE_LLVM_LCOV=1"),
    COLLECTOR_WITHOUT_LLVM("--test_env=CC_CODE_COVERAGE_SCRIPT=collector");

    private final ImmutableList<String> options;

    NothingToPostProcess(String... options) {
      this.options = ImmutableList.copyOf(options);
    }
  }

  @Test
  public void splitCoverage_nothingToPostProcess_createsEmptyFileWithoutSpawn(
      @TestParameter NothingToPostProcess testCase) throws Exception {
    useConfiguration(
        ImmutableList.<String>builder()
            .add("--collect_code_coverage", "--experimental_split_coverage_postprocessing")
            .addAll(testCase.options)
            .build()
            .toArray(new String[0]));
    writeCoverageTest();
    TestRunnerAction testRunnerAction = getTestAction("//standalone:coverage_test");

    List<String> mnemonics =
        runPassingTestWithSplitCoverage(testRunnerAction, /* coverageFromTest= */ null);

    assertThat(mnemonics).contains(TestRunnerAction.MNEMONIC);
    assertThat(mnemonics).doesNotContain(TestRunnerAction.TEST_COVERAGE_POST_PROCESSING_MNEMONIC);
    assertThat(testRunnerAction.getCoverageData().getPath().getFileSize()).isEqualTo(0);
  }

  @Test
  public void splitCoverage_nothingToPostProcess_keepsFileWrittenByTest() throws Exception {
    useConfiguration("--collect_code_coverage", "--experimental_split_coverage_postprocessing");
    writeCoverageTest();
    TestRunnerAction testRunnerAction = getTestAction("//standalone:coverage_test");

    List<String> mnemonics =
        runPassingTestWithSplitCoverage(testRunnerAction, /* coverageFromTest= */ "from test");

    assertThat(mnemonics).doesNotContain(TestRunnerAction.TEST_COVERAGE_POST_PROCESSING_MNEMONIC);
    assertThat(
            FileSystemUtils.readContent(testRunnerAction.getCoverageData().getPath(), ISO_8859_1))
        .isEqualTo("from test");
  }

  private enum VariablesFromTestEnv {
    MERGER("--test_env=LCOV_MERGER=merger"),
    LLVM_COLLECTOR(
        "--test_env=GENERATE_LLVM_LCOV=1", "--test_env=CC_CODE_COVERAGE_SCRIPT=collector");

    private final ImmutableList<String> options;

    VariablesFromTestEnv(String... options) {
      this.options = ImmutableList.copyOf(options);
    }
  }

  @Test
  public void splitCoverage_variablesFromTestEnv_runsPostProcessing(
      @TestParameter VariablesFromTestEnv testCase) throws Exception {
    useConfiguration(
        ImmutableList.<String>builder()
            .add("--collect_code_coverage", "--experimental_split_coverage_postprocessing")
            .addAll(testCase.options)
            .build()
            .toArray(new String[0]));
    writeCoverageTest();
    TestRunnerAction testRunnerAction = getTestAction("//standalone:coverage_test");

    List<String> mnemonics =
        runPassingTestWithSplitCoverage(testRunnerAction, /* coverageFromTest= */ null);

    assertThat(mnemonics).contains(TestRunnerAction.TEST_COVERAGE_POST_PROCESSING_MNEMONIC);
    assertThat(
            FileSystemUtils.readContent(testRunnerAction.getCoverageData().getPath(), ISO_8859_1))
        .isEqualTo("merged");
  }

  @Test
  public void splitCoverage_ruleWithMerger_runsPostProcessing() throws Exception {
    useConfiguration("--collect_code_coverage", "--experimental_split_coverage_postprocessing");
    scratch.file(
        "standalone/merger_test.bzl",
        """
        def _impl(ctx):
            executable = ctx.actions.declare_file(ctx.label.name)
            ctx.actions.write(executable, "", is_executable = True)
            return DefaultInfo(executable = executable)

        merger_test = rule(
            implementation = _impl,
            test = True,
            attrs = {
                "_lcov_merger": attr.label(
                    default = ":merger.sh",
                    allow_single_file = True,
                    cfg = "exec",
                ),
            },
        )
        """);
    scratch.file("standalone/merger.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load(":merger_test.bzl", "merger_test")
        merger_test(name = "coverage_test")
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:coverage_test");

    List<String> mnemonics =
        runPassingTestWithSplitCoverage(testRunnerAction, /* coverageFromTest= */ null);

    assertThat(mnemonics).contains(TestRunnerAction.TEST_COVERAGE_POST_PROCESSING_MNEMONIC);
    assertThat(
            FileSystemUtils.readContent(testRunnerAction.getCoverageData().getPath(), ISO_8859_1))
        .isEqualTo("merged");
  }

  @Test
  public void testSkipCoverageOnFailure() throws Exception {
    // With a merger, only the failure of the test is a reason to skip the post-processing.
    useConfiguration(
        "--collect_code_coverage",
        "--experimental_split_coverage_postprocessing",
        "--test_env=LCOV_MERGER=merger");
    scratch.file("standalone/fail_coverage.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "fail_coverage",
            srcs = ["fail_coverage.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:fail_coverage");

    when(spawnStrategy.exec(any(), any()))
        .thenThrow(new SpawnExecException("failed", FAILED_TEST_SPAWN, false))
        .thenReturn(ImmutableList.of(PASSED_TEST_SPAWN)); // XML generation

    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(outputBase), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(
        testRunnerAction,
        context,
        new TestedStandaloneTestStrategy(
            Options.getDefaults(ExecutionOptions.class),
            Options.getDefaults(TestSummaryOptions.class),
            outputBase));

    verify(spawnStrategy, times(2)).exec(any(), any()); // Only test + XML, no coverage merger.
    assertThat(testRunnerAction.getCoverageData().getPath().exists()).isTrue();
  }

  @Test
  public void xmlGeneratingSpawnReceivesPassedStatus() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/pass_xml_status.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "pass_xml_status",
            size = "small",
            srcs = ["pass_xml_status.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:pass_xml_status");

    List<Spawn> spawns = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(invocation -> {
          spawns.add(invocation.getArgument(0));
          return ImmutableList.of(PASSED_TEST_SPAWN);
        });

    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(testRunnerAction, context, standaloneTestStrategy);

    assertThat(spawns).hasSize(2);
    assertThat(spawns.get(1).getEnvironment()).containsEntry("BAZEL_TEST_STATUS", "PASSED");
  }

  @Test
  public void xmlGeneratingSpawnReceivesFailedStatus() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/fail_xml_status.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "fail_xml_status",
            size = "small",
            srcs = ["fail_xml_status.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:fail_xml_status");

    List<Spawn> spawns = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(invocation -> {
          Spawn spawn = invocation.getArgument(0);
          spawns.add(spawn);
          if (spawns.size() == 1) {
            throw new SpawnExecException("failed", FAILED_TEST_SPAWN, false);
          }
          return ImmutableList.of(PASSED_TEST_SPAWN);
        });

    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(testRunnerAction, context, standaloneTestStrategy);

    assertThat(spawns).hasSize(2);
    assertThat(spawns.get(1).getEnvironment()).containsEntry("BAZEL_TEST_STATUS", "FAILED");
  }

  @Test
  public void xmlGeneratingSpawnReceivesTimeoutStatusAndOverridesTestEnv() throws Exception {
    useConfiguration("--test_env=BAZEL_TEST_STATUS=PASSED");
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/timeout_xml_status.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "timeout_xml_status",
            size = "small",
            srcs = ["timeout_xml_status.sh"],
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:timeout_xml_status");

    SpawnResult timeoutSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.TIMEOUT)
            .setExitCode(SpawnResult.POSIX_TIMEOUT_EXIT_CODE)
            .setFailureDetail(
                FailureDetail.newBuilder()
                    .setSpawn(FailureDetails.Spawn.newBuilder().setCode(Code.TIMEOUT))
                    .build())
            .setRunnerName("test")
            .build();
    List<Spawn> spawns = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(invocation -> {
          Spawn spawn = invocation.getArgument(0);
          spawns.add(spawn);
          if (spawns.size() == 1) {
            throw new SpawnExecException("timed out", timeoutSpawnResult, false);
          }
          return ImmutableList.of(PASSED_TEST_SPAWN);
        });

    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(testRunnerAction, context, standaloneTestStrategy);

    assertThat(spawns).hasSize(2);
    assertThat(spawns.get(1).getEnvironment()).containsEntry("BAZEL_TEST_STATUS", "TIMEOUT");
  }

  @Test
  public void xmlGeneratingSpawnReceivesPerAttemptStatusOnFlakyRetry() throws Exception {
    ExecutionOptions executionOptions = Options.getDefaults(ExecutionOptions.class);
    TestSummaryOptions testSummaryOptions = Options.getDefaults(TestSummaryOptions.class);
    Path tmpDirRoot = TestStrategy.getTmpRoot(rootDirectory, outputBase, executionOptions);
    TestedStandaloneTestStrategy standaloneTestStrategy =
        new TestedStandaloneTestStrategy(executionOptions, testSummaryOptions, tmpDirRoot);

    scratch.file("standalone/flaky_timeout_xml_status.sh", "mocked");
    scratch.file(
        "standalone/BUILD",
        """
        load('//test_defs:foo_test.bzl', 'foo_test')
        foo_test(
            name = "flaky_timeout_xml_status",
            size = "small",
            srcs = ["flaky_timeout_xml_status.sh"],
            flaky = True,
        )
        """);
    TestRunnerAction testRunnerAction = getTestAction("//standalone:flaky_timeout_xml_status");

    SpawnResult timeoutSpawnResult =
        new SpawnResult.Builder()
            .setStatus(Status.TIMEOUT)
            .setExitCode(SpawnResult.POSIX_TIMEOUT_EXIT_CODE)
            .setFailureDetail(
                FailureDetail.newBuilder()
                    .setSpawn(FailureDetails.Spawn.newBuilder().setCode(Code.TIMEOUT))
                    .build())
            .setRunnerName("test")
            .build();
    List<Spawn> spawns = new ArrayList<>();
    when(spawnStrategy.exec(any(), any()))
        .thenAnswer(invocation -> {
          Spawn spawn = invocation.getArgument(0);
          spawns.add(spawn);
          if (spawns.size() == 1) {
            throw new SpawnExecException("timed out", timeoutSpawnResult, false);
          }
          return ImmutableList.of(PASSED_TEST_SPAWN);
        });

    ActionExecutionContext context =
        new FakeActionExecutionContext(
            createTempOutErr(tmpDirRoot), inputMetadataFor(testRunnerAction), spawnStrategy);

    execute(testRunnerAction, context, standaloneTestStrategy);

    assertThat(spawns).hasSize(4);
    assertThat(spawns.get(1).getEnvironment()).containsEntry("BAZEL_TEST_STATUS", "TIMEOUT");
    assertThat(spawns.get(3).getEnvironment()).containsEntry("BAZEL_TEST_STATUS", "PASSED");
  }
}
