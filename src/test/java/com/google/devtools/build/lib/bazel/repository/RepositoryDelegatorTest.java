// Copyright 2019 The Bazel Authors. All rights reserved.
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
//

package com.google.devtools.build.lib.bazel.repository;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.bazel.bzlmod.BzlmodTestUtil.createModuleKey;
import static org.junit.Assert.assertThrows;

import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.base.Suppliers;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.hash.HashFunction;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelLockFileFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModuleResolutionFunction;
import com.google.devtools.build.lib.bazel.bzlmod.FakeRegistry;
import com.google.devtools.build.lib.bazel.bzlmod.HiddenLockfileCache;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleExtensionRepoMappingEntriesFunction;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleFileFunction;
import com.google.devtools.build.lib.bazel.bzlmod.RegistryFunction;
import com.google.devtools.build.lib.bazel.bzlmod.RepoSpecFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionEvalFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionUsagesFunction;
import com.google.devtools.build.lib.bazel.bzlmod.YankedVersionsFunction;
import com.google.devtools.build.lib.bazel.bzlmod.YankedVersionsUtil;
import com.google.devtools.build.lib.bazel.repository.RepositoryFunctionException.AlreadyReportedRepositoryAccessException;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.BazelCompatibilityMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.CheckDirectDepsMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.LockfileMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.RequireRepoExtensionMetadataMode;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.events.ExtendedEventHandler.FetchProgress;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.packages.PackageLoadingListener;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.pkgcache.PathPackageLocator;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue.Failure;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue.Success;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor.ExecutionResult;
import com.google.devtools.build.lib.skyframe.BazelSkyframeExecutorConstants;
import com.google.devtools.build.lib.skyframe.BzlCompileFunction;
import com.google.devtools.build.lib.skyframe.BzlLoadFunction;
import com.google.devtools.build.lib.skyframe.ClientEnvironmentFunction;
import com.google.devtools.build.lib.skyframe.ContainingPackageLookupFunction;
import com.google.devtools.build.lib.skyframe.ExternalFilesHelper;
import com.google.devtools.build.lib.skyframe.ExternalFilesHelper.ExternalFileAction;
import com.google.devtools.build.lib.skyframe.FileFunction;
import com.google.devtools.build.lib.skyframe.FileStateFunction;
import com.google.devtools.build.lib.skyframe.IgnoredSubdirectoriesFunction;
import com.google.devtools.build.lib.skyframe.PackageFunction;
import com.google.devtools.build.lib.skyframe.PackageLookupFunction;
import com.google.devtools.build.lib.skyframe.PrecomputedFunction;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.skyframe.RepositoryMappingFunction;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.StarlarkBuiltinsFunction;
import com.google.devtools.build.lib.testutil.FoundationTestCase;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.util.io.TimestampGranularityMonitor;
import com.google.devtools.build.lib.vfs.FileStateKey;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.skyframe.EvaluationContext;
import com.google.devtools.build.skyframe.EvaluationContext.UnnecessaryTemporaryStateDropper;
import com.google.devtools.build.skyframe.EvaluationContext.UnnecessaryTemporaryStateDropperReceiver;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.InMemoryMemoizingEvaluator;
import com.google.devtools.build.skyframe.MemoizingEvaluator;
import com.google.devtools.build.skyframe.RecordingDifferencer;
import com.google.devtools.build.skyframe.SequencedRecordingDifferencer;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.io.IOException;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import net.starlark.java.eval.StarlarkSemantics;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RepositoryFetchFunction} */
@RunWith(JUnit4.class)
public class RepositoryDelegatorTest extends FoundationTestCase {
  private Path overrideDirectory;
  private MemoizingEvaluator evaluator;
  private RecordingDifferencer differencer;
  private Path rootPath;
  private FakeRegistry.Factory registryFactory;
  private RepositoryFetchFunction delegatorFunction;

  @Before
  public void setupDelegator() throws Exception {
    rootPath = scratch.dir("/outputbase");
    scratch.file(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "module(name='test',version='0.1')",
        "bazel_dep(name='bazel_tools',version='1.0')");
    BlazeDirectories directories =
        new BlazeDirectories(
            new ServerDirectories(rootPath, rootPath, rootPath),
            rootPath,
            TestConstants.PRODUCT_NAME);
    delegatorFunction =
        new RepositoryFetchFunction(
            ImmutableMap::of, ImmutableMap::of, directories, new LocalRepoContentsCache());
    AtomicReference<PathPackageLocator> pkgLocator =
        new AtomicReference<>(
            new PathPackageLocator(
                rootPath,
                ImmutableList.of(Root.fromPath(rootPath)),
                BazelSkyframeExecutorConstants.BUILD_FILES_BY_PRIORITY));
    ExternalFilesHelper externalFilesHelper =
        ExternalFilesHelper.createForTesting(
            pkgLocator,
            ExternalFileAction.DEPEND_ON_EXTERNAL_PKG_FOR_EXTERNAL_REPO_PATHS,
            directories);
    differencer = new SequencedRecordingDifferencer();

    ConfiguredRuleClassProvider ruleClassProvider = AnalysisMock.get().createRuleClassProvider();

    registryFactory = new FakeRegistry.Factory();
    FakeRegistry registry =
        registryFactory
            .newFakeRegistry(scratch.dir("modules").getPathString())
            .addModule(
                createModuleKey("bazel_tools", "1.0"),
                "module(name='bazel_tools', version='1.0');");
    ModuleFileFunction.REGISTRIES.set(differencer, ImmutableList.of(registry.getUrl()));

    HashFunction hashFunction = fileSystem.getDigestFunction().getHashFunction();
    evaluator =
        new InMemoryMemoizingEvaluator(
            ImmutableMap.<SkyFunctionName, SkyFunction>builder()
                .put(
                    FileStateKey.FILE_STATE,
                    new FileStateFunction(
                        Suppliers.ofInstance(
                            new TimestampGranularityMonitor(BlazeClock.instance())),
                        SyscallCache.NO_CACHE,
                        externalFilesHelper))
                .put(SkyFunctions.FILE, new FileFunction(pkgLocator, directories))
                .put(SkyFunctions.REPOSITORY_DIRECTORY, delegatorFunction)
                .put(SkyFunctions.PACKAGE, PackageFunction.newBuilder().build())
                .put(
                    SkyFunctions.PACKAGE_LOOKUP,
                    new PackageLookupFunction(
                        new AtomicReference<>(ImmutableSet.of()),
                        BazelSkyframeExecutorConstants.BUILD_FILES_BY_PRIORITY))
                .put(SkyFunctions.PRECOMPUTED, new PrecomputedFunction())
                .put(
                    SkyFunctions.BZL_COMPILE,
                    new BzlCompileFunction(
                        ruleClassProvider.getBazelStarlarkEnvironment(),
                        hashFunction,
                        PackageLoadingListener.NOOP_LISTENER))
                .put(
                    SkyFunctions.BZL_LOAD,
                    BzlLoadFunction.create(
                        ruleClassProvider,
                        directories,
                        hashFunction,
                        PackageLoadingListener.NOOP_LISTENER,
                        Caffeine.newBuilder().build()))
                .put(
                    SkyFunctions.STARLARK_BUILTINS,
                    new StarlarkBuiltinsFunction(ruleClassProvider.getBazelStarlarkEnvironment()))
                .put(SkyFunctions.CONTAINING_PACKAGE_LOOKUP, new ContainingPackageLookupFunction())
                .put(SkyFunctions.IGNORED_SUBDIRECTORIES, IgnoredSubdirectoriesFunction.NOOP)
                .put(
                    SkyFunctions.REPOSITORY_MAPPING,
                    new RepositoryMappingFunction(ruleClassProvider))
                .put(
                    SkyFunctions.MODULE_FILE,
                    new ModuleFileFunction(
                        ruleClassProvider.getBazelStarlarkEnvironment(),
                        rootPath,
                        ImmutableMap.of()))
                .put(SkyFunctions.BAZEL_DEP_GRAPH, new BazelDepGraphFunction())
                .put(SkyFunctions.BAZEL_LOCK_FILE, new BazelLockFileFunction(rootDirectory))
                .put(SkyFunctions.BAZEL_MODULE_RESOLUTION, new BazelModuleResolutionFunction())
                .put(RepoDefinitionValue.REPO_DEFINITION, new RepoDefinitionFunction(directories))
                .put(
                    SkyFunctions.REGISTRY,
                    new RegistryFunction(registryFactory, directories.getWorkspace()))
                .put(SkyFunctions.REPO_SPEC, new RepoSpecFunction())
                .put(SkyFunctions.YANKED_VERSIONS, new YankedVersionsFunction())
                .put(SkyFunctions.SINGLE_EXTENSION, new SingleExtensionFunction())
                .put(
                    SkyFunctions.SINGLE_EXTENSION_EVAL,
                    new SingleExtensionEvalFunction(
                        directories,
                        new HiddenLockfileCache(directories.getOutputBase()),
                        ImmutableMap::of,
                        ImmutableMap::of))
                .put(SkyFunctions.SINGLE_EXTENSION_USAGES, new SingleExtensionUsagesFunction())
                .put(
                    SkyFunctions.MODULE_EXTENSION_REPO_MAPPING_ENTRIES,
                    new ModuleExtensionRepoMappingEntriesFunction())
                .put(
                    SkyFunctions.CLIENT_ENVIRONMENT_VARIABLE,
                    new ClientEnvironmentFunction(new AtomicReference<>(ImmutableMap.of())))
                .build(),
            differencer);
    overrideDirectory = scratch.dir("/foo");
    scratch.file("/foo/REPO.bazel");
    RepoDefinitionFunction.REPOSITORY_OVERRIDES.set(differencer, ImmutableMap.of());
    RepositoryDirectoryValue.IS_VENDOR_COMMAND.set(differencer, false);
    RepositoryDirectoryValue.VENDOR_DIRECTORY.set(differencer, Optional.empty());
    RepositoryDirectoryValue.FETCH_DISABLED.set(differencer, false);
    RepositoryDirectoryValue.FORCE_FETCH.set(
        differencer, RepositoryDirectoryValue.FORCE_FETCH_DISABLED);
    PrecomputedValue.PATH_PACKAGE_LOCATOR.set(differencer, pkgLocator.get());
    StarlarkSemantics semantics = StarlarkSemantics.DEFAULT;
    PrecomputedValue.STARLARK_SEMANTICS.set(differencer, semantics);
    ModuleFileFunction.IGNORE_DEV_DEPS.set(differencer, false);
    ModuleFileFunction.INJECTED_REPOSITORIES.set(differencer, ImmutableMap.of());
    ModuleFileFunction.INJECTED_MODULES.set(differencer, ImmutableMap.of());
    ModuleFileFunction.MODULE_OVERRIDES.set(differencer, ImmutableMap.of());
    YankedVersionsUtil.ALLOWED_YANKED_VERSIONS.set(differencer, ImmutableList.of());
    BazelModuleResolutionFunction.CHECK_DIRECT_DEPENDENCIES.set(
        differencer, CheckDirectDepsMode.WARNING);
    BazelModuleResolutionFunction.BAZEL_COMPATIBILITY_MODE.set(
        differencer, BazelCompatibilityMode.ERROR);
    RepoMetadataRequirements.REQUIRE_REPO_EXTENSION_METADATA.set(
        differencer, RequireRepoExtensionMetadataMode.FALSE);
    BazelLockFileFunction.LOCKFILE_MODE.set(differencer, LockfileMode.UPDATE);
  }

  @Test
  public void testOverride() throws Exception {
    RepoDefinitionFunction.REPOSITORY_OVERRIDES.set(
        differencer, ImmutableMap.of("foo", overrideDirectory.asFragment()));

    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key = RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("foo"));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);
    assertThat(result.hasError()).isFalse();
    RepositoryDirectoryValue repositoryDirectoryValue = (RepositoryDirectoryValue) result.get(key);
    Path expectedPath = scratch.dir("/outputbase/external/foo");
    Path actualPath = ((Success) repositoryDirectoryValue).root().asPath();
    assertThat(actualPath).isEqualTo(expectedPath);
    assertThat(actualPath.isSymbolicLink()).isTrue();
    assertThat(actualPath.readSymbolicLink()).isEqualTo(overrideDirectory.asFragment());
  }

  @Test
  public void testFetchRepositoryException_eventHandled() throws Exception {
    scratch.file(
        rootPath.getRelative("rule.bzl").getPathString(),
        "def _impl(ctx):",
        "    pass",
        "sample = rule(",
        "    implementation = _impl,",
        "    toolchains = ['//:toolchain_type'],",
        ")");
    scratch.file(
        rootPath.getRelative("BUILD").getPathString(),
        "load('rule.bzl', 'sample')",
        "toolchain_type(name = 'toolchain_type')",
        "sample(name = 'sample')");
    scratch.file(
        rootPath.getRelative("repo_rule.bzl").getPathString(),
        "def _impl(repo_ctx):",
        "# Error: no file written",
        "    pass",
        "broken_repo = repository_rule(implementation = _impl)");
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "broken_repo = use_repo_rule('//:repo_rule.bzl', 'broken_repo')",
        "broken_repo(name = 'broken')");

    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key =
        RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("+broken_repo+broken"));
    // Make it be evaluated every time, as we are testing evaluation.
    differencer.invalidate(ImmutableSet.of(key));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);

    assertThat(result.hasError()).isTrue();
    assertThat(result.getError().getException())
        .isInstanceOf(AlreadyReportedRepositoryAccessException.class);
    assertThat(eventHandler.hasErrors()).isTrue();
    assertThat(eventHandler.getEvents()).hasSize(1);
  }

  @Test
  public void testFetchWithDepInError_lastProgressIsFinished() throws Exception {
    scratch.file(rootPath.getRelative("BUILD").getPathString());
    scratch.file(
        rootPath.getRelative("repo_rule.bzl").getPathString(),
        "def _broken_impl(repo_ctx):",
        "    fail('broken')",
        "broken_repo = repository_rule(implementation = _broken_impl)",
        "def _consumer_impl(repo_ctx):",
        "    repo_ctx.file('BUILD')",
        "    repo_ctx.read(Label('@broken//:BUILD'))",
        "consumer_repo = repository_rule(implementation = _consumer_impl)");
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "broken_repo = use_repo_rule('//:repo_rule.bzl', 'broken_repo')",
        "broken_repo(name = 'broken')",
        "consumer_repo = use_repo_rule('//:repo_rule.bzl', 'consumer_repo')",
        "consumer_repo(name = 'consumer')");

    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key =
        RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("+consumer_repo+consumer"));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(true)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);

    assertThat(result.hasError()).isTrue();
    ImmutableList<FetchProgress> progress =
        eventHandler.getPosts().stream()
            .filter(post -> post instanceof FetchProgress)
            .map(post -> (FetchProgress) post)
            .filter(p -> p.getResourceIdentifier().contains("+consumer_repo+consumer"))
            .collect(toImmutableList());
    assertThat(progress).isNotEmpty();
    assertThat(progress.getFirst().isFinished()).isFalse();
    assertThat(progress.getLast().isFinished()).isTrue();
  }

  /** What a program does that a repo rule executes. */
  @FunctionalInterface
  private interface Program {
    void run(String repoName) throws IOException, InterruptedException;
  }

  /** Makes {@code repository_ctx.execute} run the given program, and counts the running ones. */
  private void setProgram(AtomicInteger running, Program program) {
    RepositoryRemoteExecutor executor =
        (arguments, inputFiles, executionProperties, environment, workingDirectory, timeout) -> {
          running.incrementAndGet();
          try {
            program.run(arguments.getFirst());
          } finally {
            running.decrementAndGet();
          }
          return new ExecutionResult(/* exitCode= */ 0, new byte[0], new byte[0]);
        };
    delegatorFunction.setRepositoryRemoteExecutor(executor);
  }

  /**
   * Defines the repos 'repo0' to 'repoN', whose rule reports the progress 'ready' and then runs the
   * given lines.
   */
  private ImmutableList<SkyKey> defineExecutingRepos(int count, String... implLines)
      throws Exception {
    PrecomputedValue.STARLARK_SEMANTICS.set(
        differencer,
        StarlarkSemantics.builder()
            .setBool(BuildLanguageOptions.EXPERIMENTAL_REPO_REMOTE_EXEC, true)
            .build());
    PrecomputedValue.REMOTE_EXECUTION_ENABLED.set(differencer, true);
    scratch.file(rootPath.getRelative("BUILD").getPathString());
    scratch.file(
        rootPath.getRelative("repo_rule.bzl").getPathString(),
        "def _impl(ctx):",
        "    ctx.report_progress('ready')",
        "    " + String.join("\n    ", implLines),
        "    ctx.file('BUILD')",
        "program_repo = repository_rule(implementation = _impl, remotable = True)");
    StringBuilder moduleFile =
        new StringBuilder("program_repo = use_repo_rule('//:repo_rule.bzl', 'program_repo')\n");
    ImmutableList.Builder<SkyKey> keys = ImmutableList.builder();
    for (int i = 0; i < count; i++) {
      moduleFile.append("program_repo(name = 'repo%d')\n".formatted(i));
      keys.add(
          RepositoryDirectoryValue.key(
              RepositoryName.createUnvalidated("+program_repo+repo" + i)));
    }
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(), moduleFile.toString());
    return keys.build();
  }

  /** Evaluates the keys, and counts down the latch for each repo rule that reports 'ready'. */
  private EvaluationResult<SkyValue> evaluate(
      ImmutableList<SkyKey> keys, int parallelism, boolean keepGoing, CountDownLatch ready)
      throws InterruptedException {
    return evaluate(
        keys, parallelism, keepGoing, ready, UnnecessaryTemporaryStateDropperReceiver.NULL);
  }

  private EvaluationResult<SkyValue> evaluate(
      ImmutableList<SkyKey> keys,
      int parallelism,
      boolean keepGoing,
      CountDownLatch ready,
      UnnecessaryTemporaryStateDropperReceiver dropperReceiver)
      throws InterruptedException {
    ExtendedEventHandler eventHandler =
        new ExtendedEventHandler() {
          @Override
          public void handle(Event event) {}

          @Override
          public void post(Postable post) {
            if (post instanceof FetchProgress progress && progress.getProgress().equals("ready")) {
              ready.countDown();
            }
          }
        };
    return evaluator.evaluate(
        keys,
        EvaluationContext.newBuilder()
            .setKeepGoing(keepGoing)
            .setParallelism(parallelism)
            .setEventHandler(eventHandler)
            .setUnnecessaryTemporaryStateDropperReceiver(dropperReceiver)
            .build());
  }

  /**
   * Waits until the repo rules are ready. If programs held their Skyframe threads, some rules would
   * never start. The timeout only turns that hang into an error, once for all programs.
   */
  private static void awaitReady(CountDownLatch ready) throws IOException, InterruptedException {
    if (!ready.await(30, TimeUnit.SECONDS)) {
      while (ready.getCount() > 0) {
        ready.countDown();
      }
      throw new IOException("the other repo rules did not start");
    }
  }

  @Test
  public void execute_manyRepos_programsHoldNoThreadButStayLimited() throws Exception {
    int parallelism = 2;
    int repos = 9;
    ImmutableList<SkyKey> keys =
        defineExecutingRepos(repos, "ctx.execute([ctx.original_name])");
    CountDownLatch allReady = new CountDownLatch(repos);
    CountDownLatch allowedAtOnce = new CountDownLatch(parallelism);
    AtomicInteger running = new AtomicInteger();
    AtomicInteger maxRunning = new AtomicInteger();
    setProgram(
        running,
        unused -> {
          maxRunning.accumulateAndGet(running.get(), Math::max);
          allowedAtOnce.countDown();
          allowedAtOnce.await();
          awaitReady(allReady);
          maxRunning.accumulateAndGet(running.get(), Math::max);
        });

    EvaluationResult<SkyValue> result =
        evaluate(keys, parallelism, /* keepGoing= */ true, allReady);

    assertThat(result.hasError()).isFalse();
    for (SkyKey key : keys) {
      assertThat(((Success) result.get(key)).root().getRelative("BUILD").exists()).isTrue();
    }
    assertThat(maxRunning.get()).isEqualTo(parallelism);
  }

  @Test
  public void execute_failedProgram_failsOnlyItsRepo() throws Exception {
    ImmutableList<SkyKey> keys = defineExecutingRepos(3, "ctx.execute([ctx.original_name])");
    CountDownLatch allReady = new CountDownLatch(3);
    setProgram(
        new AtomicInteger(),
        repoName -> {
          awaitReady(allReady);
          if (repoName.equals("repo0")) {
            throw new IOException("no such program");
          }
        });

    EvaluationResult<SkyValue> result =
        evaluate(keys, /* parallelism= */ 1, /* keepGoing= */ true, allReady);

    assertThat(result.getError(keys.get(0)).getException())
        .hasMessageThat()
        .contains("no such program");
    assertThat(result.get(keys.get(1))).isInstanceOf(Success.class);
    assertThat(result.get(keys.get(2))).isInstanceOf(Success.class);
  }

  @Test
  public void execute_noKeepGoing_failureStopsOtherPrograms() throws Exception {
    ImmutableList<SkyKey> keys = defineExecutingRepos(5, "ctx.execute([ctx.original_name])");
    CountDownLatch allReady = new CountDownLatch(5);
    CountDownLatch bothRunning = new CountDownLatch(2);
    AtomicReference<String> failedRepo = new AtomicReference<>();
    AtomicInteger running = new AtomicInteger();
    setProgram(
        running,
        repoName -> {
          bothRunning.countDown();
          bothRunning.await();
          awaitReady(allReady);
          if (failedRepo.compareAndSet(null, repoName)) {
            throw new IOException("no such program");
          }
          // Only an interrupt ends the others.
          new CountDownLatch(1).await();
        });

    EvaluationResult<SkyValue> result =
        evaluate(keys, /* parallelism= */ 2, /* keepGoing= */ false, allReady);

    assertThat(result.getError().getException()).hasMessageThat().contains("no such program");
    // No program outlives the evaluation, as it could write to the directory of the next fetch.
    assertThat(running.get()).isEqualTo(0);

    // The stopped fetches didn't fail, so they can be done again.
    setProgram(running, unused -> {});
    ImmutableList<SkyKey> stoppedKeys =
        keys.stream()
            .filter(
                key ->
                    !((RepositoryName) key.argument()).getName().endsWith("+" + failedRepo.get()))
            .collect(toImmutableList());
    assertThat(stoppedKeys).hasSize(4);
    result =
        evaluate(
            stoppedKeys, /* parallelism= */ 2, /* keepGoing= */ false, new CountDownLatch(0));
    assertThat(result.hasError()).isFalse();
  }

  @Test
  public void execute_interrupt_stopsProgramsAndAllowsRefetch() throws Exception {
    ImmutableList<SkyKey> keys = defineExecutingRepos(5, "ctx.execute([ctx.original_name])");
    CountDownLatch allReady = new CountDownLatch(5);
    AtomicInteger running = new AtomicInteger();
    AtomicReference<Thread> threadToInterrupt = new AtomicReference<>(Thread.currentThread());
    setProgram(
        running,
        unused -> {
          awaitReady(allReady);
          // Another program can start before it is stopped too. It must not interrupt the refetch.
          Thread thread = threadToInterrupt.getAndSet(null);
          if (thread != null) {
            thread.interrupt();
          }
          new CountDownLatch(1).await();
        });

    // One program is running and the others wait until they may start.
    assertThrows(
        InterruptedException.class,
        () -> evaluate(keys, /* parallelism= */ 1, /* keepGoing= */ true, allReady));
    assertThat(running.get()).isEqualTo(0);

    setProgram(running, unused -> {});
    EvaluationResult<SkyValue> result =
        evaluate(keys, /* parallelism= */ 1, /* keepGoing= */ true, new CountDownLatch(0));
    assertThat(result.hasError()).isFalse();
  }

  @Test
  public void execute_skyframeRestarts_runsEachProgramOnce() throws Exception {
    // Reading a label needs a Skyframe restart too.
    ImmutableList<SkyKey> keys =
        defineExecutingRepos(
            3,
            "ctx.execute(['first'])",
            "ctx.read(Label('//:' + ctx.original_name + '.txt'))",
            "ctx.execute(['second'])");
    for (int i = 0; i < 3; i++) {
      scratch.file(rootPath.getRelative("repo" + i + ".txt").getPathString());
    }
    CountDownLatch allReady = new CountDownLatch(3);
    AtomicInteger first = new AtomicInteger();
    AtomicInteger second = new AtomicInteger();
    setProgram(
        new AtomicInteger(),
        name -> {
          awaitReady(allReady);
          (name.equals("first") ? first : second).incrementAndGet();
        });

    EvaluationResult<SkyValue> result =
        evaluate(keys, /* parallelism= */ 1, /* keepGoing= */ true, allReady);

    assertThat(result.hasError()).isFalse();
    assertThat(first.get()).isEqualTo(3);
    assertThat(second.get()).isEqualTo(3);
  }

  @Test
  public void execute_stateDroppedUnderMemoryPressure_fetchesAgain() throws Exception {
    ImmutableList<SkyKey> keys = defineExecutingRepos(1, "ctx.execute([ctx.original_name])");
    AtomicReference<UnnecessaryTemporaryStateDropper> dropper = new AtomicReference<>();
    AtomicInteger started = new AtomicInteger();
    AtomicInteger running = new AtomicInteger();
    AtomicInteger maxRunning = new AtomicInteger();
    setProgram(
        running,
        unused -> {
          maxRunning.accumulateAndGet(running.get(), Math::max);
          if (started.incrementAndGet() == 1) {
            // Dropping the state waits for this program to end, so it can't happen here.
            Thread.startVirtualThread(() -> dropper.get().drop());
            new CountDownLatch(1).await();
          }
        });

    EvaluationResult<SkyValue> result =
        evaluate(
            keys,
            /* parallelism= */ 1,
            /* keepGoing= */ true,
            new CountDownLatch(0),
            new UnnecessaryTemporaryStateDropperReceiver() {
              @Override
              public void onEvaluationStarted(UnnecessaryTemporaryStateDropper newDropper) {
                dropper.set(newDropper);
              }

              @Override
              public void onEvaluationFinished() {}
            });

    assertThat(result.hasError()).isFalse();
    assertThat(started.get()).isEqualTo(2);
    assertThat(maxRunning.get()).isEqualTo(1);
  }

  @Test
  public void loadRepositoryNotDefined() throws Exception {
    // WORKSPACE is empty
    scratch.overwriteFile(rootPath.getRelative("MODULE.bazel").getPathString(), "");

    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key = RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("foo"));
    // Make it be evaluated every time, as we are testing evaluation.
    differencer.invalidate(ImmutableSet.of(key));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);
    assertThat(result.hasError()).isFalse();
    RepositoryDirectoryValue repositoryDirectoryValue = (RepositoryDirectoryValue) result.get(key);
    assertThat(repositoryDirectoryValue).isInstanceOf(Failure.class);
    assertThat(((Failure) repositoryDirectoryValue).errorMsg())
        .contains("Repository '@@foo' is not defined");
  }

  @Test
  public void loadInvisibleRepository() throws Exception {
    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key =
        RepositoryDirectoryValue.key(
            RepositoryName.createUnvalidated("foo")
                .toNonVisible(RepositoryName.createUnvalidated("fake_owner_repo")));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);

    assertThat(result.hasError()).isFalse();
    RepositoryDirectoryValue repositoryDirectoryValue = (RepositoryDirectoryValue) result.get(key);
    assertThat(repositoryDirectoryValue).isInstanceOf(Failure.class);
    assertThat(((Failure) repositoryDirectoryValue).errorMsg())
        .contains("No repository visible as '@foo' from repository '@@fake_owner_repo'");
  }

  @Test
  public void loadInvisibleRepositoryFromMain() throws Exception {
    // Create the WORKSPACE file to trigger error message for WORKSPACE deprecation.
    scratch.file(rootPath.getRelative("WORKSPACE").getPathString());
    StoredEventHandler eventHandler = new StoredEventHandler();
    SkyKey key =
        RepositoryDirectoryValue.key(
            RepositoryName.createUnvalidated("foo").toNonVisible(RepositoryName.MAIN));
    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setKeepGoing(false)
            .setParallelism(8)
            .setEventHandler(eventHandler)
            .build();
    EvaluationResult<SkyValue> result =
        evaluator.evaluate(ImmutableList.of(key), evaluationContext);

    assertThat(result.hasError()).isFalse();
    RepositoryDirectoryValue repositoryDirectoryValue = (RepositoryDirectoryValue) result.get(key);
    assertThat(repositoryDirectoryValue).isInstanceOf(Failure.class);
    assertThat(((Failure) repositoryDirectoryValue).errorMsg())
        .contains("No repository visible as '@foo' from main repository");
  }
}
