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
import static java.util.concurrent.TimeUnit.SECONDS;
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
import com.google.devtools.build.lib.bazel.repository.cache.DownloadCache;
import com.google.devtools.build.lib.bazel.repository.cache.LocalRepoContentsCache;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.bazel.repository.downloader.Downloader;
import com.google.devtools.build.lib.bazel.repository.downloader.HttpDownloader;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.ExtendedEventHandler.FetchProgress;
import com.google.devtools.build.lib.events.StoredEventHandler;
import com.google.devtools.build.lib.packages.PackageLoadingListener;
import com.google.devtools.build.lib.pkgcache.PathPackageLocator;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue.Failure;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue.Success;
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
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.skyframe.EvaluationContext;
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
import java.util.concurrent.atomic.AtomicBoolean;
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
  private SingleExtensionEvalFunction singleExtensionEvalFunction;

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

    singleExtensionEvalFunction =
        new SingleExtensionEvalFunction(
            directories,
            new HiddenLockfileCache(directories.getOutputBase()),
            ImmutableMap::of,
            ImmutableMap::of);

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
                .put(SkyFunctions.SINGLE_EXTENSION_EVAL, singleExtensionEvalFunction)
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

  /** What a download does once it has started. */
  @FunctionalInterface
  private interface DownloadBody {
    void run(String fileName) throws IOException, InterruptedException;
  }

  /** Lets repo rules and module extensions download files that contain a BUILD file's text. */
  private void setDownloader(DownloadBody body) {
    Downloader downloader =
        (urls,
            headers,
            credentials,
            checksum,
            canonicalId,
            output,
            eventHandler,
            clientEnv,
            type,
            context) -> {
          body.run(urls.getFirst().getPath().substring(1));
          FileSystemUtils.writeContentAsLatin1(output, "# downloaded");
        };
    DownloadManager downloadManager =
        new DownloadManager(
            new DownloadCache(), downloader, new HttpDownloader(), new StoredEventHandler());
    delegatorFunction.setDownloadManager(downloadManager);
    singleExtensionEvalFunction.setDownloadManager(downloadManager);
  }

  /** Defines the repos 'repo0' to 'repoN', which each download the file of the same name. */
  private ImmutableList<SkyKey> defineDownloadingRepos(int count) throws Exception {
    scratch.file(rootPath.getRelative("BUILD").getPathString());
    scratch.file(
        rootPath.getRelative("repo_rule.bzl").getPathString(),
        "def _impl(ctx):",
        "    ctx.download('https://example.com/' + ctx.original_name, 'BUILD')",
        "http_repo = repository_rule(implementation = _impl)");
    StringBuilder moduleFile =
        new StringBuilder("http_repo = use_repo_rule('//:repo_rule.bzl', 'http_repo')\n");
    ImmutableList.Builder<SkyKey> keys = ImmutableList.builder();
    for (int i = 0; i < count; i++) {
      moduleFile.append("http_repo(name = 'repo%d')\n".formatted(i));
      keys.add(
          RepositoryDirectoryValue.key(
              RepositoryName.createUnvalidated("+http_repo+repo" + i)));
    }
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(), moduleFile.toString());
    return keys.build();
  }

  private EvaluationResult<SkyValue> evaluateWithOneThread(ImmutableList<SkyKey> keys)
      throws InterruptedException {
    return evaluateWithOneThread(keys, /* keepGoing= */ true);
  }

  private EvaluationResult<SkyValue> evaluateWithOneThread(
      ImmutableList<SkyKey> keys, boolean keepGoing) throws InterruptedException {
    return evaluator.evaluate(
        keys,
        EvaluationContext.newBuilder()
            .setKeepGoing(keepGoing)
            .setParallelism(1)
            .setEventHandler(new StoredEventHandler())
            .build());
  }

  /** Waits until as many downloads as the latch counts are running at the same time. */
  private static void awaitOthers(CountDownLatch started) throws IOException, InterruptedException {
    started.countDown();
    if (!started.await(30, SECONDS)) {
      // The downloads after this one needn't wait as well.
      while (started.getCount() > 0) {
        started.countDown();
      }
      throw new IOException("the other downloads didn't start");
    }
  }

  @Test
  public void download_oneThread_reposDownloadAtTheSameTime() throws Exception {
    ImmutableList<SkyKey> keys = defineDownloadingRepos(3);
    CountDownLatch started = new CountDownLatch(3);
    setDownloader(unused -> awaitOthers(started));

    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys);

    assertThat(result.hasError()).isFalse();
    for (SkyKey key : keys) {
      assertThat(((Success) result.get(key)).root().getRelative("BUILD").exists()).isTrue();
    }
  }

  @Test
  public void download_oneThread_failureDoesNotAffectOtherRepos() throws Exception {
    ImmutableList<SkyKey> keys = defineDownloadingRepos(3);
    CountDownLatch started = new CountDownLatch(3);
    setDownloader(
        fileName -> {
          awaitOthers(started);
          if (fileName.equals("repo0")) {
            throw new IOException("no such file");
          }
        });

    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys);

    assertThat(result.getError(keys.get(0)).getException())
        .hasMessageThat()
        .contains("no such file");
    assertThat(result.get(keys.get(1))).isInstanceOf(Success.class);
    assertThat(result.get(keys.get(2))).isInstanceOf(Success.class);
  }

  @Test
  public void download_oneThread_noKeepGoing_failureStopsOtherDownloads() throws Exception {
    ImmutableList<SkyKey> keys = defineDownloadingRepos(3);
    CountDownLatch started = new CountDownLatch(3);
    CountDownLatch interrupted = new CountDownLatch(2);
    setDownloader(
        fileName -> {
          try {
            awaitOthers(started);
            if (fileName.equals("repo0")) {
              throw new IOException("no such file");
            }
            // Only an interrupt ends this early.
            SECONDS.sleep(60);
          } catch (InterruptedException e) {
            interrupted.countDown();
            throw e;
          }
        });

    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys, /* keepGoing= */ false);

    assertThat(result.getError().getException()).hasMessageThat().contains("no such file");
    // No download outlives the evaluation, as it would write to the directory of the next fetch.
    assertThat(interrupted.getCount()).isEqualTo(0);

    // The stopped fetches didn't fail, so they can be done again.
    setDownloader(unused -> {});
    result = evaluateWithOneThread(keys.subList(1, 3), /* keepGoing= */ false);
    assertThat(result.hasError()).isFalse();
  }

  @Test
  public void download_oneThread_interruptStopsDownloadsAndAllowsRefetch() throws Exception {
    ImmutableList<SkyKey> keys = defineDownloadingRepos(3);
    CountDownLatch started = new CountDownLatch(3);
    CountDownLatch interrupted = new CountDownLatch(3);
    Thread evaluatingThread = Thread.currentThread();
    AtomicBoolean interruptSent = new AtomicBoolean();
    setDownloader(
        unused -> {
          try {
            awaitOthers(started);
            if (interruptSent.compareAndSet(false, true)) {
              evaluatingThread.interrupt();
            }
            new CountDownLatch(1).await();
          } finally {
            interrupted.countDown();
          }
        });

    assertThrows(InterruptedException.class, () -> evaluateWithOneThread(keys));
    // No download outlives the evaluation, as it would write to the directory of the next fetch.
    assertThat(interrupted.getCount()).isEqualTo(0);

    setDownloader(unused -> {});
    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys);
    assertThat(result.hasError()).isFalse();
  }

  @Test
  public void download_oneThread_extensionsDownloadAtTheSameTime() throws Exception {
    scratch.file(rootPath.getRelative("BUILD").getPathString());
    scratch.file(
        rootPath.getRelative("ext.bzl").getPathString(),
        "def _repo_impl(ctx):",
        "    ctx.file('BUILD', ctx.attr.content)",
        "_repo = repository_rule(implementation = _repo_impl, attrs = {'content': attr.string()})",
        "def _ext_impl(ctx):",
        "    ctx.download('https://example.com/ext', 'file')",
        "    _repo(name = 'repo', content = ctx.read('file'))",
        "ext1 = module_extension(implementation = _ext_impl)",
        "ext2 = module_extension(implementation = _ext_impl)",
        "ext3 = module_extension(implementation = _ext_impl)");
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "ext1 = use_extension('//:ext.bzl', 'ext1')",
        "use_repo(ext1, repo1 = 'repo')",
        "ext2 = use_extension('//:ext.bzl', 'ext2')",
        "use_repo(ext2, repo2 = 'repo')",
        "ext3 = use_extension('//:ext.bzl', 'ext3')",
        "use_repo(ext3, repo3 = 'repo')");
    CountDownLatch started = new CountDownLatch(3);
    setDownloader(unused -> awaitOthers(started));

    ImmutableList<SkyKey> keys =
        ImmutableList.of(
            RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("+ext1+repo")),
            RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("+ext2+repo")),
            RepositoryDirectoryValue.key(RepositoryName.createUnvalidated("+ext3+repo")));
    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys);

    assertThat(result.hasError()).isFalse();
    for (SkyKey key : keys) {
      assertThat(
              FileSystemUtils.readContentAsLatin1(
                  ((Success) result.get(key)).root().getRelative("BUILD")))
          .isEqualTo("# downloaded");
    }
  }

  @Test
  public void download_oneThread_limitsDownloads() throws Exception {
    // Once no more fetch may wait without a thread, the only thread waits for one more download.
    int limit = DownloadManager.MAX_YIELDED_FETCHES + 1;
    ImmutableList<SkyKey> keys = defineDownloadingRepos(limit + 50);
    CountDownLatch started = new CountDownLatch(limit);
    AtomicInteger running = new AtomicInteger();
    AtomicInteger maxRunning = new AtomicInteger();
    setDownloader(
        unused -> {
          maxRunning.accumulateAndGet(running.incrementAndGet(), Math::max);
          awaitOthers(started);
          // Gives a download over the limit the time to start.
          Thread.sleep(100);
          running.decrementAndGet();
        });

    EvaluationResult<SkyValue> result = evaluateWithOneThread(keys);

    assertThat(result.hasError()).isFalse();
    assertThat(maxRunning.get()).isEqualTo(limit);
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
