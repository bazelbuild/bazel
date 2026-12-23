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
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileStateKey;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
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
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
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

  /**
   * What runs once, just before the given file is written or renamed. This lets another server act
   * at a fixed point of a fetch.
   */
  private final Map<PathFragment, FetchAction> beforeWrite = new ConcurrentHashMap<>();

  private final Map<PathFragment, FetchAction> beforeRename = new ConcurrentHashMap<>();

  private interface FetchAction {
    void run() throws IOException;
  }

  /** The Skyframe state of a server. */
  private record Server(MemoizingEvaluator evaluator, RecordingDifferencer differencer) {}

  @Override
  protected FileSystem createFileSystem() {
    return new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256) {
      @Override
      public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
          throws IOException {
        runOnce(beforeWrite, path);
        return super.getOutputStream(path, append, internal);
      }

      @Override
      public void renameTo(PathFragment sourcePath, PathFragment targetPath) throws IOException {
        runOnce(beforeRename, sourcePath);
        super.renameTo(sourcePath, targetPath);
      }

      private void runOnce(Map<PathFragment, FetchAction> actions, PathFragment path)
          throws IOException {
        FetchAction action = actions.remove(path);
        if (action != null) {
          action.run();
        }
      }
    };
  }

  @Before
  public void setupDelegator() throws Exception {
    rootPath = scratch.dir("/outputbase");
    Server server = setUpServer(rootPath, new LocalRepoContentsCache());
    evaluator = server.evaluator();
    differencer = server.differencer();
    overrideDirectory = scratch.dir("/foo");
    scratch.file("/foo/REPO.bazel");
  }

  /** Sets up a server whose output base is also its workspace. */
  private Server setUpServer(Path rootPath, LocalRepoContentsCache repoContentsCache)
      throws Exception {
    scratch.file(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "module(name='test',version='0.1')",
        "bazel_dep(name='bazel_tools',version='1.0')");
    BlazeDirectories directories =
        new BlazeDirectories(
            new ServerDirectories(rootPath, rootPath, rootPath),
            rootPath,
            TestConstants.PRODUCT_NAME);
    RepositoryFetchFunction delegatorFunction =
        new RepositoryFetchFunction(
            ImmutableMap::of, ImmutableMap::of, directories, repoContentsCache);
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
    RecordingDifferencer differencer = new SequencedRecordingDifferencer();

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
    MemoizingEvaluator evaluator =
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
    return new Server(evaluator, differencer);
  }

  private static final RepositoryName CACHED_REPO =
      RepositoryName.createUnvalidated("+cached_repo+cached");

  /** Sets up a server with the given output base that defines {@link #CACHED_REPO}. */
  private Server setUpServerWithCachedRepo(Path rootPath, Path cachePath) throws Exception {
    var repoContentsCache = new LocalRepoContentsCache();
    repoContentsCache.setPath(cachePath);
    Server server = setUpServer(rootPath, repoContentsCache);
    scratch.file(rootPath.getRelative("BUILD").getPathString());
    scratch.file(
        rootPath.getRelative("cached_repo.bzl").getPathString(),
        "def _impl(repo_ctx):",
        "    repo_ctx.file('BUILD')",
        "    return repo_ctx.repo_metadata(reproducible = True)",
        "cached_repo = repository_rule(implementation = _impl)");
    scratch.overwriteFile(
        rootPath.getRelative("MODULE.bazel").getPathString(),
        "cached_repo = use_repo_rule('//:cached_repo.bzl', 'cached_repo')",
        "cached_repo(name = 'cached')");
    return server;
  }

  /** Fetches {@link #CACHED_REPO} and returns its directory. */
  private static Path fetchCachedRepo(Server server) throws InterruptedException {
    SkyKey key = RepositoryDirectoryValue.key(CACHED_REPO);
    EvaluationResult<SkyValue> result =
        server
            .evaluator()
            .evaluate(
                ImmutableList.of(key),
                EvaluationContext.newBuilder()
                    .setKeepGoing(false)
                    .setParallelism(8)
                    .setEventHandler(new StoredEventHandler())
                    .build());
    assertThat(result.hasError()).isFalse();
    return ((Success) result.get(key)).root().asPath();
  }

  /** Returns the contents directories of all entries in the cache. */
  private static ImmutableList<Path> cacheEntries(Path cachePath) throws IOException {
    var entries = ImmutableList.<Path>builder();
    for (Path entryDir : cachePath.getDirectoryEntries()) {
      if (entryDir.getBaseName().startsWith("_")) {
        continue;
      }
      for (Path file : entryDir.getDirectoryEntries()) {
        if (file.getBaseName().endsWith(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX)) {
          entries.add(
              file.replaceName(
                  file.getBaseName().replace(LocalRepoContentsCache.RECORDED_INPUTS_SUFFIX, "")));
        }
      }
    }
    return entries.build();
  }

  private static PathFragment repoDirectory(Path rootPath) {
    return rootPath.getRelative("external/" + CACHED_REPO.getName()).asFragment();
  }

  private static PathFragment markerFile(Path rootPath) {
    return rootPath.getRelative("external/@" + CACHED_REPO.getName() + ".marker").asFragment();
  }

  /** Returns an action in which another server fetches {@link #CACHED_REPO}. */
  private FetchAction fetchInAnotherServer(Path cachePath, AtomicReference<Path> fetchedRepo)
      throws Exception {
    Server server = setUpServerWithCachedRepo(scratch.dir("/other_outputbase"), cachePath);
    return () -> {
      try {
        fetchedRepo.set(fetchCachedRepo(server));
      } catch (InterruptedException e) {
        throw new InterruptedIOException(e.getMessage());
      }
    };
  }

  @Test
  public void fetch_usesTheEntryThatAnotherServerAddedDuringTheFetch() throws Exception {
    Path cachePath = scratch.dir("/repo_contents_cache");
    Path rootPath = scratch.dir("/cached_outputbase");
    Server server = setUpServerWithCachedRepo(rootPath, cachePath);
    var otherRepo = new AtomicReference<Path>();
    beforeWrite.put(
        repoDirectory(rootPath).getRelative("BUILD"), fetchInAnotherServer(cachePath, otherRepo));

    Path repo = fetchCachedRepo(server);

    assertThat(otherRepo.get()).isNotNull();
    assertThat(cacheEntries(cachePath)).hasSize(1);
    assertThat(repo.resolveSymbolicLinks()).isEqualTo(cacheEntries(cachePath).getFirst());
    assertThat(otherRepo.get().resolveSymbolicLinks())
        .isEqualTo(cacheEntries(cachePath).getFirst());
    assertThat(repo.getRelative("BUILD").exists()).isTrue();
    assertThat(fileSystem.getPath(markerFile(rootPath)).exists()).isFalse();
  }

  @Test
  public void fetch_addsAnEntryIfAnotherServerAddsOneJustBeforeTheMove() throws Exception {
    Path cachePath = scratch.dir("/repo_contents_cache");
    Path rootPath = scratch.dir("/cached_outputbase");
    Server server = setUpServerWithCachedRepo(rootPath, cachePath);
    var otherRepo = new AtomicReference<Path>();
    // Moving the marker file is the first step of the move into the cache.
    beforeRename.put(markerFile(rootPath), fetchInAnotherServer(cachePath, otherRepo));

    Path repo = fetchCachedRepo(server);

    assertThat(cacheEntries(cachePath))
        .containsExactly(repo.resolveSymbolicLinks(), otherRepo.get().resolveSymbolicLinks());
    assertThat(repo.getRelative("BUILD").exists()).isTrue();
    assertThat(otherRepo.get().getRelative("BUILD").exists()).isTrue();
  }

  @Test
  public void forcedFetch_addsAnEntryEvenIfAnotherServerAddedOneDuringTheFetch() throws Exception {
    Path cachePath = scratch.dir("/repo_contents_cache");
    Path rootPath = scratch.dir("/cached_outputbase");
    Server server = setUpServerWithCachedRepo(rootPath, cachePath);
    RepositoryDirectoryValue.FORCE_FETCH.set(server.differencer(), "forced");
    var otherRepo = new AtomicReference<Path>();
    beforeWrite.put(
        repoDirectory(rootPath).getRelative("BUILD"), fetchInAnotherServer(cachePath, otherRepo));

    Path repo = fetchCachedRepo(server);

    assertThat(cacheEntries(cachePath))
        .containsExactly(repo.resolveSymbolicLinks(), otherRepo.get().resolveSymbolicLinks());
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
