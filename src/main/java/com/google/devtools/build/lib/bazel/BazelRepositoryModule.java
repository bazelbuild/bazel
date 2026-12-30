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

package com.google.devtools.build.lib.bazel;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableMap.toImmutableMap;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.CharMatcher;
import com.google.common.base.Preconditions;
import com.google.common.base.Supplier;
import com.google.common.base.Suppliers;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.authandtls.AuthAndTLSOptions;
import com.google.devtools.build.lib.authandtls.GoogleAuthUtils;
import com.google.devtools.build.lib.authandtls.StaticCredentials;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperCredentials;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperEnvironment;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialHelperProvider;
import com.google.devtools.build.lib.authandtls.credentialhelper.CredentialModule;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.BazelFetchAllFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelLockFileFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModTidyFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModuleInspectorFunction;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModuleResolutionFunction;
import com.google.devtools.build.lib.bazel.bzlmod.HiddenLockfileCache;
import com.google.devtools.build.lib.bazel.bzlmod.LocalPathRepoSpecs;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleExtensionRepoMappingEntriesFunction;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleFileFunction;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleOverride;
import com.google.devtools.build.lib.bazel.bzlmod.NonRegistryOverride;
import com.google.devtools.build.lib.bazel.bzlmod.RegistryFactoryImpl;
import com.google.devtools.build.lib.bazel.bzlmod.RegistryFunction;
import com.google.devtools.build.lib.bazel.bzlmod.RepoSpecFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionEvalFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionUsagesFunction;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionValue;
import com.google.devtools.build.lib.bazel.bzlmod.VendorFileFunction;
import com.google.devtools.build.lib.bazel.bzlmod.VendorManager;
import com.google.devtools.build.lib.bazel.bzlmod.YankedVersionsFunction;
import com.google.devtools.build.lib.bazel.bzlmod.YankedVersionsUtil;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.BazelModRegistrationsFunction;
import com.google.devtools.build.lib.bazel.commands.FetchCommand;
import com.google.devtools.build.lib.bazel.commands.ModCommand;
import com.google.devtools.build.lib.bazel.commands.VendorCommand;
import com.google.devtools.build.lib.bazel.repository.RepoDefinitionFunction;
import com.google.devtools.build.lib.bazel.repository.RepoMetadataRequirements;
import com.google.devtools.build.lib.bazel.repository.RepositoryFetchFunction;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.BazelCompatibilityMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.CheckDirectDepsMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.LockfileMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.RepositoryOverride;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.RequireRepoExtensionMetadataMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryUtils;
import com.google.devtools.build.lib.bazel.repository.cache.RepositoryCache;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.bazel.repository.downloader.UrlRewriter;
import com.google.devtools.build.lib.bazel.repository.downloader.UrlRewriterParseException;
import com.google.devtools.build.lib.bazel.repository.starlark.StarlarkRepositoryModule;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.pkgcache.PackageOptions;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.remote.RemoteExternalOverlayFileSystem;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.InfoItem;
import com.google.devtools.build.lib.runtime.ProcessWrapper;
import com.google.devtools.build.lib.runtime.RemoteRepoContentsCache;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.runtime.RepositoryRemoteHelpersFactory;
import com.google.devtools.build.lib.runtime.ServerBuilder;
import com.google.devtools.build.lib.runtime.WorkspaceBuilder;
import com.google.devtools.build.lib.server.ExecLock;
import com.google.devtools.build.lib.server.FailureDetails.ExternalRepository;
import com.google.devtools.build.lib.server.FailureDetails.ExternalRepository.Code;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.skyframe.MutableSupplier;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.skyframe.PrecomputedValue.Injected;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.starlarkbuildapi.repository.RepositoryBootstrap;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.InterruptedFailureDetails;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.MemoizingEvaluator;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsParsingResult;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.net.URISyntaxException;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Collectors;
import javax.annotation.Nullable;

/** Adds support for fetching external code. */
public class BazelRepositoryModule extends BlazeModule {
  // Default location (relative to output user root) of the repository cache.
  public static final String DEFAULT_CACHE_LOCATION = "cache/repos/v1";

  // Default list of registries.
  public static final ImmutableList<String> DEFAULT_REGISTRIES =
      ImmutableList.of("https://bcr.bazel.build");
  public static final ImmutableMap<String, ImmutableList<String>> DEFAULT_MODULE_MIRRORS =
      ImmutableMap.of();

  private final RepositoryCache repositoryCache = new RepositoryCache();
  private final MutableSupplier<ImmutableMap<String, String>> repoEnvSupplier =
      new MutableSupplier<>();
  private final MutableSupplier<ImmutableMap<String, String>> nonstrictRepoEnvSupplier =
      new MutableSupplier<>();
  private boolean fetchDisabled = false;
  private ImmutableMap<String, PathFragment> overrides = ImmutableMap.of();
  private ImmutableMap<String, PathFragment> injections = ImmutableMap.of();
  private ImmutableMap<String, ModuleOverride> moduleOverrides = ImmutableMap.of();
  private ImmutableMap<String, PathFragment> moduleInjections = ImmutableMap.of();
  private FileSystem filesystem;
  private ImmutableList<String> registries;
  private ImmutableMap<String, ImmutableList<String>> moduleMirrors;
  private ImmutableSet<String> watchedRegistries;
  private final AtomicBoolean ignoreDevDeps = new AtomicBoolean(false);
  private CheckDirectDepsMode checkDirectDepsMode = CheckDirectDepsMode.WARNING;
  private BazelCompatibilityMode bazelCompatibilityMode = BazelCompatibilityMode.ERROR;
  private LockfileMode bazelLockfileMode = LockfileMode.UPDATE;
  private RequireRepoExtensionMetadataMode requireRepoExtensionMetadataMode =
      RequireRepoExtensionMetadataMode.FALSE;
  private Clock clock;
  private Instant lastRegistryInvalidation = Instant.EPOCH;

  private Optional<Path> vendorDirectory = Optional.empty();
  private List<String> allowedYankedVersions = ImmutableList.of();
  private RepositoryFetchFunction repositoryFetchFunction;
  private HiddenLockfileCache hiddenLockfileCache;
  private SingleExtensionEvalFunction singleExtensionEvalFunction;
  private ModuleFileFunction moduleFileFunction;
  private RepoSpecFunction repoSpecFunction;
  private YankedVersionsFunction yankedVersionsFunction;

  /** Null until {@link #beforeCommand} has run, which an earlier module can prevent by failing. */
  @Nullable private SkyframeExecutor skyframeExecutor;

  private final VendorCommand vendorCommand = new VendorCommand(nonstrictRepoEnvSupplier);

  @Nullable private CredentialModule credentialModule;

  private ImmutableMap<String, NonRegistryOverride> builtinModules = null;

  public BazelRepositoryModule() {}

  @VisibleForTesting
  public BazelRepositoryModule(ImmutableMap<String, NonRegistryOverride> builtinModules) {
    this.builtinModules = builtinModules;
  }

  private static DetailedExitCode detailedExitCode(String message, ExternalRepository.Code code) {
    return DetailedExitCode.of(
        FailureDetail.newBuilder()
            .setMessage(message)
            .setExternalRepository(ExternalRepository.newBuilder().setCode(code))
            .build());
  }

  private static class RepositoryCacheInfoItem extends InfoItem {
    private final RepositoryCache repositoryCache;

    RepositoryCacheInfoItem(RepositoryCache repositoryCache) {
      super("repository_cache", "The location of the repository download cache used");
      this.repositoryCache = repositoryCache;
    }

    @Override
    public byte[] get(
        Supplier<BuildConfigurationValue> configurationSupplier, CommandEnvironment env)
        throws AbruptExitException, InterruptedException {
      return print(repositoryCache.getPath());
    }
  }

  @Override
  public void serverInit(OptionsParsingResult startupOptions, ServerBuilder builder) {
    builder.addCommands(new FetchCommand());
    builder.addCommands(new ModCommand());
    builder.addCommands(vendorCommand);
    builder.addInfoItems(new RepositoryCacheInfoItem(repositoryCache));
  }

  @Override
  public void workspaceInit(
      BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
    builder.allowExternalRepositories(true);
    builder.setRepoContentsCachePathSupplier(
        repositoryCache.getRepoContentsCache()::getEntriesPath);
    repositoryCache
        .getRepoContentsCache()
        .setExternalRepoDir(
            directories.getOutputBase().getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION));

    repositoryFetchFunction =
        new RepositoryFetchFunction(
            repoEnvSupplier,
            nonstrictRepoEnvSupplier,
            directories,
            repositoryCache.getRepoContentsCache());
    hiddenLockfileCache = new HiddenLockfileCache(directories.getOutputBase());
    singleExtensionEvalFunction =
        new SingleExtensionEvalFunction(
            directories, hiddenLockfileCache, repoEnvSupplier, nonstrictRepoEnvSupplier);

    if (builtinModules == null) {
      builtinModules = ModuleFileFunction.getBuiltinModules();
    }

    moduleFileFunction =
        new ModuleFileFunction(
            runtime.getRuleClassProvider().getBazelStarlarkEnvironment(),
            directories.getWorkspace(),
            builtinModules);
    repoSpecFunction = new RepoSpecFunction();
    yankedVersionsFunction = new YankedVersionsFunction();

    builder
        .addSkyFunction(SkyFunctions.REPOSITORY_DIRECTORY, repositoryFetchFunction)
        .addSkyFunction(SkyFunctions.MODULE_FILE, moduleFileFunction)
        .addSkyFunction(SkyFunctions.BAZEL_DEP_GRAPH, new BazelDepGraphFunction())
        .addSkyFunction(
            SkyFunctions.BAZEL_LOCK_FILE, new BazelLockFileFunction(directories.getWorkspace()))
        .addSkyFunction(SkyFunctions.BAZEL_FETCH_ALL, new BazelFetchAllFunction())
        .addSkyFunction(SkyFunctions.BAZEL_MOD_TIDY, new BazelModTidyFunction())
        .addSkyFunction(SkyFunctions.BAZEL_MOD_REGISTRATIONS, new BazelModRegistrationsFunction())
        .addSkyFunction(SkyFunctions.BAZEL_MODULE_INSPECTION, new BazelModuleInspectorFunction())
        .addSkyFunction(SkyFunctions.BAZEL_MODULE_RESOLUTION, new BazelModuleResolutionFunction())
        .addSkyFunction(SkyFunctions.SINGLE_EXTENSION, new SingleExtensionFunction())
        .addSkyFunction(SkyFunctions.SINGLE_EXTENSION_EVAL, singleExtensionEvalFunction)
        .addSkyFunction(SkyFunctions.SINGLE_EXTENSION_USAGES, new SingleExtensionUsagesFunction())
        .addSkyFunction(
            SkyFunctions.REGISTRY,
            new RegistryFunction(
                new RegistryFactoryImpl(nonstrictRepoEnvSupplier, directories.getWorkspace()),
                directories.getWorkspace()))
        .addSkyFunction(SkyFunctions.REPO_SPEC, repoSpecFunction)
        .addSkyFunction(SkyFunctions.YANKED_VERSIONS, yankedVersionsFunction)
        .addSkyFunction(
            SkyFunctions.VENDOR_FILE,
            new VendorFileFunction(runtime.getRuleClassProvider().getBazelStarlarkEnvironment()))
        .addSkyFunction(
            SkyFunctions.MODULE_EXTENSION_REPO_MAPPING_ENTRIES,
            new ModuleExtensionRepoMappingEntriesFunction());
    filesystem = runtime.getFileSystem();

    credentialModule = Preconditions.checkNotNull(runtime.getBlazeModule(CredentialModule.class));
  }

  public HiddenLockfileCache getHiddenLockfileCache() {
    return hiddenLockfileCache;
  }

  @Override
  public void initializeRuleClasses(ConfiguredRuleClassProvider.Builder builder) {
    builder.addStarlarkBootstrap(new RepositoryBootstrap(new StarlarkRepositoryModule()));
  }

  @Override
  public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
    skyframeExecutor = env.getSkyframeExecutor();
    DownloadManager downloadManager =
        new DownloadManager(
            repositoryCache.getDownloadCache(),
            env.getDownloaderDelegate(),
            env.getHttpDownloader(),
            env.getReporter());
    this.repositoryFetchFunction.setDownloadManager(downloadManager);
    this.moduleFileFunction.setDownloadManager(downloadManager);
    this.repoSpecFunction.setDownloadManager(downloadManager);
    this.yankedVersionsFunction.setDownloadManager(downloadManager);
    this.vendorCommand.setDownloadManager(downloadManager);

    repoEnvSupplier.set(env.getRepoEnv());
    nonstrictRepoEnvSupplier.set(env.getNonstrictRepoEnv());
    PackageOptions pkgOptions = env.getOptions().getOptions(PackageOptions.class);
    fetchDisabled = pkgOptions != null && !pkgOptions.getFetch();

    ProcessWrapper processWrapper = ProcessWrapper.fromCommandEnvironment(env);
    repositoryFetchFunction.setProcessWrapper(processWrapper);
    repositoryFetchFunction.setSyscallCache(env.getSyscallCache());
    singleExtensionEvalFunction.setProcessWrapper(processWrapper);
    singleExtensionEvalFunction.setDownloadManager(downloadManager);

    RepositoryOptions repoOptions = env.getOptions().getOptions(RepositoryOptions.class);
    requireRepoExtensionMetadataMode = RequireRepoExtensionMetadataMode.FALSE;
    if (repoOptions != null) {
      downloadManager.setDisableDownload(repoOptions.getDisableDownload());
      requireRepoExtensionMetadataMode = repoOptions.getRequireRepoExtensionMetadata();
      if (repoOptions.getRepositoryDownloaderRetries() >= 0) {
        downloadManager.setRetries(repoOptions.getRepositoryDownloaderRetries());
      }

      repositoryCache.getDownloadCache().setHardlink(repoOptions.getUseHardlinks());
      if (repoOptions.getExperimentalScaleTimeouts() > 0.0) {
        repositoryFetchFunction.setTimeoutScaling(repoOptions.getExperimentalScaleTimeouts());
        singleExtensionEvalFunction.setTimeoutScaling(repoOptions.getExperimentalScaleTimeouts());
      } else {
        env.getReporter()
            .handle(
                Event.warn(
                    "Ignoring request to scale timeouts for repositories by a non-positive"
                        + " factor"));
        repositoryFetchFunction.setTimeoutScaling(1.0);
        singleExtensionEvalFunction.setTimeoutScaling(1.0);
      }
      if (repoOptions.getRepositoryCache() != null) {
        repositoryCache.setPath(toPath(repoOptions.getRepositoryCache(), env));
      } else {
        repositoryCache.setPath(
            env.getDirectories()
                .getServerDirectories()
                .getOutputUserRoot()
                .getRelative(DEFAULT_CACHE_LOCATION));
      }
      // Note that the repo contents cache stuff has to happen _after_ the repo cache stuff, because
      // the specific settings about the repo contents cache might overwrite the repo cache
      // settings. In particular, if `--repo_contents_cache` is not set (it's null), we use whatever
      // default set by `repositoryCache.setPath(...)`.
      if (repoOptions.getRepoContentsCache() != null) {
        repositoryCache
            .getRepoContentsCache()
            .setPath(toPath(repoOptions.getRepoContentsCache(), env));
      }
      Path repoContentsCachePath = repositoryCache.getRepoContentsCache().getPath();
      if (repoContentsCachePath != null) {
        // Check that the repo contents cache directory, which is managed by a garbage collecting
        // idle task, does not contain the output base. Since the specified output base path may be
        // a symlink, we resolve it fully. Intermediate symlinks do not have to be checked as the
        // garbage collector ignores symlinks. We also resolve the repo contents cache directory,
        // where intermediate symlinks also don't matter since deletion only occurs under the fully
        // resolved path.
        Path resolvedOutputBase = env.getOutputBase();
        try {
          resolvedOutputBase = resolvedOutputBase.resolveSymbolicLinks();
        } catch (FileNotFoundException ignored) {
          // Will be created later.
        } catch (IOException e) {
          throw new AbruptExitException(
              detailedExitCode(
                  "could not resolve output base: %s".formatted(e.getMessage()),
                  Code.BAD_REPO_CONTENTS_CACHE),
              e);
        }
        Path resolvedRepoContentsCache = repoContentsCachePath;
        try {
          resolvedRepoContentsCache = resolvedRepoContentsCache.resolveSymbolicLinks();
        } catch (FileNotFoundException ignored) {
          // Will be created later.
        } catch (IOException e) {
          throw new AbruptExitException(
              detailedExitCode(
                  "could not resolve repo contents cache path: %s".formatted(e.getMessage()),
                  Code.BAD_REPO_CONTENTS_CACHE),
              e);
        }
        if (resolvedOutputBase.startsWith(resolvedRepoContentsCache)) {
          // This is dangerous as the repo contents cache GC may delete files in the output base.
          throw new AbruptExitException(
              detailedExitCode(
                  """
                  The output base [%s] is inside the repo contents cache [%s]. This can cause \
                  spurious failures. Disable the repo contents cache with `--repo_contents_cache=`, \
                  or specify `--repo_contents_cache=<path that doesn't contain the output base>`.
                  """
                      .formatted(resolvedOutputBase, resolvedRepoContentsCache),
                  Code.BAD_REPO_CONTENTS_CACHE));
        }
      }
      if (repoContentsCachePath != null
          && env.getWorkspace() != null
          && repoContentsCachePath.startsWith(env.getWorkspace())) {
        // Having the repo contents cache inside the main repo is very dangerous. During the
        // lifetime of a Bazel invocation, we treat files inside the main repo as immutable. This
        // can cause mysterious failures if we write files inside the main repo during the
        // invocation, as is often the case with the repo contents cache.
        // TODO: wyv@ - This is a crude check that disables some use cases (such as when the output
        //   base itself is inside the main repo). Investigate a better check.
        repositoryCache.getRepoContentsCache().setPath(null);
        throw new AbruptExitException(
            detailedExitCode(
                """
                The repo contents cache [%s] is inside the main repo [%s]. This can cause spurious \
                failures. Disable the repo contents cache with `--repo_contents_cache=`, or \
                specify `--repo_contents_cache=<path outside the main repo>`.
                """
                    .formatted(repoContentsCachePath, env.getWorkspace()),
                Code.BAD_REPO_CONTENTS_CACHE));
      }
      long minFreeSpace = repoOptions.getRepoContentsCacheGcMinFreeSpace();
      repositoryCache.getRepoContentsCache().setMinFreeSpace(minFreeSpace);
      downloadManager.setFreeSpaceCheck(
          repositoryCache.getRepoContentsCache()::freeSpaceDuringCommand);
      if (repositoryCache.getRepoContentsCache().isEnabled()) {
        long maxSize = repoOptions.getRepoContentsCacheGcMaxSize();
        repositoryCache
            .getRepoContentsCache()
            .setMeasureNewEntries(maxSize > 0 || minFreeSpace > 0);
        // Before startCommand, which fails on a full disk: these tasks are what frees space then.
        if (minFreeSpace > 0) {
          env.addIdleTask(
              repositoryCache.getRepoContentsCache().createFreeSpaceIdleTask(minFreeSpace));
        }
        if (maxSize > 0) {
          String warning = repositoryCache.getRepoContentsCache().sizeLimitWarning(maxSize);
          if (warning != null) {
            env.getReporter().handle(Event.warn(warning));
          }
          env.addIdleTask(repositoryCache.getRepoContentsCache().createSizeLimitIdleTask(maxSize));
        }
        env.addIdleTask(
            repositoryCache
                .getRepoContentsCache()
                .createGcIdleTask(
                    repoOptions.getRepoContentsCacheGcMaxAge(),
                    maxSize,
                    repoOptions.getRepoContentsCacheGcIdleDelay()));
      }
      try (SilentCloseable c =
          Profiler.instance()
              .profile(ProfilerTask.REPO_CACHE_GC_WAIT, "waiting to acquire repo cache lock")) {
        repositoryCache.getRepoContentsCache().startCommand();
      } catch (IOException e) {
        throw new AbruptExitException(
            detailedExitCode(
                """
                Could not acquire lock on the repo contents cache [%s]: %s. Disable the repo \
                contents cache with `--repo_contents_cache=`, or specify \
                `--repo_contents_cache=<path on a filesystem that supports file locks>`.
                """
                    .formatted(repoContentsCachePath, e.getMessage()),
                Code.BAD_REPO_CONTENTS_CACHE),
            e);
      } catch (InterruptedException e) {
        throw InterruptedFailureDetails.abruptExitException(
            "interrupted while waiting for the lock on the repo contents cache", e);
      }

      try {
        downloadManager.setNetrcCreds(
            UrlRewriter.newCredentialsFromNetrc(
                env.getClientEnv(), env.getDirectories().getWorkingDirectory()));
      } catch (UrlRewriterParseException e) {
        // If the credentials extraction failed, we're letting bazel try without credentials.
        env.getReporter()
            .handle(
                Event.warn(String.format("Error parsing the .netrc file: %s.", e.getMessage())));
      }
      try {
        UrlRewriter rewriter =
            UrlRewriter.getDownloaderUrlRewriter(
                env.getWorkspace(), repoOptions.getDownloaderConfigs());
        downloadManager.setUrlRewriter(rewriter);
      } catch (IOException | UrlRewriterParseException e) {
        // It's important that the build stops ASAP, because this config file may be required for
        // security purposes, and the build must not proceed ignoring it.
        String locationMsg =
            e instanceof UrlRewriterParseException parseException
                ? " at %s".formatted(parseException.getLocation())
                : "";
        throw new AbruptExitException(
            detailedExitCode(
                String.format(
                    "Failed to parse downloader config%s: %s", locationMsg, e.getMessage()),
                Code.BAD_DOWNLOADER_CONFIG));
      }

      try {
        AuthAndTLSOptions authAndTlsOptions = env.getOptions().getOptions(AuthAndTLSOptions.class);
        var credentialHelperEnvironment =
            CredentialHelperEnvironment.newBuilder()
                .setEventReporter(env.getReporter())
                .setWorkspacePath(env.getWorkspace())
                .setClientEnvironment(Suppliers.ofInstance(env.getClientEnv()))
                .setHelperExecutionTimeout(authAndTlsOptions.getCredentialHelperTimeout())
                .build();
        CredentialHelperProvider credentialHelperProvider =
            GoogleAuthUtils.newCredentialHelperProvider(
                credentialHelperEnvironment,
                env.getCommandLinePathFactory(),
                authAndTlsOptions.getCredentialHelpers());

        downloadManager.setCredentialFactory(
            headers -> {
              Preconditions.checkNotNull(headers);

              return new CredentialHelperCredentials(
                  credentialHelperProvider,
                  credentialHelperEnvironment,
                  credentialModule.getCredentialCache(),
                  Optional.of(new StaticCredentials(headers)));
            });
      } catch (IOException e) {
        env.getReporter().handle(Event.error(e.getMessage()));
        env.getBlazeModuleEnvironment()
            .exit(
                new AbruptExitException(
                    detailedExitCode(
                        "Error initializing credential helper", Code.CREDENTIALS_INIT_FAILURE)));
        return;
      }

      if (repoOptions.getExperimentalDistdir() != null) {
        downloadManager.setDistdir(
            repoOptions.getExperimentalDistdir().stream()
                .map(
                    path ->
                        path.isAbsolute()
                            ? filesystem.getPath(path)
                            : env.getBlazeWorkspace().getWorkspace().getRelative(path))
                .collect(Collectors.toList()));
      } else {
        downloadManager.setDistdir(ImmutableList.of());
      }

      if (repoOptions.getRepositoryOverrides() != null) {
        // To get the usual latest-wins semantics, we need a mutable map, as the builder
        // of an immutable map does not allow redefining the values of existing keys.
        // We use a LinkedHashMap to preserve the iteration order.
        Map<String, PathFragment> overrideMap = new LinkedHashMap<>();
        for (RepositoryOverride override : repoOptions.getRepositoryOverrides()) {
          if (override.path().isEmpty()) {
            overrideMap.remove(override.repositoryName());
            continue;
          }
          overrideMap.put(override.repositoryName(), getAbsolutePath(override.path(), env));
        }
        ImmutableMap<String, PathFragment> newOverrides = ImmutableMap.copyOf(overrideMap);
        if (!Maps.difference(overrides, newOverrides).areEqual()) {
          overrides = newOverrides;
        }
      } else {
        overrides = ImmutableMap.of();
      }

      if (repoOptions.getRepositoryInjections() != null) {
        Map<String, PathFragment> injectionMap = new LinkedHashMap<>();
        for (RepositoryOptions.RepositoryInjection injection :
            repoOptions.getRepositoryInjections()) {
          if (injection.path().isEmpty()) {
            injectionMap.remove(injection.apparentName());
            continue;
          }
          injectionMap.put(injection.apparentName(), getAbsolutePath(injection.path(), env));
        }
        ImmutableMap<String, PathFragment> newInjections = ImmutableMap.copyOf(injectionMap);
        if (!Maps.difference(injections, newInjections).areEqual()) {
          injections = newInjections;
        }
      } else {
        injections = ImmutableMap.of();
      }

      if (repoOptions.getModuleOverrides() != null) {
        Map<String, ModuleOverride> moduleOverrideMap = new LinkedHashMap<>();
        for (RepositoryOptions.ModuleNameAndPath override : repoOptions.getModuleOverrides()) {
          if (override.path().isEmpty()) {
            moduleOverrideMap.remove(override.moduleName());
            continue;
          }
          PathFragment modulePath = getAbsolutePath(override.path(), env);
          moduleOverrideMap.put(
              override.moduleName(),
              new NonRegistryOverride(LocalPathRepoSpecs.create(modulePath.getPathString())));
        }
        ImmutableMap<String, ModuleOverride> newModOverrides =
            ImmutableMap.copyOf(moduleOverrideMap);
        if (!Maps.difference(moduleOverrides, newModOverrides).areEqual()) {
          moduleOverrides = newModOverrides;
        }
      } else {
        moduleOverrides = ImmutableMap.of();
      }

      if (repoOptions.getModuleInjections() != null) {
        Map<String, PathFragment> moduleInjectionMap = new LinkedHashMap<>();
        for (RepositoryOptions.ModuleNameAndPath injection : repoOptions.getModuleInjections()) {
          if (injection.path().isEmpty()) {
            moduleInjectionMap.remove(injection.moduleName());
            continue;
          }
          moduleInjectionMap.put(injection.moduleName(), getAbsolutePath(injection.path(), env));
        }
        ImmutableMap<String, PathFragment> newModuleInjections =
            ImmutableMap.copyOf(moduleInjectionMap);
        if (!Maps.difference(moduleInjections, newModuleInjections).areEqual()) {
          moduleInjections = newModuleInjections;
        }
      } else {
        moduleInjections = ImmutableMap.of();
      }

      ignoreDevDeps.set(repoOptions.getIgnoreDevDependency());
      checkDirectDepsMode = repoOptions.getCheckDirectDependencies();
      bazelCompatibilityMode = repoOptions.getBazelCompatibilityMode();
      bazelLockfileMode = repoOptions.getLockfileMode();
      allowedYankedVersions = repoOptions.getAllowedYankedVersions();
      if (env.getWorkspace() != null) {
        Path externalRoot = env.getOutputBase().getRelative(LabelConstants.EXTERNAL_PATH_PREFIX);
        vendorDirectory =
            Optional.ofNullable(repoOptions.getVendorDirectory())
                .map(vendorDirectory -> env.getWorkspace().getRelative(vendorDirectory));
        // Both vendoring and the local and remote repo contents cache rely on certain symlinks at
        // predictable locations to allow symlinks in external repos to be portable (in particular,
        // relative).
        if (vendorDirectory.isPresent()
            || repoContentsCachePath != null
            || externalRoot.getFileSystem() instanceof RemoteExternalOverlayFileSystem) {
          try {
            FileSystemUtils.ensureSymbolicLink(
                externalRoot.getChild(RepositoryUtils.WORKSPACE_SYMLINK_NAME), env.getWorkspace());
          } catch (IOException e) {
            env.getReporter().handle(Event.error(e.getMessage()));
            env.getBlazeModuleEnvironment()
                .exit(
                    new AbruptExitException(
                        detailedExitCode(
                            "Failed to create symlink to workspace under external directory: "
                                + e.getMessage(),
                            Code.SYMLINKING_FAILED)));
          }
        }
        if (vendorDirectory.isPresent()) {
          try {
            // TODO: The same vendor directory may be used concurrently with multiple output bases,
            //  which can cause conflicts that currently go undetected.
            FileSystemUtils.ensureSymbolicLink(
                vendorDirectory.get().getRelative(VendorManager.EXTERNAL_ROOT_SYMLINK_NAME),
                externalRoot);
            if (OS.getCurrent() == OS.WINDOWS) {
              // Windows junctions preserve the logical parent when resolving relative symlinks.
              // Given <external>/repo_foo/link,
              // where <external>/repo_foo points to <vendor dir>/repo_foo in vendor mode
              // and repo_foo/link points to a relative path ../bazel-external/repo_bar/data.
              // If repo_foo is a junction, Windows won't resolve it before resolving link, causing
              // <external>/repo_foo/link to be resolved to <external>/bazel-external/repo_bar/data
              // To work around this, we create a symlink <external>/bazel-external -> <external>.
              // Directory symlinks resolve through <vendor dir>/bazel-external instead. Keep this
              // workaround even with directory symlinks enabled: ensureSymbolicLink can reuse a
              // junction created by an older Bazel or with directory symlinks disabled.
              FileSystemUtils.ensureSymbolicLink(
                  externalRoot.getRelative(VendorManager.EXTERNAL_ROOT_SYMLINK_NAME), externalRoot);
            }
          } catch (IOException e) {
            env.getReporter().handle(Event.error(e.getMessage()));
            env.getBlazeModuleEnvironment()
                .exit(
                    new AbruptExitException(
                        detailedExitCode(
                            "Failed to create symlink to external repo root under vendor directory:"
                                + " "
                                + e.getMessage(),
                            Code.SYMLINKING_FAILED)));
          }
        }
      }

      if (repoOptions.getRegistries() != null && !repoOptions.getRegistries().isEmpty()) {
        registries = normalizeBaseUrls(repoOptions.getRegistries());
      } else {
        registries = DEFAULT_REGISTRIES;
      }
      watchedRegistries =
          parseWatchedRegistries(
              repoOptions.getWatchedRegistries(), registries, env.getWorkspace());
      if (repoOptions.getModuleMirrors() != null && !repoOptions.getModuleMirrors().isEmpty()) {
        var registryToMirrors =
            repoOptions.getModuleMirrors().stream()
                .collect(
                    toImmutableMap(
                        entry -> normalizeBaseUrl(entry.getKey()),
                        entry -> normalizeBaseUrls(entry.getValue()),
                        // Last wins semantics allow previous settings to be overridden.
                        (a, b) -> b));
        // The key "" returned by the option conversion defines mirrors for all registries that
        // don't have their own explicitly defined.
        var unknownRegistries =
            registryToMirrors.keySet().stream()
                .filter(registry -> !registry.isEmpty() && !registries.contains(registry))
                .collect(toImmutableList());
        if (!unknownRegistries.isEmpty()) {
          throw new AbruptExitException(
              detailedExitCode(
                  "--module_mirrors references registries not listed in --registries: "
                      + String.join(", ", unknownRegistries),
                  Code.UNKNOWN_REGISTRY));
        }
        var moduleMirrorsBuilder = ImmutableMap.<String, ImmutableList<String>>builder();
        var defaultMirrors = registryToMirrors.getOrDefault("", ImmutableList.of());
        for (String registry : registries) {
          moduleMirrorsBuilder.put(
              registry, registryToMirrors.getOrDefault(registry, defaultMirrors));
        }
        moduleMirrors = moduleMirrorsBuilder.buildOrThrow();
      } else {
        moduleMirrors = DEFAULT_MODULE_MIRRORS;
      }

      RepositoryRemoteHelpersFactory repositoryRemoteHelpersFactory =
          env.getRuntime().getRepositoryHelpersFactory();
      RepositoryRemoteExecutor remoteExecutor = null;
      RemoteRepoContentsCache remoteRepoContentsCache = null;
      if (repositoryRemoteHelpersFactory != null) {
        remoteExecutor = repositoryRemoteHelpersFactory.createExecutor();
        remoteRepoContentsCache = repositoryRemoteHelpersFactory.createRepoContentsCache();
      }
      repositoryFetchFunction.setRepositoryRemoteExecutor(remoteExecutor);
      repositoryFetchFunction.setRemoteRepoContentsCache(remoteRepoContentsCache);
      singleExtensionEvalFunction.setRepositoryRemoteExecutor(remoteExecutor);

      clock = env.getClock();
      try {
        var lastRegistryInvalidationValue =
            (PrecomputedValue)
                env.getSkyframeExecutor()
                    .getEvaluator()
                    .getExistingValue(RegistryFunction.LAST_INVALIDATION.getKey());
        if (lastRegistryInvalidationValue != null) {
          lastRegistryInvalidation = (Instant) lastRegistryInvalidationValue.get();
        }
      } catch (InterruptedException e) {
        // Not thrown in Bazel.
        throw new IllegalStateException(e);
      }
    }
  }

  /**
   * Returns the normalized URLs of the {@code --watch_registry} registries with {@code %workspace%}
   * expanded, as {@link RegistryFunction} sees them.
   */
  private static ImmutableSet<String> parseWatchedRegistries(
      @Nullable List<String> watchedRegistryOptions,
      ImmutableList<String> registries,
      @Nullable Path workspace)
      throws AbruptExitException {
    if (watchedRegistryOptions == null) {
      return ImmutableSet.of();
    }
    var watched = ImmutableSet.<String>builder();
    for (String registry : watchedRegistryOptions) {
      String url = normalizeBaseUrl(registry);
      if (!registries.contains(url)) {
        throw invalidWatchedRegistry(
            registry, "it must also be passed with --registry", Code.UNKNOWN_REGISTRY);
      }
      if (workspace != null) {
        url = url.replace("%workspace%", workspace.getPathString());
      }
      try {
        RegistryFunction.getWatchedRegistryPath(url);
      } catch (URISyntaxException e) {
        throw invalidWatchedRegistry(registry, e.getMessage(), Code.INVALID_REGISTRY_URL);
      }
      watched.add(url);
    }
    return watched.build();
  }

  private static AbruptExitException invalidWatchedRegistry(
      String registry, String reason, Code code) {
    return new AbruptExitException(
        detailedExitCode("Invalid --watch_registry=%s: %s".formatted(registry, reason), code));
  }

  private static String normalizeBaseUrl(String baseUrl) {
    // Ensure that base URLs aren't duplicated even after /-delimited segments are appended to
    // them.
    return CharMatcher.is('/').trimTrailingFrom(baseUrl);
  }

  private static ImmutableList<String> normalizeBaseUrls(List<String> baseUrls) {
    return baseUrls.stream()
        .map(BazelRepositoryModule::normalizeBaseUrl)
        .distinct()
        .collect(toImmutableList());
  }

  private static final PathFragment WORKSPACE_PREFIX = PathFragment.create("%workspace%");

  /**
   * If the given path is absolute path, leave it as it is. If the given path is a relative path, it
   * is relative to the current working directory. If the given path starts with '%workspace%', it
   * is relative to the workspace root, which is the output of `bazel info workspace`.
   */
  private PathFragment getAbsolutePath(PathFragment path, CommandEnvironment env) {
    if (env.getWorkspace() != null && path.startsWith(WORKSPACE_PREFIX)) {
      return env.getWorkspace().asFragment().getRelative(path.relativeTo(WORKSPACE_PREFIX));
    }
    return env.getWorkingDirectory().asFragment().getRelative(path);
  }

  /**
   * An empty path fragment is turned into {@code null}; otherwise, it's treated as relative to the
   * workspace root.
   */
  @Nullable
  private Path toPath(PathFragment path, CommandEnvironment env) {
    if (path.isEmpty() || env.getDirectories().getWorkspace() == null) {
      return null;
    }
    // It is important to use getWorkspace() here, not getWorkingDirectory(). Both Paths have the
    // same underlying PathFragment, but may differ in their FileSystem if the remote repo contents
    // cache is in use. getWorkspace() uses the same FileSystem as everything other than the
    // workspace directory, while getWorkingDirectory() uses the workspace directory's FileSystem.
    // Even though the users of the returned Path may end up writing to it, they are not expected to
    // update source files within the workspace. Thus, the correct FileSystem is the one from
    // getWorkspace(), which e.g. allows moves from the external directory under the output base to
    // the local repo contents cache without crossing FileSystems.
    return env.getDirectories().getWorkspace().getRelative(path);
  }

  @Override
  public ImmutableList<ExecLock> getExecLocks() {
    return repositoryCache.getRepoContentsCache().handOverLeases();
  }

  @Override
  public void afterCommand() {
    if (skyframeExecutor != null) {
      try {
        forgetLinksOfUndefinedRepos(skyframeExecutor.getEvaluator());
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
      }
    }
    repositoryCache.getRepoContentsCache().endCommand();
  }

  /**
   * Lets garbage collection delete the cache entries of repos that no longer exist, such as those
   * of the old version of a dependency. Nothing sets up these repos again, so they would keep their
   * entries until the server exits.
   *
   * <p>A repo that the last command merely didn't request keeps its entry, since the next one may
   * need it. So does one of a module extension that wasn't evaluated again, as it may still exist.
   */
  private void forgetLinksOfUndefinedRepos(MemoizingEvaluator evaluator)
      throws InterruptedException {
    // Only values that are up to date are returned.
    if (!(evaluator.getExistingValue(BazelDepGraphValue.KEY)
        instanceof BazelDepGraphValue depGraph)) {
      return;
    }
    var repoContentsCache = repositoryCache.getRepoContentsCache();
    var undefinedRepos = ImmutableSet.<RepositoryName>builder();
    for (String repoName : repoContentsCache.getReposWithLinks()) {
      var repo = RepositoryName.createUnvalidated(repoName);
      // Requesting a repo that isn't defined leaves a Failure.
      if (!(evaluator.getExistingValue(RepositoryDirectoryValue.key(repo))
              instanceof RepositoryDirectoryValue.Success)
          && isUndefined(repo, depGraph, evaluator)) {
        undefinedRepos.add(repo);
      }
    }
    ImmutableSet<RepositoryName> toForget = undefinedRepos.build();
    if (toForget.isEmpty()) {
      return;
    }
    // If such a repo comes back, Skyframe could reuse its old value without calling the function
    // that leases its entry.
    evaluator.delete(
        k ->
            k.functionName().equals(SkyFunctions.REPOSITORY_DIRECTORY)
                && toForget.contains(k.argument()));
    for (RepositoryName repo : toForget) {
      repoContentsCache.forgetLink(repo.getName());
      repoContentsCache.forgetLinkOnDisk(repo.getName());
    }
  }

  /** Returns whether it is certain that no module or module extension defines the repo. */
  private static boolean isUndefined(
      RepositoryName repo, BazelDepGraphValue depGraph, MemoizingEvaluator evaluator)
      throws InterruptedException {
    if (depGraph.getCanonicalRepoNameLookup().containsKey(repo)) {
      return false;
    }
    var extensionId = depGraph.getModuleExtensionForRepo(repo);
    return extensionId.isEmpty()
        || (evaluator.getExistingValue(SingleExtensionValue.key(extensionId.get()))
                instanceof SingleExtensionValue extension
            && !extension.canonicalRepoNameToInternalNames().containsKey(repo));
  }

  @Override
  public ImmutableList<Injected> getPrecomputedValues() {
    Instant now = clock.now();
    if (now.isAfter(lastRegistryInvalidation.plus(RegistryFunction.INVALIDATION_INTERVAL))) {
      lastRegistryInvalidation = now;
    }
    return ImmutableList.of(
        PrecomputedValue.injected(RepoDefinitionFunction.REPOSITORY_OVERRIDES, overrides),
        PrecomputedValue.injected(ModuleFileFunction.INJECTED_REPOSITORIES, injections),
        PrecomputedValue.injected(ModuleFileFunction.MODULE_OVERRIDES, moduleOverrides),
        PrecomputedValue.injected(ModuleFileFunction.INJECTED_MODULES, moduleInjections),
        PrecomputedValue.injected(RepositoryDirectoryValue.FETCH_DISABLED, fetchDisabled),
        // That key will be reinjected by the sync command with a universally unique identifier.
        // Nevertheless, we need to provide a default value for other commands.
        PrecomputedValue.injected(
            RepositoryDirectoryValue.FORCE_FETCH, RepositoryDirectoryValue.FORCE_FETCH_DISABLED),
        PrecomputedValue.injected(
            RepositoryDirectoryValue.FORCE_FETCH_CONFIGURE,
            RepositoryDirectoryValue.FORCE_FETCH_DISABLED),
        PrecomputedValue.injected(ModuleFileFunction.REGISTRIES, registries),
        PrecomputedValue.injected(RegistryFunction.MODULE_MIRRORS, moduleMirrors),
        PrecomputedValue.injected(RegistryFunction.WATCHED_REGISTRIES, watchedRegistries),
        PrecomputedValue.injected(ModuleFileFunction.IGNORE_DEV_DEPS, ignoreDevDeps.get()),
        PrecomputedValue.injected(
            BazelModuleResolutionFunction.CHECK_DIRECT_DEPENDENCIES, checkDirectDepsMode),
        PrecomputedValue.injected(
            BazelModuleResolutionFunction.BAZEL_COMPATIBILITY_MODE, bazelCompatibilityMode),
        PrecomputedValue.injected(
            RepoMetadataRequirements.REQUIRE_REPO_EXTENSION_METADATA,
            requireRepoExtensionMetadataMode),
        PrecomputedValue.injected(BazelLockFileFunction.LOCKFILE_MODE, bazelLockfileMode),
        PrecomputedValue.injected(RepositoryDirectoryValue.IS_VENDOR_COMMAND, false),
        PrecomputedValue.injected(RepositoryDirectoryValue.VENDOR_DIRECTORY, vendorDirectory),
        PrecomputedValue.injected(
            YankedVersionsUtil.ALLOWED_YANKED_VERSIONS, allowedYankedVersions),
        PrecomputedValue.injected(RegistryFunction.LAST_INVALIDATION, lastRegistryInvalidation));
  }

  @Override
  public Iterable<Class<? extends OptionsBase>> getCommonCommandOptions() {
    return ImmutableList.of(RepositoryOptions.class);
  }
}
