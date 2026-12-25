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

package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.base.Strings.nullToEmpty;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.util.concurrent.Futures.getDone;
import static com.google.common.util.concurrent.Futures.immediateFuture;
import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.flogger.GoogleLogger;
import com.google.common.hash.HashCode;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.Artifact.ArtifactSerializationContext;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.BlazeVersionInfo;
import com.google.devtools.build.lib.analysis.BuildView;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.FragmentOptions;
import com.google.devtools.build.lib.analysis.test.TestConfiguration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeExecutor;
import com.google.devtools.build.lib.concurrent.safeexecutor.SafeFutures;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.packages.RuleClassProvider;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.pkgcache.PackagePathCodecDependencies;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.KeepGoingOption;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.RemoteAnalysisCaching;
import com.google.devtools.build.lib.skyframe.PrerequisitePackageFunction;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.skyframe.WorkspaceInfoFromDiff;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueService;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.PlatformConfigurationProvider;
import com.google.devtools.build.lib.skyframe.serialization.SkycacheMetadataParams;
import com.google.devtools.build.lib.skyframe.serialization.analysis.ClientId.LongVersionClientId;
import com.google.devtools.build.lib.skyframe.serialization.analysis.ClientId.SnapshotClientId;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCacheManager.AnalysisDeps;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Root.RootCodecDependencies;
import com.google.devtools.common.options.OptionDefinition;
import java.util.Collection;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/** Factory for {@link RemoteAnalysisCacheManager}. */
public final class RemoteAnalysisCacheFactory {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private RemoteAnalysisCacheFactory() {}

  public static AnalysisDeps create(
      CommandEnvironment env,
      Collection<Label> topLevelTargets,
      BuildOptions topLevelOptions,
      Map<String, String> userOptions,
      Set<String> projectSclOptions)
      throws InterruptedException, AbruptExitException {
    // Bail out early if needed
    var options = env.getOptions().getOptions(RemoteAnalysisCachingOptions.class);
    if (options == null
        || !env.getCommand().buildPhase().executes()
        || options.getMode() == RemoteAnalysisCacheMode.OFF
        || isDisabledForSnapshotWorkspace(env, options)
        || isDisabledForPackagePath(env)) {
      SkycacheDeps disabledDeps = SkycacheDeps.createDisabled();
      return new AnalysisDeps(
          RemoteAnalysisCacheManager.createDisabled(), disabledDeps, disabledDeps);
    }

    if (options.getSkycacheAnalysisOnly()
        && !env.getSkyframeExecutor().supportsSkycacheAnalysisOnly()) {
      throw new AbruptExitException(
          DetailedExitCode.of(
              FailureDetail.newBuilder()
                  .setMessage(
                      "Skycache analysis-only mode (--experimental_skycache_analysis_only) is not"
                          + " supported by the current Skyframe executor.")
                  .setRemoteAnalysisCaching(
                      RemoteAnalysisCaching.newBuilder()
                          .setCode(RemoteAnalysisCaching.Code.INCOMPATIBLE_OPTIONS))
                  .build()));
    }

    if (options.getMode().serializesValues()) {
      CoreOptions coreOptions = topLevelOptions.get(CoreOptions.class);
      if (coreOptions != null && !coreOptions.getCheckVisibility()) {
        throw new AbruptExitException(
            DetailedExitCode.of(
                FailureDetail.newBuilder()
                    .setMessage(
                        "Skycache upload mode requires --check_visibility=true, but it was false.")
                    .setRemoteAnalysisCaching(
                        RemoteAnalysisCaching.newBuilder()
                            .setCode(RemoteAnalysisCaching.Code.INCOMPATIBLE_OPTIONS))
                    .build()));
      }
    }

    // Compute versions we are evaluating at

    var workspaceInfoFromDiff = env.getWorkspaceInfoFromDiff();
    if (workspaceInfoFromDiff == null) {
      workspaceInfoFromDiff = new WorkspaceInfoFromDiff() {}; // Rely on default implementations
    }
    ClientId clientId =
        workspaceInfoFromDiff
            .getSnapshot()
            .orElse(new LongVersionClientId(workspaceInfoFromDiff.getEvaluatingVersion().getVal()));
    HashCode blazeInstallMD5 = computeBlazeInstallMD5(env, options);

    byte[] starlarkSemanticsFingerprint =
        BuildLanguageOptions.stableFingerprint(
                env.getSkyframeExecutor()
                    .getEffectiveStarlarkSemantics(
                        env.getOptions().getOptions(BuildLanguageOptions.class)))
            .toByteArray();

    // Skycache builds are primed with --check_visibility=true, so all cached entries
    // are computed with visibility checking turned on. In download mode, if the user specified
    // --check_visibility=false, we compute configuration checksums as if it
    // were true so that we can reuse entries from the cache despite the
    // different visibility settings. This is safe as long as we don't cache
    // failures.
    BuildOptions testTrimmedTopLevelOptions =
        BuildView.getTopLevelConfigurationTrimmedOfTestOptions(topLevelOptions, env.getReporter());
    BuildOptions trimmedTopLevelOptions = trimConfigurations(testTrimmedTopLevelOptions);
    String untrimmedConfigurationChecksum = trimConfigurations(topLevelOptions).checksum();

    FrontierNodeVersion frontierNodeVersion =
        new FrontierNodeVersion(
            trimmedTopLevelOptions.checksum(),
            blazeInstallMD5,
            starlarkSemanticsFingerprint,
            workspaceInfoFromDiff.getEvaluatingVersion(),
            nullToEmpty(options.getAnalysisCacheKeyDistinguisherForTesting()),
            env.getUseFakeStampData(),
            workspaceInfoFromDiff.getSnapshot());
    logger.atInfo().log(
        "Remote analysis caching SkyValue version: %s (actual evaluating version: %s)",
        frontierNodeVersion, workspaceInfoFromDiff.getEvaluatingVersion());

    // Create various objects we need

    RemoteAnalysisCachingServicesSupplier servicesSupplier =
        env.getBlazeWorkspace().remoteAnalysisCachingServicesSupplier();
    servicesSupplier.configure(
        env.getOptions(),
        options.getMode(),
        clientId,
        env.getCommandId().toString(),
        env.getOriginatingUser());

    SafeExecutor commandExecutor = servicesSupplier.getCommandExecutor();

    var platformConfigurationProvider = new SettablePlatformConfigurationProvider();

    ListenableFuture<ObjectCodecs> objectCodecs =
        createObjectCodecs(
            env, testTrimmedTopLevelOptions, commandExecutor, platformConfigurationProvider);

    // Set up parameters for the metadata store, if needed

    SkycacheMetadataParams skycacheMetadataParams = servicesSupplier.getSkycacheMetadataParams();

    if (skycacheMetadataParams != null) {
      skycacheMetadataParams.init(
          frontierNodeVersion.getEvaluatingVersion(),
          frontierNodeVersion.getReleaseVersionAndInstallationHash(BlazeVersionInfo.instance()),
          topLevelTargets.stream().map(Label::toString).collect(toImmutableList()),
          frontierNodeVersion.getUseFakeStampData(),
          userOptions,
          projectSclOptions);
      skycacheMetadataParams.setConfigurationHash(
          frontierNodeVersion.getConfigAndStarlarkSemanticsHash());
      skycacheMetadataParams.setOriginalConfigurationOptions(
          getConfigurationOptionsAsStrings(testTrimmedTopLevelOptions));
    }

    // Create the return values

    var deps =
        new SkycacheDeps(
            options.getMode(),
            servicesSupplier,
            env.getRemoteAnalysisCachingEventListener(),
            objectCodecs,
            frontierNodeVersion,
            options.getSerializedFrontierProfile(),
            options.getSkycacheAnalysisOnly(),
            options.getEmitBepUploadEvents(),
            options.getSerializationCacheMaxSize(),
            env.getBlazeWorkspace().getFingerprinterForAnalysisCaching(),
            env.getSkyframeExecutor().getEvaluator().getInMemoryGraph(),
            env.getEventBus(),
            env.getVersionGetter(),
            commandExecutor);

    var currentInvocationState =
        new RemoteAnalysisCachingServerState(
            frontierNodeVersion, clientId, untrimmedConfigurationChecksum);

    ListenableFuture<AnalysisCacheInvalidator> analysisCacheInvalidator =
        createAnalysisCacheInvalidator(
            env.getReporter(),
            currentInvocationState,
            objectCodecs,
            deps.getFingerprintValueServiceFuture(),
            servicesSupplier.getAnalysisCacheClient(),
            env.getRemoteAnalysisCachingEventListener(),
            commandExecutor);

    boolean interactiveMessages = options.getInteractiveMessages();
    var manager =
        new RemoteAnalysisCacheManager(
            options.getMode(),
            env.getReporter(),
            skycacheMetadataParams,
            servicesSupplier.getAnalysisCacheClient(),
            analysisCacheInvalidator,
            topLevelTargets,
            options.getSkycacheMinimizeMemory(),
            env.getOptions().getOptions(KeepGoingOption.class).getKeepGoing(),
            platformConfigurationProvider,
            currentInvocationState,
            (status, serverMessage) ->
                servicesSupplier.formatMetadataQueryResult(
                    status, serverMessage, interactiveMessages));

    // Bail out if needed

    if (options.getMode().isRetrievalEnabled()) {
      RemoteAnalysisCacheClient analysisCacheClient;
      try (SilentCloseable unused = Profiler.instance().profile("initAnalysisCacheClient")) {
        analysisCacheClient = deps.getAnalysisCacheClient();
      }
      if (analysisCacheClient == null) {
        env.getReporter()
            .handle(
                Event.warn(
                    "Failed to establish connection to AnalysisCacheService (or it was not"
                        + " specified). Falling back to local evaluation."));
        return new AnalysisDeps(
            RemoteAnalysisCacheManager.createDisabled(),
            SkycacheDeps.createDisabled(),
            SkycacheDeps.createDisabled());
      }
    } else if (!options.getMode().serializesValues()) {
      throw new IllegalStateException("Unknown RemoteAnalysisCacheMode: " + options.getMode());
    }

    RemoteAnalysisCachingEventListener eventListener = env.getRemoteAnalysisCachingEventListener();
    eventListener.recordSkyValueVersion(frontierNodeVersion);
    if (options.getMode().requiresBackendConnectivity()) {
      eventListener.setLiveServiceStatsSuppliers(
          deps::getFingerprintValueStoreStatsIfReady, deps::getAnalysisCacheClientStatsIfReady);
    }
    return new AnalysisDeps(manager, deps, deps);
  }

  private static boolean isDisabledForPackagePath(CommandEnvironment env) {
    // FileDependencySerializer addresses files and listings relative to their package root.
    // Another root can alias these keys or put dependencies outside the versioned workspace.
    var roots = env.getSkyframeExecutor().getPackagePathEntries();
    if (roots.equals(ImmutableList.of(Root.fromPath(env.getWorkspace())))) {
      return false;
    }
    env.getReporter()
        .handle(
            Event.info(
                "Skipping Skycache. File invalidation requires --package_path to contain only the"
                    + " workspace root."));
    return true;
  }

  /**
   * Returns true if the workspace is identified by a snapshot of its state and {@code
   * --noskycache_in_snapshot_workspaces} was passed.
   */
  private static boolean isDisabledForSnapshotWorkspace(
      CommandEnvironment env, RemoteAnalysisCachingOptions options) {
    if (options.getSkycacheInSnapshotWorkspaces()) {
      return false;
    }
    var workspaceInfoFromDiff = env.getWorkspaceInfoFromDiff();
    if (workspaceInfoFromDiff == null) {
      return false;
    }
    if (!(workspaceInfoFromDiff.getSnapshot().orElse(null) instanceof SnapshotClientId snapshot)) {
      return false;
    }
    logger.atInfo().log(
        "Skycache is disabled by --noskycache_in_snapshot_workspaces: workspace"
            + " snapshot is %s",
        snapshot);
    return true;
  }

  private static ObjectCodecs initAnalysisObjectCodecs(
      ObjectCodecRegistry registry,
      RuleClassProvider ruleClassProvider,
      SkyframeExecutor skyframeExecutor,
      BlazeDirectories directories,
      BuildOptions topLevelOptions,
      SettablePlatformConfigurationProvider platformConfigurationProvider) {
    var roots = ImmutableList.<Root>builder().add(Root.fromPath(directories.getWorkspace()));
    if (directories.isBlaze()) {
      roots.add(Root.fromPath(directories.getBlazeExecRoot()));
    }

    ImmutableClassToInstanceMap.Builder<Object> serializationDeps =
        ImmutableClassToInstanceMap.builder()
            .put(
                ArtifactSerializationContext.class,
                skyframeExecutor.getSkyframeBuildView().getArtifactFactory()::getSourceArtifact)
            .put(RuleClassProvider.class, ruleClassProvider)
            .put(RootCodecDependencies.class, new RootCodecDependencies(roots.build()))
            .put(PackagePathCodecDependencies.class, skyframeExecutor::getPackagePathEntries)
            // This is needed to determine TargetData for a ConfiguredTarget during serialization.
            .put(PrerequisitePackageFunction.class, skyframeExecutor::getExistingPackage)
            .put(PlatformConfigurationProvider.class, platformConfigurationProvider)
            .put(BuildOptions.class, topLevelOptions);

    return new ObjectCodecs(registry, serializationDeps.build());
  }

  private static ListenableFuture<ObjectCodecs> createObjectCodecs(
      CommandEnvironment env,
      BuildOptions topLevelOptions,
      SafeExecutor commandExecutor,
      SettablePlatformConfigurationProvider platformConfigurationProvider) {
    return SafeFutures.submit(
        () ->
            initAnalysisObjectCodecs(
                requireNonNull(env.getBlazeWorkspace().getAnalysisObjectCodecRegistrySupplier())
                    .get(),
                env.getRuntime().getRuleClassProvider(),
                env.getBlazeWorkspace().getSkyframeExecutor(),
                env.getDirectories(),
                topLevelOptions,
                platformConfigurationProvider),
        commandExecutor);
  }

  private static BuildOptions trimConfigurations(BuildOptions options) {
    CoreOptions coreOptions = options.get(CoreOptions.class);
    if (coreOptions != null && !coreOptions.getCheckVisibility()) {
      BuildOptions.Builder builder = options.toBuilder();
      builder.getFragmentOptions(CoreOptions.class).setCheckVisibility(true);
      return builder.build();
    }
    return options;
  }

  @Nullable // In case we don't expect a connection to the analysis cache server
  private static ListenableFuture<AnalysisCacheInvalidator> createAnalysisCacheInvalidator(
      ExtendedEventHandler eventHandler,
      RemoteAnalysisCachingServerState currentInvocationState,
      ListenableFuture<? extends ObjectCodecs> objectCodecs,
      ListenableFuture<? extends FingerprintValueService> fingerprintValueService,
      ListenableFuture<? extends RemoteAnalysisCacheClient> analysisCacheClient,
      RemoteAnalysisCachingEventListener eventListener,
      SafeExecutor commandExecutor) {
    if (analysisCacheClient == null || fingerprintValueService == null) {
      return immediateFuture(null);
    }
    return SafeFutures.call(
        Futures.whenAllSucceed(objectCodecs, fingerprintValueService, analysisCacheClient),
        () ->
            new AnalysisCacheInvalidator(
                getDone(analysisCacheClient),
                getDone(objectCodecs),
                getDone(fingerprintValueService),
                currentInvocationState,
                eventHandler,
                eventListener,
                commandExecutor),
        commandExecutor);
  }

  private static HashCode computeBlazeInstallMD5(
      CommandEnvironment env, RemoteAnalysisCachingOptions options) throws AbruptExitException {
    if (options.getServerChecksumOverride() == null) {
      return requireNonNull(env.getDirectories().getInstallMD5());
    }

    if (options.getMode() != RemoteAnalysisCacheMode.DOWNLOAD) {
      throw new AbruptExitException(
          DetailedExitCode.of(
              FailureDetail.newBuilder()
                  .setMessage("Server checksum override can only be used in download mode")
                  .setRemoteAnalysisCaching(
                      RemoteAnalysisCaching.newBuilder()
                          .setCode(RemoteAnalysisCaching.Code.INCOMPATIBLE_OPTIONS))
                  .build()));
    }

    env.getReporter()
        .handle(
            Event.warn(
                String.format(
                    "Skycache will use server checksum '%s' instead of '%s', which describes"
                        + " this binary. This may cause crashes or even silent incorrectness."
                        + " You've been warned! (check the documentation of the command line "
                        + " flag for more details)",
                    options.getServerChecksumOverride(), env.getDirectories().getInstallMD5())));

    return options.getServerChecksumOverride();
  }

  private static ImmutableSet<String> getConfigurationOptionsAsStrings(BuildOptions targetOptions) {
    ImmutableSet.Builder<String> allOptionsAsStringsBuilder = new ImmutableSet.Builder<>();

    // Collect a list of BuildOptions, excluding TestOptions.
    targetOptions.getStarlarkOptions().keySet().stream()
        .map(Object::toString)
        .forEach(allOptionsAsStringsBuilder::add);
    for (FragmentOptions fragmentOptions : targetOptions.getNativeOptions()) {
      if (fragmentOptions instanceof TestConfiguration.TestOptions) {
        continue;
      }
      for (var definition :
          OptionDefinition.getOptionDefinitions(fragmentOptions.getOptionsClass())) {
        allOptionsAsStringsBuilder.add(definition.getOptionName());
      }
    }
    return allOptionsAsStringsBuilder.build();
  }
}
