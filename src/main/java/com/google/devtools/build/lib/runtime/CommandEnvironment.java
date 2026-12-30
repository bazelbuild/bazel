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

package com.google.devtools.build.lib.runtime;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Maps;
import com.google.common.eventbus.EventBus;
import com.google.common.eventbus.Subscribe;
import com.google.devtools.build.lib.actions.ActionOutputDirectoryHelper;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.ResourceManager;
import com.google.devtools.build.lib.analysis.AnalysisOptions;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.BuildInfoEvent;
import com.google.devtools.build.lib.analysis.config.AdditionalConfigurationChangeEvent;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions;
import com.google.devtools.build.lib.bazel.repository.downloader.DelegatingDownloader;
import com.google.devtools.build.lib.bazel.repository.downloader.HttpDownloader;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.ServerStart;
import com.google.devtools.build.lib.buildtool.BuildRequestOptions;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.QuiescingExecutors;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventBusEventHandler;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.exec.RunfilesTreeUpdater;
import com.google.devtools.build.lib.exec.SingleBuildFileCache;
import com.google.devtools.build.lib.pkgcache.PackageManager;
import com.google.devtools.build.lib.pkgcache.PathPackageLocator;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.ExternalRepository;
import com.google.devtools.build.lib.server.FailureDetails.ExternalRepository.Code;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.skyframe.BuildResultListener;
import com.google.devtools.build.lib.skyframe.SkyframeBuildView;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.skyframe.WorkspaceInfoFromDiff;
import com.google.devtools.build.lib.skyframe.serialization.analysis.RemoteAnalysisCachingEventListener;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.EnvVar;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.TestType;
import com.google.devtools.build.lib.util.io.CommandExtensionReporter;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.util.io.TimestampGranularityMonitor;
import com.google.devtools.build.lib.versioning.LongVersionGetter;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.LocalOutputService;
import com.google.devtools.build.lib.vfs.OutputService;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.XattrProvider;
import com.google.devtools.common.options.OptionAndRawValue;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.devtools.common.options.OptionsProvider;
import com.google.protobuf.Any;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.UUID;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BiConsumer;
import java.util.function.Consumer;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/**
 * Encapsulates the state needed for a single command. The environment is dropped when the current
 * command is done and all corresponding objects are garbage collected.
 *
 * <p>This class is non-final for mocking purposes. DO NOT extend it in production code.
 */
public class CommandEnvironment {
  /** Input file read from command options (e.g., query file or target pattern file). */
  public record CommandInputFile(String type, long size) {}

  private static final ImmutableSet<String> ALWAYS_INHERITED_REPO_ENV =
      OS.getCurrent() == OS.WINDOWS
          ? ImmutableSet.of("PATH", "PATHEXT", "SYSTEMDRIVE", "SYSTEMROOT")
          : ImmutableSet.of("PATH");

  private final BlazeRuntime runtime;
  private final BlazeWorkspace workspace;
  private final BlazeDirectories directories;
  private final ConfigFlagDefinitions configFlagDefinitions;

  private final UUID commandId; // Unique identifier for the command being run
  private final String buildRequestId; // Unique identifier for the build being run
  private final Reporter reporter;
  private final EventBus eventBus;
  private final BlazeModule.ModuleEnvironment blazeModuleEnvironment;
  private final ImmutableMap<String, String> clientEnv;
  private final Set<String> visibleActionEnv = new TreeSet<>();
  private final Set<String> visibleTestEnv = new TreeSet<>();
  private final ImmutableMap<String, String> repoEnv;
  private final ImmutableMap<String, String> nonstrictRepoEnv;
  private final TimestampGranularityMonitor timestampGranularityMonitor;
  private final Thread commandThread;
  private final Command command;
  private final OptionsParsingResult options;
  private final InvocationPolicy invocationPolicy;
  private final PathPackageLocator packageLocator;
  private final Path workingDirectory;
  private final PathFragment relativeWorkingDirectory;
  private final SyscallCache syscallCache;
  private final QuiescingExecutors quiescingExecutors;
  private final Duration waitTime;
  private final long commandStartTime;
  private final ImmutableList<Any> commandExtensions;
  private final ImmutableList.Builder<Any> responseExtensions = ImmutableList.builder();
  private final Consumer<String> shutdownReasonConsumer;
  private final BuildResultListener buildResultListener;
  private final CommandLinePathFactory commandLinePathFactory;
  private final CommandExtensionReporter commandExtensionReporter;
  private final int attemptNumber;
  private final HttpDownloader httpDownloader;
  private final DelegatingDownloader delegatingDownloader;
  private RemoteAnalysisCachingEventListener remoteAnalysisCachingEventListener;
  @Nullable private volatile BiConsumer<String, String> parsingFailedListener;
  @Nullable private final ImmutableList<IdleTask.Result> idleTaskResultsFromPreviousIdlePeriod;
  private final ImmutableList.Builder<IdleTask> idleTasks = ImmutableList.builder();
  private final ConcurrentLinkedQueue<CommandInputFile> commandInputFiles =
      new ConcurrentLinkedQueue<>();
  private final ResourceManager resourceManager;

  private boolean mergedAnalysisAndExecution;

  private volatile OutputService outputService;
  private boolean hasSyncedPackageLoading = false;
  private boolean buildInfoPosted = false;
  private Optional<AdditionalConfigurationChangeEvent> additionalConfigurationChangeEvent =
      Optional.empty();
  @Nullable private WorkspaceInfoFromDiff workspaceInfoFromDiff;

  // This AtomicReference is set to:
  //   - null, if neither BlazeModuleEnvironment#exit nor #precompleteCommand have been called
  //   - Optional.of(e), if BlazeModuleEnvironment#exit has been called with value e
  //   - Optional.empty(), if #precompleteCommand was called before any call to
  //     BlazeModuleEnvironment#exit
  private final AtomicReference<Optional<AbruptExitException>> pendingException =
      new AtomicReference<>();

  private final Object fileCacheLock = new Object();
  private volatile InputMetadataProvider fileCache;

  private final Object outputDirectoryHelperLock = new Object();

  @GuardedBy("outputDirectoryHelperLock")
  private ActionOutputDirectoryHelper outputDirectoryHelper;

  private final Object runfilesTreeUpdaterLock = new Object();

  @GuardedBy("runfilesTreeUpdaterLock")
  private RunfilesTreeUpdater runfilesTreeUpdater;

  // List of flags and their values that were added by invocation policy. May contain multiple
  // occurrences of the same flag.
  private ImmutableList<OptionAndRawValue> invocationPolicyFlags = ImmutableList.of();

  @Nullable private volatile OptionsParsingResult updatedOptions;

  @Nullable // Optionally set in `beforeCommand` phase.
  private LongVersionGetter versionGetter;
  private boolean useFakeStampData = false;
  @Nullable private String originatingUser;

  private UiEventHandler uiEventHandler;
  @Nullable private volatile Consumer<Map<String, String>> makeEnvironmentListener;
  @Nullable private volatile BuildMetrics buildMetrics;
  @Nullable private volatile CommandLineEvent.CanonicalCommandLineEvent canonicalCommandLineEvent;
  @Nullable private InstrumentationOutput profile;

  /**
   * Gets the {@link RemoteAnalysisCachingEventListener} for this invocation.
   *
   * <p>A new copy of the listener is instantiated for every new {@link CommandEnvironment}, so
   * statistics are not retained between invocations.
   */
  public RemoteAnalysisCachingEventListener getRemoteAnalysisCachingEventListener() {
    return remoteAnalysisCachingEventListener;
  }

  /**
   * Overrides the {@link RemoteAnalysisCachingEventListener} for this invocation. Must be called
   * before remote analysis caching starts (e.g. in {@link BlazeModule#beforeCommand}).
   */
  @VisibleForTesting
  public void overrideSkycacheListenerForTesting(RemoteAnalysisCachingEventListener listener) {
    checkState(TestType.isInTest());
    eventBus.unregister(this.remoteAnalysisCachingEventListener);
    this.remoteAnalysisCachingEventListener = checkNotNull(listener);
    eventBus.register(this.remoteAnalysisCachingEventListener);
  }

  private class BlazeModuleEnvironment implements BlazeModule.ModuleEnvironment {
    @Nullable
    @Override
    public Path getFileFromWorkspace(Label label) {
      Path buildFile = getPackageManager().getBuildFileForPackage(label.getPackageIdentifier());
      if (buildFile == null) {
        return null;
      }
      return buildFile.getParentDirectory().getRelative(label.getName());
    }

    @Override
    public void exit(AbruptExitException exception) {
      checkNotNull(exception);
      checkNotNull(exception.getExitCode());
      if (pendingException.compareAndSet(null, Optional.of(exception))
          && !Thread.currentThread().equals(commandThread)) {
        // There was no exception, so we're the first one to ask for an exit. Interrupt the command
        // if this exit is coming from a different thread, so that the command terminates promptly.
        commandThread.interrupt();
      }
    }
  }

  /**
   * Creates a new command environment which can be used for executing commands for the given
   * runtime in the given workspace, which will publish events on the given eventBus. The
   * commandThread passed is interrupted when a module requests an early exit.
   *
   * @param warnings will be filled with any warnings from command environment initialization.
   */
  CommandEnvironment(
      BlazeRuntime runtime,
      BlazeWorkspace workspace,
      EventBus eventBus,
      Thread commandThread,
      Command command,
      OptionsParsingResult options,
      InvocationPolicy invocationPolicy,
      @Nullable PathPackageLocator packageLocator,
      SyscallCache syscallCache,
      QuiescingExecutors quiescingExecutors,
      List<String> warnings,
      long waitTimeInMs,
      long commandStartTime,
      @Nullable ImmutableList<IdleTask.Result> idleTaskResultsFromPreviousIdlePeriod,
      Consumer<String> shutdownReasonConsumer,
      List<Any> commandExtensions,
      CommandExtensionReporter commandExtensionReporter,
      int attemptNumber,
      @Nullable String buildRequestIdOverride,
      ConfigFlagDefinitions configFlagDefinitions,
      ResourceManager resourceManager) {
    checkArgument(attemptNumber >= 1);

    this.runtime = runtime;
    this.workspace = workspace;
    this.directories = workspace.getDirectories();
    this.reporter = new Reporter(new EventBusEventHandler(eventBus));
    this.eventBus = eventBus;
    this.commandThread = commandThread;
    this.command = command;
    this.options = options;
    this.invocationPolicy = invocationPolicy;
    this.packageLocator = packageLocator;
    this.idleTaskResultsFromPreviousIdlePeriod = idleTaskResultsFromPreviousIdlePeriod;
    this.shutdownReasonConsumer = shutdownReasonConsumer;
    this.syscallCache = syscallCache;
    this.quiescingExecutors = quiescingExecutors;
    this.commandExtensionReporter = commandExtensionReporter;
    this.blazeModuleEnvironment = new BlazeModuleEnvironment();
    this.timestampGranularityMonitor = new TimestampGranularityMonitor(runtime.getClock());
    this.attemptNumber = attemptNumber;
    this.configFlagDefinitions = configFlagDefinitions;
    this.resourceManager = resourceManager;

    CommonCommandOptions commandOptions =
        checkNotNull(
            options.getOptions(CommonCommandOptions.class),
            "CommandEnvironment needs its options provider to have CommonCommandOptions loaded.");
    Path workingDirectory;
    try {
      workingDirectory = computeWorkingDirectory(commandOptions);
    } catch (AbruptExitException e) {
      // We'll exit very soon, but set the working directory to something reasonable so remainder of
      // setup can finish.
      this.blazeModuleEnvironment.exit(e);
      workingDirectory = directories.getWorkingDirectory();
    }
    this.workingDirectory = workingDirectory;
    if (getWorkspace() != null) {
      this.relativeWorkingDirectory = workingDirectory.relativeTo(getWorkspace());
    } else {
      this.relativeWorkingDirectory = PathFragment.EMPTY_FRAGMENT;
    }

    this.waitTime = Duration.ofMillis(waitTimeInMs + commandOptions.getWaitTime());
    this.commandStartTime = commandStartTime - commandOptions.getStartupTime();
    this.commandExtensions = ImmutableList.copyOf(commandExtensions);
    workspace.getSkyframeExecutor().setEventBus(eventBus);
    workspace.getSkyframeExecutor().resetChangedFiles();
    eventBus.register(this);
    float httpTimeoutScaling = (float) commandOptions.getHttpTimeoutScaling();
    if (commandOptions.getHttpTimeoutScaling() <= 0) {
      reporter.handle(
          Event.warn("Ignoring request to scale http timeouts by a non-positive factor"));
      httpTimeoutScaling = 1.0f;
    }
    if (commandOptions.getHttpMaxParallelDownloads() <= 0) {
      this.blazeModuleEnvironment.exit(
          new AbruptExitException(
              DetailedExitCode.of(
                  FailureDetail.newBuilder()
                      .setMessage(
                          "The maximum number of parallel downloads needs to be a positive number")
                      .setExternalRepository(
                          ExternalRepository.newBuilder().setCode(Code.BAD_DOWNLOADER_CONFIG))
                      .build())));
    }

    this.httpDownloader =
        new HttpDownloader(
            commandOptions.getHttpConnectorAttempts(),
            commandOptions.getHttpConnectorRetryMaxTimeout(),
            commandOptions.getHttpMaxParallelDownloads(),
            httpTimeoutScaling);
    this.delegatingDownloader = new DelegatingDownloader(httpDownloader);

    ClientOptions clientOptions =
        checkNotNull(
            options.getOptions(ClientOptions.class),
            "CommandEnvironment needs its options provider to have ClientOptions loaded.");

    this.clientEnv = makeMapFromMapEntries(clientOptions.getClientEnv());
    this.commandId = computeCommandId(commandOptions.getInvocationId(), warnings, attemptNumber);
    this.buildRequestId =
        commandOptions.getBuildRequestId() != null
            ? commandOptions.getBuildRequestId()
            : buildRequestIdOverride != null
                ? buildRequestIdOverride
                : UUID.randomUUID().toString();

    var repoEnvBuilder =
        new TreeMap<>(
            commandOptions.getUseStrictRepoEnv()
                ? Maps.filterKeys(clientEnv, ALWAYS_INHERITED_REPO_ENV::contains)
                : clientEnv);
    var nonstrictRepoEnvBuilder = new TreeMap<>(clientEnv);

    if (command.buildPhase().analyzes() || command.name().equals("info")) {
      // Compute the set of environment variables that are allowlisted on the commandline
      // for inheritance.
      for (var envVar : options.getOptions(CoreOptions.class).getActionEnvironment()) {
        switch (envVar) {
          case EnvVar.Set(String name, String unusedValue) -> visibleActionEnv.remove(name);
          case EnvVar.Inherit(String name) -> visibleActionEnv.add(name);
          case EnvVar.Unset(String name) -> visibleActionEnv.remove(name);
        }
      }
      for (EnvVar envVar : options.getOptions(TestOptions.class).getTestEnvironment()) {
        if (envVar instanceof EnvVar.Inherit(String name)) {
          visibleTestEnv.add(name);
        }
      }
    }

    String bazelWorkspace = null;
    if (workspace.getWorkspace() != null) {
      bazelWorkspace = workspace.getWorkspace().getPathString();
      // On Windows, convert forward slashes to backslashes for PATH-like variables.
      if (OS.getCurrent() == OS.WINDOWS) {
        bazelWorkspace = bazelWorkspace.replace('/', '\\');
      }
    }
    for (var envVar : commandOptions.getRepositoryEnvironment()) {
      switch (envVar) {
        case EnvVar.Set(String name, String value) -> {
          if (bazelWorkspace != null) {
            value = value.replace("%bazel_workspace%", bazelWorkspace);
          }
          repoEnvBuilder.put(name, value);
          nonstrictRepoEnvBuilder.put(name, value);
        }
        case EnvVar.Inherit(String name) -> {
          String value = clientEnv.get(name);
          if (value != null) {
            repoEnvBuilder.put(name, value);
            nonstrictRepoEnvBuilder.put(name, value);
          }
        }
        case EnvVar.Unset(String name) -> {
          repoEnvBuilder.remove(name);
          nonstrictRepoEnvBuilder.remove(name);
        }
      }
    }
    this.repoEnv = ImmutableMap.copyOf(repoEnvBuilder);
    this.nonstrictRepoEnv = ImmutableMap.copyOf(nonstrictRepoEnvBuilder);
    this.buildResultListener = new BuildResultListener();
    this.eventBus.register(this.buildResultListener);

    this.commandLinePathFactory =
        CommandLinePathFactory.create(runtime.getFileSystem(), directories);

    this.remoteAnalysisCachingEventListener = new RemoteAnalysisCachingEventListener();
    this.eventBus.register(remoteAnalysisCachingEventListener);
  }

  private Path computeWorkingDirectory(CommonCommandOptions commandOptions)
      throws AbruptExitException {
    Path workspace = getWorkspace();
    Path workingDirectory;
    if (directories.inWorkspace()) {
      PathFragment clientCwd = commandOptions.getClientCwd();
      if (clientCwd.containsUplevelReferences()) {
        throw new AbruptExitException(
            DetailedExitCode.of(
                FailureDetail.newBuilder()
                    .setMessage("Client cwd '" + clientCwd + "' contains uplevel references")
                    .setClientEnvironment(
                        FailureDetails.ClientEnvironment.newBuilder()
                            .setCode(FailureDetails.ClientEnvironment.Code.CLIENT_CWD_MALFORMED)
                            .build())
                    .build()));
      }
      if (clientCwd.isAbsolute() && !clientCwd.startsWith(workspace.asFragment())) {
        throw new AbruptExitException(
            DetailedExitCode.of(
                FailureDetail.newBuilder()
                    .setMessage(
                        String.format(
                            "Client cwd '%s' is not inside workspace '%s'", clientCwd, workspace))
                    .setClientEnvironment(
                        FailureDetails.ClientEnvironment.newBuilder()
                            .setCode(FailureDetails.ClientEnvironment.Code.CLIENT_CWD_MALFORMED)
                            .build())
                    .build()));
      }
      workingDirectory = workspace.getRelative(clientCwd);
    } else {
      workingDirectory = FileSystemUtils.getWorkingDirectory(runtime.getFileSystem());
    }
    return workingDirectory;
  }

  public BlazeRuntime getRuntime() {
    return runtime;
  }

  public Clock getClock() {
    return runtime.getClock();
  }

  public CommandExtensionReporter getCommandExtensionReporter() {
    return commandExtensionReporter;
  }

  void notifyOnCrash(String message) {
    shutdownReasonConsumer.accept(message);
    if (!Thread.currentThread().equals(commandThread)) {
      // Give shutdown hooks priority in JVM and stop generating more data for modules to consume.
      commandThread.interrupt();
    }
  }

  public OptionsProvider getStartupOptionsProvider() {
    return runtime.getStartupOptionsProvider();
  }

  public BlazeWorkspace getBlazeWorkspace() {
    return workspace;
  }

  public BlazeDirectories getDirectories() {
    return directories;
  }

  @Nullable // Null for commands that don't have PackageOptions (version, help, shutdown, etc).
  public PathPackageLocator getPackageLocator() {
    return packageLocator;
  }

  /** Returns the reporter for events. */
  public Reporter getReporter() {
    return reporter;
  }

  // TODO: b/395157821 - Replace env.getReporter().getOutErr() with env.getReporterOutErr().
  public OutErr getReporterOutErr() {
    return reporter.getOutErr();
  }

  public EventBus getEventBus() {
    return eventBus;
  }

  public BlazeModule.ModuleEnvironment getBlazeModuleEnvironment() {
    return blazeModuleEnvironment;
  }

  /**
   * Return an unmodifiable view of the blaze client's environment when it invoked the current
   * command.
   */
  public ImmutableMap<String, String> getClientEnv() {
    return clientEnv;
  }

  public Command getCommand() {
    return command;
  }

  public String getCommandName() {
    return command.name();
  }

  public OptionsParsingResult getOptions() {
    return options;
  }

  /** {@code --config} definitions for this invocation. */
  public ConfigFlagDefinitions getConfigFlagDefinitions() {
    return configFlagDefinitions;
  }

  public InvocationPolicy getInvocationPolicy() {
    return invocationPolicy;
  }

  void setInvocationPolicyFlags(ImmutableList<OptionAndRawValue> invocationPolicyFlags) {
    this.invocationPolicyFlags = invocationPolicyFlags;
  }

  public ImmutableList<OptionAndRawValue> getInvocationPolicyFlags() {
    return invocationPolicyFlags;
  }

  /**
   * Records the updated command options after {@code PROJECT.scl} flags are applied in {@code
   * BuildTool}. Unlike {@link #getOptions()}, this is only set when {@code PROJECT.scl} flags are
   * applied and remains {@code null} otherwise.
   */
  public void setUpdatedOptions(OptionsParsingResult updatedOptions) {
    this.updatedOptions = checkNotNull(updatedOptions);
  }

  /**
   * Returns the updated options recorded by {@link #setUpdatedOptions} when {@code PROJECT.scl}
   * flags are applied in {@code BuildTool}, or {@code null} if {@link #getOptions()} was not
   * updated.
   */
  @Nullable
  public OptionsParsingResult getUpdatedOptions() {
    return updatedOptions;
  }

  /**
   * Return an ordered version of the client environment restricted to those variables allowlisted
   * by the command-line options to be inheritable by actions.
   */
  public Map<String, String> getAllowlistedActionEnv() {
    return filterClientEnv(visibleActionEnv);
  }

  /**
   * Return an ordered version of the client environment restricted to those variables allowlisted
   * by the command-line options to be inheritable by actions.
   */
  public Map<String, String> getAllowlistedTestEnv() {
    return filterClientEnv(visibleTestEnv);
  }

  /**
   * This should be the source of truth for whether this build should be run with merged analysis
   * and execution phases.
   */
  public boolean withMergedAnalysisAndExecutionSourceOfTruth() {
    return mergedAnalysisAndExecution;
  }

  public void setMergedAnalysisAndExecution(boolean value) {
    mergedAnalysisAndExecution = value;
    getSkyframeExecutor()
        .setMergedSkyframeAnalysisExecutionSupplier(
            this::withMergedAnalysisAndExecutionSourceOfTruth);
  }

  private Map<String, String> filterClientEnv(Set<String> vars) {
    Map<String, String> result = new TreeMap<>();
    for (String var : vars) {
      String value = clientEnv.get(var);
      if (value != null) {
        result.put(var, value);
      }
    }
    return Collections.unmodifiableMap(result);
  }

  private static ImmutableMap<String, String> makeMapFromMapEntries(
      List<Map.Entry<String, String>> mapEntryList) {
    Map<String, String> result = new TreeMap<>();
    for (Map.Entry<String, String> entry : mapEntryList) {
      result.put(entry.getKey(), entry.getValue());
    }
    return ImmutableMap.copyOf(result);
  }

  private UUID computeCommandId(UUID idFromOptions, List<String> warnings, int attemptNumber) {
    // TODO(b/67895628): Stop reading ids from the environment after the compatibility window has
    // passed.
    UUID commandId = idFromOptions;
    if (commandId == null) { // Try to set the clientId from the client environment.
      String uuidString = clientEnv.getOrDefault("BAZEL_INTERNAL_INVOCATION_ID", "");
      if (!uuidString.isEmpty()) {
        try {
          commandId = UUID.fromString(uuidString);
          warnings.add(
              "BAZEL_INTERNAL_INVOCATION_ID is set. This will soon be deprecated in favor of "
                  + "--invocation_id. Please switch to using the flag.");
        } catch (IllegalArgumentException e) {
          // String was malformed, so we will resort to generating a random UUID
          return UUID.randomUUID();
        }
      } else {
        return UUID.randomUUID();
      }
    }
    // When retrying a command, the retry has to use a different command ID. BES backends can still
    // link the invocations since their build ID will be the same and the attempt number will be
    // increased.
    if (attemptNumber > 1) {
      return UUID.randomUUID();
    }
    return commandId;
  }

  public TimestampGranularityMonitor getTimestampGranularityMonitor() {
    return timestampGranularityMonitor;
  }

  public PackageManager getPackageManager() {
    return getSkyframeExecutor().getPackageManager();
  }

  public PathFragment getRelativeWorkingDirectory() {
    return relativeWorkingDirectory;
  }

  public Duration getWaitTime() {
    return waitTime;
  }

  /**
   * Returns why the client started a new server for this command, or null if the command runs on a
   * server that was already running or in batch mode.
   */
  @Nullable
  public ServerStart getServerStart() {
    if (runtime
        .getStartupOptionsProvider()
        .getOptions(BlazeServerStartupOptions.class)
        .getBatch()) {
      // The client may still pass a reason if it had to stop a running server.
      return null;
    }
    CommonCommandOptions commandOptions = options.getOptions(CommonCommandOptions.class);
    ServerStart.Reason reason;
    switch (commandOptions.getRestartReason()) {
      case "no_restart" -> {
        return null;
      }
      case "no_daemon" -> reason = ServerStart.Reason.NO_DAEMON;
      case "new_version" -> reason = ServerStart.Reason.NEW_VERSION;
      case "new_options" -> reason = ServerStart.Reason.NEW_OPTIONS;
      case "pid_file_but_no_server" -> reason = ServerStart.Reason.PID_FILE_BUT_NO_SERVER;
      case "server_vanished" -> reason = ServerStart.Reason.SERVER_VANISHED;
      case "server_unresponsive" -> reason = ServerStart.Reason.SERVER_UNRESPONSIVE;
      case "workspace_directory_changed" ->
          reason = ServerStart.Reason.WORKSPACE_DIRECTORY_CHANGED;
      default -> reason = ServerStart.Reason.UNKNOWN;
    }
    return ServerStart.newBuilder()
        .setReason(reason)
        .addAllChangedStartupOptions(commandOptions.getChangedStartupOptions())
        .build();
  }

  List<OutErr> getOutputListeners() {
    List<OutErr> result = new ArrayList<>();
    for (BlazeModule module : runtime.getBlazeModules()) {
      OutErr listener = module.getOutputListener();
      if (listener != null) {
        result.add(listener);
      }
    }
    return result;
  }

  /**
   * Returns the UUID that Blaze uses to identify everything logged from the current build command.
   * It's also used to invalidate Skyframe nodes that are specific to a certain invocation, such as
   * the build info.
   */
  public UUID getCommandId() {
    return commandId;
  }

  /**
   * Returns the ID that Blaze uses to identify everything logged from the current build request.
   * TODO(olaola): this should be a prefixed UUID, but some existing clients still use arbitrary
   * strings, so we accept these when passed by environment variable for compatibility.
   */
  public String getBuildRequestId() {
    return buildRequestId;
  }

  public SkyframeExecutor getSkyframeExecutor() {
    return workspace.getSkyframeExecutor();
  }

  /**
   * Returns the path of the repo contents cache directory, or {@code null} if the repo contents
   * cache is disabled.
   */
  @Nullable
  public Path getRepoContentsCachePath() {
    return getSkyframeExecutor().getRepoContentsCachePath();
  }

  public SkyframeBuildView getSkyframeBuildView() {
    return getSkyframeExecutor().getSkyframeBuildView();
  }

  /**
   * Returns the working directory of the server.
   *
   * <p>This is often the first entry on the {@code --package_path}, but not always. Callers should
   * certainly not make this assumption. The Path returned may be null; for example, when the
   * command is invoked outside a workspace.
   */
  @Nullable
  public Path getWorkspace() {
    return directories.getWorkingDirectory();
  }

  /**
   * Returns the output base directory associated with this Blaze server process. This is the base
   * directory for shared Blaze state as well as tool and strategy specific subdirectories.
   */
  public Path getOutputBase() {
    return directories.getOutputBase();
  }

  /**
   * Returns the execution root directory associated with this Blaze server process. This is where
   * all input and output files visible to the actual build reside.
   */
  public Path getExecRoot() {
    return directories.getExecRoot();
  }

  /**
   * Returns the directory where actions' temporary files will be written. Is below the directory
   * returned by {@link #getExecRoot}.
   */
  public Path getActionTempsDirectory() {
    return directories.getActionTempsDirectory(getExecRoot());
  }

  /**
   * Returns the {@link RunfilesTreeUpdater} for this command, lazily creating it on first use.
   *
   * <p>All spawn strategies (local, sandboxed, worker) share this one instance so that staging of a
   * runfiles tree under {@code --nobuild_runfile_links} is serialized across strategies via the
   * updater's dedup map. Per-strategy instances would let two strategies reconcile the same tree
   * concurrently and race on {@code createSymbolicLink} ({@code EEXIST}). This is reachable under
   * dynamic execution: the local branch stages a tree via the {@code worker} strategy while the
   * remote branch fails over to the {@code local} strategy ({@code --remote_local_fallback}) and
   * stages the same tree into the same execroot path at the same time.
   *
   * <p>Scoped to the command, not static: the dedup map caches completed futures and never evicts,
   * which is correct within a build (a tree's contents are fixed) but would wrongly skip a tree
   * that changed in a later build.
   */
  public RunfilesTreeUpdater getRunfilesTreeUpdater() {
    synchronized (runfilesTreeUpdaterLock) {
      if (runfilesTreeUpdater == null) {
        runfilesTreeUpdater = new RunfilesTreeUpdater(getExecRoot(), getXattrProvider());
      }
      return runfilesTreeUpdater;
    }
  }

  /**
   * Returns the working directory of the {@code blaze} client process.
   *
   * <p>This may be equal to {@code BlazeRuntime#getWorkspace()}, or beneath it.
   *
   * @see #getWorkspace()
   */
  public Path getWorkingDirectory() {
    return workingDirectory;
  }

  /**
   * Returns the {@link OutputService} to use, or {@code null} if this is not a command that
   * performs analysis according to {@linkplain Command#buildPhase()}.
   */
  @Nullable
  public OutputService getOutputService() {
    return outputService;
  }

  /**
   * Returns workspace information obtained from the {@linkplain
   * com.google.devtools.build.lib.skyframe.DiffAwareness.View#getWorkspaceInfo() diff} or null.
   *
   * <p>We store workspace info as an optimization to allow sharing of information about the
   * workspace if it was derived from the diff at the time of synchronizing the workspace. This way
   * we can make it available earlier during the build and avoid retrieving it again.
   */
  @Nullable
  public WorkspaceInfoFromDiff getWorkspaceInfoFromDiff() {
    return workspaceInfoFromDiff;
  }

  public ResourceManager getLocalResourceManager() {
    return resourceManager;
  }

  /**
   * Prevents any further interruption of this command by modules, and returns the final {@link
   * DetailedExitCode} from modules, or null if no modules requested an abrupt exit.
   *
   * <p>Always returns the same value on subsequent calls.
   */
  @Nullable
  public DetailedExitCode finalizeDetailedExitCode() {
    // Set the pending exception so that further calls to exit(AbruptExitException) don't lead to
    // unwanted thread interrupts.
    if (pendingException.compareAndSet(null, Optional.empty())) {
      return null;
    }
    if (Thread.currentThread() == commandThread) {
      // We may have interrupted the thread in the process, so clear the interrupted bit.
      // Whether the command was interrupted or not, it's about to be over, so don't interrupt later
      // things happening on this thread.
      Thread.interrupted();
    }
    // Extract the exit code (it can be null if someone has already called finalizeExitCode()).
    return getPendingDetailedExitCode();
  }

  /** Returns the current exit code requested by modules, or null if no exit has been requested. */
  @Nullable
  private DetailedExitCode getPendingDetailedExitCode() {
    AbruptExitException exception = getPendingException();
    return exception == null ? null : exception.getDetailedExitCode();
  }

  /**
   * Retrieves the exception currently queued by a Blaze module.
   *
   * <p>Prefer {@link #getPendingDetailedExitCode} or {@link #throwPendingException} where
   * appropriate.
   */
  @Nullable
  public AbruptExitException getPendingException() {
    Optional<AbruptExitException> abruptExitExceptionMaybe = pendingException.get();
    return abruptExitExceptionMaybe == null ? null : abruptExitExceptionMaybe.orElse(null);
  }

  /**
   * Throws the exception currently queued by a Blaze module.
   *
   * <p>This should be called as often as is practical so that errors are reported as soon as
   * possible. Ideally, we'd not need this, but the event bus swallows exceptions so we raise the
   * exception this way.
   */
  public void throwPendingException() throws AbruptExitException {
    AbruptExitException exception = getPendingException();
    if (exception != null) {
      if (Thread.currentThread() == commandThread) {
        // Throwing this exception counts as the requested interruption. Clear the interrupted bit.
        Thread.interrupted();
      }
      throw exception;
    }
  }

  /**
   * Initializes and syncs the graph with the given options, readying it for the next evaluation.
   *
   * @throws IllegalStateException if the method has already been called in this environment.
   */
  public void syncPackageLoading(OptionsProvider options)
      throws InterruptedException, AbruptExitException {
    // We want to ensure that we're never calling #syncPackageLoading twice in the same build
    // because it does the very expensive work of diffing the cache between incremental builds.
    // {@link SequencedSkyframeExecutor#handleDiffs} is the particular method we don't want to be
    // calling twice. We could feasibly factor it out of this call.
    if (hasSyncedPackageLoading) {
      throw new IllegalStateException(
          "We should never call this method more than once over the course of a single command");
    }
    hasSyncedPackageLoading = true;
    workspaceInfoFromDiff =
        getSkyframeExecutor()
            .sync(
                reporter,
                packageLocator,
                commandId,
                clientEnv,
                repoEnv,
                timestampGranularityMonitor,
                quiescingExecutors,
                options,
                getCommandName(),
                command.buildPhase().executes());
  }

  /** Returns true if {@link #syncPackageLoading} has already been called. */
  public boolean hasSyncedPackageLoading() {
    return hasSyncedPackageLoading;
  }

  public void recordLastExecutionTime() {
    workspace.recordLastExecutionTime(commandStartTime);
  }

  public long getCommandStartTime() {
    return commandStartTime;
  }

  /**
   * Calls {@link SkyframeExecutor#decideKeepIncrementalState} with this command's options.
   *
   * <p>Must be called prior to {@link BlazeModule#beforeCommand} so that modules can use the result
   * of {@link SkyframeExecutor#tracksStateForIncrementality}.
   */
  public void decideKeepIncrementalState() {
    SkyframeExecutor skyframeExecutor = getSkyframeExecutor();
    skyframeExecutor.setActive(false);
    var commonOptions = options.getOptions(CommonCommandOptions.class);
    var keepStateAfterBuildOption = options.getOptions(KeepStateAfterBuildOption.class);
    var analysisOptions = options.getOptions(AnalysisOptions.class);
    skyframeExecutor.decideKeepIncrementalState(
        runtime.getStartupOptionsProvider().getOptions(BlazeServerStartupOptions.class).getBatch(),
        keepStateAfterBuildOption.getKeepStateAfterBuild(),
        commonOptions.getTrackIncrementalState(),
        commonOptions.getHeuristicallyDropNodes(),
        analysisOptions != null && analysisOptions.getDiscardAnalysisCache(),
        reporter);
  }

  /**
   * Hook method called by the BlazeCommandDispatcher prior to the dispatch of each command.
   *
   * <p>Both {@link #decideKeepIncrementalState} and {@link BlazeModule#beforeCommand} on each
   * module should have already been called before this.
   *
   * @throws AbruptExitException if this command is unsuitable to be run as specified
   */
  @VisibleForTesting
  public void beforeCommand(InvocationPolicy invocationPolicy) throws AbruptExitException {
    CommonCommandOptions commonOptions = options.getOptions(CommonCommandOptions.class);
    eventBus.post(new BuildMetadataEvent(makeMapFromMapEntries(commonOptions.getBuildMetadata())));
    eventBus.post(
        new GotOptionsEvent(runtime.getStartupOptionsProvider(), options, invocationPolicy));
    throwPendingException();

    outputService = null;
    BlazeModule outputModule = null;
    if (command.buildPhase().analyzes() || command.name().equals("clean")) {
      // Output service should only affect commands that execute actions, but due to the legacy
      // wiring of BuildTool.java, this covers analysis-only commands as well.
      //
      // TODO: fix this.
      for (BlazeModule module : runtime.getBlazeModules()) {
        OutputService moduleService = module.getOutputService();
        if (moduleService != null) {
          if (outputService != null) {
            throw new IllegalStateException(
                String.format(
                    "More than one module (%s and %s) returns an output service",
                    module.getClass(), outputModule.getClass()));
          }
          outputService = moduleService;
          outputModule = module;
        }
      }
      if (outputService == null) {
        outputService = new LocalOutputService(directories);
      }
    }

    SkyframeExecutor skyframeExecutor = getSkyframeExecutor();
    skyframeExecutor.setOutputService(outputService);
    skyframeExecutor.noteCommandStart();

    // Start the performance and memory profilers.
    runtime.beforeCommand(this, commonOptions);

    runtime.commandStart(this);

    eventBus.post(new CommandStartEvent());

    // Modules notified on commandStart or subscribed to CommandStartEvent may create pending
    // exceptions.
    throwPendingException();
  }

  /**
   * Returns the environment for repository rules and module extensions, which is constructed as
   * follows:
   *
   * <ul>
   *   <li>the client environment as the base;
   *   <li>if {@code --experimental_strict_repo_env} is set, only the variables {@code PATH} and, on
   *       Windows only, {@code PATHEXT}, {@code SYSTEMDRIVE} and {@code SYSTEMROOT} are kept;
   *   <li>finally, {@code --repo_env} is applied on top of that.
   * </ul>
   */
  public ImmutableMap<String, String> getRepoEnv() {
    return repoEnv;
  }

  /**
   * Returns the environment for inherently local, non-hermetic operations associated with
   * repository rules and module extensions, such as credential helpers. It is constructed as
   * follows:
   *
   * <ul>
   *   <li>the client environment as the base;
   *   <li>finally, {@code --repo_env} is applied on top of that.
   * </ul>
   *
   * <p>This differs from {@link #getRepoEnv()} in that it does not apply {@code
   * --experimental_strict_repo_env}, and thus always includes the full client environment as a
   * base.
   */
  public ImmutableMap<String, String> getNonstrictRepoEnv() {
    return nonstrictRepoEnv;
  }

  /** Returns the file cache to use during this build. */
  public InputMetadataProvider getFileCache() {
    if (fileCache == null) {
      synchronized (fileCacheLock) {
        if (fileCache == null) {
          fileCache =
              new SingleBuildFileCache(
                  getExecRoot().getPathString(),
                  PathFragment.create(directories.getRelativeOutputPath()),
                  runtime.getFileSystem(),
                  syscallCache);
        }
      }
    }
    return fileCache;
  }

  public ActionOutputDirectoryHelper getOutputDirectoryHelper() {
    synchronized (outputDirectoryHelperLock) {
      if (outputDirectoryHelper == null) {
        var buildRequestOptions = options.getOptions(BuildRequestOptions.class);
        outputDirectoryHelper =
            new ActionOutputDirectoryHelper(buildRequestOptions.getDirectoryCreationCacheSpec());
      }
      return outputDirectoryHelper;
    }
  }

  /** Use {@link #getXattrProvider} when possible: see documentation of {@link SyscallCache}. */
  public SyscallCache getSyscallCache() {
    return syscallCache;
  }

  public XattrProvider getXattrProvider() {
    return syscallCache;
  }

  public QuiescingExecutors getQuiescingExecutors() {
    return quiescingExecutors;
  }

  /**
   * Returns the {@linkplain
   * com.google.devtools.build.lib.server.CommandProtos.RunRequest#getCommandExtensions extensions}
   * passed to the server for this command.
   *
   * <p>Extensions are arbitrary messages containing additional per-command information.
   */
  public ImmutableList<Any> getCommandExtensions() {
    return commandExtensions;
  }

  /**
   * Returns the {@linkplain
   * com.google.devtools.build.lib.server.CommandProtos.RunResponse#getCommandExtensions extensions}
   * to be passed to the client for this command.
   *
   * <p>Extensions are arbitrary messages containing additional execution results.
   */
  public ImmutableList<Any> getResponseExtensions() {
    return responseExtensions.build();
  }

  public void addResponseExtensions(Iterable<Any> extensions) {
    responseExtensions.addAll(extensions);
  }

  public BuildResultListener getBuildResultListener() {
    return buildResultListener;
  }

  /**
   * Sets the listener to be notified when target pattern parsing fails.
   *
   * <p>Only a single listener may be registered per command invocation; calling this method when a
   * listener has already been set throws {@link IllegalStateException}.
   */
  public void setParsingFailedListener(BiConsumer<String, String> listener) {
    checkState(this.parsingFailedListener == null, "ParsingFailedListener already set");
    this.parsingFailedListener = checkNotNull(listener);
  }

  public BiConsumer<String, String> getParsingFailedListener() {
    BiConsumer<String, String> listener = this.parsingFailedListener;
    return listener != null ? listener : (unusedPattern, unusedMessage) -> {};
  }

  public CommandLinePathFactory getCommandLinePathFactory() {
    return commandLinePathFactory;
  }

  public void ensureBuildInfoPosted() {
    if (buildInfoPosted) {
      return;
    }
    ImmutableSortedMap<String, String> workspaceStatus =
        workspace
            .getWorkspaceStatusActionFactory()
            .createDummyWorkspaceStatus(workspaceInfoFromDiff);
    eventBus.post(new BuildInfoEvent(workspaceStatus));
  }

  @Subscribe
  @SuppressWarnings("unused")
  void gotBuildInfo(BuildInfoEvent event) {
    buildInfoPosted = true;
  }

  @Subscribe
  public void additionalConfigurationChangeEvent(AdditionalConfigurationChangeEvent event) {
    additionalConfigurationChangeEvent = Optional.of(event);
  }

  public Optional<AdditionalConfigurationChangeEvent> getAdditionalConfigurationChangeEvent() {
    return additionalConfigurationChangeEvent;
  }

  /**
   * Returns the number of the invocation attempt, starting at 1 and increasing by 1 for each new
   * attempt. Can be used to determine if there is a build retry by {@code
   * --experimental_remote_cache_eviction_retries}.
   */
  public int getAttemptNumber() {
    return attemptNumber;
  }

  public HttpDownloader getHttpDownloader() {
    return httpDownloader;
  }

  public DelegatingDownloader getDownloaderDelegate() {
    return delegatingDownloader;
  }

  /**
   * Retrieves the idle tasks stats from a previous idle period, if this command was preceded by
   * one.
   */
  @Nullable
  public ImmutableList<IdleTask.Result> getIdleTaskResultsFromPreviousIdlePeriod() {
    return idleTaskResultsFromPreviousIdlePeriod;
  }

  /** Registers a task to be executed during an idle period following this command. */
  public void addIdleTask(IdleTask idleTask) {
    idleTasks.add(idleTask);
  }

  /** Returns the list of registered idle tasks. */
  public ImmutableList<IdleTask> getIdleTasks() {
    return idleTasks.build();
  }

  /** Records metadata for an input file read from command options during this command. */
  public void recordCommandInputFile(String type, long size) {
    commandInputFiles.add(new CommandInputFile(checkNotNull(type), size));
  }

  /** Returns metadata for all input files read from command options during this command. */
  public ImmutableList<CommandInputFile> getCommandInputFiles() {
    return ImmutableList.copyOf(commandInputFiles);
  }

  public void setVersionGetter(LongVersionGetter versionGetter) {
    this.versionGetter = versionGetter;
  }

  @Nullable
  public LongVersionGetter getVersionGetter() {
    return versionGetter;
  }

  public void setUseFakeStampData(boolean useFakeStampData) {
    this.useFakeStampData = useFakeStampData;
  }

  public boolean getUseFakeStampData() {
    return useFakeStampData;
  }

  public void setOriginatingUser(@Nullable String originatingUser) {
    this.originatingUser = originatingUser;
  }

  @Nullable
  public String getOriginatingUser() {
    return originatingUser;
  }

  public void setUiEventHandler(UiEventHandler uiEventHandler) {
    checkState(this.uiEventHandler == null, "UiEventHandler already set");
    this.uiEventHandler = checkNotNull(uiEventHandler);
    eventBus.register(uiEventHandler);
    reporter.addHandler(uiEventHandler);
  }

  public UiEventHandler getUiEventHandler() {
    return checkNotNull(uiEventHandler, "UiEventHandler was not set");
  }
  /**
   * Registers a listener to be notified once the global make environment map is available.
   *
   * <p>Only a single listener may be registered per command invocation; calling this method when a
   * listener has already been set throws {@link IllegalStateException}.
   */
  public void setMakeEnvironmentListener(Consumer<Map<String, String>> listener) {
    checkState(this.makeEnvironmentListener == null, "MakeEnvironmentListener already set");
    this.makeEnvironmentListener = checkNotNull(listener);
  }

  public Consumer<Map<String, String>> getMakeEnvironmentListener() {
    Consumer<Map<String, String>> listener = this.makeEnvironmentListener;
    return listener != null ? listener : unused -> {};
  }
  public void setBuildMetrics(BuildMetrics buildMetrics) {
    this.buildMetrics = checkNotNull(buildMetrics);
  }

  @Nullable
  public BuildMetrics getBuildMetrics() {
    return buildMetrics;
  }

  public void setCanonicalCommandLineEvent(
      CommandLineEvent.CanonicalCommandLineEvent canonicalCommandLineEvent) {
    this.canonicalCommandLineEvent = checkNotNull(canonicalCommandLineEvent);
  }

  @Nullable
  public CommandLineEvent.CanonicalCommandLineEvent getCanonicalCommandLineEvent() {
    return canonicalCommandLineEvent;
  }

  public void setProfile(@Nullable InstrumentationOutput profile) {
    this.profile = profile;
  }

  /**
   * Returns the {@link InstrumentationOutput} for the JSON trace profile started for this command,
   * or {@code null} if profiling is disabled or failed to initialize.
   */
  @Nullable
  public InstrumentationOutput getProfile() {
    return profile;
  }
}
