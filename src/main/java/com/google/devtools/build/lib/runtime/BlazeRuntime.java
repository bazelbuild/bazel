// Copyright 2014 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.devtools.build.lib.util.DetailedExitCode.DetailedExitCodeComparator.chooseMoreImportantWithFirstIfTie;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.util.concurrent.TimeUnit.MILLISECONDS;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.common.eventbus.EventBus;
import com.google.common.eventbus.SubscriberExceptionHandler;
import com.google.common.flogger.GoogleLogger;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.BlazeVersionInfo;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.test.CoverageReportActionFactory;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.bugreport.Crash;
import com.google.devtools.build.lib.bugreport.CrashContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventArtifactUploader;
import com.google.devtools.build.lib.buildeventstream.BuildEventProtocolOptions;
import com.google.devtools.build.lib.buildtool.BuildRequestOptions;
import com.google.devtools.build.lib.buildtool.CommandPrecompleteEvent;
import com.google.devtools.build.lib.buildtool.OutputDirectoryLinksUtils;
import com.google.devtools.build.lib.buildtool.buildevent.ProfilerStartedEvent;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.clock.Clock;
import com.google.devtools.build.lib.cmdline.LabelNameDeduper;
import com.google.devtools.build.lib.collect.nestedset.NestedSetInterner;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.events.OutputFilter;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.packages.Package.Builder.PackageSettings;
import com.google.devtools.build.lib.packages.PackageFactory;
import com.google.devtools.build.lib.packages.PackageLoadingListener;
import com.google.devtools.build.lib.packages.PackageOverheadEstimator;
import com.google.devtools.build.lib.packages.PackageValidator;
import com.google.devtools.build.lib.profiler.LocalResourceUsageCollectors;
import com.google.devtools.build.lib.profiler.MemoryProfiler;
import com.google.devtools.build.lib.profiler.ProfilePhase;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.Profiler.Format;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.query2.QueryEnvironmentFactory;
import com.google.devtools.build.lib.query2.engine.QueryEnvironment.QueryFunction;
import com.google.devtools.build.lib.query2.query.output.OutputFormatter;
import com.google.devtools.build.lib.query2.query.output.OutputFormatters;
import com.google.devtools.build.lib.runtime.BlazeModule.ModuleFileSystem;
import com.google.devtools.build.lib.runtime.CommandDispatcher.UiVerbosity;
import com.google.devtools.build.lib.runtime.InstrumentationOutputFactory.DestinationRelativeTo;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.sandbox.cgroups.VirtualCgroup;
import com.google.devtools.build.lib.sandbox.cgroups.proto.CgroupsInfoProtos.CgroupsInfo;
import com.google.devtools.build.lib.server.CommandProtos.EnvironmentVariable;
import com.google.devtools.build.lib.server.CommandProtos.ExecRequest;
import com.google.devtools.build.lib.server.CommandServer;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Filesystem;
import com.google.devtools.build.lib.server.FailureDetails.JniLinking;
import com.google.devtools.build.lib.server.GcAndInternerShrinkingIdleTask;
import com.google.devtools.build.lib.server.GrpcCommandServer;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.server.InstallBaseGarbageCollectorIdleTask;
import com.google.devtools.build.lib.server.PidFileWatcher;
import com.google.devtools.build.lib.server.ShutdownHooks;
import com.google.devtools.build.lib.server.signal.InterruptSignalHandler;
import com.google.devtools.build.lib.shell.CommandException;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.CustomExitCodePublisher;
import com.google.devtools.build.lib.util.CustomFailureDetailPublisher;
import com.google.devtools.build.lib.util.DebugLoggerConfigurator;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.FileSystemLock;
import com.google.devtools.build.lib.util.FileSystemLock.LockMode;
import com.google.devtools.build.lib.util.InterruptedFailureDetails;
import com.google.devtools.build.lib.util.LoggingUtil;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.Pair;
import com.google.devtools.build.lib.util.SerializedAbruptExitException;
import com.google.devtools.build.lib.util.StringEncoding;
import com.google.devtools.build.lib.util.TestType;
import com.google.devtools.build.lib.util.ThreadUtils;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.worker.WorkerProcessMetricsCollector;
import com.google.devtools.common.options.CommandNameCache;
import com.google.devtools.common.options.InvocationPolicyParser;
import com.google.devtools.common.options.OptionDefinition;
import com.google.devtools.common.options.OptionPriority.PriorityCategory;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.devtools.common.options.OptionsProvider;
import com.google.devtools.common.options.TriState;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.protobuf.ByteString;
import java.io.Closeable;
import java.io.File;
import java.io.FileDescriptor;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.lang.reflect.Type;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.logging.Handler;
import java.util.logging.LogManager;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;

/**
 * The BlazeRuntime class encapsulates the immutable configuration of the current instance. These
 * runtime settings and services are available to most parts of any Blaze application for the
 * duration of the batch run or server lifetime.
 *
 * <p>The parts specific to the current command are stored in {@link CommandEnvironment}.
 */
public final class BlazeRuntime implements BugReport.BlazeRuntimeInterface {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final FileSystem fileSystem;
  private final UUID instanceId;
  private final ImmutableList<BlazeModule> blazeModules;
  private final ImmutableList<BlazeService> blazeServices;
  private final Map<String, BlazeCommand> commandMap = new LinkedHashMap<>();
  private final Clock clock;
  private final Runnable abruptShutdownHandler;

  private final PackageFactory packageFactory;
  private final ConfiguredRuleClassProvider ruleClassProvider;
  // For bazel info.
  private final ImmutableMap<String, InfoItem> infoItems;
  // For bazel query.
  private final QueryEnvironmentFactory queryEnvironmentFactory;
  private final ImmutableList<QueryFunction> queryFunctions;
  private final ImmutableList<OutputFormatter> queryOutputFormatters;

  private final AtomicReference<DetailedExitCode> storedExitCode = new AtomicReference<>();

  // TODO(b/1030062): If multiple commands can ever run simultaneously, this should be a set of
  //  command environments, with environments removed in some after-command hook.
  // Null if a command is not in progress.
  @Nullable private volatile CommandEnvironment env = null;

  @Nullable private volatile UUID mostRecentInvocationId = null;

  // We pass this through here to make it available to the MasterLogWriter.
  private final OptionsParsingResult startupOptionsProvider;

  private final ProjectFile.Provider projectFileProvider;
  private final QueryRuntimeHelper.Factory queryRuntimeHelperFactory;
  private final InvocationPolicy moduleInvocationPolicy;
  private final SubscriberExceptionHandler eventBusExceptionHandler;
  private final BugReporter bugReporter;
  private final String productName;
  private final BuildEventArtifactUploaderFactoryMap buildEventArtifactUploaderFactoryMap;
  private final ActionKeyContext actionKeyContext;
  @Nullable private final RepositoryRemoteHelpersFactory repositoryRemoteHelpersFactory;

  // Workspace state (currently exactly one workspace per server)
  private BlazeWorkspace workspace;

  private final InstrumentationOutputFactory instrumentationOutputFactory;

  @SuppressWarnings("unused")
  @Nullable
  private final FileSystemLock installBaseLock;

  private final CgroupsInfo cgroupsInfo;

  private final boolean deleteOutputBaseOnShutdown;
  @Nullable private volatile String lastSymlinkPrefix = null;

  private final Runnable forcedGcAction;

  @Nullable private ScheduledExecutorService forcedGcExecutor;

  private BlazeRuntime(
      FileSystem fileSystem,
      UUID instanceId,
      QueryEnvironmentFactory queryEnvironmentFactory,
      ImmutableList<QueryFunction> queryFunctions,
      ImmutableList<OutputFormatter> queryOutputFormatters,
      PackageFactory pkgFactory,
      ConfiguredRuleClassProvider ruleClassProvider,
      ImmutableMap<String, InfoItem> infoItems,
      ActionKeyContext actionKeyContext,
      Clock clock,
      Runnable abruptShutdownHandler,
      OptionsParsingResult startupOptionsProvider,
      ImmutableList<BlazeModule> blazeModules,
      ImmutableList<BlazeService> blazeServices,
      SubscriberExceptionHandler eventBusExceptionHandler,
      BugReporter bugReporter,
      ProjectFile.Provider projectFileProvider,
      QueryRuntimeHelper.Factory queryRuntimeHelperFactory,
      InvocationPolicy moduleInvocationPolicy,
      Iterable<BlazeCommand> commands,
      String productName,
      BuildEventArtifactUploaderFactoryMap buildEventArtifactUploaderFactoryMap,
      RepositoryRemoteHelpersFactory repositoryRemoteHelpersFactory,
      InstrumentationOutputFactory instrumentationOutputFactory,
      FileSystemLock installBaseLock,
      boolean deleteOutputBaseOnShutdown,
      Runnable forcedGcAction) {
    // Server state
    this.fileSystem = fileSystem;
    this.instanceId = instanceId;
    this.blazeModules = blazeModules;
    this.blazeServices = blazeServices;
    overrideCommands(commands);

    this.packageFactory = pkgFactory;
    this.projectFileProvider = projectFileProvider;
    this.queryRuntimeHelperFactory = queryRuntimeHelperFactory;
    this.moduleInvocationPolicy = moduleInvocationPolicy;

    this.ruleClassProvider = ruleClassProvider;
    this.infoItems = infoItems;
    this.actionKeyContext = actionKeyContext;
    this.clock = clock;
    this.abruptShutdownHandler = abruptShutdownHandler;
    this.startupOptionsProvider = startupOptionsProvider;
    this.queryEnvironmentFactory = queryEnvironmentFactory;
    this.queryFunctions = queryFunctions;
    this.queryOutputFormatters = queryOutputFormatters;
    this.eventBusExceptionHandler = eventBusExceptionHandler;
    this.bugReporter = bugReporter;

    CommandNameCache.CommandNameCacheInstance.INSTANCE.setCommandNameCache(
        new CommandNameCacheImpl(commandMap));
    this.productName = productName;
    this.buildEventArtifactUploaderFactoryMap = buildEventArtifactUploaderFactoryMap;
    this.repositoryRemoteHelpersFactory = repositoryRemoteHelpersFactory;
    this.instrumentationOutputFactory = instrumentationOutputFactory;
    this.installBaseLock = installBaseLock;
    this.deleteOutputBaseOnShutdown = deleteOutputBaseOnShutdown;
    this.cgroupsInfo = VirtualCgroup.getInstance().cgroupsInfo();
    this.forcedGcAction = forcedGcAction;
  }

  public BlazeWorkspace initWorkspace(BlazeDirectories directories, BinTools binTools)
      throws AbruptExitException {
    Preconditions.checkState(this.workspace == null);
    WorkspaceBuilder builder = new WorkspaceBuilder(directories, binTools);
    for (BlazeModule module : blazeModules) {
      module.workspaceInit(this, directories, builder);
    }
    this.workspace = builder.build(this, packageFactory, eventBusExceptionHandler);
    return workspace;
  }

  @Nullable
  public CoverageReportActionFactory getCoverageReportActionFactory(
      OptionsProvider commandOptions) {
    CoverageReportActionFactory firstFactory = null;
    for (BlazeModule module : blazeModules) {
      CoverageReportActionFactory factory = module.getCoverageReportFactory(commandOptions);
      if (factory != null) {
        Preconditions.checkState(
            firstFactory == null, "only one Bazel Module can have a Coverage Report Factory");
        firstFactory = factory;
      }
    }
    return firstFactory;
  }

  /**
   * Adds the given command under the given name to the map of commands.
   *
   * @throws AssertionError if the name is already used by another command.
   */
  private void addCommand(BlazeCommand command) {
    String name = command.getClass().getAnnotation(Command.class).name();
    if (commandMap.containsKey(name)) {
      throw new IllegalStateException("Command name or alias " + name + " is already used.");
    }
    commandMap.put(name, command);
  }

  @VisibleForTesting
  public void overrideCommands(Iterable<BlazeCommand> commands) {
    commandMap.clear();
    for (BlazeCommand command : commands) {
      addCommand(command);
    }
  }

  public InvocationPolicy getModuleInvocationPolicy() {
    return moduleInvocationPolicy;
  }

  private BuildEventArtifactUploader newUploader(
      CommandEnvironment env, String buildEventUploadStrategy) throws IOException {
    return buildEventArtifactUploaderFactoryMap.select(buildEventUploadStrategy).create(env);
  }

  /**
   * Implements automatic profile management.
   *
   * <ul>
   *   <li>computes the path to write the profile for the current command to
   *   <li>does garbage collection for profiles from previous commands based on the <code>
   * --profiles_to_retain</code> flag
   * </ul>
   *
   * @return the path this command's profile should be written to
   */
  @VisibleForTesting
  static Path manageProfiles(Path dir, String commandId, int retentionWindow) throws IOException {
    var prefix = "command-";
    var suffix = ".profile.gz";
    record PathAndMtime(Path path, long mtime) {}
    var old = new ArrayList<PathAndMtime>();
    for (var dirent : dir.readdir(Symlinks.FOLLOW)) {
      if (dirent.getName().startsWith(prefix) && dirent.getName().endsWith(suffix)) {
        var path = dir.getChild(dirent.getName());
        old.add(new PathAndMtime(path, path.stat().getLastModifiedTimeNanos()));
      }
    }
    old.sort(Comparator.comparingLong(PathAndMtime::mtime));
    var toRemove = Math.max(old.size() - retentionWindow + 1, 0);
    for (var i = 0; i < toRemove; i++) {
      old.get(i).path().delete();
    }
    var profileName = prefix + commandId + suffix;
    return dir.getChild(profileName);
  }

  /** Configure profiling based on the provided options. */
  ProfilerStartedEvent initProfiler(
      boolean tracerEnabled,
      ExtendedEventHandler eventHandler,
      BlazeWorkspace workspace,
      OptionsProvider options,
      CommandEnvironment env,
      long execStartTimeNanos,
      long waitTimeInMs) {
    BuildEventProtocolOptions bepOptions = options.getOptions(BuildEventProtocolOptions.class);
    CommonCommandOptions commandOptions = options.getOptions(CommonCommandOptions.class);
    OutputStream out = null;
    boolean recordFullProfilerData = commandOptions.getRecordFullProfilerData();
    ImmutableSet.Builder<ProfilerTask> profiledTasksBuilder = ImmutableSet.builder();
    Format format = Format.JSON_TRACE_FILE_FORMAT;
    InstrumentationOutput profile = null;
    try {
      if (tracerEnabled) {
        if (commandOptions.getProfilePath() == null) {
          String profileName = "command.profile.gz";
          format = Format.JSON_TRACE_FILE_COMPRESSED_FORMAT;
          if (bepOptions != null && bepOptions.getStreamingLogFileUploads()) {
            profile =
                instrumentationOutputFactory.createBuildEventArtifactInstrumentationOutput(
                    profileName, newUploader(env, bepOptions.getBuildEventUploadStrategy()));
          } else if (commandOptions.getRedirectLocalInstrumentationOutputWrites()) {
            profile =
                instrumentationOutputFactory.createInstrumentationOutput(
                    profileName,
                    PathFragment.create(profileName),
                    DestinationRelativeTo.OUTPUT_BASE,
                    env,
                    eventHandler,
                    /* append= */ null,
                    /* internal= */ null);
          } else {
            var profilePath =
                manageProfiles(
                    workspace.getOutputBase(),
                    env.getCommandId().toString(),
                    commandOptions.getProfilesToRetain());
            profile =
                instrumentationOutputFactory.createLocalOutputWithConvenientName(
                    profileName, profilePath, /* convenienceName= */ profileName);
          }
        } else {
          format =
              commandOptions.getProfilePath().toString().endsWith(".gz")
                  ? Format.JSON_TRACE_FILE_COMPRESSED_FORMAT
                  : Format.JSON_TRACE_FILE_FORMAT;
          profile =
              instrumentationOutputFactory.createInstrumentationOutput(
                  (format == Format.JSON_TRACE_FILE_COMPRESSED_FORMAT)
                      ? "command.profile.gz"
                      : "command.profile.json",
                  /* destination= */ commandOptions.getProfilePath(),
                  DestinationRelativeTo.WORKSPACE_OR_HOME,
                  env,
                  eventHandler,
                  /* append= */ false,
                  /* internal= */ true);
        }
        out = profile.createOutputStream();
        for (ProfilerTask profilerTask : ProfilerTask.values()) {
          if (!profilerTask.isVfs()
              // CRITICAL_PATH corresponds to writing the file.
              && profilerTask != ProfilerTask.CRITICAL_PATH
              && profilerTask != ProfilerTask.SKYFUNCTION
              && profilerTask != ProfilerTask.REPO_CONTENTS_CACHE) {
            profiledTasksBuilder.add(profilerTask);
          }
        }
        profiledTasksBuilder.addAll(commandOptions.getAdditionalProfileTasks());
        if (commandOptions.getRecordFullProfilerData()) {
          profiledTasksBuilder.addAll(EnumSet.allOf(ProfilerTask.class));
        }
      } else if (commandOptions.getAlwaysProfileSlowOperations()) {
        recordFullProfilerData = false;
        out = null;
        for (ProfilerTask profilerTask : ProfilerTask.values()) {
          if (profilerTask.collectsSlowestInstances()) {
            profiledTasksBuilder.add(profilerTask);
          }
        }
      }
      ImmutableSet<ProfilerTask> profiledTasks = profiledTasksBuilder.build();
      if (!profiledTasks.isEmpty()) {
        if (commandOptions.getSlimProfile().isEnabled()
            && commandOptions.getIncludePrimaryOutput()) {
          eventHandler.handle(
              Event.warn(
                  "Enabling both --slim_profile and"
                      + " --experimental_profile_include_primary_output: the \"out\" field"
                      + " will be omitted in merged actions."));
        }
        WorkerProcessMetricsCollector workerProcessMetricsCollector =
            WorkerProcessMetricsCollector.instance();
        workerProcessMetricsCollector.setClock(clock);

        LocalResourceUsageCollectors localResourceUsageCollectors =
            new LocalResourceUsageCollectors(
                bugReporter,
                commandOptions.getCollectSkyframeCounts()
                    ? env.getSkyframeExecutor().getEvaluator().getInMemoryGraph()
                    : null,
                workerProcessMetricsCollector,
                env.getLocalResourceManager());

        localResourceUsageCollectors.addCollectors(
            /* collectWorkerDataInProfiler= */ commandOptions.getCollectWorkerDataInProfiler(),
            /* collectLoadAverage= */ commandOptions.getCollectLoadAverageInProfiler(),
            /* collectSystemNetworkUsage= */ commandOptions.getCollectSystemNetworkUsage(),
            /* collectResourceManagerEstimation= */ commandOptions.getCollectResourceEstimation(),
            /* collectPressureStallIndicators= */ commandOptions
                .getCollectPressureStallIndicators(),
            /* collectSkyframeCounts= */ commandOptions.getCollectSkyframeCounts());

        // Instead of logEvent() we're calling the low level function to pass the timings we took in
        // the launcher. We're setting the INIT phase marker so that it follows immediately the
        // LAUNCH phase.
        long startupTimeNanos = commandOptions.getStartupTime() * 1000000L;
        long waitTimeNanos = waitTimeInMs * 1000000L;
        long clientStartTimeNanos = execStartTimeNanos - startupTimeNanos - waitTimeNanos;

        // TODO(b/457644247): Encapsulate the start params into a config object.
        Profiler.instance()
            .start(
                profiledTasks,
                out,
                format,
                workspace.getOutputBase().toString(),
                env.getCommandId(),
                recordFullProfilerData,
                clock,
                clientStartTimeNanos,
                /* slimProfile= */ commandOptions.getSlimProfile().isEnabled(),
                /* slimProfileSizeLimit= */ commandOptions.getSlimProfile().getSizeLimit(),
                /* includePrimaryOutput= */ commandOptions.getIncludePrimaryOutput(),
                /* includeTargetLabel= */ commandOptions.getProfileIncludeTargetLabel(),
                /* includeConfiguration= */ commandOptions.getProfileIncludeTargetConfiguration(),
                /* collectTaskHistograms= */ commandOptions.getAlwaysProfileSlowOperations());
        Profiler.instance()
            .logSimpleTaskDuration(
                clientStartTimeNanos,
                Duration.ofNanos(startupTimeNanos),
                ProfilerTask.PHASE,
                ProfilePhase.LAUNCH.description);
        if (commandOptions.getExtractDataTime() > 0) {
          Profiler.instance()
              .logSimpleTaskDuration(
                  clientStartTimeNanos,
                  Duration.ofMillis(commandOptions.getExtractDataTime()),
                  ProfilerTask.PHASE,
                  "Extracting Bazel binary");
        }
        if (commandOptions.getWaitTime() > 0) {
          Profiler.instance()
              .logSimpleTaskDuration(
                  clientStartTimeNanos,
                  Duration.ofMillis(commandOptions.getWaitTime()),
                  ProfilerTask.PHASE,
                  "Blocking on busy Bazel server (in client)");
        }
        if (waitTimeInMs > 0) {
          Profiler.instance()
              .logSimpleTaskDuration(
                  clientStartTimeNanos + startupTimeNanos,
                  Duration.ofMillis(waitTimeInMs),
                  ProfilerTask.PHASE,
                  "Blocking on busy Bazel server (in server)");
        }
        Profiler.instance()
            .logSimpleTaskDuration(
                execStartTimeNanos,
                Duration.ZERO,
                ProfilerTask.PHASE,
                ProfilePhase.INIT.description);
      }
    } catch (IOException e) {
      eventHandler.handle(Event.error("Error while creating profile file: " + e.getMessage()));
      profile = null;
    }
    return new ProfilerStartedEvent(profile);
  }

  public FileSystem getFileSystem() {
    return fileSystem;
  }

  /**
   * Returns the ID of this Bazel server instance. It is stable for the lifetime of the server and
   * changes when the server restarts.
   */
  public UUID getInstanceId() {
    return instanceId;
  }

  /**
   * Returns the invocation ID of the most recently started command, or {@code null} if no command
   * has started yet.
   *
   * <p>The ID is intentionally not cleared when a command finishes so that crash reporting
   * infrastructure can still attribute crashes during asynchronous post-invocation work (or idle
   * periods) to the preceding invocation.
   */
  @Nullable
  public UUID getMostRecentInvocationId() {
    return mostRecentInvocationId;
  }

  void setMostRecentInvocationId(UUID invocationId) {
    this.mostRecentInvocationId = invocationId;
  }

  public BlazeWorkspace getWorkspace() {
    return workspace;
  }

  public ActionKeyContext getActionKeyContext() {
    return actionKeyContext;
  }

  /** The directory in which blaze stores the server state - that is, the socket file and a log. */
  public Path getServerDirectory() {
    return workspace.getDirectories().getOutputBase().getChild("server");
  }

  /**
   * Returns the {@link QueryEnvironmentFactory} that should be used to create a {@link
   * com.google.devtools.build.lib.query2.common.AbstractBlazeQueryEnvironment}, whenever one is
   * needed.
   */
  public QueryEnvironmentFactory getQueryEnvironmentFactory() {
    return queryEnvironmentFactory;
  }

  public ImmutableList<QueryFunction> getQueryFunctions() {
    return queryFunctions;
  }

  public ImmutableList<OutputFormatter> getQueryOutputFormatters() {
    return queryOutputFormatters;
  }

  /** Returns the package factory. */
  public PackageFactory getPackageFactory() {
    return packageFactory;
  }

  /** Returns the rule class provider. */
  public ConfiguredRuleClassProvider getRuleClassProvider() {
    return ruleClassProvider;
  }

  public ImmutableMap<String, InfoItem> getInfoItems() {
    return infoItems;
  }

  public Iterable<BlazeModule> getBlazeModules() {
    return blazeModules;
  }

  public Iterable<OptionsSupplier> getOptionsSuppliers() {
    return Iterables.concat(blazeModules, blazeServices);
  }

  /**
   * Returns the first {@link BlazeModule} that is an instance of a given class or interface.
   *
   * @param moduleClass a class or interface that we want to match to a module
   * @param <T> the type of the module's class
   * @return a module that is an instance of the given class or interface, or null if no such module
   *     exists
   */
  @Nullable
  public <T> T getBlazeModule(Class<T> moduleClass) {
    for (BlazeModule module : blazeModules) {
      if (moduleClass.isInstance(module)) {
        return moduleClass.cast(module);
      }
    }
    return null;
  }

  /**
   * Returns the first {@link BlazeService} that is an instance of a given class or interface.
   *
   * @param serviceClass a class or interface that we want to match to a service
   * @param <T> the type of the service's class
   * @return a service that is an instance of the given class or interface, or null if no such
   *     service exists
   */
  @Nullable
  public <T extends BlazeService> T getBlazeService(Class<T> serviceClass) {
    for (BlazeService service : blazeServices) {
      if (serviceClass.isInstance(service)) {
        return serviceClass.cast(service);
      }
    }
    return null;
  }

  /**
   * Returns a provider for project file objects. Can be null if no such provider was set by any of
   * the modules.
   */
  @Nullable
  public ProjectFile.Provider getProjectFileProvider() {
    return projectFileProvider;
  }

  public QueryRuntimeHelper.Factory getQueryRuntimeHelperFactory() {
    return queryRuntimeHelperFactory;
  }

  /**
   * Hook method called by the BlazeCommandDispatcher prior to the dispatch of each command.
   *
   * @param options The CommonCommandOptions used by every command.
   */
  void beforeCommand(CommandEnvironment env, CommonCommandOptions options) {
    this.env = env;
    BuildRequestOptions buildRequestOptions =
        env.getOptions().getOptions(BuildRequestOptions.class);
    if (buildRequestOptions != null) {
      this.lastSymlinkPrefix = buildRequestOptions.getSymlinkPrefix(productName);
    } else if (this.lastSymlinkPrefix == null) {
      this.lastSymlinkPrefix = productName + "-";
    }
    if (options.getMemoryProfilePath() != null) {
      Path memoryProfilePath =
          env.getWorkingDirectory().getRelative(options.getMemoryProfilePath());
      MemoryProfiler.instance()
          .setStableMemoryParameters(
              options.getMemoryProfileStableHeapParameters(),
              env.getOptions()
                  .getOptions(MemoryPressureOptions.class)
                  .getJvmHeapHistogramInternalObjectPattern()
                  .regexPattern());
      try {
        MemoryProfiler.instance().start(memoryProfilePath.getOutputStream());
      } catch (IOException e) {
        env.getReporter()
            .handle(Event.error("Error while creating memory profile file: " + e.getMessage()));
      }
    }

    boolean stateKeptAfterBuild =
        !env.getCommandName().equals("clean")
            && env.getOptions()
                .getOptions(KeepStateAfterBuildOption.class)
                .getKeepStateAfterBuild();
    env.addIdleTask(new GcAndInternerShrinkingIdleTask(stateKeptAfterBuild));

    if (options.getInstallBaseGcMaxAge() != null && !options.getInstallBaseGcMaxAge().isZero()) {
      env.addIdleTask(
          InstallBaseGarbageCollectorIdleTask.create(
              workspace.getDirectories().getInstallBase(), options.getInstallBaseGcMaxAge()));
    }

    if (options.getActionCacheGcMaxAge() != null && !options.getActionCacheGcMaxAge().isZero()) {
      env.addIdleTask(
          workspace.getActionCacheGcIdleTask(
              options.getActionCacheGcIdleDelay(),
              options.getActionCacheGcThreshold() / 100.0f,
              options.getActionCacheGcMaxAge()));
    }

    if (!env.getCommandName().equals("info")) {
      startForcedGcExecutor(options.getForcedGcInterval());
    }
  }

  private void startForcedGcExecutor(Duration interval) {
    if (interval.isZero() || interval.isNegative()) {
      return;
    }
    if (forcedGcExecutor != null) {
      return;
    }
    forcedGcExecutor =
        Executors.newSingleThreadScheduledExecutor(
            new ThreadFactoryBuilder().setNameFormat("forced-gc-thread").setDaemon(true).build());
    var unused =
        forcedGcExecutor.scheduleWithFixedDelay(
            () -> {
              try (var _ = Profiler.instance().profile(ProfilerTask.MANUAL_GC, "forced GC")) {
                forcedGcAction.run();
              }
            },
            interval.toMillis(),
            interval.toMillis(),
            MILLISECONDS);
  }

  public void stopForcedGcExecutor() {
    if (forcedGcExecutor != null) {
      forcedGcExecutor.shutdownNow();
      try (var _ = Profiler.instance().profile("Joining forced GC thread")) {
        Uninterruptibles.awaitTerminationUninterruptibly(forcedGcExecutor);
      }
      forcedGcExecutor = null;
    }
  }

  @Override
  public void cleanUpForCrash(DetailedExitCode exitCode) {
    logger.atInfo().log("Cleaning up in crash: %s", exitCode);
    if (declareExitCode(exitCode)) {
      CommandEnvironment localEnv = env;
      if (localEnv != null) {
        localEnv.notifyOnCrash(
            productName + " is crashing: " + exitCode.getFailureDetail().getMessage());
      }
      // Only try to publish events if we won the exit code race. Otherwise someone else is already
      // exiting for us.
      if (workspace == null) {
        return; // A crash during server startup.
      }
      EventBus eventBus = workspace.getSkyframeExecutor().getEventBus();
      if (eventBus != null) {
        workspace
            .getSkyframeExecutor()
            .postLoggingStatsWhenCrashing(
                new ExtendedEventHandler() {
                  @Override
                  public void post(Postable obj) {
                    eventBus.post(obj);
                  }

                  @Override
                  public void handle(Event event) {}
                });
        eventBus.post(new CrashEvent());
        eventBus.post(new CommandCompleteEvent(exitCode));
      }
    }
    // We don't call #shutDown() here because all it does is shut down the modules, and who knows if
    // they can be trusted.  Instead, we call runtime#shutdownOnCrash() which attempts to cleanly
    // shut down those modules that might have something pending to do as a best-effort operation.
    shutDownModulesOnCrash(exitCode);
  }

  @Nullable
  public DetailedExitCode getCrashExitCode() {
    return storedExitCode.get();
  }

  private boolean declareExitCode(DetailedExitCode detailedExitCode) {
    return storedExitCode.compareAndSet(null, detailedExitCode);
  }

  /**
   * Posts the {@link CommandCompleteEvent}, so that listeners can tidy up. Called by {@link
   * #afterCommand}, and by BugReport when crashing from an exception in an async thread.
   *
   * <p>Returns null if {@code exitCode} was registered as the exit code, and the {@link
   * DetailedExitCode} to use if another thread already registered an exit code.
   */
  @Nullable
  private DetailedExitCode notifyCommandComplete(DetailedExitCode exitCode) {
    if (!declareExitCode(exitCode)) {
      // This command has already been called, presumably because there is a race between the main
      // thread and a worker thread that crashed. Don't try to arbitrate the dispute. If the main
      // thread won the race (unlikely, but possible), this may be incorrectly logged as a success.
      return storedExitCode.get();
    }
    workspace.getSkyframeExecutor().getEventBus().post(new CommandCompleteEvent(exitCode));
    return null;
  }

  /**
   * Hook method called by the BlazeCommandDispatcher after the dispatch of each command. Returns a
   * new exit code in case exceptions were encountered during cleanup of a successful command.
   *
   * <p>A command that already failed keeps its own exit code: a failure in a module's {@link
   * BlazeModule#afterCommand} (for example a Build Event Service upload failure) is reported on
   * the console but does not replace a build or test failure. The module's exit code is used only
   * when the command itself succeeded, so a non-zero exit code that is not a build or test failure
   * means the build or tests passed and only post-command work failed.
   *
   * @param forceKeepStateForTesting ensure that Skyframe state is not cleared despite what the
   *     command line says. This is useful for some tests that exercise {@code
   *     --nokeep_state_after_build} but still want to make assertions over said state. Should only
   *     ever be true for tests.
   */
  @VisibleForTesting
  public BlazeCommandResult afterCommand(
      boolean forceKeepStateForTesting, CommandEnvironment env, BlazeCommandResult commandResult) {
    stopForcedGcExecutor();
    this.env = null;

    // Remove any filters that the command might have added to the reporter.
    env.getReporter().setOutputFilter(OutputFilter.OUTPUT_EVERYTHING);

    DetailedExitCode moduleExitCode = null;

    try {
      workspace.getSkyframeExecutor().notifyCommandComplete(env.getReporter());
    } catch (InterruptedException e) {
      logger.atInfo().withCause(e).log("Interrupted in afterCommand");
      moduleExitCode =
          chooseMoreImportantWithFirstIfTie(
              moduleExitCode,
              InterruptedFailureDetails.detailedExitCode("executor completion interrupted"));
      Thread.currentThread().interrupt();
    }

    // Ensure deterministic ordering of doing the metrics upload before everything else that
    // happens when BuildCompleteEvent is posted.
    env.getEventBus().post(new CommandPrecompleteEvent());

    for (BlazeModule module : blazeModules) {
      try (SilentCloseable c = Profiler.instance().profile(module + ".afterCommand")) {
        module.afterCommand();
      } catch (AbruptExitException e) {
        env.getReporter().handle(Event.error(e.getMessage()));
        logger.atWarning().withCause(e).log("While running afterCommand() on %s", module);
        moduleExitCode = chooseMoreImportantWithFirstIfTie(moduleExitCode, e.getDetailedExitCode());
      }
    }

    env.getEventBus().post(new AfterCommandEvent());

    // Wipe the dependency graph if requested. Note that this method always runs at the end of
    // a commands unless the server crashes, in which case no inmemory state will linger for the
    // next build anyway.
    KeepStateAfterBuildOption keepStateAfterBuildOption =
        env.getOptions().getOptions(KeepStateAfterBuildOption.class);
    if (!keepStateAfterBuildOption.getKeepStateAfterBuild() && !forceKeepStateForTesting) {
      workspace.getSkyframeExecutor().resetEvaluator();
    }

    BlazeCommandResult finalCommandResult;
    if (commandResult.isSuccess() && moduleExitCode != null) {
      if (commandResult.getExecRequest() != null) {
        finalCommandResult =
            BlazeCommandResult.execute(commandResult.getExecRequest(), moduleExitCode);
      } else {
        finalCommandResult = BlazeCommandResult.detailedExitCode(moduleExitCode);
      }
    } else {
      finalCommandResult = commandResult;
    }
    DetailedExitCode otherThreadWonExitCode =
        notifyCommandComplete(finalCommandResult.getDetailedExitCode());
    if (otherThreadWonExitCode != null) {
      finalCommandResult = BlazeCommandResult.detailedExitCode(otherThreadWonExitCode);
    }
    env.getSkyframeExecutor().setEventBus(null);
    env.getSkyframeExecutor().setOutputService(null);
    NestedSetInterner.clear();
    LabelNameDeduper.clear();

    // Some module's commandComplete() relies on the stoppage of profiler. And it is impossible the
    // profiler is needed after all `BlazeModule.afterCommand`s are executed.
    // See b/331203854#comment124 for more details.
    try {
      Profiler.instance().stop();
    } catch (IOException e) {
      env.getReporter().handle(Event.error("Error while writing profile file: " + e.getMessage()));
    }

    for (BlazeModule module : blazeModules) {
      try (SilentCloseable closeable = Profiler.instance().profile(module + ".commandComplete")) {
        module.commandComplete();
      }
    }

    ImmutableList<IdleTask> idleTasks = env.getIdleTasks();
    if (!idleTasks.isEmpty()) {
      finalCommandResult = BlazeCommandResult.withIdleTasks(finalCommandResult, idleTasks);
    }

    env.getReporter().cleanup();
    actionKeyContext.clear();
    DebugLoggerConfigurator.flushServerLog();
    storedExitCode.set(null);
    return BlazeCommandResult.withResponseExtensions(
        finalCommandResult, env.getResponseExtensions());
  }

  /**
   * Returns the Clock-instance used for the entire build. Before, individual classes (such as
   * Profiler) used to specify the type of clock (e.g. EpochClock) they wanted to use. This made it
   * difficult to get Blaze working on Windows as some of the clocks available for Linux aren't
   * (directly) available on Windows. Setting the Blaze-wide clock upon construction of BlazeRuntime
   * allows injecting whatever Clock instance should be used from BlazeMain.
   *
   * @return The Blaze-wide clock
   */
  public Clock getClock() {
    return clock;
  }

  /**
   * Returns the {@link BugReporter} that should be used when filing bug reports, if possible. Use
   * this in preference to {@link BugReport#sendBugReport} for ease of testing codepaths that file
   * bug reports.
   */
  public BugReporter getBugReporter() {
    return bugReporter;
  }

  public OptionsParsingResult getStartupOptionsProvider() {
    return startupOptionsProvider;
  }

  public Map<String, BlazeCommand> getCommandMap() {
    return commandMap;
  }

  /** Invokes {@link BlazeModule#blazeShutdown()} on all registered modules. */
  public void shutdown() {
    try {
      for (BlazeModule module : blazeModules) {
        module.blazeShutdown();
      }
    } finally {
      DebugLoggerConfigurator.flushServerLog();
    }
  }

  public void prepareForAbruptShutdown() {
    if (abruptShutdownHandler != null) {
      abruptShutdownHandler.run();
    }
  }

  /** Invokes {@link BlazeModule#blazeShutdownOnCrash} on all registered modules. */
  private void shutDownModulesOnCrash(DetailedExitCode exitCode) {
    // TODO(b/167592709): remove verbose logging when bug resolved.
    logger.atInfo().log("Shutting down modules on crash: %s", blazeModules);
    try {
      for (BlazeModule module : blazeModules) {
        logger.atInfo().log("Shutting down %s on crash", module);
        module.blazeShutdownOnCrash(exitCode);
      }
    } finally {
      DebugLoggerConfigurator.flushServerLog();
    }
  }

  /** Creates a BuildOptions class for the given options taken from an {@link OptionsProvider}. */
  public BuildOptions createBuildOptions(OptionsProvider optionsProvider) {
    return BuildOptions.of(
        ruleClassProvider.getFragmentRegistry().getOptionsClasses(), optionsProvider);
  }

  /**
   * Main method for the Blaze server startup. Note: This method logs exceptions to remote servers.
   * Do not add this to a unittest.
   */
  public static void main(
      Iterable<Class<? extends BlazeModule>> blazeModuleClasses,
      Iterable<BlazeService> blazeServices,
      String[] args,
      @Nullable Throwable delayedJniLinkingError) {
    // Transform args into Bazel's internal string representation.
    args = Arrays.stream(args).map(StringEncoding::platformToInternal).toArray(String[]::new);
    setupUncaughtHandlerAtStartup(args);
    ImmutableList<BlazeModule> blazeModules = createBlazeModules(blazeModuleClasses);
    // blaze.cc will put --batch first if the user set it.
    if (args.length >= 1 && args[0].equals("--batch")) {
      // Run Blaze in batch mode.
      exit(batchMain(blazeModules, blazeServices, args, delayedJniLinkingError));
    }
    logger.atInfo().log(
        "Starting Bazel server with pid %d, args %s",
        ProcessHandle.current().pid(), SafeRequestLogging.redactArguments(Arrays.asList(args)));
    try {
      // Run Blaze in server mode.
      exit(
          serverMain(
              blazeModules, blazeServices, OutErr.SYSTEM_OUT_ERR, args, delayedJniLinkingError));
    } catch (RuntimeException | Error e) { // A definite bug...
      Crash crash = Crash.from(e);
      BugReport.handleCrash(crash, CrashContext.keepAlive().withArgs(args));
      exit(crash.getDetailedExitCode().getExitCode().getNumericExitCode());
    }
  }

  @SuppressWarnings("SystemExitOutsideMain")
  private static void exit(int exitCode) {
    // b/177077523: Best effort to kill all child processes. If there is any child process running,
    // System.exit will block forever.
    ProcessHandle.current().children().forEach(ProcessHandle::destroyForcibly);
    System.exit(exitCode);
  }

  @VisibleForTesting
  public static ImmutableList<BlazeModule> createBlazeModules(
      Iterable<Class<? extends BlazeModule>> moduleClasses) {
    ImmutableList.Builder<BlazeModule> result = ImmutableList.builder();
    for (Class<? extends BlazeModule> moduleClass : moduleClasses) {
      try {
        BlazeModule module = moduleClass.getConstructor().newInstance();
        result.add(module);
      } catch (Throwable e) {
        throw new IllegalStateException("Cannot instantiate module " + moduleClass.getName(), e);
      }
    }

    return result.build();
  }

  /** Command line options split in to two parts: startup options and everything else. */
  @VisibleForTesting
  static class CommandLineOptions {
    private final ImmutableList<String> startupArgs;
    private final ImmutableList<String> otherArgs;

    CommandLineOptions(ImmutableList<String> startupArgs, ImmutableList<String> otherArgs) {
      this.startupArgs = Preconditions.checkNotNull(startupArgs);
      this.otherArgs = Preconditions.checkNotNull(otherArgs);
    }

    public ImmutableList<String> getStartupArgs() {
      return startupArgs;
    }

    public ImmutableList<String> getOtherArgs() {
      return otherArgs;
    }
  }

  /**
   * Splits given options into two lists - arguments matching options defined in this class and
   * everything else, while preserving order in each list.
   *
   * <p>Note that this method relies on the startup options always being in the <code>--flag=ARG
   * </code> form (instead of <code>--flag ARG</code>). This is enforced by <code>GetArgumentArray()
   * </code> in <code>blaze.cc</code> by reconstructing the startup options from their parsed
   * versions instead of using <code>argv</code> verbatim.
   */
  static CommandLineOptions splitStartupOptions(
      Iterable<OptionsSupplier> suppliers, String... args) {
    List<String> prefixes = new ArrayList<>();
    List<OptionDefinition> startupOptions = new ArrayList<>();
    for (Class<? extends OptionsBase> defaultOptions :
        BlazeCommandUtils.getStartupOptions(suppliers)) {
      startupOptions.addAll(OptionDefinition.getOptionDefinitions(defaultOptions));
    }

    for (OptionDefinition optionDefinition : startupOptions) {
      Type optionType = optionDefinition.getType();
      prefixes.add("--" + optionDefinition.getOptionName());
      if (optionType == boolean.class || optionType == TriState.class) {
        prefixes.add("--no" + optionDefinition.getOptionName());
      }
    }

    List<String> startupArgs = new ArrayList<>();
    List<String> otherArgs = Lists.newArrayList(args);

    for (Iterator<String> argi = otherArgs.iterator(); argi.hasNext(); ) {
      String arg = argi.next();
      if (!arg.startsWith("--")) {
        break; // stop at command - all startup options would be specified before it.
      }
      for (String prefix : prefixes) {
        if (arg.startsWith(prefix)) {
          startupArgs.add(arg);
          argi.remove();
          break;
        }
      }
    }
    return new CommandLineOptions(
        ImmutableList.copyOf(startupArgs), ImmutableList.copyOf(otherArgs));
  }

  @Nullable
  private static String getSlowInterruptMessageSuffix(Iterable<BlazeModule> modules) {
    String slowInterruptMessageSuffix = null;
    for (BlazeModule module : modules) {
      String message = module.getSlowThreadInterruptMessageSuffix();
      if (message != null) {
        checkState(
            slowInterruptMessageSuffix == null,
            "Two messages: %s %s (%s)",
            slowInterruptMessageSuffix,
            message,
            module);
        slowInterruptMessageSuffix = message;
      }
    }
    return slowInterruptMessageSuffix;
  }

  private static InterruptSignalHandler captureSigint(@Nullable String slowInterruptMessage) {
    Thread mainThread = Thread.currentThread();
    AtomicInteger numInterrupts = new AtomicInteger();

    Runnable interruptWatcher =
        () -> {
          int count = 0;
          // Not an actual infinite loop because it's run in a daemon thread.
          while (true) {
            count++;
            Uninterruptibles.sleepUninterruptibly(10, TimeUnit.SECONDS);
            logger.atWarning().log("Slow interrupt number %d in batch mode", count);
            ThreadUtils.warnAboutSlowInterrupt(slowInterruptMessage);
          }
        };

    return new InterruptSignalHandler() {
      @Override
      public void run() {
        logger.atInfo().log("User interrupt");
        OutErr.SYSTEM_OUT_ERR.printErrLn("Bazel received an interrupt");
        mainThread.interrupt();

        int curNumInterrupts = numInterrupts.incrementAndGet();
        if (curNumInterrupts == 1) {
          Thread interruptWatcherThread = new Thread(interruptWatcher, "interrupt-watcher");
          interruptWatcherThread.setDaemon(true);
          interruptWatcherThread.start();
        } else if (curNumInterrupts == 2) {
          logger.atWarning().log("Second --batch interrupt: Reverting to JVM SIGINT handler");
          uninstall();
        }
      }
    };
  }

  /**
   * A main method that runs blaze commands in batch mode. The return value indicates the desired
   * exit status of the program.
   */
  private static int batchMain(
      Iterable<BlazeModule> blazeModules,
      Iterable<BlazeService> blazeServices,
      String[] args,
      @Nullable Throwable delayedJniLinkingError) {
    InterruptSignalHandler signalHandler =
        captureSigint(getSlowInterruptMessageSuffix(blazeModules));
    CommandLineOptions commandLineOptions =
        splitStartupOptions(Iterables.concat(blazeModules, blazeServices), args);
    logger.atInfo().log(
        "Running Bazel in batch mode with pid %d, startup args %s",
        ProcessHandle.current().pid(),
        SafeRequestLogging.redactArguments(commandLineOptions.getStartupArgs()));

    BlazeRuntime runtime;
    InvocationPolicy policy;
    BlazeServerStartupOptions startupOptions;

    try {
      runtime =
          newRuntime(
              blazeModules,
              blazeServices,
              commandLineOptions.getStartupArgs(),
              delayedJniLinkingError,
              /* abruptShutdownHandler= */ null);
      startupOptions = runtime.startupOptionsProvider.getOptions(BlazeServerStartupOptions.class);
      policy =
          InvocationPolicyParser.parsePolicy(
              StringEncoding.internalToUnicode(startupOptions.getInvocationPolicy()));
    } catch (OptionsParsingException e) {
      OutErr.SYSTEM_OUT_ERR.printErrLn(e.getMessage());
      return ExitCode.COMMAND_LINE_ERROR.getNumericExitCode();
    } catch (AbruptExitException e) {
      OutErr.SYSTEM_OUT_ERR.printErrLn(e.getMessage());
      return e.getExitCode().getNumericExitCode();
    }

    if (runtime.deleteOutputBaseOnShutdown) {
      ShutdownHooks.createAndRegister().deleteOutputBaseAtExit(runtime::deleteOutputBase);
    }

    ImmutableList.Builder<Pair<String, String>> startupOptionsFromCommandLine =
        ImmutableList.builder();
    for (String option : commandLineOptions.getStartupArgs()) {
      startupOptionsFromCommandLine.add(new Pair<>("", option));
    }

    BlazeCommandDispatcher dispatcher =
        new BlazeCommandDispatcher(runtime, BlazeCommandDispatcher.UNKNOWN_SERVER_PID);
    boolean shutdownDone = false;

    try {
      logger.atInfo().log(
          "%s", SafeRequestLogging.getRequestLogString(commandLineOptions.getOtherArgs()));
      BlazeCommandResult result =
          dispatcher.exec(
              policy,
              commandLineOptions.getOtherArgs(),
              OutErr.SYSTEM_OUT_ERR,
              Duration.ZERO,
              startupOptions.getQuiet() ? UiVerbosity.QUIET : UiVerbosity.NORMAL,
              "batch client",
              runtime.clock.currentTimeMillis(),
              Optional.of(startupOptionsFromCommandLine.build()),
              /* idleTaskResultsSupplier= */ () -> ImmutableList.of(),
              /* commandExtensions= */ ImmutableList.of(),
              /* commandExtensionReporter= */ (ext) -> {});
      if (result.getExecRequest() == null) {
        // Simple case: we are given an exit code
        return result.getExitCode().getNumericExitCode();
      }

      // Not so simple case: we need to execute a binary on shutdown. exec() is not accessible from
      // Java and is impossible on Windows in any case, so we just execute the binary after getting
      // out of the way as completely as possible and forward its exit code.
      // When this code is executed, no locks are held: the client lock is released by the client
      // before it executes any command and the server lock is handled by BlazeCommandDispatcher,
      // whose job is done by the time we get here.
      runtime.shutdown();
      dispatcher.shutdown();
      shutdownDone = true;
      signalHandler.uninstall();
      ExecRequest request = result.getExecRequest();

      String[] argv = new String[request.getArgvCount()];
      for (int i = 0; i < argv.length; i++) {
        argv[i] = internalBytesToPlatformString(request.getArgv(i));
      }
      String workingDirectory = internalBytesToPlatformString(request.getWorkingDirectory());
      try {
        ProcessBuilder process =
            new ProcessBuilder().command(argv).directory(new File(workingDirectory)).inheritIO();

        for (int i = 0; i < request.getEnvironmentVariableToClearCount(); i++) {
          process
              .environment()
              .remove(internalBytesToPlatformString(request.getEnvironmentVariableToClear(i)));
        }

        for (int i = 0; i < request.getEnvironmentVariableCount(); i++) {
          EnvironmentVariable variable = request.getEnvironmentVariable(i);
          process
              .environment()
              .put(
                  internalBytesToPlatformString(variable.getName()),
                  internalBytesToPlatformString(variable.getValue()));
        }

        return process.start().waitFor();
      } catch (IOException e) {
        // We are in batch mode, thus, stdout/stderr are the same as that of the client.
        System.err.println("Cannot execute process for 'run' command: " + e.getMessage());
        logger.atSevere().withCause(e).log("Exception while executing binary from 'run' command");
        return ExitCode.LOCAL_ENVIRONMENTAL_ERROR.getNumericExitCode();
      }
    } catch (InterruptedException e) {
      // This is almost main(), so it's okay to just swallow it. We are exiting soon.
      return ExitCode.INTERRUPTED.getNumericExitCode();
    } finally {
      if (!shutdownDone) {
        runtime.shutdown();
        dispatcher.shutdown();
      }
    }
  }

  /**
   * A main method that does not send email. The return value indicates the desired exit status of
   * the program.
   */
  private static int serverMain(
      Iterable<BlazeModule> blazeModules,
      Iterable<BlazeService> blazeServices,
      OutErr outErr,
      String[] args,
      @Nullable Throwable delayedJniLinkingError) {
    InterruptSignalHandler sigintHandler = null;
    try {
      AtomicReference<CommandServer> commandServerRef = new AtomicReference<>();
      Runnable prepareForAbruptShutdown = () -> commandServerRef.get().prepareForAbruptShutdown();
      BlazeRuntime runtime =
          newRuntime(
              blazeModules,
              blazeServices,
              Arrays.asList(args),
              delayedJniLinkingError,
              prepareForAbruptShutdown);

      // server.pid was written in the C++ launcher after fork() but before exec(). The client only
      // accesses the pid file after connecting to the socket which ensures that it gets the correct
      // pid value.
      Path pidFile = runtime.getServerDirectory().getRelative("server.pid.txt");
      int serverPid = readPidFile(pidFile);
      PidFileWatcher pidFileWatcher = new PidFileWatcher(pidFile, serverPid);
      pidFileWatcher.start();

      ShutdownHooks shutdownHooks = ShutdownHooks.createAndRegister();
      shutdownHooks.cleanupPidFile(pidFile, pidFileWatcher);
      if (runtime.deleteOutputBaseOnShutdown) {
        shutdownHooks.deleteOutputBaseAtExit(runtime::deleteOutputBase);
      }

      BlazeCommandDispatcher dispatcher = new BlazeCommandDispatcher(runtime, serverPid);
      BlazeServerStartupOptions startupOptions =
          runtime.startupOptionsProvider.getOptions(BlazeServerStartupOptions.class);
      CommandServer commandServer =
          CommandServer.create(
              new GrpcCommandServer(),
              dispatcher,
              shutdownHooks,
              pidFileWatcher,
              runtime.clock,
              startupOptions.getCommandPort(),
              runtime.getServerDirectory(),
              serverPid,
              startupOptions.getMaxIdleSeconds(),
              startupOptions.getShutdownOnLowSysMem(),
              startupOptions.getIdleServerTasks(),
              getSlowInterruptMessageSuffix(blazeModules));
      commandServerRef.set(commandServer);

      // Register the signal handler.
      sigintHandler =
          new InterruptSignalHandler() {
            @Override
            public void run() {
              logger.atSevere().log("User interrupt");
              commandServer.interrupt();
            }
          };

      commandServer.serveAndAwaitTermination();
      runtime.shutdown();
      dispatcher.shutdown();
      return ExitCode.SUCCESS.getNumericExitCode();
    } catch (OptionsParsingException e) {
      outErr.printErrLn(e.getMessage());
      return ExitCode.COMMAND_LINE_ERROR.getNumericExitCode();
    } catch (AbruptExitException e) {
      outErr.printErrLn(e.getMessage());
      e.printStackTrace(new PrintStream(outErr.getErrorStream(), true));
      FailureDetail failureDetail = e.getDetailedExitCode().getFailureDetail();
      if (failureDetail != null) {
        CustomFailureDetailPublisher.maybeWriteFailureDetailFile(failureDetail);
      }
      return e.getExitCode().getNumericExitCode();
    } finally {
      if (sigintHandler != null) {
        sigintHandler.uninstall();
      }
    }
  }

  /**
   * Parses the command line arguments into a {@link OptionsParser} object.
   *
   * <p>This function needs to parse the --option_sources option manually so that the real option
   * parser can set the source for every option correctly. If that cannot be parsed or is missing,
   * we just report an unknown source for every startup option.
   */
  private static OptionsParsingResult parseStartupOptions(
      Iterable<OptionsSupplier> suppliers, List<String> args) throws OptionsParsingException {
    ImmutableList<Class<? extends OptionsBase>> optionClasses =
        BlazeCommandUtils.getStartupOptions(suppliers);

    // First parse the command line so that we get the option_sources argument
    OptionsParser parser =
        OptionsParser.builder().optionsClasses(optionClasses).allowResidue(false).build();
    parser.parse(PriorityCategory.COMMAND_LINE, null, args);
    Map<String, String> optionSources =
        parser.getOptions(BlazeServerStartupOptions.class).getOptionSources();
    Function<OptionDefinition, String> sourceFunction =
        option ->
            !optionSources.containsKey(option.getOptionName())
                ? "default"
                : optionSources.get(option.getOptionName()).isEmpty()
                    ? "command line"
                    : optionSources.get(option.getOptionName());

    // Then parse the command line again, this time with the correct option sources
    parser = OptionsParser.builder().optionsClasses(optionClasses).allowResidue(false).build();
    parser.parseWithSourceFunction(
        PriorityCategory.COMMAND_LINE, sourceFunction, args, /* fallbackData= */ null);
    return parser;
  }

  /**
   * Creates a new blaze runtime, given the install and output base directories.
   *
   * <p>Note: This method can and should only be called once per startup, as it also creates the
   * filesystem object that will be used for the runtime. So it should only ever be called from the
   * main method of the Blaze program.
   *
   * @param args Blaze startup options.
   * @return a new BlazeRuntime instance initialized with the given filesystem and directories, and
   *     an error string that, if not null, describes a fatal initialization failure that makes this
   *     runtime unsuitable for real commands
   */
  private static BlazeRuntime newRuntime(
      Iterable<BlazeModule> blazeModules,
      Iterable<BlazeService> blazeServices,
      List<String> args,
      @Nullable Throwable delayedJniLinkingError,
      @Nullable Runnable abruptShutdownHandler)
      throws AbruptExitException, OptionsParsingException {
    OptionsParsingResult options =
        parseStartupOptions(Iterables.concat(blazeModules, blazeServices), args);
    BlazeServerStartupOptions startupOptions = options.getOptions(BlazeServerStartupOptions.class);

    // Install user-specified redactions before anything logs a command line.
    SafeRequestLogging.setRedactedClientEnvNames(startupOptions.getRedactClientEnv());

    // Set up the failure detail path first, so that it can communicate problems with other flags
    // and module initialization.
    PathFragment failureDetailOut = startupOptions.getFailureDetailOut();
    if (failureDetailOut == null || !failureDetailOut.isAbsolute()) { // (includes "" default case)
      throw new IllegalArgumentException(
          "Bad --failure_detail_out option specified: '" + failureDetailOut + "'");
    }
    CustomFailureDetailPublisher.setFailureDetailFilePath(failureDetailOut.getPathString());

    for (BlazeService service : blazeServices) {
      try {
        service.globalInit(options, blazeServices);
      } catch (SerializedAbruptExitException e) {
        throw AbruptExitException.fromSerialized(e);
      }
    }

    for (BlazeModule module : blazeModules) {
      module.globalInit(options, blazeServices);
    }

    String productName = startupOptions.getProductName().toLowerCase(Locale.US);

    PathFragment workspaceDirectory = startupOptions.getWorkspaceDirectory();

    PathFragment outputUserRoot = startupOptions.getOutputUserRoot();
    PathFragment installBase = startupOptions.getInstallBase();
    PathFragment outputBase = startupOptions.getOutputBase();
    PathFragment execRootBase = outputBase.getRelative(ServerDirectories.EXECROOT);

    // Emit a helpful error message (now that we have the install base path handy) if we detected a
    // JNI linking error earlier.
    if (delayedJniLinkingError != null) {
      System.err.printf(
          "JNI initialization failed: %s. Possibly your installation has been corrupted; if this"
              + " problem persists, try 'rm -fr %s'.\n",
          delayedJniLinkingError.getMessage(), installBase);
      throw new AbruptExitException(
          DetailedExitCode.of(
              FailureDetail.newBuilder()
                  .setMessage(delayedJniLinkingError.getMessage())
                  .setJniLinking(JniLinking.newBuilder().setCode(JniLinking.Code.JNI_LINKING_ERROR))
                  .build()));
    }

    // From the point of view of the Java program --install_base, --output_base, --output_user_root,
    // and --failure_detail_out are mandatory options, despite the comment in their declarations.

    if (installBase == null || !installBase.isAbsolute()) { // (includes "" default case)
      throw new IllegalArgumentException(
          "Bad --install_base option specified: '" + installBase + "'");
    }
    if (outputUserRoot != null && !outputUserRoot.isAbsolute()) { // (includes "" default case)
      throw new IllegalArgumentException(
          "Bad --output_user_root option specified: '" + outputUserRoot + "'");
    }
    if (outputBase != null && !outputBase.isAbsolute()) { // (includes "" default case)
      throw new IllegalArgumentException(
          "Bad --output_base option specified: '" + outputBase + "'");
    }

    FileSystem nativeFs = null;
    Optional<Root> virtualSourceRoot = Optional.empty();
    for (BlazeModule module : blazeModules) {
      ModuleFileSystem moduleFs = module.getFileSystem(options);
      if (moduleFs != null) {
        Preconditions.checkState(nativeFs == null, "more than one module returns a file system");
        nativeFs = moduleFs.fileSystem();
        virtualSourceRoot = moduleFs.virtualSourceRoot();
      }
    }

    Preconditions.checkNotNull(nativeFs, "No module set the file system");

    FileSystem maybeFsForBuildArtifacts = null;
    for (BlazeModule module : blazeModules) {
      FileSystem maybeFs = module.getFileSystemForBuildArtifacts(nativeFs);
      if (maybeFs != null) {
        checkState(
            maybeFsForBuildArtifacts == null,
            "more than one module returns a file system for build artifacts");
        maybeFsForBuildArtifacts = maybeFs;
      }
    }

    FileSystem fs = MoreObjects.firstNonNull(maybeFsForBuildArtifacts, nativeFs);

    FileSystemLock installBaseLock = null;
    if (startupOptions.getLockInstallBase()) {
      // Acquire a shared lock on the install base to prevent it from being garbage collected by
      // another server while this server is running. Note that the client must already hold a
      // shared lock on the install base at this time (which it will release once it successfully
      // connects to the server), so failure to obtain the lock is not expected.
      // The lock is never released explicitly, so as not to risk releasing it while the install
      // base is still in use. It goes away when the server process dies.
      try {
        installBaseLock =
            FileSystemLock.tryGet(
                nativeFs.getPath(installBase.replaceName(installBase.getBaseName() + ".lock")),
                LockMode.SHARED);
      } catch (IOException e) {
        throw createFilesystemExitException(
            "Failed to acquire shared lock on install base: " + e.getMessage(),
            Filesystem.Code.FAILED_TO_LOCK_INSTALL_BASE,
            e);
      }
    }

    SubscriberExceptionHandler currentHandlerValue = null;
    for (BlazeModule module : blazeModules) {
      SubscriberExceptionHandler newHandler = module.getEventBusAndAsyncExceptionHandler();
      if (newHandler != null) {
        Preconditions.checkState(
            currentHandlerValue == null, "Two handlers given. Last module: %s", module);
        currentHandlerValue = newHandler;
      }
    }
    if (currentHandlerValue == null) {
      if (startupOptions.getFatalEventBusExceptions()) {
        currentHandlerValue = (exception, context) -> BugReport.handleCrash(exception);
      } else {
        currentHandlerValue =
            (exception, context) -> {
              if (context == null) {
                BugReport.handleCrash(exception);
              } else {
                BugReport.sendBugReport(
                    exception, ImmutableList.of(), "Failure in EventBus subscriber");
              }
            };
      }
    }
    SubscriberExceptionHandler subscriberExceptionHandler = currentHandlerValue;
    Thread.setDefaultUncaughtExceptionHandler(
        new Thread.UncaughtExceptionHandler() {
          @SuppressWarnings("NullArgumentForNonNullParameter")
          @Override
          public void uncaughtException(Thread thread, Throwable throwable) {
            subscriberExceptionHandler.handleException(throwable, null);
          }
        });

    // Set the hook used to display Starlark source lines in a stack trace.
    EvalException.setSourceReaderSupplier(
        () ->
            loc -> {
              try {
                // TODO(adonovan): opt: cache seen files, as the stack often repeats the same files.
                Path path = fs.getPath(PathFragment.create(loc.file()));
                // Reading the file as Latin-1 is equivalent to reading raw bytes, which matches
                // Bazel's internal encoding for strings (see StringEncoding).
                ImmutableList<String> lines = FileSystemUtils.readLinesAsLatin1(path);
                return lines.size() >= loc.line() ? lines.get(loc.line() - 1) : null;
              } catch (Throwable unused) {
                // ignore any failure (e.g. ENOENT, security manager rejecting I/O)
              }
              return null;
            });

    Path outputUserRootPath = fs.getPath(outputUserRoot);
    Path installBasePath = fs.getPath(installBase);
    Path outputBasePath = fs.getPath(outputBase);
    Path execRootBasePath = fs.getPath(execRootBase);
    Path workspaceDirectoryPath = null;
    if (!workspaceDirectory.equals(PathFragment.EMPTY_FRAGMENT)) {
      workspaceDirectoryPath = nativeFs.getPath(workspaceDirectory);
    }

    ServerDirectories serverDirectories =
        new ServerDirectories(
            installBasePath,
            outputBasePath,
            outputUserRootPath,
            execRootBasePath,
            virtualSourceRoot.orElse(null),
            startupOptions.getInstallMD5());
    Clock clock = BlazeClock.instance();
    BlazeRuntime.Builder runtimeBuilder =
        new BlazeRuntime.Builder()
            .setProductName(productName)
            .setFileSystem(fs)
            .setServerDirectories(serverDirectories)
            .setActionKeyContext(new ActionKeyContext())
            .setStartupOptionsProvider(options)
            .setClock(clock)
            .setAbruptShutdownHandler(abruptShutdownHandler)
            .setEventBusExceptionHandler(subscriberExceptionHandler)
            .setInstallBaseLock(installBaseLock);

    if (TestType.isInTest() && System.getenv("NO_CRASH_ON_LOGGING_IN_TEST") == null) {
      LoggingUtil.installRemoteLogger(getTestCrashLogger());
    }

    for (BlazeModule blazeModule : blazeModules) {
      runtimeBuilder.addBlazeModule(blazeModule);
    }

    for (BlazeService blazeService : blazeServices) {
      runtimeBuilder.addBlazeService(blazeService);
    }

    BlazeRuntime runtime = runtimeBuilder.build();

    CustomExitCodePublisher.setAbruptExitStatusFileDir(
        serverDirectories.getOutputBase().getPathString());
    // Delete the previous file, if any, in case this server is reusing an existing output base
    // from a previous server that had an abrupt exit.
    CustomExitCodePublisher.maybeDeleteAbruptExitStatusFile();

    BlazeDirectories directories =
        new BlazeDirectories(serverDirectories, workspaceDirectoryPath, productName);
    BinTools binTools;
    try {
      binTools = BinTools.forProduction(directories);
    } catch (IOException e) {
      throw createFilesystemExitException(
          "Cannot enumerate embedded binaries: " + e.getMessage(),
          Filesystem.Code.EMBEDDED_BINARIES_ENUMERATION_FAILURE,
          e);
    }
    // Keep this line last in this method, so that all other initialization is available to it.
    runtime.initWorkspace(directories, binTools);
    return runtime;
  }

  private static AbruptExitException createFilesystemExitException(
      String message, Filesystem.Code detailedCode, Exception e) {
    return new AbruptExitException(
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage(message)
                .setFilesystem(Filesystem.newBuilder().setCode(detailedCode))
                .build()),
        e);
  }

  /**
   * Returns a logger that crashes as soon as it's written to, since tests should not cause events
   * that would be logged.
   */
  @VisibleForTesting
  public static Future<Logger> getTestCrashLogger() {
    Logger crashLogger = Logger.getAnonymousLogger();
    crashLogger.addHandler(
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            System.err.println("Remote logging disabled for testing, forcing abrupt shutdown.");
            System.err.printf(
                "%s#%s: %s\n",
                record.getSourceClassName(), record.getSourceMethodName(), record.getMessage());

            Throwable e = record.getThrown();
            if (e != null) {
              e.printStackTrace();
            }

            Runtime.getRuntime().halt(ExitCode.BLAZE_INTERNAL_ERROR.getNumericExitCode());
          }

          @Override
          public void flush() {
            throw new IllegalStateException();
          }

          @Override
          public void close() {
            throw new IllegalStateException();
          }
        });
    return Futures.immediateFuture(crashLogger);
  }

  /**
   * Make sure async threads cannot be orphaned at startup. This method makes sure bugs are reported
   * to telemetry and the proper exit code is reported. Will be overwritten with better handler.
   */
  private static void setupUncaughtHandlerAtStartup(final String[] args) {
    Thread.setDefaultUncaughtExceptionHandler(
        (thread, throwable) -> BugReport.handleCrash(throwable, args));
  }

  @Override
  public String getProductName() {
    return productName;
  }

  @Override
  public void fillInCrashContext(CrashContext ctx) {
    CommandEnvironment localEnv = env;
    if (localEnv == null) {
      return;
    }
    CommonCommandOptions options = localEnv.getOptions().getOptions(CommonCommandOptions.class);
    if (options.getHeapDumpOnOom()) {
      ctx.setHeapDumpPath(
          workspace
              .getOutputBase()
              .getRelative(env.getCommandId() + ".heapdump.hprof") // Must end in .hprof.
              .getPathString());
    }
    ctx.withExtraOomInfo(options.getOomMessage()).reportingTo(localEnv.getReporter());
  }

  public BuildEventArtifactUploaderFactoryMap getBuildEventArtifactUploaderFactoryMap() {
    return buildEventArtifactUploaderFactoryMap;
  }

  public RepositoryRemoteHelpersFactory getRepositoryHelpersFactory() {
    return repositoryRemoteHelpersFactory;
  }

  public InstrumentationOutputFactory getInstrumentationOutputFactory() {
    return instrumentationOutputFactory;
  }

  public CgroupsInfo getCgroupsInfo() {
    return cgroupsInfo;
  }

  /**
   * A builder for {@link BlazeRuntime} objects. The only required fields are the {@link
   * BlazeDirectories}, and the {@link com.google.devtools.build.lib.packages.RuleClassProvider}
   * (except for testing). All other fields have safe default values.
   *
   * <p>The default behavior of the BlazeRuntime's EventBus is to exit the JVM when a subscriber
   * throws an exception. Please plan appropriately.
   */
  public static class Builder {
    private FileSystem fileSystem;
    private ServerDirectories serverDirectories;
    private Clock clock;
    private Runnable abruptShutdownHandler;
    private OptionsParsingResult startupOptionsProvider;
    private final ArrayList<BlazeModule> blazeModules = new ArrayList<>();
    private final ArrayList<BlazeService> blazeServices = new ArrayList<>();
    private SubscriberExceptionHandler eventBusExceptionHandler =
        (throwable, context) -> BugReport.handleCrash(throwable);
    private UUID instanceId;
    private String productName;
    private ActionKeyContext actionKeyContext;
    private BugReporter bugReporter = BugReporter.defaultInstance();
    @Nullable private FileSystemLock installBaseLock;
    private Runnable forcedGcAction = System::gc;

    @VisibleForTesting
    public BlazeRuntime build() throws AbruptExitException {
      Preconditions.checkNotNull(productName);
      Preconditions.checkNotNull(serverDirectories);
      Preconditions.checkNotNull(startupOptionsProvider);
      ActionKeyContext actionKeyContext =
          this.actionKeyContext != null ? this.actionKeyContext : new ActionKeyContext();
      Clock clock = (this.clock == null) ? BlazeClock.instance() : this.clock;
      UUID instanceId = (this.instanceId == null) ? UUID.randomUUID() : this.instanceId;

      Preconditions.checkNotNull(clock);

      BlazeModule metricsModule = null;
      for (BlazeModule module : blazeModules) {
        if (module.postsBuildMetricsEvent()) {
          checkState(metricsModule == null, "more than one module may post a BuildMetricsEvent");
          metricsModule = module;
        }
      }

      for (BlazeModule module : blazeModules) {
        module.blazeStartup(
            startupOptionsProvider,
            BlazeVersionInfo.instance(),
            instanceId,
            fileSystem,
            serverDirectories,
            clock);
      }
      ServerBuilder serverBuilder = new ServerBuilder();
      serverBuilder.addQueryOutputFormatters(OutputFormatters.getDefaultFormatters());
      serverBuilder
          .getInstrumentationOutputFactoryBuilder()
          .setLocalInstrumentationOutputBuilderSupplier(LocalInstrumentationOutput.Builder::new);
      serverBuilder
          .getInstrumentationOutputFactoryBuilder()
          .setBuildEventArtifactInstrumentationOutputBuilderSupplier(
              BuildEventArtifactInstrumentationOutput.Builder::new);
      for (BlazeModule module : blazeModules) {
        module.serverInit(startupOptionsProvider, serverBuilder);
      }

      ConfiguredRuleClassProvider.Builder ruleClassBuilder =
          new ConfiguredRuleClassProvider.Builder();
      for (BlazeModule module : blazeModules) {
        module.initializeRuleClasses(ruleClassBuilder);
      }

      ConfiguredRuleClassProvider ruleClassProvider = ruleClassBuilder.build();

      PackageSettings packageSettings = getPackageSettings(blazeModules);
      PackageFactory packageFactory =
          new PackageFactory(
              ruleClassProvider,
              PackageFactory.makeDefaultSizedForkJoinPoolForGlobbing(),
              packageSettings,
              getPackageValidator(blazeModules),
              getPackageOverheadEstimator(blazeModules),
              getPackageLoadingListener(
                  blazeModules, packageSettings, ruleClassProvider, fileSystem));

      ProjectFile.Provider projectFileProvider = null;
      for (BlazeModule module : blazeModules) {
        ProjectFile.Provider candidate = module.createProjectFileProvider();
        if (candidate != null) {
          Preconditions.checkState(
              projectFileProvider == null, "more than one module defines a project file provider");
          projectFileProvider = candidate;
        }
      }

      QueryRuntimeHelper.Factory queryRuntimeHelperFactory = null;
      for (BlazeModule module : blazeModules) {
        QueryRuntimeHelper.Factory candidateFactory = module.getQueryRuntimeHelperFactory();
        if (candidateFactory != null) {
          Preconditions.checkState(
              queryRuntimeHelperFactory == null,
              "more than one module defines a query helper factory");
          queryRuntimeHelperFactory = candidateFactory;
        }
      }
      if (queryRuntimeHelperFactory == null) {
        queryRuntimeHelperFactory = QueryRuntimeHelper.StdoutQueryRuntimeHelperFactory.INSTANCE;
      }

      BlazeServerStartupOptions serverStartupOptions =
          startupOptionsProvider.getOptions(BlazeServerStartupOptions.class);
      boolean deleteOutputBaseOnShutdown =
          serverStartupOptions != null && serverStartupOptions.getDeleteOutputBaseOnShutdown();

      BlazeRuntime runtime =
          new BlazeRuntime(
              fileSystem,
              instanceId,
              serverBuilder.getQueryEnvironmentFactory(),
              serverBuilder.getQueryFunctions(),
              serverBuilder.getQueryOutputFormatters(),
              packageFactory,
              ruleClassProvider,
              serverBuilder.getInfoItems(),
              actionKeyContext,
              clock,
              abruptShutdownHandler,
              startupOptionsProvider,
              ImmutableList.copyOf(blazeModules),
              ImmutableList.copyOf(blazeServices),
              eventBusExceptionHandler,
              bugReporter,
              projectFileProvider,
              queryRuntimeHelperFactory,
              serverBuilder.getInvocationPolicy(),
              serverBuilder.getCommands(),
              productName,
              serverBuilder.getBuildEventArtifactUploaderMap(),
              serverBuilder.getRepositoryHelpersFactory(),
              serverBuilder.createInstrumentationOutputFactory(),
              installBaseLock,
              deleteOutputBaseOnShutdown,
              forcedGcAction);
      BugReport.setRuntime(runtime);
      return runtime;
    }

    @CanIgnoreReturnValue
    public Builder setProductName(String productName) {
      this.productName = productName;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setFileSystem(FileSystem fileSystem) {
      this.fileSystem = fileSystem;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setServerDirectories(ServerDirectories serverDirectories) {
      this.serverDirectories = serverDirectories;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setClock(Clock clock) {
      this.clock = clock;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setAbruptShutdownHandler(Runnable handler) {
      this.abruptShutdownHandler = handler;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setStartupOptionsProvider(OptionsParsingResult startupOptionsProvider) {
      this.startupOptionsProvider = startupOptionsProvider;
      return this;
    }

    public OptionsParsingResult getStartupOptionsProvider() {
      return startupOptionsProvider;
    }

    @CanIgnoreReturnValue
    public Builder addBlazeModule(BlazeModule blazeModule) {
      blazeModules.add(blazeModule);
      return this;
    }

    public ImmutableList<BlazeModule> getBlazeModules() {
      return ImmutableList.copyOf(blazeModules);
    }

    @CanIgnoreReturnValue
    public Builder addBlazeService(BlazeService blazeService) {
      blazeServices.add(blazeService);
      return this;
    }

    public ImmutableList<BlazeService> getBlazeServices() {
      return ImmutableList.copyOf(blazeServices);
    }

    @CanIgnoreReturnValue
    public <T extends BlazeService> Builder overrideBlazeServiceForTesting(
        Class<T> clazz, BlazeService blazeService) {
      var index = -1;
      for (var i = 0; i < blazeServices.size(); i++) {
        if (clazz.isInstance(blazeServices.get(i))) {
          index = i;
          break;
        }
      }
      if (index == -1) {
        blazeServices.add(blazeService);
      } else {
        blazeServices.set(index, blazeService);
      }
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setInstanceId(UUID id) {
      instanceId = id;
      return this;
    }

    @CanIgnoreReturnValue
    @VisibleForTesting
    public Builder setEventBusExceptionHandler(
        SubscriberExceptionHandler eventBusExceptionHandler) {
      this.eventBusExceptionHandler = eventBusExceptionHandler;
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setInstallBaseLock(FileSystemLock installBaseLock) {
      this.installBaseLock = installBaseLock;
      return this;
    }

    @CanIgnoreReturnValue
    @VisibleForTesting
    public Builder setBugReporter(BugReporter bugReporter) {
      this.bugReporter = bugReporter;
      return this;
    }

    @CanIgnoreReturnValue
    @VisibleForTesting
    public Builder setForcedGcAction(Runnable forcedGcAction) {
      this.forcedGcAction = Preconditions.checkNotNull(forcedGcAction);
      return this;
    }

    @CanIgnoreReturnValue
    public Builder setActionKeyContext(ActionKeyContext actionKeyContext) {
      this.actionKeyContext = actionKeyContext;
      return this;
    }

    private static PackageSettings getPackageSettings(List<BlazeModule> blazeModules) {
      List<PackageSettings> packageSettingss =
          blazeModules.stream()
              .map(BlazeModule::getPackageSettings)
              .filter(Objects::nonNull)
              .collect(toImmutableList());
      Preconditions.checkState(
          packageSettingss.size() <= 1, "more than one module defines a PackageSettings");
      return Iterables.getFirst(packageSettingss, PackageSettings.DEFAULTS);
    }

    private static PackageValidator getPackageValidator(List<BlazeModule> blazeModules) {
      List<PackageValidator> packageValidators =
          blazeModules.stream()
              .map(BlazeModule::getPackageValidator)
              .filter(Objects::nonNull)
              .collect(toImmutableList());
      Preconditions.checkState(
          packageValidators.size() <= 1, "more than one module defined a PackageValidator");
      return Iterables.getFirst(packageValidators, PackageValidator.NOOP_VALIDATOR);
    }

    private static PackageOverheadEstimator getPackageOverheadEstimator(
        List<BlazeModule> blazeModules) {
      List<PackageOverheadEstimator> packageOverheadEstimators =
          blazeModules.stream()
              .map(BlazeModule::getPackageOverheadEstimator)
              .filter(Objects::nonNull)
              .collect(toImmutableList());
      Preconditions.checkState(
          packageOverheadEstimators.size() <= 1,
          "more than one module defined a PackageOverheadEstimator");
      return Iterables.getFirst(packageOverheadEstimators, PackageOverheadEstimator.NOOP_ESTIMATOR);
    }
  }

  private static PackageLoadingListener getPackageLoadingListener(
      List<BlazeModule> blazeModules,
      PackageSettings packageBuilderHelper,
      ConfiguredRuleClassProvider ruleClassProvider,
      FileSystem fs) {
    ImmutableList<PackageLoadingListener> listeners =
        blazeModules.stream()
            .map(
                module ->
                    module.getPackageLoadingListener(packageBuilderHelper, ruleClassProvider, fs))
            .filter(Objects::nonNull)
            .collect(toImmutableList());
    return PackageLoadingListener.create(listeners);
  }

  private static int readPidFile(Path pidFile) throws AbruptExitException {
    try {
      return Integer.parseInt(FileSystemUtils.readContentAsLatin1(pidFile));
    } catch (IOException e) {
      throw createFilesystemExitException(
          "Server pid file read failed: " + e.getMessage(),
          Filesystem.Code.SERVER_PID_TXT_FILE_READ_FAILURE,
          e);
    } catch (NumberFormatException e) {
      // Invalid contents (not a number) is more likely than not a filesystem issue.
      throw createFilesystemExitException(
          "Server pid file corrupted: " + e.getMessage(),
          Filesystem.Code.SERVER_PID_TXT_FILE_READ_FAILURE,
          new IOException(e));
    }
  }

  private static String internalBytesToPlatformString(ByteString bytes) {
    return StringEncoding.internalToPlatform(bytes.toString(ISO_8859_1));
  }

  @VisibleForTesting
  void deleteOutputBase() {
    if (workspace == null) {
      return;
    }
    Path outputBase = workspace.getDirectories().getOutputBase();
    Path parentDir = outputBase.getParentDirectory();
    if (parentDir == null) {
      logger.atSevere().log(
          "Output base %s has no parent directory (is root); refusing to delete.", outputBase);
      return;
    }

    logger.atInfo().log("Starting deletion of output base on shutdown: %s", outputBase);

    // 1. Remove workspace convenience symlinks (blaze-bin, blaze-out, etc.).
    String symlinkPrefix = lastSymlinkPrefix;
    Path workspaceDir = workspace.getWorkspace();
    if (symlinkPrefix != null && workspaceDir != null) {
      OutputDirectoryLinksUtils.removeOutputDirectoryLinks(
          workspaceDir,
          event -> logger.atWarning().log("%s", event.getMessage()),
          symlinkPrefix);
    }

    boolean isWindows = OS.getCurrent() == OS.WINDOWS;
    if (isWindows && !TestType.isInTest()) {
      closeOpenOutputBaseHandles();
    }

    // 2. Atomic rename and platform-specific deletion
    Path tempPath = null;
    try {
      tempPath = AsyncDirectoryCleaner.moveToTempDirectory(outputBase);
    } catch (IOException e) {
      // Occurs if output_base is a mount point (EBUSY) or across filesystems (EXDEV)
      logger.atWarning().withCause(e).log(
          "Atomic rename failed for output base %s. Falling back to in-place deletion.",
          outputBase);
    }

    boolean renamed = tempPath != null;
    Path targetToDelete = renamed ? tempPath : outputBase;

    // 3. Deletion dispatch: Daemonize (Linux/macOS) vs Synchronous fallback (Windows / mount
    // points)
    if (renamed && !isWindows) {
      Path daemonize =
          workspace.getBinTools() != null
              ? workspace.getBinTools().getEmbeddedPath("daemonize")
              : null;
      boolean daemonizeExists = false;
      try {
        daemonizeExists = daemonize != null && daemonize.exists();
      } catch (IOException e) {
        logger.atWarning().withCause(e).log("Failed checking for daemonize binary");
      }
      if (daemonizeExists) {
        try {
          AsyncDirectoryCleaner.spawnDaemonizedDeletion(
              daemonize,
              tempPath.getParentDirectory(),
              tempPath.getBaseName(),
              System.getenv().entrySet().stream()
                  .collect(
                      toImmutableMap(
                          e -> StringEncoding.platformToInternal(e.getKey()),
                          e -> StringEncoding.platformToInternal(e.getValue()))));
          return;
        } catch (CommandException e) {
          logger.atWarning().withCause(e).log(
              "Failed to spawn daemonized deletion, falling back to sync");
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          logger.atWarning().withCause(e).log(
              "Interrupted while spawning daemonized deletion, falling back to sync");
        }
      }
    }

    // Fallback: Synchronous deletion
    try {
      targetToDelete.deleteTreesBelow();
      try {
        targetToDelete.delete();
      } catch (IOException e) {
        logger.atWarning().withCause(e).log(
            "Failed to delete output base root directory %s", targetToDelete);
      }
    } catch (IOException e) {
      logger.atSevere().withCause(e).log("Failed to synchronously delete %s", targetToDelete);
    }
  }

  private static void closeOpenOutputBaseHandles() {
    try {
      LogManager.getLogManager().reset();
    } catch (RuntimeException e) {
      // Ignored.
    }
    try {
      if (FileDescriptor.out.valid()) {
        new FileOutputStream(FileDescriptor.out).close();
      }
    } catch (IOException e) {
      // Ignored.
    }
    try {
      if (FileDescriptor.err.valid()) {
        new FileOutputStream(FileDescriptor.err).close();
      }
    } catch (IOException e) {
      // Ignored.
    }
    try {
      ((Closeable) System.class.getField("out").get(null)).close();
    } catch (Exception e) {
      // Ignored.
    }
    try {
      ((Closeable) System.class.getField("err").get(null)).close();
    } catch (Exception e) {
      // Ignored.
    }
  }
}
