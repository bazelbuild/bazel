// Copyright 2022 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.bazel.commands;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableListMultimap.toImmutableListMultimap;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModOptions.Charset.UTF8;
import static com.google.devtools.build.lib.runtime.Command.BuildPhase.LOADS;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.nio.charset.StandardCharsets.US_ASCII;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.stream.Collectors.joining;

import com.github.difflib.DiffUtils;
import com.github.difflib.UnifiedDiffUtils;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableBiMap;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableListMultimap;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.ImmutableSortedSet;
import com.google.common.collect.Iterables;
import com.google.common.io.CharSource;
import com.google.devtools.build.lib.analysis.NoBuildEvent;
import com.google.devtools.build.lib.analysis.NoBuildRequestFinishedEvent;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.BazelLockFileModule;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModTidyValue;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModuleInspectorValue;
import com.google.devtools.build.lib.bazel.bzlmod.BazelModuleInspectorValue.AugmentedModule;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleExtensionId;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.bazel.bzlmod.RootModuleFileFixup;
import com.google.devtools.build.lib.bazel.bzlmod.SingleExtensionValue;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.BazelModRegistrationsValue;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ExtensionArg;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ExtensionArg.ExtensionArgConverter;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.InvalidArgumentException;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModExecutor;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModOptions;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModOptions.ModSubcommand;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModOptions.ModSubcommandConverter;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleArg;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleArg.ModuleArgConverter;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.RegistrationOutputFormatter;
import com.google.devtools.build.lib.bazel.repository.RepoDefinitionValue;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.pkgcache.PackageOptions;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.remote.LazyMaterializer;
import com.google.devtools.build.lib.runtime.BlazeCommand;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.Command;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.LoadingPhaseThreadsOption;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.ModCommand.Code;
import com.google.devtools.build.lib.shell.AbnormalTerminationException;
import com.google.devtools.build.lib.shell.CommandException;
import com.google.devtools.build.lib.shell.CommandResult;
import com.google.devtools.build.lib.skyframe.BzlLoadCycleReporter;
import com.google.devtools.build.lib.skyframe.BzlmodRepoCycleReporter;
import com.google.devtools.build.lib.skyframe.RepositoryMappingValue;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.CommandBuilder;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.InterruptedFailureDetails;
import com.google.devtools.build.lib.util.MaybeCompleteSet;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.CyclesReporter;
import com.google.devtools.build.skyframe.ErrorInfo;
import com.google.devtools.build.skyframe.EvaluationContext;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.common.options.OptionsParsingException;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.stream.JsonWriter;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.IntStream;
import javax.annotation.Nullable;

/** Queries the Bzlmod external dependency graph. */
@Command(
    name = ModCommand.NAME,
    buildPhase = LOADS,
    options = {
      CoreOptions.class, // for --action_env, which affects the repo env
      ModOptions.class,
      PackageOptions.class,
      LoadingPhaseThreadsOption.class
    },
    help = "resource:mod.txt",
    shortDescription = "Queries the Bzlmod external dependency graph",
    allowResidue = true)
public final class ModCommand implements BlazeCommand {

  public static final String NAME = "mod";

  @Override
  public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
    env.getEventBus()
        .post(
            new NoBuildEvent(
                env.getCommandName(),
                env.getCommandStartTime(),
                /* separateFinishedEvent= */ true,
                /* showProgress= */ true,
                /* id= */ null));
    BlazeCommandResult result = execInternal(env, options);
    env.getEventBus()
        .post(
            new NoBuildRequestFinishedEvent(
                result.getExitCode(), env.getRuntime().getClock().currentTimeMillis()));
    return result;
  }

  private void validateArgs(ModSubcommand subcommand, ModOptions modOptions, List<String> args)
      throws InvalidArgumentException {

    // Validate output format.
    switch (subcommand) {
      case SHOW_REPO -> {
        switch (modOptions.getOutputFormat()) {
          case TEXT, STREAMED_JSONPROTO, STREAMED_PROTO -> {} // supported
          default ->
              throw new InvalidArgumentException(
                  String.format(
                      "Invalid --output '%s' for the 'show_repo' subcommand. Only 'text',"
                          + " 'streamed_jsonproto', and 'streamed_proto' are supported.",
                      modOptions.getOutputFormat()),
                  Code.INVALID_ARGUMENTS);
        }
      }
      case SHOW_TOOLCHAINS, SHOW_EXECUTION_PLATFORMS -> {
        switch (modOptions.getOutputFormat()) {
          case TEXT, JSON -> {} // supported
          default ->
              throw new InvalidArgumentException(
                  String.format(
                      "Invalid --output '%s' for the '%s' subcommand. Only 'text' and 'json' are"
                          + " supported.",
                      modOptions.getOutputFormat(), subcommand),
                  Code.INVALID_ARGUMENTS);
        }
      }
      case SHOW_EXTENSION -> {
        if (modOptions.getOutputFormat() != ModOptions.OutputFormat.TEXT) {
          throw new InvalidArgumentException(
              String.format(
                  "Invalid --output '%s' for the 'show_extension' subcommand. Only 'text' is"
                      + " supported.",
                  modOptions.getOutputFormat()),
              Code.INVALID_ARGUMENTS);
        }
      }
      case ModSubcommand sub when sub.isGraph() -> {
        switch (modOptions.getOutputFormat()) {
          case TEXT, JSON, GRAPH -> {} // supported
          default ->
              throw new InvalidArgumentException(
                  String.format(
                      "Invalid --output '%s' for the '%s' subcommand. "
                          + "Only 'text', 'json', and 'graph' are supported.",
                      modOptions.getOutputFormat(), sub),
                  Code.INVALID_ARGUMENTS);
        }
      }
      // We don't validate other subcommands yet since they are less confusing.
      default -> {}
    }

    if (subcommand == ModSubcommand.SHOW_REPO) {
      int selectedModes = 0;
      if (modOptions.getAllRepos()) {
        selectedModes++;
      }
      if (modOptions.getAllVisibleRepos()) {
        selectedModes++;
      }
      if (!args.isEmpty()) {
        selectedModes++;
      }
      if (selectedModes > 1) {
        throw new InvalidArgumentException(
            "the 'show_repo' command requires exactly one of --all_repos, --all_visible_repos, or a"
                + " list of repo arguments",
            Code.TOO_MANY_ARGUMENTS);
      }
    } else {
      if (modOptions.getAllRepos()) {
        throw new InvalidArgumentException(
            String.format("the '%s' command doesn't take the --all_repos option", subcommand),
            Code.INVALID_ARGUMENTS);
      }
      if (modOptions.getAllVisibleRepos()) {
        throw new InvalidArgumentException(
            String.format(
                "the '%s' command doesn't take the --all_visible_repos option", subcommand),
            Code.INVALID_ARGUMENTS);
      }
    }
    if (subcommand != ModSubcommand.SHOW_TOOLCHAINS && !modOptions.getToolchainTypes().isEmpty()) {
      throw new InvalidArgumentException(
          String.format("the '%s' command doesn't take the --toolchain_type option", subcommand),
          Code.INVALID_ARGUMENTS);
    }
    if (subcommand != ModSubcommand.TIDY && modOptions.getDiff()) {
      throw new InvalidArgumentException(
          String.format("the '%s' command doesn't take the --diff option", subcommand),
          Code.INVALID_ARGUMENTS);
    }
  }

  private BlazeCommandResult execInternal(CommandEnvironment env, OptionsParsingResult options) {
    ModOptions modOptions = options.getOptions(ModOptions.class);
    Preconditions.checkArgument(modOptions != null);

    if (options.getResidue().isEmpty()) {
      String errorMessage =
          String.format(
              "No subcommand specified, choose one of : %s.", ModSubcommand.printValues());
      return reportAndCreateFailureResult(env, errorMessage, Code.MOD_COMMAND_UNKNOWN);
    }

    // The first element in the residue must be the subcommand, and then comes a list of arguments.
    String subcommandStr = options.getResidue().get(0);
    ModSubcommand subcommand;
    try {
      subcommand = new ModSubcommandConverter().convert(subcommandStr);
    } catch (OptionsParsingException e) {
      String errorMessage =
          String.format("Invalid subcommand, choose one from : %s.", ModSubcommand.printValues());
      return reportAndCreateFailureResult(env, errorMessage, Code.MOD_COMMAND_UNKNOWN);
    }
    List<String> args = options.getResidue().subList(1, options.getResidue().size());

    // Validate and parse args as early as possible, so we don't have to
    // wait for Skyframe evaluations to happen before failing due to a simple error.
    try {
      validateArgs(subcommand, modOptions, args);
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(env, e.getMessage(), e.getCode());
    }

    ImmutableList.Builder<RepositoryMappingValue.Key> repositoryMappingKeysBuilder =
        ImmutableList.builder();
    if (subcommand.equals(ModSubcommand.DUMP_REPO_MAPPING)) {
      if (args.isEmpty()) {
        // Make this case an error so that we are free to add a mode that emits all mappings in a
        // single JSON object later.
        return reportAndCreateFailureResult(
            env, "No repository name(s) specified", Code.INVALID_ARGUMENTS);
      }
      for (String arg : args) {
        try {
          repositoryMappingKeysBuilder.add(RepositoryMappingValue.key(RepositoryName.create(arg)));
        } catch (LabelSyntaxException e) {
          return reportAndCreateFailureResult(env, e.getMessage(), Code.INVALID_ARGUMENTS);
        }
      }
    }
    ImmutableList<RepositoryMappingValue.Key> repoMappingKeys =
        repositoryMappingKeysBuilder.build();

    BazelDepGraphValue depGraphValue;
    @Nullable BazelModuleInspectorValue moduleInspector;
    @Nullable BazelModTidyValue modTidyValue;
    ImmutableList<RepositoryMappingValue> repoMappingValues;

    SkyframeExecutor skyframeExecutor = env.getSkyframeExecutor();
    LoadingPhaseThreadsOption threadsOption = options.getOptions(LoadingPhaseThreadsOption.class);

    EvaluationContext evaluationContext =
        EvaluationContext.newBuilder()
            .setParallelism(threadsOption.getThreads())
            .setEventHandler(env.getReporter())
            .build();

    try {
      env.syncPackageLoading(options);

      ImmutableSet.Builder<SkyKey> keys = ImmutableSet.builder();
      if (subcommand.equals(ModSubcommand.DUMP_REPO_MAPPING)) {
        keys.addAll(repoMappingKeys);
      } else if (subcommand.equals(ModSubcommand.TIDY)) {
        keys.add(BazelModTidyValue.KEY);
      } else if (subcommand == ModSubcommand.SHOW_TOOLCHAINS
          || subcommand == ModSubcommand.SHOW_EXECUTION_PLATFORMS) {
        keys.add(BazelDepGraphValue.KEY);
      } else {
        keys.add(BazelDepGraphValue.KEY, BazelModuleInspectorValue.KEY);
      }
      EvaluationResult<SkyValue> evaluationResult =
          skyframeExecutor.evaluate(
              keys.build(), /* keepGoing= */ true, threadsOption.getThreads(), env.getReporter());

      if (evaluationResult.hasError()) {
        return reportEvaluationError(env, evaluationResult.getError());
      }

      depGraphValue = (BazelDepGraphValue) evaluationResult.get(BazelDepGraphValue.KEY);

      moduleInspector =
          (BazelModuleInspectorValue) evaluationResult.get(BazelModuleInspectorValue.KEY);

      modTidyValue = (BazelModTidyValue) evaluationResult.get(BazelModTidyValue.KEY);

      repoMappingValues =
          repoMappingKeys.stream()
              .map(evaluationResult::get)
              .map(RepositoryMappingValue.class::cast)
              .collect(toImmutableList());
    } catch (InterruptedException e) {
      String errorMessage = "mod command interrupted: " + e.getMessage();
      env.getReporter().handle(Event.error(errorMessage));
      return BlazeCommandResult.detailedExitCode(
          InterruptedFailureDetails.detailedExitCode(errorMessage));
    } catch (AbruptExitException e) {
      env.getReporter().handle(Event.error(null, "Unknown error: " + e.getMessage()));
      return BlazeCommandResult.detailedExitCode(e.getDetailedExitCode());
    }

    // Handle commands that do not require BazelModuleInspectorValue.
    if (subcommand.equals(ModSubcommand.DUMP_REPO_MAPPING)) {
      String missingRepos =
          IntStream.range(0, repoMappingKeys.size())
              .filter(i -> repoMappingValues.get(i) == RepositoryMappingValue.NOT_FOUND_VALUE)
              .mapToObj(repoMappingKeys::get)
              .map(RepositoryMappingValue.Key::repoName)
              .map(RepositoryName::getName)
              .collect(joining(", "));
      if (!missingRepos.isEmpty()) {
        return reportAndCreateFailureResult(
            env, "Repositories not found: " + missingRepos, Code.INVALID_ARGUMENTS);
      }
      try (SilentCloseable c =
          Profiler.instance().profile(ProfilerTask.BZLMOD, "execute mod " + subcommand)) {
        dumpRepoMappings(
            repoMappingValues,
            new OutputStreamWriter(
                env.getReporter().getOutErr().getOutputStream(),
                modOptions.getCharset() == UTF8 ? UTF_8 : US_ASCII));
      } catch (IOException e) {
        throw new IllegalStateException(e);
      }
      return BlazeCommandResult.success();
    } else if (subcommand == ModSubcommand.TIDY) {
      // tidy doesn't take extra arguments.
      if (!args.isEmpty()) {
        return reportAndCreateFailureResult(
            env, "the 'tidy' command doesn't take extra arguments", Code.TOO_MANY_ARGUMENTS);
      }
      try (SilentCloseable c =
          Profiler.instance().profile(ProfilerTask.BZLMOD, "execute mod " + subcommand)) {
        return runTidy(env, modTidyValue, modOptions.getDiff());
      }
    } else if (subcommand == ModSubcommand.SHOW_TOOLCHAINS
        || subcommand == ModSubcommand.SHOW_EXECUTION_PLATFORMS) {
      try (SilentCloseable c =
          Profiler.instance().profile(ProfilerTask.BZLMOD, "execute mod " + subcommand)) {
        return showRegistrations(
            env, subcommand, modOptions, args, depGraphValue, threadsOption.getThreads());
      }
    }

    // Extract and check the --base_module argument first to use it when parsing the other args.
    // Can only be a TargetModule or a repoName relative to the ROOT.
    ModuleKey baseModuleKey;
    AugmentedModule rootModule = moduleInspector.depGraph().get(ModuleKey.ROOT);
    try {
      ImmutableSet<ModuleKey> keys =
          modOptions
              .getBaseModule()
              .resolveToModuleKeys(
                  moduleInspector.modulesIndex(),
                  moduleInspector.depGraph(),
                  moduleInspector.moduleKeyToCanonicalNames(),
                  rootModule.deps(),
                  rootModule.unusedDeps(),
                  false,
                  false);
      if (keys.size() > 1) {
        throw new InvalidArgumentException(
            String.format(
                "The --base_module option can only specify exactly one module version, choose one"
                    + " of: %s.",
                keys.stream().map(ModuleKey::toString).collect(joining(", "))),
            Code.INVALID_ARGUMENTS);
      }
      baseModuleKey = Iterables.getOnlyElement(keys);
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "In --base_module %s option: %s (Note that unused modules cannot be used here)",
              modOptions.getBaseModule(), e.getMessage()),
          Code.INVALID_ARGUMENTS);
    }

    // The args can have different types depending on the subcommand, so create multiple containers
    // which can be filled accordingly.
    ImmutableSet<ModuleKey> argsAsModules = null;
    ImmutableSortedSet<ModuleExtensionId> argsAsExtensions = null;
    ImmutableMap<String, RepositoryName> argsAsRepos = null;

    AugmentedModule baseModule =
        Objects.requireNonNull(moduleInspector.depGraph().get(baseModuleKey));
    try {
      switch (subcommand) {
        case GRAPH -> {
          // GRAPH doesn't take extra arguments.
          if (!args.isEmpty()) {
            throw new InvalidArgumentException(
                "the 'graph' command doesn't take extra arguments", Code.TOO_MANY_ARGUMENTS);
          }
        }
        case SHOW_REPO -> {
          var mappingKey =
              RepositoryMappingValue.key(
                  depGraphValue.getCanonicalRepoNameLookup().inverse().get(baseModuleKey));
          EvaluationResult<RepositoryMappingValue> result =
              skyframeExecutor.evaluate(
                  ImmutableList.of(mappingKey),
                  /* keepGoing= */ false,
                  threadsOption.getThreads(),
                  env.getReporter());
          if (result.hasError()) {
            Exception e = result.getError().getException();
            return reportAndCreateFailureResult(
                env,
                e != null
                    ? e.getMessage()
                    : "Unexpected error during repository mapping evaluation.",
                Code.INVALID_ARGUMENTS);
          }
          var baseModuleMapping = result.get(mappingKey).repositoryMapping();
          argsAsRepos =
              getReposToShow(modOptions, moduleInspector, depGraphValue, baseModuleMapping, args);
        }
        case SHOW_EXTENSION -> {
          ImmutableSortedSet.Builder<ModuleExtensionId> extensionsBuilder =
              new ImmutableSortedSet.Builder<>(ModuleExtensionId.LEXICOGRAPHIC_COMPARATOR);
          for (String arg : args) {
            try {
              extensionsBuilder.add(
                  ExtensionArgConverter.INSTANCE
                      .convert(arg)
                      .resolveToExtensionId(
                          moduleInspector.modulesIndex(),
                          moduleInspector.depGraph(),
                          moduleInspector.moduleKeyToCanonicalNames(),
                          baseModule.deps(),
                          baseModule.unusedDeps()));
            } catch (InvalidArgumentException | OptionsParsingException e) {
              throw new InvalidArgumentException(
                  String.format("In extension argument %s: %s", arg, e.getMessage()),
                  Code.INVALID_ARGUMENTS,
                  e);
            }
          }
          argsAsExtensions = extensionsBuilder.build();
        }
        default -> {
          ImmutableSet.Builder<ModuleKey> keysBuilder = new ImmutableSet.Builder<>();
          for (String arg : args) {
            try {
              keysBuilder.addAll(
                  ModuleArgConverter.INSTANCE
                      .convert(arg)
                      .resolveToModuleKeys(
                          moduleInspector.modulesIndex(),
                          moduleInspector.depGraph(),
                          moduleInspector.moduleKeyToCanonicalNames(),
                          baseModule.deps(),
                          baseModule.unusedDeps(),
                          modOptions.getIncludeUnused(),
                          /* warnUnused= */ true));
            } catch (InvalidArgumentException | OptionsParsingException e) {
              throw new InvalidArgumentException(
                  String.format("In module argument %s: %s", arg, e.getMessage()),
                  Code.INVALID_ARGUMENTS);
            }
          }
          argsAsModules = keysBuilder.build();
        }
      }
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(env, e.getMessage(), e.getCode());
    } catch (InterruptedException e) {
      String errorMessage = "mod command interrupted: " + e.getMessage();
      env.getReporter().handle(Event.error(errorMessage));
      return BlazeCommandResult.detailedExitCode(
          InterruptedFailureDetails.detailedExitCode(errorMessage));
    }
    /* Extract and check the --from and --extension_usages argument */
    ImmutableSet<ModuleKey> fromKeys;
    ImmutableSet<ModuleKey> usageKeys;
    try {
      fromKeys =
          moduleArgListToKeys(
              modOptions.getModulesFrom(),
              moduleInspector.modulesIndex(),
              moduleInspector.depGraph(),
              moduleInspector.moduleKeyToCanonicalNames(),
              baseModule.deps(),
              baseModule.unusedDeps(),
              modOptions.getIncludeUnused());
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(
          env,
          String.format("In --from %s option: %s", modOptions.getModulesFrom(), e.getMessage()),
          Code.INVALID_ARGUMENTS);
    }

    try {
      usageKeys =
          moduleArgListToKeys(
              modOptions.getExtensionUsages(),
              moduleInspector.modulesIndex(),
              moduleInspector.depGraph(),
              moduleInspector.moduleKeyToCanonicalNames(),
              baseModule.deps(),
              baseModule.unusedDeps(),
              modOptions.getIncludeUnused());
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "In --extension_usages %s option: %s (Note that unused modules cannot be used"
                  + " here)",
              modOptions.getExtensionUsages(), e.getMessage()),
          Code.INVALID_ARGUMENTS);
    }

    /* Extract and check the --extension_filter argument */
    Optional<MaybeCompleteSet<ModuleExtensionId>> filterExtensions = Optional.empty();
    if (subcommand.isGraph() && modOptions.getExtensionFilter() != null) {
      if (modOptions.getExtensionFilter().isEmpty()) {
        filterExtensions = Optional.of(MaybeCompleteSet.completeSet());
      } else {
        try {
          filterExtensions =
              Optional.of(
                  MaybeCompleteSet.copyOf(
                      extensionArgListToIds(
                          modOptions.getExtensionFilter(),
                          moduleInspector.modulesIndex(),
                          moduleInspector.depGraph(),
                          moduleInspector.moduleKeyToCanonicalNames(),
                          baseModule.deps(),
                          baseModule.unusedDeps())));
        } catch (InvalidArgumentException e) {
          return reportAndCreateFailureResult(
              env,
              String.format(
                  "In --extension_filter %s option: %s",
                  modOptions.getExtensionFilter(), e.getMessage()),
              Code.INVALID_ARGUMENTS);
        }
      }
    }

    ImmutableMap<String, RepoDefinitionValue> targetRepoDefinitions = null;
    try {
      if (subcommand == ModSubcommand.SHOW_REPO) {
        ImmutableSet<SkyKey> skyKeys =
            argsAsRepos.values().stream().map(RepoDefinitionValue::key).collect(toImmutableSet());
        EvaluationResult<SkyValue> result =
            env.getSkyframeExecutor().prepareAndGet(skyKeys, evaluationContext);
        if (result.hasError()) {
          Exception e = result.getError().getException();
          String message = "Unexpected error during repository rule evaluation.";
          if (e != null) {
            message = e.getMessage();
          }
          return reportAndCreateFailureResult(env, message, Code.INVALID_ARGUMENTS);
        }
        var resultBuilder =
            ImmutableMap.<String, RepoDefinitionValue>builderWithExpectedSize(argsAsRepos.size());
        for (Map.Entry<String, RepositoryName> e : argsAsRepos.entrySet()) {
          SkyValue value = result.get(RepoDefinitionValue.key(e.getValue()));
          if (value == RepoDefinitionValue.NOT_FOUND) {
            return reportAndCreateFailureResult(
                env,
                String.format("In repo argument %s: no such repo", e.getKey()),
                Code.INVALID_ARGUMENTS);
          }
          resultBuilder.put(e.getKey(), (RepoDefinitionValue) value);
        }
        targetRepoDefinitions = resultBuilder.buildOrThrow();
      }
    } catch (InterruptedException e) {
      String errorMessage = "mod command interrupted: " + e.getMessage();
      env.getReporter().handle(Event.error(errorMessage));
      return BlazeCommandResult.detailedExitCode(
          InterruptedFailureDetails.detailedExitCode(errorMessage));
    }

    // Workaround to allow different default value for DEPS and EXPLAIN, and also use
    // Integer.MAX_VALUE instead of the exact number string.
    if (modOptions.getDepth() < 1) {
      modOptions.setDepth(
          switch (subcommand) {
            case EXPLAIN -> 1;
            case DEPS -> 2;
            default -> Integer.MAX_VALUE;
          });
    }

    ModExecutor modExecutor =
        new ModExecutor(
            moduleInspector.depGraph(),
            depGraphValue.getExtensionUsagesTable(),
            moduleInspector.extensionToRepoInternalNames(),
            filterExtensions,
            modOptions,
            env.getReporter().getOutErr().getOutputStream());

    try (SilentCloseable c =
        Profiler.instance().profile(ProfilerTask.BZLMOD, "execute mod " + subcommand)) {
      switch (subcommand) {
        case GRAPH -> modExecutor.graph(fromKeys);
        case DEPS -> modExecutor.graph(argsAsModules);
        case PATH -> modExecutor.path(fromKeys, argsAsModules);
        case ALL_PATHS, EXPLAIN -> modExecutor.allPaths(fromKeys, argsAsModules);
        case SHOW_REPO ->
            modExecutor.showRepo(
                targetRepoDefinitions,
                env.getDirectories()
                    .getOutputBase()
                    .getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION));
        case SHOW_EXTENSION -> modExecutor.showExtension(argsAsExtensions, usageKeys);
        default -> throw new IllegalStateException("Unexpected subcommand: " + subcommand);
      }
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(env, e.getMessage(), Code.INVALID_ARGUMENTS);
    }

    if (moduleInspector.errors().isEmpty()) {
      return BlazeCommandResult.success();
    } else {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "Results may be incomplete as %d extension%s failed.",
              moduleInspector.errors().size(), moduleInspector.errors().size() == 1 ? "" : "s"),
          Code.ERROR_DURING_GRAPH_INSPECTION);
    }
  }

  private ImmutableMap<String, RepositoryName> getReposToShow(
      ModOptions modOptions,
      BazelModuleInspectorValue moduleInspector,
      BazelDepGraphValue depGraphValue,
      RepositoryMapping baseModuleMapping,
      List<String> args)
      throws InvalidArgumentException {

    ImmutableMap.Builder<String, RepositoryName> targetToRepoName = new ImmutableMap.Builder<>();

    if (modOptions.getAllRepos()) {
      // Module repos.
      for (RepositoryName repoName : moduleInspector.moduleKeyToCanonicalNames().values()) {
        if (repoName.isMain()) {
          // The main repo can't be inspected.
          continue;
        }
        targetToRepoName.put(repoName.getNameWithAt(), repoName);
      }

      // Extension repos.
      for (Map.Entry<ModuleExtensionId, Collection<String>> extensionRepos :
          moduleInspector.extensionToRepoInternalNames().asMap().entrySet()) {
        String extensionUniqueName =
            depGraphValue.getExtensionUniqueNames().get(extensionRepos.getKey());

        for (String internalName : extensionRepos.getValue()) {
          RepositoryName repoName =
              SingleExtensionValue.repositoryName(extensionUniqueName, internalName);
          targetToRepoName.put(repoName.getNameWithAt(), repoName);
        }
      }
    } else if (modOptions.getAllVisibleRepos()) {
      for (Entry<String, RepositoryName> entry : baseModuleMapping.entries().entrySet()) {
        if (entry.getValue().isMain()) {
          // The main repo can't be inspected.
          continue;
        }
        targetToRepoName.put("@" + entry.getKey(), entry.getValue());
      }
    } else {
      // Resolve explicitly specified repos.
      for (String arg : args) {
        try {
          targetToRepoName.putAll(
              ModuleArgConverter.INSTANCE
                  .convert(arg)
                  .resolveToRepoNames(
                      moduleInspector.modulesIndex(),
                      moduleInspector.depGraph(),
                      moduleInspector.moduleKeyToCanonicalNames(),
                      baseModuleMapping));
        } catch (InvalidArgumentException | OptionsParsingException e) {
          throw new InvalidArgumentException(
              String.format(
                  "In repo argument %s: %s (Note that unused modules cannot be used here)",
                  arg, e.getMessage()),
              Code.INVALID_ARGUMENTS,
              e);
        }
      }
    }
    return targetToRepoName.buildKeepingLast();
  }

  private static BlazeCommandResult showRegistrations(
      CommandEnvironment env,
      ModSubcommand subcommand,
      ModOptions modOptions,
      List<String> args,
      BazelDepGraphValue depGraph,
      int threads) {
    ModuleKey baseModule;
    try {
      ImmutableSet<ModuleKey> keys =
          modOptions.getBaseModule().resolveToUsedModuleKeys(depGraph, ModuleKey.ROOT);
      if (keys.size() > 1) {
        throw new InvalidArgumentException(
            String.format(
                "The --base_module option can only specify exactly one module version, choose one"
                    + " of: %s.",
                keys.stream().map(ModuleKey::toString).collect(joining(", "))),
            Code.INVALID_ARGUMENTS);
      }
      baseModule = Iterables.getOnlyElement(keys);
    } catch (InvalidArgumentException e) {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "In --base_module %s option: %s", modOptions.getBaseModule(), e.getMessage()),
          Code.INVALID_ARGUMENTS);
    }

    var modules = ImmutableSet.<ModuleKey>builder();
    for (String arg : args) {
      try {
        modules.addAll(
            ModuleArgConverter.INSTANCE.convert(arg).resolveToUsedModuleKeys(depGraph, baseModule));
      } catch (InvalidArgumentException | OptionsParsingException e) {
        return reportAndCreateFailureResult(
            env,
            String.format("In module argument %s: %s", arg, e.getMessage()),
            Code.INVALID_ARGUMENTS);
      }
    }

    BazelModRegistrationsValue.Key key =
        subcommand == ModSubcommand.SHOW_TOOLCHAINS
            ? new BazelModRegistrationsValue.Toolchains(
                modules.build(), baseModule, ImmutableList.copyOf(modOptions.getToolchainTypes()))
            : new BazelModRegistrationsValue.ExecutionPlatforms(modules.build());
    EvaluationResult<BazelModRegistrationsValue> result;
    try {
      result =
          env.getSkyframeExecutor()
              .evaluate(ImmutableList.of(key), /* keepGoing= */ true, threads, env.getReporter());
    } catch (InterruptedException e) {
      String errorMessage = "mod command interrupted: " + e.getMessage();
      env.getReporter().handle(Event.error(errorMessage));
      return BlazeCommandResult.detailedExitCode(
          InterruptedFailureDetails.detailedExitCode(errorMessage));
    }
    if (result.hasError()) {
      if (result.getError().getException() instanceof InvalidArgumentException e) {
        return reportAndCreateFailureResult(env, e.getMessage(), e.getCode());
      }
      return reportEvaluationError(env, result.getError());
    }
    var registrations = result.get(key).registrations();

    new RegistrationOutputFormatter(
            env.getReporter().getOutErr().getOutputStream(), modOptions.getOutputFormat())
        .print(registrations);
    int errors = registrations.stream().mapToInt(ModuleRegistrations::errorCount).sum();
    if (errors > 0) {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "Results are incomplete as %d registered pattern%s or target%s couldn't be"
                  + " analyzed.",
              errors, errors == 1 ? "" : "s", errors == 1 ? "" : "s"),
          Code.ERROR_DURING_GRAPH_INSPECTION);
    }
    return BlazeCommandResult.success();
  }

  private static BlazeCommandResult reportEvaluationError(CommandEnvironment env, ErrorInfo error) {
    var cycleInfo = error.getCycleInfo();
    if (!cycleInfo.isEmpty()) {
      // We don't expect target-level cycles here, so restrict to the subset of reporters that
      // are relevant for the (conceptual) loading phase.
      new CyclesReporter(new BzlmodRepoCycleReporter(), new BzlLoadCycleReporter())
          .reportCycles(cycleInfo, cycleInfo.getFirst().getTopKey(), env.getReporter());
    }
    Exception e = error.getException();
    String message = "Unexpected error during module graph evaluation.";
    if (e != null) {
      message = e.getMessage();
    }
    return reportAndCreateFailureResult(env, message, Code.MOD_COMMAND_UNKNOWN);
  }

  private static BazelLockFileModule getLockFileModule(CommandEnvironment env) {
    return Preconditions.checkNotNull(env.getRuntime().getBlazeModule(BazelLockFileModule.class));
  }

  private BlazeCommandResult runTidy(
      CommandEnvironment env, BazelModTidyValue modTidyValue, boolean diff) {
    ImmutableListMultimap<PathFragment, String> allCommandsPerFile =
        modTidyValue.fixups().stream()
            .flatMap(fixup -> fixup.moduleFilePathToBuildozerCommands().entries().stream())
            .collect(toImmutableListMultimap(Entry::getKey, Entry::getValue));
    ImmutableSortedMap.Builder<PathFragment, String> buildozerInputs =
        ImmutableSortedMap.naturalOrder();
    for (PathFragment moduleFilePath : modTidyValue.moduleFilePaths()) {
      StringBuilder input = new StringBuilder();
      input.append("//").append(moduleFilePath).append(":all|");
      for (String command : allCommandsPerFile.get(moduleFilePath)) {
        input.append(command).append('|');
      }
      input.append("format\n");
      buildozerInputs.put(moduleFilePath, input.toString());
    }

    if (modTidyValue.buildozer().getFileSystem() instanceof LazyMaterializer lazyMaterializer) {
      // A repo retrieved from the remote repo contents cache may not be on disk yet, but buildozer
      // is executed directly rather than read through Bazel's file system.
      try {
        lazyMaterializer.ensureMaterialized(modTidyValue.buildozerRepo(), "bazel mod tidy");
      } catch (InterruptedException e) {
        String errorMessage = "mod command interrupted: " + e.getMessage();
        env.getReporter().handle(Event.error(errorMessage));
        return BlazeCommandResult.detailedExitCode(
            InterruptedFailureDetails.detailedExitCode(errorMessage));
      } catch (IOException e) {
        // Not the failure's own exit code: REMOTE_CACHE_EVICTED would make BlazeCommandDispatcher
        // retry the command, which needs ExecutionOptions that this command doesn't have.
        return reportAndCreateFailureResult(
            env,
            "Failed to materialize remote repo %s: %s"
                .formatted(modTidyValue.buildozerRepo(), e.getMessage()),
            Code.BUILDOZER_FAILED);
      }
    }

    try {
      if (diff) {
        return runTidyDiff(env, modTidyValue, buildozerInputs.buildOrThrow());
      }
      runBuildozer(
          env, modTidyValue, String.join("", buildozerInputs.buildOrThrow().values()), false);
    } catch (InterruptedException | CommandException | IOException e) {
      return reportBuildozerFailure(env, modTidyValue, e);
    }

    for (RootModuleFileFixup fixupEvent : modTidyValue.fixups()) {
      env.getReporter().handle(Event.info(fixupEvent.getSuccessMessage()));
    }
    return reportAndCreateTidyResult(env, modTidyValue);
  }

  /** Reports the changes that {@code tidy} would make without writing any files. */
  private static BlazeCommandResult runTidyDiff(
      CommandEnvironment env,
      BazelModTidyValue modTidyValue,
      ImmutableSortedMap<PathFragment, String> buildozerInputs)
      throws InterruptedException, CommandException, IOException {
    boolean needsTidy = getLockFileModule(env).workspaceLockfileNeedsUpdate();
    if (needsTidy) {
      env.getReporter()
          .handle(Event.info("MODULE.bazel.lock would change. Run 'bazel mod tidy' to update it."));
    }
    // Buildozer's stdout has no file boundaries, so preview each file separately.
    for (var entry : buildozerInputs.entrySet()) {
      PathFragment moduleFilePath = entry.getKey();
      // With -stdout, buildozer always exits with code 0 and prints the new contents of the file
      // even if it is unchanged. Compare bytes, just as buildozer does before writing a file.
      byte[] original;
      try {
        original = FileSystemUtils.readContent(env.getWorkspace().getRelative(moduleFilePath));
      } catch (IOException e) {
        return reportAndCreateFailureResult(
            env,
            "Failed to read %s: %s".formatted(moduleFilePath, e.getMessage()),
            Code.BUILDOZER_FAILED);
      }
      byte[] updated = runBuildozer(env, modTidyValue, entry.getValue(), true).getStdout();
      if (!Arrays.equals(original, updated)) {
        needsTidy = true;
        printTidyDiff(env, moduleFilePath, original, updated);
      }
    }

    // Preserve extension evaluation failures even if there are also files to tidy.
    if (needsTidy && modTidyValue.errors().isEmpty()) {
      return reportAndCreateFailureResult(
          env,
          "Module files or MODULE.bazel.lock are not tidy. Run 'bazel mod tidy' to update them.",
          Code.MODULE_NEEDS_TIDY);
    }
    return reportAndCreateTidyResult(env, modTidyValue);
  }

  private static BlazeCommandResult reportBuildozerFailure(
      CommandEnvironment env, BazelModTidyValue modTidyValue, Exception e) {
    String suffix = "";
    if (e instanceof AbnormalTerminationException abnormalTerminationException) {
      if (abnormalTerminationException.getResult().terminationStatus().getRawExitCode() == 3) {
        // Buildozer exits with exit code 3 if it didn't make any changes.
        return reportAndCreateTidyResult(env, modTidyValue);
      }
      suffix = ":\n" + new String(abnormalTerminationException.getResult().getStderr(), ISO_8859_1);
    }
    return reportAndCreateFailureResult(
        env,
        "Unexpected error while running buildozer: " + e.getMessage() + suffix,
        Code.BUILDOZER_FAILED);
  }

  private static CommandResult runBuildozer(
      CommandEnvironment env, BazelModTidyValue modTidyValue, String input, boolean stdout)
      throws IOException, CommandException, InterruptedException {
    try (var stdin = CharSource.wrap(input).asByteSource(ISO_8859_1).openStream()) {
      return new CommandBuilder(env.getClientEnv())
          .setWorkingDir(env.getWorkspace())
          .addArg(modTidyValue.buildozer().getPathString())
          .addArg("-stdout=" + stdout)
          .addArg("-f")
          .addArg("-")
          .build()
          .executeAsync(stdin, /* killSubprocessOnInterrupt= */ true)
          .get();
    }
  }

  private static void printTidyDiff(
      CommandEnvironment env, PathFragment moduleFilePath, byte[] original, byte[] updated)
      throws IOException {
    // Retain line endings so that CRLF and missing final newlines are represented in the diff.
    // Latin-1 preserves the original bytes, including the internal encoding of moduleFilePath.
    List<String> originalLines = splitLines(new String(original, ISO_8859_1));
    List<String> updatedLines = splitLines(new String(updated, ISO_8859_1));
    List<String> diff =
        UnifiedDiffUtils.generateUnifiedDiff(
            "a/" + moduleFilePath,
            "b/" + moduleFilePath,
            originalLines,
            DiffUtils.diff(originalLines, updatedLines),
            /* contextSize= */ 3);
    var out = env.getReporter().getOutErr().getOutputStream();
    for (int i = 0; i < diff.size(); i++) {
      String line = diff.get(i);
      out.write(line.getBytes(ISO_8859_1));
      if (!line.endsWith("\n")) {
        out.write('\n');
        if (i > 1 && !line.startsWith("@@")) {
          out.write("\\ No newline at end of file\n".getBytes(ISO_8859_1));
        }
      }
    }
  }

  private static List<String> splitLines(String contents) {
    return contents.isEmpty() ? List.of() : List.of(contents.split("(?<=\n)"));
  }

  private static BlazeCommandResult reportAndCreateTidyResult(
      CommandEnvironment env, BazelModTidyValue modTidyValue) {
    if (modTidyValue.errors().isEmpty()) {
      return BlazeCommandResult.success();
    } else {
      return reportAndCreateFailureResult(
          env,
          String.format(
              "Failed to process %d extension%s due to errors.",
              modTidyValue.errors().size(), modTidyValue.errors().size() == 1 ? "" : "s"),
          Code.ERROR_DURING_GRAPH_INSPECTION);
    }
  }

  /** Collects a list of {@link ModuleArg} into a set of {@link ModuleKey}s. */
  private static ImmutableSet<ModuleKey> moduleArgListToKeys(
      ImmutableList<ModuleArg> argList,
      ImmutableMap<String, ImmutableSet<ModuleKey>> modulesIndex,
      ImmutableMap<ModuleKey, AugmentedModule> depGraph,
      ImmutableMap<ModuleKey, RepositoryName> moduleKeyToCanonicalNames,
      ImmutableBiMap<String, ModuleKey> baseModuleDeps,
      ImmutableBiMap<String, ModuleKey> baseModuleUnusedDeps,
      boolean includeUnused)
      throws InvalidArgumentException {
    ImmutableSet.Builder<ModuleKey> allTargetKeys = new ImmutableSet.Builder<>();
    for (ModuleArg moduleArg : argList) {
      allTargetKeys.addAll(
          moduleArg.resolveToModuleKeys(
              modulesIndex,
              depGraph,
              moduleKeyToCanonicalNames,
              baseModuleDeps,
              baseModuleUnusedDeps,
              includeUnused,
              true));
    }
    return allTargetKeys.build();
  }

  private static ImmutableSortedSet<ModuleExtensionId> extensionArgListToIds(
      ImmutableList<ExtensionArg> args,
      ImmutableMap<String, ImmutableSet<ModuleKey>> modulesIndex,
      ImmutableMap<ModuleKey, AugmentedModule> depGraph,
      ImmutableMap<ModuleKey, RepositoryName> moduleKeyToCanonicalNames,
      ImmutableBiMap<String, ModuleKey> baseModuleDeps,
      ImmutableBiMap<String, ModuleKey> baseModuleUnusedDeps)
      throws InvalidArgumentException {
    ImmutableSortedSet.Builder<ModuleExtensionId> extensionsBuilder =
        new ImmutableSortedSet.Builder<>(ModuleExtensionId.LEXICOGRAPHIC_COMPARATOR);
    for (ExtensionArg arg : args) {
      extensionsBuilder.add(
          arg.resolveToExtensionId(
              modulesIndex,
              depGraph,
              moduleKeyToCanonicalNames,
              baseModuleDeps,
              baseModuleUnusedDeps));
    }
    return extensionsBuilder.build();
  }

  private static BlazeCommandResult reportAndCreateFailureResult(
      CommandEnvironment env, String message, Code detailedCode) {
    String fullMessage =
        switch (detailedCode) {
          case MISSING_ARGUMENTS, TOO_MANY_ARGUMENTS, INVALID_ARGUMENTS ->
              String.format(
                  "%s%s Type '%s help mod' for syntax and help.",
                  message, message.endsWith(".") ? "" : ".", env.getRuntime().getProductName());
          default -> message;
        };
    env.getReporter().handle(Event.error(fullMessage));
    return createFailureResult(fullMessage, detailedCode);
  }

  private static BlazeCommandResult createFailureResult(String message, Code detailedCode) {
    return BlazeCommandResult.detailedExitCode(
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setModCommand(FailureDetails.ModCommand.newBuilder().setCode(detailedCode).build())
                .setMessage(message)
                .build()));
  }

  public static void dumpRepoMappings(List<RepositoryMappingValue> repoMappings, Writer writer)
      throws IOException {
    Gson gson = new GsonBuilder().disableHtmlEscaping().create();
    for (RepositoryMappingValue repoMapping : repoMappings) {
      JsonWriter jsonWriter = gson.newJsonWriter(writer);
      jsonWriter.beginObject();
      for (Entry<String, RepositoryName> entry :
          repoMapping.repositoryMapping().entries().entrySet()) {
        jsonWriter.name(entry.getKey());
        jsonWriter.value(entry.getValue().getName());
      }
      jsonWriter.endObject();
      writer.write('\n');
    }
    writer.flush();
  }
}
