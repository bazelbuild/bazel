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

package com.google.devtools.build.lib.rules.java;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.devtools.build.lib.actions.ActionAnalysisMetadata.mergeMaps;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Joiner;
import com.google.common.base.Strings;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Interner;
import com.google.common.collect.Iterables;
import com.google.common.collect.Iterators;
import com.google.common.collect.PeekingIterator;
import com.google.devtools.build.lib.actions.AbstractAction;
import com.google.devtools.build.lib.actions.ActionEnvironment;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionOwner;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.BaseSpawn;
import com.google.devtools.build.lib.actions.CommandAction;
import com.google.devtools.build.lib.actions.CommandLine;
import com.google.devtools.build.lib.actions.CommandLineExpansionException;
import com.google.devtools.build.lib.actions.CommandLines;
import com.google.devtools.build.lib.actions.CommandLines.CommandLineAndParamFileInfo;
import com.google.devtools.build.lib.actions.EnvironmentalExecException;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.ExecutionRequirements;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.ParamFileInfo;
import com.google.devtools.build.lib.actions.ParameterFile;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnInputs;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.actions.extra.ExtraActionInfo;
import com.google.devtools.build.lib.actions.extra.JavaCompileInfo;
import com.google.devtools.build.lib.analysis.actions.CustomCommandLine;
import com.google.devtools.build.lib.analysis.actions.PathMappers;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.starlark.Args;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.concurrent.ThreadSafety.Immutable;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadCompatible;
import com.google.devtools.build.lib.exec.SpawnStrategyResolver;
import com.google.devtools.build.lib.rules.java.JavaConfiguration.JavaClasspathMode;
import com.google.devtools.build.lib.rules.java.JavaPluginInfo.JavaPluginData;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.JavaCompile;
import com.google.devtools.build.lib.server.FailureDetails.JavaCompile.Code;
import com.google.devtools.build.lib.starlarkbuildapi.CommandLineArgsApi;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.util.OnDemandString;
import com.google.devtools.build.lib.util.ShellEscaper;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.view.proto.Deps;
import com.google.protobuf.ByteString;
import com.google.protobuf.ExtensionRegistry;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.Consumer;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Sequence;
import net.starlark.java.eval.StarlarkList;

/** Action that represents a Java compilation. */
@ThreadCompatible
@Immutable
public final class JavaCompileAction extends AbstractAction implements CommandAction {
  private static final ResourceSet LOCAL_RESOURCES =
      ResourceSet.createWithRamCpu(/* memoryMb= */ 750, /* cpu= */ 1);
  private static final UUID GUID = UUID.fromString("e423747c-2827-49e6-b961-f6c08c10bb51");

  private static final ParamFileInfo PARAM_FILE_INFO =
      ParamFileInfo.builder(ParameterFile.ParameterFileType.UNQUOTED).setUseAlways(true).build();

  private static final Interner<ImmutableMap<String, String>> executionInfoInterner =
      BlazeInterners.newWeakInterner();

  private final NestedSet<Artifact> tools;
  private final String mnemonic;
  private final boolean insertDependencies;
  private final boolean cacheRawJdeps;
  private final ActionEnvironment env;
  private final ImmutableMap<String, String> executionInfo;
  private final CommandLine executableLine;
  private final CommandLine flagLine;
  private final ImmutableList<CommandLine> extraCommandLineArgs;
  private final BuildConfigurationValue configuration;
  private final CharSequence progressMessage;

  private final NestedSet<Artifact> directJars;
  private final NestedSet<Artifact> mandatoryInputs;
  private final NestedSet<Artifact> transitiveInputs;
  private final NestedSet<Artifact> dependencyArtifacts;
  private final NestedSet<Artifact> additionalArtifactsForPathMapping;
  @Nullable private final Artifact outputDepsProto;
  private final JavaClasspathMode classpathMode;

  public JavaCompileAction(
      String mnemonic,
      boolean insertDependencies,
      ActionOwner owner,
      NestedSet<Artifact> tools,
      CharSequence progressMessage,
      NestedSet<Artifact> mandatoryInputs,
      NestedSet<Artifact> transitiveInputs,
      NestedSet<Artifact> directJars,
      ImmutableSet<Artifact> outputs,
      ActionEnvironment env,
      ImmutableMap<String, String> executionInfo,
      CommandLine executableLine,
      CommandLine flagLine,
      ImmutableList<CommandLine> extraCommandLineArgs,
      BuildConfigurationValue configuration,
      NestedSet<Artifact> dependencyArtifacts,
      NestedSet<Artifact> additionalArtifactsForPathMapping,
      @Nullable Artifact outputDepsProto,
      JavaClasspathMode classpathMode) {
    this(
        mnemonic,
        insertDependencies,
        /* cacheRawJdeps= */ false,
        owner,
        tools,
        progressMessage,
        mandatoryInputs,
        transitiveInputs,
        directJars,
        outputs,
        env,
        executionInfo,
        executableLine,
        flagLine,
        extraCommandLineArgs,
        configuration,
        dependencyArtifacts,
        additionalArtifactsForPathMapping,
        outputDepsProto,
        classpathMode);
  }

  public JavaCompileAction(
      String mnemonic,
      boolean insertDependencies,
      boolean cacheRawJdeps,
      ActionOwner owner,
      NestedSet<Artifact> tools,
      CharSequence progressMessage,
      NestedSet<Artifact> mandatoryInputs,
      NestedSet<Artifact> transitiveInputs,
      NestedSet<Artifact> directJars,
      ImmutableSet<Artifact> outputs,
      ActionEnvironment env,
      ImmutableMap<String, String> executionInfo,
      CommandLine executableLine,
      CommandLine flagLine,
      ImmutableList<CommandLine> extraCommandLineArgs,
      BuildConfigurationValue configuration,
      NestedSet<Artifact> dependencyArtifacts,
      NestedSet<Artifact> additionalArtifactsForPathMapping,
      @Nullable Artifact outputDepsProto,
      JavaClasspathMode classpathMode) {
    super(owner, allInputs(mandatoryInputs, transitiveInputs, dependencyArtifacts), outputs);
    this.tools = tools;
    this.mnemonic = mnemonic;
    this.insertDependencies = insertDependencies;
    this.cacheRawJdeps = cacheRawJdeps;
    this.env = env;
    this.executionInfo =
        executionInfoInterner.intern(configuration.modifiedExecutionInfo(executionInfo, mnemonic));
    this.executableLine = executableLine;
    this.flagLine = flagLine;
    this.extraCommandLineArgs = extraCommandLineArgs;
    this.configuration = configuration;
    this.progressMessage = progressMessage;
    this.directJars = directJars;
    this.mandatoryInputs = mandatoryInputs;
    this.transitiveInputs = transitiveInputs;
    this.dependencyArtifacts = dependencyArtifacts;
    this.additionalArtifactsForPathMapping = additionalArtifactsForPathMapping;
    this.outputDepsProto = outputDepsProto;
    this.classpathMode = classpathMode;
    checkState(
        outputDepsProto != null
            || (classpathMode != JavaClasspathMode.BAZEL
                && classpathMode != JavaClasspathMode.BAZEL_NO_FALLBACK),
        "Cannot have null outputDepsProto with reduced class path mode BAZEL %s",
        describe());
  }

  /** Computes all of a {@link JavaCompileAction}'s inputs. */
  private static NestedSet<Artifact> allInputs(
      NestedSet<Artifact> mandatoryInputs,
      NestedSet<Artifact> transitiveInputs,
      NestedSet<Artifact> dependencyArtifacts) {
    return NestedSetBuilder.<Artifact>stableOrder()
        .addTransitive(mandatoryInputs)
        .addTransitive(transitiveInputs)
        .addTransitive(dependencyArtifacts)
        .build();
  }

  @Override
  public NestedSet<Artifact> getTools() {
    return tools;
  }

  @Override
  public ActionEnvironment getEnvironment() {
    return env;
  }

  @Override
  public String getMnemonic() {
    return mnemonic;
  }

  @Override
  public NestedSet<Artifact> getAdditionalArtifactsForPathMapping() {
    return additionalArtifactsForPathMapping;
  }

  @Override
  protected void computeKey(
      ActionKeyContext actionKeyContext,
      @Nullable InputMetadataProvider inputMetadataProvider,
      Fingerprint fp)
      throws CommandLineExpansionException, InterruptedException {
    fp.addUUID(GUID);
    fp.addInt(classpathMode.ordinal());
    CoreOptions.OutputPathsMode outputPathsMode = PathMappers.getOutputPathsMode(configuration);
    CoreOptions.OutputPathsMode effectiveOutputPathsMode =
        PathMappers.getEffectiveOutputPathsMode(outputPathsMode, getMnemonic(), getExecutionInfo());
    executableLine.addToFingerprint(
        actionKeyContext, inputMetadataProvider, effectiveOutputPathsMode, fp);
    flagLine.addToFingerprint(
        actionKeyContext, inputMetadataProvider, effectiveOutputPathsMode, fp);
    for (CommandLine extraCommandLine : extraCommandLineArgs) {
      extraCommandLine.addToFingerprint(
          actionKeyContext, inputMetadataProvider, effectiveOutputPathsMode, fp);
    }
    // As the classpath is no longer part of commandLines implicitly, we need to explicitly add
    // the transitive inputs to the key here.
    actionKeyContext.addNestedSetToFingerprint(fp, transitiveInputs);
    getEnvironment().addTo(fp);
    fp.addStringMap(executionInfo);
    fp.addBoolean(
        outputDepsProto != null
            && configuration.getFragment(JavaConfiguration.class).inmemoryJdepsFiles());
    PathMappers.addToFingerprint(
        getMnemonic(),
        getExecutionInfo(),
        getAdditionalArtifactsForPathMapping(),
        actionKeyContext,
        outputPathsMode,
        fp);
  }

  @Override
  public String describeKey() {
    StringBuilder message = new StringBuilder();
    message.append(getProgressMessage()).append('\n');
    message.append("  GUID: ").append(GUID).append('\n');
    message.append("  Classpath mode: ").append(classpathMode).append('\n');
    CoreOptions.OutputPathsMode outputPathsMode = PathMappers.getOutputPathsMode(configuration);
    CoreOptions.OutputPathsMode effectiveOutputPathsMode =
        PathMappers.getEffectiveOutputPathsMode(outputPathsMode, getMnemonic(), getExecutionInfo());
    message.append("  Output paths mode: ").append(effectiveOutputPathsMode).append('\n');
    for (Map.Entry<String, String> entry : getEnvironment().getFixedEnv().entrySet()) {
      message
          .append("  Environment variable: ")
          .append(ShellEscaper.escapeString(entry.getKey()))
          .append('=')
          .append(ShellEscaper.escapeString(entry.getValue()))
          .append('\n');
    }
    for (String var : getEnvironment().getInheritedEnv()) {
      message
          .append("  Environment variables taken from the client environment: ")
          .append(ShellEscaper.escapeString(var))
          .append('\n');
    }
    for (String var : getEnvironment().getUnsetEnv()) {
      message
          .append("  Unset environment variable: ")
          .append(ShellEscaper.escapeString(var))
          .append('\n');
    }
    for (Map.Entry<String, String> entry : executionInfo.entrySet()) {
      message
          .append("  Execution info: ")
          .append(entry.getKey())
          .append('=')
          .append(entry.getValue())
          .append('\n');
    }
    message
        .append("  Inmemory jdeps: ")
        .append(
            outputDepsProto != null
                && configuration.getFragment(JavaConfiguration.class).inmemoryJdepsFiles())
        .append('\n');
    try {
      for (String arg : ShellEscaper.escapeAll(getArguments())) {
        message.append("  Argument: ").append(arg).append('\n');
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      message.append("Interrupted while expanding command line\n");
    } catch (CommandLineExpansionException e) {
      message.append("Could not expand command line: ").append(e).append('\n');
    }
    Fingerprint transitiveInputsFp = new Fingerprint();
    try {
      ActionKeyContext actionKeyContext = new ActionKeyContext();
      actionKeyContext.addNestedSetToFingerprint(transitiveInputsFp, transitiveInputs);
      message
          .append("  Transitive inputs digest: ")
          .append(transitiveInputsFp.hexDigestAndReset())
          .append('\n');
      Fingerprint pathMappingFp = new Fingerprint();
      PathMappers.addToFingerprint(
          getMnemonic(),
          getExecutionInfo(),
          getAdditionalArtifactsForPathMapping(),
          actionKeyContext,
          outputPathsMode,
          pathMappingFp);
      message
          .append("  Path mapping digest: ")
          .append(pathMappingFp.hexDigestAndReset())
          .append('\n');
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      message.append("Interrupted while fingerprinting transitive inputs\n");
    } catch (CommandLineExpansionException e) {
      message.append("Could not fingerprint path mapping: ").append(e).append('\n');
    }
    return message.toString();
  }

  /**
   * Compute a reduced classpath that is comprised of the header jars of all the direct dependencies
   * and the jars needed to build those (read from the produced .jdeps file). This duplicates the
   * logic from {@code
   * com.google.devtools.build.buildjar.javac.plugins.dependency.DependencyModule#computeStrictClasspath}.
   */
  @VisibleForTesting
  NestedSet<Artifact> getReducedClasspath(
      ActionExecutionContext actionExecutionContext, JavaCompileActionContext context)
      throws IOException, InterruptedException {
    HashSet<String> direct = new HashSet<>();
    for (Artifact directJar : directJars.toList()) {
      direct.add(directJar.getExecPathString());
    }
    context.addDependencies(dependencyArtifacts.toList(), actionExecutionContext, direct);
    ImmutableList<Artifact> transitiveCollection = transitiveInputs.toList();
    ImmutableList<Artifact> reducedJars =
        ImmutableList.copyOf(
            Iterables.filter(
                transitiveCollection, input -> direct.contains(input.getExecPathString())));
    return NestedSetBuilder.wrap(Order.STABLE_ORDER, reducedJars);
  }

  private JavaSpawn getReducedSpawn(
      ActionExecutionContext actionExecutionContext,
      NestedSet<Artifact> reducedClasspath,
      boolean fallback)
      throws CommandLineExpansionException, InterruptedException {
    CustomCommandLine.Builder classpathLine = CustomCommandLine.builder();
    PathMapper pathMapper =
        PathMappers.create(
            this,
            PathMappers.getOutputPathsMode(configuration),
            /* isStarlarkAction= */ false,
            actionExecutionContext.getInputMetadataProvider());

    if (fallback) {
      classpathLine.addExecPaths("--classpath", transitiveInputs);
    } else {
      classpathLine.addExecPaths("--classpath", reducedClasspath);
    }

    if (classpathMode == JavaClasspathMode.BAZEL_NO_FALLBACK) {
      // No need of fallback logic, invoke SimpleJavaLibraryBuilder with a reduced --classpath
      classpathLine.add("--reduce_classpath_mode", "NONE");
    } else {
      // These flags instruct JavaBuilder that this is a compilation with a reduced classpath and
      // that it should report a special value back if a compilation error occurs that suggests
      // retrying with the full classpath.
      classpathLine.add("--reduce_classpath_mode", fallback ? "BAZEL_FALLBACK" : "BAZEL_REDUCED");
    }

    CommandLines.Builder commandLinesBuilder =
        CommandLines.builder()
            .addCommandLine(executableLine)
            .addCommandLine(flagLine, PARAM_FILE_INFO)
            .addCommandLine(classpathLine.build(), PARAM_FILE_INFO);
    for (CommandLine extraCommandLine : extraCommandLineArgs) {
      commandLinesBuilder.addCommandLine(extraCommandLine, PARAM_FILE_INFO);
    }
    CommandLines reducedCommandLine = commandLinesBuilder.build();
    CommandLines.ExpandedCommandLines expandedCommandLines =
        reducedCommandLine.expand(
            actionExecutionContext.getInputMetadataProvider(),
            getPrimaryOutput().getExecPath(),
            pathMapper,
            configuration.getCommandLineLimits());
    NestedSet<Artifact> inputs =
        NestedSetBuilder.<Artifact>stableOrder()
            .addTransitive(mandatoryInputs)
            .addTransitive(fallback ? transitiveInputs : reducedClasspath)
            .build();
    return new JavaSpawn(
        expandedCommandLines,
        getEffectiveEnvironment(actionExecutionContext.getClientEnv(), pathMapper),
        getExecutionInfo(),
        inputs,
        /* onlyMandatoryOutput= */ fallback ? null : outputDepsProto,
        pathMapper);
  }

  private JavaSpawn getFullSpawn(ActionExecutionContext actionExecutionContext)
      throws CommandLineExpansionException, InterruptedException {
    PathMapper pathMapper =
        PathMappers.create(
            this,
            PathMappers.getOutputPathsMode(configuration),
            /* isStarlarkAction= */ false,
            actionExecutionContext.getInputMetadataProvider());
    CommandLines.ExpandedCommandLines expandedCommandLines =
        getCommandLines()
            .expand(
                actionExecutionContext.getInputMetadataProvider(),
                getPrimaryOutput().getExecPath(),
                pathMapper,
                configuration.getCommandLineLimits());
    return new JavaSpawn(
        expandedCommandLines,
        getEffectiveEnvironment(actionExecutionContext.getClientEnv(), pathMapper),
        getExecutionInfo(),
        getInputs(),
        /* onlyMandatoryOutput= */ null,
        pathMapper);
  }

  private ActionExecutionException wrapIOException(IOException e, String message) {
    return ActionExecutionException.fromExecException(
        new EnvironmentalExecException(
            e, createFailureDetail(message, Code.REDUCED_CLASSPATH_FALLBACK_CLEANUP_FAILURE)),
        JavaCompileAction.this);
  }

  @Override
  public ActionResult execute(ActionExecutionContext actionExecutionContext)
      throws ActionExecutionException, InterruptedException {
    NestedSet<Artifact> reducedClasspath;
    Spawn spawn;
    try {
      if (classpathMode == JavaClasspathMode.BAZEL
          || classpathMode == JavaClasspathMode.BAZEL_NO_FALLBACK) {
        JavaCompileActionContext context =
            actionExecutionContext.getContext(JavaCompileActionContext.class);
        try {
          reducedClasspath = getReducedClasspath(actionExecutionContext, context);
        } catch (IOException e) {
          throw createActionExecutionException(e, Code.REDUCED_CLASSPATH_FAILURE);
        }
        spawn = getReducedSpawn(actionExecutionContext, reducedClasspath, /* fallback= */ false);
      } else {
        reducedClasspath = null;
        spawn = getFullSpawn(actionExecutionContext);
      }
    } catch (CommandLineExpansionException e) {
      throw createActionExecutionException(e, Code.COMMAND_LINE_EXPANSION_FAILURE);
    }

    ImmutableList<SpawnResult> primaryResults;
    try {
      primaryResults =
          actionExecutionContext
              .getContext(SpawnStrategyResolver.class)
              .exec(spawn, actionExecutionContext);
    } catch (ExecException e) {
      throw ActionExecutionException.fromExecException(e, this);
    }

    if (reducedClasspath == null) {
      if (outputDepsProto != null) {
        JavaCompileActionContext javaContext =
            actionExecutionContext.getContext(JavaCompileActionContext.class);
        if (javaContext != null
            && (insertDependencies
                || (cacheRawJdeps
                    && primaryResults.getFirst().getInMemoryOutput(outputDepsProto) != null))) {
          try {
            Deps.Dependencies executorJdeps =
                readExecutorJdeps(
                    primaryResults.getFirst(), outputDepsProto, actionExecutionContext);
            javaContext.insertDependencies(outputDepsProto, executorJdeps);
          } catch (IOException e) {
            // Left empty. If we cannot read the .jdeps file now, we will read it later or throw an
            // appropriate error then.
          }
        }
      }
      return ActionResult.create(primaryResults);
    }

    Deps.Dependencies dependencies =
        readExecutorJdepsOrThrow(primaryResults, actionExecutionContext);
    if (classpathMode != JavaClasspathMode.BAZEL
        || !dependencies.getRequiresReducedClasspathFallback()) {
      JavaCompileActionContext javaContext =
          actionExecutionContext.getContext(JavaCompileActionContext.class);
      if (javaContext != null && (insertDependencies || cacheRawJdeps)) {
        javaContext.insertDependencies(outputDepsProto, dependencies);
      }
      return ActionResult.create(primaryResults);
    }

    // Fall back to running with the full classpath. This requires first deleting potential
    // artifacts generated by the reduced action and clearing the metadata caches.
    try {
      deleteOutputs(
          actionExecutionContext.getExecRoot(),
          actionExecutionContext.getPathResolver(),
          /* bulkDeleter= */ null,
          /* cleanupArchivedArtifacts= */ configuration
              .getOptions()
              .get(CoreOptions.class)
              .getArchivedArtifactsMnemonicsFilter()
              .test(getMnemonic()));
    } catch (IOException e) {
      throw wrapIOException(e, "Failed to delete reduced action outputs");
    }

    actionExecutionContext.getOutputMetadataStore().resetOutputs(getOutputs());

    try {
      actionExecutionContext.getFileOutErr().clearOut();
      actionExecutionContext.getFileOutErr().clearErr();
    } catch (IOException e) {
      throw wrapIOException(e, "Failed to clean reduced action stdout/stderr");
    }

    try {
      spawn = getReducedSpawn(actionExecutionContext, reducedClasspath, /* fallback= */ true);
    } catch (CommandLineExpansionException e) {
      Code detailedCode = Code.COMMAND_LINE_EXPANSION_FAILURE;
      throw createActionExecutionException(e, detailedCode);
    }

    ImmutableList<SpawnResult> fallbackResults;
    try {
      fallbackResults =
          actionExecutionContext
              .getContext(SpawnStrategyResolver.class)
              .exec(spawn, actionExecutionContext);
    } catch (ExecException e) {
      throw ActionExecutionException.fromExecException(e, this);
    }

    JavaCompileActionContext javaContext =
        actionExecutionContext.getContext(JavaCompileActionContext.class);
    if (javaContext != null
        && (insertDependencies
            || (cacheRawJdeps
                && fallbackResults.getFirst().getInMemoryOutput(outputDepsProto) != null))) {
      javaContext.insertDependencies(
          outputDepsProto, readExecutorJdepsOrThrow(fallbackResults, actionExecutionContext));
    }
    return ActionResult.create(
        ImmutableList.copyOf(Iterables.concat(primaryResults, fallbackResults)));
  }

  @Override
  protected String getRawProgressMessage() {
    return progressMessage.toString();
  }

  abstract static class ProgressMessage extends OnDemandString {

    private final Artifact output;
    private final int sourceFiles;
    private final int sourceJars;
    private final NestedSet<String> processorClasses;

    ProgressMessage(
        Artifact output,
        ImmutableSet<Artifact> sourceFiles,
        ImmutableList<Artifact> sourceJars,
        JavaPluginData plugins) {
      this.output = output;
      this.sourceFiles = sourceFiles.size();
      this.sourceJars = sourceJars.size();
      this.processorClasses = plugins.processorClasses();
    }

    abstract String prefix();

    @Override
    public String toString() {
      StringBuilder sb = new StringBuilder(prefix());
      sb.append(' ');
      sb.append(output.prettyPrint());
      sb.append(" (");
      boolean first = true;
      first = appendCount(sb, first, sourceFiles, "source file");
      appendCount(sb, first, sourceJars, "source jar");
      sb.append(")");
      appendProcessorNames(sb, processorClasses);
      return sb.toString();
    }

    private static void appendProcessorNames(StringBuilder sb, NestedSet<String> processorClasses) {
      if (processorClasses.isEmpty()) {
        return;
      }
      List<String> shortNames = new ArrayList<>();
      for (String name : processorClasses.toList()) {
        // Annotation processor names are qualified class names. Omit the package part for the
        // progress message, e.g. `com.google.Foo` -> `Foo`.
        int idx = name.lastIndexOf('.');
        String shortName = idx != -1 ? name.substring(idx + 1) : name;
        shortNames.add(shortName);
      }
      sb.append(" and running annotation processors (");
      Joiner.on(", ").appendTo(sb, shortNames);
      sb.append(")");
    }

    /**
     * Append an input count to the progress message, e.g. "2 source jars". If an input count has
     * already been appended, prefix with ", ".
     */
    private static boolean appendCount(StringBuilder sb, boolean first, int count, String name) {
      if (count > 0) {
        if (!first) {
          sb.append(", ");
        } else {
          first = false;
        }
        sb.append(count).append(' ').append(name);
        if (count > 1) {
          sb.append('s');
        }
      }
      return first;
    }
  }

  @Override
  public ExtraActionInfo.Builder getExtraActionInfo(ActionKeyContext actionKeyContext)
      throws CommandLineExpansionException, InterruptedException {
    ExtraActionInfo.Builder builder = super.getExtraActionInfo(actionKeyContext);
    CommandLines.Builder commandLinesBuilder = CommandLines.builder().addCommandLine(flagLine);
    if (!transitiveInputs.isEmpty() || classpathMode != JavaClasspathMode.OFF) {
      commandLinesBuilder.addCommandLine(getFullClasspathLine());
    }
    for (CommandLine extraCommandLine : extraCommandLineArgs) {
      commandLinesBuilder.addCommandLine(extraCommandLine);
    }
    CommandLines commandLinesWithoutExecutable = commandLinesBuilder.build();
    ImmutableList<String> arguments = commandLinesWithoutExecutable.allArguments();
    if (mnemonic.equals("Javac")) {
      populateExtraActionInfo(builder, arguments);
    }
    return builder;
  }

  private void populateExtraActionInfo(
      ExtraActionInfo.Builder builder, ImmutableList<String> arguments) {
    JavaCompileInfo.Builder info =
        JavaCompileInfo.newBuilder()
            .setOutputjar(getPrimaryOutput().getExecPathString())
            .addAllArgument(arguments);
    PeekingIterator<String> it = Iterators.peekingIterator(arguments.iterator());
    while (it.hasNext()) {
      switch (it.next()) {
        case "--system" -> {
          if (it.hasNext()) {
            info.setSystem(it.next());
          }
        }
        case "--javacopts" -> {
          while (it.hasNext()) {
            String opt = it.next();
            if (opt.equals("--")) {
              break;
            }
            info.addJavacOpt(opt);
          }
        }
        case "--sources" -> collectFlagValues(it, info::addSourceFile);
        case "--classpath" -> collectFlagValues(it, info::addClasspath);
        case "--bootclasspath" -> collectFlagValues(it, info::addBootclasspath);
        case "--source_jars" -> collectFlagValues(it, info::addSourcepath);
        case "--processors" -> collectFlagValues(it, info::addProcessor);
        case "--processorpath" -> collectFlagValues(it, info::addProcessorpath);
        default -> {}
      }
    }
    builder.setExtension(JavaCompileInfo.javaCompileInfo, info.build());
  }

  private static void collectFlagValues(PeekingIterator<String> it, Consumer<String> consumer) {
    while (it.hasNext() && !it.peek().startsWith("--")) {
      consumer.accept(it.next());
    }
  }

  private final class JavaSpawn extends BaseSpawn {
    private final SpawnInputs inputs;
    private final Artifact onlyMandatoryOutput;
    private final PathMapper pathMapper;

    JavaSpawn(
        CommandLines.ExpandedCommandLines expandedCommandLines,
        Map<String, String> environment,
        Map<String, String> executionInfo,
        NestedSet<Artifact> inputs,
        @Nullable Artifact onlyMandatoryOutput,
        PathMapper pathMapper) {
      super(
          expandedCommandLines.arguments(),
          environment,
          executionInfo,
          JavaCompileAction.this,
          LOCAL_RESOURCES);
      this.onlyMandatoryOutput = onlyMandatoryOutput;
      this.inputs = SpawnInputs.of(inputs, expandedCommandLines.getParamFiles());
      this.pathMapper = pathMapper;
    }

    @Override
    public SpawnInputs getInputFiles() {
      return inputs;
    }

    @Override
    public boolean isMandatoryOutput(ActionInput output) {
      return onlyMandatoryOutput == null || onlyMandatoryOutput.equals(output);
    }

    @Override
    public PathMapper getPathMapper() {
      return pathMapper;
    }
  }

  @VisibleForTesting
  public CommandLines getCommandLines() {
    CommandLines.Builder builder =
        CommandLines.builder()
            .addCommandLine(executableLine)
            .addCommandLine(flagLine, PARAM_FILE_INFO);
    if (!transitiveInputs.isEmpty() || classpathMode != JavaClasspathMode.OFF) {
      builder.addCommandLine(getFullClasspathLine(), PARAM_FILE_INFO);
    }
    for (CommandLine extraCommandLine : extraCommandLineArgs) {
      builder.addCommandLine(extraCommandLine, PARAM_FILE_INFO);
    }
    return builder.build();
  }

  private CommandLine getFullClasspathLine() {
    CustomCommandLine.Builder classpathLine =
        CustomCommandLine.builder().addExecPaths("--classpath", transitiveInputs);
    if (classpathMode == JavaClasspathMode.JAVABUILDER) {
      classpathLine.add("--reduce_classpath_mode", "JAVABUILDER_REDUCED");
      if (!dependencyArtifacts.isEmpty()) {
        classpathLine.addExecPaths("--deps_artifacts", dependencyArtifacts);
      }
    }
    return classpathLine.build();
  }

  @Override
  public Sequence<String> getStarlarkArgv() throws EvalException, InterruptedException {
    try {
      return StarlarkList.immutableCopyOf(getArguments());
    } catch (CommandLineExpansionException ex) {
      throw new EvalException(ex);
    }
  }

  /** Returns the out-of-band execution data for this action. */
  @Override
  public ImmutableMap<String, String> getExecutionInfo() {
    if (outputDepsProto == null
        || !configuration.getFragment(JavaConfiguration.class).inmemoryJdepsFiles()) {
      return mergeMaps(super.getExecutionInfo(), executionInfo);
    }
    return mergeMaps(
        super.getExecutionInfo(),
        executionInfo,
        ExecutionRequirements.REMOTE_EXECUTION_INLINE_OUTPUTS,
        outputDepsProto.getExecPathString());
  }

  @Override
  public ImmutableList<String> getArguments()
      throws CommandLineExpansionException, InterruptedException {
    return ImmutableList.copyOf(getCommandLines().allArguments());
  }

  @Override
  public Sequence<CommandLineArgsApi> getStarlarkArgs() {
    ImmutableList.Builder<CommandLineArgsApi> result = ImmutableList.builder();
    ImmutableSet<Artifact> directoryInputs =
        getInputs().toList().stream().filter(Artifact::isDirectory).collect(toImmutableSet());
    for (CommandLineAndParamFileInfo commandLine : getCommandLines().unpack()) {
      result.add(Args.forRegisteredAction(commandLine, directoryInputs));
    }
    return StarlarkList.immutableCopyOf(result.build());
  }

  @Override
  @VisibleForTesting
  public ImmutableMap<String, String> getIncompleteEnvironmentForTesting() {
    return getEnvironment().getFixedEnv();
  }

  @Nullable
  @Override
  public NestedSet<Artifact> getPossibleInputsForTesting() {
    return null;
  }

  @Override
  public boolean mayModifySpawnOutputsAfterExecution() {
    // Fallback to the full classpath with --experimental_java_classpath=bazel deletes reduced
    // action outputs and re-executes the spawn.
    return classpathMode == JavaClasspathMode.BAZEL;
  }

  static Deps.Dependencies readExecutorJdeps(
      SpawnResult spawnResult,
      Artifact outputDepsProto,
      ActionExecutionContext actionExecutionContext)
      throws IOException {
    ByteString inMemoryOutput = spawnResult.getInMemoryOutput(outputDepsProto);
    try (InputStream inputStream =
        inMemoryOutput == null
            ? actionExecutionContext.getInputPath(outputDepsProto).getInputStream()
            : inMemoryOutput.newInput()) {
      return Deps.Dependencies.parseFrom(inputStream, ExtensionRegistry.getEmptyRegistry());
    }
  }

  private Deps.Dependencies readExecutorJdepsOrThrow(
      List<SpawnResult> results, ActionExecutionContext actionExecutionContext)
      throws ActionExecutionException {
    SpawnResult result = results.getFirst();
    try {
      return readExecutorJdeps(result, outputDepsProto, actionExecutionContext);
    } catch (IOException e) {
      throw ActionExecutionException.fromExecException(
          new EnvironmentalExecException(
              e, createFailureDetail(".jdeps read IOException", Code.JDEPS_READ_IO_EXCEPTION)),
          this);
    }
  }

  private ActionExecutionException createActionExecutionException(Exception e, Code detailedCode) {
    DetailedExitCode detailedExitCode =
        DetailedExitCode.of(createFailureDetail(Strings.nullToEmpty(e.getMessage()), detailedCode));
    return new ActionExecutionException(e, this, /* catastrophe= */ false, detailedExitCode);
  }

  private static FailureDetail createFailureDetail(String message, Code detailedCode) {
    return FailureDetail.newBuilder()
        .setMessage(message)
        .setJavaCompile(JavaCompile.newBuilder().setCode(detailedCode))
        .build();
  }
}
