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

package com.google.devtools.build.lib.analysis.config;

import static com.google.devtools.build.lib.analysis.constraints.ConstraintConstants.getOsFromConstraintsOrHost;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Joiner;
import com.google.common.cache.CacheBuilder;
import com.google.common.cache.CacheLoader;
import com.google.common.cache.LoadingCache;
import com.google.common.collect.ImmutableCollection;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Interner;
import com.google.devtools.build.lib.actions.ActionEnvironment;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.BuildConfigurationEvent;
import com.google.devtools.build.lib.actions.CommandLineLimits;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions.IncludeConfigFragmentsEnum;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.test.TestConfiguration.TestOptions;
import com.google.devtools.build.lib.buildeventstream.BuildEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId;
import com.google.devtools.build.lib.buildeventstream.NullConfiguration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.packages.BuiltinRestriction;
import com.google.devtools.build.lib.packages.BuiltinRestriction.Allowlist;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.lib.starlarkbuildapi.BuildConfigurationApi;
import com.google.devtools.build.lib.util.EnvVar;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.util.RegexFilter;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.common.options.TriState;
import java.io.PrintStream;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import javax.annotation.Nullable;
import net.starlark.java.annot.StarlarkAnnotations;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.StarlarkSet;
import net.starlark.java.eval.StarlarkThread;

/**
 * Represents a collection of context information which may affect a build (for example: the target
 * platform for compilation, or whether or not debug tables are required). In fact, all
 * "environmental" information (e.g. from the tool's command-line, as opposed to the BUILD file)
 * that can affect the output of any build tool should be explicitly represented in the {@code
 * BuildConfigurationValue} instance.
 *
 * <p>A single build may require building tools to run on a variety of platforms: when compiling a
 * server application for production, we must build the build tools (like compilers) to run on the
 * execution platform, but cross-compile the application for the production environment.
 *
 * <p>There is always at least one {@code BuildConfigurationValue} instance in any build: the one
 * representing the target platform. Additional instances may be created, in a cross-compilation
 * build, for example.
 *
 * <p>Instances of {@code BuildConfigurationValue} are canonical:
 *
 * <pre>{@code c1.equals(c2) <=> c1==c2.}</pre>
 */
@AutoCodec
public class BuildConfigurationValue
    implements BuildConfigurationApi, SkyValue, BuildConfigurationInfo {

  private static final Interner<ImmutableSortedMap<Class<? extends Fragment>, Fragment>>
      fragmentsInterner = BlazeInterners.newWeakInterner();

  /** Global state necessary to build a BuildConfiguration. */
  public interface GlobalStateProvider {
    /**
     * Computes the default shell environment for actions that execute on {@code executionOs} from
     * the command line options.
     */
    ActionEnvironment getActionEnvironment(BuildOptions options, OS executionOs);

    FragmentRegistry getFragmentRegistry();

    ImmutableSet<String> getReservedActionMnemonics();
  }

  private final OutputDirectories outputDirectories;

  private final ImmutableSortedMap<Class<? extends Fragment>, Fragment> fragments;

  private final ImmutableMap<String, Class<? extends Fragment>> starlarkVisibleFragments;
  private final ImmutableSet<String> reservedActionMnemonics;
  private final CommandLineLimits commandLineLimits;

  /**
   * The global "make variables" such as "$(TARGET_CPU)"; these get applied to all rules analyzed in
   * this configuration.
   */
  private final ImmutableMap<String, String> globalMakeEnv;

  /** The default action environment for each execution OS. */
  private final ImmutableMap<OS, ActionEnvironment> actionEnvironments;

  /** The default action environment for actions that execute on the host OS. */
  private final ActionEnvironment actionEnv;

  private final ActionEnvironment testEnv;

  private final BuildOptions buildOptions;
  private final CoreOptions options;

  /** Details of this configuration's Starlark build settings, such as their scopes. */
  private final StarlarkBuildSettingsDetailsValue starlarkFlagDetails;

  /** The cpu value based on the platform the configuration is built for. */
  private final String platformCpu;

  /**
   * If non-empty, this is appended to output directories as ST-[transitionDirectoryNameFragment].
   * The value is a hash of BuildOptions that have been affected by a Starlark transition.
   *
   * <p>See b/203470434 or #14023 for more information and planned behavior changes.
   */
  private final String mnemonic;

  /**
   * Whether {@link #mnemonic} depends on the baseline options rather than being a pure function of
   * {@link #buildOptions}.
   */
  private final boolean mnemonicDependsOnBaseline;

  private final ImmutableMap<String, String> commandLineBuildVariables;

  /** Data for introspecting the options used by this configuration. */
  private final BuildOptionDetails buildOptionDetails;

  private final FeatureSet defaultFeatures;

  @Nullable // lazily initialized
  private transient volatile BuildConfigurationEvent buildEvent;

  @Nullable // lazily initialized
  private transient volatile BuildEventId buildEventId;

  /**
   * Validates the options for this BuildConfigurationValue. Issues warnings for the use of
   * deprecated options, and warnings or errors for any option settings that conflict.
   */
  public void reportInvalidOptions(EventHandler reporter) {
    // Validate that --cpu has an allowed value. Since there is no CoreConfiguration, handle this
    // directly instead of using reportInvalidOptions.
    // TODO: blaze-configurability-team - Remove this when --cpu is fully deprecated.
    CoreOptions coreOptions = getOptions().get(CoreOptions.class);
    if (!coreOptions.getAllowedCpuValues().isEmpty()) {
      if (!coreOptions.getAllowedCpuValues().contains(coreOptions.getCpu())) {
        reporter.handle(
            Event.error(
                String.format(
                    "Invalid --cpu value \"%s\": allowed values are %s.",
                    coreOptions.getCpu(),
                    Joiner.on(", ").join(coreOptions.getAllowedCpuValues()))));
      }
    }
    if (coreOptions.getTrimConfiguredTargets()
        && coreOptions.getIncludeRequiredConfigFragmentsProvider()
            != IncludeConfigFragmentsEnum.TRANSITIVE
        && coreOptions.getIncludeRequiredConfigFragmentsProvider()
            != IncludeConfigFragmentsEnum.TRANSITIVE_STARLARK_ONLY) {
      reporter.handle(
          Event.error(
              "--trim_configured_targets requires"
                  + " --include_config_fragments_provider=transitive or"
                  + " --include_config_fragments_provider=transitive_starlark_only"));
    }

    for (Fragment fragment : fragments.values()) {
      fragment.reportInvalidOptions(reporter, this.buildOptions);
    }
  }

  /**
   * Compute the test environment, which, at configuration level, is a pair consisting of the
   * statically set environment variables with their values and the set of environment variables to
   * be inherited from the client environment.
   */
  private ActionEnvironment setupTestEnvironment() {
    if (!buildOptions.contains(TestOptions.class)) {
      // TestOptions have been trimmed.
      return ActionEnvironment.EMPTY;
    }
    // Order doesn't matter here as ActionEnvironment sorts by key.
    Map<String, String> testEnv = new HashMap<>();
    // Variables that are unset via --test_env==NAME are not only removed from the --test_env
    // layer, but also from the default test environment set up by Bazel (e.g. HOME).
    Set<String> unsetTestEnv = new HashSet<>();
    for (EnvVar envVar : buildOptions.get(TestOptions.class).getTestEnvironment()) {
      switch (envVar) {
        case EnvVar.Set(String name, String value) -> {
          testEnv.put(name, value);
          unsetTestEnv.remove(name);
        }
        case EnvVar.Inherit(String name) -> {
          testEnv.put(name, null);
          unsetTestEnv.remove(name);
        }
        case EnvVar.Unset(String name) -> {
          testEnv.remove(name);
          unsetTestEnv.add(name);
        }
      }
    }
    return ActionEnvironment.split(testEnv, unsetTestEnv);
  }

  // Only BuildConfigurationFunction should instantiate this.
  public static BuildConfigurationValue create(
      BuildOptions buildOptions,
      @Nullable BuildOptions baselineOptions,
      String platformCpu,
      StarlarkBuildSettingsDetailsValue starlarkFlagDetails,
      // Arguments below this are server-global.
      BlazeDirectories directories,
      GlobalStateProvider globalProvider,
      FragmentFactory fragmentFactory)
      throws InvalidConfigurationException {

    FragmentClassSet fragmentClasses =
        buildOptions.hasNoConfig()
            ? FragmentClassSet.of(ImmutableSet.of())
            : globalProvider.getFragmentRegistry().getAllFragments();
    ImmutableSortedMap<Class<? extends Fragment>, Fragment> fragments =
        getConfigurationFragments(buildOptions, fragmentClasses, fragmentFactory);

    OutputPathMnemonicComputer.Result mnemonic =
        OutputPathMnemonicComputer.computeMnemonic(buildOptions, baselineOptions);

    return new BuildConfigurationValue(
        buildOptions,
        mnemonic.mnemonic(),
        mnemonic.dependsOnBaseline(),
        platformCpu,
        starlarkFlagDetails,
        directories,
        fragments,
        globalProvider.getReservedActionMnemonics(),
        computeActionEnvironments(buildOptions, globalProvider));
  }

  // TODO(blaze-configurability-team): Ideally tests use the above create; however,
  //   ConfigurationTestCase most just checks equality constraints and this wants to directly
  //   fiddle with the mnemonic (and supplying a baselineOptions would be somewhat heavy).
  @VisibleForTesting
  public static BuildConfigurationValue createForTesting(
      BuildOptions buildOptions,
      String mnemonic,
      // Arguments below this are server-global.
      BlazeDirectories directories,
      GlobalStateProvider globalProvider,
      FragmentFactory fragmentFactory)
      throws InvalidConfigurationException {

    FragmentClassSet fragmentClasses =
        buildOptions.hasNoConfig()
            ? FragmentClassSet.of(ImmutableSet.of())
            : globalProvider.getFragmentRegistry().getAllFragments();
    ImmutableSortedMap<Class<? extends Fragment>, Fragment> fragments =
        getConfigurationFragments(buildOptions, fragmentClasses, fragmentFactory);

    return new BuildConfigurationValue(
        buildOptions,
        mnemonic,
        // The mnemonic passed to createForTesting is taken at face value.
        /* mnemonicDependsOnBaseline= */ false,
        "",
        StarlarkBuildSettingsDetailsValue.EMPTY,
        directories,
        fragments,
        globalProvider.getReservedActionMnemonics(),
        computeActionEnvironments(buildOptions, globalProvider));
  }

  private static ImmutableMap<OS, ActionEnvironment> computeActionEnvironments(
      BuildOptions buildOptions, GlobalStateProvider globalProvider) {
    ImmutableMap.Builder<OS, ActionEnvironment> result = ImmutableMap.builder();
    for (OS os : OS.values()) {
      result.put(os, globalProvider.getActionEnvironment(buildOptions, os));
    }
    return result.buildOrThrow();
  }

  private static ImmutableSortedMap<Class<? extends Fragment>, Fragment> getConfigurationFragments(
      BuildOptions buildOptions, FragmentClassSet fragmentClasses, FragmentFactory fragmentFactory)
      throws InvalidConfigurationException {
    ImmutableSortedMap.Builder<Class<? extends Fragment>, Fragment> fragments =
        ImmutableSortedMap.orderedBy(FragmentClassSet.LEXICAL_FRAGMENT_SORTER);
    for (Class<? extends Fragment> fragmentClass : fragmentClasses) {
      Fragment fragment = fragmentFactory.createFragment(buildOptions, fragmentClass);
      if (fragment != null) {
        fragments.put(fragmentClass, fragment);
      }
    }
    return fragments.buildOrThrow();
  }

  // Package-visible for serialization purposes.
  BuildConfigurationValue(
      BuildOptions buildOptions,
      String mnemonic,
      boolean mnemonicDependsOnBaseline,
      String platformCpu,
      StarlarkBuildSettingsDetailsValue starlarkFlagDetails,
      // Arguments below this are either server-global and constant or completely dependent values.
      BlazeDirectories directories,
      ImmutableMap<Class<? extends Fragment>, Fragment> fragments,
      ImmutableSet<String> reservedActionMnemonics,
      ImmutableMap<OS, ActionEnvironment> actionEnvironments) {
    this.fragments =
        fragmentsInterner.intern(
            ImmutableSortedMap.copyOf(fragments, FragmentClassSet.LEXICAL_FRAGMENT_SORTER));
    this.starlarkVisibleFragments = buildIndexOfStarlarkVisibleFragments();
    this.buildOptions = buildOptions;
    this.starlarkFlagDetails = starlarkFlagDetails;
    this.mnemonic = mnemonic;
    this.mnemonicDependsOnBaseline = mnemonicDependsOnBaseline;
    this.options = buildOptions.get(CoreOptions.class);
    this.outputDirectories = new OutputDirectories(directories, options, mnemonic);

    // We can't use an ImmutableMap.Builder here; we need the ability to add entries with keys that
    // are already in the map so that the same define can be specified on the command line twice,
    // and ImmutableMap.Builder does not support that.
    commandLineBuildVariables =
        ImmutableMap.copyOf(options.getNormalizedCommandLineBuildVariables());

    this.actionEnvironments = actionEnvironments;
    this.actionEnv = actionEnvironments.get(OS.getCurrent());
    this.testEnv = setupTestEnvironment();
    this.buildOptionDetails =
        BuildOptionDetails.forOptions(
            buildOptions.getNativeOptions(), buildOptions.getStarlarkOptions());

    this.platformCpu = platformCpu;

    // These should be documented in the build encyclopedia.
    // TODO(configurability-team): Deprecate TARGET_CPU in favor of platforms.
    globalMakeEnv =
        ImmutableMap.of(
            "TARGET_CPU",
            options.getIncompatibleTargetCpuFromPlatform() ? platformCpu : options.getCpu(),
            "COMPILATION_MODE",
            options.getCompilationMode().toString(),
            "BINDIR",
            getBinDirectory().getExecPathString(),
            "GENDIR",
            getGenfilesDirectory().getExecPathString());

    this.reservedActionMnemonics = reservedActionMnemonics;
    this.commandLineLimits = new CommandLineLimits(options.getMinParamFileSize());
    this.defaultFeatures = FeatureSet.parse(options.getDefaultFeatures());
  }

  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    if (!(other instanceof BuildConfigurationValue otherVal)) {
      return false;
    }
    // Only considering arguments that are non-dependent and non-server-global, plus the Starlark
    // flag details. hashCode skips the latter since hashing them is expensive.
    return this.buildOptions.equals(otherVal.buildOptions)
        && this.mnemonic.equals(otherVal.mnemonic)
        && Objects.equals(this.platformCpu, otherVal.platformCpu)
        && this.starlarkFlagDetails.equals(otherVal.starlarkFlagDetails);
  }

  /** Returns the details of this configuration's Starlark build settings. */
  public StarlarkBuildSettingsDetailsValue starlarkFlagDetails() {
    return starlarkFlagDetails;
  }

  @Override
  public int hashCode() {
    return Objects.hash(buildOptions, mnemonic, platformCpu);
  }

  private ImmutableMap<String, Class<? extends Fragment>> buildIndexOfStarlarkVisibleFragments() {
    ImmutableMap.Builder<String, Class<? extends Fragment>> builder = ImmutableMap.builder();

    for (Class<? extends Fragment> fragmentClass : fragments.keySet()) {
      StarlarkBuiltin module = StarlarkAnnotations.getStarlarkBuiltin(fragmentClass);
      if (module != null) {
        builder.put(module.name(), fragmentClass);
      }
    }
    return builder.buildOrThrow();
  }

  /**
   * Returns the {@link BuildConfigurationKey} for this configuration.
   *
   * <p>Note that this method does not apply a platform mapping. It is assumed that this
   * configuration was created with a platform mapping and thus its key does not need to be mapped
   * again.
   */
  public BuildConfigurationKey getKey() {
    return BuildConfigurationKey.create(buildOptions);
  }

  /** Retrieves the {@link BuildOptionDetails} containing data on this configuration's options. */
  public BuildOptionDetails getBuildOptionDetails() {
    return buildOptionDetails;
  }

  /** Returns the output directory for this build configuration. */
  public ArtifactRoot getOutputDirectory() {
    return outputDirectories.getOutputDirectory();
  }

  /**
   * @deprecated Use {@link #getBinDirectory} instead.
   */
  @Override
  @Deprecated
  public ArtifactRoot getBinDir() {
    return outputDirectories.getBinDirectory();
  }

  /**
   * Returns the bin directory for this build configuration.
   *
   * @deprecated Use {@code RuleContext#getBinDirectory} instead whenever possible.
   */
  @Deprecated
  public ArtifactRoot getBinDirectory() {
    return outputDirectories.getBinDirectory();
  }

  /**
   * Returns a relative path to the bin directory at execution time.
   *
   * @deprecated Use {@code RuleContext#getBinFragment} instead whenever possible.
   */
  @Deprecated
  public PathFragment getBinFragment() {
    return outputDirectories.getBinDirectory().getExecPath();
  }

  /**
   * @deprecated Use {@link #getGenfilesDirectory} instead.
   */
  @Override
  @Deprecated
  public ArtifactRoot getGenfilesDir() {
    return outputDirectories.getGenfilesDirectory();
  }

  /**
   * Returns the genfiles directory for this build configuration.
   *
   * @deprecated Use {@code RuleContext#getGenfilesDirectory} instead whenever possible.
   */
  @Deprecated
  public ArtifactRoot getGenfilesDirectory() {
    return outputDirectories.getGenfilesDirectory();
  }

  public boolean hasSeparateGenfilesDirectory() {
    return !outputDirectories.mergeGenfilesDirectory();
  }

  @Override
  public boolean hasSeparateGenfilesDirectoryForStarlark(StarlarkThread thread)
      throws EvalException {
    BuiltinRestriction.failIfCalledOutsideDefaultAllowlist(thread);
    return hasSeparateGenfilesDirectory();
  }

  /**
   * Returns the testlogs directory for this build configuration.
   *
   * <p>Use {@code RuleContext#getTestLogsDirectory} instead whenever possible.
   */
  public ArtifactRoot getTestLogsDirectory() {
    return outputDirectories.getTestLogsDirectory();
  }

  /**
   * Returns a relative path to the genfiles directory at execution time.
   *
   * @deprecated Use {@code RuleContext#getGenfilesFragment} instead whenever possible.
   */
  @Deprecated
  public PathFragment getGenfilesFragment() {
    return outputDirectories.getGenfilesFragment();
  }

  /**
   * Returns the path separator for the host platform. This is basically the same as {@link
   * java.io.File#pathSeparator}, except that that returns the value for this JVM, which may or may
   * not match the host platform. You should only use this when invoking tools that are known to use
   * the native path separator, i.e., the path separator for the machine that they run on.
   */
  @Override
  public String getHostPathSeparator() {
    return outputDirectories.getHostPathSeparator();
  }

  @Override
  public String getMnemonic() {
    return outputDirectories.getMnemonic();
  }

  /**
   * Returns whether {@link #getMnemonic} depends on the baseline options used to construct this
   * configuration, as opposed to being a pure function of {@link #getOptions}.
   *
   * <p>When false, two configurations with equal {@link BuildOptions} (built by the same Blaze
   * release) are guaranteed to have equal mnemonics and thus equal output directories, so {@link
   * BuildConfigurationKey} suffices to identify the output directory. When true, the mnemonic
   * contains a segment (such as the starlark transition hash, {@code ST-<hash>}) whose presence or
   * value varies with the baseline, and callers that need to distinguish output directories must
   * additionally incorporate {@link #getMnemonic}.
   */
  public boolean mnemonicDependsOnBaseline() {
    return mnemonicDependsOnBaseline;
  }

  /** Returns whether to use automatic exec groups. */
  public boolean useAutoExecGroups() {
    return options.getUseAutoExecGroups();
  }

  /**
   * Returns the name of the base output directory under which actions in this configuration write
   * their outputs.
   *
   * <p>This is the same as {@link #getMnemonic}.
   */
  public String getOutputDirectoryName() {
    return outputDirectories.getOutputDirName();
  }

  @Override
  public String toString() {
    return checksum();
  }

  @Override
  public void debugPrint(PrintStream out) {
    out.printf("  %s\n", this.options);
  }

  /**
   * Returns the default environment for actions that execute on the host OS.
   *
   * <p>Prefer {@link #getActionEnvironment(PlatformInfo)} when the action's execution platform is
   * known.
   */
  public ActionEnvironment getHostActionEnvironment() {
    return actionEnv;
  }

  /**
   * Returns the default environment for actions that execute on {@code executionPlatform}.
   *
   * <p>Falls back to the host OS's environment if the platform is null or has no OS constraint.
   */
  public ActionEnvironment getActionEnvironment(@Nullable PlatformInfo executionPlatform) {
    return actionEnvironments.get(getOsFromConstraintsOrHost(executionPlatform));
  }

  /**
   * @deprecated Always returns false; the sibling repository layout no longer exists.
   */
  @Deprecated
  @Override
  public boolean isSiblingRepositoryLayoutForStarlark(StarlarkThread thread) throws EvalException {
    BuiltinRestriction.failIfCalledOutsideDefaultAllowlist(thread);
    return false;
  }

  /**
   * Return the "fixed" part of the actions' environment variables.
   *
   * <p>An action's full set of environment variables consist of a "fixed" part and of a "variable"
   * part. The "fixed" variables are independent of the Bazel client's own environment, and are
   * returned by this function. The "variable" ones are inherited from the Bazel client's own
   * environment, and are accessible via {@link #getActionEnvironment}.
   *
   * <p>Since values of the "fixed" variables are already known at analysis phase, it is returned
   * here as a map.
   */
  @Override
  public ImmutableMap<String, String> getLocalShellEnvironment() {
    return actionEnv.getFixedEnv();
  }

  /**
   * Returns a regex-based instrumentation filter instance that used to match label names to
   * identify targets to be instrumented in the coverage mode.
   */
  public RegexFilter getInstrumentationFilter() {
    return options.getInstrumentationFilter();
  }

  /**
   * Returns a boolean of whether to include targets created by *_test rules in the set of targets
   * matched by --instrumentation_filter. If this is false, all test targets are excluded from
   * instrumentation.
   */
  public boolean shouldInstrumentTestTargets() {
    return options.getInstrumentTestTargets();
  }

  /** Returns a boolean of whether to collect code coverage for generated files or not. */
  public boolean shouldCollectCodeCoverageForGeneratedFiles() {
    return options.getCollectCodeCoverageForGeneratedFiles();
  }

  /**
   * Returns a new, unordered mapping of names to values of "Make" variables defined by this
   * configuration.
   *
   * <p>This does *not* include package-defined overrides (e.g. vardef) and so should not be used by
   * the build logic. This is used only for the 'info' command.
   *
   * <p>Command-line definitions of make environments override variables defined by {@code
   * Fragment.addGlobalMakeVariables()}.
   */
  public ImmutableMap<String, String> getMakeEnvironment() {
    ImmutableMap.Builder<String, String> makeEnvironment = ImmutableMap.builder();
    makeEnvironment.putAll(globalMakeEnv);
    makeEnvironment.putAll(commandLineBuildVariables);
    return makeEnvironment.buildKeepingLast();
  }

  /**
   * Returns a new, unordered mapping of names that are set through the command lines. (Fragments,
   * in particular the Google C++ support, can set variables through the command line.)
   */
  public ImmutableMap<String, String> getCommandLineBuildVariables() {
    return commandLineBuildVariables;
  }

  /** Returns the global defaults for this configuration for the Make environment. */
  public ImmutableMap<String, String> getGlobalMakeEnvironment() {
    return globalMakeEnv;
  }

  /**
   * Returns the default value for the specified "Make" variable for this configuration. Returns
   * null if no value was found.
   */
  public String getMakeVariableDefault(String var) {
    return globalMakeEnv.get(var);
  }

  /** Returns a configuration fragment instances of the given class. */
  public <T extends Fragment> T getFragment(Class<T> clazz) {
    return clazz.cast(fragments.get(clazz));
  }

  /** Return all the configuration fragments. */
  public ImmutableSortedMap<Class<? extends Fragment>, Fragment> getFragments() {
    return fragments;
  }

  /** Returns true if the requested configuration fragment is present. */
  public <T extends Fragment> boolean hasFragment(Class<T> clazz) {
    return getFragment(clazz) != null;
  }

  public BlazeDirectories getDirectories() {
    return outputDirectories.getDirectories();
  }

  public String platformCpu() {
    return platformCpu;
  }

  /** Returns true if non-functional build stamps are enabled. */
  public boolean stampBinaries() {
    return options.getStampBinaries();
  }

  /**
   * Allowlist for {@link #stampBinariesForStarlark}: a superset of the default allowlist.
   *
   * <p>Note that calling {@link #stampBinariesForStarlark} does not entail a dependency on {@link
   * com.google.devtools.build.lib.skyframe.PrecomputedValue#STAMP_SETTING_MARKER}, so callers must
   * be well-behaved (i.e., they should use the return value only to decide whether to add stamp
   * file inputs, not to diverge other behavior). Consult the owners of b/419546090 prior to adding
   * to this allowlist.
   */
  private static final Allowlist STAMP_BINARIES_ALLOWLIST =
      Allowlist.defaultPlus(
          BuiltinRestriction.mainRepoAllowlistEntry("tools/build_defs/gcl/internal"));

  @Override
  public boolean stampBinariesForStarlark(StarlarkThread thread) throws EvalException {
    BuiltinRestriction.failIfCalledOutsideAllowlist(thread, STAMP_BINARIES_ALLOWLIST);
    return stampBinaries();
  }

  /** Returns true if extended sanity checks should be enabled. */
  public boolean extendedSanityChecks() {
    return options.getExtendedSanityChecks();
  }

  /** Returns true if we are building runfiles manifests for this configuration. */
  public boolean buildRunfileManifests() {
    return options.getBuildRunfileManifests();
  }

  /** Returns true if we are building runfile links for this configuration. */
  public boolean buildRunfileLinks() {
    return options.getBuildRunfileManifests() && options.getBuildRunfileLinks();
  }

  /**
   * Returns true if Runfiles should merge in FilesToBuild from deps when collecting data runfiles.
   */
  public boolean alwaysIncludeFilesToBuildInData() {
    return options.getAlwaysIncludeFilesToBuildInData();
  }

  /**
   * Returns user-specified test environment variables and their values, as set by the --test_env
   * options.
   */
  @Override
  public ImmutableMap<String, String> getTestEnv() {
    return testEnv.getFixedEnv();
  }

  /**
   * Returns user-specified test environment variables and their values, as set by the {@code
   * --test_env} options. It is incomplete in that it is not a superset of the {@link
   * #getActionEnvironment}, but both have to be applied, with this one being applied after the
   * other, such that {@code --test_env} settings can override {@code --action_env} settings.
   */
  // TODO(ulfjack): Just return the merged action and test action environment here?
  public ActionEnvironment getTestActionEnvironment() {
    return testEnv;
  }

  @Override
  public CommandLineLimits getCommandLineLimits() {
    return commandLineLimits;
  }

  @Override
  public CoreOptions.OutputPathsMode getOutputPathsMode() {
    return options.getOutputPathsMode();
  }

  @Override
  public boolean isCodeCoverageEnabled() {
    return options.getCollectCodeCoverage();
  }

  @Override
  public String getShortId() {
    return buildOptions.shortId();
  }

  @Nullable
  public RunUnder getRunUnder() {
    return options.getRunUnder();
  }

  /** Should the {@code --run_under} be configured in the exec configuration? */
  public boolean runUnderExecConfigForTests() {
    return options.getBazelTestExecRunUnder();
  }

  /** Returns true if this is an execution configuration. */
  public boolean isExecConfiguration() {
    return options.getIsExec();
  }

  @Override
  @Nullable
  public Label getPlatformInOutputDirectoryName() {
    PlatformOptions platformOptions = buildOptions.get(PlatformOptions.class);
    if (platformOptions == null || platformOptions.getPlatforms().size() > 1) {
      return null;
    }
    Label platform = platformOptions.computeTargetPlatform();
    return options.usePlatformInOutputDir(platform) ? platform : null;
  }

  @Override
  public boolean isToolConfiguration() {
    return isExecConfiguration();
  }

  public boolean checkVisibility() {
    return options.getCheckVisibility();
  }

  public boolean enforceTransitiveVisibility() {
    return options.getEnforceTransitiveVisibility();
  }

  public boolean verboseVisibilityErrors() {
    return options.getVerboseVisibilityErrors();
  }

  public boolean checkTestonlyForOutputFiles() {
    return options.getCheckTestonlyForOutputFiles();
  }

  public boolean enforceConstraints() {
    return options.getEnforceConstraints();
  }

  public boolean allowAnalysisFailures() {
    return options.getAllowAnalysisFailures();
  }

  public boolean evaluatingForAnalysisTest() {
    return options.getEvaluatingForAnalysisTest();
  }

  public int analysisTestingDepsLimit() {
    return options.getAnalysisTestingDepsLimit();
  }

  public List<Label> getActionListeners() {
    return options.getActionListeners();
  }

  public boolean allowUnresolvedSymlinks() {
    return options.getAllowUnresolvedSymlinks();
  }

  public boolean allowMapDirectory() {
    return options.getAllowMapDirectory();
  }

  /** Returns compilation mode. */
  public CompilationMode getCompilationMode() {
    return options.getCompilationMode();
  }

  @Override
  public String checksum() {
    return buildOptions.checksum();
  }

  /**
   * Returns a user-friendly short configuration identifier.
   *
   * <p>See {@link BuildOptions#shortId()} for details.
   */
  public String shortId() {
    return buildOptions.shortId();
  }

  /** Returns a copy of the build configuration options for this configuration. */
  public BuildOptions cloneOptions() {
    return buildOptions.clone();
  }

  /**
   * Returns the actual options reference used by this configuration.
   *
   * <p><b>Be very careful using this method.</b> Options classes are mutable - no caller should
   * ever call this method if there's any change the reference might be written to. This method only
   * exists because {@link #cloneOptions} can be expensive when applied to every edge in a
   * dependency graph.
   *
   * <p>Do not use this method without careful review with other Bazel developers.
   */
  public BuildOptions getOptions() {
    return buildOptions;
  }

  public String getCpu() {
    return options.getCpu();
  }

  @VisibleForTesting
  public String getHostCpu() {
    return options.getHostCpu();
  }

  /**
   * Describes whether to create runfile symlink trees.
   *
   * <p>May be overridden if an {@link com.google.devtools.build.lib.vfs.OutputService} capable of
   * creating symlink trees is available.
   */
  public enum RunfileSymlinksMode {
    SKIP,
    CREATE
  }

  @VisibleForTesting
  public static RunfileSymlinksMode getRunfileSymlinksMode(CoreOptions options) {
    // TODO(buchgr): Revisit naming and functionality of this flag. See #9248 for details.
    if (options.getEnableRunfiles() == TriState.YES
        || (options.getEnableRunfiles() == TriState.AUTO && OS.getCurrent() != OS.WINDOWS)) {
      return RunfileSymlinksMode.CREATE;
    }
    return RunfileSymlinksMode.SKIP;
  }

  public RunfileSymlinksMode getRunfileSymlinksMode() {
    return getRunfileSymlinksMode(options);
  }

  public static boolean runfilesEnabled(CoreOptions options) {
    return getRunfileSymlinksMode(options) == RunfileSymlinksMode.CREATE;
  }

  public boolean runfilesEnabled() {
    return runfilesEnabled(options);
  }

  @Override
  public boolean runfilesEnabledForStarlark(StarlarkThread thread) throws EvalException {
    BuiltinRestriction.failIfCalledOutsideDefaultAllowlist(thread);
    return runfilesEnabled();
  }

  public boolean remotableSourceManifestActions() {
    return options.getRemotableSourceManifestActions();
  }

  private static record ExecutionInfoInternerKey(
      ImmutableMap<String, String> executionInfo,
      String mnemonic,
      List<ExecutionInfoModifier> executionInfoModifiers) {}

  private static final LoadingCache<ExecutionInfoInternerKey, ImmutableMap<String, String>>
      modifiedExecutionInfoInterner =
          CacheBuilder.newBuilder()
              .weakValues()
              .build(
                  new CacheLoader<ExecutionInfoInternerKey, ImmutableMap<String, String>>() {
                    @Override
                    public ImmutableMap<String, String> load(ExecutionInfoInternerKey key) {
                      Map<String, String> mutableCopy = new HashMap<>(key.executionInfo());
                      ExecutionInfoModifier.apply(
                          key.executionInfoModifiers(), key.mnemonic(), mutableCopy);
                      return ImmutableSortedMap.copyOf(mutableCopy);
                    }
                  });

  /**
   * Returns a modified copy of {@code executionInfo} if any {@code executionInfoModifiers} apply to
   * the given {@code mnemonic}. Otherwise returns {@code executionInfo} unchanged.
   */
  public ImmutableMap<String, String> modifiedExecutionInfo(
      ImmutableMap<String, String> executionInfo, String mnemonic) {
    if (!ExecutionInfoModifier.matches(options.getExecutionInfoModifier(), mnemonic)) {
      return executionInfo;
    }
    if (!ExecutionInfoModifier.wouldChange(
        options.getExecutionInfoModifier(), mnemonic, executionInfo)) {
      return executionInfo;
    }
    try {
      return modifiedExecutionInfoInterner.get(
          new ExecutionInfoInternerKey(
              executionInfo, mnemonic, options.getExecutionInfoModifier()));
    } catch (ExecutionException e) {
      throw new IllegalStateException(e);
    }
  }

  /** Applies {@code executionInfoModifiers} to the given {@code executionInfo}. */
  public void modifyExecutionInfo(Map<String, String> executionInfo, String mnemonic) {
    ExecutionInfoModifier.apply(options.getExecutionInfoModifier(), mnemonic, executionInfo);
  }

  /** Returns the list of default features used for all packages. */
  public FeatureSet getDefaultFeatures() {
    return defaultFeatures;
  }

  @Override
  public StarlarkSet<String> getDisabledFeatures(StarlarkThread thread) throws EvalException {
    BuiltinRestriction.failIfCalledOutsideDefaultAllowlist(thread);
    return StarlarkSet.immutableCopyOf(getDefaultFeatures().off());
  }

  /**
   * Returns the "top-level" environment space, i.e. the set of environments all top-level targets
   * must be compatible with. An empty value implies no restrictions.
   */
  public List<Label> getTargetEnvironments() {
    return options.getTargetEnvironments();
  }

  @Nullable
  public Class<? extends Fragment> getStarlarkFragmentByName(String name) {
    return starlarkVisibleFragments.get(name);
  }

  public ImmutableCollection<String> getStarlarkFragmentNames() {
    return starlarkVisibleFragments.keySet();
  }

  public BuildEventId getEventId() {
    if (buildEventId == null) {
      synchronized (this) {
        if (buildEventId == null) {
          buildEventId = BuildEventIdUtil.configurationId(checksum());
        }
      }
    }
    return buildEventId;
  }

  @Override
  public BuildConfigurationEvent toBuildEvent() {
    if (buildEvent == null) {
      synchronized (this) {
        if (buildEvent == null) {
          buildEvent = createBuildEvent();
        }
      }
    }
    return buildEvent;
  }

  private BuildConfigurationEvent createBuildEvent() {
    String cpu = getCpu();
    if (options.getIncompatibleBepCpuFromPlatform()) {
      cpu = platformCpu;
    }
    BuildEventId eventId = getEventId();
    BuildEventStreamProtos.BuildEvent.Builder builder =
        BuildEventStreamProtos.BuildEvent.newBuilder();
    builder
        .setId(eventId)
        .setConfiguration(
            BuildEventStreamProtos.Configuration.newBuilder()
                .setMnemonic(getMnemonic())
                .setPlatformName(cpu)
                .putAllMakeVariable(getMakeEnvironment())
                .setCpu(cpu)
                .setIsTool(isToolConfiguration())
                .build());
    return new BuildConfigurationEvent(eventId, builder.build());
  }

  public static BuildEventId.ConfigurationId configurationIdMessage(
      @Nullable BuildConfigurationValue configuration) {
    if (configuration == null) {
      return BuildEventIdUtil.nullConfigurationIdMessage();
    }
    return BuildEventIdUtil.configurationIdMessage(configuration.checksum());
  }

  public static BuildEventId configurationId(@Nullable BuildConfigurationValue configuration) {
    if (configuration == null) {
      return BuildEventIdUtil.nullConfigurationId();
    }
    return configuration.getEventId();
  }

  public static BuildEvent buildEvent(@Nullable BuildConfigurationValue configuration) {
    return configuration == null ? NullConfiguration.INSTANCE : configuration.toBuildEvent();
  }

  public ImmutableSet<String> getReservedActionMnemonics() {
    return reservedActionMnemonics;
  }
}
