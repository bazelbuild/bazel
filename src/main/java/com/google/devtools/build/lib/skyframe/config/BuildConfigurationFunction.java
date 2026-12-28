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
package com.google.devtools.build.lib.skyframe.config;

import static com.google.devtools.build.lib.analysis.constraints.ConstraintConstants.CPU_CONSTRAINT_SETTING;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.PlatformOptions;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.ConfigurationValueEvent;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.config.FragmentFactory;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.analysis.config.StarlarkExecTransitionLoader.StarlarkExecTransitionLoadingException;
import com.google.devtools.build.lib.analysis.config.transitions.BaselineOptionsValue;
import com.google.devtools.build.lib.analysis.platform.PlatformValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkBuildSettingsDetailsValue;
import com.google.devtools.build.lib.analysis.starlark.StarlarkTransition.TransitionException;
import com.google.devtools.build.lib.analysis.test.TestConfiguration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.RuleClassProvider;
import com.google.devtools.build.lib.skyframe.DetailedException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.Optional;
import javax.annotation.Nullable;

/** A builder for {@link BuildConfigurationValue} instances. */
public final class BuildConfigurationFunction implements SkyFunction {

  private final BlazeDirectories directories;
  private final ConfiguredRuleClassProvider ruleClassProvider;
  private final FragmentFactory fragmentFactory = new FragmentFactory();

  public BuildConfigurationFunction(
      BlazeDirectories directories, RuleClassProvider ruleClassProvider) {
    this.directories = directories;
    this.ruleClassProvider = (ConfiguredRuleClassProvider) ruleClassProvider;
  }

  @Override
  @Nullable
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws InterruptedException, BuildConfigurationFunctionException {
    BuildConfigurationKey key = (BuildConfigurationKey) skyKey.argument();

    BuildOptions targetOptions = key.getOptions();
    BaselineOptionsValue.Key baselineKey = baselineOptionsKey(targetOptions);
    BuildOptions baselineOptions = null;
    if (baselineKey != null) {
      baselineOptions = getBaselineOptions(env, baselineKey);
      if (baselineOptions == null) {
        return null;
      }
    }

    String platformCpu = getPlatformCpu(env, targetOptions);
    if (platformCpu == null) {
      return null;
    }

    StarlarkBuildSettingsDetailsValue starlarkFlagDetails =
        getStarlarkFlagDetails(env, targetOptions);
    if (starlarkFlagDetails == null) {
      return null;
    }

    try {
      var configurationValue =
          BuildConfigurationValue.create(
              targetOptions,
              baselineOptions,
              platformCpu,
              starlarkFlagDetails,
              // Arguments below this are server-global.
              directories,
              ruleClassProvider,
              fragmentFactory);
      env.getListener().post(ConfigurationValueEvent.create(configurationValue));
      return configurationValue;
    } catch (InvalidConfigurationException e) {
      throw new BuildConfigurationFunctionException(e);
    }
  }

  /**
   * Resolves the details of the configuration's Starlark build settings, such as their scopes.
   *
   * @return null if Skyframe deps need loading.
   */
  @Nullable
  private static StarlarkBuildSettingsDetailsValue getStarlarkFlagDetails(
      Environment env, BuildOptions targetOptions)
      throws InterruptedException, BuildConfigurationFunctionException {
    CoreOptions coreOptions = targetOptions.get(CoreOptions.class);
    StarlarkBuildSettingsDetailsValue.Key key =
        StarlarkBuildSettingsDetailsValue.keyForStarlarkOptions(
            targetOptions.getStarlarkOptions(),
            coreOptions == null ? ImmutableSet.of() : coreOptions.getHostFlagAliases());
    if (key == null) {
      return StarlarkBuildSettingsDetailsValue.EMPTY;
    }
    try {
      return (StarlarkBuildSettingsDetailsValue)
          env.getValueOrThrow(key, TransitionException.class);
    } catch (TransitionException e) {
      DetailedExitCode infraExitCode = DetailedException.findInfrastructureDetailedExitCode(e);
      throw new BuildConfigurationFunctionException(
          infraExitCode != null
              ? new InvalidConfigurationException(infraExitCode, e)
              : new InvalidConfigurationException(e.getMessage(), e));
    }
  }

  @Nullable
  private static String getPlatformCpu(Environment env, BuildOptions targetOptions)
      throws InterruptedException {
    if (targetOptions.get(PlatformOptions.class) == null) {
      return "";
    }

    var platformLabel = targetOptions.get(PlatformOptions.class).computeTargetPlatform();

    CoreOptions coreOptions = targetOptions.get(CoreOptions.class);
    Optional<String> overridePlatformCpuName =
        coreOptions.getPlatformCpuNameOverride(platformLabel);
    if (overridePlatformCpuName.isPresent()) {
      return overridePlatformCpuName.get();
    }

    PlatformValue platformValue =
        (PlatformValue)
            env.getValue(
                PlatformValue.key(platformLabel, coreOptions.getCommandLineFlagAliasesMap()));
    if (platformValue == null) {
      return null;
    }

    var cpuConstraint = platformValue.platformInfo().constraints().get(CPU_CONSTRAINT_SETTING);
    if (cpuConstraint == null) {
      return "";
    }

    return cpuConstraint.label().getName();
  }

  /**
   * Returns the key of the {@link BaselineOptionsValue} that the output directory mnemonic of a
   * configuration with {@code targetOptions} is computed against, or {@code null} for the no-config
   * configuration, which has none.
   */
  @Nullable
  public static BaselineOptionsValue.Key baselineOptionsKey(BuildOptions targetOptions) {
    if (targetOptions.hasNoConfig()) {
      return null;
    }

    CoreOptions coreOptions = targetOptions.get(CoreOptions.class);
    var platformOptions = targetOptions.get(PlatformOptions.class);
    // In practice, platforms should always be 'well-formed' and contain at most one Label.
    Label newPlatform = null;
    if (platformOptions != null
        && coreOptions.usePlatformInOutputDir(platformOptions.computeTargetPlatform())) {
      newPlatform = platformOptions.computeTargetPlatform();
    }
    return BaselineOptionsValue.key(
        coreOptions.getIsExec(),
        !targetOptions.contains(TestConfiguration.TestOptions.class),
        newPlatform);
  }

  /**
   * Returns the baseline options for {@code baselineKey}, or {@code null} if a Skyframe restart is
   * needed.
   */
  @Nullable
  private static BuildOptions getBaselineOptions(
      Environment env, BaselineOptionsValue.Key baselineKey)
      throws InterruptedException, BuildConfigurationFunctionException {
    try {
      var baselineOptionsValue =
          (BaselineOptionsValue)
              env.getValueOrThrow(baselineKey, StarlarkExecTransitionLoadingException.class);
      if (baselineOptionsValue == null) {
        return null;
      }
      return baselineOptionsValue.toOptions();
    } catch (StarlarkExecTransitionLoadingException e) {
      throw new BuildConfigurationFunctionException(new InvalidConfigurationException(e));
    }
  }

  private static final class BuildConfigurationFunctionException extends SkyFunctionException {
    BuildConfigurationFunctionException(Exception e) {
      super(e, Transience.PERSISTENT);
    }
  }
}
