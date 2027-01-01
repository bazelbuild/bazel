// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.toolchains;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static java.util.Comparator.comparing;
import static java.util.stream.Collectors.joining;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.PlatformConfiguration;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.analysis.config.ToolchainTypeRequirement;
import com.google.devtools.build.lib.analysis.platform.ConstraintCollection;
import com.google.devtools.build.lib.analysis.platform.ConstraintSettingInfo;
import com.google.devtools.build.lib.analysis.platform.ConstraintValueInfo;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.analysis.platform.PlatformInfo;
import com.google.devtools.build.lib.analysis.platform.ToolchainTypeInfo;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.server.FailureDetails.Toolchain.Code;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.skyframe.toolchains.PlatformLookupUtil.InvalidPlatformException;
import com.google.devtools.build.lib.skyframe.toolchains.RegisteredToolchainsFunction.InvalidToolchainLabelException;
import com.google.devtools.build.lib.skyframe.toolchains.SingleToolchainResolutionValue.SingleToolchainResolutionKey;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import javax.annotation.Nullable;
import net.starlark.java.eval.StarlarkSemantics;

/** {@link SkyFunction} which performs toolchain resolution for a single toolchain type. */
public class SingleToolchainResolutionFunction implements SkyFunction {

  @Nullable
  @Override
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws ToolchainResolutionFunctionException, InterruptedException {
    SingleToolchainResolutionKey key = (SingleToolchainResolutionKey) skyKey.argument();

    // This call could be combined with other Skyframe calls, but this SkyFunction is evaluated so
    // rarely it's not worth optimizing.
    BuildConfigurationValue configuration =
        (BuildConfigurationValue) env.getValue(key.configurationKey());
    StarlarkSemantics starlarkSemantics = PrecomputedValue.STARLARK_SEMANTICS.get(env);
    if (env.valuesMissing()) {
      return null;
    }

    // Non-root modules only provide toolchains for the toolchain types they own.
    ModuleKey typeOwner = null;
    if (starlarkSemantics.getBool(
        BuildLanguageOptions.INCOMPATIBLE_RESTRICT_NON_ROOT_REGISTRATIONS)) {
      BazelDepGraphValue depGraph = (BazelDepGraphValue) env.getValue(BazelDepGraphValue.KEY);
      if (depGraph == null) {
        return null;
      }
      typeOwner = depGraph.getOwningModule(key.toolchainTypeInfo().typeLabel().getRepository());
    }

    // Check if we are debugging the target or the toolchain type.
    boolean debug =
        key.debugTarget()
            || configuration
                .getFragment(PlatformConfiguration.class)
                .debugToolchainResolution(key.toolchainType().toolchainType());

    // Get all toolchains.
    RegisteredToolchainsValue toolchains;
    try {
      toolchains =
          (RegisteredToolchainsValue)
              env.getValueOrThrow(
                  RegisteredToolchainsValue.key(key.configurationKey(), debug, typeOwner),
                  InvalidToolchainLabelException.class);
      if (toolchains == null) {
        return null;
      }
    } catch (InvalidToolchainLabelException e) {
      throw new ToolchainResolutionFunctionException(e);
    }

    Map<ConfiguredTargetKey, PlatformInfo> platforms =
        getPlatforms(env, key.targetPlatformKey(), key.availableExecutionPlatformKeys());
    if (platforms == null) {
      return null;
    }

    SingleToolchainResolutionDebugPrinter debugPrinter =
        SingleToolchainResolutionDebugPrinter.create(debug, env.getListener());
    PlatformInfo targetPlatform = platforms.get(key.targetPlatformKey());
    debugPrinter.startToolchainResolution(
        key.toolchainType().toolchainType(), targetPlatform.label());

    // Describe rejected toolchains if any are present.
    Optional.ofNullable(toolchains.rejectedToolchains())
        .map(rejectedToolchains -> rejectedToolchains.row(key.toolchainType().toolchainType()))
        .ifPresent(debugPrinter::describeRejectedToolchains);

    // Find the right one.
    SingleToolchainResolutionValue toolchainResolution =
        resolveConstraints(
            debugPrinter,
            key.toolchainType(),
            key.toolchainTypeInfo(),
            key.availableExecutionPlatformKeys(),
            platforms,
            targetPlatform,
            toolchains.registeredToolchains());

    debugPrinter.finishDebugging();

    return toolchainResolution.withToolchainResolutionFlags(
        toolchains.toolchainResolutionFlags().get(key.toolchainType().toolchainType()));
  }

  /**
   * Loads {@link PlatformInfo} from Skyframe for checking against toolchain constraints. Returns
   * null if Skyframe value isn't available yet.
   */
  @Nullable
  private Map<ConfiguredTargetKey, PlatformInfo> getPlatforms(
      Environment env,
      ConfiguredTargetKey targetPlatformKey,
      List<ConfiguredTargetKey> availableExecutionPlatformKeys)
      throws ToolchainResolutionFunctionException, InterruptedException {
    try {
      return PlatformLookupUtil.getPlatformInfo(
          ImmutableList.<ConfiguredTargetKey>builderWithExpectedSize(
                  availableExecutionPlatformKeys.size() + 1)
              .add(targetPlatformKey)
              .addAll(availableExecutionPlatformKeys)
              .build(),
          env);
    } catch (InvalidPlatformException e) {
      throw new ToolchainResolutionFunctionException(e);
    }
  }

  /**
   * Given the available execution platforms and toolchains, find the set of platform, toolchain
   * pairs that are compatible a) with each other, and b) with the toolchain type and target
   * platform.
   */
  @Nullable
  private static SingleToolchainResolutionValue resolveConstraints(
      SingleToolchainResolutionDebugPrinter debugPrinter,
      ToolchainTypeRequirement toolchainType,
      ToolchainTypeInfo toolchainTypeInfo,
      List<ConfiguredTargetKey> availableExecutionPlatformKeys,
      Map<ConfiguredTargetKey, PlatformInfo> platforms,
      PlatformInfo targetPlatform,
      ImmutableList<DeclaredToolchainInfo> toolchains)
      throws ToolchainResolutionFunctionException, InterruptedException {
    // Platforms may exist multiple times in availableExecutionPlatformKeys. The Set lets this code
    // check whether a platform has already been seen during processing.
    Set<ConfiguredTargetKey> platformKeysSeen = new HashSet<>();
    ImmutableMap.Builder<ConfiguredTargetKey, Label> builder = ImmutableMap.builder();

    // Pre-filter for the correct toolchain type. This simplifies the loop and makes debugging
    // toolchain resolution much, much easier.
    ImmutableList<DeclaredToolchainInfo> filteredToolchains =
        toolchains.stream()
            .filter(
                toolchain ->
                    toolchain.toolchainType().typeLabel().equals(toolchainType.toolchainType()))
            .collect(toImmutableList());

    for (DeclaredToolchainInfo toolchain : filteredToolchains) {
      // Make sure the target platform matches. A toolchain with use_target_platform_constraints
      // matches
      // any target platform.
      if (!toolchain.hasTargetToExecConstraints()
          && !checkConstraints(
              debugPrinter,
              toolchain.targetConstraints(),
              findMismatches(toolchain.targetConstraints(), targetPlatform),
              /* isTargetPlatform= */ true,
              targetPlatform,
              toolchain.targetLabel(),
              toolchain.resolvedToolchainLabel())) {
        continue;
      }

      debugPrinter.reportCompatibleTargetPlatform(
          toolchain.targetLabel(), toolchain.resolvedToolchainLabel());

      boolean done = true;

      // Find the matching execution platforms.
      for (ConfiguredTargetKey executionPlatformKey : availableExecutionPlatformKeys) {
        // Only check the toolchains if this is a new platform.
        if (platformKeysSeen.contains(executionPlatformKey)) {
          debugPrinter.reportSkippedExecutionPlatformSeen(executionPlatformKey.getLabel());
          continue;
        }

        PlatformInfo executionPlatform = platforms.get(executionPlatformKey);

        // Check if the platform allows this toolchain type.
        if (executionPlatform.checkToolchainTypes()
            && !executionPlatform.allowedToolchainTypes().contains(toolchainType.toolchainType())) {
          debugPrinter.reportSkippedExecutionPlatformDisallowed(
              executionPlatformKey.getLabel(), toolchainType.toolchainType());

          // Keep looking for a valid toolchain for this exec platform
          done = false;
          continue;
        }

        // Check if the execution constraints match.
        if (!checkConstraints(
            debugPrinter,
            toolchain.hasTargetToExecConstraints()
                ? targetPlatform.constraints()
                : toolchain.execConstraints(),
            findExecMismatches(toolchain, targetPlatform, executionPlatform),
            /* isTargetPlatform= */ false,
            executionPlatform,
            toolchain.targetLabel(),
            toolchain.resolvedToolchainLabel())) {
          // Keep looking for a valid toolchain for this exec platform
          done = false;
          continue;
        }

        debugPrinter.reportCompatibleExecutionPlatform(executionPlatformKey.getLabel());
        builder.put(executionPlatformKey, toolchain.resolvedToolchainLabel());
        platformKeysSeen.add(executionPlatformKey);
      }

      if (done) {
        debugPrinter.reportDone(toolchainType.toolchainType());
        break;
      }
    }

    ImmutableMap<ConfiguredTargetKey, Label> resolvedToolchainLabels = builder.buildOrThrow();
    debugPrinter.reportResolvedToolchains(
        resolvedToolchainLabels, targetPlatform.label(), toolchainType.toolchainType());

    String resolutionDiagnostic = null;
    if (resolvedToolchainLabels.isEmpty()) {
      resolutionDiagnostic =
          computeResolutionDiagnostic(
              toolchainType,
              filteredToolchains,
              targetPlatform,
              availableExecutionPlatformKeys,
              platforms);
    }

    return SingleToolchainResolutionValue.create(
        toolchainTypeInfo, resolvedToolchainLabels, resolutionDiagnostic);
  }

  @Nullable
  private static String computeResolutionDiagnostic(
      ToolchainTypeRequirement toolchainType,
      ImmutableList<DeclaredToolchainInfo> filteredToolchains,
      PlatformInfo targetPlatform,
      List<ConfiguredTargetKey> availableExecutionPlatformKeys,
      Map<ConfiguredTargetKey, PlatformInfo> platforms) {
    if (filteredToolchains.isEmpty()) {
      return null;
    }

    DeclaredToolchainInfo closest = null;
    int minDistance = Integer.MAX_VALUE;
    ImmutableSet<ConstraintSettingInfo> closestTargetMismatches = ImmutableSet.of();

    for (DeclaredToolchainInfo toolchain : filteredToolchains) {
      ImmutableSet<ConstraintSettingInfo> mismatches =
          toolchain.hasTargetToExecConstraints()
              ? ImmutableSet.of()
              : findMismatches(toolchain.targetConstraints(), targetPlatform);
      if (mismatches.size() < minDistance) {
        minDistance = mismatches.size();
        closest = toolchain;
        closestTargetMismatches = mismatches;
        if (minDistance == 0) {
          break;
        }
      }
    }

    if (closest == null) {
      return null;
    }

    StringBuilder message = new StringBuilder();
    message.append(String.format("    Closest candidate: %s\n", closest.targetLabel()));
    if (minDistance > 0) {
      message.append("    Target constraints mismatch:\n");
      message.append(
          formatConstraintMismatches(
              closestTargetMismatches, closest.targetConstraints(), targetPlatform.constraints()));
    } else {
      ImmutableSet<ConfiguredTargetKey> distinctExecutionPlatformKeys =
          ImmutableSet.copyOf(availableExecutionPlatformKeys);
      if (distinctExecutionPlatformKeys.isEmpty()) {
        message.append(
            "    Execution constraints mismatch:\n      - No execution platform is configured");
      } else if (distinctExecutionPlatformKeys.size() == 1) {
        ConfiguredTargetKey epKey = distinctExecutionPlatformKeys.iterator().next();
        PlatformInfo executionPlatform = platforms.get(epKey);
        if (executionPlatform == null) {
          message.append(
              "    Execution constraints mismatch:\n"
                  + "      - No compatible execution platform found");
        } else if (executionPlatform.checkToolchainTypes()
            && !executionPlatform
                .allowedToolchainTypes()
                .contains(toolchainType.toolchainType())) {
          message.append(
              String.format(
                  "    Execution constraints mismatch for platform %s:\n"
                      + "      - Platform disallows toolchain type %s",
                  executionPlatform.label(), toolchainType.toolchainType()));
        } else {
          ConstraintCollection execConstraints =
              closest.hasTargetToExecConstraints()
                  ? targetPlatform.constraints()
                  : closest.execConstraints();
          ImmutableSet<ConstraintSettingInfo> execMismatches =
              findExecMismatches(closest, targetPlatform, executionPlatform);
          message.append(
              String.format(
                  "    Execution constraints mismatch for platform %s:\n",
                  executionPlatform.label()));
          if (execMismatches.isEmpty()) {
            message.append("      - Incompatible with platform");
          } else {
            message.append(
                formatConstraintMismatches(
                    execMismatches, execConstraints, executionPlatform.constraints()));
          }
        }
      } else {
        message.append(
            String.format(
                "    Execution constraints mismatch:\n"
                    + "      - Incompatible with all %d execution platform(s)",
                distinctExecutionPlatformKeys.size()));
      }
    }
    return message.toString();
  }

  private static String formatConstraintMismatches(
      ImmutableSet<ConstraintSettingInfo> mismatches,
      ConstraintCollection requiredConstraints,
      ConstraintCollection platformConstraints) {
    return mismatches.stream()
        .sorted(comparing(ConstraintSettingInfo::label))
        .map(
            setting -> {
              ConstraintValueInfo required = requiredConstraints.get(setting);
              ConstraintValueInfo provided = platformConstraints.get(setting);
              return String.format(
                  "      - %s: requires %s (platform has %s)",
                  setting.label(),
                  required != null ? required.label() : "[none]",
                  provided != null ? provided.label() : "[none]");
            })
        .collect(joining("\n"));
  }

  /**
   * Returns {@code true} iff all constraints set by the toolchain and in the {@link PlatformInfo}
   * match.
   */
  private static boolean checkConstraints(
      SingleToolchainResolutionDebugPrinter debugPrinter,
      ConstraintCollection toolchainConstraints,
      ImmutableSet<ConstraintSettingInfo> mismatchSettings,
      boolean isTargetPlatform,
      PlatformInfo platform,
      Label targetLabel,
      Label resolvedToolchainLabel) {
    debugPrinter.reportMismatchedSettings(
        toolchainConstraints,
        isTargetPlatform,
        platform,
        targetLabel,
        resolvedToolchainLabel,
        mismatchSettings);

    return mismatchSettings.isEmpty();
  }

  /**
   * Returns the settings for which the execution platform doesn't match the constraints required by
   * the toolchain.
   */
  private static ImmutableSet<ConstraintSettingInfo> findExecMismatches(
      DeclaredToolchainInfo toolchain,
      PlatformInfo targetPlatform,
      PlatformInfo executionPlatform) {
    if (!toolchain.hasTargetToExecConstraints()) {
      return findMismatches(toolchain.execConstraints(), executionPlatform);
    }
    // Unlike for the constraints listed on a toolchain, a platform that doesn't set a value is
    // equivalent to one that sets the default value.
    ConstraintCollection targetConstraints = targetPlatform.constraints();
    return targetConstraints.diff(executionPlatform.constraints()).stream()
        .filter(targetConstraints::has)
        .collect(toImmutableSet());
  }

  /**
   * Returns the settings for which the platform doesn't match the constraints listed on a
   * toolchain.
   *
   * <p>To allow combining rulesets with their own toolchains in a single top-level workspace,
   * toolchains that do not reference a constraint_setting should not be forced to match with it,
   * even if it has a default value (#8778).
   */
  private static ImmutableSet<ConstraintSettingInfo> findMismatches(
      ConstraintCollection toolchainConstraints, PlatformInfo platform) {
    return toolchainConstraints.diff(platform.constraints()).stream()
        .filter(toolchainConstraints::hasWithoutDefault)
        .collect(toImmutableSet());
  }

  /**
   * Exception used when there was some issue with the toolchain making it impossible to resolve
   * constraints.
   */
  static final class InvalidConfigurationDuringToolchainResolutionException
      extends ToolchainException {
    InvalidConfigurationDuringToolchainResolutionException(InvalidConfigurationException e) {
      super(e);
    }

    @Override
    protected Code getDetailedCode() {
      return Code.INVALID_CONSTRAINT_VALUE;
    }
  }

  /**
   * Used to indicate errors during the computation of an {@link SingleToolchainResolutionValue}.
   */
  private static final class ToolchainResolutionFunctionException extends SkyFunctionException {
    ToolchainResolutionFunctionException(InvalidToolchainLabelException e) {
      super(e, Transience.PERSISTENT);
    }

    ToolchainResolutionFunctionException(InvalidPlatformException e) {
      super(e, Transience.PERSISTENT);
    }
  }
}
