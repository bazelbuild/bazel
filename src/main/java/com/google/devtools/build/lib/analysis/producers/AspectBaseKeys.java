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
package com.google.devtools.build.lib.analysis.producers;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.RequiredFragmentsUtil;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import javax.annotation.Nullable;

/**
 * Computes base {@link ConfiguredTargetKey}s for aspects under {@code --trim_configured_targets}.
 *
 * <p>With trimming, a shared prerequisite retains its first requester's configuration, which may
 * differ from a later requester's in Starlark build settings the prerequisite does not require. An
 * aspect on that prerequisite may require some of those settings (for example, {@code
 * cc_proto_aspect} on {@code proto_library}), and an aspect's required settings are only known
 * after {@code AspectFunction} resolves its dependencies. The aspect starts in the prerequisite's
 * post-transition configuration. After resolving dependencies, {@link #forAspect} resets settings
 * the aspect does not require to the shared target's values. This lets aspects that agree on their
 * required settings share an aspect key.
 */
public final class AspectBaseKeys {
  /** Returns {@code key} with {@code baseConfiguredTargetKey} set on it and its base keys. */
  public static AspectKey withBaseConfiguredTargetKey(
      AspectKey key, ConfiguredTargetKey baseConfiguredTargetKey) {
    return AspectKeyCreator.createAspectKey(
        key.getAspectDescriptor(),
        key.getBaseKeys().stream()
            .map(baseKey -> withBaseConfiguredTargetKey(baseKey, baseConfiguredTargetKey))
            .collect(toImmutableList()),
        baseConfiguredTargetKey);
  }

  /**
   * Returns {@code aspectBaseKey} with Starlark build settings outside {@code
   * aspectRequiredSettings} reset to {@code baseTarget}'s configuration.
   */
  public static ConfiguredTargetKey forAspect(
      ConfiguredTarget baseTarget,
      ConfiguredTargetKey aspectBaseKey,
      ImmutableSet<Label> aspectRequiredSettings) {
    BuildConfigurationKey baseTargetConfiguration =
        ConfiguredTargetKey.fromConfiguredTarget(baseTarget).getConfigurationKey();
    if (!isTrimmingEnabled(baseTargetConfiguration)) {
      return aspectBaseKey;
    }
    BuildConfigurationKey aspectConfiguration = aspectBaseKey.getConfigurationKey();
    if (aspectConfiguration == null) {
      return aspectBaseKey;
    }
    if (baseTargetConfiguration.equals(aspectConfiguration)) {
      return aspectBaseKey;
    }
    BuildConfigurationKey resultConfig =
        RequiredFragmentsUtil.replaceUnrequiredStarlarkOptions(
            aspectConfiguration, aspectRequiredSettings, baseTargetConfiguration.getOptions());
    if (resultConfig.equals(aspectConfiguration)) {
      return aspectBaseKey;
    }
    return aspectBaseKey.toBuilder().setConfigurationKey(resultConfig).build();
  }

  /** Returns whether {@code --trim_configured_targets} is enabled in this configuration. */
  public static boolean isTrimmingEnabled(@Nullable BuildConfigurationKey configuration) {
    if (configuration == null) {
      return false;
    }
    CoreOptions coreOptions = configuration.getOptions().get(CoreOptions.class);
    return coreOptions != null && coreOptions.getTrimConfiguredTargets();
  }

  private AspectBaseKeys() {}
}
