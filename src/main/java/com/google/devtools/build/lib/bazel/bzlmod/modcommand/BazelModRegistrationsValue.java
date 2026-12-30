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
package com.google.devtools.build.lib.bazel.bzlmod.modcommand;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.bazel.bzlmod.ExternalDepsException;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.skyframe.SkyFunctionName;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;

/**
 * The registrations that {@code mod show_toolchains} and {@code mod show_execution_platforms}
 * display.
 *
 * @param externalDepsErrors the errors in {@code registrations} that are failures to process
 *     external dependencies
 */
public record BazelModRegistrationsValue(
    ImmutableList<ModuleRegistrations> registrations,
    ImmutableList<ExternalDepsException> externalDepsErrors)
    implements SkyValue {

  /**
   * Key for the registrations of the given modules, or of all modules that register anything if
   * there are none.
   */
  public sealed interface Key extends SkyKey {
    ImmutableSet<ModuleKey> modules();

    @Override
    default SkyFunctionName functionName() {
      return SkyFunctions.BAZEL_MOD_REGISTRATIONS;
    }
  }

  /**
   * Key for the registered toolchains of the given types, which are labels relative to {@code
   * baseModule}, or of all types if there are none.
   */
  public record Toolchains(
      ImmutableSet<ModuleKey> modules, ModuleKey baseModule, ImmutableList<String> toolchainTypes)
      implements Key {}

  /** Key for the registered execution platforms. */
  public record ExecutionPlatforms(ImmutableSet<ModuleKey> modules) implements Key {}
}
