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

package com.google.devtools.build.lib.analysis;

import com.google.common.collect.ImmutableSortedSet;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;

/**
 * Contains options which control the set of artifacts to build for top-level targets.
 *
 * @param runTestsExclusively whether to run tests in exclusive mode
 * @param outputGroups value of the --output_groups flag
 * @param failOnUnknownOutputGroups value of --incompatible_fail_on_unknown_output_groups
 * @param forRunCommand whether this build is for a `run` command
 * @param forcedActionMnemonics action mnemonics whose outputs should be built on top-level targets
 */
@AutoCodec
public record TopLevelArtifactContext(
    boolean runTestsExclusively,
    ImmutableSortedSet<String> outputGroups,
    boolean failOnUnknownOutputGroups,
    boolean forRunCommand,
    ImmutableSortedSet<String> forcedActionMnemonics) {

  public TopLevelArtifactContext(
      boolean runTestsExclusively,
      ImmutableSortedSet<String> outputGroups,
      boolean failOnUnknownOutputGroups,
      boolean forRunCommand) {
    this(
        runTestsExclusively,
        outputGroups,
        failOnUnknownOutputGroups,
        forRunCommand,
        ImmutableSortedSet.of());
  }

  @AutoCodec.Instantiator
  static TopLevelArtifactContext create(
      boolean runTestsExclusively,
      ImmutableSortedSet<String> outputGroups,
      boolean failOnUnknownOutputGroups,
      boolean forRunCommand,
      ImmutableSortedSet<String> forcedActionMnemonics) {
    return new TopLevelArtifactContext(
        runTestsExclusively,
        outputGroups,
        failOnUnknownOutputGroups,
        forRunCommand,
        forcedActionMnemonics);
  }
}
