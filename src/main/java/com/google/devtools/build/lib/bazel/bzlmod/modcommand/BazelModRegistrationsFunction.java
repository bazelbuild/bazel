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
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import javax.annotation.Nullable;

/** Computes {@link BazelModRegistrationsValue}. */
public final class BazelModRegistrationsFunction implements SkyFunction {

  @Override
  @Nullable
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws BazelModRegistrationsFunctionException, InterruptedException {
    var depGraph = (BazelDepGraphValue) env.getValue(BazelDepGraphValue.KEY);
    if (depGraph == null) {
      return null;
    }
    var key = (BazelModRegistrationsValue.Key) skyKey;
    RegistrationCollector collector =
        switch (key) {
          case BazelModRegistrationsValue.Toolchains toolchains ->
              new ToolchainCollector(
                  env, depGraph, toolchains.baseModule(), toolchains.toolchainTypes());
          case BazelModRegistrationsValue.ExecutionPlatforms unused ->
              new ExecutionPlatformCollector(env, depGraph);
        };
    ImmutableList<ModuleRegistrations> registrations;
    try {
      registrations = collector.collect(key.modules());
    } catch (InvalidArgumentException e) {
      throw new BazelModRegistrationsFunctionException(e);
    }
    return registrations == null ? null : new BazelModRegistrationsValue(registrations);
  }

  private static final class BazelModRegistrationsFunctionException extends SkyFunctionException {
    BazelModRegistrationsFunctionException(InvalidArgumentException cause) {
      super(cause, Transience.PERSISTENT);
    }
  }
}
