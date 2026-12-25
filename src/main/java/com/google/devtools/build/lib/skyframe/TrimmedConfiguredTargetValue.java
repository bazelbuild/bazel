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

package com.google.devtools.build.lib.skyframe;

import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.packages.TargetData;
import javax.annotation.Nullable;

/** A locally evaluated target whose analysis is shared with another configuration. */
sealed interface TrimmedConfiguredTargetValue extends ConfiguredTargetValue {

  static TrimmedConfiguredTargetValue create(ConfiguredTargetKey key, ConfiguredTargetValue owner) {
    // Preserve the owner's action lookups. Artifacts from an earlier cache upload may refer
    // to this key even if another configuration owns the actions in the current build.
    return owner.getConfiguredTarget() instanceof RuleConfiguredTarget rule
        ? new Rule(key, rule, owner)
        : new NonRule(key, owner);
  }

  final class Rule extends RuleConfiguredTargetValue implements TrimmedConfiguredTargetValue {
    private final ConfiguredTargetKey key;
    @Nullable private TargetData targetData;

    private Rule(ConfiguredTargetKey key, RuleConfiguredTarget rule, ConfiguredTargetValue owner) {
      super(rule, owner.getTransitivePackages());
      this.key = key;
      this.targetData = owner.getTargetData();
    }

    @Override
    public ConfiguredTargetKey getKeyBeforeTrimming() {
      return key;
    }

    @Nullable
    @Override
    public TargetData getTargetData() {
      return targetData;
    }

    @Override
    public void clear(boolean clearEverything) {
      super.clear(clearEverything);
      if (clearEverything) {
        targetData = null;
      }
    }
  }

  final class NonRule extends NonRuleConfiguredTargetValue implements TrimmedConfiguredTargetValue {
    private final ConfiguredTargetKey key;

    private NonRule(ConfiguredTargetKey key, ConfiguredTargetValue owner) {
      super(owner.getConfiguredTarget(), owner.getTransitivePackages(), owner.getTargetData());
      this.key = key;
    }

    @Override
    public ConfiguredTargetKey getKeyBeforeTrimming() {
      return key;
    }
  }
}
