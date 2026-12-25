// Copyright 2018 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.packages.TargetData;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import javax.annotation.Nullable;

/** A {@link com.google.devtools.build.skyframe.SkyValue} for a {@link ConfiguredTarget}. */
public interface ConfiguredTargetValue extends ConfiguredObjectValue {

  /** Returns the configured target for this value. */
  @Nullable // May be null after clearing.
  ConfiguredTarget getConfiguredTarget();

  /**
   * Returns the key whose analysis was skipped by configuration trimming, or null if this value
   * owns its analysis. The configured target itself retains its owner's key.
   */
  @Nullable
  default ConfiguredTargetKey getKeyBeforeTrimming() {
    return null;
  }

  /** Returns the key after applying rule transitions and before sharing configured targets. */
  default ConfiguredTargetKey getPostTransitionKey() {
    var key = getKeyBeforeTrimming();
    return key != null ? key : ConfiguredTargetKey.fromConfiguredTarget(getConfiguredTarget());
  }

  /**
   * Drops transitive packages for {@code --discard_analysis_cache}. A full discard also drops the
   * configured target and any {@link TargetData} held for analysis.
   *
   * <p>Call at most once per value. After a full discard, invalidation can still read {@link
   * #isCleared} and {@link #getKeyBeforeTrimming}. Rule values retain their actions for execution.
   */
  void clear(boolean clearEverything);

  /**
   * Returns the {@link TargetData} projection for this value.
   *
   * <p>This is only present for remote cached configured targets. This is necessary because we need
   * data from the associated target to analyze direct rdeps but when the configured target comes
   * from the remote analysis cache, we cannot assume that the associated package is in RAM.
   */
  @Nullable
  default TargetData getTargetData() {
    return null;
  }

  @Override
  default ConfiguredTarget getConfiguredObject() {
    return getConfiguredTarget();
  }
}
