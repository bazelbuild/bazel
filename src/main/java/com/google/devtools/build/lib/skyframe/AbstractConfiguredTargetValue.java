// Copyright 2024 The Bazel Authors. All rights reserved.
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


import com.google.common.base.Preconditions;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.ConfiguredTargetValue;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.Package;
import javax.annotation.Nullable;

/** Common base class for configured target values for rules and non-rules. */
abstract class AbstractConfiguredTargetValue<T extends ConfiguredTarget>
    implements ConfiguredTargetValue {
  private static final Object CLEARED_TRANSITIVE_PACKAGES = new Object();

  // This variable is non-final because it may be clear()ed to save memory. It is null only after
  // clear(true) is called.
  @Nullable private T configuredTarget;

  // Null when transitive packages are not tracked; a NestedSet<Package.Metadata> while live; or
  // CLEARED_TRANSITIVE_PACKAGES after clear() on a tracked value.
  @Nullable private transient Object transitivePackages;

  AbstractConfiguredTargetValue(
      T configuredTarget, @Nullable NestedSet<Package.Metadata> transitivePackages) {
    this.configuredTarget = Preconditions.checkNotNull(configuredTarget);
    this.transitivePackages = transitivePackages;
  }

  @Nullable // May be null after clearing.
  @Override
  public T getConfiguredTarget() {
    return configuredTarget;
  }

  @Nullable
  @Override
  @SuppressWarnings("unchecked")
  public NestedSet<Package.Metadata> getTransitivePackages() {
    return transitivePackages instanceof NestedSet<?>
        ? (NestedSet<Package.Metadata>) transitivePackages
        : null;
  }

  boolean hasClearedTransitivePackages() {
    return transitivePackages == CLEARED_TRANSITIVE_PACKAGES;
  }

  @Override
  public boolean isCleared() {
    return this.configuredTarget == null;
  }

  @Override
  public void clear(boolean clearEverything) {
    if (clearEverything) {
      this.configuredTarget = null;
    }
    if (this.transitivePackages != null) {
      this.transitivePackages = CLEARED_TRANSITIVE_PACKAGES;
    }
  }
}
