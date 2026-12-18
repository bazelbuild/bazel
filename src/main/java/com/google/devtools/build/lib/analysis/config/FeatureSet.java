// Copyright 2023 The Bazel Authors. All rights reserved.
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

import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedSet;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Represents a set of "on" features and a set of "off" features. The two sets are guaranteed not to
 * intersect.
 */
@AutoCodec
public record FeatureSet(ImmutableSet<String> on, ImmutableSet<String> off) {
  public FeatureSet {
    requireNonNull(on, "on");
    requireNonNull(off, "off");
  }

  public static final FeatureSet EMPTY = of(ImmutableSet.of(), ImmutableSet.of());

  private static FeatureSet of(Set<String> on, Set<String> off) {
    return new FeatureSet(ImmutableSortedSet.copyOf(on), ImmutableSortedSet.copyOf(off));
  }

  /** Parses a {@link FeatureSet} instance from a list of strings. */
  public static FeatureSet parse(Iterable<String> features) {
    if (features instanceof Collection<?> collection && collection.isEmpty()) {
      return EMPTY;
    }
    Map<String, Boolean> featureToState = new HashMap<>();
    for (String feature : features) {
      if (feature.startsWith("-")) {
        featureToState.put(feature.substring(1), false);
      } else if (feature.equals("no_layering_check")) {
        // TODO(bazel-team): Remove once we do not have BUILD files left that contain
        // 'no_layering_check'.
        featureToState.put("layering_check", false);
      } else {
        // -X always trumps X.
        featureToState.putIfAbsent(feature, true);
      }
    }
    return fromMap(featureToState);
  }

  private static FeatureSet fromMap(Map<String, Boolean> featureToState) {
    if (featureToState.isEmpty()) {
      return EMPTY;
    }
    return of(
        Maps.filterValues(featureToState, Boolean.TRUE::equals).keySet(),
        Maps.filterValues(featureToState, Boolean.FALSE::equals).keySet());
  }

  private boolean empty() {
    return on.isEmpty() && off.isEmpty();
  }

  // Most rules, packages and command lines set no features. Only reuse normalized
  // sets. The public record constructor also allows unsorted or overlapping sets.
  private boolean reusable() {
    return ImmutableSortedSet.copyOf(on) == on
        && ImmutableSortedSet.copyOf(off) == off
        && (on.isEmpty() || off.isEmpty() || Collections.disjoint(on, off));
  }

  private static void mergeSetIntoMap(
      Set<String> features, boolean state, Map<String, Boolean> featureToState) {
    for (String feature : features) {
      featureToState.put(feature, state);
    }
  }

  /**
   * Merges two {@link FeatureSet}s into one, with {@code coarse} being the coarser-grained set
   * (e.g. the package default feature set), and {@code fine} being the finer-grained set (e.g. the
   * rule-level feature set). Note that this operation is not commutative.
   */
  public static FeatureSet merge(FeatureSet coarse, FeatureSet fine) {
    if (coarse.empty()) {
      if (fine.empty()) {
        return EMPTY;
      }
      if (fine.reusable()) {
        return fine;
      }
    } else if (fine.empty() && coarse.reusable()) {
      return coarse;
    }
    Map<String, Boolean> featureToState = new HashMap<>();
    mergeSetIntoMap(coarse.on(), true, featureToState);
    mergeSetIntoMap(coarse.off(), false, featureToState);
    mergeSetIntoMap(fine.on(), true, featureToState);
    mergeSetIntoMap(fine.off(), false, featureToState);
    return fromMap(featureToState);
  }

  /**
   * Merges a {@link FeatureSet} with the global feature set. This differs from {@link #merge} in
   * that the globally disabled features are <strong>always</strong> disabled.
   */
  public static FeatureSet mergeWithGlobalFeatures(FeatureSet base, FeatureSet global) {
    if (base.empty()) {
      if (global.empty()) {
        return EMPTY;
      }
      if (global.reusable()) {
        return global;
      }
    } else if (global.empty() && base.reusable()) {
      return base;
    }
    Map<String, Boolean> featureToState = new HashMap<>();
    mergeSetIntoMap(global.on(), true, featureToState);
    mergeSetIntoMap(base.on(), true, featureToState);
    mergeSetIntoMap(base.off(), false, featureToState);
    mergeSetIntoMap(global.off(), false, featureToState);
    return fromMap(featureToState);
  }

  public final ImmutableList<String> toStringList() {
    if (off().isEmpty()) {
      return on().asList();
    }
    var result = ImmutableList.<String>builderWithExpectedSize(on().size() + off().size());
    result.addAll(on());
    for (String feature : off()) {
      result.add("-" + feature);
    }
    return result.build();
  }
}
