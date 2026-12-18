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
package com.google.devtools.build.lib.actions;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.ImmutableSortedSet;
import com.google.common.collect.Interner;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.concurrent.BlazeInterners;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.SerializationConstant;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.util.HashCodes;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import net.starlark.java.eval.StarlarkValue;

/**
 * Environment variables for build or test actions.
 *
 * <p>The action environment consists of three parts.
 *
 * <ol>
 *   <li>All the environment variables with a fixed value, stored in a map.
 *   <li>All the environment variables inherited from the client environment, stored in a set.
 *   <li>All the environment variables that are explicitly unset, stored in a set. These are removed
 *       from the environment even if an earlier layer of the environment (e.g. the default test
 *       environment) set them.
 * </ol>
 *
 * <p>Inherited environment variables must be declared in the Action interface (see {@link
 * Action#getClientEnvironmentVariables}), so that the dependency on the client environment is known
 * to the execution framework for correct incremental builds.
 *
 * <p>By splitting the environment, we can handle environment variable changes more efficiently -
 * the dependency of the action on the environment variable are tracked in Skyframe (and in the
 * action cache), such that Bazel knows exactly which actions it needs to rerun, and does not have
 * to reanalyze the entire dependency graph.
 */
public abstract class ActionEnvironment {

  /**
   * An immutable, analysis-validated environment value whose paths expand with the spawn's mapper.
   * Only native code can construct these values.
   */
  public interface MappedValue extends StarlarkValue {
    String expand(PathMapper pathMapper);

    /** Fingerprints the template, including which parts are subject to path mapping. */
    void addToFingerprint(Fingerprint fingerprint);
  }

  @SerializationConstant public static final ActionEnvironment EMPTY = new EmptyActionEnvironment();

  /** Convenience method for creating an {@link ActionEnvironment} with no inherited variables. */
  public static ActionEnvironment create(ImmutableMap<String, String> fixedEnv) {
    return create(fixedEnv, /* inheritedEnv= */ ImmutableSet.of());
  }

  /**
   * Creates a new {@link ActionEnvironment} with no unset variables.
   *
   * <p>If an environment variable is contained both as a key in {@code fixedEnv} and in {@code
   * inheritedEnv}, the result of {@link #resolve} will contain the value inherited from the client
   * environment.
   */
  public static ActionEnvironment create(
      ImmutableMap<String, String> fixedEnv, ImmutableSet<String> inheritedEnv) {
    return create(fixedEnv, inheritedEnv, /* unsetEnv= */ ImmutableSet.of());
  }

  /**
   * Creates a new {@link ActionEnvironment}.
   *
   * <p>If an environment variable is contained both as a key in {@code fixedEnv} and in {@code
   * inheritedEnv}, the result of {@link #resolve} will contain the value inherited from the client
   * environment.
   *
   * <p>Variables in {@code unsetEnv} are removed from the map passed to {@link #resolve}, even if
   * they were present in the map before the call or are contained in {@code fixedEnv} or {@code
   * inheritedEnv}. This allows an environment to remove variables that were set by an earlier layer
   * of the environment, e.g. the default test environment.
   */
  public static ActionEnvironment create(
      ImmutableMap<String, String> fixedEnv,
      ImmutableSet<String> inheritedEnv,
      ImmutableSet<String> unsetEnv) {
    if (fixedEnv.isEmpty() && inheritedEnv.isEmpty() && unsetEnv.isEmpty()) {
      return EMPTY;
    }
    return SimpleActionEnvironment.of(fixedEnv, inheritedEnv, unsetEnv);
  }

  /**
   * Splits the given map into a map of variables with a fixed value, and a set of variables that
   * should be inherited, the latter of which are identified by having a {@code null} value in the
   * given map. Returns these two parts as a new {@link ActionEnvironment} instance.
   */
  public static ActionEnvironment split(Map<String, String> env) {
    return split(env, /* unsetEnv= */ ImmutableSet.of());
  }

  /**
   * Splits the given map into a map of variables with a fixed value, and a set of variables that
   * should be inherited, the latter of which are identified by having a {@code null} value in the
   * given map. Returns these two parts together with the given set of variables to unset as a new
   * {@link ActionEnvironment} instance.
   */
  public static ActionEnvironment split(Map<String, String> env, Set<String> unsetEnv) {
    Map<String, String> fixedEnv = new TreeMap<>();
    Set<String> inheritedEnv = new TreeSet<>();
    for (Map.Entry<String, String> entry : env.entrySet()) {
      if (entry.getValue() != null) {
        fixedEnv.put(entry.getKey(), entry.getValue());
      } else {
        inheritedEnv.add(entry.getKey());
      }
    }
    return create(
        ImmutableMap.copyOf(fixedEnv),
        ImmutableSet.copyOf(inheritedEnv),
        ImmutableSet.copyOf(unsetEnv));
  }

  private ActionEnvironment() {}

  /**
   * Returns the 'fixed' part of the environment, i.e., those environment variables that are set to
   * fixed values and their values. This should only be used for testing and to compute the cache
   * keys of actions. Use {@link #resolve} instead to get the complete environment.
   */
  public abstract ImmutableMap<String, String> getFixedEnv();

  ImmutableMap<String, String> getFixedEnv(PathMapper pathMapper) {
    return getFixedEnv();
  }

  /**
   * Returns the 'inherited' part of the environment, i.e., those environment variables that are
   * inherited from the client environment and therefore have no fixed value here. This should only
   * be used for testing and to compute the cache keys of actions. Use {@link #resolve} instead to
   * get the complete environment.
   */
  public abstract ImmutableSet<String> getInheritedEnv();

  /**
   * Returns the 'unset' part of the environment, i.e., those environment variables that are
   * explicitly removed from the environment by {@link #resolve}. This should only be used for
   * testing and to compute the cache keys of actions. Use {@link #resolve} instead to get the
   * complete environment.
   */
  public abstract ImmutableSet<String> getUnsetEnv();

  /**
   * Returns an upper bound on the combined size of the fixed and inherited environments. A call to
   * {@link #resolve} may add fewer entries than this number if environment variables are contained
   * in both the fixed and the inherited environment.
   */
  public abstract int estimatedSize();

  /**
   * Resolves the action environment and adds the resulting entries to the given {@code result} map,
   * by looking up any inherited env variables in the given {@code clientEnv}. Afterwards, removes
   * all unset env variables from the map.
   *
   * <p>We pass in a map to mutate to avoid creating and merging intermediate maps.
   */
  public final void resolve(Map<String, String> result, Map<String, String> clientEnv) {
    resolve(result, clientEnv, PathMapper.NOOP);
  }

  /** Resolves fixed values with the mapper used to stage the spawn's inputs and outputs. */
  public final void resolve(
      Map<String, String> result, Map<String, String> clientEnv, PathMapper pathMapper) {
    checkNotNull(clientEnv);
    result.putAll(getFixedEnv(pathMapper));
    for (String var : getInheritedEnv()) {
      String value = clientEnv.get(var);
      if (value != null) {
        result.put(var, value);
      }
    }
    ImmutableSet<String> unsetEnv = getUnsetEnv();
    if (!unsetEnv.isEmpty()) {
      result.keySet().removeAll(unsetEnv);
    }
  }

  public final void addTo(Fingerprint f) {
    f.addStringMap(getFixedEnv());
    f.addStrings(getInheritedEnv());
    f.addStrings(getUnsetEnv());
    var mappedVars = getMappedVariables();
    if (!mappedVars.isEmpty()) {
      f.addString("mapped environment");
      f.addInt(mappedVars.size());
      for (var entry : mappedVars.entrySet()) {
        f.addString(entry.getKey());
        entry.getValue().addToFingerprint(f);
      }
    }
  }

  /** Only effective bindings contribute. A literal override can have the same unmapped text. */
  ImmutableMap<String, MappedValue> getMappedVariables() {
    return ImmutableMap.of();
  }

  /**
   * Returns a copy of the environment with the given fixed variables added to it, <em>overwriting
   * any existing occurrences of those variables</em>, including any that were previously unset.
   */
  public final ActionEnvironment withAdditionalFixedVariables(Map<String, String> fixedVars) {
    if (fixedVars.isEmpty()) {
      return this;
    }
    if (this == EMPTY) {
      return create(ImmutableMap.copyOf(fixedVars), ImmutableSet.of(), ImmutableSet.of());
    }
    return CompoundActionEnvironment.of(this, ImmutableMap.copyOf(fixedVars), ImmutableMap.of());
  }

  /** Overlays action-provided mapped variables, overriding fixed, inherited, and unset values. */
  public final ActionEnvironment withOverridingMappedVariables(
      Map<String, MappedValue> mappedVars) {
    return mappedVars.isEmpty()
        ? this
        : CompoundActionEnvironment.of(
            this, ImmutableMap.of(), ImmutableSortedMap.copyOf(mappedVars));
  }

  private static final class EmptyActionEnvironment extends ActionEnvironment {

    @Override
    public ImmutableMap<String, String> getFixedEnv() {
      return ImmutableMap.of();
    }

    @Override
    public ImmutableSet<String> getInheritedEnv() {
      return ImmutableSet.of();
    }

    @Override
    public ImmutableSet<String> getUnsetEnv() {
      return ImmutableSet.of();
    }

    @Override
    public int estimatedSize() {
      return 0;
    }
  }

  @AutoCodec
  @VisibleForSerialization
  static final class SimpleActionEnvironment extends ActionEnvironment {
    private static final Interner<SimpleActionEnvironment> interner =
        BlazeInterners.newWeakInterner();

    private final ImmutableMap<String, String> fixedEnv;
    private final ImmutableSet<String> inheritedEnv;
    private final ImmutableSet<String> unsetEnv;

    private SimpleActionEnvironment(
        ImmutableMap<String, String> fixedEnv,
        ImmutableSet<String> inheritedEnv,
        ImmutableSet<String> unsetEnv) {
      this.fixedEnv = fixedEnv;
      this.inheritedEnv = inheritedEnv;
      this.unsetEnv = unsetEnv;
    }

    @AutoCodec.Instantiator
    static SimpleActionEnvironment of(
        ImmutableMap<String, String> fixedEnv,
        ImmutableSet<String> inheritedEnv,
        ImmutableSet<String> unsetEnv) {
      return interner.intern(
          new SimpleActionEnvironment(fixedEnv, inheritedEnv, ImmutableSortedSet.copyOf(unsetEnv)));
    }

    @Override
    public ImmutableMap<String, String> getFixedEnv() {
      return fixedEnv;
    }

    @Override
    public ImmutableSet<String> getInheritedEnv() {
      return inheritedEnv;
    }

    @Override
    public ImmutableSet<String> getUnsetEnv() {
      return unsetEnv;
    }

    @Override
    public int estimatedSize() {
      return fixedEnv.size() + inheritedEnv.size();
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof SimpleActionEnvironment that)) {
        return false;
      }
      return fixedEnv.equals(that.fixedEnv)
          && inheritedEnv.equals(that.inheritedEnv)
          && unsetEnv.equals(that.unsetEnv);
    }

    @Override
    public int hashCode() {
      return HashCodes.hashObjects(fixedEnv, inheritedEnv, unsetEnv);
    }
  }

  @AutoCodec
  @VisibleForSerialization
  static final class CompoundActionEnvironment extends ActionEnvironment {
    private static final Interner<CompoundActionEnvironment> interner =
        BlazeInterners.newWeakInterner();

    private final ActionEnvironment base;
    // Each layer adds either ordinary fixed variables or action-provided mapped overrides.
    private final ImmutableMap<String, String> fixedVars;
    private final ImmutableMap<String, MappedValue> mappedVars;

    private CompoundActionEnvironment(
        ActionEnvironment base,
        ImmutableMap<String, String> fixedVars,
        ImmutableMap<String, MappedValue> mappedVars) {
      this.base = base;
      this.fixedVars = fixedVars;
      this.mappedVars = mappedVars;
    }

    @AutoCodec.Instantiator
    static CompoundActionEnvironment of(
        ActionEnvironment base,
        ImmutableMap<String, String> fixedVars,
        ImmutableMap<String, MappedValue> mappedVars) {
      return interner.intern(new CompoundActionEnvironment(base, fixedVars, mappedVars));
    }

    @Override
    public ImmutableMap<String, String> getFixedEnv() {
      return getFixedEnv(PathMapper.NOOP);
    }

    @Override
    ImmutableMap<String, String> getFixedEnv(PathMapper pathMapper) {
      var env = ImmutableMap.<String, String>builder().putAll(base.getFixedEnv(pathMapper));
      env.putAll(fixedVars);
      for (var entry : mappedVars.entrySet()) {
        env.put(entry.getKey(), entry.getValue().expand(pathMapper));
      }
      return env.buildKeepingLast();
    }

    @Override
    ImmutableMap<String, MappedValue> getMappedVariables() {
      var previous = base.getMappedVariables();
      if (previous.isEmpty()) {
        return mappedVars;
      }
      var effective = new TreeMap<>(previous);
      effective.keySet().removeAll(fixedVars.keySet());
      effective.putAll(mappedVars);
      return ImmutableMap.copyOf(effective);
    }

    @Override
    public ImmutableSet<String> getInheritedEnv() {
      var inherited = base.getInheritedEnv();
      return mappedVars.isEmpty() || inherited.isEmpty()
          ? inherited
          : Sets.difference(inherited, mappedVars.keySet()).immutableCopy();
    }

    @Override
    public ImmutableSet<String> getUnsetEnv() {
      // The additional fixed variables override any unset variables of the base environment.
      ImmutableSet<String> baseUnsetEnv = base.getUnsetEnv();
      if (baseUnsetEnv.isEmpty()) {
        return baseUnsetEnv;
      }
      var overrides = mappedVars.isEmpty() ? fixedVars.keySet() : mappedVars.keySet();
      return Sets.difference(baseUnsetEnv, overrides).immutableCopy();
    }

    @Override
    public int estimatedSize() {
      return base.estimatedSize() + fixedVars.size() + mappedVars.size();
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof CompoundActionEnvironment that)) {
        return false;
      }
      return base.equals(that.base)
          && fixedVars.equals(that.fixedVars)
          && mappedVars.equals(that.mappedVars);
    }

    @Override
    public int hashCode() {
      return HashCodes.hashObjects(base, fixedVars, mappedVars);
    }
  }
}
