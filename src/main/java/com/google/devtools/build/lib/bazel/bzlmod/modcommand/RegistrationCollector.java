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

import com.google.common.collect.HashBasedTable;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Table;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.ExternalDepsException;
import com.google.devtools.build.lib.bazel.bzlmod.Module;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.RegisteredTarget;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.Registration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.cmdline.SignedTargetPattern;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.cmdline.TargetPattern;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.pkgcache.FilteringPolicy;
import com.google.devtools.build.lib.skyframe.PackageValue;
import com.google.devtools.build.lib.skyframe.TargetPatternValue;
import com.google.devtools.build.lib.skyframe.TargetPatternValue.TargetPatternKey;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import com.google.devtools.build.skyframe.SkyframeLookupResult.QueryDepCallback;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * Expands the target patterns that modules register for toolchain resolution, as {@code mod
 * show_toolchains} and {@code mod show_execution_platforms} display them.
 *
 * <p>Patterns are expanded with the same filters as in toolchain resolution.
 */
abstract sealed class RegistrationCollector permits ToolchainCollector, ExecutionPlatformCollector {

  private final Environment env;
  protected final BazelDepGraphValue depGraph;
  private final boolean restrictRegistrations;
  private final Set<ExternalDepsException> externalDepsErrors = new LinkedHashSet<>();

  RegistrationCollector(
      Environment env, BazelDepGraphValue depGraph, boolean restrictRegistrations) {
    this.env = env;
    this.depGraph = depGraph;
    this.restrictRegistrations = restrictRegistrations;
  }

  /** Returns the patterns that the given module registers. */
  protected abstract ImmutableList<String> patterns(Module module);

  /** Returns the policy that selects the registered targets among those a pattern matches. */
  protected abstract FilteringPolicy filteringPolicy();

  /**
   * Returns the given target that a registered pattern of the given module expands to, or null if
   * {@link #getTarget} returned null.
   */
  @Nullable
  protected abstract RegisteredTarget registeredTarget(ModuleKey module, Label label)
      throws InterruptedException;

  /**
   * Returns the registrations of the given modules in the order in which Bazel considers them, or
   * those of all modules that register anything if {@code modules} is empty. Returns null if
   * Skyframe values are missing.
   */
  @Nullable
  ImmutableList<ModuleRegistrations> collect(ImmutableSet<ModuleKey> modules)
      throws InvalidArgumentException, ExternalDepsException, InterruptedException {
    var selected = new ArrayList<Module>();
    for (var module : depGraph.getDepGraph().values()) {
      if (modules.isEmpty() ? !patterns(module).isEmpty() : modules.contains(module.getKey())) {
        selected.add(module);
      }
    }

    Table<Module, String, TargetPatternKey> patternKeys = HashBasedTable.create();
    Table<Module, String, String> parseErrors = HashBasedTable.create();
    for (var module : selected) {
      var parser =
          new TargetPattern.Parser(
              PathFragment.EMPTY_FRAGMENT,
              repo(module.getKey()),
              depGraph.getFullRepoMapping(module.getKey()));
      for (String pattern : patterns(module)) {
        try {
          patternKeys.put(
              module,
              pattern,
              TargetPatternValue.key(
                  SignedTargetPattern.create(
                      parser.parse(pattern), SignedTargetPattern.Sign.POSITIVE),
                  filteringPolicy()));
        } catch (TargetParsingException e) {
          parseErrors.put(module, pattern, e.getMessage());
        }
      }
    }

    SkyframeLookupResult expansions = env.getValuesAndExceptions(patternKeys.values());
    var result = ImmutableList.<ModuleRegistrations>builder();
    for (var module : selected) {
      var registrations = ImmutableList.<Registration>builder();
      for (String pattern : patterns(module)) {
        String parseError = parseErrors.get(module, pattern);
        if (parseError != null) {
          registrations.add(new Registration.Failed(pattern, parseError));
          continue;
        }
        TargetPatternValue expansion;
        try {
          expansion = (TargetPatternValue) getValue(expansions, patternKeys.get(module, pattern));
        } catch (ResolutionException e) {
          registrations.add(new Registration.Failed(pattern, e.getMessage()));
          continue;
        }
        if (expansion == null) {
          continue;
        }
        if (expansion.getTargets().hasError()) {
          registrations.add(
              new Registration.Failed(
                  pattern, "target pattern matched a package containing errors"));
          continue;
        }
        var targets = ImmutableList.<RegisteredTarget>builder();
        for (var label : expansion.getTargets().getTargets()) {
          var target = registeredTarget(module.getKey(), label);
          if (target != null) {
            targets.add(target);
          }
        }
        registrations.add(new Registration.Expanded(pattern, targets.build()));
      }
      result.add(new ModuleRegistrations(module.getKey(), registrations.build()));
    }
    return env.valuesMissing() ? null : result.build();
  }

  /**
   * Returns the failures to process external dependencies that {@link #collect} encountered. Their
   * messages are also part of the registrations.
   */
  ImmutableList<ExternalDepsException> externalDepsErrors() {
    return ImmutableList.copyOf(externalDepsErrors);
  }

  /** Returns the target with the given label, or null if its package hasn't been loaded yet. */
  @Nullable
  protected Target getTarget(Label label) throws ResolutionException, InterruptedException {
    var packageId = label.getPackageIdentifier();
    var packageValue =
        (PackageValue) getValue(env.getValuesAndExceptions(ImmutableList.of(packageId)), packageId);
    if (packageValue == null) {
      return null;
    }
    var pkg = packageValue.getPackage();
    if (pkg.containsErrors()) {
      throw new ResolutionException(
          String.format("package %s contains errors", packageId.getUnambiguousCanonicalForm()));
    }
    try {
      return pkg.getTarget(label.getName());
    } catch (NoSuchTargetException e) {
      throw new ResolutionException(e.getMessage());
    }
  }

  /**
   * Returns the target that the given label refers to through aliases, or null if {@link
   * #getTarget} returned null on the way.
   */
  @Nullable
  protected Target resolveAliases(Label label) throws ResolutionException, InterruptedException {
    var seen = new HashSet<Label>();
    while (seen.add(label)) {
      var target = getTarget(label);
      if (target == null) {
        return null;
      }
      if (!(target instanceof Rule rule) || !rule.getRuleClass().equals("alias")) {
        return target;
      }
      var attributes = RawAttributeMapper.of(rule);
      if (attributes.isConfigurable("actual")) {
        throw new ResolutionException(
            String.format(
                "%s selects its actual target based on the configuration",
                label.getUnambiguousCanonicalForm()));
      }
      label = attributes.get("actual", BuildType.LABEL);
    }
    throw new ResolutionException(
        String.format("%s is part of an alias cycle", label.getUnambiguousCanonicalForm()));
  }

  /**
   * Returns whether {@code --incompatible_restrict_non_root_registrations} restricts the
   * registrations of the given module.
   */
  protected boolean isRestricted(ModuleKey module) {
    return restrictRegistrations && !depGraph.isRootOrInjected(module);
  }

  protected RepositoryName repo(ModuleKey module) {
    return depGraph.getCanonicalRepoNameLookup().inverse().get(module);
  }

  /**
   * Returns the value of the given key, or null if it's missing.
   *
   * @throws ResolutionException if the evaluation of the key failed with an exception
   */
  @Nullable
  private SkyValue getValue(SkyframeLookupResult result, SkyKey key)
      throws ResolutionException {
    var lookup = new Lookup();
    if (!result.queryDep(key, lookup)) {
      return null;
    }
    if (lookup.exception != null) {
      if (lookup.exception instanceof ExternalDepsException e) {
        externalDepsErrors.add(e);
      }
      throw new ResolutionException(lookup.exception);
    }
    return lookup.value;
  }

  /** Records the value or exception that {@link SkyframeLookupResult#queryDep} provides. */
  private static final class Lookup implements QueryDepCallback {
    @Nullable private SkyValue value;
    @Nullable private Exception exception;

    @Override
    public void acceptValue(SkyKey key, SkyValue value) {
      this.value = value;
    }

    @Override
    public boolean tryHandleException(SkyKey key, Exception e) {
      exception = e;
      return true;
    }
  }

  /** Thrown when a registered pattern or a label can't be resolved. */
  static final class ResolutionException extends Exception {
    ResolutionException(String message) {
      super(message);
    }

    ResolutionException(Exception cause) {
      super(cause.getMessage(), cause);
    }
  }
}
