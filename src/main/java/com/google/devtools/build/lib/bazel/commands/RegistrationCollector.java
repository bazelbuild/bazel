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
package com.google.devtools.build.lib.bazel.commands;

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.collect.HashBasedTable;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Table;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.Module;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.RegisteredTarget;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.Registration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.cmdline.ResolvedTargets;
import com.google.devtools.build.lib.cmdline.SignedTargetPattern;
import com.google.devtools.build.lib.cmdline.TargetParsingException;
import com.google.devtools.build.lib.cmdline.TargetPattern;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.packages.RawAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.packages.Target;
import com.google.devtools.build.lib.pkgcache.FilteringPolicy;
import com.google.devtools.build.lib.skyframe.PackageValue;
import com.google.devtools.build.lib.skyframe.SkyframeExecutor;
import com.google.devtools.build.lib.skyframe.TargetPatternValue;
import com.google.devtools.build.lib.skyframe.TargetPatternValue.TargetPatternKey;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.skyframe.ErrorInfo;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * Expands the target patterns that modules register for toolchain resolution, as {@code mod
 * show_toolchains} and {@code mod show_execution_platforms} display them.
 *
 * <p>Patterns are expanded with the same filters as in toolchain resolution.
 */
abstract sealed class RegistrationCollector permits ToolchainCollector, ExecutionPlatformCollector {

  private final SkyframeExecutor skyframeExecutor;
  private final int threads;
  private final ExtendedEventHandler eventHandler;
  protected final BazelDepGraphValue depGraph;
  private final Map<PackageIdentifier, Package> packages = new HashMap<>();
  private final Map<PackageIdentifier, String> packageErrors = new HashMap<>();
  private final Set<PackageIdentifier> missingPackages = new HashSet<>();

  RegistrationCollector(
      SkyframeExecutor skyframeExecutor,
      int threads,
      ExtendedEventHandler eventHandler,
      BazelDepGraphValue depGraph) {
    this.skyframeExecutor = skyframeExecutor;
    this.threads = threads;
    this.eventHandler = eventHandler;
    this.depGraph = depGraph;
  }

  /** Returns the patterns that the given module registers. */
  protected abstract ImmutableList<String> patterns(Module module);

  /** Returns the policy that selects the registered targets among those a pattern matches. */
  protected abstract FilteringPolicy filteringPolicy();

  /**
   * Returns the given target that a registered pattern expands to, or null if {@link #getTarget}
   * returned null.
   */
  @Nullable
  protected abstract RegisteredTarget registeredTarget(Label label);

  /**
   * Returns the registrations of the given modules in the order in which Bazel considers them, or
   * those of all modules that register anything if {@code modules} is empty.
   */
  ImmutableList<ModuleRegistrations> collect(ImmutableSet<ModuleKey> modules)
      throws ResolutionException, InterruptedException {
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

    EvaluationResult<SkyValue> expansions = evaluate(patternKeys.values());
    var targets = new HashMap<Label, RegisteredTarget>();
    do {
      for (var key : patternKeys.values()) {
        if (expansions.get(key) instanceof TargetPatternValue expansion
            && !expansion.getTargets().hasError()) {
          for (var label : expansion.getTargets().getTargets()) {
            targets.computeIfAbsent(label, this::registeredTarget);
          }
        }
      }
    } while (loadMissingPackages());

    var result = ImmutableList.<ModuleRegistrations>builder();
    for (var module : selected) {
      var registrations = ImmutableList.<Registration>builder();
      for (String pattern : patterns(module)) {
        String parseError = parseErrors.get(module, pattern);
        if (parseError != null) {
          registrations.add(new Registration.Failed(pattern, parseError));
          continue;
        }
        TargetPatternKey key = patternKeys.get(module, pattern);
        String error = errorMessage(expansions.getError(key));
        if (error != null) {
          registrations.add(new Registration.Failed(pattern, error));
          continue;
        }
        ResolvedTargets<Label> resolved = ((TargetPatternValue) expansions.get(key)).getTargets();
        if (resolved.hasError()) {
          registrations.add(
              new Registration.Failed(
                  pattern, "target pattern matched a package containing errors"));
          continue;
        }
        registrations.add(
            new Registration.Expanded(
                pattern,
                resolved.getTargets().stream().map(targets::get).collect(toImmutableList())));
      }
      result.add(new ModuleRegistrations(module.getKey(), registrations.build()));
    }
    return result.build();
  }

  /**
   * Returns the target with the given label, or null if its package hasn't been loaded yet. {@link
   * #loadMissingPackages} loads it.
   */
  @Nullable
  protected Target getTarget(Label label) throws ResolutionException {
    var packageId = label.getPackageIdentifier();
    String error = packageErrors.get(packageId);
    if (error != null) {
      throw new ResolutionException(error);
    }
    var pkg = packages.get(packageId);
    if (pkg == null) {
      missingPackages.add(packageId);
      return null;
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
  protected Target resolveAliases(Label label) throws ResolutionException {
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
   * Loads the packages for which {@link #getTarget} returned null in parallel and returns whether
   * there were any.
   */
  protected boolean loadMissingPackages() throws InterruptedException {
    if (missingPackages.isEmpty()) {
      return false;
    }
    EvaluationResult<SkyValue> result = evaluate(missingPackages);
    for (var packageId : missingPackages) {
      String error = errorMessage(result.getError(packageId));
      if (error != null) {
        packageErrors.put(packageId, error);
        continue;
      }
      var pkg = ((PackageValue) result.get(packageId)).getPackage();
      if (pkg.containsErrors()) {
        packageErrors.put(
            packageId,
            String.format("package %s contains errors", packageId.getUnambiguousCanonicalForm()));
      } else {
        packages.put(packageId, pkg);
      }
    }
    missingPackages.clear();
    return true;
  }

  private EvaluationResult<SkyValue> evaluate(Iterable<? extends SkyKey> keys)
      throws InterruptedException {
    return skyframeExecutor.evaluate(keys, /* keepGoing= */ true, threads, eventHandler);
  }

  protected RepositoryName repo(ModuleKey module) {
    return depGraph.getCanonicalRepoNameLookup().inverse().get(module);
  }

  @Nullable
  private static String errorMessage(@Nullable ErrorInfo error) {
    if (error == null) {
      return null;
    }
    if (error.getException() != null) {
      return error.getException().getMessage();
    }
    return "cycle while evaluating " + error.getCycleInfo().getFirst().getTopKey();
  }

  /** Thrown when a label can't be resolved to a target of the expected rule class. */
  static final class ResolutionException extends Exception {
    ResolutionException(String message) {
      super(message);
    }
  }
}
