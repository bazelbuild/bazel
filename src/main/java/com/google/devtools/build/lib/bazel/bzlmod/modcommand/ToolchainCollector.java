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

import static com.google.common.collect.ImmutableList.toImmutableList;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.bazel.bzlmod.BazelDepGraphValue;
import com.google.devtools.build.lib.bazel.bzlmod.ExternalDepsException;
import com.google.devtools.build.lib.bazel.bzlmod.Module;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleKey;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.RegisteredTarget;
import com.google.devtools.build.lib.bazel.bzlmod.modcommand.ModuleRegistrations.Registration;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.Label.RepoContext;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.packages.BuildType;
import com.google.devtools.build.lib.packages.NonconfigurableAttributeMapper;
import com.google.devtools.build.lib.packages.Rule;
import com.google.devtools.build.lib.pkgcache.FilteringPolicies;
import com.google.devtools.build.lib.pkgcache.FilteringPolicy;
import com.google.devtools.build.lib.rules.platform.ToolchainRule;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import java.util.HashSet;
import javax.annotation.Nullable;

/**
 * Collects the toolchains that modules register, for {@code mod show_toolchains}.
 *
 * <p>The type of a toolchain is determined without a configuration, which is exact unless an alias
 * on the way selects its actual target based on the configuration.
 */
final class ToolchainCollector extends RegistrationCollector {

  private final ModuleKey baseModule;
  private final ImmutableList<String> toolchainTypes;

  /**
   * Creates a collector that only keeps toolchains of the given types, which are labels relative to
   * {@code baseModule}, or all toolchains if there are none.
   */
  ToolchainCollector(
      Environment env,
      BazelDepGraphValue depGraph,
      boolean restrictRegistrations,
      ModuleKey baseModule,
      ImmutableList<String> toolchainTypes) {
    super(env, depGraph, restrictRegistrations);
    this.baseModule = baseModule;
    this.toolchainTypes = toolchainTypes;
  }

  /**
   * {@inheritDoc}
   *
   * <p>If there are toolchain types to keep, toolchains of other types are omitted, as are patterns
   * and unrequested modules that are left without toolchains or errors.
   *
   * @throws InvalidArgumentException if a toolchain type to keep can't be resolved
   * @throws ExternalDepsException if that is due to a failure to process external dependencies
   */
  @Override
  @Nullable
  ImmutableList<ModuleRegistrations> collect(ImmutableSet<ModuleKey> modules)
      throws InvalidArgumentException, ExternalDepsException, InterruptedException {
    if (toolchainTypes.isEmpty()) {
      return super.collect(modules);
    }

    var repoContext = RepoContext.of(repo(baseModule), depGraph.getFullRepoMapping(baseModule));
    var types = new HashSet<Label>();
    for (String type : toolchainTypes) {
      try {
        var label = Label.parseWithRepoContext(type, repoContext);
        if (!label.getRepository().isVisible()) {
          throw new ResolutionException(
              String.format(
                  "No repository visible as '@%s' from %s",
                  label.getRepository().getName(),
                  label.getRepository().getContextRepoDisplayString()));
        }
        var rule = resolveAliases(label, "toolchain_type");
        if (rule != null) {
          types.add(rule.getLabel());
        }
      } catch (LabelSyntaxException | ResolutionException e) {
        if (e.getCause() instanceof ExternalDepsException cause) {
          throw ExternalDepsException.withCauseAndMessage(
              cause.getDetailedExitCode().getFailureDetail().getExternalDeps().getCode(),
              cause,
              "In --toolchain_type %s option",
              type);
        }
        throw new InvalidArgumentException(
            String.format("In --toolchain_type %s option: %s", type, e.getMessage()));
      }
    }

    var unfiltered = super.collect(modules);
    if (unfiltered == null) {
      return null;
    }
    var result = ImmutableList.<ModuleRegistrations>builder();
    for (var module : unfiltered) {
      var registrations = ImmutableList.<Registration>builder();
      for (var registration : module.registrations()) {
        switch (registration) {
          case Registration.Failed failed -> registrations.add(failed);
          case Registration.Expanded(String pattern, ImmutableList<RegisteredTarget> targets) -> {
            var matching =
                targets.stream()
                    .filter(target ->
                        !(target instanceof RegisteredTarget.Toolchain toolchain)
                            || types.contains(toolchain.type()))
                    .collect(toImmutableList());
            if (!matching.isEmpty()) {
              registrations.add(new Registration.Expanded(pattern, matching));
            }
          }
        }
      }
      var filtered = new ModuleRegistrations(module.module(), registrations.build());
      if (!modules.isEmpty() || !filtered.registrations().isEmpty()) {
        result.add(filtered);
      }
    }
    return result.build();
  }

  @Override
  protected ImmutableList<String> patterns(Module module) {
    return module.getToolchainsToRegister();
  }

  @Override
  protected FilteringPolicy filteringPolicy() {
    return FilteringPolicies.ruleTypeExplicit(ToolchainRule.RULE_NAME);
  }

  @Override
  @Nullable
  protected RegisteredTarget registeredTarget(ModuleKey module, Label label)
      throws InterruptedException {
    try {
      Rule toolchain = resolveAliases(label, ToolchainRule.RULE_NAME);
      if (toolchain == null) {
        return null;
      }
      Rule type =
          resolveAliases(
              NonconfigurableAttributeMapper.of(toolchain)
                  .get(ToolchainRule.TOOLCHAIN_TYPE_ATTR, BuildType.LABEL),
              "toolchain_type");
      if (type == null) {
        return null;
      }
      var owner = depGraph.getOwningModule(type.getLabel().getRepository());
      return new RegisteredTarget.Toolchain(
          label, type.getLabel(), owner, isRestricted(module) && !owner.equals(module));
    } catch (ResolutionException e) {
      return new RegisteredTarget.Unresolved(label, e.getMessage());
    }
  }

  /**
   * Returns the rule of the given class that the label refers to through aliases, or null if {@link
   * #getTarget} returned null on the way.
   */
  @Nullable
  private Rule resolveAliases(Label label, String ruleClass)
      throws ResolutionException, InterruptedException {
    var target = resolveAliases(label);
    if (target == null) {
      return null;
    }
    if (target instanceof Rule rule && rule.getRuleClass().equals(ruleClass)) {
      return rule;
    }
    throw new ResolutionException(
        String.format(
            "%s is a %s, not a %s rule",
            target.getLabel().getUnambiguousCanonicalForm(), target.getTargetKind(), ruleClass));
  }
}
