// Copyright 2021 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static com.google.common.collect.ImmutableSet.toImmutableSet;

import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableBiMap;
import com.google.common.collect.ImmutableListMultimap;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSortedSet;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.bazel.bzlmod.ModuleExtensionUsage.Proxy;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.ryanharter.auto.value.gson.GenerateTypeAdapter;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Starlark;

/**
 * A trimmed down version of {@link ModuleExtensionMetadata} that is persisted in the lockfile.
 *
 * <p>The difference between this and {@link ModuleExtensionMetadata} is that this class does not
 * include the {@link Facts} field. Instead, the facts are stored in a dedicated top-level field in
 * the lockfile, for two reasons:
 *
 * <ul>
 *   <li>Reproducible extensions, which do not store a lockfile entry and thus no instance of this
 *       class, can have facts and should have them persisted - they may only be reproducible given
 *       these facts.
 *   <li>Lockfile entries are stored per OS/CPU if the extension declares a dependency on those, but
 *       facts are always cross-platform.
 * </ul>
 */
@AutoValue
@GenerateTypeAdapter
public abstract class LockfileModuleExtensionMetadata {

  /**
   * Maps module-local repo names to extension repo names, preserving any placeholders.
   *
   * <p>Serialized compactly by {@link GsonTypeAdapterUtil#LOCKFILE_GSON}.
   */
  @Nullable
  abstract ImmutableBiMap<String, String> getExplicitRootModuleDirectDeps();

  /**
   * Maps module-local repo names to extension repo names, preserving any placeholders.
   *
   * <p>Serialized compactly by {@link GsonTypeAdapterUtil#LOCKFILE_GSON}.
   */
  @Nullable
  abstract ImmutableBiMap<String, String> getExplicitRootModuleDirectDevDeps();

  abstract ModuleExtensionMetadata.UseAllRepos getUseAllRepos();

  abstract boolean getReproducible();

  public static Optional<LockfileModuleExtensionMetadata> of(
      ModuleExtensionMetadata moduleExtensionMetadata) {
    if (moduleExtensionMetadata.equals(ModuleExtensionMetadata.DEFAULT)) {
      return Optional.empty();
    }
    return Optional.of(
        new AutoValue_LockfileModuleExtensionMetadata(
            moduleExtensionMetadata.getExplicitRootModuleDirectDeps(),
            moduleExtensionMetadata.getExplicitRootModuleDirectDevDeps(),
            moduleExtensionMetadata.getUseAllRepos(),
            moduleExtensionMetadata.getReproducible()));
  }

  public Optional<RootModuleFileFixup> generateFixup(
      ModuleExtensionUsage rootUsage,
      String moduleName,
      String moduleVersion,
      Set<String> allRepos,
      Set<String> reposOverriddenWithMain)
      throws EvalException {
    ImmutableMap<String, String> imports;
    ImmutableMap<String, String> devImports;
    switch (getUseAllRepos()) {
      case REGULAR -> {
        imports = identityMapping(allRepos);
        devImports = ImmutableMap.of();
      }
      case DEV -> {
        imports = ImmutableMap.of();
        devImports = identityMapping(allRepos);
      }
      case NO -> {
        if (getExplicitRootModuleDirectDeps() == null) {
          return Optional.empty();
        }
        imports =
            expandImports(
                getExplicitRootModuleDirectDeps(),
                "root_module_direct_deps",
                moduleName,
                moduleVersion,
                allRepos);
        devImports =
            expandImports(
                getExplicitRootModuleDirectDevDeps(),
                "root_module_direct_dev_deps",
                moduleName,
                moduleVersion,
                allRepos);
        for (String repo : devImports.keySet()) {
          if (imports.containsKey(repo)) {
            throw Starlark.errorf(
                "in root_module_direct_dev_deps: extension name '%s' is also in "
                    + "root_module_direct_deps",
                repo);
          }
        }
      }
      default -> throw new AssertionError(getUseAllRepos());
    }

    return generateFixup(rootUsage, allRepos, reposOverriddenWithMain, imports, devImports);
  }

  /**
   * Computes fixups using maps from expanded extension repo names to use_repo_add arguments.
   * Existing imports are matched by exported name, even under a different local name.
   */
  private static Optional<RootModuleFileFixup> generateFixup(
      ModuleExtensionUsage rootUsage,
      Set<String> allRepos,
      Set<String> reposOverriddenWithMain,
      ImmutableMap<String, String> imports,
      ImmutableMap<String, String> devImports)
      throws EvalException {
    // Exclude imports of the root module itself only after validating all generated repos.
    var expectedImports = Sets.difference(imports.keySet(), reposOverriddenWithMain);
    var expectedDevImports = Sets.difference(devImports.keySet(), reposOverriddenWithMain);
    if (!rootUsage.getHasNonDevUseExtension() && !expectedImports.isEmpty()) {
      throw Starlark.errorf(
          "root_module_direct_deps must be empty if the root module contains no "
              + "usages with dev_dependency = False");
    }
    if (!rootUsage.getHasDevUseExtension() && !expectedDevImports.isEmpty()) {
      throw Starlark.errorf(
          "root_module_direct_dev_deps must be empty if the root module contains no "
              + "usages with dev_dependency = True");
    }

    var actualDevImports =
        rootUsage.getProxies().stream()
            .filter(p -> p.isDevDependency())
            .flatMap(p -> p.getImports().values().stream())
            .collect(toImmutableSet());
    var actualImports =
        rootUsage.getProxies().stream()
            .filter(p -> !p.isDevDependency())
            .flatMap(p -> p.getImports().values().stream())
            .collect(toImmutableSet());

    String extensionBzlFile = rootUsage.getExtensionBzlFile();
    String extensionName = rootUsage.getExtensionName();

    var importsToAdd = ImmutableSortedSet.copyOf(Sets.difference(expectedImports, actualImports));
    var importsToRemove =
        ImmutableSortedSet.copyOf(Sets.difference(actualImports, expectedImports));
    var devImportsToAdd =
        ImmutableSortedSet.copyOf(Sets.difference(expectedDevImports, actualDevImports));
    var devImportsToRemove =
        ImmutableSortedSet.copyOf(Sets.difference(actualDevImports, expectedDevImports));

    if (importsToAdd.isEmpty()
        && importsToRemove.isEmpty()
        && devImportsToAdd.isEmpty()
        && devImportsToRemove.isEmpty()) {
      return Optional.empty();
    }

    var message =
        String.format(
            "The module extension %s defined in %s reported incorrect imports "
                + "of repositories via use_repo():\n\n",
            extensionName, extensionBzlFile);

    var allActualImports = ImmutableSortedSet.copyOf(Sets.union(actualImports, actualDevImports));
    var allExpectedImports =
        ImmutableSortedSet.copyOf(Sets.union(expectedImports, expectedDevImports));

    var invalidImports = ImmutableSortedSet.copyOf(Sets.difference(allActualImports, allRepos));
    if (!invalidImports.isEmpty()) {
      message +=
          String.format(
              "Imported, but not created by the extension (will cause the build to fail):\n"
                  + "    %s\n\n",
              String.join(", ", invalidImports));
    }

    var missingImports =
        ImmutableSortedSet.copyOf(Sets.difference(allExpectedImports, allActualImports));
    if (!missingImports.isEmpty()) {
      message +=
          String.format(
              "Not imported, but reported as direct dependencies by the extension (may cause the"
                  + " build to fail):\n"
                  + "    %s\n\n",
              String.join(", ", missingImports));
    }

    var nonDevImportsOfDevDeps =
        ImmutableSortedSet.copyOf(Sets.intersection(expectedDevImports, actualImports));
    if (!nonDevImportsOfDevDeps.isEmpty()) {
      message +=
          String.format(
              "Imported as a regular dependency, but reported as a dev dependency by the "
                  + "extension (may cause the build to fail when used by other modules):\n"
                  + "    %s\n\n",
              String.join(", ", nonDevImportsOfDevDeps));
    }

    var devImportsOfNonDevDeps =
        ImmutableSortedSet.copyOf(Sets.intersection(expectedImports, actualDevImports));
    if (!devImportsOfNonDevDeps.isEmpty()) {
      message +=
          String.format(
              "Imported as a dev dependency, but reported as a regular dependency by the "
                  + "extension (may cause the build to fail when used by other modules):\n"
                  + "    %s\n\n",
              String.join(", ", devImportsOfNonDevDeps));
    }

    var indirectDepImports =
        ImmutableSortedSet.copyOf(
            Sets.difference(Sets.intersection(allActualImports, allRepos), allExpectedImports));
    if (!indirectDepImports.isEmpty()) {
      message +=
          String.format(
              "Imported, but reported as indirect dependencies by the extension:\n    %s\n\n",
              String.join(", ", indirectDepImports));
    }

    message += "Fix the use_repo calls by running 'bazel mod tidy'.";

    var moduleFilePathToCommandsBuilder = ImmutableListMultimap.<PathFragment, String>builder();
    // Removals have to come before additions: buildozer refuses to add an import under a local
    // name that still refers to another repo, which happens when a local name is remapped.
    // Repos to remove are a bit trickier: remove them from the proxy that actually imported them.
    ImmutableMap<String, String> importTemplates =
        Objects.requireNonNullElse(rootUsage.getImportTemplates(), ImmutableMap.of());
    for (Proxy proxy : rootUsage.getProxies()) {
      var toRemove =
          ImmutableSortedSet.copyOf(
              Sets.intersection(
                  proxy.getImports().values(),
                  proxy.isDevDependency() ? devImportsToRemove : importsToRemove));
      if (!toRemove.isEmpty()) {
        moduleFilePathToCommandsBuilder.put(
            proxy.getContainingModuleFilePath(),
            makeUseRepoCommand(
                "use_repo_remove",
                proxy.getProxyName(),
                toRemove.stream()
                    .map(repo -> importTemplates.getOrDefault(repo, repo))
                    .collect(toImmutableList())));
      }
    }
    // Repos to add are easy: always add them to the first proxy of the correct type.
    if (!importsToAdd.isEmpty()) {
      Proxy firstNonDevProxy =
          rootUsage.getProxies().stream().filter(p -> !p.isDevDependency()).findFirst().get();
      moduleFilePathToCommandsBuilder.put(
          firstNonDevProxy.getContainingModuleFilePath(),
          makeUseRepoCommand(
              "use_repo_add",
              firstNonDevProxy.getProxyName(),
              importsToAdd.stream().map(imports::get).collect(toImmutableList())));
    }
    if (!devImportsToAdd.isEmpty()) {
      Proxy firstDevProxy =
          rootUsage.getProxies().stream().filter(p -> p.isDevDependency()).findFirst().get();
      moduleFilePathToCommandsBuilder.put(
          firstDevProxy.getContainingModuleFilePath(),
          makeUseRepoCommand(
              "use_repo_add",
              firstDevProxy.getProxyName(),
              devImportsToAdd.stream().map(devImports::get).collect(toImmutableList())));
    }

    return Optional.of(
        new RootModuleFileFixup(
            moduleFilePathToCommandsBuilder.build(),
            rootUsage,
            Event.warn(rootUsage.getProxies().getFirst().getLocation(), message)));
  }

  private static String makeUseRepoCommand(String cmd, String proxyName, Collection<String> repos) {
    var commandParts = new ArrayList<String>();
    commandParts.add(cmd);
    commandParts.add(proxyName.isEmpty() ? "_unnamed_usage" : proxyName);
    commandParts.addAll(repos);
    return String.join(" ", commandParts);
  }

  /** Maps expanded extension names to buildozer arguments, preserving the original templates. */
  private static ImmutableMap<String, String> expandImports(
      ImmutableBiMap<String, String> deps,
      String paramName,
      String moduleName,
      String moduleVersion,
      Set<String> allRepos)
      throws EvalException {
    var imports = new LinkedHashMap<String, String>();
    for (var entry : deps.entrySet()) {
      String localName = entry.getKey();
      String template = entry.getValue();
      String repo = ModuleExtensionUsage.expandRepoName(template, moduleName, moduleVersion);
      if (!repo.equals(template)) {
        try {
          RepositoryName.validateUserProvidedRepoName(repo);
        } catch (EvalException e) {
          throw Starlark.errorf(
              "in %s: invalid expansion of '%s' with root module name '%s' and version '%s': %s",
              paramName, template, moduleName, moduleVersion, e.getMessage());
        }
      }
      String arg = localName.equals(template) ? template : localName + "=" + template;
      if (imports.put(repo, arg) != null) {
        throw Starlark.errorf("in %s: duplicate extension name '%s'", paramName, repo);
      }
    }
    var invalidRepos = Sets.difference(imports.keySet(), allRepos);
    if (!invalidRepos.isEmpty()) {
      throw Starlark.errorf(
          "%s contained the following repositories not generated by the extension: %s",
          paramName, String.join(", ", invalidRepos));
    }
    return ImmutableMap.copyOf(imports);
  }

  private static ImmutableMap<String, String> identityMapping(Set<String> repos) {
    return repos.stream().collect(toImmutableMap(repo -> repo, repo -> repo));
  }
}
