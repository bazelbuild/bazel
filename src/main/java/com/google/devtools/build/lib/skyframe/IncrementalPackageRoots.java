// Copyright 2022 The Bazel Authors. All rights reserved.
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

import static com.google.common.util.concurrent.Uninterruptibles.awaitTerminationUninterruptibly;

import com.google.common.base.Ascii;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.eventbus.EventBus;
import com.google.common.eventbus.Subscribe;
import com.google.common.util.concurrent.MoreExecutors;
import com.google.common.util.concurrent.ThreadFactoryBuilder;
import com.google.devtools.build.lib.actions.PackageRoots;
import com.google.devtools.build.lib.analysis.AnalysisPhaseCompleteEvent;
import com.google.devtools.build.lib.buildtool.SymlinkForest;
import com.google.devtools.build.lib.buildtool.SymlinkForest.SymlinkPlantingException;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.TopLevelTargetReadyForSymlinkPlanting;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.Root;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import javax.annotation.Nullable;
import javax.annotation.concurrent.GuardedBy;

/**
 * An implementation of PackageRoots that allows incremental updating of the packageRootsMap.
 *
 * <p>This class is also in charge of planting the necessary symlinks.
 */
public class IncrementalPackageRoots implements PackageRoots {
  // This work is I/O bound: set the parallelism to something similar to the default number of
  // loading threads.
  private static final int SYMLINK_PLANTING_PARALLELISM = 200;

  // We only keep track of PackageIdentifier from external repos here as a memory optimization:
  // packages belong to the main repository all share the same root, which is singleSourceRoot.
  private final Map<PackageIdentifier, Root> threadSafeExternalRepoPackageRootsMap;

  @GuardedBy("stateLock")
  @Nullable
  private Set<NestedSet.Node> donePackages = new HashSet<>();

  // Only tracks symlinks of the main repository planted after the first eager planting wave.
  @GuardedBy("stateLock")
  private final Set<Path> lazilyPlantedSymlinks = new HashSet<>();

  @GuardedBy("stateLock")
  private final Set<RepositoryName> attemptedExternalRepositories = new HashSet<>();

  private final Object stateLock = new Object();
  private final Path execroot;
  private final Root singleSourceRoot;
  private final String prefix;

  private final IgnoredSubdirectories ignoredPaths;

  private final boolean allowExternalRepositories;
  private final boolean createOutputPath;
  @Nullable private EventBus eventBus;
  @Nullable private final PackageRootLookup fallbackPackageRootLookup;

  // "maybe" because some conflicts in a case-insensitive FS may not be in a case-sensitive one.
  private ImmutableSet<String> maybeConflictingBaseNamesLowercase = ImmutableSet.of();

  private IncrementalPackageRoots(
      Path execroot,
      Root singleSourceRoot,
      EventBus eventBus,
      String prefix,
      IgnoredSubdirectories ignoredPaths,
      boolean allowExternalRepositories,
      boolean createOutputPath,
      @Nullable PackageRootLookup fallbackPackageRootLookup) {
    this.threadSafeExternalRepoPackageRootsMap = new ConcurrentHashMap<>();
    this.execroot = execroot;
    this.singleSourceRoot = singleSourceRoot;
    this.prefix = prefix;
    this.ignoredPaths = ignoredPaths;
    this.eventBus = eventBus;
    this.allowExternalRepositories = allowExternalRepositories;
    this.createOutputPath = createOutputPath;
    this.fallbackPackageRootLookup = fallbackPackageRootLookup;
  }

  public static IncrementalPackageRoots createAndRegisterToEventBus(
      Path execroot,
      Root singleSourceRoot,
      EventBus eventBus,
      String prefix,
      IgnoredSubdirectories ignoredSubdirectories,
      boolean allowExternalRepositories) {
    return createAndRegisterToEventBus(
        execroot,
        singleSourceRoot,
        eventBus,
        prefix,
        ignoredSubdirectories,
        allowExternalRepositories,
        /* fallbackPackageRootLookup= */ null);
  }

  public static IncrementalPackageRoots createAndRegisterToEventBus(
      Path execroot,
      Root singleSourceRoot,
      EventBus eventBus,
      String prefix,
      IgnoredSubdirectories ignoredSubdirectories,
      boolean allowExternalRepositories,
      @Nullable PackageRootLookup fallbackPackageRootLookup) {
    return createAndRegisterToEventBus(
        execroot,
        singleSourceRoot,
        eventBus,
        prefix,
        ignoredSubdirectories,
        allowExternalRepositories,
        /* createOutputPath= */ true,
        fallbackPackageRootLookup);
  }

  /**
   * Creates an {@link IncrementalPackageRoots} and registers it to the given event bus.
   *
   * @param createOutputPath whether to create the output path below the execroot before planting
   *     symlinks. Pass false if the output service doesn't keep the output path on disk.
   */
  public static IncrementalPackageRoots createAndRegisterToEventBus(
      Path execroot,
      Root singleSourceRoot,
      EventBus eventBus,
      String prefix,
      IgnoredSubdirectories ignoredSubdirectories,
      boolean allowExternalRepositories,
      boolean createOutputPath,
      @Nullable PackageRootLookup fallbackPackageRootLookup) {
    IncrementalPackageRoots incrementalPackageRoots =
        new IncrementalPackageRoots(
            execroot,
            singleSourceRoot,
            eventBus,
            prefix,
            ignoredSubdirectories,
            allowExternalRepositories,
            createOutputPath,
            fallbackPackageRootLookup);
    eventBus.register(incrementalPackageRoots);
    return incrementalPackageRoots;
  }

  /**
   * Eagerly plant the symlinks to the directories under the single source root. It's possible that
   * there's a conflict when we plant symlinks eagerly. In that case, we skip planting the
   * conflicting symlinks eagerly and wait until later in the build to see which of the conflicting
   * dir we actually need.
   *
   * <p>Eagerly planting the symlinks is much cheaper, hence we'd like to do it as much as possible
   * and only resort to the other route when really necessary.
   *
   * <p>Example: when we plant symlinks in a case-insensitive FS, "foo" and "Foo" would conflict:
   *
   * <pre>
   * /sourceroot
   *    ├── noclash
   *    ├── foo
   *    └── Foo
   *
   * /execroot
   *    ├── noclash -> /sourceroot/noclash
   *    ├── foo -> /sourceroot/foo
   *    └── Foo (clashing with foo in a case-insensitive FS)
   * </pre>
   *
   * We'd plant the symlink to "noclash" first, then wait to see whether we need "foo" or "Foo". If
   * we end up needing both, throw an error. See {@link #recursiveRegisterAndPlantMissingSymlinks}.
   *
   * <p>The same applies to a source entry that the file system maps onto a directory Bazel owns in
   * the execroot, e.g. "External" onto "external": it is only planted if needed, which then fails.
   */
  public void eagerlyPlantSymlinksToSingleSourceRoot() throws AbruptExitException {
    try {
      maybeConflictingBaseNamesLowercase =
          SymlinkForest.eagerlyPlantSymlinkForestSinglePackagePath(
              execroot, singleSourceRoot.asPath(), prefix, ignoredPaths, createOutputPath);
    } catch (IOException e) {
      throwAbruptExitException(e);
    }
  }

  /** There is currently no use case for this method, and it should not be called. */
  @Override
  public ImmutableMap<PackageIdentifier, Root> getPackageRootsMap() {
    throw new UnsupportedOperationException(
        "IncrementalPackageRoots does not provide the package roots map directly.");
  }

  /**
   * Returns a lookup function for package roots.
   *
   * <p>For packages in the main repository, the lookup unconditionally returns {@link
   * #singleSourceRoot}.
   *
   * <p>For external repositories, the lookup consults {@link
   * #threadSafeExternalRepoPackageRootsMap} and falls back to {@code fallbackPackageRootLookup} if
   * present. Both are required:
   *
   * <ol>
   *   <li>Why {@code fallbackPackageRootLookup} is necessary: External packages evaluated in
   *       earlier builds or retained across an analysis cache discard (such as toolchains whose
   *       transitive package metadata was cleared to save heap memory) may not be included in the
   *       current build's {@link TopLevelTargetReadyForSymlinkPlanting} events. The fallback
   *       queries Skyframe's graph directly to recover roots for any completed {@code PackageValue}
   *       nodes.
   *   <li>Why {@link #threadSafeExternalRepoPackageRootsMap} cannot be replaced:
   *       <ul>
   *         <li>In memory-saving modes (e.g. {@code --notrack_incremental_state} or node dropping),
   *             Skyframe may discard {@code PackageValue} nodes before or during execution. Storing
   *             roots during analysis symlink planting preserves them throughout execution.
   *         <li>It acts as a fast thread-safe cache for concurrent action execution (e.g. parallel
   *             C++ header discovery), avoiding repeated lookups against Skyframe's node graph.
   *             Successful fallback lookups are memoized into this map via {@code putIfAbsent}.
   *       </ul>
   * </ol>
   */
  @Override
  public PackageRootLookup getPackageRootLookup() {
    return packageId -> {
      if (packageId.getRepository().isMain()) {
        return singleSourceRoot;
      }
      Root root = threadSafeExternalRepoPackageRootsMap.get(packageId);
      if (root != null) {
        return root;
      }
      if (fallbackPackageRootLookup != null) {
        root = fallbackPackageRootLookup.getRootForPackage(packageId);
        if (root != null) {
          threadSafeExternalRepoPackageRootsMap.putIfAbsent(packageId, root);
          return root;
        }
      }
      return null;
    };
  }

  // Intentionally don't allow concurrent events here to prevent a race condition between planting
  // a symlink and starting an action that requires that symlink. This race condition is possible
  // because of the various memoizations we use to avoid repeated work.
  @Subscribe
  public void lazilyPlantSymlinks(TopLevelTargetReadyForSymlinkPlanting event)
      throws AbruptExitException {
    // Hold the lock until all symlinks are planted, so that none is planted after a shutdown.
    synchronized (stateLock) {
      if (donePackages == null) {
        return;
      }
      if (!allowExternalRepositories && maybeConflictingBaseNamesLowercase.isEmpty()) {
        return;
      }
      Map<RepositoryName, Path> newRepositories = new HashMap<>();
      List<Exception> failures = Collections.synchronizedList(new ArrayList<>());
      recursiveRegisterAndPlantMissingSymlinks(
          event.transitivePackagesForSymlinkPlanting(), newRepositories, failures);
      plantSymlinksToExternalRepositories(newRepositories, failures);
      if (!failures.isEmpty()) {
        throwAbruptExitException(failures.getFirst());
      }
    }
  }

  @Subscribe
  public void analysisFinished(AnalysisPhaseCompleteEvent unused) {
    shutdown();
  }

  /**
   * Records the roots of the packages and plants the symlinks in the main repository that couldn't
   * be planted in the initial eager planting wave because of potential conflicts.
   *
   * <p>Adds the external repositories that no event has needed so far to {@code newRepositories}.
   */
  @GuardedBy("stateLock")
  private void recursiveRegisterAndPlantMissingSymlinks(
      NestedSet<Package.Metadata> packages,
      Map<RepositoryName, Path> newRepositories,
      List<Exception> failures) {
    // Optimization to prune subsequent traversals.
    // A false negative does not affect correctness.
    if (!donePackages.add(packages.toNode())) {
      return;
    }

    for (Package.Metadata pkg : packages.getLeaves()) {
      PackageIdentifier pkgId = pkg.packageIdentifier();
      if (isExternalRepository(pkgId)) {
        threadSafeExternalRepoPackageRootsMap.putIfAbsent(pkgId, pkg.sourceRoot());
        if (attemptedExternalRepositories.add(pkgId.getRepository())) {
          newRepositories.put(pkgId.getRepository(), pkg.sourceRoot().asPath());
        }
      } else if (!maybeConflictingBaseNamesLowercase.isEmpty()) {
        try {
          plantPotentiallyConflictingSymlink(pkgId);
        } catch (SymlinkPlantingException | RuntimeException e) {
          failures.add(e);
        }
      }
    }
    for (NestedSet<Package.Metadata> transitive : packages.getNonLeaves()) {
      recursiveRegisterAndPlantMissingSymlinks(transitive, newRepositories, failures);
    }
  }

  @GuardedBy("stateLock")
  private void plantPotentiallyConflictingSymlink(PackageIdentifier pkgId)
      throws SymlinkPlantingException {
    String originalBaseName = pkgId.getTopLevelDir();
    String baseNameLowercase = Ascii.toLowerCase(originalBaseName);

    // As Skymeld only supports single package path at the moment, we only seek to symlink to
    // the top-level dir i.e. what's directly under the source root.
    Path link = execroot.getRelative(originalBaseName);
    Path target = singleSourceRoot.getRelative(originalBaseName);

    if (originalBaseName.isEmpty()
        || !maybeConflictingBaseNamesLowercase.contains(baseNameLowercase)
        || !SymlinkForest.symlinkShouldBePlanted(prefix, ignoredPaths, originalBaseName, target)) {
      // We should have already eagerly planted a symlink for this, or there's nothing to do.
      return;
    }

    if (lazilyPlantedSymlinks.add(link)) {
      SymlinkForest.plantPotentiallyConflictingSymlink(link, target);
    }
  }

  private void plantSymlinksToExternalRepositories(
      Map<RepositoryName, Path> repositories, List<Exception> failures) {
    if (repositories.isEmpty()) {
      return;
    }
    ExecutorService executor =
        repositories.size() == 1
            ? MoreExecutors.newDirectExecutorService()
            : Executors.newFixedThreadPool(
                SYMLINK_PLANTING_PARALLELISM,
                new ThreadFactoryBuilder().setNameFormat("Non-eager Symlink planter %d").build());
    try {
      repositories.forEach(
          (repository, source) ->
              executor.execute(
                  () -> {
                    try {
                      SymlinkForest.plantSingleSymlinkForExternalRepo(
                          repository, source, execroot, new HashSet<>());
                    } catch (IOException | RuntimeException e) {
                      failures.add(e);
                    }
                  }));
    } finally {
      executor.shutdown();
      // Later events don't try these symlinks again, so finish them even if interrupted.
      awaitTerminationUninterruptibly(executor);
    }
  }

  private static void throwAbruptExitException(Exception e) throws AbruptExitException {
    throw new AbruptExitException(
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("Failed to prepare the symlink forest: " + e)
                .setSymlinkForest(
                    FailureDetails.SymlinkForest.newBuilder()
                        .setCode(FailureDetails.SymlinkForest.Code.CREATION_FAILED))
                .build()),
        e);
  }

  private static boolean isExternalRepository(PackageIdentifier pkgId) {
    return !pkgId.getRepository().isMain();
  }

  /**
   * Drops the intermediate states and stop receiving new events.
   *
   * <p>This essentially makes this instance read-only. Should be called when and only when all
   * analysis work is done in the build to free up some memory.
   */
  public void shutdown() {
    // This instance is retained after a build via ArtifactFactory, so it's important that we remove
    // the reference to the eventBus here for it to be GC'ed.
    if (eventBus != null) {
      eventBus.unregister(this);
      eventBus = null;
    }
    synchronized (stateLock) {
      donePackages = null;
      lazilyPlantedSymlinks.clear();
      attemptedExternalRepositories.clear();
      maybeConflictingBaseNamesLowercase = ImmutableSet.of();
    }
  }
}
