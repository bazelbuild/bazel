// Copyright 2016 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.buildtool;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Ascii;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadSafe;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Optional;
import java.util.Set;
import javax.annotation.Nullable;

/** Creates a symlink forest based on a package path map. */
public class SymlinkForest {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final ImmutableMap<PackageIdentifier, Root> packageRoots;
  private final Path execroot;
  private final String prefix;
  private final boolean createOutputPath;

  /**
   * Constructor for a symlink forest creator; does not perform any i/o.
   *
   * <p>Use {@link #plantSymlinkForest()} to actually create the symlink forest.
   *
   * @param packageRoots source package roots to which to create symlinks
   * @param execroot path where to plant the symlink forest
   * @param productName {@code BlazeRuntime#getProductName()}
   */
  public SymlinkForest(
      ImmutableMap<PackageIdentifier, Root> packageRoots, Path execroot, String productName) {
    this(packageRoots, execroot, productName, /* createOutputPath= */ true);
  }

  /**
   * Constructor for a symlink forest creator; does not perform any i/o.
   *
   * <p>Use {@link #plantSymlinkForest()} to actually create the symlink forest.
   *
   * @param packageRoots source package roots to which to create symlinks
   * @param execroot path where to plant the symlink forest
   * @param productName {@code BlazeRuntime#getProductName()}
   * @param createOutputPath whether to create the output path below the execroot before planting
   *     symlinks. Pass false if the output service doesn't keep the output path on disk.
   */
  public SymlinkForest(
      ImmutableMap<PackageIdentifier, Root> packageRoots,
      Path execroot,
      String productName,
      boolean createOutputPath) {
    this.packageRoots = packageRoots;
    this.execroot = execroot;
    this.prefix = productName + "-";
    this.createOutputPath = createOutputPath;
  }

  /**
   * Returns the longest prefix from a given set of 'prefixes' that are contained in 'path'. I.e the
   * closest ancestor directory containing path. Returns null if none found.
   *
   * @param path
   * @param prefixes
   */
  @VisibleForTesting
  @Nullable
  static PackageIdentifier longestPathPrefix(
      PackageIdentifier path, Set<PackageIdentifier> prefixes) {
    for (int i = path.getPackageFragment().segmentCount(); i >= 0; i--) {
      PackageIdentifier prefix = createInRepo(path, path.getPackageFragment().subFragment(0, i));
      if (prefixes.contains(prefix)) {
        return prefix;
      }
    }
    return null;
  }

  /**
   * Delete all dir trees under a given 'dir' that don't start with a given 'prefix', and is not
   * special case of not symlinked to exec root directories (those directories are special case of
   * output roots, so they must be kept before commands). Does not follow any symbolic links.
   */
  @VisibleForTesting
  @ThreadSafe
  static void deleteTreesBelowNotPrefixed(Path dir, String prefix) throws IOException {
    for (Path p : dir.getDirectoryEntries()) {
      if (p.getBaseName().startsWith(prefix)) {
        continue;
      }

      p.deleteTree();
    }
  }

  private void plantSymlinkForExternalRepo(
      ImmutableList.Builder<Path> plantedSymlinks,
      RepositoryName repository,
      Path source,
      Set<Path> externalRepoLinks)
      throws IOException {
    Optional<Path> plantedSymlink =
        plantSingleSymlinkForExternalRepo(repository, source, execroot, externalRepoLinks);
    plantedSymlink.ifPresent(plantedSymlinks::add);
  }

  private void plantSymlinkForestWithFullMainRepository(
      ImmutableList.Builder<Path> plantedSymlinks, Path mainRepoRoot) throws IOException {
    // For the main repo top-level directory, generate symlinks to everything in the directory
    // instead of the directory itself.
    for (Path target : mainRepoRoot.getDirectoryEntries()) {
      String baseName = target.getBaseName();
      Path execPath = execroot.getRelative(baseName);
      // Entries that collide with a directory created by createReservedDirectories are skipped:
      // plantSymlinkForest has already failed if a requested package is below one of them.
      if (symlinkShouldBePlanted(prefix, baseName, target)
          && createSymbolicLinkIfAbsent(execPath, target)) {
        plantedSymlinks.add(execPath);
        // TODO(jingwen-external): is this creating execroot/io_bazel/external?
      }
    }
  }

  private void plantSymlinkForestWithPartialMainRepository(
      ImmutableList.Builder<Path> plantedSymlinks, Map<Path, Path> mainRepoLinks)
      throws IOException, AbruptExitException {
    for (Entry<Path, Path> entry : mainRepoLinks.entrySet()) {
      Path link = entry.getKey();
      Path target = entry.getValue();
      link.createSymbolicLink(target);
      plantedSymlinks.add(link);
    }
  }

  private void plantSymlinkForestMultiPackagePath(
      ImmutableList.Builder<Path> plantedSymlinks,
      Map<PackageIdentifier, Root> packageRootsForMainRepo)
      throws IOException {
    // Packages come from exactly one root, but their shared ancestors may come from more.
    Map<PackageIdentifier, Set<Root>> dirRootsMap = new HashMap<>();
    // Elements in this list are added so that parents come before their children.
    ArrayList<PackageIdentifier> dirsParentsFirst = new ArrayList<>();
    for (Entry<PackageIdentifier, Root> entry : packageRootsForMainRepo.entrySet()) {
      PackageIdentifier pkgId = entry.getKey();
      Root pkgRoot = entry.getValue();
      ArrayList<PackageIdentifier> newDirs = new ArrayList<>();
      for (PathFragment fragment = pkgId.getPackageFragment();
          !fragment.isEmpty();
          fragment = fragment.getParentDirectory()) {
        PackageIdentifier dirId = createInRepo(pkgId, fragment);
        Set<Root> roots = dirRootsMap.get(dirId);
        if (roots == null) {
          roots = new HashSet<>();
          dirRootsMap.put(dirId, roots);
          newDirs.add(dirId);
        }
        roots.add(pkgRoot);
      }
      Collections.reverse(newDirs);
      dirsParentsFirst.addAll(newDirs);
    }
    // Now add in roots for all non-pkg dirs that are in between two packages, and missed above.
    for (PackageIdentifier dir : dirsParentsFirst) {
      if (!packageRootsForMainRepo.containsKey(dir)) {
        PackageIdentifier pkgId = longestPathPrefix(dir, packageRootsForMainRepo.keySet());
        if (pkgId != null) {
          dirRootsMap.get(dir).add(packageRootsForMainRepo.get(pkgId));
        }
      }
    }
    // Create output dirs for all dirs that have more than one root and need to be split.
    for (PackageIdentifier dir : dirsParentsFirst) {
      if (!dir.getRepository().isMain()) {
        execroot.getRelative(dir.getRepository().getExecPath()).createDirectoryAndParents();
      }
      if (dirRootsMap.get(dir).size() > 1) {
        logger.atFiner().log("mkdir %s", execroot.getRelative(dir.getExecPath()));
        execroot.getRelative(dir.getExecPath()).createDirectoryAndParents();
      }
    }

    // Make dir links for single rooted dirs.
    for (PackageIdentifier dir : dirsParentsFirst) {
      Set<Root> roots = dirRootsMap.get(dir);
      // Simple case of one root for this dir.
      if (roots.size() == 1) {
        PathFragment parent = dir.getPackageFragment().getParentDirectory();
        if (!parent.isEmpty() && dirRootsMap.get(createInRepo(dir, parent)).size() == 1) {
          continue; // skip--an ancestor will link this one in from above
        }
        // This is the top-most dir that can be linked to a single root. Make it so.
        Root root = roots.iterator().next(); // lone root in set
        Path link = execroot.getRelative(dir.getExecPath());
        logger.atFiner().log("ln -s %s %s", root.getRelative(dir.getSourceRoot()), link);
        link.createSymbolicLink(root.getRelative(dir.getSourceRoot()));
        plantedSymlinks.add(link);
      }
    }
    // Make links for dirs within packages, skip parent-only dirs.
    for (PackageIdentifier dir : dirsParentsFirst) {
      if (dirRootsMap.get(dir).size() > 1) {
        // If this dir is at or below a package dir, link in its contents.
        PackageIdentifier pkgId = longestPathPrefix(dir, packageRootsForMainRepo.keySet());
        if (pkgId != null) {
          Root root = packageRootsForMainRepo.get(pkgId);
          try {
            Path absdir = root.getRelative(dir.getSourceRoot());
            if (absdir.isDirectory()) {
              logger.atFiner().log(
                  "ln -s %s/* %s/", absdir, execroot.getRelative(dir.getSourceRoot()));
              for (Path target : absdir.getDirectoryEntries()) {
                PathFragment p = root.relativize(target);
                if (!dirRootsMap.containsKey(createInRepo(pkgId, p))) {
                  execroot.getRelative(p).createSymbolicLink(target);
                  plantedSymlinks.add(execroot.getRelative(p));
                }
              }
            } else {
              logger.atFine().log("Symlink planting skipping dir '%s'", absdir);
            }
          } catch (IOException e) {
            // TODO(arostovtsev): Why are we swallowing the IOException here instead of letting it
            // be thrown?
            logger.atWarning().withCause(e).log(
                "I/O error while planting symlinks to contents of '%s'",
                root.getRelative(dir.getSourceRoot()));
          }
          // Otherwise its just an otherwise empty common parent dir.
        }
      }
    }

    for (Entry<PackageIdentifier, Root> entry : packageRootsForMainRepo.entrySet()) {
      PackageIdentifier pkgId = entry.getKey();
      if (!pkgId.getPackageFragment().equals(PathFragment.EMPTY_FRAGMENT)) {
        continue;
      }
      Path execrootDirectory = execroot.getRelative(pkgId.getExecPath());
      // If there were no subpackages, this directory might not exist yet.
      if (!execrootDirectory.exists()) {
        execrootDirectory.createDirectoryAndParents();
      }
      // For the top-level directory, generate symlinks to everything in the directory instead of
      // the directory itself.
      Path sourceDirectory = entry.getValue().getRelative(pkgId.getSourceRoot());
      for (Path target : sourceDirectory.getDirectoryEntries()) {
        String baseName = target.getBaseName();
        Path execPath = execrootDirectory.getRelative(baseName);
        // Create any links that don't exist yet and don't start with bazel- or conflict with
        // external/.
        if (symlinkShouldBePlanted(prefix, baseName, target)
            && !execPath.exists(Symlinks.NOFOLLOW)) {
          execPath.createSymbolicLink(target);
          plantedSymlinks.add(execPath);
        }
      }
    }
  }

  /**
   * Performs the filesystem operations to plant the symlink forest.
   *
   * @return the symlinks that have been planted
   */
  public ImmutableList<Path> plantSymlinkForest() throws IOException, AbruptExitException {
    deleteTreesBelowNotPrefixed(execroot, prefix);
    createReservedDirectories(execroot, prefix, createOutputPath);

    boolean shouldLinkAllTopLevelItems = false;
    Map<Path, Path> mainRepoLinks = new LinkedHashMap<>();
    Set<Root> mainRepoRoots = new LinkedHashSet<>();
    Set<Path> externalRepoLinks = new LinkedHashSet<>();
    Map<PackageIdentifier, Root> packageRootsForMainRepo = new LinkedHashMap<>();
    ImmutableList.Builder<Path> plantedSymlinks = ImmutableList.builder();

    for (Entry<PackageIdentifier, Root> entry : packageRoots.entrySet()) {
      PackageIdentifier pkgId = entry.getKey();
      if (pkgId.equals(LabelConstants.EXTERNAL_PACKAGE_IDENTIFIER)) {
        // //external is a virtual package regardless , don't add it to the symlink tree.
        // Subpackages of //external, like //external/foo, are fine though.
        continue;
      }
      RepositoryName repository = pkgId.getRepository();
      if (repository.isMain()) {
        // For single root (single package path) case:
        // If root package of the main repo is required, we record the main repo root so that
        // we can later link everything under the main repo's top-level directory.
        // If root package of the main repo is not required, we only record links for
        // directories under the top-level directory that are used in required packages.
        if (pkgId.getPackageFragment().equals(PathFragment.EMPTY_FRAGMENT)) {
          shouldLinkAllTopLevelItems = true;
        } else {
          String baseName = pkgId.getPackageFragment().getSegment(0);
          Path sourcePath = entry.getValue().getRelative(pkgId.getTopLevelDir());
          if (!symlinkShouldBePlanted(prefix, baseName, sourcePath)) {
            // Ignore directories that start with the product prefix (e.g., bazel-) or conflict
            // with the external repository directory (external/).
            continue;
          }
          Path execrootLink = execroot.getRelative(baseName);
          mainRepoLinks.putIfAbsent(execrootLink, sourcePath);
        }

        // Record the root of the packages and main repo packages.
        mainRepoRoots.add(entry.getValue());
        packageRootsForMainRepo.put(entry.getKey(), entry.getValue());
      } else {
        plantSymlinkForExternalRepo(
            plantedSymlinks, repository, entry.getValue().asPath(), externalRepoLinks);
      }
    }

    // No main repo symlinks have been planted yet, so the only entries in the execroot are the ones
    // Bazel owns. If one of the links below already exists, the file system has mapped its name
    // onto such an entry, e.g. External onto external on a case-insensitive file system. The
    // requested packages below it can't be made available in the execroot.
    for (Entry<Path, Path> link : mainRepoLinks.entrySet()) {
      if (link.getKey().exists(Symlinks.NOFOLLOW)) {
        throw new IOException(describePlantingFailure(link.getKey(), link.getValue()));
      }
    }

    // TODO(bazel-team): Bazel can find packages in multiple paths by specifying --package_paths,
    // we need a more complex algorithm to build execroot in that case. As --package_path will be
    // removed in the future, we should remove the plantSymlinkForestMultiPackagePath
    // implementation when --package_path is gone.
    if (mainRepoRoots.size() > 1) {
      plantSymlinkForestMultiPackagePath(plantedSymlinks, packageRootsForMainRepo);
    } else if (shouldLinkAllTopLevelItems) {
      Path mainRepoRoot = Iterables.getOnlyElement(mainRepoRoots).asPath();
      plantSymlinkForestWithFullMainRepository(plantedSymlinks, mainRepoRoot);
    } else {
      plantSymlinkForestWithPartialMainRepository(plantedSymlinks, mainRepoLinks);
    }

    logger.atInfo().log("Planted symlink forest in %s", execroot);
    return plantedSymlinks.build();
  }

  /**
   * Eagerly plant the symlinks from execroot to the source root provided by the single package path
   * of the current build. Only works with a single package path. Before planting the new symlinks,
   * remove all existing symlinks in execroot which don't match certain criteria.
   *
   * <p>It's possible to have a conflict here. For example when we plant symlinks form a
   * case-insensitive FS to a case-sensitive one. On a case-insensitive file system, an entry can
   * also conflict with a directory Bazel owns, such as {@code External} with {@code external}.
   * Conflicting entries aren't planted and should be planted lazily with {@link
   * #plantPotentiallyConflictingSymlink} once it is known whether they are needed.
   *
   * @return a set of potentially conflicting baseNames, all in lowercase.
   */
  public static ImmutableSet<String> eagerlyPlantSymlinkForestSinglePackagePath(
      Path execroot, Path sourceRoot, String prefix, IgnoredSubdirectories ignoredPaths)
      throws IOException {
    return eagerlyPlantSymlinkForestSinglePackagePath(
        execroot, sourceRoot, prefix, ignoredPaths, /* createOutputPath= */ true);
  }

  /**
   * Like {@link #eagerlyPlantSymlinkForestSinglePackagePath(Path, Path, String,
   * IgnoredSubdirectories)}, but only creates the output path below the execroot if {@code
   * createOutputPath} is true. Pass false if the output service doesn't keep the output path on
   * disk.
   */
  public static ImmutableSet<String> eagerlyPlantSymlinkForestSinglePackagePath(
      Path execroot,
      Path sourceRoot,
      String prefix,
      IgnoredSubdirectories ignoredPaths,
      boolean createOutputPath)
      throws IOException {
    deleteTreesBelowNotPrefixed(execroot, prefix);
    createReservedDirectories(execroot, prefix, createOutputPath);

    Map<String, List<Path>> symlinkBaseNameToTargets = new HashMap<>();
    Set<String> potentiallyConflictingBaseNamesLowercase = new HashSet<>();
    for (Path target : sourceRoot.getDirectoryEntries()) {
      String baseNameLowercase = Ascii.toLowerCase(target.getBaseName());
      symlinkBaseNameToTargets
          .computeIfAbsent(baseNameLowercase, x -> new ArrayList<>())
          .add(target);
    }

    for (Entry<String, List<Path>> entry : symlinkBaseNameToTargets.entrySet()) {
      var baseNameLowercase = entry.getKey();
      var targets = entry.getValue();
      // Easy case: there's no clashing expected. Just plant with the ORIGINAL base name.
      if (targets.size() == 1) {
        Path target = Iterables.getOnlyElement(targets);
        String originalBaseName = target.getBaseName();
        Path link = execroot.getRelative(originalBaseName);
        if (symlinkShouldBePlanted(prefix, ignoredPaths, originalBaseName, target)
            && !createSymbolicLinkIfAbsent(link, target)) {
          // The file system mapped the name onto a directory created by createReservedDirectories.
          potentiallyConflictingBaseNamesLowercase.add(baseNameLowercase);
        }
      } else {
        potentiallyConflictingBaseNamesLowercase.add(baseNameLowercase);
      }
    }
    return ImmutableSet.copyOf(potentiallyConflictingBaseNamesLowercase);
  }

  static boolean symlinkShouldBePlanted(String prefix, String baseName, Path target) {
    return symlinkShouldBePlanted(prefix, IgnoredSubdirectories.EMPTY, baseName, target);
  }

  public static boolean symlinkShouldBePlanted(
      String prefix, IgnoredSubdirectories ignoredSubdirectories, String baseName, Path target) {
    // Create any links that don't start with bazel-, and ignore external/ directory if
    // user has it in the source tree because it conflicts with external repository location.
    return !baseName.startsWith(prefix)
        && ignoredSubdirectories.matchingEntry(target.asFragment().toRelative()) == null
        && !baseName.equals(LabelConstants.EXTERNAL_PATH_PREFIX.getBaseName());
  }

  /**
   * Creates the directories that Bazel owns directly below the execroot before any symlinks to the
   * main repository are planted.
   *
   * <p>On a case-insensitive file system, a top-level source entry such as {@code External} or
   * {@code Bazel-out} refers to the same execroot entry as {@code external} or {@code bazel-out}.
   * If it were planted first, Bazel would later follow the symlink and write external repository
   * links or outputs into the source tree. With Bazel's directories in place, the entry already
   * exists when it is about to be planted, which callers treat as a conflict. This requires no
   * knowledge of whether the file system is case-insensitive.
   *
   * <p>The output path is only created if {@code createOutputPath} is true. Output services that
   * don't keep the output path on disk rely on it not being created here.
   */
  private static void createReservedDirectories(
      Path execroot, String prefix, boolean createOutputPath) throws IOException {
    // Fails if anything other than a directory, including a symlink, is in the way.
    execroot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX).createDirectory();
    if (!createOutputPath) {
      return;
    }
    // See BlazeDirectories#getRelativeOutputPath. Keep an existing entry, which an OutputService
    // may have replaced with a symlink.
    Path outputPath = execroot.getChild(prefix + "out");
    if (!outputPath.exists(Symlinks.NOFOLLOW)) {
      outputPath.createDirectory();
    }
  }

  /**
   * Creates {@code link} pointing to {@code target}, unless an entry already exists at {@code
   * link}.
   *
   * @return whether the link was created
   */
  private static boolean createSymbolicLinkIfAbsent(Path link, Path target) throws IOException {
    try {
      link.createSymbolicLink(target);
      return true;
    } catch (IOException e) {
      if (link.exists(Symlinks.NOFOLLOW)) {
        return false;
      }
      throw e;
    }
  }

  /**
   * Plants a symlink for a top-level entry of the main repository that {@link
   * #eagerlyPlantSymlinkForestSinglePackagePath} reported as potentially conflicting.
   *
   * @throws SymlinkPlantingException if the symlink can't be created, e.g. because the file system
   *     considers an existing entry in the execroot to have the same name
   */
  public static void plantPotentiallyConflictingSymlink(Path link, Path target)
      throws SymlinkPlantingException {
    try {
      link.createSymbolicLink(target);
    } catch (IOException e) {
      throw new SymlinkPlantingException(describePlantingFailure(link, target), e);
    }
  }

  private static String describePlantingFailure(Path link, Path target) {
    String message = String.format("Failed to plant a symlink: %s -> %s", link, target);
    try {
      FileStatus status = link.statIfFound(Symlinks.NOFOLLOW);
      if (status == null) {
        return message;
      }
      if (status.isSymbolicLink()) {
        // If the link already exists, it must mean that we're planting from a case-insensitive
        // file system and this is a legitimate conflict.
        // TODO(b/295300378) We technically can go deeper here and try to create the subdirs to try
        // to resolve the conflict, but the complexity isn't worth it at the moment and the
        // non-skymeld code path isn't doing any better. Revisit if necessary.
        PathFragment existingTarget = link.readSymbolicLink();
        if (!existingTarget.equals(target.asFragment())) {
          message +=
              String.format(
                  ". Found an existing conflicting symlink: %s -> %s", link, existingTarget);
        }
      } else {
        // Only the directories created by createReservedDirectories aren't symlinks.
        String existingName = findEntryWithNodeId(link.getParentDirectory(), status.getNodeId());
        message +=
            existingName != null
                ? String.format(
                    ". The file system treats '%s' and the existing directory '%s' in the"
                        + " execroot as the same name",
                    link.getBaseName(), existingName)
                : String.format(
                    ". The file system treats '%s' as the name of an existing directory in the"
                        + " execroot",
                    link.getBaseName());
        message +=
            String.format(
                ", which happens if it is case-insensitive. Rename '%s' to build the packages below"
                    + " it.",
                target);
      }
    } catch (IOException e) {
      // Report what we know.
    }
    return message;
  }

  /**
   * Returns the name of the entry in {@code dir} that has the given node ID, or null if there is
   * none or the file system doesn't provide node IDs.
   */
  @Nullable
  private static String findEntryWithNodeId(Path dir, long nodeId) throws IOException {
    // The file system may not support node IDs.
    // TODO(fmeum): Add support for Windows.
    if (nodeId == -1) {
      return null;
    }
    for (Path entry : dir.getDirectoryEntries()) {
      FileStatus status = entry.statIfFound(Symlinks.NOFOLLOW);
      if (status != null && status.getNodeId() == nodeId) {
        return entry.getBaseName();
      }
    }
    return null;
  }

  /**
   * Performs the planting of a symlink to an external repository.
   *
   * @return the planted symlink, or an empty optional if nothing was planted.
   */
  @CanIgnoreReturnValue
  public static Optional<Path> plantSingleSymlinkForExternalRepo(
      RepositoryName repository,
      Path source,
      Path execroot,
      Set<Path> alreadyPlantedExternalRepoLinks)
      throws IOException {
    // For external repositories, create one symlink to each external repository
    // directory.
    // From <output_base>/execroot/<main repo name>/external/<external repo name>
    // to   <output_base>/external/<external repo name>
    Path execrootLink = execroot.getRelative(repository.getExecPath());

    if (alreadyPlantedExternalRepoLinks.contains(execrootLink)) {
      return Optional.empty();
    }
    execroot.createDirectoryAndParents();
    // Use createDirectory() rather than createDirectoryAndParents() so an existing symlink at
    // <execroot>/external is rejected instead of followed into another directory.
    execroot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX).createDirectory();
    // Prevent re-creating existing symlinks.
    if (!alreadyPlantedExternalRepoLinks.add(execrootLink)) {
      return Optional.empty();
    }
    execrootLink.createSymbolicLink(source);
    return Optional.of(execrootLink);
  }

  private static PackageIdentifier createInRepo(
      PackageIdentifier repo, PathFragment packageFragment) {
    return PackageIdentifier.create(repo.getRepository(), packageFragment);
  }

  /** Checked exception for issues with Symlink planting. */
  public static class SymlinkPlantingException extends Exception {
    public SymlinkPlantingException(String msg, IOException e) {
      super(msg, e);
    }
  }
}
