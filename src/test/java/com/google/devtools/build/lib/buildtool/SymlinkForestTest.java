// Copyright 2019 The Bazel Authors. All rights reserved.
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
//
package com.google.devtools.build.lib.buildtool;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;

import com.google.common.base.Ascii;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.cmdline.LabelSyntaxException;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.CaseInsensitiveFileSystem;
import java.io.IOException;
import java.util.HashSet;
import java.util.Set;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link SymlinkForest}. */
@RunWith(JUnit4.class)
public class SymlinkForestTest {
  private FileSystem fileSystem;

  private Path topDir;
  private Path file1;
  private Path file2;
  private Path aDir;

  // The execution root.
  private Path linkRoot;

  @Before
  public final void initializeFileSystem() throws Exception {
    ManualClock clock = new ManualClock();
    fileSystem = new InMemoryFileSystem(clock, DigestHashFunction.SHA256);
    linkRoot = fileSystem.getPath("/linkRoot");
    linkRoot.createDirectoryAndParents();
  }

  /*
   * Build a directory tree that looks like:
   *   top-dir/
   *     file-1
   *     file-2
   *     a-dir/
   *       file-3
   *       inner-dir/
   *         link-1 => file-4
   *         dir-link => b-dir
   *   file-4
   */
  private void createTestDirectoryTree() throws IOException {
    topDir = fileSystem.getPath("/top-dir");
    file1 = fileSystem.getPath("/top-dir/file-1");
    file2 = fileSystem.getPath("/top-dir/file-2");
    aDir = fileSystem.getPath("/top-dir/a-dir");
    Path bDir = fileSystem.getPath("/top-dir/b-dir");
    Path file3 = fileSystem.getPath("/top-dir/a-dir/file-3");
    Path innerDir = fileSystem.getPath("/top-dir/a-dir/inner-dir");
    Path link1 = fileSystem.getPath("/top-dir/a-dir/inner-dir/link-1");
    Path dirLink = fileSystem.getPath("/top-dir/a-dir/inner-dir/dir-link");
    Path file4 = fileSystem.getPath("/file-4");
    Path file5 = fileSystem.getPath("/top-dir/b-dir/file-5");

    topDir.createDirectory();
    FileSystemUtils.createEmptyFile(file1);
    FileSystemUtils.createEmptyFile(file2);
    aDir.createDirectory();
    bDir.createDirectory();
    FileSystemUtils.createEmptyFile(file3);
    innerDir.createDirectory();
    link1.createSymbolicLink(file4); // simple symlink
    dirLink.createSymbolicLink(bDir);
    FileSystemUtils.createEmptyFile(file4);
    FileSystemUtils.createEmptyFile(file5);
  }

  private static PathFragment longestPathPrefix(String path, String... prefixStrs) {
    ImmutableSet.Builder<PackageIdentifier> prefixes = ImmutableSet.builder();
    for (String prefix : prefixStrs) {
      prefixes.add(PackageIdentifier.createInMainRepo(prefix));
    }
    PackageIdentifier longest =
        SymlinkForest.longestPathPrefix(PackageIdentifier.createInMainRepo(path), prefixes.build());
    return longest != null ? longest.getPackageFragment() : null;
  }

  private static Root externalSourceRoot(Root outputBase, String repoName) {
    return Root.fromPath(
        outputBase
            .asPath()
            .getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION)
            .getRelative(repoName));
  }

  @Test
  public void testLongestPathPrefix() {
    PathFragment a = PathFragment.create("A");
    assertThat(longestPathPrefix("A/b", "A", "B")).isEqualTo(a); // simple parent
    assertThat(longestPathPrefix("A", "A", "B")).isEqualTo(a); // self
    assertThat(longestPathPrefix("A/B/c", "A", "A/B"))
        .isEqualTo(a.getRelative("B")); // want longest
    assertThat(longestPathPrefix("C/b", "A", "B")).isNull(); // not found in other parents
    assertThat(longestPathPrefix("A", "A/B", "B")).isNull(); // not found in child
    assertThat(longestPathPrefix("A/B/C/d/e/f.h", "A/B/C", "B/C/d"))
        .isEqualTo(a.getRelative("B/C"));
    assertThat(longestPathPrefix("A/f.h", "", "B/C/d")).isEqualTo(PathFragment.EMPTY_FRAGMENT);
  }

  @Test
  public void testDeleteTreesBelowNotPrefixed() throws IOException {
    createTestDirectoryTree();
    SymlinkForest.deleteTreesBelowNotPrefixed(topDir, "file-");
    assertThat(file1.exists()).isTrue();
    assertThat(file2.exists()).isTrue();
    assertThat(aDir.exists()).isFalse();
  }

  // Create same package under two different roots
  private static PackageIdentifier createPkg(Root rootA, Root rootB, String pkg)
      throws IOException {
    if (rootA != null) {
      rootA.getRelative(pkg).createDirectoryAndParents();
      FileSystemUtils.createEmptyFile(rootA.getRelative(pkg).getChild("file"));
    }
    if (rootB != null) {
      rootB.getRelative(pkg).createDirectoryAndParents();
      FileSystemUtils.createEmptyFile(rootB.getRelative(pkg).getChild("file"));
    }
    return PackageIdentifier.createInMainRepo(pkg);
  }

  // Create package for external repo
  private static PackageIdentifier createExternalPkg(Root root, String repo, String pkg)
      throws IOException, LabelSyntaxException {
    if (root != null) {
      Path repoRoot =
          root.getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION).getRelative(repo);
      repoRoot.getRelative(pkg).createDirectoryAndParents();
      FileSystemUtils.createEmptyFile(repoRoot.getRelative(pkg).getChild("file"));
    }
    return PackageIdentifier.create(RepositoryName.create(repo), PathFragment.create(pkg));
  }

  // Create package for main repo
  private static PackageIdentifier createMainPkg(Root repoRoot, String pkg)
      throws IOException, LabelSyntaxException {
    if (repoRoot != null) {
      repoRoot.getRelative(pkg).createDirectoryAndParents();
      FileSystemUtils.createEmptyFile(repoRoot.getRelative(pkg).getChild("file"));
    }
    return PackageIdentifier.createInMainRepo(PathFragment.create(pkg));
  }

  private static void assertLinksTo(Path fromRoot, Root toRoot, String relpart) throws IOException {
    assertLinksTo(fromRoot.getRelative(relpart), toRoot.getRelative(relpart));
  }

  private static void assertLinksTo(Path fromRoot, Path toRoot) throws IOException {
    assertWithMessage("stat: %s", fromRoot.stat()).that(fromRoot.isSymbolicLink()).isTrue();
    assertThat(fromRoot.readSymbolicLink()).isEqualTo(toRoot.asFragment());
  }

  private static void assertLinksToExternalRepo(Path fromRoot, Root toRoot, String repoName)
      throws IOException {
    assertLinksTo(
        fromRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX.getRelative(repoName)),
        toRoot.getRelative(LabelConstants.EXTERNAL_REPOSITORY_LOCATION).getRelative(repoName));
  }

  private static void assertIsDir(Path root, String relpart) throws IOException {
    assertThat(root.getRelative(relpart).isDirectory(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void testPlantLinkForestWithMultiplePackagePath() throws Exception {
    Root rootA = Root.fromPath(fileSystem.getPath("/A"));
    Root rootB = Root.fromPath(fileSystem.getPath("/B"));

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createPkg(rootA, rootB, "pkgA"), rootA)
            .put(createPkg(rootA, rootB, "dir1/pkgA"), rootA)
            .put(createPkg(rootA, rootB, "dir1/pkgB"), rootB)
            .put(createPkg(rootA, rootB, "dir2/pkg"), rootA)
            .put(createPkg(rootA, rootB, "dir2/pkg/pkg"), rootB)
            .put(createPkg(rootA, rootB, "pkgB"), rootB)
            .put(createPkg(rootA, rootB, "pkgB/dir/pkg"), rootA)
            .put(createPkg(rootA, rootB, "pkgB/pkg"), rootA)
            .put(createPkg(rootA, rootB, "pkgB/pkg/pkg"), rootA)
            .buildOrThrow();
    createPkg(rootA, rootB, "pkgB/dir"); // create a file in there

    Path linkRoot = fileSystem.getPath("/linkRoot");
    linkRoot.createDirectoryAndParents();
    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, rootA, "pkgA");
    assertIsDir(linkRoot, "dir1");
    assertLinksTo(linkRoot, rootA, "dir1/pkgA");
    assertLinksTo(linkRoot, rootB, "dir1/pkgB");
    assertIsDir(linkRoot, "dir2");
    assertIsDir(linkRoot, "dir2/pkg");
    assertLinksTo(linkRoot, rootA, "dir2/pkg/file");
    assertLinksTo(linkRoot, rootB, "dir2/pkg/pkg");
    assertIsDir(linkRoot, "pkgB");
    assertIsDir(linkRoot, "pkgB/dir");
    assertLinksTo(linkRoot, rootB, "pkgB/dir/file");
    assertLinksTo(linkRoot, rootA, "pkgB/dir/pkg");
    assertLinksTo(linkRoot, rootA, "pkgB/pkg");
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("pkgA"),
            linkRoot.getRelative("dir1/pkgA"),
            linkRoot.getRelative("dir1/pkgB"),
            linkRoot.getRelative("dir2/pkg/file"),
            linkRoot.getRelative("dir2/pkg/pkg"),
            linkRoot.getRelative("pkgB/file"),
            linkRoot.getRelative("pkgB/dir/file"),
            linkRoot.getRelative("pkgB/dir/pkg"),
            linkRoot.getRelative("pkgB/pkg"));
  }

  @Test
  public void testTopLevelPackage() throws Exception {
    Root rootX = Root.fromPath(fileSystem.getPath("/X"));
    Root rootY = Root.fromPath(fileSystem.getPath("/Y"));
    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createPkg(rootX, rootY, ""), rootX)
            .put(createPkg(rootX, rootY, "foo"), rootX)
            .buildOrThrow();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();
    assertLinksTo(linkRoot, rootX, "file");
    assertThat(plantedSymlinks)
        .containsExactly(linkRoot.getRelative("file"), linkRoot.getRelative("foo"));
  }

  @Test
  public void testPlantSymlinkForest() throws Exception {
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    Path linkRoot = outputBase.getRelative("execroot/ws_name");

    mainRepo.asPath().createDirectoryAndParents();
    linkRoot.createDirectoryAndParents();

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir_main"), mainRepo)
            .put(createMainPkg(mainRepo, "dir_lib/pkg"), mainRepo)
            .put(createMainPkg(mainRepo, ""), mainRepo)
            // Remote repo without top-level package.
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            // Remote repo with and without top-level package.
            .put(createExternalPkg(outputBase, "Y", ""), externalSourceRoot(outputBase, "Y"))
            .put(
                createExternalPkg(outputBase, "Y", "dir_y/pkg"),
                externalSourceRoot(outputBase, "Y"))
            // Only top-level pkg.
            .put(createExternalPkg(outputBase, "Z", ""), externalSourceRoot(outputBase, "Z"))
            .build();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, mainRepo, "dir_main");
    assertLinksTo(linkRoot, mainRepo, "dir_lib");
    assertLinksTo(linkRoot, mainRepo, "file");
    assertLinksToExternalRepo(linkRoot, outputBase, "X");
    assertLinksToExternalRepo(linkRoot, outputBase, "Y");
    assertLinksToExternalRepo(linkRoot, outputBase, "Z");
    assertThat(
            linkRoot
                .getRelative(LabelConstants.EXTERNAL_PATH_PREFIX)
                .getRelative("Y/file")
                .exists())
        .isTrue();
    assertThat(
            linkRoot
                .getRelative(LabelConstants.EXTERNAL_PATH_PREFIX)
                .getRelative("Z/file")
                .exists())
        .isTrue();
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("dir_main"),
            linkRoot.getRelative("dir_lib"),
            linkRoot.getRelative("file"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/X"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/Y"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/Z"));
  }

  @Test
  public void testPlantSymlinkForestForMainRepo() throws Exception {
    // For the main repo, plantSymlinkForest function should only link all files and dirs under
    // main repo root that're presented in packageRootMap.
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    Path linkRoot = outputBase.getRelative("execroot/ws_name");

    linkRoot.createDirectoryAndParents();
    mainRepo.asPath().createDirectoryAndParents();
    mainRepo.getRelative("dir4").createDirectoryAndParents();
    FileSystemUtils.createEmptyFile(mainRepo.getRelative("file"));

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir1/pkg/foo"), mainRepo)
            .put(createMainPkg(mainRepo, "dir2/pkg"), mainRepo)
            .put(createMainPkg(mainRepo, "dir3"), mainRepo)
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            .buildOrThrow();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, mainRepo, "dir1");
    assertLinksTo(linkRoot, mainRepo, "dir2");
    assertLinksTo(linkRoot, mainRepo, "dir3");
    // dir4 and the file under main repo root should not be linked
    // because they are not presented in packageRootMap.
    assertThat(linkRoot.getChild("dir4").exists()).isFalse();
    assertThat(linkRoot.getChild("file").exists()).isFalse();
    assertLinksToExternalRepo(linkRoot, outputBase, "X");
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("dir1"),
            linkRoot.getRelative("dir2"),
            linkRoot.getRelative("dir3"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/X"));
  }

  @Test
  public void testExternalDirInMainRepoIsIgnored1() throws Exception {
    // Test external/ is ignored even when packages like "//external/foo" is specified.
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    Path linkRoot = outputBase.getRelative("execroot/ws_name");

    linkRoot.createDirectoryAndParents();
    mainRepo.asPath().createDirectoryAndParents();

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir1/pkg/foo"), mainRepo)
            .put(createMainPkg(mainRepo, "dir2/pkg"), mainRepo)
            .put(createMainPkg(mainRepo, "dir3"), mainRepo)
            // external/ should not be linked even we have "//external/foo" package
            .put(createMainPkg(mainRepo, "external/foo"), mainRepo)
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            .build();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, mainRepo, "dir1");
    assertLinksTo(linkRoot, mainRepo, "dir2");
    assertLinksTo(linkRoot, mainRepo, "dir3");
    assertLinksToExternalRepo(linkRoot, outputBase, "X");
    assertThat(outputBase.getRelative("external/foo").exists()).isFalse();
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("dir1"),
            linkRoot.getRelative("dir2"),
            linkRoot.getRelative("dir3"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/X"));
  }

  @Test
  public void testExternalDirInMainRepoIsIgnored2() throws Exception {
    // Test external/ is ignored when root package "//:" is specified.
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    Path linkRoot = outputBase.getRelative("execroot/ws_name");

    linkRoot.createDirectoryAndParents();
    mainRepo.asPath().createDirectoryAndParents();
    mainRepo.getRelative("dir3").createDirectoryAndParents();
    mainRepo.getRelative("external/foo").createDirectoryAndParents();

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir1/pkg/foo"), mainRepo)
            .put(createMainPkg(mainRepo, "dir2/pkg"), mainRepo)
            // Empty package will cause every top-level files to be linked, except external/
            .put(createMainPkg(mainRepo, ""), mainRepo)
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            .build();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, mainRepo, "dir1");
    assertLinksTo(linkRoot, mainRepo, "dir2");
    assertLinksTo(linkRoot, mainRepo, "dir3");
    assertLinksToExternalRepo(linkRoot, outputBase, "X");
    assertThat(outputBase.getRelative("external/foo").exists()).isFalse();
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("dir1"),
            linkRoot.getRelative("dir2"),
            linkRoot.getRelative("dir3"),
            linkRoot.getRelative("file"),
            linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX + "/X"));
  }

  @Test
  public void testExternalPackage() throws Exception {
    Path linkRoot = fileSystem.getPath("/linkRoot");
    linkRoot.createDirectoryAndParents();

    Root root = Root.fromPath(fileSystem.getPath("/src"));
    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            // Virtual root, shouldn't actually be linked in.
            .put(LabelConstants.EXTERNAL_PACKAGE_IDENTIFIER, root)
            .build();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();
    Path externalDir = linkRoot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX);
    assertThat(externalDir.isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(externalDir.getDirectoryEntries()).isEmpty();
    assertThat(plantedSymlinks).isEmpty();
  }

  @Test
  public void testProductPrefixDirInMainRepoIsIgnoredWhenRootPackageNotPresent() throws Exception {
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    Path linkRoot = outputBase.getRelative("execroot/ws_name");
    String prefixedDir = TestConstants.PRODUCT_NAME + "-dir";

    linkRoot.createDirectoryAndParents();
    mainRepo.asPath().createDirectoryAndParents();

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir1/pkg"), mainRepo)
            .put(createMainPkg(mainRepo, prefixedDir + "/foo"), mainRepo)
            .buildOrThrow();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, mainRepo, "dir1");
    assertThat(linkRoot.getRelative(prefixedDir).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(plantedSymlinks).containsExactly(linkRoot.getRelative("dir1"));
  }

  @Test
  public void testProductPrefixAndExternalDirsInMainRepoAreIgnoredWithMultiplePackagePaths()
      throws Exception {
    Root rootA = Root.fromPath(fileSystem.getPath("/A"));
    Root rootB = Root.fromPath(fileSystem.getPath("/B"));
    String prefixedDir = TestConstants.PRODUCT_NAME + "-dir";

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createPkg(rootA, rootB, ""), rootA)
            .put(createPkg(rootA, rootB, "pkgA"), rootA)
            .put(createPkg(rootA, rootB, "pkgB"), rootB)
            .put(createPkg(rootA, rootB, prefixedDir + "/foo"), rootA)
            .put(createPkg(rootA, rootB, "external/foo"), rootB)
            .buildOrThrow();
    rootA.getRelative("external").createDirectoryAndParents();

    Path linkRoot = fileSystem.getPath("/linkRoot");
    linkRoot.createDirectoryAndParents();
    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, linkRoot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();

    assertLinksTo(linkRoot, rootA, "pkgA");
    assertLinksTo(linkRoot, rootB, "pkgB");
    assertLinksTo(linkRoot, rootA, "file");
    assertThat(linkRoot.getRelative(prefixedDir).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(linkRoot.getRelative("external").isSymbolicLink()).isFalse();
    assertThat(linkRoot.getRelative("external").getDirectoryEntries()).isEmpty();
    assertThat(plantedSymlinks)
        .containsExactly(
            linkRoot.getRelative("pkgA"),
            linkRoot.getRelative("pkgB"),
            linkRoot.getRelative("file"));
  }

  @Test
  public void testSymlinkShouldBePlanted_reservedNamesMatchExactly() {
    Path target = fileSystem.getPath("/workspace/entry");
    String prefix = TestConstants.PRODUCT_NAME + "-";
    String titlePrefixed = Ascii.toUpperCase(prefix.substring(0, 1)) + prefix.substring(1) + "out";
    String upperPrefixed = Ascii.toUpperCase(prefix) + "out";

    for (String reserved : ImmutableList.of("external", prefix + "out", prefix + "dir")) {
      assertWithMessage("expected %s to be ignored", reserved)
          .that(
              SymlinkForest.symlinkShouldBePlanted(
                  prefix, IgnoredSubdirectories.EMPTY, reserved, target))
          .isFalse();
    }

    // Whether these collide with the execroot entries Bazel owns depends on the file system, which
    // the planting code detects on its own.
    for (String allowed :
        ImmutableList.of(
            "src",
            "externals",
            "External",
            "EXTERNAL",
            titlePrefixed,
            upperPrefixed,
            TestConstants.PRODUCT_NAME)) {
      assertWithMessage("expected %s to be planted", allowed)
          .that(
              SymlinkForest.symlinkShouldBePlanted(
                  prefix, IgnoredSubdirectories.EMPTY, allowed, target))
          .isTrue();
    }
  }

  @Test
  public void testEagerPlantDefersCaseVariantsOfReservedNamesOnCaseInsensitiveFs()
      throws Exception {
    // Exercises the Skymeld eager-then-lazy sequence directly via SymlinkForest static entry
    // points.
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Path outsideDir = caseInsensitiveFs.getPath("/outside");
    outsideDir.createDirectoryAndParents();
    Path sourceRoot = caseInsensitiveFs.getPath("/workspace");
    sourceRoot.createDirectoryAndParents();
    sourceRoot.getChild("src").createDirectory();
    sourceRoot.getChild("External").createSymbolicLink(outsideDir);
    String outputDir = TestConstants.PRODUCT_NAME + "-out";
    String upperOutputDir = Ascii.toUpperCase(outputDir);
    sourceRoot.getChild(upperOutputDir).createSymbolicLink(outsideDir);

    Path execroot = caseInsensitiveFs.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();
    Path externalRepoSource = caseInsensitiveFs.getPath("/ob/external/ext_repo");
    externalRepoSource.createDirectoryAndParents();

    ImmutableSet<String> conflicts =
        SymlinkForest.eagerlyPlantSymlinkForestSinglePackagePath(
            execroot, sourceRoot, TestConstants.PRODUCT_NAME + "-", IgnoredSubdirectories.EMPTY);

    assertThat(conflicts).containsExactly("external", outputDir);
    assertLinksTo(execroot.getChild("src"), sourceRoot.getChild("src"));
    assertThat(execroot.getChild("external").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(execroot.getChild(outputDir).isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(execroot.getChild("External").isSymbolicLink()).isFalse();
    assertThat(execroot.getChild(upperOutputDir).isSymbolicLink()).isFalse();

    // Planting external repos and creating outputs later on doesn't write into the source tree.
    SymlinkForest.plantSingleSymlinkForExternalRepo(
        RepositoryName.create("ext_repo"), externalRepoSource, execroot, new HashSet<>());
    execroot.getRelative(outputDir + "/_tmp/actions").createDirectoryAndParents();
    assertLinksTo(execroot.getRelative("external/ext_repo"), externalRepoSource);
    assertThat(outsideDir.getDirectoryEntries()).isEmpty();

    // Lazily planting the conflicting entry, which happens if a package below it is needed, fails.
    SymlinkForest.SymlinkPlantingException e =
        assertThrows(
            SymlinkForest.SymlinkPlantingException.class,
            () ->
                SymlinkForest.plantPotentiallyConflictingSymlink(
                    execroot.getChild("External"), sourceRoot.getChild("External")));
    assertThat(e)
        .hasMessageThat()
        .contains("treats 'External' and the existing directory 'external' in the execroot");
    assertThat(outsideDir.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void testEagerPlantPlantsCaseVariantsOfReservedNamesOnCaseSensitiveFs() throws Exception {
    Path sourceRoot = fileSystem.getPath("/workspace");
    sourceRoot.createDirectoryAndParents();
    sourceRoot.getChild("External").createDirectory();
    String outputDir = TestConstants.PRODUCT_NAME + "-out";
    String upperOutputDir = Ascii.toUpperCase(outputDir);
    sourceRoot.getChild(upperOutputDir).createDirectory();
    Path execroot = fileSystem.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();

    ImmutableSet<String> conflicts =
        SymlinkForest.eagerlyPlantSymlinkForestSinglePackagePath(
            execroot, sourceRoot, TestConstants.PRODUCT_NAME + "-", IgnoredSubdirectories.EMPTY);

    assertThat(conflicts).isEmpty();
    assertLinksTo(execroot.getChild("External"), sourceRoot.getChild("External"));
    assertLinksTo(execroot.getChild(upperOutputDir), sourceRoot.getChild(upperOutputDir));
    assertThat(execroot.getChild("external").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(execroot.getChild(outputDir).isDirectory(Symlinks.NOFOLLOW)).isTrue();
  }

  @Test
  public void testPlantPotentiallyConflictingSymlink_reportsExistingSymlink() throws Exception {
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Path sourceRoot = caseInsensitiveFs.getPath("/workspace");
    sourceRoot.getChild("foo").createDirectoryAndParents();
    Path execroot = caseInsensitiveFs.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();

    SymlinkForest.plantPotentiallyConflictingSymlink(
        execroot.getChild("foo"), sourceRoot.getChild("foo"));
    SymlinkForest.SymlinkPlantingException e =
        assertThrows(
            SymlinkForest.SymlinkPlantingException.class,
            () ->
                SymlinkForest.plantPotentiallyConflictingSymlink(
                    execroot.getChild("Foo"), sourceRoot.getChild("Foo")));

    assertThat(e)
        .hasMessageThat()
        .contains(
            String.format(
                "Found an existing conflicting symlink: %s -> %s",
                execroot.getChild("Foo"), sourceRoot.getChild("foo")));
  }

  @Test
  public void testExistingOutputPathSymlinkIsKept() throws Exception {
    // An OutputService may have replaced the output path with a symlink.
    Path outputServiceDir = fileSystem.getPath("/output_service");
    outputServiceDir.createDirectoryAndParents();
    Path sourceRoot = fileSystem.getPath("/workspace");
    sourceRoot.createDirectoryAndParents();
    Path execroot = fileSystem.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();
    Path outputPath = execroot.getChild(TestConstants.PRODUCT_NAME + "-out");
    outputPath.createSymbolicLink(outputServiceDir);

    var _ =
        SymlinkForest.eagerlyPlantSymlinkForestSinglePackagePath(
            execroot, sourceRoot, TestConstants.PRODUCT_NAME + "-", IgnoredSubdirectories.EMPTY);
    assertLinksTo(outputPath, outputServiceDir);

    new SymlinkForest(ImmutableMap.of(), execroot, TestConstants.PRODUCT_NAME).plantSymlinkForest();
    assertLinksTo(outputPath, outputServiceDir);
  }

  @Test
  public void testOutputPathIsNotCreatedIfNotRequested() throws Exception {
    // An OutputService that doesn't keep the output path on disk relies on it not being created.
    Path sourceRoot = fileSystem.getPath("/workspace");
    sourceRoot.createDirectoryAndParents();
    Path execroot = fileSystem.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();
    Path outputPath = execroot.getChild(TestConstants.PRODUCT_NAME + "-out");

    var _ =
        SymlinkForest.eagerlyPlantSymlinkForestSinglePackagePath(
            execroot,
            sourceRoot,
            TestConstants.PRODUCT_NAME + "-",
            IgnoredSubdirectories.EMPTY,
            /* createOutputPath= */ false);
    assertThat(outputPath.exists()).isFalse();
    assertThat(execroot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX).isDirectory()).isTrue();

    new SymlinkForest(
            ImmutableMap.of(), execroot, TestConstants.PRODUCT_NAME, /* createOutputPath= */ false)
        .plantSymlinkForest();
    assertThat(outputPath.exists()).isFalse();
    assertThat(execroot.getRelative(LabelConstants.EXTERNAL_PATH_PREFIX).isDirectory()).isTrue();
  }

  @Test
  public void testCaseVariantsOfReservedNamesArePlantedOnCaseSensitiveFs() throws Exception {
    Root outputBase = Root.fromPath(fileSystem.getPath("/ob"));
    Root mainRepo = Root.fromPath(fileSystem.getPath("/my_repo"));
    String upperPrefixedDir = Ascii.toUpperCase(TestConstants.PRODUCT_NAME) + "-dir";
    String titlePrefixedDir =
        Ascii.toUpperCase(TestConstants.PRODUCT_NAME.substring(0, 1))
            + TestConstants.PRODUCT_NAME.substring(1)
            + "-out";

    mainRepo.asPath().createDirectoryAndParents();
    mainRepo.getRelative(titlePrefixedDir).createDirectoryAndParents();

    // Partial main-repo mode (no root package).
    Path partialExecroot = outputBase.getRelative("execroot/partial");
    partialExecroot.createDirectoryAndParents();
    ImmutableMap<PackageIdentifier, Root> partialMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, "dir1/pkg"), mainRepo)
            .put(createMainPkg(mainRepo, "External/foo"), mainRepo)
            .put(createMainPkg(mainRepo, upperPrefixedDir + "/foo"), mainRepo)
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            .buildOrThrow();
    ImmutableList<Path> partialPlanted =
        new SymlinkForest(partialMap, partialExecroot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();
    assertLinksTo(partialExecroot, mainRepo, "External");
    assertLinksTo(partialExecroot, mainRepo, upperPrefixedDir);
    assertLinksToExternalRepo(partialExecroot, outputBase, "X");
    assertThat(partialPlanted)
        .containsExactly(
            partialExecroot.getChild("dir1"),
            partialExecroot.getChild("External"),
            partialExecroot.getChild(upperPrefixedDir),
            partialExecroot.getRelative("external/X"));

    // Full main-repo mode (root package present).
    Path fullExecroot = outputBase.getRelative("execroot/full");
    fullExecroot.createDirectoryAndParents();
    ImmutableMap<PackageIdentifier, Root> fullMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, ""), mainRepo)
            .put(createMainPkg(mainRepo, "dir1/pkg"), mainRepo)
            .buildOrThrow();
    ImmutableList<Path> fullPlanted =
        new SymlinkForest(fullMap, fullExecroot, TestConstants.PRODUCT_NAME).plantSymlinkForest();
    assertLinksTo(fullExecroot, mainRepo, titlePrefixedDir);
    assertThat(fullPlanted)
        .containsExactly(
            fullExecroot.getChild("dir1"),
            fullExecroot.getChild("External"),
            fullExecroot.getChild(upperPrefixedDir),
            fullExecroot.getChild(titlePrefixedDir),
            fullExecroot.getChild("file"));

    // Multi-package-path mode.
    Root rootB = Root.fromPath(fileSystem.getPath("/my_repo_b"));
    Path multiExecroot = outputBase.getRelative("execroot/multi");
    multiExecroot.createDirectoryAndParents();
    ImmutableMap<PackageIdentifier, Root> multiMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, ""), mainRepo)
            .put(createMainPkg(rootB, "pkgB"), rootB)
            .put(createMainPkg(rootB, "EXTERNAL/bar"), rootB)
            .buildOrThrow();
    ImmutableList<Path> multiPlanted =
        new SymlinkForest(multiMap, multiExecroot, TestConstants.PRODUCT_NAME).plantSymlinkForest();
    assertLinksTo(multiExecroot, rootB, "EXTERNAL/bar");
    assertLinksTo(multiExecroot, mainRepo, "External");
    assertThat(multiPlanted)
        .containsExactly(
            multiExecroot.getChild("pkgB"),
            multiExecroot.getRelative("EXTERNAL/bar"),
            multiExecroot.getChild("dir1"),
            multiExecroot.getChild("External"),
            multiExecroot.getChild(upperPrefixedDir),
            multiExecroot.getChild(titlePrefixedDir),
            multiExecroot.getChild("file"));
  }

  @Test
  public void testPlantSymlinkForest_caseInsensitiveFs_failsForNeededPackageBelowReservedName()
      throws Exception {
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Root outputBase = Root.fromPath(caseInsensitiveFs.getPath("/ob"));
    Root mainRepo = Root.fromPath(caseInsensitiveFs.getPath("/my_repo"));
    Path execroot = outputBase.getRelative("execroot/ws_name");
    execroot.createDirectoryAndParents();
    String upperOutputDir = Ascii.toUpperCase(TestConstants.PRODUCT_NAME + "-out");

    for (String topLevelDir : ImmutableList.of("External", upperOutputDir)) {
      ImmutableMap<PackageIdentifier, Root> packageRootMap =
          ImmutableMap.<PackageIdentifier, Root>builder()
              .put(createMainPkg(mainRepo, "dir1/pkg"), mainRepo)
              .put(createMainPkg(mainRepo, topLevelDir + "/foo"), mainRepo)
              .put(
                  createExternalPkg(outputBase, "X", "dir_x/pkg"),
                  externalSourceRoot(outputBase, "X"))
              .buildOrThrow();

      IOException e =
          assertThrows(
              IOException.class,
              () ->
                  new SymlinkForest(packageRootMap, execroot, TestConstants.PRODUCT_NAME)
                      .plantSymlinkForest());

      assertThat(e)
          .hasMessageThat()
          .contains(
              String.format(
                  "treats '%s' and the existing directory '%s' in the execroot",
                  topLevelDir, Ascii.toLowerCase(topLevelDir)));
      assertThat(mainRepo.getRelative(topLevelDir).getDirectoryEntries())
          .containsExactly(mainRepo.getRelative(topLevelDir + "/foo"));
    }
  }

  @Test
  public void testPlantSymlinkForest_caseInsensitiveFs_skipsUnneededEntriesWithReservedNames()
      throws Exception {
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Path outsideDir = caseInsensitiveFs.getPath("/outside");
    outsideDir.createDirectoryAndParents();
    Root outputBase = Root.fromPath(caseInsensitiveFs.getPath("/ob"));
    Root mainRepo = Root.fromPath(caseInsensitiveFs.getPath("/my_repo"));
    Path execroot = outputBase.getRelative("execroot/ws_name");
    execroot.createDirectoryAndParents();
    mainRepo.asPath().createDirectoryAndParents();
    String outputDir = TestConstants.PRODUCT_NAME + "-out";
    String upperOutputDir = Ascii.toUpperCase(outputDir);
    mainRepo.getRelative("External").createSymbolicLink(outsideDir);
    mainRepo.getRelative(upperOutputDir).createSymbolicLink(outsideDir);

    ImmutableMap<PackageIdentifier, Root> packageRootMap =
        ImmutableMap.<PackageIdentifier, Root>builder()
            .put(createMainPkg(mainRepo, ""), mainRepo)
            .put(createMainPkg(mainRepo, "dir1/pkg"), mainRepo)
            .put(
                createExternalPkg(outputBase, "X", "dir_x/pkg"),
                externalSourceRoot(outputBase, "X"))
            .buildOrThrow();

    ImmutableList<Path> plantedSymlinks =
        new SymlinkForest(packageRootMap, execroot, TestConstants.PRODUCT_NAME)
            .plantSymlinkForest();
    execroot.getRelative(outputDir + "/_tmp/actions").createDirectoryAndParents();

    assertThat(plantedSymlinks)
        .containsExactly(
            execroot.getChild("dir1"),
            execroot.getChild("file"),
            execroot.getRelative("external/X"));
    assertLinksToExternalRepo(execroot, outputBase, "X");
    assertThat(execroot.getChild("External").isSymbolicLink()).isFalse();
    assertThat(execroot.getChild(upperOutputDir).isSymbolicLink()).isFalse();
    assertThat(outsideDir.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void testPlantSingleSymlinkForExternalRepoRejectsExistingExternalSymlink()
      throws Exception {
    FileSystem caseInsensitiveFs = new CaseInsensitiveFileSystem(fileSystem);
    Path outsideDir = caseInsensitiveFs.getPath("/outside");
    outsideDir.createDirectoryAndParents();
    Path execroot = caseInsensitiveFs.getPath("/ob/execroot/_main");
    execroot.createDirectoryAndParents();
    execroot.getChild("External").createSymbolicLink(outsideDir);
    Path externalRepoSource = caseInsensitiveFs.getPath("/ob/external/ext_repo");
    externalRepoSource.createDirectoryAndParents();

    IOException e1 =
        assertThrows(
            IOException.class,
            () ->
                SymlinkForest.plantSingleSymlinkForExternalRepo(
                    RepositoryName.create("ext_repo"),
                    externalRepoSource,
                    execroot,
                    new HashSet<>()));
    assertThat(e1).hasMessageThat().contains("File exists");
    assertThat(outsideDir.getChild("ext_repo").exists(Symlinks.NOFOLLOW)).isFalse();

    // Also verify when alreadyPlantedExternalRepoLinks is non-empty (e.g. contains a lazily
    // planted main-repo symlink).
    Set<Path> alreadyPlanted = new HashSet<>();
    alreadyPlanted.add(execroot.getChild("other"));
    IOException e2 =
        assertThrows(
            IOException.class,
            () ->
                SymlinkForest.plantSingleSymlinkForExternalRepo(
                    RepositoryName.create("ext_repo"),
                    externalRepoSource,
                    execroot,
                    alreadyPlanted));
    assertThat(e2).hasMessageThat().contains("File exists");
    assertThat(outsideDir.getChild("ext_repo").exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(alreadyPlanted).containsExactly(execroot.getChild("other"));
  }

  @Test
  public void testPlantSingleSymlinkForExternalRepo_nonDirectoryExternalRejectedOnCaseSensitiveFs()
      throws Exception {
    Path outsideDir = fileSystem.getPath("/outside");
    outsideDir.createDirectoryAndParents();
    Path externalRepoSource = fileSystem.getPath("/ob/external/ext_repo");
    externalRepoSource.createDirectoryAndParents();

    // Symlink to an existing directory.
    Path execrootDirLink = fileSystem.getPath("/ob/execroot/dir_link");
    execrootDirLink.createDirectoryAndParents();
    execrootDirLink.getChild("external").createSymbolicLink(outsideDir);
    IOException dirLinkEx =
        assertThrows(
            IOException.class,
            () ->
                SymlinkForest.plantSingleSymlinkForExternalRepo(
                    RepositoryName.create("ext_repo"),
                    externalRepoSource,
                    execrootDirLink,
                    new HashSet<>()));
    assertThat(dirLinkEx).hasMessageThat().contains("File exists");
    assertThat(outsideDir.getChild("ext_repo").exists(Symlinks.NOFOLLOW)).isFalse();

    // Dangling symlink.
    Path execrootDangling = fileSystem.getPath("/ob/execroot/dangling");
    execrootDangling.createDirectoryAndParents();
    execrootDangling.getChild("external").createSymbolicLink(fileSystem.getPath("/nonexistent"));
    IOException danglingEx =
        assertThrows(
            IOException.class,
            () ->
                SymlinkForest.plantSingleSymlinkForExternalRepo(
                    RepositoryName.create("ext_repo"),
                    externalRepoSource,
                    execrootDangling,
                    new HashSet<>()));
    assertThat(danglingEx).hasMessageThat().contains("File exists");

    // Regular file.
    Path execrootFile = fileSystem.getPath("/ob/execroot/file");
    execrootFile.createDirectoryAndParents();
    FileSystemUtils.createEmptyFile(execrootFile.getChild("external"));
    IOException fileEx =
        assertThrows(
            IOException.class,
            () ->
                SymlinkForest.plantSingleSymlinkForExternalRepo(
                    RepositoryName.create("ext_repo"),
                    externalRepoSource,
                    execrootFile,
                    new HashSet<>()));
    assertThat(fileEx).hasMessageThat().contains("File exists");
  }

  @Test
  public void testPlantSingleSymlinkForExternalRepo_createsExternalWithNonEmptySetAndSymlinkParent()
      throws Exception {
    Path externalRepoSource = fileSystem.getPath("/ob/external/ext_repo");
    externalRepoSource.createDirectoryAndParents();

    // Pre-populated set (e.g. a lazily planted main-repo symlink in Skymeld) must still create
    // <execroot>/external rather than failing with ENOENT, and uncreated execroot under a symlinked
    // ancestor (e.g. /var -> /private/var on macOS) must succeed.
    Path realRoot = fileSystem.getPath("/private/var");
    realRoot.createDirectoryAndParents();
    fileSystem.getPath("/var").createSymbolicLink(realRoot);
    Path execroot = fileSystem.getPath("/var/ob/execroot/_main");

    Set<Path> alreadyPlanted = new HashSet<>();
    alreadyPlanted.add(execroot.getChild("foo"));

    var planted =
        SymlinkForest.plantSingleSymlinkForExternalRepo(
            RepositoryName.create("ext_repo"), externalRepoSource, execroot, alreadyPlanted);

    Path expectedLink = execroot.getRelative("external/ext_repo");
    assertThat(planted).hasValue(expectedLink);
    assertThat(execroot.getChild("external").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertLinksTo(expectedLink, externalRepoSource);
    // Planting a second repo when <execroot>/external already exists as a real directory succeeds.
    Path secondRepoSource = fileSystem.getPath("/ob/external/ext_repo_2");
    secondRepoSource.createDirectoryAndParents();
    var secondPlanted =
        SymlinkForest.plantSingleSymlinkForExternalRepo(
            RepositoryName.create("ext_repo_2"), secondRepoSource, execroot, alreadyPlanted);
    assertThat(secondPlanted).hasValue(execroot.getRelative("external/ext_repo_2"));
    assertLinksTo(execroot.getRelative("external/ext_repo_2"), secondRepoSource);
  }
}
