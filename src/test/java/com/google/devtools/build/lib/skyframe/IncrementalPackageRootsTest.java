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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.packages.Package;
import com.google.devtools.build.lib.skyframe.TopLevelStatusEvents.TopLevelTargetReadyForSymlinkPlanting;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.vfs.SymlinkTargetType;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link IncrementalPackageRoots}. */
@RunWith(JUnit4.class)
public final class IncrementalPackageRootsTest {
  private static final int NUM_PACKAGES = 50;
  private static final RepositoryName REPOSITORY = RepositoryName.createUnvalidated("repo");
  private static final RepositoryName OTHER_REPOSITORY = RepositoryName.createUnvalidated("other");

  // The threads that created a symlink below the execroot's external directory.
  private final List<Thread> plantingThreads = new CopyOnWriteArrayList<>();
  private volatile Planting beforePlanting = repository -> {};
  private final FileSystem fileSystem =
      new InMemoryFileSystem(DigestHashFunction.SHA256) {
        @Override
        public void createSymbolicLink(
            PathFragment path, PathFragment target, SymlinkTargetType type) throws IOException {
          if (path.getParentDirectory().getBaseName().equals("external")) {
            plantingThreads.add(Thread.currentThread());
            beforePlanting.accept(path.getBaseName());
          }
          super.createSymbolicLink(path, target, type);
        }
      };
  private final Path execroot = fileSystem.getPath("/output_base/execroot/_main");
  private final Path workspace = fileSystem.getPath("/workspace");
  private final Root repositoryRoot =
      Root.fromPath(fileSystem.getPath("/output_base/external/repo"));
  private final Root otherRepositoryRoot =
      Root.fromPath(fileSystem.getPath("/output_base/external/other"));
  private final EventBus eventBus = new EventBus();
  private IncrementalPackageRoots packageRoots;

  @Before
  public void setUp() throws Exception {
    execroot.createDirectoryAndParents();
    workspace.createDirectoryAndParents();
    packageRoots =
        IncrementalPackageRoots.createAndRegisterToEventBus(
            execroot,
            Root.fromPath(workspace),
            eventBus,
            "bazel-",
            IgnoredSubdirectories.EMPTY,
            /* allowExternalRepositories= */ true);
  }

  @After
  public void tearDown() {
    packageRoots.shutdown();
  }

  @Test
  public void externalRepository_plantsOneSymlinkOnCallerAndRecordsAllRoots() throws Exception {
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();

    postPackages(REPOSITORY, repositoryRoot, "first");
    postPackages(REPOSITORY, repositoryRoot, "second");

    assertThat(plantingThreads).containsExactly(Thread.currentThread());
    assertThat(execroot.getRelative("external/repo").readSymbolicLink())
        .isEqualTo(repositoryRoot.asPath().asFragment());
    for (int i = 0; i < NUM_PACKAGES; i++) {
      assertThat(getRoot(REPOSITORY, "first" + i)).isEqualTo(repositoryRoot);
      assertThat(getRoot(REPOSITORY, "second" + i)).isEqualTo(repositoryRoot);
    }
  }

  @Test
  public void externalRepository_failedSymlinkIsTriedAndReportedOnce() throws Exception {
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();
    beforePlanting =
        repository -> {
          throw new IOException("No space left on device");
        };
    var event = createEvent(REPOSITORY, repositoryRoot, "first");
    assertThrows(AbruptExitException.class, () -> packageRoots.lazilyPlantSymlinks(event));

    packageRoots.lazilyPlantSymlinks(createEvent(REPOSITORY, repositoryRoot, "second"));

    assertThat(plantingThreads).hasSize(1);
  }

  @Test
  public void externalRepositories_uncheckedExceptionIsReported() throws Exception {
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();
    beforePlanting =
        repository -> {
          throw new IllegalStateException(repository);
        };

    var e =
        assertThrows(
            AbruptExitException.class,
            () -> packageRoots.lazilyPlantSymlinks(createEventForBothRepositories()));

    assertThat(e).hasCauseThat().isInstanceOf(IllegalStateException.class);
  }

  @Test
  public void externalRepositories_plantedOnSeparateThreads() throws Exception {
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();

    packageRoots.lazilyPlantSymlinks(createEventForBothRepositories());

    assertThat(plantingThreads).hasSize(2);
    assertThat(plantingThreads).containsNoDuplicates();
    assertThat(plantingThreads).doesNotContain(Thread.currentThread());
    assertThat(execroot.getRelative("external/repo").readSymbolicLink())
        .isEqualTo(repositoryRoot.asPath().asFragment());
    assertThat(execroot.getRelative("external/other").readSymbolicLink())
        .isEqualTo(otherRepositoryRoot.asPath().asFragment());
  }

  @Test
  public void externalRepositories_interrupted_allPlantedBeforeReturning() throws Exception {
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();
    Thread caller = Thread.currentThread();
    // Keeps all planting threads busy until the caller waits for them.
    beforePlanting =
        repository -> {
          while (caller.getState() == Thread.State.RUNNABLE) {
            Thread.yield();
          }
        };
    // More than there are planting threads, so that some symlinks are still queued.
    int numRepositories = 300;
    NestedSetBuilder<Package.Metadata> packages = NestedSetBuilder.stableOrder();
    for (int i = 0; i < numRepositories; i++) {
      packages.addTransitive(
          createPackages(RepositoryName.createUnvalidated("repo" + i), repositoryRoot, "pkg"));
    }
    var event = createEvent(packages.build());

    caller.interrupt();
    packageRoots.lazilyPlantSymlinks(event);

    assertThat(Thread.interrupted()).isTrue();
    assertThat(execroot.getRelative("external").getDirectoryEntries()).hasSize(numRepositories);
  }

  @Test
  public void failedSymlink_othersArePlanted() throws Exception {
    workspace.getChild("top").createDirectory();
    workspace.getChild("Top").createDirectory();
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();
    // Makes the symlink to "Top" fail.
    execroot.getChild("Top").createDirectory();
    var event =
        createEvent(
            createPackages(RepositoryName.MAIN, Root.fromPath(workspace), "Top/pkg"),
            createPackages(REPOSITORY, repositoryRoot, "pkg"));

    assertThrows(AbruptExitException.class, () -> packageRoots.lazilyPlantSymlinks(event));

    assertThat(execroot.getRelative("external/repo").readSymbolicLink())
        .isEqualTo(repositoryRoot.asPath().asFragment());
  }

  @Test
  public void mainRepository_plantsPotentiallyConflictingSymlink() throws Exception {
    workspace.getChild("top").createDirectory();
    workspace.getChild("Top").createDirectory();
    packageRoots.eagerlyPlantSymlinksToSingleSourceRoot();
    assertThat(execroot.getChild("Top").exists()).isFalse();

    postPackages(RepositoryName.MAIN, Root.fromPath(workspace), "Top/pkg");

    assertThat(execroot.getChild("Top").readSymbolicLink())
        .isEqualTo(workspace.getChild("Top").asFragment());
    assertThat(execroot.getChild("top").exists()).isFalse();
  }

  private TopLevelTargetReadyForSymlinkPlanting createEventForBothRepositories() {
    return createEvent(
        createPackages(REPOSITORY, repositoryRoot, "pkg"),
        createPackages(OTHER_REPOSITORY, otherRepositoryRoot, "pkg"));
  }

  private void postPackages(RepositoryName repository, Root root, String prefix) {
    eventBus.post(createEvent(repository, root, prefix));
  }

  private static TopLevelTargetReadyForSymlinkPlanting createEvent(
      RepositoryName repository, Root root, String prefix) {
    return createEvent(createPackages(repository, root, prefix));
  }

  @SafeVarargs
  private static TopLevelTargetReadyForSymlinkPlanting createEvent(
      NestedSet<Package.Metadata>... packages) {
    NestedSetBuilder<Package.Metadata> all = NestedSetBuilder.stableOrder();
    for (NestedSet<Package.Metadata> set : packages) {
      all.addTransitive(set);
    }
    return TopLevelTargetReadyForSymlinkPlanting.create(all.build());
  }

  private static NestedSet<Package.Metadata> createPackages(
      RepositoryName repository, Root root, String prefix) {
    NestedSetBuilder<Package.Metadata> packages = NestedSetBuilder.stableOrder();
    for (int i = 0; i < NUM_PACKAGES; i++) {
      PathFragment path = PathFragment.create(prefix + i);
      packages.add(
          Package.Metadata.builder()
              .packageIdentifier(PackageIdentifier.create(repository, path))
              .buildFilename(RootedPath.toRootedPath(root, path.getRelative("BUILD")))
              .repositoryMapping(RepositoryMapping.EMPTY)
              .associatedModuleName("")
              .associatedModuleVersion("")
              .succinctTargetNotFoundErrors(false)
              .build());
    }
    return packages.build();
  }

  private Root getRoot(RepositoryName repository, String path) throws Exception {
    return packageRoots
        .getPackageRootLookup()
        .getRootForPackage(PackageIdentifier.create(repository, PathFragment.create(path)));
  }

  private interface Planting {
    void accept(String repository) throws IOException;
  }
}
