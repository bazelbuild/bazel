// Copyright 2020 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.sandbox;

import static com.google.common.collect.ImmutableSortedMap.toImmutableSortedMap;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.vfs.PathFragment.HIERARCHICAL_COMPARATOR;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ParamFileActionInput;
import com.google.devtools.build.lib.actions.ParameterFile.ParameterFileType;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.exec.BinTools;
import com.google.devtools.build.lib.exec.TreeDeleter;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxContents;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxOutputs;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import com.google.devtools.common.options.Options;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link SandboxHelpers}. */
@RunWith(TestParameterInjector.class)
public class SandboxHelpersTest {

  private static class CustomInMemoryFileSystem extends InMemoryFileSystem {
    private boolean forbidRenameTo = false;

    CustomInMemoryFileSystem() {
      super(DigestHashFunction.SHA256);
    }

    @Override
    public void renameTo(PathFragment source, PathFragment target) throws IOException {
      if (forbidRenameTo) {
        throw new IOException("error injected by test");
      }
      super.renameTo(source, target);
    }

    void forbidRenameTo() {
      forbidRenameTo = true;
    }
  }

  private final TreeDeleter treeDeleter = new SynchronousTreeDeleter();

  private final CustomInMemoryFileSystem fs = new CustomInMemoryFileSystem();
  private final Scratch scratch = new Scratch(fs);
  private Path execRoot;
  private Path sandboxRoot;
  @Nullable private ExecutorService executorToCleanup;

  @Before
  public void setUp() throws IOException {
    execRoot = scratch.dir("/sandbox/execroot");
    sandboxRoot = scratch.dir("/sandbox");
  }

  @After
  public void tearDown() throws InterruptedException {
    if (executorToCleanup == null) {
      return;
    }

    executorToCleanup.shutdown();
    executorToCleanup.awaitTermination(TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS);
  }

  @Test
  public void processInputFiles_materializesParamFile() throws Exception {
    ParamFileActionInput paramFile =
        new ParamFileActionInput(
            PathFragment.create("paramFile"),
            ImmutableList.of("-a", "-b"),
            ParameterFileType.UNQUOTED);

    SandboxInputs inputs = SandboxHelpers.processInputFiles(inputMap(paramFile), execRoot);

    assertThat(inputs.getFiles())
        .containsExactly(PathFragment.create("paramFile"), execRoot.getChild("paramFile"));
    assertThat(inputs.getSymlinks()).isEmpty();
    assertThat(FileSystemUtils.readLines(execRoot.getChild("paramFile"), UTF_8))
        .containsExactly("-a", "-b")
        .inOrder();
    assertThat(execRoot.getChild("paramFile").isExecutable()).isTrue();
  }

  @Test
  public void processInputFiles_materializesBinToolsFile() throws Exception {
    BinTools.PathActionInput tool =
        new BinTools.PathActionInput(
            scratch.file("tool", "#!/bin/bash", "echo hello"),
            PathFragment.create("_bin/say_hello"));

    SandboxInputs inputs = SandboxHelpers.processInputFiles(inputMap(tool), execRoot);

    assertThat(inputs.getFiles())
        .containsExactly(
            PathFragment.create("_bin/say_hello"), execRoot.getRelative("_bin/say_hello"));
    assertThat(inputs.getSymlinks()).isEmpty();
    assertThat(FileSystemUtils.readLines(execRoot.getRelative("_bin/say_hello"), UTF_8))
        .containsExactly("#!/bin/bash", "echo hello")
        .inOrder();
    assertThat(execRoot.getRelative("_bin/say_hello").isExecutable()).isTrue();
  }

  @Test
  public void processInputFiles_omitsInputsNestedUnderDirectoryInput() throws Exception {
    ArtifactRoot root = ArtifactRoot.asDerivedRoot(execRoot, ArtifactRoot.RootType.OUTPUT, "out");
    // A directory artifact and inputs nested under it.
    Artifact directory = ActionsTestUtil.createArtifact(root, "dir");
    Artifact nestedFile = ActionsTestUtil.createArtifact(root, "dir/sub/nested");
    Artifact nestedSymlink = ActionsTestUtil.createUnresolvedSymlinkArtifact(root, "dir/link");
    scratch.dir("/sandbox/execroot/out/dir");
    execRoot.getRelative("out/dir/link").createSymbolicLink(PathFragment.create("nested_target"));
    Artifact other = ActionsTestUtil.createArtifact(root, "other");
    // An input symlink and an input nested under it, which is retained.
    Artifact symlink = ActionsTestUtil.createUnresolvedSymlinkArtifact(root, "link");
    Artifact fileUnderSymlink = ActionsTestUtil.createArtifact(root, "link/file");
    execRoot.getRelative("out/link").createSymbolicLink(PathFragment.create("target"));

    SandboxInputs inputs =
        SandboxHelpers.processInputFiles(
            inputMap(nestedFile, directory, other, fileUnderSymlink, nestedSymlink, symlink),
            execRoot);

    assertThat(inputs.getFiles())
        .containsExactly(
            directory.getExecPath(),
            execRoot.getRelative(directory.getExecPath()),
            other.getExecPath(),
            execRoot.getRelative(other.getExecPath()),
            fileUnderSymlink.getExecPath(),
            execRoot.getRelative(fileUnderSymlink.getExecPath()));
    assertThat(inputs.getSymlinks())
        .containsExactly(symlink.getExecPath(), PathFragment.create("target"));
  }

  /**
   * Test simulating a scenario when 2 parallel writes of the same virtual input both complete write
   * of the temp file and then proceed with post-processing steps one-by-one.
   */
  @Test
  public void sandboxInputMaterializeVirtualInput_parallelWritesForSameInput_writesCorrectFile()
      throws Exception {
    VirtualActionInput input = ActionsTestUtil.createVirtualActionInput("file", "hello");
    executorToCleanup = Executors.newSingleThreadExecutor();
    CyclicBarrier bothWroteTempFile = new CyclicBarrier(2);
    Semaphore finishProcessingSemaphore = new Semaphore(1);
    FileSystem customFs =
        new InMemoryFileSystem(DigestHashFunction.SHA1) {
          @Override
          @SuppressWarnings("UnsynchronizedOverridesSynchronized") // .await() inside
          public void setExecutable(PathFragment path, boolean executable) throws IOException {
            try {
              bothWroteTempFile.await();
              finishProcessingSemaphore.acquire();
            } catch (BrokenBarrierException | InterruptedException e) {
              throw new IllegalArgumentException(e);
            }
            super.setExecutable(path, executable);
          }
        };
    Scratch customScratch = new Scratch(customFs);
    Path customExecRoot = customScratch.dir("/execroot");

    Future<?> future =
        executorToCleanup.submit(
            () -> {
              try {
                SandboxHelpers.processInputFiles(inputMap(input), customExecRoot);
                finishProcessingSemaphore.release();
              } catch (IOException | InterruptedException e) {
                throw new IllegalArgumentException(e);
              }
            });
    SandboxHelpers.processInputFiles(inputMap(input), customExecRoot);
    finishProcessingSemaphore.release();
    future.get();

    assertThat(customExecRoot.readdir(Symlinks.NOFOLLOW))
        .containsExactly(new Dirent("file", Dirent.Type.FILE));
    Path outputFile = customExecRoot.getChild("file");
    assertThat(FileSystemUtils.readLines(outputFile, UTF_8)).containsExactly("hello");
    assertThat(outputFile.isExecutable()).isTrue();
  }

  private static ImmutableSortedMap<PathFragment, ActionInput> inputMap(ActionInput... inputs) {
    return Arrays.stream(inputs)
        .collect(
            toImmutableSortedMap(
                HIERARCHICAL_COMPARATOR, ActionInput::getExecPath, Function.identity()));
  }

  @Test
  public void atomicallyWriteVirtualInput_writesParamFile() throws Exception {
    ParamFileActionInput paramFile =
        new ParamFileActionInput(
            PathFragment.create("paramFile"),
            ImmutableList.of("-a", "-b"),
            ParameterFileType.UNQUOTED);

    paramFile.atomicallyWriteRelativeTo(scratch.resolve("/outputs"));

    assertThat(scratch.resolve("/outputs").readdir(Symlinks.NOFOLLOW))
        .containsExactly(new Dirent("paramFile", Dirent.Type.FILE));
    Path outputFile = scratch.resolve("/outputs/paramFile");
    assertThat(FileSystemUtils.readLines(outputFile, UTF_8)).containsExactly("-a", "-b").inOrder();
    assertThat(outputFile.isExecutable()).isTrue();
  }

  @Test
  public void atomicallyWriteVirtualInput_writesBinToolsFile() throws Exception {
    BinTools.PathActionInput tool =
        new BinTools.PathActionInput(
            scratch.file("tool", "tool_code"), PathFragment.create("tools/tool"));

    tool.atomicallyWriteRelativeTo(scratch.resolve("/outputs"));

    assertThat(scratch.resolve("/outputs").readdir(Symlinks.NOFOLLOW))
        .containsExactly(new Dirent("tools", Dirent.Type.DIRECTORY));
    Path outputFile = scratch.resolve("/outputs/tools/tool");
    assertThat(FileSystemUtils.readLines(outputFile, UTF_8)).containsExactly("tool_code");
    assertThat(outputFile.isExecutable()).isTrue();
  }

  @Test
  public void cleanExisting_updatesDirs() throws IOException, InterruptedException {
    Path inputTxt = scratch.getFileSystem().getPath(PathFragment.create("/hello.txt"));
    Path rootDir = execRoot.getParentDirectory();
    PathFragment input1 = PathFragment.create("existing/directory/with/input1.txt");
    PathFragment input2 = PathFragment.create("partial/directory/input2.txt");
    PathFragment input3 = PathFragment.create("new/directory/input3.txt");
    SandboxInputs inputs =
        new SandboxInputs(
            ImmutableMap.of(input1, inputTxt, input2, inputTxt, input3, inputTxt),
            ImmutableMap.of(),
            ImmutableMap.of());
    Set<PathFragment> inputsToCreate = new LinkedHashSet<>();
    LinkedHashSet<PathFragment> dirsToCreate = new LinkedHashSet<>();
    SandboxHelpers.populateInputsAndDirsToCreate(
        ImmutableSet.of(),
        inputsToCreate,
        dirsToCreate,
        Iterables.concat(
            ImmutableSet.of(), inputs.getFiles().keySet(), inputs.getSymlinks().keySet()),
        SandboxOutputs.create(
            ImmutableSet.of(PathFragment.create("out/dir/output.txt")), ImmutableSet.of()));

    PathFragment inputDir1 = input1.getParentDirectory();
    PathFragment inputDir2 = input2.getParentDirectory();
    PathFragment inputDir3 = input3.getParentDirectory();
    PathFragment outputDir = PathFragment.create("out/dir");
    assertThat(dirsToCreate).containsExactly(inputDir1, inputDir2, inputDir3, outputDir);
    assertThat(inputsToCreate).containsExactly(input1, input2, input3);

    // inputdir1 exists fully
    execRoot.getRelative(inputDir1).createDirectoryAndParents();
    // inputdir2 exists partially, should be kept nonetheless.
    execRoot
        .getRelative(inputDir2)
        .getParentDirectory()
        .getRelative("doomedSubdir")
        .createDirectoryAndParents();
    // inputDir3 just doesn't exist
    // outputDir only exists partially
    execRoot.getRelative(outputDir).getParentDirectory().createDirectoryAndParents();
    execRoot.getRelative("justSomeDir/thatIsDoomed").createDirectoryAndParents();
    // `thiswillbeafile/output` simulates a directory that was in the stashed dir but whose same
    // path is used later for a regular file.
    scratch.dir("/sandbox/execroot/thiswillbeafile/output");
    scratch.file("/sandbox/execroot/thiswillbeafile/output/file1");
    dirsToCreate.add(PathFragment.create("thiswillbeafile"));
    PathFragment input4 = PathFragment.create("thiswillbeafile/output");
    SandboxInputs inputs2 =
        new SandboxInputs(
            ImmutableMap.of(input1, inputTxt, input2, inputTxt, input3, inputTxt, input4, inputTxt),
            ImmutableMap.of(),
            ImmutableMap.of());
    SandboxHelpers.cleanExisting(
        rootDir, inputs2, inputsToCreate, dirsToCreate, execRoot, treeDeleter);
    assertThat(dirsToCreate).containsExactly(inputDir2, inputDir3, outputDir);
    assertThat(execRoot.getRelative("existing/directory/with").exists()).isTrue();
    assertThat(execRoot.getRelative("partial").exists()).isTrue();
    assertThat(execRoot.getRelative("partial/doomedSubdir").exists()).isFalse();
    assertThat(execRoot.getRelative("partial/directory").exists()).isFalse();
    assertThat(execRoot.getRelative("justSomeDir/thatIsDoomed").exists()).isFalse();
    assertThat(execRoot.getRelative("out").exists()).isTrue();
    assertThat(execRoot.getRelative("out/dir").exists()).isFalse();
  }

  @Test
  public void createContentMap_withOnlyEmptyInput_tracksContainingDirectories() {
    PathFragment emptyInput = PathFragment.create("api/__init__.py");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(emptyInput, null);
    SandboxInputs inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());

    SandboxContents sandboxContents =
        SandboxHelpers.createContentMap(
            execRoot, fs.getPath("/real_execroot"), inputs, SandboxOutputs.getEmptyInstance());

    SandboxContents workDirContents = sandboxContents.dirMap().get(execRoot.getBaseName());
    assertThat(workDirContents).isNotNull();
    SandboxContents apiContents = workDirContents.dirMap().get("api");
    assertThat(apiContents).isNotNull();
    assertThat(apiContents.fileMap()).containsEntry("__init__.py", null);
  }

  @Test
  public void updateContentMap_preservesEmptyInputInUpdatedDirectory() throws Exception {
    ManualClock clock = new ManualClock();
    Scratch scratch = new Scratch(new InMemoryFileSystem(clock, DigestHashFunction.SHA256));
    Path workDir = scratch.dir("/sandbox/execroot");
    Path emptyFile = scratch.file("/sandbox/execroot/api/__init__.py");
    PathFragment emptyInput = PathFragment.create("api/__init__.py");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(emptyInput, null);
    SandboxInputs inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
    SandboxContents contents =
        SandboxHelpers.createContentMap(
            workDir,
            scratch.getFileSystem().getPath("/real_execroot"),
            inputs,
            SandboxOutputs.getEmptyInstance());
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getParentDirectory());

    Path unexpectedFile = scratch.file("/sandbox/execroot/api/unexpected", "unexpected");
    SandboxHelpers.updateContentMap(workDir.getParentDirectory(), execRoot, timestamp, contents);

    assertThat(emptyFile.isFile()).isTrue();
    assertThat(unexpectedFile.exists()).isFalse();
    assertThat(contents.dirMap().get("execroot").dirMap().get("api").fileMap())
        .containsEntry("__init__.py", null);
  }

  @Test
  public void updateContentMap_preservesKnownSymlinksAndDeletesUnexpected() throws Exception {
    ManualClock clock = new ManualClock();
    Scratch scratch = new Scratch(new InMemoryFileSystem(clock, DigestHashFunction.SHA256));
    Path workDir = scratch.dir("/sandbox/execroot");
    Path sourceFile = scratch.file("/source/input.txt", "content");
    PathFragment knownInput = PathFragment.create("pkg/input.txt");
    Path knownSymlink = workDir.getRelative(knownInput);
    knownSymlink.getParentDirectory().createDirectoryAndParents();
    knownSymlink.createSymbolicLink(sourceFile.asFragment());

    Map<PathFragment, Path> files = new HashMap<>();
    files.put(knownInput, sourceFile);
    SandboxInputs inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
    SandboxContents contents =
        SandboxHelpers.createContentMap(
            workDir, sourceFile.getParentDirectory(), inputs, SandboxOutputs.getEmptyInstance());
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getParentDirectory());

    Path unexpectedSymlink = workDir.getRelative("pkg/unexpected");
    unexpectedSymlink.createSymbolicLink(sourceFile.asFragment());
    FileSystemUtils.appendIsoLatin1(sourceFile, "_modified");

    SandboxHelpers.updateContentMap(
        workDir.getParentDirectory(), sourceFile.getParentDirectory(), timestamp, contents);

    assertThat(knownSymlink.isSymbolicLink()).isTrue();
    assertThat(unexpectedSymlink.exists()).isFalse();
    assertThat(contents.dirMap().get("execroot").dirMap().get("pkg").fileMap())
        .containsEntry("input.txt", PathFragment.create("input.txt"));
    assertThat(contents.dirMap().get("execroot").dirMap().get("pkg").fileMap())
        .doesNotContainKey("unexpected");
  }

  @Test
  public void updateContentMap_deletesSymlinksWithReplacedTarget() throws Exception {
    Path realExecRoot = scratch.dir("/real_execroot");
    Path belowExecRoot = realExecRoot.getRelative("pkg/below");
    Path outsideExecRoot = fs.getPath("/outside/outside");
    PathFragment symlinkTarget = PathFragment.create("target");
    var inputs =
        new SandboxInputs(
            ImmutableMap.of(
                PathFragment.create("pkg/below"),
                belowExecRoot,
                PathFragment.create("pkg/replaced_below"),
                realExecRoot.getRelative("pkg/replaced_below"),
                PathFragment.create("pkg/outside"),
                outsideExecRoot,
                PathFragment.create("pkg/replaced_outside"),
                outsideExecRoot),
            ImmutableMap.of(),
            ImmutableMap.of(
                PathFragment.create("pkg/symlink"), symlinkTarget,
                PathFragment.create("pkg/replaced_symlink"), symlinkTarget));
    SandboxContents contents =
        SandboxHelpers.createContentMap(
            execRoot, realExecRoot, inputs, SandboxOutputs.getEmptyInstance());
    long timestamp = SandboxHelpers.takeContentMapTimestamp(execRoot.getParentDirectory());
    // What is on disk after the action: it has replaced three of its six inputs.
    Path pkg = execRoot.getRelative("pkg");
    pkg.createDirectoryAndParents();
    pkg.getRelative("below").createSymbolicLink(belowExecRoot);
    pkg.getRelative("replaced_below").createSymbolicLink(belowExecRoot);
    pkg.getRelative("outside").createSymbolicLink(outsideExecRoot);
    pkg.getRelative("replaced_outside").createSymbolicLink(belowExecRoot);
    pkg.getRelative("symlink").createSymbolicLink(symlinkTarget);
    pkg.getRelative("replaced_symlink").createSymbolicLink(PathFragment.create("other"));

    SandboxHelpers.updateContentMap(
        execRoot.getParentDirectory(), realExecRoot, timestamp, contents);

    SandboxContents pkgContents = contents.dirMap().get(execRoot.getBaseName()).dirMap().get("pkg");
    assertThat(pkgContents.fileMap().keySet()).containsExactly("below", "outside");
    assertThat(pkgContents.symlinkMap().keySet()).containsExactly("symlink");
    assertThat(pkg.getDirectoryEntries())
        .containsExactly(
            pkg.getRelative("below"), pkg.getRelative("outside"), pkg.getRelative("symlink"));
  }

  @Test
  public void updateContentMap_deletesEmptyInputWrittenInPlace() throws Exception {
    ManualClock clock = new ManualClock();
    Scratch scratch = new Scratch(new InMemoryFileSystem(clock, DigestHashFunction.SHA256));
    Path workDir = scratch.dir("/sandbox/workdir");
    Path written = scratch.file("/sandbox/workdir/pkg/written");
    Path untouched = scratch.file("/sandbox/workdir/pkg/untouched");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(written.relativeTo(workDir), null);
    files.put(untouched.relativeTo(workDir), null);
    SandboxContents contents = createContentMap(workDir, files);
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getFileSystem().getPath("/"));

    // This changes the file, but not its parent directory.
    FileSystemUtils.appendIsoLatin1(written, "content");
    SandboxHelpers.updateContentMap(
        workDir.getParentDirectory(), workDir, timestamp, contents);

    assertThat(written.exists()).isFalse();
    assertThat(untouched.exists()).isTrue();
    assertThat(contents.dirMap().get("workdir").dirMap().get("pkg").fileMap().keySet())
        .containsExactly("untouched");
  }

  @Test
  public void updateContentMap_deletesInputWrittenInPlaceIfSymlinksAreCopies() throws Exception {
    ManualClock clock = new ManualClock();
    InMemoryFileSystem copyingFs =
        new InMemoryFileSystem(clock, DigestHashFunction.SHA256) {
          @Override
          public boolean supportsSymbolicLinksNatively(PathFragment path) {
            return false;
          }
        };
    Scratch scratch = new Scratch(copyingFs);
    Path workDir = scratch.dir("/sandbox/workdir");
    Path written = scratch.file("/sandbox/workdir/pkg/written", "input");
    Path untouched = scratch.file("/sandbox/workdir/pkg/untouched", "input");
    SandboxContents contents =
        createContentMap(
            workDir,
            ImmutableMap.of(
                written.relativeTo(workDir), copyingFs.getPath("/source/written"),
                untouched.relativeTo(workDir), copyingFs.getPath("/source/untouched")));
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getFileSystem().getPath("/"));

    FileSystemUtils.appendIsoLatin1(written, "changed");
    SandboxHelpers.updateContentMap(
        workDir.getParentDirectory(), workDir, timestamp, contents);

    assertThat(written.exists()).isFalse();
    assertThat(untouched.exists()).isTrue();
    assertThat(contents.dirMap().get("workdir").dirMap().get("pkg").fileMap().keySet())
        .containsExactly("untouched");
  }

  /** Uses the native file system, as the change times after a move are up to the file system. */
  @Test
  public void updateContentMap_readsTreeBelowMovedDirectory(@TestParameter boolean moveWorkDir)
      throws Exception {
    Path root = TestUtils.createUniqueTmpDir(FileSystems.getNativeFileSystem());
    Path source = root.getRelative("source");
    source.createDirectory();
    Path from = root.getRelative("sandbox/workdir/from");
    Path to = root.getRelative(moveWorkDir ? "sandbox/workdir" : "sandbox/workdir/to");
    Path workDir = root.getRelative("sandbox/workdir");
    Map<PathFragment, Path> files = new HashMap<>();
    for (Path dir : ImmutableList.of(from, to)) {
      dir.getRelative("sub").createDirectoryAndParents();
      for (String name : ImmutableList.of("both", "only_" + dir.getBaseName())) {
        Path target = source.getRelative(dir.getBaseName() + "_" + name);
        FileSystemUtils.createEmptyFile(target);
        Path input = dir.getRelative("sub").getRelative(name);
        input.createSymbolicLink(target);
        files.put(input.relativeTo(workDir), target);
      }
    }
    SandboxContents contents = createContentMap(workDir, files);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(root);

    // `sub` now has other entries, but neither its change time nor that of the symlinks is new.
    Path aside = root.getRelative("sandbox/aside");
    from.renameTo(aside);
    to.deleteTree();
    aside.renameTo(to);
    SandboxHelpers.updateContentMap(workDir.getParentDirectory(), workDir, timestamp, contents);

    SandboxContents toContents = contents.dirMap().get("workdir");
    if (!moveWorkDir) {
      assertThat(toContents.dirMap().keySet()).containsExactly("to");
      toContents = toContents.dirMap().get("to");
    }
    assertThat(toContents.dirMap().get("sub").fileMap()).isEmpty();
    assertThat(to.getRelative("sub").getDirectoryEntries()).isEmpty();
  }

  @Test
  public void updateContentMap_doesNotReadUnchangedDirectories() throws Exception {
    ManualClock clock = new ManualClock();
    List<String> readDirs = new ArrayList<>();
    InMemoryFileSystem trackingFs =
        new InMemoryFileSystem(clock, DigestHashFunction.SHA256) {
          @Override
          public Collection<Dirent> readdir(PathFragment path, boolean followSymlinks)
              throws IOException {
            readDirs.add(path.getBaseName());
            return super.readdir(path, followSymlinks);
          }
        };
    Scratch scratch = new Scratch(trackingFs);
    Path workDir = scratch.dir("/sandbox/workdir");
    Path input = scratch.file("/sandbox/workdir/unchanged/sub/empty");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(input.relativeTo(workDir), null);
    SandboxContents contents = createContentMap(workDir, files);
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getFileSystem().getPath("/"));

    scratch.file("/sandbox/workdir/unexpected");
    readDirs.clear();
    SandboxHelpers.updateContentMap(
        workDir.getParentDirectory(), workDir, timestamp, contents);

    assertThat(readDirs).containsExactly("workdir");
    assertThat(input.exists()).isTrue();
  }

  @Test
  public void reusedSandbox_restoresDirectoryPermissions(
      @TestParameter boolean inMemoryContents,
      @TestParameter({"0000", "0444", "0555", "0700", "0777"}) String mode)
      throws Exception {
    ManualClock clock = new ManualClock();
    Scratch scratch = new Scratch(new InMemoryFileSystem(clock, DigestHashFunction.SHA256));
    Path workDir = scratch.dir("/sandbox/workdir");
    Path root = workDir.getParentDirectory();
    Path pkg = scratch.dir("/sandbox/workdir/pkg");
    Path sub = scratch.dir("/sandbox/workdir/pkg/sub");
    Path input = scratch.file("/sandbox/workdir/pkg/sub/empty");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(input.relativeTo(workDir), null);
    var inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
    ImmutableList<Path> dirs = ImmutableList.of(root, workDir, pkg, sub);
    root.getParentDirectory().chmod(0755);
    for (Path dir : dirs) {
      dir.chmod(0755);
    }
    SandboxContents contents = inMemoryContents ? createContentMap(workDir, files) : null;
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getFileSystem().getPath("/"));

    for (Path dir : dirs.reverse()) {
      dir.chmod(Integer.parseInt(mode, 8));
    }
    if (inMemoryContents) {
      SandboxHelpers.updateContentMap(root, workDir, timestamp, contents);
    }
    SandboxHelpers.cleanExisting(
        root,
        inputs,
        new LinkedHashSet<>(files.keySet()),
        new LinkedHashSet<>(ImmutableList.of(PathFragment.create("pkg/sub"))),
        workDir,
        treeDeleter,
        workDir,
        contents);

    for (Path dir : dirs) {
      assertThat(dir.stat().getPermissions()).isEqualTo(0755);
    }
  }

  @Test
  public void cleanExisting_deletesSymlinkInPlaceOfEmptyInput() throws Exception {
    // Creating the empty input would otherwise truncate the target of the symlink.
    Path target = scratch.file("/source/file", "content");
    PathFragment emptyInput = PathFragment.create("pkg/empty");
    Path symlink = execRoot.getRelative(emptyInput);
    symlink.getParentDirectory().createDirectory();
    symlink.createSymbolicLink(target);
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(emptyInput, null);
    Set<PathFragment> inputsToCreate = new LinkedHashSet<>(files.keySet());

    SandboxHelpers.cleanExisting(
        execRoot.getParentDirectory(),
        new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of()),
        inputsToCreate,
        new LinkedHashSet<>(ImmutableList.of(PathFragment.create("pkg"))),
        execRoot,
        treeDeleter);

    assertThat(symlink.exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(inputsToCreate).containsExactly(emptyInput);
  }

  private static SandboxContents createContentMap(Path workDir, Map<PathFragment, Path> files) {
    return SandboxHelpers.createContentMap(
        workDir,
        /* execRoot= */ workDir,
        new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of()),
        SandboxOutputs.getEmptyInstance());
  }

  @Test
  public void cleanExisting_withInMemoryContents_tracksEmptyInputs(
      @TestParameter boolean keepEmptyInput) throws Exception {
    PathFragment emptyInput = PathFragment.create("api/__init__.py");
    PathFragment sharedInput = PathFragment.create("api/shared.py");
    Path sharedSource = scratch.file("/inputs/shared.py", "shared");
    Path emptyFile = scratch.file("/sandbox/execroot/api/__init__.py");
    execRoot.getRelative(sharedInput).createSymbolicLink(sharedSource.asFragment());

    Map<PathFragment, Path> previousFiles = new HashMap<>();
    previousFiles.put(emptyInput, null);
    previousFiles.put(sharedInput, sharedSource);
    SandboxInputs previousInputs =
        new SandboxInputs(previousFiles, ImmutableMap.of(), ImmutableMap.of());
    SandboxContents sandboxContents =
        SandboxHelpers.createContentMap(
            execRoot,
            sharedSource.getParentDirectory(),
            previousInputs,
            SandboxOutputs.getEmptyInstance());

    Map<PathFragment, Path> currentFiles = new HashMap<>(previousFiles);
    if (!keepEmptyInput) {
      currentFiles.remove(emptyInput);
    }
    SandboxInputs currentInputs =
        new SandboxInputs(currentFiles, ImmutableMap.of(), ImmutableMap.of());
    Set<PathFragment> inputsToCreate = new LinkedHashSet<>();
    Set<PathFragment> dirsToCreate = new LinkedHashSet<>();
    SandboxHelpers.populateInputsAndDirsToCreate(
        ImmutableSet.of(),
        inputsToCreate,
        dirsToCreate,
        currentFiles.keySet(),
        SandboxOutputs.getEmptyInstance());

    SandboxHelpers.cleanExisting(
        execRoot.getParentDirectory(),
        currentInputs,
        inputsToCreate,
        dirsToCreate,
        execRoot,
        treeDeleter,
        sharedSource.getParentDirectory(),
        sandboxContents);

    assertThat(emptyFile.exists()).isEqualTo(keepEmptyInput);
    assertThat(inputsToCreate).isEmpty();
  }

  @Test
  public void cleanExisting_withInMemoryContents_matchesSymlinkTargets() throws Exception {
    Path realExecRoot = scratch.dir("/real_execroot");
    PathFragment samePathInput = PathFragment.create("pkg/same_path.txt");
    PathFragment runfilesInput = PathFragment.create("tool.runfiles/_main/pkg/runfile.txt");
    PathFragment outsideInput = PathFragment.create("pkg/outside.txt");
    PathFragment changedInput = PathFragment.create("pkg/changed.txt");
    PathFragment fileThenSymlinkInput = PathFragment.create("pkg/file_then_symlink");
    PathFragment symlinkInput = PathFragment.create("pkg/symlink");
    Map<PathFragment, Path> previousFiles = new HashMap<>();
    previousFiles.put(samePathInput, realExecRoot.getRelative(samePathInput));
    previousFiles.put(runfilesInput, realExecRoot.getRelative("pkg/runfile.txt"));
    previousFiles.put(outsideInput, fs.getPath("/outside/outside.txt"));
    previousFiles.put(changedInput, realExecRoot.getRelative("pkg/old.txt"));
    previousFiles.put(fileThenSymlinkInput, realExecRoot.getRelative("pkg/target.txt"));
    var previousInputs =
        new SandboxInputs(
            previousFiles,
            ImmutableMap.of(),
            ImmutableMap.of(symlinkInput, PathFragment.create("target.txt")));
    for (Map.Entry<PathFragment, Path> entry : previousFiles.entrySet()) {
      Path link = execRoot.getRelative(entry.getKey());
      link.getParentDirectory().createDirectoryAndParents();
      link.createSymbolicLink(entry.getValue());
    }
    execRoot.getRelative(symlinkInput).createSymbolicLink(PathFragment.create("target.txt"));
    SandboxContents sandboxContents =
        SandboxHelpers.createContentMap(
            execRoot, realExecRoot, previousInputs, SandboxOutputs.getEmptyInstance());

    Map<PathFragment, Path> currentFiles = new HashMap<>(previousFiles);
    currentFiles.put(changedInput, realExecRoot.getRelative("pkg/new.txt"));
    currentFiles.remove(fileThenSymlinkInput);
    // The symlink's target is the old file input's target relative to the exec root.
    var currentInputs =
        new SandboxInputs(
            currentFiles,
            ImmutableMap.of(),
            ImmutableMap.of(
                symlinkInput,
                PathFragment.create("target.txt"),
                fileThenSymlinkInput,
                PathFragment.create("pkg/target.txt")));
    Set<PathFragment> inputsToCreate = new LinkedHashSet<>();
    Set<PathFragment> dirsToCreate = new LinkedHashSet<>();
    SandboxHelpers.populateInputsAndDirsToCreate(
        ImmutableSet.of(),
        inputsToCreate,
        dirsToCreate,
        Iterables.concat(currentFiles.keySet(), currentInputs.getSymlinks().keySet()),
        SandboxOutputs.getEmptyInstance());

    SandboxHelpers.cleanExisting(
        execRoot.getParentDirectory(),
        currentInputs,
        inputsToCreate,
        dirsToCreate,
        execRoot,
        treeDeleter,
        realExecRoot,
        sandboxContents);

    assertThat(inputsToCreate).containsExactly(changedInput, fileThenSymlinkInput);
    assertThat(execRoot.getRelative(changedInput).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(execRoot.getRelative(fileThenSymlinkInput).exists(Symlinks.NOFOLLOW)).isFalse();
    assertThat(execRoot.getRelative(samePathInput).readSymbolicLink())
        .isEqualTo(realExecRoot.getRelative(samePathInput).asFragment());
    assertThat(execRoot.getRelative(runfilesInput).readSymbolicLink())
        .isEqualTo(realExecRoot.getRelative("pkg/runfile.txt").asFragment());
    assertThat(execRoot.getRelative(outsideInput).readSymbolicLink())
        .isEqualTo(PathFragment.create("/outside/outside.txt"));
    assertThat(execRoot.getRelative(symlinkInput).readSymbolicLink())
        .isEqualTo(PathFragment.create("target.txt"));
  }

  @Test
  public void populateInputsAndDirsToCreate_createsMappedDirectories() {
    ArtifactRoot outputRoot =
        ArtifactRoot.asDerivedRoot(execRoot, ArtifactRoot.RootType.OUTPUT, "outputs");
    ActionInput outputFile = ActionsTestUtil.createArtifact(outputRoot, "bin/config/dir/file");
    ActionInput outputDir =
        ActionsTestUtil.createTreeArtifactWithGeneratingAction(
            outputRoot, "bin/config/other_dir/subdir");
    PathMapper pathMapper =
        execPath -> PathFragment.create(execPath.getPathString().replace("config/", ""));
    Spawn spawn =
        new SpawnBuilder().withOutputs(outputFile, outputDir).setPathMapper(pathMapper).build();
    LinkedHashSet<PathFragment> writableDirs = new LinkedHashSet<>();
    LinkedHashSet<PathFragment> inputsToCreate = new LinkedHashSet<>();
    LinkedHashSet<PathFragment> dirsToCreate = new LinkedHashSet<>();

    SandboxHelpers.populateInputsAndDirsToCreate(
        writableDirs,
        inputsToCreate,
        dirsToCreate,
        ImmutableList.of(),
        SandboxHelpers.getOutputs(spawn));

    assertThat(writableDirs).isEmpty();
    assertThat(inputsToCreate).isEmpty();
    assertThat(dirsToCreate)
        .containsExactly(
            PathFragment.create("outputs/bin/dir"),
            PathFragment.create("outputs/bin/other_dir/subdir"));
  }

  @Test
  public void moveOutputs_movesFile(@TestParameter boolean forceCopy) throws Exception {
    if (forceCopy) {
      fs.forbidRenameTo();
    }

    Path sandboxFile = sandboxRoot.getRelative("output");
    FileSystemUtils.writeContent(sandboxFile, UTF_8, "hello");

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    Path realFile = execRoot.getRelative("output");
    assertThat(realFile.isFile()).isTrue();
    assertThat(FileSystemUtils.readContent(realFile, UTF_8)).isEqualTo("hello");
  }

  @Test
  public void moveOutputs_movesSymlink(@TestParameter boolean forceCopy) throws Exception {
    if (forceCopy) {
      fs.forbidRenameTo();
    }

    Path sandboxSymlink = sandboxRoot.getRelative("output");
    sandboxSymlink.createSymbolicLink(PathFragment.create("target"));

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    Path realSymlink = execRoot.getRelative("output");
    assertThat(realSymlink.isSymbolicLink()).isTrue();
    assertThat(realSymlink.readSymbolicLink()).isEqualTo(PathFragment.create("target"));
  }

  @Test
  public void moveOutputs_movesDirectory(@TestParameter boolean forceCopy) throws Exception {
    if (forceCopy) {
      fs.forbidRenameTo();
    }

    Path sandboxDir = sandboxRoot.getRelative("output");
    sandboxDir.createDirectoryAndParents();
    FileSystemUtils.writeContent(sandboxDir.getRelative("file"), UTF_8, "hello");
    sandboxDir.getRelative("symlink").createSymbolicLink(PathFragment.create("target"));
    sandboxDir.getRelative("subdir").createDirectoryAndParents();

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    Path realDir = execRoot.getRelative("output");
    assertThat(realDir.isDirectory()).isTrue();
    assertThat(realDir.getRelative("file").isFile()).isTrue();
    assertThat(FileSystemUtils.readContent(realDir.getRelative("file"), UTF_8)).isEqualTo("hello");
    assertThat(realDir.getRelative("symlink").isSymbolicLink()).isTrue();
    assertThat(realDir.getRelative("symlink").readSymbolicLink())
        .isEqualTo(PathFragment.create("target"));
    assertThat(realDir.getRelative("subdir").isDirectory()).isTrue();
  }

  @Test
  public void moveOutputs_ignoresMissing(@TestParameter boolean forceCopy) throws Exception {
    if (forceCopy) {
      fs.forbidRenameTo();
    }

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    assertThat(execRoot.getRelative("output").exists()).isFalse();
  }

  @Test
  public void moveOutputs_fixesPermissionsOnFileWhenCopying() throws Exception {
    fs.forbidRenameTo();

    Path sandboxFile = sandboxRoot.getRelative("output");
    FileSystemUtils.writeContent(sandboxFile, UTF_8, "hello");
    sandboxFile.chmod(0);

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    Path realFile = execRoot.getRelative("output");
    assertThat(realFile.isFile()).isTrue();
    assertThat(FileSystemUtils.readContent(realFile, UTF_8)).isEqualTo("hello");
  }

  @Test
  public void moveOutputs_fixesPermissionsOnDirectoryWhenCopying() throws Exception {
    fs.forbidRenameTo();

    Path sandboxDir = sandboxRoot.getRelative("output");
    sandboxDir.createDirectoryAndParents();
    FileSystemUtils.writeContent(sandboxDir.getRelative("file"), UTF_8, "hello");
    sandboxDir.chmod(0);

    Spawn spawn = new SpawnBuilder().withOutputs("output").build();
    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    Path realDir = execRoot.getRelative("output");
    assertThat(realDir.isDirectory()).isTrue();
    assertThat(realDir.getRelative("file").isFile()).isTrue();
    assertThat(FileSystemUtils.readContent(realDir.getRelative("file"), UTF_8)).isEqualTo("hello");
  }

  @Test
  public void moveOutputs_mappedPathMovedToUnmappedPath(@TestParameter boolean forceCopy)
      throws Exception {
    if (forceCopy) {
      fs.forbidRenameTo();
    }

    PathFragment unmappedOutputPath = PathFragment.create("bin/config/output");
    PathMapper pathMapper =
        execPath -> PathFragment.create(execPath.getPathString().replace("config/", ""));
    Spawn spawn =
        new SpawnBuilder()
            .withOutputs(unmappedOutputPath.getPathString())
            .setPathMapper(pathMapper)
            .build();
    PathFragment mappedOutputPath = PathFragment.create("bin/output");
    sandboxRoot.getRelative(mappedOutputPath).getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeLinesAs(
        sandboxRoot.getRelative(mappedOutputPath), UTF_8, "hello", "pathmapper");

    SandboxHelpers.moveOutputs(SandboxHelpers.getOutputs(spawn), sandboxRoot, execRoot);

    assertThat(
            FileSystemUtils.readLines(
                execRoot.getRelative(unmappedOutputPath.getPathString()), UTF_8))
        .containsExactly("hello", "pathmapper")
        .inOrder();
  }

  @Test
  public void asynchronousTreeDeleter_shutdown_waitsForPendingDeletions() throws Exception {
    CountDownLatch deletionStarted = new CountDownLatch(1);
    CountDownLatch allowDeletionToComplete = new CountDownLatch(1);

    FileSystem customFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public boolean delete(PathFragment path) throws IOException {
            deletionStarted.countDown();
            try {
              allowDeletionToComplete.await();
            } catch (InterruptedException e) {
              throw new IOException(e);
            }
            return super.delete(path);
          }
        };

    Scratch customScratch = new Scratch(customFs);
    Path trashBase = customScratch.dir("/trash");
    Path dir = customScratch.dir("/dir");
    customScratch.file("/dir/file.txt");

    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(trashBase);
    deleter.deleteTree(dir);

    // Wait until background thread starts deleting
    deletionStarted.await();

    ScheduledExecutorService executor = Executors.newSingleThreadScheduledExecutor();
    executorToCleanup = executor;
    var unused = executor.schedule(allowDeletionToComplete::countDown, 100, TimeUnit.MILLISECONDS);

    deleter.shutdown();

    assertThat(trashBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void asynchronousTreeDeleter_differentFileSystem_deletesSynchronously() throws Exception {
    FileSystem fs1 = new InMemoryFileSystem(DigestHashFunction.SHA256);
    FileSystem fs2 = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path trashBase = fs1.getPath("/trash");
    Path dir = fs2.getPath("/dir");
    dir.createDirectoryAndParents();
    dir.getChild("file.txt").createDirectoryAndParents();

    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(trashBase);
    deleter.deleteTree(dir);
    deleter.shutdown();

    assertThat(dir.exists()).isFalse();
    assertThat(trashBase.exists()).isFalse();
  }

  @Test
  public void asynchronousTreeDeleter_setThreads_allowsQueuedTasksToDrainInParallel()
      throws Exception {
    CountDownLatch task1Started = new CountDownLatch(1);
    CountDownLatch task2Started = new CountDownLatch(1);
    CountDownLatch allowActiveTasksToComplete = new CountDownLatch(1);

    CountDownLatch task3Started = new CountDownLatch(1);
    CountDownLatch task4Started = new CountDownLatch(1);
    CountDownLatch allowQueuedTasksToComplete = new CountDownLatch(1);

    FileSystem customFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public boolean delete(PathFragment path) throws IOException {
            String base = path.getBaseName();
            switch (base) {
              case "file1.txt" -> {
                task1Started.countDown();
                awaitLatch(allowActiveTasksToComplete);
              }
              case "file2.txt" -> {
                task2Started.countDown();
                awaitLatch(allowActiveTasksToComplete);
              }
              case "file3.txt" -> {
                task3Started.countDown();
                awaitLatch(allowQueuedTasksToComplete);
              }
              case "file4.txt" -> {
                task4Started.countDown();
                awaitLatch(allowQueuedTasksToComplete);
              }
              default -> {}
            }
            return super.delete(path);
          }

          private void awaitLatch(CountDownLatch latch) throws IOException {
            try {
              latch.await();
            } catch (InterruptedException e) {
              throw new IOException(e);
            }
          }
        };

    Scratch customScratch = new Scratch(customFs);
    Path trashBase = customScratch.dir("/trash");
    Path dir1 = customScratch.dir("/dir1");
    Path dir2 = customScratch.dir("/dir2");
    Path dir3 = customScratch.dir("/dir3");
    Path dir4 = customScratch.dir("/dir4");
    customScratch.file("/dir1/file1.txt");
    customScratch.file("/dir2/file2.txt");
    customScratch.file("/dir3/file3.txt");
    customScratch.file("/dir4/file4.txt");

    AsynchronousTreeDeleter deleter = new AsynchronousTreeDeleter(trashBase);
    // Expand pool to 2 threads
    deleter.setThreads(2);
    // Queue task 1 and task 2 (occupying both workers)
    deleter.deleteTree(dir1);
    deleter.deleteTree(dir2);

    // Wait until both workers are actively running task 1 and task 2
    assertThat(task1Started.await(5, TimeUnit.SECONDS)).isTrue();
    assertThat(task2Started.await(5, TimeUnit.SECONDS)).isTrue();

    // Now submit task 3 and task 4 into the backlog queue
    deleter.deleteTree(dir3);
    deleter.deleteTree(dir4);

    // Downsize corePoolSize to 1 thread immediately (simulating post-startup reset)
    deleter.setThreads(1);

    // Allow task 1 and task 2 to complete, releasing the workers to drain the queue
    allowActiveTasksToComplete.countDown();

    // Both queued tasks (task 3 and task 4) should still be executed in parallel by the 2 workers
    assertThat(task3Started.await(5, TimeUnit.SECONDS)).isTrue();
    assertThat(task4Started.await(5, TimeUnit.SECONDS)).isTrue();

    // Allow queued tasks to finish
    allowQueuedTasksToComplete.countDown();

    deleter.shutdown();

    assertThat(trashBase.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void sandboxStash_reinitialization_replacesInstance() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase1 = scratch.dir("/sandbox_stash_reinit_1");
    Path sandboxBase2 = scratch.dir("/sandbox_stash_reinit_2");

    SandboxStash.initialize(sandboxBase1, options, new SynchronousTreeDeleter());
    SandboxStash stash1 = SandboxStash.getInstanceForTesting();
    assertThat(stash1).isNotNull();

    // Re-initialize with a different sandbox base
    SandboxStash.initialize(sandboxBase2, options, new SynchronousTreeDeleter());
    SandboxStash stash2 = SandboxStash.getInstanceForTesting();
    assertThat(stash2).isNotNull();
    assertThat(stash2).isNotSameInstanceAs(stash1);

    // Disable reuse
    SandboxOptions optionsDisabled =
        Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions();
    SandboxStash.initialize(sandboxBase2, optionsDisabled, null);
    assertThat(SandboxStash.getInstanceForTesting()).isNull();
  }

  @Test
  public void updateContentMap_detectsAndDeletesModifiedRegularFiles() throws Exception {
    ManualClock clock = new ManualClock();
    Scratch scratch = new Scratch(new InMemoryFileSystem(clock, DigestHashFunction.SHA256));
    Path workDir = scratch.dir("/sandbox/execroot");
    Path unmodifiedFile = scratch.file("/sandbox/execroot/api/unmodified.txt");
    Path modifiedFile = scratch.file("/sandbox/execroot/api/modified.txt");
    PathFragment unmodifiedInput = PathFragment.create("api/unmodified.txt");
    PathFragment modifiedInput = PathFragment.create("api/modified.txt");
    Map<PathFragment, Path> files = new HashMap<>();
    files.put(unmodifiedInput, null);
    files.put(modifiedInput, null);
    SandboxInputs inputs = new SandboxInputs(files, ImmutableMap.of(), ImmutableMap.of());
    SandboxContents contents =
        SandboxHelpers.createContentMap(
            workDir,
            scratch.getFileSystem().getPath("/real_execroot"),
            inputs,
            SandboxOutputs.getEmptyInstance());
    clock.advanceMillis(1);
    long timestamp = SandboxHelpers.takeContentMapTimestamp(workDir.getParentDirectory());

    Path unexpectedFile = scratch.file("/sandbox/execroot/api/unexpected.txt", "unexpected");
    FileSystemUtils.appendIsoLatin1(modifiedFile, "modified");

    SandboxHelpers.updateContentMap(workDir.getParentDirectory(), execRoot, timestamp, contents);

    assertThat(unmodifiedFile.exists()).isTrue();
    assertThat(modifiedFile.exists()).isFalse();
    assertThat(unexpectedFile.exists()).isFalse();
    assertThat(contents.dirMap().get("execroot").dirMap().get("api").fileMap())
        .containsEntry("unmodified.txt", null);
    assertThat(contents.dirMap().get("execroot").dirMap().get("api").fileMap())
        .doesNotContainKey("modified.txt");
    assertThat(contents.dirMap().get("execroot").dirMap().get("api").fileMap())
        .doesNotContainKey("unexpected.txt");
  }

  @Test
  public void takeContentMapTimestamp_touchesRootAgainAfterReadingItsChangeTime() throws Exception {
    // On Linux file systems with multigrain timestamps, only a change made after reading the
    // previous change time gets a fine-grained timestamp.
    List<String> rootOperations = new ArrayList<>();
    InMemoryFileSystem trackingFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public synchronized void setLastModifiedTimeNanos(PathFragment path, long newTime)
              throws IOException {
            if (path.getBaseName().equals("sandbox")) {
              rootOperations.add("touch");
            }
            super.setLastModifiedTimeNanos(path, newTime);
          }

          @Override
          public FileStatus stat(PathFragment path, boolean followSymlinks) throws IOException {
            if (path.getBaseName().equals("sandbox")) {
              rootOperations.add("stat");
            }
            return super.stat(path, followSymlinks);
          }
        };
    Path root = trackingFs.getPath("/sandbox");
    root.createDirectoryAndParents();
    rootOperations.clear();

    long timestamp = SandboxHelpers.takeContentMapTimestamp(root);

    assertThat(rootOperations).containsExactly("touch", "stat", "touch", "stat").inOrder();
    assertThat(timestamp).isEqualTo(root.stat().getLastChangeTimeNanos());
  }

  @Test
  public void sandboxStash_reusedStashesDoNotTriggerDeleteTreeOnExecroot() throws Exception {
    AtomicInteger execrootDeleteCount = new AtomicInteger(0);
    InMemoryFileSystem trackingFs =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public void deleteTree(PathFragment path) throws IOException {
            if (path.getBaseName().equals("execroot")) {
              execrootDeleteCount.incrementAndGet();
            }
            super.deleteTree(path);
          }
        };
    Scratch trackingScratch = new Scratch(trackingFs);
    Path sandboxBase = trackingScratch.dir("/sandbox_stash_reuse");
    Path sandbox1 = trackingScratch.dir("/sandbox_stash_reuse/1");
    Path execroot1 = sandbox1.getChild("execroot");
    execroot1.createDirectoryAndParents();
    Path file1 = trackingScratch.file("/sandbox_stash_reuse/1/execroot/file.txt", "content");

    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      SandboxContents contents = new SandboxContents();
      contents.fileMap().put("file.txt", null);
      SandboxStash.setPathContents(sandbox1, contents);
      SandboxStash.setLastModified(sandbox1, file1.stat().getLastChangeTimeNanos() + 1);

      SandboxStash.stashSandbox(
          sandbox1,
          execRoot,
          "Mnemonic",
          ImmutableMap.of(),
          SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
          new SynchronousTreeDeleter(),
          null);

      assertThat(stash.getReadyStashesForTesting().get("Mnemonic")).isNotEmpty();

      // Reset count after stashing setup
      execrootDeleteCount.set(0);

      // Prepare second sandbox: with deferred creation, sandbox2/execroot does not exist yet.
      Path sandbox2 = trackingScratch.dir("/sandbox_stash_reuse/2");
      Path sandboxExecroot2 = sandbox2.getChild("execroot");
      assertThat(sandboxExecroot2.exists()).isFalse();

      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(
              sandbox2,
              "Mnemonic",
              ImmutableMap.of(),
              SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
              null);

      assertThat(taken).isNotNull();
      assertThat(taken).isPresent();
      assertThat(sandboxExecroot2.exists()).isTrue();
      assertThat(sandboxExecroot2.getChild("file.txt").exists()).isTrue();

      // Verify that deleteTree was never called on execroot during reuse
      assertThat(execrootDeleteCount.get()).isEqualTo(0);
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_inMemoryStashImmediatelyReadyAfterStashing() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_immediate");
    Path sandbox1 = scratch.dir("/sandbox_stash_immediate/1");
    Path execroot1 = sandbox1.getChild("execroot");
    execroot1.createDirectoryAndParents();
    Path file1 = scratch.file("/sandbox_stash_immediate/1/execroot/file.txt", "content");

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      SandboxContents contents = new SandboxContents();
      contents.fileMap().put("file.txt", null);
      SandboxStash.setPathContents(sandbox1, contents);
      SandboxStash.setLastModified(sandbox1, file1.stat().getLastChangeTimeNanos() + 1);

      SandboxStash.stashSandbox(
          sandbox1,
          execRoot,
          "Mnemonic",
          ImmutableMap.of(),
          SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
          new SynchronousTreeDeleter(),
          null);

      // Verify that tmp_sandbox_stash was never created (1-step direct rename)
      Path tmpStashDir = sandboxBase.getChild(SandboxStash.TEMPORARY_SANDBOX_STASH_BASE);
      assertThat(tmpStashDir.exists()).isFalse();

      // The stash is immediately in readyStashes as soon as stashSandbox returns
      assertThat(stash.getReadyStashesForTesting().get("Mnemonic")).isNotEmpty();

      Path sandbox2 = scratch.dir("/sandbox_stash_immediate/2");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(
              sandbox2,
              "Mnemonic",
              ImmutableMap.of(),
              SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
              null);
      assertThat(taken).isNotNull();
      assertThat(taken).isPresent();
      assertThat(taken.get().fileMap()).containsKey("file.txt");
      assertThat(sandbox2.getChild("execroot").getChild("file.txt").exists()).isTrue();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_concurrentWorkerThreadsClaimingStashesDoNotRaceOrDoubleClaim()
      throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_concurrent");
    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      int numStashes = 3;
      for (int i = 0; i < numStashes; i++) {
        Path sandbox = scratch.dir("/sandbox_stash_concurrent/source_" + i);
        Path execroot = sandbox.getChild("execroot");
        execroot.createDirectoryAndParents();
        Path file =
            scratch.file(
                execroot.getChild("file_" + i + ".txt").asFragment().getPathString(),
                "content_" + i);
        SandboxContents contents = new SandboxContents();
        contents.fileMap().put("file_" + i + ".txt", null);
        SandboxStash.setPathContents(sandbox, contents);
        SandboxStash.setLastModified(sandbox, file.stat().getLastChangeTimeNanos() + 1);

        SandboxStash.stashSandbox(
            sandbox,
            execRoot,
            "Mnemonic",
            ImmutableMap.of(),
            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
            new SynchronousTreeDeleter(),
            null);
      }

      assertThat(stash.getReadyStashesForTesting().get("Mnemonic")).hasSize(numStashes);

      // Launch 10 concurrent threads to claim stashes
      int numThreads = 10;
      ExecutorService executor = Executors.newFixedThreadPool(numThreads);
      CyclicBarrier startBarrier = new CyclicBarrier(numThreads);
      CountDownLatch doneLatch = new CountDownLatch(numThreads);
      AtomicInteger successfulClaims = new AtomicInteger(0);
      AtomicInteger errors = new AtomicInteger(0);
      List<Optional<SandboxContents>> claimResults = new ArrayList<>();

      for (int i = 0; i < numThreads; i++) {
        final int threadId = i;
        var unused =
            executor.submit(
                () -> {
                  try {
                    Path sandbox = scratch.dir("/sandbox_stash_concurrent/dest_" + threadId);
                    startBarrier.await();
                    Optional<SandboxContents> result =
                        SandboxStash.takeStashedSandbox(
                            sandbox,
                            "Mnemonic",
                            ImmutableMap.of(),
                            SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                            null);
                    if (result != null) {
                      successfulClaims.incrementAndGet();
                      synchronized (claimResults) {
                        claimResults.add(result);
                      }
                    }
                  } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    errors.incrementAndGet();
                  } catch (Exception e) {
                    errors.incrementAndGet();
                  } finally {
                    doneLatch.countDown();
                  }
                });
      }

      assertThat(doneLatch.await(5, TimeUnit.SECONDS)).isTrue();
      executor.shutdown();
      assertThat(errors.get()).isEqualTo(0);

      // Exactly numStashes threads must have successfully claimed stashes without racing or
      // double-claiming
      assertThat(successfulClaims.get()).isEqualTo(numStashes);
      synchronized (claimResults) {
        assertThat(claimResults).hasSize(numStashes);
      }
      // Ready stashes must now be completely empty
      assertThat(stash.getReadyStashesForTesting().get("Mnemonic")).isEmpty();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_losingRaceForStashKeepsWinnersRunfilesMapping() throws Exception {
    // Regression test for https://github.com/bazelbuild/bazel/issues/31086: without in-memory
    // stashes, concurrent test actions compete for stashes by renaming them. The loser must not
    // drop the bookkeeping that the winner still needs to relocate the stashed runfiles directory.
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--noexperimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_runfiles_race");
    Path sandbox1 = scratch.dir("/sandbox_stash_runfiles_race/1");
    String firstRunfiles = "bazel-out/bin/pkg/first_test.runfiles";
    String secondRunfiles = "bazel-out/bin/pkg/second_test.runfiles";
    scratch.file(
        "/sandbox_stash_runfiles_race/1/execroot/ws/" + firstRunfiles + "/ws/pkg/first_test",
        "content");
    ImmutableMap<String, String> firstEnv =
        ImmutableMap.of(
            "TEST_WORKSPACE", "ws", "TEST_SRCDIR", firstRunfiles, "TEST_TMPDIR", "/tmp");
    ImmutableMap<String, String> secondEnv =
        ImmutableMap.of(
            "TEST_WORKSPACE", "ws", "TEST_SRCDIR", secondRunfiles, "TEST_TMPDIR", "/tmp");
    // Two outputs so that this is not mistaken for a test XML generation spawn.
    SandboxOutputs testOutputs =
        SandboxOutputs.create(
            ImmutableSet.of(PathFragment.create("test.log"), PathFragment.create("test.xml")),
            ImmutableSet.of());

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      SandboxStash.stashSandbox(
          sandbox1,
          execRoot,
          "TestRunner",
          firstEnv,
          testOutputs,
          new SynchronousTreeDeleter(),
          null);

      Path stashDir = sandboxBase.getChild(SandboxStash.SANDBOX_STASH_BASE).getChild("TestRunner");
      Path stashedSandbox = Iterables.getOnlyElement(stashDir.getDirectoryEntries());
      Path stashedExecroot = stashedSandbox.getChild("execroot");
      assertThat(stash.getStashPathToRunfilesDirForTesting())
          .containsEntry(stashedExecroot, "ws/" + firstRunfiles);

      // Simulate another thread having just moved the stashed execroot into its own sandbox, but
      // not yet having looked up where the runfiles directory is located within it.
      Path movedExecroot = sandboxBase.getChild("moved_execroot");
      stashedExecroot.renameTo(movedExecroot);

      Path sandbox2 = scratch.dir("/sandbox_stash_runfiles_race/2");
      assertThat(
              SandboxStash.takeStashedSandbox(sandbox2, "TestRunner", secondEnv, testOutputs, null))
          .isNull();
      assertThat(stash.getStashPathToRunfilesDirForTesting())
          .containsEntry(stashedExecroot, "ws/" + firstRunfiles);

      // The other thread must still be able to relocate the runfiles directory of its stash.
      movedExecroot.renameTo(stashedExecroot);
      Path sandbox3 = scratch.dir("/sandbox_stash_runfiles_race/3");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(sandbox3, "TestRunner", secondEnv, testOutputs, null);
      assertThat(taken).isNotNull();
      assertThat(taken).isEmpty();
      assertThat(
              sandbox3.getRelative("execroot/ws/" + secondRunfiles + "/ws/pkg/first_test").exists())
          .isTrue();
      assertThat(sandbox3.getRelative("execroot/ws/" + firstRunfiles).exists()).isFalse();
      assertThat(stash.getStashPathToRunfilesDirForTesting()).doesNotContainKey(stashedExecroot);
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_stashWithUnknownRunfilesDirIsReusedWithoutRelocation() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--noexperimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_unknown_runfiles");
    String firstRunfiles = "bazel-out/bin/pkg/first_test.runfiles";
    String secondRunfiles = "bazel-out/bin/pkg/second_test.runfiles";
    ImmutableMap<String, String> secondEnv =
        ImmutableMap.of(
            "TEST_WORKSPACE", "ws", "TEST_SRCDIR", secondRunfiles, "TEST_TMPDIR", "/tmp");
    SandboxOutputs testOutputs =
        SandboxOutputs.create(
            ImmutableSet.of(PathFragment.create("test.log"), PathFragment.create("test.xml")),
            ImmutableSet.of());

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      // The first access clears out any existing stashes, so trigger it before creating one.
      Path sandbox1 = scratch.dir("/sandbox_stash_unknown_runfiles/1");
      assertThat(
              SandboxStash.takeStashedSandbox(sandbox1, "TestRunner", secondEnv, testOutputs, null))
          .isNull();

      // A stash whose runfiles directory is not tracked, e.g. because it was created while
      // --experimental_inmemory_sandbox_stashes was enabled.
      Path stashDir = sandboxBase.getChild(SandboxStash.SANDBOX_STASH_BASE).getChild("TestRunner");
      Path stashedRunfile =
          stashDir.getRelative("1/execroot/ws/" + firstRunfiles + "/ws/pkg/first_test");
      scratch.file(stashedRunfile.getPathString(), "content");

      Path sandbox2 = scratch.dir("/sandbox_stash_unknown_runfiles/2");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(sandbox2, "TestRunner", secondEnv, testOutputs, null);
      assertThat(taken).isNotNull();
      assertThat(taken).isEmpty();
      // The runfiles directory is left in place and will be cleaned up as stale content.
      assertThat(
              sandbox2.getRelative("execroot/ws/" + firstRunfiles + "/ws/pkg/first_test").exists())
          .isTrue();
      assertThat(sandbox2.getRelative("execroot/ws/" + secondRunfiles).exists()).isFalse();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_reportsReuseIfTestDeletedItsRunfilesDir(
      @TestParameter boolean inMemoryStashes) throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes=" + inMemoryStashes)
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_deleted_runfiles");
    ImmutableMap<String, String> env =
        ImmutableMap.of(
            "TEST_WORKSPACE",
            "ws",
            "TEST_SRCDIR",
            "bazel-out/bin/pkg/test.runfiles",
            "TEST_TMPDIR",
            "/tmp");
    SandboxOutputs testOutputs =
        SandboxOutputs.create(
            ImmutableSet.of(PathFragment.create("test.log"), PathFragment.create("test.xml")),
            ImmutableSet.of());

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      Path sandbox1 = scratch.dir("/sandbox_stash_deleted_runfiles/1");
      Path workDir = scratch.dir("/sandbox_stash_deleted_runfiles/1/execroot/ws");
      Path source = scratch.file("/source/stale", "stale");
      Path stale = workDir.getChild("stale");
      stale.createSymbolicLink(source);
      if (inMemoryStashes) {
        SandboxContents contents =
            createContentMap(workDir, ImmutableMap.of(stale.relativeTo(workDir), source));
        SandboxStash.setPathContents(sandbox1, contents);
        SandboxStash.setLastModified(
            sandbox1, stale.stat(Symlinks.NOFOLLOW).getLastChangeTimeNanos() + 1);
      }
      SandboxStash.stashSandbox(
          sandbox1, execRoot, "TestRunner", env, testOutputs, treeDeleter, /* target= */ null);

      Path sandbox2 = scratch.dir("/sandbox_stash_deleted_runfiles/2");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(sandbox2, "TestRunner", env, testOutputs, null);

      // Null would mean that there is nothing to clean up in the new sandbox.
      assertThat(sandbox2.getRelative("execroot/ws/stale").exists()).isTrue();
      assertThat(taken).isNotNull();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_doesNotMoveRunfilesDirThroughSymlink(
      @TestParameter boolean symlinkAtSource) throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--noexperimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_symlinked_parent");
    ImmutableMap<String, String> envA =
        ImmutableMap.of(
            "TEST_WORKSPACE", "ws", "TEST_SRCDIR", "bin/p1/a.runfiles", "TEST_TMPDIR", "/tmp");
    ImmutableMap<String, String> envB =
        ImmutableMap.of(
            "TEST_WORKSPACE", "ws", "TEST_SRCDIR", "bin/p2/b.runfiles", "TEST_TMPDIR", "/tmp");
    SandboxOutputs testOutputs =
        SandboxOutputs.create(
            ImmutableSet.of(PathFragment.create("test.log"), PathFragment.create("test.xml")),
            ImmutableSet.of());

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      Path sandbox1 = scratch.dir("/sandbox_stash_symlinked_parent/1");
      Path bin = scratch.dir("/sandbox_stash_symlinked_parent/1/execroot/ws/bin");
      Path outside = scratch.dir("/outside");
      if (symlinkAtSource) {
        scratch.file("/outside/a.runfiles/file");
        bin.getChild("p1").createSymbolicLink(outside);
      } else {
        bin.getRelative("p1/a.runfiles").createDirectoryAndParents();
        bin.getChild("p2").createSymbolicLink(outside);
      }
      SandboxStash.stashSandbox(
          sandbox1, execRoot, "TestRunner", envA, testOutputs, treeDeleter, /* target= */ null);

      Path sandbox2 = scratch.dir("/sandbox_stash_symlinked_parent/2");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(sandbox2, "TestRunner", envB, testOutputs, null);

      assertThat(taken).isNotNull();
      if (symlinkAtSource) {
        assertThat(outside.getRelative("a.runfiles/file").exists()).isTrue();
      } else {
        assertThat(outside.getDirectoryEntries()).isEmpty();
      }
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_prefersStashFromSamePackage() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--noexperimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_same_package");
    SandboxOutputs outputs = SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of());

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      for (String pkg : ImmutableList.of("a/b/c", "a/b/d", "a/x")) {
        Path sandbox = scratch.dir("/sandbox_stash_same_package/" + pkg);
        scratch.file(sandbox.getRelative("execroot/" + pkg + "/marker").getPathString());
        SandboxStash.stashSandbox(
            sandbox,
            execRoot,
            "Mnemonic",
            ImmutableMap.of(),
            outputs,
            new SynchronousTreeDeleter(),
            Label.parseCanonicalUnchecked("//" + pkg + ":target"));
      }

      Path sandbox = scratch.dir("/sandbox_stash_same_package/new");
      Optional<SandboxContents> taken =
          SandboxStash.takeStashedSandbox(
              sandbox,
              "Mnemonic",
              ImmutableMap.of(),
              outputs,
              Label.parseCanonicalUnchecked("//a/b/c:other"));
      assertThat(taken).isNotNull();
      assertThat(sandbox.getRelative("execroot/a/b/c/marker").exists()).isTrue();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_directoryCachingAvoidsRepeatedSyscalls() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_cache");
    Path sandbox = scratch.dir("/sandbox_stash_cache/1");
    Path execroot = sandbox.getChild("execroot");
    execroot.createDirectoryAndParents();
    Path file = scratch.file("/sandbox_stash_cache/1/execroot/file.txt", "content");

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      SandboxContents contents = new SandboxContents();
      contents.fileMap().put("file.txt", null);
      SandboxStash.setPathContents(sandbox, contents);
      SandboxStash.setLastModified(sandbox, file.stat().getLastChangeTimeNanos() + 1);

      SandboxStash.stashSandbox(
          sandbox,
          execRoot,
          "Mnemonic",
          ImmutableMap.of(),
          SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
          new SynchronousTreeDeleter(),
          null);

      // Verify that the mnemonic stash directory was cached in memory
      assertThat(stash.getMnemonicStashDirsForTesting()).containsKey("Mnemonic");
      Path cached = stash.getMnemonicStashDirsForTesting().get("Mnemonic");
      assertThat(cached).isNotNull();
      assertThat(cached.exists()).isTrue();
      assertThat(cached.getBaseName()).isEqualTo("Mnemonic");
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_concurrentAccessWaitsForInitialStashClearing() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_clear_race");
    Path stashBase = sandboxBase.getChild(SandboxStash.SANDBOX_STASH_BASE);
    stashBase.createDirectoryAndParents();

    // Populate old stash entries before initialization
    for (int i = 0; i < 5; i++) {
      Path oldEntry = stashBase.getChild("old_mnemonic_" + i);
      oldEntry.createDirectoryAndParents();
      scratch.file(oldEntry.getChild("old_file.txt").asFragment().getPathString(), "old");
    }

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      int numThreads = 8;
      ExecutorService executor = Executors.newFixedThreadPool(numThreads);
      CyclicBarrier startBarrier = new CyclicBarrier(numThreads);
      CountDownLatch doneLatch = new CountDownLatch(numThreads);
      AtomicInteger errors = new AtomicInteger(0);

      for (int i = 0; i < numThreads; i++) {
        final int threadId = i;
        var unused =
            executor.submit(
                () -> {
                  try {
                    startBarrier.await();
                    Path sandbox = scratch.dir("/sandbox_stash_clear_race/thread_" + threadId);
                    Path execroot = sandbox.getChild("execroot");
                    execroot.createDirectoryAndParents();
                    Path file =
                        scratch.file(
                            execroot.getChild("file.txt").asFragment().getPathString(), "data");

                    SandboxContents contents = new SandboxContents();
                    contents.fileMap().put("file.txt", null);
                    SandboxStash.setPathContents(sandbox, contents);
                    SandboxStash.setLastModified(sandbox, file.stat().getLastChangeTimeNanos() + 1);

                    SandboxStash.stashSandbox(
                        sandbox,
                        execRoot,
                        "Mnemonic_" + threadId,
                        ImmutableMap.of(),
                        SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
                        new SynchronousTreeDeleter(),
                        null);
                  } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    errors.incrementAndGet();
                  } catch (Exception e) {
                    errors.incrementAndGet();
                  } finally {
                    doneLatch.countDown();
                  }
                });
      }

      assertThat(doneLatch.await(5, TimeUnit.SECONDS)).isTrue();
      executor.shutdown();
      assertThat(errors.get()).isEqualTo(0);

      // Verify all old entries were removed
      for (int i = 0; i < 5; i++) {
        assertThat(stashBase.getChild("old_mnemonic_" + i).exists()).isFalse();
      }

      // Verify all new mnemonic stash directories were created without being deleted by the
      // clearing loop
      for (int i = 0; i < numThreads; i++) {
        Path mnemonicDir = stashBase.getChild("Mnemonic_" + i);
        assertThat(mnemonicDir.exists()).isTrue();
      }
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_unStashedOrAbortedSpawnsDoNotLeakPathToContents() throws Exception {
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();
    Path sandboxBase = scratch.dir("/sandbox_stash_no_leak");
    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      // 1. Test XML generation / coverage spawn (TestRunner with 1 output) returns early from
      // stashSandbox and must not leak its entry in pathToContents.
      Path xmlSpawnSandbox = scratch.dir("/sandbox_stash_no_leak/xml_spawn");
      xmlSpawnSandbox.getChild("execroot").createDirectoryAndParents();
      SandboxStash.setPathContents(xmlSpawnSandbox, new SandboxContents());
      SandboxStash.setLastModified(xmlSpawnSandbox, 100L);
      SandboxOutputs singleOutput =
          SandboxOutputs.create(
              ImmutableSet.of(PathFragment.create("test.xml")), ImmutableSet.of());
      SandboxStash.stashSandbox(
          xmlSpawnSandbox,
          execRoot,
          "TestRunner",
          ImmutableMap.of(),
          singleOutput,
          new SynchronousTreeDeleter(),
          null);
      assertThat(stash.pathToContents).doesNotContainKey(xmlSpawnSandbox);
      assertThat(stash.getReadyStashesForTesting().get("TestRunner")).isNull();

      // 2. A spawn whose sandbox creation was aborted before setLastModified must not leak its
      // entry in pathToContents or stash an incomplete sandbox.
      Path abortedSandbox = scratch.dir("/sandbox_stash_no_leak/aborted_spawn");
      abortedSandbox.getChild("execroot").createDirectoryAndParents();
      SandboxStash.setPathContents(abortedSandbox, new SandboxContents());
      SandboxStash.stashSandbox(
          abortedSandbox,
          execRoot,
          "Mnemonic",
          ImmutableMap.of(),
          SandboxOutputs.create(ImmutableSet.of(), ImmutableSet.of()),
          new SynchronousTreeDeleter(),
          null);
      assertThat(stash.pathToContents).doesNotContainKey(abortedSandbox);
      assertThat(stash.getReadyStashesForTesting().get("Mnemonic")).isNull();
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }

  @Test
  public void sandboxStash_renameUpdatingDirectoryCtime_updatesContentMapBeforeRename()
      throws Exception {
    ManualClock manualClock = new ManualClock();
    AtomicInteger wsReaddirCount = new AtomicInteger(0);
    InMemoryFileSystem ctimeUpdatingRenameFs =
        new InMemoryFileSystem(manualClock, DigestHashFunction.SHA256) {
          @Override
          public synchronized void setLastModifiedTimeNanos(PathFragment path, long newTime)
              throws IOException {
            if (newTime == Path.NOW_SENTINEL_TIME) {
              manualClock.advanceMillis(1);
            }
            super.setLastModifiedTimeNanos(path, newTime);
          }

          @Override
          public void renameTo(PathFragment sourcePath, PathFragment targetPath)
              throws IOException {
            super.renameTo(sourcePath, targetPath);
            // Simulate filesystems (such as macOS APFS) where renaming execroot updates ctime on
            // moved directory entries after takeContentMapTimestamp was recorded.
            bumpCtimeRecursively(getPath(targetPath));
          }

          private void bumpCtimeRecursively(Path currentPath) throws IOException {
            currentPath.setLastModifiedTimeNanos(Path.NOW_SENTINEL_TIME);
            if (currentPath.isDirectory(Symlinks.NOFOLLOW)) {
              for (Dirent dirent : currentPath.readdir(Symlinks.NOFOLLOW)) {
                bumpCtimeRecursively(currentPath.getChild(dirent.getName()));
              }
            }
          }

          @Override
          public synchronized Collection<String> getDirectoryEntries(PathFragment path)
              throws IOException {
            if (path.getBaseName().equals("ws")) {
              wsReaddirCount.incrementAndGet();
            }
            return super.getDirectoryEntries(path);
          }
        };
    Scratch apfsScratch = new Scratch(ctimeUpdatingRenameFs);
    Path sandboxBase = apfsScratch.dir("/sandbox_stash_apfs_ctime");
    Path sourceFile = apfsScratch.file("/workspace/a.txt", "hello");
    Path execRoot = sourceFile.getParentDirectory();
    SandboxOptions options =
        Options.parse(
                SandboxOptions.class,
                "--reuse_sandbox_directories",
                "--experimental_inmemory_sandbox_stashes")
            .getOptions();

    SandboxStash.initialize(sandboxBase, options, new SynchronousTreeDeleter());
    try {
      SandboxStash stash = SandboxStash.getInstanceForTesting();
      assertThat(stash).isNotNull();

      Path sandbox1 = apfsScratch.dir("/sandbox_stash_apfs_ctime/1");
      Path sandboxExecRoot1 = sandbox1.getRelative("execroot/ws");
      Map<PathFragment, Path> inputFiles = new HashMap<>();
      inputFiles.put(PathFragment.create("dir/a.txt"), sourceFile);
      inputFiles.put(PathFragment.create("empty.txt"), null);
      SandboxInputs inputs1 = new SandboxInputs(inputFiles, ImmutableMap.of(), ImmutableMap.of());
      SymlinkedSandboxedSpawn spawn1 =
          new SymlinkedSandboxedSpawn(
              sandbox1,
              sandboxExecRoot1,
              execRoot,
              ImmutableList.of("/bin/true"),
              ImmutableMap.of(),
              inputs1,
              SandboxOutputs.getEmptyInstance(),
              ImmutableSet.of(),
              new SynchronousTreeDeleter(),
              /* sandboxDebugPath= */ null,
              /* statisticsPath= */ null,
              /* interactiveDebugArguments= */ null,
              "ObjcCompile",
              Label.parseCanonicalUnchecked("//pkg:target"));
      spawn1.createFileSystem();
      manualClock.advanceMillis(1);

      wsReaddirCount.set(0);
      spawn1.delete();

      // Running updateContentMap before renameTo avoids ctime-induced directory scans and prevents
      // updateContentMap from deleting empty input files whose ctime changed during renameTo.
      Set<Path> readyStashes = stash.getReadyStashesForTesting().get("ObjcCompile");
      assertThat(readyStashes).hasSize(1);
      Path stashedDir = readyStashes.iterator().next();
      assertThat(stashedDir.getRelative("execroot/ws/empty.txt").exists(Symlinks.NOFOLLOW))
          .isTrue();
      assertThat(stashedDir.getRelative("execroot/ws/dir/a.txt").isSymbolicLink()).isTrue();
      // Only bumpCtimeRecursively inside renameTo (after updateContentMap) reads `ws`.
      assertThat(wsReaddirCount.get()).isEqualTo(1);
    } finally {
      SandboxStash.initialize(
          sandboxBase,
          Options.parse(SandboxOptions.class, "--noreuse_sandbox_directories").getOptions(),
          null);
    }
  }
}
