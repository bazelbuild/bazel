// Copyright 2014 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.repository.starlark;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.fail;
import static org.junit.Assume.assumeTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.argThat;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.ImmutableTable;
import com.google.common.io.BaseEncoding;
import com.google.common.io.CharStreams;
import com.google.devtools.build.lib.actions.FileContentsProxy;
import com.google.devtools.build.lib.actions.FileStateValue.RegularFileStateValueWithContentsProxy;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.bazel.bzlmod.RepoSpec;
import com.google.devtools.build.lib.bazel.repository.RepoDefinition;
import com.google.devtools.build.lib.bazel.repository.RepoRule;
import com.google.devtools.build.lib.bazel.repository.RepositoryFunctionException;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.cmdline.IgnoredSubdirectories;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.packages.Attribute;
import com.google.devtools.build.lib.packages.BuildFileName;
import com.google.devtools.build.lib.packages.LabelConverter;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.packages.Type;
import com.google.devtools.build.lib.packages.Types;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.pkgcache.PathPackageLocator;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput.RepoCacheFriendlyPath;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor.ExecutionResult;
import com.google.devtools.build.lib.skyframe.BazelSkyframeExecutorConstants;
import com.google.devtools.build.lib.skyframe.DirectoryTreeDigestValue;
import com.google.devtools.build.lib.skyframe.FileKey;
import com.google.devtools.build.lib.skyframe.PackageLookupValue;
import com.google.devtools.build.lib.skyframe.SkyFunctions;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.SyscallCache;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.vfs.util.FileSystems;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import com.google.protobuf.ByteString;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import javax.annotation.Nullable;
import net.starlark.java.eval.Dict;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Module;
import net.starlark.java.eval.Mutability;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkFunction;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkList;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.eval.Tuple;
import net.starlark.java.syntax.Location;
import net.starlark.java.syntax.ParserInput;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;
import org.mockito.Mockito;

/** Unit tests for complex function of StarlarkRepositoryContext. */
@RunWith(JUnit4.class)
public final class StarlarkRepositoryContextTest {

  @Rule public final TemporaryFolder tempFolder = new TemporaryFolder();

  private Scratch scratch;
  private Path outputBase;
  private Path outputDirectory;
  private Root root;
  private StarlarkRepositoryContext context;
  private DownloadManager downloader;
  private SkyFunction.Environment environment;
  private ExtendedEventHandler listener;
  private Label fakeFileLabel;
  private RepoRule repoRule;
  private static final StarlarkThread thread =
      StarlarkThread.createTransient(Mutability.create("test"), StarlarkSemantics.DEFAULT);

  private static final String ONE_LINE_PATCH = "@@ -1,1 +1,2 @@\n line one\n+line two\n";

  @Before
  public void setUp() throws Exception {
    setUpScratch(new Scratch("/"));
    setUpRepoRule(false);
  }

  private void setUpScratch(Scratch scratch) throws IOException {
    this.scratch = scratch;
    outputBase = scratch.dir("/outputBase");
    outputDirectory = scratch.dir("/outputDir");
    root = Root.fromPath(scratch.dir("/wsRoot"));
    scratch.file("/wsRoot/WORKSPACE");
  }

  private void setUpRepoRule(boolean remotable, Attribute... attributes) {
    RepoRule.Builder repoRuleBuilder = RepoRule.builder();
    for (Attribute attr : attributes) {
      repoRuleBuilder.addAttribute(attr);
    }
    repoRuleBuilder
        .impl((StarlarkFunction) exec("def test(ctx): pass", "test"))
        .configure(false)
        .doc(Optional.empty())
        .environ(ImmutableSet.of())
        .local(false)
        .remotable(remotable)
        .recordedRepoMappingEntries(ImmutableTable.of())
        .transitiveBzlDigest(ByteString.EMPTY);
    repoRuleBuilder
        .idBuilder()
        .bzlFileLabel(Label.parseCanonicalUnchecked("//:test.bzl"))
        .ruleName("test");
    repoRule = repoRuleBuilder.build();
  }

  private static Object exec(String... lines) {
    try {
      return Starlark.execFile(ParserInput.fromLines(lines), Module.create(), thread);
    } catch (Exception ex) { // SyntaxError | EvalException | InterruptedException
      throw new AssertionError("exec failed", ex);
    }
  }

  private static final ImmutableList<StarlarkThread.CallStackEntry> DUMMY_STACK =
      ImmutableList.of(
          StarlarkThread.callStackEntry(
              StarlarkThread.TOP_LEVEL, Location.fromFileLineColumn("BUILD", 10, 1)),
          StarlarkThread.callStackEntry("foo", Location.fromFileLineColumn("foo.bzl", 42, 1)),
          StarlarkThread.callStackEntry("myrule", Location.fromFileLineColumn("bar.bzl", 30, 6)));

  private void setUpRepo(
      Map<String, Object> kwargs,
      IgnoredSubdirectories ignoredSubdirectories,
      ImmutableMap<String, String> repoEnvVariables,
      ImmutableMap<String, String> clientEnvVariables,
      StarlarkSemantics starlarkSemantics,
      @Nullable RepositoryRemoteExecutor repoRemoteExecutor)
      throws Exception {
    listener = Mockito.mock(ExtendedEventHandler.class);
    downloader = Mockito.mock(DownloadManager.class);
    environment = Mockito.mock(SkyFunction.Environment.class);
    when(environment.getListener()).thenReturn(listener);
    fakeFileLabel = Label.parseCanonical("//:foo");
    when(environment.getValue(PackageLookupValue.key(fakeFileLabel.getPackageIdentifier())))
        .thenReturn(PackageLookupValue.success(root, BuildFileName.BUILD));
    when(environment.getValue(argThat(key -> key instanceof FileKey)))
        .thenReturn(Mockito.mock(FileValue.class));
    context =
        createContext(
            kwargs,
            ignoredSubdirectories,
            repoEnvVariables,
            clientEnvVariables,
            starlarkSemantics,
            repoRemoteExecutor,
            root,
            outputBase,
            outputDirectory,
            environment,
            listener,
            downloader);
  }

  private StarlarkRepositoryContext createContext(
      Map<String, Object> kwargs,
      IgnoredSubdirectories ignoredSubdirectories,
      ImmutableMap<String, String> repoEnvVariables,
      ImmutableMap<String, String> clientEnvVariables,
      StarlarkSemantics starlarkSemantics,
      @Nullable RepositoryRemoteExecutor repoRemoteExecutor,
      Root wsRoot,
      Path repoOutputBase,
      Path repoOutputDir,
      SkyFunction.Environment env,
      ExtendedEventHandler eventListener,
      DownloadManager downloadManager)
      throws Exception {
    LabelConverter labelConverter =
        new LabelConverter(PackageIdentifier.EMPTY_PACKAGE_ID, RepositoryMapping.EMPTY);
    RepoSpec repoSpec =
        repoRule.instantiate(kwargs, DUMMY_STACK, labelConverter, eventListener, "somewhere");
    RepoDefinition repoDefinition =
        new RepoDefinition(repoRule, repoSpec.attributes(), (String) kwargs.get("name"), null);
    PathPackageLocator packageLocator =
        new PathPackageLocator(
            repoOutputDir,
            ImmutableList.of(wsRoot),
            BazelSkyframeExecutorConstants.BUILD_FILES_BY_PRIORITY);
    BlazeDirectories directories =
        new BlazeDirectories(
            new ServerDirectories(wsRoot.asPath(), repoOutputBase, wsRoot.asPath()),
            wsRoot.asPath(),
            AnalysisMock.get().getProductName());
    return new StarlarkRepositoryContext(
        repoDefinition,
        packageLocator,
        repoOutputDir,
        ignoredSubdirectories,
        env,
        repoEnvVariables,
        clientEnvVariables,
        downloadManager,
        1.0,
        /* processWrapper= */ null,
        starlarkSemantics,
        repoRemoteExecutor,
        SyscallCache.NO_CACHE,
        directories);
  }

  private void setUpRepo(String name) throws Exception {
    setUpRepo(name, StarlarkSemantics.DEFAULT);
  }

  private void setUpRepo(String name, StarlarkSemantics starlarkSemantics) throws Exception {
    setUpRepo(
        ImmutableMap.of("name", name),
        IgnoredSubdirectories.EMPTY,
        ImmutableMap.of("FOO", "BAR"),
        ImmutableMap.of("FOO", "BAR"),
        starlarkSemantics,
        /* repoRemoteExecutor= */ null);
  }

  @Test
  public void watchReadsEachDistinctFileFromTheBatch() throws Exception {
    setUpRepo("repo");
    var first = FileValue.key(RootedPath.toRootedPath(root, PathFragment.create("first")));
    var second = FileValue.key(RootedPath.toRootedPath(root, PathFragment.create("second")));
    var missingFile = Mockito.mock(FileValue.class);
    var results = Mockito.mock(SkyframeLookupResult.class);
    when(environment.getValuesAndExceptions(any())).thenReturn(results);
    when(results.get(first)).thenReturn(missingFile);
    when(results.get(second)).thenReturn(missingFile);

    context.watchForStarlark(Tuple.of("/wsRoot/first", "/wsRoot/second", "/wsRoot/first"), thread);

    verify(environment)
        .getValuesAndExceptions(
            argThat(keys -> ImmutableList.copyOf(keys).equals(ImmutableList.of(first, second))));
    verify(environment, never()).getValue(argThat(key -> key instanceof FileKey));
    verify(results).get(first);
    verify(results).get(second);
  }

  @Test
  public void watchRequestsReposOfAllLabelsTogether() throws Exception {
    setUpRepo("repo");
    var labels =
        ImmutableList.of(
            Label.parseCanonicalUnchecked("@@dep_b//:file"),
            Label.parseCanonicalUnchecked("@@dep_a//:file"));
    var packageKeys = new ArrayList<SkyKey>();
    var results = Mockito.mock(SkyframeLookupResult.class);
    var batches = new ArrayList<ImmutableList<SkyKey>>();
    when(environment.getValuesAndExceptions(any()))
        .thenAnswer(
            invocation -> {
              batches.add(ImmutableList.copyOf(invocation.<Iterable<SkyKey>>getArgument(0)));
              return results;
            });
    for (var label : labels) {
      var repo = label.getRepository();
      var repoRoot = Root.fromPath(outputBase.getRelative("external").getChild(repo.getName()));
      var packageKey = PackageLookupValue.key(label.getPackageIdentifier());
      packageKeys.add(packageKey);
      var values =
          ImmutableMap.<SkyKey, SkyValue>of(
              packageKey,
              PackageLookupValue.success(repoRoot, BuildFileName.BUILD),
              RepositoryDirectoryValue.key(repo),
              new RepositoryDirectoryValue.Success(repoRoot, /* excludeFromVendoring= */ false));
      for (var entry : values.entrySet()) {
        when(environment.getValue(entry.getKey()))
            .thenAnswer(
                invocation -> {
                  assertWithMessage("%s requested on its own", entry.getKey())
                      .that(batches)
                      .isNotEmpty();
                  return entry.getValue();
                });
      }
      when(results.get(
              FileValue.key(RootedPath.toRootedPath(repoRoot, PathFragment.create("file")))))
          .thenReturn(Mockito.mock(FileValue.class));
    }

    context.watchForStarlark(Tuple.copyOf(labels), thread);

    // Any earlier lookup that depends on one of the repos would fetch that repo on its own.
    assertThat(batches.getFirst()).containsExactlyElementsIn(packageKeys).inOrder();
    // The order is that of the call. Only the second repo was requested without knowing whether the
    // input before it is up to date.
    assertThat(context.getRecordedInputs().stream().map(RepoRecordedInput.WithValue::toString))
        .containsExactly(
            "REPO:dep_b ", "+REPO:dep_a ", "FILE:@@dep_b//file ENOENT", "FILE:@@dep_a//file ENOENT")
        .inOrder();
  }

  @Test
  public void testAttr() throws Exception {
    setUpRepoRule(/* remotable= */ false, Attribute.attr("foo", Type.STRING).build());
    setUpRepo(
        ImmutableMap.of("name", "test", "foo", "bar"),
        IgnoredSubdirectories.EMPTY,
        ImmutableMap.of("FOO", "BAR"),
        ImmutableMap.of("FOO", "BAR"),
        StarlarkSemantics.DEFAULT,
        /* repoRemoteExecutor= */ null);

    assertThat(context.getAttr().getFieldNames()).contains("foo");
    assertThat(context.getAttr().getValue("foo")).isEqualTo("bar");
  }

  @Test
  public void testWhich() throws Exception {
    setUpRepo(
        ImmutableMap.of("name", "test"),
        IgnoredSubdirectories.EMPTY,
        ImmutableMap.of("PATH", String.join(File.pathSeparator, "/bin", "/path/sbin", ".")),
        ImmutableMap.of("PATH", String.join(File.pathSeparator, "/bin", "/path/sbin", ".")),
        StarlarkSemantics.DEFAULT,
        /* repoRemoteExecutor= */ null);
    scratch.file("/bin/true").setExecutable(true);
    scratch.file("/path/sbin/true").setExecutable(true);
    scratch.file("/path/sbin/false").setExecutable(true);
    scratch.file("/path/bin/undef").setExecutable(true);
    scratch.file("/path/bin/def").setExecutable(true);
    scratch.file("/bin/undef");

    assertThat(context.which("anything", thread)).isNull();
    assertThat(context.which("def", thread)).isNull();
    assertThat(context.which("undef", thread)).isNull();
    assertThat(context.which("true", thread).toString()).isEqualTo("/bin/true");
    assertThat(context.which("false", thread).toString()).isEqualTo("/path/sbin/false");
  }

  @Test
  public void testFile() throws Exception {
    setUpRepo("test");
    context.createFile(context.getPath("foobar", thread), "", true, true, thread);
    context.createFile(context.getPath("foo/bar", thread), "foobar", true, true, thread);
    context.createFile(context.getPath("bar/foo/bar", thread), "", true, true, thread);

    testOutputFile(outputDirectory.getChild("foobar"), "");
    testOutputFile(outputDirectory.getRelative("foo/bar"), "foobar");
    testOutputFile(outputDirectory.getRelative("bar/foo/bar"), "");

    try {
      context.createFile(context.getPath("/absolute", thread), "", true, true, thread);
      fail("Expected error on creating path outside of the repository directory");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /absolute");
    }
    try {
      context.createFile(context.getPath("../somepath", thread), "", true, true, thread);
      fail("Expected error on creating path outside of the repository directory");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /somepath");
    }
    try {
      context.createFile(context.getPath("foo/../../somepath", thread), "", true, true, thread);
      fail("Expected error on creating path outside of the repository directory");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /somepath");
    }
    RepositoryFunctionException ex =
        assertThrows(
            RepositoryFunctionException.class,
            () ->
                context.createFile(
                    Starlark.str(context.getPath("", thread), StarlarkSemantics.DEFAULT) + "_1",
                    "",
                    true,
                    true,
                    thread));
    assertThat(ex)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo("Cannot write outside of the repository directory for path /outputDir_1");
  }

  @Test
  public void testCloseRetriesDeletingWorkingDirectory() throws Exception {
    // Only Windows retries deleting the working directory.
    assumeTrue(OS.getCurrent() == OS.WINDOWS);
    // Windows can keep an executable locked for a moment after its process exited, so the first
    // attempts to delete it fail.
    PathFragment lockedFile = PathFragment.create("/outputDir/tool.exe");
    AtomicInteger lockedDeletes = new AtomicInteger();
    setUpScratch(
        new Scratch(
            new InMemoryFileSystem(DigestHashFunction.SHA256) {
              @Override
              public boolean delete(PathFragment path) throws IOException {
                if (path.equals(lockedFile) && lockedDeletes.getAndDecrement() > 0) {
                  throw new IOException(path + " (Permission denied)");
                }
                return super.delete(path);
              }
            },
            "/"));
    setUpRepo("test");
    context.createFile(context.getPath("tool.exe", thread), "", true, true, thread);
    lockedDeletes.set(3);

    // The context was not marked successful, so close() deletes the working directory.
    context.close();

    assertThat(outputDirectory.exists()).isFalse();
  }

  @Test
  public void testDelete() throws Exception {
    setUpRepo("testDelete");
    Path bar = outputDirectory.getRelative("foo/bar");
    Object path1 = bar.getPathString();
    StarlarkPath barPath = context.getPath(path1, thread);
    context.createFile(barPath, "content", true, true, thread);
    assertThat(context.delete(barPath, thread)).isTrue();

    assertThat(context.delete(barPath, thread)).isFalse();

    Path tempFile = scratch.file("/abcde/b", "123");
    Object path = tempFile.getPathString();
    assertThat(context.delete(context.getPath(path, thread), thread)).isTrue();

    Path innerDir = scratch.dir("/some/inner");
    scratch.dir("/some/inner/deeper");
    scratch.file("/some/inner/deeper.txt");
    scratch.file("/some/inner/deeper/1.txt");
    assertThat(context.delete(innerDir.toString(), thread)).isTrue();

    Path underWorkspace = root.getRelative("under_workspace");
    try {
      context.delete(underWorkspace.toString(), thread);
      fail();
    } catch (EvalException expected) {
      assertThat(expected.getMessage())
          .startsWith("delete() can only be applied to external paths");
    }

    scratch.file(underWorkspace.getPathString(), "123");
    setUpRepo(
        ImmutableMap.of("name", "test"),
        IgnoredSubdirectories.of(ImmutableSet.of(PathFragment.create("under_workspace"))),
        ImmutableMap.of("FOO", "BAR"),
        ImmutableMap.of("FOO", "BAR"),
        StarlarkSemantics.DEFAULT,
        /* repoRemoteExecutor= */ null);
    assertThat(context.delete(underWorkspace.toString(), thread)).isTrue();
  }

  @Test
  public void testDelete_withoutWorkspaceFile() throws Exception {
    assertThat(root.getRelative("WORKSPACE").delete()).isTrue();
    setUpRepo("test");

    Path underWorkspace = root.getRelative("under_workspace");
    EvalException expected =
        assertThrows(EvalException.class, () -> context.delete(underWorkspace.toString(), thread));
    assertThat(expected.getMessage()).startsWith("delete() can only be applied to external paths");

    scratch.file(underWorkspace.getPathString(), "123");
    setUpRepo(
        ImmutableMap.of("name", "test"),
        IgnoredSubdirectories.of(ImmutableSet.of(PathFragment.create("under_workspace"))),
        ImmutableMap.of("FOO", "BAR"),
        ImmutableMap.of("FOO", "BAR"),
        StarlarkSemantics.DEFAULT,
        /* repoRemoteExecutor= */ null);
    assertThat(context.delete(underWorkspace.toString(), thread)).isTrue();
  }

  @Test
  public void testRead() throws Exception {
    setUpRepo("test");
    context.createFile(context.getPath("foo/bar", thread), "foobar", true, true, thread);

    String content = context.readFile(context.getPath("foo/bar", thread), "auto", thread);
    assertThat(content).isEqualTo("foobar");
  }

  @Test
  public void testPatch() throws Exception {
    setUpRepo("test");
    StarlarkPath foo = context.getPath("foo", thread);
    context.createFile(foo, "line one\n", false, true, thread);
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(
        context.getPath("my.patch", thread),
        "--- foo\n+++ foo\n" + ONE_LINE_PATCH,
        false,
        true,
        thread);
    context.patch(patchFile, StarlarkInt.of(0), "", "auto", thread);
    testOutputFile(foo.getPath(), "line one\nline two\n");
  }

  @Test
  public void testPatchInDirectory() throws Exception {
    setUpRepo("test");
    StarlarkPath foo = context.getPath("sub/foo", thread);
    context.createFile(foo, "line one\n", false, true, thread);
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(patchFile, "--- a/foo\n+++ b/foo\n" + ONE_LINE_PATCH, false, true, thread);
    context.patch(patchFile, StarlarkInt.of(1), "sub", "auto", thread);
    testOutputFile(foo.getPath(), "line one\nline two\n");
  }

  @Test
  public void testPatchInDirectoryOutsideOfExternalRepository() throws Exception {
    setUpRepo("test");
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(patchFile, "--- foo\n+++ foo\n" + ONE_LINE_PATCH, false, true, thread);
    try {
      context.patch(patchFile, StarlarkInt.of(0), "/other_root", "auto", thread);
      fail("Expected RepositoryFunctionException");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /other_root");
    }
  }

  @Test
  public void testCannotFindFileToPatch() throws Exception {
    setUpRepo("test");
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(
        context.getPath("my.patch", thread),
        "--- foo\n+++ foo\n" + ONE_LINE_PATCH,
        false,
        true,
        thread);
    try {
      context.patch(patchFile, StarlarkInt.of(0), "", "auto", thread);
      fail("Expected RepositoryFunctionException");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo(
              "Error applying patch /outputDir/my.patch: Cannot find file to patch (near line 1)"
                  + ", old file name (foo) doesn't exist, new file name (foo) doesn't exist.");
    }
  }

  @Test
  public void testPatchOutsideOfExternalRepository() throws Exception {
    setUpRepo("test");
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(
        context.getPath("my.patch", thread),
        "--- ../other_root/foo\n" + "+++ ../other_root/foo\n" + ONE_LINE_PATCH,
        false,
        true,
        thread);
    try {
      context.patch(patchFile, StarlarkInt.of(0), "", "auto", thread);
      fail("Expected RepositoryFunctionException");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo(
              "Error applying patch /outputDir/my.patch: Cannot patch file outside of external "
                  + "repository (/outputDir), file path = \"../other_root/foo\" at line 1");
    }
  }

  @Test
  public void testPatchErrorWasThrown() throws Exception {
    setUpRepo("test");
    StarlarkPath foo = context.getPath("foo", thread);
    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(foo, "line1\nline2\nWRONG\nALSO WRONG\nline5\nline6\n", false, true, thread);
    String patch =
        """
        --- foo
        +++ foo
        @@ -1,6 +1,7 @@
         line1
         line2
         line3
         line4
        +inserted
         line5
         line6
        """;
    context.createFile(context.getPath("my.patch", thread), patch, false, true, thread);
    try {
      context.patch(patchFile, StarlarkInt.of(0), "", "auto", thread);
      fail("Expected RepositoryFunctionException");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo(
              "Error applying patch /outputDir/my.patch: in patch applied to "
                  + "/outputDir/foo: could not apply patch due to"
                  + " CONTENT_DOES_NOT_MATCH_TARGET, error applying change near line 1");
    }
  }

  @Test
  public void testRemoteExec() throws Exception {
    // Test that context.execute() can call out to remote execution and correctly forward
    // execution properties.

    // Prepare mocked remote repository and corresponding repository rule.
    ImmutableMap<String, Object> attrValues =
        ImmutableMap.of(
            "name",
            "configure",
            "exec_properties",
            Dict.builder().put("OSFamily", "Linux").buildImmutable());

    RepositoryRemoteExecutor repoRemoteExecutor = Mockito.mock(RepositoryRemoteExecutor.class);
    ExecutionResult executionResult =
        new ExecutionResult(
            0,
            "test-stdout".getBytes(StandardCharsets.US_ASCII),
            "test-stderr".getBytes(StandardCharsets.US_ASCII));
    when(repoRemoteExecutor.execute(any(), any(), any(), any(), any(), any()))
        .thenReturn(executionResult);

    setUpRepoRule(
        /* remotable= */ true, Attribute.attr("exec_properties", Types.STRING_DICT).build());
    setUpRepo(
        attrValues,
        IgnoredSubdirectories.EMPTY,
        ImmutableMap.of("FOO", "BAR"),
        ImmutableMap.of("FOO", "BAR"),
        StarlarkSemantics.builder()
            .setBool(BuildLanguageOptions.EXPERIMENTAL_REPO_REMOTE_EXEC, true)
            .build(),
        repoRemoteExecutor);

    // Execute the `StarlarkRepositoryContext`.
    StarlarkExecutionResult starlarkExecutionResult =
        context.execute(
            StarlarkList.of(/* mutability= */ null, "/bin/cmd", "arg1"),
            /* timeoutI= */ StarlarkInt.of(10),
            /* uncheckedEnvironment= */ Dict.empty(),
            /* quiet= */ true,
            /* overrideWorkingDirectory= */ "",
            thread);

    // Verify the remote repository rule was run and its response returned.
    verify(repoRemoteExecutor)
        .execute(
            /* arguments= */ ImmutableList.of("/bin/cmd", "arg1"),
            /* inputFiles= */ ImmutableSortedMap.of(),
            /* executionProperties= */ ImmutableMap.of("OSFamily", "Linux"),
            /* environment= */ ImmutableMap.of(),
            /* workingDirectory= */ "",
            /* timeout= */ Duration.ofSeconds(10));
    assertThat(starlarkExecutionResult.getReturnCode()).isEqualTo(0);
    assertThat(starlarkExecutionResult.getStdout()).isEqualTo("test-stdout");
    assertThat(starlarkExecutionResult.getStderr()).isEqualTo("test-stderr");
  }

  @Test
  public void testRename() throws Exception {
    setUpRepo("test");
    context.createFile(context.getPath("foo", thread), "foobar", true, true, thread);

    context.rename(context.getPath("foo", thread), context.getPath("bar/baz", thread), thread);
    testOutputFile(outputDirectory.getChild("bar").getChild("baz"), "foobar");

    try {
      context.rename(context.getPath("/foo", thread), context.getPath("bar", thread), thread);
      fail("Expected error on renaming path outside of the repository directory");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /foo");
    }

    try {
      context.rename(context.getPath("foo", thread), context.getPath("/bar", thread), thread);
      fail("Expected error on renaming path outside of the repository directory");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Cannot write outside of the repository directory for path /bar");
    }
  }

  @Test
  public void testRenameConflict() throws Exception {
    setUpRepo("test");
    context.createFile(context.getPath("foo", thread), "fooooo", true, true, thread);
    context.createFile(context.getPath("bar", thread), "baaaar", true, true, thread);
    context.createFile(context.getPath("baz.d/baz", thread), "baaaaz", true, true, thread);

    try {
      context.rename(context.getPath("foo", thread), context.getPath("bar", thread), thread);
      fail("Expected error on renaming to a path that already exists");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Could not rename /outputDir/foo to /outputDir/bar: already exists");
    }

    try {
      context.rename(context.getPath("foo", thread), context.getPath("baz.d", thread), thread);
      fail("Expected error on renaming to a path that already exists");
    } catch (RepositoryFunctionException ex) {
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .isEqualTo("Could not rename /outputDir/foo to /outputDir/baz.d: already exists");
    }
  }

  @Test
  public void testSymlink() throws Exception {
    setUpRepo("test");
    context.createFile(context.getPath("foo", thread), "foobar", true, true, thread);

    context.symlink(context.getPath("foo", thread), context.getPath("bar", thread), thread);
    testOutputFile(outputDirectory.getChild("bar"), "foobar");

    assertThat(context.getPath("bar", thread).realpath()).isEqualTo(context.getPath("foo", thread));
  }

  @Test
  public void testCopy() throws Exception {
    setUpRepo("test");
    var src = scratch.file(root.getRelative("foo").getPathString(), "foobar");
    src.chmod(0400);
    var executableSrc = scratch.file(root.getRelative("foo.sh").getPathString(), "foobar");
    executableSrc.chmod(0700);

    context.copy(src.getPathString(), "bar/baz", true, "auto", thread);
    context.copy(executableSrc.getPathString(), "bar/baz.sh", false, "no", thread);

    var dst = outputDirectory.getRelative("bar/baz");
    testOutputFile(dst, "foobar\n");
    assertThat(dst.isSymbolicLink()).isFalse();
    assertThat(dst.stat().getPermissions()).isEqualTo(0755);
    var nonExecutableDst = outputDirectory.getRelative("bar/baz.sh");
    testOutputFile(nonExecutableDst, "foobar\n");
    assertThat(nonExecutableDst.stat().getPermissions()).isEqualTo(0644);
    assertThat(context.getRecordedInputs().stream().map(RepoRecordedInput.WithValue::input))
        .containsExactly(
            new RepoRecordedInput.File(
                RepoCacheFriendlyPath.createInsideWorkspace(
                    RepositoryName.MAIN, PathFragment.create("foo"))));
  }

  @Test
  public void testCopyOverwritesDestination() throws Exception {
    setUpRepo("test");
    var src = scratch.file(root.getRelative("foo").getPathString(), "new");
    context.createFile(context.getPath("target", thread), "old", false, false, thread);
    context.symlink(context.getPath("target", thread), context.getPath("link", thread), thread);
    var targetDir = scratch.dir(root.getRelative("target_dir").getPathString());
    outputDirectory.getChild("dir_link").createSymbolicLink(targetDir);

    context.copy(src.getPathString(), "link", true, "auto", thread);
    context.copy(src.getPathString(), "dir_link", true, "auto", thread);

    var dst = outputDirectory.getChild("link");
    testOutputFile(dst, "new\n");
    assertThat(dst.isSymbolicLink()).isFalse();
    testOutputFile(outputDirectory.getChild("target"), "old");
    var dirLinkDst = outputDirectory.getChild("dir_link");
    testOutputFile(dirLinkDst, "new\n");
    assertThat(dirLinkDst.isSymbolicLink()).isFalse();
    assertThat(targetDir.getDirectoryEntries()).isEmpty();
  }

  @Test
  public void testCopyDirectory() throws Exception {
    setUpRepo("test");
    when(environment.getValue(
            argThat(
                key ->
                    key != null && key.functionName().equals(SkyFunctions.DIRECTORY_TREE_DIGEST))))
        .thenReturn(DirectoryTreeDigestValue.of("digest"));
    var srcDir = scratch.dir(root.getRelative("dir").getPathString());
    var file = scratch.file(srcDir.getRelative("file").getPathString(), "file");
    file.setExecutable(false);
    file.setWritable(false);
    scratch.file(srcDir.getRelative("sub/tool.sh").getPathString(), "tool").setExecutable(true);
    srcDir.getRelative("empty").createDirectory();
    var outsideFile = scratch.file(root.getRelative("outside/file").getPathString(), "outside");
    srcDir.getRelative("file_link").createSymbolicLink(outsideFile);
    srcDir.getRelative("dir_link").createSymbolicLink(outsideFile.getParentDirectory());
    srcDir.getRelative("sub/relative_link").createSymbolicLink(PathFragment.create("../file"));

    context.copy(srcDir.getPathString(), "out/dir", false, "auto", thread);

    var dstDir = outputDirectory.getRelative("out/dir");
    var dstFile = dstDir.getRelative("file");
    testOutputFile(dstFile, "file\n");
    assertThat(dstFile.isExecutable()).isFalse();
    assertThat(dstFile.isWritable()).isTrue();
    var dstTool = dstDir.getRelative("sub/tool.sh");
    testOutputFile(dstTool, "tool\n");
    assertThat(dstTool.isExecutable()).isFalse();
    assertThat(dstDir.getRelative("empty").isDirectory(Symlinks.NOFOLLOW)).isTrue();
    assertThat(dstDir.getRelative("file_link").isSymbolicLink()).isFalse();
    testOutputFile(dstDir.getRelative("file_link"), "outside\n");
    assertThat(dstDir.getRelative("dir_link").isSymbolicLink()).isFalse();
    testOutputFile(dstDir.getRelative("dir_link/file"), "outside\n");
    assertThat(dstDir.getRelative("sub/relative_link").isSymbolicLink()).isFalse();
    testOutputFile(dstDir.getRelative("sub/relative_link"), "file\n");
    var recordedPath =
        RepoCacheFriendlyPath.createInsideWorkspace(
            RepositoryName.MAIN, PathFragment.create("dir"));
    assertThat(context.getRecordedInputs().stream().map(RepoRecordedInput.WithValue::input))
        .containsExactly(
            new RepoRecordedInput.File(recordedPath),
            new RepoRecordedInput.DirTree(recordedPath, ImmutableList.of()));
  }

  @Test
  public void testCopyDirectoryMergesWithDestination() throws Exception {
    setUpRepo("test");
    var srcDir = scratch.dir(root.getRelative("dir").getPathString());
    scratch.file(srcDir.getRelative("sub/overwritten").getPathString(), "new");
    context.createFile(context.getPath("out/sub/overwritten", thread), "old", false, false, thread);
    context.createFile(context.getPath("out/sub/kept", thread), "kept", false, false, thread);

    context.copy(srcDir.getPathString(), "out", true, "no", thread);

    testOutputFile(outputDirectory.getRelative("out/sub/overwritten"), "new\n");
    testOutputFile(outputDirectory.getRelative("out/sub/kept"), "kept");
  }

  @Test
  public void testCopyDirectoryErrors() throws Exception {
    setUpRepo("test");
    var cyclicDir = scratch.dir(root.getRelative("cyclic").getPathString());
    scratch.dir(cyclicDir.getRelative("sub").getPathString());
    cyclicDir.getRelative("sub/link").createSymbolicLink(cyclicDir);
    var danglingDir = scratch.dir(root.getRelative("dangling").getPathString());
    danglingDir.getRelative("link").createSymbolicLink(PathFragment.create("missing"));
    context.createFile(context.getPath("nested/file", thread), "", false, false, thread);

    var cycleException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(cyclicDir.getPathString(), "bar", true, "no", thread));
    assertThat(cycleException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /wsRoot/cyclic to /outputDir/bar: /wsRoot/cyclic is part of a symlink"
                + " cycle");
    assertThat(cycleException.isTransient()).isFalse();

    var danglingException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(danglingDir.getPathString(), "baz", true, "no", thread));
    assertThat(danglingException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /wsRoot/dangling to /outputDir/baz: /wsRoot/dangling/link is a"
                + " dangling symlink");
    assertThat(danglingException.isTransient()).isFalse();

    var overlapException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy("nested", "nested/copy", true, "no", thread));
    assertThat(overlapException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /outputDir/nested to /outputDir/nested/copy: /outputDir/nested and"
                + " /outputDir/nested/copy overlap");
    assertThat(overlapException.isTransient()).isFalse();
  }

  @Test
  public void testCopyDirectoryDestinationErrors() throws Exception {
    setUpRepo("test");
    scratch.file(root.getRelative("dir/sub/file").getPathString(), "file");
    var srcDir = root.getRelative("dir");
    var targetDir = scratch.dir(root.getRelative("target_dir").getPathString());
    outputDirectory.getChild("link").createSymbolicLink(targetDir);
    outputDirectory.getRelative("nested_link").createDirectory();
    outputDirectory.getRelative("nested_link/sub").createSymbolicLink(targetDir);
    context.createFile(context.getPath("file", thread), "", false, false, thread);

    var linkException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(srcDir.getPathString(), "link", true, "no", thread));
    assertThat(linkException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo("Could not copy /wsRoot/dir to /outputDir/link: /outputDir/link is a symlink");
    assertThat(linkException.isTransient()).isFalse();

    var nestedLinkException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(srcDir.getPathString(), "nested_link", true, "no", thread));
    assertThat(nestedLinkException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /wsRoot/dir to /outputDir/nested_link: /outputDir/nested_link/sub is"
                + " a symlink");
    assertThat(nestedLinkException.isTransient()).isFalse();
    assertThat(targetDir.getDirectoryEntries()).isEmpty();

    var fileException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(srcDir.getPathString(), "file", true, "no", thread));
    assertThat(fileException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /wsRoot/dir to /outputDir/file: /outputDir/file is not a directory");
    assertThat(fileException.isTransient()).isFalse();
  }

  @Test
  public void testCopyErrors() throws Exception {
    setUpRepo("test");
    var src = scratch.file(root.getRelative("foo").getPathString(), "foobar");
    outputDirectory.getChild("empty").createDirectory();

    var outsideException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(src.getPathString(), "/bar", true, "auto", thread));
    assertThat(outsideException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo("Cannot write outside of the repository directory for path /bar");

    var missingException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy("/wsRoot/missing", "bar", true, "auto", thread));
    assertThat(missingException)
        .hasCauseThat()
        .hasMessageThat()
        .startsWith("Could not copy /wsRoot/missing to /outputDir/bar: ");

    var directoryException =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.copy(src.getPathString(), "empty", true, "auto", thread));
    assertThat(directoryException)
        .hasCauseThat()
        .hasMessageThat()
        .isEqualTo(
            "Could not copy /wsRoot/foo to /outputDir/empty: /outputDir/empty is a directory");
    assertThat(directoryException.isTransient()).isFalse();
    assertThat(outputDirectory.getChild("empty").isDirectory()).isTrue();
  }

  private static void testOutputFile(Path path, String content) throws IOException {
    assertThat(path.exists()).isTrue();
    try (InputStreamReader reader =
        new InputStreamReader(path.getInputStream(), StandardCharsets.UTF_8)) {
      assertThat(CharStreams.toString(reader)).isEqualTo(content);
    }
  }

  @Test
  public void testDirectoryListing() throws Exception {
    setUpRepo("test");
    scratch.file("/my/folder/a");
    scratch.dir("/my/folder/b");
    scratch.symlink("/my/folder/c", "a");
    scratch.symlink("/my/folder/d", "b");
    scratch.symlink("/my/folder/e", "nothing"); // dangling symlink
    scratch.symlink("/my/folder/f", "f"); // looping symlink

    assertThat(context.getPath("/my/folder", thread).readdir("no"))
        .containsExactly(
            context.getPath("/my/folder/a", thread),
            context.getPath("/my/folder/b", thread),
            context.getPath("/my/folder/c", thread),
            context.getPath("/my/folder/d", thread),
            context.getPath("/my/folder/e", thread),
            context.getPath("/my/folder/f", thread));
  }

  @Test
  public void testExists() throws Exception {
    setUpRepo("test");
    scratch.file("/my/folder/a");
    scratch.dir("/my/folder/b");
    scratch.symlink("/my/folder/c", "a");
    scratch.symlink("/my/folder/d", "b");
    scratch.symlink("/my/folder/e", "nothing"); // dangling symlink
    scratch.symlink("/my/folder/f", "f"); // looping symlink

    assertThat(context.getPath("/my/folder/a", thread).exists()).isTrue();
    assertThat(context.getPath("/my/folder/b", thread).exists()).isTrue();
    assertThat(context.getPath("/my/folder/c", thread).exists()).isTrue();
    assertThat(context.getPath("/my/folder/d", thread).exists()).isTrue();
    assertThat(context.getPath("/my/folder/e", thread).exists()).isFalse();
    assertThat(context.getPath("/my/folder/f", thread).exists()).isFalse();
  }

  @Test
  public void testIsDir() throws Exception {
    setUpRepo("test");
    scratch.file("/my/folder/a");
    scratch.dir("/my/folder/b");
    scratch.symlink("/my/folder/c", "a");
    scratch.symlink("/my/folder/d", "b");
    scratch.symlink("/my/folder/e", "nothing"); // dangling symlink
    scratch.symlink("/my/folder/f", "f"); // looping symlink

    assertThat(context.getPath("/my/folder/a", thread).isDir()).isFalse();
    assertThat(context.getPath("/my/folder/b", thread).isDir()).isTrue();
    assertThat(context.getPath("/my/folder/c", thread).isDir()).isFalse();
    assertThat(context.getPath("/my/folder/d", thread).isDir()).isTrue();
    assertThat(context.getPath("/my/folder/e", thread).isDir()).isFalse();
    assertThat(context.getPath("/my/folder/f", thread).isDir()).isFalse();
  }

  @Test
  public void testWorkspaceRoot() throws Exception {
    setUpRepo("test");
    assertThat(context.getWorkspaceRoot().getPath()).isEqualTo(root.asPath());
  }

  @Test
  public void testNoImplicitWatchLabel() throws Exception {
    setUpRepo("test");
    scratch.file(root.getRelative("foo").getPathString());
    StarlarkPath unusedPath = context.getPath(fakeFileLabel, thread);
    String unusedRead = context.readFile(fakeFileLabel, "no", thread);
    assertThat(
            context.getRecordedInputs().stream()
                .filter(inputAndValue -> inputAndValue.input() instanceof RepoRecordedInput.File))
        .isEmpty();
  }

  @Test
  public void testDownloadAndExtractAllowFail_leavesNoDownloadDirectory() throws Exception {
    setUpRepo("test");
    when(downloader.finalizeDownload(any())).thenThrow(new IOException("connection reset"));

    StructImpl result =
        context.downloadAndExtract(
            "http://localhost/archive.zip",
            "out",
            /* sha256= */ "",
            /* type= */ "zip",
            /* stripPrefix= */ "",
            /* allowFail= */ true,
            /* canonicalId= */ "",
            /* authUnchecked= */ Dict.empty(),
            /* headersUnchecked= */ Dict.empty(),
            /* integrity= */ "",
            /* renameFiles= */ Dict.empty(),
            /* oldStripPrefix= */ "",
            /* stripComponentsI= */ StarlarkInt.of(0),
            thread);

    assertThat(result.getValue("success")).isEqualTo(false);
    assertThat(outputDirectory.getRelative("out").readdir(Symlinks.NOFOLLOW)).isEmpty();
  }

  @Test
  public void testRecordedFileInputIsLockedInOnFirstAccess() throws Exception {
    setUpRepo("test");
    Path fooPath = scratch.file(root.getRelative("foo").getPathString(), "original");
    // Simulate a file system without fast digests, on which the recorded digest of a file is
    // computed from its current contents rather than taken from the cached Skyframe value.
    when(environment.getValue(FileKey.create(RootedPath.toRootedPath(root, fooPath))))
        .thenReturn(
            new RegularFileStateValueWithContentsProxy(
                fooPath.getFileSize(), FileContentsProxy.create(fooPath.stat())));
    String originalDigest = BaseEncoding.base16().lowerCase().encode(fooPath.getDigest());

    assertThat(context.readFile(fakeFileLabel, "yes", thread)).isEqualTo("original\n");
    // The repo rule modifies the file, e.g. via ctx.execute, and then reads it again (#29114).
    scratch.overwriteFile(fooPath.getPathString(), "modified");
    assertThat(context.readFile(fakeFileLabel, "yes", thread)).isEqualTo("modified\n");

    // The recorded digest describes the state of the file before the fetch modified it.
    assertThat(context.getRecordedInputs())
        .containsExactly(
            new RepoRecordedInput.WithValue(
                new RepoRecordedInput.File(
                    RepoCacheFriendlyPath.createInsideWorkspace(
                        RepositoryName.MAIN, PathFragment.create("foo"))),
                originalDigest));
  }

  private Object download(String output) throws Exception {
    return download(context, output);
  }

  private Object download(StarlarkRepositoryContext ctx, String output) throws Exception {
    return ctx.download(
        "http://localhost/" + output,
        output,
        /* sha256= */ "",
        /* executable= */ false,
        /* allowFail= */ false,
        /* canonicalId= */ "",
        /* authUnchecked= */ Dict.empty(),
        /* headersUnchecked= */ Dict.empty(),
        /* integrity= */ "",
        /* block= */ true,
        thread);
  }

  @Test
  public void testDownloadRejectsEscapingSymlinks() throws Exception {
    setUpRepo("test");
    Path outsideFile = scratch.file("/outside/secret.txt", "original");
    Path outsideDir = scratch.dir("/outside_dir");
    scratch.dir("/outputDir/sub");

    // 1. Leaf symlink to an existing external file.
    outputDirectory.getRelative("leaf_abs").createSymbolicLink(outsideFile.asFragment());
    // 2. Dangling relative symlink escaping outputDirectory.
    outputDirectory
        .getRelative("dangling_rel")
        .createSymbolicLink(PathFragment.create("../outside/new_file.txt"));
    // 3. Symlinked parent directory escaping outputDirectory.
    outputDirectory.getRelative(".tmp_remote_patches").createSymbolicLink(outsideDir.asFragment());
    // 4. Chained symlink where intermediate escapes and second points back inside.
    outsideDir.getRelative("back").createSymbolicLink(PathFragment.create("/outputDir/sub"));
    // 5. Rooted NT/UNC-style symlink targets (such as preserved \??\UNC, Volume GUID, GLOBALROOT).
    outputDirectory
        .getRelative("nt_unc")
        .createSymbolicLink(PathFragment.create("//127.0.0.1/c$/outside"));
    outputDirectory
        .getRelative("nt_volume")
        .createSymbolicLink(
            PathFragment.create("/??/Volume{00000000-0000-0000-0000-000000000000}/outside"));
    outputDirectory
        .getRelative("nt_globalroot")
        .createSymbolicLink(PathFragment.create("/??/GLOBALROOT/outside"));

    for (String output :
        ImmutableList.of(
            "leaf_abs",
            "dangling_rel",
            ".tmp_remote_patches/payload",
            ".tmp_remote_patches/back/payload",
            "nt_unc/payload",
            "nt_volume/payload",
            "nt_globalroot/payload")) {
      RepositoryFunctionException ex =
          assertThrows(RepositoryFunctionException.class, () -> download(output));
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .contains("Cannot write outside of the repository directory");
    }
  }

  @Test
  public void testDownloadUnlinksInternalLeafSymlinkAndAllowsInternalDirSymlink() throws Exception {
    setUpRepo("test");
    scratch.dir("/outputDir/real_dir");
    outputDirectory.getRelative("dir_link").createSymbolicLink(PathFragment.create("real_dir"));
    Path internalTarget = scratch.file("/outputDir/real_dir/target.txt", "keep");
    Path downloadedFile = scratch.file("/outputDir/real_dir/downloaded", "downloaded");
    Path leafLink = outputDirectory.getRelative("dir_link/payload");
    leafLink.createSymbolicLink(PathFragment.create("target.txt"));

    when(downloader.startDownload(
            any(),
            any(),
            any(),
            any(),
            any(),
            any(),
            any(),
            any(),
            any(),
            any(),
            any(boolean.class)))
        .thenReturn(CompletableFuture.completedFuture(downloadedFile));
    when(downloader.finalizeDownload(any())).thenReturn(downloadedFile);

    var unused = download("dir_link/payload");

    assertThat(leafLink.isSymbolicLink()).isFalse();
    testOutputFile(internalTarget, "keep\n");
  }

  @Test
  public void testWriteOperationsRejectEscapingParentSymlink() throws Exception {
    setUpRepo("test");
    Path outsideDir = scratch.dir("/outside_write_dir");
    outputDirectory.getRelative("escape_dir").createSymbolicLink(outsideDir.asFragment());

    RepositoryFunctionException createFileEx =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.createFile("escape_dir/file.txt", "bad", false, false, thread));
    assertThat(createFileEx)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Cannot write outside of the repository directory");
    assertThat(outsideDir.getRelative("file.txt").exists()).isFalse();

    StarlarkPath patchFile = context.getPath("my.patch", thread);
    context.createFile(patchFile, "--- foo\n+++ foo\n" + ONE_LINE_PATCH, false, true, thread);
    RepositoryFunctionException patchEx =
        assertThrows(
            RepositoryFunctionException.class,
            () -> context.patch(patchFile, StarlarkInt.of(0), "escape_dir", "auto", thread));
    assertThat(patchEx)
        .hasCauseThat()
        .hasMessageThat()
        .contains("Cannot write outside of the repository directory");
  }

  @Test
  public void testRenameAllowsInternalSymlinkEntry() throws Exception {
    setUpRepo("test");
    scratch.dir("/outputDir/sub");
    Path link = outputDirectory.getRelative("sub/link");
    link.createSymbolicLink(PathFragment.create("../outside_target"));

    context.rename("sub/link", "moved_link", thread);

    assertThat(outputDirectory.getRelative("moved_link").isSymbolicLink()).isTrue();
  }

  @Test
  public void testDownloadRejectsUnnormalizedSymlinkTraversalOnRealFs() throws Exception {
    FileSystem realFs = FileSystems.getNativeFileSystem();
    Path testRoot =
        realFs.getPath(tempFolder.newFolder("realfs").getCanonicalFile().getAbsolutePath());
    Path realWsRoot = testRoot.getChild("ws");
    realWsRoot.createDirectoryAndParents();
    Path realOutputBase = testRoot.getChild("outputBase");
    realOutputBase.createDirectoryAndParents();
    Path realOutputDir = testRoot.getChild("repo");
    realOutputDir.createDirectoryAndParents();
    Path outsideSubdir = testRoot.getRelative("outside/subdir");
    outsideSubdir.createDirectoryAndParents();

    // Build raw unnormalized symlinks on disk (InMemoryFileSystem normalizes PathFragment targets):
    // 1) Relative: escape_dir -> ../outside/subdir, rel_escape -> escape_dir/..
    // 2) Absolute (POSIX): abs_escape -> <repo>/escape_dir/.. (Win32 CreateSymbolicLinkW
    //    lexically normalizes ".." in non-extended absolute targets at creation time)
    // 3) Missing prefix: missing_escape -> nonexistent/../../outside
    java.nio.file.Path repoNio = java.nio.file.Path.of(realOutputDir.getPathString());
    Files.createSymbolicLink(
        repoNio.resolve("escape_dir"), java.nio.file.Path.of("../outside/subdir"));
    Files.createSymbolicLink(repoNio.resolve("rel_escape"), java.nio.file.Path.of("escape_dir/.."));
    Files.createSymbolicLink(
        repoNio.resolve("missing_escape"), java.nio.file.Path.of("nonexistent/../../outside"));
    ImmutableList.Builder<String> linkNames =
        ImmutableList.<String>builder().add("escape_dir", "rel_escape", "missing_escape");
    ImmutableList.Builder<String> outputs =
        ImmutableList.<String>builder().add("rel_escape/payload", "missing_escape/payload");
    if (OS.getCurrent() != OS.WINDOWS) {
      Files.createSymbolicLink(
          repoNio.resolve("abs_escape"),
          java.nio.file.Path.of(realOutputDir.getPathString(), "escape_dir/.."));
      linkNames.add("abs_escape");
      outputs.add("abs_escape/payload");
    }
    for (String linkName : linkNames.build()) {
      assertWithMessage("Expected symlink on realFs for %s", linkName)
          .that(realOutputDir.getChild(linkName).isSymbolicLink())
          .isTrue();
    }

    ExtendedEventHandler realListener = Mockito.mock(ExtendedEventHandler.class);
    SkyFunction.Environment realEnv = Mockito.mock(SkyFunction.Environment.class);
    when(realEnv.getListener()).thenReturn(realListener);
    StarlarkRepositoryContext realContext =
        createContext(
            ImmutableMap.of("name", "realfs_test"),
            IgnoredSubdirectories.EMPTY,
            ImmutableMap.of(),
            ImmutableMap.of(),
            StarlarkSemantics.DEFAULT,
            /* repoRemoteExecutor= */ null,
            Root.fromPath(realWsRoot),
            realOutputBase,
            realOutputDir,
            realEnv,
            realListener,
            Mockito.mock(DownloadManager.class));

    for (String output : outputs.build()) {
      RepositoryFunctionException ex =
          assertThrows(RepositoryFunctionException.class, () -> download(realContext, output));
      assertThat(ex)
          .hasCauseThat()
          .hasMessageThat()
          .contains("Cannot write outside of the repository directory");
    }
  }
}
