// Copyright 2015 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.rules.cpp;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.baseArtifactNames;
import static com.google.devtools.build.lib.actions.util.ActionsTestUtil.baseNamesOf;
import static java.nio.charset.StandardCharsets.UTF_8;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ParameterFile.ParameterFileType;
import com.google.devtools.build.lib.actions.PathMapper;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.RunEnvironmentInfo;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.configuredtargets.RuleConfiguredTarget;
import com.google.devtools.build.lib.analysis.starlark.Args;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.packages.util.Crosstool.CcToolchainConfig;
import com.google.devtools.build.lib.packages.util.MockCcSupport;
import com.google.devtools.build.lib.packages.util.MockToolsConfig;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.ModifiedFileSet;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import java.io.ByteArrayOutputStream;
import java.util.List;
import org.junit.Before;
import org.junit.Ignore;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for C++ rules. */
@RunWith(JUnit4.class)
public class CcCommonTest extends BuildViewTestCase {

  private static final String STATIC_LIB = "statically/libstatically.a";

  @Before
  public final void createBuildFiles() throws Exception {
    // Having lots of setUp code leads to bad running time. Don't add anything here!
    scratch.file(
        "empty/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(name = "emptylib")

        cc_binary(name = "emptybinary")
        """);

    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
        )
        """);

    scratch.file(
        "bar/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "bar",
            srcs = ["bar.cc"],
        )
        """);
  }

  @Test
  public void testEmptyBinary() throws Exception {
    ConfiguredTarget emptybin = getConfiguredTarget("//empty:emptybinary");
    assertThat(baseNamesOf(getFilesToBuild(emptybin)))
        .isEqualTo("emptybinary");
  }


  /**
   * Test that we handle ".a" files in cc_library srcs correctly when linking dynamically. In
   * particular, if srcs contains only the ".a" file for a library, with no corresponding ".so",
   * then we need to link in the ".a" file even when we're linking dynamically. If srcs contains
   * both ".a" and ".so" then we should only link in the ".so".
   */
  @Test
  public void testArchiveInCcLibrarySrcs() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_DYNAMIC_LINKER));
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL);
    ConfiguredTarget archiveInSrcsTest =
        scratchConfiguredTarget(
            "archive_in_srcs",
            "archive_in_srcs_test",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "load('@rules_cc//cc:cc_test.bzl', 'cc_test')",
            "cc_test(name = 'archive_in_srcs_test',",
            "           srcs = ['archive_in_srcs_test.cc'],",
            "           deps = [':archive_in_srcs_lib'],",
            "           linkstatic = 0,)",
            "cc_library(name = 'archive_in_srcs_lib',",
            "           srcs = ['libstatic.a', 'libboth.a', 'libboth.so'])");
    List<String> artifactNames = baseArtifactNames(getLinkerInputs(archiveInSrcsTest));
    assertThat(artifactNames).containsAtLeast("libboth.so", "libstatic.a");
    assertThat(artifactNames).doesNotContain("libboth.a");
  }

  private Iterable<Artifact> getLinkerInputs(ConfiguredTarget target) {
    Artifact executable = getExecutable(target);
    SpawnAction linkAction = (SpawnAction) getGeneratingAction(executable);
    return linkAction.getInputs().toList();
  }

  @Test
  public void testDylibLibrarySuffixIsStripped() throws Exception {
    ConfiguredTarget archiveInSrcsTest =
        scratchConfiguredTarget(
            "archive_in_src_darwin",
            "archive_in_srcs",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "cc_binary(name = 'archive_in_srcs',",
            "    srcs = ['libarchive.34.dylib'])");

    Artifact executable = getExecutable(archiveInSrcsTest);
    SpawnAction linkAction = (SpawnAction) getGeneratingAction(executable);
    assertThat(linkAction.getArguments()).contains("-larchive.34");
  }

  @Test
  public void testLinkStaticStatically() throws Exception {
    ConfiguredTarget statically =
        scratchConfiguredTarget(
            "statically",
            "statically",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_library(name = 'statically',",
            "           srcs = ['statically.cc'],",
            "           linkstatic=1)");
    assertThat(
            CcInfo.get(statically)
                .getCcLinkingContext()
                .getDynamicLibrariesForRuntime(/* linkingStatically= */ false)
                .isEmpty())
        .isTrue();
    Artifact staticallyDotA = getFilesToBuild(statically).getSingleton();
    assertThat(getGeneratingAction(staticallyDotA).getMnemonic()).isEqualTo("CppArchive");
    PathFragment dotAPath = staticallyDotA.getExecPath();
    assertThat(dotAPath.getPathString()).endsWith(STATIC_LIB);
  }

  @Test
  public void testPicModeAssembly() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.SUPPORTS_PIC, CppRuleClasses.PIC));
    invalidatePackages();
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL);
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='preprocess', srcs=['preprocess.S'])");
    List<String> argv = getCppCompileAction("//a:preprocess").getArguments();
    assertThat(argv).contains("-fPIC");
  }

  private CppCompileAction getCppCompileAction(String label) throws Exception {
    ConfiguredTarget target = getConfiguredTarget(label);
    List<CppCompileAction> compilationSteps =
        actionsTestUtil()
            .findTransitivePrerequisitesOf(
                getFilesToBuild(target).toList().get(0), CppCompileAction.class);
    return compilationSteps.get(0);
  }

  @Test
  public void testDisabledGenfilesDontShowUpInSystemIncludePaths() throws Exception {
    scratch.file(
        "bang/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "bang",
            srcs = ["bang.cc"],
            includes = ["bang_includes"],
        )
        """);
    String includesRoot = "bang/bang_includes";

    useConfiguration("--noincompatible_merge_genfiles_directory");
    ConfiguredTarget foo = getConfiguredTarget("//bang:bang");
    PathFragment genfilesDir = targetConfig.getGenfilesFragment().getRelative(includesRoot);
    assertThat(CcInfo.get(foo).getCcCompilationContext().getIncludeDirs()).contains(genfilesDir);

    useConfiguration("--incompatible_merge_genfiles_directory");
    foo = getConfiguredTarget("//bang:bang");
    assertThat(CcInfo.get(foo).getCcCompilationContext().getIncludeDirs())
        .doesNotContain(genfilesDir);
  }

  @Test
  public void testUseIsystemForIncludes() throws Exception {
    // Tests the effect of using `-isystem` for include paths.
    useConfiguration(
        "--incompatible_merge_genfiles_directory=false", "--features=system_include_paths");
    scratch.file(
        "no_includes/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "no_includes",
            srcs = ["no_includes.cc"],
        )
        """);
    ConfiguredTarget noIncludes = getConfiguredTarget("//no_includes:no_includes");

    scratch.file(
        "bang/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "bang",
            srcs = ["bang.cc"],
            includes = ["bang_includes"],
            features = ["system_include_paths"],
        )
        """);

    ConfiguredTarget foo = getConfiguredTarget("//bang:bang");

    String includesRoot = "bang/bang_includes";
    List<PathFragment> expected =
        new ImmutableList.Builder<PathFragment>()
            .addAll(CcInfo.get(noIncludes).getCcCompilationContext().getSystemIncludeDirs())
            .add(PathFragment.create(includesRoot))
            .add(targetConfig.getGenfilesFragment().getRelative(includesRoot))
            .add(targetConfig.getBinFragment().getRelative(includesRoot))
            .build();
    assertThat(CcInfo.get(foo).getCcCompilationContext().getSystemIncludeDirs())
        .containsExactlyElementsIn(expected);
  }

  @Test
  public void testUseIForIncludes() throws Exception {
    // Tests that includes use -I without the alternative feature (system_include_paths).
    useConfiguration("--incompatible_merge_genfiles_directory=false");
    scratch.file(
        "no_includes/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "no_includes",
            srcs = ["no_includes.cc"],
        )
        """);
    ConfiguredTarget noIncludes = getConfiguredTarget("//no_includes:no_includes");

    scratch.file(
        "bang/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "bang",
            srcs = ["bang.cc"],
            includes = ["bang_includes"],
        )
        """);

    ConfiguredTarget foo = getConfiguredTarget("//bang:bang");

    String includesRoot = "bang/bang_includes";
    ImmutableList<PathFragment> expected =
        new ImmutableList.Builder<PathFragment>()
            .addAll(CcInfo.get(noIncludes).getCcCompilationContext().getIncludeDirs())
            .add(PathFragment.create(includesRoot))
            .add(targetConfig.getGenfilesFragment().getRelative(includesRoot))
            .add(targetConfig.getBinFragment().getRelative(includesRoot))
            .build();
    assertThat(CcInfo.get(foo).getCcCompilationContext().getIncludeDirs())
        .containsExactlyElementsIn(expected);
  }

  @Test
  public void testCcTestDisallowsAlwaysLink() throws Exception {
    scratch.file(
        "cc/common/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        load("@rules_cc//cc:cc_test.bzl", "cc_test")
        cc_library(
            name = "lib1",
            srcs = ["foo1.cc"],
            deps = ["//left"],
        )

        cc_test(
            name = "testlib",
            deps = [":lib1"],
            alwayslink = 1,
        )
        """);
    reporter.removeHandler(failFastHandler);
    getPackageManager().getPackage(reporter, PackageIdentifier.createInMainRepo("cc/common"));
    assertContainsEvent(
        "//cc/common:testlib: no such attribute 'alwayslink'" + " in 'cc_test' rule");
  }

  @Test
  public void testCcTestBuiltWithFissionHasDwp() throws Exception {
    // Tests that cc_tests built statically and with Fission will have the .dwp file
    // in their runfiles.
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.PER_OBJECT_DEBUG_INFO));
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--build_test_dwp",
        "--dynamic_mode=off",
        "--fission=yes");
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "mypackage",
            "mytest",
            "load('@rules_cc//cc:cc_test.bzl', 'cc_test')",
            "cc_test(name = 'mytest', srcs = ['mytest.cc'])");

    NestedSet<Artifact> runfiles = collectRunfiles(target);
    assertThat(baseArtifactNames(runfiles)).contains("mytest.dwp");
  }

  @Test
  @Ignore("(b/484481656): Starlark does not support warnings.")
  public void testCcLibraryBadIncludesWarnedAndIgnored() throws Exception {
    checkWarning(
        "badincludes",
        "flaky_lib",
        // message:
        "in includes attribute of cc_library rule //badincludes:flaky_lib: "
            + "ignoring invalid absolute path '//third_party/procps/proc'",
        // build file:
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'flaky_lib',",
        "   srcs = [ 'ok.cc' ],",
        "   includes = [ '//third_party/procps/proc' ])");
  }

  @Test
  @Ignore("(b/484481656): Starlark does not support warnings.")
  public void testCcLibraryUplevelIncludesWarned() throws Exception {
    checkWarning(
        "third_party/uplevel",
        "lib",
        // message:
        "in includes attribute of cc_library rule //third_party/uplevel:lib: '../bar' resolves to "
            + "'third_party/bar' not below the relative path of its package 'third_party/uplevel'. "
            + "This will be an error in the future",
        // build file:
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "licenses(['unencumbered'])",
        "cc_library(name = 'lib',",
        "           srcs = ['foo.cc'],",
        "           includes = ['../bar'])");
  }

  @Test
  public void testCcLibraryThirdPartyIncludesNotWarned() throws Exception {
    eventCollector.clear();
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "third_party/pkg",
            "lib",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "licenses(['unencumbered'])",
            "cc_library(name = 'lib',",
            "           srcs = ['foo.cc'],",
            "           includes = ['./'])");
    assertThat(view.hasErrors(target)).isFalse();
    assertNoEvents();
  }

  @Test
  public void testCcLibraryExternalIncludesNotWarned() throws Exception {
    if (!analysisMock.isThisBazel()) {
      return;
    }
    eventCollector.clear();
    FileSystemUtils.appendIsoLatin1(
        scratch.resolve("MODULE.bazel"),
        "bazel_dep(name = 'pkg')",
        "local_path_override(module_name = 'pkg', path = '/foo')");
    getSkyframeExecutor()
        .invalidateFilesUnderPathForTesting(
            reporter,
            new ModifiedFileSet.Builder().modify(PathFragment.create("MODULE.bazel")).build(),
            Root.fromPath(rootDirectory));
    scratch.resolve("/foo/bar").createDirectoryAndParents();
    scratch.file("/foo/MODULE.bazel", "module(name = 'pkg')");
    MockCcSupport.get().setup(new MockToolsConfig(scratch.resolve("/foo")));
    scratch.file(
        "/foo/bar/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "lib",
            srcs = ["foo.cc"],
            includes = ["./"],
        )
        """);
    Label label = Label.parseCanonical("@@pkg+//bar:lib");
    ConfiguredTarget target = view.getConfiguredTargetForTesting(reporter, label, targetConfig);
    assertThat(view.hasErrors(target)).isFalse();
    assertNoEvents();
  }

  @Test
  public void testStaticallyLinkedBinaryNeedsSharedObject() throws Exception {
    scratch.file(
        "third_party/sophos/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "savi",
            srcs = ["lib/libsavi.so"],
        )
        """);
    ConfiguredTarget wrapsophos =
        scratchConfiguredTarget(
            "quality/malware/support",
            "wrapsophos",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_library(name = 'sophosengine',",
            "           srcs = [ 'sophosengine.cc' ],",
            "           deps = [ '//third_party/sophos:savi' ])",
            "cc_binary(name = 'wrapsophos',",
            "          srcs = [ 'wrapsophos.cc' ],",
            "          deps = [ ':sophosengine' ],",
            "          linkstatic=1)");

    List<String> artifactNames = baseArtifactNames(getLinkerInputs(wrapsophos));
    assertThat(artifactNames).contains("libsavi.so");
  }

  @Test
  public void testExpandLabelInLinkoptsAgainstSrc() throws Exception {
    scratch.file(
        "coolthing/BUILD",
        """
        genrule(
            name = "build-that",
            srcs = ["foo"],
            outs = ["nicelib.a"],
            cmd = "cat  $< > $@",
        )
        """);
    // In reality the linkopts might contain several externally-provided
    // '.a' files with cyclic dependencies amongst them, but in this test
    // it suffices to show that one label in linkopts was resolved.
    scratch.file(
        "myapp/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        cc_binary(
            name = "myapp",
            srcs = ["//coolthing:nicelib.a"],
            linkopts = ["//coolthing:nicelib.a"],
        )
        """);
    ConfiguredTarget theLib = getConfiguredTarget("//coolthing:build-that");
    ConfiguredTarget theApp = getConfiguredTarget("//myapp:myapp");
    // make sure we did not print warnings about the linkopt
    assertNoEvents();
    // make sure the binary is dependent on the static lib
    Action linkAction = getGeneratingAction(getFilesToBuild(theApp).getSingleton());
    ImmutableList<Artifact> filesToBuild = getFilesToBuild(theLib).toList();
    assertThat(linkAction.getInputs().toSet()).containsAtLeastElementsIn(filesToBuild);
  }

  @Test
  public void testCcLibraryWithDashStaticOnDarwin() throws Exception {
    getAnalysisMock().ccSupport().setupCcToolchainConfigForCpu(mockToolsConfig, "darwin_x86_64");
    mockToolsConfig.create(
        "platforms/BUILD",
        "platform(",
        "  name = 'darwin_x86_64',",
        "  constraint_values = [",
        "    '" + TestConstants.CONSTRAINTS_PACKAGE_ROOT + "os:macos',",
        "    '" + TestConstants.CONSTRAINTS_PACKAGE_ROOT + "cpu:x86_64',",
        "  ],",
        ")");
    useConfiguration("--platforms=//platforms:darwin_x86_64");

    checkError(
        "badlib",
        "lib_with_dash_static",
        // message:
        "in linkopts attribute of cc_library rule @@//badlib:lib_with_dash_static: "
            + "Apple builds do not support statically linked binaries",
        // build file:
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'lib_with_dash_static',",
        "   srcs = [ 'ok.cc' ],",
        "   linkopts = [ '-static' ])");
  }

  @Test
  public void testIncludeRelativeHeadersAboveExecRoot() throws Exception {
    checkError(
        "test",
        "bad_relative_include",
        "Path references a path above the execution root.",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='bad_relative_include', srcs=[], includes=['../..'])");
  }

  @Test
  @Ignore("(b/484481656): Starlark does not support warnings.")
  public void testIncludeAbsoluteHeaders() throws Exception {
    checkWarning(
        "test",
        "bad_absolute_include",
        "ignoring invalid absolute path",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='bad_absolute_include', srcs=[], includes=['/usr/include/'])");
  }

  /** Tests that shared libraries of the form "libfoo.so.1.2" are permitted within "srcs". */
  @Test
  public void testVersionedSharedLibrarySupport() throws Exception {
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "mypackage",
            "mybinary",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_binary(name = 'mybinary',",
            "           srcs = ['mybinary.cc'],",
            "           deps = [':mylib'])",
            "cc_library(name = 'mylib',",
            "           srcs = ['libshared.so', 'libshared.so.1.1', 'foo.cc'])");
    List<String> artifactNames = baseArtifactNames(getLinkerInputs(target));
    assertThat(artifactNames).containsAtLeast("libshared.so", "libshared.so.1.1");
  }

  @Test
  public void testExpandedLinkopts() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        genrule(
            name = "linker",
            outs = ["a.lds"],
            cmd = "generate",
        )

        cc_binary(
            name = "bin",
            srcs = ["b.cc"],
            linkopts = ["-Wl,@$(location a.lds)"],
            deps = ["a.lds"],
        )
        """);
    ConfiguredTarget target = getConfiguredTarget("//a:bin");
    SpawnAction action = (SpawnAction) getGeneratingAction(getFilesToBuild(target).getSingleton());
    assertThat(action.getArguments())
        .contains(
            String.format(
                "-Wl,@%s/a/a.lds",
                getTargetConfiguration().getGenfilesDirectory().getExecPath().getPathString()));
  }

  @Test
  public void testExpandedEnv() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_test.bzl", "cc_test")
        genrule(
            name = "linker",
            outs = ["a.lds"],
            cmd = "generate",
        )

        cc_test(
            name = "bin_test",
            srcs = ["b.cc"],
            env = {"SOME_KEY": "-Wl,@$(location a.lds)"},
            deps = ["a.lds"],
        )
        """);
    ConfiguredTarget starlarkTarget = getConfiguredTarget("//a:bin_test");
    RunEnvironmentInfo provider = starlarkTarget.get(RunEnvironmentInfo.PROVIDER);
    assertThat(provider.getEnvironment()).containsEntry("SOME_KEY", "-Wl,@a/a.lds");
  }

  @Test
  public void testProvidesLinkerScriptToLinkAction() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
        cc_binary(
            name = "bin",
            srcs = ["b.cc"],
            linkopts = ["-Wl,@$(location a.lds)"],
            deps = ["a.lds"],
        )
        """);
    ConfiguredTarget target = getConfiguredTarget("//a:bin");
    SpawnAction action = (SpawnAction) getGeneratingAction(getFilesToBuild(target).getSingleton());
    NestedSet<Artifact> linkInputs = action.getInputs();
    assertThat(ActionsTestUtil.baseArtifactNames(linkInputs)).contains("a.lds");
  }

  @Test
  public void testIncludeManglingSmoke() throws Exception {
    scratch.file(
        "third_party/a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "a",
            hdrs = ["v1/b/c.h"],
            include_prefix = "lib",
            strip_include_prefix = "v1",
        )
        """);

    ConfiguredTarget lib = getConfiguredTarget("//third_party/a");
    CcCompilationContext ccCompilationContext = CcInfo.get(lib).getCcCompilationContext();
    assertThat(ActionsTestUtil.prettyArtifactNames(ccCompilationContext.getDeclaredIncludeSrcs()))
        .containsExactly("third_party/a/_virtual_includes/a/lib/b/c.h", "third_party/a/v1/b/c.h");
    assertThat(ccCompilationContext.getIncludeDirs())
        .containsExactly(
            getTargetConfiguration()
                .getBinFragment()
                .getRelative("third_party/a/_virtual_includes/a"));
  }

  @Test
  public void testIncludeManglingSmokeWithShortendVirtualIncludes() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.SHORTEN_VIRTUAL_INCLUDES));
    scratch.file(
        "third_party/a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "a",
            hdrs = ["v1/b/c.h"],
            include_prefix = "lib",
            strip_include_prefix = "v1",
        )
        """);

    ConfiguredTarget lib = getConfiguredTarget("//third_party/a");
    CcCompilationContext ccCompilationContext = CcInfo.get(lib).getCcCompilationContext();
    assertThat(ActionsTestUtil.prettyArtifactNames(ccCompilationContext.getDeclaredIncludeSrcs()))
        .containsExactly("_virtual_includes/207132b2/lib/b/c.h", "third_party/a/v1/b/c.h");
    assertThat(ccCompilationContext.getIncludeDirs())
        .containsExactly(
            getTargetConfiguration().getBinFragment().getRelative("_virtual_includes/207132b2"));
  }

  @Test
  public void testUpLevelReferencesInIncludeMangling() throws Exception {
    scratch.file(
        "third_party/a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "sip",
            srcs = ["a.h"],
            strip_include_prefix = "a/../b",
        )

        cc_library(
            name = "ip",
            srcs = ["a.h"],
            include_prefix = "a/../b",
        )

        cc_library(
            name = "ipa",
            srcs = ["a.h"],
            include_prefix = "/foo",
        )
        """);

    reporter.removeHandler(failFastHandler);
    getConfiguredTarget("//third_party/a:sip");
    assertContainsEvent("should not contain uplevel references");

    eventCollector.clear();
    getConfiguredTarget("//third_party/a:ip");
    assertContainsEvent("should not contain uplevel references");

    eventCollector.clear();
    getConfiguredTarget("//third_party/a:ipa");
    assertContainsEvent("should be a relative path");
  }

  @Test
  public void testAbsoluteAndRelativeStripPrefix() throws Exception {
    scratch.file(
        "third_party/a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "relative",
            hdrs = ["v1/b.h"],
            strip_include_prefix = "v1",
        )

        cc_library(
            name = "absolute",
            hdrs = ["v1/b.h"],
            strip_include_prefix = "/third_party",
        )
        """);

    CcCompilationContext relative =
        CcInfo.get(getConfiguredTarget("//third_party/a:relative")).getCcCompilationContext();
    CcCompilationContext absolute =
        CcInfo.get(getConfiguredTarget("//third_party/a:absolute")).getCcCompilationContext();

    assertThat(ActionsTestUtil.prettyArtifactNames(relative.getDeclaredIncludeSrcs()))
        .containsExactly("third_party/a/_virtual_includes/relative/b.h", "third_party/a/v1/b.h");
    assertThat(ActionsTestUtil.prettyArtifactNames(absolute.getDeclaredIncludeSrcs()))
        .containsExactly(
            "third_party/a/_virtual_includes/absolute/a/v1/b.h", "third_party/a/v1/b.h");
  }

  @Test
  public void testEmptyPackageStripPrefix() throws Exception {
    if (!AnalysisMock.get().isThisBazel()) {
      return;
    }
    scratch.file(
        "BUILD",
        "licenses(['notice'])",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='a', hdrs=['b.h'], strip_include_prefix=None)");
    CcCompilationContext ccContext =
        CcInfo.get(getConfiguredTarget("//:a")).getCcCompilationContext();
    assertThat(ActionsTestUtil.prettyArtifactNames(ccContext.getDeclaredIncludeSrcs()))
        .containsExactly("b.h");
  }

  @Test
  public void testDotPackageStripPrefix() throws Exception {
    if (!AnalysisMock.get().isThisBazel()) {
      return;
    }
    scratch.file(
        "BUILD",
        "licenses(['notice'])",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='a', hdrs=['b.h'], strip_include_prefix='.')");
    CcCompilationContext ccContext =
        CcInfo.get(getConfiguredTarget("//:a")).getCcCompilationContext();
    assertThat(ActionsTestUtil.prettyArtifactNames(ccContext.getDeclaredIncludeSrcs()))
        .containsExactly("_virtual_includes/a/b.h", "b.h");
  }

  @Test
  public void testArtifactNotUnderStripPrefix() throws Exception {
    scratch.file(
        "third_party/a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "a",
            hdrs = ["v1/b.h"],
            strip_include_prefix = "v2",
        )
        """);

    reporter.removeHandler(failFastHandler);
    getConfiguredTarget("//third_party/a:a");
    assertContainsEvent(
        "header 'third_party/a/v1/b.h' is not under the specified strip prefix 'third_party/a/v2'");
  }

  @Test
  public void testSymlinkActionIsRegisteredWhenIncludePrefixDoesntChangePath() throws Exception {
    scratch.file(
        "third_party/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        licenses(["notice"])

        cc_library(
            name = "a",
            hdrs = ["a.h"],
            include_prefix = "third_party",
        )
        """);

    CcCompilationContext ccCompilationContext =
        CcInfo.get(getConfiguredTarget("//third_party:a")).getCcCompilationContext();
    assertThat(ActionsTestUtil.prettyArtifactNames(ccCompilationContext.getDeclaredIncludeSrcs()))
        .containsExactly("third_party/_virtual_includes/a/third_party/a.h", "third_party/a.h");
  }

  @Test
  public void
  testConfigureFeaturesDoesntCrashOnCollidingFeaturesExceptionButReportsRuleErrorCleanly()
      throws Exception {
    reporter.removeHandler(failFastHandler);
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures("same_symbol_provided_configuration"));
    useConfiguration("--features=a1", "--features=a2");

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    getConfiguredTarget("//x:foo");
    assertContainsEvent("Symbol a is provided by all of the following features: a1 a2");
  }

  @Test
  public void testSupportsPicFeatureResultsInPICObjectGenerated() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES, CppRuleClasses.SUPPORTS_PIC)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL);

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    RuleConfiguredTarget ccLibrary = (RuleConfiguredTarget) getConfiguredTarget("//x:foo");
    ImmutableList<ActionAnalysisMetadata> actions = ccLibrary.getActions();
    ImmutableList<String> outputs =
        actions.stream()
            .map(ActionAnalysisMetadata::getPrimaryOutput)
            .map(Artifact::getFilename)
            .collect(ImmutableList.toImmutableList());
    assertThat(outputs).contains("a.pic.o");
  }

  @Test
  public void testWhenSupportsPicDisabledPICObjectAreNotGenerated() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration("--features=-supports_pic");

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    RuleConfiguredTarget ccLibrary = (RuleConfiguredTarget) getConfiguredTarget("//x:foo");
    ImmutableList<ActionAnalysisMetadata> actions = ccLibrary.getActions();
    ImmutableList<String> outputs =
        actions.stream()
            .map(ActionAnalysisMetadata::getPrimaryOutput)
            .map(Artifact::getFilename)
            .collect(ImmutableList.toImmutableList());
    assertThat(outputs).doesNotContain("a.pic.o");
  }

  @Test
  public void testWhenSupportsPicDisabledButForcePicSetPICAreGenerated() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES, CppRuleClasses.SUPPORTS_PIC)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration("--force_pic", "--platforms=" + TestConstants.PLATFORM_LABEL);

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    RuleConfiguredTarget ccLibrary = (RuleConfiguredTarget) getConfiguredTarget("//x:foo");
    ImmutableList<ActionAnalysisMetadata> actions = ccLibrary.getActions();
    ImmutableList<String> outputs =
        actions.stream()
            .map(ActionAnalysisMetadata::getPrimaryOutput)
            .map(Artifact::getFilename)
            .collect(ImmutableList.toImmutableList());
    assertThat(outputs).contains("a.pic.o");
  }

  @Test
  public void testPreferPicForOptBinaryFeature() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.NO_LEGACY_FEATURES,
                    CppRuleClasses.SUPPORTS_PIC,
                    CppRuleClasses.PREFER_PIC_FOR_OPT_BINARIES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL, "--compilation_mode=opt");

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    RuleConfiguredTarget ccLibrary = (RuleConfiguredTarget) getConfiguredTarget("//x:foo");
    ImmutableList<ActionAnalysisMetadata> actions = ccLibrary.getActions();
    ImmutableList<String> outputs =
        actions.stream()
            .map(ActionAnalysisMetadata::getPrimaryOutput)
            .map(Artifact::getFilename)
            .collect(ImmutableList.toImmutableList());
    assertThat(outputs).doesNotContain("a.o");
    assertThat(outputs).contains("a.pic.o");
  }

  @Test
  public void testPreferPicForOptBinaryFeatureNeedsPicSupport() throws Exception {
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.NO_LEGACY_FEATURES, CppRuleClasses.PREFER_PIC_FOR_OPT_BINARIES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL, "--compilation_mode=opt");

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    RuleConfiguredTarget ccLibrary = (RuleConfiguredTarget) getConfiguredTarget("//x:foo");
    ImmutableList<ActionAnalysisMetadata> actions = ccLibrary.getActions();
    ImmutableList<String> outputs =
        actions.stream()
            .map(ActionAnalysisMetadata::getPrimaryOutput)
            .map(Artifact::getFilename)
            .collect(ImmutableList.toImmutableList());
    assertThat(outputs).doesNotContain("a.pic.o");
    assertThat(outputs).contains("a.o");
  }

  @Test
  public void testWhenSupportsPicNotPresentAndForcePicPassedIsError() throws Exception {
    reporter.removeHandler(failFastHandler);
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES)
                .withActionConfigs(
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY,
                    CppActionNames.CPP_COMPILE));
    useConfiguration("--force_pic", "--features=-supports_pic");

    scratch.file(
        "x/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name = 'foo', srcs = ['a.cc'])");
    scratch.file("x/a.cc");

    getConfiguredTarget("//x:foo");
    assertContainsEvent(
        "PIC compilation is requested but the toolchain does not support it"
            + " (feature named 'supports_pic' is not enabled");
  }

  @Test
  public void testCompilationParameterFile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.COMPILER_PARAM_FILE));
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='foo', srcs=['foo.cc'])");
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        String.format("--override_platform_cpu_name=%s=k8", TestConstants.PLATFORM_LABEL));
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");
    assertThat(
            cppCompileAction.getArgumentsForExecute(PathMapper.NOOP).arguments().stream()
                .map(x -> removeOutDirectory(x))
                .collect(ImmutableList.toImmutableList()))
        .containsExactly("/usr/bin/mock-gcc", "@/k8-fastbuild/bin/a/_objs/foo/foo.o.params");
  }

  @Test
  public void testCompilationParameterFileWindowsQuoting() throws Exception {
    assertCompilationParameterFileQuoting(
        CppRuleClasses.COMPILER_PARAM_FILE, /* windowsQuoting= */ true);
  }

  @Test
  public void testCompilationParameterFileOnDemandWindowsQuoting() throws Exception {
    assertCompilationParameterFileQuoting(
        CppRuleClasses.COMPILER_PARAM_FILE_ON_DEMAND, /* windowsQuoting= */ true);
  }

  @Test
  public void testCompilationParameterFileGccQuoting() throws Exception {
    assertCompilationParameterFileQuoting(
        CppRuleClasses.COMPILER_PARAM_FILE, /* windowsQuoting= */ false);
  }

  @Test
  public void moduleScanParameterFileQuoting() throws Exception {
    CppCompileAction scan =
        getModuleScanAction(CppRuleClasses.CPP_MODULES, CppRuleClasses.COMPILER_PARAM_FILE);
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    scan.getArgumentsForExecute(PathMapper.NOOP).paramFileActionInput().writeTo(out);
    assertThat(out.toString(UTF_8).lines().toList()).contains("\"a/source with spaces.cc\"");
    Args args = (Args) scan.getStarlarkArgs().get(0);
    assertThat(args.getParamFileInfo().getFileType()).isEqualTo(ParameterFileType.GCC_AND_WINDOWS);
  }

  @Test
  public void moduleScanRespectsWindowsSingleLineQuoting() throws Exception {
    CppCompileAction scan =
        getModuleScanAction(
            CppRuleClasses.CPP_MODULES,
            CppRuleClasses.COMPILER_PARAM_FILE,
            CppRuleClasses.WINDOWS_QUOTING_FOR_PARAM_FILES,
            CppRuleClasses.WINDOWS_SINGLE_LINE_COMPILER_PARAM_FILE);
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    scan.getArgumentsForExecute(PathMapper.NOOP).paramFileActionInput().writeTo(out);
    assertThat(out.toString(UTF_8)).isEqualTo("-- clang++ \"a/source with spaces.cc\"\n");
  }

  private CppCompileAction getModuleScanAction(String... features) throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(features)
                .withActionConfigs(CppActionNames.CPP_MODULE_DEPS_SCANNING));
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(name = "foo", srcs = ["source with spaces.cc"], features = ["cpp_modules"])
        """);
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--experimental_cpp_modules",
        "--experimental_use_cpp_compile_action_args_params_file");

    RuleConfiguredTarget library = (RuleConfiguredTarget) getConfiguredTarget("//a:foo");
    return (CppCompileAction)
        library.getActions().stream()
            .filter(action -> action.getMnemonic().equals("CppDepsScanning"))
            .findFirst()
            .orElseThrow();
  }

  @Test
  public void testCompilationParameterFileQuotingAffectsActionKey() throws Exception {
    assertCompilationParameterFileQuoting(
        CppRuleClasses.COMPILER_PARAM_FILE, /* windowsQuoting= */ true);
    CppCompileAction windowsAction = getCppCompileAction("//a:foo bar");
    String windowsKey = windowsAction.getKey(actionKeyContext, /* inputMetadataProvider= */ null);

    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--features=-" + CppRuleClasses.WINDOWS_QUOTING_FOR_PARAM_FILES);
    CppCompileAction gccAction = getCppCompileAction("//a:foo bar");

    assertThat(gccAction.getArguments()).isEqualTo(windowsAction.getArguments());
    assertThat(gccAction.getKey(actionKeyContext, /* inputMetadataProvider= */ null))
        .isNotEqualTo(windowsKey);
  }

  private void assertCompilationParameterFileQuoting(
      String paramFileFeature, boolean windowsQuoting) throws Exception {
    CcToolchainConfig.Builder config = CcToolchainConfig.builder();
    if (windowsQuoting) {
      config.withFeatures(paramFileFeature, CppRuleClasses.WINDOWS_QUOTING_FOR_PARAM_FILES);
    } else {
      config.withFeatures(paramFileFeature);
    }
    AnalysisMock.get().ccSupport().setupCcToolchainConfig(mockToolsConfig, config);
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(name = "foo bar", srcs = ["source with spaces.cc"])
        """);
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--min_param_file_size=0",
        "--experimental_use_cpp_compile_action_args_params_file");
    CppCompileAction action = getCppCompileAction("//a:foo bar");
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    action.getArgumentsForExecute(PathMapper.NOOP).paramFileActionInput().writeTo(out);

    String source = "a/source with spaces.cc";
    String object = action.getPrimaryOutput().getExecPathString();
    assertThat(out.toString(UTF_8).lines().toList())
        .containsAtLeast(
            windowsQuoting ? "\"" + source + "\"" : source.replace(" ", "\\ "),
            windowsQuoting ? "\"" + object + "\"" : object.replace(" ", "\\ "));
    Args args = (Args) action.getStarlarkArgs().get(0);
    assertThat(args.getParamFileInfo().getFileType())
        .isEqualTo(windowsQuoting ? ParameterFileType.WINDOWS : ParameterFileType.GCC_QUOTED);
  }

  @Test
  public void testCppCompileActionArgvIgnoreParamFile() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.COMPILER_PARAM_FILE));
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='foo', srcs=['foo.cc'])");
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        String.format("--override_platform_cpu_name=%s=k8", TestConstants.PLATFORM_LABEL));
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");
    ImmutableList<String> argv =
        cppCompileAction.getStarlarkArgv().stream()
            .map(x -> removeOutDirectory(x))
            .collect(ImmutableList.toImmutableList());
    assertThat(argv).contains("/usr/bin/mock-gcc");
    assertThat(argv).contains("-o");
    assertThat(argv).contains("/k8-fastbuild/bin/a/_objs/foo/foo.o");
  }

  @Test
  public void testCompilationParameterFileOnDemand() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.COMPILER_PARAM_FILE_ON_DEMAND));
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='foo', srcs=['foo.cc'])");
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        String.format("--override_platform_cpu_name=%s=k8", TestConstants.PLATFORM_LABEL));
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");
    // It should NOT use the param file because it's on-demand and command line is short.
    assertThat(
            cppCompileAction.getArgumentsForExecute(PathMapper.NOOP).arguments().stream()
                .map(x -> removeOutDirectory(x)))
        .containsAtLeast(
            "/usr/bin/mock-gcc",
            "--default-compile-flag",
            "-MD",
            "-MF",
            "/k8-fastbuild/bin/a/_objs/foo/foo.d",
            "-frandom-seed=/k8-fastbuild/bin/a/_objs/foo/foo.o",
            "-iquote",
            ".",
            "-iquote",
            "/k8-fastbuild/bin",
            "--sysroot=/usr/grte/v1",
            "-c",
            "a/foo.cc",
            "-o",
            "/k8-fastbuild/bin/a/_objs/foo/foo.o");
  }

  @Test
  public void testCompilationParameterFileOnDemandPreferred() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.COMPILER_PARAM_FILE,
                    CppRuleClasses.COMPILER_PARAM_FILE_ON_DEMAND));
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='foo', srcs=['foo.cc'])");
    useConfiguration("--platforms=" + TestConstants.PLATFORM_LABEL);
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");

    var argumentsAndParamFile = cppCompileAction.getArgumentsForExecute(PathMapper.NOOP);

    assertThat(argumentsAndParamFile.paramFileActionInput()).isNull();
    assertThat(argumentsAndParamFile.arguments()).containsAtLeast("-c", "a/foo.cc");
  }

  @Test
  public void testCompilationParameterFileOnDemandLongCommandLine() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.COMPILER_PARAM_FILE_ON_DEMAND));
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='foo', srcs=['foo.cc'])");
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        String.format("--override_platform_cpu_name=%s=k8", TestConstants.PLATFORM_LABEL),
        "--min_param_file_size=0"); // Force max length to be 0
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");
    // With min_param_file_size=0, it should dynamically decide to use the param file
    assertThat(
            cppCompileAction.getArgumentsForExecute(PathMapper.NOOP).arguments().stream()
                .map(x -> removeOutDirectory(x)))
        .containsExactly("/usr/bin/mock-gcc", "@/k8-fastbuild/bin/a/_objs/foo/foo.o.params");
  }

  @Test
  public void testClangClParameters() throws Exception {
    if (!AnalysisMock.get().isThisBazel()) {
      return;
    }
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.TARGETS_WINDOWS,
                    CppRuleClasses.COPY_DYNAMIC_LIBRARIES_TO_BINARY));
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
            copts = [
                "/imsvc",
                "SYSTEM_INCLUDE_1",
                "-imsvcSYSTEM_INCLUDE_2",
                "/ISTANDARD_INCLUDE",
                "/FI",
                "forced_include_1",
                "-FIforced_include_2",
            ],
        )
        """);
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");

    PathFragment systemInclude1 = PathFragment.create("SYSTEM_INCLUDE_1");
    PathFragment systemInclude2 = PathFragment.create("SYSTEM_INCLUDE_2");
    PathFragment standardInclude = PathFragment.create("STANDARD_INCLUDE");

    assertThat(cppCompileAction.getSystemIncludeDirs()).contains(systemInclude1);
    assertThat(cppCompileAction.getSystemIncludeDirs()).contains(systemInclude2);
    assertThat(cppCompileAction.getSystemIncludeDirs()).doesNotContain(standardInclude);

    assertThat(cppCompileAction.getIncludeDirs()).doesNotContain(systemInclude1);
    assertThat(cppCompileAction.getIncludeDirs()).doesNotContain(systemInclude2);
    assertThat(cppCompileAction.getIncludeDirs()).contains(standardInclude);
  }

  @Test
  public void testClangClSingleLineCompilerParamFile() throws Exception {
    if (!AnalysisMock.get().isThisBazel()) {
      return;
    }
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.TARGETS_WINDOWS,
                    CppRuleClasses.COMPILER_PARAM_FILE,
                    CppRuleClasses.WINDOWS_QUOTING_FOR_PARAM_FILES,
                    CppRuleClasses.WINDOWS_SINGLE_LINE_COMPILER_PARAM_FILE,
                    CppRuleClasses.COPY_DYNAMIC_LIBRARIES_TO_BINARY));
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "foo",
            srcs = ["foo.cc"],
            copts = [
                "/I",
                "'include dir'",
            ],
        )
        """);
    CppCompileAction cppCompileAction = getCppCompileAction("//a:foo");

    ByteArrayOutputStream out = new ByteArrayOutputStream();
    cppCompileAction.getArgumentsForExecute(PathMapper.NOOP).paramFileActionInput().writeTo(out);
    assertThat(out.toString(UTF_8)).contains("/I \"include dir\"");
  }

  @Test
  public void testCcLibraryLoadedThroughMacro() throws Exception {
    setupTestCcLibraryLoadedThroughMacro(/* loadMacro= */ true);
    assertThat(getConfiguredTarget("//a:a")).isNotNull();
    assertNoEvents();
  }

  private void setupTestCcLibraryLoadedThroughMacro(boolean loadMacro) throws Exception {
    scratch.file(
        "a/BUILD",
        getAnalysisMock().ccSupport().getMacroLoadStatement(loadMacro, "cc_library"),
        "cc_library(name='a', srcs=['a.cc'])");
  }

  @Test
  public void testFdoProfileLoadedThroughMacro() throws Exception {
    setuptestFdoProfileLoadedThroughMacro(/* loadMacro= */ true);
    assertThat(getConfiguredTarget("//a:a")).isNotNull();
    assertNoEvents();
  }

  private void setuptestFdoProfileLoadedThroughMacro(boolean loadMacro) throws Exception {
    scratch.file(
        "a/BUILD",
        getAnalysisMock().ccSupport().getMacroLoadStatement(loadMacro, "fdo_profile"),
        "fdo_profile(name='a', profile='profile.xfdo')");
  }

  @Test
  public void testFdoPrefetchHintsLoadedThroughMacro() throws Exception {
    setupTestFdoPrefetchHintsLoadedThroughMacro(/* loadMacro= */ true);
    assertThat(getConfiguredTarget("//a:a")).isNotNull();
    assertNoEvents();
  }

  private void setupTestFdoPrefetchHintsLoadedThroughMacro(boolean loadMacro) throws Exception {
    scratch.file(
        "a/BUILD",
        getAnalysisMock().ccSupport().getMacroLoadStatement(loadMacro, "fdo_prefetch_hints"),
        "fdo_prefetch_hints(",
        "    name = 'a',",
        "    profile = 'profile.afdo',",
        ")");
  }

  private static String removeOutDirectory(String s) {
    return s.replace("blaze-out", "").replace("bazel-out", "");
  }

  @Test
  public void testLinkExtra() throws Exception {
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "mypackage",
            "mybinary",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "cc_binary(name = 'mybinary',",
            "          srcs = ['mybinary.cc'])");
    List<String> artifactNames = baseArtifactNames(getLinkerInputs(target));
    assertThat(artifactNames).contains("liblink_extra_lib.a");
  }

  @Test
  public void testNoLinkExtra() throws Exception {
    ConfiguredTarget target =
        scratchConfiguredTarget(
            "mypackage",
            "mybinary",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
            "cc_library(name = 'empty_lib')",
            "cc_binary(name = 'mybinary',",
            "          srcs = ['mybinary.cc'],",
            "          link_extra_lib = ':empty_lib')");
    List<String> artifactNames = baseArtifactNames(getLinkerInputs(target));
    assertThat(artifactNames).doesNotContain("liblink_extra_lib.a");
  }

  @Test
  public void testGenerateLinkMap() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withFeatures(CppRuleClasses.GENERATE_LINKMAP_FEATURE_NAME));
    ConfiguredTarget generateLinkMapTest =
        scratchConfiguredTarget(
            "generate_linkmap",
            "generate_linkmap_test",
            "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
            "cc_binary(name = 'generate_linkmap_test',",
            "          features = ['generate_linkmap'],",
            "          srcs = ['generate_linkmap_test.cc'],",
            "          )");
    Iterable<String> temps =
        ActionsTestUtil.baseArtifactNames(getOutputGroup(generateLinkMapTest, "linkmap"));
    assertThat(temps).containsExactly("generate_linkmap_test.map");
  }

  @Test
  public void validateInclusions_returnsDeclaredHeadersIncludingSystemIncludeDirs()
      throws Exception {
    scratch.file(
        "ext/ext.bzl",
        """
        load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
        load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

        def _impl(ctx):
            return [CcInfo(
                compilation_context = cc_common.create_compilation_context(
                    headers = depset(ctx.files.hdrs),
                    system_includes = depset(["ext"]),
                ),
            )]

        ext_hdrs = rule(
            implementation = _impl,
            attrs = {"hdrs": attr.label_list(allow_files = True)},
        )
        """);
    scratch.file("ext/declared.h");
    scratch.file("ext/undeclared.h");
    scratch.file(
        "ext/BUILD",
        """
        load(":ext.bzl", "ext_hdrs")
        exports_files(["undeclared.h"])
        ext_hdrs(
            name = "ext_dep",
            hdrs = ["declared.h"],
        )
        """);
    scratch.file("pkg/lib.cc");
    scratch.file(
        "pkg/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        cc_library(
            name = "lib",
            srcs = ["lib.cc"],
            deps = ["//ext:ext_dep"],
        )
        """);

    useConfiguration("--nostrict_system_includes");
    CppCompileAction action = getCppCompileAction("//pkg:lib");
    assertThat(action.getCcCompilationContext().getSystemIncludeDirs())
        .contains(PathFragment.create("ext"));
    Artifact declaredHdr = getSourceArtifact("ext/declared.h");
    Artifact undeclaredHdr = getSourceArtifact("ext/undeclared.h");
    Artifact sourceFile = getSourceArtifact("pkg/lib.cc");

    ImmutableSet<Artifact> discoveredSchedulingDeps =
        action.validateInclusions(
            /* actionExecutionContext= */ null,
            NestedSetBuilder.create(Order.STABLE_ORDER, declaredHdr, undeclaredHdr, sourceFile));

    assertThat(discoveredSchedulingDeps).containsExactly(declaredHdr);
  }

  @Test
  public void getDiscoveredSchedulingDepsFromIncludeScanning_filtersNonSchedulingLeaves()
      throws Exception {
    scratch.file(
        "sys/sys.bzl",
        """
        load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
        load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

        def _impl(ctx):
            return [CcInfo(
                compilation_context = cc_common.create_compilation_context(
                    headers = depset(ctx.files.hdrs),
                    system_includes = depset(["sys"]),
                ),
            )]

        sys_hdrs = rule(
            implementation = _impl,
            attrs = {"hdrs": attr.label_list(allow_files = True)},
        )
        """);
    scratch.file("sys/sys.h");
    scratch.file(
        "sys/BUILD",
        """
        load(":sys.bzl", "sys_hdrs")
        exports_files(["sys.h"])
        sys_hdrs(name = "sys_dep")
        """);
    scratch.file(
        "pkg/tree.bzl",
        """
        def _impl(ctx):
            d = ctx.actions.declare_directory(ctx.label.name)
            ctx.actions.run_shell(outputs = [d], command = "mkdir -p " + d.path)
            return [DefaultInfo(files = depset([d]))]

        gen_tree = rule(implementation = _impl)
        """);
    scratch.file("pkg/declared.h");
    scratch.file("pkg/mod.pcm");
    scratch.file("pkg/root.def");
    scratch.file("pkg/lib.cc");
    scratch.file(
        "pkg/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")
        load(":tree.bzl", "gen_tree")
        exports_files(["mod.pcm"])
        gen_tree(name = "tree")
        cc_library(
            name = "lib",
            srcs = ["lib.cc"],
            hdrs = ["declared.h"],
            additional_compiler_inputs = ["root.def"],
            deps = ["//sys:sys_dep"],
        )
        """);

    useConfiguration(
        "--cc_include_scanning",
        "--features=cc_include_scanning",
        "--nocc_dotd_files",
        "--nostrict_system_includes");
    CppCompileAction action = getCppCompileAction("//pkg:lib");
    assertThat(action.shouldScanIncludes()).isTrue();
    assertThat(action.getDotdFile()).isNull();

    Artifact declaredHdr = getSourceArtifact("pkg/declared.h");
    Artifact sysHdr = getSourceArtifact("sys/sys.h");
    Artifact pcm = getSourceArtifact("pkg/mod.pcm");
    Artifact scanRoot = getSourceArtifact("pkg/root.def");
    Artifact treeArtifact = getFilesToBuild(getConfiguredTarget("//pkg:tree")).getSingleton();
    Artifact sourceFile = getSourceArtifact("pkg/lib.cc");
    assertThat(action.getIncludeScannerSources()).contains(scanRoot);
    assertThat(treeArtifact.isTreeArtifact()).isTrue();

    NestedSet<Artifact> transitiveModules = NestedSetBuilder.create(Order.STABLE_ORDER, pcm);
    NestedSet<Artifact> scannedInputs =
        NestedSetBuilder.<Artifact>stableOrder()
            .add(declaredHdr)
            .add(sysHdr)
            .add(scanRoot)
            .add(treeArtifact)
            .add(sourceFile)
            .addTransitive(transitiveModules)
            .build();

    assertThat(action.getDiscoveredSchedulingDepsFromIncludeScanning(scannedInputs))
        .containsExactly(declaredHdr);
  }
}
