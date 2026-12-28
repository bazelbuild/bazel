// Copyright 2018 The Bazel Authors. All rights reserved.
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
import static com.google.devtools.build.lib.bazel.bzlmod.BzlmodTestUtil.createModuleKey;
import static com.google.devtools.build.skyframe.EvaluationResultSubjectFactory.assertThatEvaluationResult;
import static org.junit.Assert.fail;

import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.bazel.bzlmod.LocalPathRepoSpecs;
import com.google.devtools.build.lib.bazel.bzlmod.NonRegistryOverride;
import com.google.devtools.build.lib.bazel.bzlmod.Version;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.skyframe.util.SkyframeExecutorTestUtils;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.vfs.ModifiedFileSet;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyKey;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RepositoryMappingFunction} and {@link RepositoryMappingValue}. */
@RunWith(JUnit4.class)
public class RepositoryMappingFunctionTest extends BuildViewTestCase {

  private EvaluationResult<RepositoryMappingValue> eval(SkyKey key)
      throws InterruptedException, AbruptExitException {
    getSkyframeExecutor()
        .invalidateFilesUnderPathForTesting(
            reporter,
            ModifiedFileSet.builder().modify(PathFragment.create("MODULE.bazel")).build(),
            Root.fromPath(rootDirectory));
    return SkyframeExecutorTestUtils.evaluate(
        getSkyframeExecutor(), key, /* keepGoing= */ false, reporter);
  }

  @Override
  protected AnalysisMock getAnalysisMock() {
    // Make sure we have minimal built-in modules affecting the dependency graph.
    return new AnalysisMock.Delegate(AnalysisMock.get()) {
      @Override
      public ImmutableMap<String, NonRegistryOverride> getBuiltinModules(
          BlazeDirectories directories) {
        if (!isThisBazel()) {
          return ImmutableMap.of();
        }
        return ImmutableMap.of(
            "bazel_tools",
            new NonRegistryOverride(
                LocalPathRepoSpecs.create(
                    directories
                        .getWorkingDirectory()
                        .getRelative("embedded_tools")
                        .getPathString())),
            "platforms",
            new NonRegistryOverride(
                LocalPathRepoSpecs.create(
                    directories
                        .getWorkingDirectory()
                        .getRelative("platforms_workspace")
                        .getPathString())));
      }
    };
  }

  private static RepositoryMappingValue value(
      ImmutableMap<String, RepositoryName> repositoryMapping,
      RepositoryName ownerRepo,
      String associatedModuleName,
      String associatedModuleVersion)
      throws Exception {
    return value(
        repositoryMapping,
        ownerRepo,
        associatedModuleName,
        associatedModuleVersion,
        associatedModuleName);
  }

  private static RepositoryMappingValue value(
      ImmutableMap<String, RepositoryName> repositoryMapping,
      RepositoryName ownerRepo,
      String associatedModuleName,
      String associatedModuleVersion,
      String moduleRepoName)
      throws Exception {
    ImmutableMap.Builder<String, RepositoryName> allMappings = ImmutableMap.builder();
    allMappings.putAll(repositoryMapping);
    if (AnalysisMock.get().isThisBazel()) {
      allMappings
          .put("bazel_tools", RepositoryName.create("bazel_tools"))
          .put("platforms", RepositoryName.create("platforms"));
    }
    return RepositoryMappingValue.create(
        RepositoryMapping.create(allMappings.buildOrThrow(), ownerRepo),
        associatedModuleName,
        Version.parse(associatedModuleVersion),
        moduleRepoName);
  }

  private RepositoryMappingValue valueForRootModule(
      ImmutableMap<String, RepositoryName> repositoryMapping,
      String rootModuleName,
      String rootModuleVersion,
      String rootRepoName)
      throws Exception {
    return value(
        repositoryMapping, RepositoryName.MAIN, rootModuleName, rootModuleVersion, rootRepoName);
  }

  @Test
  public void testRepoNameMapping_asRootModule_afterModuleChange() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0', repo_name = 'com_foo_bar_b')");
    registry.addModule(createModuleKey("bbb", "1.0"), "module(name='bbb', version='1.0')");

    SkyKey skyKey = RepositoryMappingValue.key(RepositoryName.MAIN);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            valueForRootModule(
                ImmutableMap.of(
                    "",
                    RepositoryName.MAIN,
                    "aaa",
                    RepositoryName.MAIN,
                    "com_foo_bar_b",
                    RepositoryName.create("bbb+")),
                "aaa",
                "0.1",
                "aaa"));

    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0', repo_name = 'renamed')");
    result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            valueForRootModule(
                ImmutableMap.of(
                    "", RepositoryName.MAIN,
                    "aaa", RepositoryName.MAIN,
                    "renamed", RepositoryName.create("bbb+")),
                "aaa",
                "0.1",
                "aaa"));
  }

  @Test
  public void testRepoNameMapping_asRootModule_withOwnRepoName() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1',repo_name='haha')",
        "bazel_dep(name='bbb',version='1.0', repo_name = 'com_foo_bar_b')");
    registry.addModule(createModuleKey("bbb", "1.0"), "module(name='bbb', version='1.0')");

    SkyKey skyKey = RepositoryMappingValue.key(RepositoryName.MAIN);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            valueForRootModule(
                ImmutableMap.of(
                    "",
                    RepositoryName.MAIN,
                    "haha",
                    RepositoryName.MAIN,
                    "com_foo_bar_b",
                    RepositoryName.create("bbb+")),
                "aaa",
                "0.1",
                "haha"));
  }

  @Test
  public void testRepoNameMapping_asDependency() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0')",
        "bazel_dep(name='ccc',version='1.0', repo_name = 'com_foo_bar_c')");
    registry
        .addModule(createModuleKey("bbb", "1.0"), "module(name='bbb', version='1.0')")
        .addModule(
            createModuleKey("ccc", "1.0"),
            "module(name='ccc', version='1.0', repo_name='ccc_self')",
            "bazel_dep(name='bbb', version='1.0', repo_name='com_foo_bar_b')");

    RepositoryName name = RepositoryName.create("ccc+");
    SkyKey skyKey = RepositoryMappingValue.key(name);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            value(
                ImmutableMap.of(
                    "ccc_self", RepositoryName.create("ccc+"),
                    "com_foo_bar_b", RepositoryName.create("bbb+")),
                name,
                "ccc",
                "1.0",
                "ccc_self"));
  }

  @Test
  public void testRepoNameMapping_dependencyOnRootModule() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel", "module(name='aaa',version='0.1')", "bazel_dep(name='bbb',version='1.0')");
    registry.addModule(
        createModuleKey("bbb", "1.0"),
        "module(name='bbb', version='1.0')",
        "bazel_dep(name='aaa',version='3.0')");

    RepositoryName name = RepositoryName.create("bbb+");
    SkyKey skyKey = RepositoryMappingValue.key(name);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            value(
                ImmutableMap.of(
                    "bbb", RepositoryName.create("bbb+"), "aaa", RepositoryName.create("")),
                name,
                "bbb",
                "1.0"));
  }

  @Test
  public void testRepoNameMapping_multipleVersionOverride_fork() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0',repo_name='bbb1')",
        "bazel_dep(name='bbb',version='2.0',repo_name='bbb2')",
        "multiple_version_override(module_name='bbb',versions=['1.0','2.0'])");
    registry
        .addModule(createModuleKey("bbb", "1.0"), "module(name='bbb', version='1.0')")
        .addModule(createModuleKey("bbb", "2.0"), "module(name='bbb', version='2.0')");

    SkyKey skyKey = RepositoryMappingValue.key(RepositoryName.MAIN);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    if (result.hasError()) {
      fail(result.getError().toString());
    }
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            valueForRootModule(
                ImmutableMap.of(
                    "",
                    RepositoryName.MAIN,
                    "aaa",
                    RepositoryName.MAIN,
                    "bbb1",
                    RepositoryName.create("bbb+1.0"),
                    "bbb2",
                    RepositoryName.create("bbb+2.0")),
                "aaa",
                "0.1",
                "aaa"));
  }

  @Test
  public void testRepoNameMapping_multipleVersionOverride_diamond() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0')",
        "bazel_dep(name='ccc',version='2.0')",
        "multiple_version_override(module_name='ddd',versions=['1.0','2.0'])");
    registry
        .addModule(
            createModuleKey("bbb", "1.0"),
            "module(name='bbb', version='1.0');bazel_dep(name='ddd', version='1.0')")
        .addModule(
            createModuleKey("ccc", "2.0"),
            "module(name='ccc', version='2.0');bazel_dep(name='ddd', version='2.0')")
        .addModule(createModuleKey("ddd", "1.0"), "module(name='ddd', version='1.0')")
        .addModule(createModuleKey("ddd", "2.0"), "module(name='ddd', version='2.0')");

    RepositoryName name = RepositoryName.create("bbb+");
    SkyKey skyKey = RepositoryMappingValue.key(name);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    if (result.hasError()) {
      fail(result.getError().toString());
    }
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            value(
                ImmutableMap.of(
                    "bbb", RepositoryName.create("bbb+"),
                    "ddd", RepositoryName.create("ddd+1.0")),
                name,
                "bbb",
                "1.0"));
  }

  @Test
  public void testRepoNameMapping_multipleVersionOverride_lookup() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "module(name='aaa',version='0.1')",
        "bazel_dep(name='bbb',version='1.0',repo_name='bbb1')",
        "bazel_dep(name='bbb',version='2.0',repo_name='bbb2')",
        "multiple_version_override(module_name='bbb',versions=['1.0','2.0'])");
    registry
        .addModule(
            createModuleKey("bbb", "1.0"),
            "module(name='bbb', version='1.0');"
                + "bazel_dep(name='ccc', version='1.0', repo_name='com_foo_bar_c')")
        .addModule(createModuleKey("bbb", "2.0"), "module(name='bbb', version='2.0')")
        .addModule(createModuleKey("ccc", "1.0"), "module(name='ccc', version='1.0')");

    RepositoryName name = RepositoryName.create("bbb+1.0");
    SkyKey skyKey = RepositoryMappingValue.key(name);
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    if (result.hasError()) {
      fail(result.getError().toString());
    }
    assertThatEvaluationResult(result)
        .hasEntryThat(skyKey)
        .isEqualTo(
            value(
                ImmutableMap.of(
                    "bbb", RepositoryName.create("bbb+1.0"),
                    "com_foo_bar_c", RepositoryName.create("ccc+")),
                name,
                "bbb",
                "1.0"));
  }

  @Test
  public void builtinsRepo() throws Exception {
    SkyKey builtinsKey = RepositoryMappingValue.key(RepositoryName.create("_builtins"));
    SkyKey toolsKey = RepositoryMappingValue.Key.create(ruleClassProvider.getToolsRepository());
    EvaluationResult<RepositoryMappingValue> builtinsResult = eval(builtinsKey);
    assertThat(builtinsResult.hasError()).isFalse();
    RepositoryMapping builtinsMapping = builtinsResult.get(builtinsKey).repositoryMapping();
    EvaluationResult<RepositoryMappingValue> toolsResult = eval(toolsKey);
    assertThat(toolsResult.hasError()).isFalse();
    RepositoryMapping toolsMapping = toolsResult.get(toolsKey).repositoryMapping();

    assertThat(builtinsMapping.entries()).containsAtLeastEntriesIn(toolsMapping.entries());
    assertThat(builtinsMapping.get("_builtins")).isEqualTo(RepositoryName.create("_builtins"));
    assertThat(builtinsMapping.get("")).isEqualTo(RepositoryName.MAIN);
  }

  @Test
  public void testRepoNameMapping_rootModuleExtensionRepo() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        """
        module(name = "aaa", version = "0.1", repo_name = "aaa_repo")
        ext = use_extension("//:ext.bzl", "ext")
        use_repo(ext, "root_gen")
        """);
    scratch.file("BUILD");
    scratch.file(
        "ext.bzl",
        """
        def _repo_impl(ctx):
            ctx.file("BUILD", "")
        _repo = repository_rule(_repo_impl)
        def _ext_impl(_ctx):
            _repo(name = "root_gen")
        ext = module_extension(_ext_impl)
        """);

    SkyKey skyKey = RepositoryMappingValue.key(RepositoryName.create("+ext+root_gen"));
    EvaluationResult<RepositoryMappingValue> result = eval(skyKey);

    assertThat(result.hasError()).isFalse();
    RepositoryMappingValue mappingValue = result.get(skyKey);
    assertThat(mappingValue.associatedModuleName()).isEqualTo("aaa");
    assertThat(mappingValue.associatedModuleVersion()).isEqualTo("0.1");
    assertThat(mappingValue.moduleRepoName()).isEqualTo("aaa_repo");
  }

  @Test
  public void testRepoNameMapping_nonRegistryOverrideExtensionRepo() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        """
        module(name = "aaa", version = "0.1")
        bazel_dep(name = "bbb")
        local_path_override(module_name = "bbb", path = "/bbb")
        ext = use_extension("@bbb//:ext.bzl", "ext")
        use_repo(ext, "bbb_gen")
        """);
    scratch.file("/bbb/MODULE.bazel", "module(name = 'bbb', version = '2.0', repo_name = 'bbb_r')");
    scratch.file("/bbb/BUILD");
    scratch.file(
        "/bbb/ext.bzl",
        """
        def _repo_impl(ctx):
            ctx.file("BUILD", "")
        _repo = repository_rule(_repo_impl)
        def _ext_impl(_ctx):
            _repo(name = "bbb_gen")
        ext = module_extension(_ext_impl)
        """);

    SkyKey moduleKey = RepositoryMappingValue.key(RepositoryName.create("bbb+"));
    EvaluationResult<RepositoryMappingValue> moduleResult = eval(moduleKey);
    assertThat(moduleResult.hasError()).isFalse();
    assertThat(moduleResult.get(moduleKey).associatedModuleName()).isEqualTo("bbb");
    assertThat(moduleResult.get(moduleKey).associatedModuleVersion()).isEqualTo("2.0");
    assertThat(moduleResult.get(moduleKey).moduleRepoName()).isEqualTo("bbb_r");

    SkyKey extKey = RepositoryMappingValue.key(RepositoryName.create("bbb++ext+bbb_gen"));
    EvaluationResult<RepositoryMappingValue> extResult = eval(extKey);
    assertThat(extResult.hasError()).isFalse();
    assertThat(extResult.get(extKey).associatedModuleName()).isEqualTo("bbb");
    assertThat(extResult.get(extKey).associatedModuleVersion()).isEqualTo("2.0");
    assertThat(extResult.get(extKey).moduleRepoName()).isEqualTo("bbb_r");
  }
}
