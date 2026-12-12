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
package com.google.devtools.build.lib.buildtool;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.analysis.config.InvalidConfigurationException;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Integration tests for configuring local resources through a Starlark dictionary. */
@RunWith(TestParameterInjector.class)
public final class LocalResourcesIntegrationTest extends BuildIntegrationTestCase {

  @Before
  public void writeBuildFiles() throws Exception {
    write(
        "BUILD",
        """
        genrule(
            name = "out",
            outs = ["out.txt"],
            cmd = "echo out > $@",
        )
        """);
  }

  private void writeResources(String value) throws Exception {
    write("resources.bzl", "LOCAL_RESOURCES = " + value);
    addOptions("--local_resources_from_starlark=//:resources.bzl%LOCAL_RESOURCES");
  }

  @Test
  public void dictionarySetsLocalResources(@TestParameter boolean mergedAnalysisExecution)
      throws Exception {
    writeResources("{'cpu': 2, 'gpu-1': 0.5, 'gpu-2': 1.5, 'gpu-memory': '16'}");
    addOptions(
        "--experimental_merged_skyframe_analysis_execution=" + mergedAnalysisExecution,
        "--local_resources=gpu-2=2",
        "--local_resources=extra=7");

    buildTarget("//:out");

    ResourceSet resources =
        getCommandEnvironment().getLocalResourceManager().getAvailableResources();
    assertThat(resources).isNotNull();
    assertThat(resources.get("cpu")).isEqualTo(2.0);
    assertThat(resources.get("gpu-1")).isEqualTo(0.5);
    assertThat(resources.get("gpu-2")).isEqualTo(2.0);
    assertThat(resources.get("gpu-memory")).isEqualTo(16.0);
    assertThat(resources.get("extra")).isEqualTo(7.0);
    assertThat(resources.get("memory"))
        .isEqualTo(.67 * LocalHostCapacity.getLocalHostCapacity().getMemoryMb());
  }

  @Test
  public void emptyDictionaryPreservesCommandLineResources() throws Exception {
    writeResources("{}");
    addOptions("--local_resources=cpu=3", "--local_resources=gpu=2");

    buildTarget("//:out");

    ResourceSet resources =
        getCommandEnvironment().getLocalResourceManager().getAvailableResources();
    assertThat(resources.get("cpu")).isEqualTo(3.0);
    assertThat(resources.get("gpu")).isEqualTo(2.0);
  }

  @Test
  public void dictionaryLoadedFromGeneratedRepository(
      @TestParameter({"@resources", "@@+resources_ext+generated"}) String repo) throws Exception {
    write(
        "repo.bzl",
        """
        def _repo_impl(ctx):
            ctx.file("BUILD.bazel", "")
            ctx.file("values.bzl", "GPU_MEMORY = 24")
            ctx.file("resources.bzl", '''
        load(":values.bzl", "GPU_MEMORY")
        LOCAL_RESOURCES = {"gpu-memory": GPU_MEMORY}
        ''')

        resources_repo = repository_rule(implementation = _repo_impl)

        def _extension_impl(ctx):
            resources_repo(name = "generated")

        resources_ext = module_extension(implementation = _extension_impl)
        """);
    FileSystemUtils.appendIsoLatin1(
        getWorkspace().getRelative("MODULE.bazel"),
        "ext = use_extension('//:repo.bzl', 'resources_ext')",
        "use_repo(ext, resources = 'generated')");
    addOptions("--local_resources_from_starlark=" + repo + "//:resources.bzl%LOCAL_RESOURCES");

    buildTarget("//:out");

    assertThat(
            getCommandEnvironment()
                .getLocalResourceManager()
                .getAvailableResources()
                .get("gpu-memory"))
        .isEqualTo(24.0);
  }

  @Test
  public void changedTransitiveLoadUpdatesResources() throws Exception {
    write("values.bzl", "GPU_MEMORY = 16");
    write(
        "resources.bzl",
        "load(':values.bzl', 'GPU_MEMORY')",
        "LOCAL_RESOURCES = {'gpu-memory': GPU_MEMORY}");
    addOptions("--local_resources_from_starlark=//:resources.bzl%LOCAL_RESOURCES");
    buildTarget("//:out");

    write("values.bzl", "GPU_MEMORY = 32");
    buildTarget("//:out");

    assertThat(
            getCommandEnvironment()
                .getLocalResourceManager()
                .getAvailableResources()
                .get("gpu-memory"))
        .isEqualTo(32.0);
  }

  @Test
  public void clearingFlagRemovesPreviousResources() throws Exception {
    writeResources("{'gpu': 2}");
    addOptions("--local_resources=cpu=3");
    buildTarget("//:out");

    addOptions("--local_resources_from_starlark=");
    buildTarget("//:out");

    ResourceSet resources =
        getCommandEnvironment().getLocalResourceManager().getAvailableResources();
    assertThat(resources.get("cpu")).isEqualTo(3.0);
    assertThat(resources.getResources()).doesNotContainKey("gpu");
  }

  private void assertInvalidResources(String message) {
    assertThat(assertThrows(InvalidConfigurationException.class, () -> buildTarget("//:out")))
        .hasMessageThat()
        .contains(message);
  }

  @Test
  public void malformedReference(
      @TestParameter({"//:resources.bzl", "//:resources.bzl%", "%x", "//:resources.bzl%x%x"})
          String reference) {
    addOptions("--local_resources_from_starlark=" + reference);
    assertInvalidResources("expected //pkg:file.bzl%symbol");
  }

  @Test
  public void missingFile() {
    addOptions("--local_resources_from_starlark=//:missing.bzl%LOCAL_RESOURCES");
    assertInvalidResources("failed to load //:missing.bzl");
  }

  @Test
  public void missingSymbol() throws Exception {
    write("resources.bzl", "other = 1");
    addOptions("--local_resources_from_starlark=//:resources.bzl%LOCAL_RESOURCES");
    assertInvalidResources("symbol 'LOCAL_RESOURCES' not found");
  }

  @Test
  public void symbolMustBeDictionary(@TestParameter({"None", "[]", "1", "lambda: {}"}) String value)
      throws Exception {
    writeResources(value);
    assertInvalidResources("local resources");
  }

  @Test
  public void resourceNamesMustBeStrings() throws Exception {
    writeResources("{1: 2}");
    assertInvalidResources("local resources");
  }

  @Test
  public void invalidResourceValue(@TestParameter({"True", "[]", "'HOST_CPUS*-1'"}) String value)
      throws Exception {
    writeResources("{'gpu': " + value + "}");
    assertInvalidResources("local resource 'gpu'");
  }
}
