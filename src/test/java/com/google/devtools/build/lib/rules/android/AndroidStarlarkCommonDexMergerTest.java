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
package com.google.devtools.build.lib.rules.android;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.SpecialArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.actions.SpawnActionTemplate;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.events.NullEventHandler;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link AndroidStarlarkCommon#createDexMergerActions}. */
@RunWith(JUnit4.class)
public final class AndroidStarlarkCommonDexMergerTest extends BuildViewTestCase {

  private void writeDexMergerRule(String dexoptsStarlarkList) throws Exception {
    scratch.file(
        "test/defs.bzl",
        "def _tool_impl(ctx):",
        "    exe = ctx.actions.declare_file(ctx.label.name)",
        "    ctx.actions.write(output = exe, content = '', is_executable = True)",
        "    return [DefaultInfo(executable = exe)]",
        "",
        "dexmerger_tool = rule(",
        "    implementation = _tool_impl,",
        "    executable = True,",
        ")",
        "",
        "def _impl(ctx):",
        "    in_dir = ctx.actions.declare_directory(ctx.label.name + '_in')",
        "    ctx.actions.run(outputs = [in_dir], executable = ctx.executable._dexmerger)",
        "    out_dir = ctx.actions.declare_directory(ctx.label.name + '_out')",
        "    android_common.create_dex_merger_actions(",
        "        ctx,",
        "        input = in_dir,",
        "        output = out_dir,",
        "        dexopts = " + dexoptsStarlarkList + ",",
        "        dexmerger = ctx.attr._dexmerger[DefaultInfo].files_to_run,",
        "        min_sdk_version = 21,",
        "    )",
        "    return [DefaultInfo(files = depset([out_dir]))]",
        "",
        "dex_merge_rule = rule(",
        "    implementation = _impl,",
        "    fragments = ['android'],",
        "    attrs = {",
        "        '_dexmerger': attr.label(",
        "            default = '//test:dexmerger',",
        "            executable = True,",
        "            cfg = 'exec',",
        "        ),",
        "    },",
        ")");
    scratch.file(
        "test/BUILD",
        "load(':defs.bzl', 'dex_merge_rule', 'dexmerger_tool')",
        "dexmerger_tool(name = 'dexmerger')",
        "dex_merge_rule(name = 'merged')");
  }

  private List<String> getExpandedDexMergerArguments() throws Exception {
    ConfiguredTarget target = getConfiguredTarget("//test:merged");
    Artifact outDir = Iterables.getOnlyElement(getFilesToBuild(target).toList());
    assertThat(outDir.isTreeArtifact()).isTrue();
    ActionAnalysisMetadata action = getGeneratingActionAnalysisMetadata(outDir);
    assertThat(action).isInstanceOf(SpawnActionTemplate.class);
    SpawnActionTemplate template = (SpawnActionTemplate) action;
    assertThat(template.getMnemonic()).isEqualTo("DexShardsToMerge");
    SpecialArtifact inputTree = Iterables.getOnlyElement(template.getInputTreeArtifacts());
    ImmutableList<SpawnAction> expanded =
        template.generateActionsForInputArtifacts(
            ImmutableList.of(TreeFileArtifact.createTreeOutput(inputTree, "shard0.zip")),
            ActionsTestUtil.NULL_TEMPLATE_EXPANSION_ARTIFACT_OWNER,
            NullEventHandler.INSTANCE);
    return Iterables.getOnlyElement(expanded).getArguments();
  }

  @Test
  public void createDexMergerActions_withAndroidFragmentDisabled_passesDexoptsThrough()
      throws Exception {
    useConfiguration("--incompatible_remove_ctx_android_fragment=true");
    writeDexMergerRule("['--custom-opt']");

    List<String> args = getExpandedDexMergerArguments();
    assertThat(args)
        .containsAtLeast("--multidex=given_shard", "--custom-opt", "--min_sdk_version", "21");
  }

  @Test
  public void createDexMergerActions_withAndroidFragmentEnabled_filtersDexopts()
      throws Exception {
    useConfiguration("--incompatible_remove_ctx_android_fragment=false");
    writeDexMergerRule("['--minimal-main-dex', '--no-locals', '--set-max-idx-number=1000']");

    List<String> args = getExpandedDexMergerArguments();
    assertThat(args)
        .containsAtLeast(
            "--multidex=given_shard", "--set-max-idx-number=1000", "--min_sdk_version", "21");
    assertThat(args).containsNoneOf("--minimal-main-dex", "--no-locals", "--nolocals");
  }
}
