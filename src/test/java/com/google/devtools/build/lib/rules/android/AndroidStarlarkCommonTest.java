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
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.actions.SpawnActionTemplate;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.events.NullEventHandler;
import java.util.List;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link AndroidStarlarkCommon}. */
@RunWith(JUnit4.class)
public final class AndroidStarlarkCommonTest extends BuildViewTestCase {

  @Before
  public void setUpDexMergerRule() throws Exception {
    scratch.file(
        "foo/rule.bzl",
        """
        def _tool_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name)
            ctx.actions.write(out, "", is_executable = True)
            return [DefaultInfo(executable = out)]

        tool = rule(implementation = _tool_impl, executable = True)

        def _merge_impl(ctx):
            shards = ctx.actions.declare_directory(ctx.label.name + "_shards")
            ctx.actions.run_shell(outputs = [shards], command = "mkdir -p " + shards.path)
            dex = ctx.actions.declare_directory(ctx.label.name + "_dex")
            android_common.create_dex_merger_actions(
                ctx,
                output = dex,
                input = shards,
                dexopts = ctx.attr.dexopts,
                dexmerger = ctx.attr._dexmerger[DefaultInfo].files_to_run,
            )
            return [DefaultInfo(files = depset([dex]))]

        merge = rule(
            implementation = _merge_impl,
            attrs = {
                "dexopts": attr.string_list(),
                "_dexmerger": attr.label(default = ":dexmerger", cfg = "exec", executable = True),
            },
        )
        """);
    scratch.file(
        "foo/BUILD",
        """
        load(":rule.bzl", "merge", "tool")

        tool(name = "dexmerger")

        merge(
            name = "merge",
            dexopts = [
                "--minimal-main-dex",
                "--set-max-idx-number=200",
                "--no-locals",
            ],
        )
        """);
  }

  /** Returns the arguments the DexMerger template passes after the fixed ones. */
  private List<String> dexMergerDexopts() throws Exception {
    ConfiguredTarget target = getConfiguredTarget("//foo:merge");
    Artifact dex = getFilesToBuild(target).getSingleton();
    SpawnActionTemplate template = (SpawnActionTemplate) getGeneratingActionAnalysisMetadata(dex);
    List<String> args =
        template
            .generateActionsForInputArtifacts(
                ImmutableList.of(
                    TreeFileArtifact.createTreeOutput(template.getPrimaryInput(), "shard1.zip")),
                ActionsTestUtil.NULL_TEMPLATE_EXPANSION_ARTIFACT_OWNER,
                NullEventHandler.INSTANCE)
            .get(0)
            .getArguments();
    return args.subList(args.indexOf("--multidex=given_shard") + 1, args.size());
  }

  @Test
  public void createDexMergerActions_withAndroidFragment_filtersDexopts() throws Exception {
    assertThat(dexMergerDexopts()).containsExactly("--set-max-idx-number=200");
  }

  @Test
  public void createDexMergerActions_withoutAndroidFragment_passesDexoptsThrough()
      throws Exception {
    useConfiguration("--incompatible_remove_ctx_android_fragment");

    assertThat(dexMergerDexopts())
        .containsExactly("--minimal-main-dex", "--set-max-idx-number=200", "--no-locals")
        .inOrder();
  }
}
