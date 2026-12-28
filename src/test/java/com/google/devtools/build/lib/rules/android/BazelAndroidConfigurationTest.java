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
import static com.google.devtools.build.lib.skyframe.BzlLoadValue.keyForBuild;

import com.google.devtools.build.lib.analysis.ConfiguredRuleClassProvider;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.packages.Provider;
import com.google.devtools.build.lib.packages.StarlarkProvider;
import com.google.devtools.build.lib.packages.StructImpl;
import com.google.devtools.build.lib.testutil.TestRuleClassProvider;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link BazelAndroidConfiguration}. */
@RunWith(JUnit4.class)
public final class BazelAndroidConfigurationTest extends BuildViewTestCase {

  private Provider.Key infoKey;

  @Override
  protected ConfiguredRuleClassProvider createRuleClassProvider() {
    ConfiguredRuleClassProvider.Builder builder = new ConfiguredRuleClassProvider.Builder();
    TestRuleClassProvider.addStandardRules(builder);
    builder.addConfigurationFragment(BazelAndroidConfiguration.class);
    return builder.build();
  }

  @Before
  public void setUpProbeRule() throws Exception {
    scratch.file(
        "test/defs.bzl",
        """
        Info = provider(fields = ["has_bazel_android", "merge_permissions"])

        def _impl(ctx):
            has_bazel_android = hasattr(ctx.fragments, "bazel_android")
            merge_permissions = (
                ctx.fragments.bazel_android.merge_android_manifest_permissions
                if has_bazel_android
                else False
            )
            return [Info(
                has_bazel_android = has_bazel_android,
                merge_permissions = merge_permissions,
            )]

        probe = rule(
            implementation = _impl,
            fragments = ["bazel_android"],
        )
        """);
    scratch.file(
        "test/BUILD",
        """
        load(":defs.bzl", "probe")

        probe(name = "target")
        """);
    infoKey =
        new StarlarkProvider.Key(keyForBuild(Label.parseCanonical("//test:defs.bzl")), "Info");
  }

  @Test
  public void bazelAndroidFragment_enabledWhenFlagFalse_exposesFragment() throws Exception {
    useConfiguration(
        "--incompatible_remove_ctx_android_fragment=false",
        "--merge_android_manifest_permissions=true");

    ConfiguredTarget target = getConfiguredTarget("//test:target");
    StructImpl info = (StructImpl) target.get(infoKey);

    assertThat(getConfiguration(target).hasFragment(BazelAndroidConfiguration.class)).isTrue();
    assertThat(info.getValue("has_bazel_android")).isEqualTo(true);
    assertThat(info.getValue("merge_permissions")).isEqualTo(true);
  }

  @Test
  public void bazelAndroidFragment_disabledWhenFlagTrue_omitsFragment() throws Exception {
    useConfiguration("--incompatible_remove_ctx_android_fragment=true");

    ConfiguredTarget target = getConfiguredTarget("//test:target");
    StructImpl info = (StructImpl) target.get(infoKey);

    assertThat(getConfiguration(target).hasFragment(BazelAndroidConfiguration.class)).isFalse();
    assertThat(info.getValue("has_bazel_android")).isEqualTo(false);
  }
}
