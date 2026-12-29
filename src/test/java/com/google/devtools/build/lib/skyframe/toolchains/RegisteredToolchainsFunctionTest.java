// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.toolchains;

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.common.collect.MoreCollectors.onlyElement;
import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.bazel.bzlmod.BzlmodTestUtil.createModuleKey;
import static com.google.devtools.build.skyframe.EvaluationResultSubjectFactory.assertThatEvaluationResult;

import com.google.common.collect.ImmutableList;
import com.google.common.testing.EqualsTester;
import com.google.devtools.build.lib.analysis.config.BuildOptions;
import com.google.devtools.build.lib.analysis.config.CommonOptions;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.analysis.platform.ConstraintSettingInfo;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.analysis.platform.ToolchainTypeInfo;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.rules.platform.ToolchainTestCase;
import com.google.devtools.build.lib.skyframe.config.BuildConfigurationKey;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.util.stream.Collectors;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link RegisteredToolchainsFunction} and {@link RegisteredToolchainsValue}. */
@RunWith(TestParameterInjector.class)
public class RegisteredToolchainsFunctionTest extends ToolchainTestCase {

  @Test
  public void testRegisteredToolchains() throws Exception {
    // Request the toolchains.
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThatEvaluationResult(result).hasEntryThat(toolchainsKey).isNotNull();

    RegisteredToolchainsValue value = result.get(toolchainsKey);

    // Check that the number of toolchains created for this test is correct.
    assertThat(
            value.registeredToolchains().stream()
                .filter(toolchain -> toolchain.toolchainType().equals(testToolchainTypeInfo))
                .collect(Collectors.toList()))
        .hasSize(2);

    assertThat(
            value.registeredToolchains().stream()
                .anyMatch(
                    toolchain ->
                        toolchain.toolchainType().equals(testToolchainTypeInfo)
                            && toolchain.execConstraints().get(setting).equals(linuxConstraint)
                            && toolchain.targetConstraints().get(setting).equals(macConstraint)
                            && toolchain
                                .resolvedToolchainLabel()
                                .equals(
                                    Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"))))
        .isTrue();

    assertThat(
            value.registeredToolchains().stream()
                .anyMatch(
                    toolchain ->
                        toolchain.toolchainType().equals(testToolchainTypeInfo)
                            && toolchain.execConstraints().get(setting).equals(macConstraint)
                            && toolchain.targetConstraints().get(setting).equals(linuxConstraint)
                            && toolchain
                                .resolvedToolchainLabel()
                                .equals(
                                    Label.parseCanonicalUnchecked("//toolchain:toolchain_2_impl"))))
        .isTrue();
  }

  @Test
  public void testRegisteredToolchains_flagOverride() throws Exception {

    // Add an extra toolchain.
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        toolchain(
            name = "extra_toolchain",
            exec_compatible_with = ["//constraints:linux"],
            target_compatible_with = ["//constraints:linux"],
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """);

    rewriteModuleDotBazel(
        """
        register_toolchains('//toolchain:toolchain_1')
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the target registered with the extra_toolchains flag is first in the list.
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"),
            Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_flagOverride_multiple() throws Exception {

    // Add an extra toolchain.
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        toolchain(
            name = "extra_toolchain_1",
            exec_compatible_with = ["//constraints:linux"],
            target_compatible_with = ["//constraints:linux"],
            toolchain = ":extra_toolchain_impl_1",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl_1",
            data = "extra",
        )

        toolchain(
            name = "extra_toolchain_2",
            exec_compatible_with = ["//constraints:mac"],
            target_compatible_with = ["//constraints:linux"],
            toolchain = ":extra_toolchain_impl_2",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl_2",
            data = "extra2",
        )
        """);

    useConfiguration(
        "--extra_toolchains=//extra:extra_toolchain_1",
        "--extra_toolchains=//extra:extra_toolchain_2");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the target registered with the extra_toolchains flag is first in the list.
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl_2"),
            Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl_1"),
            Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_notToolchain() throws Exception {
    rewriteModuleDotBazel(
        """
        register_toolchains("//error:not_a_toolchain")
        """);
    scratch.file("error/BUILD", "filegroup(name = 'not_a_toolchain')");

    // Request the toolchains.
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result)
        .hasErrorEntryForKeyThat(toolchainsKey)
        .hasExceptionThat()
        .hasMessageThat()
        .contains(
            "invalid registered toolchain '//error:not_a_toolchain':\n"
                + "  target does not provide the DeclaredToolchainInfo provider");
  }

  // Test confirming that targets with the kind `toolchain rule` will be properly rejected if they
  // don't provide the DeclaredToolchainInfo provider.
  @Test
  public void testRegisteredToolchains_fakeToolchain() throws Exception {
    rewriteModuleDotBazel(
        """
        register_toolchains("//error:not_a_toolchain")
        """);
    scratch.file(
        "error/fake_toolchain.bzl",
        """
        def _fake_impl(ctx):
          pass

        toolchain = rule(implementation = _fake_impl)
        """);
    scratch.file(
        "error/BUILD",
        """
        load(':fake_toolchain.bzl', fake_toolchain='toolchain')
        fake_toolchain(name = 'not_a_toolchain')
        """);

    // Request the toolchains.
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result)
        .hasErrorEntryForKeyThat(toolchainsKey)
        .hasExceptionThat()
        .hasMessageThat()
        .contains(
            "invalid registered toolchain '//error:not_a_toolchain':\n"
                + "  target does not provide the DeclaredToolchainInfo provider");
  }

  // Test exercising an edge case in the current RegisteredToolchainsFunction logic: if a target
  // has the kind `toolchain rule`, it must provide the DeclaredToolchainInfo provider, or the
  // RegisteredToolchainsFunction will fail.
  @Test
  public void testRegisteredToolchains_wildcard_fakeToolchain() throws Exception {
    rewriteModuleDotBazel(
        """
        register_toolchains("//error:all")
        """);
    scratch.file(
        "error/fake_toolchain.bzl",
        """
        def _fake_impl(ctx):
          pass

        toolchain = rule(implementation = _fake_impl)
        """);
    scratch.file(
        "error/BUILD",
        """
        load(':fake_toolchain.bzl', fake_toolchain='toolchain')
        fake_toolchain(name = 'not_a_toolchain')
        """);

    // Request the toolchains.
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result)
        .hasErrorEntryForKeyThat(toolchainsKey)
        .hasExceptionThat()
        .hasMessageThat()
        .contains(
            "invalid registered toolchain '//error:not_a_toolchain':\n"
                + "  target does not provide the DeclaredToolchainInfo provider");
  }

  @Test
  public void testRegisteredToolchains_targetPattern_workspace() throws Exception {
    scratch.appendFile("extra/BUILD", "filegroup(name = 'not_a_platform')");
    addToolchain(
        "extra",
        "extra_toolchain1",
        ImmutableList.of("//constraints:linux"),
        ImmutableList.of("//constraints:linux"),
        "foo");
    addToolchain(
        "extra",
        "extra_toolchain2",
        ImmutableList.of("//constraints:linux"),
        ImmutableList.of("//constraints:mac"),
        "bar");
    addToolchain(
        "extra/more",
        "more_toolchain",
        ImmutableList.of("//constraints:mac"),
        ImmutableList.of("//constraints:linux"),
        "baz");
    rewriteModuleDotBazel(
        """
        register_toolchains("//extra/...")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey), PackageIdentifier.createInMainRepo("extra"))
        .containsExactly(
            Label.parseCanonicalUnchecked("//extra:extra_toolchain1_impl"),
            Label.parseCanonicalUnchecked("//extra:extra_toolchain2_impl"),
            Label.parseCanonicalUnchecked("//extra/more:more_toolchain_impl"));
  }

  @Test
  public void testRegisteredToolchains_targetPattern_flagOverride() throws Exception {
    scratch.appendFile("extra/BUILD", "filegroup(name = 'not_a_platform')");
    addToolchain(
        "extra",
        "extra_toolchain1",
        ImmutableList.of("//constraints:linux"),
        ImmutableList.of("//constraints:linux"),
        "foo");
    addToolchain(
        "extra",
        "extra_toolchain2",
        ImmutableList.of("//constraints:linux"),
        ImmutableList.of("//constraints:mac"),
        "bar");
    addToolchain(
        "extra/more",
        "more_toolchain",
        ImmutableList.of("//constraints:mac"),
        ImmutableList.of("//constraints:linux"),
        "baz");
    useConfiguration("--extra_toolchains=//extra/...");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//extra:extra_toolchain1_impl"),
            Label.parseCanonicalUnchecked("//extra:extra_toolchain2_impl"),
            Label.parseCanonicalUnchecked("//extra/more:more_toolchain_impl"));
  }

  private void addSimpleToolchain(String packageName, String toolchainName) throws Exception {
    addToolchain(packageName, toolchainName, ImmutableList.of(), ImmutableList.of(), "foo");
  }

  @Test
  public void testRegisteredToolchains_targetPattern_order() throws Exception {
    addSimpleToolchain("extra", "bbb");
    addSimpleToolchain("extra", "ccc");
    addSimpleToolchain("extra", "aaa");
    addSimpleToolchain("extra/yyy", "bbb");
    addSimpleToolchain("extra/yyy", "ccc");
    addSimpleToolchain("extra/yyy", "aaa");
    addSimpleToolchain("extra/xxx", "bbb");
    addSimpleToolchain("extra/xxx", "ccc");
    addSimpleToolchain("extra/xxx", "aaa");
    addSimpleToolchain("extra/zzz", "bbb");
    addSimpleToolchain("extra/zzz", "ccc");
    addSimpleToolchain("extra/zzz", "aaa");
    addSimpleToolchain("extra/yyy/yyy", "bbb");
    addSimpleToolchain("extra/yyy/yyy", "ccc");
    addSimpleToolchain("extra/yyy/yyy", "aaa");
    addSimpleToolchain("extra/yyy/xxx", "bbb");
    addSimpleToolchain("extra/yyy/xxx", "ccc");
    addSimpleToolchain("extra/yyy/xxx", "aaa");
    addSimpleToolchain("extra/yyy/zzz", "bbb");
    addSimpleToolchain("extra/yyy/zzz", "ccc");
    addSimpleToolchain("extra/yyy/zzz", "aaa");
    addSimpleToolchain("extra/xxx/yyy", "bbb");
    addSimpleToolchain("extra/xxx/yyy", "ccc");
    addSimpleToolchain("extra/xxx/yyy", "aaa");
    addSimpleToolchain("extra/xxx/xxx", "bbb");
    addSimpleToolchain("extra/xxx/xxx", "ccc");
    addSimpleToolchain("extra/xxx/xxx", "aaa");
    addSimpleToolchain("extra/xxx/zzz", "bbb");
    addSimpleToolchain("extra/xxx/zzz", "ccc");
    addSimpleToolchain("extra/xxx/zzz", "aaa");
    rewriteModuleDotBazel(
        """
        register_toolchains("//extra/...")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey), PackageIdentifier.createInMainRepo("extra"))
        .containsExactly(
            Label.parseCanonicalUnchecked("//extra/xxx/xxx:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/xxx:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/xxx:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/yyy:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/yyy:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/yyy:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/zzz:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/zzz:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx/zzz:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/xxx:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/xxx:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/xxx:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/xxx:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/yyy:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/yyy:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/yyy:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/zzz:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/zzz:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy/zzz:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/yyy:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra/zzz:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra/zzz:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra/zzz:ccc_impl"),
            Label.parseCanonicalUnchecked("//extra:aaa_impl"),
            Label.parseCanonicalUnchecked("//extra:bbb_impl"),
            Label.parseCanonicalUnchecked("//extra:ccc_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_reload() throws Exception {
    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_1")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .contains(Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"));

    // Re-write the MODULE.bazel.
    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_2")
        """);

    toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    result = requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .contains(Label.parseCanonicalUnchecked("//toolchain:toolchain_2_impl"));
  }

  @Test
  public void testRegisteredToolchains_reload_changedOrder() throws Exception {
    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_1", "//toolchain:toolchain_2")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"),
            Label.parseCanonicalUnchecked("//toolchain:toolchain_2_impl"))
        .inOrder();

    // Re-write the MODULE.bazel with the same toolchains in a different order. Keep the
    // configurations so that the toolchains aren't analyzed again.
    scratch.overwriteFile(
        "MODULE.bazel",
        """
        register_toolchains("//toolchain:toolchain_2", "//toolchain:toolchain_1")
        """);
    invalidatePackages(/* alsoConfigs= */ false);

    result = requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            Label.parseCanonicalUnchecked("//toolchain:toolchain_2_impl"),
            Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_bzlmod() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        "register_toolchains('//:tool')",
        "register_toolchains('//:dev_tool',dev_dependency=True)",
        "bazel_dep(name='bbb',version='1.0')",
        "bazel_dep(name='ccc',version='1.1')",
        "bazel_dep(name='toolchain_def',version='1.0')");
    registry
        .addModule(
            createModuleKey("bbb", "1.0"),
            "module(name='bbb',version='1.0')",
            "register_toolchains('//:tool')",
            "register_toolchains('//:dev_tool',dev_dependency=True)",
            "bazel_dep(name='ddd',version='1.0')",
            "bazel_dep(name='toolchain_def',version='1.0')")
        .addModule(
            createModuleKey("ccc", "1.1"),
            "module(name='ccc',version='1.1')",
            "register_toolchains('//:tool')",
            "register_toolchains('//:dev_tool',dev_dependency=True)",
            "bazel_dep(name='ddd',version='1.1')",
            "bazel_dep(name='toolchain_def',version='1.0')")
        // ddd@1.0 is not selected
        .addModule(
            createModuleKey("ddd", "1.0"),
            "module(name='ddd',version='1.0')",
            "register_toolchains('//:tool')",
            "register_toolchains('//:dev_tool',dev_dependency=True)",
            "bazel_dep(name='toolchain_def',version='1.0')")
        .addModule(
            createModuleKey("ddd", "1.1"),
            "module(name='ddd',version='1.1')",
            "register_toolchains('@eee//:tool', '//:tool')",
            "register_toolchains('@eee//:dev_tool',dev_dependency=True)",
            "bazel_dep(name='eee',version='1.0')",
            "bazel_dep(name='toolchain_def',version='1.0')")
        .addModule(
            createModuleKey("eee", "1.0"),
            "module(name='eee',version='1.0')",
            "bazel_dep(name='toolchain_def',version='1.0')")
        .addModule(
            createModuleKey("toolchain_def", "1.0"), "module(name='toolchain_def',version='1.0')");

    // Everyone depends on toolchain_def@1.0 for the declare_toolchain macro.
    Path toolchainDefDir = moduleRoot.getRelative("toolchain_def+1.0");
    scratch.file(toolchainDefDir.getRelative("REPO.bazel").getPathString());
    scratch.file(
        toolchainDefDir.getRelative("BUILD").getPathString(),
        "toolchain_type(name = 'test_toolchain')");
    scratch.file(
        toolchainDefDir.getRelative("toolchain_def.bzl").getPathString(),
        "def _impl(ctx):",
        "    toolchain = platform_common.ToolchainInfo(data = ctx.attr.data)",
        "    return [toolchain]",
        "test_toolchain = rule(implementation = _impl, attrs = {'data': attr.string()})",
        "def declare_toolchain(name):",
        "    native.toolchain(",
        "        name = name,",
        "        toolchain_type = Label('//:test_toolchain'),",
        "        toolchain = ':' + name + '_impl')",
        "    test_toolchain(",
        "        name = name + '_impl',",
        "        data = 'stuff')");

    // Now create the toolchains for each module.
    for (String repo : ImmutableList.of("bbb+1.0", "ccc+1.1", "ddd+1.0", "ddd+1.1", "eee+1.0")) {
      scratch.file(moduleRoot.getRelative(repo).getRelative("REPO.bazel").getPathString());
      scratch.file(
          moduleRoot.getRelative(repo).getRelative("BUILD").getPathString(),
          "load('@toolchain_def//:toolchain_def.bzl', 'declare_toolchain')",
          "declare_toolchain(name='tool')",
          "declare_toolchain(name='dev_tool')");
    }
    scratch.overwriteFile(
        "BUILD",
        "load('@toolchain_def//:toolchain_def.bzl', 'declare_toolchain')",
        "declare_toolchain(name='dev_tool')",
        "declare_toolchain(name='tool')");
    invalidatePackages();

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    if (result.hasError()) {
      throw result.getError().getException();
    }
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the toolchains registered with bzlmod come in the BFS order
    assertToolchainLabels(result.get(toolchainsKey))
        .containsAtLeast(
            // Root module toolchains
            Label.parseCanonical("//:tool_impl"),
            Label.parseCanonical("//:dev_tool_impl"),
            // Other modules' toolchains
            Label.parseCanonical("@@bbb+//:tool_impl"),
            Label.parseCanonical("@@ccc+//:tool_impl"),
            Label.parseCanonical("@@eee+//:tool_impl"),
            Label.parseCanonical("@@ddd+//:tool_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_bzlmod_typeOwner() throws Exception {
    scratch.overwriteFile(
        "MODULE.bazel",
        """
        register_toolchains("//:bbb_tool")
        bazel_dep(name = "aaa", version = "1.0")
        bazel_dep(name = "bbb", version = "1.0")
        bazel_dep(name = "ccc", version = "1.0")
        """);
    registry
        .addModule(
            createModuleKey("aaa", "1.0"),
            """
            module(name = "aaa", version = "1.0")
            register_toolchains("//:bbb_tool")
            bazel_dep(name = "bbb", version = "1.0")
            """)
        .addModule(
            createModuleKey("bbb", "1.0"),
            """
            module(name = "bbb", version = "1.0")
            register_toolchains("//:bbb_tool")
            """)
        .addModule(
            createModuleKey("ccc", "1.0"),
            """
            module(name = "ccc", version = "1.0")
            register_toolchains("//does/not/exist:all")
            """);
    for (String repo : ImmutableList.of("aaa+1.0", "bbb+1.0", "ccc+1.0")) {
      scratch.file(moduleRoot.getRelative(repo).getRelative("REPO.bazel").getPathString());
    }
    scratch.file(
        moduleRoot.getRelative("bbb+1.0").getRelative("BUILD").getPathString(),
        """
        toolchain_type(name = "type", visibility = ["//visibility:public"])

        toolchain(name = "bbb_tool", toolchain = ":bbb_tool_impl", toolchain_type = ":type")
        """);
    scratch.file(
        moduleRoot.getRelative("aaa+1.0").getRelative("BUILD").getPathString(),
        """
        toolchain(name = "bbb_tool", toolchain = ":bbb_tool_impl", toolchain_type = "@bbb//:type")
        """);
    scratch.overwriteFile(
        "BUILD",
        """
        toolchain(name = "bbb_tool", toolchain = ":bbb_tool_impl", toolchain_type = "@bbb//:type")
        """);
    invalidatePackages();

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, createModuleKey("bbb", "1.0"));
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // The registrations of aaa and ccc aren't loaded.
    assertToolchainLabels(result.get(toolchainsKey))
        .containsExactly(
            Label.parseCanonical("//:bbb_tool_impl"),
            Label.parseCanonical("@@bbb+//:bbb_tool_impl"))
        .inOrder();
  }

  @Test
  public void testRegisteredToolchains_targetSetting() throws Exception {
    // Add an extra toolchain with a target_setting
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        config_setting(
            name = "optimized",
            values = {
               "compilation_mode": "opt",
            },
        )

        toolchain(
            name = "extra_toolchain",
            exec_compatible_with = ["//constraints:linux"],
            target_compatible_with = ["//constraints:linux"],
            target_settings = [
                ":optimized",
            ],
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """);

    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_1", "//extra:extra_toolchain")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the target registered with the extra_toolchains flag is not present, because of
    // the configuration.
    RegisteredToolchainsValue registeredToolchainsValue = result.get(toolchainsKey);
    assertToolchainLabels(registeredToolchainsValue)
        .contains(Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"));
    assertToolchainLabels(registeredToolchainsValue)
        .doesNotContain(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertThat(registeredToolchainsValue.rejectedToolchains()).isNull();
  }

  @Test
  public void testRegisteredToolchains_targetSetting_debug() throws Exception {
    // Add an extra toolchain with a target_setting
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        config_setting(
            name = "optimized",
            values = {
               "compilation_mode": "opt",
            },
        )

        toolchain(
            name = "extra_toolchain",
            exec_compatible_with = ["//constraints:linux"],
            target_compatible_with = ["//constraints:linux"],
            target_settings = [
                ":optimized",
            ],
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """);

    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_1", "//extra:extra_toolchain")
        """);

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ true, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the message about the unmatched config_setting is present.
    RegisteredToolchainsValue registeredToolchainsValue = result.get(toolchainsKey);
    assertThat(registeredToolchainsValue.rejectedToolchains()).isNotNull();
    assertThat(registeredToolchainsValue.rejectedToolchains())
        .containsCell(
            testToolchainTypeLabel,
            Label.parseCanonicalUnchecked("//extra:extra_toolchain"),
            "mismatching target_settings: optimized");
  }

  @Test
  public void testRegisteredToolchains_changedConstraintSettingDefault() throws Exception {
    writeConstraintSettingWithDefault("a");
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        toolchain(
            name = "extra_toolchain",
            target_compatible_with = ["//defaults:a"],
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThat(getTargetConstraintSettingDefault(result.get(toolchainsKey)))
        .isEqualTo(Label.parseCanonicalUnchecked("//defaults:a"));

    // Keep the configurations so that only the targets in the changed package are analyzed again.
    writeConstraintSettingWithDefault("b");
    invalidatePackages(/* alsoConfigs= */ false);

    result = requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThat(getTargetConstraintSettingDefault(result.get(toolchainsKey)))
        .isEqualTo(Label.parseCanonicalUnchecked("//defaults:b"));
  }

  private void writeConstraintSettingWithDefault(String defaultValue) throws Exception {
    scratch.overwriteFile(
        "defaults/BUILD",
        """
        package(default_visibility = ["//visibility:public"])

        constraint_setting(
            name = "setting",
            default_constraint_value = ":%s",
        )

        constraint_value(
            name = "a",
            constraint_setting = ":setting",
        )

        constraint_value(
            name = "b",
            constraint_setting = ":setting",
        )
        """
            .formatted(defaultValue));
  }

  private static Label getTargetConstraintSettingDefault(RegisteredToolchainsValue toolchains) {
    return getOnlyElement(getExtraToolchain(toolchains).targetConstraints().constraintSettings())
        .defaultConstraintValue()
        .label();
  }

  @Test
  public void testRegisteredToolchains_changedUseTargetPlatformConstraints() throws Exception {
    writeExtraToolchainUsingTargetPlatformConstraints(true);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThat(getExtraToolchain(result.get(toolchainsKey)).hasTargetToExecConstraints()).isTrue();

    // Keep the configurations so that only the targets in the changed package are analyzed again.
    writeExtraToolchainUsingTargetPlatformConstraints(false);
    invalidatePackages(/* alsoConfigs= */ false);

    result = requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThat(getExtraToolchain(result.get(toolchainsKey)).hasTargetToExecConstraints()).isFalse();
  }

  private void writeExtraToolchainUsingTargetPlatformConstraints(boolean value) throws Exception {
    scratch.overwriteFile(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        toolchain(
            name = "extra_toolchain",
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
            use_target_platform_constraints = %s,
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """
            .formatted(value ? "True" : "False"));
  }

  private static DeclaredToolchainInfo getExtraToolchain(RegisteredToolchainsValue toolchains) {
    return toolchains.registeredToolchains().stream()
        .filter(
            info ->
                info.targetLabel().equals(Label.parseCanonicalUnchecked("//extra:extra_toolchain")))
        .collect(onlyElement());
  }

  @Test
  public void testRegisteredToolchains_targetSetting_featureFlag() throws Exception {
    // Add an extra toolchain with a target_setting
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        config_setting(
            name = "flagged",
            flag_values = {":flag": "default"},
            transitive_configs = [":flag"],
        )

        config_feature_flag(
            name = "flag",
            allowed_values = [
                "default",
                "left",
                "right",
            ],
            default_value = "default",
        )

        toolchain(
            name = "extra_toolchain",
            exec_compatible_with = ["//constraints:linux"],
            target_compatible_with = ["//constraints:linux"],
            target_settings = [
                ":flagged",
            ],
            toolchain = ":extra_toolchain_impl",
            toolchain_type = "//toolchain:test_toolchain",
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """);

    rewriteModuleDotBazel(
        """
        register_toolchains("//toolchain:toolchain_1", "//extra:extra_toolchain")
        """);

    // Target settings are evaluated in the target configuration, just like select() conditions,
    // so they aren't affected by the trimming of feature flags on dependency edges.
    useConfiguration("--enforce_transitive_configs_for_config_feature_flag");
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(toolchainsKey))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
  }

  @Test
  public void testRegisteredToolchainsValue_equalsAndHashCode() throws Exception {
    DeclaredToolchainInfo toolchain1 =
        DeclaredToolchainInfo.builder()
            .toolchainType(
                ToolchainTypeInfo.create(Label.parseCanonicalUnchecked("//test:toolchain")))
            .addExecConstraints(ImmutableList.of())
            .addTargetConstraints(ImmutableList.of())
            .resolvedToolchainLabel(Label.parseCanonicalUnchecked("//test/toolchain_impl_1"))
            .targetLabel(Label.parseCanonicalUnchecked("//test/toolchain_1"))
            .build();
    DeclaredToolchainInfo toolchain2 =
        DeclaredToolchainInfo.builder()
            .toolchainType(
                ToolchainTypeInfo.create(Label.parseCanonicalUnchecked("//test:toolchain")))
            .addExecConstraints(ImmutableList.of())
            .addTargetConstraints(ImmutableList.of())
            .resolvedToolchainLabel(Label.parseCanonicalUnchecked("//test/toolchain_impl_2"))
            .targetLabel(Label.parseCanonicalUnchecked("//test/toolchain_2"))
            .build();

    new EqualsTester()
        .addEqualityGroup(
            RegisteredToolchainsValue.create(
                ImmutableList.of(toolchain1, toolchain2), /* rejectedToolchains= */ null),
            RegisteredToolchainsValue.create(
                ImmutableList.of(toolchain1, toolchain2), /* rejectedToolchains= */ null))
        .addEqualityGroup(
            RegisteredToolchainsValue.create(
                ImmutableList.of(toolchain1), /* rejectedToolchains= */ null))
        .addEqualityGroup(
            RegisteredToolchainsValue.create(
                ImmutableList.of(toolchain2), /* rejectedToolchains= */ null))
        .addEqualityGroup(
            RegisteredToolchainsValue.create(
                ImmutableList.of(toolchain2, toolchain1), /* rejectedToolchains= */ null))
        .testEquals();
  }

  @Test
  public void testRegisteredToolchains_wildcard_nonRuleTargets() throws Exception {
    // Add a toolchain and a non-rule target in the root package.
    scratch.file(
        "BUILD",
        """
        load('//toolchain:toolchain_def.bzl', 'test_toolchain')

        exports_files(['some_file'])

        toolchain(
            name = 'root_toolchain',
            exec_compatible_with = ['//constraints:linux'],
            target_compatible_with = ['//constraints:linux'],
            toolchain = ':root_toolchain_impl',
            toolchain_type = '//toolchain:test_toolchain',
        )

        test_toolchain(
            name = 'root_toolchain_impl',
            data = 'root',
        )
        """);

    useConfiguration("--extra_toolchains=//:*");

    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the toolchain was registered and the filegroup was filtered out.
    assertToolchainLabels(result.get(toolchainsKey))
        .contains(Label.parseCanonicalUnchecked("//:root_toolchain_impl"));
  }

  private BuildConfigurationKey noConfigKey() {
    return BuildConfigurationKey.create(CommonOptions.noConfigOptions(targetConfig.getOptions()));
  }

  private void writeOptimizedToolchain(String extraAttrs) throws Exception {
    scratch.file(
        "extra/BUILD",
        """
        load("//toolchain:toolchain_def.bzl", "test_toolchain")

        config_setting(
            name = "optimized",
            values = {"compilation_mode": "opt"},
        )

        alias(
            name = "type_alias",
            actual = "//toolchain:test_toolchain",
        )

        alias(
            name = "type_alias_chain",
            actual = ":type_alias",
        )

        alias(
            name = "linux_alias",
            actual = "//constraints:linux",
        )

        alias(
            name = "configurable_alias",
            actual = select({
                ":optimized": ":type_alias",
                "//conditions:default": ":other_type",
            }),
        )

        alias(
            name = "configurable_alias_chain",
            actual = ":configurable_alias",
        )

        alias(
            name = "restricted_alias",
            actual = ":type_alias",
            target_compatible_with = [":optimized"],
        )

        alias(
            name = "cyclic_alias",
            actual = ":cyclic_alias_chain",
        )

        alias(
            name = "cyclic_alias_chain",
            actual = ":cyclic_alias",
        )

        alias(
            name = "missing_package_alias",
            actual = "//does_not_exist:value",
        )

        toolchain_type(name = "other_type")

        config_setting(
            name = "debug",
            values = {"compilation_mode": "dbg"},
        )

        config_setting(
            name = "stripped",
            values = {"strip": "always"},
        )

        config_setting(
            name = "invalid",
            values = {"not_an_option": "value"},
        )

        # Resolves to a different config_setting depending on the configuration.
        alias(
            name = "optimized_or_stripped",
            actual = select({
                ":debug": ":stripped",
                "//conditions:default": ":optimized",
            }),
        )

        filegroup(name = "not_a_setting")

        toolchain(
            name = "extra_toolchain",
            toolchain = ":extra_toolchain_impl",
            %s
        )

        test_toolchain(
            name = "extra_toolchain_impl",
            data = "extra",
        )
        """
            .formatted(extraAttrs));
  }

  private RegisteredToolchainsValue requestToolchains(String... flags) throws Exception {
    useConfiguration(
        ImmutableList.<String>builder()
            .add("--extra_toolchains=//extra:extra_toolchain")
            .add(flags)
            .build()
            .toArray(String[]::new));
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ true, /* restrictToModule= */ null);
    var result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    return result.get(key);
  }

  @Test
  public void targetSettings_toolchainAnalyzedWithoutConfiguration() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":optimized"],
        """);

    assertToolchainLabels(requestToolchains("-c", "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    var fastbuild = requestToolchains("-c", "fastbuild");
    assertToolchainLabels(fastbuild)
        .doesNotContain(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertThat(fastbuild.rejectedToolchains())
        .containsCell(
            testToolchainTypeLabel,
            Label.parseCanonicalUnchecked("//extra:extra_toolchain"),
            "mismatching target_settings: optimized");

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).containsExactly(noConfigKey());
    assertThat(getKnownConfigurations("//extra:optimized")).doesNotContain(noConfigKey());
  }

  @Test
  public void toolchainAnalyzedWithoutConfiguration_inheritsCheckVisibility() throws Exception {
    scratch.file(
        "private/BUILD",
        """
        constraint_setting(name = "setting")

        constraint_value(
            name = "value",
            constraint_setting = ":setting",
            visibility = ["//visibility:private"],
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_compatible_with = ["//private:value"],
        """);

    assertToolchainLabels(requestToolchains("--nocheck_visibility"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).containsExactly(noConfigKey());
  }

  @Test
  public void toolchainAnalyzedWithoutConfiguration_changedConstraintSettingDefault()
      throws Exception {
    scratch.file(
        "defaults/BUILD",
        """
        package(default_visibility = ["//visibility:public"])

        constraint_setting(
            name = "setting",
            default_constraint_value = ":a",
        )

        constraint_value(
            name = "a",
            constraint_setting = ":setting",
        )

        constraint_value(
            name = "b",
            constraint_setting = ":setting",
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_compatible_with = ["//defaults:a"],
        """);

    assertThat(getTargetConstraintSettingDefault(requestToolchains("-c", "fastbuild")))
        .isEqualTo(Label.parseCanonicalUnchecked("//defaults:a"));

    // Constraint settings are compared by label only, but a different configuration still has to
    // observe the changed default. Keep the existing configurations so that only the targets in
    // the changed package are analyzed again.
    scratch.overwriteFile(
        "defaults/BUILD",
        """
        package(default_visibility = ["//visibility:public"])

        constraint_setting(
            name = "setting",
            default_constraint_value = ":b",
        )

        constraint_value(
            name = "a",
            constraint_setting = ":setting",
        )

        constraint_value(
            name = "b",
            constraint_setting = ":setting",
        )
        """);
    invalidatePackages(/* alsoConfigs= */ false);

    BuildOptions otherOptions = targetConfig.getOptions().clone();
    otherOptions.get(CoreOptions.class).setStampBinaries(true);
    SkyKey otherKey =
        RegisteredToolchainsValue.key(
            BuildConfigurationKey.create(otherOptions),
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(otherKey);
    assertThatEvaluationResult(result).hasNoError();
    assertThat(getTargetConstraintSettingDefault(result.get(otherKey)))
        .isEqualTo(Label.parseCanonicalUnchecked("//defaults:b"));
  }

  @Test
  public void targetSettings_select_toolchainAnalyzedPerConfiguration() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = select({
            ":optimized": [":optimized"],
            "//conditions:default": [],
        }),
        """);

    assertToolchainLabels(requestToolchains("-c", "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertToolchainLabels(requestToolchains("-c", "fastbuild"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).doesNotContain(noConfigKey());
    assertThat(getKnownConfigurations("//extra:extra_toolchain")).hasSize(2);
  }

  @Test
  public void aliasedDeps_toolchainAnalyzedWithoutConfiguration() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = ":type_alias_chain",
        exec_compatible_with = [":linux_alias"],
        target_compatible_with = [":linux_alias"],
        """);

    for (String mode : ImmutableList.of("opt", "fastbuild")) {
      DeclaredToolchainInfo toolchain = getExtraToolchain(requestToolchains("-c", mode));
      assertThat(toolchain.toolchainType().typeLabel()).isEqualTo(testToolchainTypeLabel);
      ConstraintSettingInfo setting =
          getOnlyElement(toolchain.targetConstraints().constraintSettings());
      assertThat(toolchain.targetConstraints().get(setting).label())
          .isEqualTo(Label.parseCanonicalUnchecked("//constraints:linux"));
      assertThat(toolchain.execConstraints()).isEqualTo(toolchain.targetConstraints());
    }

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).containsExactly(noConfigKey());
    assertThat(getKnownConfigurations("//extra:type_alias")).containsExactly(noConfigKey());
    assertThat(getKnownConfigurations("//extra:linux_alias")).containsExactly(noConfigKey());
  }

  @Test
  public void configurableAlias_toolchainAnalyzedPerConfiguration(
      @TestParameter({"configurable_alias", "configurable_alias_chain", "restricted_alias"})
          String type)
      throws Exception {
    writeOptimizedToolchain("toolchain_type = ':%s',".formatted(type));

    assertToolchainLabels(requestToolchains("-c", "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).contains(targetConfigKey);
    assertThat(getKnownConfigurations("//extra:extra_toolchain")).doesNotContain(noConfigKey());
  }

  @Test
  public void cyclicAlias() throws Exception {
    writeOptimizedToolchain("toolchain_type = ':cyclic_alias',");
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasErrorEntryForKeyThat(key).hasCycleInfoThat().isNotEmpty();
  }

  @Test
  public void targetSettings_configurableAlias() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":optimized_or_stripped"],
        """);

    assertToolchainLabels(requestToolchains("-c", "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertToolchainLabels(requestToolchains("-c", "fastbuild"))
        .doesNotContain(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertToolchainLabels(requestToolchains("-c", "dbg", "--strip=always"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    assertToolchainLabels(requestToolchains("-c", "dbg", "--strip=never"))
        .doesNotContain(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));

    assertThat(getKnownConfigurations("//extra:extra_toolchain")).containsExactly(noConfigKey());
    assertThat(getKnownConfigurations("//extra:optimized_or_stripped"))
        .doesNotContain(noConfigKey());
  }

  @Test
  public void constraintInMissingPackage(
      @TestParameter({"//does_not_exist:value", ":missing_package_alias"}) String constraint)
      throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_compatible_with = ["%s"],
        """
            .formatted(constraint));
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key))
        .hasErrorEntryForKeyThat(key)
        .hasExceptionThat()
        .hasMessageThat()
        .containsMatch(
            "invalid registered toolchain '//extra:extra_toolchain':\\s+no such package"
                + " 'does_not_exist'");
  }

  @Test
  public void targetSettings_missingTarget() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":does_not_exist"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key))
        .hasErrorEntryForKeyThat(key)
        .hasExceptionThat()
        .hasMessageThat()
        .containsMatch(
            "invalid registered toolchain '//extra:extra_toolchain':\\s+no such target"
                + " '//extra:does_not_exist'");
  }

  @Test
  public void targetSettings_analysisFailure() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":invalid"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key))
        .hasErrorEntryForKeyThat(key)
        .hasExceptionThat()
        .hasMessageThat()
        .contains("invalid registered toolchain '//extra:extra_toolchain'");
    assertContainsEvent("unknown option: 'not_an_option'");
  }

  @Test
  public void targetSettings_allowedAnalysisFailure() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":invalid"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain", "--allow_analysis_failures");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key)).hasErrorEntryForKeyThat(key);
    assertContainsEvent(
        "in target_settings attribute of toolchain rule //extra:extra_toolchain: config_setting"
            + " rule '//extra:invalid' is misplaced here (expected config_setting)");
  }

  @Test
  public void targetSettings_notAConfigSetting() throws Exception {
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = [":not_a_setting"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key)).hasErrorEntryForKeyThat(key);
    assertContainsEvent(
        "in target_settings attribute of toolchain rule //extra:extra_toolchain: filegroup rule"
            + " '//extra:not_a_setting' is misplaced here (expected config_setting)");
  }

  @Test
  public void targetSettings_notVisible() throws Exception {
    scratch.file(
        "private/BUILD",
        """
        config_setting(
            name = "optimized",
            values = {"compilation_mode": "opt"},
            visibility = ["//visibility:private"],
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = ["//private:optimized"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key)).hasErrorEntryForKeyThat(key);
    assertContainsEvent(
        "Visibility error:\ntarget '//private:optimized' is not visible from\n"
            + "target '//extra:extra_toolchain'");
  }

  private void writeTransitivelyVisibleTargetSetting() throws Exception {
    scratch.file(
        "tv/BUILD",
        """
        package(transitive_visibility = ":allowed")

        package_group(
            name = "allowed",
            packages = [
                "//allowed/...",
                "//extra/...",
                "//tv/...",
            ],
        )

        config_setting(
            name = "optimized",
            values = {"compilation_mode": "opt"},
            visibility = ["//visibility:public"],
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = ["//tv:optimized"],
        visibility = ["//visibility:public"],
        """);
    scratch.file(
        "allowed/BUILD",
        """
        alias(
            name = "inner",
            actual = "//extra:extra_toolchain",
            visibility = ["//visibility:public"],
        )
        """);
    scratch.file(
        "registered/BUILD",
        """
        alias(
            name = "outer",
            actual = "//allowed:inner",
        )
        """);
  }

  @Test
  public void targetSettings_transitiveVisibility_allowedAlias() throws Exception {
    writeTransitivelyVisibleTargetSetting();

    assertToolchainLabels(
            requestToolchains(
                "--extra_toolchains=//allowed:inner",
                "--experimental_enforce_transitive_visibility",
                "-c",
                "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
  }

  @Test
  public void targetSettings_transitiveVisibility_disallowedAlias() throws Exception {
    writeTransitivelyVisibleTargetSetting();
    useConfiguration(
        "--extra_toolchains=//registered:outer", "--experimental_enforce_transitive_visibility");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key))
        .hasErrorEntryForKeyThat(key)
        .hasExceptionThat()
        .hasMessageThat()
        .containsMatch(
            "invalid registered toolchain '//registered:outer':\\s+invalid target_settings of"
                + " //extra:extra_toolchain");
    assertContainsEvent(
        "in actual attribute of alias rule //registered:outer: Transitive visibility error:"
            + " //allowed:inner is not transitively visible from //registered:outer");
  }

  @Test
  public void targetSettings_testonly() throws Exception {
    scratch.file(
        "testonly/BUILD",
        """
        config_setting(
            name = "optimized",
            testonly = True,
            values = {"compilation_mode": "opt"},
            visibility = ["//visibility:public"],
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = ["//testonly:optimized"],
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    reporter.removeHandler(failFastHandler);

    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey, /* debug= */ false, /* restrictToModule= */ null);
    assertThatEvaluationResult(requestToolchainsFromSkyframe(key)).hasErrorEntryForKeyThat(key);
    assertContainsEvent(
        "non-test target '//extra:extra_toolchain' depends on testonly target"
            + " '//testonly:optimized' and doesn't have testonly attribute set");
  }

  @Test
  public void targetSettings_deprecated() throws Exception {
    scratch.file(
        "deprecated/BUILD",
        """
        config_setting(
            name = "optimized",
            deprecation = "Use something else",
            values = {"compilation_mode": "opt"},
            visibility = ["//visibility:public"],
        )
        """);
    writeOptimizedToolchain(
        """
        toolchain_type = "//toolchain:test_toolchain",
        target_settings = ["//deprecated:optimized"],
        """);

    assertToolchainLabels(requestToolchains("-c", "opt"))
        .contains(Label.parseCanonicalUnchecked("//extra:extra_toolchain_impl"));
    Event event =
        assertContainsEvent(
            "target '//extra:extra_toolchain' depends on deprecated target"
                + " '//deprecated:optimized': Use something else");
    // --output_filter applies to the warning as if it came from the analysis of the toolchain.
    assertThat(event.getTag()).isEqualTo("//extra:extra_toolchain");
  }
}
