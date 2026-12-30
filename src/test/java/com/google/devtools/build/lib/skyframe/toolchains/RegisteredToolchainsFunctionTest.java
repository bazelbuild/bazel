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
import com.google.common.truth.ThrowableSubject;
import com.google.devtools.build.lib.analysis.platform.DeclaredToolchainInfo;
import com.google.devtools.build.lib.analysis.platform.ToolchainTypeInfo;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.rules.platform.ToolchainTestCase;
import com.google.devtools.build.lib.skyframe.util.SkyframeExecutorTestUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.skyframe.EvaluationResult;
import com.google.devtools.build.skyframe.SkyKey;
import java.util.stream.Collectors;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RegisteredToolchainsFunction} and {@link RegisteredToolchainsValue}. */
@RunWith(JUnit4.class)
public class RegisteredToolchainsFunctionTest extends ToolchainTestCase {

  @Test
  public void missingToolchainTypeReportsErrorWithKeepGoing() throws Exception {
    scratch.file("extra/BUILD", "toolchain(name = 'bad', toolchain = ':impl')");
    reporter.removeHandler(failFastHandler);
    useConfiguration("--extra_toolchains=//extra:bad");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);

    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsWithKeepGoing(key);

    assertThat(result.hasError()).isTrue();
    assertContainsEvent("missing value for mandatory attribute 'toolchain_type'");
  }

  private EvaluationResult<RegisteredToolchainsValue> requestToolchainsWithKeepGoing(SkyKey key)
      throws Exception {
    try {
      getSkyframeExecutor().getSkyframeBuildView().enableAnalysis(true);
      return SkyframeExecutorTestUtils.evaluate(
          getSkyframeExecutor(), key, /* keepGoing= */ true, reporter);
    } finally {
      getSkyframeExecutor().getSkyframeBuildView().enableAnalysis(false);
    }
  }

  @Test
  public void onlyRequestedTypeIsConfigured() throws Exception {
    scratch.file(
        "types/BUILD",
        "toolchain_type(name = 'other_type', visibility = ['//visibility:public'])");
    scratch.file(
        "extra/BUILD",
        """
        toolchain(
            name = "other_toolchain",
            toolchain_type = "//types:other_type",
            toolchain = ":other_impl",
        )
        """);
    useConfiguration("--extra_toolchains=//extra:other_toolchain");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key))
        .contains(Label.parseCanonicalUnchecked("//toolchain:toolchain_1_impl"));
    assertThat(getKnownConfigurations("//extra:other_toolchain")).isEmpty();

    SkyKey otherKey =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            Label.parseCanonicalUnchecked("//types:other_type"),
            /* debug= */ false,
            /* restrictToModule= */ null);
    result = requestToolchainsFromSkyframe(otherKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(otherKey))
        .containsExactly(Label.parseCanonicalUnchecked("//extra:other_impl"));
    assertThat(getKnownConfigurations("//extra:other_toolchain")).isNotEmpty();
  }

  @Test
  public void onlyRequestedTypeIsConfigured_typeAlias() throws Exception {
    scratch.file(
        "types/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        toolchain_type(name = "other_type")
        alias(name = "inner_alias", actual = ":other_type")
        """);
    scratch.file(
        "extra/BUILD",
        """
        alias(name = "outer_alias", actual = "//types:inner_alias")
        alias(name = "requested_alias", actual = "//toolchain:test_toolchain")
        toolchain(
            name = "other_toolchain",
            toolchain_type = ":outer_alias",
            toolchain = ":other_impl",
        )
        toolchain(
            name = "requested_toolchain",
            toolchain_type = ":requested_alias",
            toolchain = ":requested_impl",
        )
        """);
    useConfiguration("--extra_toolchains=//extra:other_toolchain,//extra:requested_toolchain");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key))
        .contains(Label.parseCanonicalUnchecked("//extra:requested_impl"));
    assertThat(getKnownConfigurations("//extra:other_toolchain")).isEmpty();

    SkyKey otherKey =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            Label.parseCanonicalUnchecked("//types:other_type"),
            /* debug= */ false,
            /* restrictToModule= */ null);
    result = requestToolchainsFromSkyframe(otherKey);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(otherKey))
        .containsExactly(Label.parseCanonicalUnchecked("//extra:other_impl"));
  }

  @Test
  public void typeAliasCycleReportsError() throws Exception {
    scratch.file(
        "extra/BUILD",
        """
        alias(name = "first", actual = ":second")
        alias(name = "second", actual = ":first")
        toolchain(
            name = "extra_toolchain",
            toolchain_type = ":first",
            toolchain = ":impl",
        )
        """);
    reporter.removeHandler(failFastHandler);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);

    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);

    assertThat(result.hasError()).isTrue();
    assertThat(result.getError(key).getCycleInfo()).isNotEmpty();
  }

  @Test
  public void typeAliasToMissingTargetReportsToolchain() throws Exception {
    scratch.file("types/BUILD");
    SkyKey key = keyWithTypeAliasTo("//types:missing");

    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);

    assertThatEvaluationResult(result)
        .hasErrorEntryForKeyThat(key)
        .hasExceptionThat()
        .hasMessageThat()
        .contains("invalid registered toolchain '//extra:extra_toolchain'");
    assertContainsEvent("no such target '//types:missing'");
    assertContainsEvent("referenced by '//extra:type_alias'");
  }

  @Test
  public void typeAliasToMissingPackageReportsToolchain() throws Exception {
    SkyKey key = keyWithTypeAliasTo("//missing:type");

    assertReportsMissingPackageOfToolchain(requestToolchainsFromSkyframe(key), key);
  }

  @Test
  public void typeAliasToMissingPackageReportsToolchainWithKeepGoing() throws Exception {
    SkyKey key = keyWithTypeAliasTo("//missing:type");

    assertReportsMissingPackageOfToolchain(requestToolchainsWithKeepGoing(key), key);
  }

  private SkyKey keyWithTypeAliasTo(String actual) throws Exception {
    scratch.file(
        "extra/BUILD",
        """
        alias(name = "type_alias", actual = "%s")
        toolchain(
            name = "extra_toolchain",
            toolchain_type = ":type_alias",
            toolchain = ":impl",
        )
        """
            .formatted(actual));
    reporter.removeHandler(failFastHandler);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    return RegisteredToolchainsValue.key(
        targetConfigKey,
        testToolchainTypeLabel,
        /* debug= */ false,
        /* restrictToModule= */ null);
  }

  private static void assertReportsMissingPackageOfToolchain(
      EvaluationResult<RegisteredToolchainsValue> result, SkyKey key) {
    ThrowableSubject exception =
        assertThatEvaluationResult(result).hasErrorEntryForKeyThat(key).hasExceptionThat();
    exception.hasMessageThat().contains("invalid registered toolchain '//extra:extra_toolchain'");
    exception.hasMessageThat().contains("no such package 'missing'");
  }

  @Test
  public void editedTypeAliasIsFollowedAgain() throws Exception {
    scratch.file(
        "types/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        toolchain_type(name = "other_type")
        alias(name = "inner_alias", actual = ":other_type")
        """);
    scratch.file(
        "extra/BUILD",
        """
        alias(name = "outer_alias", actual = "//types:inner_alias")
        toolchain(
            name = "extra_toolchain",
            toolchain_type = ":outer_alias",
            toolchain = ":extra_impl",
        )
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    Label extraImpl = Label.parseCanonicalUnchecked("//extra:extra_impl");
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key)).doesNotContain(extraImpl);

    // Keep the configurations so that the key stays the same.
    scratch.overwriteFile(
        "types/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        toolchain_type(name = "other_type")
        alias(name = "inner_alias", actual = "//toolchain:test_toolchain")
        """);
    invalidatePackages(/* alsoConfigs= */ false);

    result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key)).contains(extraImpl);

    scratch.overwriteFile(
        "types/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        toolchain_type(name = "other_type")
        alias(name = "inner_alias", actual = ":other_type")
        """);
    invalidatePackages(/* alsoConfigs= */ false);

    result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key)).doesNotContain(extraImpl);
  }

  @Test
  public void typeAliasChainEndingInSelectIsPreserved() throws Exception {
    scratch.file(
        "types/BUILD",
        """
        package(default_visibility = ["//visibility:public"])
        toolchain_type(name = "other_type")
        config_setting(name = "optimized", values = {"compilation_mode": "opt"})
        alias(
            name = "inner_alias",
            actual = select({
                ":optimized": "//toolchain:test_toolchain",
                "//conditions:default": ":other_type",
            }),
        )
        """);
    scratch.file(
        "extra/BUILD",
        """
        alias(name = "outer_alias", actual = "//types:inner_alias")
        toolchain(
            name = "extra_toolchain",
            toolchain_type = ":outer_alias",
            toolchain = ":extra_impl",
        )
        """);
    Label extraImpl = Label.parseCanonicalUnchecked("//extra:extra_impl");

    useConfiguration("--extra_toolchains=//extra:extra_toolchain", "-c", "opt");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key)).contains(extraImpl);

    useConfiguration("--extra_toolchains=//extra:extra_toolchain", "-c", "fastbuild");
    key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            Label.parseCanonicalUnchecked("//types:other_type"),
            /* debug= */ false,
            /* restrictToModule= */ null);
    result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key)).contains(extraImpl);
  }

  @Test
  public void configurableTypeAliasIsPreserved() throws Exception {
    scratch.file(
        "extra/BUILD",
        """
        toolchain_type(name = "other_type")
        config_setting(name = "optimized", values = {"compilation_mode": "opt"})
        alias(
            name = "type_alias",
            actual = select({
                ":optimized": "//toolchain:test_toolchain",
                "//conditions:default": ":other_type",
            }),
        )
        toolchain(
            name = "extra_toolchain",
            toolchain_type = ":type_alias",
            toolchain = select({
                ":optimized": ":optimized_impl",
                "//conditions:default": ":default_impl",
            }),
        )
        """);
    useConfiguration("--extra_toolchains=//extra:extra_toolchain", "-c", "opt");
    SkyKey key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key))
        .contains(Label.parseCanonicalUnchecked("//extra:optimized_impl"));

    useConfiguration("--extra_toolchains=//extra:extra_toolchain", "-c", "fastbuild");
    key =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            Label.parseCanonicalUnchecked("//extra:other_type"),
            /* debug= */ false,
            /* restrictToModule= */ null);
    result = requestToolchainsFromSkyframe(key);
    assertThatEvaluationResult(result).hasNoError();
    assertToolchainLabels(result.get(key))
        .contains(Label.parseCanonicalUnchecked("//extra:default_impl"));
  }

  @Test
  public void testRegisteredToolchains() throws Exception {
    // Request the toolchains.
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            Label.parseCanonicalUnchecked("@@toolchain_def+//:test_toolchain"),
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            Label.parseCanonicalUnchecked("@@bbb+//:type"),
            /* debug= */ false,
            createModuleKey("bbb", "1.0"));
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ true,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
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
  public void testRegisteredToolchains_targetSetting_error() throws Exception {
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

    // Need this so the feature flag is actually gone from the configuration.
    useConfiguration("--enforce_transitive_configs_for_config_feature_flag");
    SkyKey toolchainsKey =
        RegisteredToolchainsValue.key(
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result)
        .hasErrorEntryForKeyThat(toolchainsKey)
        .hasExceptionThat()
        .hasMessageThat()
        .contains(
            "Unrecoverable errors resolving config_setting associated with"
                + " //extra:extra_toolchain: For config_setting flagged: Feature flag"
                + " //extra:flag was accessed in a configuration it is not present in.");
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
            targetConfigKey,
            testToolchainTypeLabel,
            /* debug= */ false,
            /* restrictToModule= */ null);
    EvaluationResult<RegisteredToolchainsValue> result =
        requestToolchainsFromSkyframe(toolchainsKey);
    assertThatEvaluationResult(result).hasNoError();

    // Verify that the toolchain was registered and the filegroup was filtered out.
    assertToolchainLabels(result.get(toolchainsKey))
        .contains(Label.parseCanonicalUnchecked("//:root_toolchain_impl"));
  }
}
