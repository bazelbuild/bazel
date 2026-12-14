// Copyright 2020 The Bazel Authors. All rights reserved.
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
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import java.io.IOException;
import net.starlark.java.eval.NoneType;
import net.starlark.java.eval.Sequence;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for C++ fragments in Starlark. */
@RunWith(JUnit4.class)
public final class CppConfigurationStarlarkTest extends BuildViewTestCase {

  @Test
  public void testMinimumOsVersion() throws Exception {
    useConfiguration("--minimum_os_version=-wololoo");
    writeRuleReturning("ctx.fragments.cpp.minimum_os_version()");

    String result = getResult(String.class);
    assertThat(result).isEqualTo("-wololoo");
  }

  @Test
  public void testNullMinimumOsVersion() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.minimum_os_version()");

    Object result = getResult(Object.class);
    assertThat(result).isInstanceOf(NoneType.class);
  }

  @Test
  public void testCopts() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.copts");
    useConfiguration("--copt=-wololoo");

    @SuppressWarnings("unchecked")
    Sequence<String> result = getResult(Sequence.class);
    assertThat(result).containsExactly("-wololoo");
  }

  @Test
  public void testCxxopts() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.cxxopts");
    useConfiguration("--cxxopt=-wololoo");

    @SuppressWarnings("unchecked")
    Sequence<String> result = getResult(Sequence.class);
    assertThat(result).containsExactly("-wololoo");
  }

  @Test
  public void testConlyopts() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.conlyopts");
    useConfiguration("--conlyopt=-wololoo");

    @SuppressWarnings("unchecked")
    Sequence<String> result = getResult(Sequence.class);
    assertThat(result).containsExactly("-wololoo");
  }

  @Test
  public void testObjcopts() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.objccopts");
    useConfiguration("--objccopt=-wololoo");

    @SuppressWarnings("unchecked")
    Sequence<String> result = getResult(Sequence.class);
    assertThat(result).containsExactly("-wololoo");
  }

  @Test
  public void testLinkopts() throws Exception {
    writeRuleReturning("ctx.fragments.cpp.linkopts");
    useConfiguration("--linkopt=-wololoo");

    @SuppressWarnings("unchecked")
    Sequence<String> result = getResult(Sequence.class);
    assertThat(result).containsExactly("-wololoo");
  }

  private static void assertBlockedFeature(AssertionError e, String feature) {
    assertThat(e)
        .hasMessageThat()
        .contains(
            String.format("cannot use private API (feature '%s' in CppConfiguration)", feature));
  }

  @Test
  public void rulesZigCanReadFdoInstrumentationPaths() throws Exception {
    rewriteModuleDotBazel("module(name = 'rules_zig')");
    writeRuleReturning("zig/private", "fdo.bzl", "fdo", "ctx.fragments.cpp.fdo_instrument()");
    writeRuleReturning("zig/private", "cs.bzl", "cs", "ctx.fragments.cpp.cs_fdo_instrument()");

    useConfiguration("--fdo_instrument=profiles");
    assertThat(
            getStarlarkProvider(getConfiguredTarget("//zig/private:fdo"), "Info")
                .getValue("result", String.class))
        .isEqualTo("profiles");

    useConfiguration("--cs_fdo_instrument=cs_profiles");
    assertThat(
            getStarlarkProvider(getConfiguredTarget("//zig/private:cs"), "Info")
                .getValue("result", String.class))
        .isEqualTo("cs_profiles");
  }

  @Test
  public void rulesZigFdoAccessIsLimitedToPrivatePackageAndInstrumentation() throws Exception {
    rewriteModuleDotBazel("module(name = 'rules_zig')");
    writeRuleReturning("zig", "fdo.bzl", "fdo", "ctx.fragments.cpp.fdo_instrument()");
    writeRuleReturning("zig/private", "pic.bzl", "pic", "ctx.fragments.cpp.force_pic()");

    assertBlockedFeature(
        assertThrows(AssertionError.class, () -> getConfiguredTarget("//zig:fdo")),
        "fdo_instrument");
    assertBlockedFeature(
        assertThrows(AssertionError.class, () -> getConfiguredTarget("//zig/private:pic")),
        "force_pic");
  }

  @Test
  public void testExpandedApiBlocked() throws Exception {
    writeRuleReturning("foo", "pic.bzl", "pic", "ctx.fragments.cpp.force_pic()");
    writeRuleReturning("foo", "lcov.bzl", "lcov", "ctx.fragments.cpp.generate_llvm_lcov()");
    writeRuleReturning("foo", "fdo.bzl", "fdo", "ctx.fragments.cpp.fdo_instrument()");
    writeRuleReturning(
        "foo", "hdr_deps.bzl", "hdr_deps", "ctx.fragments.cpp.process_headers_in_dependencies()");
    writeRuleReturning("foo", "save.bzl", "save", "ctx.fragments.cpp.save_feature_state()");
    writeRuleReturning(
        "foo",
        "fission.bzl",
        "fission",
        "ctx.fragments.cpp.fission_active_for_current_compilation_mode()");
    AssertionError e;
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:pic"));
    assertBlockedFeature(e, "force_pic");
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:lcov"));
    assertBlockedFeature(e, "generate_llvm_lcov");
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:fdo"));
    assertBlockedFeature(e, "fdo_instrument");
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:hdr_deps"));
    assertThat(e).hasMessageThat().contains("cannot use private API");
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:save"));
    assertThat(e).hasMessageThat().contains("cannot use private API");
    e = assertThrows(AssertionError.class, () -> getConfiguredTarget("//foo:fission"));
    assertThat(e).hasMessageThat().contains("cannot use private API");
  }

  @Test
  public void testAbsoluteSymlinkRejectsUnconfiguredPath() throws Exception {
    scratch.file(
        "bazel_internal/test_rules/cc/rule.bzl",
        "load('@rules_cc//cc/common:cc_common.bzl', 'cc_common')",
        "def _impl(ctx):",
        "  out = ctx.actions.declare_file(ctx.label.name + '.profdata')",
        "  cc_common.absolute_symlink(",
        "      ctx = ctx,",
        "      output = out,",
        "      target_path = ctx.attr.target_path,",
        "      progress_message = 'Symlinking profile',",
        "  )",
        "  return [DefaultInfo(files = depset([out]))]",
        "symlink_rule = rule(",
        "    implementation = _impl,",
        "    fragments = ['cpp'],",
        "    attrs = {'target_path': attr.string()},",
        ")");
    scratch.file(
        "bazel_internal/test_rules/cc/BUILD",
        "load(':rule.bzl', 'symlink_rule')",
        "symlink_rule(name = 'unconfigured', target_path = '/tmp/arbitrary/file.profdata')",
        "symlink_rule(name = 'configured', target_path = '/tmp/configured/profile.profdata')");

    AssertionError e =
        assertThrows(
            AssertionError.class,
            () -> getConfiguredTarget("//bazel_internal/test_rules/cc:unconfigured"));
    assertThat(e)
        .hasMessageThat()
        .contains(
            "absolute_symlink target_path '/tmp/arbitrary/file.profdata' must match a configured"
                + " FDO or Propeller profile path");

    useConfiguration(
        "--enable_remaining_fdo_absolute_paths", "--fdo_optimize=/tmp/configured/profile.profdata");
    assertThat(getConfiguredTarget("//bazel_internal/test_rules/cc:configured")).isNotNull();
  }

  private void writeRuleReturning(String returns) throws IOException {
    writeRuleReturning("foo", "lib.bzl", "bar", returns);
  }

  private void writeRuleReturning(String path, String lib, String target, String returns)
      throws IOException {
    scratch.file(
        path + "/" + lib,
        "Info = provider()",
        "def _impl(ctx):",
        "  return Info(",
        "    result = " + returns,
        "  )",
        "foo = rule(implementation=_impl, fragments = ['cpp'])");
    scratch.appendFile(
        path + "/BUILD", "load(':" + lib + "', 'foo')", "foo(name='" + target + "')");
  }

  private <T> T getResult(Class<T> type) throws Exception {
    return getStarlarkProvider(getConfiguredTarget("//foo:bar"), "Info").getValue("result", type);
  }
}
