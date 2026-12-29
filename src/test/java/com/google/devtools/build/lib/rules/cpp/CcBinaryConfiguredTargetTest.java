// Copyright 2006 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.OutputGroupInfo;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.packages.util.MockObjcSupport;
import com.google.devtools.build.lib.skyframe.WorkspaceStatusValue;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** "White-box" unit test of cc_binary rule. */
@RunWith(JUnit4.class)
public class CcBinaryConfiguredTargetTest extends BuildViewTestCase {

  @Test
  public void testMallocEqualGlibcFails() throws Exception {
    checkError(
        "hasbad",
        "has_bad_malloc",
        // error:
        "in malloc attribute of cc_binary rule //hasbad:has_bad_malloc: "
            + "rule '//hasbad:system_malloc' does not exist",
        // build file:
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name = 'has_bad_malloc',",
        "          srcs = [],",
        "          malloc = 'system_malloc')");
  }

  private CppCompileAction getCppCompileAction(ConfiguredTarget binaryTarget) {
    NestedSet<Artifact> objs = getOutputGroup(binaryTarget, OutputGroupInfo.FILES_TO_COMPILE);
    return (CppCompileAction) getGeneratingAction(objs.getSingleton());
  }

  @Test
  public void stampedTarget_dependsOnBuildInfoKey() throws Exception {
    // See b/326620485 for more details.
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "foo",
            srcs = ["foo.cc"],
            deps = ["//bar"],
            stamp = 1,
        )
        """);
    scratch.file(
        "bar/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_library(
            name = "bar",
            srcs = ["bar.cc"],
            linkstamp = "linkstamp.cc",
        )
        """);

    ConfiguredTarget fooBin = getConfiguredTarget("//foo:foo");
    var key =
        skyframeExecutor.getEvaluator().getInMemoryGraph().getIfPresent(fooBin.getLookupKey());
    assertThat(key.getDirectDeps()).contains(WorkspaceStatusValue.BUILD_INFO_KEY);
  }

  @Test
  public void unStampedTarget_doesntDependOnBuildInfoKey() throws Exception {
    // See b/326620485 for more details.
    scratch.file(
        "foo/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "foo",
            srcs = ["foo.cc"],
            deps = ["//bar"],
            stamp = 0,
        )
        """);
    scratch.file(
        "bar/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_library(
            name = "bar",
            srcs = ["bar.cc"],
            linkstamp = "linkstamp.cc",
        )
        """);

    ConfiguredTarget fooBin = getConfiguredTarget("//foo:foo");
    var key =
        skyframeExecutor.getEvaluator().getInMemoryGraph().getIfPresent(fooBin.getLookupKey());
    assertThat(key.getDirectDeps()).doesNotContain(WorkspaceStatusValue.BUILD_INFO_KEY);
  }

  @Test
  public void testIosCpu() throws Exception {
    MockObjcSupport.setup(mockToolsConfig);
    MockObjcSupport.setupCcToolchainConfig(mockToolsConfig);
    invalidatePackages();
    useConfiguration(
        "--noincompatible_remove_ctx_apple_fragment",
        "--platforms=" + MockObjcSupport.IOS_X86_64,
        "--ios_multi_cpus=x86_64",
        "--xcode_version=5.0",
        "--xcode_version_config=" + MockObjcSupport.XCODE_VERSION_CONFIG);
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name='a', srcs=['a.cc'])");

    ConfiguredTarget target = getConfiguredTarget("//a:a");
    CppCompileAction action = getCppCompileAction(target);

    assertThat(action.getIncompleteEnvironmentForTesting())
        .containsEntry("XCODE_VERSION_OVERRIDE", "5.0");
    assertThat(action.getIncompleteEnvironmentForTesting()).containsKey("APPLE_SDK_PLATFORM");
  }

  // Tests that environment variables are set for cpp actions on an apple host system, regardless
  // of whether the target platform is apple.
  @Test
  public void testAppleHostSystem() throws Exception {
    MockObjcSupport.setup(mockToolsConfig);
    MockObjcSupport.setupCcToolchainConfig(mockToolsConfig);
    invalidatePackages();
    useConfiguration(
        "--noincompatible_remove_ctx_apple_fragment",
        "--platforms=" + MockObjcSupport.DARWIN_X86_64,
        "--cpu=darwin_x86_64",
        "--xcode_version=5.0",
        "--xcode_version_config=" + MockObjcSupport.XCODE_VERSION_CONFIG);
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')",
        "cc_binary(name='a', srcs=['a.cc'])");

    ConfiguredTarget target = getConfiguredTarget("//a:a");
    CppCompileAction action = getCppCompileAction(target);

    assertThat(action.getIncompleteEnvironmentForTesting())
        .containsEntry("XCODE_VERSION_OVERRIDE", "5.0");
  }
}
