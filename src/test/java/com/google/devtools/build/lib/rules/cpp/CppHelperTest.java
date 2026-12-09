// Copyright 2009 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.analysis.ConfiguredTarget;
import com.google.devtools.build.lib.analysis.actions.SpawnAction;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.analysis.util.BuildViewTestCase;
import com.google.devtools.build.lib.packages.util.Crosstool.CcToolchainConfig;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.vfs.PathFragment;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Unit tests for the {@link CppHelper} class.
 */
@RunWith(JUnit4.class)
public class CppHelperTest extends BuildViewTestCase {
  private CppCompileAction getCompileAction(String target, String objectName) throws Exception {
    Artifact binary = getFilesToBuild(getConfiguredTarget(target)).getSingleton();
    Action linkAction = getGeneratingAction(binary);
    Artifact objectFile = ActionsTestUtil.getInput(linkAction, objectName);
    return (CppCompileAction) getGeneratingAction(objectFile);
  }

  @Test
  public void testMergeSTLDependentContext() throws Exception {
    if (AnalysisMock.get().isThisBazel()) {
      // Implicit STL dependency is Blaze-only.
      return;
    }
    getAnalysisMock()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig, CcToolchainConfig.builder().withFeatures(CppRuleClasses.SUPPORTS_PIC));

    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "a",
            srcs = ["a.cc"],
        )
        """);
    scratch.file("a/a.cc",
        "");

    CppCompileAction action = getCompileAction("//a:a", "a.pic.o");
    assertThat(action.getCcCompilationContext().getSystemIncludeDirs())
        .contains(PathFragment.create("third_party/stl"));
  }

  @Test
  public void testSupportsEmbeddedRuntimesWithoutUsingFeatureIsDisabled() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "a",
            srcs = ["a.cc"],
        )
        """);

    analysisMock
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder().withActionConfigs(CppRuleClasses.SUPPORTS_DYNAMIC_LINKER));

    invalidatePackages();
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--host_platform=" + TestConstants.PLATFORM_LABEL);

    Artifact binary = getFilesToBuild(getConfiguredTarget("//a:a")).getSingleton();
    SpawnAction action = (SpawnAction) getGeneratingAction(binary);
    boolean found = false;
    for (Artifact input : action.getInputs().toList()) {
      if (input.getExecPathString().endsWith("libstatic-runtime-lib-source.a")) {
        found = true;
        break;
      }
    }
    assertThat(found).isFalse();
  }

  @Test
  public void testSupportsEmbeddedRuntimesUsingFeature() throws Exception {
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

        cc_binary(
            name = "a",
            srcs = ["a.cc"],
        )
        """);
    analysisMock
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(
                    CppRuleClasses.SUPPORTS_DYNAMIC_LINKER,
                    CppRuleClasses.STATIC_LINK_CPP_RUNTIMES));
    useConfiguration(
        "--platforms=" + TestConstants.PLATFORM_LABEL,
        "--host_platform=" + TestConstants.PLATFORM_LABEL);

    Artifact binary = getFilesToBuild(getConfiguredTarget("//a:a")).getSingleton();
    SpawnAction action = (SpawnAction) getGeneratingAction(binary);

    boolean found = false;
    for (Artifact input : action.getInputs().toList()) {
      if (input.getExecPathString().endsWith("libstatic-runtime-lib-source.a")) {
        found = true;
        break;
      }
    }
    assertThat(found).isTrue();
  }

  @Test
  public void testToolchainWithoutModuleMap() throws Exception {
    AnalysisMock.get()
        .ccSupport()
        .setupCcToolchainConfig(
            mockToolsConfig,
            CcToolchainConfig.builder()
                .withFeatures(CppRuleClasses.NO_LEGACY_FEATURES, CppRuleClasses.PIC)
                .withActionConfigs(
                    CppActionNames.CPP_COMPILE,
                    CppActionNames.CPP_LINK_STATIC_LIBRARY,
                    CppActionNames.CPP_LINK_NODEPS_DYNAMIC_LIBRARY));
    useConfiguration();
    scratch.file(
        "a/BUILD",
        """
        load("@rules_cc//cc:cc_library.bzl", "cc_library")

        cc_library(
            name = "a",
            srcs = ["a.cc"],
        )
        """);
    invalidatePackages();
    ConfiguredTarget target = getConfiguredTarget("//a");
    assertThat(target.get(CcInfo.PROVIDER).getCcCompilationContext().getCppModuleMap()).isNull();
  }
}
