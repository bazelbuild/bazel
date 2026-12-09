// Copyright 2011 The Bazel Authors. All rights reserved.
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

import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue;
import com.google.devtools.build.lib.analysis.util.ConfigurationTestCase;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests for {@link CppConfiguration}.
 */
@RunWith(JUnit4.class)
public class CppConfigurationTest extends ConfigurationTestCase {

  private CppConfiguration createCpp(String... args) throws Exception {
    return create(args).getFragment(CppConfiguration.class);
  }

  /**
   * Tests the --force_pic flag.
   */
  @Test
  public void testPicmode() throws Exception {
    // Default configuration: disabled.
    CppConfiguration configuration = createCpp();
    assertThat(configuration.forcePic()).isFalse();

    // Explicitly enabled.
    configuration = createCpp("--force_pic");
    assertThat(configuration.forcePic()).isTrue();
  }

  @Test
  public void testStripBinaries() throws Exception {
    CppConfiguration cppConfig;
    cppConfig = createCpp("--compilation_mode=fastbuild", "--strip=never");
    assertThat(cppConfig.shouldStripBinaries()).isFalse();

    cppConfig = createCpp("--compilation_mode=fastbuild", "--strip=always");
    assertThat(cppConfig.shouldStripBinaries()).isTrue();

    cppConfig = createCpp("--compilation_mode=fastbuild",
        "--strip=sometimes");
    assertThat(cppConfig.shouldStripBinaries()).isTrue();

    cppConfig = createCpp("--compilation_mode=dbg", "--strip=sometimes");
    assertThat(cppConfig.shouldStripBinaries()).isFalse();
  }

  @Test
  public void testFlagConflict() throws Exception {
    checkError(
        "Cannot instrument and optimize for FDO at the same time.",
        "--fdo_instrument=foo",
        "--fdo_optimize=/hello_profiles.zip");
  }

  @Test
  public void bothFdoOptimizeAndFdoProfileErrorMessage() throws Exception {
    checkError(
        "Both --fdo_optimize and --fdo_profile specified",
        "--compilation_mode=opt",
        "--fdo_optimize=/profile.zip",
        "--fdo_profile=:profile_label");
  }

  @Test
  public void testOutputDirectorySuffix() throws Exception {
    BuildConfigurationValue config = create("--cc_output_directory_tag=kitten");
    assertThat(config.getOutputDirectory().getExecPathString()).contains("kitten");
  }

  @Test
  public void testExecOptions() throws Exception {
    CppConfiguration cfg =
        createExec(
                "--host_cxxopt=one",
                "--host_copt=two",
                "--host_conlyopt=three",
                "--host_linkopt=four")
            .getFragment(CppConfiguration.class);

    assertThat(cfg.getCxxopts()).contains("one");  // We sneakily add -g0 in CppOptions#getHost()
    assertThat(cfg.getCopts()).contains("two");  // We sneakily add -g0 in CppOptions#getHost()
    assertThat(cfg.getConlyopts()).containsExactly("three");
    assertThat(cfg.getLinkopts()).containsExactly("four");
  }
}
