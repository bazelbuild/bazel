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

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.common.options.OptionsParsingException;
import java.util.Arrays;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests action execution salts contributed by multiple modules and the clone-input cache guard. */
@RunWith(JUnit4.class)
public class BuildToolActionExecutionSaltTest {

  @Test
  public void noSaltsPreservesEmptyLegacyValue() {
    assertThat(BuildTool.combineActionExecutionSalts(ImmutableList.of())).isEmpty();
    assertThat(BuildTool.combineActionExecutionSalts(Arrays.<String>asList(null, null))).isEmpty();
  }

  @Test
  public void oneSaltPreservesLegacyValue() {
    assertThat(BuildTool.combineActionExecutionSalts(ImmutableList.of("existing")))
        .isEqualTo("existing");
    assertThat(BuildTool.combineActionExecutionSalts(Arrays.asList(null, "existing", null)))
        .isEqualTo("existing");
    assertThat(BuildTool.combineActionExecutionSalts(ImmutableList.of(""))).isEmpty();
  }

  @Test
  public void multipleSaltsUseOrderedDomainSeparatedFingerprint() {
    String combined = BuildTool.combineActionExecutionSalts(ImmutableList.of("existing", "clone"));
    assertThat(combined)
        .isEqualTo(
            new Fingerprint()
                .addString("Bazel action execution salts v1")
                .addInt(2)
                .addString("existing")
                .addString("clone")
                .hexDigestAndReset());
    assertThat(BuildTool.combineActionExecutionSalts(Arrays.asList(null, "existing", "clone")))
        .isEqualTo(combined);
    assertThat(BuildTool.combineActionExecutionSalts(ImmutableList.of("clone", "existing")))
        .isNotEqualTo(combined);
    assertThat(BuildTool.combineActionExecutionSalts(ImmutableList.of("exis", "tingclone")))
        .isNotEqualTo(combined);
  }

  @Test
  public void cloneIsolationRejectsSkycacheActionValueReadsAndUploads() throws Exception {
    BuildTool.checkDarwinCloneSkycacheCompatibility(false, false, false);
    BuildTool.checkDarwinCloneSkycacheCompatibility(false, true, true);
    BuildTool.checkDarwinCloneSkycacheCompatibility(true, false, false);
    assertThat(
            assertThrows(
                    OptionsParsingException.class,
                    () -> BuildTool.checkDarwinCloneSkycacheCompatibility(true, true, false))
                .getMessage())
        .contains("--experimental_skycache_analysis_only");
    assertThat(
            assertThrows(
                    OptionsParsingException.class,
                    () -> BuildTool.checkDarwinCloneSkycacheCompatibility(true, false, true))
                .getMessage())
        .contains("disable Skycache upload");
  }
}
