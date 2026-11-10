// Copyright 2025 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.bazel.repository.starlark;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.fail;

import com.google.devtools.build.lib.bazel.repository.decompressor.DecompressorValue;
import com.google.devtools.build.lib.vfs.PathFragment;
import net.starlark.java.syntax.Location;
import org.apache.commons.lang3.text.WordUtils;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public class StarlarkBaseExternalContextTest {

  @Test
  public void docSupportedFormats() {
    String expected = DecompressorValue.readableSupportedFormats("\"", "\"", "or");
    String observed = StarlarkBaseExternalContext.SUPPORTED_DECOMPRESSION_FORMATS;
    String copyPasteCode =
        "  static final String SUPPORTED_DECOMPRESSION_FORMATS =\n"
            + "\"\"\"\n"
            + WordUtils.wrap(
                expected,
                /* wrapLength= */ 80,
                /* newLineStr= */ " \\\n",
                /* wrapLongWords= */ false)
            + "\"\"\";";

    // Delimit the quote at the end of the text block (distinguish from ending three quotes """).
    copyPasteCode =
        copyPasteCode.substring(0, copyPasteCode.length() - 5)
            + "\\"
            + copyPasteCode.substring(copyPasteCode.length() - 5, copyPasteCode.length());

    if (!observed.equals(expected)) {
      fail(
          String.format(
              """


              Expected:
              \t%1$s
              Got:
              \t%2$s

              Copy-paste string to replace in StarlarkBaseExternalContext.java: \s

              %3$s
              """,
              expected, observed, copyPasteCode));
    }
  }

  @Test
  public void shortenLocation_relativizesAgainstWorkspaceOrOutputBase() {
    var workspace = PathFragment.create("/workspace");
    var outputBase = PathFragment.create("/output_base");

    assertThat(
            StarlarkBaseExternalContext.shortenLocation(
                Location.fromFileLineColumn("/workspace/pkg/defs.bzl", 2, 41),
                workspace,
                outputBase))
        .isEqualTo("pkg/defs.bzl:2:41");
    assertThat(
            StarlarkBaseExternalContext.shortenLocation(
                Location.fromFileLineColumn("/output_base/external/+ext+foo/repo.bzl", 12, 34),
                workspace,
                outputBase))
        .isEqualTo("external/+ext+foo/repo.bzl:12:34");
    assertThat(
            StarlarkBaseExternalContext.shortenLocation(
                Location.fromFileLineColumn("/elsewhere/defs.bzl", 1, 2), workspace, outputBase))
        .isEqualTo("/elsewhere/defs.bzl:1:2");
    assertThat(
            StarlarkBaseExternalContext.shortenLocation(
                Location.fromFileLineColumn("/workspace/defs.bzl", 1, 2),
                /* workspace= */ null,
                outputBase))
        .isEqualTo("/workspace/defs.bzl:1:2");
  }
}
