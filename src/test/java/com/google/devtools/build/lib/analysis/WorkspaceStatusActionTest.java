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
package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.analysis.WorkspaceStatusAction.OneLineStringConverter;
import com.google.devtools.common.options.OptionsParsingException;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link WorkspaceStatusAction.OneLineStringConverter}. */
@RunWith(JUnit4.class)
public class WorkspaceStatusActionTest {

  @Test
  public void oneLineStringConverter_acceptsSingleLineString() throws Exception {
    OneLineStringConverter converter = new OneLineStringConverter();
    assertThat(converter.convert("release-1.2.3 with spaces and \u00e9"))
        .isEqualTo("release-1.2.3 with spaces and \u00e9");
  }

  @Test
  public void oneLineStringConverter_acceptsEmptyString() throws Exception {
    OneLineStringConverter converter = new OneLineStringConverter();
    assertThat(converter.convert("")).isEmpty();
  }

  @Test
  public void oneLineStringConverter_rejectsNewline() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert("abc\nxyz"));
    assertThat(thrown).hasMessageThat().contains("multiple lines");
  }

  @Test
  public void oneLineStringConverter_rejectsCarriageReturn() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(
            OptionsParsingException.class, () -> converter.convert("abc\rBUILD_USERNAME root"));
    assertThat(thrown).hasMessageThat().contains("multiple lines");
  }

  @Test
  public void oneLineStringConverter_rejectsCrLf() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert("abc\r\nxyz"));
    assertThat(thrown).hasMessageThat().contains("multiple lines");
  }

  @Test
  public void oneLineStringConverter_rejectsNullByte() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert("abc\0xyz"));
    assertThat(thrown).hasMessageThat().contains("control characters");
  }

  @Test
  public void oneLineStringConverter_rejectsTab() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert("abc\txyz"));
    assertThat(thrown).hasMessageThat().contains("control characters");
  }

  @Test
  public void oneLineStringConverter_rejectsDeleteCharacter() {
    OneLineStringConverter converter = new OneLineStringConverter();
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert("abc\u007fxyz"));
    assertThat(thrown).hasMessageThat().contains("control characters");
  }
}
