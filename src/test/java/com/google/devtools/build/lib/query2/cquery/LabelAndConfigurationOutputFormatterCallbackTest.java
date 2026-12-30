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
package com.google.devtools.build.lib.query2.cquery;

import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.NullEventHandler;
import com.google.devtools.build.lib.packages.LabelPrinter;
import com.google.devtools.build.lib.query2.common.CqueryNode;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import com.google.devtools.common.options.Options;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.Collections;
import java.util.List;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

@RunWith(JUnit4.class)
public final class LabelAndConfigurationOutputFormatterCallbackTest {
  private static CqueryNode sourceFile(String label) {
    var key = ConfiguredTargetKey.builder().setLabel(Label.parseCanonicalUnchecked(label)).build();
    return () -> key;
  }

  private static LabelAndConfigurationOutputFormatterCallback formatter(OutputStream out)
      throws Exception {
    var callback =
        new LabelAndConfigurationOutputFormatterCallback(
            NullEventHandler.INSTANCE,
            Options.parse(CqueryOptions.class, "--line_terminator_null").getOptions(),
            out,
            /* skyframeExecutor= */ null,
            /* accessor= */ null,
            /* showKind= */ false,
            LabelPrinter.legacy());
    callback.start();
    return callback;
  }

  @Test
  public void preservesOrderDuplicatesAndTerminators() throws Exception {
    var out = new ByteArrayOutputStream();
    var a = sourceFile("//pkg:a");
    var b = sourceFile("//pkg:b");
    formatter(out).finish(List.of(b, a, b), /* failFast= */ false);
    assertThat(out.toString(UTF_8)).isEqualTo("//pkg:b (null)\0//pkg:a (null)\0//pkg:b (null)\0");
  }

  @Test
  public void failFastDoesNotWritePartialResults() throws Exception {
    var out = new ByteArrayOutputStream();
    formatter(out)
        .finish(Collections.nCopies(50_000, sourceFile("//pkg:file")), /* failFast= */ true);
    assertThat(out.size()).isEqualTo(0);
  }

  @Test
  public void writesBeforeConsumingAllResults() throws Exception {
    var closed = OutputStream.nullOutputStream();
    closed.close();
    var writer = formatter(closed);
    var remaining = Collections.nCopies(50_000, sourceFile("//pkg:file")).iterator();
    assertThrows(IOException.class, () -> writer.finish(() -> remaining, /* failFast= */ false));
    assertThat(remaining.hasNext()).isTrue();
  }
}
