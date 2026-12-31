// Copyright 2018 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package com.google.devtools.build.lib.buildeventstream;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.buildeventstream.PathConverter.FileUriPathConverter;
import java.net.URI;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link PathConverter}. */
@RunWith(JUnit4.class)
public class PathConverterTest {

  @Test
  public void testPathToUriString() {
    assertThat(FileUriPathConverter.pathToUriString("/foo/bar"))
        .isEqualTo("file:///foo/bar");
  }

  @Test
  public void testWIndowsPathWithWhitespace() {
    // See https://blogs.msdn.microsoft.com/ie/2006/12/06/file-uris-in-windows/
    assertThat(FileUriPathConverter.pathToUriString("C:/Temp/Foo Bar.txt"))
        .isEqualTo("file:///C:/Temp/Foo%20Bar.txt");
  }

  @Test
  public void matchesJavaUriForEachAsciiCharacter() throws Exception {
    for (char c = 0; c < 128; c++) {
      assertMatchesJavaUri("/root/" + c + "/file");
    }
  }

  @Test
  public void matchesJavaUriForWindowsAndEscapedPaths() throws Exception {
    assertMatchesJavaUri("");
    assertMatchesJavaUri("//host/share");
    assertMatchesJavaUri("C:/bin/external/rules_cc+/tool.exe");
    assertMatchesJavaUri("C:\\Temp\\file.txt");
    assertMatchesJavaUri("/é/%2F?#");
  }

  private static void assertMatchesJavaUri(String path) throws Exception {
    String absolutePath = path.startsWith("/") ? path : "/" + path;
    URI uri = new URI("file", "", absolutePath, null, null);
    assertThat(FileUriPathConverter.pathToUriString(path)).isEqualTo(uri.toString());
  }
}
