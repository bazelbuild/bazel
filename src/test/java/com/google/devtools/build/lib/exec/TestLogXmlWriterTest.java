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
package com.google.devtools.build.lib.exec;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.util.StringEncoding.unicodeToInternal;
import static java.nio.charset.StandardCharsets.ISO_8859_1;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.testutil.FoundationTestCase;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.lib.view.test.TestStatus.BlazeTestStatus;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import javax.xml.parsers.DocumentBuilderFactory;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.w3c.dom.Document;
import org.w3c.dom.Element;

/** Tests for {@link TestLogXmlWriter}. */
@RunWith(TestParameterInjector.class)
public final class TestLogXmlWriterTest extends FoundationTestCase {

  @Test
  public void passedTest() throws Exception {
    assertThat(
            write("first\n\nlast\n\n".getBytes(UTF_8), "pkg/test", 3, 0, BlazeTestStatus.PASSED))
        .isEqualTo(
            """
            <?xml version="1.0" encoding="UTF-8"?>
            <testsuites>
              <testsuite name="pkg/test" tests="1" failures="0" errors="0">
                <properties>
                  <property name="bazel.xml.generator" value="fallback"/>
                  <property name="bazel.test.status" value="PASSED"/>
                </properties>
                <testcase name="pkg/test" classname="" status="run" duration="3" time="3"></testcase>
                  <system-out>
            Generated test.log (if the file is not UTF-8, then this may be unreadable):
            <![CDATA[first

            last]]>
                  </system-out>
                </testsuite>
            </testsuites>
            """);
  }

  @Test
  public void failedTest() throws Exception {
    assertError(7, BlazeTestStatus.FAILED, "exited with error code 7", /* type= */ "");
  }

  @Test
  public void failedTestWithExitCodeZero() throws Exception {
    assertError(0, BlazeTestStatus.FAILED, "test failed (FAILED)", /* type= */ "");
  }

  @Test
  public void timedOutTest() throws Exception {
    assertError(142, BlazeTestStatus.TIMEOUT, "exited with error code 142", "timeout");
  }

  @Test
  public void timedOutTestWithExitCodeZero() throws Exception {
    assertError(0, BlazeTestStatus.TIMEOUT, "timed out", "timeout");
  }

  @Test
  public void testNameWithSpecialCharacters() throws Exception {
    String name = "pkg/<\"é\" & 'b'>";

    Document document =
        parse(write(new byte[0], unicodeToInternal(name), 0, 0, BlazeTestStatus.PASSED));

    assertThat(element(document, "testcase", 0).getAttribute("name")).isEqualTo(name);
  }

  @Test
  public void logWithCdataEnd() throws Exception {
    assertThat(parsedLog("a]]>b]]]>c]]\n>d]>]]>".getBytes(UTF_8)))
        .isEqualTo("a]]>b]]]>c]]\n>d]>]]>");
    assertThat(parsedLog("a]\n\n]]\n".getBytes(UTF_8))).isEqualTo("a]\n\n]]");
  }

  @Test
  public void cdataEndIsWrittenLikeTheTestWrapperDoes() throws Exception {
    assertThat(write("a]]>b]]]>".getBytes(UTF_8), "pkg/test", 0, 0, BlazeTestStatus.PASSED))
        .contains("<![CDATA[a]]>]]<![CDATA[>b]]]>]]<![CDATA[>]]>");
  }

  @Test
  public void logWithValidCharacters() throws Exception {
    String log = "\n\ttab, é, ꠰, \uE000, \uFFFD and 😀";

    assertThat(parsedLog(log.getBytes(UTF_8))).isEqualTo(log);
  }

  @Test
  public void logWithControlCharacters() throws Exception {
    assertThat(parsedLog("\0a\u0001b\u001B[31m\uFFFE\uFFFF".getBytes(UTF_8)))
        .isEqualTo("?a?b?[31m??");
  }

  @Test
  public void logWithInvalidUtf8() throws Exception {
    assertThat(parsedLog("a\u00C0\u00C0b\u00FFc\u00E9".getBytes(ISO_8859_1))).isEqualTo("a??b?c?");
  }

  @Test
  public void largeLog() throws Exception {
    // The length of a repetition is odd, so each part of it ends up at the end of a buffer.
    String log = "é ]]> 😀\n\n".repeat(1 << 20) + "end";

    assertThat(parsedLog(log.getBytes(UTF_8)).equals(log)).isTrue();
  }

  @Test
  public void interruptStopsReadingTheLogAndDeletesTheXml() throws Exception {
    assertFailedCopyLeavesNoXml(
        InterruptedException.class, () -> Thread.currentThread().interrupt());
  }

  @Test
  public void readErrorDeletesTheXml() throws Exception {
    IOException readError = new IOException("read error");

    IOException e =
        assertFailedCopyLeavesNoXml(
            IOException.class,
            () -> {
              throw readError;
            });

    assertThat(e).isSameInstanceAs(readError);
  }

  /** Runs {@code failure} after a part of an endless log has been copied. */
  private static <T extends Exception> T assertFailedCopyLeavesNoXml(
      Class<T> expected, ReadFailure failure) throws Exception {
    int failsAt = 1 << 20;
    AtomicInteger bytesRead = new AtomicInteger();
    AtomicBoolean xmlWasWritten = new AtomicBoolean();
    FileSystem fileSystem =
        new InMemoryFileSystem(DigestHashFunction.SHA256) {
          @Override
          public InputStream getInputStream(PathFragment path) {
            return new InputStream() {
              @Override
              public int read() throws IOException {
                byte[] one = new byte[1];
                return read(one, 0, 1) == -1 ? -1 : one[0];
              }

              // The default implementation drops an exception if it has already read a byte.
              @Override
              public int read(byte[] buffer, int offset, int length) throws IOException {
                int start = bytesRead.getAndAdd(length);
                int end = start + length;
                if (start < failsAt && end >= failsAt) {
                  xmlWasWritten.set(getPath("/test.xml").getFileSize() > 0);
                  failure.run();
                }
                if (end > 2 * failsAt) {
                  throw new IOException("still reading after the failure");
                }
                Arrays.fill(buffer, offset, offset + length, (byte) 'x');
                return length;
              }
            };
          }
        };
    Path testXml = fileSystem.getPath("/test.xml");

    T e =
        assertThrows(
            expected,
            () ->
                TestLogXmlWriter.write(
                    fileSystem.getPath("/test.log"),
                    testXml,
                    "pkg/test",
                    /* durationInSeconds= */ 0,
                    /* exitCode= */ 0,
                    BlazeTestStatus.PASSED));

    assertThat(xmlWasWritten.get()).isTrue();
    assertThat(testXml.exists()).isFalse();
    return e;
  }

  private interface ReadFailure {
    void run() throws IOException;
  }

  private void assertError(int exitCode, BlazeTestStatus status, String message, String type)
      throws Exception {
    Document document = parse(write(new byte[0], "pkg/test", 0, exitCode, status));

    assertThat(element(document, "testsuite", 0).getAttribute("errors")).isEqualTo("1");
    assertThat(element(document, "property", 0).getAttribute("value")).isEqualTo("fallback");
    assertThat(element(document, "property", 1).getAttribute("name"))
        .isEqualTo("bazel.test.status");
    assertThat(element(document, "property", 1).getAttribute("value")).isEqualTo(status.name());
    assertThat(element(document, "error", 0).getAttribute("message")).isEqualTo(message);
    assertThat(element(document, "error", 0).getAttribute("type")).isEqualTo(type);
  }

  private static Element element(Document document, String tag, int index) {
    return (Element) document.getElementsByTagName(tag).item(index);
  }

  /** Returns the log that an XML parser reads from the test.xml. */
  private String parsedLog(byte[] log) throws Exception {
    String text =
        parse(write(log, "pkg/test", 0, 0, BlazeTestStatus.PASSED))
            .getElementsByTagName("system-out")
            .item(0)
            .getTextContent();
    String start = "may be unreadable):\n";
    String end = "\n      ";
    assertThat(text).contains(start);
    assertThat(text).endsWith(end);
    return text.substring(text.indexOf(start) + start.length(), text.length() - end.length());
  }

  private String write(
      byte[] log, String testName, int durationInSeconds, int exitCode, BlazeTestStatus status)
      throws Exception {
    Path testLog = scratch.resolve("/test.log");
    FileSystemUtils.writeContent(testLog, log);
    Path testXml = scratch.resolve("/test.xml");
    TestLogXmlWriter.write(testLog, testXml, testName, durationInSeconds, exitCode, status);
    return FileSystemUtils.readContent(testXml, UTF_8);
  }

  private static Document parse(String xml) throws Exception {
    try (InputStream in = new ByteArrayInputStream(xml.getBytes(UTF_8))) {
      return DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(in);
    }
  }
}
