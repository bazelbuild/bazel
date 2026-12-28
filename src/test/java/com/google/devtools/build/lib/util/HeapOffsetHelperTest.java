// Copyright 2024 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.util;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.analysis.util.AnalysisMock;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase.RecordingBugReporter;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.MemoryPressureModule;
import com.google.devtools.build.lib.runtime.MemoryPressureOptions;
import java.util.regex.Pattern;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests HeapOffsetHelper and verify we are properly pulling heap data. */
@RunWith(JUnit4.class)
public final class HeapOffsetHelperTest extends BuildIntegrationTestCase {
  private static final Pattern FILLER_PATTERN = Pattern.compile("jdk\\.internal\\.vm\\.Filler.+");
  private static final String HISTOGRAM_WITHOUT_FILLER =
      """
       num     #instances         #bytes  class name (module)
      -------------------------------------------------------
         1:         50000        4000000  [B (java.base@21.0.8)
         2:         12345         296280  java.lang.String (java.base@21.0.8)
      Total         62345        4296280
      """;

  private final MemoryPressureModule memoryPressureModule = new MemoryPressureModule();

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder().addBlazeModule(memoryPressureModule);
  }

  @Before
  public void writeTrivialFooTarget() throws Exception {
    write(
        "foo/BUILD",
        """
        genrule(
            name = "foo",
            outs = ["out"],
            cmd = "touch $@",
        )
        """);
  }

  @Test
  public void testBadPattern() throws Exception {
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();

    // short-circuit this test when our version isn't JDK 21 or in Bazel
    // environments where JDK 21 doesn't have this.
    if (!HeapOffsetHelper.isWorkaroundNeeded() || AnalysisMock.get().isThisBazel()) {
      return;
    }

    buildTarget("//foo:foo");

    Pattern badPattern = Pattern.compile("horse");

    long usedBytes = HeapOffsetHelper.getUsedHeapBytesAfterGc(badPattern, bugReporter);
    assertThat(usedBytes).isGreaterThan(0L);

    assertThat(bugReporter.getExceptions()).hasSize(1);
    Throwable reported = Iterables.getOnlyElement(bugReporter.getExceptions());

    assertThat(reported).isInstanceOf(IllegalStateException.class);
    assertThat(reported).hasMessageThat().contains("JDK 21");
  }

  @Test
  public void matchesOpenJdk21Filler() throws Exception {
    // short-circuit this test when our version isn't JDK 21 or in Bazel
    // environments where JDK 21 doesn't have this.
    if (!HeapOffsetHelper.isWorkaroundNeeded() || AnalysisMock.get().isThisBazel()) {
      return;
    }

    // NOTE: If this test fails, it means that the JDK has changed and we need to update the
    // pattern in MemoryPressureOptions.  The flag can also be set in rc files to override the
    // default before a release.
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();
    buildTarget("//foo:foo");

    Pattern defaultOptionPattern =
        getRuntimeWrapper()
            .getCommandEnvironment()
            .getOptions()
            .getOptions(MemoryPressureOptions.class)
            .getJvmHeapHistogramInternalObjectPattern()
            .regexPattern();

    long usedBytes = HeapOffsetHelper.getUsedHeapBytesAfterGc(defaultOptionPattern, bugReporter);
    bugReporter.assertNoExceptions();

    assertThat(usedBytes).isGreaterThan(0L);
  }

  @Test
  public void parseUsedHeapBytes_noFillerInHistogram_reportsToInjectedBugReporter()
      throws Exception {
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();

    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(
            HISTOGRAM_WITHOUT_FILLER, 5_000_000L, FILLER_PATTERN, bugReporter);

    assertThat(usedBytes).isEqualTo(5_000_000L);
    assertThat(bugReporter.getExceptions()).hasSize(1);
  }

  @Test
  public void parseUsedHeapBytes_noFillerInHistogram_defaultBugReporterDoesNotCrashTest() {
    // The JVM does not always have a filler array on the heap. Code under test that uses the
    // default bug reporter must not crash the test in that case.
    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(
            HISTOGRAM_WITHOUT_FILLER, 5_000_000L, FILLER_PATTERN, BugReporter.defaultInstance());

    assertThat(usedBytes).isEqualTo(5_000_000L);
  }

  @Test
  public void parseUsedHeapBytes_usesCollectionUsageAndPreservesHumongousTail() throws Exception {
    String histogram =
        """
         num     #instances         #bytes  class name (module)
        -------------------------------------------------------
           1:        123456      172193632  jdk.internal.vm.FillerArray (java.base@21.0.8)
           2:         50000        4000000  [B (java.base@21.0.8)
        1234:             5             80  jdk.internal.vm.FillerObject (java.base@21.0.8)
        Total        173461      176193712
        """;
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();
    long continuesHumongousTailBytes = 33554432L;
    long postGcHeapUsedBytes = 176193712L + continuesHumongousTailBytes;

    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(
            histogram, postGcHeapUsedBytes, FILLER_PATTERN, bugReporter);

    bugReporter.assertNoExceptions();
    assertThat(usedBytes).isEqualTo(4000000L + continuesHumongousTailBytes);
  }

  @Test
  public void parseUsedHeapBytes_fallsBackToHistogramTotalWhenCollectionUsageUnavailable()
      throws Exception {
    String histogram =
        """
         num     #instances         #bytes  class name (module)
        -------------------------------------------------------
           1:        123456      172193632  jdk.internal.vm.FillerArray (java.base@21.0.8)
           2:         50000        4000000  [B (java.base@21.0.8)
        1234:             5             80  jdk.internal.vm.FillerObject (java.base@21.0.8)
        Total        173461      176193712
        """;
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();

    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(histogram, -1L, FILLER_PATTERN, bugReporter);

    bugReporter.assertNoExceptions();
    assertThat(usedBytes).isEqualTo(4000000L);
  }

  @Test
  public void parseUsedHeapBytes_missingTotalReturnsNegativeOneEvenWithCollectionUsage()
      throws Exception {
    String histogram =
        """
         num     #instances         #bytes  class name (module)
        -------------------------------------------------------
           1:        123456      172193632  jdk.internal.vm.FillerArray (java.base@21.0.8)
        """;
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();

    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(histogram, 200_000_000L, FILLER_PATTERN, bugReporter);

    bugReporter.assertNoExceptions();
    assertThat(usedBytes).isEqualTo(-1L);
  }

  @Test
  public void parseUsedHeapBytes_missingTotalAndNoCollectionUsageReturnsNegativeOne()
      throws Exception {
    String histogram =
        """
         num     #instances         #bytes  class name (module)
        -------------------------------------------------------
           1:        123456      172193632  jdk.internal.vm.FillerArray (java.base@21.0.8)
        """;
    RecordingBugReporter bugReporter = recordBugReportsAndReinitialize();

    long usedBytes =
        HeapOffsetHelper.parseUsedHeapBytes(histogram, -1L, FILLER_PATTERN, bugReporter);

    bugReporter.assertNoExceptions();
    assertThat(usedBytes).isEqualTo(-1L);
  }
}
