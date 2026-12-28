// Copyright 2021 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.platform;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.runfiles.Runfiles;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.Assume;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link SystemMemoryPressureModule} by sending fake notifications. */
@RunWith(JUnit4.class)
public final class SystemMemoryPressureEventTest extends BuildIntegrationTestCase {
  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder().addBlazeModule(new SystemMemoryPressureModule());
  }

  @Test
  @SuppressWarnings("deprecation") // Runfiles.create() is used in upstream Bazel tests.
  public void testMemoryPressure() throws Exception {
    Assume.assumeTrue(OS.getCurrent() == OS.DARWIN);
    List<String> loggedMessages = new CopyOnWriteArrayList<>();
    Logger logger = Logger.getLogger(SystemMemoryPressureMonitor.class.getName());
    Handler handler =
        new Handler() {
          @Override
          public void publish(LogRecord record) {
            loggedMessages.add(record.getMessage());
          }

          @Override
          public void flush() {}

          @Override
          public void close() {}
        };
    logger.addHandler(handler);
    try {
      Runfiles runfiles = Runfiles.create();
      String notifierFilePath =
          runfiles.rlocation(
              "io_bazel/src/test/java/com/google/devtools/build/lib/platform/darwin/notifier");
      write(
          "system_memory_pressure_event/BUILD",
          "genrule(",
          "  name = 'fire_memory_pressure_notifications',",
          "  outs = ['fire_memory_pressure_notifications.out'],",
          "  cmd = '"
              + notifierFilePath
              + " com.google.bazel.test.memorypressurelevel 0 > $@ && ' + ",
          "        '"
              + notifierFilePath
              + " com.google.bazel.test.memorypressurelevel 1 >> $@ && ' + ",
          "        '" + notifierFilePath + " com.google.bazel.test.memorypressurelevel 2 >> $@',",
          ")");
      buildTarget("//system_memory_pressure_event:fire_memory_pressure_notifications");
      SystemMemoryPressureMonitor.Stats stats =
          getRuntime().getBlazeModule(SystemMemoryPressureModule.class).stats();
      assertThat(stats.normalCount()).isGreaterThan(0);
      assertThat(stats.warningCount()).isGreaterThan(0);
      assertThat(stats.criticalCount()).isGreaterThan(0);
      assertThat(loggedMessages)
          .containsAtLeast(
              "SystemMemoryPressureEvent: Normal",
              "SystemMemoryPressureEvent: Warning",
              "SystemMemoryPressureEvent: Critical");
    } finally {
      logger.removeHandler(handler);
    }
  }
}
