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
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.Assume;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link SystemSuspensionModule}. */
@RunWith(JUnit4.class)
public final class SystemSuspensionEventTest extends BuildIntegrationTestCase {
  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder().addBlazeModule(new SystemSuspensionModule());
  }

  @Test
  public void testSuspendCounter() throws Exception {
    Assume.assumeTrue(OS.getCurrent() == OS.DARWIN);
    List<String> loggedMessages = new CopyOnWriteArrayList<>();
    Logger logger = Logger.getLogger(SystemSuspensionModule.class.getName());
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
      // Send a SIGCONT to ourselves which should cause our signal handler to fire.
      write(
          "system_suspension_event/BUILD",
          "genrule(",
          "  name = 'signal',",
          "  outs = ['signal.out'],",
          "  cmd = '/bin/kill -s CONT " + ProcessHandle.current().pid() + " > $@',",
          ")");
      buildTarget("//system_suspension_event:signal");
      assertThat(getRuntime().getBlazeModule(SystemSuspensionModule.class).suspensionEventCount())
          .isEqualTo(1);
      assertThat(loggedMessages).contains("SystemSuspensionEvent: Signal SIGCONT");
    } finally {
      logger.removeHandler(handler);
    }
  }
}
