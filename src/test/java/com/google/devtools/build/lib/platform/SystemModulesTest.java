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

package com.google.devtools.build.lib.platform;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.devtools.build.lib.platform.SystemMemoryPressureMonitor.Level;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for the platform system monitoring modules. */
@RunWith(JUnit4.class)
public final class SystemModulesTest {

  @Test
  public void testSuspensionModule_countsAndResetsAcrossCommands() {
    SystemSuspensionModule module = new SystemSuspensionModule();

    // Idle callbacks do not count before beforeCommand.
    module.suspendCallback(1);
    assertThat(module.suspensionEventCount()).isEqualTo(0);

    module.beforeCommand(null);
    module.suspendCallback(0);
    module.suspendCallback(1);
    module.suspendCallback(2);
    module.suspendCallback(3);
    assertThat(module.suspensionEventCount()).isEqualTo(4);
    assertThrows(IllegalStateException.class, () -> module.suspendCallback(99));

    module.afterCommand();
    module.suspendCallback(1);
    assertThat(module.suspensionEventCount()).isEqualTo(4);

    module.beforeCommand(null);
    assertThat(module.suspensionEventCount()).isEqualTo(0);
    module.afterCommand();
  }

  @Test
  public void testThermalModule_tracksCountsAndBoundsAndResets() {
    SystemThermalModule module = new SystemThermalModule();

    // Nominal initial value records bounds but does not count as an anomaly.
    module.startCommand(0);
    assertThat(module.stats()).isEqualTo(new SystemThermalModule.Stats(0, 0, 0));

    module.thermalCallback(50);
    module.thermalCallback(90);
    module.thermalCallback(0);
    assertThat(module.stats()).isEqualTo(new SystemThermalModule.Stats(3, 90, 0));
    module.afterCommand();

    // Non-nominal initial value counts as an anomaly and resets previous command's state.
    module.startCommand(33);
    assertThat(module.stats()).isEqualTo(new SystemThermalModule.Stats(1, 33, 33));
    module.afterCommand();
  }

  @Test
  public void testLoadAdvisoryModule_tracksCountsAndBoundsAndResets() {
    SystemLoadAdvisoryModule module = new SystemLoadAdvisoryModule();

    module.startCommand(0);
    assertThat(module.stats()).isEqualTo(new SystemLoadAdvisoryModule.Stats(0, 0, 0));

    module.systemLoadAdvisoryCallback(25);
    module.systemLoadAdvisoryCallback(75);
    assertThat(module.stats()).isEqualTo(new SystemLoadAdvisoryModule.Stats(2, 75, 0));
    module.afterCommand();

    module.startCommand(25);
    assertThat(module.stats()).isEqualTo(new SystemLoadAdvisoryModule.Stats(1, 25, 25));
    module.afterCommand();
  }

  @Test
  public void testMemoryPressureModule_tracksLevelsAndLogs() {
    SystemMemoryPressureModule module = new SystemMemoryPressureModule();
    SystemMemoryPressureMonitor monitor = SystemMemoryPressureMonitor.getInstance();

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
      monitor.startCommand(0);
      assertThat(module.stats()).isEqualTo(new SystemMemoryPressureMonitor.Stats(0, 0, 0));

      monitor.memoryPressureCallback(0);
      monitor.memoryPressureCallback(1);
      monitor.memoryPressureCallback(2);
      assertThat(module.stats()).isEqualTo(new SystemMemoryPressureMonitor.Stats(1, 1, 1));
      module.afterCommand();

      assertThat(loggedMessages)
          .containsAtLeast(
              "SystemMemoryPressureEvent: Normal",
              "SystemMemoryPressureEvent: Warning",
              "SystemMemoryPressureEvent: Critical");

      monitor.startCommand(1);
      assertThat(module.stats()).isEqualTo(new SystemMemoryPressureMonitor.Stats(0, 1, 0));
      assertThat(Level.fromInt(1)).isEqualTo(Level.WARNING);
    } finally {
      monitor.startCommand(0);
      module.afterCommand();
      logger.removeHandler(handler);
    }
  }

  @Test
  public void testDiskSpaceModule_countsLevelsAndResets() {
    SystemDiskSpaceModule module = new SystemDiskSpaceModule();

    module.beforeCommand(null);
    module.diskSpaceCallback(0);
    module.diskSpaceCallback(1);
    module.diskSpaceCallback(1);
    assertThat(module.stats()).isEqualTo(new SystemDiskSpaceModule.Stats(1, 2));
    assertThat(module.stats().totalCount()).isEqualTo(3);
    assertThrows(IllegalStateException.class, () -> module.diskSpaceCallback(42));
    module.afterCommand();

    module.beforeCommand(null);
    assertThat(module.stats()).isEqualTo(SystemDiskSpaceModule.Stats.EMPTY);
    module.afterCommand();
  }

  @Test
  public void testCPUSpeedModule_tracksCountsAndBoundsAndIgnoresErrors() {
    SystemCPUSpeedModule module = new SystemCPUSpeedModule();

    // 100% initial speed or -1 (unsupported/error) does not record an event.
    module.startCommand(100);
    assertThat(module.stats()).isEqualTo(SystemCPUSpeedModule.Stats.EMPTY);
    module.cpuSpeedCallback(-1);
    assertThat(module.stats()).isEqualTo(SystemCPUSpeedModule.Stats.EMPTY);
    assertThrows(IllegalArgumentException.class, () -> module.cpuSpeedCallback(0));
    assertThrows(IllegalArgumentException.class, () -> module.cpuSpeedCallback(101));
    module.afterCommand();

    // Non-100 initial speed records once and updates bounds.
    module.startCommand(80);
    module.cpuSpeedCallback(40);
    module.cpuSpeedCallback(100);
    assertThat(module.stats()).isEqualTo(new SystemCPUSpeedModule.Stats(3, 100, 40));
    module.afterCommand();
  }
}
