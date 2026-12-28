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
package com.google.devtools.build.lib.actions;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.jni.JniLoader;
import com.google.devtools.build.lib.util.OS;
import com.sun.management.OperatingSystemMXBean;
import java.lang.management.ManagementFactory;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link MachineLoadProvider}. */
@RunWith(JUnit4.class)
public final class MachineLoadProviderTest {

  private static final OperatingSystemMXBean osBean =
      (OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

  @Test
  public void getCurrentMemoryUsageMb_withinSystemRamBounds() {
    double usageMb = MachineLoadProvider.instance().getCurrentMemoryUsageMb();
    double totalMb = osBean.getTotalMemorySize() / (1024.0 * 1024.0);

    assertThat(usageMb).isGreaterThan(0.0);
    assertThat(usageMb).isAtMost(totalMb);
  }

  @Test
  public void getDarwinMemoryUsageBytesNative_returnsValidUsageOnMacOs() {
    if (OS.getCurrent() != OS.DARWIN) {
      return;
    }

    assertThat(JniLoader.getJniLoadError()).isNull();
    long usedBytes = MachineLoadProvider.getDarwinMemoryUsageBytesNative();
    long totalBytes = osBean.getTotalMemorySize();

    assertThat(usedBytes).isGreaterThan(0L);
    assertThat(usedBytes).isAtMost(totalBytes);
  }
}
