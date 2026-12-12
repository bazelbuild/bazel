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
import static org.junit.Assume.assumeTrue;

import com.google.devtools.build.lib.util.OS;
import com.sun.management.OperatingSystemMXBean;
import java.lang.management.ManagementFactory;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link MachineLoadProvider}. */
@RunWith(JUnit4.class)
public final class MachineLoadProviderTest {

  @Test
  public void usedMemoryBytesNative_onDarwin_isWithinPhysicalMemory() {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    OperatingSystemMXBean osBean =
        (OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

    long used = MachineLoadProvider.usedMemoryBytesNative();

    assertThat(used).isGreaterThan(0);
    assertThat(used).isLessThan(osBean.getTotalMemorySize());
  }

  @Test
  public void getCurrentMemoryUsageMb_onDarwin_usesNativeCount() {
    assumeTrue(OS.getCurrent() == OS.DARWIN);
    double nativeMb = MachineLoadProvider.usedMemoryBytesNative() / (1024.0 * 1024.0);

    double usageMb = MachineLoadProvider.instance().getCurrentMemoryUsageMb();

    // The two readings are taken moments apart, so allow for memory changing in between.
    assertThat(usageMb).isWithin(1024).of(nativeMb);
  }
}
