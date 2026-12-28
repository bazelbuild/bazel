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

import com.google.devtools.build.lib.actions.LocalHostCapacity;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.common.options.Options;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link ExecutionOptions#getLocalResources}. */
@RunWith(JUnit4.class)
public class LocalResourcesTest {

  private static final double TOLERANCE_MB = 0.01;

  private static double defaultMemoryMb(double hostMemoryMb, double maxHeapMb) {
    return ExecutionOptions.defaultLocalMemoryMb(
        hostMemoryMb, maxHeapMb, /* memoryLoadScheduling= */ false);
  }

  private static double memoryMb(String... args) throws Exception {
    return Options.parse(ExecutionOptions.class, args)
        .getOptions()
        .getLocalResources()
        .get(ResourceSet.MEMORY);
  }

  @Test
  public void defaultMemory_defaultHeap_isUsualShare() {
    assertThat(defaultMemoryMb(16000, 4000)).isWithin(TOLERANCE_MB).of(10720);
  }

  @Test
  public void defaultMemory_largeHeap_isWhatTheHeapLeaves() {
    assertThat(defaultMemoryMb(16000, 8000)).isWithin(TOLERANCE_MB).of(8000);
  }

  @Test
  public void defaultMemory_hugeHeap_keepsMinimum() {
    assertThat(defaultMemoryMb(16000, 15000)).isWithin(TOLERANCE_MB).of(5280);
    assertThat(defaultMemoryMb(16000, 32000)).isWithin(TOLERANCE_MB).of(5280);
  }

  @Test
  public void defaultMemory_memoryLoadScheduling_ignoresHeap() {
    assertThat(
            ExecutionOptions.defaultLocalMemoryMb(16000, 8000, /* memoryLoadScheduling= */ true))
        .isWithin(TOLERANCE_MB)
        .of(10720);
  }

  @Test
  public void defaultMemory_usesHostMemoryAndHeapOfThisJvm() throws Exception {
    double hostMemoryMb = LocalHostCapacity.getLocalHostCapacity().getMemoryMb();
    double maxHeapMb = Runtime.getRuntime().maxMemory() / (1024.0 * 1024.0);

    assertThat(memoryMb()).isWithin(TOLERANCE_MB).of(defaultMemoryMb(hostMemoryMb, maxHeapMb));
    assertThat(memoryMb("--experimental_memory_load_scheduling"))
        .isWithin(TOLERANCE_MB)
        .of(.67 * hostMemoryMb);
  }

  @Test
  public void explicitMemory_isKept() throws Exception {
    double hostMemoryMb = LocalHostCapacity.getLocalHostCapacity().getMemoryMb();

    assertThat(memoryMb("--local_resources=memory=123456789")).isEqualTo(123456789);
    assertThat(memoryMb("--local_resources=memory=HOST_RAM*.9")).isWithin(1).of(.9 * hostMemoryMb);
  }
}
