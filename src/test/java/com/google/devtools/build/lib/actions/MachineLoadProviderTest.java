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

import com.google.devtools.build.lib.testutil.ManualClock;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link MachineLoadProvider}. */
@RunWith(JUnit4.class)
public final class MachineLoadProviderTest {
  private static final int CPUS = Runtime.getRuntime().availableProcessors();

  private final ManualClock clock = new ManualClock();
  private double load;
  private final MachineLoadProvider provider = new MachineLoadProvider(() -> load, clock);

  private double sample(long millis, double load) {
    advance(millis, load);
    return provider.sampleCpuUsage();
  }

  private void advance(long millis, double load) {
    clock.advanceMillis(millis);
    this.load = load;
  }

  @Test
  public void getCurrentCpuUsage_includesSamplesSincePreviousCall() {
    assertThat(sample(200, 0.25)).isEqualTo(0.25 * CPUS);
    assertThat(sample(799, 1.0)).isEqualTo(1.0 * CPUS);
    advance(1, 0.0);
    assertThat(provider.getCurrentCpuUsage()).isWithin(1e-9).of(0.849 * CPUS);

    advance(1000, 0.5);
    assertThat(provider.getCurrentCpuUsage()).isWithin(1e-9).of(0.5 * CPUS);
  }

  @Test
  public void getCurrentCpuUsage_skipsInvalidSamples() {
    assertThat(sample(100, 0.5)).isEqualTo(0.5 * CPUS);
    assertThat(sample(100, Double.NaN)).isEqualTo(0.0);
    advance(100, -1);
    assertThat(provider.getCurrentCpuUsage()).isWithin(1e-9).of(0.5 * CPUS);

    advance(100, Double.NaN);
    assertThat(provider.getCurrentCpuUsage()).isLessThan(0.0);
  }

  @Test
  public void jdkRaceIsNoSample() {
    MachineLoadProvider failing =
        new MachineLoadProvider(
            () -> {
              throw new NullPointerException();
            },
            clock);
    clock.advanceMillis(100);

    assertThat(failing.sampleCpuUsage()).isEqualTo(0.0);
    assertThat(failing.getCurrentCpuUsage()).isLessThan(0.0);
  }
}
