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

import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.errorprone.annotations.ThreadSafe;

/** Responsible for driving {@link SystemMemoryPressureMonitor} during commands. */
@ThreadSafe
public final class SystemMemoryPressureModule extends BlazeModule {

  public SystemMemoryPressureModule() {}

  @Override
  public synchronized void beforeCommand(CommandEnvironment env) {
    SystemMemoryPressureMonitor.getInstance().startCommand();
  }

  @Override
  public synchronized void afterCommand() {
    SystemMemoryPressureMonitor.getInstance().stopCommand();
  }

  public SystemMemoryPressureMonitor.Stats stats() {
    return SystemMemoryPressureMonitor.getInstance().stats();
  }
}
