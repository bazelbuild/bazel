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
package com.google.devtools.build.lib.remote;

import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.profiler.JsonProfile;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.TraceEvent;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.UUID;

/** Trace of a remote operation, including tasks that briefly share a callback thread. */
record RemoteTrace(JsonProfile profile) {
  @FunctionalInterface
  interface Recording {
    void run(Profiler profiler) throws IOException, InterruptedException;
  }

  static RemoteTrace record(Recording work) throws IOException, InterruptedException {
    var trace = new ByteArrayOutputStream();
    var profiler = Profiler.instance();
    profiler.start(
        ImmutableSet.of(ProfilerTask.INFO),
        trace,
        Profiler.Format.JSON_TRACE_FILE_FORMAT,
        "output_base",
        UUID.randomUUID(),
        /* recordAllDurations= */ true,
        BlazeClock.instance(),
        BlazeClock.nanoTime(),
        /* slimProfile= */ false,
        /* slimProfileSizeLimit= */ -1,
        /* includePrimaryOutput= */ false,
        /* includeTargetLabel= */ false,
        /* includeConfiguration= */ false,
        /* collectTaskHistograms= */ false);
    try {
      work.run(profiler);
    } finally {
      profiler.stop();
      profiler.clear();
    }

    var profile = new JsonProfile(new ByteArrayInputStream(trace.toByteArray()));
    return new RemoteTrace(profile);
  }

  long laneOf(String name) {
    return profile.getTraceEvents().stream()
        .filter(e -> e.name().equals(name))
        .mapToLong(TraceEvent::threadId)
        .findFirst()
        .orElseThrow();
  }
}
