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
package com.google.devtools.build.lib.skyframe;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildMetrics.AnalysisCacheDiscard;
import com.google.devtools.build.lib.events.ExtendedEventHandler.Postable;

/**
 * Posted when the analysis results of earlier commands are discarded.
 *
 * @param reason why they are discarded
 * @param changedOptions the sorted names of the build options whose change is the reason, without
 *     values, since these may contain secrets
 */
public record AnalysisCacheDiscardedEvent(
    AnalysisCacheDiscard.Reason reason, ImmutableList<String> changedOptions)
    implements Postable {}
