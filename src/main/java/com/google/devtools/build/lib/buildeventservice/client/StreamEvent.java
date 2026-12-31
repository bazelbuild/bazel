// Copyright 2024 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.buildeventservice.client;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.protobuf.ByteString;
import java.time.Instant;

/** An event sent over a {@link BuildEventServiceClient.StreamContext}. */
public sealed interface StreamEvent {
  /** The time at which the event occurred. */
  Instant eventTime();

  /** The sequence number of the event. */
  long sequenceNumber();

  /**
   * An event containing a {@link BuildEventStreamProtos.BuildEvent}.
   *
   * @param payload the {@link BuildEventStreamProtos.BuildEvent} in wire format
   */
  record BazelEvent(Instant eventTime, long sequenceNumber, ByteString payload)
      implements StreamEvent {
    public BazelEvent {
      checkNotNull(eventTime, "eventTime");
      checkNotNull(payload, "payload");
    }
  }

  /** An event signalling the end of the stream. */
  record StreamFinished(Instant eventTime, long sequenceNumber) implements StreamEvent {
    public StreamFinished {
      checkNotNull(eventTime, "eventTime");
    }
  }
}
