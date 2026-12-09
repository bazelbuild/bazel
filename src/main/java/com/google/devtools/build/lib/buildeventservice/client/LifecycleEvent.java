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

import java.time.Instant;

/** A lifecycle event. */
public sealed interface LifecycleEvent {
  /** The time at which the event occurred. */
  Instant eventTime();

  /** The status of an invocation. */
  enum InvocationStatus {
    /** No information is available about the invocation status. */
    UNKNOWN,
    /** The invocation succeeded. */
    SUCCEEDED,
    /** The invocation failed. */
    FAILED,
  }

  /** The lifecycle event signalling that the build was enqueued. */
  record BuildEnqueued(Instant eventTime) implements LifecycleEvent {
    public BuildEnqueued {
      checkNotNull(eventTime, "eventTime");
    }
  }

  /** The lifecycle event signalling that the invocation was started. */
  record InvocationStarted(Instant eventTime) implements LifecycleEvent {
    public InvocationStarted {
      checkNotNull(eventTime, "eventTime");
    }
  }

  /**
   * The lifecycle event signalling that the invocation was finished.
   *
   * @param status the invocation status
   */
  record InvocationFinished(Instant eventTime, InvocationStatus status) implements LifecycleEvent {
    public InvocationFinished {
      checkNotNull(eventTime, "eventTime");
      checkNotNull(status, "status");
    }
  }

  /**
   * The lifecycle event signalling that the build was finished.
   *
   * @param status the invocation status
   */
  record BuildFinished(Instant eventTime, InvocationStatus status) implements LifecycleEvent {
    public BuildFinished {
      checkNotNull(eventTime, "eventTime");
      checkNotNull(status, "status");
    }
  }
}
