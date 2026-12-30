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

import com.google.common.base.Throwables;
import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.buildeventstream.BuildEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId;
import com.google.devtools.build.lib.buildeventstream.GenericBuildEvent;
import com.google.devtools.build.lib.causes.Cause;
import com.google.devtools.build.lib.causes.LoadingFailedCause;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.packages.NoSuchTargetException;
import com.google.devtools.build.lib.packages.TargetNotInScopeException;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import java.util.Collection;

/**
 * Event indicating that a target refers to a label whose package was loaded, but doesn't have such
 * a target.
 *
 * <p>This can be posted several times for a label, but the build event stream only has the first of
 * these events. So the message and the failure detail must not name the target that has the
 * reference.
 */
public record MissingTargetEvent(Label label, String message, FailureDetail failureDetail)
    implements BuildEvent {

  public MissingTargetEvent {
    // The location, if there is one, is that of a target that has the reference.
    failureDetail = failureDetail.toBuilder().clearLocation().build();
  }

  /**
   * Posts an event if {@code e}, the error for a reference to a label, or one of its causes says
   * that the target doesn't exist.
   *
   * <p>If a configured target failed, this posts an event for each missing target among its root
   * causes. Skyframe doesn't pass on the events of configured targets to nodes of other kinds, such
   * as platforms and toolchain resolution, so these have to post them again.
   */
  public static void maybePost(ExtendedEventHandler handler, Throwable e) {
    for (Throwable cause : Throwables.getCausalChain(e)) {
      if (cause instanceof NoSuchTargetException noSuchTarget
          && !(cause instanceof TargetNotInScopeException)
          && !noSuchTarget.hasTarget()
          && noSuchTarget.getLabel() != null) {
        handler.post(
            new MissingTargetEvent(
                noSuchTarget.getLabel(),
                noSuchTarget.getMessage(),
                noSuchTarget.getDetailedExitCode().getFailureDetail()));
        return;
      }
      if (cause instanceof ConfiguredValueCreationException configuredTargetError) {
        for (Cause rootCause : configuredTargetError.getRootCauses().toList()) {
          FailureDetail detail = rootCause.getDetailedExitCode().getFailureDetail();
          if (rootCause instanceof LoadingFailedCause
              && detail != null
              && detail.getPackageLoading().getCode() == PackageLoading.Code.TARGET_MISSING) {
            handler.post(new MissingTargetEvent(rootCause.getLabel(), detail.getMessage(), detail));
          }
        }
        return;
      }
    }
  }

  @Override
  public BuildEventId getEventId() {
    // This needs to match LoadingFailedCause.getIdProto.
    return BuildEventIdUtil.unconfiguredLabelId(label);
  }

  @Override
  public Collection<BuildEventId> getChildrenEvents() {
    return ImmutableList.of();
  }

  @Override
  public BuildEventStreamProtos.BuildEvent asStreamProto(BuildEventContext context) {
    return GenericBuildEvent.protoChaining(this)
        .setAborted(
            BuildEventStreamProtos.Aborted.newBuilder()
                .setReason(BuildEventStreamProtos.Aborted.AbortReason.LOADING_FAILURE)
                .setDescription(message)
                .setFailureDetail(failureDetail))
        .build();
  }

  /** The error stays in Skyframe, so a later command that finds the reference must report it too. */
  @Override
  public boolean storeForReplay() {
    return true;
  }
}
