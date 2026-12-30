// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.analysis;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil.configurationId;
import static java.util.stream.Collectors.groupingBy;
import static java.util.stream.Collectors.joining;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.SetMultimap;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.buildeventstream.AbortedEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.Aborted.AbortReason;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId;
import com.google.devtools.build.lib.buildeventstream.GenericBuildEvent;
import com.google.devtools.build.lib.causes.Cause;
import com.google.devtools.build.lib.causes.LoadingFailedCause;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.skyframe.AspectKeyCreator.AspectKey;
import com.google.devtools.build.lib.skyframe.ConfiguredTargetKey;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.Set;
import javax.annotation.Nullable;

/**
 * This event is fired during the build, when it becomes known that the analysis of a top-level
 * target cannot be completed because of an error in one of its dependencies.
 */
public class AnalysisFailureEvent implements BuildEvent {
  private final ConfiguredTargetKey failedTarget;
  @Nullable private final AspectKey failedAspect;
  /**
   * True if the target is configured.
   *
   * <p>The configuration of a target is undefined until its analysis is complete so this is often
   * false, but true for aspects and action conflict errors, both of which occur after the
   * configuration is determined.
   */
  private final boolean isConfigured;

  private final NestedSet<Cause> rootCauses;

  @Nullable private final FailureDetail failureDetail;

  public static AnalysisFailureEvent whileAnalyzingTarget(
      ConfiguredTargetKey failedTarget,
      NestedSet<Cause> rootCauses,
      @Nullable FailureDetail failureDetail) {
    return new AnalysisFailureEvent(
        failedTarget,
        /* failedAspect= */ null,
        /* isConfigured= */ false,
        rootCauses,
        failureDetail);
  }

  public static AnalysisFailureEvent incompatibleTarget(
      ConfiguredTargetKey failedTarget, FailureDetail failureDetail) {
    return new AnalysisFailureEvent(
        failedTarget,
        /* failedAspect= */ null,
        /* isConfigured= */ true,
        NestedSetBuilder.emptySet(Order.STABLE_ORDER),
        failureDetail);
  }

  public static AnalysisFailureEvent actionConflict(
      ActionLookupKey failedTarget, NestedSet<Cause> rootCauses, FailureDetail failureDetail) {
    Preconditions.checkArgument(
        failedTarget instanceof ConfiguredTargetKey || failedTarget instanceof AspectKey);
    if (failedTarget instanceof ConfiguredTargetKey) {
      return new AnalysisFailureEvent(
          (ConfiguredTargetKey) failedTarget,
          /* failedAspect= */ null,
          /* isConfigured= */ true,
          rootCauses,
          failureDetail);
    }
    AspectKey failedAspect = (AspectKey) failedTarget;
    return new AnalysisFailureEvent(
        failedAspect.getBaseConfiguredTargetKey(),
        failedAspect,
        /* isConfigured= */ true,
        rootCauses,
        failureDetail);
  }

  private AnalysisFailureEvent(
      ConfiguredTargetKey failedTarget,
      @Nullable AspectKey failedAspect,
      boolean isConfigured,
      NestedSet<Cause> rootCauses,
      @Nullable FailureDetail failureDetail) {
    this.failedTarget = failedTarget;
    this.failedAspect = failedAspect;
    this.isConfigured = isConfigured;
    this.rootCauses = rootCauses;
    this.failureDetail = failureDetail;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("failedAspect", failedAspect)
        .add("failedTarget", failedTarget)
        .add("isConfigured", isConfigured)
        .toString();
  }

  public ConfiguredTargetKey getFailedTarget() {
    return failedTarget;
  }

  @Nullable
  public AspectKey getFailedAspect() {
    return failedAspect;
  }

  @VisibleForTesting
  @Nullable
  BuildEventId getConfigurationId() {
    return isConfigured ? configurationId(failedTarget.getConfigurationKey()) : null;
  }

  public NestedSet<Cause> getRootCauses() {
    return rootCauses;
  }

  /** Returns one event for each root cause id that isn't in {@code postedEvents}. */
  public ImmutableList<AbortedEvent> getMissingRootCauseEvents(Set<BuildEventId> postedEvents) {
    return rootCauses.toList().stream()
        .filter(cause -> !postedEvents.contains(cause.getIdProto()))
        .collect(groupingBy(Cause::getIdProto, LinkedHashMap::new, toImmutableList()))
        .values()
        .stream()
        .map(this::createRootCauseEvent)
        .collect(toImmutableList());
  }

  private AbortedEvent createRootCauseEvent(ImmutableList<Cause> causesWithSameId) {
    ImmutableList<FailureDetail> details =
        causesWithSameId.stream()
            .map(cause -> cause.getDetailedExitCode().getFailureDetail())
            .collect(toImmutableList());
    Cause firstCause = causesWithSameId.getFirst();
    return new AbortedEvent(
        firstCause.getIdProto(),
        firstCause instanceof LoadingFailedCause
            ? AbortReason.LOADING_FAILURE
            : AbortReason.ANALYSIS_FAILURE,
        details.stream().map(FailureDetail::getMessage).distinct().collect(joining("\n")),
        details.contains(failureDetail) ? failureDetail : details.getFirst());
  }

  /**
   * Leaves out the message if the event of a dependency has it, since many targets can fail with
   * the same error. It stays if the other fields don't tell which event has it.
   */
  public AnalysisFailureEvent withoutMessageOfDependency(
      SetMultimap<BuildEventId, String> rootCauseMessages) {
    if (failureDetail == null) {
      return this;
    }
    String message = failureDetail.getMessage();
    boolean dependencyHasMessage = false;
    for (Cause cause : rootCauses.toList()) {
      FailureDetail causeDetail = cause.getDetailedExitCode().getFailureDetail();
      if (!failedTarget.getLabel().equals(cause.getLabel())
          && rootCauseMessages.get(cause.getIdProto()).equals(ImmutableSet.of(message))) {
        dependencyHasMessage = true;
      } else if (!causeDetail.getMessage().equals(message)
          && causeDetail.toBuilder().setMessage(message).build().equals(failureDetail)) {
        return this;
      }
    }
    if (!dependencyHasMessage) {
      return this;
    }
    return new AnalysisFailureEvent(
        failedTarget,
        failedAspect,
        isConfigured,
        rootCauses,
        failureDetail.toBuilder().clearMessage().build());
  }

  @Nullable
  public FailureDetail getFailureDetail() {
    return failureDetail;
  }

  @Override
  public BuildEventId getEventId() {
    Label label = failedTarget.getLabel();
    if (!isConfigured) {
      return BuildEventIdUtil.targetConfigured(label);
    }
    if (failedAspect == null) {
      return BuildEventIdUtil.targetCompleted(
          label, configurationId(failedTarget.getConfigurationKey()));
    }
    return BuildEventIdUtil.aspectCompleted(
        label, configurationId(failedAspect.getConfigurationKey()), failedAspect.getAspectName());
  }

  @Override
  public Collection<BuildEventId> getChildrenEvents() {
    // Several root causes can have the same id.
    return rootCauses.toList().stream()
        .map(Cause::getIdProto)
        .distinct()
        .collect(toImmutableList());
  }

  @Override
  public BuildEventStreamProtos.BuildEvent asStreamProto(BuildEventContext converters) {
    BuildEventStreamProtos.Aborted.Builder aborted =
        BuildEventStreamProtos.Aborted.newBuilder().setReason(AbortReason.ANALYSIS_FAILURE);
    if (failureDetail != null) {
      aborted.setFailureDetail(failureDetail);
    }
    return GenericBuildEvent.protoChaining(this).setAborted(aborted).build();
  }
}
