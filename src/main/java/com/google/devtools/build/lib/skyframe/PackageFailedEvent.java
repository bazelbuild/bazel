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
import com.google.devtools.build.lib.buildeventstream.BuildEvent;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventIdUtil;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos.BuildEventId;
import com.google.devtools.build.lib.buildeventstream.GenericBuildEvent;
import com.google.devtools.build.lib.cmdline.PackageIdentifier;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import java.util.Collection;
import javax.annotation.Nullable;

/** Event indicating that a package couldn't be loaded, or was loaded with errors. */
record PackageFailedEvent(
    PackageIdentifier packageId, String message, @Nullable FailureDetail failureDetail)
    implements BuildEvent {

  @Override
  public BuildEventId getEventId() {
    return BuildEventIdUtil.packageId(packageId);
  }

  @Override
  public Collection<BuildEventId> getChildrenEvents() {
    return ImmutableList.of();
  }

  @Override
  public BuildEventStreamProtos.BuildEvent asStreamProto(BuildEventContext context) {
    BuildEventStreamProtos.Aborted.Builder aborted =
        BuildEventStreamProtos.Aborted.newBuilder()
            .setReason(BuildEventStreamProtos.Aborted.AbortReason.LOADING_FAILURE)
            .setDescription(message);
    if (failureDetail != null) {
      aborted.setFailureDetail(failureDetail);
    }
    return GenericBuildEvent.protoChaining(this).setAborted(aborted).build();
  }

  /** The error stays in Skyframe, so a later command that needs the package must report it too. */
  @Override
  public boolean storeForReplay() {
    return true;
  }
}
