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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkNotNull;

import com.google.auto.value.AutoBuilder;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.protobuf.Any;
import com.google.protobuf.ByteString;
import javax.annotation.Nullable;

/** Context for a build command. */
public record CommandContext(
    String buildId,
    String invocationId,
    int attemptNumber,
    ImmutableSet<String> keywords,
    @Nullable String projectId,
    boolean checkPrecedingLifecycleEvents,
    @Nullable ByteString publishToken,
    ImmutableList<Any> streamMetadata) {

  /** Expected byte length of a per-build publish token. */
  public static final int PUBLISH_TOKEN_LENGTH = 32;

  public CommandContext {
    checkNotNull(buildId, "buildId");
    checkNotNull(invocationId, "invocationId");
    checkNotNull(keywords, "keywords");
    checkArgument(attemptNumber >= 1, "attemptNumber must be >= 1");
    if (publishToken != null) {
      checkArgument(
          publishToken.size() == PUBLISH_TOKEN_LENGTH,
          "publishToken must be %s bytes, got %s",
          PUBLISH_TOKEN_LENGTH,
          publishToken.size());
    }
    checkNotNull(streamMetadata, "streamMetadata");
  }

  @Override
  public String toString() {
    return "CommandContext["
        + "buildId="
        + buildId
        + ", invocationId="
        + invocationId
        + ", attemptNumber="
        + attemptNumber
        + ", keywords="
        + keywords
        + ", projectId="
        + projectId
        + ", checkPrecedingLifecycleEvents="
        + checkPrecedingLifecycleEvents
        + ", publishToken="
        + (publishToken != null ? "<REDACTED>" : "null")
        + ", streamMetadata="
        + streamMetadata
        + "]";
  }

  public static Builder builder() {
    return new AutoBuilder_CommandContext_Builder().setStreamMetadata(ImmutableList.of());
  }

  /** Builder for {@link CommandContext}. */
  @AutoBuilder
  public abstract static class Builder {
    public abstract Builder setBuildId(String buildId);

    public abstract Builder setInvocationId(String invocationId);

    public abstract Builder setAttemptNumber(int attemptNumber);

    public abstract Builder setKeywords(ImmutableSet<String> keywords);

    public abstract Builder setProjectId(@Nullable String projectId);

    public abstract Builder setCheckPrecedingLifecycleEvents(boolean checkPrecedingLifecycleEvents);

    public abstract Builder setPublishToken(@Nullable ByteString publishToken);

    public abstract Builder setStreamMetadata(ImmutableList<Any> streamMetadata);

    public abstract CommandContext build();
  }
}
