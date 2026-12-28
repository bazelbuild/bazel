// Copyright 2025 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import com.google.common.base.MoreObjects;
import com.google.devtools.build.lib.skyframe.serialization.FrontierNodeVersion;
import java.util.Objects;
import javax.annotation.Nullable;

/**
 * Immutable snapshot of the workspace and configuration state under which deserialized Skyframe
 * nodes in memory were validated.
 *
 * <p>Persists on the Bazel server across invocations until reset, and is replaced right after
 * invalidation checks run so later builds compare against the state used for any newly deserialized
 * nodes.
 */
public final class RemoteAnalysisCachingServerState {

  @Nullable private final FrontierNodeVersion latestInvocationVersion;

  @Nullable private final ClientId latestInvocationClientId;

  @Nullable private final String latestInvocationUntrimmedConfigurationChecksum;

  public RemoteAnalysisCachingServerState(
      @Nullable FrontierNodeVersion version,
      @Nullable ClientId clientId,
      @Nullable String untrimmedConfigurationChecksum) {
    this.latestInvocationVersion = version;
    this.latestInvocationClientId = clientId;
    this.latestInvocationUntrimmedConfigurationChecksum = untrimmedConfigurationChecksum;
  }

  /** Returns an empty state with no recorded invocation. */
  public static RemoteAnalysisCachingServerState initializeEmpty() {
    return new RemoteAnalysisCachingServerState(
        /* version= */ null, /* clientId= */ null, /* untrimmedConfigurationChecksum= */ null);
  }

  /** Returns the {@link FrontierNodeVersion} of the recorded invocation, if any. */
  @Nullable
  public FrontierNodeVersion version() {
    return latestInvocationVersion;
  }

  /** Returns the {@link ClientId} of the recorded invocation, if any. */
  @Nullable
  public ClientId clientId() {
    return latestInvocationClientId;
  }

  /**
   * Returns the checksum of the untrimmed top-level configuration of the recorded invocation, if
   * any.
   */
  @Nullable
  public String untrimmedConfigurationChecksum() {
    return latestInvocationUntrimmedConfigurationChecksum;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (!(o instanceof RemoteAnalysisCachingServerState that)) {
      return false;
    }
    return Objects.equals(latestInvocationVersion, that.latestInvocationVersion)
        && Objects.equals(latestInvocationClientId, that.latestInvocationClientId)
        && Objects.equals(
            latestInvocationUntrimmedConfigurationChecksum,
            that.latestInvocationUntrimmedConfigurationChecksum);
  }

  @Override
  public int hashCode() {
    return Objects.hash(
        latestInvocationVersion,
        latestInvocationClientId,
        latestInvocationUntrimmedConfigurationChecksum);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("version", latestInvocationVersion)
        .add("clientId", latestInvocationClientId)
        .add("untrimmedConfigurationChecksum", latestInvocationUntrimmedConfigurationChecksum)
        .toString();
  }
}
