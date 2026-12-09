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
package com.google.devtools.build.lib.skyframe.serialization.analysis;

import static com.google.common.base.Preconditions.checkArgument;
import static java.util.Objects.requireNonNull;

import com.google.common.collect.ImmutableMap;
import com.google.common.collect.Maps;
import com.google.devtools.build.lib.skyframe.serialization.analysis.proto.MissReason;
import com.google.protobuf.ByteString;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.Objects;
import javax.annotation.Nullable;

/** The result of a remote analysis cache lookup. */
public final class LookupResult {
  private static final ImmutableMap<MissReason, LookupResult> MISS_INSTANCES;

  static {
    EnumMap<MissReason, LookupResult> instances = new EnumMap<>(MissReason.class);
    for (MissReason reason : EnumSet.allOf(MissReason.class)) {
      instances.put(reason, new LookupResult(null, null, reason));
    }
    MISS_INSTANCES = Maps.immutableEnumMap(instances);
  }

  /** Returns the canonical cache-miss result for {@code missReason}. */
  public static LookupResult forMiss(MissReason missReason) {
    return MISS_INSTANCES.get(requireNonNull(missReason));
  }

  /** Returns a cache-hit result for {@code value} without an invalidation fingerprint. */
  public static LookupResult forHit(ByteString value) {
    return forHit(value, /* invalidationFingerprint= */ null);
  }

  /** Returns a cache-hit result for {@code value} and optional {@code invalidationFingerprint}. */
  public static LookupResult forHit(
      ByteString value, @Nullable ByteString invalidationFingerprint) {
    checkArgument(!requireNonNull(value).isEmpty(), "value must be non-empty");
    checkArgument(
        invalidationFingerprint == null || !invalidationFingerprint.isEmpty(),
        "invalidationFingerprint must be null or non-empty");
    return new LookupResult(value, invalidationFingerprint, MissReason.MISS_REASON_UNSPECIFIED);
  }

  @Nullable private final ByteString value;
  @Nullable private final ByteString invalidationFingerprint;
  private final MissReason missReason;

  private LookupResult(
      @Nullable ByteString value,
      @Nullable ByteString invalidationFingerprint,
      MissReason missReason) {
    this.value = value;
    this.invalidationFingerprint = invalidationFingerprint;
    this.missReason = missReason;
  }

  /** The serialized SkyValue, or null if the lookup missed. */
  @Nullable
  public ByteString value() {
    return value;
  }

  /** The invalidation fingerprint of the node, or null if missing. */
  @Nullable
  public ByteString invalidationFingerprint() {
    return invalidationFingerprint;
  }

  /** The reason for a cache miss, or {@link MissReason#MISS_REASON_UNSPECIFIED} on hit. */
  public MissReason missReason() {
    return missReason;
  }

  @Override
  public boolean equals(Object obj) {
    if (this == obj) {
      return true;
    }
    if (!(obj instanceof LookupResult other)) {
      return false;
    }
    return Objects.equals(value, other.value)
        && Objects.equals(invalidationFingerprint, other.invalidationFingerprint)
        && missReason == other.missReason;
  }

  @Override
  public int hashCode() {
    return Objects.hash(value, invalidationFingerprint, missReason);
  }

  @Override
  public String toString() {
    return "LookupResult[value="
        + value
        + ", invalidationFingerprint="
        + invalidationFingerprint
        + ", missReason="
        + missReason
        + "]";
  }
}
