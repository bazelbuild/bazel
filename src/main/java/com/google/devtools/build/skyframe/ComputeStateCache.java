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
package com.google.devtools.build.skyframe;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.github.benmanes.caffeine.cache.RemovalCause;
import com.google.devtools.build.skyframe.SkyFunction.Environment.SkyKeyComputeState;
import java.util.function.Supplier;

/**
 * Per-evaluation store for {@link SkyKeyComputeState} instances, with separate evictable and
 * non-evictable entries per {@link SkyKey}.
 */
final class ComputeStateCache {
  private final Cache<SkyKey, SkyKeyComputeState> evictable = newCache();
  private final Cache<SkyKey, SkyKeyComputeState> nonEvictable = newCache();

  // Callers for a given SkyKey always supply the same SkyKeyComputeState subtype.
  @SuppressWarnings("unchecked")
  <T extends SkyKeyComputeState> T get(SkyKey key, Supplier<T> supplier) {
    return (T) evictable.get(key, k -> supplier.get());
  }

  // Callers for a given SkyKey always supply the same SkyKeyComputeState subtype.
  @SuppressWarnings("unchecked")
  <T extends SkyKeyComputeState> T getNonEvictable(SkyKey key, Supplier<T> supplier) {
    return (T) nonEvictable.get(key, k -> supplier.get());
  }

  boolean contains(SkyKey key) {
    return evictable.getIfPresent(key) != null || nonEvictable.getIfPresent(key) != null;
  }

  void invalidate(SkyKey key) {
    invalidateIfPresent(evictable, key);
    invalidateIfPresent(nonEvictable, key);
  }

  private static void invalidateIfPresent(Cache<SkyKey, SkyKeyComputeState> cache, SkyKey key) {
    // Check getIfPresent first because Caffeine's UnboundedLocalCache.remove unconditionally runs
    // ConcurrentHashMap.compute, which allocates and contends on an empty 16-bucket table.
    if (cache.getIfPresent(key) != null) {
      cache.invalidate(key);
    }
  }

  void dropEvictable() {
    evictable
        .asMap()
        .values()
        .removeIf(state -> !(state instanceof WorkerSkyKeyComputeState<?>));
    // Closing a worker state blocks until the interrupted worker has cleaned up, for example by
    // deleting the directory of the repo it was fetching. If the state were removed first, the
    // SkyFunction could be restarted in the meantime and start a second worker, which the cleanup
    // of the first one would then interfere with. A state that is still in the cache makes the
    // SkyFunction wait for the cleanup, and is as good as new after that.
    for (SkyKeyComputeState state : evictable.asMap().values()) {
      if (state instanceof WorkerSkyKeyComputeState<?>) {
        state.close();
      }
    }
  }

  void invalidateAll() {
    evictable.invalidateAll();
    nonEvictable.invalidateAll();
  }

  Cache<SkyKey, SkyKeyComputeState> evictableCache() {
    return evictable;
  }

  private static Cache<SkyKey, SkyKeyComputeState> newCache() {
    return Caffeine.newBuilder()
        .executor(Runnable::run) // Run the removalListener immediately in the same thread.
        .removalListener((SkyKey k, SkyKeyComputeState v, RemovalCause cause) -> v.close())
        .build();
  }
}
