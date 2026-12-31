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

package com.google.devtools.build.lib.collect.nestedset;

import static com.google.common.base.Preconditions.checkArgument;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.base.Suppliers;
import com.google.devtools.build.lib.runtime.MemoryOptimizations;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.function.Supplier;
import net.starlark.java.eval.StarlarkValue;

/**
 * Interner for {@link NestedSet} children arrays and unowned {@link NestedSet}s.
 *
 * <p>We intern only the backing {@code Object[]} children arrays rather than the enclosing {@link
 * NestedSet} instances. {@link Depset} equality and hashing delegate directly to the underlying
 * {@link NestedSet}, which uses identity unless the set has an owner (see {@link
 * NestedSet#equals}). If {@link NestedSet} instances were interned in a bounded cache, depset
 * equality/hash comparisons in Starlark would become non-deterministic based on cache hits versus
 * evictions (b/544770151). Interning only the backing arrays achieves most of the memory savings
 * while maintaining deterministic instance identity.
 *
 * <p>{@link #internUnowned} interns singleton sets for callers that never wrap them in a {@link
 * Depset}.
 */
public final class NestedSetInterner {
  // Distinct hashes that collide in the recent region can still use different slots in
  // the reused region. These coprime sizes need under 512 KiB of compressed references.
  private static final int RECENT_SLOTS = 30_011;
  private static final int REUSED_SLOTS = 90_001;
  private static volatile Supplier<AtomicReferenceArray<Object[]>> childrenTable = newTable();

  private static final Cache<NestedSetsShouldBeInternedByEquality, NestedSet<?>> unownedSingletons =
      Caffeine.newBuilder().maximumSize(10000).build();

  private NestedSetInterner() {}

  private static Supplier<AtomicReferenceArray<Object[]>> newTable() {
    return Suppliers.memoize(() -> new AtomicReferenceArray<>(RECENT_SLOTS + REUSED_SLOTS));
  }

  private static boolean enabled() {
    // Since we use bounded caches, the efficacy of nested set interning is non-deterministic.
    // In addition, interning nested sets may lead to non-deterministic serialization.
    // Therefore we respect both MemoryOptimizations knobs.
    return MemoryOptimizations.allowNonDeterministicEfficacy.get()
        && MemoryOptimizations.allowNonDeterministicSerialization.get();
  }

  /** Interns the backing array without changing the NestedSet's identity. */
  static Object[] intern(Object[] children) {
    if (!enabled() || children.length == 0 || !worthInterning(children[0])) {
      return children;
    }

    var table = childrenTable.get();
    // Transitive members are already-built arrays. Comparing them by identity lets parents
    // share as soon as their children do, without walking the nested set.
    int hash = 0;
    for (Object member : children) {
      int memberHash =
          shareableByValue(member) ? member.hashCode() : System.identityHashCode(member);
      hash = 31 * hash + memberHash;
    }
    // Give arrays we've seen twice a separate part of the table. A stream of unique
    // arrays cannot evict an array still in use across configured targets.
    int reused = RECENT_SLOTS + Integer.remainderUnsigned(hash, REUSED_SLOTS);
    Object[] previous = table.getAcquire(reused);
    if (previous != null && equivalent(previous, children)) {
      return previous;
    }

    int slot = Integer.remainderUnsigned(hash, RECENT_SLOTS);
    Object[] recent = table.getAcquire(slot);
    if (recent != null && equivalent(recent, children)) {
      table.setRelease(reused, recent);
      return recent;
    }
    // Concurrent misses may each install a copy, just as a collision can lose a cache hit.
    table.setRelease(slot, children);
    return children;
  }

  // Admission is a heuristic. Each member still determines its own equivalence policy.
  private static boolean worthInterning(Object member) {
    return member instanceof Object[]
        || member instanceof StarlarkValue
        || shareableByValue(member);
  }

  private static boolean shareableByValue(Object member) {
    return member instanceof String || member instanceof NestedSetsShouldBeInternedByEquality;
  }

  @SuppressWarnings("ReferenceEquality") // Only compare opted-in leaves by value.
  private static boolean equivalent(Object[] a, Object[] b) {
    if (a.length != b.length) {
      return false;
    }
    for (int i = 0; i < a.length; i++) {
      Object x = a[i];
      Object y = b[i];
      // An equal Artifact from a restarted analysis may still lack a generating action key.
      if (x != y && !(shareableByValue(x) && x.getClass() == y.getClass() && x.equals(y))) {
        return false;
      }
    }
    return true;
  }

  /**
   * Interns the given unowned set if it is a singleton.
   *
   * <p>Builders inline and deduplicate singleton leaves by value. For larger sets they deduplicate
   * unowned transitive sets by identity. Interning those sets would let cache eviction determine
   * whether a parent collapses into its only child, changing the fingerprint of the same union.
   *
   * <p>Only use this for sets that are never wrapped in a {@link Depset}, since Starlark compares
   * depsets by the identity of their sets.
   */
  @SuppressWarnings("unchecked")
  public static <E extends NestedSetsShouldBeInternedByEquality> NestedSet<E> internUnowned(
      NestedSet<E> set) {
    checkArgument(set.getOwner() == null, "Owned sets can't be interned");
    if (!set.isSingleton() || !enabled()) {
      return set;
    }
    NestedSet<?> canonical = unownedSingletons.get(set.getSingleton(), unused -> set);
    return canonical.getOrder() == set.getOrder() ? (NestedSet<E>) canonical : set;
  }

  public static void clear() {
    childrenTable = newTable();
    unownedSingletons.invalidateAll();
  }
}
