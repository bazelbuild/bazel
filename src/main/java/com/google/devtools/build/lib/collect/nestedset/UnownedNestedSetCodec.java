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
import static com.google.common.base.Preconditions.checkNotNull;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.DeferredObjectCodec.DeferredValue;
import com.google.devtools.build.lib.skyframe.serialization.SerializationContext;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.lang.ref.WeakReference;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import javax.annotation.Nullable;

/**
 * Explicit opt-in codec for unowned internal bookkeeping {@link NestedSet} instances whose elements
 * implement {@link NestedSetsShouldBeInternedByEquality} (such as transitive {@code
 * Package.Metadata} sets).
 *
 * <p>Unlike {@link DeferredNestedSetCodec}, this helper is never registered in the global codec
 * registry and is invoked directly by enclosing codecs. Interior {@code Object[]} nodes are shared
 * through {@link SerializationContext#putSharedValue} using a per-node validating codec so each
 * unique shared array is validated, checked for flat-node uniqueness, and interned bottom-up once
 * (O(node length) per unique node rather than re-traversing shared subgraphs per root).
 *
 * <p>Validation is non-recursive (per-node deferred callbacks plus an iterative fallback for
 * uncached arrays such as {@code SyncMode.LINKED} hits). Cold serialization delegates to {@link
 * SerializationContext#putSharedValue} consistent with {@link NestedArrayCodec}. Shared-value
 * fingerprints are content-addressed; this codec assumes acyclic shared-fingerprint references
 * consistent with {@code SharedValueDeserializationContext}.
 */
public final class UnownedNestedSetCodec<E extends NestedSetsShouldBeInternedByEquality> {

  private static final int CHUNK_SHIFT = 10;
  private static final int CHUNK_SIZE = 1 << CHUNK_SHIFT;
  private static final int CHUNK_MASK = CHUNK_SIZE - 1;

  private static final ResolvedArrayMeta IN_PROGRESS =
      new ResolvedArrayMeta(Object.class, new Object[0], 0);

  /**
   * Weak-keyed identity metadata cache for validated, canonicalized {@code Object[]} nodes.
   *
   * <p>Canonical entries store {@code canonicalAlias == null} (never a strong reference back to the
   * weak key), and alias entries store a {@link WeakReference}, so entries are freely reclaimed by
   * GC once external references disappear. Cleared alongside {@link NestedSetInterner#clear()}.
   */
  private static final Cache<Object[], CachedArrayMeta> VALIDATED_ARRAYS =
      Caffeine.newBuilder().weakKeys().build();

  @Nullable private static volatile AtomicLong validationVisitsObserverForTesting;

  private final Class<E> elementClass;
  private final UnownedNestedArrayCodec<E> arrayCodec;

  private UnownedNestedSetCodec(Class<E> elementClass) {
    this.elementClass = checkNotNull(elementClass);
    checkArgument(
        !ListenableFuture.class.isAssignableFrom(elementClass)
            && !Object[].class.isAssignableFrom(elementClass)
            && !ByteString.class.isAssignableFrom(elementClass),
        "Unsupported element class %s for UnownedNestedSetCodec",
        elementClass.getName());
    this.arrayCodec = new UnownedNestedArrayCodec<>(elementClass);
  }

  public static <E extends NestedSetsShouldBeInternedByEquality> UnownedNestedSetCodec<E> forType(
      Class<E> elementClass) {
    return new UnownedNestedSetCodec<>(elementClass);
  }

  public void serialize(
      SerializationContext context, NestedSet<E> obj, CodedOutputStream codedOut)
      throws SerializationException, IOException {
    checkArgument(
        obj.getOwner() == null,
        "UnownedNestedSetCodec requires an unowned NestedSet, got owner %s",
        obj.getOwner());
    if (obj.isEmpty()) {
      codedOut.writeInt32NoTag(obj.getOrder().ordinal());
      codedOut.writeBoolNoTag(true);
      return;
    }
    codedOut.writeInt32NoTag(obj.getDepthAndOrder());
    codedOut.writeBoolNoTag(false);
    if (obj.isSingleton()) {
      codedOut.writeBoolNoTag(true);
      context.serialize(obj.getChildren(), codedOut);
      return;
    }
    codedOut.writeBoolNoTag(false);
    context.putSharedValue((Object[]) obj.getChildren(), arrayCodec, codedOut);
  }

  public DeferredValue<NestedSet<E>> deserializeDeferred(
      AsyncDeserializationContext context, CodedInputStream codedIn)
      throws SerializationException, IOException {
    int depthAndOrder = codedIn.readInt32();
    boolean isEmpty = codedIn.readBool();
    Order order = Order.getOrder(depthAndOrder & 3);
    int depth = depthAndOrder >> 2;
    if (isEmpty) {
      if (depth != 0) {
        throw new SerializationException(
            "Invalid empty unowned NestedSet depth " + depth + " for " + elementClass.getName());
      }
      return order::emptySet;
    }
    boolean isSingleton = codedIn.readBool();
    if (isSingleton) {
      if (depth != 1) {
        throw new SerializationException(
            "Invalid singleton unowned NestedSet depth "
                + depth
                + " (expected 1) for "
                + elementClass.getName());
      }
      var builder = new SingletonDeserializationBuilder<>(elementClass, order);
      context.deserialize(codedIn, builder, SingletonDeserializationBuilder::setChild);
      return builder;
    }
    if (depth < 2) {
      throw new SerializationException(
          "Invalid non-empty unowned NestedSet depth "
              + depth
              + " (expected >= 2) for "
              + elementClass.getName());
    }
    var builder = new ArrayDeserializationBuilder<>(elementClass, order, depth);
    context.getSharedValue(codedIn, arrayCodec, builder, ArrayDeserializationBuilder::setChildren);
    return builder;
  }

  static void clearValidatedArrays() {
    VALIDATED_ARRAYS.invalidateAll();
  }

  static void setValidationVisitsObserverForTesting(@Nullable AtomicLong observer) {
    validationVisitsObserverForTesting = observer;
  }

  static boolean isArrayCachedForTesting(Object[] array) {
    return VALIDATED_ARRAYS.getIfPresent(array) != null;
  }

  static void cleanUpValidatedArraysForTesting() {
    VALIDATED_ARRAYS.cleanUp();
  }

  private static void recordValidationVisit() {
    AtomicLong observer = validationVisitsObserverForTesting;
    if (observer != null) {
      observer.incrementAndGet();
    }
  }

  /**
   * Value stored in {@link #VALIDATED_ARRAYS}. Never retains a strong reference to its cache key:
   * {@code canonicalAlias} is {@code null} when the key itself is the canonical array.
   */
  private record CachedArrayMeta(
      Class<?> elementClass, @Nullable WeakReference<Object[]> canonicalAlias, int actualDepth) {
    private static CachedArrayMeta self(Class<?> elementClass, int actualDepth) {
      return new CachedArrayMeta(elementClass, /* canonicalAlias= */ null, actualDepth);
    }

    private static CachedArrayMeta alias(
        Class<?> elementClass, Object[] canonicalArray, int actualDepth) {
      return new CachedArrayMeta(elementClass, new WeakReference<>(canonicalArray), actualDepth);
    }

    @Nullable
    private ResolvedArrayMeta resolve(Object[] key) {
      if (canonicalAlias == null) {
        return new ResolvedArrayMeta(elementClass, key, actualDepth);
      }
      Object[] target = canonicalAlias.get();
      return target == null ? null : new ResolvedArrayMeta(elementClass, target, actualDepth);
    }
  }

  /** Short-lived resolved metadata used during a single validation/deserialization operation. */
  private record ResolvedArrayMeta(
      Class<?> elementClass, Object[] canonicalArray, int actualDepth) {}

  private static final class SingletonDeserializationBuilder<
          E extends NestedSetsShouldBeInternedByEquality>
      implements DeferredValue<NestedSet<E>> {
    private final Class<E> elementClass;
    private final Order order;
    @Nullable private Object child;

    private SingletonDeserializationBuilder(Class<E> elementClass, Order order) {
      this.elementClass = elementClass;
      this.order = order;
    }

    @Override
    public NestedSet<E> call() throws SerializationException {
      if (child == null) {
        throw new SerializationException(
            "Deserialized null children for unowned NestedSet<" + elementClass.getName() + ">");
      }
      if (!elementClass.isInstance(child)) {
        throw new SerializationException(
            "Expected "
                + elementClass.getName()
                + " element in unowned NestedSet, got "
                + child.getClass().getName());
      }
      NestedSet<E> unowned =
          NestedSet.forDeserialization(order, /* approxDepth= */ 1, child, /* owner= */ null, 0);
      return NestedSetInterner.internUnowned(unowned);
    }

    private static void setChild(SingletonDeserializationBuilder<?> builder, Object child) {
      builder.child = child;
    }
  }

  private static final class ArrayDeserializationBuilder<
          E extends NestedSetsShouldBeInternedByEquality>
      implements DeferredValue<NestedSet<E>> {
    private final Class<E> elementClass;
    private final Order order;
    private final int approxDepth;
    @Nullable private ResolvedArrayMeta validatedMeta;

    private ArrayDeserializationBuilder(Class<E> elementClass, Order order, int approxDepth) {
      this.elementClass = elementClass;
      this.order = order;
      this.approxDepth = approxDepth;
    }

    @Override
    public NestedSet<E> call() throws SerializationException {
      if (validatedMeta == null) {
        throw new SerializationException(
            "Deserialized null children for unowned NestedSet<" + elementClass.getName() + ">");
      }
      if (approxDepth < validatedMeta.actualDepth()) {
        throw new SerializationException(
            "Invalid unowned NestedSet depth "
                + approxDepth
                + " (smaller than actual depth "
                + validatedMeta.actualDepth()
                + ") for "
                + elementClass.getName());
      }
      NestedSet<E> unowned =
          NestedSet.forDeserialization(
              order, approxDepth, validatedMeta.canonicalArray(), /* owner= */ null, 0);
      return NestedSetInterner.internUnowned(unowned);
    }

    private static <E extends NestedSetsShouldBeInternedByEquality> void setChildren(
        ArrayDeserializationBuilder<E> builder, Object value) throws SerializationException {
      if (!(value instanceof Object[] array)) {
        throw new SerializationException(
            "Expected Object[] children for unowned NestedSet<"
                + builder.elementClass.getName()
                + ">, got "
                + (value == null ? "null" : value.getClass().getName()));
      }
      builder.validatedMeta = validateCachedArray(array, builder.elementClass);
    }
  }

  private static final class UnownedNestedArrayCodec<E extends NestedSetsShouldBeInternedByEquality>
      extends DeferredObjectCodec<Object[]> {
    private final Class<E> elementClass;
    private final ArrayChildSetter<E> subarraySetter;
    private final ArrayChildSetter<E> leafSetter;

    private UnownedNestedArrayCodec(Class<E> elementClass) {
      this.elementClass = elementClass;
      this.subarraySetter = new ArrayChildSetter<>(elementClass, /* expectSubarray= */ true);
      this.leafSetter = new ArrayChildSetter<>(elementClass, /* expectSubarray= */ false);
    }

    @Override
    public boolean autoRegister() {
      return false;
    }

    @Override
    public Class<Object[]> getEncodedClass() {
      return Object[].class;
    }

    @Override
    public void serialize(
        SerializationContext context, Object[] nestedArray, CodedOutputStream codedOut)
        throws SerializationException, IOException {
      int length = nestedArray.length;
      codedOut.writeInt32NoTag(length);
      for (int i = 0; i < length; i++) {
        Object child = nestedArray[i];
        if (child instanceof Object[] subarray) {
          codedOut.writeBoolNoTag(true);
          context.putSharedValue(subarray, /* codec= */ this, codedOut);
        } else {
          codedOut.writeBoolNoTag(false);
          context.serialize(child, codedOut);
        }
      }
    }

    @Override
    public DeferredValue<Object[]> deserializeDeferred(
        AsyncDeserializationContext context, CodedInputStream codedIn)
        throws SerializationException, IOException {
      int length = codedIn.readInt32();
      if (length < 2) {
        throw new SerializationException(
            "Unexpected array node of length "
                + length
                + " (expected >= 2) in non-empty unowned NestedSet<"
                + elementClass.getName()
                + ">");
      }
      int bytesRemaining = codedIn.getBytesUntilLimit();
      if (bytesRemaining >= 0 && length > bytesRemaining / 2) {
        throw new SerializationException(
            "Declared array node length "
                + length
                + " exceeds remaining payload bytes ("
                + bytesRemaining
                + ") in unowned NestedSet<"
                + elementClass.getName()
                + ">");
      }
      // Allocate fixed-size chunks lazily as elements are read so a malicious declared length on a
      // streaming (unbounded) CodedInputStream cannot trigger a huge upfront Object[] allocation.
      var builder = new ArrayNodeBuilder<>(elementClass, length);
      for (int i = 0; i < length; i++) {
        boolean isSubarray = codedIn.readBool();
        ChunkSlot slot = builder.allocateSlot(i);
        if (isSubarray) {
          context.getSharedValue(codedIn, /* codec= */ this, slot, subarraySetter);
        } else {
          context.deserialize(codedIn, slot, leafSetter);
        }
      }
      return builder;
    }
  }

  /**
   * Disjoint slot target for a single array element. Each {@link ArrayChildSetter} writes only its
   * own index in fixed {@code valuesChunk}/{@code depthsChunk} arrays, avoiding cross-thread races
   * when child futures complete concurrently on different executor threads.
   */
  private record ChunkSlot(Object[] valuesChunk, int[] depthsChunk, int offset) {}

  private static final class ArrayNodeBuilder<E extends NestedSetsShouldBeInternedByEquality>
      implements DeferredValue<Object[]> {
    private final Class<E> elementClass;
    private final int length;
    @Nullable private final Object[] singleValues;
    @Nullable private final int[] singleDepths;
    @Nullable private final List<Object[]> valueChunks;
    @Nullable private final List<int[]> depthChunks;

    private ArrayNodeBuilder(Class<E> elementClass, int length) {
      this.elementClass = elementClass;
      this.length = length;
      if (length <= CHUNK_SIZE) {
        this.singleValues = new Object[length];
        this.singleDepths = new int[length];
        this.valueChunks = null;
        this.depthChunks = null;
      } else {
        this.singleValues = null;
        this.singleDepths = null;
        this.valueChunks = new ArrayList<>();
        this.depthChunks = new ArrayList<>();
      }
    }

    private ChunkSlot allocateSlot(int index) {
      if (singleValues != null) {
        return new ChunkSlot(singleValues, singleDepths, index);
      }
      int chunkIndex = index >>> CHUNK_SHIFT;
      int offset = index & CHUNK_MASK;
      if (chunkIndex == valueChunks.size()) {
        int chunkLen = Math.min(CHUNK_SIZE, length - index);
        valueChunks.add(new Object[chunkLen]);
        depthChunks.add(new int[chunkLen]);
      }
      return new ChunkSlot(valueChunks.get(chunkIndex), depthChunks.get(chunkIndex), offset);
    }

    @Override
    public Object[] call() throws SerializationException {
      recordValidationVisit();
      Object[] values;
      int maxChildDepth = 1;
      boolean hasSubarray = false;
      if (singleValues != null) {
        values = singleValues;
        for (int i = 0; i < length; i++) {
          if (values[i] == null) {
            throw new SerializationException(
                "Unexpected null element in unowned NestedSet<" + elementClass.getName() + ">");
          }
          int d = singleDepths[i];
          if (d > 0) {
            hasSubarray = true;
            if (d > maxChildDepth) {
              maxChildDepth = d;
            }
          }
        }
      } else {
        values = new Object[length];
        int pos = 0;
        for (int c = 0; c < valueChunks.size(); c++) {
          Object[] vc = valueChunks.get(c);
          int[] dc = depthChunks.get(c);
          for (int j = 0; j < vc.length; j++) {
            Object child = vc[j];
            if (child == null) {
              throw new SerializationException(
                  "Unexpected null element in unowned NestedSet<" + elementClass.getName() + ">");
            }
            int d = dc[j];
            if (d > 0) {
              hasSubarray = true;
              if (d > maxChildDepth) {
                maxChildDepth = d;
              }
            }
            values[pos++] = child;
          }
        }
      }
      if (!hasSubarray) {
        checkFlatNodeUnique(values, elementClass);
      }
      int actualDepth = maxChildDepth + 1;
      Object[] canonical = NestedSetInterner.internByEquality(values);
      recordValidatedArray(canonical, elementClass, actualDepth);
      return canonical;
    }
  }

  private static final class ArrayChildSetter<E extends NestedSetsShouldBeInternedByEquality>
      implements AsyncDeserializationContext.FieldSetter<ChunkSlot> {
    private final Class<E> elementClass;
    private final boolean expectSubarray;

    private ArrayChildSetter(Class<E> elementClass, boolean expectSubarray) {
      this.elementClass = elementClass;
      this.expectSubarray = expectSubarray;
    }

    @Override
    public void set(ChunkSlot slot, Object value) throws SerializationException {
      if (value == null) {
        throw new SerializationException(
            "Unexpected null element in unowned NestedSet<" + elementClass.getName() + ">");
      }
      if (expectSubarray) {
        if (!(value instanceof Object[] subarray)) {
          throw new SerializationException(
              "Expected Object[] subarray in unowned NestedSet<"
                  + elementClass.getName()
                  + ">, got "
                  + value.getClass().getName());
        }
        ResolvedArrayMeta meta = validateCachedArray(subarray, elementClass);
        slot.valuesChunk()[slot.offset()] = meta.canonicalArray();
        slot.depthsChunk()[slot.offset()] = meta.actualDepth();
      } else {
        if (!elementClass.isInstance(value)) {
          throw new SerializationException(
              "Expected "
                  + elementClass.getName()
                  + " element in unowned NestedSet, got "
                  + value.getClass().getName());
        }
        slot.valuesChunk()[slot.offset()] = value;
      }
    }
  }

  private static <E extends NestedSetsShouldBeInternedByEquality> ResolvedArrayMeta
      validateCachedArray(Object[] array, Class<E> elementClass) throws SerializationException {
    CachedArrayMeta cached = VALIDATED_ARRAYS.getIfPresent(array);
    if (cached != null) {
      ResolvedArrayMeta resolved = cached.resolve(array);
      if (resolved != null) {
        if (elementClass.isAssignableFrom(resolved.elementClass())) {
          return resolved;
        }
        if (!resolved.elementClass().isInterface()
            && !elementClass.isInterface()
            && !resolved.elementClass().isAssignableFrom(elementClass)) {
          throw new SerializationException(
              "Expected "
                  + elementClass.getName()
                  + " element in unowned NestedSet, got "
                  + resolved.elementClass().getName());
        }
      }
    }
    return validateAndCanonicalizeIteratively(array, elementClass);
  }

  private static final class IterativeFrame {
    private final Object[] original;
    private Object[] normalized;
    private int index;
    private int maxChildDepth = 1;
    private boolean hasSubarray;

    private IterativeFrame(Object[] original) {
      this.original = original;
      this.normalized = original;
    }
  }

  /**
   * Iterative fallback validation/canonicalization for arrays not yet present in {@link
   * #VALIDATED_ARRAYS} (for example, {@code SyncMode.LINKED} hits on locally serialized arrays or
   * arrays previously validated for a broader supertype). Never mutates input arrays in place.
   */
  private static <E extends NestedSetsShouldBeInternedByEquality> ResolvedArrayMeta
      validateAndCanonicalizeIteratively(Object[] root, Class<E> elementClass)
          throws SerializationException {
    IdentityHashMap<Object[], ResolvedArrayMeta> local = new IdentityHashMap<>();
    ArrayDeque<IterativeFrame> stack = new ArrayDeque<>();
    pushIfUnvisited(root, elementClass, local, stack);

    while (!stack.isEmpty()) {
      IterativeFrame frame = stack.peek();
      if (frame.index < frame.original.length) {
        int i = frame.index;
        Object child = frame.original[i];
        if (child == null) {
          throw new SerializationException(
              "Unexpected null element in unowned NestedSet<" + elementClass.getName() + ">");
        }
        if (child instanceof Object[] nested) {
          ResolvedArrayMeta childMeta = lookupCompatibleMeta(nested, elementClass, local);
          if (childMeta == null) {
            pushIfUnvisited(nested, elementClass, local, stack);
            continue;
          }
          frame.hasSubarray = true;
          if (childMeta.actualDepth() > frame.maxChildDepth) {
            frame.maxChildDepth = childMeta.actualDepth();
          }
          if (childMeta.canonicalArray() != child) {
            if (frame.normalized == frame.original) {
              frame.normalized = frame.original.clone();
            }
            frame.normalized[i] = childMeta.canonicalArray();
          }
        } else if (!elementClass.isInstance(child)) {
          throw new SerializationException(
              "Expected "
                  + elementClass.getName()
                  + " element in unowned NestedSet, got "
                  + child.getClass().getName());
        }
        frame.index++;
      } else {
        stack.pop();
        recordValidationVisit();
        if (!frame.hasSubarray) {
          checkFlatNodeUnique(frame.normalized, elementClass);
        }
        int actualDepth = frame.maxChildDepth + 1;
        Object[] canonical = NestedSetInterner.internByEquality(frame.normalized);
        ResolvedArrayMeta meta = new ResolvedArrayMeta(elementClass, canonical, actualDepth);
        local.put(frame.original, meta);
        recordValidatedArray(canonical, elementClass, actualDepth);
        if (frame.original != canonical) {
          recordValidatedArray(frame.original, elementClass, actualDepth, canonical);
        }
      }
    }
    return checkNotNull(lookupCompatibleMeta(root, elementClass, local));
  }

  @Nullable
  private static ResolvedArrayMeta lookupCompatibleMeta(
      Object[] array,
      Class<?> elementClass,
      IdentityHashMap<Object[], ResolvedArrayMeta> local)
      throws SerializationException {
    ResolvedArrayMeta localMeta = local.get(array);
    if (localMeta != null) {
      if (localMeta == IN_PROGRESS) {
        throw new SerializationException(
            "Cycle detected in unowned NestedSet<" + elementClass.getName() + ">");
      }
      return localMeta;
    }
    CachedArrayMeta cached = VALIDATED_ARRAYS.getIfPresent(array);
    if (cached != null) {
      ResolvedArrayMeta resolved = cached.resolve(array);
      if (resolved != null) {
        if (elementClass.isAssignableFrom(resolved.elementClass())) {
          return resolved;
        }
        if (!resolved.elementClass().isInterface()
            && !elementClass.isInterface()
            && !resolved.elementClass().isAssignableFrom(elementClass)) {
          throw new SerializationException(
              "Expected "
                  + elementClass.getName()
                  + " element in unowned NestedSet, got "
                  + resolved.elementClass().getName());
        }
      }
    }
    return null;
  }

  private static void pushIfUnvisited(
      Object[] array,
      Class<?> elementClass,
      IdentityHashMap<Object[], ResolvedArrayMeta> local,
      ArrayDeque<IterativeFrame> stack)
      throws SerializationException {
    if (array.length < 2) {
      throw new SerializationException(
          "Unexpected array node of length "
              + array.length
              + " (expected >= 2) in non-empty unowned NestedSet<"
              + elementClass.getName()
              + ">");
    }
    local.put(array, IN_PROGRESS);
    stack.push(new IterativeFrame(array));
  }

  private static void checkFlatNodeUnique(Object[] values, Class<?> elementClass)
      throws SerializationException {
    if (values.length <= 8) {
      for (int i = 0; i < values.length; i++) {
        for (int j = i + 1; j < values.length; j++) {
          if (values[i].equals(values[j])) {
            throw new SerializationException(
                "Duplicate element in flat unowned NestedSet<" + elementClass.getName() + ">");
          }
        }
      }
      return;
    }
    Set<Object> seen = HashSet.newHashSet(values.length);
    for (Object value : values) {
      if (!seen.add(value)) {
        throw new SerializationException(
            "Duplicate element in flat unowned NestedSet<" + elementClass.getName() + ">");
      }
    }
  }

  private static void recordValidatedArray(
      Object[] canonical, Class<?> elementClass, int actualDepth) {
    recordValidatedArray(canonical, elementClass, actualDepth, canonical);
  }

  private static void recordValidatedArray(
      Object[] key, Class<?> elementClass, int actualDepth, Object[] canonical) {
    VALIDATED_ARRAYS
        .asMap()
        .compute(
            key,
            (k, existing) -> {
              if (existing != null) {
                boolean aliasAlive =
                    existing.canonicalAlias() == null || existing.canonicalAlias().get() != null;
                if (aliasAlive
                    && (existing.elementClass() == elementClass
                        || !existing.elementClass().isAssignableFrom(elementClass))) {
                  return existing;
                }
              }
              return key == canonical
                  ? CachedArrayMeta.self(elementClass, actualDepth)
                  : CachedArrayMeta.alias(elementClass, canonical, actualDepth);
            });
  }
}
