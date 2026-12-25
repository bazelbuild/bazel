// Copyright 2014 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Throwables.throwIfInstanceOf;
import static com.google.common.base.Throwables.throwIfUnchecked;
import static java.util.concurrent.TimeUnit.NANOSECONDS;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.MapMaker;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.bugreport.Crash;
import com.google.devtools.build.lib.bugreport.CrashContext;
import com.google.devtools.build.lib.collect.compacthashset.CompactHashSet;
import com.google.devtools.build.lib.concurrent.MoreFutures;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Interrupted;
import com.google.devtools.build.lib.server.FailureDetails.Interrupted.Code;
import com.google.devtools.build.lib.skyframe.serialization.FingerprintValueStore.MissingFingerprintValueException;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.SerializationConstant;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import com.google.errorprone.annotations.ForOverride;
import com.google.protobuf.ByteString;
import java.time.Duration;
import java.util.AbstractCollection;
import java.util.Arrays;
import java.util.Collection;
import java.util.Iterator;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.TimeoutException;
import javax.annotation.Nullable;

/**
 * A NestedSet is an immutable ordered set of element values of type {@code E}. Elements must not be
 * arrays.
 *
 * <p>Conceptually, NestedSet values form a directed acyclic graph (DAG). Each leaf node represents
 * a set containing a single element; there is also a distinguished leaf node representing the empty
 * set. Each non-leaf node represents the union of the sets represented by its successors.
 *
 * <p>A NestedSet value represents a node in this graph. The elements of a NestedSet may be
 * enumerated by traversing the complete DAG, eliminating duplicates using an ephemeral hash table.
 * The {@link #toList} and {@link #toSet} methods provide the result of this traversal as a list or
 * a set, respectively. These operations, which are relatively expensive, are known as "flattening".
 * Computing the size of the set requires flattening.
 *
 * <p>By contrast, construction of a new set as a union of existing sets is relatively cheap. The
 * constructor accepts a list of "direct" elements and list of "transitive" nodes. The resulting
 * NestedSet refers to a new graph node representing their union. The relative order of direct and
 * transitive successors is governed by the Order parameter. Duplicates among the "direct" elements
 * are eliminated at construction, again with an ephemeral hash table. If after duplicate
 * elimination the new node would have exactly one successor, whether "direct" or "transitive", the
 * resulting NestedSet reuses the existing node for the sole successor.
 *
 * <p>The implementation has been highly optimized as it is crucial to Blaze's performance.
 *
 * <p>The implementation uses two different subclasses depending on the depth of the set. "Flat"
 * sets ({@code depth <= 2}, containing no transitive nested sets) are cheap to flatten and are
 * never cached. "Nested" sets ({@code depth > 2}) cache their flattened list representation in a
 * shared weak cache to avoid re-flattening expensive deep DAGs.
 *
 * @see NestedSetBuilder
 */
@SuppressWarnings("unchecked")
@AutoCodec
public abstract sealed class NestedSet<E> {

  @VisibleForSerialization @SerializationConstant static final Object[] EMPTY_CHILDREN = {};

  /** Returns a new builder. */
  public static <E> NestedSetBuilder<E> builder(Order order) {
    return NestedSetBuilder.newBuilder(order);
  }

  /**
   * Constructs a NestedSet that is currently being deserialized. The provided future, when
   * complete, gives the contents of the NestedSet. The set has no owner.
   */
  static <E> NestedSet<E> withFuture(
      Order order, int depth, ListenableFuture<Object[]> deserializationFuture) {
    return new Nested<>(order, depth, deserializationFuture, /* owner= */ null, /* index= */ 0);
  }

  /** Constructs a deserialized NestedSet with the owner and index it was serialized with. */
  @AutoCodec.Instantiator
  @VisibleForSerialization
  static <E> NestedSet<E> forDeserialization(
      Order order, int approxDepth, Object children, @Nullable Object owner, int index) {
    Preconditions.checkState(!(children instanceof ListenableFuture), children);
    // Deserialization does it own interning, so we don't need to intern here.
    //
    // A future improvement might be to unify deserialization's interning with NestedSetInterner
    // (used by NestedSetBuilder).
    return instantiate(order, approxDepth, children, isNested(children), owner, index);
  }

  /**
   * The set's order and approximate depth, packed to save space.
   *
   * <p>The low 2 bits contain the Order.ordinal value.
   *
   * <p>The high 30 bits, of which only about 12 are really necessary, contain the depth of the set;
   * see getApproxDepth. Because the union constructor discards the depths of all but the deepest
   * nonleaf child, the sets returned by getNonLeaves have inaccurate depths that may
   * overapproximate the true depth.
   */
  private final int depthAndOrder;

  @Nullable private final Object owner;

  private final int index;

  /**
   * Contains the "direct" elements and "transitive" nested sets.
   *
   * <p>Direct elements are never arrays. Transitive elements may be arrays, but singletons are
   * replaced by their sole element (thus transitive arrays always contain at least two logical
   * elements).
   *
   * <p>The relative order of direct and transitive is determined by the Order.
   *
   * <p>All empty sets have the value {@link #EMPTY_CHILDREN}, not null.
   *
   * <p>Please be careful to use the terms of the conceptual model in the API documentation, and the
   * terms of the physical representation in internal comments. They are not the same. In graphical
   * terms, the "direct" elements are the graph successors that are leaves, and the "transitive"
   * elements are the graph successors that are non-leaves, and non-leaf nodes have an out-degree of
   * at least 2.
   */
  final Object children;

  @SuppressWarnings("EnumOrdinal") // Used to pack order and depth into a single int field.
  NestedSet(Order order, int depth, Object children, @Nullable Object owner, int index) {
    this.depthAndOrder = (depth << 2) | order.ordinal();
    this.children = children;
    this.owner = owner;
    this.index = index;
  }

  /** Constructs an empty NestedSet. Should only be called by Order's class initializer. */
  static <E> NestedSet<E> empty(Order order) {
    return new Flat<>(order, 0, EMPTY_CHILDREN, /* owner= */ null, /* index= */ 0);
  }

  private static boolean isNested(Object children) {
    return switch (children) {
      case Object[] array when hasTransitiveMember(array) -> true;
      case ListenableFuture<?> future -> true;
      default -> false;
    };
  }

  /** Creates a set without an owner, which takes no index. */
  static <E> NestedSet<E> createUnowned(Order order, int depth, Object children) {
    return instantiate(
        order, depth, children, isNested(children), /* owner= */ null, /* index= */ 0);
  }

  static <E> NestedSet<E> create(Order order, int depth, Object children) {
    return create(order, depth, children, NestedSetOwnerScope.current());
  }

  static <E> NestedSet<E> create(
      Order order, int depth, Object children, @Nullable NestedSetOwnerScope scope) {
    return instantiateNew(order, depth, children, isNested(children), scope);
  }

  static <E> NestedSet<E> create(
      Order order,
      Set<E> direct,
      Collection<NestedSet<E>> transitive,
      InterruptStrategy interruptStrategy,
      @Nullable NestedSetOwnerScope scope)
      throws InterruptedException {
    // The iteration order of these collections is the order in which we add the items.
    Collection<E> directOrder = direct;
    // True if we visit the direct members before the transitive members.
    boolean preorder;

    switch (order) {
      case LINK_ORDER -> {
        directOrder = ImmutableList.copyOf(direct).reverse();
        preorder = false;
      }
      case STABLE_ORDER, COMPILE_ORDER -> preorder = false;
      case NAIVE_LINK_ORDER -> preorder = true;
      default -> throw new AssertionError(order);
    }

    // Remember children we extracted from one-element subsets. Otherwise we can end up with two of
    // the same child, which is a problem for the fast path in toList(). There are usually only a
    // few of them, so they are deduplicated by a linear scan over hoistedArray[0, hoistedCount) to
    // avoid allocating a hash set. Once there are more than MAX_LINEAR_SCAN_HOISTED of them, they
    // are moved to hoistedSet instead.
    Object[] hoistedArray = null;
    int hoistedCount = 0;
    CompactHashSet<E> hoistedSet = null;
    // The candidate array of children.
    Object[] children = new Object[direct.size() + transitive.size()];
    int approxDepth = 0;
    int n = 0; // current position in children array
    boolean shallow = true; // whether true depth < 3

    for (int pass = 0; pass <= 1; ++pass) {
      if ((pass == 0) == preorder && !direct.isEmpty()) {
        for (E member : directOrder) {
          if (member instanceof Object[]) {
            throw new IllegalArgumentException("cannot store Object[] in NestedSet");
          }
          if (member instanceof ByteString) {
            throw new IllegalArgumentException("cannot store ByteString in NestedSet");
          }
          if (!isHoisted(member, hoistedArray, hoistedCount, hoistedSet)) {
            children[n++] = member;
            approxDepth = Math.max(approxDepth, 2);
          }
        }
      } else if ((pass == 1) == preorder && !transitive.isEmpty()) {
        for (NestedSet<E> subset : transitive) {
          approxDepth = Math.max(approxDepth, 1 + subset.getApproxDepth());
          // If this is a deserialization future, this call blocks.
          Object c = subset.getChildrenInternal(interruptStrategy);
          if (c instanceof Object[] a) {
            if (a.length < 2) {
              throw new AssertionError(a.length);
            }
            children[n++] = a;
            shallow = false;
            continue;
          }
          if (preorder && direct.contains(c)) {
            continue;
          }
          if (isHoisted(c, hoistedArray, hoistedCount, hoistedSet)) {
            continue;
          }
          children[n++] = c;
          if (hoistedSet != null) {
            hoistedSet.add((E) c);
          } else if (hoistedCount < MAX_LINEAR_SCAN_HOISTED) {
            if (hoistedArray == null) {
              hoistedArray = new Object[Math.min(transitive.size(), MAX_LINEAR_SCAN_HOISTED)];
            }
            hoistedArray[hoistedCount++] = c;
          } else {
            hoistedSet = CompactHashSet.createWithExpectedSize(2 * MAX_LINEAR_SCAN_HOISTED);
            for (int i = 0; i < hoistedCount; i++) {
              hoistedSet.add((E) hoistedArray[i]);
            }
            hoistedSet.add((E) c);
            hoistedArray = null;
          }
        }
      }
    }

    Object finalChildren;
    // n == |successors|
    if (n == 0) {
      approxDepth = 0;
      finalChildren = EMPTY_CHILDREN;
    } else if (n == 1) {
      // If we ended up wrapping exactly one item or one other set, dereference it.
      approxDepth--;
      finalChildren = children[0];
      shallow = !isNested(finalChildren);
    } else {
      if (n < children.length) {
        children = Arrays.copyOf(children, n); // shrink to save space
      }
      finalChildren = NestedSetInterner.intern(children);
    }

    return instantiateNew(order, approxDepth, finalChildren, !shallow, scope);
  }

  /**
   * Instantiates a new set. If it is non-empty and {@code scope} is non-null, the set is owned by
   * the scope's owner and takes the scope's next index. Empty sets and sets created without a scope
   * have no owner.
   */
  @SuppressWarnings("ReferenceEquality") // EMPTY_CHILDREN is a sentinel compared by identity.
  private static <E> NestedSet<E> instantiateNew(
      Order order,
      int depth,
      Object children,
      boolean nested,
      @Nullable NestedSetOwnerScope scope) {
    if (children != EMPTY_CHILDREN && scope != null) {
      return instantiate(order, depth, children, nested, scope.getOwner(), scope.nextIndex());
    }
    return instantiate(order, depth, children, nested, /* owner= */ null, /* index= */ 0);
  }

  private static <E> NestedSet<E> instantiate(
      Order order, int depth, Object children, boolean nested, @Nullable Object owner, int index) {
    return nested
        ? new Nested<>(order, depth, children, owner, index)
        : new Flat<>(order, depth, children, owner, index);
  }

  /**
   * Returns the owner of the {@link NestedSetOwnerScope} that created this set (e.g. the key of a
   * configured target, aspect, merged aspects, or {@code .bzl} file), or {@code null} if it was
   * created outside a scope.
   */
  @Nullable
  public final Object getOwner() {
    return owner;
  }

  /** Returns this set's index among the sets of its owner, or 0 if it has no owner. */
  public final int getIndex() {
    return index;
  }

  private static boolean hasTransitiveMember(Object[] children) {
    for (Object child : children) {
      if (child instanceof Object[]) {
        return true;
      }
    }
    return false;
  }

  /**
   * Maximum number of leaves hoisted from singleton transitive members in {@link #create(Order,
   * Set, Collection, InterruptStrategy, NestedSetOwnerScope)} that are deduplicated by a linear
   * scan rather than by a hash set.
   */
  private static final int MAX_LINEAR_SCAN_HOISTED = 8;

  /**
   * Returns whether {@code x} is contained in {@code hoistedSet} if it is non-null, or else in
   * {@code hoistedArray[0, hoistedCount)}.
   */
  private static boolean isHoisted(
      Object x, @Nullable Object[] hoistedArray, int hoistedCount, @Nullable Set<?> hoistedSet) {
    if (hoistedSet != null) {
      return hoistedSet.contains(x);
    }
    for (int i = 0; i < hoistedCount; i++) {
      if (x.equals(hoistedArray[i])) {
        return true;
      }
    }
    return false;
  }

  /**
   * Clears the cached list representation to free up memory when no other traversal of the
   * NestedSet is expected.
   *
   * <p>Although the cached representation is only weakly referenced, eagerly clearing it helps the
   * garbage collector. The cache is shared by all sets with the same underlying graph node, so this
   * also clears it for them.
   */
  public abstract void clearCachedListRepresentation();

  /** Returns the ordering of this nested set. */
  public final Order getOrder() {
    return Order.getOrder(depthAndOrder & 3);
  }

  @VisibleForSerialization
  final int getDepthAndOrder() {
    return depthAndOrder;
  }

  /**
   * Returns the internal item or array. If the internal item is a deserialization future, blocks on
   * completion. For use only by NestedSetVisitor.
   */
  @VisibleForTesting
  public final Object getChildren() {
    return getChildrenUninterruptibly();
  }

  /** Same as {@link #getChildren}, except propagates {@link InterruptedException}. */
  final Object getChildrenInterruptibly() throws InterruptedException {
    return children instanceof ListenableFuture
        ? MoreFutures.waitForFutureAndGet(
            (ListenableFuture<Object[]>) children, /* cancelOnInterrupt= */ false)
        : children;
  }

  /**
   * What to do when an interruption occurs while getting the result of a deserialization future.
   */
  enum InterruptStrategy {
    /** Crash with {@link ExitCode#INTERRUPTED}. */
    CRASH,
    /** Throw {@link InterruptedException}. */
    PROPAGATE
  }

  /**
   * Implementation of {@link #getChildren} that crashes with the appropriate failure detail if it
   * encounters {@link InterruptedException}.
   */
  final Object getChildrenUninterruptibly() {
    if (!(children instanceof ListenableFuture)) {
      return children;
    }
    try {
      return MoreFutures.waitForFutureAndGet(
          (ListenableFuture<Object[]>) children, /* cancelOnInterrupt= */ false);
    } catch (InterruptedException e) {
      FailureDetail failureDetail =
          FailureDetail.newBuilder()
              .setMessage("Interrupted during NestedSet deserialization")
              .setInterrupted(Interrupted.newBuilder().setCode(Code.INTERRUPTED))
              .build();
      BugReport.handleCrash(Crash.from(e, DetailedExitCode.of(failureDetail)), CrashContext.halt());
      throw new IllegalStateException("Should have halted", e);
    }
  }

  /**
   * Package-private implementation of getChildren that will propagate an InterruptedException from
   * a future in the nested set based on the value of {@code interruptStrategy}.
   */
  Object getChildrenInternal(InterruptStrategy interruptStrategy) throws InterruptedException {
    return switch (interruptStrategy) {
      case CRASH -> getChildrenUninterruptibly();
      case PROPAGATE -> getChildrenInterruptibly();
    };
  }

  /** Returns true if the set is empty. Runs in O(1) time (i.e. does not flatten the set). */
  public final boolean isEmpty() {
    // We don't check for future members here, since empty sets are special-cased in serialization
    // and do not make requests against storage.
    return children == EMPTY_CHILDREN;
  }

  /** Returns true if the set has exactly one element. */
  public final boolean isSingleton() {
    return isSingleton(children);
  }

  private static boolean isSingleton(Object children) {
    // Singleton sets are special cased in serialization, and make no calls to storage.  Therefore,
    // we know that any NestedSet with a ListenableFuture member is not a singleton.
    return !(children instanceof Object[] || children instanceof ListenableFuture);
  }

  /**
   * Returns the approximate depth of the nested set graph. The empty set has depth zero. A leaf
   * node with a single element has depth 1. A non-leaf node has a depth one greater than its
   * deepest successor.
   *
   * <p>This function may return an overapproximation of the true depth if the NestedSet was derived
   * from the result of calling {@link #getNonLeaves} or {@link #splitIfExceedsMaximumSize}.
   */
  public final int getApproxDepth() {
    return this.depthAndOrder >>> 2;
  }

  /** Returns true if this set depends on data from storage. */
  public final boolean isFromStorage() {
    return children instanceof ListenableFuture;
  }

  /**
   * Returns true if the contents of this set are currently available in memory.
   *
   * <p>Only returns false if this set {@link #isFromStorage} and the contents are not fully
   * deserialized (either because the deserialization future is not complete or because it failed).
   */
  public final boolean isReady() {
    if (!isFromStorage()) {
      return true;
    }
    ListenableFuture<?> future = (ListenableFuture<?>) children;
    if (!future.isDone() || future.isCancelled()) {
      return false;
    }
    try {
      Futures.getDone(future);
      return true;
    } catch (Exception e) {
      return false;
    }
  }

  /** Returns the single element; only call this if {@link #isSingleton} returns true. */
  public final E getSingleton() {
    Preconditions.checkState(isSingleton());
    return (E) children;
  }

  /**
   * Returns an immutable list of all unique elements of this set, similar to {@link #toList}, but
   * will propagate an {@code InterruptedException}, {@link MissingFingerprintValueException}, or
   * {@link SerializationException} if one is thrown.
   */
  public final ImmutableList<E> toListInterruptibly()
      throws InterruptedException, MissingFingerprintValueException, SerializationException {
    Object actualChildren;
    if (children instanceof ListenableFuture<?> future) {
      try {
        actualChildren =
            MoreFutures.waitForFutureAndGetWithCheckedException(
                future,
                /* cancelOnInterrupt= */ false,
                MissingFingerprintValueException.class,
                SerializationException.class);
      } catch (CancellationException e) {
        throw new MissingFingerprintValueException(e);
      }
    } else {
      actualChildren = children;
    }
    return actualChildrenToList(actualChildren);
  }

  /**
   * Returns an immutable list of all unique elements of this set, similar to {@link #toList}, but
   * supports specifying a timeout for deserialization futures and propagates checked exceptions
   * associated with deserialization.
   *
   * <p>The timeout only applies to blocking for the deserialization future to become available. The
   * actual list transformation is untimed.
   *
   * <p>Checked exceptions are only possible if this nested set {@link #isFromStorage}.
   *
   * @throws InterruptedException if interrupted while blocking for a deserialization future
   * @throws TimeoutException if this set is deserializing and does not become ready within the
   *     given timeout
   * @throws MissingFingerprintValueException if this set could not be retrieved from storage
   * @throws SerializationException if one is thrown while deserializing this set
   */
  public final ImmutableList<E> toListWithTimeout(Duration timeout)
      throws InterruptedException,
          TimeoutException,
          MissingFingerprintValueException,
          SerializationException {
    Object actualChildren;
    if (children instanceof ListenableFuture<?> future) {
      try {
        actualChildren = future.get(timeout.toNanos(), NANOSECONDS);
      } catch (ExecutionException e) {
        throwIfInstanceOf(e.getCause(), InterruptedException.class);
        throwIfInstanceOf(e.getCause(), MissingFingerprintValueException.class);
        throwIfInstanceOf(e.getCause(), SerializationException.class);
        throwIfUnchecked(e.getCause());
        throw new IllegalStateException(e);
      } catch (CancellationException e) {
        throw new MissingFingerprintValueException(e);
      }
    } else {
      actualChildren = children;
    }
    return actualChildrenToList(actualChildren);
  }

  /**
   * Returns an immutable list of all unique elements of this set (including subsets) in an
   * implementation-specified order.
   *
   * <p>Prefer calling this method over {@link ImmutableList#copyOf} on this set for better
   * efficiency, as it saves an iteration.
   */
  public final ImmutableList<E> toList() {
    return actualChildrenToList(getChildrenUninterruptibly());
  }

  /**
   * Private implementation of toList which takes the actual children (the deserialized {@code
   * Object[]} if {@link #children} is a {@link ListenableFuture}).
   */
  private ImmutableList<E> actualChildrenToList(Object actualChildren) {
    if (actualChildren == EMPTY_CHILDREN) {
      return ImmutableList.of();
    }
    if (!(actualChildren instanceof Object[] array)) {
      return ImmutableList.of((E) actualChildren);
    }
    ImmutableList<E> list = expandWithCaching(array);
    return getOrder() == Order.LINK_ORDER ? list.reverse() : list;
  }

  /**
   * Returns an immutable set of all unique elements of this set (including subsets) in an
   * implementation-specified order.
   */
  public final ImmutableSet<E> toSet() {
    return ImmutableSet.copyOf(toList());
  }

  /**
   * Important: This does a full traversal of the nested set if it's not been previously traversed.
   *
   * @return the size of the nested set.
   */
  public abstract int memoizedFlattenAndGetSize();

  /**
   * Returns true if this set is equal to {@code other} based on the top-level elements and object
   * identity (==) of direct subsets. As such, this function can fail to equate {@code this} with
   * another {@code NestedSet} that holds the same elements. It will never fail to detect that two
   * {@code NestedSet}s are different, however.
   *
   * <p>If one of the sets is in the process of deserialization, returns true iff both sets depend
   * on the same future.
   *
   * @param other the {@code NestedSet} to compare against.
   */
  public final boolean shallowEquals(@Nullable NestedSet<?> other) {
    if (this == other) {
      return true;
    }

    return other != null
        && getOrder() == other.getOrder()
        && (children.equals(other.children)
            || (!isSingleton()
                && !other.isSingleton()
                && children instanceof Object[]
                && other.children instanceof Object[]
                && Arrays.equals((Object[]) children, (Object[]) other.children)));
  }

  /**
   * Returns a hash code that produces a notion of identity that is consistent with {@link
   * #shallowEquals}. In other words, if two {@code NestedSet}s are equal according to {@code
   * #shallowEquals}, then they return the same {@code shallowHashCode}.
   *
   * <p>The main reason for having these separate functions instead of reusing the standard
   * equals/hashCode is to minimize accidental use, since they are different from both standard Java
   * objects and collection-like objects.
   */
  public final int shallowHashCode() {
    // Equivalent to Objects.hash(getOrder(), childrenHash) without varargs allocation or boxing.
    int orderHash = 31 * (31 + getOrder().hashCode());
    if (isSingleton() || children instanceof ListenableFuture) {
      return orderHash + children.hashCode();
    }
    return orderHash + Arrays.hashCode((Object[]) children);
  }

  @VisibleForTesting static final int MAX_ELEMENTS_TO_STRING = 1_000_000;

  @Override
  public final String toString() {
    if (isSingleton(children)) {
      return "[" + children + "]";
    }
    if (children instanceof Future<?> future && !future.isDone()) {
      return "Deserializing NestedSet with future: " + children;
    }
    ImmutableList<?> elems = toList();
    if (elems.size() <= MAX_ELEMENTS_TO_STRING) {
      return elems.toString();
    }
    return elems.subList(0, MAX_ELEMENTS_TO_STRING)
        + " (truncated, full size "
        + elems.size()
        + ")";
  }

  @ForOverride
  abstract ImmutableList<E> expandWithCaching(Object[] children);

  /**
   * Efficient data structure for tracking the set of visited arrays during {@link NestedSet#walk}.
   * Much more CPU-efficient than general-purpose set implementations like CompactHashSet and
   * Sets.newIdentityHashSet.
   *
   * <p>Implements the set data structure via a hash table with open addressing and linear probing,
   * using the identity of the arrays for equals/hashCode.
   */
  static final class VisitedArraySet {
    private Object[][] data;
    private int size = 0;

    VisitedArraySet() {
      this.data = new Object[256][];
    }

    @CanIgnoreReturnValue
    boolean add(Object[] array) {
      int hashCode = System.identityHashCode(array);
      int probe = hash(hashCode, data.length);
      while (data[probe] != null) {
        if (data[probe] == array) {
          return false;
        }
        if (++probe == data.length) {
          probe = 0;
        }
      }
      data[probe] = array;
      if (++size * 2 >= data.length) {
        resize();
      }
      return true;
    }

    private void resize() {
      Object[][] oldData = data;
      data = new Object[oldData.length * 2][];
      for (Object[] array : oldData) {
        if (array == null) {
          continue;
        }
        int probe = hash(System.identityHashCode(array), data.length);
        while (data[probe] != null) {
          if (++probe == data.length) {
            probe = 0;
          }
        }
        data[probe] = array;
      }
    }

    private static int hash(int hashCode, int length) {
      return ((hashCode << 1) - (hashCode << 8)) & (length - 1);
    }
  }

  // Hack to share our internal array with ImmutableList/ImmutableSet, or avoid
  // a copy in cases where we can preallocate an array of the correct size.
  private static final class ArraySharingCollection<E> extends AbstractCollection<E> {
    private final Object[] array;

    ArraySharingCollection(Object[] array) {
      this.array = array;
    }

    @Override
    public Object[] toArray() {
      return array;
    }

    @Override
    public int size() {
      return array.length;
    }

    @Override
    public Iterator<E> iterator() {
      throw new UnsupportedOperationException();
    }
  }

  // ceildiv(x/y) returns ⌈x/y⌉.
  private static int ceildiv(int x, int y) {
    return (x + y - 1) / y;
  }

  /**
   * Returns a new NestedSet containing the same elements, but represented using a graph node whose
   * out-degree does not exceed {@code maxDegree}, which must be at least 2. The operation is
   * shallow, not deeply recursive. The resulting set's iteration order is undefined.
   */
  // TODO(adonovan): move this hack into BuildEventStreamer. And rename 'size' to 'degree'.
  public final NestedSet<E> splitIfExceedsMaximumSize(int maxDegree) {
    Preconditions.checkArgument(maxDegree >= 2, "maxDegree must be at least 2");
    Object children = getChildren(); // may wait for a future
    if (!(children instanceof Object[] succs)) {
      return this;
    }
    int nsuccs = succs.length;
    if (nsuccs <= maxDegree) {
      return this;
    }
    Object[] pieces = new Object[ceildiv(nsuccs, maxDegree)];
    for (int i = 0; i < pieces.length; i++) {
      int start = i * maxDegree;
      int end = Math.min(start + maxDegree, succs.length);
      if (end - start == 1) {
        // We cannot have non-leaves of size 1, so inline the singleton.
        pieces[i] = succs[start];
      } else {
        pieces[i] = Arrays.copyOfRange(succs, start, end);
      }
    }
    int depth = getApproxDepth() + 1; // may be an overapproximation

    // Each piece is now smaller than maxDegree, but there may be many pieces.
    // Recursively split pieces. (The recursion affects only the root; it
    // does not traverse into successors.) In practice, maxDegree is large
    // enough that the recursion rarely does any work.
    return NestedSet.<E>createUnowned(getOrder(), depth, pieces)
        .splitIfExceedsMaximumSize(maxDegree);
  }

  /** Returns the list of this node's successors that are themselves non-leaf nodes. */
  public final ImmutableList<NestedSet<E>> getNonLeaves() {
    Object children = getChildren(); // may wait for a future
    if (!(children instanceof Object[] array)) {
      return ImmutableList.of();
    }
    ImmutableList.Builder<NestedSet<E>> res = ImmutableList.builder();
    for (Object c : array) {
      if (c instanceof Object[]) {
        int depth = getApproxDepth() - 1; // possible overapproximation
        res.add(NestedSet.<E>createUnowned(getOrder(), depth, c));
      }
    }
    return res.build();
  }

  /**
   * Returns the list of elements (leaf nodes) of this set that are reached by following at most one
   * graph edge.
   */
  @SuppressWarnings("unchecked")
  public final ImmutableList<E> getLeaves() {
    Object children = getChildren(); // may wait for a future
    if (!(children instanceof Object[])) {
      return ImmutableList.of((E) children);
    }
    ImmutableList.Builder<E> res = ImmutableList.builder();
    for (Object c : (Object[]) children) {
      if (!(c instanceof Object[])) {
        res.add((E) c);
      }
    }
    return res.build();
  }

  /**
   * Returns a Node, an opaque reference to the logical node of the DAG that this NestedSet
   * represents.
   */
  public final Node toNode() {
    return new Node(children);
  }

  /**
   * A Node is an opaque reference to a logical node of the NestedSet DAG.
   *
   * <p>The only operation it supports is {@link Object#equals}. Branch nodes are equal if and only
   * if they refer to the same logical graph node. Leaf nodes are equal if they refer to equal
   * elements. Two distinct NestedSets may have equal elements.
   *
   * <p>Node is provided so that clients can implement their own traversals and detect when they
   * have encountered a subgraph already visited.
   */
  public static class Node {
    private final Object children;

    private Node(Object children) {
      this.children = children;
    }

    @Override
    public int hashCode() {
      return children.hashCode();
    }

    @Override
    public boolean equals(Object that) {
      return that instanceof Node && this.children.equals(((Node) that).children);
    }

    @Override
    public String toString() {
      return "NestedSet.Node@" + hashCode(); // intentionally opaque
    }
  }

  /**
   * Sets with an owner (other than {@link NestedSetOwnerScope#NO_IDENTITY_OWNER}) are equal if they
   * have the same owner and index, so that a deserialized set equals the locally analyzed set it is
   * a copy of. Sets without an owner (or with {@link NestedSetOwnerScope#NO_IDENTITY_OWNER}) use
   * identity equality. Contents are never compared, which would be too expensive.
   */
  @Override
  public boolean equals(Object other) {
    if (this == other) {
      return true;
    }
    // Comparing the order too is cheap, and keeps sets apart even if they ever get the same owner
    // and index by mistake. The depth isn't compared: equal copies can have different approximate
    // depths, e.g. when only one of them was built from interned children.
    return other instanceof NestedSet<?> that
        && owner != null
        && owner != NestedSetOwnerScope.NO_IDENTITY_OWNER
        && index == that.index
        && getOrder() == that.getOrder()
        && owner.equals(that.owner);
  }

  @Override
  public int hashCode() {
    return owner == null || owner == NestedSetOwnerScope.NO_IDENTITY_OWNER
        ? System.identityHashCode(this)
        : 31 * owner.hashCode() + index;
  }

  /** Implementation for {@code depth <= 2}, when no caching is necessary. */
  private static final class Flat<E> extends NestedSet<E> {
    Flat(Order order, int depth, Object children, @Nullable Object owner, int index) {
      super(order, depth, children, owner, index);
    }

    @Override
    public void clearCachedListRepresentation() {}

    @Override
    public int memoizedFlattenAndGetSize() {
      Object children = getChildrenUninterruptibly();
      return children instanceof Object[] array ? array.length : 1;
    }

    @Override
    ImmutableList<E> expandWithCaching(Object[] children) {
      return ImmutableList.copyOf(new ArraySharingCollection<>(children));
    }
  }

  /** Implementation for {@code depth > 2} that caches its flattened list representation. */
  private static final class Nested<E> extends NestedSet<E> {

    /**
     * Flattened list representations, keyed by the identity of the (deserialized) children array.
     *
     * <p>Most {@code Nested} instances are never flattened, so a shared map is cheaper than a
     * per-instance field: without the field, a {@code Nested} takes 24 instead of 32 bytes with
     * compact object headers. Instances sharing a children array also share the flattened list.
     * This is safe because {@link #expand} does not depend on the order; {@link Order#LINK_ORDER}
     * is applied by the caller.
     *
     * <p>Keys are weak (and compared by identity), so the map does not retain the children. Values
     * are weak rather than soft because {@link
     * com.google.devtools.build.lib.runtime.GcThrashingDetector} may throw a manual OOM before all
     * soft references are collected. See b/322474776.
     */
    private static final ConcurrentMap<Object[], ImmutableList<?>> flattenedLists =
        new MapMaker().weakKeys().weakValues().makeMap();

    Nested(Order order, int depth, Object children, @Nullable Object owner, int index) {
      super(order, depth, children, owner, index);
    }

    @Override
    public void clearCachedListRepresentation() {
      // Not yet deserialized means not yet flattened.
      if (isReady() && getChildren() instanceof Object[] array) {
        flattenedLists.remove(array);
      }
    }

    @Override
    public int memoizedFlattenAndGetSize() {
      return toList().size();
    }

    @Override
    ImmutableList<E> expandWithCaching(Object[] children) {
      ImmutableList<E> result = (ImmutableList<E>) flattenedLists.get(children);
      if (result != null) {
        return result;
      }

      // Double-checked locking on the children array, so that each array is expanded at most once
      // at
      // a time without holding a lock shared with unrelated keys. The array is private to
      // NestedSet, so no other code synchronizes on it.
      synchronized (children) {
        result = (ImmutableList<E>) flattenedLists.get(children);
        if (result == null) {
          result = expand(children);
          flattenedLists.put(children, result);
        }
      }
      return result;
    }

    private static <E> ImmutableList<E> expand(Object[] children) {
      ImmutableList<E> cached = cachedSoleTransitiveChild(children);
      if (cached != null) {
        return expandWithCachedChild(children, cached);
      }
      CompactHashSet<E> members = CompactHashSet.createWithExpectedSize(128);
      VisitedArraySet arrays = new VisitedArraySet();
      arrays.add(children);
      walk(arrays, members, children);
      return ImmutableList.copyOf(members);
    }

    @Nullable
    private static <E> ImmutableList<E> cachedSoleTransitiveChild(Object[] children) {
      Object[] transitive = null;
      for (Object child : children) {
        if (child instanceof Object[] array) {
          if (transitive != null) {
            // Multiple children may share descendants. Walk each descendant only once.
            return null;
          }
          transitive = array;
        }
      }
      return transitive == null ? null : (ImmutableList<E>) flattenedLists.get(transitive);
    }

    private static <E> ImmutableList<E> expandWithCachedChild(
        Object[] children, ImmutableList<E> cached) {
      // Count the transitive child's distinct members once, plus the direct leaves.
      long expectedSize = (long) cached.size() + children.length - 1;
      CompactHashSet<E> members =
          CompactHashSet.createWithExpectedSize((int) Math.min(expectedSize, Integer.MAX_VALUE));
      for (Object child : children) {
        if (child instanceof Object[]) {
          for (int i = 0; i < cached.size(); i++) {
            members.add(cached.get(i));
          }
        } else {
          members.add((E) child);
        }
      }
      return ImmutableList.copyOf(members);
    }

    /**
     * Performs a depth-first traversal of {@code children}, tracking visited arrays in {@code
     * arrays} and visited leaves in {@code members}.
     */
    private static <E> void walk(
        VisitedArraySet arrays, CompactHashSet<E> members, Object[] children) {
      for (Object child : children) {
        if (child instanceof Object[] array) {
          if (arrays.add(array)) {
            walk(arrays, members, array);
          }
        } else {
          members.add((E) child);
        }
      }
    }
  }
}
