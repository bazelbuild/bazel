// Copyright 2017 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization;

import com.google.common.collect.ImmutableSet;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import javax.annotation.Nullable;

/**
 * Generic object serialization/deserialization. Implementations should serialize values
 * deterministically.
 */
public interface ObjectCodec<T> extends ProfilerLocationProvider {
  /**
   * Returns the class of the objects serialized/deserialized by this codec.
   *
   * <p>This is useful for automatically dispatching to the correct codec, e.g. in {@link
   * ObjectCodecs}.
   *
   * <p>If {@link T} is an interface, then this codec will never be used by the auto-registration
   * framework in {@link ObjectCodecRegistry} unless it is explicitly invoked or {@link
   * #additionalEncodedClasses} is non-empty, since the {@link ObjectCodecRegistry} traverses the
   * concrete class hierarchy looking for matches, and will never come to an interface.
   */
  Class<? extends T> getEncodedClass();

  @Override
  default String getLocationText() {
    Class<?> encodedClass = getEncodedClass();
    String name = encodedClass.getCanonicalName();
    if (name == null) {
      name = encodedClass.getName(); // anonymous classes have a name, but no canonical name
    }
    return name + "(" + getClass().getCanonicalName() + ")";
  }

  /**
   * Returns additional subtypes of {@code T} that may be serialized/deserialized using this codec
   * without loss of information.
   *
   * <p>This method is intended for when {@code T} has multiple concrete implementations whose
   * details are known to the codec but not to the codec dispatching mechanism. It signals that the
   * dispatcher may choose to use this codec for the subtype, rather than raise {@link
   * SerializationException.NoCodecException}.
   *
   * <p>If the additional subtype already has an existing codec registered with {@link
   * ObjectCodec#getEncodedClass()}, this codec will take precedence and overwrite the other codec.
   *
   * <p>This method should not be used if the codec's serialization and deserialization methods
   * perform their own dispatching to other codecs for subtypes of {@code T}.
   *
   * <p>{@code T} itself should not be included in the returned list.
   */
  default ImmutableSet<Class<? extends T>> additionalEncodedClasses() {
    return ImmutableSet.of();
  }

  /**
   * Whether the codec should be considered for automatic registration by {@link CodecScanner}.
   *
   * <p>In order to qualify for automatic registration, the class must have a name ending in {@code
   * Codec} and have a parameterless constructor. If either of these prerequisites are not met,
   * {@link CodecScanner} will silently skip the codec even if this method returns {@code true}.
   */
  default boolean autoRegister() {
    return true;
  }

  /**
   * Describes the wire layout produced by an {@link ObjectCodec}'s {@link #serialize} method.
   *
   * <p>External deserializers can use this to verify that a codec writes an object's fields in a
   * known, predictable order without custom framing.
   */
  public enum SerializationLayout {
    /**
     * Fields are written in {@code @AutoCodec} layout: instantiator parameter order (for {@code
     * DeferredObjectCodec}-based generated codecs) or superclass-first declaration order of
     * non-static, non-transient fields (for interning generated codecs and opt-in handwritten
     * codecs that write those fields directly without custom framing).
     */
    AUTO_CODEC,
    /**
     * Fields are written in {@link DynamicCodec} layout: all non-static, non-transient fields
     * sorted alphabetically by declaring class name, then field name.
     */
    DYNAMIC_CODEC,
    /** Custom or unspecified wire layout. */
    OTHER
  }

  /**
   * Returns the wire {@link SerializationLayout} produced by this codec.
   *
   * <p>Defaults to {@link SerializationLayout#OTHER}. Handwritten codecs must only override this to
   * return {@link SerializationLayout#AUTO_CODEC} or {@link SerializationLayout#DYNAMIC_CODEC} if
   * their {@link #serialize} implementation writes the corresponding field sequence directly to
   * {@code codedOut} without extra framing bytes.
   */
  default SerializationLayout getSerializationLayout() {
    return SerializationLayout.OTHER;
  }

  /**
   * The type of codec to generate.
   *
   * <p>This determines how the codec is registered in the {@link
   * com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry}.
   */
  public enum CodecType {
    UNSTABLE_CODEC,
    STABLE_PUBLIC_CODEC,
    STABLE_PRIVATE_CODEC
  }

  /**
   * Returns the type of codec to generate.
   *
   * <p>This determines how the codec is registered in the {@link
   * com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry}.
   */
  default WireType.CodecWireType codecType() {
    return WireType.CodecWireType.UNSTABLE;
  }

  /**
   * Returns the stable tag for the codec.
   *
   * <p>This is only used for stable codecs.
   */
  default int stableTag() {
    throw new UnsupportedOperationException(
        "Only stable codecs have a stable tag. This codec type is " + codecType());
  }

  /**
   * Serializes {@code obj}, inverse of {@link #deserialize}.
   *
   * @param context {@link SerializationContext} providing additional information to the
   *     serialization process
   * @param obj the object to serialize
   * @param codedOut the {@link CodedOutputStream} to write this object into. Implementations need
   *     not call {@link CodedOutputStream#flush}, this should be handled by the caller.
   * @throws SerializationException on failure to serialize
   * @throws IOException on {@link IOException} during serialization
   */
  void serialize(SerializationContext context, T obj, CodedOutputStream codedOut)
      throws SerializationException, IOException;

  /**
   * Deserializes from {@code codedIn}, inverse of {@link #serialize}.
   *
   * @param context {@link DeserializationContext} for providing additional information to the
   *     deserialization process.
   * @param codedIn the {@link CodedInputStream} to read the serialized object from
   * @return the object deserialized from {@code codedIn}
   * @throws SerializationException on failure to deserialize
   * @throws IOException on {@link IOException} during deserialization
   */
  T deserialize(DeserializationContext context, CodedInputStream codedIn)
      throws SerializationException, IOException;

  /** Indicates when an {@link ObjectCodec} is memoized. */
  enum MemoizationTiming {
    /**
     * Indicates that the value is memoized before recursing to its children, so that it is
     * available to form cyclic references from its children. If this timing is used, {@link
     * DeserializationContext#registerInitialValue} must be called during the {@link #deserialize}
     * method.
     *
     * <p>This should be used for all types where it is feasible to provide an initial value. Any
     * cycle that does not go through at least one {@code BEFORE} type of value (e.g., a
     * pathological self-referential tuple) is unserializable.
     */
    BEFORE,

    /**
     * Indicates that the value is memoized after recursing to its children, so that it cannot be
     * referred to until after it has been constructed (regardless of whether its children are still
     * under construction).
     *
     * <p>This is typically used for immutable types, since they cannot be created by mutating an
     * initial value.
     */
    AFTER
  }

  /**
   * Returns the memoization timing for this codec.
   *
   * <p>If set to {@link MemoizationTiming#BEFORE}, then {@link
   * DeserializationContext#registerInitialValue} must be called first in the {@link #deserialize}
   * method, before delegating to any other codecs.
   *
   * <p>Implementations of this method should just return a constant, since the choice of timing is
   * usually intrinsic to {@link T}.
   */
  default MemoizationTiming getMemoizationTiming() {
    return MemoizationTiming.AFTER;
  }

  /** Indicates whether memoization should use reference equality or value equality. */
  enum MemoizationEquality {
    /** Memoize using reference identity ({@code ==} and {@link System#identityHashCode}). */
    BY_REFERENCE,
    /**
     * Memoize using value equality ({@link Object#equals} and {@link Object#hashCode}).
     *
     * <p>Can be used to ensure deterministic serialization for interned objects.
     */
    BY_VALUE
  }

  /**
   * Returns the memoization equality strategy for the given object.
   *
   * <p>By default, returns {@link MemoizationEquality#BY_REFERENCE}.
   */
  default MemoizationEquality getMemoizationEquality(T obj) {
    return MemoizationEquality.BY_REFERENCE;
  }

  /**
   * Checks that {@code obj} is assignable to either {@link #getEncodedClass} or one of the {@link
   * #additionalEncodedClasses}.
   */
  @SuppressWarnings("unchecked")
  default T safeCast(@Nullable Object obj) throws SerializationException {
    if (obj == null) {
      return null;
    }
    Class<?> type = obj.getClass();
    if (getEncodedClass().isAssignableFrom(type)) {
      return (T) obj;
    }
    ImmutableSet<Class<? extends T>> additionalTypes = additionalEncodedClasses();
    if (additionalTypes.contains(obj)) {
      return (T) obj;
    }
    for (Class<?> expectedType : additionalTypes) {
      if (expectedType.isAssignableFrom(type)) {
        return (T) obj;
      }
    }
    throw new SerializationException(
        "Object "
            + obj
            + ") has type "
            + type.getName()
            + " but expected type one of "
            + ImmutableSet.builder()
                .add(getEncodedClass())
                .addAll(additionalEncodedClasses())
                .build());
  }
}
