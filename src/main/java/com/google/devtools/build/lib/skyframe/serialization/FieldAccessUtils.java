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
package com.google.devtools.build.lib.skyframe.serialization;

import static com.google.common.base.Preconditions.checkArgument;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.reflect.Field;

/**
 * Unreflected {@link MethodHandle} helpers for reflective field access in serialization codecs.
 *
 * <p>{@link #unreflectAdaptedGetter} and {@link #unreflectAdaptedSetter} adapt receiver and
 * non-primitive field types to {@link Object} via {@link MethodHandle#asType} so generic callers
 * such as {@link DynamicCodec} can invoke them with {@link MethodHandle#invokeExact}. {@link
 * #unreflectTypedSetter} keeps the receiver typed for callers such as {@code AutoCodec}-generated
 * codecs that can name the target class, while still allowing reference values to be typed as
 * {@link Object} when the field's declared type is inaccessible from the generated codec's package.
 */
public final class FieldAccessUtils {

  private static final MethodHandles.Lookup LOOKUP = MethodHandles.lookup();

  /**
   * Returns a getter {@link MethodHandle} for {@code field} adapted to exact signature {@code
   * (Object)returnType}.
   */
  public static MethodHandle unreflectAdaptedGetter(Field field, Class<?> returnType) {
    try {
      field.setAccessible(true);
      return LOOKUP.unreflectGetter(field).asType(MethodType.methodType(returnType, Object.class));
    } catch (IllegalAccessException e) {
      throw new IllegalStateException("Failed to unreflect getter for " + field, e);
    }
  }

  /**
   * Returns a setter {@link MethodHandle} for {@code field} adapted to exact signature {@code
   * (Object, valueType)void}.
   */
  public static MethodHandle unreflectAdaptedSetter(Field field, Class<?> valueType) {
    try {
      field.setAccessible(true);
      return LOOKUP
          .unreflectSetter(field)
          .asType(MethodType.methodType(void.class, Object.class, valueType));
    } catch (IllegalAccessException e) {
      throw new IllegalStateException("Failed to unreflect setter for " + field, e);
    }
  }

  /**
   * Returns a setter {@link MethodHandle} for {@code field} with exact signature {@code
   * (targetType, valueType)void}, for callers that can name {@code targetType}.
   *
   * <p>{@code targetType}, the type of the object the setter writes to, must be the field's
   * declaring class or a subclass of it, so that, unlike {@link #unreflectAdaptedSetter}, the
   * target needs no cast. {@code valueType} is the field's type, or {@code Object} to cast the
   * value inside the setter.
   *
   * @throws IllegalArgumentException if {@code targetType} is not a subclass of the field's
   *     declaring class
   */
  public static MethodHandle unreflectTypedSetter(
      Field field, Class<?> targetType, Class<?> valueType) {
    checkArgument(
        field.getDeclaringClass().isAssignableFrom(targetType),
        "%s does not declare or inherit %s",
        targetType,
        field);
    try {
      field.setAccessible(true);
      return LOOKUP
          .unreflectSetter(field)
          .asType(MethodType.methodType(void.class, targetType, valueType));
    } catch (IllegalAccessException e) {
      throw new IllegalStateException("Failed to unreflect setter for " + field, e);
    }
  }

  private FieldAccessUtils() {}
}
