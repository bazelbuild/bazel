// Copyright 2018 The Bazel Authors. All rights reserved.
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

import static com.google.common.base.Throwables.throwIfUnchecked;
import static com.google.devtools.build.lib.skyframe.serialization.CodecHelpers.readChar;
import static com.google.devtools.build.lib.skyframe.serialization.CodecHelpers.readShort;
import static com.google.devtools.build.lib.skyframe.serialization.CodecHelpers.writeChar;
import static com.google.devtools.build.lib.skyframe.serialization.CodecHelpers.writeShort;
import static com.google.devtools.build.lib.skyframe.serialization.FieldAccessUtils.unreflectAdaptedGetter;
import static com.google.devtools.build.lib.skyframe.serialization.FieldAccessUtils.unreflectAdaptedSetter;
import static com.google.devtools.build.lib.unsafe.UnsafeProvider.unsafe;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext.FieldSetter;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import java.io.IOException;
import java.lang.invoke.MethodHandle;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** A codec that serializes arbitrary types. */
public final class DynamicCodec extends AsyncObjectCodec<Object> {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final Class<?> type;
  private final FieldHandler[] handlers;
  private final SerializationLayout serializationLayout;

  @SuppressWarnings("AvoidObjectArrays") // less overhead
  private DynamicCodec(
      Class<?> type, FieldHandler[] handlers, SerializationLayout serializationLayout) {
    this.type = type;
    this.handlers = handlers;
    this.serializationLayout = serializationLayout;
  }

  /** Creates a codec instance for {@code type}. */
  public static DynamicCodec create(Class<?> type) {
    return new DynamicCodec(type, getFieldHandlers(type), SerializationLayout.DYNAMIC_CODEC);
  }

  /** Creates a codec instance with custom handlers for specified fields. */
  public static DynamicCodec createWithOverrides(
      Class<?> type, Map<Field, FieldHandler> overrides) {
    LinkedHashMap<Field, FieldHandler> handlers = getFieldHandlerMap(type);
    for (Map.Entry<Field, FieldHandler> override : overrides.entrySet()) {
      FieldHandler previous = handlers.put(override.getKey(), override.getValue());
      if (previous == null) {
        throw new IllegalArgumentException(
            String.format(
                "An override was specified for %s but no such field was present in the default"
                    + " dynamic codec for %s.",
                override.getKey(), type));
      }
    }
    return new DynamicCodec(
        type,
        handlers.values().toArray(FieldHandler[]::new),
        overrides.isEmpty() ? SerializationLayout.DYNAMIC_CODEC : SerializationLayout.OTHER);
  }

  @Override
  public Class<?> getEncodedClass() {
    return type;
  }

  @Override
  public SerializationLayout getSerializationLayout() {
    return serializationLayout;
  }

  @Override
  @SuppressWarnings("LogAndThrow") // Want the full stack trace.
  public void serialize(SerializationContext context, Object obj, CodedOutputStream codedOut)
      throws SerializationException, IOException {
    for (FieldHandler handler : handlers) {
      try {
        handler.serialize(context, codedOut, obj);
      } catch (SerializationException e) {
        logger.atSevere().withCause(e).log(
            "Unserializable object and superclass: %s %s", obj, obj.getClass().getSuperclass());
        e.addTrail(type);
        throw e;
      }
    }
  }

  @Override
  @SuppressWarnings("LogAndThrow") // Want the full stack trace.
  public Object deserializeAsync(AsyncDeserializationContext context, CodedInputStream codedIn)
      throws SerializationException, IOException {
    Object instance;
    try {
      // Unlike its memory-access methods, Unsafe.allocateInstance isn't deprecated by JEP 471.
      instance = unsafe().allocateInstance(type);
    } catch (InstantiationException e) {
      throw new SerializationException("Could not instantiate object of type: " + type, e);
    }
    context.registerInitialValue(instance);

    for (FieldHandler handler : handlers) {
      try {
        handler.deserialize(context, codedIn, instance);
      } catch (SerializationException e) {
        logger.atSevere().withCause(e).log(
            "Failed to deserialize object with superclass: %s %s",
            instance, instance.getClass().getSuperclass());
        e.addTrail(type);
        throw e;
      }
    }
    return instance;
  }

  /** Handles serialization of a field. */
  public interface FieldHandler {
    void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws SerializationException, IOException;

    void deserialize(AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws SerializationException, IOException;
  }

  /**
   * Computes the default {@link FieldHandler}s that would be used for the given type.
   *
   * <p>The entries are ordered by {@link FieldComparator} for determinism. The returned value is a
   * fresh copy that the caller may freely modify.
   */
  @SuppressWarnings("NonApiType") // type communicates fixed ordering
  private static <T> LinkedHashMap<Field, FieldHandler> getFieldHandlerMap(Class<T> type) {
    LinkedHashMap<Field, FieldHandler> handlers = new LinkedHashMap<>();
    for (Field field : getSerializableFields(type)) {
      handlers.put(field, getHandlerForField(field));
    }
    return handlers;
  }

  /**
   * Base class for {@link FieldHandler}s backed by adapted {@link MethodHandle}s.
   *
   * <p>Subclasses repeat the {@code try { invokeExact(...); } catch (Throwable t) ...} boilerplate
   * rather than delegating to a shared helper because {@link MethodHandle#invokeExact} is
   * signature-polymorphic: the primitive return and argument types must be statically written at
   * each call site (e.g., {@code (boolean) getter.invokeExact(obj)}) so {@code javac} emits unboxed
   * primitive descriptors ({@code (Object)Z}, {@code (Object, Z)V}) without boxing through {@link
   * Object}.
   */
  private abstract static class MethodHandleFieldHandler implements FieldHandler {
    final MethodHandle getter;
    final MethodHandle setter;

    private MethodHandleFieldHandler(Field field, Class<?> handleType) {
      this.getter = unreflectAdaptedGetter(field, handleType);
      this.setter = unreflectAdaptedSetter(field, handleType);
    }
  }

  private static final class BooleanHandler extends MethodHandleFieldHandler {
    private BooleanHandler(Field field) {
      super(field, boolean.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      boolean value;
      try {
        value = (boolean) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeBoolNoTag(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      boolean value = codedIn.readBool();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class ByteHandler extends MethodHandleFieldHandler {
    private ByteHandler(Field field) {
      super(field, byte.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      byte value;
      try {
        value = (byte) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeRawByte(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      byte value = codedIn.readRawByte();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class ShortHandler extends MethodHandleFieldHandler {
    private ShortHandler(Field field) {
      super(field, short.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      short value;
      try {
        value = (short) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      writeShort(codedOut, value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      short value = readShort(codedIn);
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class CharHandler extends MethodHandleFieldHandler {
    private CharHandler(Field field) {
      super(field, char.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      char value;
      try {
        value = (char) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      writeChar(codedOut, value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      char value = readChar(codedIn);
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class IntHandler extends MethodHandleFieldHandler {
    private IntHandler(Field field) {
      super(field, int.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      int value;
      try {
        value = (int) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeInt32NoTag(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      int value = codedIn.readInt32();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class LongHandler extends MethodHandleFieldHandler {
    private LongHandler(Field field) {
      super(field, long.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      long value;
      try {
        value = (long) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeInt64NoTag(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      long value = codedIn.readInt64();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class FloatHandler extends MethodHandleFieldHandler {
    private FloatHandler(Field field) {
      super(field, float.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      float value;
      try {
        value = (float) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeFloatNoTag(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      float value = codedIn.readFloat();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class DoubleHandler extends MethodHandleFieldHandler {
    private DoubleHandler(Field field) {
      super(field, double.class);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException {
      double value;
      try {
        value = (double) getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      codedOut.writeDoubleNoTag(value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException {
      double value = codedIn.readDouble();
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class ObjectHandler extends MethodHandleFieldHandler
      implements FieldSetter<Object> {
    private final Class<?> type;

    private ObjectHandler(Field field) {
      super(field, Object.class);
      this.type = field.getType();
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException, SerializationException {
      Object value;
      try {
        value = getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      context.serialize(value, codedOut);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException, SerializationException {
      context.deserialize(codedIn, obj, (FieldSetter<Object>) this);
    }

    @Override
    public void set(Object target, Object fieldValue) throws SerializationException {
      if (!type.isInstance(fieldValue)) {
        throw new SerializationException(
            "Field "
                + fieldValue
                + " was not instance of "
                + type
                + " (was "
                + fieldValue.getClass()
                + ")");
      }
      try {
        setter.invokeExact(target, fieldValue);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static final class ArrayHandler extends MethodHandleFieldHandler {
    private final ArrayProcessor arrayProcessor;
    private final Class<?> type;

    private ArrayHandler(Field field) {
      super(field, Object.class);
      this.type = field.getType();
      this.arrayProcessor = ArrayProcessor.forType(type);
    }

    @Override
    public void serialize(SerializationContext context, CodedOutputStream codedOut, Object obj)
        throws IOException, SerializationException {
      Object value;
      try {
        value = getter.invokeExact(obj);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
      arrayProcessor.serialize(context, codedOut, type, value);
    }

    @Override
    public void deserialize(
        AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
        throws IOException, SerializationException {
      Object value = arrayProcessor.deserialize(context, codedIn, type);
      try {
        setter.invokeExact(obj, value);
      } catch (Throwable t) {
        throwIfUnchecked(t);
        throw new AssertionError(t);
      }
    }
  }

  private static <T> FieldHandler[] getFieldHandlers(Class<T> type) {
    List<Field> fields = getSerializableFields(type);

    FieldHandler[] handlers = new FieldHandler[fields.size()];
    int i = 0;
    for (Field field : fields) {
      handlers[i++] = getHandlerForField(field);
    }
    return handlers;
  }

  /**
   * Returns the fields of {@code type} that are serialized, in wire order: non-static,
   * non-transient fields declared by {@code type} and its superclasses, ordered by {@link
   * FieldComparator}.
   */
  @VisibleForTesting
  static <T> List<Field> getSerializableFields(Class<T> type) {
    ArrayList<Field> fields = new ArrayList<>();
    for (Class<? super T> next = type; next != null; next = next.getSuperclass()) {
      for (Field field : next.getDeclaredFields()) {
        if ((field.getModifiers() & (Modifier.STATIC | Modifier.TRANSIENT)) != 0) {
          continue; // Skips static or transient fields.
        }
        fields.add(field);
      }
    }
    // NB: it's tempting to try to simplify this by ordering by offset, but it looks like offsets
    // are not guaranteed to be stable, which is needed for deterministic serialization.
    Collections.sort(fields, new FieldComparator());
    return fields;
  }

  private static FieldHandler getHandlerForField(Field field) {
    Class<?> fieldType = field.getType();
    if (fieldType.isPrimitive()) {
      if (fieldType.equals(boolean.class)) {
        return new BooleanHandler(field);
      } else if (fieldType.equals(byte.class)) {
        return new ByteHandler(field);
      } else if (fieldType.equals(short.class)) {
        return new ShortHandler(field);
      } else if (fieldType.equals(char.class)) {
        return new CharHandler(field);
      } else if (fieldType.equals(int.class)) {
        return new IntHandler(field);
      } else if (fieldType.equals(long.class)) {
        return new LongHandler(field);
      } else if (fieldType.equals(float.class)) {
        return new FloatHandler(field);
      } else if (fieldType.equals(double.class)) {
        return new DoubleHandler(field);
      } else {
        throw new UnsupportedOperationException(
            "Unexpected primitive field type " + fieldType + " for " + field.getDeclaringClass());
      }
    } else if (fieldType.isArray()) {
      return new ArrayHandler(field);
    }
    return new ObjectHandler(field);
  }

  private static final class FieldComparator implements Comparator<Field> {
    @Override
    public int compare(Field f1, Field f2) {
      int classCompare =
          f1.getDeclaringClass().getName().compareTo(f2.getDeclaringClass().getName());
      if (classCompare != 0) {
        return classCompare;
      }
      return f1.getName().compareTo(f2.getName());
    }
  }
}
