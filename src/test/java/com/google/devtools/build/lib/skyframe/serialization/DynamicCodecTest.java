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

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.auto.value.AutoValue;
import com.google.auto.value.extension.memoized.Memoized;
import com.google.common.collect.ImmutableClassToInstanceMap;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.skyframe.serialization.DynamicCodec.FieldHandler;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.CodedOutputStream;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.BufferedInputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link DynamicCodec}. */
@RunWith(TestParameterInjector.class)
public final class DynamicCodecTest {
  private static final ObjectCodecs CODECS = new ObjectCodecs(AutoRegistry.get());

  /**
   * Subject classes are marked with {@code AutoCodec} so the generated codecs are in the scanned
   * registry.
   *
   * <p>Creates a different instance, replacing those with {@link DynamicCodec} instances.
   */
  private static final ObjectCodecs CODECS_WITH_DYNAMIC_CODEC =
      new ObjectCodecs(
          AutoRegistry.get()
              .getBuilder()
              .add(DynamicCodec.create(PrimitiveTypesSubject.class))
              .add(DynamicCodec.create(ArrayTypesSubject.class))
              .add(DynamicCodec.create(NestedArrayTypesSubject.class))
              .add(DynamicCodec.create(PrimitiveTypesSubject.PrimitiveTypesInternedSubject.class))
              .add(DynamicCodec.create(ArrayTypesSubject.ArrayTypesInternedSubject.class))
              .add(
                  DynamicCodec.create(
                      NestedArrayTypesSubject.NestedArrayTypesInternedSubject.class))
              .build());

  private static class SimpleExample {
    private final String elt;
    private final String elt2;
    private final int x;

    private SimpleExample(String elt, String elt2, int x) {
      this.elt = elt;
      this.elt2 = elt2;
      this.x = x;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof SimpleExample that)) {
        return false;
      }
      return Objects.equals(elt, that.elt) && Objects.equals(elt2, that.elt2) && x == that.x;
    }
  }

  @Test
  public void testExample() throws Exception {
    new SerializationTester(new SimpleExample("a", "b", -5), new SimpleExample("a", null, 10))
        .addCodec(DynamicCodec.create(SimpleExample.class))
        .makeMemoizing()
        .runTests();
  }

  private static class ExampleSubclass extends SimpleExample {
    private final String elt; // duplicate name with superclass

    private ExampleSubclass(String elt1, String elt2, String elt3, int x) {
      super(elt1, elt2, x);
      this.elt = elt3;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ExampleSubclass that)) {
        return false;
      }
      if (!super.equals(other)) {
        return false;
      }
      return Objects.equals(elt, that.elt);
    }
  }

  @Test
  public void testExampleSubclass() throws Exception {
    new SerializationTester(
            new ExampleSubclass("a", "b", "c", 0), new ExampleSubclass("a", null, null, 15))
        .addCodec(DynamicCodec.create(ExampleSubclass.class))
        .makeMemoizing()
        .runTests();
  }

  private static class ExampleSmallPrimitives {
    private final Void v;
    private final boolean bit;
    private final byte b;
    private final short s;
    private final char c;

    private ExampleSmallPrimitives(boolean bit, byte b, short s, char c) {
      this.v = null;
      this.bit = bit;
      this.b = b;
      this.s = s;
      this.c = c;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ExampleSmallPrimitives that)) {
        return false;
      }
      return v == that.v && bit == that.bit && b == that.b && s == that.s && c == that.c;
    }
  }

  @Test
  public void testExampleSmallPrimitives() throws Exception {
    new SerializationTester(
            new ExampleSmallPrimitives(false, (byte) 0, (short) 0, 'a'),
            new ExampleSmallPrimitives(false, (byte) 120, (short) 18000, 'x'),
            new ExampleSmallPrimitives(true, Byte.MIN_VALUE, Short.MIN_VALUE, Character.MIN_VALUE),
            new ExampleSmallPrimitives(true, Byte.MAX_VALUE, Short.MAX_VALUE, Character.MAX_VALUE))
        .addCodec(DynamicCodec.create(ExampleSmallPrimitives.class))
        .makeMemoizing()
        .runTests();
  }

  private static class ExampleMediumPrimitives {
    private final int i;
    private final float f;

    private ExampleMediumPrimitives(int i, float f) {
      this.i = i;
      this.f = f;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ExampleMediumPrimitives that)) {
        return false;
      }
      return i == that.i && f == that.f;
    }
  }

  @Test
  public void testExampleMediumPrimitives() throws Exception {
    new SerializationTester(
            new ExampleMediumPrimitives(12345, 1e12f),
            new ExampleMediumPrimitives(67890, -6e9f),
            new ExampleMediumPrimitives(Integer.MIN_VALUE, Float.MIN_VALUE),
            new ExampleMediumPrimitives(Integer.MAX_VALUE, Float.MAX_VALUE))
        .addCodec(DynamicCodec.create(ExampleMediumPrimitives.class))
        .makeMemoizing()
        .runTests();
  }

  private static class ExampleLargePrimitives {
    private final long l;
    private final double d;

    private ExampleLargePrimitives(long l, double d) {
      this.l = l;
      this.d = d;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ExampleLargePrimitives that)) {
        return false;
      }
      return l == that.l && d == that.d;
    }
  }

  @Test
  public void testExampleLargePrimitives() throws Exception {
    new SerializationTester(
            new ExampleLargePrimitives(12345346523453L, 1e300),
            new ExampleLargePrimitives(678900093045L, -9e180),
            new ExampleLargePrimitives(Long.MIN_VALUE, Double.MIN_VALUE),
            new ExampleLargePrimitives(Long.MAX_VALUE, Double.MAX_VALUE))
        .addCodec(DynamicCodec.create(ExampleLargePrimitives.class))
        .makeMemoizing()
        .runTests();
  }

  private static class ArrayExample {
    String[] text;
    byte[] numbers;
    char[] chars;
    long[] longs;

    private ArrayExample(String[] text, byte[] numbers, char[] chars, long[] longs) {
      this.text = text;
      this.numbers = numbers;
      this.chars = chars;
      this.longs = longs;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ArrayExample that)) {
        return false;
      }
      return Arrays.equals(text, that.text)
          && Arrays.equals(numbers, that.numbers)
          && Arrays.equals(chars, that.chars)
          && Arrays.equals(longs, that.longs);
    }
  }

  @Test
  public void testArray() throws Exception {
    new SerializationTester(
            new ArrayExample(null, null, null, null),
            new ArrayExample(new String[] {}, new byte[] {}, new char[] {}, new long[] {}),
            new ArrayExample(
                new String[] {"a", "b", "cde"},
                new byte[] {-1, 0, 1},
                new char[] {'a', 'b', 'c', 'x', 'y', 'z'},
                new long[] {Long.MAX_VALUE, Long.MIN_VALUE, 27983741982341L, 52893748523495834L}))
        .addCodec(DynamicCodec.create(ArrayExample.class))
        .runTests();
  }

  private static class NestedArrayExample {
    int[][] numbers;

    private NestedArrayExample(int[][] numbers) {
      this.numbers = numbers;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof NestedArrayExample that)) {
        return false;
      }
      return Arrays.deepEquals(numbers, that.numbers);
    }
  }

  @Test
  public void testNestedArray() throws Exception {
    new SerializationTester(
            new NestedArrayExample(null),
            new NestedArrayExample(
                new int[][] {
                  {1, 2, 3},
                  {4, 5, 6, 9},
                  {7}
                }),
            new NestedArrayExample(new int[][] {{1, 2, 3}, null, {7}}))
        .addCodec(DynamicCodec.create(NestedArrayExample.class))
        .runTests();
  }

  private static class CycleA {
    private final int value;
    private CycleB b;

    private CycleA(int value) {
      this.value = value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      // Integrity check. Not really part of equals.
      assertThat(b.a).isEqualTo(this);
      if (!(other instanceof CycleA that)) {
        return false;
      }
      // Consistency check. Not really part of equals.
      assertThat(that.b.a).isEqualTo(that);
      return value == that.value && b.value() == that.b.value;
    }
  }

  private static class CycleB {
    private final int value;
    private CycleA a;

    private CycleB(int value) {
      this.value = value;
    }

    public int value() {
      return value;
    }
  }

  private static CycleA createCycle(int valueA, int valueB) {
    CycleA a = new CycleA(valueA);
    a.b = new CycleB(valueB);
    a.b.a = a;
    return a;
  }

  @Test
  public void testCyclic() throws Exception {
    new SerializationTester(createCycle(1, 2), createCycle(3, 4))
        .addCodec(DynamicCodec.create(CycleA.class))
        .addCodec(DynamicCodec.create(CycleB.class))
        .makeMemoizing()
        .runTests();
  }

  enum EnumExample {
    ZERO,
    ONE,
    TWO,
    THREE
  }

  static class PrimitiveExample {

    private final boolean booleanValue;
    private final int intValue;
    private final double doubleValue;
    private final EnumExample enumValue;
    private final String stringValue;

    PrimitiveExample(
        boolean booleanValue,
        int intValue,
        double doubleValue,
        EnumExample enumValue,
        String stringValue) {
      this.booleanValue = booleanValue;
      this.intValue = intValue;
      this.doubleValue = doubleValue;
      this.enumValue = enumValue;
      this.stringValue = stringValue;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (!(object instanceof PrimitiveExample that)) {
        return false;
      }
      return booleanValue == that.booleanValue
          && intValue == that.intValue
          && doubleValue == that.doubleValue
          && Objects.equals(enumValue, that.enumValue)
          && Objects.equals(stringValue, that.stringValue);
    }
  }

  @Test
  public void testPrimitiveExample() throws Exception {
    new SerializationTester(
            new PrimitiveExample(true, 1, 1.1, EnumExample.ZERO, "foo"),
            new PrimitiveExample(false, -1, -5.5, EnumExample.ONE, "bar"),
            new PrimitiveExample(true, 5, 20.0, EnumExample.THREE, null),
            new PrimitiveExample(true, 100, 100, null, "hello"))
        .addCodec(DynamicCodec.create(PrimitiveExample.class))
        .addCodec(new EnumCodec<>(EnumExample.class))
        .setRepetitions(100000)
        .runTests();
  }

  private static class NoCodecExample2 {
    @SuppressWarnings("unused")
    private final BufferedInputStream noCodec = new BufferedInputStream(null);
  }

  private static class NoCodecExample1 {
    @SuppressWarnings("unused")
    private final NoCodecExample2 noCodec = new NoCodecExample2();
  }

  @Test
  public void testNoCodecExample() {
    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get()
                .getBuilder()
                .addClassName(NoCodecExample1.class.getName())
                .addClassName(NoCodecExample2.class.getName())
                .build(),
            ImmutableClassToInstanceMap.of());
    SerializationException.NoCodecException expected =
        assertThrows(
            SerializationException.NoCodecException.class,
            () -> codecs.serializeMemoized(new NoCodecExample1()));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "java.io.BufferedInputStream ["
                + "java.io.BufferedInputStream, "
                + "com.google.devtools.build.lib.skyframe.serialization."
                + "DynamicCodecTest$NoCodecExample2, "
                + "com.google.devtools.build.lib.skyframe.serialization."
                + "DynamicCodecTest$NoCodecExample1]");
  }

  private static class SpecificObject {}

  private static class SpecificObjectWrapper {
    @SuppressWarnings("unused")
    private final SpecificObject field;

    SpecificObjectWrapper(SpecificObject field) {
      this.field = field;
    }
  }

  @Test
  public void overGeneralCodec() throws Exception {
    // Class must be hidden from other tests.
    class OverGeneralCodec implements ObjectCodec<Object> {
      @Override
      public Class<?> getEncodedClass() {
        return Object.class;
      }

      @Override
      public void serialize(SerializationContext context, Object obj, CodedOutputStream codedOut) {}

      @Override
      public Object deserialize(DeserializationContext context, CodedInputStream codedIn) {
        return new Object();
      }
    }
    ObjectCodecRegistry registry =
        ObjectCodecRegistry.newBuilder()
            .add(DynamicCodec.create(SpecificObjectWrapper.class))
            .add(new OverGeneralCodec())
            .build();
    ObjectCodecs codecs = new ObjectCodecs(registry);
    ByteString bytes = codecs.serializeMemoized(new SpecificObjectWrapper(new SpecificObject()));
    SerializationException expected =
        assertThrows(SerializationException.class, () -> codecs.deserializeMemoized(bytes));
    assertThat(expected)
        .hasMessageThat()
        .contains(
            "was not instance of class "
                + "com.google.devtools.build.lib.skyframe.serialization."
                + "DynamicCodecTest$SpecificObject");
  }

  @Test
  public void overGeneralCodecOkWhenNull() throws Exception {
    // Class must be hidden from other tests.
    class OverGeneralCodec implements ObjectCodec<Object> {
      @Override
      public Class<?> getEncodedClass() {
        return Object.class;
      }

      @Override
      public void serialize(SerializationContext context, Object obj, CodedOutputStream codedOut) {}

      @Override
      public Object deserialize(DeserializationContext context, CodedInputStream codedIn) {
        return new Object();
      }
    }
    ObjectCodecRegistry registry =
        ObjectCodecRegistry.newBuilder()
            .add(DynamicCodec.create(SpecificObjectWrapper.class))
            .add(new OverGeneralCodec())
            .build();
    ObjectCodecs codecs = new ObjectCodecs(registry);
    ByteString bytes = codecs.serializeMemoized(new SpecificObjectWrapper(null));
    Object deserialized = codecs.deserializeMemoized(bytes);
    assertThat(deserialized).isInstanceOf(SpecificObjectWrapper.class);
    assertThat(((SpecificObjectWrapper) deserialized).field).isNull();
  }

  private static class CustomHandlerExample {
    private final String text;
    private Object tricky;

    private CustomHandlerExample(String text, Object tricky) {
      this.text = text;
      this.tricky = tricky;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof CustomHandlerExample that)) {
        return false;
      }
      return Objects.equals(text, that.text) && Objects.equals(tricky, that.tricky);
    }
  }

  /** An object for testing that can't be serialized. */
  private static final Object NOT_SERIALIZABLE =
      new Object() {
        @Override
        public String toString() {
          return "not serializable";
        }
      };

  @Test
  public void customFieldHandler_counterfactual() throws Exception {
    // Verifies that a naive DynamicCodec instance cannot serialize the `NOT_SERIALIZABLE` object.
    ObjectCodecs codecs =
        new ObjectCodecs(
            ObjectCodecRegistry.newBuilder()
                .add(DynamicCodec.create(CustomHandlerExample.class))
                .build());
    SerializationException expected =
        assertThrows(
            SerializationException.class,
            () -> codecs.serialize(new CustomHandlerExample("hello", NOT_SERIALIZABLE)));
    assertThat(expected).hasMessageThat().contains("No default codec available");
  }

  @Test
  public void customFieldHandler() throws Exception {
    // Overrides the handler for the field "tricky".
    DynamicCodec customCodec =
        DynamicCodec.createWithOverrides(
            CustomHandlerExample.class,
            ImmutableMap.of(
                CustomHandlerExample.class.getDeclaredField("tricky"),
                new FieldHandler() {
                  @Override
                  public void serialize(
                      SerializationContext context, CodedOutputStream codedOut, Object obj)
                      throws IOException {
                    CustomHandlerExample subject = (CustomHandlerExample) obj;
                    codedOut.writeBoolNoTag(subject.tricky != null);
                  }

                  @Override
                  public void deserialize(
                      AsyncDeserializationContext context, CodedInputStream codedIn, Object obj)
                      throws IOException {
                    if (codedIn.readBool()) {
                      ((CustomHandlerExample) obj).tricky = NOT_SERIALIZABLE;
                    }
                  }
                }));

    // The NOT_SERIALIZABLE object round-trips successfully with the custom handler.
    new SerializationTester(
            new CustomHandlerExample("a", null), new CustomHandlerExample("b ", NOT_SERIALIZABLE))
        .addCodec(customCodec)
        .runTests();
    assertThat(customCodec.getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.OTHER);
  }

  @Test
  public void getSerializationLayout() {
    assertThat(DynamicCodec.create(SimpleExample.class).getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.DYNAMIC_CODEC);
    assertThat(
            DynamicCodec.createWithOverrides(CustomHandlerExample.class, ImmutableMap.of())
                .getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.DYNAMIC_CODEC);

    ObjectCodec<Object> customObjectCodec =
        new ObjectCodec<>() {
          @Override
          public Class<?> getEncodedClass() {
            return Object.class;
          }

          @Override
          public void serialize(
              SerializationContext context, Object obj, CodedOutputStream codedOut) {}

          @Override
          public Object deserialize(DeserializationContext context, CodedInputStream codedIn) {
            return new Object();
          }
        };
    assertThat(customObjectCodec.getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.OTHER);
  }

  @Test
  public void testPrimitiveTypes(
      @TestParameter boolean useDynamicCodec, @TestParameter boolean useInternedSubject)
      throws Exception {
    var codecs = useDynamicCodec ? CODECS_WITH_DYNAMIC_CODEC : CODECS;
    var subject =
        useInternedSubject
            ? new PrimitiveTypesSubject.PrimitiveTypesInternedSubject(/* unused= */ null)
            : new PrimitiveTypesSubject(/* unused= */ null);

    ByteString serialized = codecs.serialize(subject);
    var deserialized = (PrimitiveTypesSubject) codecs.deserialize(serialized);

    assertThat(deserialized.aBool).isTrue();
    assertThat(deserialized.aByte).isEqualTo((byte) 0x15);
    assertThat(deserialized.aShort).isEqualTo(Short.MIN_VALUE);
    assertThat(deserialized.aChar).isEqualTo((char) 32768);
    assertThat(deserialized.anInt).isEqualTo(-1);
    assertThat(deserialized.aLong).isEqualTo(Long.MAX_VALUE);
    assertThat(deserialized.aFloat).isEqualTo(-0.01F);
    assertThat(deserialized.aDouble).isEqualTo(1e100);
    assertThat(deserialized.anObject).isEqualTo("hello");

    assertThat(deserialized.tBool).isFalse();
    assertThat(deserialized.tByte).isEqualTo((byte) 0);
    assertThat(deserialized.tShort).isEqualTo((short) 0);
    assertThat(deserialized.tChar).isEqualTo((char) 0);
    assertThat(deserialized.tInt).isEqualTo(0);
    assertThat(deserialized.tLong).isEqualTo(0L);
    assertThat(deserialized.tFloat).isEqualTo(0F);
    assertThat(deserialized.tDouble).isEqualTo(0D);
    assertThat(deserialized.tObject).isNull();

    ByteString reserialized = codecs.serialize(deserialized);
    assertThat(serialized).isEqualTo(reserialized);
  }

  @Test
  public void testArrayTypes(
      @TestParameter boolean useDynamicCodec, @TestParameter boolean useInternedSubject)
      throws Exception {
    var codecs = useDynamicCodec ? CODECS_WITH_DYNAMIC_CODEC : CODECS;
    var subject =
        useInternedSubject
            ? new ArrayTypesSubject.ArrayTypesInternedSubject(/* unused= */ null)
            : new ArrayTypesSubject(/* unused= */ null);

    ByteString serialized = codecs.serialize(subject);
    var deserialized = (ArrayTypesSubject) codecs.deserialize(serialized);

    assertThat(deserialized.boolArr).isEqualTo(new boolean[] {false, true, true});
    assertThat(deserialized.byteArr)
        .isEqualTo(new byte[] {(byte) 0xDE, (byte) 0xAD, (byte) 0xBE, (byte) 0xEF});
    assertThat(deserialized.shortArr)
        .isEqualTo(new short[] {Short.MIN_VALUE, Short.MAX_VALUE, (short) 1234, (short) 0});
    assertThat(deserialized.charArr).isEqualTo("tedium".toCharArray());
    assertThat(deserialized.intArr)
        .isEqualTo(new int[] {Integer.MIN_VALUE, Integer.MAX_VALUE, 0, 10, 15});
    assertThat(deserialized.longArr).isEqualTo(new long[] {Long.MIN_VALUE, Long.MAX_VALUE, 0, -1});
    assertThat(deserialized.floatArr)
        // TODO(b/376069650): should this be -MAX_VALUE?
        .isEqualTo(new float[] {Float.MIN_VALUE, Float.MAX_VALUE, -1F});
    assertThat(deserialized.doubleArr)
        .isEqualTo(
            // TODO(b/376069650): should this be -MAX_VALUE?
            new double[] {Double.MIN_VALUE, Double.MAX_VALUE, 1e16, 10e-15, -1e90});
    assertThat(deserialized.objectArr).isEqualTo(new String[] {"abc", "def", ""});

    assertThat(deserialized.tBoolArr).isNull();
    assertThat(deserialized.tByteArr).isNull();
    assertThat(deserialized.tShortArr).isNull();
    assertThat(deserialized.tCharArr).isNull();
    assertThat(deserialized.tIntArr).isNull();
    assertThat(deserialized.tLongArr).isNull();
    assertThat(deserialized.tFloatArr).isNull();
    assertThat(deserialized.tDoubleArr).isNull();
    assertThat(deserialized.tObjectArr).isNull();

    ByteString reserialized = codecs.serialize(deserialized);
    assertThat(serialized).isEqualTo(reserialized);
  }

  @Test
  public void testNestedArrayTypes(
      @TestParameter boolean useDynamicCodec, @TestParameter boolean useInternedSubject)
      throws Exception {
    var codecs = useDynamicCodec ? CODECS_WITH_DYNAMIC_CODEC : CODECS;
    var subject =
        useInternedSubject
            ? new NestedArrayTypesSubject.NestedArrayTypesInternedSubject(/* unused= */ null)
            : new NestedArrayTypesSubject(/* unused= */ null);

    ByteString serialized = codecs.serialize(subject);
    var deserialized = (NestedArrayTypesSubject) codecs.deserialize(serialized);

    assertThat(deserialized.boolArrArr).isNotSameInstanceAs(subject.boolArrArr);
    assertThat(Arrays.deepEquals(deserialized.boolArrArr, subject.boolArrArr)).isTrue();
    assertThat(deserialized.byteArrArr).isNotSameInstanceAs(subject.byteArrArr);
    assertThat(Arrays.deepEquals(deserialized.byteArrArr, subject.byteArrArr)).isTrue();
    assertThat(deserialized.shortArrArr).isNotSameInstanceAs(subject.shortArrArr);
    assertThat(Arrays.deepEquals(deserialized.shortArrArr, subject.shortArrArr)).isTrue();
    assertThat(deserialized.intArrArr).isNotSameInstanceAs(subject.intArrArr);
    assertThat(Arrays.deepEquals(deserialized.intArrArr, subject.intArrArr)).isTrue();
    assertThat(deserialized.longArrArr).isNotSameInstanceAs(subject.longArrArr);
    assertThat(Arrays.deepEquals(deserialized.longArrArr, subject.longArrArr)).isTrue();
    assertThat(deserialized.floatArrArr).isNotSameInstanceAs(subject.floatArrArr);
    assertThat(Arrays.deepEquals(deserialized.floatArrArr, subject.floatArrArr)).isTrue();
    assertThat(deserialized.doubleArrArr).isNotSameInstanceAs(subject.doubleArrArr);
    assertThat(Arrays.deepEquals(deserialized.doubleArrArr, subject.doubleArrArr)).isTrue();
    assertThat(deserialized.objectArrArr).isNotSameInstanceAs(subject.objectArrArr);
    assertThat(Arrays.deepEquals(deserialized.objectArrArr, subject.objectArrArr)).isTrue();

    ByteString reserialized = codecs.serialize(deserialized);
    assertThat(serialized).isEqualTo(reserialized);
  }

  @AutoValue
  abstract static class MemoizedExample {
    @Memoized
    int memoizedValue() {
      return primaryValue() + 10;
    }

    abstract int primaryValue();

    public static MemoizedExample create(int primaryValue) {
      return new AutoValue_DynamicCodecTest_MemoizedExample(primaryValue);
    }
  }

  @Test
  public void testMemoizedExample() throws Exception {
    MemoizedExample subject = MemoizedExample.create(10);
    ObjectCodecs codecs =
        new ObjectCodecs(
            AutoRegistry.get().getBuilder().addClassName(subject.getClass().getName()).build());
    ByteString first = codecs.serialize(subject);
    assertThat(subject.memoizedValue()).isEqualTo(20);
    ByteString second = codecs.serialize(subject);
    assertThat(first).isEqualTo(second);
  }
}
