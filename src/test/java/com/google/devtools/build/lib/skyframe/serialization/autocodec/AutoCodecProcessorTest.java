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

package com.google.devtools.build.lib.skyframe.serialization.autocodec;

import static com.google.common.collect.Maps.immutableEntry;
import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.auto.value.AutoValue;
import com.google.common.base.Optional;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableListMultimap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSortedMap;
import com.google.common.collect.ImmutableSortedSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.common.collect.Ordering;
import com.google.common.hash.HashCode;
import com.google.common.io.Resources;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.skyframe.serialization.AutoRegistry;
import com.google.devtools.build.lib.skyframe.serialization.CodecRegisterer;
import com.google.devtools.build.lib.skyframe.serialization.MessageLiteCodec;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecRegistry;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodecs;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodecProcessorTest.ArrayExample.Inner;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodecProcessorTest.GenericsExample.InnerGenericClass;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodecProcessorTest.IterableExample.IterableExampleInner;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodecProcessorTest.NestedSetExample.NestedSetInner;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodecProcessorTest.NestedSetExample.NestedSetInnerWithDep;
import com.google.devtools.build.lib.skyframe.serialization.testutils.RoundTripping;
import com.google.devtools.build.lib.skyframe.serialization.testutils.SerializationTester;
import com.google.errorprone.annotations.Keep;
import com.google.protobuf.Duration;
import com.google.protobuf.util.Durations;
import com.google.testing.compile.Compilation;
import com.google.testing.compile.Compiler;
import com.google.testing.compile.JavaFileObjects;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import java.util.regex.Pattern;
import javax.annotation.Nullable;
import javax.tools.Diagnostic;
import javax.tools.JavaFileObject;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link AutoCodecProcessor}. */
@RunWith(JUnit4.class)
public final class AutoCodecProcessorTest {
  // The generated codecs can be found in
  //
  // blaze-bin/third_party/bazel/src/test/java/com/google/devtools/build/lib/skyframe/serialization/autocodec/
  // AutoCodecProcessorTest-gensrc.jar

  @SerializationConstant
  static final Comparator<?> REVERSE_COMPARATOR = Ordering.natural().reverse();

  /**
   * Loads a resource file relative to the location of this test source. File must be included in
   * the 'resources' BUILD file directive for this test.
   */
  private static JavaFileObject getFile(String pathToFile) {
    return JavaFileObjects.forResource(
        Resources.getResource(AutoCodecProcessorTest.class, pathToFile));
  }

  /**
   * Verifies that attempting to compile the file at {@code path} fails with the given {@code
   * message}.
   *
   * <p>This verification only passes if the annotation processor properly reports errors via {@link
   * javax.annotation.processing.Messager}. It will fail if the annotation processor throws a
   * runtime exception.
   */
  private static void verifyError(String path, String message) {
    Compilation compilation =
        Compiler.javac().withProcessors(new AutoCodecProcessor()).compile(getFile(path));
    assertThat(compilation.status()).isEqualTo(Compilation.Status.FAILURE);
    List<Diagnostic<? extends JavaFileObject>> errors = compilation.errors();
    assertThat(errors).hasSize(1);
    assertThat(Iterables.getOnlyElement(errors).getMessage(Locale.getDefault())).contains(message);
  }

  @Test
  public void testMissingField() {
    verifyError(
        "test_sources/MissingField.java",
        "MissingField: No getter found corresponding to parameter missingValue, java.lang.String");
  }

  @Test
  public void testMultipleTaggedInstantiators() {
    verifyError(
        "test_sources/MultipleTaggedConstructors.java",
        "MultipleTaggedConstructors has multiple constructors with the Instantiator annotation.");
  }

  @Test
  public void testMultipleInstantiatorsWithoutTag() {
    verifyError(
        "test_sources/MultipleConstructorsWithoutTag.java",
        "MultipleConstructorsWithoutTag has multiple constructors but no Instantiator or Interner"
            + " annotation.");
  }

  @Test
  public void testNonStaticFactoryMethod() {
    verifyError(
        "test_sources/NonStaticFactoryMethod.java",
        "NonStaticFactoryMethod tags create as an Instantiator, "
            + "but it's not a valid factory method NonStaticFactoryMethod, NonStaticFactoryMethod");
  }

  @Test
  public void testUnrelatedTypes() {
    verifyError(
        "test_sources/UnrelatedField.java",
        "UnrelatedField: parameter value's type java.lang.Integer is unrelated to corresponding "
            + "field type java.lang.String");
    verifyError(
        "test_sources/UnrelatedGetter.java",
        "UnrelatedGetter: No getter found corresponding to parameter value, java.lang.Integer");
  }

  @Test
  public void testGetterWithMethodParameter() {
    verifyError(
        "test_sources/GetterWithMethodParameter.java",
        "GetterWithMethodParameter: No getter found corresponding to parameter param, int");
  }

  @Test
  public void testFailureWithWrongParameterType() {
    verifyError(
        "test_sources/WrongParameterType.java",
        "WrongParameterType: parameter values's type java.util.List<java.lang.Integer> is "
            + "unrelated to corresponding field type java.util.List<java.lang.String>");
  }

  @Test
  public void testBothInternerAndInstantiator() {
    verifyError(
        "test_sources/BothInternerAndInstantiator.java",
        "BothInternerAndInstantiator has multiple Instantiator or Interner annotations");
  }

  @Test
  public void testNonStaticInterner() {
    verifyError(
        "test_sources/NonStaticInterner.java", "intern is tagged @Interner, but it's not static.");
  }

  @Test
  public void testInternerAcceptsWrongType() {
    verifyError(
        "test_sources/InternerAcceptsWrongType.java",
        "intern is tagged @Interner, but cannot accept a value of type InternerAcceptsWrongType"
            + " because it is not assignable to java.lang.Double.");
  }

  @Test
  public void testInternerReturnsWrongType() {
    verifyError(
        "test_sources/InternerReturnsWrongType.java",
        "intern is tagged @Interner, but its return type java.lang.Object cannot be assigned to"
            + " type InternerReturnsWrongType.");
  }

  @Test
  public void testInternerWrongNumberOfParameters() {
    verifyError(
        "test_sources/InternerWrongNumberOfParameters.java",
        "intern is tagged @Interner, but it has 2 parameters instead of 1.");
  }

  @Test
  public void testTwoInternerMethods() {
    verifyError(
        "test_sources/TwoInternerMethods.java",
        "TwoInternerMethods has multiple Instantiator or Interner annotations: intern1 intern2.");
  }

  @Test
  public void deserializedInterface_withInterner() {
    verifyError(
        "test_sources/DeserializedInterfaceWithInterner.java",
        "@AutoCodec.Interner cannot be used with deserializedInterface; use"
            + " @AutoCodec(internDeserialized = true) instead");
  }

  @Test
  public void deserializedInterface_withStaticInstantiator() {
    verifyError(
        "test_sources/DeserializedInterfaceWithStaticInstantiator.java",
        "An @AutoCodec-annotated class with deserializedInterface set must have a constructor as"
            + " its Instantiator");
  }

  @Test
  public void deserializedInterface_inner() {
    verifyError(
        "test_sources/InnerWithDeserializedInterface.java",
        "An @AutoCodec-annotated class with deserializedInterface set must not be a non-static"
            + " nested class");
  }

  @Test
  public void deserializedInterface_final() {
    verifyError(
        "test_sources/FinalWithDeserializedInterface.java",
        "An @AutoCodec-annotated class with deserializedInterface set must not be final");
  }

  @Test
  public void internDeserialized_withoutDeserializedInterface() {
    verifyError(
        "test_sources/InternDeserializedWithoutDeserializedInterface.java",
        "internDeserialized may only be set if deserializedInterface is set.");
  }

  @AutoCodec
  static class EmptyExample {
    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      return object instanceof EmptyExample;
    }
  }

  @AutoCodec
  static class EmptyInternedExample {
    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      return object instanceof EmptyInternedExample;
    }

    @AutoCodec.Interner
    static EmptyInternedExample intern(EmptyInternedExample value) {
      return value;
    }
  }

  @Test
  public void testEmptyExample() throws Exception {
    new SerializationTester(new EmptyExample(), new EmptyInternedExample()).runTests();
  }

  /** Example that has no object fields. */
  @AutoCodec
  static class PurePrimitivesExample {
    private final boolean booleanValue;
    private final int intValue;
    private final long longValue;

    PurePrimitivesExample(boolean booleanValue, int intValue, long longValue) {
      this.booleanValue = booleanValue;
      this.intValue = intValue;
      this.longValue = longValue;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (!(obj instanceof PurePrimitivesExample that)) {
        return false;
      }
      return this.booleanValue == that.booleanValue
          && this.intValue == that.intValue
          && this.longValue == that.longValue;
    }
  }

  @AutoCodec
  static class PurePrimitivesInternedExample extends PurePrimitivesExample {
    PurePrimitivesInternedExample(boolean booleanValue, int intValue, long longValue) {
      super(booleanValue, intValue, longValue);
    }

    @AutoCodec.Interner
    static PurePrimitivesInternedExample intern(PurePrimitivesInternedExample value) {
      return value;
    }
  }

  @Test
  public void testPurePrimitiveExample() throws Exception {
    new SerializationTester(
            new PurePrimitivesExample(true, -1, Long.MAX_VALUE),
            new PurePrimitivesInternedExample(true, 15, Long.MIN_VALUE))
        .runTests();
  }

  enum EnumExample {
    ZERO,
    ONE,
    TWO,
    THREE
  }

  /** Example that exercises primitives. */
  @AutoCodec
  static class PrimitiveExample {

    private final boolean booleanValue;
    private final int intValue;
    private final double doubleValue;
    private final EnumExample enumValue;
    private final String stringValue;

    /** First constructor, but it isn't used by AutoCodec because of the Instantiator annotation. */
    PrimitiveExample() {
      booleanValue = false;
      intValue = 0;
      doubleValue = 0;
      enumValue = null;
      stringValue = null;
    }

    @AutoCodec.Instantiator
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
      if (object == null) {
        return false;
      }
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

  private static ObjectCodecs codecsWithDynamicTypes(Class<?>... types) {
    ObjectCodecRegistry.Builder builder = AutoRegistry.get().getBuilder();
    for (Class<?> type : types) {
      builder.addClassName(type.getName());
    }
    return new ObjectCodecs(builder.build());
  }

  @Test
  public void testPrimitiveExample() throws Exception {
    new SerializationTester(
            new PrimitiveExample(true, 1, 1.1, EnumExample.ZERO, "foo"),
            new PrimitiveExample(false, -1, -5.5, EnumExample.ONE, "bar"),
            new PrimitiveExample(true, 5, 20.0, EnumExample.THREE, null),
            new PrimitiveExample(true, 100, 100, null, "hello"))
        .setObjectCodecs(codecsWithDynamicTypes(EnumExample.class))
        .runTests();
  }

  @AutoCodec
  static class FactoryMethodExample {

    private final boolean booleanValue;
    private final String stringValue;

    private FactoryMethodExample(boolean booleanValue, String stringValue) {
      this.booleanValue = booleanValue;
      this.stringValue = stringValue;
    }

    @AutoCodec.Instantiator
    static FactoryMethodExample create(boolean booleanValue, String stringValue) {
      return new FactoryMethodExample(booleanValue, stringValue);
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (!(object instanceof FactoryMethodExample that)) {
        return false;
      }
      return booleanValue == that.booleanValue && Objects.equals(stringValue, that.stringValue);
    }
  }

  @Test
  public void testFactoryMethodExample() throws Exception {
    new SerializationTester(
            FactoryMethodExample.create(false, "true"), FactoryMethodExample.create(true, null))
        .runTests();
  }

  static class FieldInSuperClassExample {
    protected final String superclassValue;

    FieldInSuperClassExample(String superclassValue) {
      this.superclassValue = superclassValue;
    }

    @AutoCodec
    static class Subclass extends FieldInSuperClassExample {
      private final String subclassValue;

      Subclass(String superclassValue, String subclassValue) {
        super(subclassValue);
        this.subclassValue = subclassValue;
      }

      @SuppressWarnings("EqualsHashCode") // Testing
      @Override
      public boolean equals(Object o) {
        if (this == o) {
          return true;
        }
        if (!(o instanceof Subclass subclass)) {
          return false;
        }

        return superclassValue.equals(subclass.superclassValue)
            && subclassValue.equals(subclass.subclassValue);
      }
    }
  }

  @Test
  public void testFieldInSuperClassExample() throws Exception {
    new SerializationTester(new FieldInSuperClassExample.Subclass("a", "b")).runTests();
  }

  @AutoCodec
  static class IterableExample {

    private final Iterable<IterableExampleInner> iterable;

    IterableExample(Iterable<IterableExampleInner> iterable) {
      this.iterable = iterable;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof IterableExample that)) {
        return false;
      }
      if (iterable == null) {
        return that.iterable == null;
      }
      return Iterables.elementsEqual(iterable, that.iterable);
    }

    @AutoCodec
    static class IterableExampleInner {
      public final int intMember;

      public IterableExampleInner(int intMember) {
        this.intMember = intMember;
      }

      @SuppressWarnings("EqualsHashCode") // Testing
      @Override
      public boolean equals(Object object) {
        if (object == null) {
          return false;
        }
        if (!(object instanceof IterableExampleInner that)) {
          return false;
        }
        return this.intMember == that.intMember;
      }
    }
  }

  @Test
  public void testIterableExample() throws Exception {
    new SerializationTester(
            new IterableExample(null),
            new IterableExample(ImmutableList.of()),
            new IterableExample(
                ImmutableSet.of(new IterableExampleInner(1), new IterableExampleInner(2))),
            new IterableExample(
                ImmutableList.of(new IterableExampleInner(1), new IterableExampleInner(2))))
        .runTests();
  }

  /** Example that exercises list types. */
  @AutoCodec
  static class ListExample {

    private final List<String> stringList;

    ListExample(List<String> stringList) {
      this.stringList = stringList;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof ListExample that)) {
        return false;
      }
      return Objects.equals(stringList, that.stringList);
    }
  }

  @Test
  public void testListExample() throws Exception {
    new SerializationTester(
            new ListExample(null),
            new ListExample(new ArrayList<String>()),
            new ListExample(Lists.newArrayList("hello")),
            new ListExample(Lists.newArrayList("a", "b")),
            new ListExample(Lists.newArrayList("a", "b", "c")))
        .runTests();
  }

  /** Example that exercises ImmutableList types. */
  @AutoCodec
  static class ImmutableListExample {

    private final ImmutableList<String> stringList;

    ImmutableListExample(ImmutableList<String> stringList) {
      this.stringList = stringList;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(stringList, ((ImmutableListExample) object).stringList);
    }
  }

  @Test
  public void testImmutableListExample() throws Exception {
    new SerializationTester(
            new ImmutableListExample(null),
            new ImmutableListExample(ImmutableList.<String>of()),
            new ImmutableListExample(ImmutableList.of("hello")),
            new ImmutableListExample(ImmutableList.of("a", "b")),
            new ImmutableListExample(ImmutableList.of("a", "b", "c")))
        .runTests();
  }

  /** Example that exercises nested list types. */
  @AutoCodec
  static class NestedListExample {

    private final List<ImmutableSortedSet<String>> stringLists;

    NestedListExample(List<ImmutableSortedSet<String>> stringLists) {
      this.stringLists = stringLists;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof NestedListExample that)) {
        return false;
      }
      return Objects.equals(stringLists, that.stringLists);
    }
  }

  @Test
  public void testNestedListExample() throws Exception {
    new SerializationTester(
            new NestedListExample(
                makeNestedLists(Arrays.asList("a", "b", "c"), Arrays.asList("x"))),
            new NestedListExample(makeNestedLists(Arrays.<String>asList(), Arrays.asList("x"))))
        .runTests();
  }

  /** Example for NestedSet. */
  @AutoCodec
  static class NestedSetExample {

    private final NestedSet<NestedSetInner> nestedSetMember;
    private final NestedSet<NestedSetInnerWithDep> nestedSetWithDepMember;

    public NestedSetExample(
        NestedSet<NestedSetInner> nestedSetMember,
        NestedSet<NestedSetInnerWithDep> nestedSetWithDepMember) {
      this.nestedSetMember = nestedSetMember;
      this.nestedSetWithDepMember = nestedSetWithDepMember;
    }

    @AutoCodec
    static class NestedSetInner {

      private final int intMember;

      public NestedSetInner(int intMember) {
        this.intMember = intMember;
      }

      @SuppressWarnings("EqualsHashCode") // Testing
      @Override
      public boolean equals(Object object) {
        if (object == null) {
          return false;
        }
        if (!(object instanceof NestedSetInner that)) {
          return false;
        }
        return intMember == that.intMember;
      }
    }

    @AutoCodec
    static class NestedSetInnerWithDep {

      private final String injected;

      public NestedSetInnerWithDep(String injected) {
        this.injected = injected;
      }

      @SuppressWarnings("EqualsHashCode") // Testing
      @Override
      public boolean equals(Object object) {
        if (object == null) {
          return false;
        }
        if (!(object instanceof NestedSetInnerWithDep that)) {
          return false;
        }
        return Objects.equals(injected, that.injected);
      }
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof NestedSetExample that)) {
        return false;
      }
      return nestedSetMember.toList().equals(that.nestedSetMember.toList())
          && nestedSetWithDepMember.toList().equals(that.nestedSetWithDepMember.toList());
    }
  }

  @Test
  public void testNestedSetExample() throws Exception {
    String stringToInject = "foobar";
    NestedSetExample empty =
        new NestedSetExample(
            NestedSetBuilder.<NestedSetInner>stableOrder().build(),
            NestedSetBuilder.<NestedSetInnerWithDep>stableOrder().build());
    NestedSetExample oneMember =
        new NestedSetExample(
            NestedSetBuilder.<NestedSetInner>stableOrder().add(new NestedSetInner(1)).build(),
            NestedSetBuilder.<NestedSetInnerWithDep>stableOrder()
                .add(new NestedSetInnerWithDep(stringToInject))
                .build());

    NestedSet<NestedSetInner> transitiveSet1 =
        NestedSetBuilder.<NestedSetInner>stableOrder().add(new NestedSetInner(1)).build();
    NestedSet<NestedSetInner> transitiveSet2 =
        NestedSetBuilder.<NestedSetInner>stableOrder().add(new NestedSetInner(2)).build();
    NestedSetExample twoTransitiveSets =
        new NestedSetExample(
            NestedSetBuilder.<NestedSetInner>stableOrder()
                .add(new NestedSetInner(3))
                .addTransitive(transitiveSet1)
                .addTransitive(transitiveSet2)
                .build(),
            NestedSetBuilder.<NestedSetInnerWithDep>stableOrder().build());

    new SerializationTester(empty, oneMember, twoTransitiveSets)
        .addDependency(String.class, stringToInject)
        .runTests();
  }

  @AutoCodec
  static class GenericsExample<T> {
    private final T value;

    GenericsExample(T value) {
      this.value = value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (obj == null) {
        return false;
      }
      return Objects.equals(value, ((GenericsExample) obj).value);
    }

    @AutoCodec
    static class InnerGenericClass {
      private final int value;

      InnerGenericClass(int value) {
        this.value = value;
      }

      @SuppressWarnings("EqualsHashCode") // Testing
      @Override
      public boolean equals(Object obj) {
        if (!(obj instanceof InnerGenericClass)) {
          return false;
        }
        return value == ((InnerGenericClass) obj).value;
      }
    }
  }

  @AutoCodec
  static class ListGenericExample<T> {
    private final List<T> values;

    ListGenericExample(List<T> values) {
      this.values = values;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (obj == null) {
        return false;
      }
      return Objects.equals(values, ((ListGenericExample) obj).values);
    }
  }

  @Test
  public void testGenerics() throws Exception {
    GenericsExample<String> stringGeneric = new GenericsExample<>("foobar");
    GenericsExample<InnerGenericClass> nestedClassExample =
        new GenericsExample<>(new InnerGenericClass(42));
    ListGenericExample<String> stringListExample =
        new ListGenericExample<>(ImmutableList.of("abc", "def", "hij"));
    ListGenericExample<?> emptyListExample = new ListGenericExample<>(ImmutableList.of());
    new SerializationTester(stringGeneric, nestedClassExample, stringListExample, emptyListExample)
        .runTests();
  }

  @AutoCodec
  static class OptionalExample {
    private final Optional<String> optional;

    OptionalExample(Optional<String> optional) {
      this.optional = optional;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (obj == null) {
        return false;
      }
      return Objects.equals(optional, ((OptionalExample) obj).optional);
    }
  }

  @Test
  @SuppressWarnings("NullOptional") // Testing a null Optional field.
  public void testOptionalExample() throws Exception {
    new SerializationTester(
            new OptionalExample(null),
            new OptionalExample(Optional.of("hello")),
            new OptionalExample(Optional.<String>absent()))
        .runTests();
  }

  @AutoCodec
  static class UuidExample {
    private final UUID uuid;

    UuidExample(UUID uuid) {
      this.uuid = uuid;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (obj == null) {
        return false;
      }
      if (!(obj instanceof UuidExample that)) {
        return false;
      }

      return Objects.equals(this.uuid, that.uuid);
    }
  }

  @Test
  public void testUuidExample() throws Exception {
    new SerializationTester(
            new UuidExample(new UUID(0, 0)), // most sig = least sig
            new UuidExample(new UUID(1, 2))) // most sig != least sig
        .runTests();
  }

  /** Example that exercises ImmutableSet. */
  @AutoCodec
  static class ImmutableSetExample {
    private final ImmutableSet<String> immutableSet;

    @AutoCodec.Instantiator
    ImmutableSetExample(ImmutableSet<String> immutableSet) {
      this.immutableSet = immutableSet;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (!(object instanceof ImmutableSetExample)) {
        return false;
      }
      return Objects.equals(immutableSet, ((ImmutableSetExample) object).immutableSet);
    }
  }

  @Test
  public void testImmutableStringSetSerialization() throws Exception {
    new SerializationTester(
            new ImmutableSetExample(null),
            new ImmutableSetExample(ImmutableSet.of("testString1")),
            new ImmutableSetExample(ImmutableSet.of("testString1", "testString2")),
            new ImmutableSetExample(ImmutableSet.of()))
        .runTests();
  }

  /** Example that exercises Map.Entry type. */
  @AutoCodec
  static class MapEntryExample {
    private final Map.Entry<String, String> entry;

    MapEntryExample(Map.Entry<String, String> entry) {
      this.entry = entry;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(entry, ((MapEntryExample) object).entry);
    }
  }

  @Test
  public void testMapEntryExample() throws Exception {
    new SerializationTester(
            new MapEntryExample(null),
            new MapEntryExample(immutableEntry("key", "val")),
            new MapEntryExample(immutableEntry("abc", "def")),
            new MapEntryExample(immutableEntry(null, "blah")),
            new MapEntryExample(immutableEntry("key", null)))
        .runTests();
  }

  @AutoCodec
  static class GenericExample<T> {
    private final Object element;

    GenericExample(Object element) {
      this.element = element;
    }

    @SuppressWarnings({"EqualsHashCode", "Unchecked"}) // Testing
    @Override
    public boolean equals(Object object) {
      return Objects.equals(element, ((GenericExample<?>) object).element);
    }
  }

  @Test
  public void testGenericExample() throws Exception {
    new SerializationTester(new GenericExample<>("foo")).runTests();
  }

  @AutoCodec
  static class GenericExampleWithStaticCreate<T> {
    private final List<T> elements;

    private GenericExampleWithStaticCreate(List<T> elements) {
      this.elements = elements;
    }

    @AutoCodec.Instantiator
    static <T> GenericExampleWithStaticCreate<T> create(List<T> elements) {
      return new GenericExampleWithStaticCreate<>(elements);
    }

    @SuppressWarnings({"EqualsHashCode", "unchecked"}) // Testing
    @Override
    public boolean equals(Object object) {
      return Objects.equals(elements, ((GenericExample<T>) object).element);
    }
  }

  @Test
  public void testGenericExampleWithStaticCreateAndNullElementsInList() {
    ArrayList<String> arrayList = new ArrayList<>();
    arrayList.add("a");
    arrayList.add(null);
    arrayList.add("b");
    var unused =
        new SerializationTester(
            new GenericExampleWithStaticCreate<>(ImmutableList.of("a", "b")),
            new GenericExampleWithStaticCreate<>(arrayList));
  }

  /** Example that exercises Map type. */
  @AutoCodec
  static class MapExample {
    private final Map<String, String> map;

    MapExample(Map<String, String> map) {
      this.map = map;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(map, ((MapExample) object).map);
    }
  }

  @Test
  public void testMapExample() throws Exception {
    HashMap<String, String> map1 = new HashMap<>();
    map1.put("a", null);
    HashMap<String, String> map2 = new HashMap<>();
    map2.put("a", "b");
    map2.put("b", null);
    HashMap<String, String> map3 = new HashMap<>();
    map3.put("xyz", "zed");
    map3.put("abc", "def");
    new SerializationTester(
            new MapExample(null),
            new MapExample(Collections.unmodifiableMap(map1)),
            new MapExample(Collections.unmodifiableMap(map2)),
            new MapExample(Collections.unmodifiableMap(map3)),
            new MapExample(Collections.unmodifiableMap(new HashMap<>())))
        .runTests();
  }

  /** Example that exercises ImmutableSortedMap type. */
  @AutoCodec
  static class ImmutableSortedMapExample {
    private final ImmutableSortedMap<String, String> map;

    ImmutableSortedMapExample(ImmutableSortedMap<String, String> map) {
      this.map = map;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(map, ((ImmutableSortedMapExample) object).map);
    }
  }

  @Test
  public void testImmutableSortedMapExample() throws Exception {
    new SerializationTester(
            new ImmutableSortedMapExample(null),
            new ImmutableSortedMapExample(ImmutableSortedMap.of("a", "b")),
            new ImmutableSortedMapExample(ImmutableSortedMap.of("a", "b", "c", "d")),
            new ImmutableSortedMapExample(ImmutableSortedMap.of("xyz", "zed", "abc", "def")),
            new ImmutableSortedMapExample(ImmutableSortedMap.of()),
            new ImmutableSortedMapExample(
                ImmutableSortedMap.<String, String>reverseOrder().put("a", "b").buildOrThrow()))
        .runTests();
  }

  /** Example that exercises ImmutableListMultimap type. */
  @AutoCodec
  static class ImmutableListMultimapExample {
    private final ImmutableListMultimap<String, String> multimap;

    ImmutableListMultimapExample(ImmutableListMultimap<String, String> multimap) {
      this.multimap = multimap;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(multimap, ((ImmutableListMultimapExample) object).multimap);
    }
  }

  @Test
  public void testImmutableListMultimapExample() throws Exception {
    new SerializationTester(
            new ImmutableListMultimapExample(null),
            new ImmutableListMultimapExample(
                new ImmutableListMultimap.Builder<String, String>()
                    .put("a", "b")
                    .putAll("b", "c", "d", "e")
                    .putAll("c", "x", "y", "z")
                    .build()))
        .runTests();
  }

  /** Example that exercises invoking CODEC recursively. */
  @AutoCodec
  static class FallbackToCodecExample {
    private final PrimitiveExample primitive;

    FallbackToCodecExample(PrimitiveExample primitive) {
      this.primitive = primitive;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(primitive, ((FallbackToCodecExample) object).primitive);
    }
  }

  @Test
  public void testFallbackToCodecExample() throws Exception {
    new SerializationTester(
            new FallbackToCodecExample(new PrimitiveExample(true, 0, 0, EnumExample.ZERO, "foo")),
            new FallbackToCodecExample(
                new PrimitiveExample(false, 4, 5.55, EnumExample.TWO, "bar")),
            new FallbackToCodecExample(new PrimitiveExample(true, 24, 30.1, null, "hello")))
        .setObjectCodecs(codecsWithDynamicTypes(EnumExample.class))
        .runTests();
  }

  @Test
  public void explicitlyCheckClass() throws Exception {
    new SerializationTester(new CorrectlyIncludesExplicitCheckExample(new ExplicitCheckExample()))
        .makeMemoizing()
        .runTests();
  }

  @Test
  public void badExplicitlyCheckClass() throws Exception {
    assertThrows(
        SerializationException.class,
        () ->
            RoundTripping.toBytesMemoized(
                new IncorrectlyIncludesExplicitCheckExample(new ExplicitCheckExample()),
                AutoRegistry.get()));
  }

  @AutoCodec(explicitlyAllowClass = {String.class, Integer.class})
  static class IncorrectlyIncludesExplicitCheckExample {
    private final ExplicitCheckExample field;

    IncorrectlyIncludesExplicitCheckExample(ExplicitCheckExample field) {
      this.field = field;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      return object instanceof IncorrectlyIncludesExplicitCheckExample
          && ((IncorrectlyIncludesExplicitCheckExample) object).field.equals(this.field);
    }
  }

  @AutoCodec(explicitlyAllowClass = ExplicitCheckExample.class)
  static class CorrectlyIncludesExplicitCheckExample {
    private final ExplicitCheckExample field;

    CorrectlyIncludesExplicitCheckExample(ExplicitCheckExample field) {
      this.field = field;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      return object instanceof CorrectlyIncludesExplicitCheckExample
          && ((CorrectlyIncludesExplicitCheckExample) object).field.equals(this.field);
    }
  }

  @AutoCodec(checkClassExplicitlyAllowed = true)
  static class ExplicitCheckExample {
    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      return object instanceof ExplicitCheckExample;
    }
  }

  @AutoCodec(autoRegister = false)
  static class NoAutoRegisterExample {}

  @Test
  public void noAutoRegister() throws Exception {
    assertThrows(
        SerializationException.NoCodecException.class,
        () ->
            AutoRegistry.get()
                .getBuilder()
                .setAllowDefaultCodec(false)
                .build()
                .getCodecDescriptorForObject(new NoAutoRegisterExample()));
  }

  static class NestedMapEntryExample {
    public Map.Entry<Map.Entry<String, String>, Map.Entry<String, String>> nestedEntry;

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(nestedEntry, ((NestedMapEntryExample) object).nestedEntry);
    }

    static NestedMapEntryExample create(
        String keyKey, String keyValue, String valueKey, String valueValue) {
      NestedMapEntryExample example = new NestedMapEntryExample();
      example.nestedEntry =
          immutableEntry(immutableEntry(keyKey, keyValue), immutableEntry(valueKey, valueValue));
      return example;
    }
  }

  @Test
  public void testNestedMapEntryExample() throws Exception {
    new SerializationTester(
            NestedMapEntryExample.create("a", "b", "c", "d"),
            NestedMapEntryExample.create(null, "b", "c", null),
            NestedMapEntryExample.create(null, null, "c", null),
            NestedMapEntryExample.create("x", null, null, "y"))
        .setObjectCodecs(codecsWithDynamicTypes(NestedMapEntryExample.class))
        .runTests();
  }

  @AutoCodec
  static class PatternExample {
    private final Pattern pattern;

    PatternExample(Pattern pattern) {
      this.pattern = pattern;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof PatternExample that)) {
        return false;
      }
      if (pattern == null) {
        return that.pattern == null;
      }
      if (that.pattern == null) {
        return false;
      }
      return pattern.pattern().equals(that.pattern.pattern());
    }
  }

  @Test
  public void testPatternExample() throws Exception {
    new SerializationTester(
            new PatternExample(null),
            new PatternExample(Pattern.compile(".*")),
            new PatternExample(Pattern.compile("h.llo")))
        .runTests();
  }

  @AutoCodec
  static class ArrayExample {
    String[] declaredTypeArrayField;
    int[] primitiveArrayField;
    Inner[] hasCodecArrayField;
    byte[] primitiveByteArrayField;

    ArrayExample(
        String[] declaredTypeArrayField,
        int[] primitiveArrayField,
        Inner[] hasCodecArrayField,
        byte[] primitiveByteArrayField) {
      this.declaredTypeArrayField = declaredTypeArrayField;
      this.primitiveArrayField = primitiveArrayField;
      this.hasCodecArrayField = hasCodecArrayField;
      this.primitiveByteArrayField = primitiveByteArrayField;
    }

    @SuppressWarnings("EqualsHashCode")
    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof ArrayExample that)) {
        return false;
      }

      return Arrays.equals(declaredTypeArrayField, that.declaredTypeArrayField)
          && Arrays.equals(primitiveArrayField, that.primitiveArrayField)
          && Arrays.equals(hasCodecArrayField, that.hasCodecArrayField)
          && Arrays.equals(primitiveByteArrayField, that.primitiveByteArrayField);
    }

    @AutoCodec
    static class Inner {
      private final int field;

      Inner(int field) {
        this.field = field;
      }

      @SuppressWarnings("EqualsHashCode")
      @Override
      public boolean equals(Object o) {
        if (this == o) {
          return true;
        }
        if (!(o instanceof Inner inner)) {
          return false;
        }

        return field == inner.field;
      }
    }
  }

  @Test
  public void testArrayExample() throws Exception {
    new SerializationTester(
            new ArrayExample(
                new String[] {"a", "b"},
                new int[] {1, 2},
                new Inner[] {new Inner(10), new Inner(20)},
                new byte[] {0x0, 0x1}))
        .runTests();
  }

  @AutoCodec
  static class HashCodeExample {
    HashCode hashCodeValue;

    HashCodeExample(HashCode hashCodeValue) {
      this.hashCodeValue = hashCodeValue;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(hashCodeValue, ((HashCodeExample) object).hashCodeValue);
    }
  }

  @Test
  public void testHashCodeExample() throws Exception {
    new SerializationTester(
            new HashCodeExample(null),
            new HashCodeExample(HashCode.fromString("deadbeef")),
            new HashCodeExample(HashCode.fromString("cafef00d")))
        .runTests();
  }

  @AutoCodec
  static class CharsetExample {
    Charset charset;

    CharsetExample(Charset charset) {
      this.charset = charset;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      return Objects.equals(charset, ((CharsetExample) object).charset);
    }
  }

  @Test
  public void testCharsetExample() throws Exception {
    new SerializationTester(
            new CharsetExample(StandardCharsets.ISO_8859_1),
            new CharsetExample(StandardCharsets.US_ASCII),
            new CharsetExample(StandardCharsets.UTF_8),
            new CharsetExample(StandardCharsets.UTF_16),
            new CharsetExample(StandardCharsets.UTF_16BE),
            new CharsetExample(StandardCharsets.UTF_16LE))
        .runTests();
  }

  static class ProtoExample {
    public Duration duration;

    /** Helps verify that deserialization ends at the end of the proto message data. */
    public String noise;

    /** Convenience factory method. */
    static ProtoExample create(Duration duration, String noise) {
      ProtoExample result = new ProtoExample();
      result.duration = duration;
      result.noise = noise;
      return result;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof ProtoExample that)) {
        return false;
      }
      return Objects.equals(duration, that.duration) && Objects.equals(noise, that.noise);
    }
  }

  @SuppressWarnings("unused")
  @Keep
  private static final class ProtoCodecRegisterer implements CodecRegisterer {
    // Duration is not scanned by AutoRegistry so explicit registration is needed.

    @Override
    public ImmutableList<ObjectCodec<?>> getCodecsToRegister() {
      return ImmutableList.of(new MessageLiteCodec(Duration.class));
    }
  }

  @Test
  public void testProtoExample() throws Exception {
    new SerializationTester(
            ProtoExample.create(null, "hello"),
            ProtoExample.create(Durations.fromSeconds(10), "abc"),
            ProtoExample.create(Durations.fromMicros(1), null))
        .setObjectCodecs(codecsWithDynamicTypes(ProtoExample.class))
        .runTests();
  }

  /**
   * Example that exercises public fields.
   *
   * <p>This exists primarily because historically, there was a specialized codepath to handle
   * public fields. It's retained to ensure that there is no regression in functionality.
   */
  static class PublicFieldExample {
    public boolean booleanValue;
    public int intValue;
    public EnumExample enumValue;
    public String stringValue;
    public Void voidValue;

    /** Convenience factory method. */
    public static PublicFieldExample create(
        boolean booleanValue, int intValue, EnumExample enumValue, String stringValue) {
      PublicFieldExample newInstance = new PublicFieldExample();
      newInstance.booleanValue = booleanValue;
      newInstance.intValue = intValue;
      newInstance.enumValue = enumValue;
      newInstance.stringValue = stringValue;
      return newInstance;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (object == null) {
        return false;
      }
      if (!(object instanceof PublicFieldExample that)) {
        return false;
      }
      return booleanValue == that.booleanValue
          && intValue == that.intValue
          && Objects.equals(enumValue, that.enumValue)
          && Objects.equals(stringValue, that.stringValue)
          && Objects.equals(voidValue, that.voidValue);
    }
  }

  @Test
  public void testPublicFieldExample() throws Exception {
    new SerializationTester(
            PublicFieldExample.create(true, 5, EnumExample.ZERO, "hello"),
            PublicFieldExample.create(false, -1, null, "hello"),
            PublicFieldExample.create(false, 10, EnumExample.THREE, null))
        .setObjectCodecs(codecsWithDynamicTypes(PublicFieldExample.class, EnumExample.class))
        .runTests();
  }

  /** Example that exercises polymorphism. */
  abstract static class PolymorphicExample {}

  @AutoCodec
  static final class Child1Example extends PolymorphicExample {
    private final boolean boolValue;

    Child1Example(boolean boolValue) {
      this.boolValue = boolValue;
    }

    @Override
    @SuppressWarnings("EqualsHashCode") // Testing
    public boolean equals(Object o) {
      return o instanceof Child1Example && boolValue == ((Child1Example) o).boolValue;
    }
  }

  @AutoCodec
  static final class Child2Example extends PolymorphicExample {
    @Nullable private final String stringValue;

    Child2Example(@Nullable String stringValue) {
      this.stringValue = stringValue;
    }

    @Override
    @SuppressWarnings("EqualsHashCode") // Testing
    public boolean equals(Object o) {
      return o instanceof Child2Example
          && Objects.equals(stringValue, ((Child2Example) o).stringValue);
    }
  }

  abstract static class IntermediateWithCodecExample extends PolymorphicExample {
    final String val;

    IntermediateWithCodecExample(String val) {
      this.val = val;
    }
  }

  static final class ChildWithParentCodecExample extends IntermediateWithCodecExample {
    ChildWithParentCodecExample(String val) {
      super(val);
    }

    @Override
    @SuppressWarnings("EqualsHashCode") // Testing
    public boolean equals(Object o) {
      return o instanceof ChildWithParentCodecExample
          && val.equals(((ChildWithParentCodecExample) o).val);
    }
  }

  @Test
  public void testPolymorphicExample() throws Exception {
    new SerializationTester(
            new Child1Example(true),
            new Child1Example(false),
            new Child2Example(null),
            new Child2Example("hello"),
            new ChildWithParentCodecExample("hello"))
        .setObjectCodecs(codecsWithDynamicTypes(ChildWithParentCodecExample.class))
        .runTests();
  }

  @AutoCodec
  @AutoValue
  abstract static class AutoValueExample {
    @AutoCodec.Instantiator
    static AutoValueExample create(String name, long numberOfLegs) {
      return new AutoValue_AutoCodecProcessorTest_AutoValueExample(name, numberOfLegs);
    }

    abstract String name();

    abstract long numberOfLegs();
  }

  @Test
  public void testAutoValue() throws Exception {
    new SerializationTester(
            AutoValueExample.create("cat", 4),
            AutoValueExample.create("bird", 2),
            AutoValueExample.create("spider", 8))
        .runTests();
  }

  @AutoCodec
  @AutoValue
  abstract static class AutoValueJavaBeansStyleExample {
    @AutoCodec.Instantiator
    static AutoValueJavaBeansStyleExample create(String name, int numberOfLegs, boolean insect) {
      return new AutoValue_AutoCodecProcessorTest_AutoValueJavaBeansStyleExample(
          name, numberOfLegs, insect);
    }

    abstract String getName();

    abstract int getNumberOfLegs();

    abstract boolean isInsect();
  }

  @Test
  public void testAutoValueJavaBeansStyle() throws Exception {
    new SerializationTester(
            AutoValueJavaBeansStyleExample.create("cat", 4, false),
            AutoValueJavaBeansStyleExample.create("bird", 2, false),
            AutoValueJavaBeansStyleExample.create("spider", 8, true))
        .runTests();
  }

  /** Example where constructor parameter and fields have different types. */
  @AutoCodec
  static class TypeMismatchExample {
    private final Object value;

    TypeMismatchExample(String value) {
      this.value = value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (!(object instanceof TypeMismatchExample)) {
        return false;
      }
      return Objects.equals(value, ((TypeMismatchExample) object).value);
    }
  }

  @Test
  public void testTypeMismatch() throws Exception {
    new SerializationTester(new TypeMismatchExample(null), new TypeMismatchExample("hello"))
        .runTests();
  }

  @AutoCodec
  static class GetterWithNoFieldExample {
    private final String value;

    private GetterWithNoFieldExample(String value) {
      this.value = value;
    }

    boolean isParent() {
      return true;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object obj) {
      if (!(obj instanceof GetterWithNoFieldExample that)) {
        return false;
      }
      return (this.isParent() == that.isParent()) && Objects.equals(this.value, that.value);
    }

    @AutoCodec.Instantiator
    static GetterWithNoFieldExample create(String value, boolean isParent) {
      return isParent
          ? new GetterWithNoFieldExample(value)
          : new GetterWithNoFieldExampleInner(value);
    }

    static class GetterWithNoFieldExampleInner extends GetterWithNoFieldExample {
      private GetterWithNoFieldExampleInner(String value) {
        super(value);
      }

      @Override
      boolean isParent() {
        return false;
      }
    }
  }

  @Test
  public void getterWithNoField() throws Exception {
    new SerializationTester(
            GetterWithNoFieldExample.create("first", true),
            GetterWithNoFieldExample.create("first", false),
            GetterWithNoFieldExample.create("second", true),
            GetterWithNoFieldExample.create("second", false))
        .runTests();
  }

  static class BaseWithGenericExample<T> {
    final int count;
    final T generic;

    BaseWithGenericExample(int count, T generic) {
      this.count = count;
      this.generic = generic;
    }
  }

  @AutoCodec
  static class DerivedExtendingParameterizedExample extends BaseWithGenericExample<String> {
    DerivedExtendingParameterizedExample(int count, String generic) {
      super(count, generic);
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object object) {
      if (!(object instanceof DerivedExtendingParameterizedExample that)) {
        return false;
      }
      return count == that.count && Objects.equals(generic, that.generic);
    }
  }

  @AutoCodec
  static class DerivedExtendingParameterizedInternedExample
      extends DerivedExtendingParameterizedExample {
    DerivedExtendingParameterizedInternedExample(int count, String generic) {
      super(count, generic);
    }

    @AutoCodec.Interner
    static DerivedExtendingParameterizedInternedExample intern(
        DerivedExtendingParameterizedInternedExample value) {
      return value;
    }
  }

  @Test
  public void testDerivedExtendingGeneric() throws Exception {
    new SerializationTester(
            new DerivedExtendingParameterizedExample(5, "five"),
            new DerivedExtendingParameterizedExample(0, null),
            new DerivedExtendingParameterizedInternedExample(5, "five"),
            new DerivedExtendingParameterizedInternedExample(0, null))
        .runTests();
  }

  @AutoCodec
  static class WildcardExample {
    private final List<?> listInExample;

    WildcardExample(List<?> listInExample) {
      this.listInExample = listInExample;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof WildcardExample that)) {
        return false;
      }
      return Objects.equals(this.listInExample, that.listInExample);
    }
  }

  @AutoCodec
  static class WildcardInternedExample extends WildcardExample {
    WildcardInternedExample(List<?> listInExample) {
      super(listInExample);
    }

    @AutoCodec.Interner
    static WildcardInternedExample intern(WildcardInternedExample value) {
      return value;
    }
  }

  @Test
  public void testWildcardExample() throws Exception {
    new SerializationTester(
            new WildcardExample(ImmutableList.of(1, 2, 3, 4)),
            new WildcardExample(ImmutableList.of("one", "two", "three", "four")),
            new WildcardInternedExample(ImmutableList.of(1, 2, 3, 4)),
            new WildcardInternedExample(ImmutableList.of("one", "two", "three", "four")))
        .runTests();
  }

  @AutoCodec
  static class GenericFieldExample<T> {
    private final T value;

    GenericFieldExample(T value) {
      this.value = value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof GenericFieldExample)) {
        return false;
      }
      return Objects.equals(value, ((GenericFieldExample) other).value);
    }
  }

  @AutoCodec
  static class GenericFieldInternedExample<T> extends GenericExample<T> {
    GenericFieldInternedExample(T value) {
      super(value);
    }

    @AutoCodec.Interner
    public static <T> GenericFieldInternedExample<T> intern(GenericFieldInternedExample<T> value) {
      return value;
    }
  }

  @Test
  public void testGenericFieldExample() throws Exception {
    new SerializationTester(
            new GenericFieldExample<Integer>(0),
            new GenericFieldExample<String>("hello"),
            new GenericFieldInternedExample<Integer>(0),
            new GenericFieldInternedExample<String>("hello"))
        .runTests();
  }

  static class ShadowedVariableExampleBase {
    private final int shadowValue;

    private ShadowedVariableExampleBase(int shadowValue) {
      this.shadowValue = shadowValue;
    }

    final int getBaseShadowValue() {
      return shadowValue;
    }
  }

  @AutoCodec
  static class ShadowedVariableExample extends ShadowedVariableExampleBase {
    private final int shadowValue;

    ShadowedVariableExample(int baseShadowValue, int shadowValue) {
      super(baseShadowValue);
      this.shadowValue = shadowValue;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ShadowedVariableExample that)) {
        return false;
      }

      return shadowValue == that.shadowValue && getBaseShadowValue() == that.getBaseShadowValue();
    }
  }

  @AutoCodec
  static class ShadowedVariableInternedExample extends ShadowedVariableExample {
    ShadowedVariableInternedExample(int baseShadowValue, int shadowValue) {
      super(baseShadowValue, shadowValue);
    }

    @AutoCodec.Interner
    static ShadowedVariableInternedExample intern(ShadowedVariableInternedExample value) {
      return value;
    }
  }

  @Test
  public void testShadowedVariable() throws Exception {
    new SerializationTester(
            new ShadowedVariableExample(1, 10), new ShadowedVariableInternedExample(1, 10))
        .runTests();
  }

  static class FieldExample {
    @SerializationConstant static final PrivateClass OBJECT = new PrivateClass();
  }

  private static class PrivateClass {}

  @Test
  public void testFieldSerializationConstant() throws Exception {
    new SerializationTester(FieldExample.OBJECT).runTests();
  }

  @AutoCodec
  record ExampleRecord(String text, int x) {}

  @Test
  public void testRecordSerialization() throws Exception {
    new SerializationTester(new ExampleRecord("abc", 1), new ExampleRecord("def", 20)).runTests();
  }

  private static List<ImmutableSortedSet<String>> makeNestedLists(List<String>... args) {
    ArrayList<ImmutableSortedSet<String>> result = new ArrayList<>();
    for (List<String> arg : args) {
      if (arg == null) {
        result.add(null);
        continue;
      }
      ImmutableSortedSet.Builder<String> builder =
          new ImmutableSortedSet.Builder<>(Comparator.naturalOrder());
      builder.addAll(arg);
      result.add(builder.build());
    }
    return result;
  }

  interface Marker {}

  @AutoCodec(deserializedInterface = Marker.class)
  static class DeserializedInterfaceExample {
    final int i;
    final String j;

    DeserializedInterfaceExample(int i, String j) {
      this.i = i;
      this.j = j;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object o) {
      return o instanceof DeserializedInterfaceExample that && that.i == i && that.j.equals(j);
    }
  }

  @Test
  public void deserializedInterface_baseCase() throws Exception {
    new SerializationTester(new DeserializedInterfaceExample(3, "ok"))
        .setVerificationFunction(
            (in, out) -> {
              assertThat(out).isInstanceOf(Marker.class);
              assertThat(out).isEqualTo(in);
            })
        .runTests();
  }

  interface FooI {
    int i();
  }

  @AutoCodec
  record Foo(int i) implements FooI {}

  interface BarI extends FooI {
    String j();
  }

  @AutoCodec
  record Bar(int i, String j) implements BarI {}

  @AutoCodec(deserializedInterface = Marker.class)
  static class DeserializedInterfaceGenericsExample<T extends FooI, U extends T> {
    final T t;
    final U u;

    // Just to make things interesting, use a different argument order than type parameters
    DeserializedInterfaceGenericsExample(U u, T t) {
      this.t = t;
      this.u = u;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object o) {
      return o instanceof DeserializedInterfaceGenericsExample<?, ?> that
          && that.t.equals(t)
          && that.u.equals(u);
    }
  }

  @Test
  public void deserializedInterface_generics() throws Exception {
    new SerializationTester(
            new DeserializedInterfaceGenericsExample<>(new Bar(4, "j"), new Foo(3)),
            new DeserializedInterfaceGenericsExample<>(new Bar(92354, "jlkasjdhfi"), new Foo(45)))
        .setVerificationFunction(
            (in, out) -> {
              assertThat(out).isInstanceOf(Marker.class);
              assertThat(out).isEqualTo(in);
            })
        .runTests();
  }

  @AutoCodec(memoizationEquality = ObjectCodec.MemoizationEquality.BY_VALUE)
  static class MemoizeByValueExample {
    private final int value;

    MemoizeByValueExample(int value) {
      this.value = value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object o) {
      return o instanceof MemoizeByValueExample && ((MemoizeByValueExample) o).value == value;
    }
  }

  @Test
  public void testMemoizationEqualityByValue() throws Exception {
    ObjectCodec<MemoizeByValueExample> codec =
        new AutoCodecProcessorTest_MemoizeByValueExample_AutoCodec();
    assertThat(codec.getMemoizationEquality(new MemoizeByValueExample(1)))
        .isEqualTo(ObjectCodec.MemoizationEquality.BY_VALUE);
  }

  @Test
  public void testGetSerializationLayout() {
    assertThat(new AutoCodecProcessorTest_PrimitiveExample_AutoCodec().getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(new AutoCodecProcessorTest_ExampleRecord_AutoCodec().getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
    assertThat(
            new AutoCodecProcessorTest_PurePrimitivesInternedExample_AutoCodec()
                .getSerializationLayout())
        .isEqualTo(ObjectCodec.SerializationLayout.AUTO_CODEC);
  }

  @AutoCodec(deserializedInterface = Marker.class, internDeserialized = true)
  static class DeserializedInterfaceInternedExample {
    final int value;

    DeserializedInterfaceInternedExample(int value) {
      this.value = value;
    }

    @Override
    public boolean equals(Object o) {
      return o instanceof DeserializedInterfaceInternedExample that && that.value == value;
    }

    @Override
    public int hashCode() {
      return Integer.hashCode(value);
    }
  }

  @Test
  public void deserializedInterface_interned() throws Exception {
    new SerializationTester(
            new DeserializedInterfaceInternedExample(1),
            new DeserializedInterfaceInternedExample(2))
        .setVerificationFunction(
            (in, out) -> {
              assertThat(out).isInstanceOf(Marker.class);
              assertThat(out).isEqualTo(in);
            })
        .runTests();

    ObjectCodec<DeserializedInterfaceInternedExample> codec =
        new AutoCodecProcessorTest_DeserializedInterfaceInternedExample_AutoCodec();
    DeserializedInterfaceInternedExample val1 =
        RoundTripping.roundTripMemoized(new DeserializedInterfaceInternedExample(10), codec);
    DeserializedInterfaceInternedExample val2 =
        RoundTripping.roundTripMemoized(new DeserializedInterfaceInternedExample(10), codec);
    assertThat(val1).isSameInstanceAs(val2);
  }

  @AutoCodec
  static final class GetterNestedArrayExample {
    private final int[][] backingMatrix;

    private GetterNestedArrayExample(int[][] matrix) {
      this.backingMatrix = matrix;
    }

    @AutoCodec.Instantiator
    static GetterNestedArrayExample create(int[][] matrix) {
      return new GetterNestedArrayExample(matrix);
    }

    int[][] matrix() {
      return backingMatrix;
    }
  }

  @Test
  public void getterNestedArray_roundTrips() throws Exception {
    GetterNestedArrayExample subject =
        GetterNestedArrayExample.create(new int[][] {{1, 2}, null, {}});
    GetterNestedArrayExample deserialized =
        RoundTripping.roundTrip(
            subject,
            AutoRegistry.get()
                .getBuilder()
                .add(new AutoCodecProcessorTest_GetterNestedArrayExample_AutoCodec())
                .build());
    assertThat(Arrays.deepEquals(deserialized.matrix(), subject.matrix())).isTrue();
  }

  @AutoCodec
  static final class InterfaceFieldExample {
    private final FooI ifaceField;
    private final Integer boxedInt;

    InterfaceFieldExample(FooI ifaceField, int boxedInt) {
      this.ifaceField = ifaceField;
      this.boxedInt = boxedInt;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof InterfaceFieldExample that)) {
        return false;
      }
      return Objects.equals(ifaceField, that.ifaceField) && Objects.equals(boxedInt, that.boxedInt);
    }
  }

  @Test
  public void deferredCodecInterfaceField_roundTrips() throws Exception {
    new SerializationTester(
            new InterfaceFieldExample(new Foo(1), 7), new InterfaceFieldExample(null, -1))
        .runTests();
  }

  @Test
  public void generatedCodecHandles_areStaticFinal() {
    Field[] primitiveFields =
        AutoCodecProcessorTest_PrimitiveExample_AutoCodec.class.getDeclaredFields();
    assertThat(primitiveFields).hasLength(5);
    for (Field field : primitiveFields) {
      assertThat(field.getType()).isEqualTo(VarHandle.class);
      assertThat(Modifier.isPrivate(field.getModifiers())).isTrue();
      assertThat(Modifier.isStatic(field.getModifiers())).isTrue();
      assertThat(Modifier.isFinal(field.getModifiers())).isTrue();
    }

    // Getter-only codecs do not declare any VarHandle fields.
    assertThat(AutoCodecProcessorTest_AutoValueExample_AutoCodec.class.getDeclaredFields())
        .isEmpty();
    assertThat(AutoCodecProcessorTest_GetterNestedArrayExample_AutoCodec.class.getDeclaredFields())
        .isEmpty();

    Field[] internedFields =
        AutoCodecProcessorTest_DerivedExtendingParameterizedInternedExample_AutoCodec.class
            .getDeclaredFields();
    assertThat(internedFields).hasLength(4);
    for (Field field : internedFields) {
      assertThat(field.getType()).isAnyOf(VarHandle.class, MethodHandle.class);
      assertThat(Modifier.isPrivate(field.getModifiers())).isTrue();
      assertThat(Modifier.isStatic(field.getModifiers())).isTrue();
      assertThat(Modifier.isFinal(field.getModifiers())).isTrue();
    }
  }

  static class ShadowedObjectBase {
    private final String shadowLabel;

    ShadowedObjectBase(String shadowLabel) {
      this.shadowLabel = shadowLabel;
    }

    String baseShadowLabel() {
      return shadowLabel;
    }
  }

  @AutoCodec
  static final class ShadowedObjectInternedExample extends ShadowedObjectBase {
    private final String shadowLabel;
    private final NestedSet<NestedSetInner> nestedSet;

    ShadowedObjectInternedExample(
        String baseShadowLabel, String shadowLabel, NestedSet<NestedSetInner> nestedSet) {
      super(baseShadowLabel);
      this.shadowLabel = shadowLabel;
      this.nestedSet = nestedSet;
    }

    @AutoCodec.Interner
    static ShadowedObjectInternedExample intern(ShadowedObjectInternedExample value) {
      return value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ShadowedObjectInternedExample that)) {
        return false;
      }
      return Objects.equals(baseShadowLabel(), that.baseShadowLabel())
          && Objects.equals(shadowLabel, that.shadowLabel)
          && nestedSet.toList().equals(that.nestedSet.toList());
    }
  }

  @Test
  public void shadowedObjectInterned_withSharedValues_roundTrips() throws Exception {
    NestedSet<NestedSetInner> transitive =
        NestedSetBuilder.<NestedSetInner>stableOrder().add(new NestedSetInner(7)).build();
    NestedSet<NestedSetInner> root =
        NestedSetBuilder.<NestedSetInner>stableOrder()
            .add(new NestedSetInner(8))
            .addTransitive(transitive)
            .build();
    new SerializationTester(
            new ShadowedObjectInternedExample("base", "derived", root),
            new ShadowedObjectInternedExample(
                null, "onlyDerived", NestedSetBuilder.<NestedSetInner>stableOrder().build()))
        .makeMemoizingAndAllowFutureBlocking(/* allowFutureBlocking= */ true)
        .runTests();
  }

  static class ArrayInternedBase {
    private final long[] baseLongs;

    ArrayInternedBase(long[] baseLongs) {
      this.baseLongs = baseLongs;
    }

    long[] baseLongs() {
      return baseLongs;
    }
  }

  /**
   * Interned example with only array fields, so the generated {@code deserializeInterned} relies on
   * array fields alone to require handling the {@code Throwable} from {@code invokeExact}.
   */
  @AutoCodec
  static final class ArrayInternedExample extends ArrayInternedBase {
    private final int[] ints;
    private final String[] strings;
    private final int[][] intMatrix;
    private final String[][] stringMatrix;

    ArrayInternedExample(
        long[] baseLongs,
        int[] ints,
        String[] strings,
        int[][] intMatrix,
        String[][] stringMatrix) {
      super(baseLongs);
      this.ints = ints;
      this.strings = strings;
      this.intMatrix = intMatrix;
      this.stringMatrix = stringMatrix;
    }

    @AutoCodec.Interner
    static ArrayInternedExample intern(ArrayInternedExample value) {
      return value;
    }

    @SuppressWarnings("EqualsHashCode") // Testing
    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ArrayInternedExample that)) {
        return false;
      }
      return Arrays.equals(baseLongs(), that.baseLongs())
          && Arrays.equals(ints, that.ints)
          && Arrays.equals(strings, that.strings)
          && Arrays.deepEquals(intMatrix, that.intMatrix)
          && Arrays.deepEquals(stringMatrix, that.stringMatrix);
    }
  }

  @Test
  public void arrayInterned_roundTrips() throws Exception {
    new SerializationTester(
            new ArrayInternedExample(
                new long[] {Long.MIN_VALUE, 0, Long.MAX_VALUE},
                new int[] {1, -2, 3},
                new String[] {"a", null, "c"},
                new int[][] {{1, 2}, null, {}},
                new String[][] {{"x", null}, null, {}}),
            new ArrayInternedExample(
                new long[0], new int[0], new String[0], new int[0][], new String[0][]),
            new ArrayInternedExample(null, null, null, null, null))
        .runTests();
  }
}
