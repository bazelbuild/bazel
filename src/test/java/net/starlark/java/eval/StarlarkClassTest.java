// Copyright 2023 The Bazel Authors. All rights reserved.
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

package net.starlark.java.eval;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.TypeContext;
import net.starlark.java.syntax.Types;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for static utility methods in the {@link Starlark} class. */
@RunWith(JUnit4.class)
public final class StarlarkClassTest {

  @Test
  public void trimDocString() {
    // See https://peps.python.org/pep-0257/#handling-docstring-indentation
    // Single line
    assertThat(Starlark.trimDocString("")).isEmpty();
    assertThat(Starlark.trimDocString("   ")).isEmpty();
    assertThat(Starlark.trimDocString("\t\t\t")).isEmpty();
    assertThat(Starlark.trimDocString("Hello world")).isEqualTo("Hello world");
    assertThat(Starlark.trimDocString("   Hello world   ")).isEqualTo("Hello world");
    // First line is always fully trimmed, regardless of subsequent indentation levels.
    assertThat(Starlark.trimDocString("   Hello\t\nworld")).isEqualTo("Hello\nworld");
    assertThat(Starlark.trimDocString("   Hello    \n  world")).isEqualTo("Hello\nworld");
    assertThat(Starlark.trimDocString(" Hello  \n    world")).isEqualTo("Hello\nworld");
    // Subsequent lines are dedented to their minimal indentation level and fully right-trimmed
    assertThat(Starlark.trimDocString("   Hello    \n   world \n  and  \n     good-bye     "))
        .isEqualTo("Hello\n world\nand\n   good-bye");
    // ... and the first line's indentation does not affect minimal indentation level computation.
    assertThat(Starlark.trimDocString(" Hello\n    world\n    and\n  good-bye"))
        .isEqualTo("Hello\n  world\n  and\ngood-bye");
    // Blank lines are trimmed and do not affect indentation level computation
    assertThat(
            Starlark.trimDocString(
                "   Hello    \n\n   world \n\n\n \n  and  \n   \n     good-bye     "))
        .isEqualTo("Hello\n\n world\n\n\n\nand\n\n   good-bye");
    // Windows-style \r\n is simplified to \n
    assertThat(Starlark.trimDocString("Hello\r\nworld")).isEqualTo("Hello\nworld");
    assertThat(Starlark.trimDocString("Hello\r\n\r\nworld")).isEqualTo("Hello\n\nworld");
    // Leading and trailing blank lines are removed
    assertThat(Starlark.trimDocString("\n\n\n")).isEmpty();
    assertThat(Starlark.trimDocString("\r\n\r\n\r\n")).isEmpty();
    assertThat(Starlark.trimDocString("\n \n  \n   ")).isEmpty();
    assertThat(Starlark.trimDocString("\n \r\n  \r\n   ")).isEmpty();
    assertThat(Starlark.trimDocString("\n\r\nHello world\n\r\n")).isEqualTo("Hello world");
    assertThat(Starlark.trimDocString("\n\n  \nHello\nworld\n\n \n\t")).isEqualTo("Hello\nworld");
    assertThat(Starlark.trimDocString("\n\n  \t\nHello\n  world\n \n")).isEqualTo("Hello\n  world");
    // Tabs are expanded to size 8 (following Python convention)
    assertThat(Starlark.trimDocString("Hello\tworld")).isEqualTo("Hello   world");
    assertThat(Starlark.trimDocString("\n\tHello\n\t\tworld")).isEqualTo("Hello\n        world");
    assertThat(Starlark.trimDocString("\n   \tHello\n\t\tworld")).isEqualTo("Hello\n        world");
    assertThat(Starlark.trimDocString("\n   Hello\n\tworld")).isEqualTo("Hello\n     world");
  }

  @Test
  public void expandTabs() {
    assertThat(Starlark.expandTabs("", 8)).isEmpty();
    assertThat(Starlark.expandTabs("Hello\nworld", 8)).isEqualTo("Hello\nworld");

    assertThat(Starlark.expandTabs("\t", 1)).isEqualTo(" ");
    assertThat(Starlark.expandTabs("\t", 2)).isEqualTo("  ");
    assertThat(Starlark.expandTabs(" \t", 2)).isEqualTo("  ");
    assertThat(Starlark.expandTabs("\t", 8)).isEqualTo("        ");
    assertThat(Starlark.expandTabs("     \t", 8)).isEqualTo("        ");

    assertThat(Starlark.expandTabs("01\t012\t0123\t01234", 4)).isEqualTo("01  012 0123    01234");
    assertThat(Starlark.expandTabs("01\t012\t0123\t01234", 8))
        .isEqualTo("01      012     0123    01234");

    assertThat(Starlark.expandTabs("01\t\n\t012\t0123\t01234", 4))
        .isEqualTo("01  \n    012 0123    01234");
    assertThat(Starlark.expandTabs("\r01\r\n\t012\r\n\t0123\t01234\n", 8))
        .isEqualTo("\r01\r\n        012\r\n        0123    01234\n");

    assertThrows(IllegalArgumentException.class, () -> Starlark.expandTabs("\t", 0));
    assertThrows(IllegalArgumentException.class, () -> Starlark.expandTabs("\t", -1));
  }

  // Test data for tests of Starlark.getStarlarkTypeFromJavaType() below.

  @StarlarkBuiltin(name = "TestBuiltin", doc = "")
  private interface TestBuiltin extends StarlarkValue {}

  @StarlarkBuiltin(name = "GenericBuiltin", doc = "")
  private interface GenericBuiltin<T> extends StarlarkValue {}

  @StarlarkBuiltin(name = "GenericSeqBuiltin", doc = "")
  private interface GenericSeqBuiltin<T extends String> extends Sequence<T> {}

  @StarlarkBuiltin(name = "WildcardNestedIterableBuiltin", doc = "")
  private interface WildcardNestedIterableBuiltin
      extends StarlarkIterable<Sequence<? extends String>> {}

  private interface GenericStructure<T> extends Structure {}

  private static final class UnannotatedStarlarkValue implements StarlarkValue {}

  private static final class StringArrayList extends ArrayList<String> {}

  private static final class StringIntHashMap extends HashMap<String, StarlarkInt> {}

  private static final class GenericHashMap<K extends String, V extends StarlarkInt>
      extends HashMap<K, V> {}

  private static final class SelfList extends ArrayList<SelfList> {}

  private static final class SelfMap extends HashMap<String, SelfMap> {}

  private static final class SelfSet extends HashSet<SelfSet> {}

  private static final class MutList1 extends ArrayList<MutList2> {}

  private static final class MutList2 extends ArrayList<MutList1> {}

  private static final class NodeList<T> extends ArrayList<NodeList<T>> {}

  private static final class CycleThroughSequenceList
      extends ArrayList<Sequence<CycleThroughSequenceList>> {}

  @SuppressWarnings("unused")
  private interface GenericTypeFixtures<
      U,
      S extends String,
      I extends StarlarkInt,
      B extends TestBuiltin,
      C extends S,
      SeqT extends Sequence<? extends String>,
      LstT extends StarlarkList<? extends String>,
      SelfT extends Sequence<SelfT>,
      Mut1T extends Sequence<Mut2T>,
      Mut2T extends Sequence<Mut1T>,
      MultiT extends TestBuiltin & Comparable<MultiT>> {
    U unboundedTypeVar();

    S stringTypeVar();

    B builtinTypeVar();

    C chainedTypeVar();

    SeqT sequenceBoundTypeVar();

    LstT mutableListBoundTypeVar();

    SelfT selfRecursiveTypeVar();

    Mut1T mutuallyRecursiveTypeVar();

    MultiT multiBoundTypeVar();

    Sequence<?> seqWildcard();

    Sequence<? extends String> seqExtendsString();

    Sequence<? extends TestBuiltin> seqExtendsBuiltin();

    Sequence<? extends S> seqExtendsStringTypeVar();

    Sequence<? super String> seqSuperString();

    Sequence<Sequence<? extends String>> seqOfSeqExtendsString();

    StarlarkIterable<?> iterableWildcard();

    StarlarkIterable<? extends String> iterableExtendsString();

    StarlarkIterable<? super String> iterableSuperString();

    StarlarkList<String> listOfString();

    StarlarkList<Object> listOfObject();

    StarlarkList<?> listWildcard();

    StarlarkList<? extends String> listExtendsString();

    StarlarkList<? super String> listSuperString();

    StarlarkList<S> listOfStringTypeVar();

    StarlarkList<U> listOfUnboundedTypeVar();

    Dict<String, StarlarkInt> dictOfStringInt();

    Dict<?, ?> dictWildcard();

    Dict<String, ?> dictStringWildcard();

    Dict<? extends String, ? extends StarlarkInt> dictExtends();

    Dict<S, I> dictOfTypeVars();

    StarlarkSet<String> setOfString();

    StarlarkSet<?> setWildcard();

    StarlarkSet<? extends String> setExtendsString();

    StarlarkSet<S> setOfStringTypeVar();

    Sequence<StarlarkList<? extends String>> seqOfListExtendsString();

    Sequence<StarlarkList<S>> seqOfListOfTypeVar();

    StarlarkList<StarlarkList<? extends String>> listOfListExtendsString();

    StarlarkList<Sequence<? extends String>> listOfSeqExtendsString();

    StarlarkList<Sequence<S>> listOfSeqOfTypeVar();

    StarlarkList<Sequence<? extends S>> listOfSeqExtendsTypeVar();

    GenericBuiltin<String> genericBuiltinOfString();

    GenericBuiltin<?> genericBuiltinWildcard();

    GenericBuiltin<S> genericBuiltinOfTypeVar();

    GenericStructure<String> genericStructureOfString();

    S[] genericArray();

    Iterable<String> javaIterableOfString();

    Collection<String> javaCollectionOfString();

    Comparable<String> javaComparableOfString();

    List<String> javaListOfString();

    ImmutableList<String> immutableListOfString();

    ImmutableList<?> immutableListWildcard();

    ImmutableList<? extends String> immutableListExtendsString();

    ImmutableList<S> immutableListOfTypeVar();

    Map<String, StarlarkInt> javaMapOfStringInt();

    ImmutableMap<String, StarlarkInt> immutableMapOfStringInt();

    Map<?, ?> javaMapWildcard();

    Map<String, ?> javaMapStringWildcard();

    Set<String> javaSetOfString();

    ImmutableSet<String> immutableSetOfString();

    Set<? extends String> javaSetExtendsString();

    NodeList<String> nodeListOfString();

    NodeList<?> nodeListWildcard();

    ImmutableList<Sequence<? extends String>> immutableListOfSeqExtendsString();

    ImmutableList<Sequence<S>> immutableListOfSeqOfTypeVar();

    Map<String, StarlarkIterable<? extends String>> javaMapOfIterableExtendsString();

    Set<Sequence<? extends String>> javaSetOfSeqExtendsString();

    ImmutableList<ImmutableList<String>> nestedImmutableList();

    Map<SelfList, SelfList> mapOfSelfList();
  }

  private static Type fixtureType(String methodName) throws NoSuchMethodException {
    return GenericTypeFixtures.class.getMethod(methodName).getGenericReturnType();
  }

  @Test
  public void getStarlarkTypeFromJavaType_typeVariables() throws Exception {
    StarlarkType testBuiltinType = Starlark.getStarlarkTypeFromJavaType(TestBuiltin.class);

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("unboundedTypeVar")))
        .isEqualTo(Types.ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("stringTypeVar")))
        .isEqualTo(Types.STR);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("builtinTypeVar")))
        .isEqualTo(testBuiltinType);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("chainedTypeVar")))
        .isEqualTo(Types.STR);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("sequenceBoundTypeVar")))
        .isEqualTo(Types.sequence(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("mutableListBoundTypeVar")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("selfRecursiveTypeVar")))
        .isEqualTo(Types.sequence(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("mutuallyRecursiveTypeVar")))
        .isEqualTo(Types.sequence(Types.sequence(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("multiBoundTypeVar")))
        .isEqualTo(Types.ANY);
  }

  @Test
  public void getStarlarkTypeFromJavaType_wildcardsInCovariantContainers() throws Exception {
    StarlarkType testBuiltinType = Starlark.getStarlarkTypeFromJavaType(TestBuiltin.class);

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqWildcard")))
        .isEqualTo(Types.sequence(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqExtendsString")))
        .isEqualTo(Types.sequence(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqExtendsBuiltin")))
        .isEqualTo(Types.sequence(testBuiltinType));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqExtendsStringTypeVar")))
        .isEqualTo(Types.sequence(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqSuperString")))
        .isEqualTo(Types.sequence(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqOfSeqExtendsString")))
        .isEqualTo(Types.sequence(Types.sequence(Types.STR)));

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("iterableWildcard")))
        .isEqualTo(Types.ITERABLE_OF_ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("iterableExtendsString")))
        .isEqualTo(Types.iterable(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("iterableSuperString")))
        .isEqualTo(Types.ITERABLE_OF_ANY);

    assertThat(Starlark.getStarlarkTypeFromJavaType(Sequence.class))
        .isEqualTo(Types.sequence(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(StarlarkIterable.class))
        .isEqualTo(Types.ITERABLE_OF_ANY);
  }

  @Test
  public void getStarlarkTypeFromJavaType_mutableContainerInvariance() throws Exception {
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfString")))
        .isEqualTo(Types.list(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfObject")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listWildcard")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listExtendsString")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listSuperString")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfStringTypeVar")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfUnboundedTypeVar")))
        .isEqualTo(Types.list(Types.ANY));

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("dictOfStringInt")))
        .isEqualTo(Types.dict(Types.STR, Types.INT));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("dictWildcard")))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("dictStringWildcard")))
        .isEqualTo(Types.dict(Types.STR, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("dictExtends")))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("dictOfTypeVars")))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("setOfString")))
        .isEqualTo(Types.set(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("setWildcard")))
        .isEqualTo(Types.set(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("setExtendsString")))
        .isEqualTo(Types.set(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("setOfStringTypeVar")))
        .isEqualTo(Types.set(Types.ANY));

    // Nested combinations of covariant and invariant containers.
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqOfListExtendsString")))
        .isEqualTo(Types.sequence(Types.list(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("seqOfListOfTypeVar")))
        .isEqualTo(Types.sequence(Types.list(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfListExtendsString")))
        .isEqualTo(Types.list(Types.list(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfSeqExtendsString")))
        .isEqualTo(Types.list(Types.sequence(Types.STR)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfSeqOfTypeVar")))
        .isEqualTo(Types.list(Types.sequence(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("listOfSeqExtendsTypeVar")))
        .isEqualTo(Types.list(Types.sequence(Types.ANY)));
  }

  @Test
  public void getStarlarkTypeFromJavaType_otherParameterizedTypesAndJavaCollections()
      throws Exception {
    StarlarkType genericBuiltinType = Starlark.getStarlarkTypeFromJavaType(GenericBuiltin.class);
    assertThat(genericBuiltinType.typeRepr()).isEqualTo("GenericBuiltin");
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("genericBuiltinOfString")))
        .isEqualTo(genericBuiltinType);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("genericBuiltinWildcard")))
        .isEqualTo(genericBuiltinType);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("genericBuiltinOfTypeVar")))
        .isEqualTo(genericBuiltinType);

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("genericStructureOfString")))
        .isEqualTo(Types.ANY_STRUCT);
    assertThat(Starlark.getStarlarkTypeFromJavaType(UnannotatedStarlarkValue.class))
        .isEqualTo(Types.OBJECT);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("genericArray")))
        .isEqualTo(Types.ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaIterableOfString")))
        .isEqualTo(Types.ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(Iterable.class)).isEqualTo(Types.ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaCollectionOfString")))
        .isEqualTo(Types.ANY);
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaComparableOfString")))
        .isEqualTo(Types.ANY);

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaListOfString")))
        .isEqualTo(Types.list(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListOfString")))
        .isEqualTo(Types.list(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(StringArrayList.class))
        .isEqualTo(Types.list(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListWildcard")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListExtendsString")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListOfTypeVar")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListOfSeqExtendsString")))
        .isEqualTo(Types.list(Types.sequence(Types.STR)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableListOfSeqOfTypeVar")))
        .isEqualTo(Types.list(Types.sequence(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(List.class)).isEqualTo(Types.list(Types.ANY));

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaMapOfStringInt")))
        .isEqualTo(Types.dict(Types.STR, Types.INT));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableMapOfStringInt")))
        .isEqualTo(Types.dict(Types.STR, Types.INT));
    assertThat(Starlark.getStarlarkTypeFromJavaType(StringIntHashMap.class))
        .isEqualTo(Types.dict(Types.STR, Types.INT));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaMapWildcard")))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaMapStringWildcard")))
        .isEqualTo(Types.dict(Types.STR, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaMapOfIterableExtendsString")))
        .isEqualTo(Types.dict(Types.STR, Types.iterable(Types.STR)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(GenericHashMap.class))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(Map.class))
        .isEqualTo(Types.dict(Types.ANY, Types.ANY));

    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaSetOfString")))
        .isEqualTo(Types.set(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("immutableSetOfString")))
        .isEqualTo(Types.set(Types.STR));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaSetExtendsString")))
        .isEqualTo(Types.set(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("javaSetOfSeqExtendsString")))
        .isEqualTo(Types.set(Types.sequence(Types.STR)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(Set.class)).isEqualTo(Types.set(Types.ANY));

    // Builtin auto-type supertype resolution through bounded type variables and nested wildcards.
    TypeContext typeContext = CallUtils.getBuiltinManager(StarlarkSemantics.DEFAULT);
    assertThat(
            Starlark.getStarlarkTypeFromJavaType(GenericSeqBuiltin.class)
                .getSupertypes(typeContext))
        .containsExactly(Types.sequence(Types.STR));
    assertThat(
            Starlark.getStarlarkTypeFromJavaType(WildcardNestedIterableBuiltin.class)
                .getSupertypes(typeContext))
        .containsExactly(Types.iterable(Types.sequence(Types.STR)));
  }

  @Test
  public void getStarlarkTypeFromJavaType_recursiveJavaCollections() throws Exception {
    assertThat(Starlark.getStarlarkTypeFromJavaType(SelfList.class))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(SelfMap.class))
        .isEqualTo(Types.dict(Types.STR, Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(SelfSet.class)).isEqualTo(Types.set(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(MutList1.class))
        .isEqualTo(Types.list(Types.list(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("nodeListOfString")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("nodeListWildcard")))
        .isEqualTo(Types.list(Types.ANY));
    assertThat(Starlark.getStarlarkTypeFromJavaType(NodeList.class))
        .isEqualTo(Types.list(Types.list(Types.ANY)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(CycleThroughSequenceList.class))
        .isEqualTo(Types.list(Types.sequence(Types.ANY)));
    // Non-cyclic nested collections and sibling occurrences of a cyclic type must not falsely hit
    // cycle detection.
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("nestedImmutableList")))
        .isEqualTo(Types.list(Types.list(Types.STR)));
    assertThat(Starlark.getStarlarkTypeFromJavaType(fixtureType("mapOfSelfList")))
        .isEqualTo(Types.dict(Types.list(Types.ANY), Types.list(Types.ANY)));
  }
}
