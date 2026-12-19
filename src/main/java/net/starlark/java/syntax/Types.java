// Copyright 2025 The Bazel Authors. All rights reserved.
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

package net.starlark.java.syntax;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkElementIndex;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.common.primitives.Booleans.falseFirst;
import static java.util.Comparator.comparing;
import static java.util.stream.Collectors.joining;

import com.google.auto.value.AutoValue;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableCollection;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Interner;
import com.google.common.collect.Interners;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import net.starlark.java.syntax.StarlarkType.IndexException;

/**
 * Definitions of types.
 *
 * <p><code>
 *   t1, t2 ::= None | bool | int | float | str | object
 *           | t1|t2 | list[t1]
 * </code>
 */
public final class Types {

  // TODO(ilist@): In some cases it might help to precompute and memoize
  // StarlarkType.getSupertypes.
  private static final Interner<StarlarkType> TYPE_INTERNER = Interners.newWeakInterner();

  private static final Comparator<StarlarkType> UNION_ELEMENT_COMPARATOR =
      comparing(
              (StarlarkType t) -> t instanceof NoneType,
              falseFirst()) // By convention, None goes last
          .thenComparing(t -> t.getClass().getName())
          .thenComparing(StarlarkType::typeRepr);

  /**
   * Interns a {@link StarlarkType} instance by weak reference.
   *
   * <p>The given type's {@link Object#equals} implementation must only return true for instances of
   * the same Java class and (if the implementation is generic) a compatible Java type.
   */
  @SuppressWarnings("unchecked") // cast is checked against type.getClass() at runtime
  public static <T extends StarlarkType> T intern(T type) {
    return (T) type.getClass().cast(TYPE_INTERNER.intern(type));
  }

  /**
   * The Dynamic type of gradual typing; compatible with any other type, but not related by
   * subtyping to any other type.
   */
  public static final StarlarkType ANY = new AnyType();

  /**
   * The top type of the type hierarchy.
   *
   * <p>Admits all values, but only supports operations that are valid on every type.
   */
  public static final StarlarkType OBJECT = new ObjectType();

  /**
   * The bottom type of the type hierarchy.
   *
   * <p>Admits no values, but supports every operation.
   *
   * <p>In practice, an expression whose type is {@code Never} is unreachable, assuming typing is
   * sound.
   */
  public static final StarlarkType NEVER = new NeverType();

  // Primitive types
  public static final StarlarkType NONE = new NoneType();

  public static final StarlarkType BOOL = new BoolType();
  public static final StarlarkType INT = new IntType();
  public static final StarlarkType FLOAT = new FloatType();
  public static final StarlarkType STR = new StrType();
  public static final StarlarkType ELLIPSIS = new EllipsisType();
  // The type of a reified type value; for example, the type of the symbol introduced by a type
  // alias statement.
  public static final StarlarkType TYPE = new TypeType();

  // A frequently-used union `int | float`.
  public static final UnionType NUMERIC = (UnionType) union(INT, FLOAT);
  // A frequently-used empty tuple type.
  public static final FixedLengthTupleType EMPTY_TUPLE = tuple(ImmutableList.of());
  public static final HomogeneousTupleType HOMOGENEOUS_TUPLE_OF_ANY = homogeneousTuple(ANY);
  // A frequently-used arbitrary iterable.
  public static final IterableType ITERABLE_OF_ANY = iterable(ANY);
  // A frequently-used arbitrary collection.
  public static final CollectionType COLLECTION_OF_ANY = collection(ANY);
  // A struct allowing arbitrary field access, and assignable to and from any struct type.
  public static final StructType ANY_STRUCT = partialStruct(ImmutableMap.of());
  // A frequently-used struct without fields; the top struct type.
  public static final StructType EMPTY_STRUCT = struct(ImmutableMap.of());

  // A frequently used function without parameters, that returns Any.
  public static final CallableType NO_PARAMS_CALLABLE =
      generalCallable(
          ImmutableList.of(), ImmutableList.of(), 0, 0, ImmutableSet.of(), null, null, ANY);
  public static final CallableType ANY_CALLABLE = new AnyCallableType();

  public static final TypeConstructor ANY_CONSTRUCTOR = wrapType("Any", ANY);
  public static final TypeConstructor OBJECT_CONSTRUCTOR = wrapType("object", OBJECT);
  public static final TypeConstructor NEVER_CONSTRUCTOR = wrapType("Never", NEVER);
  public static final TypeConstructor NONE_CONSTRUCTOR = wrapType("None", NONE);
  public static final TypeConstructor BOOL_CONSTRUCTOR = wrapType("bool", BOOL);
  public static final TypeConstructor INT_CONSTRUCTOR = wrapType("int", INT);
  public static final TypeConstructor FLOAT_CONSTRUCTOR = wrapType("float", FLOAT);
  public static final TypeConstructor STR_CONSTRUCTOR = wrapType("str", STR);
  public static final TypeConstructor ELLIPSIS_CONSTRUCTOR = wrapType("EllipsisType", ELLIPSIS);
  public static final TypeConstructor LIST_CONSTRUCTOR = wrapTypeConstructor("list", Types::list);
  public static final TypeConstructor DICT_CONSTRUCTOR = wrapTypeConstructor("dict", Types::dict);
  public static final TypeConstructor SET_CONSTRUCTOR = wrapTypeConstructor("set", Types::set);
  public static final TypeConstructor TUPLE_CONSTRUCTOR = wrapTupleConstructor();
  public static final TypeConstructor ITERABLE_CONSTRUCTOR =
      wrapTypeConstructor("Iterable", Types::iterable);
  public static final TypeConstructor COLLECTION_CONSTRUCTOR =
      wrapTypeConstructor("Collection", Types::collection);
  public static final TypeConstructor SEQUENCE_CONSTRUCTOR =
      wrapTypeConstructor("Sequence", Types::sequence);
  public static final TypeConstructor MAPPING_CONSTRUCTOR =
      wrapTypeConstructor("Mapping", Types::mapping);
  public static final TypeConstructor STRUCT_CONSTRUCTOR = wrapStructConstructor();
  public static final TypeConstructor CALLABLE_CONSTRUCTOR = wrapCallableConstructor();
  public static final TypeConstructor TYPE_CONSTRUCTOR = wrapType("Type", TYPE);

  private Types() {} // uninstantiable

  public static final ImmutableMap<String, TypeConstructor> TYPE_UNIVERSE = makeTypeUniverse();

  // Note that STRUCT_CONSTRUCTOR is not in the type universe; applications are responsible for
  // adding it if needed.
  private static ImmutableMap<String, TypeConstructor> makeTypeUniverse() {
    ImmutableMap.Builder<String, TypeConstructor> env = ImmutableMap.builder();
    env //
        .put("Any", ANY_CONSTRUCTOR)
        .put("object", OBJECT_CONSTRUCTOR)
        .put("Never", NEVER_CONSTRUCTOR)
        .put("None", NONE_CONSTRUCTOR)
        .put("bool", BOOL_CONSTRUCTOR)
        .put("int", INT_CONSTRUCTOR)
        .put("float", FLOAT_CONSTRUCTOR)
        .put("str", STR_CONSTRUCTOR)
        .put("EllipsisType", ELLIPSIS_CONSTRUCTOR)
        .put("list", LIST_CONSTRUCTOR)
        .put("dict", DICT_CONSTRUCTOR)
        .put("set", SET_CONSTRUCTOR)
        .put("tuple", TUPLE_CONSTRUCTOR)
        .put("Iterable", ITERABLE_CONSTRUCTOR)
        .put("Collection", COLLECTION_CONSTRUCTOR)
        .put("Sequence", SEQUENCE_CONSTRUCTOR)
        .put("Mapping", MAPPING_CONSTRUCTOR)
        .put("Callable", CALLABLE_CONSTRUCTOR)
        .put("Type", TYPE_CONSTRUCTOR);
    return env.buildOrThrow();
  }

  // hashCode and equals implementation is a workaround for serialization code that may duplicate
  // otherwise singletons
  private static final class AnyType extends StarlarkType {
    // Singleton.
    private AnyType() {}

    @Override
    public String typeRepr() {
      return "Any";
    }

    @Override
    public int hashCode() {
      return AnyType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof AnyType;
    }

    @Override
    public StarlarkType getField(String name, TypeContext context) {
      return ANY;
    }

    // TODO: #27370 - we may want to infer a more precise type when one of the operands is non-Any.
    // (For example, we could infer that int % Any is int | float; on the other hand, Any % int
    // could also be a string, since % is also a string substitution operator.) Requires a registry
    // of which types (including those of application-defined net.starlark.java.eval.HasBinary
    // values) support which binary operators. This would also imply that the inferred type of
    // `Any <op> T` could be application-dependent even if T is a universal built-in type.
    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case IN, NOT_IN ->
            // If we are the LHS, fall through to RHS's inferBinaryOperator; RHS determines whether
            // it is membership-testable.
            // If we are the RHS, act as a membership-testable type that allows any LHS (e.g. list)
            // and return bool.
            thisLeft ? null : Types.BOOL;
        default -> ANY;
      };
    }

    @Override
    public StarlarkType inferIndex(StarlarkType keyType, TypeContext context) {
      return ANY;
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      // Instead of enumerating all comparable types here, allow StarlarkType#comparable to defer to
      // that.isComparable(ANY).
      return that.equals(ANY);
    }

    @Override
    public boolean hasSetIndex() {
      return true;
    }

    @Override
    public boolean hasSetField() {
      return true;
    }
  }

  private static final class ObjectType extends StarlarkType {
    // Singleton.
    private ObjectType() {}

    @Override
    public String typeRepr() {
      return "object";
    }

    @Override
    public int hashCode() {
      return ObjectType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof ObjectType;
    }
  }

  private static final class NeverType extends StarlarkType {
    // Singleton.
    private NeverType() {}

    @Override
    public String typeRepr() {
      return "Never";
    }

    @Override
    public int hashCode() {
      return NeverType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof NeverType;
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      // Regard Never - as the bottom type - to be comparable to anything; in particular, this
      // allows empty lists (i.e. list[Never]) to be comparable to arbitrary non-empty lists.
      return true;
    }

    @Override
    public StarlarkType inferIndex(StarlarkType keyType, TypeContext context) {
      return NEVER;
    }

    @Override
    public boolean hasSetIndex() {
      return true;
    }

    @Override
    public StarlarkType getField(String name, TypeContext context) {
      return NEVER;
    }

    @Override
    public boolean hasSetField() {
      return true;
    }
  }

  private static final class NoneType extends StarlarkType {
    // Singleton.
    private NoneType() {}

    @Override
    public String typeRepr() {
      return "None";
    }

    @Override
    public ImmutableList<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(TYPE);
    }

    @Override
    public int hashCode() {
      return NoneType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof NoneType;
    }
  }

  private static final class BoolType extends StarlarkType {
    // Singleton.
    private BoolType() {}

    @Override
    public String typeRepr() {
      return "bool";
    }

    @Override
    public int hashCode() {
      return BoolType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof BoolType;
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      return StarlarkType.assignableFrom(Types.BOOL, that, context);
    }
  }

  private static final class IntType extends StarlarkType {
    // Singleton.
    private IntType() {}

    @Override
    public String typeRepr() {
      return "int";
    }

    @Override
    public int hashCode() {
      return IntType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof IntType;
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PLUS, MINUS, PERCENT, SLASH_SLASH -> NUMERIC.getTypes().contains(that) ? that : null;
        case SLASH -> NUMERIC.getTypes().contains(that) ? Types.FLOAT : null;
        case STAR ->
            // Repetition operator (int * str, int * list, etc.) is assumed to be symmetric and
            // implemented by the rhs, so defer to rhs for non-numeric case.
            NUMERIC.getTypes().contains(that) ? that : null;
        case AMPERSAND, CARET, GREATER_GREATER, LESS_LESS, PIPE ->
            that.equals(Types.INT) ? Types.INT : null;
        default -> null;
      };
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      return StarlarkType.assignableFrom(NUMERIC, that, context);
    }
  }

  private static final class FloatType extends StarlarkType {
    // Singleton.
    private FloatType() {}

    @Override
    public String typeRepr() {
      return "float";
    }

    @Override
    public int hashCode() {
      return FloatType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof FloatType;
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PLUS, MINUS, PERCENT, SLASH, SLASH_SLASH, STAR ->
            NUMERIC.getTypes().contains(that) ? Types.FLOAT : null;
        default -> null;
      };
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      return StarlarkType.assignableFrom(NUMERIC, that, context);
    }
  }

  private static final class StrType extends StarlarkType {
    // Singleton.
    private StrType() {}

    @Override
    public String typeRepr() {
      return "str";
    }

    @Override
    public int hashCode() {
      return StrType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof StrType;
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PLUS -> that.equals(STR) ? STR : null;
        case PERCENT ->
            // String substitution allows anything on the RHS
            thisLeft ? STR : null;
        case STAR -> that.equals(INT) ? STR : null;
        case IN, NOT_IN ->
            // If we are LHS, defer to the RHS.
            // If we are RHS, explicitly handle Any since AnyType.inferBinaryOperator defers to us.
            !thisLeft && (that.equals(STR) || that.equals(ANY)) ? BOOL : null;
        default -> null;
      };
    }

    @Override
    public StarlarkType inferIndex(StarlarkType keyType, TypeContext context)
        throws IndexException {
      if (StarlarkType.assignableFrom(INT, keyType, context)) {
        return STR;
      }
      throw new IndexException.ForSequenceOrString();
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      return context.getStrFieldType(name);
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      return that.equals(STR) || that.equals(ANY);
    }
  }

  private static final class EllipsisType extends StarlarkType {
    // Singleton.
    private EllipsisType() {}

    @Override
    public String typeRepr() {
      // Like in Python
      return "EllipsisType";
    }

    @Override
    public int hashCode() {
      return EllipsisType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof EllipsisType;
    }
  }

  /**
   * Compact representation of the set of indices of mandatory parameters in a function signature.
   * Used by {@link GeneralCallableType}.
   */
  static sealed interface MandatoryParamIndices
      permits CompactMandatoryParamIndices, BitSetMandatoryParamIndices {
    static final Interner<MandatoryParamIndices> INTERNER = Interners.newWeakInterner();
    static final MandatoryParamIndices EMPTY =
        INTERNER.intern(new CompactMandatoryParamIndices(0L));

    static MandatoryParamIndices of(BitSet bitSet) {
      if (bitSet.isEmpty()) {
        return EMPTY;
      }
      if (bitSet.length() <= Long.SIZE) {
        long mask = 0L;
        for (int i = bitSet.nextSetBit(0); i >= 0; i = bitSet.nextSetBit(i + 1)) {
          mask |= 1L << i;
        }
        return ofMask(mask);
      }
      // Clone the bitset to prevent mutation of the interned instance.
      return INTERNER.intern(new BitSetMandatoryParamIndices((BitSet) bitSet.clone()));
    }

    static MandatoryParamIndices ofMask(long mask) {
      return mask == 0L ? EMPTY : INTERNER.intern(new CompactMandatoryParamIndices(mask));
    }

    static MandatoryParamIndices fromNames(
        ImmutableList<String> parameterNames, ImmutableSet<String> mandatoryNames) {
      if (mandatoryNames.isEmpty()) {
        return EMPTY;
      }
      BitSet bitSet = new BitSet();
      for (int i = 0; i < parameterNames.size(); i++) {
        if (mandatoryNames.contains(parameterNames.get(i))) {
          bitSet.set(i);
        }
      }
      return of(bitSet);
    }

    static MandatoryParamIndices fromParameters(Resolver.Function rfn) {
      int numNonResidual = rfn.getNumNonResidualParameters();
      ImmutableList<Parameter> params = rfn.getParameters();
      // Minimize temp allocations, since this method is called frequently.
      if (numNonResidual <= Long.SIZE) {
        long mandatoryMask = 0L;
        for (int i = 0; i < numNonResidual; i++) {
          if (params.get(i) instanceof Parameter.Mandatory) {
            mandatoryMask |= 1L << i;
          }
        }
        return MandatoryParamIndices.ofMask(mandatoryMask);
      } else {
        BitSet mandatoryBitSet = new BitSet();
        for (int i = 0; i < numNonResidual; i++) {
          if (params.get(i) instanceof Parameter.Mandatory) {
            mandatoryBitSet.set(i);
          }
        }
        return MandatoryParamIndices.of(mandatoryBitSet);
      }
    }

    /** Returns the total number of mandatory parameters. */
    abstract int getNumMandatoryParameters();

    /** Returns whether the parameter at index {@code i} is mandatory. */
    abstract boolean isMandatory(int i);
  }

  /**
   * Compact implementation of {@link MandatoryParamIndices}, used when all mandatory parameter
   * indices are {@code < 64}.
   */
  private static final class CompactMandatoryParamIndices implements MandatoryParamIndices {
    private final long mask;

    private CompactMandatoryParamIndices(long mask) {
      this.mask = mask;
    }

    @Override
    public int getNumMandatoryParameters() {
      return Long.bitCount(mask);
    }

    @Override
    public boolean isMandatory(int i) {
      if (i < 0) {
        throw new IndexOutOfBoundsException(i);
      }
      return i < Long.SIZE && (mask & (1L << i)) != 0;
    }

    @Override
    public int hashCode() {
      return Long.hashCode(mask);
    }

    @Override
    public boolean equals(Object obj) {
      if (this == obj) {
        return true;
      }
      if (obj instanceof CompactMandatoryParamIndices other) {
        return mask == other.mask;
      }
      return false;
    }
  }

  /**
   * A {@link BitSet}-based implementation of {@link MandatoryParamIndices}, used when any mandatory
   * parameter index >= 64.
   */
  private static final class BitSetMandatoryParamIndices implements MandatoryParamIndices {
    // Not mutated after construction; always has length() > Long.SIZE.
    private final BitSet bitSet;

    private BitSetMandatoryParamIndices(BitSet bitSet) {
      this.bitSet = bitSet;
    }

    @Override
    public int getNumMandatoryParameters() {
      return bitSet.cardinality();
    }

    @Override
    public boolean isMandatory(int i) {
      return bitSet.get(i);
    }

    @Override
    public int hashCode() {
      return bitSet.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      if (this == obj) {
        return true;
      }
      if (obj instanceof BitSetMandatoryParamIndices other) {
        return bitSet.equals(other.bitSet);
      }
      return false;
    }
  }

  /** Construct a CallableType representing a Starlark function. */
  public static GeneralCallableType generalCallable(
      ImmutableList<String> parameterNames,
      ImmutableList<StarlarkType> parameterTypes,
      int numPositionalOnlyParameters,
      int numPositionalParameters,
      ImmutableSet<String> mandatoryParams,
      @Nullable StarlarkType varargsType,
      @Nullable StarlarkType kwargsType,
      StarlarkType returns) {
    Preconditions.checkArgument(
        parameterNames.size() == parameterTypes.size(),
        "%s != %s",
        parameterNames.size(),
        parameterTypes.size());
    return generalCallable(
        parameterNames,
        parameterTypes.stream().allMatch(ANY::equals) ? null : parameterTypes,
        numPositionalOnlyParameters,
        numPositionalParameters,
        MandatoryParamIndices.fromNames(parameterNames, mandatoryParams),
        varargsType,
        kwargsType,
        returns);
  }

  static GeneralCallableType generalCallable(
      ImmutableList<String> parameterNames,
      @Nullable ImmutableList<StarlarkType> parameterTypesIfNonAny,
      int numPositionalOnlyParameters,
      int numPositionalParameters,
      MandatoryParamIndices mandatoryParamIndices,
      @Nullable StarlarkType varargsType,
      @Nullable StarlarkType kwargsType,
      StarlarkType returns) {
    if (parameterTypesIfNonAny != null) {
      Preconditions.checkArgument(
          parameterNames.size() == parameterTypesIfNonAny.size(),
          "%s != %s",
          parameterNames.size(),
          parameterTypesIfNonAny.size());
      Preconditions.checkArgument(
          !parameterTypesIfNonAny.stream().allMatch(ANY::equals),
          "parameterTypesIfNonAny must be null if all parameter types are Any");
    }
    Preconditions.checkArgument(
        numPositionalOnlyParameters <= numPositionalParameters,
        "numPositionalOnlyParameters (%s) > numPositionalParameters (%s)",
        numPositionalOnlyParameters,
        numPositionalParameters);
    Preconditions.checkArgument(
        numPositionalParameters <= parameterNames.size(),
        "numPositionalParameters (%s) > numParameters (%s)",
        numPositionalParameters,
        parameterNames.size());
    return intern(
        new AutoValue_Types_GeneralCallableType(
            parameterNames,
            numPositionalOnlyParameters,
            numPositionalParameters,
            varargsType,
            kwargsType,
            returns,
            parameterTypesIfNonAny,
            mandatoryParamIndices));
  }

  /**
   * Returns a {@link GeneralCallableType} for a resolved Starlark function whose parameters and
   * return value all have type {@link #ANY}. Such a type is determined purely by the names,
   * optionality, and keyword-ness/positional-ness of the parameters.
   */
  public static GeneralCallableType allAnyFunction(Resolver.Function rfn) {
    return generalCallable(
        rfn.getParameterNames().subList(0, rfn.getNumNonResidualParameters()),
        /* parameterTypesIfNonAny= */ null,
        /* numPositionalOnlyParameters= */ 0,
        rfn.getNumOrdinaryParameters(),
        MandatoryParamIndices.fromParameters(rfn),
        rfn.hasVarargs() ? ANY : null,
        rfn.hasKwargs() ? ANY : null,
        ANY);
  }

  public static SimpleCallableType simpleCallable(
      ImmutableList<StarlarkType> parameterTypes,
      boolean hasVarargsAndKwargs,
      StarlarkType returns) {
    if (hasVarargsAndKwargs) {
      // Until we support PEP-612 forms like `Callable[Concatenate[int, ...], int]`.
      checkArgument(
          parameterTypes.isEmpty(), "If hasVarargsAndKwargs is true, parameterTypes must be empty");
    }
    return intern(
        new AutoValue_Types_SimpleCallableType(returns, parameterTypes, hasVarargsAndKwargs));
  }

  /**
   * Finds the first (in DFS order) supertype that is an instance of a Java subtype of {@code
   * toClass} (or the type itself, if it already is an instance of a Java subtype of {@code
   * toClass}). Returns {@code defaultIfAny} if the type is {@link #ANY}; returns {@code null} if
   * the type is non-{@link ANY} and no matching supertype is found.
   *
   * <p>This method does not support union types.
   */
  @Nullable
  public static <T extends StarlarkType> T upcast(
      StarlarkType from, Class<T> toClass, TypeContext context, T defaultIfAny) {
    checkArgument(!(from instanceof UnionType), "upcast() does not support union types");
    if (from.equals(ANY)) {
      return defaultIfAny;
    }
    if (toClass.isAssignableFrom(from.getClass())) {
      return toClass.cast(from);
    }
    for (StarlarkType supertype : from.getSupertypes(context)) {
      @Nullable T result = upcast(supertype, toClass, context, defaultIfAny);
      if (result != null) {
        return result;
      }
    }
    return null;
  }

  /**
   * Finds the first {@link CallableType} in the type's hierarchy in DFS order. Returns {@link
   * ANY_CALLABLE} if the type is {@link ANY}; otherwise returns {@code null} if no callable type is
   * found.
   *
   * <p>Intended for use with {@code BuiltinFunction.BuiltinTypeFunction} and similar callable
   * values whose {@code getStarlarkType} method doesn't directly return a {@link CallableType}.
   */
  @Nullable
  public static CallableType toCallableType(StarlarkType type, TypeContext context) {
    return upcast(type, CallableType.class, context, ANY_CALLABLE);
  }

  /**
   * An interface for the general Starlark callable.
   *
   * <p>There are 3 flavours of parameters:
   *
   * <ul>
   *   <li>positional-only (can't be passed with a keyword),
   *   <li>ordinary (can be passed by position or with a keyword) and
   *   <li>keyword-only parameters.
   * </ul>
   *
   * The interface describes them as follows:
   *
   * <ul>
   *   <li>Their types are accessed by index via {@link #getParameterType(int)}, where the indices
   *       are "run-time order" (see {@link Resolver.Function#getParameterNames()}).
   *   <li>The list <code>parameterNames</code> has one element per non-residual parameter. (Even
   *       positional-only parameters have names.)
   *   <li><code>numPositionalOnlyParameters</code> counts positional-only arguments.
   *   <li><code>numPositionalParameters</code> counts both positional-only and ordinary arguments.
   * </ul>
   *
   * <p>Special parameters {@code *args} and {@code **kwargs} are stored separately. If they are
   * absent, they are set to {@code null}.
   *
   * <p>The return type is marked as Any if not annotated.
   */
  public abstract static class CallableType extends StarlarkType {

    public abstract ImmutableList<String> getParameterNames();

    /** Returns the number of non-residual parameters (i.e. excluding * / *args / **kwargs). */
    public abstract int getNumNonResidualParameters();

    public abstract int getNumPositionalOnlyParameters();

    public abstract int getNumPositionalParameters();

    public abstract int getNumMandatoryParameters();

    /**
     * Returns the type of a non-residual parameter by index (in "run-time order").
     *
     * @throws IndexOutOfBoundsException if {@code i} is not in the range [0, {@link
     *     #getNumNonResidualParameters()}).
     */
    public abstract StarlarkType getParameterType(int i);

    /**
     * Returns whether the non-residual parameter at the given index (in "run-time order") is
     * mandatory.
     *
     * @throws IndexOutOfBoundsException if {@code i} is not in the range [0, {@link
     *     #getNumNonResidualParameters()}).
     */
    public abstract boolean isMandatory(int i);

    @Nullable
    public abstract StarlarkType getVarargsType();

    @Nullable
    public abstract StarlarkType getKwargsType();

    public abstract StarlarkType getReturnType();

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof CallableType that) {
        if (this.equals(Types.ANY_CALLABLE) || t.equals(Types.ANY_CALLABLE) || this.equals(t)) {
          return true;
        }

        // Covariant in the return type
        if (!StarlarkType.assignableFrom(this.getReturnType(), that.getReturnType(), context)) {
          return false;
        }

        // Contravariant in the positional parameter types
        for (int i = 0; i < getNumPositionalParameters(); i++) {
          StarlarkType thisParameterType = getParameterType(i);
          @Nullable
          StarlarkType thatParameterType =
              i < that.getNumPositionalParameters()
                  ? that.getParameterType(i)
                  : that.getVarargsType();
          if (!nullTolerantAssignableFrom(thatParameterType, thisParameterType, context)) {
            return false;
          }
        }

        // Contravariant in the keyword parameter types
        if (getNumNonResidualParameters() != getNumPositionalOnlyParameters()) {
          for (int i = getNumPositionalOnlyParameters(); i < getNumNonResidualParameters(); i++) {
            String name = getParameterNames().get(i);
            StarlarkType thisParameterType = getParameterType(i);
            int thatParameterIndex = that.getKeywordParameterIndex(name);
            @Nullable
            StarlarkType thatParameterType =
                thatParameterIndex >= 0
                    ? that.getParameterType(thatParameterIndex)
                    : that.getKwargsType();
            if (!nullTolerantAssignableFrom(thatParameterType, thisParameterType, context)) {
              return false;
            }
          }
        }

        // Contravariant in varargs and kwargs.
        if (this.getVarargsType() != null
            && !nullTolerantAssignableFrom(that.getVarargsType(), this.getVarargsType(), context)) {
          return false;
        }
        if (this.getKwargsType() != null
            && !nullTolerantAssignableFrom(that.getKwargsType(), this.getKwargsType(), context)) {
          return false;
        }

        // `that` cannot have mandatory parameters that `this` is not guaranteed to supply.
        for (int i = 0; i < that.getNumNonResidualParameters(); i++) {
          if (!that.isMandatory(i)) {
            continue;
          }
          if (i < that.getNumPositionalParameters()) {
            // The mandatory parameter can be satisfied as a positional.
            if (i < getNumPositionalOnlyParameters() && isMandatory(i)) {
              // ... and `this` is guaranteed to supply a positional.
              continue;
            }
          }
          if (i >= that.getNumPositionalOnlyParameters()) {
            // The mandatory parameter can be satisfied as a keyword.
            String name = that.getParameterNames().get(i);
            int thisParameterIndex = getKeywordParameterIndex(name);
            if (thisParameterIndex >= 0 && isMandatory(thisParameterIndex)) {
              // ... and `this` is guaranteed to supply a keyword.
              continue;
            }
          }
          // The mandatory parameter cannot be satisfied.
          return false;
        }

        // All checks passed.
        return true;
      }
      return false;
    }

    private static boolean nullTolerantAssignableFrom(
        @Nullable StarlarkType x, StarlarkType y, TypeContext context) {
      if (x != null) {
        return StarlarkType.assignableFrom(x, y, context);
      } else {
        return false;
      }
    }

    protected int getKeywordParameterIndex(String name) {
      for (int i = getNumPositionalOnlyParameters(); i < getNumNonResidualParameters(); i++) {
        if (getParameterNames().get(i).equals(name)) {
          return i;
        }
      }
      return -1;
    }

    /** Returns a complete string representation of the type */
    public String toSignatureString() {
      ImmutableList.Builder<String> params = ImmutableList.builder();

      // positional parameters
      int i = 0;
      for (; i < getNumPositionalOnlyParameters(); i++) {
        StarlarkType type = getParameterType(i);
        if (isMandatory(i)) {
          params.add(type.typeRepr());
        } else {
          params.add("[" + type.typeRepr() + "]");
        }
      }

      if (i > 0) { // if there were positional-only parameters, we need to separate them
        params.add("/");
      }

      for (; i < getNumPositionalParameters(); i++) {
        String name = getParameterNames().get(i);
        StarlarkType type = getParameterType(i);
        if (isMandatory(i)) {
          params.add(name + ": " + type.typeRepr());
        } else {
          params.add(name + ": [" + type.typeRepr() + "]");
        }
      }

      if (getVarargsType() != null) {
        params.add("*args: " + getVarargsType().typeRepr());
      } else if (i < getNumNonResidualParameters()) { // if there are going to be kwonly params
        params.add("*");
      }

      // keyword parameters
      for (; i < getNumNonResidualParameters(); i++) {
        String name = getParameterNames().get(i);
        String type = getParameterType(i).typeRepr();
        if (isMandatory(i)) {
          params.add(name + ": " + type);
        } else {
          params.add(name + ": [" + type + "]");
        }
      }

      if (getKwargsType() != null) {
        params.add("**kwargs: " + getKwargsType().typeRepr());
      }

      ImmutableList<String> paramList = params.build();
      return "(" + String.join(", ", paramList) + ") -> " + getReturnType().typeRepr();
    }

    public abstract CallableType withReturnType(StarlarkType returnType);
  }

  // About 0.1% memory regression may be removed by specializing GeneralCallableType for function
  // without positional-only parameter and by retrieving parameter names from StarlarkFunction
  @AutoValue
  abstract static class GeneralCallableType extends CallableType {
    /**
     * Returns the list of non-residual parameter types, or null if all non-residual parameter types
     * are {@link #ANY}.
     */
    @Nullable
    abstract ImmutableList<StarlarkType> getParameterTypesIfNonAny();

    abstract MandatoryParamIndices getMandatoryParamIndices();

    @Override
    public int getNumNonResidualParameters() {
      return getParameterNames().size();
    }

    @Override
    public StarlarkType getParameterType(int i) {
      checkElementIndex(i, getNumNonResidualParameters());
      ImmutableList<StarlarkType> types = getParameterTypesIfNonAny();
      return types != null ? types.get(i) : ANY;
    }

    @Override
    public final String typeRepr() {
      // We cannot represent a general callable type as a `Callable[...]` expression, so follow
      // mypy's example and format it as the signature string (with angle brackets to make it
      // composable).
      return String.format("<def %s>", toSignatureString());
    }

    @Override
    public int getNumMandatoryParameters() {
      return getMandatoryParamIndices().getNumMandatoryParameters();
    }

    @Override
    public boolean isMandatory(int i) {
      checkElementIndex(i, getNumNonResidualParameters());
      return getMandatoryParamIndices().isMandatory(i);
    }

    @Override
    public GeneralCallableType withReturnType(StarlarkType returnType) {
      if (returnType.equals(getReturnType())) {
        return this;
      }
      return generalCallable(
          getParameterNames(),
          getParameterTypesIfNonAny(),
          getNumPositionalOnlyParameters(),
          getNumPositionalParameters(),
          getMandatoryParamIndices(),
          getVarargsType(),
          getKwargsType(),
          returnType);
    }
  }

  /**
   * A callable type which is assignable to and from any other callable type; represents a function
   * with an unspecified signature.
   */
  public static final class AnyCallableType extends CallableType {
    // Singleton.
    private AnyCallableType() {}

    @Override
    public String typeRepr() {
      return "Callable";
    }

    @Override
    public ImmutableList<String> getParameterNames() {
      return ImmutableList.of();
    }

    @Override
    public int getNumNonResidualParameters() {
      return 0;
    }

    @Override
    public StarlarkType getParameterType(int i) {
      throw new IndexOutOfBoundsException(i);
    }

    @Override
    public int getNumPositionalOnlyParameters() {
      return 0;
    }

    @Override
    public int getNumPositionalParameters() {
      return 0;
    }

    @Override
    public int getNumMandatoryParameters() {
      return 0;
    }

    @Override
    public boolean isMandatory(int i) {
      throw new IndexOutOfBoundsException(i);
    }

    @Nullable
    @Override
    public StarlarkType getVarargsType() {
      return Types.ANY;
    }

    @Nullable
    @Override
    public StarlarkType getKwargsType() {
      return Types.ANY;
    }

    @Override
    public StarlarkType getReturnType() {
      return Types.ANY;
    }

    @Override
    public int hashCode() {
      return AnyCallableType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof AnyCallableType;
    }

    @Override
    public CallableType withReturnType(StarlarkType returnType) {
      return simpleCallable(ImmutableList.of(), true, returnType);
    }
  }

  /**
   * A callable type all of whose parameters are positional-only and mandatory; or one having no
   * ordinary parameters, but accepting arbitrary arguments via varargs and kwargs. The type
   * produced by a non-nullary application of the {@code Callable} type constructor.
   */
  @AutoValue
  abstract static class SimpleCallableType extends CallableType {
    abstract ImmutableList<StarlarkType> getParameterTypes();

    @Override
    public int getNumNonResidualParameters() {
      return getParameterTypes().size();
    }

    @Override
    public StarlarkType getParameterType(int i) {
      return getParameterTypes().get(i);
    }

    @Override
    public final String typeRepr() {
      StringBuilder sb = new StringBuilder("Callable[");
      if (getParameterTypes().isEmpty() && hasVarargsAndKwargs()) {
        sb.append("..., ");
      } else {
        sb.append("[");
        sb.append(getParameterTypes().stream().map(StarlarkType::typeRepr).collect(joining(", ")));
        sb.append("], ");
      }
      sb.append(getReturnType().typeRepr()).append("]");
      return sb.toString();
    }

    @Override
    public ImmutableList<String> getParameterNames() {
      ImmutableList.Builder<String> names =
          ImmutableList.builderWithExpectedSize(getParameterTypes().size());
      for (int i = 1; i <= getParameterTypes().size(); i++) {
        names.add("_" + i);
      }
      return names.build();
    }

    @Override
    public int getNumPositionalOnlyParameters() {
      return getParameterTypes().size();
    }

    @Override
    public int getNumPositionalParameters() {
      return getParameterTypes().size();
    }

    @Override
    public int getNumMandatoryParameters() {
      return getParameterTypes().size();
    }

    @Override
    public boolean isMandatory(int i) {
      checkElementIndex(i, getNumNonResidualParameters());
      return true;
    }

    public abstract boolean hasVarargsAndKwargs();

    @Nullable
    @Override
    public StarlarkType getVarargsType() {
      return hasVarargsAndKwargs() ? Types.ANY : null;
    }

    @Nullable
    @Override
    public StarlarkType getKwargsType() {
      return hasVarargsAndKwargs() ? Types.ANY : null;
    }

    @Override
    public CallableType withReturnType(StarlarkType returnType) {
      return simpleCallable(getParameterTypes(), hasVarargsAndKwargs(), returnType);
    }
  }

  /**
   * Constructs a union type.
   *
   * <p>If the types set contains another Union type it's flattened. Duplicates are removed.
   * Occurrences of Never are removed.
   *
   * <p>If types set contains Object type it's simplified to Object type. If the set contains a
   * single element, it is returned instead of constructing a union. And if the set is empty, Never
   * is returned.
   */
  public static StarlarkType union(StarlarkType... types) {
    return union(ImmutableList.copyOf(types));
  }

  /** Constructs a union type. */
  public static StarlarkType union(Collection<StarlarkType> types) {
    if (types.size() == 1) {
      // Optimize the common case.
      return types.iterator().next();
    }
    ArrayList<StarlarkType> flattenedSubtypeList = new ArrayList<>(types.size());
    for (StarlarkType type : types) {
      if (type.equals(Types.OBJECT)) {
        return Types.OBJECT;
      } else if (type instanceof UnionType union) {
        // Unions are flattened
        flattenedSubtypeList.addAll(union.getTypes());
      } else if (!type.equals(Types.NEVER)) {
        flattenedSubtypeList.add(type);
      }
    }
    flattenedSubtypeList.sort(UNION_ELEMENT_COMPARATOR);
    ImmutableSet<StarlarkType> subtypes = ImmutableSet.copyOf(flattenedSubtypeList);
    if (subtypes.size() == 1) {
      return subtypes.iterator().next();
    } else if (subtypes.isEmpty()) {
      return Types.NEVER;
    }
    return intern(new AutoValue_Types_UnionType(subtypes));
  }

  /** Returns the list of a union's types, or a singleton list if {@code type} is not a union. */
  public static ImmutableCollection<StarlarkType> unfoldUnion(StarlarkType type) {
    if (type instanceof Types.UnionType unionType) {
      return unionType.getTypes();
    }
    return ImmutableList.of(type);
  }

  /**
   * Union type
   *
   * <p>Unions must contain at least two types, none of which may be Never or Object. See {@link
   * Types#union}.
   */
  @AutoValue
  public abstract static class UnionType extends StarlarkType {
    public abstract ImmutableSet<StarlarkType> getTypes();

    @Override
    public final String typeRepr() {
      return getTypes().stream().map(StarlarkType::typeRepr).collect(joining(" | "));
    }

    @Override
    public StarlarkType toLvalue() {
      return union(getTypes().stream().map(StarlarkType::toLvalue).collect(toImmutableSet()));
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      return getTypes().stream().allMatch(type -> StarlarkType.comparable(type, that, context));
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      ArrayList<StarlarkType> resultTypes = new ArrayList<>(getTypes().size());
      for (StarlarkType type : getTypes()) {
        StarlarkType result = type.getField(name, context);
        if (result == null) {
          return null;
        }
        resultTypes.add(result);
      }
      return union(resultTypes);
    }

    @Override
    public boolean hasSetIndex() {
      return getTypes().stream().allMatch(StarlarkType::hasSetIndex);
    }

    @Override
    public boolean hasSetField() {
      return getTypes().stream().allMatch(StarlarkType::hasSetField);
    }
  }

  public static ListType list(StarlarkType elementType) {
    return intern(new AutoValue_Types_ListType(elementType));
  }

  /**
   * Constructs a list rvalue type. Only for literals and anonymous temporary values.
   *
   * <p>Like all rvalue types, this type MUST NOT be used as or in the type of any variable or
   * parameter; and it MUST NOT be inferred as or in a type parameter of a generic function.
   */
  public static ListRvalueType listRvalue(StarlarkType elementType) {
    return intern(new AutoValue_Types_ListRvalueType(elementType));
  }

  /** List type */
  public abstract static sealed class BaseListType extends AbstractSequenceType
      permits ListType, ListRvalueType {
    @Override
    public final String typeRepr() {
      return "list[" + getElementType().typeRepr() + "]";
    }

    @Override
    public ListType toLvalue() {
      return list(getElementType().toLvalue());
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PLUS ->
            that instanceof BaseListType thatList
                ? listRvalue(union(getElementType(), thatList.getElementType()))
                : null;
        case STAR -> that.equals(Types.INT) ? this.toRvalue() : null;
        default -> super.inferBinaryOperator(operator, that, thisLeft, context);
      };
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      return context.getListFieldType(name);
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      if (that.equals(Types.ANY)) {
        return true;
      } else if (that instanceof BaseListType thatList) {
        return comparable(getElementType(), thatList.getElementType(), context);
      }
      return false;
    }

    @Override
    public boolean hasSetIndex() {
      return true;
    }
  }

  /**
   * The type of a new, unaliased list value; for example, a list literal or the result of a binary
   * operator which has not yet been assigned.
   */
  @AutoValue
  public abstract static non-sealed class ListRvalueType extends BaseListType {
    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(list(getElementType()));
    }

    @Override
    public ListRvalueType toRvalue() {
      return this;
    }

    @Override
    protected boolean isRvalueAssignableTo(AbstractIterableType that, TypeContext context) {
      // Covariant in element type. Assignable only to types having a constructor which is a
      // constructor of one of this type's supertypes (in particular: not assignable to dicts,
      // sets, or application-defined types).
      // TODO: #27370 - when we have type deconstruction, replace `instanceof` checks below with
      // deconstruction of getSupertypes().
      return (that instanceof BaseListType
              || that instanceof SequenceType
              || that instanceof CollectionType
              || that instanceof IterableType)
          && StarlarkType.assignableFrom(that.getElementType(), this.getElementType(), context);
    }
  }

  /**
   * The type of a potentially aliased list value; for example, the value of a variable, or nested
   * in a variable's compound value.
   */
  @AutoValue
  public abstract static non-sealed class ListType extends BaseListType {
    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(sequence(getElementType()));
    }

    @Override
    public ListRvalueType toRvalue() {
      return listRvalue(getElementType());
    }
  }

  public static DictType dict(StarlarkType keyType, StarlarkType valueType) {
    return intern(new AutoValue_Types_DictType(keyType, valueType));
  }

  /**
   * Constructs a dict rvalue type. Only for literals and anonymous temporary values.
   *
   * <p>Like all rvalue types, this type MUST NOT be used as or in the type of any variable or
   * parameter; and it MUST NOT be inferred as or in a type parameter of a generic function.
   */
  public static DictRvalueType dictRvalue(StarlarkType keyType, StarlarkType valueType) {
    return intern(new AutoValue_Types_DictRvalueType(keyType, valueType));
  }

  /** Dict type */
  public abstract static sealed class BaseDictType extends AbstractMappingType
      permits DictType, DictRvalueType {
    @Override
    public abstract StarlarkType getKeyType();

    @Override
    public abstract StarlarkType getValueType();

    @Override
    public final String typeRepr() {
      return "dict[" + getKeyType().typeRepr() + ", " + getValueType().typeRepr() + "]";
    }

    @Override
    public DictType toLvalue() {
      return dict(getKeyType().toLvalue(), getValueType().toLvalue());
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      return context.getDictFieldType(name);
    }

    @Override
    public boolean hasSetIndex() {
      return true;
    }
  }

  /**
   * The type of a new, unaliased dict value; for example, a dict literal or the result of a binary
   * operator which has not yet been assigned.
   */
  @AutoValue
  public abstract static non-sealed class DictRvalueType extends BaseDictType {
    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(dict(getKeyType(), getValueType()));
    }

    @Override
    public DictRvalueType toRvalue() {
      return this;
    }

    @Override
    protected boolean isMappingRvalueAssignableTo(AbstractMappingType that, TypeContext context) {
      // Covariant in both key and value types. This differs from Mapping, which is covariant only
      // in the value type, because we need to be able to assign e.g. an empty dict having Never key
      // type. Mapping avoids covariance in keys in order to catch type errors at lookups, but
      // that's not a concern for rvalue dicts since this method is only checked upon promotion to
      // lvalues, not at indexing expressions.
      // Assignable only to types having a constructor which is a constructor of one of this type's
      // supertypes (in particular: not assignable to sequences, sets, or application-defined
      // types).
      // TODO: #27370 - when we have type deconstruction, replace `instanceof` checks below with
      // deconstruction of getSupertypes().
      return (that instanceof BaseDictType || that instanceof MappingType)
          && StarlarkType.assignableFrom(that.getKeyType(), getKeyType(), context)
          && StarlarkType.assignableFrom(that.getValueType(), getValueType(), context);
    }
  }

  /**
   * The type of a potentially aliased dict value; for example, the value of a variable, or nested
   * in a variable's compound value.
   */
  @AutoValue
  public abstract static non-sealed class DictType extends BaseDictType {
    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(mapping(getKeyType(), getValueType()));
    }

    @Override
    public DictRvalueType toRvalue() {
      return dictRvalue(getKeyType(), getValueType());
    }
  }

  public static SetType set(StarlarkType elementType) {
    return intern(new AutoValue_Types_SetType(elementType));
  }

  /** Set type */
  // TODO: #27370 - add Rvalue version (same as for ListType and DictType) and have the {@code
  // set()} built-in function return an rvalue. To be useful, this would first require generics
  // support for StarlarkMethod.
  @AutoValue
  public abstract static class SetType extends AbstractCollectionType {
    @Override
    public abstract StarlarkType getElementType();

    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(collection(getElementType()));
    }

    @Override
    public final String typeRepr() {
      return "set[" + getElementType().typeRepr() + "]";
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      return context.getSetFieldType(name);
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case AMPERSAND, MINUS ->
            // TODO: #27370 - we may want to tighten the type of a set intersection, but it's
            // non-trivial.
            that instanceof SetType ? this : null;
        case CARET, PIPE ->
            that instanceof SetType thatSet
                ? set(union(getElementType(), thatSet.getElementType()))
                : null;
        default -> super.inferBinaryOperator(operator, that, thisLeft, context);
      };
    }

    @Override
    public SetType toLvalue() {
      return set(getElementType().toLvalue());
    }
  }

  public static FixedLengthTupleType tuple(ImmutableList<StarlarkType> elementTypes) {
    return intern(new AutoValue_Types_FixedLengthTupleType(elementTypes));
  }

  public static FixedLengthTupleType tuple(StarlarkType first, StarlarkType... rest) {
    return tuple(ImmutableList.<StarlarkType>builder().add(first).add(rest).build());
  }

  public static HomogeneousTupleType homogeneousTuple(StarlarkType elementType) {
    return intern(new AutoValue_Types_HomogeneousTupleType(elementType));
  }

  /** Tuple type. */
  public abstract static sealed class TupleType extends AbstractSequenceType
      permits FixedLengthTupleType, HomogeneousTupleType {
    /** Returns the type of this tuple concatenated with another. */
    abstract TupleType concatenate(TupleType rhs);

    /** Returns the type of this tuple repeated. */
    abstract TupleType repeat(int times);

    /** Returns the homogeneous version of this tuple type. */
    public abstract HomogeneousTupleType toHomogeneous();

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PLUS -> that instanceof TupleType rhsTuple ? concatenate(rhsTuple) : null;
        // Special case handled by TypeChecker.inferTupleRepetition.
        case STAR -> null;
        default -> super.inferBinaryOperator(operator, that, thisLeft, context);
      };
    }
  }

  /** Tuple type of a fixed length. */
  @AutoValue
  public abstract static non-sealed class FixedLengthTupleType extends TupleType {
    public abstract ImmutableList<StarlarkType> getElementTypes();

    @Override
    public StarlarkType getElementType() {
      return union(getElementTypes());
    }

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (!(t instanceof FixedLengthTupleType that)) {
        return false;
      }
      // Covariant in each element type; the number of elements must match exactly.
      if (this.getElementTypes().size() != that.getElementTypes().size()) {
        return false;
      }
      for (int i = 0; i < this.getElementTypes().size(); i++) {
        if (!StarlarkType.assignableFrom(
            this.getElementTypes().get(i), that.getElementTypes().get(i), context)) {
          return false;
        }
      }
      return true;
    }

    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(toHomogeneous());
    }

    @Override
    public final String typeRepr() {
      return String.format(
          "tuple[%s]",
          getElementTypes().isEmpty()
              ? "()"
              : getElementTypes().stream().map(StarlarkType::typeRepr).collect(joining(", ")));
    }

    @Override
    TupleType concatenate(TupleType rhs) {
      if (rhs instanceof FixedLengthTupleType rhsFixedLength) {
        return tuple(
            ImmutableList.<StarlarkType>builder()
                .addAll(getElementTypes())
                .addAll(rhsFixedLength.getElementTypes())
                .build());
      } else {
        return toHomogeneous().concatenate(rhs);
      }
    }

    @Override
    FixedLengthTupleType repeat(int times) {
      ImmutableList.Builder<StarlarkType> builder = ImmutableList.builder();
      for (int i = 0; i < times; i++) {
        builder.addAll(getElementTypes());
      }
      return tuple(builder.build());
    }

    @Override
    public HomogeneousTupleType toHomogeneous() {
      return homogeneousTuple(union(getElementTypes()));
    }

    @Override
    public StarlarkType inferIndex(int key, TypeContext context) throws IndexException {
      if (key < 0) {
        key += getElementTypes().size();
      }
      if (0 <= key && key < getElementTypes().size()) {
        return getElementTypes().get(key);
      }
      throw new IndexException.ForSequenceOrString();
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      if (that.equals(Types.ANY)) {
        return true;
      } else if (that instanceof FixedLengthTupleType thatTuple) {
        int commonLength = Math.min(getElementTypes().size(), thatTuple.getElementTypes().size());
        for (int i = 0; i < commonLength; i++) {
          if (!comparable(getElementTypes().get(i), thatTuple.getElementTypes().get(i), context)) {
            return false;
          }
        }
        return true;
      }
      // Comparison with HomogeneousTupleType defers to HomogeneousTupleType.
      return false;
    }

    @Override
    public FixedLengthTupleType toLvalue() {
      return tuple(
          getElementTypes().stream().map(StarlarkType::toLvalue).collect(toImmutableList()));
    }
  }

  /** Tuple type of an indeterminate length. */
  @AutoValue
  public abstract static non-sealed class HomogeneousTupleType extends TupleType {
    @Override
    public abstract StarlarkType getElementType();

    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(sequence(getElementType()));
    }

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (!(t instanceof HomogeneousTupleType that)) {
        return false;
      }
      // Covariant in element type.
      return StarlarkType.assignableFrom(this.getElementType(), that.getElementType(), context);
    }

    @Override
    public final String typeRepr() {
      return "tuple[" + getElementType().typeRepr() + ", ...]";
    }

    @Override
    HomogeneousTupleType concatenate(TupleType rhs) {
      return rhs instanceof HomogeneousTupleType rhsHomogeneous
          ? homogeneousTuple(union(getElementType(), rhsHomogeneous.getElementType()))
          : concatenate(rhs.toHomogeneous());
    }

    @Override
    TupleType repeat(int times) {
      return times > 0 ? this : Types.EMPTY_TUPLE;
    }

    @Override
    public HomogeneousTupleType toHomogeneous() {
      return this;
    }

    @Override
    protected boolean isComparable(StarlarkType that, TypeContext context) {
      if (that.equals(Types.ANY)) {
        return true;
      } else if (that instanceof TupleType thatTuple) {
        return comparable(getElementType(), thatTuple.toHomogeneous().getElementType(), context);
      }
      return false;
    }

    @Override
    public HomogeneousTupleType toLvalue() {
      return homogeneousTuple(getElementType().toLvalue());
    }
  }

  /** Iterable type */
  public static IterableType iterable(StarlarkType elementType) {
    return intern(new AutoValue_Types_IterableType(elementType));
  }

  /** Returns true if {@code type} may be used as an iterable. */
  public static boolean isIterable(StarlarkType type, TypeContext context) {
    return StarlarkType.assignableFrom(ITERABLE_OF_ANY, type, context);
  }

  /**
   * Abstract iterable type implementing common functionality. Exists to be subclassed.
   *
   * <p>{@code AbstractCollectionType}'s default {@link #assignableFromHook} always returns false if
   * {@code t} is not an rvalue-subtype of this and not of the same Java class as this. Therefore,
   * subclasses having multiple Java classes corresponding to the same Starlark type family may need
   * to override {@link #assignableFromHook}.
   */
  public abstract static class AbstractIterableType extends StarlarkType {
    public abstract StarlarkType getElementType();

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractIterableType that) {
        if (that.isRvalueAssignableTo(this, context)) {
          return true;
        }
        // Assume 1-1 correspondence between Java subclass and Starlark type family.
        if (this.getClass().equals(t.getClass())) {
          // Invariant in element type because `that` might be mutable.
          return StarlarkType.consistentEquals(
              this.getElementType(), that.getElementType(), context);
        }
      }
      return false;
    }

    /**
     * Returns true if {@code this} is an rvalue type and is assignable to {@code that}.
     *
     * <p>Must be overridden by rvalue types.
     *
     * <p>Intended to be invoked by {@link #assignableFromHook} implementations.
     */
    // TODO: #27370 - Consider elevating to StarlarkType level if useful for non-collection types.
    protected boolean isRvalueAssignableTo(AbstractIterableType that, TypeContext context) {
      return false;
    }
  }

  /** Iterable type. */
  // We need IterableType to be a separate class from AbstractIterableType for 2 reasons.
  // First, IterableType is an immutable view (and so can be covariant in element type), while
  // AbstractIterableType has mutable subtypes (which are invariant in element type).
  // Second, an @AutoValue class may not extend another - so we cannot have SequenceType or SetType
  // be subclasses of IterableType (they are subclasses of AbstractIterableType instead).
  @AutoValue
  public abstract static class IterableType extends AbstractIterableType {
    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractIterableType that) {
        if (that.isRvalueAssignableTo(this, context)) {
          return true;
        }
        // Covariant in element type when assigning from an Iterable (which is immutable)
        return that instanceof IterableType
            && StarlarkType.assignableFrom(this.getElementType(), that.getElementType(), context);
      }
      return false;
    }

    @Override
    public final String typeRepr() {
      return "Iterable[" + getElementType().typeRepr() + "]";
    }

    @Override
    public IterableType toLvalue() {
      return iterable(getElementType().toLvalue());
    }
  }

  /** Collection type */
  public static CollectionType collection(StarlarkType elementType) {
    return intern(new AutoValue_Types_CollectionType(elementType));
  }

  /** Returns true if {@code type} may be used as a collection. */
  public static boolean isCollection(StarlarkType type, TypeContext context) {
    return StarlarkType.assignableFrom(COLLECTION_OF_ANY, type, context);
  }

  /**
   * Abstract collection type implementing common functionality. Exists to be subclassed.
   *
   * <p>{@code AbstractCollectionType}'s default {@link #assignableFromHook} always returns false if
   * {@code t} is not an rvalue-subtype of this and not of the same Java class as this. Therefore,
   * subclasses having multiple Java classes corresponding to the same Starlark type family may need
   * to override {@link #assignableFromHook}.
   */
  public abstract static class AbstractCollectionType extends AbstractIterableType {
    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        // `in` and `not in` are always valid for collections on the RHS.
        case IN, NOT_IN -> thisLeft ? null : BOOL;
        default -> null;
      };
    }
  }

  /** Collection type. */
  // We need CollectionType to be a separate class from AbstractCollectionType for 2 reasons.
  // First, CollectionType is an immutable view of a collection (and so can be covariant in element
  // type), while AbstractCollectionType has mutable subtypes (which are invariant in element type).
  // Second, an @AutoValue class may not extend another - so we cannot have SequenceType or SetType
  // be subclasses of CollectionType (they are subclasses of AbstractCollectionType instead).
  @AutoValue
  public abstract static class CollectionType extends AbstractCollectionType {
    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(iterable(getElementType()));
    }

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractCollectionType that) {
        if (that.isRvalueAssignableTo(this, context)) {
          return true;
        }
        // Covariant in element type when assigning from a Collection (which is immutable)
        return that instanceof CollectionType
            && StarlarkType.assignableFrom(this.getElementType(), that.getElementType(), context);
      }
      return false;
    }

    @Override
    public final String typeRepr() {
      return "Collection[" + getElementType().typeRepr() + "]";
    }

    @Override
    public CollectionType toLvalue() {
      return collection(getElementType().toLvalue());
    }
  }

  /** Sequence type */
  public static SequenceType sequence(StarlarkType elementType) {
    return intern(new AutoValue_Types_SequenceType(elementType));
  }

  /** Abstract sequence type for common sequence functionality. Exists to be subclassed. */
  public abstract static class AbstractSequenceType extends AbstractCollectionType {
    @Override
    public abstract StarlarkType getElementType();

    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(collection(getElementType()));
    }

    @Override
    public StarlarkType inferIndex(StarlarkType keyType, TypeContext context)
        throws IndexException {
      if (StarlarkType.assignableFrom(INT, keyType, context)) {
        return getElementType();
      }
      throw new IndexException.ForSequenceOrString();
    }
  }

  /** Sequence type. */
  // We need SequenceType to be a separate class from AbstractSequenceType for 2 reasons.
  // First, SequenceType is an immutable view of a sequence (and so can be covariant in element
  // type), while AbstractSequenceType has mutable subtypes (which are invariant in element type).
  // Second, an @AutoValue class may not extend another - so we cannot have ListType or TupleType
  // be subclasses of SequenceType (they are subclasses of AbstractSequenceType instead).
  @AutoValue
  public abstract static class SequenceType extends AbstractSequenceType {
    @Override
    public abstract StarlarkType getElementType();

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractSequenceType that) {
        if (that.isRvalueAssignableTo(this, context)) {
          return true;
        }
        // Covariant in element type when assigning from a Sequence (which is immutable)
        return that instanceof SequenceType
            && StarlarkType.assignableFrom(this.getElementType(), that.getElementType(), context);
      }
      return false;
    }

    @Override
    public final String typeRepr() {
      return "Sequence[" + getElementType().typeRepr() + "]";
    }

    @Override
    public SequenceType toLvalue() {
      return sequence(getElementType().toLvalue());
    }

    @Override
    protected boolean isRvalueAssignableTo(AbstractIterableType t, TypeContext context) {
      return false;
    }
  }

  /** Mapping type */
  public static MappingType mapping(StarlarkType keyType, StarlarkType valueType) {
    return intern(new AutoValue_Types_MappingType(keyType, valueType));
  }

  /**
   * Abstract mapping type for common map functionality. Exists to be subclassed.
   *
   * <p>{@code AbstractMappingType}'s default {@link #assignableFromHook} always returns false if
   * {@code t} and this are not of the same Java class. Therefore, subclasses having multiple Java
   * classes corresponding to the same Starlark type family may need to override {@link
   * #assignableFromHook}.
   */
  public abstract static class AbstractMappingType extends AbstractCollectionType {
    public abstract StarlarkType getKeyType();

    public abstract StarlarkType getValueType();

    @Override
    public List<StarlarkType> getSupertypes(TypeContext context) {
      return ImmutableList.of(collection(getKeyType()));
    }

    @Override
    public StarlarkType getElementType() {
      return getKeyType();
    }

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractMappingType that) {
        if (that.isMappingRvalueAssignableTo(this, context)) {
          return true;
        }
        // Assume 1-1 correspondence between Java subclass and Starlark type family.
        if (this.getClass().equals(t.getClass())) {
          // Invariant in both key and value types because `that` might be mutable.
          return StarlarkType.consistentEquals(this.getKeyType(), that.getKeyType(), context)
              && StarlarkType.consistentEquals(this.getValueType(), that.getValueType(), context);
        }
      }
      return false;
    }

    @Override
    protected boolean isRvalueAssignableTo(AbstractIterableType t, TypeContext context) {
      return t instanceof AbstractMappingType that
          && this.isMappingRvalueAssignableTo(that, context);
    }

    /**
     * Returns true if {@code this} is an rvalue type and is assignable to {@code that}.
     *
     * <p>Must be overridden by rvalue types.
     *
     * <p>Intended to be invoked by {@link #assignableFromHook} implementations.
     */
    protected boolean isMappingRvalueAssignableTo(AbstractMappingType that, TypeContext context) {
      return false;
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType rhs, boolean thisLeft, TypeContext context) {
      return switch (operator) {
        case PIPE ->
            // TODO: #27370 - mypy supports dict | dict, but doesn't support the | operator for
            // non-dict mappings. Should we have the same restriction? (Note that such a restriction
            // would break some uses of Bazel's native.existing_rules()).
            // TODO: #27370 - do we need to handle Neve for the key or value type?
            rhs instanceof AbstractMappingType rhsMapping
                ? dictRvalue(
                    union(getKeyType(), rhsMapping.getKeyType()),
                    union(getValueType(), rhsMapping.getValueType()))
                : null;
        default -> super.inferBinaryOperator(operator, rhs, thisLeft, context);
      };
    }

    @Override
    public StarlarkType inferIndex(StarlarkType indexExprKeyType, TypeContext context)
        throws IndexException {
      if (StarlarkType.assignableFrom(getKeyType(), indexExprKeyType, context)) {
        return getValueType();
      }
      throw new IndexException(getKeyType());
    }
  }

  /** Mapping type. */
  // We need MappingType to be a separate class from AbstractMappingType for 2 reasons.
  // First, MappingType is an immutable view of a mapping (and so can be covariant in value type),
  // while AbstractMappingType has mutable subtypes (which are invariant in value type).
  // Second, an @AutoValue class may not extend another - so we cannot have DictType be a subclass
  // of MappingType (it is a subclass of AbstractMappingType instead).
  @AutoValue
  public abstract static class MappingType extends AbstractMappingType {
    @Override
    public abstract StarlarkType getKeyType();

    @Override
    public abstract StarlarkType getValueType();

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof AbstractMappingType that) {
        if (that.isMappingRvalueAssignableTo(this, context)) {
          return true;
        }
        // Invariant in key type, covariant in value type when assigning from a Mapping (which is
        // immutable).
        // TODO: #27370 - Should Mapping assignment be covariant in key type as well?
        return that instanceof MappingType
            && StarlarkType.consistentEquals(this.getKeyType(), that.getKeyType(), context)
            && StarlarkType.assignableFrom(this.getValueType(), that.getValueType(), context);
      }
      return false;
    }

    @Override
    public final String typeRepr() {
      return "Mapping[" + getKeyType().typeRepr() + ", " + getValueType().typeRepr() + "]";
    }

    @Override
    public MappingType toLvalue() {
      return mapping(getKeyType().toLvalue(), getValueType().toLvalue());
    }
  }

  private static ImmutableMap<String, StarlarkType> sortFieldsByName(
      Map<String, StarlarkType> fields) {
    if (fields.size() <= 1 || isSortedByKey(fields)) {
      return ImmutableMap.copyOf(fields);
    }
    ArrayList<Map.Entry<String, StarlarkType>> entries = new ArrayList<>(fields.entrySet());
    entries.sort(Map.Entry.comparingByKey());
    return ImmutableMap.copyOf(entries);
  }

  private static boolean isSortedByKey(Map<String, StarlarkType> fields) {
    String prev = null;
    for (String key : fields.keySet()) {
      if (prev != null && prev.compareTo(key) > 0) {
        return false;
      }
      prev = key;
    }
    return true;
  }

  /** Immutable partial struct type */
  public static StructType partialStruct(Map<String, StarlarkType> fields) {
    return intern(new AutoValue_Types_StructType(sortFieldsByName(fields), /* partial= */ true));
  }

  /** Immutable total struct type */
  public static StructType struct(Map<String, StarlarkType> fields) {
    return intern(new AutoValue_Types_StructType(sortFieldsByName(fields), /* partial= */ false));
  }

  /**
   * Immutable struct type.
   *
   * <p>This is intended to be either the type or a supertype for values implementing {@link
   * net.starlark.java.eval.Structure} - for example, Bazel's structs and providers.
   *
   * <p>Morally non-struct types shouldn't add a {@link StructType} to their supertypes just because
   * they happen to have fields. For example, a {@code list} has {@code append} and {@code extend}
   * methods, but it is *not* a subtype of {@code struct[{"append": ..., "extend": ...}]}.
   *
   * <p>Structs come in two flavors: total and partial. A total struct supports access only to
   * explicitly specified fields with specified types. A partial struct, in addition, admits access
   * to any unspecified field; the type of such an unspecified field's value is presumed to be
   * {@link #ANY}.
   *
   * <p>Since struct types don't support mutation, their assignability follows structural subtyping.
   * Any explicitly-specified field named F in LHS of an assignment must be present in RHS (whether
   * explicitly or as an unspecified field of a partial struct), and the type of F in LHS must be
   * assignable from the type of F in RHS. Unspecified fields in a partial-struct LHS are ignored by
   * assignability checks.
   *
   * <p>Thus, {@code struct[{"a": int, "b": str}]} can be assigned to {@code struct[{"a": int}]} and
   * to {@code struct[{"a": int}, ...]} - but *not* to {@code struct[{"a": str, "c": bool}]} or
   * {@code struct[{"a": str, "c": bool}, ...]}.
   *
   * <p>In particular, these rules imply that {@code struct[{}]} ({@link #EMPTY_STRUCT}) can be
   * assigned *from* any struct type, and {@code struct} (a.k.a. {@code struct[{}, ...]}; {@link
   * #ANY_STRUCT} in Java) can be assigned *to or from* any struct type.
   */
  @AutoValue
  public abstract static class StructType extends StarlarkType {
    /** Returns the names and types of the mandatory fields of this struct type. */
    // TODO: #27370 - should we add optional fields? (Maybe useful for Bazel's providers.)
    // TODO: #27370 - should we add mutable fields / hasSetField()? If we do, such fields would need
    // to be treated as invariant for assignability.
    public abstract ImmutableMap<String, StarlarkType> getFields();

    /**
     * If true, then any field not specified in {@link #getFields} is assumed to potentially exist
     * and be of type {@link #ANY}.
     */
    public abstract boolean isPartial();

    @Override
    public boolean assignableFromHook(StarlarkType t, TypeContext context) {
      if (t instanceof StructType that) {
        // The set of explicitly-specified LHS field names must be a subset of RHS field names
        // (explicit or not), and LHS field types must be assignable from the corresponding RHS
        // field types.
        return this.getFields().entrySet().stream()
            .allMatch(
                entry1 -> {
                  String fieldName = entry1.getKey();
                  StarlarkType fieldType1 = entry1.getValue();
                  @Nullable StarlarkType fieldType2 = that.getField(fieldName);
                  return fieldType2 != null && assignableFrom(fieldType1, fieldType2, context);
                });
      }
      return false;
    }

    @Nullable
    @Override
    public StarlarkType getField(String name, TypeContext context) {
      return getField(name);
    }

    /**
     * Returns the type of the field with the given name, or null if there is no such field.
     *
     * <p>Unlike for {@link StarlarkType#getField}, this method doesn't take a {@link TypeContext}
     * because it's expected that the names and types of a struct's fields are fixed at type
     * construction time.
     */
    @Nullable
    public StarlarkType getField(String name) {
      @Nullable StarlarkType fieldType = getFields().get(name);
      if (fieldType != null) {
        return fieldType;
      }
      return isPartial() ? ANY : null;
    }

    @Override
    public final String typeRepr() {
      if (this.equals(ANY_STRUCT)) {
        return "struct";
      }
      StringBuilder buf = new StringBuilder();
      buf.append("struct[");
      TypeConstructor.Term.TypeDict.print(buf, getFields());
      if (isPartial()) {
        if (!getFields().isEmpty()) {
          buf.append(", ");
        }
        buf.append("...");
      }
      buf.append("]");
      return buf.toString();
    }

    @Override
    public StructType toLvalue() {
      ImmutableMap.Builder<String, StarlarkType> builder = ImmutableMap.builder();
      for (Map.Entry<String, StarlarkType> entry : getFields().entrySet()) {
        builder.put(entry.getKey(), entry.getValue().toLvalue());
      }
      return isPartial() ? partialStruct(builder.buildOrThrow()) : struct(builder.buildOrThrow());
    }
  }

  /**
   * The type of a reified type value. For example, {@code Type} is the type of the symbol
   * introduced by a type alias statement, and a supertype of builtin type constructor symbols like
   * {@code list} and {@code dict}.
   */
  private static final class TypeType extends StarlarkType {
    // Singleton.
    private TypeType() {}

    @Override
    public String typeRepr() {
      return "Type";
    }

    @Override
    public int hashCode() {
      return TypeType.class.hashCode();
    }

    @Override
    public boolean equals(Object obj) {
      return obj instanceof TypeType;
    }
  }

  public static TypeConstructor wrapType(String name, StarlarkType type) {
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> argsTuple) throws Failure {
        if (!argsTuple.isEmpty()) {
          throw new Failure(String.format("'%s' does not accept arguments", name));
        }
        return type;
      }
    };
  }

  public static TypeConstructor wrapType(String name, Supplier<StarlarkType> typeSupplier) {
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> argsTuple) throws Failure {
        if (!argsTuple.isEmpty()) {
          throw new TypeConstructor.Failure(String.format("'%s' does not accept arguments", name));
        }
        return typeSupplier.get();
      }
    };
  }

  /**
   * Returns a type constructor of the given arity and name that always evaluates to {@link #ANY}.
   *
   * <p>Used for the runtime value of a type alias statement when type tagging is disabled, so that
   * the alias can still be exported and loaded, and applied with its declared arity.
   */
  public static TypeConstructor alwaysAnyConstructor(String name, int arity) {
    checkArgument(arity >= 0, "arity must be non-negative, got %s", arity);
    return arity == 0 ? wrapType(name, ANY) : new TypeConstructor.Composite(name, arity, ANY);
  }

  static ImmutableList<StarlarkType> toStarlarkTypes(
      String name, ImmutableList<TypeConstructor.Term> args) throws TypeConstructor.Failure {
    for (TypeConstructor.Term arg : args) {
      if (!(arg instanceof StarlarkType)) {
        throw new TypeConstructor.Failure(
            String.format("in application to %s, got '%s', expected a type", name, arg));
      }
    }
    @SuppressWarnings("unchecked") // list is immutable and all elements verified above
    var result = (ImmutableList<StarlarkType>) (ImmutableList<?>) args;
    return result;
  }

  /**
   * Returns a new type constructor wrapping the given one-argument type factory.
   *
   * <p>The type constructor can be invoked with one argument, which is passed to the underlying
   * factory, or with zero arguments, in which case the factory is invoked with {@link #ANY}. (This
   * allows, for instance, {@code list} to be treated as syntactic sugar for {@code list[Any]}.)
   */
  public static TypeConstructor wrapTypeConstructor(
      String name, Function<StarlarkType, StarlarkType> factory) {
    final StarlarkType nullaryType = factory.apply(ANY);
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> args) throws Failure {
        var types = toStarlarkTypes(name, args);
        return switch (types.size()) {
          case 0 -> nullaryType;
          case 1 -> factory.apply(types.get(0));
          default -> {
            throw new TypeConstructor.Failure(
                String.format("%s[] accepts exactly 1 argument but got %d", name, types.size()));
          }
        };
      }
    };
  }

  /**
   * Returns a new type constructor wrapping the given two-argument type factory.
   *
   * <p>The type constructor can be invoked with two arguments, which are passed to the underlying
   * factory, or with zero arguments, in which case the factory is invoked with {@link #ANY} for
   * both arguments. (This allows, for instance, {@code dict} to be treated as syntactic sugar for
   * {@code dict[Any, Any]}.)
   */
  public static TypeConstructor wrapTypeConstructor(
      String name, BiFunction<StarlarkType, StarlarkType, StarlarkType> factory) {
    final StarlarkType nullaryType = factory.apply(ANY, ANY);
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> args) throws Failure {
        var types = toStarlarkTypes(name, args);
        return switch (types.size()) {
          case 0 -> nullaryType;
          case 2 -> factory.apply(types.get(0), types.get(1));
          default ->
              throw new TypeConstructor.Failure(
                  String.format("%s[] accepts exactly 2 arguments but got %d", name, types.size()));
        };
      }
    };
  }

  private static TypeConstructor wrapTupleConstructor() {
    // This is a function instead of a constant, so that the order of evaluation doesn't depend on
    // the position in the class.
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> args) throws Failure {
        if (args.isEmpty()) {
          // `tuple` is equivalent to `tuple[Any, ...]`
          return HOMOGENEOUS_TUPLE_OF_ANY;
        }
        for (int i = 0; i < args.size(); i++) {
          TypeConstructor.Term arg = args.get(i);
          if (arg.equals(TypeConstructor.Term.ELLIPSIS)) {
            if (i == 1 && args.size() == 2) {
              return homogeneousTuple((StarlarkType) args.getFirst());
            }
            throw new TypeConstructor.Failure(
                "in application to tuple, '...' can only appear as the second of exactly 2"
                    + " arguments, where the first argument is a type");
          } else if (arg.equals(TypeConstructor.Term.EMPTY_TUPLE)) {
            if (args.size() == 1) {
              return Types.EMPTY_TUPLE;
            }
            throw new TypeConstructor.Failure(
                "in application to tuple, '()' can only appear if it is the only argument");
          } else if (!(arg instanceof StarlarkType)) {
            throw new TypeConstructor.Failure(
                String.format("in application to tuple, got '%s', expected a type", arg));
          }
        }
        @SuppressWarnings("unchecked") // list is immutable and all elements verified above
        var result = (ImmutableList<StarlarkType>) (ImmutableList<?>) args;
        return tuple(result);
      }
    };
  }

  private static final TypeConstructor wrapStructConstructor() {
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> args) throws Failure {
        if (args.isEmpty()) {
          // `struct` is equivalent to `struct[{}, ...]`
          return ANY_STRUCT;
        } else if (args.size() <= 2) {
          TypeConstructor.Term arg = args.getFirst();
          ImmutableMap<String, StarlarkType> fields;
          if (arg instanceof TypeConstructor.Term.TypeDict dict) {
            try {
              fields = dict.getTypes();
            } catch (TypeConstructor.Failure e) {
              throw new TypeConstructor.Failure(
                  String.format("in application to struct, %s", e.getMessage()));
            }
          } else {
            throw new TypeConstructor.Failure(
                String.format("in application to struct, got '%s', expected a dict", arg));
          }
          if (args.size() == 1) {
            return struct(fields);
          } else {
            if (!(args.get(1) instanceof TypeConstructor.Term.Ellipsis)) {
              throw new TypeConstructor.Failure(
                  String.format(
                      "in application to struct, got '%s' for optional argument #2, expected '...'",
                      args.get(1)));
            }
            return partialStruct(fields);
          }
        } else {
          throw new TypeConstructor.Failure(
              String.format("struct[] accepts at most 2 arguments but got %d", args.size()));
        }
      }
    };
  }

  private static final TypeConstructor wrapCallableConstructor() {
    return new TypeConstructor() {
      @Override
      public StarlarkType createStarlarkType(ImmutableList<Term> args) throws Failure {
        if (args.isEmpty()) {
          return ANY_CALLABLE;
        } else if (args.size() != 2) {
          throw new TypeConstructor.Failure(
              String.format("Callable[] accepts exactly 2 arguments but got %d", args.size()));
        }
        TypeConstructor.Term arg1 = args.get(0);
        TypeConstructor.Term arg2 = args.get(1);
        if (!(arg2 instanceof StarlarkType returnType)) {
          throw new TypeConstructor.Failure(
              String.format(
                  "in application to Callable, got '%s' for argument #2, expected a type", arg2));
        }
        boolean hasVarargsAndKwargs = false;
        ImmutableList<StarlarkType> paramTypes;
        if (arg1 instanceof TypeConstructor.Term.Ellipsis) {
          hasVarargsAndKwargs = true;
          paramTypes = ImmutableList.of();
        } else if (arg1 instanceof TypeConstructor.Term.TypeList typeList) {
          paramTypes = toStarlarkTypes("Callable", typeList.getTerms());
        } else {
          throw new TypeConstructor.Failure(
              String.format(
                  "in application to Callable, got '%s' for argument #1, expected a list or '...'",
                  arg1));
        }
        return simpleCallable(paramTypes, hasVarargsAndKwargs, returnType);
      }
    };
  }
}
