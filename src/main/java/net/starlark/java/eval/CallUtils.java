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

package net.starlark.java.eval;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.primitives.Booleans.falseFirst;
import static java.util.Comparator.comparing;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.reflect.TypeToken;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.Nullable;
import net.starlark.java.annot.StarlarkAnnotations;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.annot.StarlarkOperator;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.TokenKind;
import net.starlark.java.syntax.TypeConstructor;
import net.starlark.java.syntax.TypeContext;
import net.starlark.java.syntax.Types;

/**
 * Helper functions for {@link StarlarkMethod}-annotated methods.
 *
 * <p>This class is public for the benefit of serialization in Bazel. Other code outside the
 * Starlark interpreter should not rely on it.
 */
public final class CallUtils {

  private CallUtils() {} // uninstantiable

  /** A map for obtaining a {@link BuiltinManager} from a {@link StarlarkSemantics}. */
  // Historically, this code used to have a big map from (StarlarkSemantics, Class) pairs to
  // ClassDescriptors. This caused unnecessary GC churn and method call overhead for the dedicated
  // tuple objects, which became observable at scale. It was subsequently rewritten to be a
  // double-layer map from Semantics to Class to ClassDescriptor, which optimized for the common
  // case of few (typically just one) StarlarkSemantics instances. The inner map was then abstracted
  // into BuiltinManager.
  //
  // Avoid ConcurrentHashMap#computeIfAbsent because it is not reentrant: If a ClassDescriptor is
  // looked up before Starlark.UNIVERSE is initialized then the computation will re-enter the cache
  // and have a cycle; see b/161479826 for history.
  // TODO(bazel-team): Does the above cycle concern still exist?
  private static final ConcurrentHashMap<StarlarkSemantics, BuiltinManager> managerForSemantics =
      new ConcurrentHashMap<>();

  public static BuiltinManager getBuiltinManager(StarlarkSemantics semantics) {
    // TODO: b/513244797 - Eliminate need for getBuiltinManagerCacheKey.
    StarlarkSemantics key = semantics.getBuiltinManagerCacheKey();
    BuiltinManager manager = managerForSemantics.get(key);
    if (manager == null) {
      manager = new BuiltinManager(semantics);
      BuiltinManager prev = managerForSemantics.putIfAbsent(key, manager);
      if (prev != null) {
        manager = prev; // first thread wins
      }
    }
    return manager;
  }

  /**
   * Describes the Starlark methods - meaning methods annotated with {@link StarlarkMethod} -
   * available for a particular Java class under a particular {@link StarlarkSemantics}.
   *
   * <p>Generally, instances of this class are valid as Starlark values, and the class itself is
   * generally annotated with {@link StarlarkBuiltin}. However, there are exceptions. For example,
   * compilations of global functions, such as {@link MethodLibrary}, are not Starlark values. Some
   * internal {@link StarlarkValue} implementations, such as {@link Starlark.UnboundMarker}, do not
   * have a {@link StarlarkBuiltin} annotation. And {@link StringModule} cannot be used as a valid
   * Starlark value despite having a {@link StarlarkBuiltin} annotation.
   *
   * <p>Although a {@code ClassDescriptor} does not directly embed the {@code StarlarkSemantics},
   * its contents vary based on them. In contrast, {@link MethodDescriptor} and {@link
   * ParamDescriptor} do not vary with the semantics.
   */
  private static class ClassDescriptor {
    /** The manager that created this descriptor. Used for obtaining method type information. */
    @SuppressWarnings("UnusedVariable") // TODO: #28325 - Use it for obtaining StarlarkTypes.
    BuiltinManager manager;

    /**
     * The descriptor for the unique {@code @StarlarkMethod}-annotated method on this class that has
     * {@link StarlarkMethod#selfCall} set to true (ex: "struct" in Bazel), or null if there is no
     * such method.
     */
    @Nullable MethodDescriptor selfCall;

    /**
     * A map of the method descriptors that are available as fields of this object.
     *
     * <p>This includes methods with {@link StarlarkMethod#structField} set to true, i.e.
     * non-callable Starlark fields.
     *
     * <p>The {@code selfCall} method is omitted (if one even exists). Any methods that are disabled
     * by flag guarding via the {@link StarlarkSemantics} are also omitted.
     *
     * <p>The map is keyed on the Starlark field name, and sorted by Java method name.
     */
    ImmutableMap<String, MethodDescriptor> methods;

    /**
     * The type constructor to be called when the Starlark symbol that acts as this class's Starlark
     * constructor appears in a type application expression; or null if this class cannot be used as
     * a Starlark type.
     *
     * <p>For example, for {@link StarlarkList}'s descriptor this is {@link Types#LIST_CONSTRUCTOR}.
     *
     * <p>See {@link StarlarkMethod#isTypeConstructor}.
     */
    @Nullable TypeConstructor typeConstructor;

    /**
     * The value of {@link StarlarkBuiltinAutoType#getSupertypes} for this class's {@link
     * StarlarkBuiltinAutoType} if it exists (i.e. if the {@link StarlarkBuiltinAutoType} is
     * non-null); or null otherwise.
     *
     * <p>Needs to be stored outside the {@link StarlarkBuiltinAutoType} to avoid circular
     * dependencies between a {@link StarlarkBuiltinAutoType} and its methods' args/returns types.
     */
    @Nullable ImmutableList<StarlarkType> starlarkBuiltinAutoTypeSupertypes;
  }

  private static final class StarlarkBuiltinAutoType extends StarlarkType {
    // Invariant: a StarlarkBuiltinAutoType must not contain any pointer path to a ClassDescriptor.
    private final String typeRepr;
    private final Class<?> clazz;

    private StarlarkBuiltinAutoType(Class<?> clazz) {
      this.typeRepr = StarlarkAnnotations.typeRepr(clazz);
      this.clazz = clazz;
    }

    // TODO: #28325 - Verify that the StarlarkType hierarchy is compatible with the Java inheritance
    // hierarchy.
    static ImmutableList<StarlarkType> buildSupertypes(
        Class<?> clazz, ClassDescriptor classDescriptor) {
      ImmutableList.Builder<StarlarkType> builder = ImmutableList.builder();
      if (classDescriptor.selfCall != null) {
        // Values of a self-call type are callable, with the self-call method's signature.
        builder.add(classDescriptor.selfCall.getStarlarkType());
      } else if (StarlarkCallable.class.isAssignableFrom(clazz)) {
        // StarlarkCallable implementations are callable, with an unspecified signature.
        builder.add(Types.ANY_CALLABLE);
      }
      if (Sequence.class.isAssignableFrom(clazz)) {
        StarlarkType elementType =
            starlarkTypeFromJavaGenericTypeArg(clazz, Sequence.class, /* index= */ 0);
        builder.add(Types.sequence(elementType));
      } else if (StarlarkIterable.class.isAssignableFrom(clazz)) {
        StarlarkType elementType =
            starlarkTypeFromJavaGenericTypeArg(clazz, StarlarkIterable.class, /* index= */ 0);
        builder.add(Types.iterable(elementType));
      }
      if (StarlarkAnnotations.isAssignableToStructType(clazz)) {
        if (StarlarkAnnotations.getStarlarkBuiltin(clazz).isStructType()) {
          builder.add(Types.ANY_STRUCT);
        } else {
          // Values of struct-like types are assignable to a struct type whose fields are the
          // class's structfield annotated methods.
          // TODO: #28325 - Do we need to support partial structs?
          ImmutableMap.Builder<String, StarlarkType> fields = ImmutableMap.builder();
          classDescriptor.methods.forEach(
              (methodName, desc) -> {
                if (desc.isStructField()) {
                  fields.put(methodName, desc.getStarlarkType());
                }
              });
          builder.add(Types.struct(fields.buildOrThrow()));
        }
      }
      return builder.build();
    }

    /**
     * Returns the {@link StarlarkType} corresponding to the Java type of the index-th type argument
     * of the given base class extended by, or interface implemented by, a given Java class. Falls
     * back to {@link Types#ANY} if the type argument is not a {@link Class}.
     *
     * <p>For example, given {@code class MyDict<T> extends Map<String, T>}, {@code
     * starlarkTypeFromJavaGenericTypeArg(MyDict.class, Map.class, 0)} returns {@link Types#STR},
     * while {@code starlarkTypeFromJavaGenericTypeArg(MyDict.class, Map.class, 1)} returns {@link
     * Types#ANY}.
     */
    // TODO: #27370 - Support non-Class type arguments.
    private static StarlarkType starlarkTypeFromJavaGenericTypeArg(
        Class<?> clazz, Class<?> genericBaseClass, int index) {
      return Starlark.getStarlarkTypeFromJavaType(
          TypeToken.of(clazz).resolveType(genericBaseClass.getTypeParameters()[index]).getType(),
          /* objectIsAny= */ true);
    }

    @Override
    public ImmutableList<StarlarkType> getSupertypes(TypeContext context) {
      return checkNotNull(context.getStarlarkBuiltinAutoTypeSupertypes(clazz));
    }

    @Override
    @Nullable
    public StarlarkType getField(String name, TypeContext context) {
      return context.getStarlarkBuiltinFieldType(clazz, name);
    }

    @Override
    public String typeRepr() {
      return typeRepr;
    }

    /**
     * Type information for a class's containsKey() and getIndex() operator implementations.
     * Extracted from {@link StarlarkOperator} annotations and the Java method's signature.
     *
     * <p>See {@link StarlarkMembershipTestable}, {@link StarlarkIndexable}, and {@link
     * StarlarkIndexable.Threaded}.
     */
    private record OperatorTypes(
        @Nullable StarlarkType containsKeyArgType,
        @Nullable StarlarkType getIndexArgType,
        @Nullable StarlarkType getIndexReturnType) {}

    // Per-class type information about index/membership operator implementations. Null if the class
    // doesn't implement the relevant operators. Computed lazily in a separate ClassValue to break
    // potential circular dependencies between a StarlarkBuiltinAutoType and its operator types
    // (e.g., if a StarlarkBuiltinAutoType allows testing for membership of values of its own type).
    private static final ClassValue<OperatorTypes> operatorTypesCache =
        new ClassValue<OperatorTypes>() {
          @Override
          @Nullable
          protected OperatorTypes computeValue(Class<?> clazz) {
            return computeOperatorTypes(clazz);
          }
        };

    @Nullable
    private static OperatorTypes computeOperatorTypes(Class<?> clazz) {
      StarlarkType containsKeyArgType = null;
      // Match EvalUtils.binaryOp dispatch order: StarlarkMembershipTestable before
      // StarlarkIndexable.Threaded.
      Method containsKeyMethod = null;
      if (StarlarkMembershipTestable.class.isAssignableFrom(clazz)) {
        containsKeyMethod =
            getPublicMethod(clazz, "containsKey", StarlarkSemantics.class, Object.class);
      } else if (StarlarkIndexable.Threaded.class.isAssignableFrom(clazz)) {
        containsKeyMethod =
            getPublicMethod(
                clazz, "containsKey", StarlarkThread.class, StarlarkSemantics.class, Object.class);
      }
      if (containsKeyMethod != null) {
        @Nullable
        StarlarkOperator annot = StarlarkAnnotations.getStarlarkOperator(clazz, containsKeyMethod);
        containsKeyArgType =
            annot != null && annot.allowedKeyTypes().length > 0
                ? MethodDescriptor.starlarkTypeFromAnnotation(
                    annot.allowedKeyTypes(), /* objectIsAny= */ false)
                : Types.ANY;
      }

      StarlarkType getIndexArgType = null;
      StarlarkType getIndexReturnType = null;
      // Match EvalUtils.index dispatch order: StarlarkIndexable.Threaded before StarlarkIndexable.
      Method getIndexMethod = null;
      if (StarlarkIndexable.Threaded.class.isAssignableFrom(clazz)) {
        getIndexMethod =
            getPublicMethod(
                clazz, "getIndex", StarlarkThread.class, StarlarkSemantics.class, Object.class);
      } else if (StarlarkIndexable.class.isAssignableFrom(clazz)) {
        getIndexMethod = getPublicMethod(clazz, "getIndex", StarlarkSemantics.class, Object.class);
      }
      if (getIndexMethod != null) {
        @Nullable
        StarlarkOperator annot = StarlarkAnnotations.getStarlarkOperator(clazz, getIndexMethod);
        getIndexArgType =
            annot != null && annot.allowedKeyTypes().length > 0
                ? MethodDescriptor.starlarkTypeFromAnnotation(
                    annot.allowedKeyTypes(), /* objectIsAny= */ false)
                : Types.ANY;
        getIndexReturnType =
            annot != null && annot.returnTypes().length > 0
                ? MethodDescriptor.starlarkTypeFromAnnotation(
                    annot.returnTypes(), /* objectIsAny= */ true)
                : Starlark.getStarlarkTypeFromJavaType(
                    getIndexMethod.getGenericReturnType(), /* objectIsAny= */ true);
      }

      if (containsKeyMethod == null && getIndexMethod == null) {
        return null;
      }
      return new OperatorTypes(containsKeyArgType, getIndexArgType, getIndexReturnType);
    }

    private static Method getPublicMethod(Class<?> clazz, String name, Class<?>... paramTypes) {
      try {
        return clazz.getMethod(name, paramTypes);
      } catch (NoSuchMethodException e) {
        throw new IllegalStateException(
            String.format("%s missing expected method %s", clazz, name), e);
      }
    }

    @Override
    @Nullable
    public StarlarkType inferBinaryOperator(
        TokenKind operator, StarlarkType that, boolean thisLeft, TypeContext context) {
      if ((operator == TokenKind.IN || operator == TokenKind.NOT_IN) && !thisLeft) {
        @Nullable OperatorTypes ops = operatorTypesCache.get(clazz);
        if (ops != null
            && ops.containsKeyArgType() != null
            && StarlarkType.assignableFrom(ops.containsKeyArgType(), that, context)) {
          return Types.BOOL;
        }
      }
      return null;
    }

    @Override
    @Nullable
    public StarlarkType inferIndex(StarlarkType keyType, TypeContext context)
        throws IndexException {
      @Nullable OperatorTypes ops = operatorTypesCache.get(clazz);
      if (ops == null || ops.getIndexArgType() == null) {
        return null;
      }
      if (StarlarkType.assignableFrom(ops.getIndexArgType(), keyType, context)) {
        return ops.getIndexReturnType();
      }
      throw new IndexException(ops.getIndexArgType());
    }
  }

  private static final ClassValue<StarlarkType> starlarkBuiltinAutoTypeCache =
      new ClassValue<StarlarkType>() {
        @Override
        @Nullable
        protected StarlarkType computeValue(Class<?> clazz) {
          Class<?> parentWithStarlarkBuiltin =
              StarlarkAnnotations.getParentWithStarlarkBuiltin(clazz);
          if (parentWithStarlarkBuiltin == null) {
            // Not annotated as @StarlarkBuiltin - treat as Object unless special.
            @Nullable StarlarkType fixedStarlarkType = getFixedStarlarkType(clazz);
            if (fixedStarlarkType != null) {
              return fixedStarlarkType;
            }
            return Types.OBJECT;
          } else if (parentWithStarlarkBuiltin != clazz) {
            // Subclasses of a @StarlarkBuiltin class share the same auto-generated type.
            return starlarkBuiltinAutoTypeCache.get(parentWithStarlarkBuiltin);
          }

          @Nullable StarlarkType fixedStarlarkType = getFixedStarlarkType(clazz);
          if (fixedStarlarkType != null) {
            return fixedStarlarkType;
          }
          if (!wantStarlarkBuiltinAutoType(clazz)) {
            return null;
          }
          return new StarlarkBuiltinAutoType(clazz);
        }
      };

  /**
   * Returns the Starlark type to be used for valid Starlark values of the given class, which must
   * have be annotated as (or have an ancestor annotated as) {@link StarlarkBuiltin} and mustn't
   * override {@link StarlarkValue#getStarlarkType}. Returns null if the given class does not
   * satisfy these conditions.
   */
  @Nullable
  static StarlarkType getStarlarkBuiltinAutoType(Class<?> clazz) {
    return starlarkBuiltinAutoTypeCache.get(clazz);
  }

  /**
   * Like {@link #getStarlarkBuiltinAutoType}, but wraps the result in a reified {@link
   * TypeConstructor} value.
   */
  @Nullable
  public static TypeConstructorValue wrapStarlarkBuiltinAutoType(Class<?> clazz) {
    @Nullable StarlarkType type = getStarlarkBuiltinAutoType(clazz);
    if (type == null) {
      return null;
    }
    return TypeConstructorValue.of(Types.wrapType(StarlarkAnnotations.typeRepr(clazz), type));
  }

  /**
   * A manager for obtaining descriptors for native-defined Starlark objects and methods, under a
   * specific {@code StarlarkSemantics}.
   *
   * <p>This class is public for the benefit of serialization in Bazel. Other code outside the
   * Starlark interpreter should not rely on it.
   */
  public static class BuiltinManager implements TypeContext {

    private final StarlarkSemantics semantics;

    private final ClassValue<ClassDescriptor> classDescriptorCache =
        new ClassValue<ClassDescriptor>() {
          @Override
          protected ClassDescriptor computeValue(Class<?> clazz) {
            if (clazz == String.class) {
              clazz = StringModule.class;
            }
            return buildClassDescriptor(BuiltinManager.this, clazz);
          }
        };

    private BuiltinManager(StarlarkSemantics semantics) {
      this.semantics = semantics;
    }

    StarlarkSemantics getSemantics() {
      return semantics;
    }

    /**
     * Returns the {@link ClassDescriptor} for the given {@link Class}, under the BuiltinManager's
     * {@link StarlarkSemantics}.
     *
     * <p>This method is a hotspot! It's called on every function call and field access. A single
     * `bazel build` invocation can make tens or even hundreds of millions of calls to this method.
     */
    private ClassDescriptor getClassDescriptor(Class<?> clazz) {
      return classDescriptorCache.get(clazz);
    }

    /**
     * Returns the type constructor associated with the given Java class under a given {@code
     * StarlarkSemantics}, or null if there is none.
     *
     * <p>An example would be getting the type constructor for the {@code list} type from the class
     * {@code StarlarkList}.
     *
     * <p>The returned constructor has complete type information about the available Starlark
     * methods of the class.
     */
    @Nullable
    TypeConstructor getTypeConstructor(Class<?> clazz) {
      return getClassDescriptor(clazz).typeConstructor;
    }

    /**
     * Returns the set of all StarlarkMethod-annotated Java methods (excluding the self-call method)
     * of the specified class.
     */
    ImmutableMap<String, MethodDescriptor> getAnnotatedMethods(Class<?> objClass) {
      return getClassDescriptor(objClass).methods;
    }

    // The same field names occur at many call sites. Cache successful lookups within the
    // semantics-specific manager only. A racing write of an immutable entry or a collision
    // can cost a hit, but both key components must match before any descriptor is reused.
    private record MethodSlot(Class<?> type, String name, MethodDescriptor method) {
      boolean matches(Class<?> receiver, String field) {
        return type == receiver && name.equals(field);
      }
    }

    // A second slot prevents one collision from sending a hot call site to the map on every call.
    private final MethodSlot[] methodsByName = new MethodSlot[4096];

    @Nullable
    MethodDescriptor lookupMethod(Class<?> type, String name) {
      int index = (type.hashCode() + name.hashCode()) & (methodsByName.length - 2);
      MethodSlot slot = methodsByName[index];
      if (slot != null) {
        if (slot.matches(type, name)) {
          return slot.method();
        }
        index++;
        slot = methodsByName[index];
        if (slot != null && slot.matches(type, name)) {
          return slot.method();
        }
      }
      MethodDescriptor method = getAnnotatedMethods(type).get(name);
      if (slot == null && method != null) {
        methodsByName[index] = new MethodSlot(type, name, method);
      }
      return method;
    }

    /**
     * Returns a {@link MethodDescriptor} object representing a function which calls the selfCall
     * java method of the given object (the {@link StarlarkMethod} method with {@link
     * StarlarkMethod#selfCall()} set to true). Returns null if no such method exists.
     */
    @Nullable
    MethodDescriptor getSelfCallMethodDescriptor(Class<?> objClass) {
      return getClassDescriptor(objClass).selfCall;
    }

    /**
     * Returns a {@code selfCall=true} method for the given class under the given Starlark
     * semantics, or null if no such method exists.
     */
    @Nullable
    Method getSelfCallMethod(Class<?> objClass) {
      MethodDescriptor descriptor = getClassDescriptor(objClass).selfCall;
      if (descriptor == null) {
        return null;
      }
      return descriptor.getMethod();
    }

    // TypeContext implementation //

    @Override
    @Nullable
    public StarlarkType getStrFieldType(String name) {
      MethodDescriptor desc = getAnnotatedMethods(String.class).get(name);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public StarlarkType getListFieldType(String name) {
      MethodDescriptor desc = getAnnotatedMethods(StarlarkList.class).get(name);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public StarlarkType getDictFieldType(String name) {
      MethodDescriptor desc = getAnnotatedMethods(Dict.class).get(name);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public StarlarkType getSetFieldType(String name) {
      MethodDescriptor desc = getAnnotatedMethods(StarlarkSet.class).get(name);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public StarlarkType getStarlarkBuiltinFieldType(Class<?> clazz, String fieldName) {
      if (StarlarkAnnotations.getStarlarkBuiltin(clazz) == null) {
        // Support only @StarlarkBuiltin annotated classes, not @StarlarkLibrary ones.
        return null;
      }
      MethodDescriptor desc = getAnnotatedMethods(clazz).get(fieldName);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public StarlarkType getSelfCallMethodType(Class<?> clazz) {
      if (StarlarkAnnotations.getStarlarkBuiltin(clazz) == null) {
        // Support only @StarlarkBuiltin annotated classes, not @StarlarkLibrary ones.
        return null;
      }
      MethodDescriptor desc = getSelfCallMethodDescriptor(clazz);
      return desc == null ? null : desc.getStarlarkType();
    }

    @Override
    @Nullable
    public ImmutableList<StarlarkType> getStarlarkBuiltinAutoTypeSupertypes(Class<?> clazz) {
      return getClassDescriptor(clazz).starlarkBuiltinAutoTypeSupertypes;
    }
  }

  private static ClassDescriptor buildClassDescriptor(BuiltinManager manager, Class<?> clazz) {
    MethodDescriptor selfCall = null;
    LinkedHashMap<String, MethodDescriptor> methods = new LinkedHashMap<>();

    TypeConstructor associatedTypeConstructor = getAssociatedTypeConstructor(clazz);

    // Sort non-synthetic methods ahead of synthetic ones, then by Java name for determinism. A
    // public method inherited from a non-public superclass is exposed by Class.getMethods() only as
    // a synthetic bridge, so synthetic methods must not be skipped outright; processing
    // non-synthetic methods first lets a real method (with its non-erased signature) win over its
    // bridge, while a bridge still provides any name no non-synthetic method does.
    Method[] classMethods = clazz.getMethods();
    Arrays.sort(
        classMethods, comparing(Method::isSynthetic, falseFirst()).thenComparing(Method::getName));
    for (Method method : classMethods) {
      // annotated?
      StarlarkMethod callable = StarlarkAnnotations.getStarlarkMethod(method);
      if (callable == null) {
        continue;
      }

      // enabled by semantics?
      if (!manager
          .getSemantics()
          .isFeatureEnabledBasedOnTogglingFlags(
              callable.enableOnlyWithFlag(), callable.disableWithFlag())) {
        continue;
      }

      MethodDescriptor descriptor = MethodDescriptor.of(manager, method, callable);

      // self-call method?
      if (callable.selfCall()) {
        if (selfCall == null) {
          selfCall = descriptor;
        } else if (!method.isSynthetic()) {
          // Two distinct selfCall methods. (A synthetic bridge of the same method -- e.g. from a
          // covariant return override -- is not a conflict and is simply ignored.)
          throw new IllegalArgumentException(
              String.format("Class %s has two selfCall methods defined", clazz.getName()));
        }
        continue;
      }

      // regular method
      methods.putIfAbsent(callable.name(), descriptor);
    }

    ClassDescriptor classDescriptor = new ClassDescriptor();
    classDescriptor.manager = manager;
    classDescriptor.selfCall = selfCall;
    classDescriptor.methods = ImmutableMap.copyOf(methods);
    classDescriptor.typeConstructor = associatedTypeConstructor;
    if (wantStarlarkBuiltinAutoType(clazz)) {
      if (classDescriptor.typeConstructor == null) {
        classDescriptor.typeConstructor =
            Types.wrapType(
                StarlarkAnnotations.getStarlarkBuiltin(clazz).name(),
                () -> starlarkBuiltinAutoTypeCache.get(clazz));
      }
      classDescriptor.starlarkBuiltinAutoTypeSupertypes =
          StarlarkBuiltinAutoType.buildSupertypes(clazz, classDescriptor);
    }
    return classDescriptor;
  }

  /**
   * Returns true if a {@link StarlarkBuiltinAutoType} should be generated for the given class. This
   * is the case if the class is annotated as {@link StarlarkBuiltin}, doesn't override {@link
   * StarlarkValue#getStarlarkType}, and doesn't have a {@link #getFixedStarlarkType fixed Starlark
   * type}.
   */
  private static boolean wantStarlarkBuiltinAutoType(Class<?> clazz) {
    if (StarlarkAnnotations.getStarlarkBuiltin(clazz) == null) {
      return false;
    }
    if (getFixedStarlarkType(clazz) != null) {
      return false;
    }
    Method getter;
    try {
      // LINT.IfChange
      getter = clazz.getMethod("getStarlarkType", StarlarkSemantics.class);
      // LINT.ThenChange(//src/main/java/net/starlark/java/eval/StarlarkValue.java)
    } catch (NoSuchMethodException e) {
      // All StarlarkBuiltin-annotated classes must implement StarlarkValue and thus have a
      // getStarlarkType method.
      throw new IllegalStateException(
          String.format("%s missing getStarlarkType(StarlarkSemantics) method", clazz), e);
    }
    return getter.getDeclaringClass().equals(StarlarkValue.class);
  }

  /**
   * Certain Java classes/interfaces should be associated with a special fixed {@link StarlarkType}
   * instead of a generated {@link StarlarkBuiltinAutoType}. In particular, this is the case for
   * classes that have a static {@code getStarlarkType} or {@code getAssociatedTypeConstructor}
   * method. Returns that fixed {@link StarlarkType}, or null otherwise.
   *
   * <p>Examples:
   *
   * <ul>
   *   <li>Collections like {@link StarlarkList} and {@link Dict} have {@link StarlarkType}s that
   *       cannot be derived from the value class's {@link StarlarkBuiltin} annotation. Instead, the
   *       type is implemented elsewhere (e.g. in {@link Types}); since the type has a symbol that
   *       can be used in Starlark type annotations, the type is associated with the value's Java
   *       class via the {@code getAssociatedTypeConstructor} mechanism.
   *   <li>Unmarked structures are typed as {@link Types.ANY_STRUCT}.
   *   <li>Bazel's builtin providers require custom {@link StarlarkType}s. Those types don't have a
   *       symbol in Starlark, and so are associated with the provider's Java class via the static
   *       {@code getStarlarkType} mechanism.
   * </ul>
   */
  @Nullable
  private static StarlarkType getFixedStarlarkType(Class<?> clazz) {
    @Nullable StarlarkBuiltin annotation = StarlarkAnnotations.getStarlarkBuiltin(clazz);
    // Special case: Structure.class is unannotated, but represents an arbitrary struct type (and
    // the same should hold for its unannotated implementations).
    if (annotation == null && Structure.class.isAssignableFrom(clazz)) {
      return Types.ANY_STRUCT;
    }

    if (annotation != null && annotation.isStructType()) {
      // Interpret com.google.devtools.build.lib.starlarkbuildapi.core.StructApi as a marker for
      // an arbitrary struct type.
      return Types.ANY_STRUCT;
    }

    // If the class is a StarlarkValue and has a static getStarlarkType method, use it.
    @Nullable StarlarkType staticStarlarkType = getStaticStarlarkType(clazz);
    if (staticStarlarkType != null) {
      return staticStarlarkType;
    }

    // If the class has a getAssociatedTypeConstructor method, invoke it to construct a type.
    @Nullable TypeConstructor associatedTypeConstructor = getAssociatedTypeConstructor(clazz);
    if (associatedTypeConstructor != null) {
      return associatedTypeConstructor.createStarlarkType();
    }

    return null;
  }

  /**
   * Returns the type constructor identified by calling the given class's {@code
   * getAssociatedTypeConstructor()} static method, or null if it does not have such a method.
   *
   * @throws IllegalArgumentException if the method exists but has an unexpected signature, or if it
   *     does not evaluate successfully
   */
  @Nullable
  private static TypeConstructor getAssociatedTypeConstructor(Class<?> clazz) {
    // Special-case bool, which is represented by Java booleans and does not have its own class.
    // (String.class does not need special-casing because it's already been replaced by
    // StringModule.class by this point.)
    if (clazz.equals(Boolean.class) || clazz.equals(boolean.class)) {
      return Types.BOOL_CONSTRUCTOR;
    }

    Method found = null;
    for (Method m : clazz.getDeclaredMethods()) {
      if (m.getName().equals("getAssociatedTypeConstructor")) {
        if (found != null) {
          throw new IllegalArgumentException(
              String.format(
                  "Class %s has multiple methods named getAssociatedTypeConstructor",
                  clazz.getName()));
        }
        found = m;
      }
    }
    if (found == null) {
      return null;
    }

    // Signature check.
    if (!Modifier.isPublic(found.getModifiers())
        || !Modifier.isStatic(found.getModifiers())
        || !found.getReturnType().equals(TypeConstructor.class)
        || found.getParameterCount() != 0) {
      throw new IllegalArgumentException(
          String.format(
              "Method %s#getAssociatedTypeConstructor has an invalid signature; "
                  + "expected 'public static TypeConstructor getAssociatedTypeConstructor()'",
              clazz.getName()));
    }

    try {
      return (TypeConstructor) found.invoke(null);
    } catch (IllegalAccessException | InvocationTargetException | RuntimeException e) {
      throw new IllegalArgumentException(
          String.format("Error invoking %s#getAssociatedTypeConstructor", clazz.getName()), e);
    }
  }

  /**
   * Returns the type identified by calling the given StarlarkValue subclass's static {@code
   * getStarlarkType()} method, or null if it does not have such a method.
   *
   * @throws IllegalArgumentException if the method exists but has an unexpected signature, or if it
   *     does not evaluate successfully
   */
  @Nullable
  private static StarlarkType getStaticStarlarkType(Class<?> clazz) {
    // Don't consider non-StarlarkValue classes.
    if (!StarlarkValue.class.isAssignableFrom(clazz)) {
      return null;
    }

    Method found = null;
    for (Method m : clazz.getDeclaredMethods()) {
      if (m.getName().equals("getStarlarkType") && Modifier.isStatic(m.getModifiers())) {
        if (found != null) {
          throw new IllegalArgumentException(
              String.format(
                  "Class %s has multiple static methods named getStarlarkType", clazz.getName()));
        }
        found = m;
      }
    }
    if (found == null) {
      return null;
    }

    // Signature check.
    if (!Modifier.isPublic(found.getModifiers())
        || !StarlarkType.class.isAssignableFrom(found.getReturnType())
        || found.getParameterCount() != 0) {
      throw new IllegalArgumentException(
          String.format(
              "Static method %s#getStarlarkType has an invalid signature; "
                  + "expected 'public static StarlarkType getStarlarkType()'",
              clazz.getName()));
    }
    try {
      return (StarlarkType) found.invoke(null);
    } catch (IllegalAccessException | InvocationTargetException | RuntimeException e) {
      throw new IllegalArgumentException(
          String.format("Error invoking %s#getStarlarkType", clazz.getName()), e);
    }
  }
}
