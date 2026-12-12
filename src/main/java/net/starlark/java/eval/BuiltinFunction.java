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
package net.starlark.java.eval;

import com.google.common.base.Joiner;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Maps;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import javax.annotation.Nullable;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.spelling.SpellChecker;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.TypeConstructor;
import net.starlark.java.syntax.TypeContext;
import net.starlark.java.syntax.Types;

/**
 * A BuiltinFunction is a callable Starlark value that reflectively invokes a {@link
 * StarlarkMethod}-annotated method of a Java object. The Java object may or may not itself be a
 * Starlark value. BuiltinFunctions are not produced for Java methods for which {@link
 * StarlarkMethod#structField} is true.
 */
// TODO(adonovan): support annotated static methods.
@StarlarkBuiltin(
    name = "builtin_function_or_method", // (following Python)
    category = "core",
    doc = "The type of a built-in function, defined by Java code.")
public sealed class BuiltinFunction implements StarlarkCallable
    permits BuiltinFunction.BuiltinTypeFunction {

  protected final Object obj;
  protected final MethodDescriptor desc;

  /**
   * Constructs a {@code BuiltinFunction} for a {@link StarlarkMethod}-annotated method on the given
   * receiver instance {@code obj}.
   *
   * <p>The method must be a proper Starlark method, not a field; i.e., {@link
   * StarlarkMethod#structField} must be false.
   */
  static BuiltinFunction of(Object obj, MethodDescriptor desc) {
    if (desc.getTypeConstructorProxy() == null) {
      return new BuiltinFunction(obj, desc);
    } else {
      return new BuiltinTypeFunction(obj, desc);
    }
  }

  private BuiltinFunction(Object obj, MethodDescriptor desc) {
    Preconditions.checkArgument(!desc.isStructField());
    this.obj = obj;
    this.desc = desc;
  }

  @Override
  public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
    // desc.manager embeds a semantics (which should be the same as the arg)
    return desc.getStarlarkType();
  }

  boolean acceptsDirectCall(int arity) {
    return desc.directCall.accepts(arity);
  }

  // Starlark lists and sets support heterogeneous elements. These are the
  // same Object parameters the Java reflection path passes to the mutators.
  @SuppressWarnings("unchecked")
  Object invokeDirect(
      StarlarkThread thread, Object arg, @Nullable Object second, @Nullable Object third)
      throws EvalException, InterruptedException {
    desc.checkEnabled(thread);
    switch (desc.directCall) {
      case APPEND:
        ((StarlarkList<Object>) obj).append(arg);
        return Starlark.NONE;
      case ADD:
        ((StarlarkSet<Object>) obj).addElement(arg);
        return Starlark.NONE;
      case GET:
        return ((Dict<?, ?>) obj).get2(arg, second == null ? Starlark.NONE : second, thread);
      case EXTEND:
        if (arg instanceof StarlarkIterable<?> items) {
          ((StarlarkList<Object>) obj).extend(items);
          return Starlark.NONE;
        }
        break;
      case ANY:
        if (arg instanceof StarlarkIterable<?> items) {
          return ((MethodLibrary) obj).any((StarlarkIterable<Object>) items);
        }
        break;
      case TYPE:
        return ((MethodLibrary) obj).type(arg);
      case STR:
        return ((MethodLibrary) obj).str(arg, thread);
      case JOIN:
        if (arg instanceof StarlarkIterable<?> items) {
          return StringModule.INSTANCE.join((String) obj, items, thread);
        }
        break;
      case FIND:
        if (arg instanceof String sub) {
          return StarlarkInt.of(
              StringModule.INSTANCE.find((String) obj, sub, StarlarkInt.of(0), Starlark.NONE));
        }
        break;
      case GETATTR:
      case HASATTR:
        if (second instanceof String name) {
          MethodLibrary library = (MethodLibrary) obj;
          return desc.directCall == MethodDescriptor.DirectCall.HASATTR
              ? library.hasattr(arg, name, thread)
              : library.getattr(arg, name, third == null ? Starlark.UNBOUND : third, thread);
        }
        return third == null
            ? positionalOnlyCall(thread, arg, second)
            : positionalOnlyCall(thread, arg, second, third);
      case STARTS_WITH:
        if (arg instanceof String prefix) {
          return ((String) obj).startsWith(prefix);
        }
        break;
      case ENDS_WITH:
        if (arg instanceof String suffix) {
          return ((String) obj).endsWith(suffix);
        }
        break;
      case LEN:
        checkParamValue(desc.getParameters()[0], arg);
        return StarlarkInt.of(((MethodLibrary) obj).len(arg, thread));
      case OTHER:
        break;
    }
    return positionalOnlyCall(thread, arg);
  }

  int receiverOffset() {
    return obj instanceof String ? 1 : 0;
  }

  // If the Java vector has extra slots, let Eval allocate it directly. Public calls
  // retain their original positional arrays, which may be shared with the caller.
  int vectorSize(int arity) {
    int n = desc.getParameters().length;
    if (desc.acceptsExtraArgs() || desc.acceptsExtraKwargs() || arity + receiverOffset() > n) {
      return -1;
    }
    int size = n + (desc.isUseStarlarkThread() ? 1 : 0);
    return size > arity ? size : -1;
  }

  Object invokeVector(StarlarkThread thread, Object[] vector, int arity)
      throws EvalException, InterruptedException {
    desc.checkEnabled(thread);
    ParamDescriptor[] params = desc.getParameters();
    int offset = receiverOffset();
    if (offset != 0) {
      vector[0] = obj;
    }
    for (int i = offset; i < arity + offset; i++) {
      ParamDescriptor p = params[i];
      if (!p.isPositional() || !p.isEnabled(thread)) {
        return positionalOnlyCall(thread, Arrays.copyOfRange(vector, offset, offset + arity));
      }
      checkParamValue(p, vector[i]);
    }
    for (int i = offset + arity; i < params.length; i++) {
      vector[i] = params[i].getDefaultValue();
      if (vector[i] == null) {
        applyDefaultsReportMissingArgs(params, vector);
        break;
      }
    }
    if (desc.isUseStarlarkThread()) {
      vector[params.length] = thread;
    }
    return desc.call(
        obj instanceof String ? StringModule.INSTANCE : obj, vector, thread.mutability());
  }

  @Override
  public Object positionalOnlyCall(StarlarkThread thread, Object... positional)
      throws EvalException, InterruptedException {
    desc.checkEnabled(thread);
    Object[] vector;
    if (desc.isPositionalsReusableAsJavaArgsVectorIfArgumentCountValid()
        && positional.length == desc.getParameters().length) {
      vector = positional;
    } else {
      vector = getPositionalOnlyArgumentVector(thread, positional);
    }
    return desc.call(
        obj instanceof String ? StringModule.INSTANCE : obj, vector, thread.mutability());
  }

  /**
   * Converts the arguments of a Starlark call into the argument vector for a reflective call to a
   * StarlarkMethod-annotated Java method.
   *
   * @param thread the Starlark thread for the call
   * @param desc descriptor for the StarlarkMethod-annotated method
   * @param positional an array of positional arguments
   * @return the array of arguments which may be passed to {@link MethodDescriptor#call}. It is
   *     unsafe to mutate the returned array.
   * @throws EvalException if the given set of arguments are invalid for the given method. For
   *     example, if any arguments are of unexpected type, or not all mandatory parameters are
   *     specified by the user
   */
  private Object[] getPositionalOnlyArgumentVector(StarlarkThread thread, Object[] positional)
      throws EvalException {

    // Overview of steps:
    // - allocate vector of actual arguments of correct size.
    // - process positional arguments, accumulating surplus ones into *args.
    // - set default values for missing optionals, and report missing mandatory parameters.
    // - set special parameters.
    // The static checks ensure that positional parameters appear before named,
    // and mandatory positionals appear before optional.
    // Flag-disabled parameters are skipped during argument matching, as if they do not exist. They
    // are instead assigned their flag-disabled values.

    ParamDescriptor[] parameters = desc.getParameters();

    // Allocate argument vector.
    int n = parameters.length;
    if (desc.acceptsExtraArgs()) {
      n++;
    }
    if (desc.acceptsExtraKwargs()) {
      n++;
    }
    if (desc.isUseStarlarkThread()) {
      n++;
    }
    Object[] vector = new Object[n];

    // positional arguments
    int paramIndex = 0;
    int argIndex = 0;
    if (obj instanceof String) {
      // String methods get the string as an extra argument
      // because their true receiver is StringModule.INSTANCE.
      vector[paramIndex++] = obj;
    }
    for (; argIndex < positional.length && paramIndex < parameters.length; paramIndex++) {
      ParamDescriptor param = parameters[paramIndex];
      if (!param.isPositional()) {
        break;
      }

      // disabled?
      if (!param.isEnabled(thread)) {
        // Skip disabled parameter as if not present at all.
        // The default value will be filled in below.
        continue;
      }

      Object value = positional[argIndex++];
      checkParamValue(param, value);
      vector[paramIndex] = value;
    }

    // *args
    Tuple varargs = null;
    if (desc.acceptsExtraArgs()) {
      varargs = Tuple.wrap(Arrays.copyOfRange(positional, argIndex, positional.length));
    } else if (argIndex < positional.length) {
      if (argIndex == 0) {
        throw Starlark.errorf("%s() got unexpected positional argument", getName());
      } else {
        throw Starlark.errorf(
            "%s() accepts no more than %d positional argument%s but got %d",
            getName(), argIndex, plural(argIndex), positional.length);
      }
    }

    applyDefaultsReportMissingArgs(parameters, vector);

    // special parameters
    int i = parameters.length;
    if (desc.acceptsExtraArgs()) {
      vector[i++] = varargs;
    }
    if (desc.acceptsExtraKwargs()) {
      vector[i++] = Dict.wrap(thread.mutability(), Maps.newLinkedHashMapWithExpectedSize(1));
    }
    if (desc.isUseStarlarkThread()) {
      vector[i++] = thread;
    }

    return vector;
  }

  /**
   * Returns the StarlarkMethod annotation of this Starlark-callable Java method.
   */
  public StarlarkMethod getAnnotation() {
    return desc.getAnnotation();
  }

  @Override
  public String getName() {
    return desc.getName();
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    if (obj instanceof StarlarkValue || obj instanceof String) {
      printer
          .append("<built-in method ")
          .append(getName())
          .append(" of ")
          .append(Starlark.type(obj))
          .append(" value>");
    } else {
      printer.append("<built-in function ").append(getName()).append(">");
    }
  }

  @Override
  public String toString() {
    return getName();
  }

  @Override
  public StarlarkCallable.ArgumentProcessor requestArgumentProcessor(StarlarkThread thread)
      throws EvalException {
    return new ArgumentProcessor(this, thread, desc);
  }

  /**
   * ArgumentProcessor for a call to the StarlarkMethod-annotated Java method.
   *
   * <p>Allocation of the vector of actual arguments with the correct size happens at a constructor
   * time.
   *
   * <p>Processing of positional arguments happens in {@link #addPositionalArg}.
   *
   * <p>Processing of named arguments happens in {@link #addNamedArg}.
   *
   * <p>Setting default values for missing optionals, and setting special parameters happens in
   * {@link #call}.
   *
   * <p>Static checks ensure that positional parameters appear before named, and mandatory
   * positionals appear before optional. No additional memory allocation occurs in the common
   * (success) case. Flag-disabled parameters are skipped during argument matching, as if they do
   * not exist. They are instead assigned their flag-disabled values.
   */
  static final class ArgumentProcessor extends StarlarkCallable.ArgumentProcessor {
    private final BuiltinFunction owner;
    private final MethodDescriptor desc;
    private final ParamDescriptor[] parameters;
    private final Object[] vector;
    @Nullable private ArrayList<Object> varArgs;
    @Nullable private LinkedHashMap<String, Object> kwargs;
    private int paramIndex;
    private int argIndex;
    private boolean allPositionalParamsFilled;
    private int unexpectedPositionalArgCount;

    /**
     * Constructs an ArgumentProcessor for a call to the StarlarkMethod-annotated Java method.
     *
     * <p>The only work done at construction time is allocating the argument vector.
     *
     * @param thread the Starlark thread for the call
     * @param desc descriptor for the StarlarkMethod-annotated method
     * @throws EvalException if the method is disabled
     */
    ArgumentProcessor(BuiltinFunction owner, StarlarkThread thread, MethodDescriptor desc)
        throws EvalException {
      super(thread);
      this.owner = owner;
      this.desc = desc;
      desc.checkEnabled(thread);
      this.parameters = desc.getParameters();
      varArgs = null;
      kwargs = null;
      paramIndex = 0;
      argIndex = 0;
      allPositionalParamsFilled = false;
      unexpectedPositionalArgCount = 0;

      int n = parameters.length;
      if (desc.acceptsExtraArgs()) {
        n++;
      }
      if (desc.acceptsExtraKwargs()) {
        n++;
      }
      if (desc.isUseStarlarkThread()) {
        n++;
      }
      this.vector = new Object[n];

      if (owner.obj instanceof String) {
        // String methods get the string as an extra argument
        // because their true receiver is StringModule.INSTANCE.
        vector[paramIndex++] = owner.obj;
      }
    }

    @Nullable
    private ParamDescriptor getNextEnabledPositionalParam() {
      while (!allPositionalParamsFilled && paramIndex < parameters.length) {
        ParamDescriptor param = parameters[paramIndex];
        if (!param.isPositional()) {
          allPositionalParamsFilled = true;
          return null;
        }
        if (param.isEnabled(thread)) {
          return param;
        }
        paramIndex++;
      }
      return null;
    }

    @Override
    public void addPositionalArg(Object value) throws EvalException {
      ParamDescriptor param = getNextEnabledPositionalParam();
      if (param != null) {
        checkParamValue(param, value);
        vector[paramIndex++] = value;
        argIndex++;
      } else if (desc.acceptsExtraArgs()) {
        if (varArgs == null) {
          varArgs = new ArrayList<>();
        }
        varArgs.add(value);
      } else {
        unexpectedPositionalArgCount++;
      }
    }

    ImmutableList<String> parameterNames() {
      return desc.parameterNames();
    }

    @Override
    public void addNamedArg(String name, Object value) throws EvalException {
      addNamedArgAt(desc.getParameterIndex(name), name, value);
    }

    void addNamedArgAt(int index, String name, Object value) throws EvalException {
      // unknown parameter?
      if (index < 0) {
        // spill to **kwargs
        if (!desc.acceptsExtraKwargs()) {
          ImmutableList<String> allNames =
              Arrays.stream(parameters)
                  .map(ParamDescriptor::getName)
                  .collect(ImmutableList.toImmutableList());
          pushCallableAndThrow(
              Starlark.errorf(
                  "%s() got unexpected keyword argument '%s'%s",
                  owner.getName(), name, SpellChecker.didYouMean(name, allNames)));
        }

        if (kwargs == null) {
          kwargs = Maps.newLinkedHashMapWithExpectedSize(1);
        }

        // duplicate named argument?
        if (kwargs.put(name, value) != null) {
          pushCallableAndThrow(
              Starlark.errorf(
                  "%s() got multiple values for keyword argument '%s'", owner.getName(), name));
        }
        return;
      }
      ParamDescriptor param = parameters[index];

      // positional-only param?
      if (!param.isNamed()) {
        // spill to **kwargs
        if (!desc.acceptsExtraKwargs()) {
          pushCallableAndThrow(
              Starlark.errorf(
                  "%s() got named argument for positional-only parameter '%s'",
                  owner.getName(), name));
        }

        if (kwargs == null) {
          kwargs = Maps.newLinkedHashMapWithExpectedSize(1);
        }

        // duplicate named argument?
        if (kwargs.put(name, value) != null) {
          pushCallableAndThrow(
              Starlark.errorf(
                  "%s() got multiple values for keyword argument '%s'", owner.getName(), name));
        }
        return;
      }

      // disabled?
      if (!param.isEnabled(thread)) {
        pushCallableAndThrow(
            Starlark.errorf(
                "in call to %s(), parameter '%s' is %s",
                owner.getName(), param.getName(), param.getDisabledErrorMessage()));
      }

      checkParamValue(param, value);

      // duplicate?
      if (vector[index] != null) {
        pushCallableAndThrow(
            Starlark.errorf("%s() got multiple values for argument '%s'", owner.getName(), name));
      }

      vector[index] = value;
    }

    private void checkParamValue(ParamDescriptor param, Object value) throws EvalException {
      List<Class<?>> allowedClasses = param.getAllowedClasses();
      if (allowedClasses == null) {
        return;
      }

      // Value must belong to one of the specified classes.
      boolean ok = false;
      for (Class<?> cls : allowedClasses) {
        if (cls.isInstance(value)) {
          ok = true;
          break;
        }
      }
      if (!ok) {
        pushCallableAndThrow(
            Starlark.errorf(
                "in call to %s(), parameter '%s' got value of type '%s', want '%s'",
                owner.getName(),
                param.getName(),
                Starlark.type(value),
                param.getTypeErrorMessage()));
      }
    }

    @Override
    public StarlarkCallable getCallable() {
      return owner;
    }

    @Override
    public Object call(StarlarkThread thread) throws EvalException, InterruptedException {
      if (unexpectedPositionalArgCount > 0) {
        if (argIndex == 0) {
          throw Starlark.errorf("%s() got unexpected positional argument", owner.getName());
        } else {
          throw Starlark.errorf(
              "%s() accepts no more than %d positional argument%s but got %d",
              owner.getName(), argIndex, plural(argIndex), argIndex + unexpectedPositionalArgCount);
        }
      }

      owner.applyDefaultsReportMissingArgs(parameters, vector);

      int i = parameters.length;
      if (desc.acceptsExtraArgs()) {
        vector[i++] =
            (varArgs == null || varArgs.isEmpty()) ? Tuple.empty() : Tuple.wrap(varArgs.toArray());
      }
      if (desc.acceptsExtraKwargs()) {
        vector[i++] =
            (kwargs == null || kwargs.isEmpty())
                ? Dict.of(thread.mutability())
                : Dict.wrap(thread.mutability(), kwargs);
      }
      if (desc.isUseStarlarkThread()) {
        vector[i++] = thread;
      }

      return desc.call(
          owner.obj instanceof String ? StringModule.INSTANCE : owner.obj,
          vector,
          thread.mutability());
    }
  }

  private void applyDefaultsReportMissingArgs(ParamDescriptor[] parameters, Object[] vector)
      throws EvalException {
    // Set default values for missing parameters,
    // and report any that are still missing.
    List<String> missingPositional = null;
    List<String> missingNamed = null;
    for (int i = 0; i < parameters.length; i++) {
      if (vector[i] == null) {
        ParamDescriptor param = parameters[i];
        vector[i] = param.getDefaultValue();
        if (vector[i] == null) {
          if (param.isPositional()) {
            if (missingPositional == null) {
              missingPositional = new ArrayList<>();
            }
            missingPositional.add(param.getName());
          } else {
            if (missingNamed == null) {
              missingNamed = new ArrayList<>();
            }
            missingNamed.add(param.getName());
          }
        }
      }
    }
    if (missingPositional != null) {
      throw Starlark.errorf(
          "%s() missing %d required positional argument%s: %s",
          getName(),
          missingPositional.size(),
          plural(missingPositional.size()),
          Joiner.on(", ").join(missingPositional));
    }
    if (missingNamed != null) {
      throw Starlark.errorf(
          "%s() missing %d required named argument%s: %s",
          getName(),
          missingNamed.size(),
          plural(missingNamed.size()),
          Joiner.on(", ").join(missingNamed));
    }
  }

  private static String plural(int n) {
    return n == 1 ? "" : "s";
  }

  private void checkParamValue(ParamDescriptor param, Object value) throws EvalException {
    List<Class<?>> allowedClasses = param.getAllowedClasses();
    if (allowedClasses == null) {
      return;
    }

    // Value must belong to one of the specified classes.
    boolean ok = false;
    for (Class<?> cls : allowedClasses) {
      if (cls.isInstance(value)) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      throw Starlark.errorf(
          "in call to %s(), parameter '%s' got value of type '%s', want '%s'",
          getName(), param.getName(), Starlark.type(value), param.getTypeErrorMessage());
    }
  }

  /**
   * A {@link BuiltinFunction} whose symbol is also a type constructor (and therefore also a reified
   * type); for example, {@code list} is used both as a function that returns list values ({@code l
   * = list((1, 2, 3))}), as a constructor for list types ({@code type T = list[int]}), and as a
   * reified type value denoting {@code list[Any]}.
   *
   * <p>For the Starlark type system, it means that a {@link BuiltinTypeFunction} symbol is both a
   * {@code Callable} and a {@code Type}.
   */
  private static final class BuiltinTypeFunction extends BuiltinFunction
      implements TypeConstructor {
    private final BuiltinTypeFunctionType type;

    private BuiltinTypeFunction(Object obj, MethodDescriptor desc) {
      super(obj, desc);
      this.type = new BuiltinTypeFunctionType(desc.getStarlarkType());
    }

    @Override
    public StarlarkType createStarlarkType(ImmutableList<TypeConstructor.Term> argsTuple)
        throws Failure {
      // The Preconditions checks could morally be done in the constructor for eagerness.
      // However, this causes the MethodDescriptors of the proxy class to be materialized
      // while initializing a Module environment using Starlark#addMethods. That's inconvenient
      // due to circular dependencies (see the bootstrapping in ParamDescriptor#evalDefault)
      // and because it complicates unit tests where these preconditions fail.
      Class<?> tcProxy = desc.getTypeConstructorProxy();
      Preconditions.checkNotNull(tcProxy);
      TypeConstructor tc = desc.getManager().getTypeConstructor(tcProxy);
      Preconditions.checkArgument(tc != null, "invalid type constructor proxy: %s", tcProxy);
      return tc.createStarlarkType(argsTuple);
    }

    @Override
    public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
      return type;
    }

    /**
     * The {@link StarlarkType} of a {@link BuiltinTypeFunction} symbol. At evaluation time, such a
     * symbol can be used both as a callable value and as (reified) type.
     */
    private static final class BuiltinTypeFunctionType extends StarlarkType {
      private final StarlarkType callableType;

      private BuiltinTypeFunctionType(StarlarkType callableType) {
        this.callableType = callableType;
      }

      @Override
      public String typeRepr() {
        return String.format("<builtin constructor %s>", callableType.typeRepr());
      }

      @Override
      public ImmutableList<StarlarkType> getSupertypes(TypeContext context) {
        return ImmutableList.of(callableType, Types.TYPE);
      }
    }
  }
}
