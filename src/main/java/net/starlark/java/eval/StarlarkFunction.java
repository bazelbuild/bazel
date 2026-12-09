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

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.base.Joiner;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Maps;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import javax.annotation.Nullable;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.eval.StarlarkThread.Frame;
import net.starlark.java.spelling.SpellChecker;
import net.starlark.java.syntax.CallExpression;
import net.starlark.java.syntax.DotExpression;
import net.starlark.java.syntax.Identifier;
import net.starlark.java.syntax.Location;
import net.starlark.java.syntax.NodeVisitor;
import net.starlark.java.syntax.Resolver;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.StringLiteral;
import net.starlark.java.syntax.TypeTable;
import net.starlark.java.syntax.Types;

/** A StarlarkFunction is a function value created by a Starlark {@code def} statement. */
@StarlarkBuiltin(
    name = "function",
    category = "core",
    doc = "The type of functions declared in Starlark.")
public sealed class StarlarkFunction implements StarlarkCallable {

  final Resolver.Function rfn;
  // Types of functions with annotated signatures in this module (and therefore always excluding
  // <toplevel> or <expr>), indexed by their Resolver.Function#getFunctionId(). The size of the
  // array may be smaller than the number of functions in the file. Any function whose ID is not
  // represented in the array, or whose entry is null, should be considered to have all parameters
  // and return type as Any (see Types#allAnyFunction). The array itself is null if type tagging was
  // not enabled; and empty if no function in the module has a signature with type annotations.
  @Nullable private final Types.CallableType[] annotatedFunctionTypes;
  private final Module module; // a function closes over its defining module

  // Index in Module.globals of ith Program global (Resolver.Binding(GLOBAL).index).
  // See explanation at Starlark.execFileProgram.
  final int[] globalIndex;

  // Default values of optional parameters.
  // Indices correspond to the subsequence of parameters after the initial
  // required parameters and before *args/**kwargs.
  // Contain MANDATORY for the required keyword-only parameters.
  private final Tuple defaultValues;

  // Cells (shared locals) of enclosing functions.
  // Indexed by Resolver.Binding(FREE).index values.
  private final Tuple freevars;

  // A stable identifier for this function instance.
  //
  // This may be mutated by export.
  private SymbolGenerator.Symbol<?> token;

  /** Creates a new StarlarkFunction for an ordinary function (not <toplevel> or <expr>). */
  static StarlarkFunction of(
      Resolver.Function rfn,
      StarlarkFunction outerFn,
      Tuple defaultValues,
      Tuple freevars,
      SymbolGenerator.Symbol<?> token) {
    checkState(!rfn.isToplevel());
    return new StarlarkFunction(
        rfn,
        outerFn.annotatedFunctionTypes,
        outerFn.module,
        outerFn.globalIndex,
        defaultValues,
        freevars,
        token);
  }

  /** Creates a new StarlarkFunction for <toplevel> or <expr>. */
  static StarlarkFunction ofToplevel(
      Resolver.Function rfn,
      @Nullable TypeTable typeTable,
      Module module,
      int[] globalIndex,
      SymbolGenerator.Symbol<?> token) {
    checkState(rfn.isToplevel());
    return new Toplevel(rfn, typeTable, module, globalIndex, token);
  }

  private StarlarkFunction(
      Resolver.Function rfn,
      @Nullable Types.CallableType[] annotatedFunctionTypes,
      Module module,
      int[] globalIndex,
      Tuple defaultValues,
      Tuple freevars,
      SymbolGenerator.Symbol<?> token) {
    this.rfn = rfn;
    this.annotatedFunctionTypes = annotatedFunctionTypes;
    this.module = module;
    this.globalIndex = globalIndex;
    this.defaultValues = defaultValues;
    this.freevars = freevars;
    this.token = token;
  }

  // Sets a global variable, given its index in this function's compiled Program.
  void setGlobal(int progIndex, Object value) {
    module.setGlobalByIndex(globalIndex[progIndex], value);
  }

  void setGlobalDeclaredType(int progIndex, StarlarkType type) {
    module.setGlobalTypeByIndex(globalIndex[progIndex], type);
  }

  // Gets the value of a global variable, given its index in this function's compiled Program.
  @Nullable
  Object getGlobal(int progIndex) {
    return module.getGlobalByIndex(globalIndex[progIndex]);
  }

  boolean isToplevel() {
    return rfn.isToplevel();
  }

  /** Whether this function is defined at the top level of a file. */
  public boolean isGlobal() {
    return module.getGlobal(getName()) == this;
  }

  @Override
  public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
    if (annotatedFunctionTypes == null) {
      return Types.ANY;
    }
    Types.CallableType annotated = getAnnotatedFunctionType();
    return annotated != null ? annotated : Types.allAnyFunction(rfn);
  }

  @Nullable
  private Types.CallableType getAnnotatedFunctionType() {
    int id = rfn.getFunctionId();
    return annotatedFunctionTypes != null && id < annotatedFunctionTypes.length
        ? annotatedFunctionTypes[id]
        : null;
  }

  /**
   * If this function is <toplevel> or <expr>, returns the file's {@link TypeTable} if type checking
   * is enabled, or null if type checking is disabled.
   *
   * @throws IllegalStateException if this function is not <toplevel> or <expr>
   */
  @Nullable
  TypeTable getTypeTable() {
    throw new IllegalStateException("Only the toplevel function stores the file's TypeTable");
  }

  @Nullable
  @VisibleForTesting
  Types.CallableType[] getAnnotatedFunctionTypes() {
    return annotatedFunctionTypes;
  }

  /**
   * Returns the Starlark type of an inner function having an annotated signature and instantiated
   * by this function's evaluation, or null if type tagging was disabled or the inner function's
   * signature doesn't have type annotations.
   */
  @Nullable
  Types.CallableType getAnnotatedChildFunctionType(Resolver.Function childRfn) {
    int id = childRfn.getFunctionId();
    return annotatedFunctionTypes != null && id < annotatedFunctionTypes.length
        ? annotatedFunctionTypes[id]
        : null;
  }

  // TODO(adonovan): many functions would be simpler if
  // parameterNames excluded the *args and **kwargs parameters,
  // (whose names are immaterial to the callee anyway). Do that.
  // Also, reject getDefaultValue for varargs and kwargs.

  /**
   * Returns the default value of the ith parameter ({@code 0 <= i < getParameterNames().size()}),
   * or null if the parameter is required. Residual parameters, if any, are always last, and have no
   * default value.
   */
  @Nullable
  public Object getDefaultValue(int i) {
    if (i < 0 || i >= rfn.getParameters().size()) {
      throw new IndexOutOfBoundsException();
    }
    int nparams = getNumNonResidualParameters();
    int prefix = nparams - defaultValues.size();
    if (i < prefix) {
      return null; // implicit prefix of mandatory parameters
    }
    if (i < nparams) {
      Object v = defaultValues.get(i - prefix);
      return v == MANDATORY ? null : v;
    }
    return null; // *args or *kwargs
  }

  /**
   * Returns the names of this function's parameters.
   *
   * <p>The first {@code getNumOrdinaryParameters()} parameters in the returned list are ordinary
   * (non-residual, non-keyword-only); the following {@code getNumKeywordOnlyParameters()} are
   * keyword-only; and the residual {@code *args} and {@code **kwargs} parameters, if any, are
   * always last.
   */
  public ImmutableList<String> getParameterNames() {
    return rfn.getParameterNames();
  }

  /**
   * Returns the fields read directly from a parameter, or null if the parameter escapes. A
   * captured, passed, or otherwise indirectly accessed parameter needs the whole object.
   */
  @Nullable
  public ImmutableList<String> getParameterFields(int index) {
    if (index < 0 || index >= getNumOrdinaryParameters() || Debug.debugger.get() != null) {
      return null;
    }
    Resolver.Binding binding = rfn.getLocals().get(index);
    if (binding.getScope() != Resolver.Scope.LOCAL) {
      return null;
    }
    ParameterFieldVisitor visitor = new ParameterFieldVisitor(binding);
    visitor.visitBlock(rfn.getBody());
    return visitor.escapes ? null : ImmutableList.copyOf(visitor.fields);
  }

  private static final class ParameterFieldVisitor extends NodeVisitor {
    private final Resolver.Binding binding;
    private final java.util.LinkedHashSet<String> fields = new java.util.LinkedHashSet<>();
    private boolean escapes;

    ParameterFieldVisitor(Resolver.Binding binding) {
      this.binding = binding;
    }

    @Override
    public void visit(Identifier id) {
      if (id.getBinding() == binding) {
        escapes = true;
      }
    }

    @Override
    public void visit(CallExpression call) {
      // A shadowed builtin, a dynamic field name or an unpacked call can inspect the whole value.
      if (call.getFunction() instanceof Identifier fn
          && fn.getBinding() != null
          && fn.getBinding().getScope() == Resolver.Scope.UNIVERSAL
          && (fn.getName().equals("getattr") || fn.getName().equals("hasattr"))
          && call.getNumPositionalArguments() >= 2
          && call.getArguments().get(0).getValue() instanceof Identifier id
          && id.getBinding() == binding
          && call.getArguments().get(1).getValue() instanceof StringLiteral field) {
        fields.add(field.getValue());
        // Defaults are evaluated even when the requested field exists.
        for (int i = 2; i < call.getArguments().size(); i++) {
          visit(call.getArguments().get(i));
        }
        return;
      }
      super.visit(call);
    }

    @Override
    public void visit(DotExpression dot) {
      if (dot.getObject() instanceof Identifier id && id.getBinding() == binding) {
        fields.add(dot.getField().getName());
      } else {
        super.visit(dot);
      }
    }
  }

  /** Returns the number of ordinary (non-residual, non-keyword-only) parameters. */
  public int getNumOrdinaryParameters() {
    return rfn.getNumOrdinaryParameters();
  }

  /** Returns the number of non-residual keyword-only parameters. */
  public int getNumKeywordOnlyParameters() {
    return rfn.numKeywordOnlyParams();
  }

  private int getNumNonResidualParameters() {
    return rfn.getNumNonResidualParameters();
  }

  /**
   * Reports whether this function has a residual positional arguments parameter, {@code def
   * f(*args)}.
   */
  public boolean hasVarargs() {
    return rfn.hasVarargs();
  }

  /**
   * Reports whether this function has a residual keyword arguments parameter, {@code def
   * f(**kwargs)}.
   */
  public boolean hasKwargs() {
    return rfn.hasKwargs();
  }

  /** Returns the location of the function's defining identifier. */
  @Override
  public Location getLocation() {
    return rfn.getLocation();
  }

  /**
   * Returns the name of the function, or "lambda" if anonymous. Implicit functions (those not
   * created by a def statement), may have names such as "<toplevel>" or "<expr>".
   */
  @Override
  public String getName() {
    return rfn.getName();
  }

  /**
   * Returns the value denoted by the function's doc string literal (trimmed if necessary), or null
   * if absent.
   */
  @Nullable
  public String getDocumentation() {
    String documentation = rfn.getDocumentation();
    return documentation != null ? Starlark.trimDocString(documentation) : null;
  }

  public Module getModule() {
    return module;
  }

  @Override
  public StarlarkCallable.ArgumentProcessor requestArgumentProcessor(StarlarkThread thread) {
    return new ArgumentProcessor(this, thread);
  }

  Cell getFreeVar(int index) {
    return (Cell) freevars.get(index);
  }

  void export(StarlarkThread thread, String name) {
    // Checks that thread is the one that defines the StarlarkFunction. It's possible for one
    // StarlarkFunction to be exported in different places.
    if (!token.getOwner().equals(thread.getOwner())) {
      return;
    }
    if (token.isGlobal()) {
      // Keeps only the first token if the same function is exported under multiple aliases.
      return;
    }
    token = token.exportAs(name);
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    // TODO(adonovan): use the file name instead. But that's a breaking Bazel change.
    Object clientData = module.getClientData();

    printer.append("<function " + getName());
    if (clientData != null) {
      printer.append(" from " + clientData);
    }
    printer.append(">");
  }

  private static String plural(int n) {
    return n == 1 ? "" : "s";
  }

  @Override
  public String toString() {
    StringBuilder out = new StringBuilder();
    out.append(getName());
    out.append('(');
    String sep = "";
    // TODO(adonovan): include *, ** tokens.
    for (String param : getParameterNames()) {
      out.append(sep).append(param);
      sep = ", ";
    }
    out.append(')');
    return out.toString();
  }

  public SymbolGenerator.Symbol<?> getToken() {
    return token;
  }

  @Override
  public int hashCode() {
    return token.hashCode();
  }

  @Override
  public boolean equals(Object obj) {
    if (obj == this) {
      return true;
    }
    if (!(obj instanceof StarlarkFunction)) {
      return false;
    }
    return token.equals(((StarlarkFunction) obj).token);
  }

  @Override
  public boolean isImmutable() {
    // Only correct because closures are not yet supported.
    return true;
  }

  // The MANDATORY sentinel indicates a slot in the defaultValues
  // tuple corresponding to a required parameter.
  // It is not visible to Java or Starlark code.
  static final Object MANDATORY = new Mandatory();

  private static class Mandatory implements StarlarkValue {}

  // A Cell is a local variable shared between an inner and an outer function.
  // It is a StarlarkValue because it is a stack operand and a Tuple element,
  // but it is not visible to Java or Starlark code.
  static final class Cell implements StarlarkValue {
    Object x;

    Cell(Object x) {
      this.x = x;
    }
  }

  // Checks the positional and named arguments to ensure they match the signature. It returns a new
  // array of effective parameter values corresponding to the parameters of the signature. The
  // returned array has size of locals and is directly pushed to the stack.
  // Newly allocated values (e.g. a **kwargs dict) use the Mutability mu.
  //
  // If the function has optional parameters, their default values are supplied by getDefaultValue.
  private static final class ArgumentProcessor extends StarlarkCallable.ArgumentProcessor {

    // This is the general schema of a function:
    //
    //   def f(p1, p2=dp2, p3=dp3, *args, k1, k2=dk2, k3, **kwargs)
    //
    // The p parameters are non-kwonly, and may be specified positionally.
    // The k parameters are kwonly, and must be specified by name.
    // The defaults tuple is (dp2, dp3, MANDATORY, dk2, MANDATORY).
    // The missing prefix (p1) is assumed to be all MANDATORY.
    //
    // Arguments are processed as follows:
    // - positional arguments are bound to a prefix of [p1, p2, p3].
    // - surplus positional arguments are bound to *args.
    // - keyword arguments are bound to any of {p1, p2, p3, k1, k2, k3};
    //   duplicate bindings are rejected.
    // - surplus keyword arguments are bound to **kwargs.
    // - defaults are bound to each parameter from p2 to k3 if no value was set.
    //   default values come from the tuple above.
    //   It is an error if the defaults tuple entry for an unset parameter is MANDATORY.

    private final StarlarkFunction owner;
    // Number of positional args that were set by the caller and bound to ordinary params (in other
    // words, not counting surplus positional args that were spilled to *args, and not counting
    // positional params that weren't set via args but were instead filled with defaults).
    private int numNonSurplusPositionalArgs;
    // Local variable array for the function's call frame. It has the following layout:
    //
    // * The first owner.getNumOrdinaryParameters() entries are values of ordinary parameters
    //   * The first numNonSurplusPositionalArgs entries contain positional args, set by
    //     addPositionalArg()
    //   * The remaining entries contain keyword args (set by addNamedArg()) or default
    //     values (set by applyDefaultsReportMissingArgs())
    // * The next owner.getNumKeywordOnlyParameters() entries are values of keyword-only parameters,
    //   which may be either keyword args (set by addNamedArg()) or default values (set by
    //   applyDefaultsReportMissingArgs())
    // * An optional entry for *args - present if and only if the function takes varargs (set by
    //   bindSurplusPositionalArgsToVarArgs())
    // * An optional entry for **kwargs - present if and only if the function takes kwargs (set by
    //   addNamedArg())
    // * The remaining entries hold values of the function body's variables - these are left
    //   uninitialized by ArgumentProcessor, and will be set in the process of evaluating the
    //   function body.
    private final Object[] locals;
    // unexpectedNamedArgs serves as accumulator for named arguments that can't be bound to any of
    // the function's parameters or to **kwargs. It is used to error-report all unexpected named
    // args, not just the first one that was encountered.
    @Nullable private List<String> unexpectedNamedArgs;
    // varArgs and kwargs are used to collect the respective arguments before transforming them into
    // Starlark values and binding them to the right slots in the locals array.
    @Nullable private ArrayList<Object> varArgs;
    @Nullable private LinkedHashMap<String, Object> kwargs;

    ArgumentProcessor(StarlarkFunction owner, StarlarkThread thread) {
      super(thread);
      this.owner = owner;
      this.locals = new Object[owner.rfn.getLocals().size()];
      this.numNonSurplusPositionalArgs = 0;
      this.unexpectedNamedArgs = null;
      this.varArgs = null;
      this.kwargs = null;
    }

    @Override
    public StarlarkCallable getCallable() {
      return owner;
    }

    private int getKwargsIndex() {
      return owner.rfn.hasKwargs() ? owner.rfn.getParameters().size() - 1 : -1;
    }

    private int getVarArgsIndex() {
      if (owner.rfn.hasVarargs()) {
        int index = owner.rfn.getParameters().size();
        return owner.rfn.hasKwargs() ? index - 2 : index - 1;
      }
      return -1;
    }

    private void addUnexpectedNamedArg(String keyword) {
      if (unexpectedNamedArgs == null) {
        unexpectedNamedArgs = new ArrayList<>();
      }
      unexpectedNamedArgs.add(keyword);
    }

    private void checkUnexpectedNamedArgs() throws EvalException {
      if (unexpectedNamedArgs != null) {
        // Give a spelling hint if there is exactly one.
        // More than that suggests the wrong function was called.
        throw Starlark.errorf(
            "%s() got unexpected keyword argument%s: %s%s",
            owner.getName(),
            plural(unexpectedNamedArgs.size()),
            Joiner.on(", ").join(unexpectedNamedArgs),
            unexpectedNamedArgs.size() == 1
                ? SpellChecker.didYouMean(
                    unexpectedNamedArgs.get(0),
                    owner.getParameterNames().subList(0, owner.getNumNonResidualParameters()))
                : "");
      }
    }

    private void applyDefaultsReportMissingArgs() throws EvalException {
      // Apply defaults and report errors for missing required arguments.
      // Inv: all params below positionalCount were bound (by bindPositionalArgsToLocals()).
      int numParams = owner.getNumNonResidualParameters();
      Tuple defaultValues = owner.defaultValues;
      int firstDefault = numParams - defaultValues.size(); // first default
      List<String> missingPositional = null;
      List<String> missingKwonly = null;
      for (int i = numNonSurplusPositionalArgs; i < numParams; i++) {
        // provided?
        if (locals[i] != null) {
          continue;
        }

        // optional?
        if (i >= firstDefault) {
          Object dflt = defaultValues.get(i - firstDefault);
          if (dflt != MANDATORY) {
            locals[i] = dflt;
            continue;
          }
        }

        // missing
        if (i < owner.getNumOrdinaryParameters()) {
          if (missingPositional == null) {
            missingPositional = new ArrayList<>();
          }
          missingPositional.add(owner.getParameterNames().get(i));
        } else {
          if (missingKwonly == null) {
            missingKwonly = new ArrayList<>();
          }
          missingKwonly.add(owner.getParameterNames().get(i));
        }
      }
      if (missingPositional != null) {
        throw Starlark.errorf(
            "%s() missing %d required positional argument%s: %s",
            owner.getName(),
            missingPositional.size(),
            plural(missingPositional.size()),
            Joiner.on(", ").join(missingPositional));
      }
      if (missingKwonly != null) {
        throw Starlark.errorf(
            "%s() missing %d required keyword-only argument%s: %s",
            owner.getName(),
            missingKwonly.size(),
            plural(missingKwonly.size()),
            Joiner.on(", ").join(missingKwonly));
      }
    }

    @Override
    public void addPositionalArg(Object value) throws EvalException {
      if (numNonSurplusPositionalArgs < owner.getNumOrdinaryParameters()) {
        locals[numNonSurplusPositionalArgs++] = value;
      } else if (owner.rfn.hasVarargs()) {
        if (varArgs == null) {
          varArgs = new ArrayList<>();
        }
        varArgs.add(value);
      } else {
        // This indicates an error condition which is then checked in call().
        numNonSurplusPositionalArgs++;
      }
    }

    private void setKwargToLocal(int index, Object value, String name) throws EvalException {
      if (locals[index] != null) {
        throwDoubleDefinedKeywordArg(name);
      }
      locals[index] = value;
    }

    private void throwDoubleDefinedKeywordArg(String name) throws EvalException {
      pushCallableAndThrow(
          Starlark.errorf("%s() got multiple values for parameter '%s'", owner.getName(), name));
    }

    @Override
    public void addNamedArg(String name, Object value) throws EvalException {
      int formalIndex = owner.getParameterNames().indexOf(name);
      if (0 <= formalIndex && formalIndex < owner.getNumNonResidualParameters()) {
        setKwargToLocal(formalIndex, value, name);
      } else {
        if (owner.rfn.hasKwargs()) {
          if (kwargs == null) {
            kwargs = Maps.newLinkedHashMapWithExpectedSize(1);
          }
          Object oldValue = kwargs.put(name, value);
          if (oldValue != null) {
            throwDoubleDefinedKeywordArg(name);
          }
        } else {
          addUnexpectedNamedArg(name);
        }
      }
    }

    @Override
    public Object call(StarlarkThread thread) throws EvalException, InterruptedException {
      // Check positional args count
      int numOrdinaryParams = owner.getNumOrdinaryParameters();
      if (numNonSurplusPositionalArgs > numOrdinaryParams) {
        if (numOrdinaryParams > 0) {
          throw Starlark.errorf(
              "%s() accepts no more than %d positional argument%s but got %d",
              owner.getName(),
              numOrdinaryParams,
              plural(numOrdinaryParams),
              numNonSurplusPositionalArgs);
        } else {
          throw Starlark.errorf(
              "%s() does not accept positional arguments, but got %d",
              owner.getName(), numNonSurplusPositionalArgs);
        }
      }
      checkUnexpectedNamedArgs();
      Resolver.Function rfn = owner.rfn;
      if (rfn.hasVarargs()) {
        locals[getVarArgsIndex()] =
            varArgs == null
                ? Tuple.empty()
                : varArgs.size() == 1
                    ? Tuple.of(varArgs.getFirst())
                    : Tuple.wrap(varArgs.toArray());
      }
      if (rfn.hasKwargs()) {
        locals[getKwargsIndex()] =
            kwargs == null ? Dict.of(thread.mutability()) : Dict.wrap(thread.mutability(), kwargs);
      }

      boolean dynamicTyping =
          thread
              .getSemantics()
              .getBool(StarlarkSemantics.EXPERIMENTAL_STARLARK_DYNAMIC_TYPE_CHECKING);

      // Used only for dynamic type checking of argument values; if null, there's nothing to type
      // check.
      Types.CallableType functionType = dynamicTyping ? owner.getAnnotatedFunctionType() : null;
      if (functionType != null) {
        for (int i = 0; i < functionType.getNumNonResidualParameters(); i++) {
          if (locals[i] == null) {
            continue; // the default value is already type checked
          }
          StarlarkType parameterType = functionType.getParameterType(i);
          if (!TypeChecker.isValueSubtypeOf(
              locals[i], parameterType, thread.getSemantics(), thread.getTypeContext())) {
            throw Starlark.errorf(
                "in call to %s(), parameter '%s' got value of type '%s', want '%s'",
                owner.getName(),
                owner.getParameterNames().get(i),
                Starlark.getStarlarkType(locals[i], thread.getSemantics()),
                parameterType);
          }
        }
        // TODO(ilist@): typecheck *args and **kwargs, once we have more than primitive types
      }

      applyDefaultsReportMissingArgs();
      // Spill indicated locals to cells
      for (int index : rfn.getCellIndices()) {
        locals[index] = new Cell(locals[index]);
      }

      // Check recursion
      if (!thread.isRecursionAllowed() && thread.isRecursiveCall(owner)) {
        throw Starlark.errorf("function '%s' called recursively", owner.getName());
      }

      Frame fr = thread.frame(0);
      fr.locals = locals;
      Object returnValue = Eval.execFunctionBody(fr, rfn.getBody());

      // Return value dynamic type check, if enabled.
      if (functionType != null) {
        if (!TypeChecker.isValueSubtypeOf(
            returnValue,
            functionType.getReturnType(),
            thread.getSemantics(),
            thread.getTypeContext())) {
          throw Starlark.errorf(
              "%s(): returns value of type '%s', declares '%s'",
              owner.getName(),
              Starlark.getStarlarkType(returnValue, thread.getSemantics()),
              functionType.getReturnType());
        }
      }

      return returnValue;
    }
  }

  private static final class Toplevel extends StarlarkFunction {
    @Nullable private final TypeTable typeTable;

    private Toplevel(
        Resolver.Function rfn,
        @Nullable TypeTable typeTable,
        Module module,
        int[] globalIndex,
        SymbolGenerator.Symbol<?> token) {
      checkArgument(rfn.isToplevel());
      super(
          rfn,
          typeTable == null ? null : typeTable.getAnnotatedFunctionTypes(),
          module,
          globalIndex,
          /* defaultValues= */ Tuple.empty(),
          /* freevars= */ Tuple.empty(),
          token);
      this.typeTable = typeTable;
    }

    @Override
    public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
      if (typeTable != null) {
        Types.CallableType type = typeTable.getType(rfn);
        if (type != null) {
          return type;
        }
      }
      return Types.ANY;
    }

    @Nullable
    @Override
    TypeTable getTypeTable() {
      return typeTable;
    }
  }
}
