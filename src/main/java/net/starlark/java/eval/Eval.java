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

package net.starlark.java.eval;

import static com.google.common.base.Preconditions.checkNotNull;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Maps;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import javax.annotation.Nullable;
import net.starlark.java.spelling.SpellChecker;
import net.starlark.java.syntax.Argument;
import net.starlark.java.syntax.AssignmentStatement;
import net.starlark.java.syntax.BinaryOperatorExpression;
import net.starlark.java.syntax.CallExpression;
import net.starlark.java.syntax.CastExpression;
import net.starlark.java.syntax.Comprehension;
import net.starlark.java.syntax.ConditionalExpression;
import net.starlark.java.syntax.DefStatement;
import net.starlark.java.syntax.DictExpression;
import net.starlark.java.syntax.DotExpression;
import net.starlark.java.syntax.Ellipsis;
import net.starlark.java.syntax.Expression;
import net.starlark.java.syntax.ExpressionStatement;
import net.starlark.java.syntax.FloatLiteral;
import net.starlark.java.syntax.FlowStatement;
import net.starlark.java.syntax.ForStatement;
import net.starlark.java.syntax.Identifier;
import net.starlark.java.syntax.IfStatement;
import net.starlark.java.syntax.IndexExpression;
import net.starlark.java.syntax.IntLiteral;
import net.starlark.java.syntax.IsInstanceExpression;
import net.starlark.java.syntax.LambdaExpression;
import net.starlark.java.syntax.ListExpression;
import net.starlark.java.syntax.LoadStatement;
import net.starlark.java.syntax.Location;
import net.starlark.java.syntax.Resolver;
import net.starlark.java.syntax.ReturnStatement;
import net.starlark.java.syntax.SliceExpression;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.Statement;
import net.starlark.java.syntax.StringLiteral;
import net.starlark.java.syntax.TokenKind;
import net.starlark.java.syntax.TypeAliasStatement;
import net.starlark.java.syntax.TypeApplication;
import net.starlark.java.syntax.TypeConstructor;
import net.starlark.java.syntax.TypeTable;
import net.starlark.java.syntax.Types.CallableType;
import net.starlark.java.syntax.UnaryOperatorExpression;
import net.starlark.java.syntax.VarStatement;

final class Eval {

  private Eval() {} // uninstantiable

  // ---- entry point ----

  // Called from StarlarkFunction.call().
  static Object execFunctionBody(StarlarkThread.Frame fr, List<Statement> statements)
      throws EvalException, InterruptedException {
    fr.thread.checkInterrupt();
    if (fn(fr).isToplevel() && fr.thread.postAssignHook != null) {
      execStatementsWithPostAssignHook(fr, statements);
    } else {
      execStatementsWithoutPostAssignHook(fr, statements);
    }
    return fr.result;
  }

  private static StarlarkFunction fn(StarlarkThread.Frame fr) {
    return (StarlarkFunction) fr.fn;
  }

  /**
   * Executes top-level statements and invokes {@link StarlarkThread#postAssignHook} (or {@link
   * StarlarkFunction#export}) after assignments and function definitions to support {@code
   * BzlLoadFunction}'s export semantics.
   *
   * <p>{@link #execFunctionBody} only calls this for statements outside any function ({@code
   * isToplevel}) when a {@code postAssignHook} is set. Nested blocks ({@code if}/{@code for}
   * bodies) go through {@link #execStatementsWithoutPostAssignHook}, so their assignments are not
   * exported; the resolver rejects such blocks at top level anyway.
   */
  private static void execStatementsWithPostAssignHook(
      StarlarkThread.Frame fr, List<Statement> statements)
      throws EvalException, InterruptedException {
    for (int i = 0; i < statements.size(); i++) {
      Statement stmt = statements.get(i);
      if (exec(fr, stmt) != TokenKind.PASS) {
        return;
      }

      if (stmt instanceof AssignmentStatement assign) {
        for (Identifier id : Identifier.boundIdentifiers(assign.getLHS())) {
          Object value = fn(fr).getGlobal(id.getBinding().getIndex());
          // TODO(bazel-team): Instead of special casing StarlarkFunction, make it implement
          // StarlarkExportable.
          if (value instanceof StarlarkFunction func) {
            // Optimization: The id token of a StarlarkFunction should be based on its global
            // identifier when available. This enables an name-based lookup on deserialization.
            func.export(fr.thread, id.getName());
          } else {
            fr.thread.postAssignHook.assign(id.getName(), id.getStartLocation(), value);
          }
        }
      } else if (stmt instanceof DefStatement def) {
        Identifier id = def.getIdentifier();
        ((StarlarkFunction) fn(fr).getGlobal(id.getBinding().getIndex()))
            .export(fr.thread, id.getName());
      }
    }
  }

  private static TokenKind execStatementsWithoutPostAssignHook(
      StarlarkThread.Frame fr, List<Statement> statements)
      throws EvalException, InterruptedException {
    // Hot code path, good chance of short lists which don't justify the iterator overhead.
    for (int i = 0; i < statements.size(); i++) {
      TokenKind flow = exec(fr, statements.get(i));
      if (flow != TokenKind.PASS) {
        return flow;
      }
    }
    return TokenKind.PASS;
  }

  private static void execAssignment(StarlarkThread.Frame fr, AssignmentStatement node)
      throws EvalException, InterruptedException {
    try {
      if (node.isAugmented()) {
        execAugmentedAssignment(fr, node);
      } else {
        Object rvalue = eval(fr, node.getRHS());
        assign(fr, node.getLHS(), rvalue);
      }
    } catch (EvalException ex) {
      fr.setErrorLocation(node.getOperatorLocation());
      throw ex;
    }
  }

  private static TokenKind execFor(StarlarkThread.Frame fr, ForStatement node)
      throws EvalException, InterruptedException {
    Iterable<?> seq = evalAsIterable(fr, node.getCollection());
    // size is -1 for non-Sequence iterables, which are iterated via their Iterator.
    int size = seq instanceof Sequence<?> sequence ? sequence.size() : -1;
    if (size == 0) {
      return TokenKind.PASS;
    }
    EvalUtils.addIterator(seq);
    try {
      if (size > 0) {
        Sequence<?> sequence = (Sequence<?>) seq;
        @Nullable Object[] elems = getRawElemsArray(sequence);
        // Note: `size` is sequence size, not elems.length (elems may have allocated but unused
        // capacity).
        for (int i = 0; i < size; i++) {
          TokenKind flow = execForStep(fr, node, elems != null ? elems[i] : sequence.get(i));
          if (flow != TokenKind.PASS) {
            return flow == TokenKind.BREAK ? TokenKind.PASS : flow;
          }
        }
      } else {
        for (Object it : seq) {
          TokenKind flow = execForStep(fr, node, it);
          if (flow != TokenKind.PASS) {
            return flow == TokenKind.BREAK ? TokenKind.PASS : flow;
          }
        }
      }
    } catch (EvalException ex) {
      fr.setErrorLocation(node.getStartLocation());
      throw ex;
    } finally {
      EvalUtils.removeIterator(seq);
    }
    return TokenKind.PASS;
  }

  /**
   * Executes one iteration of a for loop. Returns PASS to stay in the loop, BREAK to finish the
   * loop, or RETURN to return from the enclosing function.
   */
  private static TokenKind execForStep(StarlarkThread.Frame fr, ForStatement node, Object it)
      throws EvalException, InterruptedException {
    assign(fr, node.getVars(), it);
    TokenKind flow = execStatementsWithoutPostAssignHook(fr, node.getBody());
    return switch (flow) {
      case PASS, CONTINUE -> {
        fr.thread.checkInterrupt();
        yield TokenKind.PASS;
      }
      case BREAK, RETURN -> flow;
      default -> throw new IllegalStateException("unreachable");
    };
  }

  /**
   * Returns the backing {@code Object[]} array of {@code seq} if it is stored directly as an array,
   * or {@code null} if elements are stored inline (singleton tuples/lists) or computed dynamically
   * (such as {@link RangeList}). Note that for {@link MutableStarlarkList}, the returned array's
   * length may exceed {@code seq.size()}.
   */
  @Nullable
  private static Object[] getRawElemsArray(Sequence<?> seq) {
    if (seq instanceof RegularTuple tuple) {
      return tuple.elems;
    } else if (seq instanceof StarlarkList<?> list
        && !(list instanceof ImmutableSingletonStarlarkList<?>)) {
      return list.elems();
    }
    return null;
  }

  private static StarlarkFunction newFunction(StarlarkThread.Frame fr, Resolver.Function rfn)
      throws EvalException, InterruptedException {
    // Evaluate default value expressions of optional parameters.
    // We use MANDATORY to indicate a required parameter
    // (not null, because defaults must be a legal tuple value, as
    // it will be constructed by the code emitted by the compiler).
    // As an optimization, we omit the prefix of MANDATORY parameters.
    Object[] defaults = null;
    int nparams =
        rfn.getParameters().size() - (rfn.hasKwargs() ? 1 : 0) - (rfn.hasVarargs() ? 1 : 0);

    StarlarkFunction fn = fn(fr);
    // Used only for dynamic type checking of parameter default values; if there are no type
    // annotations on the function's signature, there's nothing to type check.
    @Nullable CallableType annotatedFunctionType = fn.getAnnotatedChildFunctionType(rfn);
    boolean dynamicTypeCheckingEnabled =
        fr.thread
            .getSemantics()
            .getBool(StarlarkSemantics.EXPERIMENTAL_STARLARK_DYNAMIC_TYPE_CHECKING);
    for (int i = 0; i < nparams; i++) {
      Expression expr = rfn.getParameters().get(i).getDefaultValue();
      if (expr == null && defaults == null) {
        continue; // skip prefix of required parameters
      }
      if (defaults == null) {
        defaults = new Object[nparams - i];
      }
      Object defaultValue = expr == null ? StarlarkFunction.MANDATORY : eval(fr, expr);
      defaults[i - (nparams - defaults.length)] = defaultValue;

      if (dynamicTypeCheckingEnabled && annotatedFunctionType != null) {
        // Typecheck the default value
        StarlarkType parameterType = annotatedFunctionType.getParameterType(i);
        if (!TypeChecker.isValueSubtypeOf(
            defaultValue, parameterType, fr.thread.getSemantics(), fr.thread.getTypeContext())) {
          throw Starlark.errorf(
              "%s(): parameter '%s' has default value of type '%s', declares '%s'",
              rfn.getName(),
              rfn.getParameterNames().get(i),
              Starlark.getStarlarkType(defaultValue, fr.thread.getSemantics()),
              parameterType);
        }
      }
    }
    if (defaults == null) {
      defaults = EMPTY;
    }

    // Capture the cells of the function's
    // free variables from the lexical environment.
    Object[] freevars = new Object[rfn.getFreeVars().size()];
    int i = 0;
    for (Resolver.Binding bind : rfn.getFreeVars()) {
      // Unlike expr(Identifier), we want the cell itself, not its content.
      switch (bind.getScope()) {
        case FREE:
          freevars[i++] = fn(fr).getFreeVar(bind.getIndex());
          break;
        case CELL:
          freevars[i++] = fr.locals[bind.getIndex()];
          break;
        default:
          throw new IllegalStateException("unexpected: " + bind);
      }
    }

    // Nested functions use the same globalIndex as their enclosing function,
    // since both were compiled from the same Program.
    return StarlarkFunction.of(
        rfn, fn, Tuple.wrap(defaults), Tuple.wrap(freevars), fr.thread.getNextIdentityToken());
  }

  private static TokenKind execIf(StarlarkThread.Frame fr, IfStatement node)
      throws EvalException, InterruptedException {
    boolean cond = Starlark.truth(eval(fr, node.getCondition()));
    if (cond) {
      return execStatementsWithoutPostAssignHook(fr, node.getThenBlock());
    } else if (node.getElseBlock() != null) {
      return execStatementsWithoutPostAssignHook(fr, node.getElseBlock());
    }
    return TokenKind.PASS;
  }

  private static void execLoad(StarlarkThread.Frame fr, LoadStatement node) throws EvalException {
    // Has the application defined a behavior for load statements in this thread?
    StarlarkThread.Loader loader = fr.thread.getLoader();
    if (loader == null) {
      fr.setErrorLocation(node.getStartLocation());
      throw Starlark.errorf("load statements may not be executed in this thread");
    }

    // Load module.
    String moduleName = node.getImport().getValue();
    Module module = loader.load(moduleName);
    if (module == null) {
      fr.setErrorLocation(node.getStartLocation());
      throw Starlark.errorf("module '%s' not found", moduleName);
    }

    for (LoadStatement.Binding binding : node.getBindings()) {
      // Extract symbol.
      Identifier orig = binding.getOriginalName();
      Object value = module.getGlobal(orig.getName());
      if (value == null) {
        fr.setErrorLocation(orig.getStartLocation());
        throw Starlark.errorf(
            "file '%s' does not contain symbol '%s'%s",
            moduleName,
            orig.getName(),
            SpellChecker.didYouMean(orig.getName(), module.getGlobals().keySet()));
      }

      assignIdentifier(fr, binding.getLocalName(), value);
    }
  }

  private static TokenKind execReturn(StarlarkThread.Frame fr, ReturnStatement node)
      throws EvalException, InterruptedException {
    Expression result = node.getResult();
    if (result != null) {
      fr.result = eval(fr, result);
    }
    return TokenKind.RETURN;
  }

  private static TokenKind execTypeAlias(StarlarkThread.Frame fr, TypeAliasStatement node) {
    // The dynamic behavior of the type alias statement is to ignore the RHS, and to assign a
    // StarlarkValue wrapping the statically-computed type constructor (computed by TypeTagger and
    // saved in the TypeTable) to the LHS.
    @Nullable TypeTable typeTable = fn(fr).getTypeTable();
    // Assign a value to the type alias identifier only if type tagging is enabled.
    if (typeTable != null) {
      TypeConstructor typeConstructor =
          checkNotNull(typeTable.getTypeConstructor(node.getIdentifier().getBinding()));
      assignIdentifier(fr, node.getIdentifier(), TypeConstructorValue.of(typeConstructor));
    }
    return TokenKind.PASS;
  }

  private static TokenKind exec(StarlarkThread.Frame fr, Statement st)
      throws EvalException, InterruptedException {
    if (fr.dbg != null) {
      Location loc = st.getStartLocation(); // not very precise
      fr.setLocation(loc);
      fr.dbg.before(fr.thread, loc); // location is now redundant since it's in the thread
    }

    if (++fr.thread.steps >= fr.thread.stepLimit) {
      throw new EvalException("Starlark computation cancelled: too many steps");
    }

    return switch (st) {
      case AssignmentStatement assignStmt -> {
        execAssignment(fr, assignStmt);
        yield TokenKind.PASS;
      }
      case ExpressionStatement exprStmt -> {
        eval(fr, exprStmt.getExpression());
        yield TokenKind.PASS;
      }
      case FlowStatement flowStmt -> flowStmt.getFlowKind();
      case ForStatement forStmt -> execFor(fr, forStmt);
      case DefStatement def -> {
        StarlarkFunction fn = newFunction(fr, def.getResolvedFunction());
        assignIdentifier(fr, def.getIdentifier(), fn);
        yield TokenKind.PASS;
      }
      case IfStatement ifStmt -> execIf(fr, ifStmt);
      case LoadStatement loadStmt -> {
        execLoad(fr, loadStmt);
        yield TokenKind.PASS;
      }
      case ReturnStatement returnStmt -> execReturn(fr, returnStmt);
      case TypeAliasStatement typeAliasStmt -> execTypeAlias(fr, typeAliasStmt);
      case VarStatement _ -> TokenKind.PASS;
    };
  }

  /**
   * Updates the environment bindings, and possibly mutates objects, so as to assign the given value
   * to the given expression. Might not set the frame location on error.
   */
  private static void assign(StarlarkThread.Frame fr, Expression lhs, Object value)
      throws EvalException, InterruptedException {
    switch (lhs) {
      case Identifier ident -> {
        // x = ...
        assignIdentifier(fr, ident, value);
      }
      case IndexExpression index -> {
        // x[i] = ...
        Object object = eval(fr, index.getObject());
        Object key = eval(fr, index.getKey());
        EvalUtils.setIndex(object, key, value);
      }
      case ListExpression list -> {
        // a, b, c = ...
        assignSequence(fr, list.getElements(), value);
      }
      case DotExpression dot -> {
        // x.f = ...
        Object object = eval(fr, dot.getObject());
        String field = dot.getField().getName();
        try {
          EvalUtils.setField(object, field, value);
        } catch (EvalException ex) {
          fr.setErrorLocation(dot.getDotLocation());
          throw ex;
        }
      }
      default -> {
        // Not possible for resolved ASTs.
        throw Starlark.errorf("cannot assign to '%s'", lhs);
      }
    }
  }

  private static void assignIdentifier(StarlarkThread.Frame fr, Identifier id, Object value) {
    Resolver.Binding bind = id.getBinding();
    switch (bind.getScope()) {
      case LOCAL -> fr.locals[bind.getIndex()] = value;
      case CELL -> ((StarlarkFunction.Cell) fr.locals[bind.getIndex()]).x = value;
      case GLOBAL -> {
        StarlarkFunction fn = fn(fr);
        fn.setGlobal(bind.getIndex(), value);
        @Nullable TypeTable typeTable = fn.getTypeTable();
        if (typeTable != null && typeTable.toplevelUsesTypeSyntax()) {
          fn.setGlobalDeclaredType(bind.getIndex(), typeTable.getGlobalDeclaredType(bind));
        }
      }
      default -> throw new IllegalStateException(bind.getScope().toString());
    }
  }

  /**
   * Recursively assigns an iterable value to a non-empty sequence of assignable expressions. Might
   * not set frame location on error.
   */
  private static void assignSequence(StarlarkThread.Frame fr, List<Expression> lhs, Object x)
      throws EvalException, InterruptedException {
    int nlhs = lhs.size();
    // Read all elements before assigning to any target: evaluating a target, as in
    // `d[l.pop()], y = l`, may mutate x. Tuples, such as those produced by zip, enumerate and
    // dict.items, are immutable, so their elements can be read without a copy.
    if (x instanceof Tuple tuple) {
      checkUnpackLength(tuple.size(), nlhs);
      for (int i = 0; i < nlhs; i++) {
        assign(fr, lhs.get(i), tuple.get(i));
      }
      return;
    }
    int len = Starlark.len(x);
    if (len < 0 || x instanceof String) { // strings are not iterable
      throw Starlark.errorf(
          "got '%s' in sequence assignment (want %d-element sequence)", Starlark.type(x), nlhs);
    }
    // Checked before copying so that a large sequence such as range(1 << 30) fails without
    // being materialized.
    checkUnpackLength(len, nlhs);
    Object[] elems = Starlark.toArray(x);
    for (int i = 0; i < nlhs; i++) {
      assign(fr, lhs.get(i), elems[i]);
    }
  }

  private static void checkUnpackLength(int len, int nlhs) throws EvalException {
    if (len != nlhs) {
      throw Starlark.errorf(
          "too %s values to unpack (got %d, want %d)", len < nlhs ? "few" : "many", len, nlhs);
    }
  }

  // Might not set frame location on error.
  private static void execAugmentedAssignment(StarlarkThread.Frame fr, AssignmentStatement stmt)
      throws EvalException, InterruptedException {
    Expression lhs = stmt.getLHS();
    TokenKind op = stmt.getOperator();
    Expression rhs = stmt.getRHS();

    if (lhs instanceof Identifier ident) {
      // x op= y    (lhs must be evaluated only once)
      Object x = eval(fr, lhs);
      Object y = eval(fr, rhs);
      Object z;
      try {
        z = inplaceBinaryOp(fr, op, x, y);
      } catch (EvalException ex) {
        fr.setErrorLocation(stmt.getOperatorLocation());
        throw ex;
      }
      assignIdentifier(fr, ident, z);

    } else if (lhs instanceof IndexExpression index) {
      // object[index] op= y
      // The object and key should be evaluated only once, so we don't use lhs.eval().
      Object object = eval(fr, index.getObject());
      Object key = eval(fr, index.getKey());
      Object x = EvalUtils.index(fr.thread, object, key);
      // Evaluate rhs after lhs.
      Object y = eval(fr, rhs);
      Object z;
      try {
        z = inplaceBinaryOp(fr, op, x, y);
      } catch (EvalException ex) {
        fr.setErrorLocation(stmt.getOperatorLocation());
        throw ex;
      }
      try {
        EvalUtils.setIndex(object, key, z);
      } catch (EvalException ex) {
        fr.setErrorLocation(stmt.getOperatorLocation());
        throw ex;
      }

    } else if (lhs instanceof DotExpression dot) {
      // object.field op= y  (lhs must be evaluated only once)
      Object object = eval(fr, dot.getObject());
      String field = dot.getField().getName();
      try {
        Object x = Starlark.getattr(fr.thread, object, field, /* defaultValue= */ null);
        Object y = eval(fr, rhs);
        Object z;
        try {
          z = inplaceBinaryOp(fr, op, x, y);
        } catch (EvalException ex) {
          fr.setErrorLocation(stmt.getOperatorLocation());
          throw ex;
        }
        EvalUtils.setField(object, field, z);
      } catch (EvalException ex) {
        fr.setErrorLocation(dot.getDotLocation());
        throw ex;
      }

    } else {
      // Not possible for resolved ASTs.
      fr.setErrorLocation(stmt.getOperatorLocation());
      throw Starlark.errorf("cannot perform augmented assignment on '%s'", lhs);
    }
  }

  @SuppressWarnings("unchecked")
  private static Object inplaceBinaryOp(StarlarkThread.Frame fr, TokenKind op, Object x, Object y)
      throws EvalException {
    switch (op) {
      case PLUS:
        // list += iterable  behaves like  list.extend(iterable)
        // TODO(b/141263526): following Python, allow list+=iterable (but not list+iterable).
        if (x instanceof StarlarkList<?> xList && y instanceof StarlarkList<?> yList) {
          xList.extend((StarlarkIterable) yList);
          return xList;
        }
        break;

      case PIPE:
        if (x instanceof Dict && y instanceof Map) {
          // dict |= map merges the contents of the second operand (usually a dict) into the first.
          @SuppressWarnings("unchecked")
          Dict<Object, Object> xDict = (Dict<Object, Object>) x;
          @SuppressWarnings("unchecked")
          Map<Object, Object> yMap = (Map<Object, Object>) y;
          xDict.putEntries(yMap);
          return xDict;
        } else if (x instanceof StarlarkSet<?> xSet && y instanceof Set<?> ySet) {
          // set |= set merges the contents of the second operand into the first.
          xSet.update(Tuple.of(ySet));
          return xSet;
        }
        break;

      case AMPERSAND:
        if (x instanceof StarlarkSet<?> xSet && y instanceof Set<?> ySet) {
          // set &= set replaces the first set with the intersection of the two sets.
          xSet.intersectionUpdate(Tuple.of(ySet));
          return xSet;
        }
        break;

      case CARET:
        if (x instanceof StarlarkSet<?> xSet && y instanceof Set<?> ySet) {
          // set ^= set replaces the first set with the symmetric difference of the two sets.
          xSet.symmetricDifferenceUpdate(ySet);
          return xSet;
        }
        break;

      case MINUS:
        if (x instanceof StarlarkSet<?> xSet && y instanceof Set<?> ySet) {
          // set -= set removes all elements of the second set from the first set.
          xSet.differenceUpdate(Tuple.of(ySet));
          return xSet;
        }
        break;

      default: // fall through
    }
    return EvalUtils.binaryOp(op, x, y, fr.thread);
  }

  // ---- expressions ----

  private static void countExpression(StarlarkThread.Frame fr) throws EvalException {
    if (++fr.thread.steps >= fr.thread.stepLimit) {
      throw new EvalException("Starlark computation cancelled: too many steps");
    }
  }

  private static Object eval(StarlarkThread.Frame fr, Expression expr)
      throws EvalException, InterruptedException {
    countExpression(fr);

    // The switch cases have been split into separate functions
    // to reduce the stack usage during recursion, which is
    // especially important in practice for deeply nested a+...+z
    // expressions; see b/153764542.
    return switch (expr) {
      case BinaryOperatorExpression binop -> evalBinaryOperator(fr, binop);
      case Comprehension comp -> evalComprehension(fr, comp);
      case ConditionalExpression cond -> evalConditional(fr, cond);
      case DictExpression dict -> evalDict(fr, dict);
      case DotExpression dot -> evalDot(fr, dot);
      case CallExpression call -> evalCall(fr, call);
      case CastExpression cast -> eval(fr, cast.getValue());
      case IsInstanceExpression _ -> {
        fr.setErrorLocation(expr.getStartLocation());
        throw new EvalException("isinstance() is not yet supported");
      }
      case Identifier id -> evalIdentifier(fr, id);
      case IndexExpression index -> evalIndex(fr, index);
      case IntLiteral intLit -> {
        // TODO(adonovan): opt: avoid allocation by saving
        // the StarlarkInt in the IntLiteral (a temporary hack
        // until we use a compiled representation).
        Number n = intLit.getValue();
        if (n instanceof Integer nInt) {
          yield StarlarkInt.of(nInt);
        } else if (n instanceof Long nLong) {
          yield StarlarkInt.of(nLong);
        } else {
          yield StarlarkInt.of((BigInteger) n);
        }
      }
      case FloatLiteral floatLit -> StarlarkFloat.of(floatLit.getValue());
      case LambdaExpression lambda -> newFunction(fr, lambda.getResolvedFunction());
      case ListExpression list -> evalList(fr, list);
      case SliceExpression slice -> evalSlice(fr, slice);
      case StringLiteral str -> str.getValue();
      case UnaryOperatorExpression unop -> evalUnaryOperator(fr, unop);
      // Ellipsis and TypeApplication only appear in type expressions and should be unreachable from
      // evaluated code.
      case Ellipsis _, TypeApplication _ ->
          throw new IllegalArgumentException(
              "unexpected expression: " + expr.getClass().getSimpleName());
    };
  }

  private static Object evalBinaryOperator(StarlarkThread.Frame fr, BinaryOperatorExpression binop)
      throws EvalException, InterruptedException {
    Object x;
    if (binop.getY() instanceof StringLiteral suffix
        && binop.getOperator() == TokenKind.PLUS
        && binop.getX() instanceof BinaryOperatorExpression left
        && left.getOperator() == TokenKind.PLUS) {
      countExpression(fr);
      Object first = eval(fr, left.getX());
      Object second = eval(fr, left.getY());
      // Avoid copying the prefix twice. Charge both expression steps even though
      // neither the inner string addition nor the literal goes through eval.
      if (first instanceof String a && second instanceof String b) {
        countExpression(fr);
        return a + b + suffix.getValue();
      }
      x = applyBinary(fr, left, first, second);
    } else {
      x = eval(fr, binop.getX());
    }
    // AND and OR require short-circuit evaluation.
    switch (binop.getOperator()) {
      case AND:
        return Starlark.truth(x) ? eval(fr, binop.getY()) : x;
      case OR:
        return Starlark.truth(x) ? x : eval(fr, binop.getY());
      default:
        return applyBinary(fr, binop, x, eval(fr, binop.getY()));
    }
  }

  private static Object applyBinary(
      StarlarkThread.Frame fr, BinaryOperatorExpression binop, Object x, Object y)
      throws EvalException {
    try {
      return EvalUtils.binaryOp(binop.getOperator(), x, y, fr.thread);
    } catch (EvalException ex) {
      fr.setErrorLocation(binop.getOperatorLocation());
      throw ex;
    }
  }

  private static Object evalConditional(StarlarkThread.Frame fr, ConditionalExpression cond)
      throws EvalException, InterruptedException {
    Object v = eval(fr, cond.getCondition());
    return eval(fr, Starlark.truth(v) ? cond.getThenCase() : cond.getElseCase());
  }

  private static Object evalDict(StarlarkThread.Frame fr, DictExpression dictexpr)
      throws EvalException, InterruptedException {
    LinkedHashMap<Object, Object> map =
        Maps.newLinkedHashMapWithExpectedSize(dictexpr.getEntries().size());
    for (DictExpression.Entry entry : dictexpr.getEntries()) {
      Object k = eval(fr, entry.getKey());
      Object v = eval(fr, entry.getValue());
      try {
        Starlark.checkHashable(k);
      } catch (EvalException ex) {
        fr.setErrorLocation(entry.getColonLocation());
        throw ex;
      }
      if (map.put(k, v) != null) {
        fr.setErrorLocation(entry.getColonLocation());
        throw Starlark.errorf(
            "dictionary expression has duplicate key: %s",
            Starlark.repr(k, fr.thread.getSemantics()));
      }
    }
    Mutability mu = fr.thread.mutability();
    return mu.isFrozen() ? CompactImmutableDict.copyOf(map) : Dict.wrap(mu, map);
  }

  private static Object evalDot(StarlarkThread.Frame fr, DotExpression dot)
      throws EvalException, InterruptedException {
    Object object = eval(fr, dot.getObject());
    String name = dot.getField().getName();
    try {
      return Starlark.getattr(fr.thread, object, name, /* defaultValue= */ null);
    } catch (EvalException ex) {
      fr.setErrorLocation(dot.getDotLocation());
      throw ex;
    }
  }

  private static Object evalCall(StarlarkThread.Frame fr, CallExpression call)
      throws EvalException, InterruptedException {
    fr.thread.checkInterrupt();

    Object fn = eval(fr, call.getFunction());

    StarlarkCallable callable = Starlark.getStarlarkCallable(fr.thread, fn);
    ImmutableList<Argument> arguments = call.getArguments();
    int numPositionalArguments = call.getNumPositionalArguments();
    if (arguments.size() == numPositionalArguments) {
      return evalPositionalOnlyCall(fr, callable, call, arguments, numPositionalArguments);
    }
    return evalWithKeywordsOrUnpacking(fr, callable, call, arguments, numPositionalArguments);
  }

  private static Object evalWithKeywordsOrUnpacking(
      StarlarkThread.Frame fr,
      StarlarkCallable callable,
      CallExpression call,
      ImmutableList<Argument> arguments,
      int numPositionalArguments)
      throws EvalException, InterruptedException {
    // Starlark arguments are ordered: positionals < keywords < *args < **kwargs.
    //
    // This is stricter than Python2, which doesn't constrain keywords wrt *args,
    // but this ensures that the effects of evaluation of Starlark arguments occur
    // in source order.
    //
    // Starlark does not support Python3's multiple *args and **kwargs
    // nor freer ordering, such as f(a, *list, *list, **dict, **dict, b=1).
    // Supporting it would complicate a compiler, and produce effects out of order.
    // Also, Python's argument ordering rules are complex and the errors sometimes cryptic.

    // StarStar and Star args are guaranteed to be last, if they occur.
    int numNonStarArgs = arguments.size();
    Argument.StarStar starstar = null;
    if (numNonStarArgs > 0 && arguments.get(numNonStarArgs - 1) instanceof Argument.StarStar) {
      starstar = (Argument.StarStar) arguments.get(numNonStarArgs - 1);
      numNonStarArgs--;
    }
    Argument.Star star = null;
    if (numNonStarArgs > 0 && arguments.get(numNonStarArgs - 1) instanceof Argument.Star) {
      star = (Argument.Star) arguments.get(numNonStarArgs - 1);
      numNonStarArgs--;
    }
    // Inv: numNonStarArgs = |positional| + |named|

    if (star == null
        && starstar == null
        && callable instanceof StarlarkFunction function
        && numPositionalArguments <= function.getNumOrdinaryParameters()
        && !fr.thread.getSemantics().getBool(
            StarlarkSemantics.EXPERIMENTAL_STARLARK_DYNAMIC_TYPE_CHECKING)) {
      var layout = call.getKeywordLayout(
          function.getParameterNames(), function.rfn.getNumNonResidualParameters());
      Object[] locals = layout != null ? prepareLocals(fr.thread, function, layout, arguments.size()) : null;
      if (locals != null) {
        Location loc = call.getLparenLocation();
        fr.setLocation(loc);
        for (int i = 0; i < arguments.size(); i++) {
          locals[layout.position(i)] = eval(fr, arguments.get(i).getValue());
        }
        fr.setLocation(loc);
        try {
          return Starlark.invokePositional(fr.thread, function, locals, true, -1);
        } catch (EvalException ex) {
          fr.setErrorLocation(loc);
          throw ex;
        }
      }
    }

    StarlarkCallable.ArgumentProcessor argumentProcessor =
        Starlark.requestArgumentProcessor(fr.thread, callable);

    // Set the location of the call before the first calls to argumentProcessor.add*Arg().
    Location loc = call.getLparenLocation();
    fr.setLocation(loc);

    // f(expr) -- positional args
    int i;
    for (i = 0; i < numPositionalArguments; i++) {
      Argument arg = arguments.get(i);
      argumentProcessor.addPositionalArg(eval(fr, arg.getValue()));
    }

    // Only the index lookup is reusable for a Java builtin. The ordinary binder
    // still checks availability, types and duplicates in source order.
    if (argumentProcessor instanceof BuiltinFunction.ArgumentProcessor builtin
        && star == null && starstar == null) {
      var names = builtin.parameterNames();
      var layout = call.getKeywordLayout(names, names.size());
      if (layout != null) {
        for (; i < numNonStarArgs; i++) {
          Argument arg = arguments.get(i);
          builtin.addNamedArgAt(layout.position(i), arg.getName(), eval(fr, arg.getValue()));
        }
      }
    }
    // f(id=expr) -- named args
    for (; i < numNonStarArgs; i++) {
      Argument arg = arguments.get(i);
      argumentProcessor.addNamedArg(arg.getName(), eval(fr, arg.getValue()));
    }

    // f(*args) -- varargs
    if (star != null) {
      Object value = eval(fr, star.getValue());
      if (!(value instanceof StarlarkIterable<?> iter)) {
        fr.setErrorLocation(star.getStartLocation());
        throw Starlark.errorf("argument after * must be an iterable, not %s", Starlark.type(value));
      }
      for (Object o : iter) {
        argumentProcessor.addPositionalArg(o);
      }
    }

    // f(**kwargs)
    if (starstar != null) {
      Object value = eval(fr, starstar.getValue());
      // Unlike *args, we don't have a Starlark-specific mapping interface to check for in **kwargs,
      // so check for Java's Map instead.
      if (!(value instanceof Map<?, ?> kwargs)) {
        fr.setErrorLocation(starstar.getStartLocation());
        throw Starlark.errorf("argument after ** must be a dict, not %s", Starlark.type(value));
      }
      for (Map.Entry<?, ?> e : kwargs.entrySet()) {
        if (!(e.getKey() instanceof String eKey)) {
          fr.setErrorLocation(starstar.getStartLocation());
          throw Starlark.errorf("keywords must be strings, not %s", Starlark.type(e.getKey()));
        }
        argumentProcessor.addNamedArg(eKey, e.getValue());
      }
    }

    // Set the location of the call again after the argument values were evaluated.
    // Argument values that contain callable invocations may have changed the location.
    fr.setLocation(loc);

    try {
      return Starlark.callViaArgumentProcessor(fr.thread, callable, argumentProcessor);
    } catch (EvalException ex) {
      fr.setErrorLocation(loc);
      throw ex;
    }
  }

  // Defaults belong to the function instance, not to the call site. Fall back before
  // evaluating any argument if a mandatory parameter is absent.
  @Nullable
  private static Object[] prepareLocals(
      StarlarkThread thread, StarlarkFunction function, CallExpression.KeywordLayout layout, int supplied) {
    Object[] locals = thread.takeLocals(function.rfn.getLocals().size());
    int count = function.rfn.getNumNonResidualParameters();
    for (int i = supplied; i < count; ++i) {
      int index = layout.position(i);
      Object value = function.getDefaultValue(index);
      if (value == null) {
        return null;
      }
      locals[index] = value;
    }
    if (function.hasVarargs()) {
      locals[count++] = Tuple.empty();
    }
    if (function.hasKwargs()) {
      locals[count] = Dict.of(thread.mutability());
    }
    return locals;
  }

  private static Object evalPositionalOnlyCall(
      StarlarkThread.Frame fr,
      StarlarkCallable callable,
      CallExpression call,
      ImmutableList<Argument> arguments,
      int numPositionalArguments)
      throws EvalException, InterruptedException {
    if (callable instanceof BuiltinFunction builtin
        && builtin.acceptsDirectCall(numPositionalArguments)) {
      // Starlark values are non-null, so null marks an omitted argument.
      Object first = eval(fr, arguments.get(0).getValue());
      Object second = numPositionalArguments > 1 ? eval(fr, arguments.get(1).getValue()) : null;
      Object third = numPositionalArguments > 2 ? eval(fr, arguments.get(2).getValue()) : null;
      Location loc = call.getLparenLocation();
      fr.setLocation(loc);
      try {
        return Starlark.invokePositional(
            fr.thread, callable, EMPTY, false, -1, first, second, third);
      } catch (EvalException ex) {
        fr.setErrorLocation(loc);
        throw ex;
      }
    }
    // An argument may itself be a call of the same shape. Let it finish
    // before taking the buffer so it can be reused by the outer call.
    Object first = numPositionalArguments == 0 ? null : eval(fr, arguments.get(0).getValue());
    Object[] positional =
        callable instanceof StarlarkFunction fn
            ? fn.tryDirectLocals(fr.thread, numPositionalArguments, numPositionalArguments)
            : null;
    boolean direct = positional != null;
    int builtinSize =
        callable instanceof BuiltinFunction builtin ? builtin.vectorSize(numPositionalArguments) : -1;
    int offset = 0;
    if (builtinSize >= 0) {
      positional = new Object[builtinSize];
      offset = ((BuiltinFunction) callable).receiverOffset();
    } else if (!direct) {
      positional = numPositionalArguments == 0 ? EMPTY : new Object[numPositionalArguments];
    }
    if (numPositionalArguments != 0) {
      positional[offset] = first;
    }
    for (int i = 1; i < numPositionalArguments; i++) {
      Argument arg = arguments.get(i);
      Object value = eval(fr, arg.getValue());
      positional[offset + i] = value;
    }

    Location loc = call.getLparenLocation(); // (Location is prematerialized)
    fr.setLocation(loc);
    try {
      return Starlark.invokePositional(
          fr.thread, callable, positional, direct, builtinSize < 0 ? -1 : numPositionalArguments);
    } catch (EvalException ex) {
      fr.setErrorLocation(loc);
      throw ex;
    }
  }

  private static Object evalIdentifier(StarlarkThread.Frame fr, Identifier id)
      throws EvalException, InterruptedException {
    Resolver.Binding bind = id.getBinding();
    Object result;
    switch (bind.getScope()) {
      case LOCAL:
        result = fr.locals[bind.getIndex()];
        break;
      case CELL:
        result = ((StarlarkFunction.Cell) fr.locals[bind.getIndex()]).x;
        break;
      case FREE:
        result = fn(fr).getFreeVar(bind.getIndex()).x;
        break;
      case GLOBAL:
        result = fn(fr).getGlobal(bind.getIndex());
        break;
      case PREDECLARED:
      case UNIVERSAL:
        result = fn(fr).externalBindings[bind.getIndex()];
        if (result == null && bind.getScope() == Resolver.Scope.PREDECLARED) {
          result = fn(fr).getModule().getPredeclared(id.getName());
        }
        break;
      default:
        throw new IllegalStateException(bind.toString());
    }
    if (result == null) {
      fr.setErrorLocation(id.getStartLocation());
      throw Starlark.errorf(
          "%s variable '%s' is referenced before assignment.", bind.getScope(), id.getName());
    }
    return result;
  }

  private static Object evalIndex(StarlarkThread.Frame fr, IndexExpression index)
      throws EvalException, InterruptedException {
    Object object = eval(fr, index.getObject());
    Object key = eval(fr, index.getKey());
    try {
      return EvalUtils.index(fr.thread, object, key);
    } catch (EvalException ex) {
      fr.setErrorLocation(index.getLbracketLocation());
      throw ex;
    }
  }

  private static Object evalList(StarlarkThread.Frame fr, ListExpression expr)
      throws EvalException, InterruptedException {
    int n = expr.getElements().size();
    Object[] array = new Object[n];
    for (int i = 0; i < n; i++) {
      array[i] = eval(fr, expr.getElements().get(i));
    }
    return expr.isTuple() ? Tuple.wrap(array) : StarlarkList.wrap(fr.thread.mutability(), array);
  }

  private static Object evalSlice(StarlarkThread.Frame fr, SliceExpression slice)
      throws EvalException, InterruptedException {
    Object x = eval(fr, slice.getObject());
    Object start = slice.getStart() == null ? Starlark.NONE : eval(fr, slice.getStart());
    Object stop = slice.getStop() == null ? Starlark.NONE : eval(fr, slice.getStop());
    Object step = slice.getStep() == null ? Starlark.NONE : eval(fr, slice.getStep());
    try {
      return Starlark.slice(fr.thread.mutability(), x, start, stop, step);
    } catch (EvalException ex) {
      fr.setErrorLocation(slice.getLbracketLocation());
      throw ex;
    }
  }

  private static Object evalUnaryOperator(StarlarkThread.Frame fr, UnaryOperatorExpression unop)
      throws EvalException, InterruptedException {
    Object x = eval(fr, unop.getX());
    try {
      return EvalUtils.unaryOp(unop.getOperator(), x);
    } catch (EvalException ex) {
      fr.setErrorLocation(unop.getStartLocation());
      throw ex;
    }
  }

  private static Object evalComprehension(StarlarkThread.Frame fr, Comprehension comp)
      throws EvalException, InterruptedException {
    if (!comp.isDict()
        && comp.getClauses().size() == 1
        && comp.getClauses().get(0) instanceof Comprehension.For only) {
      return evalSimpleComprehension(fr, only, (Expression) comp.getBody());
    }
    LinkedHashMap<Object, Object> map =
        comp.isDict() ? Maps.newLinkedHashMapWithExpectedSize(1) : null;
    List<Object> list = comp.isDict() ? null : new ArrayList<>(0);

    // The Lambda class serves as a recursive lambda closure.
    class Lambda {
      // execClauses(index) recursively executes the clauses starting at index,
      // and finally evaluates the body and adds its value to the result.
      void execClauses(int index) throws EvalException, InterruptedException {
        fr.thread.checkInterrupt();

        // recursive case: one or more clauses
        if (index < comp.getClauses().size()) {
          Comprehension.Clause clause = comp.getClauses().get(index);
          if (clause instanceof Comprehension.For forClause) {

            Iterable<?> seq = evalAsIterable(fr, forClause.getIterable());
            EvalUtils.addIterator(seq);
            try {
              for (Object elem : seq) {
                assign(fr, forClause.getVars(), elem);
                execClauses(index + 1);
              }
            } catch (EvalException ex) {
              fr.setErrorLocation(forClause.getStartLocation());
              throw ex;
            } finally {
              EvalUtils.removeIterator(seq);
            }

          } else {
            Comprehension.If ifClause = (Comprehension.If) clause;
            if (Starlark.truth(eval(fr, ifClause.getCondition()))) {
              execClauses(index + 1);
            }
          }
          return;
        }

        // base case: evaluate body and add to result.
        if (map != null) {
          DictExpression.Entry body = (DictExpression.Entry) comp.getBody();
          Object k = eval(fr, body.getKey());
          try {
            Starlark.checkHashable(k);
            Object v = eval(fr, body.getValue());
            map.put(k, v);
          } catch (EvalException ex) {
            fr.setErrorLocation(body.getColonLocation());
            throw ex;
          }
        } else {
          list.add(eval(fr, ((Expression) comp.getBody())));
        }
      }
    }
    new Lambda().execClauses(0);

    Mutability mu = fr.thread.mutability();
    if (!comp.isDict()) {
      return StarlarkList.wrap(mu, list.toArray());
    }
    return mu.isFrozen() ? CompactImmutableDict.copyOf(map) : Dict.wrap(mu, map);
  }

  // Without a filter or inner loop, a tuple or list yields one output per input.
  // Preserve the interrupt checks and iterator mutation guard of the general visitor.
  private static Object evalSimpleComprehension(
      StarlarkThread.Frame fr, Comprehension.For clause, Expression body)
      throws EvalException, InterruptedException {
    fr.thread.checkInterrupt();
    Iterable<?> seq = evalAsIterable(fr, clause.getIterable());
    EvalUtils.addIterator(seq);
    try {
      if (seq instanceof StarlarkList<?> || seq instanceof Tuple) {
        Object[] values = new Object[((Sequence<?>) seq).size()];
        int i = 0;
        for (Object elem : seq) {
          assign(fr, clause.getVars(), elem);
          fr.thread.checkInterrupt();
          values[i++] = eval(fr, body);
        }
        return StarlarkList.wrap(fr.thread.mutability(), values);
      }
      List<Object> values = new ArrayList<>(0);
      for (Object elem : seq) {
        assign(fr, clause.getVars(), elem);
        fr.thread.checkInterrupt();
        values.add(eval(fr, body));
      }
      return StarlarkList.wrap(fr.thread.mutability(), values.toArray());
    } catch (EvalException ex) {
      fr.setErrorLocation(clause.getStartLocation());
      throw ex;
    } finally {
      EvalUtils.removeIterator(seq);
    }
  }

  /**
   * Evaluates an expression to an iterable Starlark value and returns an {@code Iterable} view of
   * it. If evaluation fails or the value is not iterable, throws {@code EvalException} and sets the
   * error location to the expression's start.
   */
  private static Iterable<?> evalAsIterable(StarlarkThread.Frame fr, Expression expr)
      throws EvalException, InterruptedException {
    Object o = eval(fr, expr);
    try {
      return Starlark.toIterable(o);
    } catch (EvalException ex) {
      fr.setErrorLocation(expr.getStartLocation());
      throw ex;
    }
  }

  private static final Object[] EMPTY = {};
}
