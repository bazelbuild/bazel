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
import net.starlark.java.syntax.Expression;
import net.starlark.java.syntax.ExpressionStatement;
import net.starlark.java.syntax.FloatLiteral;
import net.starlark.java.syntax.FlowStatement;
import net.starlark.java.syntax.ForStatement;
import net.starlark.java.syntax.Identifier;
import net.starlark.java.syntax.IfStatement;
import net.starlark.java.syntax.IndexExpression;
import net.starlark.java.syntax.IntLiteral;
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

    // Plain instanceof checks in order of decreasing frequency, as a pattern switch compiles to a
    // chain of type checks that computes a case index, followed by a second switch on that index.
    // Unlike expressions, statements don't store their kind, as that would add a field to
    // ExpressionStatement.
    if (st instanceof ExpressionStatement exprStmt) {
      eval(fr, exprStmt.getExpression());
      return TokenKind.PASS;
    } else if (st instanceof AssignmentStatement assignStmt) {
      execAssignment(fr, assignStmt);
      return TokenKind.PASS;
    } else if (st instanceof IfStatement ifStmt) {
      return execIf(fr, ifStmt);
    } else if (st instanceof ReturnStatement returnStmt) {
      return execReturn(fr, returnStmt);
    } else if (st instanceof ForStatement forStmt) {
      return execFor(fr, forStmt);
    } else if (st instanceof FlowStatement flowStmt) {
      return flowStmt.getFlowKind();
    } else if (st instanceof DefStatement def) {
      StarlarkFunction fn = newFunction(fr, def.getResolvedFunction());
      assignIdentifier(fr, def.getIdentifier(), fn);
      return TokenKind.PASS;
    } else if (st instanceof LoadStatement loadStmt) {
      execLoad(fr, loadStmt);
      return TokenKind.PASS;
    } else if (st instanceof TypeAliasStatement typeAliasStmt) {
      return execTypeAlias(fr, typeAliasStmt);
    } else if (st instanceof VarStatement) {
      return TokenKind.PASS;
    }
    throw new IllegalStateException("unexpected statement: " + st.getClass().getSimpleName());
  }

  /**
   * Updates the environment bindings, and possibly mutates objects, so as to assign the given value
   * to the given expression. Might not set the frame location on error.
   */
  private static void assign(StarlarkThread.Frame fr, Expression lhs, Object value)
      throws EvalException, InterruptedException {
    switch (lhs.kind()) {
      case Expression.IDENTIFIER -> {
        // x = ...
        assignIdentifier(fr, (Identifier) lhs, value);
      }
      case Expression.INDEX -> {
        // x[i] = ...
        IndexExpression index = (IndexExpression) lhs;
        Object object = eval(fr, index.getObject());
        Object key = eval(fr, index.getKey());
        EvalUtils.setIndex(object, key, value);
      }
      case Expression.LIST_EXPR -> {
        // a, b, c = ...
        assignSequence(fr, ((ListExpression) lhs).getElements(), value);
      }
      case Expression.DOT -> {
        // x.f = ...
        DotExpression dot = (DotExpression) lhs;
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
    // TODO(adonovan): lock/unlock rhs during iteration so that
    // assignments fail when the left side aliases the right,
    // which is a tricky case in Python assignment semantics.
    int nrhs = Starlark.len(x);
    int nlhs = lhs.size();
    if (nrhs < 0 || x instanceof String) { // strings are not iterable
      throw Starlark.errorf(
          "got '%s' in sequence assignment (want %d-element sequence)", Starlark.type(x), nlhs);
    }
    Iterable<?> rhs = Starlark.toIterable(x);
    if (nlhs != nrhs) {
      throw Starlark.errorf(
          "too %s values to unpack (got %d, want %d)", nrhs < nlhs ? "few" : "many", nrhs, nlhs);
    }
    int i = 0;
    for (Object item : rhs) {
      assign(fr, lhs.get(i), item);
      i++;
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

  private static Object eval(StarlarkThread.Frame fr, Expression expr)
      throws EvalException, InterruptedException {
    if (++fr.thread.steps >= fr.thread.stepLimit) {
      throw new EvalException("Starlark computation cancelled: too many steps");
    }

    // The switch cases have been split into separate functions
    // to reduce the stack usage during recursion, which is
    // especially important in practice for deeply nested a+...+z
    // expressions; see b/153764542.
    //
    // A switch on the kind is much cheaper than a pattern switch over the subclasses of Expression,
    // which compiles to a chain of type checks that computes a case index, followed by a second
    // switch on that index.
    return switch (expr.kind()) {
      case Expression.BINARY_OPERATOR -> evalBinaryOperator(fr, (BinaryOperatorExpression) expr);
      case Expression.COMPREHENSION -> evalComprehension(fr, (Comprehension) expr);
      case Expression.CONDITIONAL -> evalConditional(fr, (ConditionalExpression) expr);
      case Expression.DICT_EXPR -> evalDict(fr, (DictExpression) expr);
      case Expression.DOT -> evalDot(fr, (DotExpression) expr);
      case Expression.CALL -> evalCall(fr, (CallExpression) expr);
      case Expression.CAST -> eval(fr, ((CastExpression) expr).getValue());
      case Expression.ISINSTANCE -> {
        fr.setErrorLocation(expr.getStartLocation());
        throw new EvalException("isinstance() is not yet supported");
      }
      case Expression.IDENTIFIER -> evalIdentifier(fr, (Identifier) expr);
      case Expression.INDEX -> evalIndex(fr, (IndexExpression) expr);
      case Expression.INT_LITERAL -> {
        // TODO(adonovan): opt: avoid allocation by saving
        // the StarlarkInt in the IntLiteral (a temporary hack
        // until we use a compiled representation).
        Number n = ((IntLiteral) expr).getValue();
        if (n instanceof Integer nInt) {
          yield StarlarkInt.of(nInt);
        } else if (n instanceof Long nLong) {
          yield StarlarkInt.of(nLong);
        } else {
          yield StarlarkInt.of((BigInteger) n);
        }
      }
      case Expression.FLOAT_LITERAL -> StarlarkFloat.of(((FloatLiteral) expr).getValue());
      case Expression.LAMBDA -> newFunction(fr, ((LambdaExpression) expr).getResolvedFunction());
      case Expression.LIST_EXPR -> evalList(fr, (ListExpression) expr);
      case Expression.SLICE -> evalSlice(fr, (SliceExpression) expr);
      case Expression.STRING_LITERAL -> ((StringLiteral) expr).getValue();
      case Expression.UNARY_OPERATOR -> evalUnaryOperator(fr, (UnaryOperatorExpression) expr);
      // Ellipsis and TypeApplication only appear in type expressions and should be unreachable from
      // evaluated code.
      case Expression.ELLIPSIS, Expression.TYPE_APPLICATION ->
          throw new IllegalArgumentException(
              "unexpected expression: " + expr.getClass().getSimpleName());
      default -> throw new IllegalStateException("unexpected expression kind: " + expr.kind());
    };
  }

  private static Object evalBinaryOperator(StarlarkThread.Frame fr, BinaryOperatorExpression binop)
      throws EvalException, InterruptedException {
    Object x = eval(fr, binop.getX());
    // AND and OR require short-circuit evaluation.
    switch (binop.getOperator()) {
      case AND:
        return Starlark.truth(x) ? eval(fr, binop.getY()) : x;
      case OR:
        return Starlark.truth(x) ? x : eval(fr, binop.getY());
      default:
        Object y = eval(fr, binop.getY());
        try {
          return EvalUtils.binaryOp(binop.getOperator(), x, y, fr.thread);
        } catch (EvalException ex) {
          fr.setErrorLocation(binop.getOperatorLocation());
          throw ex;
        }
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
    ImmutableList<Argument> arguments = call.getArguments();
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

    StarlarkCallable callable = Starlark.getStarlarkCallable(fr.thread, fn);
    int numPositionalArguments = call.getNumPositionalArguments();

    if (numNonStarArgs == numPositionalArguments // no named args
        && star == null
        && starstar == null) {
      return evalPositionalOnlyCall(fr, callable, call, arguments, numPositionalArguments);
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

  private static Object evalPositionalOnlyCall(
      StarlarkThread.Frame fr,
      StarlarkCallable callable,
      CallExpression call,
      ImmutableList<Argument> arguments,
      int numPositionalArguments)
      throws EvalException, InterruptedException {
    Object[] positional = numPositionalArguments == 0 ? EMPTY : new Object[numPositionalArguments];
    int i;
    for (i = 0; i < numPositionalArguments; i++) {
      Argument arg = arguments.get(i);
      Object value = eval(fr, arg.getValue());
      positional[i] = value;
    }

    Location loc = call.getLparenLocation(); // (Location is prematerialized)
    fr.setLocation(loc);
    try {
      return Starlark.positionalOnlyCall(fr.thread, callable, positional);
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
        result = fn(fr).getModule().getPredeclared(id.getName());
        break;
      case UNIVERSAL:
        result = Starlark.UNIVERSE.get(id.getName());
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
