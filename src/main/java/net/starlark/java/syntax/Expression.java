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
package net.starlark.java.syntax;

/**
 * Base class for all expression nodes in the AST.
 *
 * <p>The only expressions permitted on the left-hand side of an assignment (such as 'lhs=rhs' or
 * 'for lhs in expr') are identifiers, dot expressions (x.y), list expressions ([expr, ...]), tuple
 * expressions ((expr, ...)), or parenthesized variants of those. In particular and unlike Python,
 * slice expressions and starred expressions cannot appear on the LHS. TODO(bazel-team): Add support
 * for assigning to slices (e.g. a[2:6] = [3]).
 */
public abstract sealed class Expression extends Node
    permits BinaryOperatorExpression,
        CallExpression,
        CastExpression,
        Comprehension,
        ConditionalExpression,
        DictExpression,
        DotExpression,
        Ellipsis,
        FloatLiteral,
        Identifier,
        IndexExpression,
        IntLiteral,
        IsInstanceExpression,
        LambdaExpression,
        ListExpression,
        SliceExpression,
        StringLiteral,
        TypeApplication,
        UnaryOperatorExpression {

  // The values returned by kind(), one per concrete expression class.
  public static final int BINARY_OPERATOR = 0;
  public static final int CALL = 1;
  public static final int CAST = 2;
  public static final int COMPREHENSION = 3;
  public static final int CONDITIONAL = 4;
  public static final int DICT_EXPR = 5;
  public static final int DOT = 6;
  public static final int ELLIPSIS = 7;
  public static final int FLOAT_LITERAL = 8;
  public static final int IDENTIFIER = 9;
  public static final int INDEX = 10;
  public static final int INT_LITERAL = 11;
  public static final int ISINSTANCE = 12;
  public static final int LAMBDA = 13;
  public static final int LIST_EXPR = 14;
  public static final int SLICE = 15;
  public static final int STRING_LITERAL = 16;
  public static final int TYPE_APPLICATION = 17;
  public static final int UNARY_OPERATOR = 18;

  // The kind in the low KIND_BITS bits and, for subclasses that use packedOffset(), an offset in
  // the remaining bits. Subclasses without spare padding store one of their offsets here so that
  // the kind doesn't increase their size.
  private final int kindAndOffset;

  Expression(FileLocations locs) {
    super(locs);
    this.kindAndOffset = kindOf(this);
  }

  /** Also stores an offset that subclasses can retrieve with {@link #packedOffset}. */
  Expression(FileLocations locs, int offset) {
    super(locs);
    this.kindAndOffset = packKindAndOffset(kindOf(this), offset);
  }

  private static int kindOf(Expression expr) {
    return switch (expr) {
      case BinaryOperatorExpression _ -> BINARY_OPERATOR;
      case CallExpression _ -> CALL;
      case CastExpression _ -> CAST;
      case Comprehension _ -> COMPREHENSION;
      case ConditionalExpression _ -> CONDITIONAL;
      case DictExpression _ -> DICT_EXPR;
      case DotExpression _ -> DOT;
      case Ellipsis _ -> ELLIPSIS;
      case FloatLiteral _ -> FLOAT_LITERAL;
      case Identifier _ -> IDENTIFIER;
      case IndexExpression _ -> INDEX;
      case IntLiteral _ -> INT_LITERAL;
      case IsInstanceExpression _ -> ISINSTANCE;
      case LambdaExpression _ -> LAMBDA;
      case ListExpression _ -> LIST_EXPR;
      case SliceExpression _ -> SLICE;
      case StringLiteral _ -> STRING_LITERAL;
      case TypeApplication _ -> TYPE_APPLICATION;
      case UnaryOperatorExpression _ -> UNARY_OPERATOR;
    };
  }

  /**
   * Returns the constant of this class that identifies the concrete class of this expression.
   *
   * <p>A switch on the kind is much cheaper than a pattern switch over the subclasses of {@code
   * Expression}, which C2 compiles to a chain of type checks that computes a case index, followed
   * by a second switch on that index. Use it in the interpreter's hot paths.
   */
  public final int kind() {
    return kindAndOffset & KIND_MASK;
  }

  /** Returns the offset passed to the constructor. */
  final int packedOffset() {
    return kindAndOffset >>> KIND_BITS;
  }

  /** Parses an expression. */
  public static Expression parse(ParserInput input, FileOptions options)
      throws SyntaxError.Exception {
    return Parser.parseExpression(input, options);
  }

  /** Parses an expression with default options. */
  public static Expression parse(ParserInput input) throws SyntaxError.Exception {
    return parse(input, FileOptions.DEFAULT);
  }

  /**
   * Parses a type expression.
   *
   * @param options parsing options; note that {@link FileOptions#allowStarlarkTypeSyntax} doesn't
   *     need to be set - this method supports Starlark types implicitly.
   */
  public static Expression parseTypeExpression(ParserInput input, FileOptions options)
      throws SyntaxError.Exception {
    return Parser.parseTypeExpression(input, options);
  }

  /** Parses a type expression with default options. */
  public static Expression parseTypeExpression(ParserInput input) throws SyntaxError.Exception {
    return parseTypeExpression(input, FileOptions.DEFAULT);
  }
}
