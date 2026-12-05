// Copyright 2026 The Bazel Authors. All rights reserved.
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

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.HashSet;
import java.util.Set;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests of {@link Expression#kind} and the offsets stored alongside it. */
@RunWith(JUnit4.class)
public final class ExpressionKindTest {

  @Test
  public void kindConstants_distinctAndOnePerSubclass() throws Exception {
    Set<Integer> kinds = new HashSet<>();
    for (Field field : Expression.class.getFields()) {
      if (Modifier.isStatic(field.getModifiers()) && field.getType() == int.class) {
        int kind = field.getInt(null);
        assertWithMessage(field.getName()).that(kind).isAtLeast(0);
        assertWithMessage(field.getName()).that(kind).isAtMost(Node.KIND_MASK);
        assertWithMessage(field.getName()).that(kinds.add(kind)).isTrue();
      }
    }
    assertThat(kinds).hasSize(Expression.class.getPermittedSubclasses().length);
  }

  @Test
  public void kindOfParsedExpressions() throws Exception {
    assertKind("a + b", Expression.BINARY_OPERATOR, BinaryOperatorExpression.class);
    assertKind("f(x)", Expression.CALL, CallExpression.class);
    assertKind("[x for x in y]", Expression.COMPREHENSION, Comprehension.class);
    assertKind("a if b else c", Expression.CONDITIONAL, ConditionalExpression.class);
    assertKind("{1: 2}", Expression.DICT_EXPR, DictExpression.class);
    assertKind("a.b", Expression.DOT, DotExpression.class);
    assertKind("1.5", Expression.FLOAT_LITERAL, FloatLiteral.class);
    assertKind("a", Expression.IDENTIFIER, Identifier.class);
    assertKind("a[b]", Expression.INDEX, IndexExpression.class);
    assertKind("1", Expression.INT_LITERAL, IntLiteral.class);
    assertKind("lambda: 1", Expression.LAMBDA, LambdaExpression.class);
    assertKind("[1]", Expression.LIST_EXPR, ListExpression.class);
    assertKind("a[1:2]", Expression.SLICE, SliceExpression.class);
    assertKind("'s'", Expression.STRING_LITERAL, StringLiteral.class);
    assertKind("-a", Expression.UNARY_OPERATOR, UnaryOperatorExpression.class);
  }

  @Test
  public void packedOffsets_largeOffsetsArePreserved() throws Exception {
    // Offsets far beyond the bits used by the kind.
    String padding = " ".repeat(1 << 20);
    String source = "(" + padding + "-a.b({1: 'x'}, [c for c in d], 2))";
    int start = 1 + padding.length(); // offset of '-'

    UnaryOperatorExpression unary =
        (UnaryOperatorExpression) Expression.parse(ParserInput.fromLines(source));
    assertThat(unary.getStartOffset()).isEqualTo(start);
    CallExpression call = (CallExpression) unary.getX();
    DotExpression dot = (DotExpression) call.getFunction();
    assertThat(dot.getObject().getStartOffset()).isEqualTo(start + 1);
    // Columns are 1-based.
    assertThat(dot.getDotLocation().column()).isEqualTo(start + 2 + 1);
    DictExpression dict = (DictExpression) call.getArguments().get(0).getValue();
    assertThat(dict.getStartOffset()).isEqualTo(start + 5);
    StringLiteral string = (StringLiteral) dict.getEntries().get(0).getValue();
    assertThat(string.getStartOffset()).isEqualTo(start + 9);
    Comprehension comp = (Comprehension) call.getArguments().get(1).getValue();
    assertThat(comp.getStartOffset()).isEqualTo(start + 15);
    IntLiteral two = (IntLiteral) call.getArguments().get(2).getValue();
    assertThat(two.getStartOffset()).isEqualTo(start + 31);
    assertThat(call.getEndOffset()).isEqualTo(start + 33);
  }

  private static void assertKind(String source, int kind, Class<? extends Expression> cls)
      throws Exception {
    Expression expr = Expression.parse(ParserInput.fromLines(source));
    assertThat(expr).isInstanceOf(cls);
    assertWithMessage(source).that(expr.kind()).isEqualTo(kind);
  }
}
