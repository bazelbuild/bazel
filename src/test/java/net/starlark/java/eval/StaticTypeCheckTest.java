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

package net.starlark.java.eval;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static net.starlark.java.syntax.TestUtils.assertContainsError;
import static org.junit.Assert.assertThrows;

import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import javax.annotation.Nullable;
import net.starlark.java.annot.Param;
import net.starlark.java.annot.ParamType;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkLibrary;
import net.starlark.java.annot.StarlarkMethod;
import net.starlark.java.annot.StarlarkOperator;
import net.starlark.java.syntax.ExpressionStatement;
import net.starlark.java.syntax.FileOptions;
import net.starlark.java.syntax.ParserInput;
import net.starlark.java.syntax.Program;
import net.starlark.java.syntax.StarlarkFile;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.SyntaxError;
import net.starlark.java.syntax.TokenKind;
import net.starlark.java.syntax.TypeChecker;
import net.starlark.java.syntax.TypeConstructor;
import net.starlark.java.syntax.TypeContext;
import net.starlark.java.syntax.TypeTable;
import net.starlark.java.syntax.TypeTagger;
import net.starlark.java.syntax.Types;
import net.starlark.java.syntax.Types.CallableType;
import org.junit.Test;
import org.junit.runner.RunWith;

/**
 * Integrated tests for static type checking of Starlark code.
 *
 * <p>The test suite {@code syntax/TypeCheckerTest.java} checks the behavior of the static type
 * checker and the base type definitions in the syntax package. In contrast, this suite checks the
 * overall process of static type checking on a Starlark program, using the production universal
 * types defined in the eval/ package. This includes for instance the machinery to generate type
 * information for {@link StarlarkBuiltin}s.
 */
@RunWith(TestParameterInjector.class)
public final class StaticTypeCheckTest {

  @SuppressWarnings("FieldCanBeFinal")
  private FileOptions.Builder options =
      FileOptions.builder()
          .allowTypeSyntax(true)
          .resolveTypeSyntax(true)
          // This lets us construct simpler test cases without wrapper `def` statements.
          .allowToplevelRebinding(true);

  @SuppressWarnings("FieldCanBeFinal")
  private StarlarkSemantics semantics =
      StarlarkSemantics.builder()
          .setBool(StarlarkSemantics.EXPERIMENTAL_STARLARK_TYPE_CHECKING, true)
          .build();

  @SuppressWarnings("FieldCanBeFinal")
  private Module module = Module.create();

  @SuppressWarnings("FieldCanBeFinal")
  @Nullable
  private TypeTagger.Loader loader = null;

  private record FileAndProgram(StarlarkFile file, Program program) {}

  private FileAndProgram compile(String... lines) throws SyntaxError.Exception {
    Preconditions.checkArgument(lines.length > 0);
    ParserInput input = ParserInput.fromLines(lines);
    FileOptions builtOptions = options.build();
    StarlarkFile file = StarlarkFile.parse(input, builtOptions);
    Program prog = Program.compileFile(file, module);
    if (builtOptions.resolveTypeSyntax()) {
      TypeTable typeTable = TypeTagger.tagProgram(prog, module, loader);
      if (typeTable.ok()) {
        TypeChecker.checkProgram(prog, typeTable, module);
      }
      if (!typeTable.ok()) {
        throw new SyntaxError.Exception(typeTable.errors());
      }
      return new FileAndProgram(file, prog.withTypeTable(typeTable));
    } else {
      return new FileAndProgram(file, prog);
    }
  }

  private void assertValid(String... lines) {
    try {
      compile(lines);
    } catch (SyntaxError.Exception ex) {
      throw new AssertionError("Expected success, but got: " + ex.getMessage(), ex);
    }
  }

  private void assertInvalid(String message, String... lines) {
    SyntaxError.Exception ex = assertThrows(SyntaxError.Exception.class, () -> compile(lines));
    assertContainsError(ex.errors(), message);
  }

  @SuppressWarnings("UnusedMethod")
  private StarlarkType inferType(String expr) throws SyntaxError.Exception {
    FileAndProgram fileAndProgram = compile(expr);
    var endExpr =
        ((ExpressionStatement) fileAndProgram.file().getStatements().getLast()).getExpression();
    return TypeChecker.inferTypeOf(endExpr, fileAndProgram.program().getTypeTable(), module);
  }

  @Test
  public void typecheckSuccess() {
    assertValid("n = 123 + 123");
  }

  @Test
  public void typecheckFailure() {
    assertInvalid(
        "operator '+' cannot be applied to types 'int' and 'str'",
        """
        n = 123 + 'abc'
        _unused: bool  # ensure file uses type syntax
        """);
  }

  @Test
  public void unknownSymbolAsType() {
    assertInvalid(
        "name 'unknown' is not defined",
        """
        x: unknown
        """);
  }

  @Test
  public void nonTypeSymbolAsType() {
    assertInvalid(
        "universal symbol 'len' cannot be used as a type",
        """
        x: len
        """);
  }

  @Test
  public void noneAsType() {
    assertValid("x: None = None");

    assertInvalid(
        "cannot assign type 'int' to 'x' of type 'None'",
        """
        x: None = 123
        """);
  }

  @Test
  public void ellipsisType() {
    assertValid("x: EllipsisType = ...");

    assertInvalid(
        "cannot assign type 'EllipsisType' to 'x' of type 'int'",
        """
        x: int = ...
        """);
  }

  @Test
  public void universalTypeConstructors() {
    assertValid(
        """
        # Type constructors from UNIVERSE_EXTRA_TYPE_CONSTRUCTORS can be used as types ...
        def f(x: Mapping[str, Any] | Sequence[object] | EllipsisType) -> Collection | EllipsisType:
            return x

        f([1, 2, 3])
        f({"a": 1, "b": "foobar"})
        f(...)

        # ... and also as values (e.g. for isinstance checks)
        print([Any, object, Collection, Mapping, Sequence, EllipsisType])
        """);
  }

  @Test
  public void universalTypeConstructors_disabledAsValues_ifTypeSyntaxResolutionDisabled() {
    options.resolveTypeSyntax(false);

    for (String name :
        ImmutableList.of("Any", "object", "Collection", "Mapping", "Sequence", "EllipsisType")) {
      assertInvalid(
          String.format("name '%s' is not defined", name), String.format("print(%s)", name));
    }
  }

  @Test
  public void starlarkBuiltinAsType() {
    assertValid("x: list[int] = [123]");

    assertInvalid(
        "cannot assign type 'list[str]' to 'x' of type 'list[int]'",
        """
        x: list[int] = ["abc"]
        """);
  }

  @StarlarkBuiltin(name = "BadBodyTypeBuiltin")
  public static final class BadBodyTypeBuiltin implements StarlarkValue {
    @SuppressWarnings("DoNotCallSuggester")
    public static TypeConstructor getAssociatedTypeConstructor() {
      throw new RuntimeException("fail");
    }

    // The existence of this static method prevents CallUtils from trying to invoke
    // getAssociatedTypeConstructor() to cache the result in starlarkBuiltinAutoTypeCache and
    // immediately blowing up. (We want to test the path where getAssociatedTypeConstructor() is
    // invoked when processing a Starlark type expression.)
    public static StarlarkType getStarlarkType() {
      return Types.NEVER;
    }
  }

  @StarlarkBuiltin(name = "BadSignatureTypeBuiltin")
  public static final class BadSignatureTypeBuiltin implements StarlarkValue {
    @SuppressWarnings("DoNotCallSuggester")
    public TypeConstructor getAssociatedTypeConstructor() { // missing `static`
      throw new RuntimeException("fail");
    }

    // The existence of this static method prevents CallUtils from trying to invoke
    // getAssociatedTypeConstructor() to cache the result in starlarkBuiltinAutoTypeCache and
    // immediately blowing up. (We want to test the path where getAssociatedTypeConstructor() is
    // invoked when processing a Starlark type expression.)
    public static StarlarkType getStarlarkType() {
      return Types.NEVER;
    }
  }

  @StarlarkBuiltin(name = "MissingStaticMethodTypeBuiltin")
  public static final class MissingStaticMethodTypeBuiltin implements StarlarkValue {
    // no getAssociatedTypeConstructor()

    // Override ensures that we don't generate a StarlarkBuiltinAutoType for this class.
    @Override
    public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
      throw new UnsupportedOperationException("fail");
    }
  }

  @StarlarkLibrary
  public static final class DummyLibrary {
    @StarlarkMethod(name = "BadSignature", documented = false, isTypeConstructor = true)
    public BadSignatureTypeBuiltin badSignature() {
      return new BadSignatureTypeBuiltin();
    }

    @StarlarkMethod(name = "BadBody", documented = false, isTypeConstructor = true)
    public BadBodyTypeBuiltin badBody() {
      return new BadBodyTypeBuiltin();
    }

    @StarlarkMethod(name = "MissingStaticMethod", documented = false, isTypeConstructor = true)
    public MissingStaticMethodTypeBuiltin missingStaticMethod() {
      return new MissingStaticMethodTypeBuiltin();
    }
  }

  @Test
  public void starlarkBuiltinWithBadAssociatedTypeConstructor() {
    ImmutableMap.Builder<String, Object> env = ImmutableMap.builder();
    Starlark.addMethods(env, new DummyLibrary());
    module = Module.withPredeclared(StarlarkSemantics.DEFAULT, env.buildOrThrow());

    var ex = assertThrows(IllegalArgumentException.class, () -> compile("x: BadSignature = None"));
    assertThat(ex)
        .hasMessageThat()
        .containsMatch(
            ".*BadSignatureTypeBuiltin#getAssociatedTypeConstructor has an invalid signature");

    ex = assertThrows(IllegalArgumentException.class, () -> compile("x: BadBody = None"));
    assertThat(ex)
        .hasMessageThat()
        .containsMatch("Error invoking .*BadBodyTypeBuiltin#getAssociatedTypeConstructor");

    ex =
        assertThrows(
            IllegalArgumentException.class, () -> compile("x: MissingStaticMethod = None"));
    assertThat(ex)
        .hasMessageThat()
        .containsMatch("invalid type constructor proxy: .*MissingStaticMethodTypeBuiltin");
  }

  @Test
  public void listMethods() {
    assertValid(
        """
        x: list[int]
        y: int = x.pop(0)
        """);

    assertInvalid(
        "in call to 'x.pop()', parameter 'i' got value of type 'str', want 'int'",
        """
        x: list[int]
        x.pop("abc")
        """);

    assertInvalid(
        "'x' of type 'list[int]' does not have field 'does_not_exist'",
        """
        x: list[int]
        x.does_not_exist
        """);
  }

  @Test
  public void dictMethods() {
    assertValid(
        """
        d: dict[str, int]
        v: int = d.get("a", 0)
        d.setdefault("b", 2)
        """);
  }

  @Test
  public void setMethods() {
    assertValid(
        """
        s: set[int]
        s.add(3)
        """);
  }

  @Test
  public void strMethods() {
    // Note that StringModule is special-cased to take the receiver string object as a separate
    // parameter to the Java method, yet it doesn't appear in the signature for type-checking
    // purposes.
    assertValid(
        """
        s: str
        s.startswith("abc")
        """);

    assertInvalid(
        "'s.startswith()' missing 1 required argument: sub",
        """
        s: str
        s.startswith()
        """);
  }

  @Test
  public void universalSymbolTypes() throws Exception {
    assertValid(
        """
        b: bool = True
        b = False
        n: None = None
        s: str = str(123)
        i: int = int(123)
        f: float = float(123)
        l: list = list()
        d: dict = dict()
        se: set = set()
        """);
    assertInvalid("cannot assign type 'bool' to 'x' of type 'str'", "x: str = True");
    assertInvalid("cannot assign type 'bool' to 'x' of type 'str'", "x: str = False");
    assertInvalid("cannot assign type 'None' to 'x' of type 'str'", "x: str = None");
    assertInvalid("cannot assign type 'str' to 'x' of type 'int'", "x: int = str(123)");
    assertInvalid("cannot assign type 'int' to 'x' of type 'str'", "x: str = int(123)");
    assertInvalid("cannot assign type 'float' to 'x' of type 'str'", "x: str = float(123)");
    assertInvalid("cannot assign type 'list[Any]' to 'x' of type 'str'", "x: str = list()");
    assertInvalid("cannot assign type 'dict[Any, Any]' to 'x' of type 'str'", "x: str = dict()");
    assertInvalid("cannot assign type 'set[Any]' to 'x' of type 'str'", "x: str = set()");
  }

  @Test
  public void predeclaredSymbolTypes() throws Exception {
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT,
            ImmutableMap.of("PREDECLARED_INT", StarlarkInt.of(123), "PREDECLARED_STR", "abc"));
    assertValid(
        """
        x: int = PREDECLARED_INT
        y: str = PREDECLARED_STR
        """);
    assertInvalid("cannot assign type 'int' to 'x' of type 'str'", "x: str = PREDECLARED_INT");
    assertInvalid("cannot assign type 'str' to 'x' of type 'int'", "x: int = PREDECLARED_STR");
  }

  @Test
  public void callbackTypes() throws Exception {
    assertValid(
        """
        def negate(x: int) -> int:
            return -x

        min([1, 2, 3], key = negate)
        max([1, 2, 3], key = lambda x: -x)
        min([-1, -2, -3], key = abs)
        """);
    assertInvalid(
        "parameter 'key' got value of type 'str', want 'Callable | None'",
        "x: int = min([1, 2, 3], key = 'abc')");
  }

  // No StarlarkBuiltin annotation.
  public static final class MyUnannotatedType implements StarlarkValue {}

  @StarlarkBuiltin(name = "MyType")
  public static sealed class MyType implements StarlarkValue
      permits MyTypeSubclass, MyUnannotatedSubclass {
    @StarlarkMethod(name = "foo", doc = "...")
    public int foo() {
      return 123;
    }
  }

  public static final class MyUnannotatedSubclass extends MyType {}

  public static final class MyTypeSubclass extends MyType {}

  @StarlarkBuiltin(name = "MySelfCallType")
  public static final class MySelfCallType implements StarlarkValue {
    @StarlarkMethod(name = "MySelfCallType", doc = "...", selfCall = true)
    public int selfCall() {
      return 123;
    }

    @StarlarkMethod(name = "bar", doc = "...")
    public int bar() {
      return 123;
    }
  }

  @StarlarkBuiltin(name = "MyExplicitlyTypedType")
  public static final class MyExplicitlyTypedType implements StarlarkValue {
    @Override
    // Override causes no 'MyExplicitlyTypedType' type to be auto-generated.
    public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
      return Types.ANY_STRUCT;
    }
  }

  @StarlarkBuiltin(name = "MyExplicitlyTypedSelfCallType")
  public static final class MyExplicitlyTypedSelfCallType implements StarlarkValue {
    @StarlarkMethod(name = "MyExplicitlyTypedSelfCallType", doc = "...", selfCall = true)
    public int selfCall() {
      return 123;
    }

    @Override
    // Override causes no 'MyExplicitlyTypedSelfCallType' type to be auto-generated.
    public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
      return new StarlarkType() {
        @Override
        public String typeRepr() {
          return "ExplicitlyTypedSelfCall";
        }

        @Override
        public ImmutableList<StarlarkType> getSupertypes(TypeContext context) {
          return ImmutableList.of(
              // Nullary callable returning int.
              Types.generalCallable(
                  ImmutableList.of(),
                  ImmutableList.of(),
                  0,
                  0,
                  ImmutableSet.of(),
                  null,
                  null,
                  Types.INT));
        }
      };
    }
  }

  @Test
  public void predeclaredBuiltinTypes() throws Exception {
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT,
            ImmutableMap.of(
                "my_unannotated_subclass_value",
                new MyUnannotatedSubclass(),
                "my_type_value",
                new MyType(),
                "my_type_subclass_value",
                new MyTypeSubclass(),
                "my_self_call_value",
                new MySelfCallType(),
                "my_explicitly_typed_value",
                new MyExplicitlyTypedType(),
                "my_explicitly_typed_self_call_value",
                new MyExplicitlyTypedSelfCallType()));

    assertValid(
        """
        a: int = my_unannotated_subclass_value.foo()
        b: int = my_type_value.foo()
        c: int = my_type_subclass_value.foo()
        d: int = my_self_call_value()
        e: int = my_self_call_value.bar()
        f: int = my_explicitly_typed_value.some_field  # typed as struct-of-Any
        g: int = my_explicitly_typed_self_call_value()
        """);

    assertInvalid(
        "cannot assign type 'MyType' to 'x' of type 'str'",
        "x: str = my_unannotated_subclass_value");
    assertInvalid("cannot assign type 'MyType' to 'x' of type 'str'", "x: str = my_type_value");
    assertInvalid(
        "cannot assign type 'MySelfCallType' to 'x' of type 'str'", "x: str = my_self_call_value");
    assertInvalid("cannot assign type 'int' to 'x' of type 'str'", "x: str = my_self_call_value()");
    assertInvalid(
        "cannot assign type 'ExplicitlyTypedSelfCall' to 'x' of type 'str'",
        "x: str = my_explicitly_typed_self_call_value");
    assertInvalid(
        "cannot assign type 'int' to 'x' of type 'float'",
        "x: float = my_explicitly_typed_self_call_value()");
    assertInvalid(
        "cannot assign type 'struct' to 'x' of type 'str'", "x: str = my_explicitly_typed_value");

    assertInvalid(
        "'my_type_value' of type 'MyType' does not have field 'bar'",
        "_: str = my_type_value.bar()");
    assertInvalid("'my_type_value' is not callable; got type 'MyType'", "_: str = my_type_value()");
  }

  @Test
  public void unannotatedStarlarkValues_notAutoTyped() throws Exception {
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT,
            ImmutableMap.of("unannotated_value", new MyUnannotatedType()));
    // MyUnannotatedType has no @StarlarkBuiltin-annotated ancestor, so there's no
    // StarlarkBuiltinAutoType generated for it; therefore, unannotated_value is typed as Object.
    assertInvalid("cannot assign type 'object' to 'x' of type 'str'", "x: str = unannotated_value");
  }

  private static final class UnannotedStructureSubclass implements Structure {
    @Override
    public ImmutableList<String> getFieldNames() {
      return ImmutableList.of();
    }

    @Override
    public Object getValue(String name) {
      throw new IllegalStateException();
    }

    @Override
    public String getErrorMessageForUnknownField(String name) {
      return "";
    }
  }

  @StarlarkBuiltin(name = "TestModule")
  public static final class TestModule implements StarlarkValue {
    @StarlarkMethod(name = "get_structure", doc = "...")
    public Structure getStruct() {
      return new UnannotedStructureSubclass();
    }

    @StarlarkMethod(name = "get_unannotated_structure_subclass", doc = "...")
    public UnannotedStructureSubclass getUnannotatedStructureSubclass() {
      return new UnannotedStructureSubclass();
    }
  }

  // Special case: Structure.class isn't annotated with @StarlarkBuiltin, but gets auto-typed (and
  // therefore so do its unannotated subclasses).
  @Test
  public void structure_isAutoTyped() throws Exception {
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT, ImmutableMap.of("test_module", new TestModule()));
    assertInvalid(
        "cannot assign type 'struct' to 'x' of type 'str'", "x: str = test_module.get_structure()");
    assertInvalid(
        "cannot assign type 'struct' to 'y' of type 'bool'",
        "y: bool = test_module.get_unannotated_structure_subclass()");
  }

  @Test
  public void subclassesShareSameAutoType() throws Exception {
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT,
            ImmutableMap.of(
                "my_type_value", new MyType(), "my_type_subclass_value", new MyTypeSubclass()));
    assertValid(
        """
        _: None  # ensure file uses type syntax
        list_a = [my_type_value]  # inferred as list[MyType]
        list_a[0] = my_type_subclass_value
        list_b = [my_type_subclass_value]  # also inferred as list[MyType]
        list_b[0] = my_type_value
        """);

    assertInvalid(
        "cannot assign type 'MyType' to 'x' of type 'str'", "x: str = my_type_subclass_value");
  }

  @StarlarkBuiltin(name = "SelfReferentialType")
  public static final class SelfReferentialType implements StarlarkValue {
    @StarlarkMethod(
        name = "self",
        doc = "...",
        parameters = {@Param(name = "x", doc = "...")})
    public SelfReferentialType self(SelfReferentialType x) {
      return x;
    }
  }

  @StarlarkBuiltin(name = "MutuallyReferentialTypeA")
  public static final class MutuallyReferentialTypeA implements StarlarkValue {
    @StarlarkMethod(
        name = "b",
        doc = "...",
        parameters = {@Param(name = "x", doc = "...")})
    public MutuallyReferentialTypeB b(MutuallyReferentialTypeB x) {
      return x;
    }
  }

  @StarlarkBuiltin(name = "MutuallyReferentialTypeB")
  public static final class MutuallyReferentialTypeB implements StarlarkValue {
    @StarlarkMethod(
        name = "a",
        doc = "...",
        parameters = {@Param(name = "x", doc = "...")})
    public MutuallyReferentialTypeA a(MutuallyReferentialTypeA x) {
      return x;
    }
  }

  @Test
  public void selfReferentialTypes() throws Exception {
    // Test types of @StalarkBuiltin-annotated classes whose methods depend on the type itself
    // (whether directly or transitively).
    module =
        Module.withPredeclared(
            StarlarkSemantics.DEFAULT,
            ImmutableMap.of(
                "self_ref", new SelfReferentialType(),
                "mutually_ref_a", new MutuallyReferentialTypeA(),
                "mutually_ref_b", new MutuallyReferentialTypeB()));
    assertValid(
        """
        x = self_ref.self(self_ref)
        y = mutually_ref_a.b(mutually_ref_b).a(mutually_ref_a)
        _unused: bool = True  # ensure file uses type syntax
        """);

    assertInvalid(
        "in call to 'self_ref.self()', parameter 'x' got value of type 'int', want"
            + " 'SelfReferentialType'",
        """
        self_ref.self(123)
        _unused: bool = True
        """);

    assertInvalid(
        "cannot assign type 'SelfReferentialType' to 'x' of type 'int'",
        """
        x: int = self_ref.self(self_ref)
        """);

    assertInvalid(
        "in call to 'mutually_ref_a.b()', parameter 'x' got value of type 'int', want"
            + " 'MutuallyReferentialTypeB'",
        """
        mutually_ref_a.b(123)
        _unused: bool = True
        """);

    assertInvalid(
        "cannot assign type 'MutuallyReferentialTypeB' to 'x' of type 'int'",
        """
        x: int = mutually_ref_a.b(mutually_ref_b)
        """);

    assertInvalid(
        "in call to 'mutually_ref_b.a()', parameter 'x' got value of type 'int', want"
            + " 'MutuallyReferentialTypeA'",
        """
        mutually_ref_b.a(123)
        _unused: bool = True
        """);

    assertInvalid(
        "cannot assign type 'MutuallyReferentialTypeA' to 'x' of type 'int'",
        """
        x: int = mutually_ref_b.a(mutually_ref_a)
        """);
  }

  @Test
  public void typeAlias_canBeExportedAndLoaded() throws Exception {
    Module depModule = Module.create();
    try (Mutability depMutability = Mutability.create("dep")) {
      StarlarkThread depThread = StarlarkThread.createTransient(depMutability, semantics);
      var unused =
          Starlark.execFile(
              ParserInput.fromLines(
                  """
                  type int_or_str = int | str
                  type optional_list_of[T] = list[T] | None
                  """),
              options.build(),
              depModule,
              depThread);
    }

    loader = name -> name.equals("dep.bzl") ? depModule : null;

    assertValid(
        """
        load("dep.bzl", "int_or_str", "optional_list_of")
        x: int_or_str = 123
        y: optional_list_of[int] = [123]
        """);

    assertInvalid(
        "cannot assign type 'bool' to 'x' of type 'int | str'",
        """
        load("dep.bzl", "int_or_str")
        x: int_or_str = False
        """);

    assertInvalid(
        "cannot assign type 'list[str]' to 'x' of type 'list[int] | None'",
        """
        load("dep.bzl", "optional_list_of")
        x: optional_list_of[int] = ["abc"]
        """);
  }

  @Test
  public void typeAlias_fromModuleWithoutTypeResolution_canBeLoadedAndUsedAsTypeConstructor()
      throws Exception {
    Module depModule = Module.create();
    StarlarkSemantics noTypeChecking =
        StarlarkSemantics.builder()
            .setBool(StarlarkSemantics.EXPERIMENTAL_STARLARK_TYPE_CHECKING, false)
            .build();
    FileOptions noResolveTypeSyntax =
        FileOptions.builder()
            .allowTypeSyntax(true)
            .resolveTypeSyntax(false)
            .tolerateInvalidTypeExpressions(true)
            .build();
    try (Mutability depMutability = Mutability.create("dep")) {
      StarlarkThread depThread = StarlarkThread.createTransient(depMutability, noTypeChecking);
      var _ =
          Starlark.execFile(
              ParserInput.fromLines(
                  """
                  type int_or_str = int | str
                  type optional_list_of[T] = list[T] | None
                  # The following would be an error if resolveTypeSyntax were enabled.
                  type bad_rhs = NoSuchType
                  """),
              noResolveTypeSyntax,
              depModule,
              depThread);
    }

    loader = name -> name.equals("dep.bzl") ? depModule : null;

    assertValid(
        """
        load("dep.bzl", "int_or_str", "optional_list_of", "bad_rhs")
        x: int_or_str = False
        y: optional_list_of[int] = "not a list"
        z: optional_list_of = 123
        w: bad_rhs = None
        """);

    assertInvalid(
        "'int_or_str' does not accept arguments",
        """
        load("dep.bzl", "int_or_str")
        x: int_or_str[int] = 1
        """);

    assertInvalid(
        "optional_list_of[] accepts exactly 1 argument but got 2",
        """
        load("dep.bzl", "optional_list_of")
        x: optional_list_of[int, str] = []
        """);
  }

  @Test
  public void nonTypeConstructorLoadedValues_cannotBeUsedAsTypeConstructors() throws Exception {
    Module depModule = Module.create();
    try (Mutability depMutability = Mutability.create("dep")) {
      StarlarkThread depThread = StarlarkThread.createTransient(depMutability, semantics);
      var unused =
          Starlark.execFile(
              ParserInput.fromLines("not_a_type = 123"), options.build(), depModule, depThread);
    }

    loader = name -> name.equals("dep.bzl") ? depModule : null;

    assertInvalid(
        "local symbol 'not_a_type' cannot be used as a type",
        """
        load("dep.bzl", "not_a_type")
        x: not_a_type = 123
        """);
  }

  @Test
  public void exportedGlobalTypes_setIffFileUsesTypeSyntax() throws Exception {
    Module untypedModule = Module.create();
    try (Mutability mu = Mutability.create("untyped")) {
      StarlarkThread thread = StarlarkThread.createTransient(mu, semantics);
      var _ =
          Starlark.execFile(
              ParserInput.fromLines(
                  """
                  val = 123
                  def fn(x):
                      return x
                  """),
              options.build(),
              untypedModule,
              thread);
    }
    assertThat(untypedModule.getExportType("val")).isNull();
    assertThat(untypedModule.getExportType("fn")).isNull();

    Module typedModule = Module.create();
    try (Mutability mu = Mutability.create("typed")) {
      StarlarkThread thread = StarlarkThread.createTransient(mu, semantics);
      var _ =
          Starlark.execFile(
              ParserInput.fromLines(
                  """
                  _: Any  # enable type syntax
                  val = 123
                  def fn(x):
                      return x
                  """),
              options.build(),
              typedModule,
              thread);
    }
    assertThat(typedModule.getExportType("val")).isEqualTo(Types.INT);
    assertThat(typedModule.getExportType("fn")).isInstanceOf(Types.CallableType.class);

    loader =
        name ->
            switch (name) {
              case "untyped.bzl" -> untypedModule;
              case "typed.bzl" -> typedModule;
              default -> null;
            };

    // Globals loaded by a typed file from an untyped file have type Any.
    assertValid(
        """
        load("untyped.bzl", "val", "fn")
        s: str = val
        fn(1, 2, 3)
        """);

    // Globals loaded by a typed file from another typed file have their exported types enforced.
    assertInvalid(
        "cannot assign type 'int' to 's' of type 'str'",
        """
        load("typed.bzl", "val")
        s: str = val
        """);
    assertInvalid(
        "'fn()' accepts exactly 1 positional argument but got 2",
        """
        load("typed.bzl", "fn")
        _: Any = fn(1, 2)
        """);
  }

  @Test
  public void typeType() throws Exception {
    assertValid(
        """
        def type_acceptor(x: Type) -> bool:
            return True

        type my_type = list[int]

        type_acceptor(list)
        type_acceptor(dict)
        type_acceptor(my_type)
        type_acceptor(None)  # None is its own type
        type_acceptor(Type)  # the type of Type is Type!
        """);

    assertInvalid(
        "in call to 'type_acceptor()', parameter 'x' got value of type 'int', want 'Type'",
        """
        def type_acceptor(x: Type) -> bool:
            return True

        type_acceptor(123)
        """);
  }

  @Test
  public void fail_returnsNever() throws Exception {
    assertThat(inferType("fail('Some error message')")).isEqualTo(Types.NEVER);
  }

  @Test
  public void fail_wrapper() throws Exception {
    // Lambda wrapper around fail()
    assertThat(inferType("(lambda msg: fail('Error: ' + msg))('message')")).isEqualTo(Types.NEVER);

    assertThat(
            inferType(
                """
                def fail_wrapper(msg: str) -> Never:
                    fail("Error: " + msg)

                fail_wrapper("message")
                """))
        .isEqualTo(Types.NEVER);

    assertThat(
            inferType(
                """
                def fail_wrapper_with_branches(msg: str, exclaim: bool) -> Never:
                    if exclaim:
                        fail("Error: " + msg + "!")
                    else:
                        fail("Error: " + msg)

                fail_wrapper_with_branches("message", exclaim = True)
                """))
        .isEqualTo(Types.NEVER);

    assertThat(
            inferType(
                """
                def fail_wrapper_without_return_type(msg: str):
                    fail("Error: " + msg)

                fail_wrapper_without_return_type("message")
                """))
        .isEqualTo(Types.ANY);

    assertValid(
        """
        # Never is assignable to any other type, so the fail wrapper can declare any return type.
        def fail_wrapper_with_arbitrary_return_type(msg: str) -> int:
            fail("Error: " + msg)
        """);
  }

  @Test
  public void fail_ignoredByReturnTypeCheck() throws Exception {
    assertValid(
        """
        def f(x: int) -> int:
            if x < 0:
                fail("negative input")
            return x
        """);

    assertValid(
        """
        fail_wrapper = lambda msg: fail("Error: " + msg)

        def f(x: int) -> int:
            if x >= 0:
                return x
            fail_wrapper("negative input")
        """);
  }

  @Test
  public void staticTypeChecking_disabledByFlag() throws Exception {
    StarlarkSemantics disabledSemantics =
        StarlarkSemantics.builder()
            .setBool(StarlarkSemantics.EXPERIMENTAL_STARLARK_TYPE_CHECKING, false)
            .build();
    Module mod = Module.create();
    try (Mutability mu = Mutability.create("test")) {
      StarlarkThread thread = StarlarkThread.createTransient(mu, disabledSemantics);
      var _ =
          Starlark.execFile(
              ParserInput.fromLines(
                  """
                  def f(a: int):
                      pass

                  f("abc")
                  """),
              mod,
              thread);
    }
  }

  @Test
  public void starlarkUniverseTypes() {
    TypeContext typeContext = module.getTypeContext();
    ImmutableList.Builder<String> builder = ImmutableList.builder();
    for (var entry : Starlark.UNIVERSE.entrySet()) {
      String description;
      StarlarkType type = Starlark.getStarlarkType(entry.getValue(), semantics);
      CallableType callable = Types.toCallableType(type, typeContext);
      if (callable != null) {
        description = entry.getKey() + ": " + callable.toSignatureString();
      } else {
        description = entry.getKey() + ": " + type;
      }
      if (StarlarkType.assignableFrom(Types.TYPE, type, typeContext)) {
        description += "; is a reified type";
      }
      builder.add(description);
    }

    assertThat(builder.build())
        .containsAtLeast(
            "False: bool",
            "True: bool",
            "None: None; is a reified type",
            "hash: (str, /) -> int",
            "bool: ([object], /) -> bool; is a reified type",
            "getattr: (object, str, [object], /) -> Any",
            "hasattr: (object, str, /) -> bool",
            "repr: (object, /) -> str",
            "str: (object, /) -> str; is a reified type",
            "type: (object, /) -> str",
            "float: ([bool | float | int | str], /) -> float; is a reified type",
            "int: (bool | float | int | str, /, base: [int]) -> int; is a reified type",
            "dir: (object, /) -> list[str]",
            "all: (Iterable[object], /) -> bool",
            "any: (Iterable[object], /) -> bool",
            "range: (int, [int], [int], /) -> Sequence[int]",
            "len: (Iterable[object] | str, /) -> int");
  }

  @Test
  public void stringFields() throws Exception {
    String s = "Hello!";
    ImmutableList.Builder<String> builder = ImmutableList.builder();
    for (String name : Starlark.dir(Mutability.IMMUTABLE, StarlarkSemantics.DEFAULT, s)) {
      StarlarkType type =
          Starlark.getStarlarkType(
              Starlark.getattr(Mutability.IMMUTABLE, StarlarkSemantics.DEFAULT, s, name, null),
              semantics);
      if (type instanceof CallableType callable) {
        builder.add(name + ": " + callable.toSignatureString());
      } else {
        builder.add(name + ": " + type);
      }
    }

    assertThat(builder.build())
        .containsAtLeast(
            "capitalize: () -> str",
            "count: (str, [int | None], [int | None], /) -> int",
            "elems: () -> Sequence[str]",
            "find: (str, [int | None], [int | None], /) -> int",
            "index: (str, [int | None], [int | None], /) -> int",
            "isalnum: () -> bool",
            "isalpha: () -> bool",
            "isdigit: () -> bool",
            "islower: () -> bool",
            "isspace: () -> bool",
            "istitle: () -> bool",
            "isupper: () -> bool",
            "join: (Iterable[str], /) -> str",
            "lower: () -> str",
            "lstrip: ([str | None], /) -> str",
            "removeprefix: (str, /) -> str",
            "removesuffix: (str, /) -> str",
            "replace: (str, str, [int], /) -> str",
            "rfind: (str, [int | None], [int | None], /) -> int",
            "rindex: (str, [int | None], [int | None], /) -> int",
            "rsplit: (sep: str, maxsplit: [int]) -> list[str]",
            "rstrip: ([str | None], /) -> str",
            "split: (sep: str, maxsplit: [int]) -> list[str]",
            "splitlines: ([bool], /) -> Sequence[str]",
            "strip: ([str | None], /) -> str",
            "title: () -> str",
            "upper: () -> str");
    // TODO(ilist@): format (args,kwargs), partition, rpartition (returns tuple), startswith,
    // endswith (takes tuple)
  }

  @Test
  public void listFields() throws Exception {
    StarlarkList<String> list = StarlarkList.immutableOf("abc");
    ImmutableList.Builder<String> builder = ImmutableList.builder();
    for (String name : Starlark.dir(Mutability.IMMUTABLE, StarlarkSemantics.DEFAULT, list)) {
      StarlarkType type =
          Starlark.getStarlarkType(
              Starlark.getattr(Mutability.IMMUTABLE, StarlarkSemantics.DEFAULT, list, name, null),
              semantics);
      if (type instanceof CallableType callable) {
        builder.add(name + ": " + callable.toSignatureString());
      } else {
        builder.add(name + ": " + type);
      }
    }

    // TODO(ilist@): Any should be string. Handle type variables
    assertThat(builder.build())
        .containsExactly(
            "append: (Any, /) -> None",
            "clear: () -> None",
            "extend: (Iterable[Any], /) -> None",
            "index: (Any, [int], [int], /) -> int",
            "insert: (int, Any, /) -> None",
            "pop: ([int], /) -> Any",
            "remove: (Any, /) -> None");
  }

  // @StarlarkBuiltin-annotated classes tested by starlarkOperator_indexAndMembership below. For
  // each class, we assert that its StarlarkBuiltinAutoType's indexing and membership test
  // operations accept Starlark types compatible with the `key` arguments of `getIndex()` and
  // `containsKey()` respectively (as specified by the @StarlarkOperator annotations); and similarly
  // for the indexing operation's return type, which may also be specified by the Java return type
  // of `getIndex()`.

  @StarlarkBuiltin(name = "AnnotatedIndexable", documented = false)
  private static class AnnotatedIndexable implements StarlarkIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = String.class), @ParamType(type = StarlarkInt.class)},
        returnTypes = {@ParamType(type = String.class), @ParamType(type = NoneType.class)})
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return Starlark.NONE;
    }

    @Override
    @StarlarkOperator(allowedKeyTypes = {@ParamType(type = String.class)})
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "OverridingIndexable", documented = false)
  private static final class OverridingIndexable extends AnnotatedIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = StarlarkInt.class)},
        returnTypes = {@ParamType(type = Sequence.class, generic1 = String.class)})
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return StarlarkList.empty();
    }
  }

  // Return type of index expression inferred from Java return type of getIndex().
  @StarlarkBuiltin(name = "CovariantJavaReturnIndexable", documented = false)
  private static final class CovariantJavaReturnIndexable implements StarlarkIndexable {
    @Override
    @StarlarkOperator
    public StarlarkInt getIndex(StarlarkSemantics semantics, Object key) {
      return StarlarkInt.of(0);
    }

    @Override
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "UnannotatedIndexable", documented = false)
  private static final class UnannotatedIndexable implements StarlarkIndexable {
    @Override
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return Starlark.NONE;
    }

    @Override
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  // Return type of index expression inferred from Java return type even without @StarlarkOperator.
  @StarlarkBuiltin(name = "UnannotatedCovariantJavaReturnIndexable", documented = false)
  private static final class UnannotatedCovariantJavaReturnIndexable implements StarlarkIndexable {
    @Override
    public StarlarkValue getIndex(StarlarkSemantics semantics, Object key) {
      return Starlark.NONE;
    }

    @Override
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "AnnotatedThreadedIndexable", documented = false)
  private static final class AnnotatedThreadedIndexable
      implements StarlarkValue, StarlarkIndexable.Threaded {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = String.class)},
        returnTypes = {@ParamType(type = StarlarkInt.class)})
    public Object getIndex(StarlarkThread thread, StarlarkSemantics semantics, Object key) {
      return StarlarkInt.of(0);
    }

    @Override
    @StarlarkOperator(allowedKeyTypes = {@ParamType(type = String.class)})
    public boolean containsKey(StarlarkThread thread, StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "AnnotatedIndexableApi", documented = false)
  private interface AnnotatedIndexableApi extends StarlarkIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = String.class)},
        returnTypes = {@ParamType(type = String.class)})
    Object getIndex(StarlarkSemantics semantics, Object key);
  }

  private static final class AnnotatedIndexableImpl implements AnnotatedIndexableApi {
    @Override
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return "";
    }

    @Override
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "SelfReferentialIndexable", documented = false)
  private static final class SelfReferentialIndexable implements StarlarkIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = SelfReferentialIndexable.class)},
        returnTypes = {@ParamType(type = SelfReferentialIndexable.class)})
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return this;
    }

    @Override
    @StarlarkOperator(allowedKeyTypes = {@ParamType(type = SelfReferentialIndexable.class)})
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "MembershipOnlyBuiltin", documented = false)
  private static final class MembershipOnlyBuiltin implements StarlarkMembershipTestable {
    @Override
    @StarlarkOperator(allowedKeyTypes = {@ParamType(type = String.class)})
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  @StarlarkBuiltin(name = "NonIndexableBuiltin", documented = false)
  private static final class NonIndexableBuiltin implements StarlarkValue {}

  /** Parametrization of the {@link #starlarkOperator_indexAndMembership} test. */
  @SuppressWarnings("ImmutableEnumChecker") // test-only code
  private enum StarlarkOperatorTestCase {
    ANNOTATED(
        AnnotatedIndexable.class,
        /* expectedMembershipKey= */ Types.STR,
        /* expectedIndexKey= */ Types.union(Types.STR, Types.INT),
        /* expectedIndexReturn= */ Types.union(Types.STR, Types.NONE)),
    OVERRIDING(
        OverridingIndexable.class,
        // Inherits containsKey annotation from AnnotatedIndexable.
        /* expectedMembershipKey= */ Types.STR,
        /* expectedIndexKey= */ Types.INT,
        /* expectedIndexReturn= */ Types.sequence(Types.STR)),
    COVARIANT_JAVA_RETURN(
        CovariantJavaReturnIndexable.class,
        /* expectedMembershipKey= */ Types.ANY,
        /* expectedIndexKey= */ Types.ANY,
        /* expectedIndexReturn= */ Types.INT),
    UNANNOTATED(
        UnannotatedIndexable.class,
        /* expectedMembershipKey= */ Types.ANY,
        /* expectedIndexKey= */ Types.ANY,
        /* expectedIndexReturn= */ Types.ANY),
    UNANNOTATED_COVARIANT_JAVA_RETURN(
        UnannotatedCovariantJavaReturnIndexable.class,
        /* expectedMembershipKey= */ Types.ANY,
        /* expectedIndexKey= */ Types.ANY,
        /* expectedIndexReturn= */ Types.OBJECT),
    THREADED(
        AnnotatedThreadedIndexable.class,
        /* expectedMembershipKey= */ Types.STR,
        /* expectedIndexKey= */ Types.STR,
        /* expectedIndexReturn= */ Types.INT),
    IMPLEMENTING_ANNOTATED_API(
        AnnotatedIndexableImpl.class,
        // Unannotated containsKey defaults to Any.
        /* expectedMembershipKey= */ Types.ANY,
        /* expectedIndexKey= */ Types.STR,
        /* expectedIndexReturn= */ Types.STR),
    SELF_REFERENTIAL(
        SelfReferentialIndexable.class,
        /* expectedMembershipKey= */ Starlark.getStarlarkTypeFromJavaType(
            SelfReferentialIndexable.class, /* objectIsAny= */ false),
        /* expectedIndexKey= */ Starlark.getStarlarkTypeFromJavaType(
            SelfReferentialIndexable.class, /* objectIsAny= */ false),
        /* expectedIndexReturn= */ Starlark.getStarlarkTypeFromJavaType(
            SelfReferentialIndexable.class, /* objectIsAny= */ false)),
    MEMBERSHIP_ONLY(
        MembershipOnlyBuiltin.class,
        /* expectedMembershipKey= */ Types.STR,
        /* expectedIndexKey= */ null,
        /* expectedIndexReturn= */ null),
    NON_INDEXABLE(
        NonIndexableBuiltin.class,
        /* expectedMembershipKey= */ null,
        /* expectedIndexKey= */ null,
        /* expectedIndexReturn= */ null);

    /** Class whose StarlarkBuiltinAutoType is being tested. */
    final Class<?> clazz;

    /**
     * Expected Starlark type of LHS of {@code in} and {@code not in} operators, or null if
     * membership testing is not supported.
     */
    @Nullable final StarlarkType expectedMembershipKey;

    /**
     * Expected Starlark type of the key argument to the {@code []} operator, or null if indexing is
     * not supported.
     */
    @Nullable final StarlarkType expectedIndexKey;

    /**
     * Expected Starlark type of the return value of the {@code []} operator, or null if indexing is
     * not supported.
     */
    @Nullable final StarlarkType expectedIndexReturn;

    StarlarkOperatorTestCase(
        Class<?> clazz,
        @Nullable StarlarkType expectedMembershipKey,
        @Nullable StarlarkType expectedIndexKey,
        @Nullable StarlarkType expectedIndexReturn) {
      this.clazz = clazz;
      this.expectedMembershipKey = expectedMembershipKey;
      this.expectedIndexKey = expectedIndexKey;
      this.expectedIndexReturn = expectedIndexReturn;
    }
  }

  @Test
  public void starlarkOperator_indexAndMembership(@TestParameter StarlarkOperatorTestCase testCase)
      throws Exception {
    TypeContext typeContext = CallUtils.getBuiltinManager(StarlarkSemantics.DEFAULT);
    StarlarkType type =
        Starlark.getStarlarkTypeFromJavaType(testCase.clazz, /* objectIsAny= */ false);
    // RHS types for `in` and `not in`, and argument types for `[]`, with which we probe
    // testCase.clazz's StarlarkBuiltinAutoType. Depending on testCase.expected* fields, the use of
    // some of the probe types will be expected to succeed, and of others, to fail.
    ImmutableList<StarlarkType> probeKeyTypes =
        ImmutableList.of(
            Types.STR,
            Types.INT,
            Types.BOOL,
            Types.ANY,
            Starlark.getStarlarkTypeFromJavaType(
                SelfReferentialIndexable.class, /* objectIsAny= */ false));

    for (StarlarkType keyType : probeKeyTypes) {
      if (testCase.expectedMembershipKey != null
          && StarlarkType.assignableFrom(testCase.expectedMembershipKey, keyType, typeContext)) {
        assertWithMessage("%s in %s", keyType, type)
            .that(type.inferBinaryOperator(TokenKind.IN, keyType, false, typeContext))
            .isEqualTo(Types.BOOL);
        assertWithMessage("%s not in %s", keyType, type)
            .that(type.inferBinaryOperator(TokenKind.NOT_IN, keyType, false, typeContext))
            .isEqualTo(Types.BOOL);
      } else {
        assertWithMessage("%s in %s", keyType, type)
            .that(type.inferBinaryOperator(TokenKind.IN, keyType, false, typeContext))
            .isNull();
        assertWithMessage("%s not in %s", keyType, type)
            .that(type.inferBinaryOperator(TokenKind.NOT_IN, keyType, false, typeContext))
            .isNull();
      }

      if (testCase.expectedIndexKey == null) {
        assertWithMessage("%s[%s]", type, keyType)
            .that(type.inferIndex(keyType, typeContext))
            .isNull();
      } else if (StarlarkType.assignableFrom(testCase.expectedIndexKey, keyType, typeContext)) {
        assertWithMessage("%s[%s]", type, keyType)
            .that(type.inferIndex(keyType, typeContext))
            .isEqualTo(testCase.expectedIndexReturn);
      } else {
        StarlarkType.IndexException ex =
            assertThrows(
                String.format("expected %s[%s] to fail", type, keyType),
                StarlarkType.IndexException.class,
                () -> type.inferIndex(keyType, typeContext));
        assertThat(ex.getSupportedKeyType()).isEqualTo(testCase.expectedIndexKey);
      }
    }
  }
}
