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
package com.google.devtools.build.lib.skyframe.serialization.autocodec;

import static com.google.devtools.build.lib.skyframe.serialization.autocodec.CodecGenerator.LOOKUP_NAME;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getErasure;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.resolveBaseArrayComponentType;

import com.google.devtools.build.lib.skyframe.serialization.ArrayProcessor;
import com.google.devtools.build.lib.skyframe.serialization.CodecHelpers;
import com.google.devtools.build.lib.skyframe.serialization.FieldAccessUtils;
import com.squareup.javapoet.ClassName;
import com.squareup.javapoet.CodeBlock;
import com.squareup.javapoet.MethodSpec;
import com.squareup.javapoet.ParameterizedTypeName;
import com.squareup.javapoet.TypeName;
import com.squareup.javapoet.TypeSpec;
import com.squareup.javapoet.WildcardTypeName;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.lang.reflect.Field;
import javax.annotation.processing.ProcessingEnvironment;
import javax.lang.model.element.Modifier;
import javax.lang.model.element.TypeElement;
import javax.lang.model.element.VariableElement;
import javax.lang.model.type.ArrayType;
import javax.lang.model.type.TypeKind;
import javax.lang.model.type.TypeMirror;

/** Handles fields for {@link AutoCodec} interned types. */
abstract class InterningObjectCodecFieldGenerators {
  /**
   * Creates a generator for the given variable.
   *
   * @param hierarchyLevel a variable could occur in either the class being serialized or in one of
   *     its ancestor classes. This is 0 for the class itself, 1 for its superclass, and so on. It
   *     is used to create unique names without risk of shadowing.
   */
  static FieldGenerator create(
      VariableElement variable,
      int hierarchyLevel,
      String codecClassName,
      TypeName encodedTypeName,
      ProcessingEnvironment env)
      throws SerializationProcessingException {
    TypeMirror type = variable.asType();
    TypeName typeName = getErasure(type, env);
    return switch (type.getKind()) {
      case ARRAY -> {
        ArrayType arrayType = (ArrayType) type;
        TypeMirror componentType = arrayType.getComponentType();
        TypeKind componentKind = componentType.getKind();
        if (componentKind.isPrimitive()) {
          yield new PrimitiveArrayFieldGenerator(variable, typeName, componentKind, hierarchyLevel);
        }
        if (componentKind.equals(TypeKind.ARRAY)) {
          yield new NestedArrayFieldGenerator(
              variable,
              typeName,
              hierarchyLevel,
              resolveBaseArrayComponentType(componentType).getKind());
        }
        yield new ObjectArrayFieldGenerator(
            variable, typeName, hierarchyLevel, getErasure(componentType, env));
      }
      case BOOLEAN -> new BooleanFieldGenerator(variable, typeName, hierarchyLevel);
      case BYTE -> new ByteFieldGenerator(variable, typeName, hierarchyLevel);
      case CHAR -> new CharFieldGenerator(variable, typeName, hierarchyLevel);
      case DOUBLE -> new DoubleFieldGenerator(variable, typeName, hierarchyLevel);
      case FLOAT -> new FloatFieldGenerator(variable, typeName, hierarchyLevel);
      case INT -> new IntFieldGenerator(variable, typeName, hierarchyLevel);
      case LONG -> new LongFieldGenerator(variable, typeName, hierarchyLevel);
      case SHORT -> new ShortFieldGenerator(variable, typeName, hierarchyLevel);
      case TYPEVAR, DECLARED ->
          new ObjectFieldGenerator(
              variable, typeName, hierarchyLevel, codecClassName, encodedTypeName);
      default -> {
        // There are other TypeKinds, for example, NONE, NULL, VOID and WILDCARD, (and more,
        // depending on the JDK version), but none are known to occur in code that defines the type
        // of a member variable.
        TypeElement parent = (TypeElement) variable.getEnclosingElement();
        throw new SerializationProcessingException(
            parent,
            "%s had field %s having unexpected type %s",
            parent.getQualifiedName(),
            variable.getSimpleName(),
            type);
      }
    };
  }

  /**
   * Implementation that reads fields via {@link VarHandle} and writes them via setter {@link
   * MethodHandle}s (supporting {@code final} fields on {@code allocateInstance} objects).
   *
   * <p>The setters take the field's declaring class as the target type, which the generated codec
   * can name because it already refers to that class, so the target needs no cast. Reference values
   * stay erased to {@code Object} and are cast inside the setter, because the field's type may not
   * be accessible from the codec's package.
   */
  private abstract static class HandleFieldGenerator extends FieldGenerator {
    private final Class<?> adaptedValueType;

    private HandleFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        Class<?> adaptedValueType) {
      super(
          variable.getSimpleName(),
          variable.asType(),
          typeName,
          ClassName.get((TypeElement) variable.getEnclosingElement()),
          hierarchyLevel);
      this.adaptedValueType = adaptedValueType;
    }

    final String getFieldLocalName() {
      return getNamePrefix() + "_field";
    }

    final String getSetterName() {
      return getNamePrefix() + "_setter";
    }

    /**
     * Returns the target receiver expression for {@code MethodHandle.invokeExact}.
     *
     * <p>The setter handle's receiver type is the field's declaring class ({@link #getParentName})
     * so primitive setters remain adapter-free {@code DirectMethodHandle}s. For inherited fields
     * ({@code hierarchyLevel > 0}), {@code instance} has the subclass type, so an explicit upcast
     * is required to match the exact call-site descriptor without emitting a {@code checkcast}.
     */
    final CodeBlock getTargetExpr() {
      return getHierarchyLevel() == 0
          ? CodeBlock.of("instance")
          : CodeBlock.of("($T) instance", getParentName());
    }

    @Override
    final void generateStaticHandles(
        TypeSpec.Builder classBuilder, CodeBlock.Builder staticInitializer) {
      classBuilder.addField(
          VarHandle.class, getHandleName(), Modifier.PRIVATE, Modifier.STATIC, Modifier.FINAL);
      classBuilder.addField(
          MethodHandle.class, getSetterName(), Modifier.PRIVATE, Modifier.STATIC, Modifier.FINAL);
      staticInitializer
          .addStatement(
              "$T $L = $T.class.getDeclaredField($S)",
              Field.class,
              getFieldLocalName(),
              getParentName(),
              getParameterName())
          .addStatement(
              "$L = $L.unreflectVarHandle($L)",
              getHandleName(),
              LOOKUP_NAME + getHierarchyLevel(),
              getFieldLocalName())
          .addStatement(
              "$L = $T.unreflectTypedSetter($L, $T.class, $T.class)",
              getSetterName(),
              FieldAccessUtils.class,
              getFieldLocalName(),
              getParentName(),
              adaptedValueType);
    }
  }

  private static final class NestedArrayFieldGenerator extends HandleFieldGenerator {
    private final String processorName;

    private NestedArrayFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        TypeKind baseComponentKind) {
      super(variable, typeName, hierarchyLevel, Object.class);
      this.processorName =
          switch (baseComponentKind) {
            case BOOLEAN, BYTE, CHAR, DOUBLE, FLOAT, INT, LONG, SHORT ->
                baseComponentKind.name() + "_ARRAY_PROCESSOR";
            case DECLARED, TYPEVAR ->
                // See comments of `ArrayProcessor.OBJECT_ARRAY_PROCESSOR` to understand how it
                // works for any type of object array.
                "OBJECT_ARRAY_PROCESSOR";
            default ->
                throw new IllegalStateException(
                    "Unexpected base array component kind "
                        + baseComponentKind
                        + " for array field "
                        + variable);
          };
    }

    private String getTypeMemberName() {
      return getNamePrefix() + "_type";
    }

    @Override
    void generateAuxiliaryStaticMembers(
        TypeSpec.Builder classBuilder, CodeBlock.Builder staticInitializer) {
      classBuilder.addField(
          // Specifies Class<?> type.
          ParameterizedTypeName.get(
              ClassName.get(Class.class), WildcardTypeName.subtypeOf(Object.class)),
          getTypeMemberName(),
          Modifier.PRIVATE,
          Modifier.STATIC,
          Modifier.FINAL);
      staticInitializer.addStatement("$L = $L.getType()", getTypeMemberName(), getFieldLocalName());
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "$T.$L.serialize(context, codedOut, $L, $L.get(obj))",
          ArrayProcessor.class,
          processorName,
          getTypeMemberName(),
          getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, $T.$L.deserialize(context, codedIn, $L))",
          getSetterName(),
          getTargetExpr(),
          ArrayProcessor.class,
          processorName,
          getTypeMemberName());
    }
  }

  private static final class PrimitiveArrayFieldGenerator extends HandleFieldGenerator {
    private final TypeKind componentType;

    private PrimitiveArrayFieldGenerator(
        VariableElement variable, TypeName typeName, TypeKind componentType, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, Object.class);
      this.componentType = componentType;
    }

    private String getProcessorName() {
      return componentType + "_ARRAY_PROCESSOR";
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      String objName = getNamePrefix() + "_obj";
      serialize
          .addStatement("$T $L = $L.get(obj)", Object.class, objName, getHandleName())
          .beginControlFlow("if ($L == null)", objName)
          .addStatement("codedOut.writeInt32NoTag(0)")
          .nextControlFlow("else")
          .addStatement(
              "$T.$L.serializeArrayData(codedOut, $L)",
              ArrayProcessor.class,
              getProcessorName(),
              objName)
          .endControlFlow();
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      String lengthName = getNamePrefix() + "_length";
      deserialize
          .addStatement("int $L = codedIn.readInt32()", lengthName)
          .beginControlFlow("if ($L > 0)", lengthName)
          .addStatement("$L--", lengthName)
          .addStatement(
              "$L.invokeExact($L, $T.$L.deserializeArrayData(codedIn, $L))",
              getSetterName(),
              getTargetExpr(),
              ArrayProcessor.class,
              getProcessorName(),
              lengthName)
          .endControlFlow();
    }
  }

  private static final class ObjectArrayFieldGenerator extends HandleFieldGenerator {
    private final TypeName componentTypeName;

    private ObjectArrayFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        TypeName componentTypeName) {
      super(variable, typeName, hierarchyLevel, Object.class);
      this.componentTypeName = componentTypeName;
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      String arrName = getNamePrefix() + "_arr";
      serialize
          .addStatement("$T $L = $L.get(obj)", Object.class, arrName, getHandleName())
          .beginControlFlow("if ($L == null)", arrName)
          .addStatement("codedOut.writeInt32NoTag(0)")
          .nextControlFlow("else")
          .addStatement(
              "$T.serializeObjectArray(context, codedOut, $L)", ArrayProcessor.class, arrName)
          .endControlFlow();
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      String lengthName = getNamePrefix() + "_length";
      String arrName = getNamePrefix() + "_arr";
      deserialize
          .addStatement("int $L = codedIn.readInt32()", lengthName)
          .beginControlFlow("if ($L > 0)", lengthName)
          .addStatement("$L--", lengthName)
          .addStatement(
              "$T[] $L = new $T[$L]", componentTypeName, arrName, componentTypeName, lengthName)
          .addStatement(
              "$L.invokeExact($L, ($T) $L)",
              getSetterName(),
              getTargetExpr(),
              Object.class,
              arrName)
          .addStatement(
              "$T.deserializeObjectArray(context, codedIn, $L, $L)",
              ArrayProcessor.class,
              arrName,
              lengthName)
          .endControlFlow();
    }
  }

  private static final class BooleanFieldGenerator extends HandleFieldGenerator {
    private BooleanFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, boolean.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeBoolNoTag((boolean) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readBool())", getSetterName(), getTargetExpr());
    }
  }

  private static final class ByteFieldGenerator extends HandleFieldGenerator {
    private ByteFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, byte.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeRawByte((byte) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readRawByte())", getSetterName(), getTargetExpr());
    }
  }

  private static final class CharFieldGenerator extends HandleFieldGenerator {
    private CharFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, char.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "$T.writeChar(codedOut, (char) $L.get(obj))", CodecHelpers.class, getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, $T.readChar(codedIn))",
          getSetterName(),
          getTargetExpr(),
          CodecHelpers.class);
    }
  }

  private static final class DoubleFieldGenerator extends HandleFieldGenerator {
    private DoubleFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, double.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeDoubleNoTag((double) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readDouble())", getSetterName(), getTargetExpr());
    }
  }

  private static final class FloatFieldGenerator extends HandleFieldGenerator {
    private FloatFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, float.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeFloatNoTag((float) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readFloat())", getSetterName(), getTargetExpr());
    }
  }

  private static final class IntFieldGenerator extends HandleFieldGenerator {
    private IntFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, int.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeInt32NoTag((int) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readInt32())", getSetterName(), getTargetExpr());
    }
  }

  private static final class LongFieldGenerator extends HandleFieldGenerator {
    private LongFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, long.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("codedOut.writeInt64NoTag((long) $L.get(obj))", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, codedIn.readInt64())", getSetterName(), getTargetExpr());
    }
  }

  private static final class ShortFieldGenerator extends HandleFieldGenerator {
    private ShortFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel, short.class);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "$T.writeShort(codedOut, (short) $L.get(obj))", CodecHelpers.class, getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$L.invokeExact($L, $T.readShort(codedIn))",
          getSetterName(),
          getTargetExpr(),
          CodecHelpers.class);
    }
  }

  private static final class ObjectFieldGenerator extends HandleFieldGenerator {
    private final String codecClassName;
    private final TypeName encodedTypeName;

    private ObjectFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        String codecClassName,
        TypeName encodedTypeName) {
      super(variable, typeName, hierarchyLevel, Object.class);
      this.codecClassName = codecClassName;
      this.encodedTypeName = encodedTypeName;
    }

    private String getSetterMethodName() {
      return "set_" + getNamePrefix();
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement("context.serialize($L.get(obj), codedOut)", getHandleName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "context.deserialize(codedIn, instance, $L::$L)", codecClassName, getSetterMethodName());
    }

    @Override
    void generateAuxiliaryStaticMethods(TypeSpec.Builder classBuilder) {
      // MethodHandle.invokeExact declares throws Throwable, which FieldSetter does not allow.
      // Field setters never throw checked exceptions, so propagate unchecked exceptions/errors
      // as-is and wrap any impossible checked Throwable in AssertionError.
      classBuilder.addMethod(
          MethodSpec.methodBuilder(getSetterMethodName())
              .addModifiers(Modifier.PRIVATE, Modifier.STATIC)
              .returns(void.class)
              .addParameter(encodedTypeName, "instance")
              .addParameter(Object.class, "value")
              .beginControlFlow("try")
              .addStatement("$L.invokeExact($L, value)", getSetterName(), getTargetExpr())
              .nextControlFlow("catch ($T|$T e)", RuntimeException.class, Error.class)
              .addStatement("throw e")
              .nextControlFlow("catch ($T t)", Throwable.class)
              .addStatement("throw new $T(t)", AssertionError.class)
              .endControlFlow()
              .build());
    }
  }
}
