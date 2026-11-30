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

import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getErasure;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.resolveBaseArrayComponentType;

import com.google.devtools.build.lib.skyframe.serialization.ArrayProcessor;
import com.google.devtools.build.lib.skyframe.serialization.CodecHelpers;
import com.google.devtools.build.lib.unsafe.UnsafeProvider;
import com.squareup.javapoet.ClassName;
import com.squareup.javapoet.CodeBlock;
import com.squareup.javapoet.MethodSpec;
import com.squareup.javapoet.ParameterizedTypeName;
import com.squareup.javapoet.TypeName;
import com.squareup.javapoet.TypeSpec;
import com.squareup.javapoet.WildcardTypeName;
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
      VariableElement variable, int hierarchyLevel, ProcessingEnvironment env)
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
      case TYPEVAR, DECLARED -> new ObjectFieldGenerator(variable, typeName, hierarchyLevel);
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

  /** Implementation that uses field offsets as handles. */
  private abstract static class OffsetFieldGenerator extends FieldGenerator {
    private OffsetFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(
          variable.getSimpleName(),
          variable.asType(),
          typeName,
          ClassName.get((TypeElement) variable.getEnclosingElement()),
          hierarchyLevel);
    }

    final String getFieldLocalName() {
      return getNamePrefix() + "_field";
    }

    final String getOffsetName() {
      return getNamePrefix() + "_offset";
    }

    @Override
    final void generateStaticHandle(
        TypeSpec.Builder classBuilder, CodeBlock.Builder staticInitializer) {
      classBuilder.addField(
          long.class, getOffsetName(), Modifier.PRIVATE, Modifier.STATIC, Modifier.FINAL);
      staticInitializer
          .addStatement(
              "$T $L = $T.class.getDeclaredField($S)",
              Field.class,
              getFieldLocalName(),
              getParentName(),
              getParameterName())
          .addStatement(
              "$L = $T.unsafe().objectFieldOffset($L)",
              getOffsetName(),
              UnsafeProvider.class,
              getFieldLocalName());
    }
  }

  private static final class NestedArrayFieldGenerator extends OffsetFieldGenerator {
    private final String processorName;

    private NestedArrayFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        TypeKind baseComponentKind) {
      super(variable, typeName, hierarchyLevel);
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
          "$T.$L.serialize(context, codedOut, $L, $T.unsafe().getObject(obj, $L))",
          ArrayProcessor.class,
          processorName,
          getTypeMemberName(),
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putObject(instance, $L, $T.$L.deserialize(context, codedIn, $L))",
          UnsafeProvider.class,
          getOffsetName(),
          ArrayProcessor.class,
          processorName,
          getTypeMemberName());
    }
  }

  private static final class PrimitiveArrayFieldGenerator extends OffsetFieldGenerator {
    private final TypeKind componentType;

    private PrimitiveArrayFieldGenerator(
        VariableElement variable, TypeName typeName, TypeKind componentType, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
      this.componentType = componentType;
    }

    private String getProcessorName() {
      return componentType + "_ARRAY_PROCESSOR";
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      String objName = getNamePrefix() + "_obj";
      serialize
          .addStatement(
              "$T $L = $T.unsafe().getObject(obj, $L)",
              Object.class,
              objName,
              UnsafeProvider.class,
              getOffsetName())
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
              "$T.unsafe().putObject(instance, $L, $T.$L.deserializeArrayData(codedIn, $L))",
              UnsafeProvider.class,
              getOffsetName(),
              ArrayProcessor.class,
              getProcessorName(),
              lengthName)
          .endControlFlow();
    }
  }

  private static final class ObjectArrayFieldGenerator extends OffsetFieldGenerator {
    private final TypeName componentTypeName;

    private ObjectArrayFieldGenerator(
        VariableElement variable,
        TypeName typeName,
        int hierarchyLevel,
        TypeName componentTypeName) {
      super(variable, typeName, hierarchyLevel);
      this.componentTypeName = componentTypeName;
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      String arrName = getNamePrefix() + "_arr";
      serialize
          .addStatement(
              "$T $L = $T.unsafe().getObject(obj, $L)",
              Object.class,
              arrName,
              UnsafeProvider.class,
              getOffsetName())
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
              "$T.unsafe().putObject(instance, $L, $L)",
              UnsafeProvider.class,
              getOffsetName(),
              arrName)
          .addStatement(
              "$T.deserializeObjectArray(context, codedIn, $L, $L)",
              ArrayProcessor.class,
              arrName,
              lengthName)
          .endControlFlow();
    }
  }

  private static final class BooleanFieldGenerator extends OffsetFieldGenerator {
    private BooleanFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeBoolNoTag($T.unsafe().getBoolean(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putBoolean(instance, $L, codedIn.readBool())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class ByteFieldGenerator extends OffsetFieldGenerator {
    private ByteFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeRawByte($T.unsafe().getByte(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putByte(instance, $L, codedIn.readRawByte())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class CharFieldGenerator extends OffsetFieldGenerator {
    private CharFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "$T.writeChar(codedOut, $T.unsafe().getChar(obj, $L))",
          CodecHelpers.class,
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putChar(instance, $L, $T.readChar(codedIn))",
          UnsafeProvider.class,
          getOffsetName(),
          CodecHelpers.class);
    }
  }

  private static final class DoubleFieldGenerator extends OffsetFieldGenerator {
    private DoubleFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeDoubleNoTag($T.unsafe().getDouble(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putDouble(instance, $L, codedIn.readDouble())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class FloatFieldGenerator extends OffsetFieldGenerator {
    private FloatFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeFloatNoTag($T.unsafe().getFloat(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putFloat(instance, $L, codedIn.readFloat())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class IntFieldGenerator extends OffsetFieldGenerator {
    private IntFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeInt32NoTag($T.unsafe().getInt(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putInt(instance, $L, codedIn.readInt32())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class LongFieldGenerator extends OffsetFieldGenerator {
    private LongFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "codedOut.writeInt64NoTag($T.unsafe().getLong(obj, $L))",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putLong(instance, $L, codedIn.readInt64())",
          UnsafeProvider.class,
          getOffsetName());
    }
  }

  private static final class ShortFieldGenerator extends OffsetFieldGenerator {
    private ShortFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "$T.writeShort(codedOut, $T.unsafe().getShort(obj, $L))",
          CodecHelpers.class,
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement(
          "$T.unsafe().putShort(instance, $L, $T.readShort(codedIn))",
          UnsafeProvider.class,
          getOffsetName(),
          CodecHelpers.class);
    }
  }

  private static final class ObjectFieldGenerator extends OffsetFieldGenerator {
    private ObjectFieldGenerator(VariableElement variable, TypeName typeName, int hierarchyLevel) {
      super(variable, typeName, hierarchyLevel);
    }

    @Override
    void generateSerializeCode(MethodSpec.Builder serialize) {
      serialize.addStatement(
          "context.serialize($T.unsafe().getObject(obj, $L), codedOut)",
          UnsafeProvider.class,
          getOffsetName());
    }

    @Override
    void generateDeserializeCode(MethodSpec.Builder deserialize) {
      deserialize.addStatement("context.deserialize(codedIn, instance, $L)", getOffsetName());
    }
  }
}
