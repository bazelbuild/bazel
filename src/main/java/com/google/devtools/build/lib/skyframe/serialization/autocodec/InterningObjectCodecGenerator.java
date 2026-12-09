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

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.Initializers.getCodecClassName;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getClassLineage;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getErasure;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.isSerializableField;
import static javax.lang.model.util.ElementFilter.fieldsIn;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.skyframe.serialization.AsyncDeserializationContext;
import com.google.devtools.build.lib.skyframe.serialization.InterningObjectCodec;
import com.google.devtools.build.lib.skyframe.serialization.SerializationException;
import com.google.devtools.build.lib.unsafe.UnsafeProvider;
import com.google.protobuf.CodedInputStream;
import com.squareup.javapoet.ClassName;
import com.squareup.javapoet.MethodSpec;
import com.squareup.javapoet.ParameterizedTypeName;
import com.squareup.javapoet.TypeName;
import com.squareup.javapoet.TypeSpec;
import java.io.IOException;
import java.util.List;
import javax.annotation.processing.ProcessingEnvironment;
import javax.lang.model.element.ExecutableElement;
import javax.lang.model.element.Modifier;
import javax.lang.model.element.TypeElement;
import javax.lang.model.element.VariableElement;
import javax.lang.model.type.TypeKind;

/** Generates instances of {@link InterningObjectCodec}. */
final class InterningObjectCodecGenerator extends CodecGenerator {

  InterningObjectCodecGenerator(ProcessingEnvironment env) {
    super(env);
  }

  @Override
  ImmutableList<FieldGenerator> getFieldGenerators(TypeElement type)
      throws SerializationProcessingException {
    ImmutableList<TypeElement> types = getClassLineage(type, env);
    String codecClassName = getCodecClassName(type);
    TypeName encodedTypeName = getErasure(type, env);

    ImmutableList.Builder<FieldGenerator> result = ImmutableList.builder();
    // Iterates in reverse order so variables are ordered highest superclass first, as they would
    // be ordered in the class layout.
    for (int i = types.size() - 1; i >= 0; i--) {
      for (VariableElement variable : fieldsIn(types.get(i).getEnclosedElements())) {
        if (!isSerializableField(variable)) {
          continue;
        }
        result.add(
            InterningObjectCodecFieldGenerators.create(
                variable, i, codecClassName, encodedTypeName, env));
      }
    }
    return result.build();
  }

  @Override
  void performAdditionalCodecInitialization(
      TypeSpec.Builder classBuilder,
      TypeElement encodedType,
      ExecutableElement internMethod,
      AutoCodecAnnotation annotation,
      List<? extends FieldGenerator> fieldGenerators) {
    TypeName encodedTypeName = getErasure(encodedType, env);
    classBuilder.superclass(
        ParameterizedTypeName.get(ClassName.get(InterningObjectCodec.class), encodedTypeName));

    classBuilder.addMethod(
        MethodSpec.constructorBuilder()
            .addStatement(
                "int runtimeFieldCount = $T.getSerializableFieldCount($T.class)",
                RuntimeHelpers.class,
                encodedTypeName)
            .beginControlFlow("if (runtimeFieldCount != $L)", fieldGenerators.size())
            .addStatement(
                "throw new IllegalStateException(\"$T's AutoCodec expected $L fields, but there"
                    + " were \" + runtimeFieldCount + \" serializable fields at runtime. See"
                    + " b/319301818 for explanation and workaround.\")",
                encodedTypeName,
                fieldGenerators.size())
            .endControlFlow()
            .build());

    // Defines the `InterningObjectCodec.intern` implementation.
    VariableElement param = getOnlyElement(internMethod.getParameters());
    classBuilder.addMethod(
        MethodSpec.methodBuilder("intern")
            .addModifiers(Modifier.PUBLIC)
            .addAnnotation(Override.class)
            .addParameter(getErasure(param.asType(), env), "value")
            .returns(encodedTypeName)
            .addStatement("return $T.$L(value)", encodedTypeName, internMethod.getSimpleName())
            .build());
  }

  /** Initializes the {@link InterningObjectCodec#deserializeInterned} method. */
  @Override
  MethodSpec.Builder initializeDeserializeMethod(
      TypeName typeName, ImmutableList<FieldGenerator> fieldGenerators) {
    MethodSpec.Builder builder =
        MethodSpec.methodBuilder("deserializeInterned")
            .addModifiers(Modifier.PUBLIC)
            .returns(typeName)
            .addAnnotation(Override.class)
            .addException(SerializationException.class)
            .addException(IOException.class)
            .addParameter(AsyncDeserializationContext.class, "context")
            .addParameter(CodedInputStream.class, "codedIn")
            .addStatement("$T instance", typeName)
            .beginControlFlow("try")
            .addStatement(
                "instance = ($T) $T.unsafe().allocateInstance($T.class)",
                typeName,
                UnsafeProvider.class,
                typeName)
            .nextControlFlow("catch ($T e)", ReflectiveOperationException.class)
            .addStatement("throw new $T(e)", IllegalStateException.class)
            .endControlFlow();
    if (hasDirectSetterInvoke(fieldGenerators)) {
      builder.beginControlFlow("try");
    }
    return builder;
  }

  @Override
  void finishDeserializeMethod(
      MethodSpec.Builder deserialize, ImmutableList<FieldGenerator> fieldGenerators) {
    if (hasDirectSetterInvoke(fieldGenerators)) {
      // MethodHandle.invokeExact declares throws Throwable, so javac requires catching Throwable
      // even though field setters never throw checked exceptions. Rethrow declared checked
      // exceptions (from codedIn/context/ArrayProcessor calls in the same try block) and
      // unchecked exceptions/errors as-is so only impossible checked Throwables become
      // AssertionError.
      deserialize
          .nextControlFlow(
              "catch ($T|$T|$T|$T e)",
              SerializationException.class,
              IOException.class,
              RuntimeException.class,
              Error.class)
          .addStatement("throw e")
          .nextControlFlow("catch ($T t)", Throwable.class)
          .addStatement("throw new $T(t)", AssertionError.class)
          .endControlFlow();
    }
    deserialize.addStatement("return instance");
  }

  /**
   * Returns true if any field generator emits a direct {@code MethodHandle.invokeExact} inside
   * {@code deserializeInterned}.
   *
   * <p>Primitive and array fields are written synchronously inside {@code deserializeInterned},
   * whereas object fields delegate asynchronously to {@code set_<field>} helper methods that handle
   * {@code invokeExact}'s {@code throws Throwable} locally.
   */
  private static boolean hasDirectSetterInvoke(ImmutableList<FieldGenerator> fieldGenerators) {
    return fieldGenerators.stream()
        .anyMatch(g -> {
          TypeKind kind = g.getType().getKind();
          return kind.isPrimitive() || kind == TypeKind.ARRAY;
        });
  }
}
