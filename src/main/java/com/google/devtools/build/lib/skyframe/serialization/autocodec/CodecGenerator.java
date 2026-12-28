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

import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.Initializers.initializeCodecClassBuilder;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.Initializers.initializeSerializeMethodBuilder;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getClassLineage;
import static com.google.devtools.build.lib.skyframe.serialization.autocodec.TypeOperations.getErasure;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.skyframe.serialization.ObjectCodec;
import com.squareup.javapoet.CodeBlock;
import com.squareup.javapoet.MethodSpec;
import com.squareup.javapoet.TypeName;
import com.squareup.javapoet.TypeSpec;
import java.lang.invoke.MethodHandles;
import java.util.List;
import javax.annotation.processing.ProcessingEnvironment;
import javax.lang.model.element.ExecutableElement;
import javax.lang.model.element.TypeElement;

/** Defines an abstract strategy for generating {@link ObjectCodec} implementations. */
// TODO(b/297857068): migrate other types to this class.
abstract class CodecGenerator {
  /** Prefix for static-initializer variables holding {@link MethodHandles.Lookup} instances. */
  static final String LOOKUP_NAME = "lookup";

  final ProcessingEnvironment env;

  CodecGenerator(ProcessingEnvironment env) {
    this.env = env;
  }

  /** Creates the codec by delegating lower level implementation methods. */
  final TypeSpec defineCodec(
      TypeElement encodedType, AutoCodecAnnotation annotation, ExecutableElement instantiator)
      throws SerializationProcessingException {
    ImmutableList<FieldGenerator> fieldGenerators = getFieldGenerators(encodedType);

    TypeSpec.Builder classBuilder = initializeCodecClassBuilder(encodedType, annotation, env);
    TypeName encodedTypeName = getErasure(encodedType, env);
    performAdditionalCodecInitialization(
        classBuilder, encodedType, instantiator, annotation, fieldGenerators);

    ImmutableSet<Integer> classLevelsNeedingLookups =
        fieldGenerators.stream()
            .filter(g -> g.getGetterName() == null)
            .map(FieldGenerator::getHierarchyLevel)
            .collect(toImmutableSet());
    CodeBlock.Builder staticInitializer = CodeBlock.builder();
    if (!classLevelsNeedingLookups.isEmpty()) {
      initializeStaticInitializer(staticInitializer, encodedType, classLevelsNeedingLookups);
    }
    MethodSpec.Builder serialize = initializeSerializeMethodBuilder(encodedType, annotation, env);
    MethodSpec.Builder deserialize = initializeDeserializeMethod(encodedTypeName, fieldGenerators);

    for (FieldGenerator generator : fieldGenerators) {
      generator.generateStaticHandles(classBuilder, staticInitializer);
      generator.generateAuxiliaryStaticMembers(classBuilder, staticInitializer);
      generator.generateSerializeCode(serialize);
      generator.generateDeserializeCode(deserialize);
    }

    if (!classLevelsNeedingLookups.isEmpty()) {
      finishStaticInitializer(staticInitializer);
      classBuilder.addStaticBlock(staticInitializer.build());
    }

    finishDeserializeMethod(deserialize, fieldGenerators);

    classBuilder.addMethod(serialize.build()).addMethod(deserialize.build());
    // Static helpers added to the end of the class.
    for (FieldGenerator generator : fieldGenerators) {
      generator.generateAuxiliaryStaticMethods(classBuilder);
    }
    return classBuilder.build();
  }

  /** Creates {@link FieldGenerator} instances that generate code for serialized fields. */
  abstract ImmutableList<FieldGenerator> getFieldGenerators(TypeElement type)
      throws SerializationProcessingException;

  /**
   * Performs additional initialization steps on the codec being created.
   *
   * <p>Adds the correct superclass. May define additional field-independent methods.
   */
  abstract void performAdditionalCodecInitialization(
      TypeSpec.Builder classBuilder,
      TypeElement encodedType,
      ExecutableElement instantiator,
      AutoCodecAnnotation annotation,
      List<? extends FieldGenerator> fieldGenerators);

  /** Initializes the method that performs deserialization work. */
  abstract MethodSpec.Builder initializeDeserializeMethod(
      TypeName typeName, ImmutableList<FieldGenerator> fieldGenerators);

  /**
   * Adds field-independent code at the end of the deserialization method after per-field code is
   * added.
   */
  abstract void finishDeserializeMethod(
      MethodSpec.Builder deserialize, ImmutableList<FieldGenerator> fieldGenerators);

  /** Initializes the (mostly) field-independent parts of the static initializer. */
  private void initializeStaticInitializer(
      CodeBlock.Builder staticInitializer,
      TypeElement encodedType,
      ImmutableSet<Integer> classLevelsNeedingLookups) {
    // The per-field section of the static initializer performs reflective operations to obtain
    // handles to the variables. These are enclosed in a common try-catch block.
    staticInitializer.beginControlFlow("try");
    // Adds static-initializer-scoped MethodHandles.Lookup variables named `LOOKUP_NAME<N>`, where
    // <N> is the hierarchy level of the lookup, for each hierarchy level accessed via VarHandle.
    ImmutableList<TypeElement> lineage = getClassLineage(encodedType, env);
    for (int level : classLevelsNeedingLookups) {
      staticInitializer.addStatement(
          "$T $L = $T.privateLookupIn($T.class, $T.lookup())",
          MethodHandles.Lookup.class,
          LOOKUP_NAME + level,
          MethodHandles.class,
          getErasure(lineage.get(level), env),
          MethodHandles.class);
    }
  }

  /** Closes the common try-catch block opened by {@link #initializeStaticInitializer}. */
  private static void finishStaticInitializer(CodeBlock.Builder staticInitializer) {
    // There are fields not retrieved by getters. The per-field section of the static initializer
    // performs reflective operations to obtain handles to the variables. These are enclosed in a
    // common try-catch block.
    staticInitializer
        .nextControlFlow(
            "catch ($T|$T e)", NoSuchFieldException.class, IllegalAccessException.class)
        .addStatement("throw new $T(e)", AssertionError.class)
        .endControlFlow();
  }
}
