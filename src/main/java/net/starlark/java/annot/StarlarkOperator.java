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
package net.starlark.java.annot;

import com.google.errorprone.annotations.Keep;
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Annotates a Java method implementing a Starlark operator ({@code getIndex} or {@code
 * containsKey}) with static type information for auto-generated {@link StarlarkBuiltin} types.
 *
 * <p>Methods having this annotation must satisfy the following requirements, which are enforced at
 * compile time by {@link net.starlark.java.annot.processor.StarlarkMethodProcessor}:
 *
 * <ul>
 *   <li>The method must be public and non-static, and must not also be annotated with {@link
 *       StarlarkMethod}.
 *   <li>The enclosing class or interface must be directly annotated with {@link StarlarkBuiltin}.
 *   <li>The method must implement or redeclare {@code getIndex} or {@code containsKey} from {@code
 *       StarlarkIndexable}, {@code StarlarkIndexable.Threaded}, or {@code
 *       StarlarkMembershipTestable}.
 *   <li>Each entry of {@link #allowedKeyTypes} must be assignable to the Java key parameter type.
 *   <li>{@link #returnTypes} may only be specified on {@code getIndex} (not {@code containsKey},
 *       which always returns {@code bool}), and each entry must be assignable to the erased Java
 *       return type.
 * </ul>
 */
@Keep
@Target({ElementType.METHOD})
@Retention(RetentionPolicy.RUNTIME)
public @interface StarlarkOperator {

  /**
   * List of allowed types for the operator's key parameter.
   *
   * <p>The array may be omitted, in which case any key type ({@code Any}) is allowed.
   *
   * <p>If the operator should accept {@code None}, {@code NoneType} should be in this list.
   */
  ParamType[] allowedKeyTypes() default {};

  /**
   * List of allowed return types for the operator (only valid on {@code getIndex}).
   *
   * <p>The array may be omitted, in which case the return type is inferred from the Java method's
   * generic return type (with {@code Object} mapped to {@code Any}, and {@code StarlarkValue}
   * mapped to {@code object}).
   *
   * <p>If the operator may return {@code None}, {@code NoneType} should be in this list.
   */
  ParamType[] returnTypes() default {};
}
