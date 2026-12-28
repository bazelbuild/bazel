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

package net.starlark.java.annot.processor.testsources;

import net.starlark.java.annot.ParamType;
import net.starlark.java.annot.StarlarkOperator;
import net.starlark.java.eval.StarlarkIndexable;
import net.starlark.java.eval.StarlarkSemantics;

/**
 * Test source file verifying that a class containing {@link StarlarkOperator} must be directly
 * annotated with {@code @StarlarkBuiltin}.
 */
public final class StarlarkOperatorWithoutBuiltin implements StarlarkIndexable {
  @Override
  @StarlarkOperator(allowedKeyTypes = {@ParamType(type = String.class)})
  public Object getIndex(StarlarkSemantics semantics, Object key) {
    return null;
  }

  @Override
  public boolean containsKey(StarlarkSemantics semantics, Object key) {
    return false;
  }
}
