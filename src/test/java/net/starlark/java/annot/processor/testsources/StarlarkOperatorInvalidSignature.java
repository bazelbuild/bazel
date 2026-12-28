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

import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkOperator;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkValue;

/**
 * Test source file verifying that a {@link StarlarkOperator}-annotated method must override an
 * appropriate method from StarlarkIndexable, StarlarkIndexable.Threaded, or
 * StarlarkMembershipTestable.
 */
@StarlarkBuiltin(name = "StarlarkOperatorInvalidSignature", documented = false)
public final class StarlarkOperatorInvalidSignature implements StarlarkValue {
  @StarlarkOperator
  // Does not override StarlarkIndexable#getIndex - `key` is String instead of Object.
  public Object getIndex(StarlarkSemantics semantics, String key) {
    return null;
  }
}
