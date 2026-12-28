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

import com.google.errorprone.annotations.Immutable;
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.syntax.StarlarkType;
import net.starlark.java.syntax.Types;

/** The Starlark {@code ...} value. */
@StarlarkBuiltin(name = "Ellipsis", documented = false, doc = "The Starlark {@code ...} value.")
@Immutable
public final class EllipsisValue implements StarlarkValue {

  static final EllipsisValue ELLIPSIS = new EllipsisValue();

  private EllipsisValue() {}

  // Invoked via reflection.
  public static StarlarkType getStarlarkType() {
    return Types.ELLIPSIS;
  }

  @Override
  public StarlarkType getStarlarkType(StarlarkSemantics semantics) {
    return Types.ELLIPSIS;
  }

  @Override
  public String toString() {
    return "...";
  }

  @Override
  public boolean isImmutable() {
    return true;
  }

  @Override
  public boolean isAcyclic() {
    return true;
  }

  @Override
  public boolean truth() {
    return true;
  }

  @Override
  public void repr(Printer printer, StarlarkSemantics semantics) {
    printer.append("...");
  }

  // Singleton
  @Override
  public boolean equals(Object other) {
    return other instanceof EllipsisValue;
  }

  // Singleton
  @Override
  public int hashCode() {
    return EllipsisValue.class.hashCode();
  }
}
