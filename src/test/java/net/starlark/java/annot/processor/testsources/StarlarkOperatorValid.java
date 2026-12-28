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
import net.starlark.java.annot.StarlarkBuiltin;
import net.starlark.java.annot.StarlarkOperator;
import net.starlark.java.eval.NoneType;
import net.starlark.java.eval.StarlarkIndexable;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.eval.StarlarkValue;

/** Test source file verifying valid {@link StarlarkOperator} annotations. */
public final class StarlarkOperatorValid {
  /** Valid non-threaded indexable with explicit key and union return types. */
  @StarlarkBuiltin(name = "Idx", documented = false)
  public static final class Idx implements StarlarkIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = String.class)},
        returnTypes = {@ParamType(type = String.class), @ParamType(type = NoneType.class)})
    public Object getIndex(StarlarkSemantics semantics, Object key) {
      return null;
    }

    @Override
    @StarlarkOperator(allowedKeyTypes = {@ParamType(type = String.class)})
    public boolean containsKey(StarlarkSemantics semantics, Object key) {
      return false;
    }
  }

  /** Valid indexable relying on covariant Java return type. */
  @StarlarkBuiltin(name = "CovariantIdx", documented = false)
  public static final class CovariantIdx implements StarlarkIndexable {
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

  /** Valid threaded indexable. */
  @StarlarkBuiltin(name = "ThreadedIdx", documented = false)
  public static final class ThreadedIdx implements StarlarkValue, StarlarkIndexable.Threaded {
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

  /** Valid interface redeclaring {@code getIndex}. */
  @StarlarkBuiltin(name = "ApiIdx", documented = false)
  public interface ApiIdx extends StarlarkIndexable {
    @Override
    @StarlarkOperator(
        allowedKeyTypes = {@ParamType(type = String.class)},
        returnTypes = {@ParamType(type = String.class)})
    Object getIndex(StarlarkSemantics semantics, Object key);
  }
}
