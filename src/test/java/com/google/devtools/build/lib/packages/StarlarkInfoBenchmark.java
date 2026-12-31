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

package com.google.devtools.build.lib.packages;

import static java.util.concurrent.TimeUnit.NANOSECONDS;

import java.util.LinkedHashMap;
import net.starlark.java.eval.Module;
import net.starlark.java.eval.Mutability;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkCallable;
import net.starlark.java.eval.StarlarkInt;
import net.starlark.java.eval.StarlarkSemantics;
import net.starlark.java.eval.StarlarkThread;
import net.starlark.java.syntax.ParserInput;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OperationsPerInvocation;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

/**
 * Measures field reads on a {@link StarlarkInfo} from Java and Starlark.
 *
 * <p>Run {@code bazel run
 * //src/test/java/com/google/devtools/build/lib/packages:StarlarkInfoBenchmark -- -prof gc} to
 * include allocated bytes per field read.
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(NANOSECONDS)
@State(Scope.Thread)
@Warmup(iterations = 4, time = 2)
@Measurement(iterations = 4, time = 2)
@Fork(3)
public class StarlarkInfoBenchmark {

  private static final int FIELD_COUNT = 32;
  private static final int READS = 16_384;

  private final String[] fieldNames = new String[FIELD_COUNT];
  private final StarlarkInt readCount = StarlarkInt.of(READS);
  private StarlarkInfo info;
  private int cursor;
  private Mutability mutability;
  private StarlarkThread thread;
  private StarlarkCallable readFields;

  @Setup
  public void setUp() throws Exception {
    var fields = new LinkedHashMap<String, Object>();
    for (int i = 0; i < FIELD_COUNT; i++) {
      fieldNames[i] = "member_" + i;
      fields.put(fieldNames[i], StarlarkInt.of(i));
    }
    info = StarlarkInfo.create(StructProvider.STRUCT, fields);
    for (String name : fieldNames) {
      if (!fields.get(name).equals(info.getValue(name))) {
        throw new AssertionError("getValue returned the wrong value for " + name);
      }
    }

    mutability = Mutability.create("field reads");
    thread = StarlarkThread.createTransient(mutability, StarlarkSemantics.DEFAULT);
    Module module = Module.create();
    Starlark.execFile(
        ParserInput.fromString(
            """
            def read_fields(info, n):
                for _ in range(n):
                    value = info.member_23
                return value
            """,
            "field_reads.star"),
        module,
        thread);
    readFields = (StarlarkCallable) module.getGlobal("read_fields");

    long before = thread.getExecutedSteps();
    if (!StarlarkInt.of(23).equals(starlarkFieldRead())) {
      throw new AssertionError("read_fields returned the wrong field value");
    }
    System.out.printf(
        "%d member_23 reads took %d Starlark steps%n", READS, thread.getExecutedSteps() - before);
  }

  @TearDown
  public void tearDown() {
    mutability.close();
  }

  @Benchmark
  public Object javaFieldRead() {
    String name = fieldNames[cursor];
    cursor = (cursor + 1) % FIELD_COUNT;
    return info.getValue(name);
  }

  @Benchmark
  @OperationsPerInvocation(READS)
  public Object starlarkFieldRead() throws Exception {
    return Starlark.positionalOnlyCall(thread, readFields, info, readCount);
  }
}
