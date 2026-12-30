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

package com.google.devtools.build.buildjar;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.buildjar.javac.BlazeJavacArguments;
import com.google.devtools.build.buildjar.javac.BlazeJavacResult;
import com.google.devtools.build.buildjar.javac.BlazeJavacResult.Status;
import com.google.devtools.build.buildjar.javac.statistics.BlazeJavacStatistics;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests that {@link ReducedClasspathJavaLibraryBuilder} leaves lost cached inputs to JavaBuilder.
 */
@RunWith(JUnit4.class)
public class ReducedClasspathJavaLibraryBuilderTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  /** Compiles with a reduced class path, and returns javac's result and how often it ran. */
  private Result compile(String mode, BlazeJavacResult javacResult) throws Exception {
    Path root = temporaryFolder.newFolder().toPath();
    Path source = Files.writeString(root.resolve("T.java"), "class T {}");
    Path lib = root.resolve("lib.jar");
    JavaLibraryBuildRequest build =
        new BazelJavaBuilder()
            .parse(
                ImmutableList.of(
                    "--output",
                    root.resolve("t.jar").toString(),
                    "--sources",
                    source.toString(),
                    "--classpath",
                    lib.toString(),
                    "--direct_dependencies",
                    lib.toString(),
                    "--reduce_classpath_mode",
                    mode,
                    "--target_label",
                    "//t:t"),
                Path.of(""));
    List<BlazeJavacArguments> runs = new ArrayList<>();
    BlazeJavacResult result;
    try (ReducedClasspathJavaLibraryBuilder builder = new ReducedClasspathJavaLibraryBuilder()) {
      result =
          builder.compileSources(
              build,
              arguments -> {
                runs.add(arguments);
                return javacResult;
              });
    }
    return new Result(result, runs.size());
  }

  private record Result(BlazeJavacResult result, int runs) {}

  /** Returns the result of a compilation that crashed, which always falls back. */
  private static BlazeJavacResult crash() {
    return BlazeJavacResult.createFullResult(
        Status.CRASH, ImmutableList.of(), "crash", BlazeJavacStatistics.empty());
  }

  @Test
  public void keepsTheResultsOfCompilationsThatLostCachedInputs() throws Exception {
    for (String mode : ImmutableList.of("JAVABUILDER_REDUCED", "BAZEL_REDUCED")) {
      Result compiled = compile(mode, crash().withLostCachedInputs());

      assertThat(compiled.runs()).isEqualTo(1);
      assertThat(compiled.result().status()).isEqualTo(Status.CRASH);
      assertThat(compiled.result().lostCachedInputs()).isTrue();
    }
  }

  @Test
  public void fallsBackToTheFullClassPath() throws Exception {
    assertThat(compile("JAVABUILDER_REDUCED", crash()).runs()).isEqualTo(2);
    assertThat(compile("BAZEL_REDUCED", crash()).result().status())
        .isEqualTo(Status.REQUIRES_FALLBACK);
  }
}
