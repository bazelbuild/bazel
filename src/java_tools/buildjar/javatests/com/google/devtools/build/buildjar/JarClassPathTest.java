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
import com.google.devtools.build.buildjar.javac.BlazeJavacMain;
import com.google.devtools.build.buildjar.javac.BlazeJavacResult;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.jar.Attributes;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.jar.Manifest;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests that javac ignores the {@code Class-Path} attribute in the manifests of jars. */
@RunWith(JUnit4.class)
public class JarClassPathTest {

  @Rule public final TemporaryFolder tmp = new TemporaryFolder();

  @Test
  public void missingJarInManifest_isNotReported() throws Exception {
    Path jar = createJar("dep.jar", "missing.jar");

    BlazeJavacResult result = compile("A", "class A {}", ImmutableList.of(jar), "-Werror");

    assertThat(result.diagnostics()).isEmpty();
    assertThat(result.isOk()).isTrue();
  }

  @Test
  public void existingJarInManifest_isNotOnTheClassPath() throws Exception {
    assertThat(compile("B", "public class B {}", ImmutableList.of()).isOk()).isTrue();
    Path undeclared = createJar("undeclared.jar", "", classOutput("B").resolve("B.class"));
    Path jar = createJar("dep.jar", "undeclared.jar");
    String source = "class A { B b; }";

    assertThat(compile("A", source, ImmutableList.of(jar)).isOk()).isFalse();
    assertThat(compile("A", source, ImmutableList.of(jar, undeclared)).isOk()).isTrue();
  }

  private BlazeJavacResult compile(
      String className, String source, ImmutableList<Path> classPath, String... javacOptions)
      throws IOException {
    Path sourceFile = tmp.getRoot().toPath().resolve(className + ".java");
    Files.writeString(sourceFile, source);
    return BlazeJavacMain.compile(
        BlazeJavacArguments.builder()
            .sourceFiles(ImmutableList.of(sourceFile))
            .classPath(classPath)
            .classOutput(Files.createDirectories(classOutput(className)))
            .javacOptions(ImmutableList.copyOf(javacOptions))
            .build());
  }

  private Path classOutput(String className) {
    return tmp.getRoot().toPath().resolve(className + "_classes");
  }

  /** Creates a jar with the given {@code Class-Path} and class files in the default package. */
  private Path createJar(String name, String classPath, Path... classFiles) throws IOException {
    Manifest manifest = new Manifest();
    Attributes attributes = manifest.getMainAttributes();
    attributes.put(Attributes.Name.MANIFEST_VERSION, "1.0");
    attributes.put(Attributes.Name.CLASS_PATH, classPath);
    Path jar = tmp.getRoot().toPath().resolve(name);
    try (JarOutputStream out = new JarOutputStream(Files.newOutputStream(jar), manifest)) {
      for (Path classFile : classFiles) {
        out.putNextEntry(new JarEntry(classFile.getFileName().toString()));
        Files.copy(classFile, out);
      }
    }
    return jar;
  }
}
