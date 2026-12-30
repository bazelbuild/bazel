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

package com.google.devtools.build.buildjar.javac;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;

import com.google.common.collect.ImmutableList;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests where {@link BlazeJavacMain} accepts the sources of a module. */
@RunWith(JUnit4.class)
public class ModuleSourcePathTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private Path moduleInfo;
  private Path source;

  @Before
  public void writeSources() throws IOException {
    moduleInfo = temporaryFolder.newFolder("checked_in").toPath().resolve("module-info.java");
    Files.writeString(moduleInfo, "module a {}");
    source = temporaryFolder.newFolder("generated").toPath().resolve("A.java");
    Files.writeString(source, "package a; class A {}");
  }

  @Test
  public void sourceOutsideOfModuleInfoDirectory() throws Exception {
    assertCompiles(compile(ImmutableList.of(), moduleInfo, source));
  }

  @Test
  public void symlinkedSources() throws Exception {
    Path sandbox = temporaryFolder.newFolder("sandbox").toPath();
    assertCompiles(
        compile(
            ImmutableList.of(),
            Files.createSymbolicLink(sandbox.resolve("module-info.java"), moduleInfo),
            Files.createSymbolicLink(sandbox.resolve("A.java"), source)));
  }

  @Test
  public void undeclaredSourceIsNotCompiled() throws Exception {
    Path directory = Files.createDirectory(moduleInfo.resolveSibling("a"));
    Files.writeString(directory.resolve("Undeclared.java"), "package a; class Undeclared {}");
    Path user = moduleInfo.resolveSibling("User.java");
    Files.writeString(user, "package a; class User extends Undeclared {}");

    BlazeJavacResult result = compile(ImmutableList.of(), moduleInfo, user);

    assertThat(result.isOk()).isFalse();
    assertThat(result.diagnostics().toString()).contains("cannot find symbol");
  }

  @Test
  public void explicitSourcePath() throws Exception {
    ImmutableList<Path> sourcePath = ImmutableList.of(moduleInfo.getParent(), source.getParent());
    assertCompiles(compile(sourcePath, moduleInfo, source));
  }

  @Test
  public void sourceOutsideOfExplicitSourcePath() throws Exception {
    BlazeJavacResult result = compile(ImmutableList.of(moduleInfo.getParent()), moduleInfo, source);

    assertThat(result.isOk()).isFalse();
    assertThat(result.diagnostics().toString()).contains("file should be on source path");
  }

  private BlazeJavacResult compile(ImmutableList<Path> sourcePath, Path... sources)
      throws IOException {
    return BlazeJavacMain.compile(
        BlazeJavacArguments.builder()
            .sourcePath(sourcePath)
            .sourceFiles(ImmutableList.copyOf(sources))
            .classOutput(temporaryFolder.newFolder("classes").toPath())
            .build());
  }

  private void assertCompiles(BlazeJavacResult result) {
    assertWithMessage("%s%s", result.output(), result.diagnostics()).that(result.isOk()).isTrue();
    Path classes = temporaryFolder.getRoot().toPath().resolve("classes");
    assertThat(Files.exists(classes.resolve("module-info.class"))).isTrue();
    assertThat(Files.exists(classes.resolve("a/A.class"))).isTrue();
  }
}
