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
import static org.junit.Assume.assumeFalse;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.protobuf.ByteString;
import com.sun.tools.javac.file.JavacFileManager;
import com.sun.tools.javac.util.Context;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.tools.JavaFileManager.Location;
import javax.tools.JavaFileObject.Kind;
import javax.tools.StandardLocation;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests that {@link SystemImageCache} turns itself off without access to javac's handler of the
 * system modules, which {@code --add-opens=jdk.compiler/com.sun.tools.javac.file} gives.
 */
@RunWith(JUnit4.class)
public class SystemImageCacheWithoutAccessTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  @Test
  public void javacReadsTheImageItself() throws Exception {
    assumeFalse(System.getProperty("os.name", "").startsWith("Windows"));
    assertThat(SystemImageCache.INSTANCE).isNull();

    // The image of the test's runtime at another path, which javac reads like another runtime's.
    Path javaHome = Path.of(System.getProperty("java.home"));
    Path system = temporaryFolder.getRoot().toPath().resolve("jdk");
    Path lib = Files.createDirectories(system.resolve("lib"));
    for (String file : ImmutableList.of("modules", "jrt-fs.jar")) {
      Files.createSymbolicLink(lib.resolve(file), javaHome.resolve("lib").resolve(file));
    }
    ImmutableMap<String, ByteString> digests =
        ImmutableMap.of(
            lib.resolve("modules").toString(),
            ByteString.copyFromUtf8("modules"),
            lib.resolve("jrt-fs.jar").toString(),
            ByteString.copyFromUtf8("jrt-fs"));
    SystemImageCache cache = new SystemImageCache(4);
    try (JavacFileManager fileManager =
        new BlazeJavacMain.ClassloaderMaskingFileManager(new Context(), cache, digests)) {
      fileManager.setLocationFromPaths(StandardLocation.SYSTEM_MODULES, ImmutableList.of(system));
      Location base =
          fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
      assertThat(fileManager.getJavaFileForInput(base, "java.lang.Object", Kind.CLASS)).isNotNull();
    }
    assertThat(cache.opened()).isEqualTo(0);
  }
}
