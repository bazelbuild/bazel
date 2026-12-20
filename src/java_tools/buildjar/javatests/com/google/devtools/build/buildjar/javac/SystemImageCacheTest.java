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

import static com.google.common.collect.Iterables.getOnlyElement;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.MINUTES;
import static org.junit.Assume.assumeFalse;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Lists;
import com.google.common.hash.Hashing;
import com.google.protobuf.ByteString;
import com.sun.tools.javac.file.JavacFileManager;
import com.sun.tools.javac.main.Option;
import com.sun.tools.javac.util.Context;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.FileSystem;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import javax.tools.JavaFileManager.Location;
import javax.tools.JavaFileObject;
import javax.tools.JavaFileObject.Kind;
import javax.tools.StandardLocation;
import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests that {@link SystemImageCache} finds what javac finds, and when it reuses its images. */
@RunWith(JUnit4.class)
public class SystemImageCacheTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private final List<AutoCloseable> closeables = Collections.synchronizedList(new ArrayList<>());

  private Path image;

  @Before
  public void setUp() throws IOException {
    // A file that is open can't be deleted there, and the cache is off.
    assumeFalse(System.getProperty("os.name", "").startsWith("Windows"));
    image = image("jdk");
  }

  @After
  public void tearDown() throws Exception {
    for (AutoCloseable closeable : Lists.reverse(closeables)) {
      closeable.close();
    }
  }

  /**
   * Returns the image of the test's runtime at another path, so that javac reads it like the image
   * of another runtime.
   */
  private Path image(String name) throws IOException {
    Path javaHome = Path.of(System.getProperty("java.home"));
    Path home = temporaryFolder.getRoot().toPath().resolve(name);
    Path lib = Files.createDirectories(home.resolve("lib"));
    for (String file : ImmutableList.of("modules", "jrt-fs.jar")) {
      Files.createSymbolicLink(lib.resolve(file), javaHome.resolve("lib").resolve(file));
    }
    return home;
  }

  /** Digests for the files of an image, which differ for each version. */
  private static ImmutableMap<String, ByteString> digests(Path system, String version) {
    return ImmutableMap.of(
        system.resolve("lib").resolve("modules").toString(),
        ByteString.copyFromUtf8("modules " + version),
        system.resolve("lib").resolve("jrt-fs.jar").toString(),
        ByteString.copyFromUtf8("jrt-fs " + version));
  }

  /**
   * Returns the file manager of a compilation of JavaBuilder with the image as its system modules.
   */
  private JavacFileManager compilation(
      SystemImageCache cache, Path system, ImmutableMap<String, ByteString> digests)
      throws IOException {
    JavacFileManager fileManager =
        new BlazeJavacMain.ClassloaderMaskingFileManager(new Context(), cache, digests);
    closeables.add(fileManager);
    fileManager.setLocationFromPaths(StandardLocation.SYSTEM_MODULES, ImmutableList.of(system));
    return fileManager;
  }

  /** Returns the file manager of javac, which reads the image itself. */
  private JavacFileManager javac(Path system) throws IOException {
    JavacFileManager fileManager = new JavacFileManager(new Context(), true, UTF_8);
    closeables.add(fileManager);
    fileManager.setLocationFromPaths(StandardLocation.SYSTEM_MODULES, ImmutableList.of(system));
    return fileManager;
  }

  /** Returns what a file manager finds in the system modules, in the order it finds it. */
  private static ImmutableList<String> find(JavacFileManager fileManager) throws IOException {
    ImmutableList.Builder<String> found = ImmutableList.builder();
    for (Set<Location> locations :
        fileManager.listLocationsForModules(StandardLocation.SYSTEM_MODULES)) {
      // In no particular order, as javac collects them in a hash set.
      List<String> modules = new ArrayList<>();
      for (Location location : locations) {
        modules.add(location.getName() + " " + fileManager.inferModuleName(location));
      }
      Collections.sort(modules);
      found.addAll(modules);
    }
    Location base = fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
    if (base == null) {
      return found.build();
    }
    for (JavaFileObject file :
        fileManager.list(base, "java.lang", EnumSet.of(Kind.CLASS), /* recurse= */ false)) {
      found.add(
          fileManager.inferBinaryName(base, file)
              + " "
              + file.toUri()
              + " "
              + fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, file)
              + " "
              + fileManager.contains(StandardLocation.SYSTEM_MODULES, file));
    }
    JavaFileObject object = fileManager.getJavaFileForInput(base, "java.lang.Object", Kind.CLASS);
    try (InputStream in = object.openInputStream()) {
      found.add(Hashing.sha256().hashBytes(in.readAllBytes()).toString());
    }
    return found.build();
  }

  /** Returns the file system of the paths of a module location. */
  private static FileSystem fileSystem(JavacFileManager fileManager, Location location) {
    return getOnlyElement(fileManager.getLocationAsPaths(location)).getFileSystem();
  }

  @Test
  public void findsWhatJavacFinds() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    ImmutableList<String> expected = find(javac(image));
    assertThat(expected).contains("SYSTEM_MODULES[java.base] java.base");

    JavacFileManager first = compilation(cache, image, digests(image, "1"));
    JavacFileManager second = compilation(cache, image, digests(image, "1"));

    assertThat(find(first)).isEqualTo(expected);
    assertThat(find(second)).isEqualTo(expected);
    // With module locations of their own, in the image's file system.
    Location firstBase = first.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
    Location secondBase = second.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
    assertThat(secondBase).isNotSameInstanceAs(firstBase);
    assertThat(fileSystem(second, secondBase)).isSameInstanceAs(fileSystem(first, firstBase));
    assertThat(cache.opened()).isEqualTo(1);
  }

  @Test
  public void reusesImages() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    SystemImageCache.Image first = cache.acquire(image, digests(image, "1"));
    SystemImageCache.Image second = cache.acquire(image, digests(image, "1"));
    assertThat(second).isSameInstanceAs(first);

    cache.release(first, /* retire= */ false);
    cache.release(second, /* retire= */ false);
    assertThat(first.closed()).isFalse();
    // Also once no compilation uses it.
    assertThat(cache.acquire(image, digests(image, "1"))).isSameInstanceAs(first);
    assertThat(cache.opened()).isEqualTo(1);
  }

  @Test
  public void opensChangedImages() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    SystemImageCache.Image first = cache.acquire(image, digests(image, "1"));

    SystemImageCache.Image second = cache.acquire(image, digests(image, "2"));

    assertThat(second).isNotSameInstanceAs(first);
    assertThat(cache.opened()).isEqualTo(2);
    assertThat(cache.size()).isEqualTo(1);
    // The compilation that uses the first image can still read it.
    assertThat(first.closed()).isFalse();
    assertThat(Files.isDirectory(first.modules().resolve("java.base"))).isTrue();
    cache.release(first, /* retire= */ false);
    assertThat(first.closed()).isTrue();
    assertThat(cache.acquire(image, digests(image, "2"))).isSameInstanceAs(second);
  }

  @Test
  public void opensReplacedImages() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    SystemImageCache.Image first = cache.acquire(image, digests(image, "1"));
    cache.release(first, /* retire= */ false);

    // Another file with the same digest.
    Path jrtFs = image.resolve("lib").resolve("jrt-fs.jar");
    Path target = Files.readSymbolicLink(jrtFs);
    Files.delete(jrtFs);
    Files.copy(target, jrtFs);
    SystemImageCache.Image second = cache.acquire(image, digests(image, "1"));

    assertThat(second).isNotSameInstanceAs(first);
    assertThat(first.closed()).isTrue();
  }

  @Test
  public void reportsImagesClosedWhileInUse() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    SystemImageCache.Image first = cache.acquire(image, digests(image, "1"));
    SystemImageCache.Image second = cache.acquire(image, digests(image, "1"));
    assertThat(cache.release(first, /* retire= */ false)).isFalse();

    // Like a plugin that closes the file system of a path it found.
    second.modules().getFileSystem().close();
    assertThat(cache.release(second, /* retire= */ false)).isTrue();
  }

  @Test
  public void opensImagesWithClosedFileSystemsAgain() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    ImmutableList<String> expected = find(javac(image));
    JavacFileManager first = compilation(cache, image, digests(image, "1"));
    Location base = first.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");

    // Like a plugin that closes the file system of a path it found.
    fileSystem(first, base).close();

    // A compilation that starts meanwhile opens the image again.
    JavacFileManager second = compilation(cache, image, digests(image, "1"));
    assertThat(find(second)).isEqualTo(expected);
    assertThat(cache.opened()).isEqualTo(2);
    second.close();
    // And the next ones use its image after the first ends, which retires the closed image.
    first.close();
    try (JavacFileManager third = compilation(cache, image, digests(image, "1"))) {
      assertThat(find(third)).isEqualTo(expected);
    }
    assertThat(cache.opened()).isEqualTo(2);
    assertThat(cache.size()).isEqualTo(1);

    // Also when no compilation uses the image.
    SystemImageCache.Image unused = cache.acquire(image, digests(image, "1"));
    cache.release(unused, /* retire= */ false);
    unused.modules().getFileSystem().close();
    assertThat(cache.acquire(image, digests(image, "1"))).isNotSameInstanceAs(unused);
    assertThat(cache.opened()).isEqualTo(3);
    // Which the cache closed at once, as no compilation used it.
    assertThat(unused.closed()).isTrue();
  }

  @Test
  public void needsDigestsOfTheImage() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    Path modules = image.resolve("lib").resolve("modules");

    assertThat(cache.acquire(image, ImmutableMap.of())).isNull();
    assertThat(
            cache.acquire(image, ImmutableMap.of(modules.toString(), ByteString.copyFromUtf8("m"))))
        .isNull();
    assertThat(
            cache.acquire(
                image,
                ImmutableMap.of(
                    modules.toString(),
                    ByteString.EMPTY,
                    image.resolve("lib").resolve("jrt-fs.jar").toString(),
                    ByteString.copyFromUtf8("j"))))
        .isNull();
    // And javac reads the image itself.
    assertThat(find(compilation(cache, image, ImmutableMap.of()))).isEqualTo(find(javac(image)));
    assertThat(cache.opened()).isEqualTo(0);
  }

  @Test
  public void readsInvalidImagesLikeJavac() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    Path invalid = temporaryFolder.getRoot().toPath().resolve("invalid");
    Files.createDirectories(invalid.resolve("lib"));
    Files.writeString(invalid.resolve("lib").resolve("modules"), "not an image");
    Files.writeString(invalid.resolve("lib").resolve("jrt-fs.jar"), "not a jar");

    // javac reads the image of its runtime then.
    assertThat(find(compilation(cache, invalid, digests(invalid, "1"))))
        .isEqualTo(find(javac(invalid)));
    // And leaves a missing image to javac.
    Path missing = image.resolve("missing");
    assertThat(cache.acquire(missing, digests(missing, "1"))).isNull();
  }

  @Test
  public void closesUnusedImagesBeyondTheLimit() throws Exception {
    SystemImageCache cache = new SystemImageCache(1);
    Path other = image("other");
    SystemImageCache.Image first = cache.acquire(image, digests(image, "1"));
    SystemImageCache.Image second = cache.acquire(other, digests(other, "1"));

    cache.release(first, /* retire= */ false);
    assertThat(first.closed()).isFalse();
    cache.release(second, /* retire= */ false);

    // The least recently used.
    assertThat(first.closed()).isTrue();
    assertThat(second.closed()).isFalse();
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void retiresImagesOfInterruptedCompilations() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    JavacFileManager fileManager = compilation(cache, image, digests(image, "1"));
    Location base = fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
    FileSystem shared = fileSystem(fileManager, base);
    assertThat(cache.size()).isEqualTo(1);

    Thread.currentThread().interrupt();
    try {
      fileManager.close();
    } finally {
      assertThat(Thread.interrupted()).isTrue();
    }

    assertThat(cache.size()).isEqualTo(0);
    // And the next compilation opens the image again.
    JavacFileManager next = compilation(cache, image, digests(image, "1"));
    Location nextBase = next.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
    assertThat(fileSystem(next, nextBase)).isNotSameInstanceAs(shared);
    assertThat(cache.opened()).isEqualTo(2);
  }

  @Test
  public void followsChangesToTheSystemModules() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    Path other = image("other");
    ImmutableMap<String, ByteString> digests =
        ImmutableMap.<String, ByteString>builder()
            .putAll(digests(image, "1"))
            .putAll(digests(other, "1"))
            .buildOrThrow();
    JavacFileManager fileManager = compilation(cache, image, digests);

    // Like --system in the javac options.
    fileManager.handleOption(Option.SYSTEM, other.toString());
    assertThat(find(fileManager)).isEqualTo(find(javac(other)));
    assertThat(cache.acquire(other, digests(other, "1")).system()).isEqualTo(other);
    assertThat(cache.opened()).isEqualTo(1);

    JavacFileManager none = compilation(cache, image, digests);
    none.handleOption(Option.SYSTEM, "none");
    assertThat(none.listLocationsForModules(StandardLocation.SYSTEM_MODULES))
        .containsExactly(ImmutableSet.of());
    assertThat(cache.opened()).isEqualTo(1);
  }

  @Test
  public void changesModuleLocationsLikeJavac() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    Path patch = Files.createDirectories(temporaryFolder.getRoot().toPath().resolve("patch"));

    for (JavacFileManager fileManager :
        ImmutableList.of(javac(image), compilation(cache, image, digests(image, "1")))) {
      Location base =
          fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base");
      fileManager.setLocationForModule(
          StandardLocation.SYSTEM_MODULES, "java.base", ImmutableList.of(patch));

      // javac changes the location in place.
      assertThat(fileManager.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.base"))
          .isSameInstanceAs(base);
      assertThat(fileManager.getLocationAsPaths(base)).containsExactly(patch);
    }
    assertThat(cache.opened()).isEqualTo(1);
  }

  @Test
  public void keepsChangedModuleLocationsInTheirCompilation() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    ImmutableList<String> expected = find(javac(image));
    Path patch = Files.createDirectories(temporaryFolder.getRoot().toPath().resolve("patch"));
    JavacFileManager changed = compilation(cache, image, digests(image, "1"));
    Location sql = changed.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.sql");
    Location logging =
        changed.getLocationForModule(StandardLocation.SYSTEM_MODULES, "java.logging");

    // Like an annotation processor that changes system modules.
    changed.setLocationFromPaths(sql, ImmutableList.of(patch));
    changed.setLocation(logging, ImmutableList.of(patch.toFile()));

    assertThat(changed.getLocationAsPaths(sql)).containsExactly(patch);
    assertThat(changed.getLocationAsPaths(logging)).containsExactly(patch);
    // And the other compilations of the image don't see the changes.
    JavacFileManager other = compilation(cache, image, digests(image, "1"));
    assertThat(find(other)).isEqualTo(expected);
    for (String module : ImmutableList.of("java.sql", "java.logging")) {
      Location location = other.getLocationForModule(StandardLocation.SYSTEM_MODULES, module);
      assertThat(other.getLocationAsPaths(location)).doesNotContain(patch);
      assertThat(
              other.list(
                  location,
                  module.equals("java.sql") ? "java.sql" : "java.util.logging",
                  EnumSet.of(Kind.CLASS),
                  /* recurse= */ false))
          .isNotEmpty();
    }
    assertThat(cache.opened()).isEqualTo(1);
  }

  @Test
  public void sharesImagesBetweenConcurrentCompilations() throws Exception {
    SystemImageCache cache = new SystemImageCache(4);
    ImmutableList<String> expected = find(javac(image));
    ExecutorService executor = Executors.newFixedThreadPool(8);
    try {
      List<Future<ImmutableList<String>>> results = new ArrayList<>();
      for (int i = 0; i < 32; i++) {
        results.add(
            executor.submit(
                () -> {
                  try (JavacFileManager fileManager =
                      compilation(cache, image, digests(image, "1"))) {
                    return find(fileManager);
                  }
                }));
      }
      for (Future<ImmutableList<String>> result : results) {
        assertThat(result.get()).isEqualTo(expected);
      }
    } finally {
      executor.shutdownNow();
      executor.awaitTermination(1, MINUTES);
    }
    assertThat(cache.size()).isEqualTo(1);
  }
}
