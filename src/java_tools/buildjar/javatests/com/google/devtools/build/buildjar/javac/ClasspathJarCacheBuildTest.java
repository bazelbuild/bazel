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
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assume.assumeTrue;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.Hashing;
import com.google.devtools.build.buildjar.BazelJavaBuilder;
import com.google.protobuf.ByteString;
import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.jar.Attributes;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.jar.Manifest;
import java.util.stream.Stream;
import javax.tools.ToolProvider;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/**
 * Tests that JavaBuilder builds the same with and without {@link ClasspathJarCache} and {@link
 * SystemImageCache}.
 */
@RunWith(JUnit4.class)
public class ClasspathJarCacheBuildTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  private Path root;
  private Path lib1;
  private Path lib2;
  private Path lib3;
  private Path processor;
  private Path system;

  /**
   * An annotation processor that, once in the JVM, reads a class of lib1 on an interrupted thread,
   * which closes lib1 for the compilations that share it. It then generates a class with a resource
   * of lib1, or a default if it can't read it, so the compilation succeeds either way.
   */
  private static final String CLOSING_PROCESSOR =
      """
      package close;

      import java.io.IOException;
      import java.io.InputStream;
      import java.io.Writer;
      import java.util.Set;
      import javax.annotation.processing.AbstractProcessor;
      import javax.annotation.processing.RoundEnvironment;
      import javax.annotation.processing.SupportedAnnotationTypes;
      import javax.lang.model.SourceVersion;
      import javax.lang.model.element.TypeElement;
      import javax.tools.Diagnostic;
      import javax.tools.FileObject;
      import javax.tools.StandardLocation;

      @SupportedAnnotationTypes("*")
      public class ClosingProcessor extends AbstractProcessor {
        private boolean done;

        @Override
        public SourceVersion getSupportedSourceVersion() {
          return SourceVersion.latestSupported();
        }

        @Override
        public boolean process(Set<? extends TypeElement> annotations, RoundEnvironment env) {
          if (done) {
            return false;
          }
          done = true;
          try {
            if (System.clearProperty("close.lib1") != null) {
              FileObject file =
                  processingEnv
                      .getFiler()
                      .getResource(StandardLocation.CLASS_PATH, "p", "A.class");
              Thread reader =
                  new Thread(
                      () -> {
                        Thread.currentThread().interrupt();
                        try (InputStream in = file.openInputStream()) {
                          in.read();
                        } catch (IOException e) {
                          // The read closed the jar.
                        }
                      });
              reader.start();
              reader.join();
            }
            String content;
            try {
              content =
                  processingEnv
                      .getFiler()
                      .getResource(StandardLocation.CLASS_PATH, "p", "res.txt")
                      .getCharContent(false)
                      .toString();
            } catch (IOException e) {
              content = "unreadable";
            }
            try (Writer writer =
                processingEnv.getFiler().createSourceFile("gen.Generated").openWriter()) {
              writer.write(
                  "package gen; public class Generated { public static final String VALUE = \\""
                      + content
                      + "\\"; }");
            }
          } catch (IOException | InterruptedException e) {
            processingEnv.getMessager().printMessage(Diagnostic.Kind.ERROR, e.toString());
          }
          return false;
        }
      }
      """;

  @Before
  public void setUp() throws IOException {
    root = temporaryFolder.getRoot().toPath();
    // The image of the test's runtime at another path, which javac reads like another runtime's.
    Path javaHome = Path.of(System.getProperty("java.home"));
    system = root.resolve("jdk");
    Files.createDirectories(system.resolve("lib"));
    for (String file : ImmutableList.of("modules", "jrt-fs.jar")) {
      Path link = system.resolve("lib").resolve(file);
      Path target = javaHome.resolve("lib").resolve(file);
      try {
        Files.createSymbolicLink(link, target);
      } catch (IOException | UnsupportedOperationException e) {
        // Like on Windows without the privilege to create links.
        Files.copy(target, link);
      }
    }
    lib1 =
        library(
            "lib1",
            ImmutableMap.of(
                "p/A.java",
                    "package p; public class A { public static String a() { return \"a\"; } }",
                "p/Dup.java",
                    "package p; public class Dup { public static int one() { return 1; } }"),
            ImmutableMap.of("p/res.txt", "from lib1"));
    lib2 =
        library(
            "lib2",
            ImmutableMap.of(
                "p/Dup.java",
                "package p; public class Dup { public static int two() { return 2; } }",
                "q/B.java",
                "package q; public class B { @Deprecated public static String old() { return"
                    + " \"b\"; } }"),
            ImmutableMap.of("p/res.txt", "from lib2"));
    lib3 =
        library(
            "lib3", ImmutableMap.of("u/U.java", "package u; public class U {}"), ImmutableMap.of());
    processor =
        library(
            "processor",
            ImmutableMap.of(
                "proc/ResourceProcessor.java",
                """
                package proc;

                import java.io.IOException;
                import java.io.Writer;
                import java.util.Set;
                import javax.annotation.processing.AbstractProcessor;
                import javax.annotation.processing.RoundEnvironment;
                import javax.annotation.processing.SupportedAnnotationTypes;
                import javax.lang.model.SourceVersion;
                import javax.lang.model.element.TypeElement;
                import javax.tools.Diagnostic;
                import javax.tools.StandardLocation;

                /** Reads a class path resource into a generated class. */
                @SupportedAnnotationTypes("*")
                public class ResourceProcessor extends AbstractProcessor {
                  private boolean done;

                  @Override
                  public SourceVersion getSupportedSourceVersion() {
                    return SourceVersion.latestSupported();
                  }

                  @Override
                  public boolean process(
                      Set<? extends TypeElement> annotations, RoundEnvironment env) {
                    if (done) {
                      return false;
                    }
                    done = true;
                    try {
                      String content =
                          processingEnv
                              .getFiler()
                              .getResource(StandardLocation.CLASS_PATH, "p", "res.txt")
                              .getCharContent(false)
                              .toString();
                      processingEnv.getMessager().printMessage(Diagnostic.Kind.WARNING, content);
                      try (Writer writer =
                          processingEnv.getFiler().createSourceFile("gen.Generated").openWriter()) {
                        writer.write(
                            "package gen; public class Generated { public static final String VALUE"
                                + " = \\"" + content + "\\"; }");
                      }
                    } catch (IOException e) {
                      processingEnv.getMessager().printMessage(Diagnostic.Kind.ERROR, e.toString());
                    }
                    return false;
                  }
                }
                """),
            ImmutableMap.of());
  }

  /** Compiles the sources into a jar with the resources, like a library of a Bazel target. */
  private Path library(String name, Map<String, String> sources, Map<String, String> resources)
      throws IOException {
    Path sourceDirectory = Files.createDirectories(root.resolve(name + "-sources"));
    Path classes = Files.createDirectories(root.resolve(name + "-classes"));
    List<String> args = new ArrayList<>(ImmutableList.of("-d", classes.toString()));
    for (Map.Entry<String, String> source : sources.entrySet()) {
      Path path = sourceDirectory.resolve(source.getKey());
      Files.createDirectories(path.getParent());
      Files.writeString(path, source.getValue());
      args.add(path.toString());
    }
    assertThat(
            ToolProvider.getSystemJavaCompiler().run(null, null, null, args.toArray(String[]::new)))
        .isEqualTo(0);
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.MANIFEST_VERSION, "1.0");
    manifest.getMainAttributes().put(new Attributes.Name("Target-Label"), "//lib:" + name);
    Path jar = root.resolve(name + ".jar");
    try (OutputStream out = Files.newOutputStream(jar);
        JarOutputStream jarOut = new JarOutputStream(out, manifest);
        Stream<Path> files = Files.walk(classes)) {
      for (Path file : files.filter(Files::isRegularFile).sorted().toList()) {
        jarOut.putNextEntry(
            new JarEntry(classes.relativize(file).toString().replace(File.separatorChar, '/')));
        jarOut.write(Files.readAllBytes(file));
      }
      for (Map.Entry<String, String> resource : resources.entrySet()) {
        jarOut.putNextEntry(new JarEntry(resource.getKey()));
        jarOut.write(resource.getValue().getBytes(UTF_8));
      }
    }
    return jar;
  }

  /** What a build produced: its exit code, its messages, and its outputs. */
  private record Result(int exitCode, String messages, ImmutableMap<String, ByteString> outputs) {}

  private Result build(String source, ImmutableMap<String, ByteString> digests) throws IOException {
    return build(source, digests, processor, "proc.ResourceProcessor");
  }

  private Result build(
      String source,
      ImmutableMap<String, ByteString> digests,
      Path processorPath,
      String processorClass)
      throws IOException {
    Path sources = Files.createDirectories(root.resolve("t"));
    Path sourceFile = sources.resolve("T.java");
    Files.writeString(sourceFile, source);
    Path out = root.resolve("out");
    if (Files.exists(out)) {
      try (Stream<Path> files = Files.walk(out)) {
        for (Path file : files.sorted((a, b) -> b.compareTo(a)).toList()) {
          Files.delete(file);
        }
      }
    }
    Files.createDirectories(out);
    ImmutableList<String> args =
        ImmutableList.of(
            "--output",
            out.resolve("t.jar").toString(),
            "--output_deps_proto",
            out.resolve("t.jdeps").toString(),
            "--output_manifest_proto",
            out.resolve("t.jar_manifest_proto").toString(),
            "--generated_sources_output",
            out.resolve("t-gensrc.jar").toString(),
            "--sources",
            sourceFile.toString(),
            "--classpath",
            lib1.toString(),
            lib2.toString(),
            lib3.toString(),
            "--direct_dependencies",
            lib1.toString(),
            lib3.toString(),
            "--strict_java_deps",
            "WARN",
            "--processorpath",
            processorPath.toString(),
            "--processors",
            processorClass,
            "--system",
            system.toString(),
            "--target_label",
            "//t:t",
            "--javacopts",
            "-Xlint:deprecation",
            "--");
    StringWriter messages = new StringWriter();
    int exitCode;
    try (PrintWriter writer = new PrintWriter(messages)) {
      exitCode = new BazelJavaBuilder().parseAndBuild(args, Path.of(""), digests, writer);
    }
    ImmutableMap.Builder<String, ByteString> outputs = ImmutableMap.builder();
    try (Stream<Path> files = Files.list(out)) {
      // The outputs, not JavaBuilder's temporary directories.
      for (Path file : files.filter(Files::isRegularFile).sorted().toList()) {
        outputs.put(file.getFileName().toString(), ByteString.copyFrom(Files.readAllBytes(file)));
      }
    }
    return new Result(exitCode, messages.toString(), outputs.buildOrThrow());
  }

  /** Returns the digests of the given jars, and of the system image. */
  private ImmutableMap<String, ByteString> digests(Path... paths) throws IOException {
    ImmutableMap.Builder<String, ByteString> digests = ImmutableMap.builder();
    for (Path path : paths) {
      digests.put(
          path.toString(),
          ByteString.copyFrom(Hashing.sha256().hashBytes(Files.readAllBytes(path)).asBytes()));
    }
    for (String file : ImmutableList.of("modules", "jrt-fs.jar")) {
      // Any digest, as only a change matters.
      digests.put(system.resolve("lib").resolve(file).toString(), ByteString.copyFromUtf8(file));
    }
    return digests.buildOrThrow();
  }

  private void assertBuildsTheSame(String source) throws IOException {
    Result withoutCache = build(source, ImmutableMap.of());
    ClasspathJarCache cache = ClasspathJarCache.INSTANCE;
    int opened = cache == null ? 0 : cache.opened();
    SystemImageCache images = SystemImageCache.INSTANCE;
    int openedImages = images == null ? 0 : images.opened();
    Result withCache = build(source, digests(lib1, lib2, lib3, processor));
    int reused = cache == null ? 0 : cache.reused();
    int reusedImages = images == null ? 0 : images.reused();
    // And with the jars the first build opened.
    Result again = build(source, digests(lib1, lib2, lib3, processor));
    // And without a session, as the work request has no digest for lib3.
    Result fallback = build(source, digests(lib1, lib2));

    assertThat(withCache).isEqualTo(withoutCache);
    assertThat(again).isEqualTo(withoutCache);
    assertThat(fallback).isEqualTo(withoutCache);
    if (cache != null) {
      // The cache opened each class path jar once, and the second build reused them.
      assertThat(cache.opened() - opened).isEqualTo(3);
      assertThat(cache.reused()).isGreaterThan(reused);
    }
    if (images != null) {
      // And the system image once.
      assertThat(images.opened() - openedImages).isEqualTo(1);
      assertThat(images.reused()).isGreaterThan(reusedImages);
    }
  }

  @Test
  public void buildsTheSame() throws Exception {
    String source =
        """
        package t;

        import p.A;
        import p.Dup;
        import q.B;

        public class T {
          public static String run() {
            return A.a() + Dup.one() + B.old() + gen.Generated.VALUE;
          }
        }
        """;
    assertBuildsTheSame(source);

    Result result = build(source, digests(lib1, lib2, lib3));
    assertThat(result.exitCode()).isEqualTo(0);
    assertThat(result.messages()).contains("from lib1");
    assertThat(result.messages()).contains("[deprecation]");
    // Strict deps found q.B in lib2.
    assertThat(result.messages()).contains("//lib:lib2");
    // And the jars the compilation used.
    String deps = result.outputs().get("t.jdeps").toStringUtf8();
    assertThat(deps).contains(lib1.toString());
    assertThat(deps).contains(lib2.toString());
    assertThat(deps).doesNotContain(lib3.toString());
  }

  @Test
  public void buildsAgainWithoutTheCachesIfAnotherThreadClosedASharedJar() throws Exception {
    assumeTrue(ClasspathJarCache.INSTANCE != null);
    Path closing =
        library(
            "closing",
            ImmutableMap.of("close/ClosingProcessor.java", CLOSING_PROCESSOR),
            ImmutableMap.of());
    // q.B is in lib2, which isn't a direct dependency, so strict deps warns.
    String source =
        "package t; public class T { public static String run() { return gen.Generated.VALUE +"
            + " q.B.old(); } }";
    Result withoutCache = build(source, ImmutableMap.of(), closing, "close.ClosingProcessor");

    System.setProperty("close.lib1", "true");
    Result withCache;
    try {
      withCache =
          build(source, digests(lib1, lib2, lib3, closing), closing, "close.ClosingProcessor");
    } finally {
      assertThat(System.clearProperty("close.lib1")).isNull();
    }

    // The compilation lost lib1 but succeeded, and built again without the caches.
    assertThat(withCache).isEqualTo(withoutCache);
    assertThat(withoutCache.exitCode()).isEqualTo(0);
    assertThat(withoutCache.messages()).contains("//lib:lib2");
    // It retired lib1, so the next compilation opens it again.
    int opened = ClasspathJarCache.INSTANCE.opened();
    build(source, digests(lib1, lib2, lib3, closing), closing, "close.ClosingProcessor");
    assertThat(ClasspathJarCache.INSTANCE.opened()).isGreaterThan(opened);
  }

  @Test
  public void makesRoomForACompilationWithoutDigests() throws Exception {
    ClasspathJarCache cache = ClasspathJarCache.INSTANCE;
    assumeTrue(cache != null);
    String source = "package t; public class T {}";
    assertThat(build(source, digests(lib1, lib2, lib3, processor)).exitCode()).isEqualTo(0);
    assertThat(cache.size()).isEqualTo(3);

    // javac opens the 3 jars itself, so the cache closes its own.
    assertThat(build(source, ImmutableMap.of()).exitCode()).isEqualTo(0);
    assertThat(cache.size()).isEqualTo(0);
  }

  @Test
  public void failsTheSame() throws Exception {
    // lib1's Dup comes first on the class path, and has no two().
    String source =
        """
        package t;

        public class T {
          public static int run() {
            return p.Dup.two() + p.Missing.three();
          }
        }
        """;
    assertBuildsTheSame(source);

    Result result = build(source, digests(lib1, lib2, lib3));
    assertThat(result.exitCode()).isEqualTo(1);
    assertThat(result.messages()).contains("two()");
    assertThat(result.messages()).contains("Missing");
  }
}
