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
import static org.junit.Assert.assertThrows;
import static org.junit.Assume.assumeFalse;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.hash.Hashing;
import com.google.common.primitives.Bytes;
import com.google.protobuf.ByteString;
import com.sun.tools.javac.file.FSInfo;
import com.sun.tools.javac.file.JavacFileManager;
import com.sun.tools.javac.file.PathFileObject;
import com.sun.tools.javac.main.Option;
import com.sun.tools.javac.util.Context;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.ReadOnlyFileSystemException;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.jar.Attributes;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.jar.Manifest;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import javax.annotation.Nullable;
import javax.tools.FileObject;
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

/** Tests that {@link ClasspathJarCache} finds what javac finds, and when it reuses its entries. */
@RunWith(JUnit4.class)
public class ClasspathJarCacheTest {
  @Rule public final TemporaryFolder temporaryFolder = new TemporaryFolder();

  /** The multi-release setting that javac sets for each compilation, the target release. */
  private static final String RELEASE = String.valueOf(Runtime.version().feature());

  private static final ImmutableList<String> PACKAGES =
      ImmutableList.of("", "p", "p.q", "p.empty", "p.bad-name", "r", "s", "META-INF", "missing");

  private static final ImmutableList<Set<Kind>> KINDS =
      ImmutableList.of(
          EnumSet.of(Kind.CLASS),
          EnumSet.of(Kind.SOURCE),
          EnumSet.of(Kind.CLASS, Kind.SOURCE),
          EnumSet.of(Kind.OTHER),
          EnumSet.allOf(Kind.class));

  private final List<AutoCloseable> closeables = new ArrayList<>();

  @Before
  public void notOnWindows() {
    // A jar that is open can't be deleted there, and the cache is off.
    assumeFalse(System.getProperty("os.name", "").startsWith("Windows"));
  }

  @After
  public void close() throws Exception {
    for (AutoCloseable closeable : closeables) {
      closeable.close();
    }
  }

  /** Returns a javac file manager like the one of a compilation, with the given class path. */
  private JavacFileManager fileManager(List<Path> classPath, @Nullable String multiRelease)
      throws IOException {
    JavacFileManager fileManager = new JavacFileManager(new Context(), false, UTF_8);
    closeables.add(fileManager);
    if (multiRelease != null) {
      fileManager.handleOption(Option.MULTIRELEASE, multiRelease);
    }
    fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, classPath);
    return fileManager;
  }

  /** A compilation's file manager that uses the cache, and its file system information. */
  private record Compilation(
      JavacFileManager fileManager, ClasspathJarCache.CompilationFSInfo fsInfo) {
    @Nullable
    ClasspathJarCache.Session open(List<Path> classPath, @Nullable String multiRelease) {
      return fsInfo.open(fileManager, classPath, ImmutableList.of(), multiRelease);
    }
  }

  private Compilation compilation(
      ClasspathJarCache cache,
      List<Path> classPath,
      ImmutableMap<String, ByteString> digests,
      @Nullable String multiRelease)
      throws IOException {
    Context context = new Context();
    cache.preRegister(context, digests);
    JavacFileManager fileManager = new JavacFileManager(context, false, UTF_8);
    closeables.add(fileManager);
    if (multiRelease != null) {
      fileManager.handleOption(Option.MULTIRELEASE, multiRelease);
    }
    fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, classPath);
    return new Compilation(
        fileManager, (ClasspathJarCache.CompilationFSInfo) FSInfo.instance(context));
  }

  /** Returns JavaBuilder's file manager for a compilation, with javac's multi-release setting. */
  private static BlazeJavacMain.ClassloaderMaskingFileManager maskingFileManager(Context context) {
    BlazeJavacMain.ClassloaderMaskingFileManager fileManager =
        new BlazeJavacMain.ClassloaderMaskingFileManager(context);
    fileManager.handleOption(Option.MULTIRELEASE, RELEASE);
    return fileManager;
  }

  /** Opens the session of a compilation with the class path, and digests for all of it. */
  private ClasspathJarCache.Session open(
      ClasspathJarCache cache, List<Path> classPath, @Nullable String multiRelease)
      throws IOException {
    ClasspathJarCache.Session session =
        compilation(cache, classPath, digests(classPath), multiRelease)
            .open(classPath, multiRelease);
    assertThat(session).isNotNull();
    closeables.add(session);
    return session;
  }

  private static ImmutableMap<String, ByteString> digests(List<Path> paths) throws IOException {
    ImmutableMap.Builder<String, ByteString> digests = ImmutableMap.builder();
    for (Path path : paths) {
      digests.put(
          path.toString(),
          ByteString.copyFrom(Hashing.sha256().hashBytes(Files.readAllBytes(path)).asBytes()));
    }
    return digests.buildKeepingLast();
  }

  private Path jar(String name, Map<String, String> entries) throws IOException {
    return jar(name, entries, new Manifest());
  }

  /** Writes a jar with the given entries, stored so that a change in place keeps its size. */
  private Path jar(String name, Map<String, String> entries, Manifest manifest) throws IOException {
    Path jar = temporaryFolder.getRoot().toPath().resolve(name);
    manifest.getMainAttributes().put(Attributes.Name.MANIFEST_VERSION, "1.0");
    try (OutputStream out = Files.newOutputStream(jar);
        JarOutputStream jarOut = new JarOutputStream(out, manifest)) {
      for (Map.Entry<String, String> entry : entries.entrySet()) {
        byte[] content = entry.getValue().getBytes(UTF_8);
        JarEntry jarEntry = new JarEntry(entry.getKey());
        jarEntry.setMethod(ZipEntry.STORED);
        jarEntry.setSize(content.length);
        CRC32 crc = new CRC32();
        crc.update(content);
        jarEntry.setCrc(crc.getValue());
        jarOut.putNextEntry(jarEntry);
        jarOut.write(content);
        jarOut.closeEntry();
      }
    }
    return jar;
  }

  private static Map<String, String> entries(String... namesAndContents) {
    Map<String, String> entries = new LinkedHashMap<>();
    for (int i = 0; i < namesAndContents.length; i += 2) {
      entries.put(namesAndContents[i], namesAndContents[i + 1]);
    }
    return entries;
  }

  private ImmutableList<Path> jars() throws IOException {
    return ImmutableList.of(
        jar(
            "a.jar",
            entries(
                "Root.class", "a root",
                "p/A.class", "a",
                "p/Dup.class", "a dup",
                "p/res.txt", "a resource",
                "p/Src.java", "a source",
                "p/q/Q.class", "a q",
                "p/bad-name/B.class", "a bad name",
                "p/empty/", "",
                "META-INF/x.txt", "a meta-inf")),
        jar(
            "b.jar",
            entries(
                "p/Dup.class", "b dup",
                "p/B.class", "b",
                "p/res.txt", "b resource",
                "r/R.class", "b r")),
        jar("c.jar", entries("s/S.class", "c s")));
  }

  /** Returns what javac sees of a file: its name, URI, binary name, kind and content. */
  private static String describe(JavacFileManager fileManager, @Nullable FileObject file)
      throws IOException {
    if (file == null) {
      return "null";
    }
    String binaryName =
        file instanceof JavaFileObject javaFile
            ? fileManager.inferBinaryName(StandardLocation.CLASS_PATH, javaFile)
            : "-";
    String kind = file instanceof JavaFileObject javaFile ? javaFile.getKind().toString() : "-";
    String content;
    try (InputStream in = file.openInputStream()) {
      content = new String(in.readAllBytes(), UTF_8);
    }
    return String.join(" ", file.getName(), file.toUri().toString(), binaryName, kind, content);
  }

  private static ImmutableList<String> describe(
      JavacFileManager fileManager, Iterable<? extends FileObject> files) throws IOException {
    ImmutableList.Builder<String> descriptions = ImmutableList.builder();
    for (FileObject file : files) {
      descriptions.add(describe(fileManager, file));
    }
    return descriptions.build();
  }

  private void assertListsLikeJavac(ClasspathJarCache.Session session, JavacFileManager javac)
      throws IOException {
    for (String packageName : PACKAGES) {
      for (Set<Kind> kinds : KINDS) {
        for (boolean recurse : new boolean[] {false, true}) {
          assertThat(describe(javac, session.list(packageName, kinds, recurse)))
              .containsExactlyElementsIn(
                  describe(
                      javac, javac.list(StandardLocation.CLASS_PATH, packageName, kinds, recurse)))
              .inOrder();
        }
      }
    }
  }

  @Test
  public void listsLikeJavac() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(100);

    assertListsLikeJavac(open(cache, classPath, RELEASE), javac);
    // And with the entries of the first session.
    assertListsLikeJavac(open(cache, classPath, RELEASE), javac);
    assertThat(cache.opened()).isEqualTo(3);
  }

  @Test
  public void listsInClassPathOrder() throws Exception {
    ImmutableList<Path> classPath = jars().reverse();
    JavacFileManager javac = fileManager(classPath, RELEASE);

    ClasspathJarCache.Session session = open(new ClasspathJarCache(100), classPath, RELEASE);

    assertListsLikeJavac(session, javac);
    assertThat(describe(javac, session.getJavaFileForInput("p.Dup", Kind.CLASS))).contains("b dup");
  }

  @Test
  public void findsClassesLikeJavac() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache.Session session = open(new ClasspathJarCache(100), classPath, RELEASE);

    for (String className :
        ImmutableList.of("p.Dup", "p.A", "p.B", "p.q.Q", "p/q/Q", "Root", "r.R", "p.Src", "x.X")) {
      for (Kind kind : ImmutableList.of(Kind.CLASS, Kind.SOURCE)) {
        assertThat(describe(javac, session.getJavaFileForInput(className, kind)))
            .isEqualTo(
                describe(
                    javac,
                    javac.getJavaFileForInput(StandardLocation.CLASS_PATH, className, kind)));
      }
    }
    assertThat(describe(javac, session.getJavaFileForInput("p.Dup", Kind.CLASS))).contains("a dup");
    assertThrows(
        IllegalArgumentException.class, () -> session.getJavaFileForInput("p.A", Kind.OTHER));
  }

  @Test
  public void findsFilesLikeJavac() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache.Session session = open(new ClasspathJarCache(100), classPath, RELEASE);

    String[][] names = {
      {"p", "res.txt"},
      {"", "Root.class"},
      {"p", "q/Q.class"},
      {"p.q", "Q.class"},
      {"", "META-INF/x.txt"},
      {"META-INF", "x.txt"},
      {"p", "missing.txt"},
      {"s", "S.class"},
    };
    for (String[] name : names) {
      assertThat(describe(javac, session.getFileForInput(name[0], name[1])))
          .isEqualTo(
              describe(
                  javac, javac.getFileForInput(StandardLocation.CLASS_PATH, name[0], name[1])));
    }
    assertThat(describe(javac, session.getFileForInput("p", "res.txt"))).contains("a resource");
    // javac doesn't return directories.
    assertThrows(
        IllegalArgumentException.class,
        () -> javac.getFileForInput(StandardLocation.CLASS_PATH, "p", "empty"));
    assertThrows(IllegalArgumentException.class, () -> session.getFileForInput("p", "empty"));
    for (String relativeName : ImmutableList.of("../x.txt", "/x.txt", "", "./x.txt")) {
      assertThrows(
          IllegalArgumentException.class,
          () -> javac.getFileForInput(StandardLocation.CLASS_PATH, "p", relativeName));
      assertThrows(
          IllegalArgumentException.class, () -> session.getFileForInput("p", relativeName));
    }
  }

  @Test
  public void filesBelongToTheCompilationFileManager() throws Exception {
    ImmutableList<Path> classPath = jars();
    Compilation compilation =
        compilation(new ClasspathJarCache(100), classPath, digests(classPath), RELEASE);
    ClasspathJarCache.Session session = compilation.open(classPath, RELEASE);
    closeables.add(session);

    JavaFileObject resource = (JavaFileObject) session.getFileForInput("p", "res.txt");
    assertThat(resource.getCharContent(false).toString()).isEqualTo("a resource");
    // The compilation's file manager decoded and cached the content.
    assertThat(compilation.fileManager().getCachedContent(resource).toString())
        .isEqualTo("a resource");
  }

  @Test
  public void readsMultiReleaseJarsLikeJavac() throws Exception {
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.MULTI_RELEASE, "true");
    ImmutableList<Path> classPath =
        ImmutableList.of(
            jar(
                "mr.jar",
                entries(
                    "p/M.class", "base",
                    "META-INF/versions/11/p/M.class", "11",
                    "META-INF/versions/11/p/N.class", "11 only",
                    "META-INF/versions/99/p/M.class", "99"),
                manifest));
    ClasspathJarCache cache = new ClasspathJarCache(100);

    for (String multiRelease : new String[] {RELEASE, "8", "11", "17"}) {
      JavacFileManager javac = fileManager(classPath, multiRelease);
      ClasspathJarCache.Session session = open(cache, classPath, multiRelease);
      assertListsLikeJavac(session, javac);
      assertThat(describe(javac, session.getJavaFileForInput("p.M", Kind.CLASS)))
          .isEqualTo(
              describe(
                  javac,
                  javac.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.M", Kind.CLASS)));
    }
    // One entry for each multi-release setting.
    assertThat(cache.size()).isEqualTo(4);
    JavacFileManager javac17 = fileManager(classPath, "17");
    assertThat(
            describe(javac17, open(cache, classPath, "17").getJavaFileForInput("p.M", Kind.CLASS)))
        .endsWith(" 11");
  }

  @Test
  public void readsManifestClassPathsLikeJavac() throws Exception {
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.CLASS_PATH, "b.jar sub/c.jar");
    Path withClassPath = jar("with-class-path.jar", entries("p/W.class", "w"), manifest);
    Path without = jar("without.jar", entries("p/X.class", "x"));
    ImmutableList<Path> jars = ImmutableList.of(withClassPath, without);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    FSInfo javac = FSInfo.instance(new Context());

    for (int i = 0; i < 2; i++) {
      FSInfo fsInfo = compilation(cache, ImmutableList.of(), digests(jars), RELEASE).fsInfo();
      for (Path jar : jars) {
        assertThat(fsInfo.getJarClassPath(jar)).isEqualTo(javac.getJarClassPath(jar));
      }
    }
    assertThat(javac.getJarClassPath(withClassPath)).hasSize(2);

    // A new jar, with another digest.
    Files.delete(withClassPath);
    jar("with-class-path.jar", entries("p/W.class", "w2"));
    FSInfo fsInfo = compilation(cache, ImmutableList.of(), digests(jars), RELEASE).fsInfo();
    assertThat(fsInfo.getJarClassPath(withClassPath)).isEmpty();
    // And a jar without digest.
    FSInfo noDigests = compilation(cache, ImmutableList.of(), ImmutableMap.of(), RELEASE).fsInfo();
    assertThat(noDigests.getJarClassPath(without)).isEmpty();
  }

  @Test
  public void reusesEntriesForTheSameDigestAndFile() throws Exception {
    ImmutableList<Path> classPath = jars();
    ClasspathJarCache cache = new ClasspathJarCache(100);

    open(cache, classPath, RELEASE).close();
    open(cache, classPath, RELEASE).close();
    open(cache, classPath.subList(1, 3), RELEASE).close();

    assertThat(cache.opened()).isEqualTo(3);
    assertThat(cache.size()).isEqualTo(3);
  }

  @Test
  public void reopensJarsWithAnotherDigest() throws Exception {
    Path jar = jar("a.jar", entries("p/A.class", "one"));
    ImmutableList<Path> classPath = ImmutableList.of(jar);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    open(cache, classPath, RELEASE).close();

    Files.delete(jar);
    jar("a.jar", entries("p/A.class", "two", "p/B.class", "new"));
    JavacFileManager javac2 = fileManager(classPath, RELEASE);
    ClasspathJarCache.Session session = open(cache, classPath, RELEASE);

    assertListsLikeJavac(session, javac2);
    assertThat(describe(javac2, session.getJavaFileForInput("p.A", Kind.CLASS))).endsWith(" two");
    assertThat(cache.opened()).isEqualTo(2);
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void reopensJarsModifiedInPlace() throws Exception {
    Path jar = jar("a.jar", entries("p/A.class", "content-1"));
    ImmutableList<Path> classPath = ImmutableList.of(jar);
    ImmutableMap<String, ByteString> digests = digests(classPath);
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    compilation(cache, classPath, digests, RELEASE).open(classPath, RELEASE).close();

    // The same digest, as if the work request had a stale one, and a new modification time.
    FileTime modified = Files.getLastModifiedTime(jar);
    byte[] content = Files.readAllBytes(jar);
    int offset = Bytes.indexOf(content, "content-1".getBytes(UTF_8));
    content[offset + "content-".length()] = '2';
    Files.write(jar, content);
    Files.setLastModifiedTime(jar, FileTime.fromMillis(modified.toMillis() + 10_000));
    ClasspathJarCache.Session session =
        compilation(cache, classPath, digests, RELEASE).open(classPath, RELEASE);
    closeables.add(session);

    assertThat(cache.opened()).isEqualTo(2);
    assertThat(describe(javac, session.getJavaFileForInput("p.A", Kind.CLASS)))
        .endsWith(" content-2");
  }

  @Test
  public void keepsReplacedEntriesOpenWhileInUse() throws Exception {
    Path jar = jar("a.jar", entries("p/A.class", "one"));
    ImmutableList<Path> classPath = ImmutableList.of(jar);
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    JavaFileObject one = first.getJavaFileForInput("p.A", Kind.CLASS);

    Path moved = jar.resolveSibling("old.jar");
    Files.move(jar, moved);
    jar("a.jar", entries("p/A.class", "two"));
    JavacFileManager javac2 = fileManager(classPath, RELEASE);
    ClasspathJarCache.Session second = open(cache, classPath, RELEASE);

    assertThat(describe(javac2, second.getJavaFileForInput("p.A", Kind.CLASS))).endsWith(" two");
    // The first session still reads the jar it opened.
    assertThat(describe(javac, one)).endsWith(" one");
    assertThat(describe(javac, first.list("p", EnumSet.of(Kind.CLASS), false))).hasSize(1);
    first.close();
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void reopensJarsAfterAnInterruptedRead() throws Exception {
    Path jar = jar("a.jar", entries("p/A.class", "one"));
    ImmutableList<Path> classPath = ImmutableList.of(jar);
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    JavaFileObject file = first.getJavaFileForInput("p.A", Kind.CLASS);

    // A read on an interrupted thread closes the jar's channel.
    Thread.currentThread().interrupt();
    try {
      assertThrows(IOException.class, () -> describe(javac, file));
      first.close();
    } finally {
      Thread.interrupted();
    }
    // The compilation was cancelled, so it doesn't run again.
    assertThat(first.lostJars()).isFalse();

    ClasspathJarCache.Session second = open(cache, classPath, RELEASE);
    assertThat(describe(javac, second.getJavaFileForInput("p.A", Kind.CLASS))).endsWith(" one");
  }

  @Test
  public void retiresUnreadableJarsThatItHandedOutFilesOf() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(100);
    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    JavaFileObject file = first.getJavaFileForInput("p.A", Kind.CLASS);

    // A read on another thread, which is interrupted, closes a.jar.
    Thread reader =
        new Thread(
            () -> {
              Thread.currentThread().interrupt();
              assertThrows(IOException.class, () -> describe(javac, file));
            });
    reader.start();
    reader.join();
    first.close();
    assertThat(first.lostJars()).isTrue();

    ClasspathJarCache.Session second = open(cache, classPath, RELEASE);
    assertThat(describe(javac, second.getJavaFileForInput("p.A", Kind.CLASS))).endsWith(" a");
    // Only a.jar opened again.
    assertThat(cache.opened()).isEqualTo(4);
  }

  @Test
  public void doesNotShareJarsWithOtherLocations() throws Exception {
    ImmutableList<Path> classPath = jars();
    Path link = Files.createDirectories(temporaryFolder.getRoot().toPath().resolve("platform"));
    link = Files.createSymbolicLink(link.resolve("platform.jar"), classPath.get(1));
    Path other = jar("other.jar", entries("o/O.class", "o"));
    ClasspathJarCache cache = new ClasspathJarCache(100);
    Compilation compilation = compilation(cache, classPath, digests(classPath), RELEASE);

    // javac shares b.jar with the other location, by its real path.
    assertThat(
            compilation
                .fsInfo()
                .open(compilation.fileManager(), classPath, ImmutableList.of(link), RELEASE))
        .isNull();
    ClasspathJarCache.Session session =
        compilation
            .fsInfo()
            .open(compilation.fileManager(), classPath, ImmutableList.of(other), RELEASE);
    assertThat(session).isNotNull();
    session.close();
  }

  @Test
  public void fileManagerDoesNotShareJarsWithTheProcessorPath() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(100);
    Context context = new Context();
    cache.preRegister(context, digests(jars));
    try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars);
      fileManager.setLocationFromPaths(
          StandardLocation.ANNOTATION_PROCESSOR_PATH, jars.subList(0, 1));

      // javac reads a.jar once for both locations, so they find the same files.
      JavaFileObject onClassPath =
          fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.A", Kind.CLASS);
      JavaFileObject onProcessorPath =
          fileManager.getJavaFileForInput(
              StandardLocation.ANNOTATION_PROCESSOR_PATH, "p.A", Kind.CLASS);
      assertThat(fileManager.isSameFile(onClassPath, onProcessorPath)).isTrue();
    }
    assertThat(cache.opened()).isEqualTo(0);
  }

  @Test
  public void sharesJarsReadOnly() throws Exception {
    // A jar that can be written to, like one of an external repository.
    ImmutableList<Path> classPath = ImmutableList.of(jar("a.jar", entries("p/A.class", "a")));
    ClasspathJarCache cache = new ClasspathJarCache(100);
    if (!zipFileSystemsCanBeReadOnly(classPath.get(0))) {
      // javac reads the class path itself.
      assertThat(
              compilation(cache, classPath, digests(classPath), RELEASE).open(classPath, RELEASE))
          .isNull();
      return;
    }
    ClasspathJarCache.Session session = open(cache, classPath, RELEASE);
    Path file = ((PathFileObject) session.getJavaFileForInput("p.A", Kind.CLASS)).getPath();

    assertThat(file.getFileSystem().isReadOnly()).isTrue();
    assertThrows(ReadOnlyFileSystemException.class, () -> Files.write(file, new byte[] {1}));
  }

  @Test
  public void sharesOnlyReadOnlyJarsWithoutMultiReleaseSetting() throws Exception {
    // javac sets it for each compilation, and without it, the javac of JDK 25 opens jars itself.
    ImmutableList<Path> classPath = ImmutableList.of(jar("a.jar", entries("p/A.class", "a")));
    ClasspathJarCache.Session session =
        compilation(new ClasspathJarCache(100), classPath, digests(classPath), null)
            .open(classPath, null);
    if (session != null) {
      closeables.add(session);
      Path file = ((PathFileObject) session.getJavaFileForInput("p.A", Kind.CLASS)).getPath();
      assertThat(file.getFileSystem().isReadOnly()).isTrue();
    }
  }

  @Test
  public void retiresJarsWhoseFileSystemWasClosed() throws Exception {
    ImmutableList<Path> classPath = ImmutableList.of(jar("a.jar", entries("p/A.class", "a")));
    ClasspathJarCache cache = new ClasspathJarCache(100);
    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    ClasspathJarCache.Session second = open(cache, classPath, RELEASE);

    // Like a plugin that closes the file system of a file it found.
    ((PathFileObject) first.getJavaFileForInput("p.A", Kind.CLASS))
        .getPath()
        .getFileSystem()
        .close();

    // Also a session that handed out no files of the jar lost it.
    second.close();
    assertThat(second.lostJars()).isTrue();
    first.close();
    open(cache, classPath, RELEASE).close();
    assertThat(cache.opened()).isEqualTo(2);
  }

  /** Returns whether zip file systems support read-only access, which those of JDK 21 don't. */
  private static boolean zipFileSystemsCanBeReadOnly(Path jar) throws IOException {
    try (FileSystem fileSystem =
        FileSystems.newFileSystem(jar, ImmutableMap.of("accessMode", "readOnly"))) {
      return fileSystem.isReadOnly();
    }
  }

  @Test
  public void weighsListings() throws Exception {
    ImmutableList<Path> classPath =
        ImmutableList.of(jar("a.jar", entries("p/A.class", "a", "p/B.class", "b")));
    ClasspathJarCache cache = new ClasspathJarCache(100);
    ClasspathJarCache.Session session = open(cache, classPath, RELEASE);
    long weight = cache.weight();

    assertThat(session.list("p", EnumSet.of(Kind.CLASS), false)).hasSize(2);
    assertThat(session.list("p", EnumSet.of(Kind.CLASS), false)).hasSize(2);
    assertThat(session.list("", EnumSet.allOf(Kind.class), true)).hasSize(2);
    session.close();

    // Two listings of two files each, as the repeated one is cached.
    assertThat(cache.weight() - weight)
        .isEqualTo(
            2 * (ClasspathJarCache.LISTING_WEIGHT + 2 * ClasspathJarCache.LISTED_FILE_WEIGHT));
  }

  @Test
  public void fileManagerKeepsEarlierSessionsUntilItCloses() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(0);
    Context context = new Context();
    cache.preRegister(context, digests(jars));
    JavacFileManager javac = fileManager(jars, RELEASE);
    try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars.subList(0, 1));
      JavaFileObject file =
          fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.A", Kind.CLASS);

      // Another class path, as a plugin could set.
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars.subList(1, 2));
      assertThat(
              describe(
                  javac,
                  fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.B", Kind.CLASS)))
          .endsWith(" b");
      // javac can still read what it found before.
      assertThat(describe(javac, file)).endsWith(" a");
      assertThat(cache.size()).isEqualTo(2);
    }
    assertThat(cache.size()).isEqualTo(0);
  }

  @Test
  public void fileManagerReadsModularCompilationsItself() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(100);
    Context context = new Context();
    cache.preRegister(context, digests(jars));
    try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars);
      fileManager.setLocationFromPaths(StandardLocation.MODULE_PATH, jars);

      assertThat(fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.A", Kind.CLASS))
          .isNotNull();
    }
    assertThat(cache.opened()).isEqualTo(0);
  }

  @Test
  public void makesRoomForModularCompilations() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(4);
    open(cache, jars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);

    Context context = new Context();
    cache.preRegister(context, digests(jars));
    try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars.subList(0, 1));
      fileManager.setLocationFromPaths(StandardLocation.MODULE_PATH, jars.subList(1, 3));

      // javac opens 3 jars itself, starting with module resolution, before any lookup.
      assertThat(cache.size()).isEqualTo(1);
    }

    // The room lasts until the compilation ends.
    open(cache, jars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);
  }

  /**
   * Returns JavaBuilder's file manager for a compilation that reads its class path itself, as it
   * has no digests, after its first lookup.
   */
  private BlazeJavacMain.ClassloaderMaskingFileManager fallback(
      ClasspathJarCache cache, List<Path> classPath, String className) throws IOException {
    Context context = new Context();
    cache.preRegister(context, ImmutableMap.of());
    BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context);
    closeables.add(fileManager);
    fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, classPath);
    assertThat(fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, className, Kind.CLASS))
        .isNotNull();
    return fileManager;
  }

  @Test
  public void keepsRoomForTheJarsOfConcurrentFallbacks() throws Exception {
    ImmutableList<Path> jars = jars();
    Path d = jar("d.jar", entries("d/D.class", "d"));
    Path e = jar("e.jar", entries("e/E.class", "e"));
    ImmutableList<Path> fourJars = ImmutableList.<Path>builder().addAll(jars).add(d).build();
    ClasspathJarCache cache = new ClasspathJarCache(4);
    open(cache, jars, RELEASE).close();

    BlazeJavacMain.ClassloaderMaskingFileManager first =
        fallback(cache, ImmutableList.of(d, e), "d.D");
    BlazeJavacMain.ClassloaderMaskingFileManager second =
        fallback(cache, ImmutableList.of(e), "e.E");
    assertThat(cache.size()).isEqualTo(1);

    // Refilling the cache leaves room for both compilations.
    open(cache, fourJars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(1);

    // Each one releases only its own room when it ends, also when it closes twice.
    first.close();
    first.close();
    open(cache, fourJars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);
    second.close();
    open(cache, fourJars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(4);
  }

  @Test
  public void keepsRoomForEveryJarThatACompilationOpensItself() throws Exception {
    ImmutableList<Path> jars = jars();
    Path d = jar("d.jar", entries("d/D.class", "d"));
    Path e = jar("e.jar", entries("e/E.class", "e"));
    ClasspathJarCache cache = new ClasspathJarCache(4);
    open(cache, jars, RELEASE).close();

    BlazeJavacMain.ClassloaderMaskingFileManager fileManager =
        fallback(cache, ImmutableList.of(d), "d.D");
    assertThat(cache.size()).isEqualTo(3);

    // Like a plugin that changes the class path, while javac keeps d.jar open.
    fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, ImmutableList.of(e));
    assertThat(fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "e.E", Kind.CLASS))
        .isNotNull();
    assertThat(cache.size()).isEqualTo(2);

    // The same jars again don't need more room.
    fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, ImmutableList.of(d, e));
    assertThat(fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "d.D", Kind.CLASS))
        .isNotNull();
    assertThat(cache.size()).isEqualTo(2);
  }

  @Test
  public void doesNotKeepJarsWithManifestClassPaths() throws Exception {
    ImmutableList<Path> jars = jars();
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.CLASS_PATH, "b.jar c.jar");
    Path withClassPath = jar("with-class-path.jar", entries("w/W.class", "w"), manifest);
    ImmutableList<Path> classPath = ImmutableList.of(jars.get(0), withClassPath);
    ClasspathJarCache cache = new ClasspathJarCache(100);

    // javac reads the manifests while it sets up the class path, so nothing opens.
    Compilation compilation = compilation(cache, classPath, digests(classPath), RELEASE);
    assertThat(compilation.fsInfo().getJarClassPath(withClassPath)).hasSize(2);
    assertThat(compilation.open(classPath, RELEASE)).isNull();
    assertThat(cache.opened()).isEqualTo(0);
    assertThat(cache.size()).isEqualTo(0);

    // And when the cache doesn't know the manifest, it doesn't keep the jar.
    ClasspathJarCache other = new ClasspathJarCache(100);
    Compilation first = compilation(other, jars.subList(0, 1), digests(classPath), RELEASE);
    assertThat(first.open(classPath, RELEASE)).isNull();
    assertThat(other.opened()).isEqualTo(2);
    assertThat(other.size()).isEqualTo(1);
  }

  @Test
  public void weighsAllZipEntries() throws Exception {
    // Entries in META-INF, which javac doesn't list, and 1 class.
    Map<String, String> entries = new LinkedHashMap<>();
    for (int i = 0; i < 100; i++) {
      entries.put("META-INF/resources/r" + i + ".txt", "r");
    }
    entries.put("p/R.class", "r");
    ImmutableList<Path> classPath =
        ImmutableList.of(
            jar("resources.jar", entries), jar("small.jar", entries("s/S.class", "s")));
    ClasspathJarCache cache = new ClasspathJarCache(100, 3 * ClasspathJarCache.ENTRY_WEIGHT);

    open(cache, classPath, RELEASE).close();

    // resources.jar weighs about 2 small ones.
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void acquiresCachedJarsBeforeOpeningOthers() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(3);
    open(cache, jars, RELEASE).close();

    // A new jar first, and the 3 cached ones, which it mustn't evict.
    ImmutableList<Path> classPath =
        ImmutableList.<Path>builder()
            .add(jar("d.jar", entries("d/D.class", "d")))
            .addAll(jars)
            .build();
    open(cache, classPath, RELEASE).close();

    assertThat(cache.opened()).isEqualTo(4);
  }

  @Test
  public void setsUpClassPathsLikeJavac() throws Exception {
    ImmutableList<Path> jars = jars();
    Path links = Files.createDirectories(temporaryFolder.getRoot().toPath().resolve("links"));
    Path link = Files.createSymbolicLink(links.resolve("a-link.jar"), jars.get(0));
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.CLASS_PATH, "b.jar");
    Path withClassPath = jar("with-class-path.jar", entries("w/W.class", "w"), manifest);
    ClasspathJarCache cache = new ClasspathJarCache(100);

    // Distinct jars, a jar and a link to it, and a jar with a manifest class path.
    ImmutableList<List<Path>> classPaths =
        ImmutableList.of(
            jars,
            ImmutableList.of(jars.get(0), link, jars.get(2)),
            ImmutableList.of(withClassPath, jars.get(1), jars.get(2)));
    for (int i = 0; i < classPaths.size(); i++) {
      List<Path> classPath = classPaths.get(i);
      Context context = new Context();
      cache.preRegister(context, digests(classPath));
      ClasspathJarCache.CompilationFSInfo fsInfo =
          (ClasspathJarCache.CompilationFSInfo) FSInfo.instance(context);
      try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
        fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, classPath);

        assertThat(fileManager.getLocationAsPaths(StandardLocation.CLASS_PATH))
            .containsExactlyElementsIn(
                fileManager(classPath, RELEASE).getLocationAsPaths(StandardLocation.CLASS_PATH))
            .inOrder();
        // Only the distinct jars without manifest class paths skip their real paths.
        assertThat(fsInfo.resolvedRealPath(classPath.get(1))).isEqualTo(i > 0);
        // Which javac gets after the setup, here under /private/var for /var on macOS.
        assertThat(fsInfo.getCanonicalFile(classPath.get(1)))
            .isEqualTo(classPath.get(1).toRealPath());
      }
    }
  }

  @Test
  public void makesRoomForModulePathDirectories() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(4);
    open(cache, jars, RELEASE).close();
    Path modules = Files.createDirectories(temporaryFolder.getRoot().toPath().resolve("modules"));
    for (int i = 0; i < 3; i++) {
      Files.copy(jars.get(i), modules.resolve("m" + i + ".jar"));
    }

    Context context = new Context();
    cache.preRegister(context, digests(jars));
    try (BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context)) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars.subList(0, 1));
      fileManager.setLocationFromPaths(StandardLocation.MODULE_PATH, ImmutableList.of(modules));

      // javac opens the 3 jars of the directory, and the class path jar.
      assertThat(cache.size()).isEqualTo(0);
    }
  }

  @Test
  public void keepsManifestsWhileJarsInUseExceedTheHeap() throws Exception {
    ImmutableList<Path> jars = jars();
    // The 3 jars weigh more than the whole estimate allows.
    ClasspathJarCache cache = new ClasspathJarCache(100, 2 * ClasspathJarCache.ENTRY_WEIGHT);
    ClasspathJarCache.Session session = open(cache, jars, RELEASE);

    // Another compilation reads the manifest of another jar.
    ImmutableList<Path> other = ImmutableList.of(jar("d.jar", entries("d/D.class", "d")));
    compilation(cache, other, digests(other), RELEASE);
    assertThat(cache.manifests()).isEqualTo(4);

    session.close();
    assertThat(cache.manifests()).isEqualTo(4);
    // The jars, until the estimate allows them.
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void forgetsManifestsBeforeEvictingJars() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache measure = new ClasspathJarCache(100);
    open(measure, jars, RELEASE).close();
    long jarsWeight = measure.weight() - jars.size() * ClasspathJarCache.MANIFEST_WEIGHT;
    // Room for the jars and for the manifests that their share keeps, and not for one more.
    long maxWeight = jarsWeight;
    while (jarsWeight + keptManifests(maxWeight) * ClasspathJarCache.MANIFEST_WEIGHT > maxWeight) {
      maxWeight++;
    }
    long kept = keptManifests(maxWeight);
    assertThat(maxWeight - jarsWeight - kept * ClasspathJarCache.MANIFEST_WEIGHT)
        .isLessThan(ClasspathJarCache.MANIFEST_WEIGHT);
    ClasspathJarCache cache = new ClasspathJarCache(100, maxWeight);
    open(cache, jars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);

    // Another compilation reads more manifests than their share keeps.
    List<Path> others = new ArrayList<>();
    for (int i = 0; i < 20; i++) {
      others.add(jar("m" + i + ".jar", entries("m/M" + i + ".class", "m")));
    }
    compilation(cache, others, digests(others), RELEASE);

    // The oldest manifests go, and no jar.
    assertThat(cache.manifests()).isEqualTo(kept);
    assertThat(cache.size()).isEqualTo(3);
  }

  private static long keptManifests(long maxWeight) {
    return maxWeight / ClasspathJarCache.MANIFEST_SHARE / ClasspathJarCache.MANIFEST_WEIGHT;
  }

  @Test
  public void negativeLimitsKeepNothing() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(-1, -1);

    open(cache, jars, RELEASE).close();

    assertThat(cache.size()).isEqualTo(0);
    assertThat(cache.manifests()).isEqualTo(0);
  }

  @Test
  public void evictsByEstimatedHeap() throws Exception {
    ImmutableList<Path> jars = jars();
    // Each jar weighs a bit more than ENTRY_WEIGHT.
    ClasspathJarCache cache = new ClasspathJarCache(100, 3 * ClasspathJarCache.ENTRY_WEIGHT);

    open(cache, jars, RELEASE).close();

    assertThat(cache.size()).isEqualTo(2);
  }

  @Test
  public void fileManagerChecksTheJarsItHandedOutFilesOf() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(100);
    JavacFileManager javac = fileManager(jars, RELEASE);
    Context context = new Context();
    cache.preRegister(context, digests(jars));
    BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context);
    try (fileManager) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars);
      JavaFileObject file =
          fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.A", Kind.CLASS);
      Thread reader =
          new Thread(
              () -> {
                Thread.currentThread().interrupt();
                assertThrows(IOException.class, () -> describe(javac, file));
              });
      reader.start();
      reader.join();
      // The compilation still succeeds, like with an annotation processor that ignores the failure.
    }
    assertThat(fileManager.lostCachedInputs()).isTrue();

    ClasspathJarCache.Session session = open(cache, jars, RELEASE);
    assertThat(describe(javac, session.getJavaFileForInput("p.A", Kind.CLASS))).endsWith(" a");
    assertThat(cache.opened()).isEqualTo(4);
  }

  @Test
  public void fileManagerKeepsReadableJars() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(100);
    Context context = new Context();
    cache.preRegister(context, digests(jars));
    BlazeJavacMain.ClassloaderMaskingFileManager fileManager = maskingFileManager(context);
    try (fileManager) {
      fileManager.setLocationFromPaths(StandardLocation.CLASS_PATH, jars);
      assertThat(fileManager.getJavaFileForInput(StandardLocation.CLASS_PATH, "p.A", Kind.CLASS))
          .isNotNull();
    }
    assertThat(fileManager.lostCachedInputs()).isFalse();

    open(cache, jars, RELEASE).close();
    assertThat(cache.opened()).isEqualTo(3);
  }

  @Test
  public void makesRoomForTheJarsOfAFallback() throws Exception {
    ImmutableList<Path> jars = jars();
    ClasspathJarCache cache = new ClasspathJarCache(3);
    open(cache, jars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);

    // javac opens these 2 jars itself, as the work request has no digest for them.
    ImmutableList<Path> others =
        ImmutableList.of(
            jar("d.jar", entries("d/D.class", "d")), jar("e.jar", entries("e/E.class", "e")));
    assertThat(compilation(cache, others, ImmutableMap.of(), RELEASE).open(others, RELEASE))
        .isNull();

    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void evictsTheLeastRecentlyUsedUnusedEntries() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(1);

    ClasspathJarCache.Session session = open(cache, classPath, RELEASE);
    // Entries in use stay open.
    assertThat(cache.size()).isEqualTo(3);
    assertListsLikeJavac(session, javac);
    session.close();
    assertThat(cache.size()).isEqualTo(1);

    // c.jar was the most recently used.
    open(cache, classPath.subList(2, 3), RELEASE).close();
    assertThat(cache.opened()).isEqualTo(3);
    open(cache, classPath.subList(0, 1), RELEASE).close();
    assertThat(cache.opened()).isEqualTo(4);
    assertThat(cache.size()).isEqualTo(1);
  }

  @Test
  public void doesNotCloseEntriesThatAnotherSessionUses() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(0);

    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    open(cache, classPath.subList(0, 2), RELEASE).close();
    open(cache, ImmutableList.of(jar("d.jar", entries("t/T.class", "d"))), RELEASE).close();

    assertListsLikeJavac(first, javac);
    assertThat(cache.size()).isEqualTo(3);
    first.close();
    assertThat(cache.size()).isEqualTo(0);
  }

  @Test
  public void sessionsCloseOnce() throws Exception {
    ImmutableList<Path> classPath = jars();
    JavacFileManager javac = fileManager(classPath, RELEASE);
    ClasspathJarCache cache = new ClasspathJarCache(0);

    ClasspathJarCache.Session first = open(cache, classPath, RELEASE);
    ClasspathJarCache.Session second = open(cache, classPath, RELEASE);
    first.close();
    first.close();

    assertListsLikeJavac(second, javac);
    second.close();
    assertThat(cache.size()).isEqualTo(0);
  }

  @Test
  public void doesNotHandleWhatJavacShouldRead() throws Exception {
    ImmutableList<Path> jars = jars();
    Path directory = temporaryFolder.newFolder("classes").toPath();
    Path notAJar = jar("a.zip", entries("p/Z.class", "z"));
    Path corrupt = temporaryFolder.getRoot().toPath().resolve("corrupt.jar");
    Files.writeString(corrupt, "not a jar");
    Manifest manifest = new Manifest();
    manifest.getMainAttributes().put(Attributes.Name.CLASS_PATH, "b.jar");
    Path withClassPath = jar("with-class-path.jar", entries("p/W.class", "w"), manifest);
    Path missing = temporaryFolder.getRoot().toPath().resolve("missing.jar");
    ClasspathJarCache cache = new ClasspathJarCache(100);

    assertThat(
            compilation(cache, ImmutableList.of(), ImmutableMap.of(), RELEASE)
                .open(ImmutableList.of(), RELEASE))
        .isNull();
    // No digest.
    assertThat(compilation(cache, jars, digests(jars.subList(0, 2)), RELEASE).open(jars, RELEASE))
        .isNull();
    ImmutableMap<String, ByteString> emptyDigest =
        ImmutableMap.<String, ByteString>builder()
            .putAll(digests(jars.subList(0, 2)))
            .put(jars.get(2).toString(), ByteString.EMPTY)
            .buildOrThrow();
    assertThat(compilation(cache, jars, emptyDigest, RELEASE).open(jars, RELEASE)).isNull();
    for (Path path : ImmutableList.of(directory, notAJar, missing, corrupt, withClassPath)) {
      ImmutableList<Path> classPath = ImmutableList.of(jars.get(0), path, jars.get(1));
      ImmutableMap<String, ByteString> digests =
          ImmutableMap.<String, ByteString>builder()
              .putAll(digests(jars))
              .put(path.toString(), ByteString.copyFromUtf8("digest"))
              .buildOrThrow();
      assertThat(compilation(cache, classPath, digests, RELEASE).open(classPath, RELEASE)).isNull();
    }
    // a.jar, from the attempt with a corrupt jar, as the one with a manifest class path falls back
    // before any opens.
    assertThat(cache.size()).isEqualTo(1);
    open(cache, jars, RELEASE).close();
    assertThat(cache.size()).isEqualTo(3);
  }

  @Test
  public void concurrentSessions() throws Exception {
    ImmutableList<Path> jars =
        ImmutableList.<Path>builder()
            .addAll(jars())
            .add(jar("d.jar", entries("p/D.class", "d", "p/Dup.class", "d dup")))
            .add(jar("e.jar", entries("p/q/E.class", "e")))
            .add(jar("f.jar", entries("Root.class", "f root")))
            .build();
    ImmutableMap<String, ByteString> digests = digests(jars);
    ClasspathJarCache cache = new ClasspathJarCache(2);
    ExecutorService executor = Executors.newFixedThreadPool(8);
    try {
      List<Future<?>> futures = new ArrayList<>();
      for (int thread = 0; thread < 8; thread++) {
        long seed = thread;
        futures.add(
            executor.submit(
                () -> {
                  Random random = new Random(seed);
                  for (int i = 0; i < 100; i++) {
                    List<Path> classPath = new ArrayList<>();
                    for (Path jar : jars) {
                      if (random.nextBoolean()) {
                        classPath.add(jar);
                      }
                    }
                    if (classPath.isEmpty()) {
                      continue;
                    }
                    Context context = new Context();
                    cache.preRegister(context, digests);
                    try (JavacFileManager javac = new JavacFileManager(context, false, UTF_8)) {
                      javac.setLocationFromPaths(StandardLocation.CLASS_PATH, classPath);
                      ClasspathJarCache.CompilationFSInfo fsInfo =
                          (ClasspathJarCache.CompilationFSInfo) FSInfo.instance(context);
                      try (ClasspathJarCache.Session session =
                          fsInfo.open(javac, classPath, ImmutableList.of(), RELEASE)) {
                        assertThat(session).isNotNull();
                        assertListsLikeJavac(session, javac);
                      }
                    }
                  }
                  return null;
                }));
      }
      for (Future<?> future : futures) {
        future.get();
      }
    } finally {
      executor.shutdownNow();
    }
    assertThat(cache.size()).isAtMost(2);
  }
}
