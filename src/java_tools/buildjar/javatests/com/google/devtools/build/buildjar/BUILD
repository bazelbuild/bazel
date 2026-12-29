load("@rules_java//java:defs.bzl", "java_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//src/java_tools/buildjar:buildjar_package_group"],
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
)

java_test(
    name = "VanillaJavaBuilderTest",
    srcs = ["VanillaJavaBuilderTest.java"],
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:vanilla_java_builder",
        "//third_party/java/guava:base",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:io",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ReducedClasspathJavaLibraryBuilderTest",
    srcs = ["ReducedClasspathJavaLibraryBuilderTest.java"],
    # the module flags of JavaBuilder in rules_java's toolchains
    add_exports = [
        "jdk.compiler/com.sun.tools.javac.api",
        "jdk.compiler/com.sun.tools.javac.main",
        "jdk.compiler/com.sun.tools.javac.model",
        "jdk.compiler/com.sun.tools.javac.processing",
        "jdk.compiler/com.sun.tools.javac.resources",
        "jdk.compiler/com.sun.tools.javac.tree",
        "jdk.compiler/com.sun.tools.javac.util",
    ],
    add_opens = [
        "jdk.compiler/com.sun.tools.javac.code",
        "jdk.compiler/com.sun.tools.javac.comp",
        "jdk.compiler/com.sun.tools.javac.file",
        "jdk.compiler/com.sun.tools.javac.parser",
    ],
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar",
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:javac",
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar/javac/statistics",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "JavacWorkDirStrippingTest",
    srcs = ["JavacWorkDirStrippingTest.java"],
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar/javac/plugins:dependency",
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar/javac/plugins:processing",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ClasspathJarCacheTest",
    srcs = ["javac/ClasspathJarCacheTest.java"],
    add_exports = [
        "jdk.compiler/com.sun.tools.javac.file",
        "jdk.compiler/com.sun.tools.javac.main",
        "jdk.compiler/com.sun.tools.javac.util",
    ],
    test_class = "com.google.devtools.build.buildjar.javac.ClasspathJarCacheTest",
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:javac",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:hash",
        "//third_party/java/guava:primitives",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "SystemImageCacheTest",
    srcs = ["javac/SystemImageCacheTest.java"],
    add_exports = [
        "jdk.compiler/com.sun.tools.javac.file",
        "jdk.compiler/com.sun.tools.javac.main",
        "jdk.compiler/com.sun.tools.javac.util",
    ],
    # like JavaBuilder in rules_java's toolchains, for the cache to set up javac's system modules
    add_opens = ["jdk.compiler/com.sun.tools.javac.file"],
    test_class = "com.google.devtools.build.buildjar.javac.SystemImageCacheTest",
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:javac",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:hash",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "ClasspathJarCacheBuildTest",
    srcs = ["javac/ClasspathJarCacheBuildTest.java"],
    # the module flags of JavaBuilder in rules_java's toolchains
    add_exports = [
        "jdk.compiler/com.sun.tools.javac.api",
        "jdk.compiler/com.sun.tools.javac.main",
        "jdk.compiler/com.sun.tools.javac.model",
        "jdk.compiler/com.sun.tools.javac.processing",
        "jdk.compiler/com.sun.tools.javac.resources",
        "jdk.compiler/com.sun.tools.javac.tree",
        "jdk.compiler/com.sun.tools.javac.util",
    ],
    add_opens = [
        "jdk.compiler/com.sun.tools.javac.code",
        "jdk.compiler/com.sun.tools.javac.comp",
        "jdk.compiler/com.sun.tools.javac.file",
        "jdk.compiler/com.sun.tools.javac.parser",
    ],
    # As many open jars as the tests' class path has.
    jvm_flags = ["-Dcom.google.devtools.build.buildjar.javac.classpath_jar_cache_max_entries=3"],
    test_class = "com.google.devtools.build.buildjar.javac.ClasspathJarCacheBuildTest",
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar",
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:javac",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:hash",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)

# Without --add-opens=jdk.compiler/com.sun.tools.javac.file, so SystemImageCache is off.
java_test(
    name = "SystemImageCacheWithoutAccessTest",
    srcs = ["javac/SystemImageCacheWithoutAccessTest.java"],
    add_exports = [
        "jdk.compiler/com.sun.tools.javac.file",
        "jdk.compiler/com.sun.tools.javac.util",
    ],
    test_class = "com.google.devtools.build.buildjar.javac.SystemImageCacheWithoutAccessTest",
    deps = [
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar:javac",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)
