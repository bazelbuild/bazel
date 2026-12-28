load("@rules_java//java:defs.bzl", "java_library", "java_test")

package(
    default_applicable_licenses = ["//:license"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]) + [
        "//src/test/java/com/google/devtools/build/lib/skyframe/serialization/autocodec/test_sources:srcs",
    ],
    visibility = ["//src/test/java/com/google/devtools/build/lib/skyframe/serialization:__pkg__"],
)

java_test(
    name = "AutoCodecProcessorTest",
    size = "small",
    srcs = ["AutoCodecProcessorTest.java"],
    resources = ["//src/test/java/com/google/devtools/build/lib/skyframe/serialization/autocodec/test_sources:TestFiles"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/collect/nestedset",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec:autocodec-processor",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec:serialization-constant",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils:round-tripping",
        "//third_party/google/protobuf:duration_java_proto",
        "//third_party/java/auto:auto_value",
        "//third_party/java/compile_testing",
        "//third_party/java/guava:base",
        "//third_party/java/guava:collect",
        "//third_party/java/guava:hash",
        "//third_party/java/guava:io",
        "//third_party/java/jsr305_annotations",
        "//third_party/java/junit",
        "//third_party/java/protobuf/util:time",
        "//third_party/java/truth",
    ],
)

java_test(
    name = "BrokenTypeMirrorTest",
    size = "small",
    srcs = ["BrokenTypeMirrorTest.java"],
    deps = [
        ":parent",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/autocodec",
        "//third_party/java/guava:base",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)

java_library(
    name = "parent",
    srcs = ["Parent.java"],
)
