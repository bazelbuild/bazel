load("@rules_java//java:defs.bzl", "java_test")

package(
    default_applicable_licenses = ["//:license"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]),
    visibility = ["//src/test/java/com/google/devtools/build/lib/skyframe/serialization:__pkg__"],
)

java_test(
    name = "UnsafeStringCodecTest",
    srcs = ["UnsafeStringCodecTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/runtime:memory_optimizations",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/guava:collect",
        "//third_party/java/junit",
        "//third_party/java/protobuf:protobuf_lite",
        "//third_party/java/truth",
    ],
)
