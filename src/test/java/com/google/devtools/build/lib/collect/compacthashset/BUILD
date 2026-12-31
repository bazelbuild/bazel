load("@rules_java//java:defs.bzl", "java_test")

package(
    default_applicable_licenses = ["//:license"],
    default_testonly = 1,
    default_visibility = ["//src/test/java/com/google/devtools/build/lib/collect:__subpackages__"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]),
)

java_test(
    name = "CompactHashSetCodecTest",
    srcs = ["CompactHashSetCodecTest.java"],
    runtime_deps = [
        # Loaded reflectively.
        "//src/main/java/com/google/devtools/build/lib/collect/compacthashset:compacthashset_codec",
    ],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/collect/compacthashset",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/testutils",
        "//third_party/java/junit",
    ],
)

java_test(
    name = "CompactHashSetTest",
    srcs = ["CompactHashSetTest.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/collect/compacthashset",
        "//third_party/java/junit",
        "//third_party/java/truth",
    ],
)
