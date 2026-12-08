load("@rules_java//java:defs.bzl", "java_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//src/main/java/com/google/devtools/build/lib:build_lib"],
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = ["//src/main/java/com/google/devtools/build/lib:__pkg__"],
)

java_library(
    name = "skymetal_bridge",
    srcs = ["SkymetalBridge.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/bugreport",
        "//src/main/java/com/google/devtools/build/lib/jni",
        "//third_party/java/error_prone:annotations",
        "//third_party/java/guava:base",
    ],
)

java_library(
    name = "skymetal_feature",
    srcs = ["SkymetalFeature.java"],
    deps = [
        "//src/main/java/com/google/devtools/build/lib/util:TestType",
        "//third_party/java/flogger",
    ],
)

java_library(
    name = "skymetal_panic_handler",
    srcs = ["SkymetalPanicHandler.java"],
    deps = [
        ":skymetal_bridge",
        "//src/main/java/com/google/devtools/build/lib/unsafe:string",
        "//third_party/java/guava:base",
    ],
)

java_library(
    name = "skymetal_memory",
    srcs = ["SkymetalMemory.java"],
    deps = [
        ":tracking_allocator",
    ],
)

java_library(
    name = "tracking_allocator",
    srcs = ["TrackingAllocator.java"],
    deps = [
        ":skymetal_bridge",
    ],
)
