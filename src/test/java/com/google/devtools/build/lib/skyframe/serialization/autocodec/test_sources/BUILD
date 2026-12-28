package(
    default_applicable_licenses = ["//:license"],
)

filegroup(
    name = "srcs",
    testonly = 0,
    srcs = glob(["**"]),
    visibility = ["//src/test/java/com/google/devtools/build/lib/skyframe/serialization/autocodec:__pkg__"],
)

filegroup(
    name = "TestFiles",
    srcs = glob(["*.java"]),
    visibility = ["//src/test/java/com/google/devtools/build/lib/skyframe/serialization:__subpackages__"],
)
