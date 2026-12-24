load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = ["//src:__pkg__"],
)

cc_binary(
    name = "install_base_key",
    srcs = ["install_base_key.cc"],
    visibility = ["//src:__pkg__"],
    deps = ["//src/main/cpp/util:md5"],
)

sh_test(
    name = "install_base_key_test",
    srcs = ["install_base_key_test.sh"],
    data = [
        ":install_base_key",
        "//src/test/shell:bashunit",
        "@bazel_tools//tools/bash/runfiles",
    ],
    deps = ["//src/test/shell:bashunit"],
)
