load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

# Description:
#   C++ utility tests for Bazel
package(default_visibility = ["//visibility:public"])

filegroup(
    name = "srcs",
    srcs = glob(["**"]) + ["//src/test/cpp/util:srcs"],
    visibility = ["//src:__pkg__"],
)

cc_test(
    name = "blaze_util_test",
    srcs = select({
        "//src/conditions:windows": [
            "blaze_util_windows_test.cc",
        ],
        "//conditions:default": [
            "blaze_util_posix_test.cc",
            "blaze_util_test.cc",
        ],
    }),
    deps = [
        "//src/main/cpp:blaze_util",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "//src/conditions:windows": ["@abseil-cpp//absl/strings"],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "verify_server_process_test",
    size = "small",
    srcs = ["verify_server_process_test.cc"],
    target_compatible_with = select({
        "//src/conditions:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "//src/main/cpp:blaze_util",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "option_processor_test",
    size = "small",
    srcs = ["option_processor_test.cc"],
    tags = ["requires_internet"],
    deps = [
        "//src/main/cpp:bazel_startup_options",
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:option_processor",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:blaze_exit_code",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "proc_stat_parse_test",
    srcs = ["proc_stat_parse_test.cc"],
    target_compatible_with = ["@platforms//os:linux"],
    deps = [
        "//src/main/cpp:blaze_util",
        "@abseil-cpp//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rc_file_test",
    size = "small",
    srcs = ["rc_file_test.cc"],
    tags = ["requires_internet"],
    deps = [
        "//src/main/cpp:bazel_startup_options",
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:option_processor",
        "//src/main/cpp:rc_file",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:blaze_exit_code",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rc_options_test",
    size = "small",
    srcs = ["rc_options_test.cc"],
    deps = [
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:option_processor",
        "//src/main/cpp:rc_file",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "sem_ver_test",
    size = "small",
    srcs = ["sem_ver_test.cc"],
    deps = [
        "//src/main/cpp:sem_ver",
        "@abseil-cpp//absl/strings:str_format",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "test_util",
    testonly = 1,
    srcs = ["test_util.cc"],
    hdrs = ["test_util.h"],
    deps = [
        "//src/main/cpp:startup_options",
        "//src/main/cpp/util:blaze_exit_code",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "startup_options_test",
    size = "small",
    srcs = ["startup_options_test.cc"],
    deps = [
        ":test_util",
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:startup_options",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:blaze_exit_code",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "bazel_startup_options_test",
    size = "small",
    srcs = ["bazel_startup_options_test.cc"],
    deps = [
        ":test_util",
        "//src/main/cpp:bazel_startup_options",
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:blaze_exit_code",
        "//src/main/cpp/util:filesystem",
        "@abseil-cpp//absl/time",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "workspace_layout_test",
    size = "small",
    srcs = ["workspace_layout_test.cc"],
    deps = [
        "//src/main/cpp:blaze_util",
        "//src/main/cpp:workspace_layout",
        "//src/main/cpp/util:filesystem",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

test_suite(name = "all_tests")
