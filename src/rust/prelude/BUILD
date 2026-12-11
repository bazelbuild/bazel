load("@rules_rust//rust:defs.bzl", "rust_library", "rust_proc_macro", "rust_test")

package(
    default_applicable_licenses = ["@io_bazel//:license"],
    default_visibility = ["//src/rust:__subpackages__"],
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = ["//src/rust:__pkg__"],
)

rust_library(
    name = "label",
    srcs = ["label.rs"],
    visibility = ["//visibility:private"],
)

rust_test(
    name = "label_test",
    srcs = ["label_test.rs"],
    deps = [
        ":label",
        "@crates//googletest",
    ],
)

rust_proc_macro(
    name = "bazel",
    srcs = ["bazel.rs"],
    deps = [
        ":label",
        "@crates//proc-macro2",
        "@crates//quote",
        "@crates//syn",
    ],
)

rust_library(
    name = "test_dep",
    testonly = True,
    srcs = ["test_dep.rs"],
    visibility = ["//visibility:private"],
)

rust_library(
    name = "test-hyphen-dep",
    testonly = True,
    srcs = ["test_dep.rs"],
    visibility = ["//visibility:private"],
)

rust_test(
    name = "bazel_test",
    srcs = ["bazel_test.rs"],
    proc_macro_deps = [":bazel"],
    deps = [
        ":test-hyphen-dep",
        ":test_dep",
        "@crates//googletest",
    ],
)
