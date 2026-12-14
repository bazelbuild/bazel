load("@rules_rust//rust:defs.bzl", "rust_library", "rust_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//:__subpackages__"],
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = ["//src/rust:__pkg__"],
)

rust_library(
    name = "label",
    testonly = True,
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
