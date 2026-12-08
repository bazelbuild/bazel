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
    name = "semver",
    srcs = ["semver.rs"],
)

rust_test(
    name = "semver_test",
    srcs = ["semver_test.rs"],
    deps = [
        ":semver",
        "@crates//googletest",
    ],
)

rust_library(
    name = "rc_file",
    srcs = ["rc_file.rs"],
)

rust_test(
    name = "rc_file_test",
    srcs = ["rc_file_test.rs"],
    deps = [
        ":rc_file",
        "@crates//googletest",
    ],
)
