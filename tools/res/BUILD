load("@platforms//host:constraints.bzl", "HOST_CONSTRAINTS")
load("//tools:build_defs.bzl", "IS_HOST_WINDOWS")
load(":winsdk_toolchain.bzl", "WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE", "windows_resource_compiler_toolchain")

filegroup(
    name = "srcs",
    srcs = glob(["**"]),
    visibility = [
        "//src/test/shell/bazel:__pkg__",
        "//tools:__pkg__",
    ],
)

filegroup(
    name = "bzl_srcs",
    srcs = glob(["*.bzl"]),
    visibility = ["//tools:__pkg__"],
)

# The toolchain type for every resource compiler toolchain.
#
# toolchain() rules must reference this by absolute label with repository
# name. See WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE.
toolchain_type(
    name = "toolchain_type",
    visibility = ["//visibility:public"],
)

# Toolchains are prefixed with a number to ensure that their order of definition
# matches their precedence in the toolchain resolution process when registered
# with a wildcard pattern (which sorts by name).

# Uses rc.exe from the host's Windows SDK, which is only detected if selected.
IS_HOST_WINDOWS and toolchain(
    name = "1_winsdk_rc_toolchain",
    exec_compatible_with = HOST_CONSTRAINTS,
    target_compatible_with = ["@platforms//os:windows"],
    toolchain = "@local_config_winsdk//:rc",
    toolchain_type = WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE,
)

windows_resource_compiler_toolchain(
    name = "empty",
)

toolchain(
    name = "2_empty_rc_toolchain",
    toolchain = ":empty",
    toolchain_type = WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE,
)
