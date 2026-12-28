load("@rules_cc//cc:cc_library.bzl", "cc_library")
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

cc_library(
    name = "linux_bind_now",
    # Eagerly resolve PLT entries so `clone(CLONE_VM | CLONE_VFORK)` child code never enters
    # `_dl_runtime_resolve` (not async-signal-safe; risks overflowing the 32 KiB child stack).
    linkopts = select({
        "@platforms//os:linux": ["-Wl,-z,now"],
        "//conditions:default": [],
    }),
)

rust_library(
    name = "local_exec",
    srcs = [
        "local_exec.rs",
        "local_exec_linux.rs",
        "local_exec_unix.rs",
    ],
    deps = [":linux_bind_now"] + select({
        "@platforms//os:linux": ["@crates//libc"],
        "//conditions:default": [],
    }),
)

rust_test(
    name = "local_exec_test",
    srcs = ["local_exec_test.rs"],
    # `run_closes_fds_and_resets_sigquit_and_sigpipe` mutates process-global `SIGPIPE` and opens a
    # non-`O_CLOEXEC` pipe.
    args = ["--test-threads=1"],
    deps = [
        ":local_exec",
        "@crates//googletest",
    ] + select({
        "@platforms//os:linux": ["@crates//libc"],
        "//conditions:default": [],
    }),
)
