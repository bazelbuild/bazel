# Packaging

load("@bazel_skylib//rules:copy_file.bzl", "copy_file")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_java//java:java_binary.bzl", "java_binary")
load("@rules_python//python:defs.bzl", "py_binary", "py_library")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("//scripts:rust_bootstrap.bzl", "rust_bootstrap_bundle")
load("//src:release_archive.bzl", "minimum_java_compilation_runtime_filegroup", "minimum_java_runtime_filegroup", "release_archive")
load("//tools/res:winsdk_toolchain.bzl", "WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE", "windows_resource_compiler_toolchain")
load(":bazel_binary.bzl", "bazel_binary")
load(":embedded_tools.bzl", "srcsfile")
load(":package_zip.bzl", "package_zip")
load(":rule_size_test.bzl", "rule_size_test")
load(":windows_llvm_alias.bzl", "windows_llvm_alias")

package(default_applicable_licenses = ["@io_bazel//:license"])

exports_files([
    "combine_derived_java_srcs.sh",
    "jdeps_modules.golden",
    "MODULE.tools",
    # Not checked in, see :server_aot_cache.
    "server.aot",
])

# An AOT cache (JEP 483, 514 and 515) for the JVM of the server: the loaded
# classes, method profiles and heap objects of an earlier server, the training
# run. With it, the server starts and warms up faster. The file must be named
# server.aot. The JVM only accepts it with the JDK and the server jar of the
# training, and otherwise runs without it, so create it with the same binary:
#
#   bazel build -c opt //src:bazel && cp bazel-bin/src/bazel /tmp/bazel
#   /tmp/bazel --host_jvm_args=-XX:AOTCacheOutput=$PWD/src/server.aot build ...
#   /tmp/bazel shutdown
#   bazel build -c opt --//src:server_aot_cache=//src:server.aot //src:bazel
#
# The server writes the file when it exits, which takes some time. The cache
# contains strings of the training, so don't train with secrets.
label_flag(
    name = "server_aot_cache",
    build_setting_default = ":no_server_aot_cache",
)

filegroup(name = "no_server_aot_cache")

sh_binary(
    name = "md5",
    srcs = select({
        "//src/conditions:darwin": ["md5_darwin_freebsd.sh"],
        "//src/conditions:freebsd": ["md5_darwin_freebsd.sh"],
        "//src/conditions:openbsd": ["md5_openbsd.sh"],
        "//conditions:default": ["md5_default.sh"],
    }),
)

[genrule(
    name = "install_base_key-file" + suffix,
    srcs = [
        # Ensure we haven't forgotten any package-zip items,
        # otherwise bazel won't correctly reextract modified files.
        "//src/main/java/com/google/devtools/build/lib/bazel:BazelServer_deploy.jar",
        "//src/main/java/net/starlark/java/eval:cpu_profiler_jni",
        "//src/main/cpp:client",
        "//src/main/tools:process-wrapper",
        "//src/main/tools:linux-sandbox",
        "//tools/osx:xcode-locator",
        "//:platforms-srcs",
    ] + select({
        "//src/conditions:windows": [],
        "//conditions:default": [
            "//src/main/tools:daemonize",
        ],
    }) + embedded_tools_target,
    outs = ["install_base_key" + suffix],
    cmd = "$(location :md5) $(SRCS) > $@",
    tools = [
        ":md5",
    ],
) for suffix, embedded_tools_target in {
    "_jdk_allmodules": [":embedded_tools_jdk_allmodules"],
    "_jdk_minimal": [
        ":embedded_tools_jdk_minimal",
        ":server_aot_cache",
    ],
    "_nojdk": [":embedded_tools_nojdk"],
    "_notools": [],
}.items()]

# Try to grab the java version from the java_toolchain.
# Unfortunately, we don't have access to the javac options
# so we cannot get it from the command-line options.
genquery(
    name = "java_toolchain_content",
    expression = "kind(java_toolchain, deps(@rules_java//toolchains:current_java_toolchain))",
    opts = ["--output=xml"],
    scope = ["@rules_java//toolchains:current_java_toolchain"],
)

py_library(
    name = "create_embedded_tools_lib",
    srcs = ["create_embedded_tools_lib.py"],
    visibility = ["//:__pkg__"],
)

py_binary(
    name = "create_embedded_tools",
    srcs = ["create_embedded_tools.py"],
    legacy_create_init = 0,
    deps = [":create_embedded_tools_lib"],
)

# TODO(philwo): Clean this up, once a Bazel that can run py_binary and sh_binary
# in Starlark rules on Windows has been released.
[filegroup(
    name = "embedded_tools" + suffix + "_srcs",
    srcs = [
               "BUILD.tools",
               "MODULE.tools",
               "//src/conditions:embedded_tools",
               "//src/main/cpp/util:embedded_tools",
               "//src/main/native:embedded_tools",
               "//src/main/protobuf:embedded_tools",
               "//src/tools/launcher:srcs",
               "//third_party:gpl-srcs",
               "//third_party/def_parser:srcs",
               "//third_party/ijar:embedded_zipper_sources",
               "//third_party/ijar:zipper",
               "//tools:embedded_tools_srcs",
           ] + select({
               "//src/conditions:darwin": [
                   "//tools/osx:xcode_locator.m",
               ],
               "//conditions:default": [],
           }) + select({
               "//src/conditions:windows": [
                   "//src/tools/launcher",
                   "//src/tools/launcher:launcher_maker",
                   "//third_party/def_parser",
               ],
               "//conditions:default": [],
           }) +
           jdk,
    visibility = [
        "//src/test:__subpackages__",  # For integration tests
    ],
) for suffix, jdk in {
    "_jdk_allmodules": [":embedded_jdk_allmodules"],
    "_jdk_minimal": [":embedded_jdk_minimal"],
    "_nojdk": [],
}.items()]

rule_size_test(
    name = "embedded_tools_size_test",
    src = ":embedded_tools_jdk_allmodules_srcs",
    # WARNING: Only adjust the number in `expect` if you are intentionally
    # adding or removing embedded tools. Know that the more embedded tools there
    # are in Bazel, the bigger the binary becomes and the slower Bazel starts.
    expect = 231,
    margin = 5,  # percentage
)

filegroup(
    name = "embedded_jdk_vanilla",
    srcs = select({
        "//src/conditions:darwin_x86_64": [
            "@openjdk_macos_x86_64_vanilla//file",
        ],
        "//src/conditions:darwin_arm64": [
            "@openjdk_macos_aarch64_vanilla//file",
        ],
        "//src/conditions:windows_x86_64": [
            "@openjdk_win_vanilla//file",
        ],
        "//src/conditions:windows_arm64": [
            "@openjdk_win_arm64_vanilla//file",
        ],
        "//src/conditions:linux_aarch64": [
            "@openjdk_linux_aarch64_vanilla//file",
        ],
        "//src/conditions:linux_ppc64le": [
            "@openjdk_linux_ppc64le_vanilla//file",
        ],
        "//src/conditions:linux_s390x": [
            "@openjdk_linux_s390x_vanilla//file",
        ],
        "//src/conditions:linux_riscv64": [
            "@openjdk_linux_riscv64_vanilla//file",
        ],
        "//conditions:default": [
            "@openjdk_linux_vanilla//file",
        ],
    }),
    visibility = ["//src/test/shell/bazel:__pkg__"],
)

# Only necessary to distinguish between the tool and the target JDK for location
# expansion.
copy_file(
    name = "jdk_for_jlink",
    src = ":embedded_jdk_vanilla",
    out = "jdk_for_jlink_file",
    allow_symlink = True,
)

# Reads the app manifest of a Windows executable.
cc_binary(
    name = "read_manifest",
    srcs = ["read_manifest.cc"],
    tags = ["manual"],
    target_compatible_with = ["@platforms//os:windows"],
    visibility = ["//src/java_tools:__subpackages__"],
)

# Updates the app manifest of a Windows executable, no-op on other hosts.
cc_binary(
    name = "write_manifest",
    srcs = ["write_manifest.cc"],
    tags = ["manual"],
    visibility = ["//src/java_tools:__subpackages__"],
)

sh_binary(
    name = "minimize_jdk",
    srcs = ["minimize_jdk.sh"],
    data = select({
        "@platforms//os:windows": [
            ":read_manifest",
            ":write_manifest",
        ],
        "//conditions:default": [],
    }),
    deps = [
        "@bazel_tools//tools/bash/runfiles",
    ],
)

# The jlink tool must have the same build as the target JDK. When cross-jlinking
# the Windows arm64 runtime on a Windows x64 host, jdk_for_jlink (the host's
# embedded JDK) is Azul Zulu and would not match the BellSoft target, so a
# matching BellSoft Windows x64 build is used as the jlink tool instead. These
# selects are resolved in the target configuration, so they key on the target
# platform even though the selected tool is built for (and runs on) the exec
# platform.
_JLINK_TOOL = select({
    "//src/conditions:windows_arm64": ["@openjdk_win_arm64_jlink_tool//file"],
    "//conditions:default": [":jdk_for_jlink"],
})

_JLINK_TOOL_LOCATION = select({
    "//src/conditions:windows_arm64": "$(location @openjdk_win_arm64_jlink_tool//file)",
    "//conditions:default": "$(location :jdk_for_jlink)",
})

# Temurin distributions omit JMODs from the JDK archive. Supply the matching
# module archive when creating either flavor of the embedded runtime.
_JMODS_REPOS = {
    "//src/conditions:linux_ppc64le": "@openjdk_linux_ppc64le_jmods//file",
    "//src/conditions:linux_riscv64": "@openjdk_linux_riscv64_jmods//file",
    "//src/conditions:linux_s390x": "@openjdk_linux_s390x_jmods//file",
}

_JMODS_SRCS = select({
    condition: [repo]
    for condition, repo in _JMODS_REPOS.items()
} | {"//conditions:default": []})

_JMODS_ARG = select({
    condition: " $(location %s)" % repo
    for condition, repo in _JMODS_REPOS.items()
} | {"//conditions:default": ""})

genrule(
    name = "embedded_jdk_minimal",
    srcs = [
        ":embedded_jdk_vanilla",
        ":jdeps_modules.golden",
    ] + _JMODS_SRCS,
    outs = ["minimal_jdk.zip"],
    cmd = "$(location :minimize_jdk) " + _JLINK_TOOL_LOCATION + " $(location :embedded_jdk_vanilla) $(location :jdeps_modules.golden) $@" + _JMODS_ARG,
    tools = [":minimize_jdk"] + _JLINK_TOOL,
    visibility = ["//src/test/shell/bazel:__pkg__"],
)

genrule(
    name = "embedded_jdk_allmodules",
    srcs = [
        ":embedded_jdk_vanilla",
        ":jdeps_modules.golden",
    ] + _JMODS_SRCS,
    outs = ["allmodules_jdk.zip"],
    cmd = "$(location :minimize_jdk) --allmodules " + _JLINK_TOOL_LOCATION + " $(location :embedded_jdk_vanilla) $(location :jdeps_modules.golden) $@" + _JMODS_ARG,
    tools = [":minimize_jdk"] + _JLINK_TOOL,
    visibility = ["//src/test/shell/bazel:__pkg__"],
)

[srcsfile(
    name = "embedded_tools" + suffix + "_params",
    srcs = [":embedded_tools" + suffix + "_srcs"],
    out = "embedded_tools" + suffix + ".params",
) for suffix in [
    "_jdk_allmodules",
    "_jdk_minimal",
    "_nojdk",
]]

[genrule(
    name = "embedded_tools" + suffix,
    srcs = [
        ":embedded_tools" + suffix + "_params",
        ":embedded_tools" + suffix + "_srcs",
    ],
    outs = ["embedded_tools" + suffix + ".zip"],
    cmd = "$(location :create_embedded_tools) \"$@\" $(location :embedded_tools" + suffix + "_params)",
    tools = [":create_embedded_tools"],
) for suffix in [
    "_jdk_allmodules",
    "_jdk_minimal",
    "_nojdk",
]]

[package_zip(
    name = "package-zip" + suffix,
    srcs = ([":embedded_tools" + suffix + ".zip"] if embed else []) + (
        [":server_aot_cache"] if suffix == "_jdk_minimal" else []
    ) + [
        "//:platforms-srcs",
        # Non-ordered items follow:
        "//src/main/java/net/starlark/java/eval:cpu_profiler_jni",
        "//src/main/tools:process-wrapper",
        "//src/main/tools:linux-sandbox",
        "//tools/osx:xcode-locator",
    ] + select({
        "//src/conditions:windows": [],
        "//conditions:default": [
            "//src/main/tools:daemonize",
        ],
    }),
    out = "package" + suffix + ".zip",
    dev_build = dev_build,
    install_base_key = "install_base_key" + suffix,
    server_jar = "//src/main/java/com/google/devtools/build/lib/bazel:BazelServer_deploy.jar",
) for suffix, embed, dev_build in [
    ("_jdk_allmodules", True, True),
    ("_jdk_minimal", True, False),
    ("_notools", False, False),
    ("_nojdk", True, False),
]]

[bazel_binary(
    name = "bazel-bin" + suffix,
    out = "bazel" + suffix,
    client = "//src/main/cpp:client",
    package_zip = "package-zip" + jdk,
    visibility = [
        "//:__pkg__",  # For distribution archive lockfile generation
        "//scripts:__pkg__",  # For bash completion generation
        "//scripts/packages:__pkg__",  # For installer generation
        "//src/java:__subpackages__",  # For command line reference generation
        "//src/test:__subpackages__",  # For integration tests
    ],
) for suffix, jdk in [
    ("-dev", "_jdk_allmodules"),
    ("", "_jdk_minimal"),
    ("_jdk_allmodules", "_jdk_allmodules"),
    ("_jdk_minimal", "_jdk_minimal"),
    ("_notools", "_notools"),
    ("_nojdk", "_nojdk"),
]]

# Build an executable named `bazel.exe` (and suffixes).
# Works on all platforms but only makes sense on Windows.
[copy_file(
    name = "bazel-bin" + suffix + ".exe",
    src = ":bazel-bin" + suffix,
    out = "bazel" + suffix + ".exe",
    allow_symlink = True,
    is_executable = True,
    visibility = [
        "//scripts:__pkg__",  # For bash completion generation
        "//scripts/packages:__pkg__",  # For installer generation
        "//src/test:__subpackages__",  # For integration tests
    ],
) for suffix in [
    "",
    "-dev",
    "_notools",
    "_nojdk",
]]

# Bazel for Windows, cross-compiled with the hermetic LLVM toolchains. Can be
# built on any host platform.
windows_llvm_alias(
    name = "bazel_windows_llvm",
    actual = ":bazel.exe",
    # Keep wildcard builds from cross-compiling Bazel for Windows.
    tags = ["manual"],
)

# Compiles Windows resources with llvm-rc from the hermetic LLVM toolchains.
# Enabled by default in .bazelrc and used by :bazel_windows_llvm.
windows_resource_compiler_toolchain(
    name = "llvm_rc",
    rc_exe = "@llvm//tools:llvm-rc",
    # Only necessary for builds that target Windows.
    tags = ["manual"],
)

toolchain(
    name = "llvm_rc_toolchain",
    target_compatible_with = ["@platforms//os:windows"],
    toolchain = ":llvm_rc",
    toolchain_type = WINDOWS_RESOURCE_COMPILER_TOOLCHAIN_TYPE,
)

filegroup(
    name = "srcs",
    srcs = glob(["**"]) + [
        "//src/conditions:srcs",
        "//src/java_tools/buildjar:srcs",
        "//src/java_tools/import_deps_checker:srcs",
        "//src/java_tools/junitrunner:srcs",
        "//src/java_tools/junitrunner/javatests/com/google/testing/coverage:srcs",
        "//src/java_tools/singlejar:srcs",
        "//src/main/cpp:srcs",
        "//src/main/java/com/google/devtools/build/docgen:srcs",
        "//src/main/java/com/google/devtools/build/lib:srcs",
        "//src/main/java/com/google/devtools/build/lib/includescanning:srcs",
        "//src/main/java/com/google/devtools/build/lib/network:srcs",
        "//src/main/java/com/google/devtools/build/lib/outputfilter:srcs",
        "//src/main/java/com/google/devtools/build/skyframe:srcs",
        "//src/main/java/com/google/devtools/common/options:srcs",
        "//src/main/java/net/starlark/java:srcs",
        "//src/main/native:srcs",
        "//src/main/protobuf:srcs",
        "//src/main/starlark/builtins_bzl:srcs",
        "//src/main/starlark/docgen:srcs",
        "//src/main/tools:srcs",
        "//src/rust:srcs",
        "//src/test/cpp:srcs",
        "//src/test/gen:srcs",
        "//src/test/java/com/google/devtools/build/docgen:srcs",
        "//src/test/java/com/google/devtools/build/lib:srcs",
        "//src/test/java/com/google/devtools/build/lib/shell:srcs",
        "//src/test/java/com/google/devtools/build/skyframe:srcs",
        "//src/test/java/com/google/devtools/common/options:srcs",
        "//src/test/java/net/starlark/java:srcs",
        "//src/test/native/windows:srcs",
        "//src/test/py/bazel:srcs",
        "//src/test/shell:srcs",
        "//src/test/testdata/test_tls_certificate",
        "//src/test/tools:srcs",
        "//src/test/tools/bzlmod:srcs",
        "//src/tools/bzlmod:srcs",
        "//src/tools/diskcache:srcs",
        "//src/tools/execlog:srcs",
        "//src/tools/launcher:srcs",
        "//src/tools/one_version:srcs",
        "//src/tools/remote:srcs",
        "//src/tools/simple_catter:srcs",
        "//src/tools/singlejar:srcs",
        "//src/tools/starlark/java/com/google/devtools/starlark/common:srcs",
        "//src/tools/workspacelog:srcs",
        "//tools/osx:srcs",
    ],
    visibility = ["//:__pkg__"],
)

# Source files that can be excluded from //:bazel-distfile to avoid triggering the bootstrap test.
filegroup(
    name = "srcs-to-exclude-in-distfile",
    srcs = [
        "//src/test/cpp:srcs",
        "//src/test/gen:srcs",
        "//src/test/java/com/google/devtools/build/docgen:srcs",
        "//src/test/java/com/google/devtools/build/lib:srcs",
        "//src/test/java/com/google/devtools/build/lib/shell:srcs",
        "//src/test/java/com/google/devtools/build/skyframe:srcs",
        "//src/test/java/com/google/devtools/common/options:srcs",
        "//src/test/java/net/starlark/java:srcs",
        "//src/test/native/windows:srcs",
        "//src/test/py/bazel:srcs",
        "//src/test/shell:srcs",
        "//src/test/testdata/test_tls_certificate",
        "//src/test/tools:srcs",
    ],
    visibility = ["//:__pkg__"],
)

genrule(
    name = "derived_java_srcs",
    srcs = [
        "//src/main/protobuf:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/buildeventstream/proto:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/bazel/debug:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/packages/metrics:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/sandbox/cgroups/proto:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/skyframe/proto:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/skyframe/serialization/analysis/proto:dist_jars",
        "//src/main/java/com/google/devtools/build/lib/starlarkdebug/proto:dist_jars",
        "//src/main/java/com/google/devtools/build/skyframe:dist_jars",
        "@remoteapis//:dist_jars",
    ],
    outs = ["derived_java_srcs.zip"],
    cmd = "$(location :combine_derived_java_srcs.sh) $(JAVABASE) $@ $(SRCS)",
    toolchains = ["@rules_java//toolchains:current_host_java_runtime"],
    tools = ["combine_derived_java_srcs.sh"],
    visibility = ["//:__pkg__"],
)

rust_bootstrap_bundle(
    name = "bootstrap-rust",
    cargo_lockfiles = [
        "//src/rust:Cargo.lock",
        "@com_google_protobuf//rust/bazel:Cargo.lock",
    ],
    visibility = ["//:__pkg__"],
    deps = ["//src/main/java/com/google/devtools/build/lib/jni"],
)

# config_setting alias left here because bazel-only third_party code is pointing to it
alias(
    name = "windows",
    actual = "//src/conditions:windows",
    visibility = ["//visibility:public"],
)

sh_binary(
    name = "zip_files",
    srcs = ["zip_files.sh"],
    visibility = ["//visibility:public"],
)

sh_binary(
    name = "merge_zip_files",
    srcs = ["merge_zip_files.sh"],
    visibility = ["//visibility:public"],
)

# The java_tools release process produces following zip files:
#  - java_tools_dist.zip: all sources (Java and C++)
#  - java_tools.zip: platform independent part - Java classes (deploy jars) and C++ sources
#  - java_tools_prebuilt.zip: C++ binaries (for platforms: Linux, Darwin and Windows)
#
# The files are then used in Bazel as @remote_java_tools and @remote_java_tools_{platform}
# repositories.
# The zip files are not embedded or used in Bazel.

# Following target build java_tools_dist.zip - the sources
genrule(
    name = "java_tools_dist",
    srcs = [
        "//src/java_tools/buildjar:srcs",
        "//src/java_tools/junitrunner:srcs",
        "//src/java_tools/singlejar:srcs",
        "//src/tools/one_version:embedded_java_tools",
        "//src/tools/singlejar:embedded_java_tools",
        "//third_party/ijar:transitive_sources",
        "//third_party/java/jacoco:transitive_sources",
        "//third_party/java/proguard:srcs",
        "//tools/jdk:proguard_allowlister_srcs",
    ],
    outs = ["java_tools_dist.zip"],
    cmd = "zip -qXr $@ $$(echo $(SRCS) | sort)",
    output_to_bindir = 1,
    visibility = ["//src/test/shell/bazel:__pkg__"],
)

# Following targets build java_tools.zip - platform independent part of java_tools
minimum_java_runtime_filegroup(
    name = "minimum_java_runtime_tools",
    srcs = [
        "//src/java_tools/junitrunner/java/com/google/testing/coverage:JacocoCoverage_jarjar_deploy.jar",
        "//src/java_tools/junitrunner/java/com/google/testing/junit/runner:Runner_deploy.jar",
    ],
    visibility = ["//visibility:private"],
)

minimum_java_compilation_runtime_filegroup(
    name = "minimum_java_compilation_runtime_tools",
    srcs = [
        "//src/java_tools/buildjar:JavaBuilder_deploy.jar",
        "//src/java_tools/buildjar:VanillaJavaBuilder_deploy.jar",
        "//src/java_tools/buildjar/java/com/google/devtools/build/buildjar/genclass:GenClass_deploy.jar",
        "//src/java_tools/buildjar/java/com/google/devtools/build/java/turbine:turbine_direct_binary_deploy.jar",
        "//src/java_tools/import_deps_checker/java/com/google/devtools/build/importdeps:ImportDepsChecker_deploy.jar",
    ],
    visibility = ["//visibility:private"],
)

release_archive(
    name = "jars_java_tools_zip",
    srcs = [
        ":minimum_java_compilation_runtime_tools",
        ":minimum_java_runtime_tools",
    ],
    package_dir = "java_tools",
    visibility = ["//visibility:private"],
)

release_archive(
    name = "java_tools_zip",
    src_map = {
        "//tools/jdk:BUILD.java_tools": "BUILD",
    },
    visibility = ["//src/test/shell/bazel:__pkg__"],
    deps = [
        ":jars_java_tools_zip",
        "//src/tools/one_version:one_version_transitive_zip",
        "//src/tools/singlejar:singlejar_transitive_zip",
        "//third_party/ijar:ijar_transitive_srcs_zip",
        "//third_party/java/jacoco:jacoco_jars_zip",
        "//third_party/java/proguard:proguard_zip",
        "//tools/jdk:proguard_allowlister_zip",
    ],
)

release_archive(
    name = "turbine_direct_graal_zip",
    srcs = ["//src/java_tools/buildjar/java/com/google/devtools/build/java/turbine:turbine_direct_graal"],
    package_dir = "java_tools",
    visibility = ["//visibility:private"],
)

# Following target builds java_tools_prebuilt.zip part of java_tools
release_archive(
    name = "java_tools_prebuilt_zip",
    src_map = {
        "//tools/jdk:java_tools_prebuilt_build_file": "BUILD",
    },
    visibility = ["//src/test/shell/bazel:__pkg__"],
    deps = [
        "//src/tools/one_version:one_version_deploy_zip",
        "//src/tools/singlejar:singlejar_deploy_zip",
        "//third_party/ijar:ijar_deploy_zip",
        "//tools/jdk:proguard_allowlister_deploy_zip",
    ] + select({
        "//src/conditions:darwin_x86_64": [],
        "//conditions:default": [":turbine_direct_graal_zip"],
    }),
)

# Following targets used by the java_tools_binaries Buildkite pipeline to upload
# the java_tools_*.zip to either tmp/sources or tmp/build directories in GCS.
sh_binary(
    name = "upload_java_tools_dist",
    srcs = ["upload_java_tools.sh"],
    args = [
        "--java_tools_zip",
        "src/java_tools_dist.zip",
        "--gcs_java_tools_dir",
        "tmp/sources",
    ],
    data = [":java_tools_dist"],
    deps = ["@bazel_tools//tools/bash/runfiles"],
)

sh_binary(
    name = "upload_java_tools",
    srcs = ["upload_java_tools.sh"],
    args = [
        "--java_tools_zip",
        "src/java_tools.zip",
        "--gcs_java_tools_dir",
        "tmp/build",
    ],
    data = [":java_tools_zip"],
    deps = ["@bazel_tools//tools/bash/runfiles"],
)

sh_binary(
    name = "upload_java_tools_prebuilt",
    srcs = ["upload_java_tools.sh"],
    args = [
        "--java_tools_zip",
        "src/java_tools_prebuilt.zip",
        "--gcs_java_tools_dir",
        "tmp/build",
        "--platform",
    ] + select({
        "//src/conditions:darwin_x86_64": ["darwin_x86_64"],
        "//src/conditions:darwin_arm64": ["darwin_arm64"],
        "//src/conditions:windows": ["windows"],
        "//src/conditions:linux_aarch64": ["linux_aarch64"],
        "//src/conditions:linux_x86_64": ["linux"],
        "//conditions:default": ["unknown"],
    }),
    data = [":java_tools_prebuilt_zip"],
    deps = ["@bazel_tools//tools/bash/runfiles"],
)

JDK_VERSIONS = [
    "11",
    "17",
    "21",
    "25",
]

filegroup(
    name = "test_repos",
    srcs = [
        "@bazel_pip_dev_deps//bazel_runfiles",  # Fetching the hermetic Python toolchain.
        "@bazel_skylib//:WORKSPACE",
        "@com_google_protobuf//:LICENSE",
        "@remote_coverage_tools//:all_lcov_merger_lib",
        "@remote_java_tools//:GenClass",
        "@remote_java_tools_darwin_arm64//:prebuilt_singlejar",
        "@remote_java_tools_darwin_x86_64//:prebuilt_singlejar",
        "@remote_java_tools_linux//:prebuilt_singlejar",
        "@remote_java_tools_linux_aarch64//:prebuilt_singlejar",
        "@remote_java_tools_windows//:prebuilt_singlejar",
        "@rules_cc//:LICENSE",
        "@rules_java//:WORKSPACE",
        "@rules_license//:WORKSPACE",
        "@rules_pkg//:WORKSPACE",
        "@rules_python//:LICENSE",
        "@rules_shell//shell:rules_bzl",
        "@rules_testing//:LICENSE",
    ] + select({
        "//src/conditions:linux_x86_64": ["@remotejdk%s_linux//:BUILD.bazel" % v for v in JDK_VERSIONS],
        "//src/conditions:darwin_x86_64": ["@remotejdk%s_macos//:BUILD.bazel" % v for v in JDK_VERSIONS],
        "//src/conditions:darwin_arm64": ["@remotejdk%s_macos_aarch64//:BUILD.bazel" % v for v in JDK_VERSIONS],
        "//src/conditions:windows_x86_64": ["@remotejdk%s_win//:BUILD.bazel" % v for v in JDK_VERSIONS],
        "//conditions:default": [],
    }) + select({
        # rules_python's default hermetic Python toolchain.
        "//src/conditions:linux_x86_64": ["@python_3_14_x86_64-unknown-linux-gnu//:BUILD.bazel"],
        "//src/conditions:darwin_x86_64": ["@python_3_14_x86_64-apple-darwin//:BUILD.bazel"],
        "//src/conditions:darwin_arm64": ["@python_3_14_aarch64-apple-darwin//:BUILD.bazel"],
        "//src/conditions:windows_x86_64": ["@python_3_14_x86_64-pc-windows-msvc//:BUILD.bazel"],
        "//conditions:default": [],
    }) + [
        "@bazel_tools_repo_cache//:files",
    ],
)

java_binary(
    name = "CheckSunJnuEncoding",
    srcs = ["CheckSunJnuEncoding.java"],
    env = {"LC_CTYPE": "C.UTF-8"},
    main_class = "CheckSunJnuEncoding",
)
