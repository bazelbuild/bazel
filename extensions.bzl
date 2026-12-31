# Copyright 2023 The Bazel Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Module extensions for loading dependencies we need to build Bazel.

"""

load("@rules_graalvm//graalvm:repositories.bzl", "graalvm_repository")
load("//:distdir.bzl", "repo_cache_tar")
load("//:repositories.bzl", "DIST_ARCHIVE_ARTIFACTS", "DIST_ARCHIVE_REPOS", "embedded_jdk_repositories")
load("//src/tools/bzlmod:utils.bzl", "parse_bazel_module_repos")
load("//tools/distributions/debian:deps.bzl", "debian_deps")

# Rust crates and helper binaries cached for offline bootstrap. Kept here
# rather than in `repositories.bzl` because `bazel_build_deps` is reproducible,
# whereas `repositories.bzl` also defines the non-reproducible
# `async_profiler_repos` extension recorded in `MODULE.bazel.lock`.
_RUST_BOOTSTRAP_ARTIFACTS = {
    # Prebuilt `toml2json` binaries executed by `@rules_rs`'s `crate` extension
    # and crate repository rules to parse `Cargo.toml` files into JSON.
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_darwin_amd64": "sha256-Yy2klzMdeqXy3Ta3w8QzljniA7uvpW23fwu0bPRgiaY=",
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_darwin_arm64": "sha256-E+AAuxD2b9PrfnLB+7OCpyhZ/vuadbmRc3KLATa9ky8=",
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_linux_amd64": "sha256-h5IbNs6zQ68VL8mIvlnuxJrJhl8uSZpIFSvtA+Zvgig=",
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_linux_arm64": "sha256-snHgQ+WIFDU6Pyift854GY10LnMBSTJdBiLXHz2FlbU=",
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_windows_amd64.exe": "sha256-P7A3Ryx+wkhbHJZSU0BIQb+jLVcUibdt+7wcetaEiIQ=",
    "https://github.com/hermeticbuild/toml2json/releases/download/v0.0.26/toml2json_windows_arm64.exe": "sha256-+CX3tq6hgbsFDUES0yNOxO8N5F+tyeb5nArcsI25z2Q=",
    # Crates.io archives required by `@com_google_protobuf//rust:protobuf` and
    # `rust_upb_proto_library`. Must be kept in sync with
    # `rust/bazel/Cargo.lock` in `third_party/protobuf.patch`.
    "https://static.crates.io/crates/linkme/linkme-0.3.40.crate": "sha256-oyQYwOBp7hM0Q3T4TCu4MRdcYNbE0EQaYah5fO2cI4c=",
    "https://static.crates.io/crates/linkme-impl/linkme-impl-0.3.40.crate": "sha256-cno15ar8F8CF/8J1FDugOXL8VnjQc2MBz4u0d+azXS4=",
    "https://static.crates.io/crates/paste/paste-1.0.15.crate": "sha256-V8DXt0tWO0nTja4AoMN9TW3ptDI4KyiS8FdN3K5z/Qo=",
    "https://static.crates.io/crates/proc-macro2/proc-macro2-1.0.107.crate": "sha256-mF5+ybt0XmzmU1tUTYTWzW962L1xHDmJOK6YO5GnZtk=",
    "https://static.crates.io/crates/quote/quote-1.0.47.crate": "sha256-H79NsUKkc6jYDCa78YRU7UWL+NJsghnDMdrs/b0HkAE=",
    "https://static.crates.io/crates/syn/syn-2.0.119.crate": "sha256-hygxtkLRoHmZqWKjUe01uVXqLPyPOGIJHiokCoTxcpc=",
    "https://static.crates.io/crates/syn/syn-3.0.10.crate": "sha256-SunMvqOnsLCUQwNkkMjzSosbdg/TReXA2uCqxxj66nk=",
    "https://static.crates.io/crates/unicode-ident/unicode-ident-1.0.27.crate": "sha256-osdU1sM3laHDJHJ0KOWn3ttbBhlfmJC9vLp2DT4kZWM=",
    # Crates.io archives required by `@crates` targets linked into Bazel.
    "https://static.crates.io/crates/itoa/itoa-1.0.18.crate": "sha256-j0KmDL35qX9dIwXwiofcTgkwjRJ20oyGnGhNd3doVoI=",
    "https://static.crates.io/crates/libc/libc-0.2.186.crate": "sha256-aKuRAX/hbGIkhoQOTIPJo3r+/5eL0jm1KT1h7OWH3mY=",
    "https://static.crates.io/crates/memchr/memchr-2.8.3.crate": "sha256-z4uvHFXmL/ys56nwb0vZzT8MS+sCLTs2cla5G4dRPZg=",
    "https://static.crates.io/crates/serde/serde-1.0.228.crate": "sha256-mo6U6n83i9Msu9NxmKSpFDYYDFu0ckEeSLXsLiEkrp4=",
    "https://static.crates.io/crates/serde_core/serde_core-1.0.228.crate": "sha256-QdOFx9TKWOWfxzKvJcOYO2eshSwaJQAK/hF13kWLZ60=",
    "https://static.crates.io/crates/serde_derive/serde_derive-1.0.228.crate": "sha256-1UDyINMYcXPaIg+IWrZmCDZ7ZXTpJQEak1Pkut2pHXk=",
    "https://static.crates.io/crates/serde_json/serde_json-1.0.149.crate": "sha256-g/wDlHPFWVrOhg2MT6+iIP9HSz/Gv9tCkzJ/GjfpTYY=",
    "https://static.crates.io/crates/zmij/zmij-1.0.21.crate": "sha256-uISO5n7Miu268+QSIhev+JJjkjG+/GobWNKf/0wsq6o=",
}

### Dependencies for building Bazel
def _bazel_build_deps(ctx):
    ctx.path(Label("//:MODULE.bazel"))  # Make sure the `bootstrap_repo_cache` repo is updated when MODULE.bazel changes.
    embedded_jdk_repositories()
    debian_deps()
    repo_cache_tar(
        name = "bootstrap_repo_cache",
        repos = DIST_ARCHIVE_REPOS,
        artifacts = DIST_ARCHIVE_ARTIFACTS | _RUST_BOOTSTRAP_ARTIFACTS,
        dirname = "derived/repository_cache",
        lockfiles = [
            "//:MODULE.bazel.lock",
            "//src/test/tools/bzlmod:MODULE.bazel.lock",
        ],
        reproducible = True,
    )
    BAZEL_TOOLS_DEPS_REPOS = parse_bazel_module_repos(ctx, ctx.path(Label("//src/test/tools/bzlmod:MODULE.bazel.lock")))
    repo_cache_tar(
        name = "bazel_tools_repo_cache",
        repos = BAZEL_TOOLS_DEPS_REPOS,
        lockfiles = ["//src/test/tools/bzlmod:MODULE.bazel.lock"],
        # Integration tests rely on this repo's fetch populating the repository cache, which
        # wouldn't happen if it were served from a cache.
        reproducible = False,
    )
    graalvm_repository(
        name = "graalvm_ce",
        distribution = "ce",
        java_version = "25",
        version = "25.0.3",
    )
    graalvm_repository(
        name = "graalvm_oracle",
        distribution = "oracle",
        java_version = "25",
        version = "25.0.3",
    )
    return ctx.extension_metadata(reproducible = True)

bazel_build_deps = module_extension(implementation = _bazel_build_deps)
