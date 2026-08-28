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
load("//:repositories.bzl", "DIST_ARCHIVE_ARTIFACTS", "DIST_ARCHIVE_REPOS", "PROTOBUF_PREBUILT_PROTOC_ARTIFACTS", "embedded_jdk_repositories")
load("//src/tools/bzlmod:utils.bzl", "parse_bazel_module_repos")
load("//tools/distributions/debian:deps.bzl", "debian_deps")

### Dependencies for building Bazel
def _bazel_build_deps(ctx):
    ctx.path(Label("//:MODULE.bazel"))  # Make sure the `bootstrap_repo_cache` repo is updated when MODULE.bazel changes.
    embedded_jdk_repositories()
    debian_deps()
    repo_cache_tar(
        name = "bootstrap_repo_cache",
        repos = DIST_ARCHIVE_REPOS,
        artifacts = DIST_ARCHIVE_ARTIFACTS,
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
        artifacts = PROTOBUF_PREBUILT_PROTOC_ARTIFACTS,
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
