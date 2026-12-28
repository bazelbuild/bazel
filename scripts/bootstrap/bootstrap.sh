#!/usr/bin/env bash

# Copyright 2015 The Bazel Authors. All rights reserved.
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

# Use bazel to bootstrap various tools
# Configuration:
#   BAZEL: path to the bazel binary
#   EMBED_LABEL: the label to embed in tools using --embed_label (optional)
#   BAZELRC: the rc file to use

: ${BAZELRC:="/dev/null"}
: ${EMBED_LABEL:=""}
: ${SOURCE_DATE_EPOCH:=""}

EMBED_LABEL_ARG=()
if [ -n "${EMBED_LABEL}" ]; then
    EMBED_LABEL_ARG=(--stamp --embed_label "${EMBED_LABEL}")
fi

: ${JAVA_VERSION:="25"}

_BOOTSTRAP_CARGO="${CARGO:-}"
if [ -n "${_BOOTSTRAP_CARGO}" ]; then
  _BOOTSTRAP_CARGO="$(command -v "${_BOOTSTRAP_CARGO}" || printf '%s' "${_BOOTSTRAP_CARGO}")"
fi
if [ -z "${_BOOTSTRAP_CARGO}" ] && [ -n "${RUSTC:-}" ]; then
  _rustc_dir="$(dirname "${RUSTC}")"
  for _cand in "${_rustc_dir}/cargo" "${_rustc_dir}/cargo.exe"; do
    if [ -x "${_cand}" ]; then
      _BOOTSTRAP_CARGO="${_cand}"
      break
    fi
  done
fi
if [ -z "${_BOOTSTRAP_CARGO}" ]; then
  _BOOTSTRAP_CARGO="$(command -v cargo || true)"
fi

_BOOTSTRAP_CARGO_ARGS=()
_WINDOWS_BOOTSTRAP_ARGS=""
case "$(uname -s | tr '[:upper:]' '[:lower:]')" in
  msys*|mingw*|cygwin*)
    if [ -n "${_BOOTSTRAP_CARGO}" ]; then
      _BOOTSTRAP_CARGO="$(cygpath -m "${_BOOTSTRAP_CARGO}")"
    fi
    _WINDOWS_BOOTSTRAP_ARGS="--extra_execution_platforms=//:windows_host_platform \
      --extra_toolchains=@local_config_cc_toolchains//:all \
      --experimental_override_name_platform_in_output_dir=//:windows_host_platform=w"
    ;;
esac
if [ -n "${_BOOTSTRAP_CARGO}" ]; then
  _BOOTSTRAP_CARGO_ARGS=("--repo_env=RULES_RS_HOST_CARGO=${_BOOTSTRAP_CARGO}")
fi

# rustc links Rust shared libraries and binaries with -nodefaultlibs on most
# targets, which also drops the host C compiler's runtime library (libgcc or
# compiler-rt) that the C dependencies built by the host toolchain may need,
# e.g. the outline atomics helpers GCC calls by default on aarch64 Linux.
# Those objects are pulled from the copies of the archives that rules_rust
# places after Rust's own compiler_builtins, so such a symbol is left undefined
# in librust_ffi.so and the server fails to start. -Cdefault-linker-libraries
# lets the compiler driver add its default libraries after them.
# TODO: remove `--repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0` once all dependencies are
#  mirrored. See https://github.com/bazelbuild/bazel/pull/19549 for more context.
_BAZEL_ARGS="--spawn_strategy=standalone \
      --nojava_header_compilation \
      --strategy=Javac=worker --worker_quit_after_build \
      --experimental_java_classpath=off \
      --compilation_mode=opt \
      --repository_cache=derived/repository_cache \
      --repo_contents_cache= \
      --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
      ${_WINDOWS_BOOTSTRAP_ARGS} \
      --extra_toolchains=//scripts/bootstrap:all \
      --extra_toolchains=@local_config_rust//:all \
      --@rules_rust//rust/settings:use_hermetic_macos_sdkroot=false \
      --@rules_rust//rust/settings:extra_rustc_flag=-Cdefault-linker-libraries \
      --experimental_override_name_platform_in_output_dir=//:default_host_platform=d \
      --extra_toolchains=@rules_python//python/runtime_env_toolchains:all \
      --enable_bzlmod \
      --check_direct_dependencies=error \
      --lockfile_mode=update \
      --deleted_packages=third_party/remoteapis \
      --override_repository=$(cat derived/maven/MAVEN_CANONICAL_REPO_NAME)=derived/maven \
      --java_runtime_version=local_jdk \
      --java_language_version=${JAVA_VERSION} \
      --tool_java_runtime_version=local_jdk \
      --tool_java_language_version=${JAVA_VERSION} \
      --javacopt=-proc:full \
      --host_javacopt=-proc:full \
      --define=protobuf_allow_msvc=true \
      --define=grpc_no_ares=true \
      --@com_google_protobuf//rust:rust_proto_library_kernel=upb \
      ${DIST_BOOTSTRAP_ARGS:-} \
      ${EXTRA_BAZEL_ARGS:-}"

cp scripts/bootstrap/BUILD.bootstrap scripts/bootstrap/BUILD

if [ -z "${BAZEL-}" ]; then
  function _run_bootstrapping_bazel() {
    local command=$1
    shift
    run_bazel_jar $command \
        ${_BAZEL_ARGS} ${_BOOTSTRAP_CARGO_ARGS[@]+"${_BOOTSTRAP_CARGO_ARGS[@]}"} \
        --verbose_failures \
        --javacopt="-g" "${@}"
  }
else
  function _run_bootstrapping_bazel() {
    local command=$1
    shift
    ${BAZEL} --bazelrc=${BAZELRC} ${BAZEL_DIR_STARTUP_OPTIONS} $command \
        ${_BAZEL_ARGS} ${_BOOTSTRAP_CARGO_ARGS[@]+"${_BOOTSTRAP_CARGO_ARGS[@]}"} \
        --verbose_failures \
        --javacopt="-g" "${@}"
  }
fi

function bazel_build() {
  _run_bootstrapping_bazel build "${EMBED_LABEL_ARG[@]}" "$@"
}

function get_bazel_bin_path() {
  _run_bootstrapping_bazel info "bazel-bin" || echo "bazel-bin"
}
