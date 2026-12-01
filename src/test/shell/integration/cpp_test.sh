#!/usr/bin/env bash
#
# Copyright 2016 The Bazel Authors. All rights reserved.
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

# --- begin runfiles.bash initialization ---
# Copy-pasted from Bazel's Bash runfiles library (tools/bash/runfiles/runfiles.bash).
set -euo pipefail
if [[ ! -d "${RUNFILES_DIR:-/dev/null}" && ! -f "${RUNFILES_MANIFEST_FILE:-/dev/null}" ]]; then
  if [[ -f "$0.runfiles_manifest" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles_manifest"
  elif [[ -f "$0.runfiles/MANIFEST" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles/MANIFEST"
  elif [[ -f "$0.runfiles/bazel_tools/tools/bash/runfiles/runfiles.bash" ]]; then
    export RUNFILES_DIR="$0.runfiles"
  fi
fi
if [[ -f "${RUNFILES_DIR:-/dev/null}/bazel_tools/tools/bash/runfiles/runfiles.bash" ]]; then
  source "${RUNFILES_DIR}/bazel_tools/tools/bash/runfiles/runfiles.bash"
elif [[ -f "${RUNFILES_MANIFEST_FILE:-/dev/null}" ]]; then
  source "$(grep -m1 "^bazel_tools/tools/bash/runfiles/runfiles.bash " \
            "$RUNFILES_MANIFEST_FILE" | cut -d ' ' -f 2-)"
else
  echo >&2 "ERROR: cannot find @bazel_tools//tools/bash/runfiles:runfiles.bash"
  exit 1
fi
# --- end runfiles.bash initialization ---

source "$(rlocation "io_bazel/src/test/shell/integration_test_setup.sh")" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

if ! type try_with_timeout >&/dev/null; then
  # Bazel's testenv.sh defines try_with_timeout but the Google-internal version
  # uses a different testenv.sh.
  function try_with_timeout() { $* ; }
fi

#### TESTS #############################################################

function test_no_rebuild_on_irrelevant_header_change() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_binary(name="a", srcs=["a.cc"], deps=["b"])
cc_library(name="b", srcs=["b1.h", "b2.h"])
EOF

  cat > $pkg/a.cc <<EOF
#include "$pkg/b1.h"

int main(void) {
  return B_RETURN_VALUE;
}
EOF

  cat > $pkg/b1.h <<EOF
#define B_RETURN_VALUE 31
EOF

  cat > $pkg/b2.h <<EOF
=== BANANA ===
EOF

  bazel build //$pkg:a || fail "build failed"
  echo "CHERRY" > $pkg/b2.h
  bazel build //$pkg:a >& $TEST_log || fail "build failed"
  expect_not_log "Compiling $pkg/a.cc"
}

function test_new_header_is_required() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_binary(name="a", srcs=["a.cc"], deps=[":b"])
cc_library(name="b", srcs=["b1.h", "b2.h"])
EOF

  cat > $pkg/a.cc << EOF
#include "$pkg/b1.h"

int main(void) {
    return B1;
}
EOF

  cat > $pkg/b1.h <<EOF
#define B1 3
EOF

  cat > $pkg/b2.h <<EOF
#define B2 4
EOF

  bazel build //$pkg:a || fail "build failed"
  cat > $pkg/a.cc << EOF
#include "$pkg/b1.h"
#include "$pkg/b2.h"

int main(void) {
    return B1 + B2;
}
EOF

  bazel build //$pkg:a || fail "build failed"
}

function test_no_recompile_on_shutdown() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_binary(name="a", srcs=["a.cc"], deps=["b"])
cc_library(name="b", includes=["."], hdrs=["b.h"])
EOF

  cat > $pkg/a.cc <<EOF
#include "b.h"

int main(void) {
  return B_RETURN_VALUE;
}
EOF

  cat > $pkg/b.h <<EOF
#define B_RETURN_VALUE 31
EOF

  bazel build -s //$pkg:a >& $TEST_log || fail "build failed"
  expect_log "Compiling $pkg/a.cc"
  try_with_timeout bazel shutdown || fail "shutdown failed"
  bazel build -s //$pkg:a >& $TEST_log || fail "build failed"
  expect_not_log "Compiling $pkg/a.cc"
}

function write_header_info_only_rule() {
  local -r pkg=$1
  cat > "$pkg/defs.bzl" <<'EOF'
load("//third_party/bazel_rules/rules_cc/cc/common:cc_common.bzl", "cc_common")
load("//third_party/bazel_rules/rules_cc/cc/common:cc_info.bzl", "CcInfo")

def _header_info_only_impl(ctx):
    if ctx.attr.generated:
        hdr = ctx.actions.declare_file(ctx.attr.hdr_name)
        ctx.actions.write(output = hdr, content = ctx.attr.content)
    else:
        hdr = ctx.file.src
    cc_ctx = cc_common.create_compilation_context(
        direct_textual_headers = [hdr],
    )
    return [
        DefaultInfo(files = depset([hdr])),
        CcInfo(compilation_context = cc_ctx),
    ]

header_info_only = rule(
    implementation = _header_info_only_impl,
    attrs = {
        "generated": attr.bool(default = False),
        "hdr_name": attr.string(default = ""),
        "content": attr.string(default = ""),
        "src": attr.label(allow_single_file = True),
    },
)
EOF
}

# Verifies that a derived header present in HeaderInfo is built before include
# scanning runs, even when it was not also passed to headers
# (getDeclaredIncludeSrcs()).
#
# When HeaderInfo and getDeclaredIncludeSrcs() are out of sync, the derived
# header is missing from CppCompileAction#getSchedulingDependencies(), so
# Skyframe does not execute its generating action before discoverInputs() runs
# include scanning on it.
function test_header_info_out_of_sync_derived_header_not_built_before_include_scanning() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  write_header_info_only_rule "$pkg"
  cat > "$pkg/BUILD" <<'EOF'
load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "header_info_only")

header_info_only(
    name = "hdr_lib",
    generated = True,
    hdr_name = "gen.h",
    content = "#define VALUE 42\n",
)

cc_library(
    name = "consumer",
    srcs = ["consumer.cc"],
    deps = [":hdr_lib"],
)
EOF
  cat > "$pkg/consumer.cc" <<EOF
#include "$pkg/gen.h"
int f() { return VALUE; }
EOF

  bazel build \
    --strategy=GrepIncludes=local \
    --experimental_unsupported_and_brittle_include_scanning \
    --features=cc_include_scanning \
    --nocc_dotd_files \
    "//$pkg:consumer" >& "$TEST_log" || fail "build failed"
}

# Verifies that a derived header present in HeaderInfo can be reloaded from the
# action cache after a server restart, even when it was not also passed to
# headers (getDeclaredIncludeSrcs()).
#
# When HeaderInfo and getDeclaredIncludeSrcs() are out of sync, the derived
# header is missing from CppCompileAction#getAllowedDerivedInputs(), so
# ActionCacheChecker#getCachedInputs() drops it on reload and causes a spurious
# action cache miss.
function test_header_info_out_of_sync_derived_header_missing_from_allowed_derived_inputs() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  write_header_info_only_rule "$pkg"
  cat > "$pkg/BUILD" <<'EOF'
load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "header_info_only")

header_info_only(
    name = "hdr_lib",
    generated = True,
    hdr_name = "gen.h",
    content = "#define VALUE 42\n",
)

cc_library(
    name = "consumer",
    srcs = ["consumer.cc"],
    deps = [":hdr_lib"],
)
EOF
  cat > "$pkg/consumer.cc" <<EOF
#include "$pkg/gen.h"
int f() { return VALUE; }
EOF

  # Pre-build the generated header so build 1 bypasses the missing scheduling
  # dependency and populates the action cache with gen.h as a discovered input.
  bazel build \
    --experimental_unsupported_and_brittle_include_scanning \
    --features=cc_include_scanning \
    --nocc_dotd_files \
    "//$pkg:hdr_lib" >& "$TEST_log" || fail "pre-build of hdr_lib failed"
  bazel build \
    --experimental_unsupported_and_brittle_include_scanning \
    --features=cc_include_scanning \
    --nocc_dotd_files \
    "//$pkg:consumer" >& "$TEST_log" || fail "initial build of consumer failed"

  try_with_timeout bazel shutdown || fail "shutdown failed"

  bazel build \
    --experimental_unsupported_and_brittle_include_scanning \
    --features=cc_include_scanning \
    --nocc_dotd_files \
    --check_up_to_date \
    "//$pkg:consumer" >& "$TEST_log" || fail "expected action cache hit after shutdown"
}

# Verifies that a header present in HeaderInfo is staged as a compiler input
# when include scanning is disabled, even when it was not also passed to headers
# (getDeclaredIncludeSrcs()).
#
# When HeaderInfo and getDeclaredIncludeSrcs() are out of sync, disabling
# include scanning causes CppCompileAction to supply headers only from
# getDeclaredIncludeSrcs(), omitting the header from the sandboxed compile
# action.
function test_header_info_out_of_sync_without_include_scanning_omits_header() {
  if is_windows; then
    return 0
  fi
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  write_header_info_only_rule "$pkg"
  cat > "$pkg/BUILD" <<'EOF'
load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "header_info_only")

header_info_only(
    name = "hdr_lib",
    src = "hdr.h",
)

cc_library(
    name = "consumer",
    srcs = ["consumer.cc"],
    deps = [":hdr_lib"],
)
EOF
  cat > "$pkg/hdr.h" <<'EOF'
#define VALUE 42
EOF
  cat > "$pkg/consumer.cc" <<EOF
#include "$pkg/hdr.h"
int f() { return VALUE; }
EOF

  bazel build \
    --strategy=CppCompile=sandboxed \
    --noexperimental_unsupported_and_brittle_include_scanning \
    --nocc_include_scanning \
    --features=-cc_include_scanning \
    --nocc_dotd_files \
    "//$pkg:consumer" >& "$TEST_log" || fail "build failed"
}

# Verifies that a header present in HeaderInfo passes post-compile .d inclusion
# validation, even when it was not also passed to headers
# (getDeclaredIncludeSrcs()).
#
# When HeaderInfo and getDeclaredIncludeSrcs() are out of sync, include scanning
# supplies the header to the compiler via HeaderInfo, but
# CppCompileAction#validateInclusions() checks against getDeclaredIncludeSrcs()
# and rejects it as an undeclared inclusion.
function test_header_info_out_of_sync_dotd_validation_rejects_header() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  write_header_info_only_rule "$pkg"
  cat > "$pkg/BUILD" <<'EOF'
load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "header_info_only")

header_info_only(
    name = "hdr_lib",
    src = "hdr.h",
)

cc_library(
    name = "consumer",
    srcs = ["consumer.cc"],
    deps = [":hdr_lib"],
)
EOF
  cat > "$pkg/hdr.h" <<'EOF'
#define VALUE 42
EOF
  cat > "$pkg/consumer.cc" <<EOF
#include "$pkg/hdr.h"
int f() { return VALUE; }
EOF

  bazel build \
    --experimental_unsupported_and_brittle_include_scanning \
    --features=cc_include_scanning \
    --cc_dotd_files \
    "//$pkg:consumer" >& "$TEST_log" || fail "build failed"
}

run_suite "Tests for Bazel's C++ rules"
