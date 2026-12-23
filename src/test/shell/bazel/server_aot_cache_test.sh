#!/usr/bin/env bash
#
# Copyright 2026 The Bazel Authors. All rights reserved.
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
#
# Tests that a Bazel binary with an AOT cache (//src:server_aot_cache) starts
# its server with it. The cache comes from a server that does next to nothing,
# as this is about whether the JVM accepts it and not about speed.

# --- begin runfiles.bash initialization ---
set -euo pipefail
if [[ ! -d "${RUNFILES_DIR:-/dev/null}" && ! -f "${RUNFILES_MANIFEST_FILE:-/dev/null}" ]]; then
  if [[ -f "$0.runfiles_manifest" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles_manifest"
  elif [[ -f "$0.runfiles/MANIFEST" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles/MANIFEST"
  elif [[ -f "$TEST_SRCDIR/bazel_tools/tools/bash/runfiles/runfiles.bash" ]]; then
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

export BAZEL_SUFFIX="_jdk_minimal"
source "$(rlocation "io_bazel/src/test/shell/integration_test_setup.sh")" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

AOT_BAZEL="${TEST_TMPDIR}/aot/bazel"

# Runs a Bazel binary with an install base and output base of its own.
function run_bazel() {
  local -r binary="$1"
  shift
  "$binary" --ignore_all_rc_files \
    --output_user_root="${TEST_TMPDIR}/aot/$(basename "$binary")_root" "$@"
}

# Puts the cache of a training run into a copy of Bazel. This is the same as
# building it with --//src:server_aot_cache, without building Bazel twice.
function set_up() {
  if [[ -e "$AOT_BAZEL" ]]; then
    return
  fi
  mkdir -p "${TEST_TMPDIR}/aot"
  local -r plain="${TEST_TMPDIR}/aot/plain"
  local -r cache="${TEST_TMPDIR}/aot/server.aot"
  cp "$(rlocation io_bazel/src/bazel_jdk_minimal)" "$plain"
  chmod u+w "$plain"

  local pid
  pid=$(run_bazel "$plain" --host_jvm_args=-XX:AOTCacheOutput="$cache" \
    info server_pid 2> "$TEST_log") || fail "training failed"
  run_bazel "$plain" shutdown &> "$TEST_log" || fail "shutdown failed"
  # The server writes the cache before it exits.
  local i
  for ((i = 0; i < 300; i++)); do
    kill -0 "$pid" 2> /dev/null || break
    sleep 1
  done
  [[ -s "$cache" ]] || fail "the training wrote no cache"

  # The client extracts nothing that comes after install_base_key, so that entry
  # has to stay the last one. Its value depends on all other entries.
  cp "$plain" "${AOT_BAZEL}.tmp"
  (
    cd "${TEST_TMPDIR}/aot"
    md5sum server.aot | cut -d ' ' -f 1 | tr -d '\n' > install_base_key
    zip -q -d bazel.tmp install_base_key
    zip -q bazel.tmp server.aot
    zip -q bazel.tmp install_base_key
  ) || fail "could not add the cache to Bazel"
  mv "${AOT_BAZEL}.tmp" "$AOT_BAZEL"

  # Otherwise the tests that expect an unused cache would pass without one.
  local install_base
  install_base=$(run_bazel "$AOT_BAZEL" info install_base 2> "$TEST_log") \
    || fail "info failed"
  [[ -s "${install_base}/server.aot" ]] || fail "Bazel did not extract the cache"
}

function tear_down() {
  run_bazel "$AOT_BAZEL" shutdown &> /dev/null || true
}

# Starts a server with the given startup options and checks whether its JVM has
# mapped the cache.
function assert_cache() {
  local -r expected="$1"
  shift
  run_bazel "$AOT_BAZEL" shutdown &> "$TEST_log" || fail "shutdown failed"
  local pid
  pid=$(run_bazel "$AOT_BAZEL" "$@" info server_pid 2> "$TEST_log") \
    || fail "the server did not start with: $*"
  local actual=unused
  if grep -q '/server\.aot$' "/proc/${pid}/maps"; then
    actual=used
  fi
  if [[ "$actual" != "$expected" ]]; then
    cat "$(run_bazel "$AOT_BAZEL" "$@" info output_base)/server/jvm.out" \
      >> "$TEST_log"
    fail "the cache is ${actual} instead of ${expected} with: $*"
  fi
}

function test_cache_is_used_after_install() {
  assert_cache used
}

function test_cache_is_used_with_another_gc() {
  assert_cache used --host_jvm_args=-XX:+UseParallelGC
}

function test_cache_is_used_on_cpu_with_fewer_features() {
  case "$(uname -m)" in
    x86_64) assert_cache used --host_jvm_args=-XX:UseAVX=0 ;;
    aarch64) assert_cache used --host_jvm_args=-XX:UseSVE=0 ;;
  esac
}

function test_server_starts_with_conflicting_jvm_options() {
  assert_cache unused --host_jvm_args=-Xshare:off
  assert_cache unused \
    --host_jvm_args=-XX:AOTCacheOutput="${TEST_TMPDIR}/aot/new.aot"
}

function test_server_starts_when_cache_does_not_fit() {
  local install_base
  install_base=$(run_bazel "$AOT_BAZEL" info install_base 2> "$TEST_log") \
    || fail "info failed"
  local -r jar="${install_base}/A-server.jar"
  local -r mtime=$(stat -c %Y "$jar")
  # The client accepts this mtime, but it isn't the one of the training.
  touch -d 2099-01-01T00:00:00Z "$jar"
  assert_cache unused
  touch -d "@${mtime}" "$jar"
}

run_suite "server AOT cache tests"
