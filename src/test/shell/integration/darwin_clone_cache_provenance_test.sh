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

set -euo pipefail

CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CURRENT_DIR}/../integration_test_setup.sh" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

function create_provenance_target() {
  local package="$1"
  mkdir "${package}"
  cat >"${package}/BUILD" <<'EOF'
genrule(
    name = "input_provenance",
    srcs = ["input.txt"],
    outs = ["provenance.txt"],
    cmd = "if test -L $(location :input.txt); then echo symlink > $@; else echo clone > $@; fi",
)
EOF
  echo input >"${package}/input.txt"
}

function test_toggle_invalidates_action_cache_in_same_server() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  create_provenance_target toggle
  local server_pid="$(bazel info server_pid)"
  local args=(--genrule_strategy=darwin-sandbox
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-toggle-sandboxes")

  bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_inputs \
    //toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Symlink build failed"
  assert_equals "symlink" "$(cat bazel-bin/toggle/provenance.txt)"
  assert_equals "${server_pid}" "$(bazel info server_pid)"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_inputs \
    //toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Clone build failed"
  assert_equals "clone" "$(cat bazel-bin/toggle/provenance.txt)"
  assert_equals "${server_pid}" "$(bazel info server_pid)"

  bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_inputs \
    //toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Restored symlink build failed"
  assert_equals "symlink" "$(cat bazel-bin/toggle/provenance.txt)"
  assert_equals "${server_pid}" "$(bazel info server_pid)"
}

function test_private_worker_flag_preserves_unmarked_action_cache() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  create_provenance_target private_toggle
  local server_pid="$(bazel info server_pid)"
  local args=(--genrule_strategy=darwin-sandbox
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-private-toggle-sandboxes")

  bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_private_workers \
    //private_toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Baseline build failed"
  assert_equals "symlink" "$(cat bazel-bin/private_toggle/provenance.txt)"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //private_toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Private-worker build failed"
  assert_contains "1 process: 1 internal" "${TEST_log}"
  assert_equals "symlink" "$(cat bazel-bin/private_toggle/provenance.txt)"
  assert_equals "${server_pid}" "$(bazel info server_pid)"

  bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_private_workers \
    //private_toggle:input_provenance >"${TEST_log}" 2>&1 || fail "Restored build failed"
  assert_contains "1 process: 1 internal" "${TEST_log}"
  assert_equals "symlink" "$(cat bazel-bin/private_toggle/provenance.txt)"
  assert_equals "${server_pid}" "$(bazel info server_pid)"
}

function test_disk_cache_does_not_replay_symlink_output() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  create_provenance_target disk_clone
  local cache="${TEST_TMPDIR}/darwin-clone-disk-cache"
  local args=(--disk_cache="${cache}" --genrule_strategy=darwin-sandbox
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-disk-sandboxes")

  bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_inputs \
    //disk_clone:input_provenance >"${TEST_log}" 2>&1 || fail "Symlink build failed"
  assert_equals "symlink" "$(cat bazel-bin/disk_clone/provenance.txt)"
  [[ -d "${cache}/ac" && -n "$(find "${cache}/ac" -type f -print -quit)" ]] \
    || fail "Disk cache did not store an action result"

  bazel clean >"${TEST_log}" 2>&1 || fail "Bazel clean failed"
  [[ -n "$(find "${cache}/ac" -type f -print -quit)" ]] \
    || fail "Bazel clean removed the disk cache"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_inputs \
    //disk_clone:input_provenance >"${TEST_log}" 2>&1 || fail "Clone build failed"
  assert_equals "clone" "$(cat bazel-bin/disk_clone/provenance.txt)"
}

run_suite "Darwin clone-input action-cache provenance"
