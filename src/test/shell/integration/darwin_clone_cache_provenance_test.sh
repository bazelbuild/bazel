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

function test_clone_inputs_do_not_stash_writable_execroots() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  create_provenance_target no_stash
  local sandbox_base="${TEST_TMPDIR}/darwin-clone-no-stash-sandboxes"
  bazel build --genrule_strategy=darwin-sandbox \
    --sandbox_base="${sandbox_base}" --reuse_sandbox_directories \
    --experimental_inmemory_sandbox_stashes \
    --experimental_darwin_sandbox_clone_inputs \
    //no_stash:input_provenance >"${TEST_log}" 2>&1 \
    || fail "Clone input build failed"
  assert_equals "clone" "$(cat bazel-bin/no_stash/provenance.txt)"
  [[ ! -e "${sandbox_base}/clone_sandbox_stash" ]] \
    || fail "Writable clone-input sandbox was made reusable"
}

function test_declared_absolute_symlink_becomes_private_file() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  mkdir escape_probe
  echo undeclared >escape_probe/secret.txt
  ln -s "$(pwd -P)/escape_probe/secret.txt" escape_probe/input.txt
  cat >escape_probe/BUILD <<'EOF'
genrule(
    name = "read_input",
    srcs = ["input.txt"],
    outs = ["read.txt"],
    cmd = "cat $(location :input.txt) >/dev/null && if test -L $(location :input.txt); then echo symlink > $@; else echo clone > $@; fi",
)
EOF

  bazel build --genrule_strategy=darwin-sandbox \
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-escape-sandboxes" \
    --experimental_darwin_sandbox_clone_inputs \
    //escape_probe:read_input >"${TEST_log}" 2>&1 \
    || fail "Cloned sandbox could not materialize a declared symlink input"
  [[ -L escape_probe/input.txt ]] || fail "Fixture was not a host symlink"
  assert_equals "clone" "$(cat bazel-bin/escape_probe/read.txt)"
}

function test_cached_executable_policy_confines_cache_and_host_reads() {
  if ! is_darwin; then
    echo "Skipping test: Darwin sandbox is only supported on macOS" >&2
    return 0
  fi

  mkdir cache_policy
  echo undeclared >cache_policy/secret.txt
  cat >cache_policy/tool.sh <<'EOF'
#!/bin/sh
set -eu
case "$0" in
  */darwin-clone-executable-cache/*) ;;
  *) echo "Expected a verified cache leaf: $0" >&2; exit 1 ;;
esac
cat "$0" >/dev/null
cache_root="$(dirname "$0")"
if ls "$cache_root" >/dev/null 2>&1; then
  echo "Cache namespace can be enumerated" >&2
  exit 1
fi
if touch "$cache_root/forbidden" >/dev/null 2>&1; then
  echo "Cache namespace is writable" >&2
  exit 1
fi
if cat "$2" >/dev/null 2>&1; then
  echo "Undeclared host workspace file is readable" >&2
  exit 1
fi
printf 'confined\n' >"$1"
EOF
  chmod +x cache_policy/tool.sh
  cat >cache_policy/rule.bzl <<'EOF'
def _cached_leaf_impl(ctx):
    output = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.run(
        executable = ctx.executable.tool,
        tools = [ctx.executable.tool],
        outputs = [output],
        arguments = [output.path, ctx.attr.host_secret],
        execution_requirements = {"supports-darwin-clone-cached-executable": "1"},
    )
    return DefaultInfo(files = depset([output]))

cached_leaf = rule(
    implementation = _cached_leaf_impl,
    attrs = {
        "tool": attr.label(executable = True, cfg = "exec", allow_files = True, mandatory = True),
        "host_secret": attr.string(mandatory = True),
    },
)

def _cached_symlink_impl(ctx):
    link = ctx.actions.declare_file(ctx.label.name + ".link")
    ctx.actions.symlink(target_file = ctx.executable.tool, output = link, is_executable = True)
    output = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.run(
        executable = link,
        tools = [link],
        outputs = [output],
        arguments = [output.path, ctx.attr.host_secret],
        execution_requirements = {"supports-darwin-clone-cached-executable": "1"},
    )
    return DefaultInfo(files = depset([output]))

cached_symlink = rule(
    implementation = _cached_symlink_impl,
    attrs = {
        "tool": attr.label(executable = True, cfg = "exec", allow_files = True, mandatory = True),
        "host_secret": attr.string(mandatory = True),
    },
)

def _cached_runtime_impl(ctx):
    output = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.run(
        executable = ctx.executable.launcher,
        tools = [depset([ctx.executable.runtime])],
        outputs = [output],
        arguments = [output.path, ctx.attr.host_secret],
        execution_requirements = {
            "supports-darwin-clone-cached-runtime": ctx.executable.runtime.path,
        },
    )
    return DefaultInfo(files = depset([output]))

cached_runtime = rule(
    implementation = _cached_runtime_impl,
    attrs = {
        "launcher": attr.label(executable = True, cfg = "exec", allow_files = True),
        "runtime": attr.label(executable = True, cfg = "exec", allow_files = True),
        "host_secret": attr.string(mandatory = True),
    },
)
EOF
  cat >cache_policy/BUILD <<EOF
load(":rule.bzl", "cached_leaf", "cached_runtime", "cached_symlink")

cached_leaf(
    name = "policy",
    tool = ":tool.sh",
    host_secret = "$(pwd -P)/cache_policy/secret.txt",
)

cached_symlink(
    name = "symlink_policy",
    tool = ":tool.sh",
    host_secret = "$(pwd -P)/cache_policy/secret.txt",
)
EOF

  bazel build --spawn_strategy=darwin-sandbox \
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-cache-policy-sandboxes" \
    --experimental_darwin_sandbox_clone_private_workers \
    //cache_policy:policy >"${TEST_log}" 2>&1 \
    || fail "Verified cache leaf policy build failed"
  assert_equals "confined" "$(cat bazel-bin/cache_policy/policy.txt)"

  bazel build --spawn_strategy=darwin-sandbox \
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-cache-policy-sandboxes" \
    --experimental_darwin_sandbox_clone_private_workers \
    //cache_policy:symlink_policy >"${TEST_log}" 2>&1 \
    || fail "Verified symlink tool policy build failed"
  assert_equals "confined" "$(cat bazel-bin/cache_policy/symlink_policy.txt)"
  [[ -L bazel-bin/cache_policy/symlink_policy.link ]] \
    || fail "Executable symlink input was not materialized"

  cp cache_policy/tool.sh cache_policy/runtime.sh
  cat >cache_policy/launcher.sh <<'EOF'
#!/bin/sh
set -eu
case "$0" in
  */darwin-clone-executable-cache/*) echo "Launcher was relocated" >&2; exit 1 ;;
esac
case "${BAZEL_DARWIN_CLONE_CACHED_RUNTIME:?}" in
  */darwin-clone-executable-cache/*) ;;
  *) echo "Runtime was not cached" >&2; exit 1 ;;
esac
exec "$BAZEL_DARWIN_CLONE_CACHED_RUNTIME" "$@"
EOF
  chmod +x cache_policy/launcher.sh
  cat >>cache_policy/BUILD <<EOF
cached_runtime(
    name = "launcher_policy",
    launcher = ":launcher.sh",
    runtime = ":runtime.sh",
    host_secret = "$(pwd -P)/cache_policy/secret.txt",
)
EOF
  bazel build --spawn_strategy=darwin-sandbox \
    --sandbox_base="${TEST_TMPDIR}/darwin-clone-cache-policy-sandboxes" \
    --experimental_darwin_sandbox_clone_private_workers \
    //cache_policy:launcher_policy >"${TEST_log}" 2>&1 \
    || fail "Verified launcher runtime policy build failed"
  assert_equals "confined" "$(cat bazel-bin/cache_policy/launcher_policy.txt)"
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
