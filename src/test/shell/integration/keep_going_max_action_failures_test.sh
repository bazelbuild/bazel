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
# End-to-end tests for --keep_going_max_action_failures, in particular for the
# build event stream of a build that it stopped.

CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CURRENT_DIR}/../integration_test_setup.sh" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

function set_up() {
  add_rules_shell "MODULE.bazel"

  mkdir -p pkg
  printf '#!/bin/sh\nexit 0\n' > pkg/pass.sh
  printf '#!/bin/sh\necho "failing test"\nexit 1\n' > pkg/fail.sh
  # Fails on every other attempt, starting with the first.
  cat > pkg/flaky.sh <<EOS
#!/bin/sh
state="${TEST_TMPDIR}/flaky_state_\$(basename "\$TEST_TARGET" | tr -c 'a-z0-9\n' _)"
if [ -e "\$state" ]; then rm "\$state"; exit 0; fi
touch "\$state"
exit 1
EOS
  chmod +x pkg/*.sh
}

# Runs bazel with the test's common options and sets $exit_code. The build events
# end up in bep.json, one per line.
function run() {
  local command="$1"
  shift
  exit_code=0
  # One job makes it predictable which actions are not run. Exclusive tests don't
  # depend on it.
  bazel "$command" --keep_going --jobs=1 --spawn_strategy=local \
    --build_event_json_file=bep.json "$@" >& "$TEST_log" || exit_code=$?
}

# Prints the number of build events that match all of the given regexes.
function count_events() {
  local events
  events="$(cat bep.json)"
  local regex
  for regex in "$@"; do
    events="$(grep -E -- "$regex" <<< "$events" || true)"
  done
  grep -c . <<< "$events" || true
}

function assert_stopped() {
  assert_equals 1 "$exit_code"
  expect_log "Stopping: $1 actions\? failed (--keep_going_max_action_failures=$1). Results are incomplete."
  assert_equals 1 "$(count_events '"id":\{"buildFinished"' '"code":1')"
  # The stream is complete, and nothing suggests that Bazel itself is at fault.
  assert_equals 1 "$(count_events '"lastMessage":true')"
  assert_equals 0 "$(count_events '"aborted":\{"reason":"INTERNAL"')"
}

function write_tests() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

[sh_test(name = "fail%d" % i, srcs = ["fail.sh"]) for i in range(5)]
EOS
}

function test_failed_tests_stop_build() {
  write_tests

  run test --keep_going_max_action_failures=2 //pkg:all
  assert_stopped 2
  # This includes the test that reached the limit.
  assert_equals 2 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
  assert_equals 2 "$(count_events '"id":\{"testSummary"' '"overallStatus":"FAILED"')"
  assert_equals 3 "$(count_events '"id":\{"testSummary"' '"aborted":\{"reason":"INCOMPLETE"')"
}

function test_failed_tests_stop_build_noskymeld() {
  write_tests

  run test --noexperimental_merged_skyframe_analysis_execution \
    --keep_going_max_action_failures=2 //pkg:all
  assert_stopped 2
  assert_equals 2 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
  assert_equals 2 "$(count_events '"id":\{"testSummary"' '"overallStatus":"FAILED"')"
  assert_equals 3 "$(count_events '"id":\{"testSummary"' '"aborted":\{"reason":"INCOMPLETE"')"
}

function test_failed_tests_below_limit() {
  write_tests

  run test --keep_going_max_action_failures=6 //pkg:all
  assert_equals 3 "$exit_code"
  expect_not_log "Stopping:"
  assert_equals 5 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
}

function test_second_build_on_same_server_starts_from_zero() {
  write_tests

  run test --keep_going_max_action_failures=2 //pkg:all
  assert_stopped 2
  run test --keep_going_max_action_failures=2 //pkg:all
  assert_stopped 2
  assert_equals 2 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
  # The tests that were skipped or that stopped the build aren't considered done.
  run test //pkg:all
  assert_equals 3 "$exit_code"
  assert_equals 5 "$(count_events '"id":\{"testSummary"' '"overallStatus":"FAILED"')"
}

function test_attempts_count_once() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = "fail", srcs = ["fail.sh"])
EOS

  run test --keep_going_max_action_failures=2 --flaky_test_attempts=3 //pkg:all
  assert_equals 3 "$exit_code"
  expect_not_log "Stopping:"
  assert_equals 3 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
}

function test_flaky_pass_does_not_count() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

[sh_test(name = "flaky%d" % i, srcs = ["flaky.sh"]) for i in range(3)]
EOS

  run test --keep_going_max_action_failures=1 --flaky_test_attempts=2 //pkg:all
  assert_equals 0 "$exit_code"
  expect_not_log "Stopping:"
  assert_equals 3 "$(count_events '"id":\{"testSummary"' '"overallStatus":"FLAKY"')"
}

function test_shards_and_runs_count_separately() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = "fail", srcs = ["fail.sh"], shard_count = 2)
EOS

  # 2 shards * 2 runs
  run test --keep_going_max_action_failures=5 --runs_per_test=2 //pkg:all
  assert_equals 3 "$exit_code"
  expect_not_log "Stopping:"

  run test --keep_going_max_action_failures=3 --runs_per_test=2 //pkg:all
  assert_stopped 3
  assert_equals 3 "$(count_events '"id":\{"testResult"' '"status":"FAILED"')"
}

function do_test_exclusive_tests() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = "parallel", srcs = ["fail.sh"])
[sh_test(
    name = "exclusive%d" % i,
    srcs = ["fail.sh"],
    tags = ["exclusive"],
) for i in range(3)]
EOS

  # Reached by the exclusive tests, which only works if the count isn't reset.
  run test "$@" --keep_going_max_action_failures=2 //pkg:all
  assert_stopped 2
  assert_equals 1 "$(count_events '"id":\{"testResult":\{"label":"//pkg:parallel"' '"status":"FAILED"')"
  assert_equals 1 "$(count_events '"id":\{"testResult":\{"label":"//pkg:exclusive' '"status":"FAILED"')"
  assert_equals 2 "$(count_events '"id":\{"testSummary":\{"label":"//pkg:exclusive' '"aborted":\{"reason":"INCOMPLETE"')"

  # Reached before the exclusive tests.
  run test "$@" --keep_going_max_action_failures=1 //pkg:all
  assert_stopped 1
  assert_equals 0 "$(count_events '"id":\{"testResult":\{"label":"//pkg:exclusive' '"status":"FAILED"')"
}

function test_exclusive_tests() {
  do_test_exclusive_tests --experimental_merged_skyframe_analysis_execution
}

function test_exclusive_tests_noskymeld() {
  do_test_exclusive_tests --noexperimental_merged_skyframe_analysis_execution
}

function do_test_failed_actions() {
  cat > pkg/BUILD <<'EOS'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

[genrule(name = "lib%d" % i, outs = ["lib%d.out" % i], cmd = "exit 1") for i in range(4)]

[sh_test(name = "test%d" % i, srcs = ["pass.sh"], data = ["lib%d" % i]) for i in range(4)]
EOS

  run test "$@" --keep_going_max_action_failures=2 \
    //pkg:test0 //pkg:test1 //pkg:test2 //pkg:test3
  assert_stopped 2
  # This includes the action that reached the limit.
  assert_equals 2 "$(count_events '"id":\{"actionCompleted"' '"type":"Genrule"' '"exitCode":1')"
  # The target affected by the action that reached the limit is reported, and
  # refers to the action.
  local failed_targets
  failed_targets="$(count_events '"id":\{"targetCompleted"' '"failureDetail"' '"children":\[\{"actionCompleted"')"
  [[ "$failed_targets" -ge 1 ]] || fail "expected a failed target"
  # Every requested target is accounted for.
  assert_equals 4 "$(count_events '"id":\{"targetCompleted"')"
  assert_equals "$((4 - failed_targets))" \
    "$(count_events '"id":\{"targetCompleted"' '"aborted":\{"reason":"INCOMPLETE"')"
}

function test_failed_actions() {
  do_test_failed_actions --experimental_merged_skyframe_analysis_execution
}

function test_failed_actions_noskymeld() {
  do_test_failed_actions --noexperimental_merged_skyframe_analysis_execution
}

function test_negative_limit_is_rejected() {
  run build --keep_going_max_action_failures=-1
  assert_equals 2 "$exit_code"
}

run_suite "Tests for --keep_going_max_action_failures"
