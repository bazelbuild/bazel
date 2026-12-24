#!/usr/bin/env bash
#
# Copyright 2017 The Bazel Authors. All rights reserved.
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

function set_up() {
  add_rules_java MODULE.bazel
}

#### TESTS #############################################################

function test_passing_test_is_reported_correctly() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat >$pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
    name = "success",
    size = "small",
    srcs = ["success.sh"],
)
EOF
  cat >$pkg/success.sh <<'EOF'
#!/bin/sh

echo "success.sh is successful"
exit 0
EOF
  chmod +x $pkg/success.sh

  bazel test --nocache_test_results //$pkg:success &>$TEST_log \
      || fail "expected success"
  expect_not_log "success.sh is successful"
  expect_log "^Executed 1 out of 1 test: 1 test passes."
}

function test_failing_test_is_reported_correctly() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat >$pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
    name = "fail",
    size = "small",
    srcs = ["fail.sh"],
)
EOF
  cat >$pkg/fail.sh <<'EOF'
#!/bin/sh

echo "fail.sh is failing"
exit 42
EOF
  chmod +x $pkg/fail.sh

  bazel test --nocache_test_results //$pkg:fail &>$TEST_log \
      && fail "expected failure" || true
  expect_log "^//$pkg:fail[[:space:]]\+FAILED in [[:digit:]]\+[\.,][[:digit:]]\+s"
  expect_log "^Executed 1 out of 1 test: 1 fails"
}

function test_build_fail_terse_summary() {
    add_rules_shell "MODULE.bazel"
    local -r pkg=$FUNCNAME
    mkdir -p $pkg || fail "mkdir -p $pkg failed"
    cat > $pkg/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

genrule(
  name = "testsrc",
  outs = ["test.sh"],
  cmd = "false",
)
sh_test(
  name = "failstobuild1",
  srcs = ["test.sh"],
)
sh_test(
  name = "failstobuild2",
  srcs = ["test.sh"],
)
genrule(
  name = "slowtestsrc",
  outs = ["slowtest.sh"],
  cmd = "sleep 200 && echo '#!/bin/sh' > \$@ && echo '#${RANDOM} and ${RANDOM} to prevent caching' >> \$@ && echo 'true' >> \$@ && chmod 755 \$@",
)
sh_test(
  name = "willbeskipped",
  srcs = ["slowtest.sh"],
)
EOF
    # --build_tests_only is necessary in Skymeld mode to prevent the execution
    # error from being hit before any TestAnalyzedEvent.
    bazel test --test_summary=terse --build_tests_only //$pkg/... &>$TEST_log \
      && fail "expected failure" || :
    expect_not_log 'NO STATUS'
    expect_log 'testsrc'
    expect_log 'were skipped'
}

# Regression test for b/67463263: Tests that spawn subprocesses must not block
# if those subprocesses never finish. If this test fails, because the "my_test"
# test is timing out, it means that Bazel is waiting for the "sleep" to finish,
# which it shouldn't.
function test_process_spawned_by_test_doesnt_block_test_from_completing() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"

  cat > $pkg/BUILD <<'EOF'
load("@rules_java//java:java_test.bzl", "java_test")
java_test(
    name = "my_test",
    main_class = "test.MyTest",
    srcs = ["MyTest.java"],
    timeout = "short",
    use_testrunner = 0,
)
EOF
  cat > $pkg/MyTest.java <<'EOF'
package test;
public class MyTest {
  public static void main(String[] args) throws Exception {
    new ProcessBuilder("sleep", "300").inheritIO().start();
  }
}
EOF

  bazel test //$pkg:my_test &> $TEST_log || fail "expected test to pass"
}

function test_test_suite_non_expansion() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = 'test_a',
        srcs = [':a.sh'],
)

sh_test(name = 'test_b',
        srcs = [':b.sh'],
)

test_suite(name = 'suite',
)
EOF
  cat > $pkg/a.sh <<'EOF'
#!/bin/sh
exit 0
EOF

  cat > $pkg/b.sh <<'EOF'
#!/bin/sh
exit 0
EOF
  chmod +x $pkg/a.sh $pkg/b.sh
  bazel test --noexpand_test_suites //$pkg:suite &> $TEST_log || fail "expected test to pass"
  expect_log "//$pkg:test_a"
  expect_log "//$pkg:test_b"
}

function test_print_relative_test_log_paths() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="$FUNCNAME"
  mkdir -p "$pkg" || fail "mkdir -p $pkg failed"
  cat > "$pkg"/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = 'fail', srcs = ['fail.sh'])
EOF
  cat > "$pkg"/fail.sh <<'EOF'
#!/bin/sh
exit 1
EOF
  chmod +x "$pkg"/fail.sh

  local testlogs_dir=$(bazel info ${PRODUCT_NAME}-testlogs 2> /dev/null)

  bazel test --print_relative_test_log_paths=false //"$pkg":fail &> $TEST_log \
    && fail "expected failure"
  expect_log "^  $testlogs_dir/$pkg/fail/test.log$"

  bazel test --print_relative_test_log_paths=true //"$pkg":fail &> $TEST_log \
    && fail "expected failure"
  expect_log "^  ${PRODUCT_NAME}-testlogs/$pkg/fail/test.log$"

  # Tell bazel to not create the symlinks where these relative logs would be,
  # but still pretend that they exist in logging.
  bazel test --print_relative_test_log_paths=true \
    --experimental_convenience_symlinks=log_only \
    //"$pkg":fail &> $TEST_log \
    && fail "expected failure"
  expect_log "^  ${PRODUCT_NAME}-testlogs/$pkg/fail/test.log$"

  # Confirm printed path is relative to the current working directory.
  cd "$pkg"
  bazel test --print_relative_test_log_paths=true \
    --experimental_convenience_symlinks=log_only \
    //"$pkg":fail &> $TEST_log \
    && fail "expected failure"
  # $pkg is just the test name, so we should only need to go up one directory.
  expect_log "^  \.\./${PRODUCT_NAME}-testlogs/$pkg/fail/test.log$"
}

# Regression test for https://github.com/bazelbuild/bazel/pull/8322
# As of 2019-09-06, "bazel test" does not forward input from stdin to the test binary.
# Maybe Bazel will support that in the future, but until then this test guards the current status.
# See also test_run_a_test_and_a_binary_rule_with_input_from_stdin() in
# //src/test/shell/integration:run_test
function test_a_test_rule_with_input_from_stdin() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="$FUNCNAME"
  mkdir -p "$pkg" || fail "mkdir -p $pkg failed"
  cat > "$pkg/BUILD" <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = "x", srcs = ["x.sh"])
EOF
  cat > "$pkg/x.sh" <<'eof'
#!/usr/bin/env bash
read -n5 FOO
echo "foo=($FOO)"
eof
  chmod +x "$pkg/x.sh"
  echo helloworld | bazel test "//$pkg:x" --test_output=all > "$TEST_log" || fail "Expected success"
  expect_log "foo=()"
}

# Runs a Bazel command, waits for the console output to contain a given message,
# and then interrupts Bazel's execution. The first argument to this function
# indicates the message to wait for, and all other arguments are passed to
# bazel. The output of the command is left in the TEST_log for inspection.
function run_bazel_and_interrupt() {
  local exp_message="${1}"; shift

  rm -f "${TEST_log}"
  bazel "${@}" >"${TEST_log}" 2>&1 &
  local bazel_pid="${!}"
  local timeout=60
  while ! grep -q "${exp_message}" "${TEST_log}"; do
    sleep 1
    timeout=$((timeout - 1))
    [[ "${timeout}" -gt 0 ]] || break
  done
  if [[ "${timeout}" -eq 0 ]]; then
    kill "${bazel_pid}" || true
    fail "Subtest failed to start on time"
  fi
  echo 'Sending SIGINT to Bazel and waiting for completion'
  kill -SIGINT "${bazel_pid}"
  if wait "${bazel_pid}"; then
    fail "Bazel reported success on interrupt"
  fi
  echo 'Bazel command terminated'
}

function do_test_interrupt_streamed_output() {
  # TODO(jmmv): --test_output=streamed, which we need below, doesn't seem to
  # work on Windows: we cannot find the expected test output as it makes
  # progresse. This feature had been broken before (#7392) for subtle reasons
  # and there are no tests for it, so it might be broken again. Investigate and
  # enable this test.
  if is_windows; then
    return 0
  fi

  local strategy="${1}"; shift

  add_rules_shell "MODULE.bazel"
  mkdir -p pkg
  cat >pkg/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "sleep",
  srcs = ["sleep.sh"],
)
EOF
  cat >pkg/sleep.sh <<'EOF'
#! /bin/sh
echo 'Ready for interrupt'
sleep 10000
EOF
  chmod +x pkg/sleep.sh

  # There used to be a bug that caused Bazel to crash after an interrupt when
  # using test streamed output. The interrupt wouldn't be handled properly by
  # the local strategies, and the callers wouldn't close the stream upon
  # interrupt. Try to do this a few times, checking after each interrupt if
  # Bazel died.
  bazel shutdown
  local jvm_out="$(bazel --max_idle_secs=600 info output_base)/server/jvm.out"
  # Pre-build //pkg:sleep so cold package loading and analysis after shutdown do
  # not exhaust the 60s subtest startup timeout inside run_bazel_and_interrupt.
  bazel --max_idle_secs=600 build //pkg:sleep >"${TEST_log}" 2>&1 \
      || fail "Failed to build //pkg:sleep"
  for i in 1 2; do
    run_bazel_and_interrupt "Ready for interrupt" \
        --max_idle_secs=600 \
        test --test_output=streamed --spawn_strategy="${strategy}" //pkg:sleep

    # We need to give Blaze some time to actually crash and flush out the logs.
    # Otherwise we might not detect the error.
    sleep 5

    # If Bazel crashed at any point, we expect it to tell us it had to restart
    # and/or the jvm.out log contains an error message.
    cat "${jvm_out}" >>"${TEST_log}"
    expect_not_log "Starting local Blaze server"
    if grep -q 'crash in async thread' "${jvm_out}"; then
      fail "Bazel crashed"
    fi
  done
}

function test_interrupt_streamed_output_local() {
  do_test_interrupt_streamed_output local
}

function test_interrupt_streamed_output_sandboxed() {
  do_test_interrupt_streamed_output sandboxed
}

function do_sigint_test() {
  local strategy="${1}"; shift
  local tags="${1}"; shift

  add_rules_shell "MODULE.bazel"
  mkdir -p pkg
  cat >pkg/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "test_with_cleanup",
  srcs = ["test_with_cleanup.sh"],
  tags = ${tags},
)
EOF
  cat >pkg/test_with_cleanup.sh <<'EOF'
#! /bin/sh
trap 'echo Caught SIGINT; exit' INT
trap 'echo Caught SIGTERM; sleep 1; echo Cleaned up; sleep 1; exit' TERM
echo 'Ready for interrupt'
for i in $(seq 10000); do
  # If the signal interrupts the sleep, keep sleeping so that the SIGTERM
  # cleanup can actually run.
  sleep 1
done
EOF
  chmod +x pkg/test_with_cleanup.sh

  run_bazel_and_interrupt "Ready for interrupt" \
      test --test_output=streamed --spawn_strategy="${strategy}" \
      //pkg:test_with_cleanup
}

function test_sigint_not_graceful_by_default_local() {
  if is_windows; then
    return 0
  fi

  do_sigint_test local '[]'
  expect_not_log 'Caught SIGTERM'
  expect_not_log 'Cleaned up'
  expect_not_log 'Caught SIGINT'
}

function test_sigint_not_graceful_by_default_sandboxed() {
if is_windows; then
    return 0
  fi

  do_sigint_test sandboxed '[]'
  if is_linux; then
    # TODO(jmmv): When using the linux-sandbox, interrupt termination is always
    # graceful. Should homogenize behavior with the process-wrapper.
    expect_log 'Caught SIGTERM'
  else
    expect_not_log 'Caught SIGTERM'
    expect_not_log 'Cleaned up'
    expect_not_log 'Caught SIGINT'
  fi
}

function do_test_sigint_with_graceful_termination() {
  if is_windows; then
    return 0
  fi

  local strategy="${1}"; shift

  do_sigint_test "${strategy}" '["supports-graceful-termination"]'
  expect_log 'Caught SIGTERM'
  expect_log 'Cleaned up'
  expect_not_log 'Caught SIGINT'
}

function test_sigint_with_graceful_termination_local() {
  do_test_sigint_with_graceful_termination local
}

function test_sigint_with_graceful_termination_sandboxed() {
  do_test_sigint_with_graceful_termination sandboxed
}

function do_test_timeout_with_graceful_termination() {
  if is_windows; then
    return 0
  fi

  local strategy="${1}"; shift

  add_rules_shell "MODULE.bazel"
  mkdir -p pkg
  cat >pkg/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "timeout_test_with_cleanup",
  srcs = ["timeout_test_with_cleanup.sh"],
  timeout = "short",
)
EOF
  cat >pkg/timeout_test_with_cleanup.sh <<'EOF'
#! /bin/sh
trap 'echo "Caught SIGTERM in test"; sleep 1; echo "Graceful cleanup finished"; exit 0' TERM
echo "Test started"
for i in $(seq 1000); do
  sleep 1
done
EOF
  chmod +x pkg/timeout_test_with_cleanup.sh

  bazel test --test_output=streamed --spawn_strategy="${strategy}" \
      --test_timeout=1 --local_termination_grace_seconds=5 \
      //pkg:timeout_test_with_cleanup &> $TEST_log || true

  expect_log "Test started"
  expect_log "Caught SIGTERM in test"
  expect_log "Graceful cleanup finished"
  expect_log "TIMEOUT"
}

function test_timeout_with_graceful_termination_local() {
  do_test_timeout_with_graceful_termination local
}

function test_timeout_with_graceful_termination_sandboxed() {
  do_test_timeout_with_graceful_termination sandboxed
}

function test_env_attribute() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = 't',
  srcs = [':t.sh'],
  data = [':t.dat'],
  env = {
    "ENV_A": "not_inherited",
    "ENV_C": "no_surprise",
    "ENV_DATA": "$(location :t.dat)",
  },
  env_inherit = [
    "ENV_B",
  ],
)
EOF
  cat > $pkg/t.sh <<'EOF'
#!/bin/sh
env
exit 0
EOF
  touch $pkg/t.dat
  chmod +x $pkg/t.sh
  ENV_B=surprise ENV_C=surprise ENV_D=surprise bazel test --test_output=streamed //$pkg:t &> $TEST_log \
      || fail "expected test to pass"
  expect_log "ENV_A=not_inherited"
  expect_log "ENV_B=surprise"
  expect_log "ENV_C=no_surprise"
  expect_not_log "ENV_D=surprise"
  expect_log "ENV_DATA=${pkg}/t.dat"
}

function run_test_executable_in_symlinks_only() {
  add_platforms "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat > $pkg/BUILD <<'EOF'
load(":defs.bzl", "my_test")

my_test(
  name = "t",
)
EOF
  cat > $pkg/defs.bzl <<EOF
def _my_test_impl(ctx):
    if ctx.target_platform_has_constraint(ctx.attr._windows_constraint[platform_common.ConstraintValueInfo]):
        bin = ctx.actions.declare_file("bin.bat")
        ctx.actions.write(bin, "@REM hi", is_executable = True)
    else:
        bin = ctx.actions.declare_file("bin.sh")
        ctx.actions.write(bin, "", is_executable = True)
    return [
        DefaultInfo(
            executable = bin,
            $1 = ctx.runfiles(
                symlinks = {
                    "custom_path": bin,
                },
            ),
        ),
    ]

my_test = rule(
    implementation = _my_test_impl,
    test = True,
    attrs = {
        "_windows_constraint": attr.label(
            default = "@platforms//os:windows",
        ),
    },
)
EOF

  bazel test --test_output=streamed //$pkg:t &> $TEST_log \
      || fail "expected test to pass"
}

function test_executable_in_symlinks_only_stateful_runfiles() {
  run_test_executable_in_symlinks_only "default_runfiles"
}

function test_executable_in_symlinks_only_stateless_runfiles() {
  run_test_executable_in_symlinks_only "runfiles"
}

function test_test_runner_does_not_crash_in_build_command() {
  # ensure Bazel gracefully handles the test runner action failing even
  # if it's not running via "bazel test".
  # See https://github.com/bazelbuild/bazel/issues/28697
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg || fail "mkdir -p $pkg failed"

  cat >$pkg/aspect.bzl <<'EOF'
def _test_aspect_impl(target, ctx):
    test_runner_action = [a for a in target.actions if a.mnemonic == "TestRunner"][0]
    return [OutputGroupInfo(
        test_files = test_runner_action.outputs,
    )]

test_aspect = aspect(
    implementation = _test_aspect_impl,
)
EOF

  cat >$pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
    name = "success",
    srcs = ["success.sh"],
)

sh_test(
    name = "fail",
    srcs = ["fail.sh"],
)
EOF
  cat >$pkg/success.sh <<'EOF'
#!/bin/sh

echo "success.sh is successful"
exit 0
EOF
  chmod +x $pkg/success.sh

  cat >$pkg/fail.sh <<'EOF'
#!/bin/sh

echo "fail.sh failed"
exit 1
EOF
  chmod +x $pkg/fail.sh

  bazel build --aspects //$pkg:aspect.bzl%test_aspect --output_groups=test_files //$pkg:all \
      || fail "expected build to succeed"
}

# Writes a package whose targets have the output groups `default` and `other`.
# The default outputs of targets with `broken = True` can't be built.
function write_output_groups_package() {
  add_platforms "MODULE.bazel"
  local -r pkg=$1
  mkdir -p $pkg || fail "mkdir -p $pkg failed"
  cat > $pkg/defs.bzl <<'EOF'
def _outputs(ctx):
    default = ctx.actions.declare_file(ctx.label.name + ".default")
    if ctx.attr.broken:
        ctx.actions.run_shell(outputs = [default], command = "exit 1")
    else:
        ctx.actions.write(default, "")
    other = ctx.actions.declare_file(ctx.label.name + ".other")
    ctx.actions.write(other, "")
    groups = {"other": depset([other])}
    if getattr(ctx.attr, "invalid", False):
        validation = ctx.actions.declare_file(ctx.label.name + ".validation")
        ctx.actions.run_shell(outputs = [validation], command = "echo invalid target; exit 1")
        groups["_validation"] = depset([validation])
    return depset([default]), OutputGroupInfo(**groups)

def _my_rule_impl(ctx):
    files, output_groups = _outputs(ctx)
    return [DefaultInfo(files = files), output_groups]

def _my_test_impl(ctx):
    if ctx.target_platform_has_constraint(ctx.attr._windows_constraint[platform_common.ConstraintValueInfo]):
        bin = ctx.actions.declare_file(ctx.label.name + ".bat")
        ctx.actions.write(bin, "@REM hi", is_executable = True)
    else:
        bin = ctx.actions.declare_file(ctx.label.name + ".sh")
        ctx.actions.write(bin, "", is_executable = True)
    files, output_groups = _outputs(ctx)
    return [DefaultInfo(executable = bin, files = files), output_groups]

def _my_aspect_impl(target, ctx):
    default = ctx.actions.declare_file(target.label.name + ".aspect_default")
    ctx.actions.run_shell(outputs = [default], command = "exit 1")
    other = ctx.actions.declare_file(target.label.name + ".aspect_other")
    ctx.actions.write(other, "")
    return [OutputGroupInfo(default = depset([default]), other = depset([other]))]

my_aspect = aspect(implementation = _my_aspect_impl)

my_rule = rule(
    implementation = _my_rule_impl,
    attrs = {
        "broken": attr.bool(),
        "invalid": attr.bool(),
    },
)

my_test = rule(
    implementation = _my_test_impl,
    test = True,
    attrs = {
        "broken": attr.bool(),
        "_windows_constraint": attr.label(
            default = "@platforms//os:windows",
        ),
    },
)
EOF
  cat > $pkg/BUILD <<'EOF'
load(":defs.bzl", "my_rule", "my_test")

my_rule(
    name = "not_a_test",
    broken = True,
)

my_rule(name = "library")

my_rule(
    name = "invalid",
    invalid = True,
    tags = ["manual"],
)

my_test(name = "tested")

my_test(
    name = "exclusive",
    tags = [
        "exclusive",
        "manual",
    ],
)

# Without the tag, //pkg:all would also run the manual test in the suite.
test_suite(
    name = "suite",
    tags = ["manual"],
    tests = [":exclusive"],
)

my_test(
    name = "filtered_out",
    broken = True,
    tags = ["filtered_out"],
)
EOF
}

function run_default_output_group_built_for_tested_targets_only() {
  # Whatever --output_groups says, a target whose tests run also builds its
  # default outputs. Other targets of the same command don't.
  local -r pkg=$1
  local -r skymeld=$2
  write_output_groups_package $pkg

  bazel test \
      --experimental_merged_skyframe_analysis_execution=$skymeld \
      --output_groups=other \
      --test_tag_filters=-filtered_out \
      //$pkg:all &> $TEST_log || fail "expected test to pass"
  expect_log "^Executed 1 out of 1 test: 1 test passes."
  assert_exists "${PRODUCT_NAME}-bin/$pkg/not_a_test.other"
  assert_exists "${PRODUCT_NAME}-bin/$pkg/filtered_out.other"
  assert_exists "${PRODUCT_NAME}-bin/$pkg/tested.other"
  assert_exists "${PRODUCT_NAME}-bin/$pkg/tested.default"

  bazel test \
      --experimental_merged_skyframe_analysis_execution=$skymeld \
      --output_groups=other \
      //$pkg:filtered_out &> $TEST_log && fail "expected build to fail"
  expect_log "//$pkg:filtered_out[[:space:]]\+FAILED TO BUILD"
}

function test_default_output_group_built_for_tested_targets_only_skymeld() {
  run_default_output_group_built_for_tested_targets_only "$FUNCNAME" true
}

function test_default_output_group_built_for_tested_targets_only_no_skymeld() {
  run_default_output_group_built_for_tested_targets_only "$FUNCNAME" false
}

function test_default_output_group_not_built_for_untested_targets_by_kind_of_test() {
  local -r pkg=$FUNCNAME
  write_output_groups_package $pkg

  # The command, the test target pattern and the test that it runs.
  local row command pattern tested skymeld
  for row in "test exclusive exclusive" "test suite exclusive" "coverage tested tested"; do
    read -r command pattern tested <<< "$row"
    for skymeld in true false; do
      rm -f ${PRODUCT_NAME}-bin/$pkg/*.default
      bazel $command \
          --experimental_merged_skyframe_analysis_execution=$skymeld \
          --output_groups=other \
          //$pkg:$pattern //$pkg:not_a_test &> $TEST_log \
          || fail "expected success of '$row' with skymeld=$skymeld"
      expect_log "^Executed [01] out of 1 test: 1 test passes."
      assert_exists "${PRODUCT_NAME}-bin/$pkg/$tested.default"
      assert_exists "${PRODUCT_NAME}-bin/$pkg/not_a_test.other"
    done
  done
}

function test_default_output_group_of_aspect_not_built_for_tested_target() {
  local -r pkg=$FUNCNAME
  write_output_groups_package $pkg

  local skymeld
  for skymeld in true false; do
    # The default outputs of the aspect can't be built. No test needs them.
    bazel test \
        --experimental_merged_skyframe_analysis_execution=$skymeld \
        --aspects=//$pkg:defs.bzl%my_aspect \
        --output_groups=other \
        //$pkg:tested &> $TEST_log || fail "expected success with skymeld=$skymeld"
    assert_exists "${PRODUCT_NAME}-bin/$pkg/tested.default"
    assert_exists "${PRODUCT_NAME}-bin/$pkg/tested.aspect_other"
  done
}

function test_output_groups_with_build_tests_only() {
  local -r pkg=$FUNCNAME
  write_output_groups_package $pkg

  local skymeld
  for skymeld in true false; do
    bazel test \
        --experimental_merged_skyframe_analysis_execution=$skymeld \
        --build_tests_only \
        --output_groups=other \
        --test_tag_filters=-filtered_out \
        //$pkg:all &> $TEST_log || fail "expected success with skymeld=$skymeld"
    assert_exists "${PRODUCT_NAME}-bin/$pkg/tested.default"
    [[ ! -e "${PRODUCT_NAME}-bin/$pkg/not_a_test.other" ]] \
        || fail "not_a_test was built with skymeld=$skymeld"
  done
}

function test_validation_failure_of_untested_target_with_output_groups() {
  local -r pkg=$FUNCNAME
  write_output_groups_package $pkg

  local skymeld
  for skymeld in true false; do
    bazel test \
        --experimental_merged_skyframe_analysis_execution=$skymeld \
        --keep_going \
        --output_groups=other \
        //$pkg:tested //$pkg:invalid &> $TEST_log \
        && fail "expected the validation to fail with skymeld=$skymeld"
    expect_log "invalid target"
    expect_log "//$pkg:tested[[:space:]].*PASSED"
  done
}

function test_reported_output_groups_of_tested_and_untested_targets() {
  local -r pkg=$FUNCNAME
  write_output_groups_package $pkg

  local skymeld
  for skymeld in true false; do
    bazel test \
        --experimental_merged_skyframe_analysis_execution=$skymeld \
        --build_event_json_file=bep.json \
        --output_groups=other \
        --show_result=10 \
        //$pkg:tested //$pkg:library &> $TEST_log \
        || fail "expected success with skymeld=$skymeld"
    expect_log "/$pkg/tested.default$"
    expect_log "/$pkg/tested.other$"
    expect_log "/$pkg/library.other$"
    expect_not_log "/$pkg/library.default"

    grep "^{\"id\":{\"targetCompleted\":{\"label\":\"//$pkg:tested\"" bep.json > $TEST_log
    expect_log '"name":"default"'
    expect_log '"name":"other"'
    grep "^{\"id\":{\"targetCompleted\":{\"label\":\"//$pkg:library\"" bep.json > $TEST_log
    expect_not_log '"name":"default"'
    expect_log '"name":"other"'
  done
}

run_suite "test tests"
