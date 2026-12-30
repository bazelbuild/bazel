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
#
# An end-to-end test for bazel-specific parts of the build-event stream.

set -euo pipefail
# --- begin runfiles.bash initialization ---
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

#### SETUP #############################################################

function set_up() {
  mkdir -p pkg
  touch remote_file
  if is_windows; then
    # Windows needs "file:///c:/foo/bar".
    FILE_URL="file:///$(cygpath -m "$PWD")/remote_file"
  else
    # Non-Windows needs "file:///foo/bar".
    FILE_URL="file://${PWD}/remote_file"
  fi

  cat > MODULE.bazel <<EOF
http_file = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")
http_file(name="remote", urls=["${FILE_URL}"])
EOF
  cat > pkg/BUILD <<'EOF'
genrule(
  name="main",
  srcs=["@remote//file"],
  outs = ["main.out"],
  cmd = "cp $< $@",
)
EOF
}

#### TESTS #############################################################

function test_fetch_test() {
  # We expect the "fetch" command to generate at least a minimally useful
  # build-event stream.
  bazel clean --expunge
  rm -f "${TEST_log}"
  bazel fetch --build_event_text_file="${TEST_log}" //pkg:main \
      || fail "bazel fetch failed"
  [ -f "${TEST_log}" ] \
      || fail "fetch did not generate requested build-event file"
  expect_log '^started'
  expect_log '^finished'
  expect_log 'name: "SUCCESS"'
  expect_log 'uuid: "'
  expect_log '^fetch'
  # on second attempt, the fetched file should already be cached.
  bazel shutdown
  rm -f "${TEST_log}"
  bazel fetch --build_event_text_file="${TEST_log}" //pkg:main \
      || fail "bazel fetch failed"
  [ -f "${TEST_log}" ] \
      || fail "fetch did not generate requested build-event file"
  expect_log '^started'
  expect_log '^finished'
  expect_log 'name: "SUCCESS"'
  expect_log 'uuid: "'
  expect_not_log '^fetch'
}

function test_fetch_in_build() {
  # We expect a fetch that happens as a consequence of a build to be reported.
  bazel clean --expunge
  bazel build --build_event_text_file="${TEST_log}" //pkg:main \
      || fail "bazel build failed"
  expect_log 'name: "SUCCESS"'
  expect_log '^fetch'
  bazel shutdown
  bazel build --build_event_text_file="${TEST_log}" //pkg:main \
      || fail "bazel build failed"
  expect_log 'name: "SUCCESS"'
  expect_not_log '^fetch'
}

function test_query() {
  # Verify that at least a minimally meaningful event stream is generated
  # for non-build. In particular, we expect bazel not to crash.
  bazel query --build_event_text_file=$TEST_log  //pkg:main \
    || fail "bazel query failed"
  expect_log '^started'
  expect_log 'command: "query"'
  expect_log 'args: "--build_event_text_file='
  expect_log 'build_finished'
  expect_not_log 'aborted'
  expect_log '^finished'
  expect_log 'name: "SUCCESS"'
  expect_log 'last_message: true'
}

function test_fetch_failure() {
  # We expect that if a build is failing due to an error fetching an external
  # repository, we get a reasonable attribution of the root cause.
  cat > MODULE.bazel <<'EOF'
failing = use_repo_rule("//:failing_repo.bzl", "failing")

failing(name="remote")
EOF
  touch BUILD
  cat > failing_repo.bzl <<'EOF'
def _impl(ctx):
  fail("This is the error message")

failing = repository_rule(
  implementation = _impl,
  attrs = {},
)
EOF
  cat > pkg/BUILD <<'EOF'
genrule(
  name="main",
  srcs=["@remote//file"],
  outs = ["main.out"],
  cmd = "cp $< $@",
)
genrule(
  name="main2",
  srcs=["@remote//file2"],
  outs = ["main2.out"],
  cmd = "cp $< $@",
)
EOF
  bazel build -k --build_event_text_file=$TEST_log  //pkg:main //pkg:main2 \
    && fail "expected failure" || :

  # TODO: https://github.com/bazelbuild/bazel/issues/23240
  # Create a new event id type that doesn't use "//external"
  expect_log 'label: "//external:+failing+remote"'
  expect_log 'description:.*This is the error message'
  expect_not_log 'label.*@+failing+remote//file'
}

function setup_packages_that_fail_to_load() {
  mkdir -p broken eval_error good missing_dep
  cat > broken/BUILD <<'EOF'
this is not Starlark
EOF
  cat > eval_error/BUILD <<'EOF'
filegroup(name = "before")
fail("eval_error message")
EOF
  cat > good/BUILD <<'EOF'
filegroup(name = "good")
EOF
  cat > missing_dep/BUILD <<'EOF'
filegroup(
    name = "missing_dep",
    srcs = ["//no/such/package:file"],
)
EOF
}

function expect_failed_packages_in_bep() {
  # Only the ids of the events, not the children that a progress event announces.
  assert_equals "$(printf '%s\n' "$@")" \
      "$(grep -A 2 '^id {' bep.txt | grep -A 1 '^  package {' \
          | sed -n 's/^    name: "\(.*\)"$/\1/p' | LC_ALL=C sort)"
}

function test_query_reports_packages_that_fail_to_load() {
  setup_packages_that_fail_to_load
  local command
  for command in query cquery; do
    bazel shutdown
    # The second run gets the errors from the warm server.
    for _ in 1 2; do
      rm -f bep.txt
      bazel "$command" --keep_going --build_event_text_file=bep.txt \
          'deps(//broken:all + //eval_error:all + //good:all + //missing_dep:all)' \
          >& "$TEST_log" && fail "expected bazel $command to fail"
      cat bep.txt >> "$TEST_log"
      expect_failed_packages_in_bep //broken //eval_error //no/such/package
      expect_log 'reason: LOADING_FAILURE'
      expect_log 'description:.*eval_error message'
      expect_log "description: \"no such package .*no/such/package"
    done
  done

  bazel query --build_event_text_file=bep.txt //broken:all >& "$TEST_log" \
      && fail "expected bazel query to fail"
  expect_failed_packages_in_bep //broken
}

function test_query_reports_repo_that_was_not_fetched() {
  cat > MODULE.bazel <<'EOF'
http_file = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")
http_file(name = "remote", urls = ["http://localhost:1/file"])
EOF
  mkdir -p loads
  cat > loads/BUILD <<'EOF'
load("@remote//file:defs.bzl", "defs")
EOF
  mkdir -p local
  cat > local/BUILD <<'EOF'
genrule(
  name = "local",
  outs = ["local.out"],
  cmd = "touch $@",
)
EOF
  # Fetch the repos that cquery itself needs, such as platforms, so that only
  # @remote is missing below.
  bazel cquery 'deps(//local)' >& "$TEST_log" || fail "expected bazel cquery to succeed"

  local command
  for command in query cquery; do
    # The second run gets the errors from the warm server.
    for _ in 1 2; do
      rm -f bep.txt
      bazel "$command" --keep_going --repository_disable_download \
          --build_event_text_file=bep.txt 'deps(//pkg:main + //loads:all)' \
          >& "$TEST_log" && fail "expected bazel $command to fail"
      cat bep.txt >> "$TEST_log"
      expect_log 'label: "//external:+http_file+remote"'
      expect_failed_packages_in_bep //loads '@@+http_file+remote//file'
    done
  done
}

function expect_missing_targets_in_bep() {
  # The labels of the events with the reason, which a generic event for an announced label wouldn't
  # have.
  assert_equals "$(printf '%s\n' "$@")" "$(awk '
      /^id \{/ { getline; is_label = /unconfigured_label/; getline; label = $2 }
      /^  reason: LOADING_FAILURE/ && is_label { gsub(/"/, "", label); print label }' \
      bep.txt | LC_ALL=C sort)"
  local label
  for label in "$@"; do
    # The text format escapes the quotes.
    assert_contains "description: \"no such target \\\\'$label\\\\'" bep.txt
  done
}

function expect_build_reports_missing_target() {
  local -r label="$1"
  shift
  # The second run gets the errors from the warm server.
  for _ in 1 2; do
    rm -f bep.txt
    bazel build --build_event_text_file=bep.txt "$@" >& "$TEST_log" \
        && fail "expected bazel build $* to fail"
    expect_missing_targets_in_bep "$label"
  done
}

function test_reports_missing_targets() {
  mkdir -p callers hints lib macro platforms resolve select starlark visibility
  cat > lib/BUILD <<'EOF'
filegroup(name = "lib")
EOF
  # Two references to the same label, but one event.
  cat > callers/BUILD <<'EOF'
filegroup(name = "one", srcs = ["//lib:missing"])
filegroup(name = "two", srcs = ["//lib:missing"])
alias(name = "alias", actual = "//lib:missing_actual")
EOF
  cat > hints/BUILD <<'EOF'
filegroup(name = "hints", aspect_hints = ["//lib:missing_hint"])
EOF
  # A label in the same package. Outside of symbolic macros, it would be a source file.
  cat > macro/macro.bzl <<'EOF'
def _impl(name, visibility):
    native.filegroup(name = name, srcs = [name + "_missing"])

my_macro = macro(implementation = _impl)
EOF
  cat > macro/BUILD <<'EOF'
load(":macro.bzl", "my_macro")

my_macro(name = "macro")
EOF
  cat > platforms/BUILD <<'EOF'
platform(name = "constraint", constraint_values = ["//lib:missing_constraint"])
platform(name = "flag", flags = ["--//lib:missing_flag=1"])
EOF
  # "resolve" needs a toolchain, but doesn't refer to a missing target itself.
  cat > resolve/defs.bzl <<'EOF'
def _impl(ctx):
    return []

my_rule = rule(implementation = _impl, toolchains = ["//resolve:type"])
alias_rule = rule(implementation = _impl, toolchains = ["//resolve:type_alias"])

def _platform_transition_impl(settings, attr):
    return {"//command_line_option:platforms": "//platforms:constraint"}

platform_transition = transition(
    implementation = _platform_transition_impl,
    inputs = [],
    outputs = ["//command_line_option:platforms"],
)
platform_transition_rule = rule(implementation = _impl, cfg = platform_transition)

def _setting_transition_impl(settings, attr):
    return {"//lib:missing_setting": "value"}

setting_transition = transition(
    implementation = _setting_transition_impl,
    inputs = [],
    outputs = ["//lib:missing_setting"],
)
setting_transition_rule = rule(implementation = _impl, cfg = setting_transition)
setting_transition_dep_rule = rule(
    implementation = _impl,
    attrs = {"dep": attr.label(cfg = setting_transition)},
)
EOF
  cat > resolve/BUILD <<'EOF'
load(
    ":defs.bzl",
    "alias_rule",
    "my_rule",
    "platform_transition_rule",
    "setting_transition_dep_rule",
    "setting_transition_rule",
)

toolchain_type(name = "type")
toolchain(name = "toolchain", toolchain = "//lib:missing_impl", toolchain_type = ":type")
my_rule(name = "resolve")

alias(name = "type_alias", actual = "//lib:missing_type_actual")
alias_rule(name = "resolve_alias")
platform_transition_rule(name = "platform_transition")
setting_transition_rule(name = "setting_transition")
setting_transition_dep_rule(name = "setting_transition_dep", dep = "//lib")
EOF
  cat > select/BUILD <<'EOF'
filegroup(
    name = "select",
    srcs = select({
        "//lib:missing_condition": [],
        "//conditions:default": [],
    }),
)
EOF
  cat > starlark/defs.bzl <<'EOF'
def _aspect_impl(target, ctx):
    return []

my_aspect = aspect(
    implementation = _aspect_impl,
    attrs = {"_tool": attr.label(default = "//lib:missing_aspect_tool")},
)

toolchain_aspect = aspect(
    implementation = _aspect_impl,
    toolchains = ["//lib:missing_aspect_type"],
)

def _rule_impl(ctx):
    return []

aspect_rule = rule(
    implementation = _rule_impl,
    attrs = {"deps": attr.label_list(aspects = [my_aspect])},
)

toolchain_rule = rule(
    implementation = _rule_impl,
    toolchains = ["//lib:missing_type"],
)
EOF
  # The aspect is on a target in the package of the missing target, and on one in another package.
  cat > starlark/BUILD <<'EOF'
load(":defs.bzl", "aspect_rule", "toolchain_rule")

filegroup(name = "dep")
aspect_rule(name = "aspect_same_package", deps = ["//lib"])
aspect_rule(name = "aspect_other_package", deps = [":dep"])
toolchain_rule(name = "toolchain")
EOF
  cat > visibility/BUILD <<'EOF'
filegroup(name = "visibility", visibility = ["//lib:missing_group"])
EOF

  local -r targets=(//callers:all //hints //lib //macro //select //starlark:all //visibility)
  local command
  for command in query cquery build; do
    local one=(//callers:one)
    local all=("${targets[@]}")
    if [[ "$command" != build ]]; then
      one=("deps(//callers:one)")
      all=("deps(set(${targets[*]}))")
    fi
    bazel shutdown
    # The second run gets the errors from the warm server.
    for _ in 1 2; do
      rm -f bep.txt
      bazel "$command" --build_event_text_file=bep.txt "${one[@]}" \
          >& "$TEST_log" && fail "expected bazel $command to fail"
      expect_missing_targets_in_bep //lib:missing
    done
    for _ in 1 2; do
      rm -f bep.txt
      bazel "$command" --keep_going --build_event_text_file=bep.txt "${all[@]}" \
          >& "$TEST_log" && fail "expected bazel $command to fail"
      expect_missing_targets_in_bep //lib:missing //lib:missing_actual \
          //lib:missing_aspect_tool //lib:missing_condition //lib:missing_group \
          //lib:missing_hint //lib:missing_type //macro:macro_missing
    done
  done

  # These stop at the first error.
  expect_build_reports_missing_target //lib:missing_aspect_tool //starlark:aspect_same_package
  expect_build_reports_missing_target //lib:missing_aspect_tool //starlark:aspect_other_package
  expect_build_reports_missing_target //lib:missing_condition //select
  expect_build_reports_missing_target //lib:missing_hint //hints
  expect_build_reports_missing_target //lib:missing_type //starlark:toolchain
  expect_build_reports_missing_target //lib:missing_type_actual //resolve:resolve_alias
  expect_build_reports_missing_target //lib:missing_type_actual \
      --keep_going //resolve:resolve_alias

  # These labels are only on the command line, or only targets and aspects on the command line refer
  # to them.
  expect_build_reports_missing_target //lib:missing_aspect_type \
      --aspects=//starlark:defs.bzl%toolchain_aspect //lib
  expect_build_reports_missing_target //lib:missing_platform \
      --platforms=//lib:missing_platform //resolve
  expect_build_reports_missing_target //lib:missing_host_platform \
      --host_platform=//lib:missing_host_platform //resolve
  expect_build_reports_missing_target //lib:missing_constraint \
      --platforms=//platforms:constraint //resolve
  expect_build_reports_missing_target //lib:missing_constraint \
      --keep_going //resolve:platform_transition
  expect_build_reports_missing_target //lib:missing_setting //resolve:setting_transition
  expect_build_reports_missing_target //lib:missing_setting \
      --keep_going //resolve:setting_transition_dep
  expect_build_reports_missing_target //lib:missing_constraint \
      --extra_execution_platforms=//platforms:constraint //resolve
  expect_build_reports_missing_target //lib:missing_flag \
      --platforms=//platforms:flag //resolve
  expect_build_reports_missing_target //lib:missing_exec_platform \
      --extra_execution_platforms=//lib:missing_exec_platform //resolve
  expect_build_reports_missing_target //lib:missing_toolchain \
      --extra_toolchains=//lib:missing_toolchain //resolve
  expect_build_reports_missing_target //lib:missing_impl \
      --extra_toolchains=//resolve:toolchain //resolve

  # These find the missing targets in other ways than the queries above.
  local query
  for query in 'deps(//callers:one, 1)' 'rdeps(//callers:one + //callers:two, //lib)'; do
    rm -f bep.txt
    bazel query --keep_going --build_event_text_file=bep.txt "$query" \
        >& "$TEST_log" && fail "expected bazel query to fail"
    expect_missing_targets_in_bep //lib:missing
  done
}

function test_residue_in_run_bep(){
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = 'arg',
    srcs = ['arg.sh'],
)
EOF

  cat > a/arg.sh <<'EOF'
#!/usr/bin/env bash

COUNTER=1
for i in "$@"; do
  echo "ARG $COUNTER": $i;
  COUNTER=$(($COUNTER+1))
done
EOF

  chmod +x a/arg.sh
  bazel run --experimental_run_bep_event_include_residue=true \
   --build_event_json_file=bep.json //a:arg -- 'arg1' 'arg2' \
    >&"$TEST_log" || fail "run failed"

  expect_log "ARG 1: arg1"
  expect_log "ARG 2: arg2"

  ls >& "$TEST_log"
  cat bep.json >> "$TEST_log"

  expect_log "execRequest"
  expect_log "argv"
  expect_log "arg1"
  expect_log "arg2"
}

function test_no_residue_in_run_bep(){
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = 'arg',
    srcs = ['arg.sh'],
)
EOF

  cat > a/arg.sh <<'EOF'
#!/usr/bin/env bash

COUNTER=1
for i in "$@"; do
  echo "ARG $COUNTER": $i;
  COUNTER=$(($COUNTER+1))
done
EOF

  chmod +x a/arg.sh
  bazel run --build_event_json_file=bep.json \
  --experimental_run_bep_event_include_residue=false //a:arg -- \
    'arg1' 'arg2' \
    >&"$TEST_log" || fail "run failed"

  expect_log "ARG 1: arg1"
  expect_log "ARG 2: arg2"

  ls >& "$TEST_log"
  cat bep.json >> "$TEST_log"

  expect_log "//a:arg"
  expect_log "execRequest"
  expect_log "argv"
  expect_log "REDACTED"
  expect_not_log "arg1"
  expect_not_log "arg2"
}


function test_residue_in_run_test_bep(){
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(
    name = 'arg',
    srcs = ['arg_test.sh'],
)
EOF

  cat > a/arg_test.sh <<'EOF'
#!/usr/bin/env bash

COUNTER=1
for i in "$@"; do
  echo "ARG $COUNTER": $i;
  (( COUNTER++ ))
done
EOF

  chmod +x a/arg_test.sh
  bazel run --experimental_run_bep_event_include_residue=true \
   --build_event_json_file=bep.json //a:arg -- 'arg1' 'arg2' \
    >&"$TEST_log" || fail "run failed"

  expect_log "ARG 1: arg1"
  expect_log "ARG 2: arg2"

  ls >& "$TEST_log"
  cat bep.json >> "$TEST_log"

  expect_log "execRequest"
  expect_log "argv"
  expect_log "arg1"
  expect_log "arg2"
}

function test_no_residue_in_run_test_bep(){
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(
    name = 'arg',
    srcs = ['arg_test.sh'],
)
EOF

  cat > a/arg_test.sh <<'EOF'
#!/usr/bin/env bash

COUNTER=1
for i in "$@"; do
  echo "ARG $COUNTER": $i;
  (( COUNTER++ ))
done
EOF

  chmod +x a/arg_test.sh
  bazel run --build_event_json_file=bep.json \
  --experimental_run_bep_event_include_residue=false //a:arg -- \
    'arg1' 'arg2' \
    >&"$TEST_log" || fail "run failed"

  expect_log "ARG 1: arg1"
  expect_log "ARG 2: arg2"

  ls >& "$TEST_log"
  cat bep.json >> "$TEST_log"

  expect_log "execRequest"
  expect_log "argv"
  expect_log "REDACTED"
  expect_not_log "arg1"
  expect_not_log "arg2"
}

run_suite "Bazel-specific integration tests for the build-event stream"
