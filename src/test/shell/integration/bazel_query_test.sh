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
# bazel_query_test.sh: integration tests for bazel query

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
  add_to_bazelrc "build --package_path=%workspace%"
  add_bazel_skylib "MODULE.bazel"
  add_rules_shell "MODULE.bazel"
}

function tear_down() {
  bazel shutdown
}

#### TESTS #############################################################

function test_does_not_fail_horribly() {
  rm -rf peach
  mkdir -p peach
  cat > peach/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='brighton', deps=[':harken'])
sh_library(name='harken')
EOF

  bazel query 'deps(//peach:brighton)' > $TEST_log

  expect_log "//peach:brighton"
  expect_log "//peach:harken"
}

function test_output_to_file() {
  rm -rf peach
  mkdir -p peach
  cat > peach/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='brighton', deps=[':harken'])
sh_library(name='harken')
EOF

  bazel query 'deps(//peach:brighton)' --output_file=$TEST_log > $TEST_TMPDIR/query_stdout

  expect_log "//peach:brighton"
  expect_log "//peach:harken"

  assert_equals "" "$(<$TEST_TMPDIR/query_stdout)"
}

function test_parallel_streamed_proto_matches_serial() {
  rm -rf peach
  mkdir -p peach
  cat > peach/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='target_0')
EOF
  local i previous
  for i in {1..100}; do
    previous=$((i - 1))
    echo "sh_library(name='target_${i}', deps=[':target_${previous}'])" >> peach/BUILD
  done

  local serial_output="$TEST_TMPDIR/streamed_proto_serial"
  local parallel_output="$TEST_TMPDIR/streamed_proto_parallel"
  local direct_output="$TEST_TMPDIR/streamed_proto_direct"
  local query_stdout="$TEST_TMPDIR/streamed_proto_stdout"

  # 101 results exercise two full 50-target chunks and a trailing partial chunk.
  bazel query 'deps(//peach:target_100)' \
      --output=streamed_proto --order_output=full > "$serial_output"
  bazel query 'deps(//peach:target_100)' \
      --output=streamed_proto --order_output=full \
      --experimental_parallel_streamed_proto_output > "$parallel_output"
  cmp "$serial_output" "$parallel_output" || fail "Parallel streamed proto output differed"

  bazel query 'deps(//peach:target_100)' \
      --output=streamed_proto --order_output=full \
      --experimental_parallel_streamed_proto_output \
      --output_file="$direct_output" > "$query_stdout"
  assert_equals "" "$(<"$query_stdout")"
  cmp "$serial_output" "$direct_output" || fail "Direct streamed proto output differed"
}

function test_invalid_query_fails_parsing() {
  bazel query 'deps("--bad_target_name_from_bad_script")' >& "$TEST_log" \
    && fail "Expected failure"
  expect_log "target literal must not begin with (-)"
}

function test_visibility_affects_xml_output() {
  rm -rf kiwi
  mkdir -p kiwi

  cat > kiwi/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='kiwi', visibility=['//visibility:private'])
EOF
  bazel query --output=xml '//kiwi:kiwi' > output_private

  cat > kiwi/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='kiwi', visibility=['//visibility:public'])
EOF
  bazel query --output=xml '//kiwi:kiwi' > output_public

  cat > kiwi/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='kiwi')
EOF
  bazel query --output=xml '//kiwi:kiwi' > output_none

  cmp output_private output_public && fail "visibility does not affect XML output"
  cmp output_none output_private && fail "visibility does not affect XML output"
  cmp output_none output_public && fail "visibility does not affect XML output"

  assert_contains "//kiwi:kiwi" output_private
  assert_contains "//kiwi:kiwi" output_public
  assert_contains "//kiwi:kiwi" output_none

  assert_contains "//visibility:private" output_private
  assert_contains "//visibility:public" output_public
  assert_not_contains "//visibility:private" output_none
  assert_not_contains "//visibility:public" output_none
}

function test_visibility_affects_proto_output() {
  rm -rf kiwi
  mkdir -p kiwi

  cat > kiwi/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='kiwi', visibility=['//visibility:private'])
EOF
  bazel query --output=proto '//kiwi:kiwi' > output_private

  cat > kiwi/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='kiwi', visibility=['//visibility:public'])
EOF
  bazel query --output=proto '//kiwi:kiwi' > output_public

  # There is no check for unspecified visibility because proto output format
  # adds every attribute to the output, regardless of whether they are specified
  # or have the default value

  cmp output_private output_public && fail "visibility does not affect proto output"

  assert_contains "//kiwi:kiwi" output_private
  assert_contains "//kiwi:kiwi" output_public

  assert_contains "//visibility:private" output_private
  assert_contains "//visibility:public" output_public
}

function make_depth_tests() {
  rm -rf depth
  rm -rf depth2
  mkdir -p depth depth2 || die "Could not create test directory"
  cat > "depth/BUILD" <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(name = 'one', srcs = ['one.sh'], deps = [':two'])
sh_library(name = 'two', srcs = ['two.sh'],
           deps = [':div2', ':three', '//depth2:three'])
sh_library(name = 'three', srcs = ['three.sh'], deps = [':four'])
sh_library(name = 'four', srcs = ['four.sh'], deps = [':div2', ':five'])
sh_library(name = 'five', srcs = ['five.sh'])
sh_library(name = 'div2', srcs = ['two.sh'])
EOF

  cat  > depth2/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'three', srcs = ['three.sh'])
EOF

  touch depth/{one,two,three,four,five}.sh depth2/three.sh
  chmod a+x depth/*.sh depth2/*.sh
}

# Running a deps query twice should return results in the same order
# if output is sorted, otherwise just the same results.
function assert_depth_query_idempotence() {
  order_results="$1"
  if $order_results ; then
    order_output_arg=--order_output=auto
    universe_arg=""
  else
    order_output_arg=--order_output=no
    universe_arg=--universe_scope=//depth:*
  fi
  make_depth_tests
  last_log="$TEST_log.last"
  for run in {1..5}; do
    # Only compare the output stream with the query results.
    mv -f $TEST_log $last_log
    bazel query 'deps(//depth:one, 4)' $order_output_arg $universe_arg \
        > $TEST_log || fail "Expected success"
    if [ $run -gt 1 ]; then
      if $order_results ; then
        diff $TEST_log $last_log || \
            fail "Lines differed between query results: $last_log"
      else
        diff <(sort $TEST_log) <(sort $last_log) || \
            fail "Lines differed between sorted query results"
      fi
    fi
  done
  rm -f $last_log || die "Could not remove $last_log"
}

function test_depth_query_idempotence_ordered() {
  assert_depth_query_idempotence true
}

function test_depth_query_idempotence_unordered() {
  assert_depth_query_idempotence false
}

function test_universe_scope_with_without_star() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't mkdir"
  cat > foo/BUILD << EOF || fail "Couldn't write BUILD"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'foo')
EOF
  bazel query --order_output=no \
      --universe_scope=//foo/... '//foo:BUILD' >& $TEST_log ||
      fail "Expected success"
  # This is documenting current behavior, rather than enforcing a contract. For
  # performance and code simplicity, we return targets if their package was
  # loaded, so //foo:BUILD exists as a target (although its deps and rdeps are
  # unknown).
  expect_log "//foo:BUILD"
  bazel query --order_output=no \
      --universe_scope=//foo/...:* '//foo:BUILD' >& $TEST_log ||
      fail "Expected success"
  expect_log "//foo:BUILD"
}

function test_outside_universe_ok() {
  rm -rf foo
  rm -rf bar
  mkdir -p foo bar || fail "Couldn't mkdir"
  cat > foo/BUILD << EOF || fail "Couldn't write BUILD"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'foo', deps = ['//bar:bar'])
EOF
  cat <<'EOF' > bar/BUILD || fail "Couldn't write BUILD"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'bar')
sh_library(name = 'dep')
sh_library(name = 'top', deps = [':dep'])
EOF
  bazel query --order_output=no \
      --universe_scope=//foo/...:* 'allrdeps(//bar:BUILD)' >& $TEST_log ||
      fail "Expected success"
  # This is documenting current behavior, rather than enforcing a contract. See
  # corresponding comment in test_universe_scope_with_without_star.
  expect_log "//bar:BUILD"
  bazel query --order_output=no \
      --universe_scope=//foo/...:* 'allrdeps(//bar:dep)' >& $TEST_log ||
      fail "Expected success"
  # This is documenting current behavior, rather than enforcing a contract. See
  # corresponding comment in test_universe_scope_with_without_star. In this
  # case, even though we return //bar:dep, we do not see its rdep //bar:top.
  expect_log "//bar:dep"
  expect_not_log "//bar:top"
}

# Since all targets in deps(..., n) are accessible n steps away, none should
# have a minrank greater than n.
function test_minrank_le_depth_bound() {
  make_depth_tests
  for depth in {5..0}; do
    bazel query "deps(//depth:one, $depth)" --output=minrank > $TEST_log \
      || fail "Expected success"
    for rank in $(cut -d' ' -f 1 $TEST_log); do
      [ $rank -le $depth ] || fail "Expected max minrank of $depth, was $rank"
    done
  done
}

function test_starlark_dep_in_sky_query() {
  rm -rf foo
  rm -rf bar
  mkdir -p foo bar || fail "Couldn't make directories"
  echo 'load("//bar:fakerule.bzl", "const")' > foo/BUILD || fail "Couldn't write"
  touch bar/BUILD || fail "Couldn't touch bar/BUILD"
  echo 'const = 2' > bar/fakerule.bzl || fail "Couldn't write fakerule"
  bazel query --universe_scope=//foo/...:* --order_output=no \
      'rbuildfiles(bar/fakerule.bzl)' >& $TEST_log || fail "Expected success"
  expect_log_once "//foo:BUILD"
  expect_not_log "//bar:BUILD"
  expect_not_log "fakerule\.bzl"
}

function test_starlark_regular_file_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "baz" > "foo/baz.bzl" || fail "Couldn't create baz.bzl"
  cat > foo/BUILD << EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = ["baz.bzl"])
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_symlink_source_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "moo" > "foo/moo" || fail "Couldn't create moo"
  ln -s "$PWD/foo/moo" "foo/baz.bzl" && [[ -f foo/baz.bzl ]] || fail "Couldn't create baz.bzl symlink"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = ["baz.bzl"])
EOF

  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_symlink_target_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "baz" > "foo/baz.bzl" || fail "Couldn't create baz.bzl"
  ln -s "$PWD/foo/baz.bzl" "foo/Moo.java" && [[ -f foo/Moo.java ]] || fail "Couldn't create Moo.java symlink"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = ["Moo.java"])
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_glob_regular_file_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "baz" > "foo/baz.bzl" || fail "Couldn't create baz.bzl"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["*.bzl"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_glob_symlink_source_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "moo" > "foo/moo" || fail "Couldn't create moo"
  ln -s "$PWD/foo/moo" "foo/baz.bzl" && [[ -f foo/baz.bzl ]] || fail "Couldn't create baz.bzl symlink"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["*.bzl"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_glob_symlink_target_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo || fail "Couldn't make directories"
  echo "baz" > "foo/baz.bzl" || fail "Couldn't create baz.bzl"
  ln -s "$PWD/foo/baz.bzl" "foo/Moo.java" && [[ -f foo/Moo.java ]] || fail "Couldn't create Moo.java symlink"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["*.java"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_recursive_glob_regular_file_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo/bar || fail "Couldn't make directories"
  echo "baz" > "foo/bar/baz.bzl" || fail "Couldn't create baz.bzl"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["**/*.bzl"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/bar/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_recursive_glob_symlink_source_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo/bar || fail "Couldn't make directories"
  echo "moo" > "foo/moo" || fail "Couldn't create moo"
  ln -s "$PWD/foo/moo" "foo/bar/baz.bzl" && [[ -f foo/bar/baz.bzl ]] || fail "Couldn't create baz.bzl symlink"
  cat > foo/BUILD<<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["**/*.bzl"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/bar/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_recursive_glob_symlink_target_not_included_in_rbuildfiles() {
  rm -rf foo
  mkdir -p foo/bar || fail "Couldn't make directories"
  echo "baz" > "foo/bar/baz.bzl" || fail "Couldn't create baz.bzl"
  ln -s "$PWD/foo/bar/baz.bzl" "foo/Moo.java" && [[ -f foo/Moo.java ]] || fail "Couldn't create Moo.java symlink"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "foo", srcs = glob(["**/*.java"]))
EOF
  bazel query --universe_scope=//foo/...:* --order_output=no \
    'rbuildfiles(foo/bar/baz.bzl)' >& $TEST_log || fail "Expected success"
  expect_not_log "//foo:BUILD"
  # TODO(bazel-team): Remove this once test clean-up is automated.
  # Clean up after ourselves.
  rm -rf foo
}

function test_starlark_subdir_dep_in_sky_query() {
  rm -rf foo
  mkdir -p foo bar/baz || fail "Couldn't make directories"
  echo 'load("//bar:baz/fakerule.bzl", "const")' > foo/BUILD || fail "Couldn't write"
  touch bar/BUILD || fail "Couldn't touch bar/BUILD"
  echo 'const = 2' > bar/baz/fakerule.bzl || fail "Couldn't write fakerule"
  bazel query --universe_scope=//foo/...:* --order_output=no \
      'rbuildfiles(bar/baz/fakerule.bzl)' >& $TEST_log || fail "Expected success"
  expect_log_once "//foo:BUILD"
  expect_not_log "//bar:BUILD"
  expect_not_log "fakerule\.bzl"
}

function test_parent_independent_of_child() {
  rm -rf foo
  mkdir -p foo/subdir || fail "Couldn't make directories"
  cat > foo/BUILD <<EOF || fail "Couldn't write"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "sh", data = glob(["**"]))
EOF
  touch foo/subdir/BUILD || fail "Couldn't touch foo/subdir/BUILD"
  bazel query --universe_scope=//foo/...:* --order_output=no \
      'rbuildfiles(foo/subdir/BUILD)' >& $TEST_log || fail "Expected success"
  expect_log_once "//foo/subdir:BUILD"
  expect_not_log "//foo:BUILD"
}

function test_does_not_fail_horribly_with_file() {
  rm -rf peach
  mkdir -p peach
  cat > peach/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='brighton', deps=[':harken'])
sh_library(name='harken')
EOF

  echo "deps(//peach:brighton)" > query_file
  bazel query --query_file=query_file > $TEST_log

  expect_log "//peach:brighton"
  expect_log "//peach:harken"
}

function test_location_output_not_allowed_with_buildfiles_or_loadfiles() {
  rm -rf foo
  mkdir -p foo
  cat > foo/bzl.bzl <<EOF
x = 2
EOF
  cat > foo/BUILD <<EOF
load('//foo:bzl.bzl', 'x')
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='foo')
EOF

  bazel query 'buildfiles(//foo)' >& $TEST_log || fail "Expected success"
  expect_log "//foo:bzl.bzl"
  bazel query 'loadfiles(//foo)' >& $TEST_log || fail "Expected success"
  expect_log "//foo:bzl.bzl"
  bazel query --output=location '//foo' >& $TEST_log || fail "Expected success"
  expect_log "//foo:foo"

  local expected_error_msg="Query expressions involving 'buildfiles' or 'loadfiles' cannot be used with --output=location"
  local expected_exit_code=2
  for query_string in 'buildfiles(//foo)' 'loadfiles(//foo)'
  do
    bazel query --output=location "$query_string" >& $TEST_log \
        && fail "Expected failure"
    exit_code=$?
    expect_log "$expected_error_msg"
    assert_equals "$expected_exit_code" "$exit_code"
  done
}

function test_location_output() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='foo')
EOF

  bazel query --output=location '//foo' >& $TEST_log || fail "Expected success"
  expect_log "${TEST_TMPDIR}/.*/foo/BUILD"
  expect_log " sh_library rule"
  expect_log "//foo:foo"
}

function test_location_output_relative_locations() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='foo')
EOF

  bazel query --output=location --relative_locations '//foo' >& $TEST_log || fail "Expected success"
  # Query with --relative_locations should not show full path
  expect_not_log "${TEST_TMPDIR}/.*/foo/BUILD"
  expect_log "^foo/BUILD"
  expect_log " sh_library rule"
  expect_log "//foo:foo"
}

function test_location_output_display_full_kind() {
  is_bazel || return 0

  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell///shell:sh_library.bzl", "sh_library")
sh_library(name='foo')
EOF

  bazel query --output=location \
      --output:display_full_kind \
      '//foo' >& $TEST_log || fail "Expected success"
  expect_log "@@rules_shell+//shell/private:sh_library.bzl%sh_library rule"
  expect_log "//foo:foo"
}
function test_location_output_source_files() {
  add_rules_python "MODULE.bazel"
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load('@rules_python//python:py_binary.bzl', 'py_binary')

py_binary(
  name = "main",
  srcs = ["main.py"],
)
EOF
  touch foo/main.py || fail "Could not touch foo/main.py"

  # Check that Bazel displays the location of line 1 of the actual source file
  bazel query \
    --output=location \
    '//foo:main.py' >& $TEST_log || fail "Expected success"
  expect_log "source file //foo:main.py"
  expect_log "^${TEST_TMPDIR}/.*/foo/main.py:1:1"
  expect_not_log "^${TEST_TMPDIR}/.*/foo/BUILD:[0-9]*:[0-9]*"

  # Location should still be affected by relative_locations flag to display the
  # relative location of the source file
  bazel query \
    --output=location \
    --relative_locations \
    '//foo:main.py' >& $TEST_log || fail "Expected success"
  expect_log "source file //foo:main.py"
  expect_log "^foo/main.py:1:1"
  expect_not_log "^${TEST_TMPDIR}/.*/foo/main.py:1:1"
}

function test_proto_output_source_files() {
  add_rules_python "MODULE.bazel"
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load('@rules_python//python:py_binary.bzl', 'py_binary')

py_binary(
  name = "main",
  srcs = ["main.py"],
)
EOF
  touch foo/main.py || fail "Could not touch foo/main.py"

  # Force a C locale to ensure that grep matches the characters byte-by-byte
  # even though the proto file is not valid UTF-8.
  LC_CTYPE=C bazel query --output=proto \
    '//foo:main.py' >& $TEST_log || fail "Expected success"

  LC_CTYPE=C expect_log "${TEST_TMPDIR}/.*/foo/main.py:1:1" $TEST_log
  LC_CTYPE=C expect_not_log "${TEST_TMPDIR}/.*/foo/BUILD:[0-9]*:[0-9]*" $TEST_log
}

function test_xml_output() {
  is_bazel || return 0
  add_rules_python "MODULE.bazel"
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell///shell:sh_library.bzl", "sh_library")

sh_library(name = "main")
EOF
  touch foo/main.py || fail "Could not touch foo/main.py"

  bazel query --output=xml \
    '//foo:main' >& $TEST_log || fail "Expected success"
  expect_log "<rule class=\"sh_library\""
  expect_log "location=\"${TEST_TMPDIR}/.*/foo/BUILD:[0-9]*:[0-9]*"
}

function test_xml_output_display_full_kind() {
  is_bazel || return 0
  add_rules_python "MODULE.bazel"
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")

sh_library(name = "main")
EOF

  bazel query --output=xml \
    --output:display_full_kind \
    '//foo:main' >& $TEST_log || fail "Expected success"
  expect_log "<rule class=\"@@rules_shell+//shell/private:sh_library.bzl%sh_library\""
  expect_log "location=\"${TEST_TMPDIR}/.*/foo/BUILD:[0-9]*:[0-9]*"
}

function test_xml_output_source_files() {
  add_rules_python "MODULE.bazel"
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load('@rules_python//python:py_binary.bzl', 'py_binary')

py_binary(
  name = "main",
  srcs = ["main.py"],
)
EOF
  touch foo/main.py || fail "Could not touch foo/main.py"

  bazel query --output=xml \
    '//foo:main.py' >& $TEST_log || fail "Expected success"
  expect_log "location=\"${TEST_TMPDIR}/.*/foo/main.py:1:1"
  expect_not_log "location=\"${TEST_TMPDIR}/.*/foo/BUILD:[0-9]*:[0-9]*"
}

function test_subdirectory_named_external() {
  mkdir -p foo/external foo/bar
  cat > foo/external/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 't1')
EOF
  cat > foo/bar/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 't2')
EOF

  bazel query foo/... >& $TEST_log || fail "Expected success"
  expect_log "//foo/external:t1"
  expect_log "//foo/bar:t2"
}

function test_buildfiles_with_build_bazel() {
  if [ "${PRODUCT_NAME}" != "bazel" ]; then
    return 0
  fi
  rm -rf foo
  mkdir -p foo
  cat > foo/bzl.bzl <<EOF
x = 2
EOF
  cat > foo/BUILD.bazel <<EOF
load('//foo:bzl.bzl', 'x')
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='foo')
EOF

  bazel query 'buildfiles(//foo)' >& $TEST_log || fail "Expected success"
  expect_log "//foo:bzl.bzl$"
  expect_log "//foo:BUILD.bazel$"
  expect_not_log "//foo:BUILD$"
}

function test_buildfile_in_genquery() {
  mkdir -p papaya
  cat > papaya/BUILD <<EOF
exports_files(['papaya.bzl'])
EOF
  cat > papaya/papaya.bzl <<EOF
foo = 1
EOF
  mkdir -p honeydew
  cat > honeydew/BUILD <<EOF
load('//papaya:papaya.bzl', 'foo')
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='honeydew', deps=[':pineapple'])
sh_library(name='pineapple')
genquery(name='q',
         scope=[':honeydew'],
         strict=0,
         expression='buildfiles(//honeydew:all)')
EOF

  bazel build //honeydew:q >& $TEST_log || fail "Expected success"
  cat bazel-bin/honeydew/q > $TEST_log
  expect_log_once "^//honeydew:BUILD$"
}

function test_genquery_bad_output_formatter() {
  mkdir -p starfruit
  cat > starfruit/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'starfruit')
genquery(name='q',
         scope=['//starfruit'],
         expression='//starfruit',
         opts = ["--output=blargh"],)
EOF

  local expected_error_msg="in genquery rule //starfruit:q: Invalid output format 'blargh'. Valid values are: label, label_kind, build, minrank, maxrank, package, location, graph, xml, proto, streamed_jsonproto, "
  bazel build //starfruit:q >& $TEST_log && fail "Expected failure"
  expect_log "$expected_error_msg"
}

function test_graphless_genquery_somepath_output_in_dependency_order() {
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "c", deps = [":b"])
sh_library(name = "b", deps = [":a"])
sh_library(name = "a")
genquery(name = "somepath",
         scope = ['//foo:c'],
         expression = "somepath(//foo:c, //foo:a)")
genquery(name = "allpaths",
         scope = ['//foo:c'],
         expression = "allpaths(//foo:c, //foo:a)")
EOF

  # Somepath in genquery needs to output in dependency order instead of
  # lexicographical order (which is the default for all other expressions)
  cat > foo/expected_sp_output <<EOF
//foo:c
//foo:b
//foo:a
EOF
  bazel build //foo:somepath >& $TEST_log || fail "Expected success"
  assert_equals "$(cat foo/expected_sp_output)" "$(cat bazel-bin/foo/somepath)"

  # Allpaths in genquery outputs in lexicographical order (just like all other
  # expressions) as the dependency order is not preserved during computation
  # in GraphlessBlazeQueryEnvironment
  cat > foo/expected_ap_output <<EOF
//foo:a
//foo:b
//foo:c
EOF
  bazel build //foo:allpaths >& $TEST_log || fail "Expected success"
  assert_equals "$(cat foo/expected_ap_output)" "$(cat bazel-bin/foo/allpaths)"
}

function test_graphless_query_matches_graphless_genquery_output() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
filegroup(name = "b", srcs = [":c"])
filegroup(name = "c", srcs = [":a"])
filegroup(name = "a")
genquery(
    name = "q",
    expression = "deps(//foo:b)",
    scope = ["//foo:b"],
)
EOF

  cat > foo/expected_lexicographical_result <<EOF
//foo:a
//foo:b
//foo:c
EOF

  # Genquery uses a graphless blaze environment by default.
  bazel build //foo:q || fail "Expected success"

  bazel query \
      "deps(//foo:b)" | grep foo >& foo/query_output || fail "Expected success"

  # The outputs of graphless query and graphless genquery should be the same and
  # should both be in lexicographical order.
  assert_equals \
      "$(cat foo/expected_lexicographical_result)" "$(cat foo/query_output)"
  assert_equals \
      "$(cat foo/expected_lexicographical_result)" "$(cat bazel-bin/foo/q)"
}

function test_graphless_query_resilient_to_cycles() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "a", deps = [":b"])
sh_library(name = "b", deps = [":c"])
sh_library(name = "c", deps = [":a"])
sh_library(name = "d")
EOF

  for command in \
      "somepath(//foo:a, //foo:c)" \
      "somepath(//foo:a, //foo:d)" \
      "somepath(//foo:c, //foo:d)" \
      "allpaths(//foo:a, //foo:d)" \
      "deps(//foo:a)" \
      "rdeps(//foo:a, //foo:d)" \
      "same_pkg_direct_rdeps(//foo:b)"
  do
    bazel query --experimental_graphless_query=true \
        "$command" || fail "Expected success"
  done
}

# Regression test for https://github.com/bazelbuild/bazel/issues/8582.
function test_rbuildfiles_can_handle_non_loading_phase_edges() {
  mkdir -p foo
  # When we have a package //foo whose BUILD file
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
  # Defines a target //foo:foo, with input file foo/foo.sh,
sh_library(name = 'foo', srcs = ['foo.sh'])
EOF
  # And foo/foo.sh has some initial contents.
  echo "bar" > foo/foo.sh

  # Then `rbuildfiles` correctly thinks //foo "depends" on foo/BUILD,
  bazel query \
    --universe_scope=//foo:foo \
    --order_output=no \
    "rbuildfiles(foo/BUILD)" >& $TEST_log || fail "Expected success"
  expect_log //foo:BUILD
  # And that no package "depends" on foo/foo.sh.
  bazel query \
    --universe_scope=//foo:foo \
    --order_output=no \
    "rbuildfiles(foo/foo.sh)" >& $TEST_log || fail "Expected success"
  expect_not_log //foo:BUILD

  # But then, after we *build* //foo:foo (thus priming the Skyframe graph with
  # a transitive dep path from the input ArtifactValue for foo/foo.sh to the
  # FileStateValue for foo/foo.sh),
  bazel build //foo:foo >& $TEST_log || fail "Expected success"

  # And we modify the contents of foo/foo.sh,
  echo "baz" > foo/foo.sh

  # And we again do a `rbuildfiles(foo/foo.sh)`, Bazel again correctly thinks
  # no package "depends" on foo/foo.sh.
  #
  # Historically, Bazel would crash here because it would first invalidate the
  # UTC of FileStateValue for foo/foo.sh (invalidating the ArtifactValue for
  # foo/foo.sh), and then evaluate the DTC of the *skyquery-land* universe of
  # //foo:foo (*not* evaluating that ArtifactValue), and then observe an rdep
  # edge on the not-done ArtifactValue, and then crash.
  bazel query \
    --universe_scope=//foo:foo \
    --order_output=no \
    "rbuildfiles(foo/foo.sh)" >& $TEST_log || fail "Expected success"
  expect_not_log //foo:BUILD
}

function test_infer_universe_scope_considers_only_target_patterns() {
  # When we have three targets //a:a, //b:b, //c:c, with //b:b depending
  # directly on //a:a, and //c:c depending directly on //b:b.
  mkdir -p a b c
  cat > a/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'a')
EOF
  cat > b/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'b', deps = ['//a:a'])
EOF
  cat > c/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'c', deps = ['//b:b'])
EOF

  # And we run 'bazel query' with both --infer_universe_scope and
  # --order_output=no set (making this invocation eligible for SkyQuery), with
  # a query expression of "allrdeps(//a)",
  bazel query \
    --infer_universe_scope \
    --order_output=no \
    "allrdeps(//a)" >& $TEST_log || fail "Expected success"
  # Then the invocation succeeds (confirming SkyQuery mode was enabled),
  # And also the result contains //a:a
  expect_log //a:a
  # But it does not contain //b:c or //c:c, because they aren't contained in
  # the inferred universe scope.
  expect_not_log //b:b
  expect_not_log //c:c

  # And also, when we run 'bazel clean' (just to be sure, since the semantics
  # of SkyQuery depends on the state of the Bazel server)
  bazel clean >& $TEST_log || fail "Expected success"

  # And then we run 'bazel query' again, with the same options as last time,
  # but this time with a query expression that contains target patterns whose
  # DTC covers //b:b and //c:c too,
  bazel query \
    --infer_universe_scope --order_output=no \
    "allrdeps(//a) ^ deps(//c:c)" >& $TEST_log || fail "Expected success"
  # Then the invocation also succeeds (confirming SkyQuery mode was enabled),
  # But this time the result contains all three targets.
  expect_log //a:a
  expect_log //b:b
  expect_log //c:c
}

function test_bogus_visibility() {
  mkdir -p foo bar || fail "Couldn't make directories"
  cat <<'EOF' > foo/BUILD || fail "Couldn't write BUILD file"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'a', visibility = ['//bad:visibility', '//bar:__pkg__'])
sh_library(name = 'b', visibility = ['//visibility:public'])
sh_library(name = 'c', visibility = ['//bad:visibility'])
EOF
  touch bar/BUILD || fail "Couldn't write BUILD file"
  ! bazel query --keep_going --output=label_kind \
      'visible(//bar:BUILD, //foo:a + //foo:b + //foo:c)' \
      >& "$TEST_log" || fail "Expected failure"
  expect_log "no such package 'bad'"
  expect_log "keep_going specified, ignoring errors. Results may be inaccurate"
  expect_log "sh_library rule //foo:a"
  expect_log "sh_library rule //foo:b"
  expect_not_log "sh_library rule //foo:c"
}

function test_infer_universe_scope_defers_to_universe_scope_value() {
  # When we have two targets, in two different packages, that do not depend on
  # each other,
  mkdir -p a b
  cat  > a/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'a')
EOF
  cat > b/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'b')
EOF

  # And we run 'bazel query' with a --universe_scope value that covers only one
  # of the targets but a query expression that has target patterns for both
  # targets, but also pass --infer_universe_scope,
  bazel query \
    --universe_scope=//a:a \
    --infer_universe_scope \
    --order_output=no \
    "//a:a + //b:b" >& $TEST_log && fail "Expected failure"
  # Then the query invocation fails, because of the missing target, thus
  # verifying that our value of --universe_scope was respected and
  # --infer_universe_scope was ignored.
  expect_log "Evaluation of subquery \"//b:b\" failed"

  # And then, when we run 'bazel clean' (just to be sure, since the semantics
  # of SkyQuery depends on the state of the Bazel server)
  bazel clean >& $TEST_log || fail "Expected success"

  # And we run 'bazel query', this time without setting --universe_scope, but
  # with --infer_universe_scope and the same query expression,
  bazel query \
    --infer_universe_scope \
    --order_output=no \
    "//a:a + //b:b" >& $TEST_log || fail "Expected success"
  # Then the query expression succeeds, because both targets are in the
  # inferred universe.
  expect_log //a:a
  expect_log //b:b
}

function test_query_failure_exit_code_behavior() {
  bazel query //targetdoesnotexist >& "$TEST_log" && fail "Expected failure"
  exit_code="$?"
  assert_equals 7 "$exit_code"
  bazel query --keep_going //targetdoesnotexist >& "$TEST_log" \
      && fail "Expected failure"
  exit_code="$?"
  assert_equals 3 "$exit_code"

  bazel query '$x' >& "$TEST_log" && fail "Expected failure"
  exit_code="$?"
  assert_equals 7 "$exit_code"
  bazel query --keep_going '$x' >& "$TEST_log" && fail "Expected failure"
  exit_code="$?"
  assert_equals 7 "$exit_code"
}

function test_query_environment_keep_going_does_not_fail() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "a", deps = [":b", "//other:doesnotexist"])
sh_library(name = "b")
EOF

  # Ensure that --keep_going works for both graphless and non-graphless blaze
  # query environments for each function.
  for incompatible in "--incompatible" "--noincompatible"
  do
    for command in \
        "somepath(//foo:a, //foo:b)" \
        "deps(//foo:a)" \
        "rdeps(//foo:a, //foo:b)" \
        "allpaths(//foo:a, //foo:b)"
    do
      bazel query "$incompatible"_lexicographical_output --keep_going \
        --output=label_kind "$command" \
        >& "$TEST_log" && fail "Expected failure"
      exit_code="$?"
      assert_equals 3 $exit_code
      expect_log "sh_library rule //foo:a"
      expect_log "sh_library rule //foo:b"
      expect_log "errors were encountered while computing transitive closure"
    done
  done
}

function test_unnecessary_external_workspaces_not_loaded() {
  cat > MODULE.bazel <<'EOF'
local_repository = use_repo_rule("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
local_repository(
    name = "notthere",
    path = "/nope",
)
EOF
  cat > BUILD <<'EOF'
filegroup(
    name = "something",
    srcs = ["@notthere"],
)
EOF
  bazel query '//:*' || fail "Expected success"
}

function test_query_sees_aspect_hints_deps_on_starlark_rule() {
  local package="aspect_hints"
  mkdir -p "${package}"

  cat > "${package}/custom_rule.bzl" <<EOF

def _rule_impl(ctx):
    return []

custom_rule = rule(
    implementation = _rule_impl,
    attrs = {
        "deps": attr.label_list(),
    }
)
EOF

  cat > "${package}/BUILD" <<EOF
load("//${package}:custom_rule.bzl", "custom_rule")

custom_rule(name = "hint")

custom_rule(
    name = "foo",
    deps = [":bar"],
)
custom_rule(
    name = "bar",
    aspect_hints = [":hint"],
)
EOF

  bazel query "somepath(//${package}:foo, //${package}:hint)"  >& $TEST_log \
    || fail "Expected success"

  expect_log "//${package}:hint"
}

function test_same_pkg_direct_rdeps_loads_only_inputs_packages() {
  mkdir -p "pkg1"
  mkdir -p "pkg2"
  mkdir -p "pkg3"

  cat > "pkg1/BUILD" <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "t1", deps = [":t2", "//pkg2:t3"])
sh_library(name = "t2")
EOF

  cat > "pkg2/BUILD" <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "t3")
EOF

  cat > "pkg3/BUILD" <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = "t4", deps = [":t5"])
sh_library(name = "t5")
EOF

  bazel query --experimental_ui_debug_all_events \
     "same_pkg_direct_rdeps(//pkg1:t2+//pkg3:t5)"  >& $TEST_log \
    || fail "Expected success"

  expect_log "Loading package: pkg1"
  expect_log "Loading package: pkg3"
  # For graphless query mode, pkg2 should not be loaded because
  # same_pkg_direct_rdeps only cares about the targets in the same package
  # as its inputs.
  expect_not_log "Loading package: pkg2"
  # the result of "same_pkg_direct_rdeps(//pkg1:t2+//pkg3:t5)"
  expect_log "//pkg1:t1"
  expect_log "//pkg3:t4"
}

function test_basic_query_streamed_jsonproto() {
  local pkg="${FUNCNAME[0]}"
  mkdir -p "$pkg" || fail "mkdir -p $pkg"
  cat > "$pkg/BUILD" <<'EOF'
genrule(
    name = "bar",
    srcs = ["dummy.txt"],
    outs = ["bar_out.txt"],
    cmd = "echo unused > $(OUTS)",
)
genrule(
    name = "foo",
    srcs = ["dummy.txt"],
    outs = ["foo_out.txt"],
    cmd = "echo unused > $(OUTS)",
)
EOF
  bazel query --output=streamed_jsonproto --noimplicit_deps "//$pkg/..." > output 2> "$TEST_log" \
    || fail "Expected success"
  cat output >> "$TEST_log"

  # Verify that the appropriate attributes were included.

  foo_line_number=$(grep -n "foo" output | cut -d':' -f1)
  bar_line_number=$(grep -n "bar" output | cut -d':' -f1)

  foo_ndjson_line=$(sed -n "${foo_line_number}p" output)
  bar_ndjson_line=$(sed -n "${bar_line_number}p" output)

  echo "$foo_ndjson_line" > foo_ndjson_file
  echo "$bar_ndjson_line" > bar_ndjson_file

  assert_contains "\"ruleClass\":\"genrule\"" foo_ndjson_file
  assert_contains "\"name\":\"//$pkg:foo\"" foo_ndjson_file
  assert_contains "\"ruleInput\":\[\"//$pkg:dummy.txt\"\]" foo_ndjson_file
  assert_contains "\"ruleOutput\":\[\"//$pkg:foo_out.txt\"\]" foo_ndjson_file
  assert_contains "echo unused" foo_ndjson_file

  assert_contains "\"ruleClass\":\"genrule\"" bar_ndjson_file
  assert_contains "\"name\":\"//$pkg:bar\"" bar_ndjson_file
  assert_contains "\"ruleInput\":\[\"//$pkg:dummy.txt\"\]" bar_ndjson_file
  assert_contains "\"ruleOutput\":\[\"//$pkg:bar_out.txt\"\]" bar_ndjson_file
  assert_contains "echo unused" bar_ndjson_file
}

function test_query_factored_graph_output() {
  mkdir -p foo
  cat > foo/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = "a1",
    srcs = [
        "a.sh",
    ],
    deps = [
        ":b",
        ":c1",
        ":c2",
    ],
)

sh_binary(
    name = "a2",
    srcs = [
        "a.sh",
    ],
    deps = [
        ":b",
        ":c1",
        ":c2",
    ],
)

sh_binary(
    name = "b",
    srcs = ["b.sh"],
)

sh_binary(
    name = "c1",
    srcs = ["c.sh"],
)

sh_binary(
    name = "c2",
    srcs = ["c.sh"],
)
EOF
  bazel query --output=graph \
      --graph:factored \
      --notool_deps \
      "deps(//foo:a1 + //foo:a2)" > "$TEST_log" \
      || fail "Expected success"
  # Expected factored graph.
  #      (a1,a2)
  #     /   \   \
  #   a.sh   b   (c1,c2)
  #         /     \
  #       b.sh    c.sh
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\"$"
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\" -> \"//foo:a.sh\"$"
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\" -> \"//foo:b\"$"
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\" -> \"//foo:c[12]\\\n//foo:c[12]\"$"
  expect_log "\"//foo:a.sh\"$"
  expect_log "\"//foo:b\"$"
  expect_log "\"//foo:b\" -> \"//foo:b.sh\"$"
  expect_log "\"//foo:b.sh\"$"
  expect_log "\"//foo:c[12]\\\\n//foo:c[12]\" -> \"//foo:c.sh\"$"
  expect_log "\"//foo:c.sh\"$"
}

function test_query_factored_graph_with_cycles_output() {
  mkdir -p foo
  cat > foo/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = "a1",
    srcs = ["a.sh"],
    deps = [
        ":b1",
        ":b2",
    ],
)

sh_binary(
    name = "a2",
    srcs = ["a.sh"],
    deps = [
        ":b1",
        ":b2",
    ],
)

sh_binary(
    name = "b1",
    srcs = ["b.sh"],
    deps = [
        ":c",
    ],
)

sh_binary(
    name = "b2",
    srcs = ["b.sh"],
    deps = [
        ":c",
    ],
)

sh_binary(
    name = "c",
    srcs = ["c.sh"],
    deps = [
        ":d",
    ],
)

sh_binary(
    name = "d",
    srcs = ["d.sh"],
    deps = [
        ":a1",
        ":a2",
    ],
)
EOF
  bazel query --output=graph \
      --graph:factored \
      --notool_deps \
      "allpaths(//foo:d, //foo:c)" > "$TEST_log" \
      || fail "Expected success"

  # Expected factored graph.
  #   (a1,a2) <-
  #      |     |
  #   (b1,b2)  |
  #      |     |
  #     (c)    |
  #      |     |
  #     (d) ----
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\"$"
  expect_log "\"//foo:a[12]\\\\n//foo:a[12]\" -> \"//foo:b[12]\\\n//foo:b[12]\"$"
  expect_log "\"//foo:b[12]\\\\n//foo:b[12]\"$"
  expect_log "\"//foo:b[12]\\\\n//foo:b[12]\" -> \"//foo:c\"$"
  expect_log "\"//foo:c\"$"
  expect_log "\"//foo:c\" -> \"//foo:d\"$"
  expect_log "\"//foo:d\"$"
  expect_log "\"//foo:d\" -> \"//foo:a[12]\\\n//foo:a[12]\"$"
}

function test_query_non_factored_graph_output() {
  mkdir -p foo
  cat > foo/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = "a1",
    srcs = [
        "a.sh",
    ],
    deps = [
        ":b",
        ":c1",
        ":c2",
    ],
)

sh_binary(
    name = "a2",
    srcs = [
        "a.sh",
    ],
    deps = [
        ":b",
        ":c1",
        ":c2",
    ],
)

sh_binary(
    name = "b",
    srcs = ["b.sh"],
)

sh_binary(
    name = "c1",
    srcs = ["c.sh"],
)

sh_binary(
    name = "c2",
    srcs = ["c.sh"],
)
EOF
  bazel query --output=graph \
      --nograph:factored \
      --notool_deps \
      "deps(//foo:a1 + //foo:a2)" >& "$TEST_log" \
      || fail "Expected success"


  # Expected non-factored graph (combination of all the edges below):
  #   a1   a2    a1   a2
  #    \  /        \  /
  #    a.sh          b
  #                 /
  #     a1         b.sh
  #   / a2 \
  #  / /  \ \
  #  c1    c2
  #   \    /
  #    c.sh
  expect_log "\"//foo:a1\"$"
  expect_log "\"//foo:a2\"$"
  expect_log "\"//foo:a1\" -> \"//foo:a.sh\"$"
  expect_log "\"//foo:a2\" -> \"//foo:a.sh\"$"
  expect_log "\"//foo:a.sh\"$"
  expect_log "\"//foo:a1\" -> \"//foo:b\"$"
  expect_log "\"//foo:a2\" -> \"//foo:b\"$"
  expect_log "\"//foo:b\"$"
  expect_log "\"//foo:b\" -> \"//foo:b.sh\"$"

  expect_log "\"//foo:a1\" -> \"//foo:c1\"$"
  expect_log "\"//foo:a1\" -> \"//foo:c2\"$"
  expect_log "\"//foo:a2\" -> \"//foo:c1\"$"
  expect_log "\"//foo:a2\" -> \"//foo:c2\"$"
  expect_log "\"//foo:c1\"$"
  expect_log "\"//foo:c2\"$"
  expect_log "\"//foo:c1\" -> \"//foo:c.sh\"$"
  expect_log "\"//foo:c2\" -> \"//foo:c.sh\"$"
  expect_log "\"//foo:c.sh\"$"
}

function test_proto_non_ascii_attributes() {
  rm -rf foo
  mkdir -p foo
  cat > foo/defs.bzl <<'EOF'
def _impl(ctx): pass
r = rule(
  implementation = _impl,
  attrs = {
    "label": attr.label(),
    "label_keyed_string_dict": attr.label_keyed_string_dict(),
    "label_list": attr.label_list(),
    "output": attr.output(),
    "output_list": attr.output_list(),
    "string": attr.string(),
    "string_dict": attr.string_dict(),
    "string_keyed_label_dict": attr.string_keyed_label_dict(),
    "string_list": attr.string_list(),
    "string_list_dict": attr.string_list_dict(),
  },
)

def test_case(name, with_select):
  def maybe_select(x):
    if with_select:
      return select({"//conditions:default": x})
    return x

  r(
    name = name,
    label = maybe_select("leaf🌱"),
    label_keyed_string_dict = maybe_select({"fire🔥": "ice❄️"}),
    label_list = maybe_select(["star⭐"]),
    output = name + "flower🌸",
    output_list = [name + "party🎉"],
    string = maybe_select("ball⚽"),
    string_dict = maybe_select({"sun☀️": "moon🌙"}),
    string_keyed_label_dict = maybe_select({"heart❤️": "skull💀"}),
    string_list = maybe_select(["rocket🚀"]),
    string_list_dict = maybe_select({"dog🐶": ["cat🐱"]}),
  )
EOF
  cat > foo/BUILD <<'EOF'
load(":defs.bzl", "test_case")
test_case(name = "without_select", with_select = False)
test_case(name = "with_select", with_select = True)
EOF

  declare -a items=("leaf🌱" "fire🔥" "ice❄️" "star⭐" "flower🌸" "party🎉"
    "ball⚽" "sun☀️" "moon🌙" "heart❤️" "skull💀" "rocket🚀" "dog🐶" "cat🐱")

  bazel query --output=proto //foo:without_select >& $TEST_log \
      || fail "Expected success"

  # Force a C locale to ensure that grep matches the Unicode characters
  # byte-by-byte even though the proto file is not valid UTF-8.
  for x in "${items[@]}"; do
    LC_CTYPE=C grep -q "$x" $TEST_log || fail "Expected $x in query output for //foo:without_select"
  done

  bazel query --output=proto //foo:with_select >& $TEST_log \
      || fail "Expected success"

  for x in "${items[@]}"; do
    LC_CTYPE=C grep -q "$x" $TEST_log || fail "Expected $x in query output for //foo:with_select"
  done
}

function test_unicode_query() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<'EOF'
filegroup(name = "äöüÄÖÜß🌱")
EOF

  bazel query --output=label //foo:äöüÄÖÜß🌱 >& $TEST_log || fail "Expected success"
  expect_log "//foo:äöüÄÖÜß🌱"

  echo "//foo:äöüÄÖÜß🌱" > my_query || fail "Could not write my_query"
  # Check that the unicode characters are preserved in the output.
  bazel query --output=proto --query_file=my_query >& $TEST_log || fail "Expected success"
  # Force a C locale to ensure that grep matches the characters byte-by-byte
  # even though the proto file is not valid UTF-8.
  LC_CTYPE=C grep -q "//foo:äöüÄÖÜß🌱" $TEST_log || fail "Expected Unicode target in query output"
}

function test_unicode_query_xml_and_graph() {
  rm -rf foo
  mkdir -p foo
  cat > foo/BUILD <<'EOF'
filegroup(
    name = "äöüÄÖÜß",
    srcs = ["文.txt"],
)
EOF
  touch foo/文.txt

  bazel query --output=xml //foo:äöüÄÖÜß >& $TEST_log || fail "Expected success"
  expect_log '<rule .*name="//foo:äöüÄÖÜß"'
  expect_log '<rule-input name="//foo:文.txt"/>'

  bazel query --output=graph 'deps(//foo:äöüÄÖÜß)' >& $TEST_log \
    || fail "Expected success"
  expect_log '"//foo:äöüÄÖÜß" -> "//foo:文.txt"'
}

function test_label_kind() {
  is_bazel || return 0
  mkdir -p foo bar || fail "Couldn't make directories"
  cat <<'EOF' > foo/BUILD || fail "Couldn't write BUILD file"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
platform(name = 'p')
sh_library(name = 'b')
EOF
  touch bar/BUILD || fail "Couldn't write BUILD file"
  bazel query --output=label_kind \
      '//foo:all' \
      >& "$TEST_log" || fail "Expected success"
  expect_log "sh_library rule //foo:b"
  expect_log "platform rule //foo:p"
}

function test_label_kind_display_full_kind() {
  is_bazel || return 0
  mkdir -p foo bar || fail "Couldn't make directories"
  cat <<'EOF' > foo/BUILD || fail "Couldn't write BUILD file"
load("@rules_shell//shell:sh_library.bzl", "sh_library")
platform(name = 'p')
sh_library(name = 'b')
EOF
  touch bar/BUILD || fail "Couldn't write BUILD file"
  bazel query --keep_going --output=label_kind \
      --output:display_full_kind \
      '//foo:all' \
      >& "$TEST_log" || fail "Expected success"
  # Starlark rules show the full label to the defining bzl file.
  expect_log "@@rules_shell+//shell/private:sh_library.bzl%sh_library rule //foo:b"
  # Native rules only show the name.
  expect_log "platform rule //foo:p"
}

function write_generate_hashes_workspace() {
  mkdir -p hashes
  cat > hashes/repo.bzl <<'EOF2'
def _impl(rctx):
    rctx.file("BUILD", "filegroup(name = 'fg', srcs = ['link.txt'], visibility = ['//visibility:public'])")
    rctx.file("real.txt", "real")
    # Creates an absolute symlink into the output base. The repo rule doesn't declare itself
    # reproducible, so Bazel doesn't make it relative.
    rctx.symlink("real.txt", "link.txt")

symlink_repo = repository_rule(implementation = _impl)

def _local_impl(rctx):
    # Like a toolchain that can't be configured on the host, puts the output base path into an
    # attribute value.
    rctx.file("BUILD", "filegroup(name = 'fg', tags = ['%s'], visibility = ['//visibility:public'])" % rctx.path("."))

local_path_repo = repository_rule(implementation = _local_impl, local = True)
EOF2
  cat >> MODULE.bazel <<'EOF2'
symlink_repo = use_repo_rule("//hashes:repo.bzl", "symlink_repo")
symlink_repo(name = "symlink_repo")
local_path_repo = use_repo_rule("//hashes:repo.bzl", "local_path_repo")
local_path_repo(name = "local_path_repo")
EOF2
  cat > hashes/BUILD <<'EOF2'
filegroup(name = "a", srcs = ["a.txt", ":b"])
filegroup(name = "b", srcs = ["b.txt"])
filegroup(name = "ext", srcs = ["@symlink_repo//:fg", "@local_path_repo//:fg"])
EOF2
  echo a > hashes/a.txt
  echo b > hashes/b.txt
}

function test_generate_hashes() {
  write_generate_hashes_workspace

  bazel query --experimental_generate_hashes '//hashes:a + //hashes:b' > output \
    2> $TEST_log || fail "Expected success"
  assert_equals 2 "$(awk 'END { print NR }' output)"
  grep -Eq '^//hashes:a [0-9a-f]{64}$' output || fail "Unexpected output: $(cat output)"
  grep -Eq '^//hashes:b [0-9a-f]{64}$' output || fail "Unexpected output: $(cat output)"
  cp output before

  # Neither comments in BUILD files nor unrelated files change hashes.
  echo "# comment" >> hashes/BUILD
  echo unrelated > hashes/unrelated.txt
  bazel query --experimental_generate_hashes '//hashes:a + //hashes:b' > output \
    2> $TEST_log || fail "Expected success"
  diff before output || fail "Expected unchanged hashes"

  # A change to a dependency changes the hashes of its dependents only.
  echo changed > hashes/b.txt
  bazel query --experimental_generate_hashes '//hashes:a + //hashes:b' > output \
    2> $TEST_log || fail "Expected success"
  [[ "$(grep //hashes:a before)" != "$(grep //hashes:a output)" ]] \
    || fail "Expected the hash of //hashes:a to change"
  [[ "$(grep //hashes:b before)" != "$(grep //hashes:b output)" ]] \
    || fail "Expected the hash of //hashes:b to change"
}

function test_generate_hashes_build_configuration() {
  mkdir -p hash_config
  cat > hash_config/flags.bzl <<'EOF'
def _impl(ctx):
    return []

string_flag = rule(implementation = _impl, build_setting = config.string(flag = True))
EOF
  cat > hash_config/BUILD <<'EOF'
load(":flags.bzl", "string_flag")
string_flag(name = "mode", build_setting_default = "default")
filegroup(name = "target")
EOF
  cat > hash_config.rc <<'EOF'
common:ci --color=no --repo_env=HASH_CONFIG_CONTEXT
common:ci --//hash_config:mode=before
query:ci --order_output=auto
EOF
  local -a query=(--bazelrc="$PWD/hash_config.rc" query --experimental_generate_hashes
    --config=ci //hash_config:target)
  HASH_CONFIG_CONTEXT=base bazel "${query[@]}" > before 2> "$TEST_log" \
    || fail "Configured query failed"
  expect_log 'Query build configuration digest: [0-9a-f]\{64\}'

  echo '# comment' >> hash_config.rc
  echo 'common:unused --//hash_config:mode=unused' >> hash_config.rc
  echo 'build:unused --//hash_config:mode=build_only' >> hash_config.rc
  echo 'test:unused --define=test_mode=test_only' >> hash_config.rc
  HASH_CONFIG_CONTEXT=head bazel "${query[@]}" > after 2> "$TEST_log" \
    || fail "Configured query failed"
  diff before after || fail "An inactive rc change or inherited CI context changed the hash"

  cp hash_config.rc baseline.rc
  local setting
  for setting in 'common:ci --//hash_config:mode=after' \
      'query:ci --order_output=no' \
      'build:ci --//hash_config:mode=build_only' \
      'test:ci --define=test_mode=test_only'; do
    echo "$setting" >> hash_config.rc
    HASH_CONFIG_CONTEXT=head bazel "${query[@]}" > active 2> "$TEST_log" \
      || fail "Configured query failed"
    if cmp -s after active; then
      fail "Activating $setting did not change the hash"
    fi
    cp baseline.rc hash_config.rc
  done
}

function test_generate_hashes_build_configuration_ignores_backend_flags() {
  mkdir -p hash_config
  echo 'filegroup(name = "target")' > hash_config/BUILD
  # Valid helper paths, scoped to domains that are never used by the query.
  printf '#!/bin/sh\nexit 1\n' > helper
  chmod +x helper

  local platform
  cat > hash_config.rc <<'EOF'
common --color=no
common:ci --config=backend
common:backend --define=mode=before
query:ci --order_output=auto
EOF
  cp hash_config.rc baseline.rc

  # Clear the endpoints on the command line so these tests need no remote services. The query
  # digest is computed from the rc tokens and active config expansions, not these overrides.
  local -a query=(--bazelrc="$PWD/hash_config.rc" query --experimental_generate_hashes
    --config=ci --enable_platform_specific_config --remote_cache= --remote_executor=
    --remote_downloader= //hash_config:target)
  bazel "${query[@]}" > before 2> "$TEST_log" || fail "Baseline query failed"
  grep 'Query build configuration digest:' "$TEST_log" > before.digest
  test -s before.digest || fail "Missing configuration digest"

  for platform in linux macos windows freebsd openbsd; do
    echo "common:$platform" >> hash_config.rc
  done
  bazel "${query[@]}" > empty 2> "$TEST_log" || fail "Query with empty platform section failed"
  grep 'Query build configuration digest:' "$TEST_log" > empty.digest
  diff before.digest empty.digest || fail "Empty platform section changed the configuration digest"
  diff before empty || fail "Empty platform section changed target hashes"
  cp baseline.rc hash_config.rc

  cat >> hash_config.rc <<'EOF'
common --remote_cache=grpc://localhost:12345
common --remote_executor grpc://localhost:12345
common:backend --experimental_remote_downloader grpc://localhost:12345
common:backend --credential_helper example.invalid=%workspace%/helper
common:backend --experimental_credential_helper=other.invalid=%workspace%/helper
build --remote_cache=grpc://localhost:12345
build:backend --remote_executor grpc://localhost:12345
test --remote_downloader=grpc://localhost:12345
test:ci --credential_helper test.invalid=%workspace%/helper
EOF
  for platform in linux macos windows freebsd openbsd; do
    echo "common:$platform --remote_http_cache=grpc://localhost:12345" >> hash_config.rc
    echo "build:$platform --remote_cache=grpc://localhost:12345" >> hash_config.rc
    echo "test:$platform --remote_executor grpc://localhost:12345" >> hash_config.rc
  done
  bazel "${query[@]}" > after 2> "$TEST_log" || fail "Query with backend flags failed"
  grep 'Query build configuration digest:' "$TEST_log" > after.digest
  diff before.digest after.digest || fail "Backend flags changed the configuration digest"
  diff before after || fail "Backend flags changed target hashes"

  # Other options, even those with similar names or values resembling an excluded option,
  # still contribute to the configuration digest.
  echo 'common:backend --remote_cache_async=false' >> hash_config.rc
  bazel "${query[@]}" > changed 2> "$TEST_log" || fail "Query with changed control failed"
  if cmp -s before changed; then
    fail "A non-excluded remote option did not change the hash"
  fi
  echo 'common:backend --remote_default_exec_properties=worker=changed' >> hash_config.rc
  bazel "${query[@]}" > changed-properties 2> "$TEST_log" || fail "Query with exec properties failed"
  if cmp -s changed changed-properties; then
    fail "Changed execution properties did not change the hash"
  fi
  cp baseline.rc hash_config.rc
  echo 'common:backend --define --remote_cache=as-a-value' >> hash_config.rc
  bazel "${query[@]}" > changed 2> "$TEST_log" || fail "Query with flag-like value failed"
  cp baseline.rc hash_config.rc
  echo 'common:backend --define --remote_cache=different-value' >> hash_config.rc
  bazel "${query[@]}" > changed-again 2> "$TEST_log" || fail "Query with changed value failed"
  if cmp -s changed changed-again; then
    fail "A different value of a non-excluded option did not change the hash"
  fi
}

function write_rc_priority_workspace() {
  mkdir -p hash_config
  echo 'filegroup(name = "target")' > hash_config/BUILD
  cat > hash_config/repo.bzl <<'EOF'
def _impl(ctx):
    ctx.file("BUILD", "filegroup(name = %r)" % ctx.getenv("RC_VALUE", "default"))

winner = repository_rule(implementation = _impl)
EOF
  cat >> MODULE.bazel <<'EOF'
winner = use_repo_rule("//hash_config:repo.bzl", "winner")
winner(name = "winner")
EOF
}

# Check which --repo_env won, then record the hash of an unrelated filegroup.
function record_query_result() {
  local output=$1 winner=$2
  cp configs.rc hash_config.rc
  echo "$3" >> hash_config.rc
  shift 3
  bazel --bazelrc="$PWD/hash_config.rc" query "$@" \
    '//hash_config:target + @winner//:all' > hashes.out 2> "$TEST_log" || fail "Query failed"
  grep -q "//:$winner " hashes.out || fail "Expected RC_VALUE=$winner, got $(<hashes.out)"
  grep -E '^//hash_config:target [0-9a-f]{64}$' hashes.out > "$output" || fail "Missing hash"
}

function record_rc_hash() {
  record_query_result "$@" --experimental_generate_hashes
}

function test_generate_hashes_build_configuration_equivalent_configs() {
  write_rc_priority_workspace
  # Query ignores --test_arg, but its value still belongs to the test configuration.
  local arg='--test_arg --enable_platform_specific_config'
  local options="--repo_env RC_VALUE=ci --test_arg bare $arg"
  cat > configs.rc <<EOF
common:ci $options
common:renamed $options
common:cache --remote_cache=
common:args $arg
common:nested --repo_env RC_VALUE=ci --test_arg bare --config=cache --config=args
EOF
  record_rc_hash direct ci "common $options"
  record_rc_hash named ci 'common --config ci'
  record_rc_hash renamed ci 'common --config=renamed'
  record_rc_hash nested ci 'common --config=nested' --config=cache
  record_rc_hash reversed ci 'common --repo_env RC_VALUE=ci --config=args --test_arg bare'
  assert_not_equals "$(<direct)" "$(<reversed)"
  diff direct named || fail "Moving common options into a config changed the hash"
  diff named renamed || fail "Renaming a config changed the hash"
  diff direct nested || fail "Nesting the config with backend flags changed the hash"

  # Only query reads this config. Preserve the operand even though query ignores --test_arg.
  echo 'query --repo_env RC_VALUE=ci --config=ignored' >> configs.rc
  record_rc_hash operand ci "common:ignored $arg"
  record_rc_hash other ci 'common:ignored --test_arg --noenable_platform_specific_config'
  assert_not_equals "$(<operand)" "$(<other)"
}

function test_generate_hashes_build_configuration_mixed_scopes() {
  write_rc_priority_workspace
  cat > configs.rc <<'EOF'
test:ci --repo_env RC_VALUE=test
build:ci --repo_env RC_VALUE=build
query:ci --repo_env RC_VALUE=query
common:ci --repo_env RC_VALUE=common
common:base --repo_env RC_VALUE=common
build:base --repo_env RC_VALUE=build
test:base --repo_env RC_VALUE=test
common:tail --repo_env RC_VALUE=query
common:nested --remote_cache= --config=base
query:nested --config=tail
common:all --config=base --config=tail
EOF
  record_rc_hash mixed query '' --config=ci
  record_rc_hash nested query '' --config=nested
  record_rc_hash all_common query '' --config=all
  record_rc_hash common_selector query 'common --config=ci'
  record_rc_hash query_selector query 'query --config=ci'
  # Only the query activates ci. Its build and test definitions are inactive.
  echo 'build:ci --runs_per_test 2' >> configs.rc
  echo 'test:ci --runs_per_test 3' >> configs.rc
  record_rc_hash inactive query 'query --config=ci'
  diff query_selector inactive || fail "The query selector activated build or test options"
  assert_not_equals "$(<all_common)" "$(<mixed)"
  assert_not_equals "$(<common_selector)" "$(<query_selector)"
  diff mixed nested || fail "Nesting the query options changed the hash"
}

function test_generate_hashes_build_configuration_command_sections() {
  write_rc_priority_workspace
  unset RC_VALUE
  cat > configs.rc <<'EOF'
build --repo_env RC_VALUE=direct_build
test --repo_env RC_VALUE=direct_test
build:build_only --repo_env RC_VALUE=build
test:test_only --repo_env RC_VALUE=test
query:query_only --repo_env RC_VALUE=query
query:hashes --experimental_generate_hashes
build:nested --config=build_only
test:nested --config=test_only
EOF
  # Build and test configs affect the hash without setting RC_VALUE for query.
  local hash=--config=hashes
  record_query_result baseline default '' "$hash"
  record_query_result build_active default '' --config=build_only "$hash"
  record_query_result hash_first default '' "$hash" --config=build_only
  record_query_result test_active default '' "$hash" --config=test_only
  record_query_result query_active query '' "$hash" --config=query_only
  record_rc_hash both default '' --config=build_only --config=test_only
  record_rc_hash nested default '' --config=nested
  assert_not_equals "$(<baseline)" "$(<build_active)"
  assert_not_equals "$(<baseline)" "$(<test_active)"
  assert_not_equals "$(<baseline)" "$(<query_active)"
  diff build_active hash_first || fail "The build config was affected by the query config"
  diff both nested || fail "Nesting the build and test configs changed the hash"

  local section
  for section in build test; do
    echo "$section:$section-twice --runs_per_test 2" >> configs.rc
    echo "query:$section-twice --repo_env RC_VALUE=query" >> configs.rc
    record_rc_hash once default "$section --runs_per_test 1"
    record_rc_hash "$section.hash" default "$section --runs_per_test 2"
    record_rc_hash active default "$section --config=$section-twice"
    diff "$section.hash" active || fail "Activating $section-twice changed the hash"
    if cmp -s once "$section.hash"; then
      fail "Changing $section --runs_per_test did not change the hash"
    fi
  done
  assert_not_equals "$(<build.hash)" "$(<test.hash)"
}

function test_generate_hashes_requires_active_config_definition() {
  cat > configs.rc <<'EOF'
query:outer --config=inner
test:inner --runs_per_test=2
query:cycle --config=cycle
EOF

  # The test command does not expand outer, so it never reaches inner.
  bazel --bazelrc=configs.rc query --experimental_generate_hashes --config=outer //... \
    >& "$TEST_log" && fail "Expected inner to be undefined"
  expect_log "Config value 'inner' is not defined"

  # With hashes off, query must still report the first error.
  bazel --bazelrc=configs.rc query --config=outer --config=cycle //... \
    >& "$TEST_log" && fail "Expected inner to be undefined"
  expect_log "Config value 'inner' is not defined"
}

function test_generate_hashes_build_configuration_alias_priority() {
  mkdir -p hash_config
  cat > hash_config/flavor.bzl <<'EOF'
def _impl(ctx):
    out = ctx.actions.declare_file("flavor.txt")
    ctx.actions.write(out, ctx.build_setting_value)
    return [DefaultInfo(files = depset([out]))]

flavor = rule(implementation = _impl, build_setting = config.string(flag = True))
EOF
  cat > hash_config/BUILD <<'EOF'
load(":flavor.bzl", "flavor")
flavor(name = "mode", build_setting_default = "")
EOF

  # Query parses --order_output as a native option. In build it sets //hash_config:mode.
  local -a args=(--config=first --order_output=no --config=last)
  # A query filename must never activate a config when parsed for build.
  echo //hash_config:mode > ./--config=undefined
  local section rc="$PWD/flavor.rc"
  for section in first last; do
    cat > "$rc" <<EOF
common:first --remote_cache=
common:last --remote_cache=
build --flag_alias=query_file=//hash_config:mode
build --flag_alias=order_output=//hash_config:mode
build:$section --order_output=full
EOF
    bazel --bazelrc="$rc" build "${args[@]}" //hash_config:mode > "$TEST_log" 2>&1 || fail "Build failed"
    cp bazel-bin/hash_config/flavor.txt "$section.value"
    bazel --bazelrc="$rc" query --experimental_generate_hashes "${args[@]}" --query_file --config=undefined \
      > "$section.hash" 2> "$TEST_log" || fail "Query failed"
    grep -qE '^//hash_config:mode [0-9a-f]{64}$' "$section.hash" || fail "Missing hash"
  done

  assert_equals no "$(<first.value)"
  assert_equals full "$(<last.value)"
  if cmp -s first.hash last.hash; then
    fail "The build wrote different flavor.txt contents for the same query hash"
  fi
}

function test_generate_hashes_build_configuration_cli_priority() {
  write_rc_priority_workspace
  cat > configs.rc <<'EOF'
common:first --remote_cache=
common:last --remote_cache=
common:ci --repo_env RC_VALUE=ci
EOF
  local -a cli=(--config=first --repo_env RC_VALUE=bare --config=last)
  record_rc_hash direct bare 'common --repo_env RC_VALUE=ci' "${cli[@]}"
  record_rc_hash from_rc bare 'common --config=ci' "${cli[@]}"
  record_rc_hash cli_first bare 'common:first --config=ci' "${cli[@]}"
  record_rc_hash cli_last ci 'common:last --config=ci' "${cli[@]}"
  record_rc_hash unrelated bare 'common:first --config=ci' --output=label "${cli[@]}"
  assert_not_equals "$(<from_rc)" "$(<cli_first)"
  assert_not_equals "$(<cli_first)" "$(<cli_last)"
  diff cli_first unrelated || fail "An unrelated CLI option changed the hash"
  diff direct from_rc || fail "Equivalent rc options changed the hash"
}

function test_generate_hashes_build_configuration_selector_order() {
  write_rc_priority_workspace
  local section activation last platform
  local bare='--repo_env RC_VALUE=bare' enable=--enable_platform_specific_config
  for section in query build test; do
    # Test inherits build's selectors and can activate configs defined in build.
    case "$section" in
      query) activation=common ;;
      build) activation=test ;;
      test) activation=build ;;
    esac
    echo "common $bare" > configs.rc
    echo 'common:cache --remote_cache=' >> configs.rc
    echo "$section:ci --repo_env RC_VALUE=$section" >> configs.rc
    for platform in linux macos windows freebsd openbsd; do
      echo "$section:$platform --config=ci" >> configs.rc
    done
    last=bare
    if [[ "$section" == query ]]; then last=query; fi
    record_rc_hash named_first bare "$activation --config=ci $bare"
    record_rc_hash named_last "$last" "$activation $bare --config=ci"
    record_rc_hash platform_first bare "$activation --config=cache $enable $bare"
    record_rc_hash platform_last "$last" "$activation $bare $enable --config=cache"
    assert_not_equals "$(<named_first)" "$(<named_last)"
    diff named_first platform_first || fail "The $section platform options should precede $bare"
    diff named_last platform_last || fail "The $section platform options should follow $bare"
  done
}

function test_generate_hashes_build_configuration_rc_import() {
  mkdir -p hash_config
  echo 'filegroup(name = "target")' > hash_config/BUILD
  local -a query=(--bazelrc="$PWD/hash_config.rc" query --experimental_generate_hashes
    //hash_config:target)
  cat > hash_config.rc <<'EOF'
query --color=no
query --order_output=no
EOF
  bazel "${query[@]}" > before 2> "$TEST_log" || fail "Query failed"

  echo 'query --order_output=no' > imported.rc
  cat > hash_config.rc <<'EOF'
query --color=no
import %workspace%/imported.rc
EOF
  bazel "${query[@]}" > after 2> "$TEST_log" || fail "Query with imported rc failed"
  diff before after || fail "Moving an option into an import changed the hash"
}

function test_generate_hashes_build_configuration_platform_priority() {
  mkdir -p hash_config
  echo 'filegroup(name = "target")' > hash_config/BUILD
  echo 'query:ci --noline_terminator_null' > hash_config.rc
  local platform
  for platform in linux macos windows freebsd openbsd; do
    echo "query:$platform --line_terminator_null" >> hash_config.rc
  done
  local -a query=(--bazelrc="$PWD/hash_config.rc" query --experimental_generate_hashes
    //hash_config:target)
  bazel "${query[@]}" --config=ci --enable_platform_specific_config > platform-last 2> "$TEST_log" \
    || fail "Query with platform config last failed"
  bazel "${query[@]}" --enable_platform_specific_config --config=ci > ci-last 2> "$TEST_log" \
    || fail "Query with ci config last failed"

  python3 - <<'PYTHON' || fail "The hash did not follow the active configs' priority"
from pathlib import Path
platform_last = Path("platform-last").read_bytes()
ci_last = Path("ci-last").read_bytes()
assert platform_last.endswith(b"\0") and ci_last.endswith(b"\n")
assert platform_last[:-1] != ci_last[:-1]
PYTHON
}

function test_generate_hashes_provenance() {
  mkdir -p provenance
  cat > provenance/BUILD <<'EOF'
filegroup(name = "root", srcs = [":café"])
filegroup(name = "café", tags = ["original"])
EOF
  local -a query=(query --experimental_generate_hashes //provenance:root)
  bazel "${query[@]}" > provenance/expected 2> "$TEST_log" || fail "Expected a hash"
  cd provenance
  local output="résumé.sdg"
  echo previous > "$output"
  BAZEL_QUERY_HASH_PROVENANCE="$output" BAZEL_QUERY_HASH_PROVENANCE_EDGES=1 \
    bazel "${query[@]}" > actual 2> "$TEST_log" || fail "Expected provenance"
  cmp expected actual || fail "Writing provenance changed the query output"
  sed 's/"original"/"edited"/' BUILD > BUILD.next
  mv BUILD.next BUILD
  BAZEL_QUERY_HASH_PROVENANCE=edited.sdg BAZEL_QUERY_HASH_PROVENANCE_EDGES=0 \
    bazel "${query[@]}" > edited 2> "$TEST_log" || fail "Expected provenance without edges"
  grep -Eq '^//provenance:root [0-9a-f]{64}$' edited || fail "Expected an updated root hash"
  [[ "$(<edited)" != "$(<expected)" ]] || fail "Editing the leaf did not change the root hash"

  python3 - "$output" edited.sdg <<'PYTHON' || fail "Incorrect hash provenance"
import struct
import sys

def read_provenance(path, has_edges):
    with open(path, "rb") as src:
        def uint32():
            return struct.unpack(">I", src.read(4))[0]

        assert src.read(4) == b"SDG1" and uint32() == has_edges and uint32() == 2
        digests, edges = {}, {}
        for _ in range(2):
            label = src.read(uint32()).decode("utf-8")
            assert src.read(1) == b"\x01"
            digests[label] = src.read(32)
            assert len(digests[label]) == 32
            if has_edges:
                edges[label] = [uint32() for _ in range(uint32())]
        assert not src.read(1)
    labels = list(digests)
    return digests, {label: [labels[i] for i in deps] for label, deps in edges.items()}

root, leaf = "@@//provenance:root", "@@//provenance:café"
before, edges = read_provenance(sys.argv[1], True)
after, no_edges = read_provenance(sys.argv[2], False)
assert edges == {root: [leaf], leaf: []} and not no_edges
assert before[root] == after[root] and before[leaf] != after[leaf]
PYTHON
  mkdir destination
  BAZEL_QUERY_HASH_PROVENANCE=destination bazel "${query[@]}" > actual 2> "$TEST_log" \
    || fail "Expected query to succeed when provenance cannot be written"
  [[ -d destination ]] || fail "Writing provenance deleted the destination directory"
  cmp edited actual || fail "A provenance write failure changed the query output"

  BAZEL_QUERY_HASH_PROVENANCE="$output" bazel "${query[@]}" --output_file="$output" \
    > actual 2> "$TEST_log" || fail "Expected query output in the shared destination"
  cmp edited "$output" || fail "Provenance replaced the requested query output"
  [[ ! -s actual ]] || fail "Expected --output_file to capture the query output"
}

function test_generate_hashes_with_target_metadata() {
  mkdir -p hashed_catalog
  cat > hashed_catalog/repo.bzl <<'EOF'
def _impl(rctx):
    fail("unavailable repository")

broken_repo = repository_rule(implementation = _impl)

def _aspect_impl(target, ctx):
    return []

_a = aspect(implementation = _aspect_impl, attrs = {"_tool": attr.label(default = "//hashed_catalog:tool")})

def _rule_impl(ctx):
    return []

with_aspect = rule(implementation = _rule_impl, attrs = {"dep": attr.label(aspects = [_a])})
EOF
  cat >> MODULE.bazel <<'EOF'
broken_repo = use_repo_rule("//hashed_catalog:repo.bzl", "broken_repo")
broken_repo(name = "unavailable_catalog_repo")
EOF
  cat > hashed_catalog/BUILD <<'EOF'
load(":repo.bzl", "with_aspect")
filegroup(name = "tool")
filegroup(name = "leaf")
with_aspect(name = "known", dep = ":leaf", tags = ["catalog-tag"])
filegroup(name = "unknown", srcs = ["@unavailable_catalog_repo//:target"])
EOF
  local -a flags=(--experimental_generate_hashes --output=streamed_jsonproto --keep_going)
  local expr='//hashed_catalog:known + //hashed_catalog:unknown'
  bazel query --experimental_generate_hashes //hashed_catalog:known > known 2> "$TEST_log" \
    || fail "Expected a known hash"
  local digest
  digest="$(awk '{print $2}' known)"
  [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || fail "Invalid digest"
  local status=0
  bazel query "${flags[@]}" "$expr" > snapshot 2> "$TEST_log" || status=$?
  assert_equals 7 "$status"
  assert_equals 2 "$(awk 'END { print NR }' snapshot)"
  grep -F "\"hash\":\"$digest\"" snapshot | grep -F 'catalog-tag' > /dev/null \
    || fail "Missing hash or tags for known rule"
  grep -F '"hash":null' snapshot | grep -F '"name":"//hashed_catalog:unknown"' > /dev/null \
    || fail "Missing metadata for unresolved rule"

  # Binary snapshots use the normal delimited Target records and append field 7 only
  # when a hash exists. Check that the metadata is byte-for-byte unchanged in both cases.
  for rule in known unknown; do
    bazel query --output=streamed_proto "//hashed_catalog:$rule" > "${rule}.pb" 2> "$TEST_log" \
      || fail "Expected metadata for $rule"
  done
  status=0
  bazel query "${flags[@]}" --output=streamed_proto "$expr" > snapshot.pb 2> "$TEST_log" || status=$?
  assert_equals 7 "$status"
  expect_log "Streamed 2 query hash records (1 unknown, $(wc -c < snapshot.pb | tr -d ' ') bytes)"
  python3 - "$digest" <<'PYTHON' || fail "Incorrect binary snapshot"
import sys

def records(path):
    with open(path, "rb") as src:
        while True:
            byte = src.read(1)
            if not byte:
                break
            size = byte[0] & 127
            shift = 7
            while byte[0] & 128:
                byte = src.read(1)
                size |= (byte[0] & 127) << shift
                shift += 7
            record = src.read(size)
            assert len(record) == size
            yield record

known, = records("known.pb")
unknown, = records("unknown.pb")
assert sorted(records("snapshot.pb")) == sorted([known + b"\x3a\x20" + bytes.fromhex(sys.argv[1]), unknown])
PYTHON

  # Restricting the catalog does not change the target hash or drop requested derived attributes.
  bazel query "${flags[@]}" --proto:output_rule_attrs=tags //hashed_catalog:known > filtered \
    2> "$TEST_log" || fail "Expected a filtered catalog"
  bazel query "${flags[@]}" '--proto:output_rule_attrs=tags,$tool,$rule_implementation_hash' \
    //hashed_catalog:known > with_extra 2> "$TEST_log" || fail "Expected explicit attributes"
  python3 - "$digest" <<'PYTHON' || fail "Unexpected hash or attributes"
import json
import sys

for path, names in [("filtered", {"tags"}), ("with_extra", {"tags", "$tool", "$rule_implementation_hash"})]:
    with open(path) as f:
        row = json.load(f)
    assert row["hash"] == sys.argv[1]
    assert {a["name"] for a in row["target"]["rule"]["attribute"]} == names
PYTHON

  # An incomplete target enumeration cannot serve as a snapshot of the requested scope.
  bazel query "${flags[@]}" '//hashed_catalog:known + //no_such_catalog_package:target' \
    > snapshot 2> "$TEST_log" && fail "Expected enumeration failure"
  [[ ! -s snapshot ]] || fail "Wrote a partial catalog"
  bazel query "${flags[@]}" --output=streamed_proto '//hashed_catalog:known + //no_such_catalog_package:target' \
    > snapshot.pb 2> "$TEST_log" && fail "Expected enumeration failure"
  [[ ! -s snapshot.pb ]] || fail "Wrote an incomplete target set"
  expect_not_log "Streamed .* query hash records"
  bazel query "${flags[@]}" --output=streamed_proto //hashed_catalog:known > snapshot.pb 2> "$TEST_log" \
    || fail "Expected a complete binary snapshot"
  expect_log "Streamed 1 query hash records (0 unknown, $(wc -c < snapshot.pb | tr -d ' ') bytes)"
}

function test_generate_hashes_report_overlapping_failures() {
  mkdir -p hash_failures
  cat > hash_failures/repos.bzl <<'EOF'
def _impl(rctx):
    fail("unavailable repository")

broken = repository_rule(implementation = _impl)
EOF
  cat >> MODULE.bazel <<'EOF'
broken = use_repo_rule("//hash_failures:repos.bzl", "broken")
broken(name = "alpha")
broken(name = "beta")
EOF
  cat > hash_failures/BUILD <<'EOF'
filegroup(name = "known")
filegroup(name = "a", srcs = ["@alpha//:first", "@alpha//:second"])
filegroup(name = "b", srcs = ["@beta//:first"])
filegroup(name = "cycle_a", srcs = [":cycle_b", ":a"])
filegroup(name = "cycle_b", srcs = [":cycle_a"])
filegroup(name = "both", srcs = [":cycle_b", ":b"])
EOF
  local -a query=(query --experimental_generate_hashes --keep_going --noshow_progress
    --output=streamed_proto "kind('filegroup rule', //hash_failures:*)")
  local status=0
  bazel "${query[@]}" > snapshot-default.pb 2> "$TEST_log" || status=$?
  assert_equals 7 "$status"
  expect_log "Streamed 6 query hash records (5 unknown"
  expect_not_log "Unknown hash impact of"

  status=0
  bazel "${query[@]}" --experimental_query_hash_failure_impact \
    > snapshot-impact.pb 2> "$TEST_log" || status=$?
  assert_equals 7 "$status"
  expect_log "Streamed 6 query hash records (5 unknown"
  expect_log "Unknown hash impact of @@.*alpha: 4 affected, 3 exclusive"
  expect_log "Unknown hash impact of @@.*beta: 2 affected, 1 exclusive"
  cmp snapshot-default.pb snapshot-impact.pb || fail "Failure impact changed the catalog"
}

function test_generate_hashes_source_directory_children() {
  mkdir -p directory_hashes/tree
  cat > directory_hashes/BUILD.bazel <<'EOF'
filegroup(name = "directory", srcs = ["tree"])
filegroup(name = "files", srcs = glob(["tree/*.txt"]))
EOF
  local command
  local stage
  local target
  local expression='//directory_hashes:directory + //directory_hashes:files'
  for command in query cquery; do
    rm -f directory_hashes/tree/b.txt
    echo original > directory_hashes/tree/a.txt
    for stage in before same edited added; do
      case "$stage" in
        edited) echo edited > directory_hashes/tree/a.txt ;;
        added) echo added > directory_hashes/tree/b.txt ;;
      esac
      bazel "$command" --experimental_generate_hashes "$expression" > "$stage" \
        2> "$TEST_log" || fail "Expected $command to hash the source directory"
      assert_equals 2 "$(awk 'END { print NR }' "$stage")"
    done
    diff <(sort before) <(sort same) || fail "Expected stable $command hashes"
    for target in directory files; do
      local pattern="^//directory_hashes:$target[[:space:]]"
      [[ "$(grep "$pattern" before)" != "$(grep "$pattern" edited)" ]] \
        || fail "Expected $command hash of $target to change after editing a child"
      [[ "$(grep "$pattern" edited)" != "$(grep "$pattern" added)" ]] \
        || fail "Expected $command hash of $target to change after adding a child"
    done
  done
}

function test_generate_hashes_line_terminator_null() {
  write_generate_hashes_workspace

  bazel query --experimental_generate_hashes --line_terminator_null '//hashes:a + //hashes:b' \
    > output 2> $TEST_log || fail "Expected success"
  assert_equals 2 "$(tr -cd '\0' < output | wc -c | tr -d '[:space:]')"
  assert_equals 0 "$(tr -cd '\n' < output | wc -c | tr -d '[:space:]')"
}

function test_generate_hashes_rejects_dependency_filters() {
  write_generate_hashes_workspace

  bazel query --experimental_generate_hashes --noimplicit_deps '//hashes:a' \
    > output 2> $TEST_log && fail "Expected failure"
  expect_log "can't be combined with --noimplicit_deps"
}

function test_generate_hashes_independent_of_output_base() {
  write_generate_hashes_workspace

  bazel --output_base="$TEST_TMPDIR/hashes_ob1" query --experimental_generate_hashes \
    '//hashes:ext' > output1 2> $TEST_log || fail "Expected success"
  bazel --output_base="$TEST_TMPDIR/hashes_ob1" shutdown
  bazel --output_base="$TEST_TMPDIR/other/hashes_ob2" query --experimental_generate_hashes \
    '//hashes:ext' > output2 2> $TEST_log || fail "Expected success"
  bazel --output_base="$TEST_TMPDIR/other/hashes_ob2" shutdown
  find "$TEST_TMPDIR/hashes_ob1/external" -type l -lname "$TEST_TMPDIR/hashes_ob1/*" \
    | grep -q link.txt || fail "Expected an absolute symlink in @symlink_repo"
  diff output1 output2 || fail "Expected the same hashes in different output bases"
}

run_suite "${PRODUCT_NAME} query tests"
