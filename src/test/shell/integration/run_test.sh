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
# Integration tests for "bazel run"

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

if is_windows; then
  export LC_ALL=C.utf8
elif is_linux; then
  export LC_ALL=C.UTF-8
else
  export LC_ALL=en_US.UTF-8
fi

#### HELPER FUNCTIONS ##################################################

function write_py_files() {
  add_rules_python "MODULE.bazel"
  mkdir -p py || fail "mkdir py failed"

  cat > py/BUILD <<'EOF'
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_test.bzl", "py_test")

py_binary(
    name = "binary",
    srcs = ["binary.py"],
)
py_test(
    name = "test",
    srcs = ["test.py"],
)
EOF

  echo "print('Hello, Python World!')" >py/py.py
  chmod +x py/py.py

  ln -sf py.py py/binary.py
  ln -sf py.py py/test.py
}

function write_cc_source_files() {
  add_rules_cc MODULE.bazel
  mkdir -p cc
  cat > cc/kitty.cc <<EOF
#include <stdio.h>

int main(void) {
  FILE* f;
  char buf[256];

  f = fopen("cc/hello_kitty.txt", "r");
  if (f == NULL) {
    f = fopen("cc/pussycat.txt", "r");
  }
  if (f == NULL) {
    return 1;
  }

  fgets(buf, 255, f);
  fclose(f);
  printf("%s", buf);
  return 0;
}
EOF

  cat > cc/BUILD <<EOF
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
cc_binary(name='kitty',
          srcs=['kitty.cc'],
          data=glob(['*.txt'], allow_empty = True))
EOF
}

#### TESTS #############################################################

function test_run_py_binary() {
  write_py_files
  bazel run //py:binary >& $TEST_log || fail "Expected success"
  expect_log_once 'Hello, Python World'
}

function test_run_py_test() {
  write_py_files
  bazel run //py:test >& $TEST_log || fail "Expected success"
  expect_log_once 'Hello, Python World'
}

function test_runfiles_present_cc_binary() {
  if is_windows; then
    # TODO(laszlocsomor): fix this test on Windows, and enable it.
    return
  fi
  write_cc_source_files

  cat > cc/hello_kitty.txt <<EOF
Hello, kitty.
EOF

  bazel run --nobuild_runfile_links //cc:kitty > output \
    || fail "${PRODUCT_NAME} run failed."
  assert_contains "Hello, kitty" output || fail "Output is not OK."

  bazel run --nobuild_runfile_links //cc:kitty > output2 \
    || fail "Second ${PRODUCT_NAME} run failed."
  assert_contains "Hello, kitty" output2 || fail "Output is not OK."
}

function test_runfiles_updated_correctly_with_nobuild_runfile_links {
  if is_windows; then
    # TODO(laszlocsomor): fix this test on Windows, and enable it.
    return
  fi
  write_cc_source_files

  cat > cc/hello_kitty.txt <<EOF
Hello, kitty.
EOF

  bazel run --nobuild_runfile_links //cc:kitty > output \
    || fail "${PRODUCT_NAME} run failed."
  assert_contains "Hello, kitty" output || fail "Output is not OK."

  rm cc/hello_kitty.txt
  cat > cc/pussycat.txt <<EOF
A pussycat.
EOF

  bazel run --nobuild_runfile_links //cc:kitty > output \
    || fail "${PRODUCT_NAME} run failed."
  assert_contains "pussycat" output || fail "Output is not OK."
}

function test_run_with_no_build_runfile_manifests {
  write_cc_source_files

  bazel run --nobuild_runfile_manifests //cc:kitty >& $TEST_log && fail "should have failed"
  expect_log_once "--nobuild_runfile_manifests is incompatible with the \"run\" command"
}

function test_script_file_generation {
  if is_windows; then
    # TODO(laszlocsomor): fix this test on Windows, and enable it.
    return
  fi
  add_rules_shell "MODULE.bazel"
  mkdir -p fubar || fail "mkdir fubar failed"
  cat > fubar/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(name = "fubar", srcs = ["fubar.sh"])
EOF
  echo 'for t in "$@"; do echo "arg: $t"; done' > fubar/fubar.sh
  chmod +x fubar/fubar.sh

  bazel run --script_path=$(pwd)/fubar/output.sh //fubar \
     || fail "${PRODUCT_NAME} run failed (--script_path)."
  grep "fubar \"\$\@\"" ./fubar/output.sh \
     || fail "${PRODUCT_NAME} run --script_path output was incorrect."

  $(pwd)/fubar/output.sh a "b c" d > ./fubar/fubar.output \
     || fail "Generated script exited with an error."
  grep "arg: b c" ./fubar/fubar.output \
     || fail "Generated script did not handle arguments correctly."
}

function test_consistent_command_line_encoding {
  local -r arg="äöüÄÖÜß🌱"

  add_rules_shell "MODULE.bazel"
  mkdir -p foo || fail "mkdir foo failed"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_binary(name = "foo", srcs = ["foo.sh"])
sh_test(name = "foo_test", srcs = ["foo.sh"])
EOF
  cat > foo/foo.sh <<EOF
echo "got : \$1"
echo "want: $arg"
test "\$1" = '$arg'
EOF
  chmod +x foo/foo.sh

  bazel run //foo -- "$arg" > $TEST_log 2>&1 \
    || fail "${PRODUCT_NAME} run failed."

  bazel test //foo:foo_test --test_arg="$arg" --test_output=errors \
    || fail "${PRODUCT_NAME} test failed"

  bazel --batch run //foo -- "$arg" > $TEST_log 2>&1 \
    || fail "${PRODUCT_NAME} run failed (--batch)."

  bazel --batch test //foo:foo_test --test_arg="$arg" --test_output=errors \
    || fail "${PRODUCT_NAME} test failed (--batch)"
}

function test_consistent_env_var_encoding {
  local -r env="äöüÄÖÜß🌱"

  add_rules_shell "MODULE.bazel"
  mkdir -p foo || fail "mkdir foo failed"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(
    name = "foo_test",
    srcs = ["foo_test.sh"],
    env = {
        "FIXED_KEY": "fixed_value_$env",
    },
    env_inherit = [
        "INHERITED_KEY",
    ],
)
EOF
  cat > foo/foo_test.sh <<EOF
echo "FIXED_KEY:"
echo "got : \${FIXED_KEY}"
echo "want: fixed_value_$env"
test "\${FIXED_KEY}" = "fixed_value_$env"
echo "INHERITED_KEY:"
echo "got : \${INHERITED_KEY}"
echo "want: inherited_value_$env"
test "\${INHERITED_KEY}" = "inherited_value_$env"
EOF
  chmod +x foo/foo_test.sh

  env INHERITED_KEY="inherited_value_$env" \
    bazel run //foo:foo_test > $TEST_log 2>&1 \
    || fail "${PRODUCT_NAME} run failed."

  env INHERITED_KEY="inherited_value_$env" \
    bazel test //foo:foo_test --test_output=errors \
    || fail "${PRODUCT_NAME} test failed"

  env INHERITED_KEY="inherited_value_$env" \
    bazel --batch test //foo:foo_test --test_output=errors \
    || fail "${PRODUCT_NAME} test failed (--batch)"
}

function test_consistent_working_directory_encoding {
  local -r unicode_string="äöüÄÖÜß🌱"

  add_rules_shell "MODULE.bazel"
  mkdir -p foo || fail "mkdir foo failed"
  cat > foo/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "foo",
    srcs = ["foo.sh"],
)
EOF
  cat > foo/foo.sh <<EOF
echo "        got: \${BUILD_WORKING_DIRECTORY}"
echo "want suffix: /foo/subdir_$unicode_string"
[[ "\${BUILD_WORKING_DIRECTORY}" == *"/foo/subdir_$unicode_string" ]]
EOF
  chmod +x foo/foo.sh

  mkdir -p "foo/subdir_$unicode_string"
  cd "foo/subdir_$unicode_string" || fail "cd foo/subdir_$unicode_string failed"

  bazel run //foo > $TEST_log 2>&1 \
    || fail "${PRODUCT_NAME} run failed."

  bazel --batch run //foo \
    || fail "${PRODUCT_NAME} run failed (--batch)."
}

# Tests bazel run with --color=no on a failed build does not produce color.
function test_no_color_on_failed_run() {
  add_rules_cc MODULE.bazel
  mkdir -p x || fail "mkdir failed"
  echo "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')" > x/BUILD
  echo "cc_binary(name = 'x', srcs = ['x.cc'])" >> x/BUILD
  cat > x/x.cc <<EOF
int main(int, char**) {
  // Missing semicolon
  return 0
}
EOF

  bazel run //x:x &>$TEST_log --color=no && fail "expected failure"
  cat $TEST_log
  # Verify that the failure is a build failure.
  if is_windows; then
    expect_log "missing ';'"
  else
    expect_log "expected .;."
  fi
  # Hack to make up for grep -P not being supported.
  grep $(echo -e '\x1b') $TEST_log && fail "Expected colorless output"
  true
}


function test_no_ansi_stripping_in_stdout_or_stderr() {
  if is_windows; then
    # TODO(laszlocsomor): fix this test on Windows, and enable it.
    return
  fi
  add_rules_cc MODULE.bazel
  mkdir -p x || fail "mkdir failed"
  echo "load('@rules_cc//cc:cc_binary.bzl', 'cc_binary')" > x/BUILD
  echo "cc_binary(name = 'x', srcs = ['x.cc'])" >> x/BUILD
  cat > x/x.cc <<EOF
#include <unistd.h>
#include <stdio.h>
int main(int, char**) {
  fprintf(stderr, "\nRUN START\n");
  const char out[] = {'<', 0x1B, '[', 'a', ',', 0x1B, '[', '1', '>', 0x0A};
  const char err[] = {'<', 0x1B, '[', 'b', ',', 0x1B, '[', '2', '>', 0x0A};
  write(1, out, 10);
  write(2, err, 10);
  return 0;
}
EOF
  out1color=$(mktemp x/XXXXXX)
  out1nocolor=$(mktemp x/XXXXXX)
  out2=$(mktemp x/XXXXXX)
  err1raw_color=$(mktemp x/XXXXXX)
  err1raw_nocolor=$(mktemp x/XXXXXX)
  err1color=$(mktemp x/XXXXXX)
  err1nocolor=$(mktemp x/XXXXXX)
  err2=$(mktemp x/XXXXXX)
  err2raw=$(mktemp x/XXXXXX)


  # TODO(katre): Figure out why progress rate limiting is required for this on darwin.
  add_to_bazelrc common --show_progress_rate_limit=0.03
  bazel run //x:x --color=yes >$out1color 2>$err1raw_color || fail "expected success"
  bazel run //x:x --color=no >$out1nocolor 2>$err1raw_nocolor || fail "expected success"
  echo >> $err1raw_color
  echo >> $err1raw_nocolor

  ${PRODUCT_NAME}-bin/x/x >$out2 2>$err2raw
  echo >> $err2raw

  # Remove the first newline that is printed so that the output of Bazel can be
  # separated from the output of the test binary
  tail -n +2 $err2raw > $err2

  # Extract the binary's stderr from the raw stderr, which also contains bazel's
  # stderr; if present, remove a trailing ^[[0m (reset terminal to defaults).
  bazel_stderr_line_count_color=$(cat $err1raw_color \
    | grep -n 'RUN START' \
    | awk -F ':' '{print $1}')
  start="$bazel_stderr_line_count_color"
  tail -n +$start $err1raw_color | sed -e 's/.\[0m$//' >$err1color

  cat $err1raw_nocolor
  bazel_stderr_line_count_nocolor=$(cat $err1raw_nocolor \
    | grep -n 'RUN START' \
    | awk -F ':' '{print $1}')
  start="$bazel_stderr_line_count_nocolor"
  tail -n +$start $err1raw_nocolor >$err1nocolor

  diff $out1color $out2 >&$TEST_log || fail "stdout with --color=yes differs"
  diff $out1nocolor $out2 >&$TEST_log || fail "stdout with --color=no differs"
  diff $err1color $err2 >&$TEST_log || fail "stderr with --color=yes differs"
  diff $err1nocolor $err2 >&$TEST_log || fail "stderr with --color=no differs"

  rm -rf x
}

# Test for $(location) in args list of sh_binary
function test_location_in_args() {
  add_rules_shell "MODULE.bazel"
  mkdir -p some/testing
  cat > some/testing/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

genrule(
    name = "generated",
    cmd = "echo 2 > $@",
    outs = ["generated.txt"],
)

sh_binary(
    name = "testing",
    srcs = ["test.sh"],
    data = ["data", ":generated"],
    args = ["$(location :data)", "$(location :generated)"],
)
EOF

  cat > some/testing/test.sh <<'EOF'
#!/usr/bin/env bash
set -ex
echo "Got $@"
i=1
for arg in $@; do
  [[ $((i++)) = $(cat $arg) ]]
done
EOF
  chmod +x some/testing/test.sh

  echo "1" >some/testing/data

  # Arguments are only provided through bazel run, we cannot test it
  # with bazel-bin/some/testing/testing
  bazel run --enable_runfiles=yes //some/testing >$TEST_log || fail "Expected success"
  expect_log "Got .*some/testing/data.*some/testing/generated.txt"
}

function test_run_for_alias() {
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(name='a', srcs=['a.sh'])
alias(name='b', actual='a')
EOF

  cat > a/a.sh <<EOF
#!/bin/sh
echo "Dancing with wolves"
exit 0
EOF

  chmod +x a/a.sh
  bazel run //a:b >"$TEST_log" || fail "Expected success"
  expect_log "Dancing with wolves"
}

function test_run_for_custom_executable() {
  mkdir -p a
  if is_windows; then
    local -r IsWindows=True
  else
    local -r IsWindows=False
  fi
  cat > a/x.bzl <<EOF
def _impl(ctx):
    if $IsWindows:
        f = ctx.actions.declare_file("x.bat")
        content = "@if '%1' equ '' (echo Run Forest run) else (echo>%1 Run Forest run)"
    else:
        f = ctx.actions.declare_file("x.sh")
        content = ("#!/bin/sh\n" +
                   "if [ -z \$1 ]; then\\n" +
                   "   echo Run Forest run\\n" +
                   "else\\n" +
                   "   echo Run Forest run > \$1\\n" +
                   "fi")
    ctx.actions.write(f, content, is_executable = True)
    return [DefaultInfo(executable = f)]

my_rule = rule(_impl, executable = True)

def _tool_impl(ctx):
  f = ctx.actions.declare_file("output")
  ctx.actions.run(executable = ctx.executable.tool,
    inputs = [],
    outputs = [f],
    arguments = [f.path]
  )
  return DefaultInfo(files = depset([f]))
my_tool_rule = rule(_tool_impl, attrs = { 'tool' : attr.label(executable = True, cfg = "exec") })
EOF

cat > a/BUILD <<EOF
load(":x.bzl", "my_rule", "my_tool_rule")
my_rule(name = "zzz")
my_tool_rule(name = "kkk", tool = ":zzz")
EOF
  bazel run //a:zzz > "$TEST_log" || fail "Expected success"
  expect_log "Run Forest run"
  bazel build //a:kkk > "$TEST_log" || fail "Expected success"
  grep "Run Forest run" bazel-bin/a/output || fail "Output file wrong"
}

# Integration test for https://github.com/bazelbuild/bazel/pull/8322
# "bazel run" forwards input from stdin to the test binary, to support interactive test re-execution
# (when running browser-based tests) and to support debugging tests.
# See also test_a_test_rule_with_input_from_stdin() in //src/test/shell/integration:test_test
function test_run_a_test_and_a_binary_rule_with_input_from_stdin() {
  if is_windows; then
    # TODO(laszlocsomor): fix this test on Windows, and enable it.
    return
  fi
  add_rules_shell "MODULE.bazel"
  mkdir -p a
  cat > a/BUILD <<'eof'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name = "x", srcs = ["x.sh"])
sh_binary(name = "control", srcs = ["x.sh"])
eof
  cat > a/x.sh <<'eof'
#!/usr/bin/env bash
read -n5 FOO
echo "foo=($FOO)"
eof
  chmod +x a/x.sh
  echo helloworld | bazel run //a:control > "$TEST_log" || fail "Expected success"
  expect_log "foo=(hello)"
  echo hallowelt | bazel run //a:x > "$TEST_log" || fail "Expected success"
  expect_log "foo=(hallo)"
}

function test_default_test_tmpdir() {
  local -r pkg="pkg${LINENO}"
  add_rules_shell "MODULE.bazel"
  mkdir -p ${pkg}
  echo "echo \${TEST_TMPDIR} > ${TEST_TMPDIR}/tmpdir_value" > ${pkg}/write.sh
  chmod +x ${pkg}/write.sh

  cat > ${pkg}/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name="a", srcs=["write.sh"])
EOF

  bazel run //${pkg}:a
  local tmpdir_value
  tmpdir_value="$(cat "${TEST_TMPDIR}/tmpdir_value")"
  expected_prefix="${TEST_TMPDIR}"
  if is_windows; then
    # Work-around replacing the path with a short DOS path.
    tmpdir_value="$(cygpath -m -l "${tmpdir_value}")"
    expected_prefix="${bazel_root}"
  fi
  assert_starts_with "${expected_prefix}/" "${tmpdir_value}"
}

function test_blaze_run_with_custom_test_tmpdir() {
  local -r pkg="pkg${LINENO}"
  mkdir -p ${pkg}
  local tmpdir
  tmpdir="$(mktemp -d)"
  if is_windows; then
    # Translate from `/*` to a windows path.
    tmpdir="$(cygpath -m "${tmpdir}")"
  fi
  # Check that we execute the intended scenario.
  if [[ "${tmpdir}" == "${TEST_TMPDIR}"* ]]; then
    fail "Temp folder potentially overlaps with the exec root"
  fi
  add_rules_shell "MODULE.bazel"
  echo "echo \${TEST_TMPDIR} > ${TEST_TMPDIR}/tmpdir_value" > ${pkg}/write.sh
  chmod +x ${pkg}/write.sh

  cat > ${pkg}/BUILD <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(name="a", srcs=["write.sh"])
EOF

  bazel run --test_tmpdir="${tmpdir}/test_bazel_run_with_custom_tmpdir" //${pkg}:a
  assert_starts_with "${tmpdir}/test_bazel_run_with_custom_tmpdir" "$(cat "${TEST_TMPDIR}/tmpdir_value")"
}

function test_run_binary_with_env_attribute() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p ${pkg}
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = 't',
  srcs = [':t.sh'],
  data = [':t.dat'],
  env = {
    "ENV_A": "not_inherited",
    "ENV_C": "no_surprise",
    "ENV_DATA": "$(location :t.dat)",
  },
)
EOF
  cat > $pkg/t.sh <<'EOF'
#!/bin/sh
env
cat $ENV_DATA
exit 0
EOF
  touch $pkg/t.dat
  chmod +x $pkg/t.sh
  ENV_B=surprise ENV_C=surprise bazel run //$pkg:t > $TEST_log \
      || fail "expected test to pass"
  expect_log "ENV_A=not_inherited"
  expect_log "ENV_B=surprise"
  expect_log "ENV_C=no_surprise"
  expect_log "ENV_DATA=$pkg/t.dat"
}

function test_run_under_script() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p ${pkg}
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = 'greetings',
  srcs = [':greetings.sh'],
)
EOF
  cat > $pkg/greetings.sh <<'EOF'
#!/bin/sh
echo "hello there $@"
EOF
  chmod +x $pkg/greetings.sh
  bazel run --run_under="echo -n 'why ' &&" -- "//$pkg:greetings" friend \
      >$TEST_log || fail "expected test to pass"
  expect_log "why hello there friend"
}

function test_run_under_script_script_path() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "$pkg"
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = 'greetings',
  srcs = [':greetings.sh'],
)
EOF
  cat > "$pkg/greetings.sh" <<'EOF'
#!/bin/sh
echo "hello there $@"
EOF
  chmod +x "$pkg/greetings.sh"
  local script_ext="sh"
  if is_windows; then
    script_ext="bat"
  fi
  bazel run --script_path="${TEST_TMPDIR}/script.${script_ext}" \
      --run_under="echo -n 'why ' &&" \
      -- "//$pkg:greetings" friend \
      >"$TEST_log" || fail "expected build to succeed"
  "${TEST_TMPDIR}/script.${script_ext}" >"$TEST_log" || fail "expected run script to succeed"
  expect_log "why hello there friend"
}

function test_run_under_label() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = 'greetings',
  srcs = ['greetings.sh'],
)

sh_binary(
  name = 'farewell',
  srcs = ['farewell.sh']
)
EOF
  cat > "$pkg/greetings.sh" <<'EOF'
#!/bin/sh
echo "hello there $@"
EOF
  chmod +x "$pkg/greetings.sh"
  cat > "$pkg/farewell.sh" <<'EOF'
#!/bin/sh
echo "goodbye $@"
EOF
  chmod +x "$pkg/farewell.sh"

  bazel run --run_under="//$pkg:greetings friend && unset RUNFILES_MANIFEST_FILE &&" -- "//$pkg:farewell" buddy \
      >$TEST_log || fail "expected test to pass"
  # TODO(https://github.com/bazelbuild/bazel/issues/22148): bazel-team - This is
  # just demonstrating how things are, it's probably not how we want them to be.
  # "unset RUNFILES_MANIFEST_FILE" is necessary because the environment
  # variables set by //pkg:greetings are otherwise passed to //pkg:farewell and
  # break its runfiles discovery.
  expect_log "hello there friend && unset RUNFILES_MANIFEST_FILE && .*bin/$pkg/farewell${EXE_EXT} buddy"
  expect_not_log "goodbye"
}

function test_run_test_without_matching_test_toolchain_fails() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")

constraint_setting(name = "flavor")

constraint_value(
    name = "target_flavor",
    constraint_setting = ":flavor",
)

# No registered execution platform satisfies the constraints of this platform,
# so tests built for it can't be executed.
platform(
    name = "target_platform",
    constraint_values = [":target_flavor"],
    parents = ["${default_host_platform}"],
)

sh_test(
    name = "greeting_test",
    srcs = ["greeting_test.sh"],
)
EOF
  cat > "$pkg/greeting_test.sh" <<'EOF'
#!/bin/sh
echo "hello from test"
EOF
  chmod +x "$pkg/greeting_test.sh"

  bazel run --platforms="//$pkg:target_platform" "//$pkg:greeting_test" >$TEST_log 2>&1 \
      && fail "expected run to fail"
  expect_log "No matching toolchain found for type .*//tools/test:default_test_toolchain_type, which is required to run tests for target platform //$pkg:target_platform"
  expect_not_log "hello from test"

  bazel run --incompatible_bazel_run_on_host --platforms="//$pkg:target_platform" \
      "//$pkg:greeting_test" >$TEST_log 2>&1 && fail "expected run to fail"
  expect_log "No matching toolchain found for type .*//tools/test:default_test_toolchain_type, which is required to run tests for target platform //$pkg:target_platform"
  expect_not_log "hello from test"
}

function test_run_under_command_change_preserves_cache() {
  if is_windows; then
    echo "This test requires --run_under to be able to run echo."
    return
  fi

  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load(":defs.bzl", "my_rule")
my_rule(
  name = "my_rule",
)
EOF
  cat > "$pkg/defs.bzl" <<'EOF'
def _my_rule_impl(ctx):
  print("my_rule is being analyzed")
  out = ctx.actions.declare_file(ctx.label.name)
  ctx.actions.write(out, "echo -n world", is_executable = True)
  return [DefaultInfo(executable = out)]

my_rule = rule(
  implementation = _my_rule_impl,
  executable = True,
)
EOF

  bazel run "${pkg}:my_rule" >$TEST_log 2>&1 \
   || fail "expected run to pass"
  expect_log "my_rule is being analyzed"
  expect_not_log "hello"
  expect_log "world"

  bazel run --run_under="echo -n hello &&" "${pkg}:my_rule" >$TEST_log 2>&1 \
   || fail "expected run to pass"
  expect_not_log "my_rule is being analyzed"
  expect_log "hello"
  expect_log "world"
}

# Sets up a package with a host and a target platform that differ in a custom
# "flavor" constraint, a --run_under target that reports the flavor it was
# built for, a binary and tests. A custom test toolchain allows tests built
# for the target platform to run on the host platform.
function setup_run_on_host_pkg() {
  local -r pkg="$1"
  add_rules_shell "MODULE.bazel"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load(":analysis_marker.bzl", "analysis_marker")

constraint_setting(name = "flavor")

constraint_value(
    name = "host_flavor",
    constraint_setting = ":flavor",
)

constraint_value(
    name = "target_flavor",
    constraint_setting = ":flavor",
)

platform(
    name = "host_platform",
    constraint_values = [":host_flavor"],
    parents = ["@bazel_tools//tools:host_platform"],
)

platform(
    name = "target_platform",
    constraint_values = [":target_flavor"],
    parents = ["@bazel_tools//tools:host_platform"],
)

toolchain(
    name = "host_test_toolchain",
    exec_compatible_with = [":host_flavor"],
    target_compatible_with = [":target_flavor"],
    toolchain = "@bazel_tools//tools/test:empty_toolchain",
    toolchain_type = "@bazel_tools//tools/test:default_test_toolchain_type",
)

config_setting(
    name = "is_host",
    constraint_values = [":host_flavor"],
)

sh_binary(
    name = "runner",
    srcs = select({
        ":is_host": ["host_runner.sh"],
        "//conditions:default": ["target_runner.sh"],
    }),
    data = [":runner_marker"],
)

analysis_marker(name = "runner_marker")

sh_binary(
    name = "farewell",
    srcs = ["farewell.sh"],
)

sh_test(
    name = "greeting_test",
    srcs = ["greeting_test.sh"],
)

sh_test(
    name = "target_only_test",
    srcs = ["greeting_test.sh"],
    exec_group_compatible_with = {"test": [":target_flavor"]},
)

alias(
    name = "alias_to_test",
    actual = ":greeting_test",
)

alias(
    name = "alias_to_alias",
    actual = ":alias_to_test",
)

alias(
    name = "host_alias",
    actual = ":host_platform",
)
EOF
  # Reports every configuration in which the --run_under target is analyzed.
  cat > "$pkg/analysis_marker.bzl" <<'EOF'
def _analysis_marker_impl(ctx):
    print("analyzed " + ctx.label.name)
    return []

analysis_marker = rule(implementation = _analysis_marker_impl)
EOF
  for platform in host target; do
    cat > "$pkg/${platform}_runner.sh" <<EOF
#!/bin/sh
echo "runner built for the ${platform} platform"
# Let the wrapped target find its own runfiles. A test is run from its runfiles
# tree and has to keep using the runfiles location set up by the test runner.
if [ -z "\${TEST_SRCDIR:-}" ]; then
  unset RUNFILES_DIR
  unset RUNFILES_MANIFEST_FILE
fi
exec "\$@"
EOF
    chmod +x "$pkg/${platform}_runner.sh"
  done
  cat > "$pkg/farewell.sh" <<'EOF'
#!/bin/sh
echo "goodbye"
EOF
  chmod +x "$pkg/farewell.sh"
  cat > "$pkg/greeting_test.sh" <<'EOF'
#!/bin/sh
echo "hello from test"
EOF
  chmod +x "$pkg/greeting_test.sh"
}

function test_run_on_host_run_under_for_binary() {
  local -r pkg="pkg${LINENO}"
  setup_run_on_host_pkg "$pkg"
  local -r flags=(
    "--host_platform=//$pkg:host_platform"
    "--platforms=//$pkg:target_platform"
    "--run_under=//$pkg:runner"
  )

  bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:farewell" \
      >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the host platform"
  expect_log "goodbye"
  # The --run_under target is built in the exec configuration for the host
  # platform rather than in the target configuration.
  [[ ! -e "bazel-bin/$pkg/runner" ]] \
      || fail "--run_under target was built in the target configuration"

  bazel run "${flags[@]}" --noincompatible_bazel_run_on_host "//$pkg:farewell" \
      >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the target platform"
  expect_log "goodbye"
  [[ -e "bazel-bin/$pkg/runner" ]] \
      || fail "--run_under target was not built in the target configuration"
}

function test_run_on_host_test_exec_platform() {
  local -r pkg="pkg${LINENO}"
  setup_run_on_host_pkg "$pkg"
  # Register the target platform as the preferred execution platform, as a
  # remote execution setup would. The host platform is always registered last.
  local -r flags=(
    "--host_platform=//$pkg:host_platform"
    "--platforms=//$pkg:target_platform"
    "--extra_execution_platforms=//$pkg:target_platform"
    "--extra_toolchains=//$pkg:host_test_toolchain"
    "--run_under=//$pkg:runner"
    # The test runner looks for the --run_under target in the runfiles tree of
    # the test, which isn't created on Windows by default.
    "--enable_runfiles"
  )

  # Switching from a build to a run with the same flags re-analyzes the test
  # for the host platform.
  bazel build "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:greeting_test" \
      >$TEST_log || fail "expected build to succeed"

  # The test exec group is resolved to the host platform and the --run_under
  # target the test depends on is built for it. Aliases to tests keep the test
  # configuration, so the same applies to them.
  for target in greeting_test alias_to_alias; do
    bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:$target" \
        >$TEST_log 2>&1 || fail "expected run of $target to succeed"
    expect_log "runner built for the host platform"
    expect_log "hello from test"
    # The top-level --run_under target shares its configuration with the test's
    # dependency on it, so it is only analyzed in one new configuration.
    [[ ! -e "bazel-bin/$pkg/runner" ]] \
        || fail "--run_under target was built in the target configuration"
    [[ $(grep -c "analyzed runner_marker" $TEST_log) -le 1 ]] \
        || fail "--run_under target was analyzed in more than one configuration"
  done

  # Repeating a run doesn't analyze anything again.
  bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:greeting_test" \
      >$TEST_log 2>&1 || fail "expected run to succeed"
  expect_log "(0 packages loaded, 0 targets configured)"

  # The test exec group is resolved to the first registered execution platform
  # and the --run_under target is also built in the target configuration.
  bazel run "${flags[@]}" --noincompatible_bazel_run_on_host "//$pkg:greeting_test" \
      >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the target platform"
  expect_log "hello from test"
  [[ -e "bazel-bin/$pkg/runner" ]] \
      || fail "--run_under target was not built in the target configuration"
}

function test_run_on_host_rejects_incompatible_host_platform() {
  local -r pkg="pkg${LINENO}"
  setup_run_on_host_pkg "$pkg"
  local -r flags=(
    "--host_platform=//$pkg:host_platform"
    "--platforms=//$pkg:target_platform"
    "--extra_execution_platforms=//$pkg:target_platform"
    "--extra_toolchains=//$pkg:host_test_toolchain"
  )

  bazel run "${flags[@]}" --noincompatible_bazel_run_on_host "//$pkg:target_only_test" \
      >$TEST_log 2>&1 || fail "expected run to succeed"
  expect_log "hello from test"

  # The test action can only be executed on the target platform.
  bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:target_only_test" \
      >$TEST_log 2>&1 && fail "expected run to fail"
  expect_log "executes tests on the host platform //$pkg:host_platform, which doesn't satisfy the execution constraints of the \"test\" exec group of //$pkg:target_only_test"
  expect_not_log "hello from test"

  # Only `bazel run` executes the test on the host platform.
  bazel test "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:target_only_test" \
      >$TEST_log 2>&1 || fail "expected test to pass"

  # The host platform doesn't satisfy the execution constraints even if it is
  # also the target platform.
  bazel run "${flags[@]}" --incompatible_bazel_run_on_host \
      "--platforms=//$pkg:host_platform" "//$pkg:target_only_test" \
      >$TEST_log 2>&1 && fail "expected run to fail"
  expect_log "executes tests on the host platform //$pkg:host_platform, which doesn't satisfy the execution constraints of the \"test\" exec group of //$pkg:target_only_test"
  expect_not_log "hello from test"
}

function test_run_on_host_host_platform_alias() {
  local -r pkg="pkg${LINENO}"
  setup_run_on_host_pkg "$pkg"
  local -r flags=(
    "--host_platform=//$pkg:host_alias"
    "--platforms=//$pkg:target_platform"
    "--extra_execution_platforms=//$pkg:target_platform"
    "--extra_toolchains=//$pkg:host_test_toolchain"
    "--run_under=//$pkg:runner"
    "--enable_runfiles"
    "--incompatible_bazel_run_on_host"
  )

  # The host platform is resolved through its alias both for the test's
  # dependency on the --run_under target and for the top-level target.
  bazel run "${flags[@]}" "//$pkg:greeting_test" >$TEST_log 2>&1 \
      || fail "expected run to succeed"
  expect_log "runner built for the host platform"
  expect_log "hello from test"
  [[ $(grep -c "analyzed runner_marker" $TEST_log) -eq 1 ]] \
      || fail "--run_under target was not analyzed in exactly one configuration"

  bazel run "${flags[@]}" "//$pkg:farewell" >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the host platform"
  expect_log "goodbye"
}

function test_run_on_host_aspect_on_run_under_target() {
  local -r pkg="pkg${LINENO}"
  setup_run_on_host_pkg "$pkg"
  cat > "$pkg/defs.bzl" <<'EOF'
MarkerInfo = provider(fields = ["markers"])

def _marker_aspect_impl(target, ctx):
    print("marker_aspect applied to " + target.label.name)
    marker = ctx.actions.declare_file(target.label.name + ".marker")
    ctx.actions.write(marker, "")
    transitive = []
    for name in dir(ctx.rule.attr):
        value = getattr(ctx.rule.attr, name)
        for dep in value if type(value) == "list" else [value]:
            if type(dep) == "Target" and MarkerInfo in dep:
                transitive.append(dep[MarkerInfo].markers)
    markers = depset([marker], transitive = transitive)
    return [
        MarkerInfo(markers = markers),
        OutputGroupInfo(markers = markers),
    ]

marker_aspect = aspect(
    implementation = _marker_aspect_impl,
    attr_aspects = ["*"],
)
EOF
  local -r flags=(
    "--host_platform=//$pkg:host_platform"
    "--platforms=//$pkg:target_platform"
    "--extra_execution_platforms=//$pkg:target_platform"
    "--extra_toolchains=//$pkg:host_test_toolchain"
    "--run_under=//$pkg:runner"
    "--enable_runfiles"
    "--aspects=//$pkg:defs.bzl%marker_aspect"
    "--output_groups=+markers"
  )

  # The aspect reaches the --run_under target through the test's dependency on
  # it, which isn't a top-level target of a build.
  bazel build "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:greeting_test" \
      >$TEST_log 2>&1 || fail "expected build to succeed"
  [[ $(grep -c "marker_aspect applied to runner$" $TEST_log) -eq 1 ]] \
      || fail "aspect was not propagated to the --run_under target of the test"

  # The top-level aspect on the --run_under target and the one propagated from
  # the test are the same aspect application in the exec configuration for the
  # host platform.
  bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:greeting_test" \
      >$TEST_log 2>&1 || fail "expected run to succeed"
  expect_log "runner built for the host platform"
  [[ $(grep -c "marker_aspect applied to runner$" $TEST_log) -eq 1 ]] \
      || fail "aspect was not applied to the --run_under target exactly once"
  [[ -e "bazel-bin/$pkg/greeting_test.marker" ]] \
      || fail "aspect was not applied to the target to run"
  [[ ! -e "bazel-bin/$pkg/runner.marker" ]] \
      || fail "aspect was applied to the --run_under target in the target configuration"

  # The same applies to the --run_under target of a non-test target.
  bazel run "${flags[@]}" --incompatible_bazel_run_on_host "//$pkg:farewell" \
      >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the host platform"
  [[ -e "bazel-bin/$pkg/farewell.marker" ]] \
      || fail "aspect was not applied to the target to run"
  [[ ! -e "bazel-bin/$pkg/runner.marker" ]] \
      || fail "aspect was applied to the --run_under target in the target configuration"

  bazel run "${flags[@]}" --noincompatible_bazel_run_on_host "//$pkg:farewell" \
      >$TEST_log || fail "expected run to succeed"
  expect_log "runner built for the target platform"
  [[ -e "bazel-bin/$pkg/runner.marker" ]] \
      || fail "aspect was not applied to the --run_under target in the target configuration"
}

function test_run_on_host_run_under_label_for_test_target() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_binary(
  name = 'runner',
  srcs = ['runner.sh'],
)

sh_test(
  name = 'greeting_test',
  srcs = ['greeting_test.sh'],
)

alias(
  name = 'alias_to_test',
  actual = ':greeting_test',
)

alias(
  name = 'alias_to_alias',
  actual = ':alias_to_test',
)
EOF
  cat > "$pkg/runner.sh" <<'EOF'
#!/bin/sh
echo "running under runner"
exec "$@"
EOF
  chmod +x "$pkg/runner.sh"
  cat > "$pkg/greeting_test.sh" <<'EOF'
#!/bin/sh
echo "hello from test"
EOF
  chmod +x "$pkg/greeting_test.sh"

  for target in greeting_test alias_to_alias; do
    # The test runner looks for the --run_under target in the runfiles tree of
    # the test, which isn't created on Windows by default.
    bazel run --incompatible_bazel_run_on_host --enable_runfiles \
        --run_under="//$pkg:runner" "//$pkg:$target" \
        >$TEST_log || fail "expected run of $target to succeed"
    expect_log "running under runner"
    expect_log "hello from test"

    # The test action runs the --run_under target it depends on. The top-level
    # --run_under target shares its configuration with that dependency and thus
    # isn't built in the target configuration, where it would go unused.
    [[ ! -e "bazel-bin/$pkg/runner${EXE_EXT}" ]] \
        || fail "--run_under target was built in the target configuration for $target"
  done
}

function test_build_id_env_var() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = "foo",
  srcs = ["foo.sh"],
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash
echo build_id=\"${BUILD_ID}\"
EOF

  chmod +x "$pkg/foo.sh"
  bazel run "//$pkg:foo" --build_event_text_file=bep.txt >& "$TEST_log" || fail "run failed"
  cat "$TEST_log" | grep "^build_id=" > actual.txt
  cat bep.txt | grep '^  uuid: "' | sed 's/^  uuid: /build_id=/' > expected.txt

  if ! cmp expected.txt actual.txt; then
    fail "BUILD_ID env var not set correctly: expected '$(cat expected.txt)', got '$(cat actual.txt)'"
  fi
}

function test_execroot_env_var() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = "foo",
  srcs = ["foo.sh"],
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash
echo execroot=\"${BUILD_EXECROOT}\"
EOF

  chmod +x "$pkg/foo.sh"
  echo "execroot=\"$(bazel info execution_root)\"" > expected.txt
  bazel run "//$pkg:foo" >& "$TEST_log" || fail "run failed"
  cat "$TEST_log" | grep "^execroot=" > actual.txt

  if ! cmp expected.txt actual.txt; then
    fail "BUILD_EXECROOT env var not set correctly: expected '$(cat expected.txt)', got '$(cat actual.txt)'"
  fi
}

function test_run_env() {
  add_rules_shell "MODULE.bazel"
  add_to_bazelrc "run --run_env=OVERRIDDEN_RUN_ENV=OVERRIDDEN_VALUE_FROM_BAZELRC"
  add_to_bazelrc "run --run_env=FROM_BAZELRC=VALUE_FROM_BAZELRC"
  add_to_bazelrc "run --run_env=FROM_BAZELRC_THEN_UNUSET=VALUE_FROM_BAZELRC"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = "foo",
  srcs = ["foo.sh"],
  env = {
    "FROMBUILD": "1",
    "OVERRIDDEN_RUN_ENV": "2",
  }
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

echo "FROMBUILD: '$FROMBUILD'"
echo "OVERRIDDEN_RUN_ENV: '$OVERRIDDEN_RUN_ENV'"
echo "FROM_BAZELRC: '$FROM_BAZELRC'"
echo "FROM_BAZELRC_THEN_UNUSET: '${FROM_BAZELRC_THEN_UNUSET:=<unset>}'"
echo "RUN_ENV_ONLY: '$RUN_ENV_ONLY'"
echo "EMPTY_RUN_ENV: '$EMPTY_RUN_ENV'"
echo "INHERITED_RUN_ENV: '$INHERITED_RUN_ENV'"
echo "REMOVED_RUN_ENV: '${REMOVED_RUN_ENV:=<unset>}'"
echo "SET_UNSET_SET: '$SET_UNSET_SET'"
EOF

  chmod +x "$pkg/foo.sh"

  INHERITED_RUN_ENV=BAZ REMOVED_RUN_ENV=QUZ bazel run \
      --run_env=OVERRIDDEN_RUN_ENV=FOO \
      --run_env=RUN_ENV_ONLY=BAR \
      --run_env=EMPTY_RUN_ENV= \
      --run_env=INHERITED_RUN_ENV \
      --run_env==REMOVED_RUN_ENV \
      --run_env==FROM_BAZELRC_THEN_UNUSET \
      --run_env=SET_UNSET_SET=set1 \
      --run_env==SET_UNSET_SET \
      --run_env=SET_UNSET_SET=set2 \
      "//$pkg:foo" >"$TEST_log" || fail "expected run to succeed"

  expect_log "FROMBUILD: '1'"
  expect_log "OVERRIDDEN_RUN_ENV: '2'"
  expect_log "FROM_BAZELRC: 'VALUE_FROM_BAZELRC'"
  expect_log "FROM_BAZELRC_THEN_UNUSET: '<unset>'"
  expect_log "RUN_ENV_ONLY: 'BAR'"
  expect_log "EMPTY_RUN_ENV: ''"
  expect_log "INHERITED_RUN_ENV: 'BAZ'"
  expect_log "REMOVED_RUN_ENV: '<unset>'"
  expect_log "SET_UNSET_SET: 'set2'"
}

function test_test_env() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "foo",
  srcs = ["foo.sh"],
  env = {
    "FROMBUILD": "1",
    "OVERRIDDEN_RUN_ENV": "2",
  }
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

echo "FROMBUILD: '$FROMBUILD'"
echo "OVERRIDDEN_TEST_ENV: '$OVERRIDDEN_TEST_ENV'"
echo "TEST_ENV_ONLY: '$TEST_ENV_ONLY'"
echo "EMPTY_TEST_ENV: '$EMPTY_TEST_ENV'"
echo "INHERITED_TEST_ENV: '$INHERITED_TEST_ENV'"
echo "REMOVED_TEST_ENV: '${REMOVED_TEST_ENV:=<unset>}'"
echo "SET_UNSET_SET: '$SET_UNSET_SET'"
EOF

  chmod +x "$pkg/foo.sh"

  INHERITED_TEST_ENV=BAZ REMOVED_TEST_ENV=QUZ bazel run \
      --test_env=OVERRIDDEN_TEST_ENV=FOO \
      --test_env=TEST_ENV_ONLY=BAR \
      --test_env=EMPTY_TEST_ENV= \
      --test_env=INHERITED_TEST_ENV \
      --test_env==REMOVED_TEST_ENV \
      --test_env=SET_UNSET_SET=set1 \
      --test_env==SET_UNSET_SET \
      --test_env=SET_UNSET_SET=set2 \
      "//$pkg:foo" >"$TEST_log" || fail "expected run to succeed"

  expect_log "FROMBUILD: '1'"
  expect_log "OVERRIDDEN_TEST_ENV: 'FOO'"
  expect_log "TEST_ENV_ONLY: 'BAR'"
  expect_log "EMPTY_TEST_ENV: ''"
  expect_log "INHERITED_TEST_ENV: 'BAZ'"
  # --test_env==NAME is specified to only remove previous --test_env uses for
  # NAME, it doesn't remove the NAME from the environment when running the test
  # non-hermetically via bazel run.
  expect_log "REMOVED_TEST_ENV: 'QUZ'"
  expect_log "SET_UNSET_SET: 'set2'"
}

# Test that --run_env does not apply when running a test. Note that this may or
# may not be desired, but it is the current behavior.
function test_run_and_test_env() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_test.bzl", "sh_test")

sh_test(
  name = "foo",
  srcs = ["foo.sh"],
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

echo "INHERITED_TEST_ENV: '$INHERITED_TEST_ENV'"
echo "INHERITED_RUN_ENV: '$INHERITED_RUN_ENV'"
echo "FIXED_TEST_AND_RUN_ENV: '$FIXED_TEST_AND_RUN_ENV'"
echo "FIXED_TEST_ENV: '$FIXED_TEST_ENV'"
echo "FIXED_RUN_ENV: '${FIXED_RUN_ENV:=<unset>}'"
EOF

  chmod +x "$pkg/foo.sh"

  INHERITED_TEST_ENV=inherited INHERITED_RUN_ENV=inherited bazel run \
      --test_env=INHERITED_TEST_ENV \
      --run_env=INHERITED_TEST_ENV=run \
      --run_env=INHERITED_RUN_ENV \
      --test_env=INHERITED_RUN_ENV=test \
      --test_env=FIXED_TEST_AND_RUN_ENV=test \
      --run_env=FIXED_TEST_AND_RUN_ENV=run \
      --test_env=FIXED_TEST_ENV=test \
      --run_env==FIXED_TEST_ENV \
      --run_env=FIXED_RUN_ENV=run \
      --test_env==FIXED_RUN_ENV \
      "//$pkg:foo" >"$TEST_log" || fail "expected run to succeed"

  expect_log "INHERITED_TEST_ENV: 'inherited'"
  expect_log "INHERITED_RUN_ENV: 'test'"
  expect_log "FIXED_TEST_AND_RUN_ENV: 'test'"
  expect_log "FIXED_TEST_ENV: 'test'"
  expect_log "FIXED_RUN_ENV: '<unset>'"
}

function test_run_env_script_path() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = "foo",
  srcs = ["foo.sh"],
  env = {
    "FROMBUILD": "1",
    "OVERRIDDEN_RUN_ENV": "2",
  }
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

echo "FROMBUILD: '$FROMBUILD'"
echo "OVERRIDDEN_RUN_ENV: '$OVERRIDDEN_RUN_ENV'"
echo "RUN_ENV_ONLY: '$RUN_ENV_ONLY'"
EOF

  chmod +x "$pkg/foo.sh"

  bazel run --script_path=script.bat --run_env=OVERRIDDEN_RUN_ENV=FOO --run_env=RUN_ENV_ONLY=BAR "//$pkg:foo" || fail "expected run to succeed"

  ./script.bat >"$TEST_log" || fail "expected script to succeed"

  expect_log "FROMBUILD: '1'"
  expect_log "OVERRIDDEN_RUN_ENV: '2'"
  expect_log "RUN_ENV_ONLY: 'BAR'"
}

function test_run_in_cwd() {
  add_rules_shell "MODULE.bazel"
  local -r pkg="pkg${LINENO}"
  mkdir -p "${pkg}"
  cat > "$pkg/BUILD" <<'EOF'
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
  name = "foo",
  srcs = ["foo.sh"],
)
EOF
  cat > "$pkg/foo.sh" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

echo "Running in $(pwd)"
if [ -f "bar.txt" ]; then
  echo "BAR_TXT"
fi
EOF

  cd "$pkg" || fail "cd $pkg failed"
  chmod +x "foo.sh"
  touch "bar.txt"

  bazel run "//$pkg:foo" >& "$TEST_log" || fail "bazel run without --run_in_cwd failed"
  expect_not_log "BAR_TXT"
  expect_not_log "Running in $(pwd)"

  bazel run --run_in_cwd "//$pkg:foo" >& "$TEST_log" || fail "bazel run with --run_in_cwd failed"
  expect_log "BAR_TXT"
  expect_log "Running in $(pwd)"
}

# Usage: assert_starts_with PREFIX STRING_TO_CHECK.
# Asserts that `$1` is a prefix of `$2`.
function assert_starts_with() {
  if [[ "${2}" != "${1}"* ]]; then
    fail "${2} does not start with ${1}"
  fi
}

run_suite "'${PRODUCT_NAME} run' integration tests"
