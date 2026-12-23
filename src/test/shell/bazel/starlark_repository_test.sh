#!/usr/bin/env bash
#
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
#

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
  # Disable MSYS path conversion.
  export MSYS2_ARG_CONV_EXCL='*'
  export MSYS_NO_PATHCONV=1
elif is_linux; then
  export LC_ALL=C.UTF-8
else
  export LC_ALL=en_US.UTF-8
fi

source "$(rlocation "io_bazel/src/test/shell/bazel/remote_helpers.sh")" \
  || { echo "remote_helpers.sh not found!" >&2; exit 1; }

# Make sure no repository cache is used in this test
add_to_bazelrc "common --repository_cache="

# Basic test.
function test_macro_local_repository() {
  local repo2="$(mktemp -d "${TEST_TMPDIR}/repo2XXXXXX")"
  touch "${repo2}/REPO.bazel"
  mkdir -p "${repo2}/carnivore"
  cat > "${repo2}/carnivore/BUILD" <<'EOF'
genrule(
    name = "mongoose",
    cmd = "echo 'Tra-la!' | tee $@",
    outs = ["moogoose.txt"],
    visibility = ["//visibility:public"],
)
EOF

  cat > $(setup_module_dot_bazel) <<EOF
ext = use_extension("//:test.bzl", "repo_ext")
use_repo(ext, "endangered")
EOF

  # Empty package for the .bzl file
  echo -n >BUILD

  # Our macro
  cat >test.bzl <<EOF
load("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
def macro(path):
  print('bleh')
  local_repository(name='endangered', path=path)

repo_ext = module_extension(implementation = lambda ctx: macro('$repo2'))
EOF
  mkdir -p zoo
  cat > zoo/BUILD <<'EOF'
genrule(
    name = "ball-pit",
    srcs = ["@endangered//carnivore:mongoose"],
    outs = ["ball-pit.txt"],
    cmd = "cat $< >$@",
)
EOF

  bazel build //zoo:ball-pit >& $TEST_log || fail "Failed to build"
  expect_log "bleh"
  expect_log "Tra-la!"  # Invalidation
  cat bazel-bin/zoo/ball-pit.txt >$TEST_log
  expect_log "Tra-la!"

  bazel build //zoo:ball-pit >& $TEST_log || fail "Failed to build"
  expect_not_log "Tra-la!"  # No invalidation

  # Test invalidation of the WORKSPACE file
  repo2="$(mktemp -d "${TEST_TMPDIR}/repo2XXXXXX")"
  touch "${repo2}/REPO.bazel"
  mkdir -p "${repo2}/carnivore"
  cat > "${repo2}/carnivore/BUILD" <<'EOF'
genrule(
    name = "mongoose",
    cmd = "echo 'Tra-la-la!' | tee $@",
    outs = ["moogoose.txt"],
    visibility = ["//visibility:public"],
)
EOF
  cat >test.bzl <<EOF
load("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
def macro():
  print('blah')
  local_repository(name='endangered', path='$repo2')

repo_ext = module_extension(implementation = lambda ctx: macro())
EOF
  bazel build //zoo:ball-pit >& $TEST_log || fail "Failed to build"
  expect_log "blah"
  expect_log "Tra-la-la!"  # Invalidation
  cat bazel-bin/zoo/ball-pit.txt >$TEST_log
  expect_log "Tra-la-la!"

  bazel build //zoo:ball-pit >& $TEST_log || fail "Failed to build"
  expect_not_log "Tra-la-la!"  # No invalidation
}

function test_starlark_local_repository() {
  local repo2="$(mktemp -d "${TEST_TMPDIR}/repo2XXXXXX")"
  touch "${repo2}/REPO.bazel"
  cat > "${repo2}/BUILD" <<'EOF'
genrule(name='bar', cmd='echo foo | tee $@', outs=['bar.txt'])
EOF

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name='foo', path='$repo2')
EOF

  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.symlink(repository_ctx.path(repository_ctx.attr.path), repository_ctx.path(""))

repo = repository_rule(
    implementation=_impl,
    local=True,
    attrs={"path": attr.string(mandatory=True)})
EOF
  # Need to be in a package
  cat > BUILD

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "foo"
  cat bazel-bin/external/+repo+foo/bar.txt >$TEST_log
  expect_log "foo"
}

function setup_starlark_repository() {
  repo2="$(mktemp -d "${TEST_TMPDIR}/repo2XXXXXX")"
  touch "${repo2}/REPO.bazel" "${repo2}/bar.txt"
  echo "filegroup(name='bar', srcs=['bar.txt'])" > "${repo2}/BUILD"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  # Need to be in a package
  cat > BUILD
}

function test_starlark_flags_affect_repository_rule() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  print("In repo rule: ")
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))

repo = repository_rule(implementation=_impl, local=True)
EOF

  MARKER="<== Starlark flag test ==>"

  bazel build @foo//:bar >& $TEST_log \
    || fail "Expected build to succeed"
  expect_log "In repo rule: " "Did not find repository rule print output"
  expect_not_log "$MARKER" \
      "Marker string '$MARKER' was seen even though \
      --internal_starlark_flag_test_canary wasn't passed"

  # Build with the special testing flag that appends a marker string to all
  # print() calls.
  bazel build @foo//:bar --internal_starlark_flag_test_canary >& $TEST_log \
    || fail "Expected build to succeed"
  expect_log "In repo rule: $MARKER" \
      "Starlark flags are not propagating to repository rule implementation \
      function evaluation"
}

function test_starlark_repository_which_and_execute() {
  setup_starlark_repository

  echo "#!/bin/sh" > bin.sh
  echo "exit 0" >> bin.sh
  chmod +x bin.sh

  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
  bash = repository_ctx.which("bash")
  if bash == None:
    fail("Bash not found!")
  bin = repository_ctx.which("bin.sh")
  if bin == None:
    fail("bin.sh not found!")
  result = repository_ctx.execute([bash, "--version"], 10, {"FOO": "BAR"})
  if result.return_code != 0:
    fail("Non-zero return code from bash: " + str(result.return_code))
  if result.stderr != "":
    fail("Non-empty error output: " + result.stderr)
  print(result.stdout)
repo = repository_rule(implementation=_impl, local=True)
EOF

  # Test we are using the client environment, not the server one
  bazel info &> /dev/null  # Start up the server.

  FOO="BAZ" PATH="${PATH}:${PWD}" bazel build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "version"
}

function test_starlark_repository_execute_stderr() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
  result = repository_ctx.execute([str(repository_ctx.which("bash")), "-c", "echo erf >&2; exit 1"])
  if result.return_code != 1:
    fail("Incorrect return code from bash: %s != 1\n%s" % (result.return_code, result.stderr))
  if result.stdout != "":
    fail("Non-empty output: %s (stderr was %s)" % (result.stdout, result.stderr))
  print(result.stderr)
  repository_ctx.execute([str(repository_ctx.which("bash")), "-c", "echo shhhh >&2"], quiet = False)

repo = repository_rule(implementation=_impl, local=True)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "erf"
  expect_log "shhhh"
}

function test_starlark_repository_execute_env_and_workdir() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
  result = repository_ctx.execute(
    [str(repository_ctx.which("bash")), "-c", "echo PWD=\$PWD TOTO=\$TOTO"],
    1000000,
    { "TOTO": "titi" },
    working_directory = "$repo2")
  if result.return_code != 0:
    fail("Incorrect return code from bash: %s != 0\n%s" % (result.return_code, result.stderr))
  print(result.stdout)
repo = repository_rule(implementation=_impl, local=True)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  if is_windows; then
    repo2="$(cygpath $repo2)"
  fi
  expect_log "PWD=$repo2 TOTO=titi"
}

function test_starlark_repository_unicode() {
  setup_starlark_repository

  if is_windows; then
    # äöüÄÖÜß in UTF-8
    local unicode=$(echo -e '\xC3\xA4\xC3\xB6\xC3\xBC\xC3\x84\xC3\x96\xC3\x9C\xC3\x9F')
  else
    # äöüÄÖÜß🌱 in UTF-8
    local unicode=$(echo -e '\xC3\xA4\xC3\xB6\xC3\xBC\xC3\x84\xC3\x96\xC3\x9C\xC3\x9F\xF0\x9F\x8C\xB1')
  fi

  tmpdir="$(mktemp -d ${TEST_TMPDIR}/test.XXXXXXXX)"
  input_file="${tmpdir}/input$unicode"
  echo -n "$unicode" > "${input_file}"

  cat >test.bzl <<EOF
UNICODE = "$unicode"

def _impl(repository_ctx):
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

  input_file = repository_ctx.getenv("INPUT_" + UNICODE)
  if not input_file:
    fail("INPUT_%s not found in environment" % UNICODE)
  input_content = repository_ctx.read(input_file)
  if input_content != UNICODE:
    fail("Incorrect content in input file: %s != %s" % (input_content, UNICODE))

  repository_ctx.template(
      "template" + UNICODE + ".txt",
      input_file,
      substitutions = {
        UNICODE: UNICODE + "_replaced_" + UNICODE,
      },
  )

  repository_ctx.file("direct" + UNICODE + ".txt", UNICODE)

  result = repository_ctx.execute(
      [str(repository_ctx.which("bash")), "-c", "echo '%s' >indirect%s.txt" % (UNICODE, UNICODE)]
  )
  if result.return_code != 0:
    fail("Incorrect return code from bash: %s != 0\n%s" % (result.return_code, result.stderr))

  result = repository_ctx.execute([str(repository_ctx.which("bash")), "-c", "echo '%s'" % UNICODE])
  if result.return_code != 0:
    fail("Incorrect return code from bash: %s != 0\n%s" % (result.return_code, result.stderr))
  if result.stdout.strip() != UNICODE:
    fail("Incorrect output from bash: %s != %s\n%s" % (result.stdout.strip(), UNICODE, result.stderr))

  result = repository_ctx.execute([str(repository_ctx.which("bash")), "-c", "echo '%s' && exit 123" % UNICODE])
  if result.return_code != 123:
    fail("Incorrect return code from bash: %s != 123\n%s" % (result.return_code, result.stderr))
  if result.stdout.strip() != UNICODE:
    fail("Incorrect output from bash: %s != %s\n%s" % (result.stdout.strip(), UNICODE, result.stderr))

  repository_ctx.file("foo.txt", UNICODE)
  read_content = repository_ctx.read("foo.txt")
  if read_content != UNICODE:
    fail("Incorrect content in foo.txt: %s != %s" % (read_content, UNICODE))

  print("UNICODE = %s" % UNICODE)
repo = repository_rule(implementation=_impl)
EOF

  bazel build "--repo_env=INPUT_$unicode=${input_file}" @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "UNICODE = $unicode"
  output_base="$(bazel info output_base)"
  assert_contains "$unicode" "$output_base/external/+repo+foo/direct${unicode}.txt"
  assert_contains "$unicode" "$output_base/external/+repo+foo/indirect${unicode}.txt"
  assert_contains "${unicode}_replaced_${unicode}" "$output_base/external/+repo+foo/template${unicode}.txt"

  # The repo rule should not be re-run on server restart
  bazel shutdown
  bazel build "--repo_env=INPUT_${unicode}=${input_file}" @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_not_log "UNICODE"
}

function test_starlark_repository_environ() {
  setup_starlark_repository

  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  print(repository_ctx.os.environ["FOO"])
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
repo = repository_rule(implementation=_impl, local=False)
EOF

  # TODO(dmarting): We should seriously have something better to force a refetch...
  bazel clean --expunge
  FOO=BAR bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "BAR"

  FOO=BAR bazel clean --expunge >& $TEST_log
  FOO=BAR bazel info >& $TEST_log

  FOO=BAZ bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "BAZ"

  # Test that we don't re-run on server restart.
  FOO=BEZ bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_not_log "BEZ"
  bazel shutdown >& $TEST_log
  FOO=BEZ bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_not_log "BEZ"

  # Test that --repo_env value is taken
  # TODO(dmarting): The current implemnentation cannot invalidate on environment
  # but the incoming change can declare environment dependency, once this is
  # done, maybe we should update this test to remove clean --expunge and use the
  # invalidation mechanism instead?
  bazel clean --expunge
  FOO=BAZ bazel build --repo_env=FOO=BAZINGA @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "BAZINGA"

  bazel clean --expunge
  FOO=BAZ bazel build --repo_env=FOO @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "BAZ"
  expect_not_log "BAZINGA"

  # Test modifying test.bzl invalidate the repository
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  print(repository_ctx.os.environ["BAR"])
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
repo = repository_rule(implementation=_impl, local=True)
EOF
  BAR=BEZ bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "BEZ"

  # Shutdown and modify again
  bazel shutdown
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  print(repository_ctx.os.environ["BAZ"])
  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))
repo = repository_rule(implementation=_impl, local=True)
EOF
  BAZ=BOZ bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "BOZ"
}

function write_environ_starlark() {
  local execution_file="$1"
  local environ="$2"

  cat >test.bzl <<EOF
load("//:environ.bzl", "environ")

def _impl(repository_ctx):
  # This might cause a function restart, do it first
  foo = environ(repository_ctx, "FOO")
  bar = environ(repository_ctx, "BAR")
  baz = environ(repository_ctx, "BAZ")
  repository_ctx.template("bar.txt", Label("//:bar.tpl"), {
      "%{FOO}": foo,
      "%{BAR}": bar,
      "%{BAZ}": baz}, False)

  exe_result = repository_ctx.execute(["cat", "${execution_file}"]);
  execution = int(exe_result.stdout.strip()) + 1
  repository_ctx.execute(["bash", "-c", "echo %s >${execution_file}" % execution])
  print("<%s> FOO=%s BAR=%s BAZ=%s" % (execution, foo, bar, baz))
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=['bar.txt'])")

repo = repository_rule(implementation=_impl, environ=[${environ}])
EOF
}

function setup_invalidation_test() {
  local startup_flag="${1-}"
  setup_starlark_repository

  # We use a counter to avoid other invalidation to hide repository
  # invalidation (e.g., --repo_env will cause all repositories to re-run).
  local execution_file="${TEST_TMPDIR}/execution"

  # Our custom repository rule
  cat >environ.bzl <<EOF
def environ(r_ctx, var):
  return r_ctx.os.environ[var] if var in r_ctx.os.environ else "undefined"
EOF

  write_environ_starlark "${execution_file}" '"FOO", "BAR"'

  cat <<EOF >bar.tpl
FOO=%{FOO} BAR=%{BAR} BAZ=%{BAZ}
EOF

  bazel ${startup_flag} clean --expunge
  echo 0 >"${execution_file}"
  echo "${execution_file}"
}

# Test invalidation based on environment variable
function environ_invalidation_test_template() {
  local startup_flag="${1-}"
  local execution_file="$(setup_invalidation_test)"
  FOO=BAR bazel ${startup_flag} build @foo//:bar >& $TEST_log \
     || fail "Failed to build"
  expect_log "<1> FOO=BAR BAR=undefined BAZ=undefined"
  assert_equals 1 $(cat "${execution_file}")
  FOO=BAR bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # Test that changing FOO is causing a refetch
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<2> FOO=BAZ BAR=undefined BAZ=undefined"
  assert_equals 2 $(cat "${execution_file}")
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 2 $(cat "${execution_file}")

  # Test that changing BAR is causing a refetch
  FOO=BAZ BAR=FOO bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<3> FOO=BAZ BAR=FOO BAZ=undefined"
  assert_equals 3 $(cat "${execution_file}")
  FOO=BAZ BAR=FOO bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 3 $(cat "${execution_file}")

  # Test that changing BAZ is not causing a refetch
  FOO=BAZ BAR=FOO BAZ=BAR bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 3 $(cat "${execution_file}")

  # Test more change in the environment
  FOO=BAZ BAR=FOO BEZ=BAR bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 3 $(cat "${execution_file}")

  # Test that removing BEZ is not causing a refetch
  FOO=BAZ BAR=FOO bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 3 $(cat "${execution_file}")

  # Test that removing BAR is causing a refetch
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<4> FOO=BAZ BAR=undefined BAZ=undefined"
  assert_equals 4 $(cat "${execution_file}")
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 4 $(cat "${execution_file}")

  # Now try to depends on more variables
  write_environ_starlark "${execution_file}" '"FOO", "BAR", "BAZ"'

  # The Starlark rule has changed, so a rebuild should happen
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<5> FOO=BAZ BAR=undefined BAZ=undefined"
  assert_equals 5 $(cat "${execution_file}")
  FOO=BAZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 5 $(cat "${execution_file}")

  # Now a change to BAZ should trigger a rebuild
  FOO=BAZ BAZ=BEZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<6> FOO=BAZ BAR=undefined BAZ=BEZ"
  assert_equals 6 $(cat "${execution_file}")
  FOO=BAZ BAZ=BEZ bazel ${startup_flag} build @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  assert_equals 6 $(cat "${execution_file}")
}

function environ_invalidation_action_env_test_template() {
  local startup_flag="${1-}"
  local command_flag="--noincompatible_repo_env_ignores_action_env"
  setup_starlark_repository

  # We use a counter to avoid other invalidation to hide repository
  # invalidation (e.g., --action_env=K=V will cause all repositories to re-run).
  local execution_file="$(setup_invalidation_test)"

  # Set to FOO=BAZ BAR=FOO
  FOO=BAZ BAR=FOO bazel ${startup_flag} build "${command_flag}" @foo//:bar >& $TEST_log \
      || fail "Failed to build"
  expect_log "<1> FOO=BAZ BAR=FOO BAZ=undefined"
  assert_equals 1 $(cat "${execution_file}")

  # Test with changing using --action_env
  bazel ${startup_flag} build "${command_flag}" \
      --action_env FOO=BAZ --action_env BAR=FOO  --action_env BEZ=BAR \
      @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")
  bazel ${startup_flag} build "${command_flag}" \
      --action_env FOO=BAZ --action_env BAR=FOO --action_env BAZ=BAR \
      @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")
  bazel ${startup_flag} build "${command_flag}" \
      --action_env FOO=BAR --action_env BAR=FOO --action_env BAZ=BAR \
      @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<2> FOO=BAR BAR=FOO BAZ=BAR"
  assert_equals 2 $(cat "${execution_file}")
}

function test_starlark_repository_environ_invalidation() {
  environ_invalidation_test_template
}

# Same test as previous but with server restart between each invocation
function test_starlark_repository_environ_invalidation_batch() {
  environ_invalidation_test_template --batch
}

function test_starlark_repository_environ_invalidation_action_env() {
  environ_invalidation_action_env_test_template
}

function test_starlark_repository_environ_invalidation_action_env_batch() {
  environ_invalidation_action_env_test_template --batch
}

# Regression test for the repository environment being a single whole-map Skyframe
# node (introduced together with RepoEnvironmentFunction): changing one environment
# variable invalidated every repository rule and module extension, even ones that
# don't depend on that variable.
#
# In particular, running an interleaved command such as `bazel mod` with an
# environment variable changed that the build doesn't even read (e.g. TERM, set
# differently by an IDE/BSP server than by the user's shell) caused the next build
# to spuriously refetch repositories and discard the analysis cache.
#
# The repo here only depends on FOO, yet an interleaved `mod` invocation with an
# unrelated variable OTHER changed must not cause it to be refetched.
function test_unrelated_env_var_does_not_invalidate_repo() {
  local execution_file="${TEST_TMPDIR}/execution"
  echo 0 > "${execution_file}"

  cat > $(setup_module_dot_bazel) <<'EOF'
ext = use_extension("//:ext.bzl", "ext")
use_repo(ext, "foo")
EOF
  cat > ext.bzl <<EOF
def _repo_impl(repository_ctx):
  # Declares a dependency on FOO only.
  foo = repository_ctx.getenv("FOO")
  count = int(repository_ctx.execute(["cat", "${execution_file}"]).stdout.strip()) + 1
  repository_ctx.execute(["bash", "-c", "echo %s > ${execution_file}" % count])
  repository_ctx.file(
      "BUILD", "filegroup(name = 'bar', visibility = ['//visibility:public'])")
  repository_ctx.file("REPO.bazel", "")

# A local repo is refetched whenever its node is recomputed, which makes spurious
# invalidation directly observable through the fetch counter.
repo = repository_rule(implementation = _repo_impl, local = True)

def _ext_impl(module_ctx):
  repo(name = "foo")

ext = module_extension(implementation = _ext_impl)
EOF
  cat > BUILD <<'EOF'
filegroup(name = "t", srcs = ["@foo//:bar"])
EOF

  # Initial fetch.
  FOO=1 OTHER=a bazel build //:t >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")
  # Rebuilding with the same environment must not refetch.
  FOO=1 OTHER=a bazel build //:t >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # Evaluate the whole module/repo graph with an unrelated variable (OTHER)
  # changed, then build again with the original environment. The repo only reads
  # FOO, so it must not be refetched.
  FOO=1 OTHER=b bazel mod graph >& $TEST_log || fail "Failed to run mod"
  FOO=1 OTHER=a bazel build //:t >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # A second interleaving with yet another value must likewise not refetch.
  FOO=1 OTHER=c bazel mod graph >& $TEST_log || fail "Failed to run mod"
  FOO=1 OTHER=a bazel build //:t >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # Sanity check: changing FOO, which the repo does depend on, must refetch.
  FOO=2 OTHER=a bazel build //:t >& $TEST_log || fail "Failed to build"
  assert_equals 2 $(cat "${execution_file}")
}

# Test invalidation based on change to the bzl files
function bzl_invalidation_test_template() {
  local startup_flag="${1-}"
  local execution_file="$(setup_invalidation_test)"
  local flags="--repo_env FOO=BAR --repo_env BAR=BAZ --repo_env BAZ=FOO"

  local bazel_build="bazel ${startup_flag} build ${flags}"

  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<1> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 1 $(cat "${execution_file}")
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # Changing the Starlark file cause a refetch
  cat <<EOF >>test.bzl

# Just add a comment
EOF
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<2> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 2 $(cat "${execution_file}")
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 2 $(cat "${execution_file}")

  # But also changing the environ.bzl file does a refetch
  cat <<EOF >>environ.bzl

# Just add a comment
EOF
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<3> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 3 $(cat "${execution_file}")
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 3 $(cat "${execution_file}")
}

function test_starlark_repository_bzl_invalidation() {
  bzl_invalidation_test_template
}

# Same test as previous but with server restart between each invocation
function test_starlark_repository_bzl_invalidation_batch() {
  bzl_invalidation_test_template --batch
}

function test_starlark_repo_bzl_invalidation_wrong_digest() {
  # regression test for https://github.com/bazelbuild/bazel/pull/21131#discussion_r1471924084
  cat > $(setup_module_dot_bazel) <<EOF
ext = use_extension("//:r.bzl", "ext")
use_repo(ext, "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
load(":make_repo_rule.bzl", "make_repo_rule")
def _r(rctx):
  print("I'm here")
  rctx.file("BUILD", "filegroup(name='r')")
r=make_repo_rule(_r)
ext=module_extension(lambda mctx: r(name='r'))
EOF
  cat > make_repo_rule.bzl << EOF
def make_repo_rule(impl):
  return repository_rule(impl)
EOF

  bazel build @r >& $TEST_log || fail "Failed to build"
  expect_log "I'm here"

  cat <<EOF >>r.bzl

# Just add a comment
EOF
  # the above SHOULD trigger a refetch.
  bazel build @r >& $TEST_log || fail "failed to build"
  expect_log "I'm here"
}

# Test invalidation based on change to the bzl files
function file_invalidation_test_template() {
  local startup_flag="${1-}"
  local execution_file="$(setup_invalidation_test)"
  local flags="--repo_env FOO=BAR --repo_env BAR=BAZ --repo_env BAZ=FOO"

  local bazel_build="bazel ${startup_flag} build ${flags}"

  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<1> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 1 $(cat "${execution_file}")
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 1 $(cat "${execution_file}")

  # Changing the Starlark file cause a refetch
  cat <<EOF >>bar.tpl
Add more stuff
EOF
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  expect_log "<2> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 2 $(cat "${execution_file}")
  ${bazel_build} @foo//:bar >& $TEST_log || fail "Failed to build"
  assert_equals 2 $(cat "${execution_file}")
}

function test_starlark_repository_file_invalidation() {
  file_invalidation_test_template
}

# Same test as previous but with server restart between each invocation
function test_starlark_repository_file_invalidation_batch() {
  file_invalidation_test_template --batch
}

# Test invalidation based on changes of the Starlark semantics
function starlark_invalidation_test_template() {
  local startup_flag="${1-}"
  local execution_file="$(setup_invalidation_test)"
  local flags="--repo_env FOO=BAR --repo_env BAR=BAZ --repo_env BAZ=FOO"
  local bazel_build="bazel ${startup_flag} build ${flags}"

  ${bazel_build} --noincompatible_run_shell_command_string @foo//:bar \
    >& ${TEST_log} || fail "Expected success"
  expect_log "<1> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 1 $(cat "${execution_file}")

  echo; cat ${TEST_log}; echo

  ${bazel_build} --noincompatible_run_shell_command_string @foo//:bar \
    >& ${TEST_log} || fail "Expected success"
  assert_equals 1 $(cat "${execution_file}")

  echo; cat ${TEST_log}; echo

  # Changing the starlark semantics should invalidate once
  ${bazel_build} --incompatible_run_shell_command_string @foo//:bar \
    >& ${TEST_log} || fail "Expected success"
  expect_log "<2> FOO=BAR BAR=BAZ BAZ=FOO"
  assert_equals 2 $(cat "${execution_file}")
  ${bazel_build} --incompatible_run_shell_command_string @foo//:bar \
    >& ${TEST_log} || fail "Expected success"
  assert_equals 2 $(cat "${execution_file}")
}

function test_starlark_invalidation() {
    starlark_invalidation_test_template
}

function test_starlark_invalidation_batch() {
    starlark_invalidation_test_template --batch
}


function test_repo_env() {
  setup_starlark_repository

  cat > test.bzl <<'EOF'
def _impl(ctx):
  # Make a rule depending on the environment variable FOO,
  # properly recording its value. Also add a time stamp
  # to verify that the rule is rerun.
  ctx.execute(["bash", "-c", "echo FOO=$FOO > env.txt"])
  ctx.execute(["bash", "-c", "date +%s >> env.txt"])
  ctx.file("BUILD", 'exports_files(["env.txt"])')

repo = repository_rule(
  implementation = _impl,
  environ = ["FOO"],
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "repoenv",
  outs = ["repoenv.txt"],
  srcs = ["@foo//:env.txt"],
  cmd = "cp $< $@",
)

# Have a normal rule, unrelated to the external repository.
# To test if it was rerun, make it non-hermetic and record a
# time stamp.
genrule(
  name = "unrelated",
  outs = ["unrelated.txt"],
  cmd = "date +%s > $@",
)
EOF
  cat > .bazelrc <<EOF
common:foo --repo_env=FOO=foo
build:bar --repo_env=FOO=bar
common:qux --repo_env=FOO
EOF

  bazel build --config=foo //:repoenv //:unrelated
  cp `bazel info bazel-bin 2>/dev/null`/repoenv.txt repoenv1.txt
  cp `bazel info bazel-bin 2> /dev/null`/unrelated.txt unrelated1.txt
  echo; cat repoenv1.txt; echo; cat unrelated1.txt; echo

  grep -q 'FOO=foo' repoenv1.txt \
      || fail "Expected FOO to be visible to repo rules"

  sleep 2 # ensure any rerun will have a different time stamp

  FOO=CHANGED bazel build --config=foo //:repoenv //:unrelated
  # nothing should change, as actions don't see FOO and for repositories
  # the value is fixed by --repo_env
  cp `bazel info bazel-bin 2>/dev/null`/repoenv.txt repoenv2.txt
  cp `bazel info bazel-bin 2> /dev/null`/unrelated.txt unrelated2.txt
  echo; cat repoenv2.txt; echo; cat unrelated2.txt; echo

  diff repoenv1.txt repoenv2.txt \
      || fail "Expected repository to not change"
  diff unrelated1.txt unrelated2.txt \
      || fail "Expected unrelated action to not be rerun"

  bazel build --config=bar //:repoenv //:unrelated
  # The new config should be picked up, but the unrelated target should
  # not be rerun
  cp `bazel info bazel-bin 3>/dev/null`/repoenv.txt repoenv3.txt
  cp `bazel info bazel-bin 3> /dev/null`/unrelated.txt unrelated3.txt
  echo; cat repoenv3.txt; echo; cat unrelated3.txt; echo

  grep -q 'FOO=bar' repoenv3.txt \
      || fail "Expected FOO to be visible to repo rules"
  diff unrelated1.txt unrelated3.txt \
      || fail "Expected unrelated action to not be rerun"

  FOO=qux bazel build --config=qux //:repoenv //:unrelated
  # The new config should be picked up, but the unrelated target should
  # not be rerun
  cp `bazel info bazel-genfiles 3>/dev/null`/repoenv.txt repoenv4.txt
  cp `bazel info bazel-genfiles 3> /dev/null`/unrelated.txt unrelated4.txt
  echo; cat repoenv4.txt; echo; cat unrelated4.txt; echo

  grep -q 'FOO=qux' repoenv4.txt \
      || fail "Expected FOO to be visible to repo rules"
  diff unrelated1.txt unrelated4.txt \
      || fail "Expected unrelated action to not be rerun"
}

function test_repo_env_workspace_interpolation() {
  setup_starlark_repository

  cat > test.bzl <<'EOF'
def _impl(ctx):
  tool_name = "my_tool.bat" if "windows" in ctx.os.name else "my_tool"
  tool = ctx.which(tool_name)
  if tool == None:
    fail("{} not found in PATH = {}".format(tool_name, ctx.os.environ["PATH"]))
  result = ctx.execute([tool])
  if result.return_code != 0:
    fail("my_tool failed ({}, PATH = {}): {}".format(result.return_code, ctx.os.environ["PATH"], result.stderr))
  ctx.file("out.txt", result.stdout)
  ctx.file("BUILD", 'exports_files(["out.txt"])')

repo = repository_rule(
  implementation = _impl,
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "repoenv",
  outs = ["repoenv.txt"],
  srcs = ["@foo//:out.txt"],
  cmd = "cp $< $@",
)
EOF

  mkdir -p repo_tools
  cat > repo_tools/my_tool.bat <<'EOF'
@echo off
echo Hello from my_tool
EOF
  cp repo_tools/my_tool.bat repo_tools/my_tool
  chmod +x repo_tools/my_tool

  if is_windows; then
    local repo_env_path="%bazel_workspace%\\\\repo_tools;$PATH"
  else
    local repo_env_path="%bazel_workspace%/repo_tools:$PATH"
  fi
  bazel build --repo_env=PATH="$repo_env_path" //:repoenv &> $TEST_log || fail "Failed to build"
  assert_contains "Hello from my_tool" `bazel info bazel-bin 2>/dev/null`/repoenv.txt
}

function test_repo_env_inverse() {
  # This test makes sure that a repository rule that has no dependencies on
  # environment variables does _not_ get refetched when --repo_env changes.
  setup_starlark_repository

  cat > test.bzl <<'EOF'
def _impl(ctx):
  # Record a time stamp to verify that the rule is not rerun.
  ctx.execute(["bash", "-c", "date +%s >> env.txt"])
  ctx.file("BUILD", 'exports_files(["env.txt"])')

repo = repository_rule(
  implementation = _impl,
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "repoenv",
  outs = ["repoenv.txt"],
  srcs = ["@foo//:env.txt"],
  cmd = "cp $< $@",
)
EOF
  cat > .bazelrc <<EOF
build:foo --repo_env=FOO=foo
build:bar --repo_env=FOO=bar
EOF

  bazel build --config=foo //:repoenv
  cp `bazel info bazel-bin 2>/dev/null`/repoenv.txt repoenv1.txt
  echo; cat repoenv1.txt; echo;

  sleep 2 # ensure any rerun will have a different time stamp

  bazel build --config=bar //:repoenv
  # The new config should not trigger a rerun of repoenv.
  cp `bazel info bazel-bin 2>/dev/null`/repoenv.txt repoenv2.txt
  echo; cat repoenv2.txt; echo;

  diff repoenv1.txt repoenv2.txt \
      || fail "Expected repository to not change"
}

function test_repo_env_invalidation() {
    # regression test for https://github.com/bazelbuild/bazel/issues/8869
    cat > $(setup_module_dot_bazel) <<'EOF'
my_repository_rule = use_repo_rule("//:my_repository_rule.bzl", "my_repository_rule")

my_repository_rule(
    name = "my_repository_rule",
)
EOF
    cat > my_repository_rule.bzl <<'EOF'
def _my_repository_rule_impl(rctx):
    foo = rctx.os.environ.get("foo", default = "")

    print('foo = ' + foo)

    rctx.file("BUILD.bazel",
              "exports_files(['update_time'], visibility=['//visibility:public'])")
    rctx.execute(["bash", "-c", "date +%s > update_time"])

my_repository_rule = repository_rule(
    environ = ["foo"],
    implementation = _my_repository_rule_impl,
)
EOF
    cat > BUILD <<'EOF'
genrule(
  name = "repotime",
  outs = ["repotime.txt"],
  srcs = ["@my_repository_rule//:update_time"],
  cmd = "cp $< $@",
)
EOF

    bazel build //:repotime
    cp `bazel info bazel-bin 2>/dev/null`/repotime.txt time1.txt

    sleep 2;
    bazel build --repo_env=foo=bar //:repotime
    cp `bazel info bazel-bin 2>/dev/null`/repotime.txt time2.txt
    diff time1.txt time2.txt && fail "Expected repo to be refetched" || :

    bazel shutdown
    sleep 2;

    bazel build --repo_env=foo=bar //:repotime
    cp `bazel info bazel-bin 2>/dev/null`/repotime.txt time3.txt
    diff time2.txt time3.txt || fail "Expected repo to not be refetched"
}

function test_starlark_repository_executable_flag() {
  if is_windows; then
    # There is no executable flag on Windows.
    echo "Skipping test_starlark_repository_executable_flag on Windows"
    return
  fi
  setup_starlark_repository

  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("test.sh", "exit 0")
  repository_ctx.file("BUILD", "genrule(name='bar',cmd='touch \$@',outs=['bar'],executable=True)", False)
  repository_ctx.template("test2", Label("//:bar"), {}, False)
  repository_ctx.template("test2.sh", Label("//:bar"), {}, True)
repo = repository_rule(implementation=_impl, local=True)
EOF
  cat >bar

  bazel run @foo//:bar >& $TEST_log || fail "Execution of @foo//:bar failed"
  output_base=$(bazel info output_base)
  test -x "${output_base}/external/+repo+foo/test.sh" || fail "test.sh is not executable"
  test -x "${output_base}/external/+repo+foo/test2.sh" || fail "test2.sh is not executable"
  test ! -x "${output_base}/external/+repo+foo/BUILD" || fail "BUILD is executable"
  test ! -x "${output_base}/external/+repo+foo/test2" || fail "test2 is executable"
}

function test_starlark_repository_download() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"
  local download_with_sha256="${server_dir}/download_with_sha256.txt"
  local download_executable_file="${server_dir}/download_executable_file.sh"
  echo "This is a file" > "${download_with_sha256}"
  echo "echo 'I am executable'" > "${download_executable_file}"
  file_sha256="$(sha256sum "${download_with_sha256}" | head -c 64)"
  file_exec_sha256="$(sha256sum "${download_executable_file}" | head -c 64)"

  # Start HTTP server with Python
  startup_server "${server_dir}"

  setup_starlark_repository
  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download(
    "http://localhost:${fileserver_port}/download_with_sha256.txt",
    "download_with_sha256.txt", "${file_sha256}")
  repository_ctx.download(
    "http://localhost:${fileserver_port}/download_executable_file.sh",
    "download_executable_file.sh", executable=True, sha256="$file_exec_sha256")
  repository_ctx.file("BUILD")  # necessary directories should already created by download function
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel build @foo//:all >& $TEST_log && shutdown_server \
    || fail "Execution of @foo//:all failed"

  output_base="$(bazel info output_base)"
  # Test download
  test -e "${output_base}/external/+repo+foo/download_with_sha256.txt" \
    || fail "download_with_sha256.txt is not downloaded"
  test -e "${output_base}/external/+repo+foo/download_executable_file.sh" \
    || fail "download_executable_file.sh is not downloaded"
  # Test download
  diff "${output_base}/external/+repo+foo/download_with_sha256.txt" \
    "${download_with_sha256}" >/dev/null \
    || fail "download_with_sha256.txt is not downloaded successfully"
  diff "${output_base}/external/+repo+foo/download_executable_file.sh" \
    "${download_executable_file}" >/dev/null \
    || fail "download_executable_file.sh is not downloaded successfully"

  # No executable flag for file on Windows
  if is_windows;then
    return
  fi

  # Test executable
  test ! -x "${output_base}/external/+repo+foo/download_with_sha256.txt" \
    || fail "download_with_sha256.txt is executable"
  test -x "${output_base}/external/+repo+foo/download_executable_file.sh" \
    || fail "download_executable_file.sh is not executable"
}

function test_starlark_repository_context_downloads_return_struct() {
   # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"
  local download_with_sha256="${server_dir}/download_with_sha256.txt"
  local download_no_sha256="${server_dir}/download_no_sha256.txt"
  local compressed_with_sha256="${server_dir}/compressed_with_sha256.txt"
  local compressed_no_sha256="${server_dir}/compressed_no_sha256.txt"
  echo "This is one file" > "${download_no_sha256}"
  echo "This is another file" > "${download_with_sha256}"
  echo "Compressed file with sha" > "${compressed_with_sha256}"
  echo "Compressed file no sha" > "${compressed_no_sha256}"
  zip "${compressed_with_sha256}".zip "${compressed_with_sha256}"
  zip "${compressed_no_sha256}".zip "${compressed_no_sha256}"

  provided_sha256="$(sha256sum "${download_with_sha256}" | head -c 64)"
  not_provided_sha256="$(sha256sum "${download_no_sha256}" | head -c 64)"
  compressed_provided_sha256="$(sha256sum "${compressed_with_sha256}.zip" | head -c 64)"
  compressed_not_provided_sha256="$(sha256sum "${compressed_no_sha256}.zip" | head -c 64)"

  # Start HTTP server with Python
  startup_server "${server_dir}"

  # On Windows, a file url should be file:///C:/foo/bar,
  # we need to add one more slash at the beginning.
  if is_windows; then
    server_dir="/${server_dir}"
  fi

  setup_starlark_repository
  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  no_sha_return = repository_ctx.download(
    url = "file://${server_dir}/download_no_sha256.txt",
    output = "download_no_sha256.txt")
  with_sha_return = repository_ctx.download(
    url = "http://localhost:${fileserver_port}/download_with_sha256.txt",
    output = "download_with_sha256.txt",
    sha256 = "${provided_sha256}")
  compressed_no_sha_return = repository_ctx.download_and_extract(
    url = "file://${server_dir}/compressed_no_sha256.txt.zip",
    output = "compressed_no_sha256.txt.zip")
  compressed_with_sha_return = repository_ctx.download_and_extract(
      url = "http://localhost:${fileserver_port}/compressed_with_sha256.txt.zip",
      output = "compressed_with_sha256.txt.zip",
      sha256 = "${compressed_provided_sha256}")

  file_content = "no_sha_return " + no_sha_return.sha256 + "\n"
  file_content += "with_sha_return " + with_sha_return.sha256 + "\n"
  file_content += "compressed_no_sha_return " + compressed_no_sha_return.sha256 + "\n"
  file_content += "compressed_with_sha_return " + compressed_with_sha_return.sha256
  repository_ctx.file("returned_shas.txt", content = file_content, executable = False)
  repository_ctx.file("BUILD")  # necessary directories should already created by download function
repo = repository_rule(implementation = _impl, local = False)
EOF

  # This test case explicitly verifies that a checksum is returned, even if
  # none was provided by the call to download_and_extract. So we do have to
  # allow a download without provided checksum, even though it is plain http;
  # nevertheless, localhost is pretty safe against man-in-the-middle attacks.
  bazel build @foo//:all \
        >& $TEST_log && shutdown_server || fail "Execution of @foo//:all failed"

  output_base="$(bazel info output_base)"
  grep "no_sha_return $not_provided_sha256" $output_base/external/+repo+foo/returned_shas.txt \
      || fail "expected calculated sha256 $not_provided_sha256"
  grep "with_sha_return $provided_sha256" $output_base/external/+repo+foo/returned_shas.txt \
      || fail "expected provided sha256 $provided_sha256"
  grep "compressed_with_sha_return $compressed_provided_sha256" $output_base/external/+repo+foo/returned_shas.txt \
      || fail "expected provided sha256 $compressed_provided_sha256"
  grep "compressed_no_sha_return $compressed_not_provided_sha256" $output_base/external/+repo+foo/returned_shas.txt \
      || fail "expected compressed calculated sha256 $compressed_not_provided_sha256"
}

function test_starlark_repository_download_args() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"
  local download_1="${server_dir}/download_1.txt"
  local download_2="${server_dir}/download_2.txt"
  echo "The file's content" > "${download_1}"
  echo "The file's content" > "${download_2}"
  file_sha256="$(sha256sum "${download_1}" | head -c 64)"

  # Start HTTP server with Python
  startup_server "${server_dir}"

  touch BUILD

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo',
     urls = [
       "http://localhost:${fileserver_port}/download_1.txt",
       "http://localhost:${fileserver_port}/download_2.txt",
     ],
     sha256 = "${file_sha256}",
     output = "whatever.txt"
)
EOF

  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download(
    repository_ctx.attr.urls,
    sha256 = repository_ctx.attr.sha256,
    output=repository_ctx.attr.output,
  )

repo = repository_rule(implementation=_impl,
      local=False,
      attrs = {
        "urls" : attr.string_list(),
        "output" : attr.string(),
        "sha256" : attr.string(),
     }
)
EOF

  bazel build @foo//:all >& $TEST_log && shutdown_server \
    || fail "Execution of @foo//:all failed"

  output_base="$(bazel info output_base)"
  # Test download
  test -e "${output_base}/external/+repo+foo/whatever.txt" \
    || fail "whatever.txt is not downloaded"
}


function test_starlark_repository_download_and_extract() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"
  local file_prefix="${server_dir}/download_and_extract"

  pushd ${TEST_TMPDIR}
  echo "This is one file" > server_dir/download_and_extract1.txt
  echo "This is another file" > server_dir/download_and_extract2.txt
  echo "This is a third file" > server_dir/download_and_extract3.txt
  tar -zcvf server_dir/download_and_extract1.tar.gz server_dir/download_and_extract1.txt
  zip server_dir/download_and_extract2.zip server_dir/download_and_extract2.txt
  zip server_dir/download_and_extract3.zip server_dir/download_and_extract3.txt
  file1_sha256="$(sha256sum server_dir/download_and_extract1.tar.gz | head -c 64)"
  file2_sha256="$(sha256sum server_dir/download_and_extract2.zip | head -c 64)"
  file3_sha256="$(sha256sum server_dir/download_and_extract3.zip | head -c 64)"
  popd

  # Start HTTP server with Python
  startup_server "${server_dir}"

  setup_starlark_repository
  # Our custom repository rule
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/download_and_extract1.tar.gz", "", sha256="${file1_sha256}")
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/download_and_extract2.zip", "", "${file2_sha256}")
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/download_and_extract1.tar.gz", "some/path", sha256="${file1_sha256}")
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/download_and_extract3.zip", ".", "${file3_sha256}", "", "")
  repository_ctx.download_and_extract(
    url = ["http://localhost:${fileserver_port}/download_and_extract3.zip"],
    output = "other/path",
    sha256 = "${file3_sha256}"
  )
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel clean --expunge_async >& $TEST_log || fail "bazel clean failed"
  bazel build @foo//:all >& $TEST_log && shutdown_server \
    || fail "Execution of @foo//:all failed"

  output_base="$(bazel info output_base)"
  # Test cleanup
  test -e "${output_base}/external/+repo+foo/server_dir/download_and_extract1.tar.gz" \
    && fail "temp file was not deleted successfully" || true
  test -e "${output_base}/external/+repo+foo/server_dir/download_and_extract2.zip" \
    && fail "temp file was not deleted successfully" || true
  test -e "${output_base}/external/+repo+foo/server_dir/download_and_extract3.zip" \
    && fail "temp file was not deleted successfully" || true
  # Test download_and_extract
  diff "${output_base}/external/+repo+foo/server_dir/download_and_extract1.txt" \
    "${file_prefix}1.txt" >/dev/null \
    || fail "download_and_extract1.tar.gz was not extracted successfully"
  diff "${output_base}/external/+repo+foo/some/path/server_dir/download_and_extract1.txt" \
    "${file_prefix}1.txt" >/dev/null \
    || fail "download_and_extract1.tar.gz was not extracted successfully in some/path"
  diff "${output_base}/external/+repo+foo/server_dir/download_and_extract2.txt" \
    "${file_prefix}2.txt" >/dev/null \
    || fail "download_and_extract2.zip was not extracted successfully"
  diff "${output_base}/external/+repo+foo/server_dir/download_and_extract3.txt" \
    "${file_prefix}3.txt" >/dev/null \
    || fail "download_and_extract3.zip was not extracted successfully"
  diff "${output_base}/external/+repo+foo/other/path/server_dir/download_and_extract3.txt" \
    "${file_prefix}3.txt" >/dev/null \
    || fail "download_and_extract3.tar.gz was not extracted successfully"
}


function test_timeout_tunable() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
with_timeout = use_repo_rule("//:repo.bzl", "with_timeout")

with_timeout(name="maytimeout")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  st =ctx.execute(["bash", "-c", "sleep 10 && echo Hello world > data.txt"],
                  timeout=1)
  if st.return_code:
    fail("Command did not succeed")
  ctx.file("BUILD", "exports_files(['data.txt'])")

with_timeout = repository_rule(attrs = {}, implementation = _impl)
EOF
  bazel fetch --repo=@maytimeout && fail "expected timeout" || :

  bazel fetch --repo=@maytimeout --experimental_scale_timeouts=100 \
      || fail "expected success now the timeout is scaled"

  bazel build @maytimeout//... \
      || fail "expected success after successful sync"
}

# Common setup logic for test_auth_*.
# Receives as arguments the username and password for basic authentication.
# If no arguments are provided, no authentication is used.
function setup_auth() {
  if [[ $# -ne 0 && $# -ne 2 ]]; then
    fail "setup_auth expects exactly zero or two arguments"
  fi

  mkdir -p x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256="$(sha256sum x.tar | head -c 64)"
  serve_file_auth x.tar

  if [[ $# -eq 2 ]]; then
    local -r username=$1
    local -r password=$2
    cat > auth_attrs.bzl <<EOF
AUTH_ATTRS = {
  "type": "basic",
  "login" : "$username",
  "password" : "$password",
}
EOF
  else
    cat > auth_attrs.bzl <<'EOF'
AUTH_ATTRS = None
EOF
  fi

  cat > auth.bzl <<'EOF'
load("//:auth_attrs.bzl", "AUTH_ATTRS")
def _impl(ctx):
  ctx.download_and_extract(
    url = ctx.attr.url,
    sha256 = ctx.attr.sha256,
    auth = { ctx.attr.url: AUTH_ATTRS } if AUTH_ATTRS else {},
  )

maybe_with_auth = repository_rule(
  implementation = _impl,
  attrs = {
    "url" : attr.string(),
    "sha256" : attr.string(),
  }
)
EOF

  cat > $(setup_module_dot_bazel) <<EOF
maybe_with_auth = use_repo_rule("//:auth.bzl", "maybe_with_auth")
maybe_with_auth(
  name = "ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256 = "$sha256",
)
EOF

  touch BUILD
}

function test_auth_from_starlark() {
  setup_auth foo bar

  bazel fetch --force @ext//... \
      || fail "Expected success when fetching repo with basic auth"
}

function test_auth_from_credential_helper() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 3600

  setup_auth # no auth headers in bzl

  bazel fetch --force @ext//... \
      && fail "Expected failure when fetching repo without credential helper"

  bazel fetch --force \
      --credential_helper=127.0.0.1="${TEST_TMPDIR}/credhelper" @ext//... \
      || fail "Expected success when fetching repo with credential helper"

  expect_credential_helper_calls 1

  bazel fetch --force \
      --credential_helper=127.0.0.1="${TEST_TMPDIR}/credhelper" @ext//... \
      || fail "Expected success when fetching repo with credential helper"

  expect_credential_helper_calls 1 # expect credentials to have been cached
}

function test_auth_from_credential_helper_with_expiry() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 0 # expire credentials immediately

  setup_auth # no auth headers in bzl

  bazel fetch --force \
      --credential_helper=127.0.0.1="${TEST_TMPDIR}/credhelper" @ext//... \
      || fail "Expected success when fetching repo with credential helper"

  expect_credential_helper_calls 1

  bazel fetch --force \
      --credential_helper=127.0.0.1="${TEST_TMPDIR}/credhelper" @ext//... \
      || fail "Expected success when fetching repo with credential helper"

  expect_credential_helper_calls 2 # expect credentials to have been re-fetched
}

function test_auth_from_credential_helper_overrides_starlark() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 3600

  setup_auth baduser badpass

  bazel fetch --force \
      --credential_helper=127.0.0.1="${TEST_TMPDIR}/credhelper" @ext//... \
      || fail "Expected success when fetching repo with credential helper overriding basic auth"
}

function test_netrc_reading() {
  # Write a badly formatted, but correct, .netrc file
  cat > .netrc <<'EOF'
machine ftp.example.com
macdef init
cd pub
mget *
quit

# this is a comment
machine example.com login
myusername password mysecret default
login anonymous password myusername@example.com
EOF
  # We expect that `read_netrc` can parse this file...
  cat > def.bzl <<'EOF'
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_netrc")
def _impl(ctx):
  rc = read_netrc(ctx, ctx.attr.path)
  ctx.file("data.bzl", "netrc = %s" % (rc,))
  ctx.file("BUILD", "")
  ctx.file("REPO.bazel", "")

netrcrepo = repository_rule(
  implementation = _impl,
  attrs = {"path": attr.string()},
)
EOF

  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi

  cat > $(setup_module_dot_bazel) <<EOF
netrcrepo = use_repo_rule("//:def.bzl", "netrcrepo")

netrcrepo(name = "netrc", path="${netrc_dir}/.netrc")
EOF
  # ...and that from the parse result, we can read off the
  # credentials for example.com.
  cat > BUILD <<'EOF'
load("@netrc//:data.bzl", "netrc")

[genrule(
  name = name,
  outs = [ "%s.txt" % (name,)],
  cmd = "echo %s > $@" % (netrc["example.com"][name],),
) for name in ["login", "password"]]
EOF
  bazel build //:login //:password
  grep 'myusername' `bazel info bazel-bin`/login.txt \
       || fail "Username not parsed correctly"
  grep 'mysecret' `bazel info bazel-bin`/password.txt \
       || fail "Password not parsed correctly"

  # Also check the precise value of parsed file
  cat > expected.bzl <<'EOF'
expected = {
  "ftp.example.com" : { "macdef init" : "cd pub\nmget *\nquit\n" },
  "example.com" : { "login" : "myusername",
                    "password" : "mysecret",
                  },
  "" : { "login": "anonymous",
          "password" : "myusername@example.com" },
}
EOF
  cat > verify.bzl <<'EOF'
load("@netrc//:data.bzl", "netrc")
load("//:expected.bzl", "expected")

def check_equal_expected():
  print("Parsed value:   %s" % (netrc,))
  print("Expected value: %s" % (expected,))
  if netrc == expected:
    return "OK"
  else:
    return "BAD"
EOF
  cat > BUILD <<'EOF'
load ("//:verify.bzl", "check_equal_expected")
genrule(
  name = "check_expected",
  outs = ["check_expected.txt"],
  cmd = "echo %s > $@" % (check_equal_expected(),)
)
EOF
  bazel build //:check_expected
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Parsed dict not equal to expected value"
}

# Tests that use_netrc looks up the host that a URL refers to according to
# RFC 3986, ignoring case, and that it ignores URLs whose authority contains
# user information or is malformed. Since the .netrc file has a default entry,
# ignoring a URL is observable: the URL is absent from the result.
function test_use_netrc_url_authority() {
  cat > .netrc <<'EOF'
machine foo.example.org
login foousername
password foopass

machine foo.example.org.
login foodotusername
password foodotpass

machine MIXED.EXAMPLE.ORG
login mixedupperusername
password mixedupperpass

machine Mixed.Example.Org
login mixedusername
password mixedpass

machine [::1]
login ipv6username
password ipv6pass

machine [2001:db8::1]
login ipv6docusername
password ipv6docpass

# Password-only entry that is combined with an authorization pattern.
machine bar.example.org
password barpass

# Entry without a password: matching URLs only cause a warning.
machine qux.example.org

default
login defaultusername
password defaultpass
EOF
  # The URLs are kept in a .bzl file written from a quoted here-document, so
  # that the backslashes below reach Starlark unchanged.
  cat > urls.bzl <<'EOF'
urls = [
    "https://foo.example.org/file1.tar",
    # The scheme and the host are matched case-insensitively. An exact match of
    # the host takes precedence, otherwise the last matching machine or pattern
    # is used.
    "HTTPS://FOO.EXAMPLE.ORG/file2.tar",
    "https://MIXED.EXAMPLE.ORG/file3.tar",
    "https://mixed.example.org/file4.tar",
    "http://[2001:DB8::1]:8080/file5.tar",
    "https://BAR.EXAMPLE.ORG#file6",
    "https://Bar.Example.Org/file7.tar",
    # The authority ends at the first "/", "?" or "#".
    "https://foo.example.org?file=8",
    "https://foo.example.org#file9",
    "https://foo.example.org:/pkg/@scope/file10.tgz",
    "https://foo.example.org/pkg/@scope/file11.tgz?a=b@c#d@e",
    "https://other.example.org?@foo.example.org/file12.tar",
    "https://other.example.org#@foo.example.org/file13.tar",
    # An IPv6 address is looked up including its brackets.
    "http://[::1]:8080/file14.tar",
    "http://[::1]/file15.tar",
    "http://[::1]:/f",
    # A trailing dot is part of the host.
    "https://foo.example.org./file16.tar",
    # No machine matches, so the default entry is used.
    "https://other.example.org/file17.tar",
    # Case-variant duplicates of the same URL each receive an entry in the
    # returned dict; getAuthHeaders deduplicates URI-equal keys.
    "HTTPS://FOO.EXAMPLE.ORG/x",
    "https://foo.example.org/x",
    # Numeric ports are accepted even when they overflow Java's port range;
    # URI.toURL() throws MalformedURLException before any request is sent.
    "https://foo.example.org:99999999999/f",
    # The matching machine has no password, so the default entry is not used.
    "https://QUX.EXAMPLE.ORG/f",

    # All remaining URLs are ignored.
    # User information.
    "https://foo.example.org:443@other.example.org/f",
    "https://foo.example.org:abc@other.example.org/f",
    "https://bar.example.org:443@other.example.org/f",
    "https://user@foo.example.org/f",
    "https://@foo.example.org/f",
    "https://a@b@foo.example.org/f",
    "http://[::1]@other.example.org/f",
    "http://user@[::1]:8080/f",
    # No host.
    "https://:8080/f",
    "https:///f",
    "https://",
    # Missing or unsupported scheme.
    "//foo.example.org/f",
    "foo.example.org/f",
    "ftp://foo.example.org/f",
    # Malformed port.
    "https://foo.example.org:abc/f",
    "https://foo.example.org:443:8080/f",
    "http://[::1]:abc/f",
    # Characters that are not allowed in a host.
    "https://foo.example.org%40other.example.org/f",
    "https://other.example.org\\foo/f",
    "https://other.example.org /f",
    "https://other.example.org\t/f",
    "https://other.example.org\n/f",
    "https://bücher.example.org/f",
    # Malformed or unsupported IPv6 address.
    "http://[]/f",
    "http://[:]/f",
    "http://[123]/f",
    "http://[::1/f",
    "http://[::1]extra/f",
    "http://[fe80::1%25eth0]:8080/f",
]
EOF
  cat > def.bzl <<'EOF'
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_netrc", "use_netrc")
load("//:urls.bzl", "urls")

def _impl(ctx):
  rc = read_netrc(ctx, ctx.attr.path)
  auth = use_netrc(rc, urls, {
      "Bar.Example.Org": "Other <password>",
      "bar.example.org": "Token <password>",
  })
  ctx.file("data.bzl", "auth = %s" % (auth,))
  ctx.file("BUILD", "")
  ctx.file("REPO.bazel", "")

authrepo = repository_rule(
  implementation = _impl,
  attrs = {"path": attr.string()},
)
EOF

  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi

  cat > $(setup_module_dot_bazel) <<EOF
authrepo = use_repo_rule("//:def.bzl", "authrepo")

authrepo(name = "auth", path = "${netrc_dir}/.netrc")
EOF
  cat > expected.bzl <<'EOF'
def _basic(login, password):
  return {"type": "basic", "login": login, "password": password}

def _pattern(pattern, password):
  return {"type": "pattern", "pattern": pattern, "password": password}

_FOO = _basic("foousername", "foopass")
_FOO_DOT = _basic("foodotusername", "foodotpass")
_MIXED = _basic("mixedusername", "mixedpass")
_MIXED_UPPER = _basic("mixedupperusername", "mixedupperpass")
_IPV6 = _basic("ipv6username", "ipv6pass")
_IPV6_DOC = _basic("ipv6docusername", "ipv6docpass")
_BAR = _pattern("Token <password>", "barpass")
_BAR_MIXED = _pattern("Other <password>", "barpass")
_DEFAULT = _basic("defaultusername", "defaultpass")

expected = {
    "https://foo.example.org/file1.tar": _FOO,
    "HTTPS://FOO.EXAMPLE.ORG/file2.tar": _FOO,
    "https://MIXED.EXAMPLE.ORG/file3.tar": _MIXED_UPPER,
    "https://mixed.example.org/file4.tar": _MIXED,
    "http://[2001:DB8::1]:8080/file5.tar": _IPV6_DOC,
    "https://BAR.EXAMPLE.ORG#file6": _BAR,
    "https://Bar.Example.Org/file7.tar": _BAR_MIXED,
    "https://foo.example.org?file=8": _FOO,
    "https://foo.example.org#file9": _FOO,
    "https://foo.example.org:/pkg/@scope/file10.tgz": _FOO,
    "https://foo.example.org/pkg/@scope/file11.tgz?a=b@c#d@e": _FOO,
    "https://other.example.org?@foo.example.org/file12.tar": _DEFAULT,
    "https://other.example.org#@foo.example.org/file13.tar": _DEFAULT,
    "http://[::1]:8080/file14.tar": _IPV6,
    "http://[::1]/file15.tar": _IPV6,
    "http://[::1]:/f": _IPV6,
    "https://foo.example.org./file16.tar": _FOO_DOT,
    "https://other.example.org/file17.tar": _DEFAULT,
    "HTTPS://FOO.EXAMPLE.ORG/x": _FOO,
    "https://foo.example.org/x": _FOO,
    "https://foo.example.org:99999999999/f": _FOO,
}
EOF
  cat > verify.bzl <<'EOF'
load("@auth//:data.bzl", "auth")
load("//:expected.bzl", "expected")
load("//:urls.bzl", "urls")

def check_equal_expected():
  for url in urls:
    if auth.get(url) != expected.get(url):
      print("Computed value for %r: %s" % (url, auth.get(url)))
      print("Expected value for %r: %s" % (url, expected.get(url)))
  if auth == expected:
    return "OK"
  else:
    return "BAD"
EOF
  cat > BUILD <<'EOF'
load("//:verify.bzl", "check_equal_expected")
genrule(
  name = "check_expected",
  outs = ["check_expected.txt"],
  cmd = "echo %s > $@" % (check_equal_expected(),)
)
EOF
  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Authentication merged incorrectly"
  expect_log "WARNING: Found machine in \.netrc for URL https://QUX\.EXAMPLE\.ORG/f, but no password\."
}

function test_use_netrc() {
    # Test the starlark utility function use_netrc.
  cat > .netrc <<'EOF'
machine foo.example.org
login foousername
password foopass

machine bar.example.org
login barusername
password passbar🌱

# following lines mix tabs and spaces
machine	  oauthlife.com
	password	TOKEN

# Password-only auth credentials, will not be passed into `patterns` like oauthlife.com.
machine baz.example.org password ABCDEFG

# Test for warning mechanism.
machine qux.example.org
EOF
  # Read a given .netrc file and combine it with a list of URL,
  # and write the obtained authentication dictionary to disk; this
  # is not the intended way of using, but makes testing easy.
  cat > def.bzl <<'EOF'
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_netrc", "use_netrc")
def _impl(ctx):
  print("authrepo is being evaluated")
  rc = read_netrc(ctx, ctx.attr.path)
  auth = use_netrc(rc, ctx.attr.urls, {"oauthlife.com": "Bearer <password>",})
  ctx.file("data.bzl", "auth = %s" % (auth,))
  ctx.file("BUILD", "")
  ctx.file("WORKSPACE", "")

authrepo = repository_rule(
  implementation = _impl,
  attrs = {"path": attr.string(),
           "urls": attr.string_list()
  },
)
EOF

  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi

  cat > $(setup_module_dot_bazel) <<EOF
authrepo = use_repo_rule("//:def.bzl", "authrepo")

authrepo(
  name = "auth",
  path="${netrc_dir}/.netrc",
  urls = [
    "http://example.org/public/null.tar",
    "https://foo.example.org/file1.tar",
    "https://foo.example.org:8080/file2.tar",
    "https://bar.example.org/file3.tar",
    "https://evil.com/bar.example.org/file4.tar",
    "https://oauthlife.com/fizz/buzz/file5.tar",
    "https://baz.example.org/file6.tar",
    "http://qux.example.org/file7.tar",
  ],
)
EOF
  # Here dicts give us the correct notion of equality, so we can simply
  # compare against the expected value.
  cat > expected.bzl <<'EOF'
expected = {
    "https://foo.example.org/file1.tar" : {
      "type" : "basic",
      "login": "foousername",
      "password" : "foopass",
    },
    "https://foo.example.org:8080/file2.tar" : {
      "type" : "basic",
      "login": "foousername",
      "password" : "foopass",
    },
    "https://bar.example.org/file3.tar" : {
      "type" : "basic",
      "login": "barusername",
      "password" : "passbar🌱",
    },
    "https://oauthlife.com/fizz/buzz/file5.tar": {
      "type" : "pattern",
      "pattern" : "Bearer <password>",
      "password" : "TOKEN",
    },
    "https://baz.example.org/file6.tar": {
      "type" : "pattern",
      "pattern" : "Bearer <password>",
      "password" : "ABCDEFG",
    },
}
EOF
  cat > verify.bzl <<'EOF'
load("@auth//:data.bzl", "auth")
load("//:expected.bzl", "expected")

def check_equal_expected():
  print("Computed value: %s" % (auth,))
  print("Expected value: %s" % (expected,))
  if auth == expected:
    return "OK"
  else:
    return "BAD"
EOF
  cat > BUILD <<'EOF'
load ("//:verify.bzl", "check_equal_expected")
genrule(
  name = "check_expected",
  outs = ["check_expected.txt"],
  cmd = "echo %s > $@" % (check_equal_expected(),)
)
EOF
  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Authentication merged incorrectly"
  expect_log "authrepo is being evaluated"
  expect_log "WARNING: Found machine in \.netrc for URL .*qux\.example\.org.*, but no password\."

  echo "modified" > .netrc
  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Authentication information should not have been reevaluated"
  expect_not_log "authrepo is being evaluated"
}

function test_use_netrc_falsy_patterns() {
  cat > .netrc <<'EOF'
machine example.com
login user
password secret
EOF
  cat > def.bzl <<'EOF'
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_netrc", "use_netrc")

def _impl(ctx):
  rc = read_netrc(ctx, ctx.attr.path)
  expected = {
      "https://example.com/foo.tar": {
          "type": "basic",
          "login": "user",
          "password": "secret",
      },
  }
  results = [
      use_netrc({}, [], "") == {},
      use_netrc({}, [], None) == {},
      use_netrc(rc, ["https://example.com/foo.tar"], "") == expected,
      use_netrc(rc, ["https://example.com/foo.tar"], None) == expected,
  ]
  ctx.file("data.bzl", "ok = %s" % (all(results),))
  ctx.file("BUILD", "")
  ctx.file("REPO.bazel", "")

authrepo = repository_rule(
    implementation = _impl,
    attrs = {"path": attr.string()},
)
EOF

  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi

  cat > $(setup_module_dot_bazel) <<EOF
authrepo = use_repo_rule("//:def.bzl", "authrepo")

authrepo(name = "auth", path = "${netrc_dir}/.netrc")
EOF
  cat > verify.bzl <<'EOF'
load("@auth//:data.bzl", "ok")

def check():
  return "OK" if ok else "BAD"
EOF
  cat > BUILD <<'EOF'
load("//:verify.bzl", "check")
genrule(
  name = "check",
  outs = ["check.txt"],
  cmd = "echo %s > $@" % (check(),),
)
EOF
  bazel build //:check &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check.txt \
       || fail "use_netrc failed with falsy patterns"
}

# Sets up a repository rule that calls `read_user_netrc` and a target that
# compares the result with the value of `expected` in expected.bzl. Points
# HOME (USERPROFILE on Windows) at an empty directory named home.
function setup_read_user_netrc() {
  cat > def.bzl <<'EOF'
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_user_netrc")
def _impl(ctx):
  rc = read_user_netrc(ctx)
  ctx.file("data.bzl", "netrc = %s" % (rc,))
  ctx.file("BUILD", "")
  ctx.file("REPO.bazel", "")

netrcrepo = repository_rule(implementation = _impl)
EOF

  cat > $(setup_module_dot_bazel) <<'EOF'
netrcrepo = use_repo_rule("//:def.bzl", "netrcrepo")

netrcrepo(name = "netrc")
EOF

  cat > verify.bzl <<'EOF'
load("@netrc//:data.bzl", "netrc")
load("//:expected.bzl", "expected")

def check_equal_expected():
  print("Parsed value:   %s" % (netrc,))
  print("Expected value: %s" % (expected,))
  if netrc == expected:
    return "OK"
  else:
    return "BAD"
EOF
  cat > BUILD <<'EOF'
load ("//:verify.bzl", "check_equal_expected")
genrule(
  name = "check_expected",
  outs = ["check_expected.txt"],
  cmd = "echo %s > $@" % (check_equal_expected(),)
)
EOF

  mkdir home
  export HOME="$(pwd)/home"
  if is_windows; then
    export USERPROFILE="$(cygpath -m ${HOME})"
  fi
}

function test_read_user_netrc_honors_netrc_env() {
  setup_read_user_netrc
  cat > home/.netrc <<'EOF'
machine home.example.com login homeuser password homepass
EOF
  cat > alt-netrc <<'EOF'
machine alt.example.com login altuser password altpass
EOF
  export NETRC="$(pwd)/alt-netrc"
  if is_windows; then
    export NETRC="$(cygpath -m ${NETRC})"
  fi
  cat > expected.bzl <<'EOF'
expected = {
  "alt.example.com" : { "login" : "altuser", "password" : "altpass" },
}
EOF

  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Expected the file named by NETRC to be read instead of \$HOME/.netrc"
}

function test_read_user_netrc_reads_home_netrc() {
  setup_read_user_netrc
  unset NETRC
  cat > home/.netrc <<'EOF'
machine home.example.com login homeuser password homepass
EOF
  cat > expected.bzl <<'EOF'
expected = {
  "home.example.com" : { "login" : "homeuser", "password" : "homepass" },
}
EOF

  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Expected \$HOME/.netrc to be read"
}

function test_read_user_netrc_without_netrc_file() {
  setup_read_user_netrc
  unset NETRC
  cat > expected.bzl <<'EOF'
expected = {}
EOF

  bazel build //:check_expected &> $TEST_log || fail "Expected success"
  grep 'OK' `bazel info bazel-bin`/check_expected.txt \
       || fail "Expected an empty result without a .netrc file"
}

function test_read_user_netrc_missing_netrc_env_file() {
  setup_read_user_netrc
  cat > home/.netrc <<'EOF'
machine home.example.com login homeuser password homepass
EOF
  export NETRC="$(pwd)/does-not-exist"
  if is_windows; then
    export NETRC="$(cygpath -m ${NETRC})"
  fi
  cat > expected.bzl <<'EOF'
expected = {}
EOF

  bazel build //:check_expected &> $TEST_log \
      && fail "Expected failure when NETRC names a missing file"
  expect_log "does-not-exist"
}

function test_localhost_http_without_checksum() {
  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256="$(sha256sum x.tar | head -c 64)"
  serve_file x.tar

  # Localhost (127.0.0.1) is exempt from the http+checksum requirement,
  # so downloading without a checksum should succeed.
  # We use a custom repository rule instead of http_archive because we need
  # rctx.download() with allow_fail=True to verify the URL passes filtering.
  cat > $(setup_module_dot_bazel) <<EOF
local_http = use_repo_rule("//:local_http.bzl", "local_http")
local_http(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
)
EOF
  cat > local_http.bzl <<'EOF'
def _impl(rctx):
  result = rctx.download(
    url = rctx.attr.url,
    output = "x.tar",
    allow_fail = True,
  )
  if not result.success:
    fail("Download failed: " + str(result))
  rctx.extract("x.tar")
  rctx.delete("x.tar")

local_http = repository_rule(
  implementation = _impl,
  attrs = {"url": attr.string(mandatory = True)},
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it || fail "Expected success for localhost http without checksum"

  # Non-localhost http without checksum should still be rejected.
  bazel clean --expunge
  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://nonlocalhost.example.com:$nc_port/x.tar",
  build_file_content = "exports_files([\"file.txt\"])",
  strip_prefix = "x",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it > "${TEST_log}" 2>&1 && fail "Expected failure" || :
  expect_log 'plain http.*missing checksum'

  # http with a checksum should always succeed (even non-localhost).
  bazel clean --expunge
  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256 = "$sha256",
  build_file_content = "exports_files([\"file.txt\"])",
  strip_prefix = "x",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it || fail "Expected success when checksum is provided"

}

function tear_down() {
  shutdown_server
  if [ -d "${TEST_TMPDIR}/server_dir" ]; then
    # On Windows, the server process may not release file handles immediately,
    # so we need to retry the deletion.
    try_with_timeout rm -fr "${TEST_TMPDIR}/server_dir"
  fi
  true
}

function test_http_archive_netrc() {
  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file_auth x.tar
  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi
  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  netrc = "${netrc_dir}/.netrc",
  sha256="$sha256",
)
EOF
  cat > .netrc <<'EOF'
machine 127.0.0.1
login foo
password bar
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it \
      || fail "Expected success despite needing a file behind basic auth"
}

function test_http_archive_auth_patterns() {
  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file_auth x.tar
  netrc_dir="$(pwd)"
  if is_windows; then
    netrc_dir="$(cygpath -m ${netrc_dir})"
  fi
  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  netrc = "${netrc_dir}/.netrc",
  sha256="$sha256",
  auth_patterns = {
    "127.0.0.1": "Bearer <password>"
  }
)
EOF
  cat > .netrc <<'EOF'
machine 127.0.0.1
password TOKEN
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it \
      || fail "Expected success despite needing a file behind bearer auth"
}

function test_http_archive_implicit_netrc() {
  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file_auth x.tar

  export HOME=`pwd`
  if is_windows; then
    export USERPROFILE="$(cygpath -m ${HOME})"
  fi
  cat > .netrc <<'EOF'
machine 127.0.0.1
login foo
password bar
EOF

  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256="$sha256",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build //:it \
      || fail "Expected success despite needing a file behind basic auth"
}

function test_http_archive_credential_helper() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 3600

  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file_auth x.tar
  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256="$sha256",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build --credential_helper="${TEST_TMPDIR}/credhelper" //:it \
      || fail "Expected success despite needing a file behind credential helper"
}

function test_http_archive_credential_helper_overrides_netrc() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 3600

  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file_auth x.tar

  export HOME=`pwd`
  if is_windows; then
    export USERPROFILE="$(cygpath -m ${HOME})"
  fi
  cat > .netrc <<'EOF'
machine 127.0.0.1
login badusername
password badpassword
EOF

  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256="$sha256",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF
  bazel build --credential_helper="${TEST_TMPDIR}/credhelper" //:it \
      || fail "Expected success despite needing a file behind credential helper"
}

function test_disable_download_should_prevent_downloading() {
  mkdir x
  echo 'exports_files(["file.txt"])' > x/BUILD
  echo 'Hello World' > x/file.txt
  tar cvf x.tar x
  sha256=$(sha256sum x.tar | head -c 64)
  serve_file x.tar

  cat > $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
http_archive(
  name="ext",
  url = "http://127.0.0.1:$nc_port/x.tar",
  sha256="$sha256",
)
EOF
  cat > BUILD <<'EOF'
genrule(
  name = "it",
  srcs = ["@ext//x:file.txt"],
  outs = ["it.txt"],
  cmd = "cp $< $@",
)
EOF

  bazel build --repository_disable_download --repository_cache= //:it > "${TEST_log}" 2>&1 \
      && fail "Expected failure" || :
  expect_log "Failed to download repository @.*: download is disabled"
}

function test_no_restarts() {
  setup_starlark_repository

  echo foo > file1
  echo bar > file2

  cat >test.bzl <<EOF
def _impl(rctx):
  print("hello world!")
  print(rctx.read(Label("//:file1")))
  print(rctx.read(Label("//:file2")))
  rctx.file("BUILD", "filegroup(name='bar')")

repo = repository_rule(implementation=_impl, local=True)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Expected build to succeed"
  expect_log_n "hello world!" 1
}

function test_duplicate_value_in_environ() {
  cat > MODULE.bazel <<EOF
repo = use_repo_rule('//:def.bzl', 'repo')
repo(name='foo')
EOF

  touch BUILD
  cat > def.bzl <<'EOF'
def _impl(repository_ctx):
  repository_ctx.file("REPO.bazel")
  repository_ctx.file("BUILD", """filegroup(name="bar",srcs=[])""")

repo = repository_rule(
    implementation=_impl,
    environ=["FOO", "FOO"],
)
EOF

  FOO=bar bazel build @foo//:bar >& $TEST_log \
    || fail "Expected build to succeed"
}


function test_cred_helper_overrides_starlark_headers() {
  if is_windows; then
    # Skip on Windows: credential helper is a Python script.
    return
  fi

  setup_credential_helper 3600

  filename="cred_helper_starlark.txt"
  echo $filename > $filename
  sha256="$(sha256sum $filename | head -c 64)"
  serve_file_header_dump $filename credhelper_headers.json

  setup_starlark_repository

  cat > test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download(
    url = "http://127.0.0.1:$nc_port/$filename",
    output = "test.txt",
    sha256 = "$sha256",
    headers = {
      "Authorization": ["should be overidden"],
      "X-Custom-Token": ["foo"]
    }
  )

repo = repository_rule(implementation=_impl)
EOF


  bazel build --credential_helper="${TEST_TMPDIR}/credhelper" @foo//:all || fail "expected bazel to succeed"

  headers="${TEST_TMPDIR}/credhelper_headers.json"
  assert_contains '"Authorization": "Bearer TOKEN"' "$headers"
  assert_contains '"X-Custom-Token": "foo"' "$headers"
  assert_not_contains "should be overidden" "$headers"
}

function test_netrc_overrides_starlark_headers() {
  filename="netrc_headers.txt"
  echo $filename > $filename
  sha256="$(sha256sum $filename | head -c 64)"
  serve_file_header_dump $filename netrc_headers.json

  setup_starlark_repository

  cat > .netrc <<EOF
machine 127.0.0.1
login foo
password bar
EOF

  cat > test.bzl <<EOF
load("@bazel_tools//tools/build_defs/repo:utils.bzl", "read_netrc", "use_netrc")

def _impl(repository_ctx):
  url = "http://127.0.0.1:$nc_port/$filename"
  netrc = read_netrc(repository_ctx, repository_ctx.attr.netrc)
  auth = use_netrc(netrc, [url], {})
  repository_ctx.file("BUILD")
  repository_ctx.download(
    url = url,
    output = "$filename",
    sha256 = "$sha256",
    headers = {
      "Authorization": ["should be overidden"],
      "X-Custom-Token": ["foo"]
    },
    auth = auth
  )

repo = repository_rule(implementation=_impl, attrs = {"netrc": attr.label(default = ":.netrc")})
EOF


  bazel build @foo//:all || fail "expected bazel to succeed"

  headers="${TEST_TMPDIR}/netrc_headers.json"
  assert_contains '"Authorization": "Basic Zm9vOmJhcg=="' "$headers"
  assert_contains '"X-Custom-Token": "foo"' "$headers"
  assert_not_contains "should be overidden" "$headers"
}


function test_starlark_headers_override_default_headers() {

  filename="default_headers.txt"
  echo $filename > $filename
  sha256="$(sha256sum $filename | head -c 64)"
  serve_file_header_dump $filename default_headers.json

  setup_starlark_repository

  cat > test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download(
    url = "http://127.0.0.1:$nc_port/$filename",
    output = "$filename",
    sha256 = "$sha256",
    headers = {
      "Accept": ["application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json"],
    }
  )

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:all || fail "expected bazel to succeed"

  headers="${TEST_TMPDIR}/default_headers.json"
  assert_contains '"Accept": "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json"' "$headers"
  assert_not_contains '"Accept": "text/html, image/gif, image/jpeg, */*"' "$headers"
}

function test_invalid_starlark_headers() {

  filename="invalid_headers.txt"
  echo $filename > $filename
  sha256="$(sha256sum $filename | head -c 64)"
  serve_file_header_dump $filename invalid_headers.json

  setup_starlark_repository

  cat > test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download(
    url = "http://127.0.0.1:$nc_port/$filename",
    output = "$filename",
    sha256 = "$sha256",
    headers = {
      "Accept": 1,
    }
  )

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:all >& $TEST_log && fail "expected bazel to fail" || :
  expect_log "headers argument must be a dict whose keys are string and whose values are either string or sequence of string"
}

function test_string_starlark_headers() {

  filename="string_headers.txt"
  echo $filename > $filename
  sha256="$(sha256sum $filename | head -c 64)"
  serve_file_header_dump $filename string_headers.json

  setup_starlark_repository

  cat > test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.file("BUILD")
  repository_ctx.download(
    url = "http://127.0.0.1:$nc_port/$filename",
    output = "$filename",
    sha256 = "$sha256",
    headers = {
      "Accept": "application/text",
    }
  )

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:all || fail "expected bazel to succeed"
  headers="${TEST_TMPDIR}/string_headers.json"
  assert_contains '"Accept": "application/text"' "$headers"
}

function test_repo_boundary_files() {
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r', srcs=glob(['*']))")
r = repository_rule(_r)
EOF

  bazel query --output=build @r > output || fail "expected bazel to succeed"
  assert_contains 'REPO.bazel' output
}

function test_repo_mapping_change_in_rule_impl() {
  # regression test for #20722
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
bazel_dep(name="foo", repo_name="data")
local_path_override(module_name="foo", path="foo")
bazel_dep(name="bar")
local_path_override(module_name="bar", path="bar")
EOF
  touch BUILD
  echo 'load("@r//:r.bzl", "pi"); print(pi)' > WORKSPACE.bzlmod
  cat > r.bzl <<EOF
def _r(rctx):
  print("I see: " + str(Label("@data")))
  rctx.file("BUILD", "filegroup(name='r')")
  rctx.file("r.bzl", "pi=3.14")
r=repository_rule(_r)
EOF
  mkdir foo
  cat > foo/MODULE.bazel <<EOF
module(name="foo")
EOF
  mkdir bar
  cat > bar/MODULE.bazel <<EOF
module(name="bar")
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@foo+//:data"

  # So far, so good. Now we make `@data` point to bar instead!
  cat > MODULE.bazel <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
bazel_dep(name="foo")
local_path_override(module_name="foo", path="foo")
bazel_dep(name="bar", repo_name="data")
local_path_override(module_name="bar", path="bar")
EOF
  # for the repo `r`, nothing except the repo mapping has changed.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@bar+//:data"
}

function test_repo_mapping_change_in_bzl_init() {
  # same as above, but tests .bzl init time repo mapping usages
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
bazel_dep(name="foo", repo_name="data")
local_path_override(module_name="foo", path="foo")
bazel_dep(name="bar")
local_path_override(module_name="bar", path="bar")
EOF
  touch BUILD
  echo 'load("@r//:r.bzl", "pi"); print(pi)' > WORKSPACE.bzlmod
  cat > r.bzl <<EOF
CONSTANT = Label("@data")
def _r(rctx):
  print("I see: " + str(CONSTANT))
  rctx.file("BUILD", "filegroup(name='r')")
  rctx.file("r.bzl", "pi=3.14")
r=repository_rule(_r)
EOF
  mkdir foo
  cat > foo/MODULE.bazel <<EOF
module(name="foo")
EOF
  mkdir bar
  cat > bar/MODULE.bazel <<EOF
module(name="bar")
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@foo+//:data"

  # So far, so good. Now we make `@data` point to bar instead!
  cat > MODULE.bazel <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
bazel_dep(name="foo")
local_path_override(module_name="foo", path="foo")
bazel_dep(name="bar", repo_name="data")
local_path_override(module_name="bar", path="bar")
EOF
  # for the repo `r`, nothing except the repo mapping has changed.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@bar+//:data"
}

function test_repo_mapping_change_in_rule_impl_from_other_module() {
  # same as above, but the repo rule is defined in a module whose repo mapping
  # changes while the main repo mapping stays the same
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("@foo//:r.bzl", "r")
r(name = "r")
bazel_dep(name="foo")
local_path_override(module_name="foo", path="foo")
local_path_override(module_name="bar", path="bar")
local_path_override(module_name="baz", path="baz")
EOF
  touch BUILD
  mkdir foo
  touch foo/BUILD
  cat > foo/MODULE.bazel <<EOF
module(name="foo")
bazel_dep(name="bar", repo_name="data")
bazel_dep(name="baz")
EOF
  cat > foo/r.bzl <<EOF
def _r(rctx):
  print("I see: " + str(Label("@data")))
  rctx.file("BUILD", "filegroup(name='r')")
r=repository_rule(_r)
EOF
  mkdir bar
  cat > bar/MODULE.bazel <<EOF
module(name="bar")
EOF
  mkdir baz
  cat > baz/MODULE.bazel <<EOF
module(name="baz")
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@bar+//:data"

  cat > foo/MODULE.bazel <<EOF
module(name="foo")
bazel_dep(name="bar")
bazel_dep(name="baz", repo_name="data")
EOF
  # for the repo `r`, nothing except the repo mapping of @foo has changed.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: @@baz+//:data"
}

function test_local_repo_not_refetched_on_unrelated_change() {
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r", value = "unchanged")
r(name = "s", value = "old")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  print("Fetching " + rctx.attr.value)
  rctx.file("BUILD", "filegroup(name='f')")
r=repository_rule(_r, attrs={"value": attr.string()}, local=True)
EOF

  bazel build @r//:f @s//:f >& $TEST_log || fail "expected bazel to succeed"
  expect_log "Fetching unchanged"
  expect_log "Fetching old"

  cat > MODULE.bazel <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r", value = "unchanged")
r(name = "s", value = "new")
EOF
  bazel build @r//:f @s//:f >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "Fetching unchanged"
  expect_log "Fetching new"
}

function test_file_watching_inside_working_dir() {
  # when reading a file inside the working directory (where the repo
  # is to be fetched), we shouldn't watch it.
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  rctx.file("data.txt", "nothing")
  print("I see: " + rctx.read("data.txt"))
  rctx.file("data.txt", "something")
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # Running Bazel again shouldn't cause a refetch, despite "data.txt"
  # having been written to after the read.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"
}

function test_file_watching_inside_working_dir_forcing_error() {
  # when reading a file inside the working directory (where the repo
  # is to be fetched), we shouldn't watch it. Forcing the watch should
  # result in an error.
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  rctx.file("data.txt", "nothing")
  print("I see: " + rctx.read("data.txt", watch="yes"))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log && fail "expected bazel to fail"
  expect_log "attempted to watch path under working directory"
}

function test_file_watching_outside_workspace() {
  # when reading a file outside the Bazel workspace, we should watch it.
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  mkdir -p "${outside_dir}"
  echo nothing > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  print("I see: " + rctx.read("${outside_dir}/data.txt"))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # Running Bazel again shouldn't cause a refetch.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # But changing the outside file should cause a refetch.
  echo something > ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: something"
}

function test_file_watching_in_other_repo() {
  # when reading a file in another repo, we should watch it.
  local outside_dir="${TEST_TMPDIR}/outside_dir"
  mkdir -p "${outside_dir}"
  echo nothing > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "nothing")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  # intentionally grab a file that's not directly addressable by a label
  otherfile = rctx.path(Label("@bar//subpkg:BUILD")).dirname.dirname.get_child("data.txt")
  print("I see: " + rctx.read(otherfile))
foo=repository_rule(_foo)
def _bar(rctx):
  rctx.file("subpkg/BUILD")
  rctx.file("data.txt", rctx.attr.data)
bar=repository_rule(_bar, attrs={"data":attr.string()})
EOF

  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # Running Bazel again shouldn't cause a refetch.
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # But changing the file inside @bar should cause @foo to refetch.
  cat > MODULE.bazel <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "something")
EOF
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: something"
}

function test_incompatible_no_implicit_watch_label() {
  # when reading a file through a label with watch="no", we should not watch it.
  local outside_dir="${TEST_TMPDIR}/outside_dir"
  mkdir -p "${outside_dir}"
  echo nothing > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "fire")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  # Resolve both through rctx.path and directly.
  label = Label("@bar//subpkg:data.txt")
  print("(path) I see: " + rctx.read(rctx.path(label), watch="no"))
  print("(direct) I see: " + rctx.read(label, watch="no"))
foo=repository_rule(_foo)
def _bar(rctx):
  rctx.file("subpkg/BUILD")
  rctx.file("subpkg/data.txt", rctx.attr.data)
bar=repository_rule(_bar, attrs={"data":attr.string()})
EOF

  bazel build --incompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "(path) I see: fire"
  expect_log "(direct) I see: fire"

  # Running Bazel again shouldn't cause a refetch.
  bazel build --incompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # Even changing the file shouldn't cause a refetch.
  cat > MODULE.bazel <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "nothing")
EOF
  bazel build --incompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"
}

function test_no_incompatible_no_implicit_watch_label() {
  # when reading a file through a label with watch="no", we do watch it.
  local outside_dir="${TEST_TMPDIR}/outside_dir"
  mkdir -p "${outside_dir}"
  echo nothing > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "fire")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  # Resolve both through rctx.path and directly.
  label = Label("@bar//subpkg:data.txt")
  print("(direct) I see: " + rctx.read(label, watch="no"))
foo=repository_rule(_foo)
def _bar(rctx):
  rctx.file("subpkg/BUILD")
  rctx.file("subpkg/data.txt", rctx.attr.data)
bar=repository_rule(_bar, attrs={"data":attr.string()})
EOF

  bazel build --noincompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "(direct) I see: fire"

  # Running Bazel again shouldn't cause a refetch.
  bazel build --noincompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # Changing the file should cause a refetch.
  cat > MODULE.bazel <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "nothing")
EOF
  bazel build --noincompatible_no_implicit_watch_label @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see:"
}

function test_bad_marker_file_ignored() {
  # when reading a file in another repo, we should watch it.
  local outside_dir="${TEST_TMPDIR}/outside_dir"
  mkdir -p "${outside_dir}"
  echo nothing > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar", data = "nothing")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  # intentionally grab a file that's not directly addressable by a label
  otherfile = rctx.path(Label("@bar//subpkg:BUILD")).dirname.dirname.get_child("data.txt")
  print("I see: " + rctx.read(otherfile))
foo=repository_rule(_foo)
def _bar(rctx):
  rctx.file("subpkg/BUILD")
  rctx.file("data.txt", rctx.attr.data)
bar=repository_rule(_bar, attrs={"data":attr.string()})
EOF

  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  local marker_file=$(bazel info output_base)/external/@+foo+foo.marker
  # the marker file for this repo should contain a reference to "@@+bar+bar". Mangle that.
  sed -i'' -e 's/@@+bar+bar/@@LOL@@LOL/g' ${marker_file}

  # Running Bazel again shouldn't crash, and should result in a refetch.
  bazel shutdown
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # Test to clear the marker file.
  echo > ${marker_file}

  # Running Bazel again shouldn't crash, and should result in a refetch.
  bazel shutdown
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"
}

function test_file_watching_in_undefined_repo() {
  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:foo.bzl", "foo")
foo(name = "foo")
EOF
  touch BUILD
  cat > foo.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  # this repo might not have been defined yet
  rctx.watch("../+bar+bar/BUILD")
  print("I see something!")
foo=repository_rule(_foo)
EOF

  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see something!"

  # Defining @@+_repo_rules+bar should now cause @foo to refetch.
  cat >> MODULE.bazel <<EOF
bar = use_repo_rule("//:bar.bzl", "bar")
bar(name = "bar")
EOF
  cat > bar.bzl <<EOF
def _bar(rctx):
  rctx.file("BUILD", "filegroup(name='bar')")
bar=repository_rule(_bar)
EOF
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see something!"

  # However, just adding a random other repo shouldn't alert @foo.
  cat >> MODULE.bazel <<EOF
bar(name = "baz")
EOF
  bazel build @foo >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see something!"
}

function test_file_watching_in_other_repo_cycle() {
  cat > $(setup_module_dot_bazel) <<EOF
foo = use_repo_rule("//:r.bzl", "foo")
foo(name = "foo")
bar = use_repo_rule("//:r.bzl", "bar")
bar(name = "bar")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _foo(rctx):
  rctx.file("BUILD", "filegroup(name='foo')")
  print("I see: " + rctx.read(Label("@bar//:BUILD")))
foo=repository_rule(_foo)
def _bar(rctx):
  rctx.file("BUILD", "filegroup(name='bar')")
  print("I see: " + rctx.read(Label("@foo//:BUILD")))
bar=repository_rule(_bar)
EOF

  bazel build @foo >& $TEST_log && fail "expected bazel to fail!"
  expect_log "Circular definition of repositories"
}

function test_watch_file_status_change() {
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  mkdir -p "${outside_dir}"
  echo something > ${outside_dir}/data.txt

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  data_file = rctx.path("${outside_dir}/data.txt")
  rctx.watch(data_file, "${outside_dir}/other.txt")
  if not data_file.exists:
    print("I see nothing")
  elif data_file.is_dir:
    print("I see a directory")
  else:
    print("I see: " + rctx.read(data_file, watch="no"))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: something"

  echo created > "${outside_dir}/other.txt"
  bazel build @r >& "$TEST_log" || fail "expected bazel to succeed"
  expect_log "I see: something"

  # test that all kinds of transitions between file, dir, and noent are watched

  rm ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see nothing"

  mkdir ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see a directory"

  rm -r ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see nothing"

  echo something again > ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: something again"

  rm ${outside_dir}/data.txt
  mkdir ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see a directory"

  rm -r ${outside_dir}/data.txt
  echo something yet again > ${outside_dir}/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: something yet again"
}

function test_watch_file_status_change_dangling_symlink() {
  if is_windows; then
    # symlinks on Windows... annoying
    return
  fi
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  mkdir -p "${outside_dir}"
  ln -s ${outside_dir}/pointee ${outside_dir}/pointer

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  data_file = rctx.path("${outside_dir}/pointer")
  rctx.watch(data_file)
  if not data_file.exists:
    print("I see nothing")
  elif data_file.is_dir:
    print("I see a directory")
  else:
    print("I see: " + rctx.read(data_file))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see nothing"

  echo haha > ${outside_dir}/pointee
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: haha"

  rm ${outside_dir}/pointee
  mkdir ${outside_dir}/pointee
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see a directory"
}

function test_watch_file_status_change_symlink_parent() {
  if is_windows; then
    # symlinks on Windows... annoying
    return
  fi
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  mkdir -p "${outside_dir}/a"

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  data_file = rctx.path("${outside_dir}/a/b/c")
  rctx.watch(data_file)
  if not data_file.exists:
    print("I see nothing")
  elif data_file.is_dir:
    print("I see a directory")
  else:
    print("I see: " + rctx.read(data_file))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see nothing"

  mkdir -p ${outside_dir}/a/b
  echo blah > ${outside_dir}/a/b/c
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: blah"

  rm -rf ${outside_dir}/a/b
  ln -s ${outside_dir}/d ${outside_dir}/a/b
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see nothing"

  mkdir ${outside_dir}/d
  echo bleh > ${outside_dir}/d/c
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bleh"
}

function test_path_readdir_watches_dirents() {
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  touch ${outside_dir}/foo
  touch ${outside_dir}/bar
  touch ${outside_dir}/baz

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  outside_dir = rctx.path("${outside_dir}")
  print("I see: " + ",".join(sorted([p.basename for p in outside_dir.readdir()])))
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar,baz,foo"

  # changing the contents of a file under there shouldn't trigger a refetch.
  echo haha > ${outside_dir}/foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # adding a file should trigger a refetch.
  touch ${outside_dir}/quux
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar,baz,foo,quux"

  # removing a file should trigger a refetch.
  rm ${outside_dir}/baz
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar,foo,quux"

  # changing a file to a directory shouldn't trigger a refetch.
  rm ${outside_dir}/bar
  mkdir ${outside_dir}/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  # changing entries in subdirectories shouldn't trigger a refetch.
  touch ${outside_dir}/bar/inner
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"
}

function test_watch_tree() {
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  touch ${outside_dir}/foo
  touch ${outside_dir}/bar
  touch ${outside_dir}/baz
  mkdir ${outside_dir}/.ignored
  touch ${outside_dir}/.ignored/qux
  mkdir -p ${outside_dir}/other/dir/not/.ignored
  touch ${outside_dir}/other/dir/not/.ignored/grault

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  print("I'm running!")
  rctx.watch_tree("${outside_dir}", exclude=[".ignored/**"])
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"

  # changing the contents of a file under there should trigger a refetch.
  echo haha > ${outside_dir}/foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"

  # Same with this other file, which is NOT ignored.
  echo haha > ${outside_dir}/other/dir/not/.ignored/grault
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"

  # changing the contents under an excluded directory does nothing
  echo haha > ${outside_dir}/.ignored/qux
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I'm running!"

  # adding a file should trigger a refetch.
  touch ${outside_dir}/quux
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"

  # adding a file under an excluded directory does nothing
  touch ${outside_dir}/.ignored/corge
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I'm running!"

  # just touching an existing file shouldn't cause a refetch.
  touch ${outside_dir}/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I'm running!"

  # changing a file to a directory should trigger a refetch.
  rm ${outside_dir}/baz
  mkdir ${outside_dir}/baz
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"

  # changing entries in subdirectories should trigger a refetch.
  touch ${outside_dir}/baz/inner
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I'm running!"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/30883.
function test_path_readdir_deleted_dir() {
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  p = rctx.workspace_root.get_child("foo")
  rctx.watch(p)
  if p.exists:
    print("I see: " + ",".join(sorted([c.basename for c in p.readdir()])))
  else:
    print("I see: nothing")
  rctx.file("BUILD", "filegroup(name='r')")
r=repository_rule(_r)
EOF

  mkdir foo
  touch foo/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar"

  # deleting the watched directory should trigger a refetch, not an error.
  rm -r foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # recreating the watched directory should trigger a refetch again.
  mkdir foo
  touch foo/quux
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: quux"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/30883.
function test_path_readdir_deleted_dir_without_watch() {
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  p = rctx.workspace_root.get_child("foo")
  if p.exists:
    print("I see: " + ",".join(sorted([c.basename for c in p.readdir()])))
  else:
    print("I see: nothing")
  rctx.file("BUILD", "filegroup(name='r')")
r=repository_rule(_r)
EOF

  mkdir foo
  touch foo/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar"

  # deleting the directory whose entries are watched should trigger a refetch,
  # not an error.
  rm -r foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/30883.
function test_watch_tree_deleted_dir() {
  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  p = rctx.workspace_root.get_child("foo")
  rctx.watch(p)
  if p.is_dir:
    rctx.watch_tree(p)
    print("I see: a directory")
  else:
    print("I see: nothing")
  rctx.file("BUILD", "filegroup(name='r')")
r=repository_rule(_r)
EOF

  mkdir -p foo/sub
  touch foo/sub/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: a directory"

  # deleting the watched directory tree should trigger a refetch, not an error.
  rm -r foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: nothing"

  # recreating the watched directory tree should trigger a refetch again.
  mkdir foo
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: a directory"
}

function test_copy_directory() {
  local outside_dir=$(mktemp -d "${TEST_TMPDIR}/testXXXXXX")
  mkdir -p ${outside_dir}/tree/sub
  echo one > ${outside_dir}/tree/sub/data.txt
  echo '#!/bin/sh' > ${outside_dir}/tree/tool.sh
  chmod +x ${outside_dir}/tree/tool.sh
  echo linked > ${outside_dir}/linked.txt
  ln -s ../linked.txt ${outside_dir}/tree/link.txt
  ln -s sub ${outside_dir}/tree/sub_link

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  rctx.file("BUILD", "filegroup(name='r')")
  rctx.file("copy/sub/kept.txt", "kept")
  rctx.copy("${outside_dir}/tree", "copy", executable = False)
  rctx.copy("${outside_dir}/tree/tool.sh", "copy/tool.sh")
  print("I see: " + rctx.read("copy/sub/data.txt").strip())
r=repository_rule(_r)
EOF

  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: one"
  local repo_dir="$(bazel info output_base)/external/+r+r"
  assert_equals "kept" "$(cat ${repo_dir}/copy/sub/kept.txt)"
  assert_equals "linked" "$(cat ${repo_dir}/copy/link.txt)"
  assert_equals "one" "$(cat ${repo_dir}/copy/sub_link/data.txt)"
  [[ ! -L ${repo_dir}/copy/link.txt ]] || fail "expected link.txt to be a copy"
  [[ ! -L ${repo_dir}/copy/sub_link ]] || fail "expected sub_link to be a copy"
  if ! is_windows; then
    [[ -x ${repo_dir}/copy/tool.sh ]] || fail "expected tool.sh to be executable"
    [[ ! -x ${repo_dir}/copy/sub/data.txt ]] \
      || fail "expected data.txt to not be executable"
  fi

  # the copied directory tree is watched by default.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"

  echo two > ${outside_dir}/tree/sub/data.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: two"

  if is_windows; then
    # The symlinks created above may be copies.
    return 0
  fi

  # the targets of symlinks are also watched.
  echo relinked > ${outside_dir}/linked.txt
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: two"
  assert_equals "relinked" "$(cat ${repo_dir}/copy/link.txt)"
}

# Documents the current behavior when a directory whose entries are recorded
# as a repo or module extension input becomes non-readable between builds: the
# build fails. This is not necessarily the desired behavior.
function test_path_readdir_unreadable_dir() {
  if is_windows; then
    echo "Skipping test on Windows (no POSIX permissions)"
    return 0
  fi
  if [[ "$(id -u)" == 0 ]]; then
    echo "Skipping test when running as root (permissions are not enforced)"
    return 0
  fi

  cat > $(setup_module_dot_bazel) <<EOF
r = use_repo_rule("//:r.bzl", "r")
r(name = "r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
def _r(rctx):
  p = rctx.workspace_root.get_child("foo")
  rctx.watch(p)
  if p.exists:
    print("I see: " + ",".join(sorted([c.basename for c in p.readdir()])))
  else:
    print("I see: nothing")
  rctx.file("BUILD", "filegroup(name='r')")
r=repository_rule(_r)
EOF

  mkdir foo
  touch foo/bar
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "I see: bar"

  chmod 000 foo
  local exit_code=0
  bazel build @r >& $TEST_log || exit_code=$?
  chmod 755 foo
  (( exit_code != 0 )) || fail "expected bazel to fail"
  expect_log "foo (Permission denied)"

  bazel shutdown
  chmod 000 foo
  exit_code=0
  bazel build @r >& $TEST_log || exit_code=$?
  chmod 755 foo
  (( exit_code != 0 )) || fail "expected bazel to fail"
  expect_log "foo (Permission denied)"

  # After the directory becomes readable again, the build succeeds without a
  # refetch since its contents didn't change.
  bazel build @r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "I see:"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/21823.
function test_repository_cache_concurrency() {
  sha=cd55a062e763b9349921f0f5db8c3933288dc8ba4f76dd9416aac68acee3cb94

  cat > MODULE.bazel <<EOF
http_file = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")
[
  http_file(
    name = "repo" + str(i),
    url = "https://mirror.bazel.build/github.com/bazelbuild/bazel-skylib/releases/download/1.5.0/bazel-skylib-1.5.0.tar.gz",
    sha256 = "$sha",
  )
  for i in range(100)
]
EOF
  cat > BUILD <<'EOF'
FILES = ["@repo{}//file".format(i) for i in range(100)]
filegroup(
  name = "files",
  srcs = FILES,
)
genrule(
  name = "unique_hashes",
  srcs = [":files"],
  outs = ["unique_hashes"],
  cmd = """
# Get the unique sha256 hashes of the files.
sha256sum $(execpaths :files) |
  cut -d' ' -f1 |
  sort |
  uniq > $@
""".format(),
)
EOF

  repo_cache_dir=$TEST_TMPDIR/repository_cache
  trap 'rm -rf ${repo_cache_dir}' EXIT
  bazel build --repository_cache="$repo_cache_dir" --action_env=PATH \
    //:unique_hashes >& $TEST_log || fail "expected bazel to succeed"
  assert_equals 1 "$(wc -l < bazel-bin/unique_hashes | tr -d ' ')"
  assert_equals $sha "$(cat bazel-bin/unique_hashes)"

  # Verify that the repository cache entry has been created.
  cache_entry="$repo_cache_dir/content_addressable/sha256/$sha/file"
  echo "$sha $cache_entry" | sha256sum --check || fail "sha256 mismatch"
}

function test_keep_going_weird_deadlock() {
  # regression test for b/330892334
  if is_windows; then
    # no symlinks on windows
    return
  fi
  cat > $(setup_module_dot_bazel) <<EOF
r=use_repo_rule("//:r.bzl", "r")
r(name="r")
EOF
  touch BUILD
  cat > r.bzl <<EOF
r=repository_rule(lambda rctx: rctx.read(Label("//blarg")))
EOF

  # make //blarg a bad package by creating a symlink cycle (note that just the package not
  # existing is not enough to make the PackageLookupFunction fail)
  mkdir blarg
  cd blarg
  ln -s BUILD DUILB
  ln -s DUILB BUILD
  cd ..

  # now build both //blarg and @r. The latter depends on the former, which is in error.
  # with --keep_going, this could result in a deadlock.
  bazel build --keep_going //blarg @r >& $TEST_log && fail "bazel somehow succeeded"
  expect_log "no such package 'blarg': Symlink cycle detected while trying to find BUILD file"
}

function test_legacy_label_print() {
    cat > $(setup_module_dot_bazel) <<'EOF'
my_repository_rule = use_repo_rule("//:my_repository_rule.bzl", "my_repository_rule")

my_repository_rule(
    name = "my_first_repo",
)

my_repository_rule(
    name = "my_second_repo",
)
EOF
    cat > my_repository_rule.bzl <<'EOF'
def _my_repository_rule_impl(rctx):
    print("main repo:", Label("@@//:foo"), str(Label("@@//:foo")))
    print("my_first_repo:", Label("@my_first_repo//:foo"), str(Label("@my_first_repo//:foo")))
    print("my_second_repo:", Label("@my_first_repo//:foo"), str(Label("@my_first_repo//:foo")))
    rctx.file("WORKSPACE")
    rctx.file("BUILD", "filegroup(name='foo',visibility=['//visibility:public'])")

my_repository_rule = repository_rule(
    implementation = _my_repository_rule_impl,
)
EOF
    cat > BUILD <<'EOF'
filegroup(
    name = "foo",
    srcs = [
        "@my_first_repo//:foo",
        "@my_second_repo//:foo",
    ],
)
EOF
    bazel build //:foo >& $TEST_log || fail "expected bazel to succeed"
    expect_log "main repo: //:foo @@//:foo"
    expect_log "my_first_repo: @my_first_repo//:foo @@+my_repository_rule+my_first_repo//:foo"
    expect_log "my_second_repo: @my_first_repo//:foo @@+my_repository_rule+my_first_repo//:foo"
}

function test_execute_environment_remove_vars() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
my_repo = use_repo_rule("//:repo.bzl", "my_repo")
my_repo(name="repo")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  st = ctx.execute(
    ["env"],
    environment = {
      "CLIENT_ENV_REMOVED": None,
      "REPO_ENV_REMOVED": None,
    },
  )
  if st.return_code:
    fail("Command did not succeed")
  vars = {line.partition("=")[0]: line.partition("=")[-1] for line in st.stdout.split("\n")}
  if "CLIENT_ENV_REMOVED" in vars:
    fail("CLIENT_ENV_REMOVED should not be in the environment")
  if "REPO_ENV_REMOVED" in vars:
    fail("REPO_ENV_REMOVED should not be in the environment")
  if vars.get("CLIENT_ENV_PRESENT") != "value1":
    fail("CLIENT_ENV_PRESENT has wrong value: " + vars.get("CLIENT_ENV_PRESENT"))
  if vars.get("REPO_ENV_PRESENT") != "value3":
    fail("REPO_ENV_PRESENT has wrong value: " + vars.get("REPO_ENV_PRESENT"))

  ctx.file("BUILD", "exports_files(['data.txt'])")

my_repo = repository_rule(_impl)
EOF

  CLIENT_ENV_PRESENT=value1 CLIENT_ENV_REMOVED=value2 \
   bazel build \
    --repo_env=REPO_ENV_PRESENT=value3 --repo_env=REPO_ENV_REMOVED=value4 \
    @repo//... &> $TEST_log || fail "expected Bazel to succeed"
}

function test_execute_environment_repo_env_ignores_action_env_off() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
my_repo = use_repo_rule("//:repo.bzl", "my_repo")
my_repo(name="repo")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  st = ctx.execute(
    ["env"],
  )
  if st.return_code:
    fail("Command did not succeed")
  vars = {line.partition("=")[0]: line.partition("=")[-1] for line in st.stdout.strip().split("\n")}
  if vars.get("ACTION_ENV_PRESENT") != "value1":
    fail("ACTION_ENV_PRESENT has wrong value: " + vars.get("ACTION_ENV_PRESENT"))
  ctx.file("BUILD", "exports_files(['data.txt'])")
my_repo = repository_rule(_impl)
EOF

  bazel build \
    --noincompatible_repo_env_ignores_action_env \
    --action_env=ACTION_ENV_PRESENT=value1 \
    @repo//... &> $TEST_log || fail "expected Bazel to succeed"
}

function test_execute_environment_repo_env_ignores_action_env_on() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
my_repo = use_repo_rule("//:repo.bzl", "my_repo")
my_repo(name="repo")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  st = ctx.execute(
    ["env"],
  )
  if st.return_code:
    fail("Command did not succeed")
  vars = {line.partition("=")[0]: line.partition("=")[-1] for line in st.stdout.strip().split("\n")}
  if "ACTION_ENV_REMOVED" in vars:
    fail("ACTION_ENV_REMOVED should not be in the environment")
  ctx.file("BUILD", "exports_files(['data.txt'])")
my_repo = repository_rule(_impl)
EOF

  bazel build \
    --incompatible_repo_env_ignores_action_env \
    --action_env=ACTION_ENV_REMOVED=value1 \
    @repo//... &> $TEST_log || fail "expected Bazel to succeed"
}

function test_execute_environment_strict_vars() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
my_repo = use_repo_rule("//:repo.bzl", "my_repo")
my_repo(name="repo")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  st = ctx.execute(
    ["env"],
  )
  if st.return_code:
    fail("Command did not succeed")
  vars = {line.partition("=")[0]: line.partition("=")[-1] for line in st.stdout.strip().split("\n")}
  if vars.get("CLIENT_ENV_PRESENT") != "value1":
    fail("CLIENT_ENV_PRESENT has wrong value: " + vars.get("CLIENT_ENV_PRESENT"))
  if "CLIENT_ENV_REMOVED" in vars:
    fail("CLIENT_ENV_REMOVED should not be in the environment")
  if vars.get("REPO_ENV_PRESENT") != "value3":
    fail("REPO_ENV_PRESENT has wrong value: " + vars.get("REPO_ENV_PRESENT"))
  if "PATH" not in vars:
    fail("PATH should be in the environment")
  if ctx.os.name.startswith("windows") and "PATHEXT" not in vars:
    fail("PATHEXT should be in the environment (on Windows)")
  ctx.file("BUILD", "exports_files(['data.txt'])")
my_repo = repository_rule(_impl)
EOF

  CLIENT_ENV_PRESENT=value1 CLIENT_ENV_REMOVED=value2 PATHEXT=".COM;.EXE;.BAT;.CMD;"\
  bazel build \
    --experimental_strict_repo_env \
    --repo_env=CLIENT_ENV_PRESENT \
    --repo_env=REPO_ENV_PRESENT=value3 \
    @repo//... &> $TEST_log || fail "expected Bazel to succeed"
}

function test_dependency_on_repo_with_invalid_name() {
  cat >> $(setup_module_dot_bazel) <<'EOF'
my_repo = use_repo_rule("//:repo.bzl", "my_repo")
my_repo(name="repo")
EOF
  touch BUILD
  cat > repo.bzl <<'EOF'
def _impl(ctx):
  ctx.read("../@invalid_name@/file")

my_repo = repository_rule(_impl)
EOF

  bazel build @repo//... &> $TEST_log && fail "expected Bazel to fail"
  expect_not_log "Unrecoverable error"
  expect_log "attempted to watch path under external repository directory: invalid repository name '@invalid_name@'"
}

function test_load_and_execute_wasm() {
  setup_starlark_repository

  declare -r exec_wasm="$(rlocation "io_bazel/src/test/shell/bazel/testdata/exec_wasm.wasm")"
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  wasm_file = "$exec_wasm"
  wasm_module = repository_ctx.load_wasm("$exec_wasm")

  result_ok = repository_ctx.execute_wasm(wasm_module, "run_ok", input="")
  print('result_ok.output: %r' % (result_ok.output,))
  print('result_ok.return_code: %r' % (result_ok.return_code,))
  print('result_ok.error_message: %r' % (result_ok.error_message,))

  result_err = repository_ctx.execute_wasm(wasm_module, "run_err", input="")
  print('result_err.output: %r' % (result_err.output,))
  print('result_err.return_code: %r' % (result_err.return_code,))
  print('result_err.error_message: %r' % (result_err.error_message,))

  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))

repo = repository_rule(implementation=_impl, local=True)
EOF

  bazel build --experimental_repository_ctx_execute_wasm @foo//:bar >& $TEST_log \
    || fail "Expected build to succeed"

  expect_log 'result_ok.output: "ok"'
  expect_log 'result_ok.return_code: 0'
  expect_log 'result_ok.error_message: ""'

  expect_log 'result_err.output: "err"'
  expect_log 'result_err.return_code: 1'
  expect_log 'result_err.error_message: ""'
}

function test_wasm_compilation() {
  setup_starlark_repository

  declare -r exec_wasm="$(rlocation "io_bazel/src/test/shell/bazel/testdata/exec_wasm.wasm")"
  cat >test.bzl <<EOF
def _impl(repository_ctx):
  wasm_file = "$exec_wasm"
  wasm_module = repository_ctx.load_wasm("$exec_wasm", compile=True)

  result_ok = repository_ctx.execute_wasm(wasm_module, "run_ok", input="")
  print('result_ok.output: %r' % (result_ok.output,))
  print('result_ok.return_code: %r' % (result_ok.return_code,))
  print('result_ok.error_message: %r' % (result_ok.error_message,))

  # Symlink so a repository is created
  repository_ctx.symlink(repository_ctx.path("$repo2"), repository_ctx.path(""))

repo = repository_rule(implementation=_impl, local=True)
EOF

  bazel build --experimental_repository_ctx_execute_wasm --experimental_repository_ctx_wasm_compilation @foo//:bar >& $TEST_log \
    || fail "Expected build to succeed"

  expect_log 'result_ok.output: "ok"'
  expect_log 'result_ok.return_code: 0'
  expect_log 'result_ok.error_message: ""'
}

function test_resolved_attributes_shows_no_message_if_unchanged() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
repo = use_repo_rule("//:repo.bzl", "repo")
repo(
  name = "repo",
  attr1 = "value1",
  attr3 = "//:default",
)
EOF
  touch BUILD
  cat >repo.bzl <<'EOF'
def _impl(repository_ctx):
  repository_ctx.file("BUILD", "filegroup(name='r')")
  return {
    "attr1": repository_ctx.attr.attr1,
    "attr2": repository_ctx.attr.attr2,
    "attr5": "",
  }

repo = repository_rule(
  implementation = _impl,
  attrs={
    # Consistently changed from default.
    "attr1": attr.string(default = "default1"),
    # Unchanged from default.
    "attr2": attr.string(),
    # Explicitly set to default in rule attributes, not contained in returned dict.
    "attr3": attr.label(default = "//:default"),
    # Not set or included in the returned dict.
    "attr4": attr.label(),
    # Not set in rule attributes, but returned as default in the dict.
    "attr5": attr.string(),
    "_implicit": attr.string(default = "hi"),
  },
)
EOF

  bazel build @repo//:r >& $TEST_log || fail "expected bazel to succeed"
  expect_not_log "indicated that a canonical reproducible form can be obtained"
  expect_not_log "modifying"
  expect_not_log "dropping"
}

function test_resolved_attributes_shows_message_if_changed() {
  cat >> $(setup_module_dot_bazel)  <<'EOF'
repo = use_repo_rule("//:repo.bzl", "repo")
repo(
  name = "repo",
  attr1 = "value1",
  attr2 = "value2",
  attr3 = "value3",
)
EOF
  touch BUILD
  cat >repo.bzl <<'EOF'
def _impl(repository_ctx):
  repository_ctx.file("BUILD", "filegroup(name='r')")
  return {
    "name": repository_ctx.attr.name,
    "attr1": "default2",
    "attr2": "default2",
  }

repo = repository_rule(
  implementation = _impl,
  attrs = {
    "attr1": attr.string(default = "default1"),
    "attr2": attr.string(default = "default2"),
    "attr3": attr.string(default = "default3"),
  },
)
EOF

  bazel build @repo//:r >& $TEST_log || fail "expected bazel to succeed"
  expect_log "indicated that a canonical reproducible form can be obtained"
  expect_log "by modifying arguments attr1 = \"default2\" and dropping \[attr2, attr3\]"
}

function test_download_then_extract() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"

  pushd ${TEST_TMPDIR}
  echo "This is one file" > ${server_dir}/download_then_extract.txt
  zip -r ${server_dir}/download_then_extract.zip server_dir
  file_sha256="$(sha256sum $server_dir/download_then_extract.zip | head -c 64)"
  popd

  # Start HTTP server with Python
  startup_server "${server_dir}"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download("http://localhost:${fileserver_port}/download_then_extract.zip", "downloaded_file.zip", "${file_sha256}")
  repository_ctx.extract("downloaded_file.zip", "out_dir", "server_dir/")
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "This is one file" "$output_base/external/+repo+foo/out_dir/download_then_extract.txt"

  shutdown_server
}

function test_download_then_extract_tar() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  local data_dir="${TEST_TMPDIR}/data_dir"
  mkdir -p "${server_dir}"
  mkdir -p "${data_dir}"

  pushd ${TEST_TMPDIR}
  echo "Experiment with tar" > ${data_dir}/download_then_extract_tar.txt
  tar -zcvf server_dir/download_then_extract.tar.gz data_dir
  file_sha256="$(sha256sum server_dir/download_then_extract.tar.gz | head -c 64)"
  popd

  # Start HTTP server with Python
  startup_server "${server_dir}"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download("http://localhost:${fileserver_port}/download_then_extract.tar.gz", "downloaded_file.tar.gz", "${file_sha256}")
  repository_ctx.extract("downloaded_file.tar.gz", "out_dir", "data_dir/")
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "Experiment with tar" "$output_base/external/+repo+foo/out_dir/download_then_extract_tar.txt"

  shutdown_server
}

# Uses repository_ctx.extract(type="tar.gz") instead of guessing by file extension.
function test_download_then_extract_tar_forced_type() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  local data_dir="${TEST_TMPDIR}/data_dir"
  mkdir -p "${server_dir}"
  mkdir -p "${data_dir}"

  pushd ${TEST_TMPDIR}
  echo "Experiment with tar" > ${data_dir}/download_then_extract_tar.txt
  tar -zcvf server_dir/download_then_extract.other.extension data_dir
  file_sha256="$(sha256sum server_dir/download_then_extract.other.extension | head -c 64)"
  popd

  # Start HTTP server with Python
  startup_server "${server_dir}"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download("http://localhost:${fileserver_port}/download_then_extract.other.extension", "downloaded_file.tar.gz", "${file_sha256}")
  repository_ctx.extract("downloaded_file.tar.gz", "out_dir", "data_dir/", type="tar.gz")
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "Experiment with tar" "$output_base/external/+repo+foo/out_dir/download_then_extract_tar.txt"

  shutdown_server
}

function test_download_and_extract() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"

  pushd ${TEST_TMPDIR}
  echo "This is one file" > ${server_dir}/download_and_extract.txt
  zip -r ${server_dir}/download_and_extract.zip server_dir
  file_sha256="$(sha256sum ${server_dir}/download_and_extract.zip | head -c 64)"
  popd

  # Start HTTP server with Python
  startup_server "${server_dir}"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download_and_extract("http://localhost:${fileserver_port}/download_and_extract.zip", "out_dir", "${file_sha256}", "zip", "server_dir/")
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "This is one file" "$output_base/external/+repo+foo/out_dir/download_and_extract.txt"

  shutdown_server
}

function test_extract_rename_files() {
  local archive_tar="${TEST_TMPDIR}/archive.tar"

  # Create a tar archive with two entries, which would have conflicting
  # paths if extracted to a case-insensitive filesystem.
  pushd "${TEST_TMPDIR}"
  mkdir prefix
  echo "First file: a" > prefix/a.txt
  tar -cvf archive.tar prefix
  rm prefix/a.txt
  echo "Second file: A" > prefix/A.txt
  tar -rvf archive.tar prefix
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_tar}', 'out_dir', 'prefix/', rename_files={
    'prefix/A.txt': 'prefix/renamed-A.txt',
  })
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "First file: a" "$output_base/external/+repo+foo/out_dir/a.txt"
  assert_contains "Second file: A" "$output_base/external/+repo+foo/out_dir/renamed-A.txt"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/12986
# Verifies that tar entries with PAX headers, which are always encoded in UTF-8, are extracted
# correctly.
function test_extract_pax_tar_non_ascii_utf8_file_names() {
  local archive_tar="${TEST_TMPDIR}/pax.tar"

  pushd "${TEST_TMPDIR}"
  mkdir "Ä_pax_∅"
  echo "bar" > "Ä_pax_∅/Ä_foo_∅.txt"
  tar --format=pax -cvf pax.tar "Ä_pax_∅"
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_tar}', 'out_dir', 'Ä_pax_∅/')
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "bar" "$output_base/external/+repo+foo/out_dir/Ä_foo_∅.txt"
}

# Verifies that PAX names containing only Latin-1 code points remain distinguishable from raw
# single-byte USTAR names.
function test_extract_pax_tar_latin1_unicode_file_names() {
  local archive_tar="${TEST_TMPDIR}/pax-latin1.tar"

  pushd "${TEST_TMPDIR}"
  mkdir "Ä_pax"
  echo "bar" > "Ä_pax/Ä_foo.txt"
  tar --format=pax -cvf pax-latin1.tar "Ä_pax"
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_tar}', 'out_dir', 'Ä_pax/')
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "bar" "$output_base/external/+repo+foo/out_dir/Ä_foo.txt"
}

# Verifies that tar entries with USTAR headers, for which an encoding isn't specified, are extracted
# correctly if that encoding happens to be UTF-8.
function test_extract_ustar_tar_non_ascii_utf8_file_names() {
  local archive_tar="${TEST_TMPDIR}/ustar.tar"

  pushd "${TEST_TMPDIR}"
  mkdir "Ä_ustar_∅"
  echo "bar" > "Ä_ustar_∅/Ä_foo_∅.txt"
  tar --format=ustar -cvf ustar.tar "Ä_ustar_∅"
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_tar}', 'out_dir', 'Ä_ustar_∅/')
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "bar" "$output_base/external/+repo+foo/out_dir/Ä_foo_∅.txt"
}

# Verifies that tar entries with USTAR headers, for which an encoding isn't specified, are extracted
# correctly if that encoding is not UTF-8.
function test_extract_ustar_tar_non_ascii_non_utf8_file_names() {
  if ! is_linux; then
    echo "Skipping test on non-Linux platforms due to lack of support for non-UTF-8 filenames"
    return
  fi

  local archive_tar="${TEST_TMPDIR}/ustar.tar"

  pushd "${TEST_TMPDIR}"
  mkdir "Ä_ustar_latin1_∅"
  echo "bar" > "$(echo -e 'Ä_ustar_latin1_∅/\xC4_foo_latin1_\xD6.txt')"
  tar --format=ustar -cvf ustar.tar "Ä_ustar_latin1_∅"
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_tar}', 'out_dir', 'Ä_ustar_latin1_∅/')
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "bar" "$(echo -e "$output_base/external/+repo+foo/out_dir/\xC4_foo_latin1_\xD6.txt")"
}

function test_extract_default_zip_non_ascii_utf8_file_names() {
  local archive_zip="${TEST_TMPDIR}/default.zip"

  pushd "${TEST_TMPDIR}"
  mkdir "Ä_default_∅"
  echo "bar" > "Ä_default_∅/Ä_foo_∅.txt"
  zip default.zip -r "Ä_default_∅"
  popd

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_zip}', 'out_dir', 'Ä_default_∅/')
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  assert_contains "bar" "$output_base/external/+repo+foo/out_dir/Ä_foo_∅.txt"
}

function test_read_roundtrip_utf8() {
  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  content = "echo fïlëfïlë"
  repository_ctx.file("filefile.sh", content, True, legacy_utf8=False)
  read_result = repository_ctx.read("filefile.sh")
  if read_result != content:
    fail("read(): expected %r, got %r" % (content, read_result))
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
}

function test_sparse_tar() {
  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download_and_extract(
      url='https://mirror.bazel.build/github.com/astral-sh/ruff/releases/download/v0.1.6/ruff-aarch64-apple-darwin.tar.gz',
      sha256='0b626e88762b16908b3dbba8327341ddc13b37ebe6ec1a0db3f033ce5a44162d',
  )
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"

  output_base="$(bazel info output_base)"
  [[ -f "$output_base/external/+repo+foo/ruff" ]] || fail "Expected ruff binary to be extracted"
}

# Verifies that files without user-readable permissions in archives are made
# readable after extraction.
function _run_extract_test() {
  local archive_path="$1"
  local path_in_archive="$2"
  local expected_content="$3"

  cat > $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.extract('${archive_path}', 'out_dir')
  # Verify the file is readable by reading it
  content = repository_ctx.read('out_dir/${path_in_archive}')
  if '${expected_content}' not in content:
    fail('Expected to read file content, got: ' + content)
  repository_ctx.file("BUILD", "filegroup(name='bar', srcs=[])")

repo = repository_rule(implementation=_impl)
EOF

  bazel build @foo//:bar >& $TEST_log || fail "Failed to build"
}

function test_extract_non_readable_file_tar() {
  local archive_tar="${TEST_TMPDIR}/non_readable.tar.gz"

  python3 -c "
import tarfile
import io
import gzip

content = b'secret content'
with gzip.open('${archive_tar}', 'wb') as gz:
    with tarfile.open(fileobj=gz, mode='w') as tar:
        info = tarfile.TarInfo(name='non_readable_dir/non_readable.txt')
        info.size = len(content)
        info.mode = 0o000  # No permissions
        tar.addfile(info, io.BytesIO(content))
"

  _run_extract_test "${archive_tar}" "non_readable_dir/non_readable.txt" "secret content"
}

function test_extract_non_readable_file_zip() {
  local archive_zip="${TEST_TMPDIR}/non_readable.zip"

  pushd "${TEST_TMPDIR}"
  mkdir -p non_readable_zip_dir
  echo "secret zip content" > non_readable_zip_dir/non_readable.txt
  python3 -c "
import zipfile
with zipfile.ZipFile('non_readable.zip', 'w') as zf:
    info = zipfile.ZipInfo('non_readable_zip_dir/non_readable.txt')
    # S_IFREG (0o100000) marks it as a regular file, but with no permission bits.
    # This ensures getPermissions() returns the actual mode rather than defaulting to 0755.
    info.external_attr = 0o100000 << 16
    zf.writestr(info, 'secret zip content')
"
  popd

  _run_extract_test "${archive_zip}" "non_readable_zip_dir/non_readable.txt" "secret zip content"
}

function test_extract_non_readable_file_ar() {
  local archive_ar="${TEST_TMPDIR}/non_readable.ar"

  # Write the AR file directly. Do not use the system "ar": on macOS with
  # Xcode 26, "ar" runs ranlib, which drops members that are not Mach-O files.
  python3 -c "
data = b'secret ar content\\n'
# Header: name(16) mtime(12) uid(6) gid(6) mode(8, octal) size(10) magic(2).
header = (b'non_readable.txt'.ljust(16) + b'0'.ljust(12) + b'0'.ljust(6) +
          b'0'.ljust(6) + b'0'.ljust(8) + str(len(data)).encode().ljust(10) +
          b'\\x60\\n')
with open('${archive_ar}', 'wb') as f:
    f.write(b'!<arch>\\n' + header + data + b'\\n' * (len(data) % 2))
"

  _run_extract_test "${archive_ar}" "non_readable.txt" "secret ar content"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/27446.
function do_test_local_module_file_patch() {
  cat > $(setup_module_dot_bazel) <<'EOF'
http_archive = use_repo_rule('@bazel_tools//tools/build_defs/repo:http.bzl', 'http_archive')
# The MODULE.bazel file in this archive is not writeable.
http_archive(
  name = "rules_license",
  urls = ["https://github.com/bazelbuild/rules_license/releases/download/1.0.0/rules_license-1.0.0.tar.gz"],
  integrity = "sha256-JtQCH2iY4juC75UweDid1JrCtWGKxWSt5O+HzO0Uezg=",
  patches = ["//:rules_license-rules_python-is-required-currently.patch"],
  remote_module_file_urls = ["https://bcr.bazel.build/modules/rules_license/1.0.0/MODULE.bazel"],
  remote_module_file_integrity = "sha256-p/2mDu/fPYyCcmK6SZlX5N8G9lkzC75s29uXW3aLtlw=",
  patch_args = ["-p1"],
)
EOF

  touch BUILD
  cat > rules_license-rules_python-is-required-currently.patch <<'EOF'
diff --git a/MODULE.bazel b/MODULE.bazel
index 639c7c3..a880bbf 100644
--- a/MODULE.bazel
+++ b/MODULE.bazel
@@ -11,8 +11,9 @@ module(
 # That will require rules_python, which we do not want to force on people who
 # do not need //tools.

+bazel_dep(name = "rules_python", version = "0.35.0")
+
 # Only for development
 bazel_dep(name = "bazel_skylib", version = "1.7.1", dev_dependency = True)
 bazel_dep(name = "rules_pkg", version = "1.0.1", dev_dependency = True)
-bazel_dep(name = "rules_python", version = "0.35.0", dev_dependency = True)
 bazel_dep(name = "stardoc", version = "0.6.2", dev_dependency = True)
EOF

  bazel query "$1" @rules_license//:all \
    >& $TEST_log || fail "Expected bazel to succeed"

  # Verify that the patch was applied.
  external_repo_dir="$(bazel info output_base)/external/+http_archive+rules_license"
  grep -q 'bazel_dep(name = "rules_python", version = "0.35.0")' \
    "$external_repo_dir/MODULE.bazel" || fail "Patch was not applied"
}

function test_local_module_file_patch_with_hardlinks() {
  do_test_local_module_file_patch "--experimental_repository_cache_hardlinks"
}

function test_local_module_file_patch_with_copy() {
  do_test_local_module_file_patch "--noexperimental_repository_cache_hardlinks"
}

function test_http_file_root_build_alias() {
  local file="${TEST_TMPDIR}/AvailablePortFinder.java"
  printf "final class AvailablePortFinder {}\n" > "$file"
  if is_windows; then
    file_url="file:///$(cygpath -m "$file")"
  else
    file_url="file://${file}"
  fi

  cat > "$(setup_module_dot_bazel)" <<MODULE
http_file = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_file")
http_file(
    name = "data_repo",
    url = "${file_url}",
    downloaded_file_path = "AvailablePortFinder.java",
    sha256 = "59959c069902364aa88ced5552ac70009435bca7f689419f0e5f2375c541cb01",
)
MODULE

  cat > BUILD <<BUILD_FILE
filegroup(
    name = "by_root_alias",
    srcs = ["@data_repo//:file"],
)

filegroup(
    name = "by_downloaded_name",
    srcs = ["@data_repo//:AvailablePortFinder.java"],
)

filegroup(
    name = "by_repo_name",
    srcs = ["@data_repo"],
)
BUILD_FILE

  bazel build //:by_root_alias //:by_downloaded_name //:by_repo_name >& $TEST_log || fail "Expected build to succeed"
}

run_suite "local repository tests"
