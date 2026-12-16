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
# Test git_repository and new_git_repository workspace rules.
#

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

if is_windows; then
  # Enable symlink runfiles tree to make bazel run work
  add_to_bazelrc "build --enable_runfiles"
fi

# Global test setup.
#
# Unpacks the test Git repositories in the test temporary directory.
function set_up() {
  local repos_dir=$TEST_TMPDIR/repos
  if [ -e "$repos_dir" ]; then
    rm -rf $repos_dir
  fi

  mkdir -p $repos_dir
  cp "$(rlocation io_bazel/src/test/shell/bazel/testdata/pluto-repo.tar.gz)" $repos_dir
  cp "$(rlocation io_bazel/src/test/shell/bazel/testdata/outer-planets-repo.tar.gz)" $repos_dir
  cp "$(rlocation io_bazel/src/test/shell/bazel/testdata/refetch-repo.tar.gz)" $repos_dir
  cp "$(rlocation io_bazel/src/test/shell/bazel/testdata/strip-prefix-repo.tar.gz)" $repos_dir
  cd $repos_dir
  tar zxf pluto-repo.tar.gz
  tar zxf outer-planets-repo.tar.gz
  tar zxf refetch-repo.tar.gz
  tar zxf strip-prefix-repo.tar.gz

  setup_module_dot_bazel

  # Fix environment variables for a hermetic use of git.
  export GIT_CONFIG_NOSYSTEM=1
  export GIT_CONFIG_NOGLOBAL=1
  export HOME=
  export XDG_CONFIG_HOME=
}

# Shutdown Bazel so that we can safely delete files on Windows
function tear_down() {
  bazel shutdown
}

function get_pluto_repo() {
  echo "$TEST_TMPDIR/repos/pluto"
}

# Test cloning a Git repository using the git_repository rule.
#
# This test uses the pluto Git repository at tag 1-build, which contains the
# following files:
#
# pluto/
#   MODULE.bazel
#   BUILD
#   info
#
# Followed by a test at 2-subdir which contains the following files to test
# the strip_prefix functionality:
#
# pluto/
#   pluto/
#     MODULE.bazel
#     BUILD
#     info
#
# In each case, set up workspace with the following files:
#
# $WORKSPACE_DIR/
#   MODULE.bazel
#   planets/
#     BUILD
#     planet_info.sh
#
# //planets has a dependency on a target in the pluto Git repository.
function do_git_repository_test() {
  local pluto_repo_dir=$(get_pluto_repo)
  # Commit corresponds to tag 1-build. See testdata/pluto.git_log.
  local commit_hash="$1"
  local strip_prefix=""
  local shallow_since=""
  local add_prefix=""
  local add_prefix_path=""
  local add_prefix_dir=""
  [ $# -ge 2 ] && [ -n "${2:-}" ] && strip_prefix="strip_prefix=\"$2\","
  [ $# -ge 3 ] && [ -n "${3:-}" ] && shallow_since="shallow_since=\"$3\","
  [ $# -ge 4 ] && [ -n "${4:-}" ] && add_prefix="add_prefix=\"$4\"," && add_prefix_path="${4}" && add_prefix_dir="${4}/"
  # Create a workspace that clones the repository at the first commit.
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    commit = "$commit_hash",
    $strip_prefix
    $add_prefix
    $shallow_since
)
EOF
  add_rules_shell "MODULE.bazel"
  mkdir -p planets
  cat > planets/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "planet-info",
    srcs = ["planet_info.sh"],
    data = ["@pluto//${add_prefix_path}:pluto"],
)
EOF

  cat > planets/planet_info.sh <<EOF
#!/bin/sh
cat ../+git_repository+pluto/${add_prefix_dir}info
EOF
  chmod +x planets/planet_info.sh

  bazel run //planets:planet-info >& $TEST_log \
    || echo "Expected build/run to succeed"
  expect_log "Pluto is a dwarf planet"

  git_repos_count=$(find -L $(bazel info output_base)/external/+git_repository+pluto -type d -name .git | wc -l)
  assert_equals 0 $git_repos_count
}

function test_git_repository() {
  do_git_repository_test "52f9a3f87a2dd17ae0e5847bbae9734f09354afd"
}

function test_git_repository_add_prefix() {
  do_git_repository_test "52f9a3f87a2dd17ae0e5847bbae9734f09354afd" "" "" "add/a/prefix"
}

function test_git_repository_add_prefix_prevent_uproot() {
  local victim_dir="$(bazel info output_base)/external/+git_repository+pluto-victim"
  mkdir -p "$victim_dir"
  touch "$victim_dir/sentinel"

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "does-not-matter",
    tag = "1-build",
    add_prefix = "../+git_repository+pluto-victim",
)
EOF
  bazel build @pluto >& $TEST_log && fail "Build succeeded"
  assert_exists "$victim_dir/sentinel"
  expect_log "escaped the base directory"
}

function test_git_repository_strip_prefix() {
  # This commit has the files in a subdirectory named 'pluto'
  # so we strip_prefix and the build should still work.
  do_git_repository_test "dbf9236251a9ea01b7a2eb563ca8e911060fc97c" "pluto"
}

function test_git_repository_strip_prefix_root() {
  do_git_repository_test "52f9a3f87a2dd17ae0e5847bbae9734f09354afd" "."
}

function test_git_repository_add_and_strip_prefix() {
  # Same as above, this commit has a 'pluto' subdirectory. The added prefix
  # 'subfolder' is added, and the 'pluto' prefix is stripped.
  do_git_repository_test "dbf9236251a9ea01b7a2eb563ca8e911060fc97c" "pluto" "" "subfolder"
}

function test_git_repository_strip_prefix_query() {
  local repo_dir="$TEST_TMPDIR/repos/query-strip-prefix"
  mkdir -p "$repo_dir/included/.bazel_git_strip_prefix_" "$repo_dir/discarded" \
    "$repo_dir/.BAZEL_GIT_STRIP_PREFIX"
  if ! is_windows; then
    ln -s does-not-exist "$repo_dir/.BAZEL_GIT_STRIP_PREFIX__"
  fi
  cat > "$repo_dir/included/BUILD.bazel" <<'EOF'
filegroup(name = "included")
EOF
  cat > "$repo_dir/discarded/BUILD.bazel" <<'EOF'
filegroup(name = "discarded")
EOF
  cat > "$repo_dir/included/.bazel_git_strip_prefix_/BUILD.bazel" <<'EOF'
filegroup(name = "included_collision_underscore")
EOF
  cat > "$repo_dir/.BAZEL_GIT_STRIP_PREFIX/BUILD.bazel" <<'EOF'
filegroup(name = "discarded_tmp")
EOF
  git -C "$repo_dir" init -q
  git -C "$repo_dir" add .
  git -C "$repo_dir" -c user.name=bazel -c user.email=bazel@example.com \
    commit -qm initial
  local commit_hash
  commit_hash="$(git -C "$repo_dir" rev-parse HEAD)"

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "foo",
    remote = "$repo_dir",
    commit = "$commit_hash",
    strip_prefix = "included",
)
EOF

  bazel query '@foo//...' >& "$TEST_log" || fail "Expected query to succeed"
  expect_log "//:included"
  expect_log ":included_collision_underscore$"
  expect_not_log "discarded"
}

function test_git_repository_shallow_since() {
    # This date is the previous day before the commit was made.
    # We need the revious day, because git adds current time to the specified date.
    do_git_repository_test "52f9a3f87a2dd17ae0e5847bbae9734f09354afd" "" "2015-07-15"
}
function test_new_git_repository_with_build_file() {
  do_new_git_repository_test "0-initial" "build_file"
}

function test_new_git_repository_with_build_file_strip_prefix() {
  do_new_git_repository_test "3-subdir-bare" "build_file" "pluto"
}

function test_new_git_repository_with_build_file_strip_prefix_default_branch() {
  do_new_git_repository_test "" "build_file" "pluto"
}

function test_new_git_repository_with_build_file_add_prefix() {
  do_new_git_repository_test "0-initial" "build_file" "" "add/prefix"
}

function test_new_git_repository_with_build_file_content() {
  do_new_git_repository_test "0-initial" "build_file_content"
}

function test_new_git_repository_with_build_file_content_strip_prefix() {
  do_new_git_repository_test "3-subdir-bare" "build_file_content" "pluto"
}

function test_new_git_repository_with_build_file_content_strip_prefix_default_branch() {
  do_new_git_repository_test "" "build_file_content" "pluto"
}

function test_new_git_repository_with_build_file_content_add_prefix() {
  do_new_git_repository_test "0-initial" "build_file_content" "" "add/prefix"
}

# Test cloning a Git repository using the new_git_repository rule.
#
# This test uses the pluto Git repository at tag 0-initial, which contains the
# following files:
#
# pluto/
#   info
#
# Then it uses the pluto Git repository at tag 3-subdir-bare, which contains the
# following files:
# pluto/
#   pluto/
#     info
#
# Finally, it uses the pluto Git repository at the default branch, which is the
# master branch, which is at the same revision as the 3-subdir-bare tag.
#
# Set up workspace with the following files:
#
# $WORKSPACE_DIR/
#   MODULE.bazel
#   pluto.BUILD
#   planets/
#     BUILD
#     planet_info.sh
#
# //planets has a dependency on a target in the $TEST_TMPDIR/pluto Git
# repository.
function do_new_git_repository_test() {
  local pluto_repo_dir=$(get_pluto_repo)
  local strip_prefix=""
  local add_prefix=""
  local add_prefix_path=""
  local tag=""
  [ $# -ge 3 ] && [ -n "${3:-}" ] && strip_prefix="strip_prefix=\"$3\","
  [ $# -ge 4 ] && [ -n "${4:-}" ] && add_prefix="add_prefix=\"$4\"," && add_prefix_path="$4/"
  [ "$1" != "" ] && tag="tag = \"$1\","

  # Create a workspace that clones the repository at the first commit.

  if [ "$2" == "build_file" ]; then
    cat >> MODULE.bazel <<EOF
new_git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'new_git_repository')
new_git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    $tag
    build_file = "//:pluto.BUILD",
    $strip_prefix
    $add_prefix
)
EOF

  cat > BUILD <<EOF
exports_files(['pluto.BUILD'])
EOF
    cat > pluto.BUILD <<EOF
filegroup(
    name = "pluto",
    srcs = ["${add_prefix_path}info"],
    visibility = ["//visibility:public"],
)
EOF
  else
    cat >> MODULE.bazel <<EOF
new_git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'new_git_repository')
new_git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    $tag
    $strip_prefix
    $add_prefix
    build_file_content = """
filegroup(
    name = "pluto",
    srcs = ["${add_prefix_path}info"],
    visibility = ["//visibility:public"],
)"""
)
EOF
  fi
  add_rules_shell "MODULE.bazel"

  mkdir -p planets
  cat > planets/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "planet-info",
    srcs = ["planet_info.sh"],
    data = ["@pluto//:pluto"],
)
EOF

  cat > planets/planet_info.sh <<EOF
#!/bin/sh
cat ../+new_git_repository+pluto/${add_prefix_path}info
EOF
  chmod +x planets/planet_info.sh

  bazel run //planets:planet-info >& $TEST_log \
      || echo "Expected build/run to succeed"
  if [ "$1" == "0-initial" ]; then
      expect_log "Pluto is a planet"
  else
      expect_log "Pluto is a dwarf planet"
  fi

  git_repos_count=$(find -L $(bazel info output_base)/external/+new_git_repository+pluto -type d -name .git | wc -l)
  assert_equals 0 $git_repos_count
}

# Test cloning a Git repository that has a submodule using the
# new_git_repository rule.
#
# This test uses the outer-planets Git repository at revision 1-submodule, which
# contains the following files:
#
# outer_planets/
#   neptune/
#     info
#   pluto/  --> submodule ../pluto
#     info
#
# Set up workspace with the following files:
#
# $WORKSPACE_DIR/
#   MODULE.bazel
#   outer_planets.BUILD
#   planets/
#     BUILD
#     planet_info.sh
#
# planets has a dependency on targets in the $TEST_TMPDIR/outer_planets Git
# repository.
function test_new_git_repository_submodules() {
  local outer_planets_repo_dir=$TEST_TMPDIR/repos/outer-planets

  # Create a workspace that clones the outer_planets repository.
  cat >> MODULE.bazel <<EOF
new_git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'new_git_repository')
new_git_repository(
    name = "outer_planets",
    remote = "$outer_planets_repo_dir",
    tag = "1-submodule",
    init_submodules = 1,
    build_file = "//:outer_planets.BUILD",
)
EOF
  add_rules_shell "MODULE.bazel"

  cat > BUILD <<EOF
exports_files(['outer_planets.BUILD'])
EOF
  cat > outer_planets.BUILD <<EOF
filegroup(
    name = "neptune",
    srcs = ["neptune/info"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "pluto",
    srcs = ["pluto/info"],
    visibility = ["//visibility:public"],
)
EOF

  mkdir -p planets
  cat > planets/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "planet-info",
    srcs = ["planet_info.sh"],
    data = [
        "@outer_planets//:neptune",
        "@outer_planets//:pluto",
    ],
)
EOF

  cat > planets/planet_info.sh <<EOF
#!/bin/sh
cat ../+new_git_repository+outer_planets/neptune/info
cat ../+new_git_repository+outer_planets/pluto/info
EOF
  chmod +x planets/planet_info.sh

  bazel run //planets:planet-info >& $TEST_log \
    || echo "Expected build/run to succeed"
  expect_log "Neptune is a planet"
  expect_log "Pluto is a planet"
}

function test_new_git_repository_submodules_with_recursive_init_modules() {
  local outer_planets_repo_dir=$TEST_TMPDIR/repos/outer-planets

  # Create a workspace that clones the outer_planets repository.
  cat >> MODULE.bazel <<EOF
new_git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'new_git_repository')
new_git_repository(
    name = "outer_planets",
    remote = "$outer_planets_repo_dir",
    tag = "1-submodule",
    recursive_init_submodules = 1,
    build_file = "//:outer_planets.BUILD",
)
EOF
  add_rules_shell "MODULE.bazel"

  cat > BUILD <<EOF
exports_files(['outer_planets.BUILD'])
EOF
  cat > outer_planets.BUILD <<EOF
filegroup(
    name = "neptune",
    srcs = ["neptune/info"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "pluto",
    srcs = ["pluto/info"],
    visibility = ["//visibility:public"],
)
EOF

  mkdir -p planets
  cat > planets/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "planet-info",
    srcs = ["planet_info.sh"],
    data = [
        "@outer_planets//:neptune",
        "@outer_planets//:pluto",
    ],
)
EOF

  cat > planets/planet_info.sh <<EOF
#!/bin/sh
cat ../+new_git_repository+outer_planets/neptune/info
cat ../+new_git_repository+outer_planets/pluto/info
EOF
  chmod +x planets/planet_info.sh

  bazel run //planets:planet-info >& $TEST_log \
    || echo "Expected build/run to succeed"
  expect_log "Neptune is a planet"
  expect_log "Pluto is a planet"
}

function test_git_repository_not_refetched_on_server_restart() {
  # Testing refetch behavior, so disable the repo contents cache
  add_to_bazelrc "common --repo_contents_cache="
  local repo_dir=$TEST_TMPDIR/repos/refetch

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='22095302abaf776886879efa5129aa4d44c53017', verbose=True)
EOF

  # Use batch to force server restarts.
  bazel --batch build @g//:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 1" bazel-genfiles/external/+git_repository+g/go

  # Without changing anything, restart the server, which should not cause the checkout to be re-cloned.
  bazel --batch build @g//:g >& $TEST_log || fail "Build failed"
  expect_not_log "Cloning"
  assert_contains "GIT 1" bazel-genfiles/external/+git_repository+g/go

  # Change the commit id, which should cause the checkout to be re-cloned.
  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='db134ae9b644d8237954a8e6f1ef80fcfd85d521', verbose=True)
EOF

  bazel --batch build @g//:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go

  # Change the MODULE.bazel but not the commit id, which should not cause the checkout to be re-cloned.
  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
# This comment line is to change the line numbers, which should not cause Bazel
# to refetch the repository
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='db134ae9b644d8237954a8e6f1ef80fcfd85d521', verbose=True)
EOF

  bazel --batch build @g//:g >& $TEST_log || fail "Build failed"
  expect_not_log "Cloning"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go
}

function test_git_repository_not_refetched_on_server_restart_strip_prefix() {
  # Testing refetch behavior, so disable the repo contents cache
  add_to_bazelrc "common --repo_contents_cache="
  local repo_dir=$TEST_TMPDIR/repos/refetch
  # Change the strip_prefix which should cause a new checkout
  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='17ea13b242e4cbcc27a6ef745939ebb7dcccea10', verbose=True)
EOF
  bazel --batch build @g//gdir:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/gdir/go

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='17ea13b242e4cbcc27a6ef745939ebb7dcccea10', verbose=True, strip_prefix="gdir")
EOF
  bazel --batch build @g//:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go
}


function test_git_repository_refetched_when_commit_changes() {
  # Testing refetch behavior, so disable the repo contents cache
  add_to_bazelrc "common --repo_contents_cache="
  local repo_dir=$TEST_TMPDIR/repos/refetch

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='22095302abaf776886879efa5129aa4d44c53017', verbose=True)
EOF

  bazel build @g//:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 1" bazel-genfiles/external/+git_repository+g/go

  # Change the commit id, which should cause the checkout to be re-cloned.
  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='db134ae9b644d8237954a8e6f1ef80fcfd85d521', verbose=True)
EOF

  bazel build @g//:g >& $TEST_log || fail "Build failed"
  expect_log "Cloning"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go
}

function test_git_repository_and_nofetch() {
  # Testing refetch behavior, so disable the repo contents cache
  add_to_bazelrc "common --repo_contents_cache="
  local repo_dir=$TEST_TMPDIR/repos/refetch

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='22095302abaf776886879efa5129aa4d44c53017')
EOF

  bazel build --nofetch @g//:g >& $TEST_log && fail "Build succeeded"
  expect_log "fetching repositories is disabled"
  bazel build @g//:g >& $TEST_log || fail "Build failed"
  assert_contains "GIT 1" bazel-genfiles/external/+git_repository+g/go

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='db134ae9b644d8237954a8e6f1ef80fcfd85d521')
EOF

  bazel build --nofetch @g//:g >& $TEST_log || fail "Build failed"
  expect_log "External repository '@@+git_repository+g' is not up-to-date"
  assert_contains "GIT 1" bazel-genfiles/external/+git_repository+g/go
  bazel build  @g//:g >& $TEST_log || fail "Build failed"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go

  rm MODULE.bazel
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name='g', remote='$repo_dir', commit='17ea13b242e4cbcc27a6ef745939ebb7dcccea10', strip_prefix="gdir")
EOF

  bazel build --nofetch @g//:g >& $TEST_log || fail "Build failed"
  expect_log "External repository '@@+git_repository+g' is not up-to-date"
  bazel build  @g//:g >& $TEST_log || fail "Build failed"
  assert_contains "GIT 2" bazel-genfiles/external/+git_repository+g/go

}

# Helper function for setting up the workspace as follows
#
# $WORKSPACE_DIR/
#   MODULE.bazel
#   planets/
#     planet_info.sh
#     BUILD
function setup_error_test() {
  add_rules_shell "MODULE.bazel"
  mkdir -p planets
  cat > planets/planet_info.sh <<EOF
#!/bin/sh
cat external/+git_repository+pluto/info
EOF

  cat > planets/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(
    name = "planet-info",
    srcs = ["planet_info.sh"],
    data = ["@pluto//:pluto"],
)
EOF
}

# Verifies that rule fails if both tag and commit are set.
#
# This test uses the pluto Git repository at tag 1-build, which contains the
# following files:
#
# pluto/
#   MODULE.bazel
#   BUILD
#   info
function test_git_repository_both_commit_tag_error() {
  setup_error_test
  local pluto_repo_dir=$(get_pluto_repo)
  # Commit corresponds to tag 1-build. See testdata/pluto.git_log.
  local commit_hash="52f9a3f87a2dd17ae0e5847bbae9734f09354afd"

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    tag = "1-build",
    commit = "$commit_hash",
)
EOF

  bazel fetch //planets:planet-info >& $TEST_log \
    || echo "Expect run to fail."
  expect_log "At most one of commit"
}

# Verifies that if a non-existent subdirectory is supplied, then strip_prefix
# throws an error.
function test_invalid_strip_prefix_error() {
  setup_error_test
  local pluto_repo_dir=$(get_pluto_repo)

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    tag = "1-build",
    strip_prefix = "dir_does_not_exist"
)
EOF

  bazel fetch //planets:planet-info >& $TEST_log \
    || echo "Expect run to fail."
  expect_log "strip_prefix at dir_does_not_exist does not exist in repo"
}

function assert_strip_prefix_error() {
  local repo_name="$1"
  local repo_dir="$2"
  local commit_hash="$3"
  local strip_prefix="$4"
  local expected_error="$5"
  cat >> MODULE.bazel <<EOF
git_repository(
    name = "$repo_name",
    remote = "$repo_dir",
    commit = "$commit_hash",
    strip_prefix = "$strip_prefix",
)
EOF

  bazel fetch "@$repo_name//..." >& "$TEST_log" && fail "Expected fetch to fail"
  expect_log "$expected_error"
  assert_not_exists "$(bazel info output_base)/external/+git_repository+$repo_name/config"
}

function test_strip_prefix_errors() {
  local repo_dir="$TEST_TMPDIR/repos/invalid-strip-prefix"
  mkdir -p "$repo_dir"
  touch "$repo_dir/not-a-directory"
  git -C "$repo_dir" init -q
  if ! is_windows; then
    ln -s ../.. "$repo_dir/escape"
    ln -s .git "$repo_dir/metadata"
  fi
  git -C "$repo_dir" add .
  git -C "$repo_dir" -c user.name=bazel -c user.email=bazel@example.com \
    commit --allow-empty -qm initial
  local commit_hash
  commit_hash="$(git -C "$repo_dir" rev-parse HEAD)"

  local metadata_prefix=".git/objects"
  if [[ -d "$repo_dir/.GIT/OBJECTS" ]]; then
    metadata_prefix=".GIT/OBJECTS"
  fi

  cat >> MODULE.bazel <<'EOF'
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
EOF

  assert_strip_prefix_error strip_file "$repo_dir" "$commit_hash" \
    not-a-directory "strip_prefix at not-a-directory is not a directory"
  assert_strip_prefix_error strip_traversal "$repo_dir" "$commit_hash" \
    ../.. "strip_prefix at ../.. escaped the checkout directory"
  assert_strip_prefix_error strip_metadata "$repo_dir" "$commit_hash" \
    "$metadata_prefix" "strip_prefix at $metadata_prefix refers to Git metadata"
  if ! is_windows; then
    assert_strip_prefix_error strip_escape "$repo_dir" "$commit_hash" \
      escape "strip_prefix at escape escaped the checkout directory"
    assert_strip_prefix_error strip_metadata_symlink "$repo_dir" "$commit_hash" \
      metadata "strip_prefix at metadata refers to Git metadata"
  fi
}


# Verifies that rule fails if tag and shallow_since are set
#
function test_git_repository_shallow_since_with_tag_error() {
  setup_error_test
  local pluto_repo_dir=$(get_pluto_repo)

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    tag = "1-build",
    shallow_since = "2018-01-01"
)
EOF

  bazel fetch //planets:planet-info >& $TEST_log \
    || echo "Expect run to fail."
  expect_log "shallow_since not allowed if a tag is specified; --depth=1 will be used for tags"
}

# Verifies that load statement works while using strip_prefix.
#
# This test uses the strip-prefix Git repository, which contains the
# following files:
#
# strip-prefix
# └── prefix-foo
#     ├── BUILD
#     ├── MODULE.bazel
#     └── defs.bzl
function test_git_repository_with_strip_prefix_for_load_statement() {
  setup_error_test
  local strip_prefix_repo_dir=$TEST_TMPDIR/repos/strip-prefix

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")
git_repository(
    name = "foo",
    remote = "$strip_prefix_repo_dir",
    commit = "f8167a60de4460e89601724fb13b4fc505da3f3d",
    strip_prefix = "prefix-foo",
)
EOF

  cat > BUILD <<EOF
load("@foo//:defs.bzl", "FOO")
EOF

  bazel build //:all >& $TEST_log || fail "Expect bazel build to succeed."
}

# Message printed by the rule to indicate that the Git executable does not support sparse checkout,
# and that it is falling back to a full checkout.
sparse_checkout_fallback_message="WARNING: Sparse checkout is not supported\. Doing a full checkout\."

function test_git_repository_with_sparse_checkout_patterns() {
  local pluto_repo_dir=$(get_pluto_repo)

  # Use sparse-checkout to only checkout the BUILD and WORKSPACE files.
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    tag = "1-build",
    sparse_checkout_patterns = ["BUILD", "WORKSPACE"],
)
EOF
  bazel fetch --noshow_progress @pluto >& $TEST_log

  repo_dir=$(bazel info output_base)/external/+git_repository+pluto
  assert_exists "$repo_dir/BUILD"
  assert_exists "$repo_dir/WORKSPACE"
  # If the Git executable does not support sparse checkout, then the implementation will fall back
  # to a full checkout.
  if grep -sq -- "$sparse_checkout_fallback_message" $TEST_log; then
    assert_exists "$repo_dir/info"
  else
    assert_not_exists "$repo_dir/info"
  fi
}

function test_git_repository_with_sparse_checkout_file() {
  local pluto_repo_dir=$(get_pluto_repo)

  # Use sparse-checkout to checkout everything but the `info` file
  cat >> pluto-sparse-checkout.txt <<EOF
/*
!/info
EOF
  touch BUILD

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "$pluto_repo_dir",
    tag = "1-build",
    sparse_checkout_file = "pluto-sparse-checkout.txt",
)
EOF
  bazel fetch --noshow_progress @pluto >& $TEST_log

  repo_dir=$(bazel info output_base)/external/+git_repository+pluto
  echo $repo_dir
  assert_exists "$repo_dir/BUILD"
  assert_exists "$repo_dir/WORKSPACE"
  # If the Git executable does not support sparse checkout, then the implementation will fall back
  # to a full checkout.
  if grep -sq -- "$sparse_checkout_fallback_message" $TEST_log; then
    assert_exists "$repo_dir/info"
  else
    assert_not_exists "$repo_dir/info"
  fi
}

function test_git_repository_with_sparse_checkout_patterns_and_file_fails() {
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "pluto",
    remote = "does-not-matter",
    tag = "1-build",
    sparse_checkout_file = "foobar",
    sparse_checkout_patterns = ["foo", "bar"],
)
EOF
  bazel fetch @pluto >& $TEST_log && fail "Fetch succeeded"
  expect_log "Only one of sparse_checkout_patterns and sparse_checkout_file can be provided."
}

# Creates a Git repository with the given object format at the given path with
# two commits:
#   * the first one, tagged "v1" and branched as "feature", has an "info" file
#     with contents "tagged";
#   * the second one, at the default branch, has an "info" file with contents
#     "head".
# Returns 1 if the installed version of Git doesn't support the object format.
function create_repo_with_object_format() {
  local repo_dir="$1"
  local object_format="$2"
  mkdir -p "$repo_dir"
  git -C "$repo_dir" init -q --object-format="$object_format" || return 1
  cat > "$repo_dir/BUILD.bazel" <<'EOF'
exports_files(["info"])
EOF
  echo "tagged" > "$repo_dir/info"
  git -C "$repo_dir" add .
  git -C "$repo_dir" -c user.name=bazel -c user.email=bazel@example.com \
    commit -qm tagged
  git -C "$repo_dir" tag v1
  git -C "$repo_dir" branch feature
  echo "head" > "$repo_dir/info"
  git -C "$repo_dir" -c user.name=bazel -c user.email=bazel@example.com \
    commit -qam head
}

# Fetches a repository with the given object format ("sha1" or "sha256") by
# commit, tag and branch and checks the fetched contents. The remaining
# arguments are passed to `bazel build`, which must make Git's default object
# format differ from the given one so that the test fails if the local
# repository isn't initialized with the object format of the remote.
#
# With "with_remote_head", the repository is also fetched at its default
# branch, which requires `git ls-remote` to report the object format via the
# remote's HEAD.
#
# With "without_remote_head", the remote's HEAD points to an unborn branch, so
# `git ls-remote` can't report the object format via HEAD. This verifies that
# the format is derived from the length of the full commit hash for `commit`
# and queried via the specific ref for `tag` and `branch`.
function do_object_format_test() {
  local object_format="$1"
  local remote_head="$2"
  shift 2

  local repo_dir="$TEST_TMPDIR/repos/$object_format"
  if ! create_repo_with_object_format "$repo_dir" "$object_format"; then
    echo "Git $(git --version) doesn't support --object-format=$object_format. Skipping test."
    return
  fi
  local commit_hash
  commit_hash="$(git -C "$repo_dir" rev-parse HEAD)"
  local expected_length=40
  [[ "$object_format" == sha256 ]] && expected_length=64
  [[ ${#commit_hash} -eq $expected_length ]] \
    || fail "Expected a $object_format commit hash, got $commit_hash"

  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(name = "by_commit", remote = "$repo_dir", commit = "$commit_hash")
git_repository(name = "by_tag", remote = "$repo_dir", tag = "v1")
git_repository(name = "by_branch", remote = "$repo_dir", branch = "feature")
EOF
  local srcs='"@by_commit//:info", "@by_tag//:info", "@by_branch//:info"'
  printf '%s\n' head tagged tagged > expected.txt
  if [[ "$remote_head" == with_remote_head ]]; then
    cat >> MODULE.bazel <<EOF
git_repository(name = "by_default_branch", remote = "$repo_dir")
EOF
    srcs+=', "@by_default_branch//:info"'
    echo head >> expected.txt
  else
    git -C "$repo_dir" symbolic-ref HEAD refs/heads/unborn
    [[ -z "$(git ls-remote -- "$repo_dir" HEAD)" ]] \
      || fail "Expected the remote's HEAD to be unborn"
  fi
  cat > BUILD.bazel <<EOF
genrule(
    name = "info",
    srcs = [$srcs],
    outs = ["info.txt"],
    cmd = "cat \$(SRCS) > \$@",
)
EOF

  bazel build "$@" //:info >& "$TEST_log" || fail "Expected build to succeed"
  diff bazel-bin/info.txt expected.txt || fail "Unexpected contents of info.txt"
}

function test_git_repository_sha256_object_format() {
  # Git's default object format is SHA-1.
  do_object_format_test sha256 with_remote_head
}

function test_git_repository_sha256_object_format_without_remote_head() {
  # Git's default object format is SHA-1.
  do_object_format_test sha256 without_remote_head
}

# Git 3.0 will default to SHA-256 for new repositories, which must not affect
# fetching SHA-1 repositories.
function test_git_repository_sha1_object_format_with_sha256_default() {
  do_object_format_test sha1 with_remote_head \
    --repo_env=GIT_DEFAULT_HASH=sha256
}

function test_git_repository_sha1_object_format_with_sha256_default_without_remote_head() {
  do_object_format_test sha1 without_remote_head \
    --repo_env=GIT_DEFAULT_HASH=sha256
}

function test_git_repository_invalid_commit() {
  local sentinel=$TEST_TMPDIR/sentinel_validation
  cat >> MODULE.bazel <<EOF
git_repository = use_repo_rule('@bazel_tools//tools/build_defs/repo:git.bzl', 'git_repository')
git_repository(
    name = "invalid_commit_repo",
    remote = "/",
    commit = "--upload-pack=touch $sentinel #",
)
EOF
  bazel fetch @invalid_commit_repo >& $TEST_log && fail "Fetch succeeded"
  if [ -e "$sentinel" ]; then
    fail "Sentinel file was created!"
  fi
}

run_suite "Starlark git_repository tests"

