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
# Test repository cache mechanisms

# Load the test setup defined in the parent directory
CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CURRENT_DIR}/../integration_test_setup.sh" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }
source "${CURRENT_DIR}/remote_helpers.sh" \
  || { echo "remote_helpers.sh not found!" >&2; exit 1; }

function set_up() {
  bazel clean --expunge >& $TEST_log
  repo_cache_dir=$TEST_TMPDIR/repository_cache
}

function tear_down() {
  shutdown_server
  rm -rf "$repo_cache_dir"
}

function setup_repository() {
  http_archive_helper

  # Test with the extension
  serve_file $repo2_zip
  rm MODULE.bazel
  cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'http://localhost:$nc_port/bleh',
    sha256 = '$sha256',
    type = 'zip',
)
EOF
  add_rules_shell "MODULE.bazel"
}

function setup_starlark_repository() {
  # Prepare HTTP server with Python
  local server_dir="${TEST_TMPDIR}/server_dir"
  mkdir -p "${server_dir}"

  zip_file="${server_dir}/zip_file.zip"

  setup_module_dot_bazel "${server_dir}"/MODULE.bazel
  echo "some content" > "${server_dir}"/file
  zip -0 -ry $zip_file "${server_dir}"/MODULE.bazel "${server_dir}"/file >& $TEST_log

  zip_sha256="$(sha256sum "${zip_file}" | head -c 64)"

  # Start HTTP server with Python
  startup_server "${server_dir}"

  cat >> $(setup_module_dot_bazel) <<EOF
repo = use_repo_rule('//:test.bzl', 'repo')
repo(name = 'foo')
EOF
  touch BUILD
}

# Test downloading a file from a repository.
# This creates a simple repository containing:
#
# repo/
#   WORKSPACE
#   zoo/
#     BUILD
#     female.sh
#
# And a .zip file, which contains:
#
# WORKSPACE
# fox/
#   BUILD
#   male
#   male_relative -> male
#   male_absolute -> /fox/male
function http_archive_helper() {
  local write_workspace
  [[ $# -gt 1 ]] && [[ "$2" = "nowrite" ]] && write_workspace=1 || write_workspace=0

  if [[ $write_workspace -eq 0 ]]; then
    # Create a zipped-up repository HTTP response.
    repo2=$TEST_TMPDIR/repo2
    rm -rf "$repo2"
    mkdir -p "$repo2/fox"
    cd "$repo2"
    setup_module_dot_bazel
    cat > fox/BUILD <<EOF
filegroup(
    name = "fox",
    srcs = ["male"],
    visibility = ["//visibility:public"],
)
EOF
    what_does_the_fox_say="Fraka-kaka-kaka-kaka-kow"
    cat > fox/male <<EOF
#!/bin/sh
echo $what_does_the_fox_say
EOF
    chmod +x fox/male
    ln -s male fox/male_relative
    ln -s /fox/male fox/male_absolute
    # Add some padding to the .zip to test that Bazel's download logic can
    # handle breaking a response into chunks.
    dd if=/dev/zero of=fox/padding bs=1024 count=10240 >& $TEST_log
    repo2_zip="$TEST_TMPDIR/fox.zip"
    zip -0 -ry "$repo2_zip" MODULE.bazel fox >& $TEST_log
    repo2_name=$(basename "$repo2_zip")
    sha256=$(sha256sum "$repo2_zip" | cut -f 1 -d ' ')
    integrity="sha256-$(cat "$repo2_zip" | openssl dgst -sha256 -binary | openssl base64 -A)"
  fi
  serve_file "$repo2_zip"

  cd ${WORKSPACE_DIR}

  mkdir -p zoo

  if [[ $write_workspace = 0 ]]; then
    cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'http://localhost:$nc_port/$repo2_name',
    sha256 = '$sha256'
)
EOF
    add_rules_shell "MODULE.bazel"

    cat > zoo/BUILD <<EOF
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
sh_binary(
    name = "breeding-program",
    srcs = ["female.sh"],
    data = ["@endangered//fox"],
)
EOF

    cat > zoo/female.sh <<EOF
#!/bin/sh
../+http_archive+endangered/fox/male
EOF
    chmod +x zoo/female.sh
fi

  bazel run //zoo:breeding-program >& $TEST_log --show_progress_rate_limit=0 \
    || echo "Expected build/run to succeed"
  shutdown_server
  expect_log "$what_does_the_fox_say"

  base_external_path=bazel-out/../external/+http_archive+endangered/fox
  assert_files_same ${base_external_path}/male ${base_external_path}/male_relative
  assert_files_same ${base_external_path}/male ${base_external_path}/male_absolute
}

function assert_files_same() {
  assert_contains "$(cat $1)" $2 && return 0
  echo "Expected these to be the same:"
  echo "---------------------------"
  cat $1
  echo "==========================="
  cat $2
  echo "---------------------------"
  return 1
}

function test_build() {
  setup_repository

  bazel run --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected build/run to succeed"
  expect_log $what_does_the_fox_say
}

function test_fetch() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"
  expect_log "All external dependencies for the requested targets fetched successfully."
}

function test_directory_structure() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"
  if [ ! -d $repo_cache_dir/content_addressable/sha256/ ]; then
    fail "repository cache directories were not created"
  fi
}

function test_cache_entry_exists() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"
  if [ ! -f $repo_cache_dir/content_addressable/sha256/$sha256/file ]; then
    fail "the file was not cached successfully"
  fi
}

function test_fetch_value_with_existing_cache_and_no_network() {
  setup_repository

  # Manual cache injection
  cache_entry="$repo_cache_dir/content_addressable/sha256/$sha256"
  mkdir -p "$cache_entry"
  cp "$repo2_zip" "$cache_entry/file" # Artifacts are named uniformly as "file" in the cache
  http_archive_url="http://localhost:$nc_port/bleh"
  canonical_id_hash=$(printf "$http_archive_url" | sha256sum | cut -f 1 -d ' ')
  touch "$cache_entry/id-$canonical_id_hash"

  # Fetch without a server
  shutdown_server
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
      || echo "Expected fetch to succeed"

  expect_log "All external dependencies for the requested targets fetched successfully."
}


function test_load_cached_value() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server
  shutdown_server
  bazel clean --expunge

  # Fetch again
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  expect_log "All external dependencies for the requested targets fetched successfully."
}

function test_write_cache_without_hash() {
  setup_repository

  # Have a WORKSPACE file without the specified sha256
  rm MODULE.bazel
  cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'file://$repo2_zip',
    type = 'zip',
    )
EOF
  add_rules_shell "MODULE.bazel"

  # Fetch; as we did not specify a hash, we expect bazel to tell us the hash
  # in an info message.
  #
  # The intended use case is, of course, downloading from a known-to-be-good
  # upstream https site. Here we test with plain http, which we have to allow
  # to do without checksum. But we can safely do so, as the loopback device
  # is reasonably safe against man-in-the-middle attacks.
  bazel fetch --repository_cache="$repo_cache_dir" \
        --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
        //zoo:breeding-program >& $TEST_log \
    || fail "expected fetch to succeed"

  expect_log "${integrity}"

  # Shutdown the server; so fetching again won't work
  shutdown_server
  bazel clean --expunge
  rm -f $repo2_zip

  # As we don't have a predicted cache, we expect fetching to fail now.
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
        --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
    && fail "expected failure" || :

  # However, if we add the hash, the value is taken from cache
  rm MODULE.bazel
  cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'http://localhost:$nc_port/bleh',
    type = 'zip',
    sha256 = '${sha256}',
)
EOF
  add_rules_shell "MODULE.bazel"
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
        --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
    || fail "expected fetch to succeed"
}

function test_failed_fetch_without_cache() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server and reset state
  shutdown_server
  bazel clean --expunge

  # Clean the repository cache
  rm -rf "$repo_cache_dir"

  # Attempt to fetch again
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    && echo "Expected fetch to fail"

  expect_log "Error downloading"
}

function test_starlark_download_file_exists_in_cache() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  if [ ! -f $repo_cache_dir/content_addressable/sha256/$zip_sha256/file ]; then
    fail "the file was not cached successfully"
  fi
}

function test_starlark_download_and_extract_file_exists_in_cache() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  if [ ! -f $repo_cache_dir/content_addressable/sha256/$zip_sha256/file ]; then
    fail "the file was not cached successfully"
  fi
}

function test_load_cached_value_starlark_download() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server
  shutdown_server
  bazel clean --expunge

  # Fetch again
  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  expect_log "All external dependencies for the requested targets fetched successfully."
}

function test_starlark_download_fail_without_cache() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server
  shutdown_server
  bazel clean --expunge

  # Clean the repository cache
  rm -rf "$repo_cache_dir"

  # Fetch again
  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    && echo "Expected fetch to fail"

  expect_log "Error downloading"
}

function test_load_cached_value_starlark_download_and_extract() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server
  shutdown_server
  bazel clean --expunge

  # Fetch again
  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  expect_log "All external dependencies for the requested targets fetched successfully."
}

function test_starlark_download_and_extract_fail_without_cache() {
  setup_starlark_repository

  cat >test.bzl <<EOF
def _impl(repository_ctx):
  repository_ctx.download_and_extract(
    "http://localhost:${fileserver_port}/zip_file.zip", "zip_file.zip", "${zip_sha256}")
  repository_ctx.file("BUILD")
repo = repository_rule(implementation=_impl, local=False)
EOF

  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Kill the server
  shutdown_server
  bazel clean --expunge

  # Clean the repository cache
  rm -rf "$repo_cache_dir"

  # Fetch again
  bazel fetch --repository_cache="$repo_cache_dir" @foo//:all >& $TEST_log \
    && echo "Expected fetch to fail"

  expect_log "Error downloading"
}

function test_http_archive_no_default_canonical_id() {
  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" \
    --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
    //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  shutdown_server

  bazel fetch --repository_cache="$repo_cache_dir" \
    --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
    //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Break url in MODULE.bazel
  rm MODULE.bazel
  cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'http://localhost:$nc_port/bleh.broken',
    sha256 = '$sha256',
    type = 'zip',
)
EOF
  add_rules_shell "MODULE.bazel"

  # Without the default canonical id, cache entry will still match by sha256, even if url is
  # changed.
  bazel fetch --repository_cache="$repo_cache_dir" \
    --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=0 \
    //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"
}


function test_http_archive_urls_as_default_canonical_id() {
  # TODO: Remove when the integration test setup itself no longer relies on this.
  add_to_bazelrc "common --repo_env=BAZEL_HTTP_RULES_URLS_AS_DEFAULT_CANONICAL_ID=1"

  setup_repository

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  shutdown_server

  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    || echo "Expected fetch to succeed"

  # Break url in MODULE.bazel
  rm MODULE.bazel
  cat >> $(setup_module_dot_bazel) <<EOF
http_archive = use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

http_archive(
    name = 'endangered',
    url = 'http://localhost:$nc_port/bleh.broken',
    sha256 = '$sha256',
    type = 'zip',
)
EOF

  # As repository cache key should depend on urls, we expect fetching to fail now.
  bazel fetch --repository_cache="$repo_cache_dir" //zoo:breeding-program >& $TEST_log \
    && fail "expected failure" || :
}

function test_contents_cache_not_allowed_in_main_repo() {
  # For some reason, this same test written in Python causes it to hang forever
  # in the regression case, instead of failing immediately. So we write it in
  # shell.
  echo 'filegroup(name="foo")' > BUILD
  if (bazel build --repo_contents_cache=inside foo >& $TEST_log); then
    fail "expected exit code 2, got 0"
  else
    exit_code=$?
    if [ $exit_code -ne 2 ]; then
      fail "expected exit code 2, got $exit_code"
    else
      :
    fi
  fi
}

# Waits up to 60 seconds for a command to succeed.
function wait_for() {
  for _ in {1..600}; do
    "$@" && return 0
    sleep 0.1
  done
  return 1
}

function create_cache_entry() {
  local -r entry=$1
  local -r mtime=$2
  mkdir -p "$entry"
  dd if=/dev/zero of="$entry/file" bs=1024 count=1 >& $TEST_log
  touch "$entry/id-$(printf 'a%.0s' {1..64})"
  touch -t "$mtime" "$entry/file"
}

function test_gc_whole_entries() {
  local -r cas_dir="$repo_cache_dir/content_addressable/sha256"
  local -r old="$cas_dir/$(printf '1%.0s' {1..64})"
  local -r recent="$cas_dir/$(printf '2%.0s' {1..64})"
  create_cache_entry "$old" 202401010000
  create_cache_entry "$recent" "$(date +%Y%m%d%H%M)"
  mkdir -p "$repo_cache_dir/contents/foo"
  touch -t 202401010000 "$repo_cache_dir/contents/foo/bar"
  echo 'filegroup(name="foo")' > BUILD

  bazel build --repository_cache="$repo_cache_dir" \
    --experimental_repository_cache_gc_max_age=7d \
    --experimental_repository_cache_gc_idle_delay=0 \
    //:foo >& $TEST_log || fail "Expected build to succeed"

  wait_for test ! -e "$old" || fail "Expected $old to be garbage collected"
  assert_exists "$recent/file"
  assert_exists "$recent/id-$(printf 'a%.0s' {1..64})"
  assert_exists "$repo_cache_dir/contents/foo/bar"
}

function test_gc_skipped_while_cache_in_use() {
  local -r entry="$repo_cache_dir/content_addressable/sha256/$(printf '1%.0s' {1..64})"
  create_cache_entry "$entry" 202401010000
  echo 'filegroup(name="foo")' > BUILD

  # Hold a shared lock like a command in another server would.
  local -r lock_file="$repo_cache_dir/content_addressable/gc_lock"
  python3 -c '
import fcntl, sys, time
f = open(sys.argv[1], "a+")
fcntl.lockf(f, fcntl.LOCK_SH)
print("!", flush=True)
time.sleep(3600)
' "$lock_file" > "$TEST_TMPDIR/lock_holder.out" &
  local -r lock_holder=$!
  wait_for grep -q '!' "$TEST_TMPDIR/lock_holder.out" \
    || fail "Expected the lock holder to acquire the lock"
  # Look up the log first, since running a command interrupts garbage collection.
  local -r server_log="$(bazel info server_log 2>/dev/null)"

  bazel build --repository_cache="$repo_cache_dir" \
    --experimental_repository_cache_gc_max_age=7d \
    --experimental_repository_cache_gc_idle_delay=0 \
    //:foo >& $TEST_log || fail "Expected build to succeed"
  local skipped=0
  wait_for grep -q "Repository cache garbage collection skipped, cache in use" "$server_log" \
    && skipped=1
  kill "$lock_holder"
  wait "$lock_holder" || true
  [[ $skipped -eq 1 ]] || fail "Expected garbage collection to be skipped"
  assert_exists "$entry/file"

  bazel build --repository_cache="$repo_cache_dir" \
    --experimental_repository_cache_gc_max_age=7d \
    --experimental_repository_cache_gc_idle_delay=0 \
    //:foo >& $TEST_log || fail "Expected build to succeed"
  wait_for test ! -e "$entry" || fail "Expected $entry to be garbage collected"
}

function test_command_holds_shared_lock() {
  local -r lock_file="$repo_cache_dir/content_addressable/gc_lock"
  cat > repo.bzl <<'EOF'
def _impl(rctx):
    result = rctx.execute([
        rctx.which("python3"),
        "-c",
        "import fcntl, sys; fcntl.lockf(open(sys.argv[1], 'a+'), fcntl.LOCK_EX | fcntl.LOCK_NB)",
        rctx.attr.lock_file,
    ])
    rctx.file("BUILD", "filegroup(name = 'locked')" if result.return_code else "")

lock_check = repository_rule(_impl, attrs = {"lock_file": attr.string()})
EOF
  cat >> $(setup_module_dot_bazel) <<EOF
lock_check = use_repo_rule("//:repo.bzl", "lock_check")
lock_check(name = "lock_check", lock_file = "$lock_file")
EOF
  touch BUILD

  bazel build --repository_cache="$repo_cache_dir" @lock_check//:locked >& $TEST_log \
    || fail "Expected the repository cache to be locked during the command"
  python3 -c '
import fcntl, sys
fcntl.lockf(open(sys.argv[1], "a+"), fcntl.LOCK_EX | fcntl.LOCK_NB)
' "$lock_file" || fail "Expected the repository cache to be unlocked after the command"
}

function test_distdir_entry_has_fresh_mtime() {
  setup_repository
  local -r distdir="$TEST_TMPDIR/distdir"
  mkdir -p "$distdir"
  cp "$repo2_zip" "$distdir/bleh"
  touch -t 200101010000 "$distdir/bleh"
  touch "$TEST_TMPDIR/before_fetch"
  shutdown_server

  bazel fetch --force --repository_cache="$repo_cache_dir" --distdir="$distdir" \
    //zoo:breeding-program >& $TEST_log || fail "Expected fetch to succeed"

  local -r cached="$repo_cache_dir/content_addressable/sha256/$sha256/file"
  assert_exists "$cached"
  [[ -n "$(find "$cached" -newer "$TEST_TMPDIR/before_fetch")" ]] \
    || fail "Expected $cached to have a fresh mtime"
}

function test_command_after_rejected_contents_cache_succeeds() {
  echo 'filegroup(name="foo")' > BUILD
  bazel build --repository_cache="$repo_cache_dir" --repo_contents_cache=inside foo \
    >& $TEST_log && fail "Expected build to fail"
  expect_log "is inside the main repo"

  # The same server must have released the repository cache lock.
  bazel build --repository_cache="$repo_cache_dir" foo >& $TEST_log \
    || fail "Expected build to succeed"
}

function test_lock_failure_warns_only_with_gc() {
  echo 'filegroup(name="foo")' > BUILD
  # A dangling lock file symlink makes the lock fail without a read-only fallback.
  mkdir -p "$repo_cache_dir/content_addressable"
  ln -s "$TEST_TMPDIR/does_not_exist/gc_lock" \
    "$repo_cache_dir/content_addressable/gc_lock"

  bazel build --repository_cache="$repo_cache_dir" //:foo >& $TEST_log \
    || fail "Expected build to succeed"
  expect_not_log "Could not lock the repository cache"
  assert_contains "Could not lock the repository cache" "$(bazel info server_log)"

  bazel build --repository_cache="$repo_cache_dir" \
    --experimental_repository_cache_gc_max_age=7d //:foo >& $TEST_log \
    || fail "Expected build to succeed"
  expect_log "WARNING: Could not lock the repository cache"
}

run_suite "repository cache tests"
