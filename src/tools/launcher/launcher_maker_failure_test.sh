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
# Tests that launcher_maker fails instead of producing a truncated launcher.

# --- begin runfiles.bash initialization v3 ---
# Copy-pasted from the Bazel Bash runfiles library v3.
set -uo pipefail; set +e; f=bazel_tools/tools/bash/runfiles/runfiles.bash
source "${RUNFILES_DIR:-/dev/null}/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "${RUNFILES_MANIFEST_FILE:-/dev/null}" | cut -f2- -d' ')" 2>/dev/null || \
  source "$0.runfiles/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.exe.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  { echo>&2 "ERROR: cannot find $f"; exit 1; }; f=; set -e
# --- end runfiles.bash initialization v3 ---

source "$(rlocation "io_bazel/src/test/shell/unittest.bash")" \
  || { echo "unittest.bash not found!" >&2; exit 1; }

case "$(uname | tr [:upper:] [:lower:])" in
msys*|mingw*|cygwin*)
  IS_WINDOWS=true
  EXE_EXT=".exe"
  ;;
*)
  IS_WINDOWS=false
  EXE_EXT=""
  ;;
esac

launcher_maker="$(rlocation "io_bazel/src/tools/launcher/launcher_maker${EXE_EXT}")"

function set_up() {
  # Any non-empty file works as a launcher: launcher_maker copies it as is.
  head -c 65536 /dev/urandom > "$TEST_TMPDIR/launcher"
  printf 'binary_type=Bash\nfoo_key=bar\n' > "$TEST_TMPDIR/info.params"
}

function test_valid_launcher() {
  local out="$TEST_TMPDIR/out.exe"
  "$launcher_maker" "$TEST_TMPDIR/launcher" "$TEST_TMPDIR/info.params" \
      "$out" >& "$TEST_log" || fail "launcher_maker failed"
  # Launcher, then each info line plus a NUL, then the 8-byte length.
  # "binary_type=Bash" and "foo_key=bar" are 16 and 11 bytes.
  local expected=$(( 65536 + 16 + 1 + 11 + 1 + 8 ))
  local actual
  actual="$(wc -c < "$out" | tr -d ' ')"
  [[ "$actual" == "$expected" ]] \
      || fail "expected $expected bytes, got $actual"
  cmp -n 65536 "$TEST_TMPDIR/launcher" "$out" \
      || fail "output does not start with the launcher"
}

function test_empty_launcher_fails() {
  : > "$TEST_TMPDIR/empty_launcher"
  if "$launcher_maker" "$TEST_TMPDIR/empty_launcher" \
      "$TEST_TMPDIR/info.params" "$TEST_TMPDIR/out.exe" >& "$TEST_log"; then
    fail "launcher_maker accepted an empty launcher"
  fi
  expect_log "Failed to read launcher"
}

function test_write_error_fails() {
  # /dev/full makes every write fail with ENOSPC, like a full disk. On Windows
  # the shell may emulate it, but launcher_maker itself cannot open it.
  if "$IS_WINDOWS" || [[ ! -w /dev/full ]]; then
    echo "Skipping: /dev/full is not available to launcher_maker here"
    return 0
  fi
  if "$launcher_maker" "$TEST_TMPDIR/launcher" "$TEST_TMPDIR/info.params" \
      /dev/full >& "$TEST_log"; then
    fail "launcher_maker succeeded although every write failed"
  fi
  expect_log "No space left on device"
}

run_suite "launcher_maker failure tests"
