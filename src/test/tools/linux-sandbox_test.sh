#!/bin/bash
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

source "${TEST_SRCDIR}/bazel_tools/tools/bash/runfiles/runfiles.bash"
source "$(rlocation "io_bazel/src/test/shell/unittest.bash")"

readonly LINUX_SANDBOX=$(rlocation "io_bazel/src/main/tools/linux-sandbox")

set_up() {
  cd "${TEST_TMPDIR}"
  mkdir -p root/work
}

readonly VERIFICATION_SCRIPT='
  FAILED=0
  check_type() {
    local path=$1
    local expected=$2
    local actual=$(stat -f -c %T "$path" 2>/dev/null)
    if [ "$actual" != "$expected" ]; then
      echo "Failure: $path type is not $expected (actual: $actual)"
      FAILED=1
    fi
  }
  check_symlink() {
    local path=$1
    if ! [ -L "$path" ]; then
      echo "Failure: $path is not a symlink"
      FAILED=1
    fi
  }
  check_char_dev() {
    local path=$1
    if ! [ -c "$path" ]; then
      echo "Failure: $path is not a character device"
      FAILED=1
    fi
  }
  check_dir() {
    local path=$1
    if ! [ -d "$path" ]; then
      echo "Failure: $path is not a directory"
      FAILED=1
    fi
  }

  check_type /sys sysfs
  check_type /proc proc
  check_type /dev/shm tmpfs

  check_symlink /dev/stdin
  check_symlink /dev/stdout
  check_symlink /dev/stderr

  check_char_dev /dev/null
  check_char_dev /dev/zero
  check_char_dev /dev/full
  check_char_dev /dev/random
  check_char_dev /dev/urandom

  check_dir /proc/self/fd

  exit $FAILED
'

test_mounts_non_hermetic_no_netns() {
  "${LINUX_SANDBOX}" -W "${TEST_TMPDIR}" -- /bin/sh -c "${VERIFICATION_SCRIPT}" \
    &> "$TEST_log" || fail "sandbox not set up correctly"
}

test_mounts_non_hermetic_netns() {
  "${LINUX_SANDBOX}" -n -W "${TEST_TMPDIR}" -- /bin/sh -c "${VERIFICATION_SCRIPT}" \
    &> "$TEST_log" || fail "sandbox not set up correctly"
}

test_mounts_hermetic_no_netns() {
  "${LINUX_SANDBOX}" -W "${TEST_TMPDIR}/root/work" -h "${TEST_TMPDIR}/root" \
    -M /bin -m /bin -M /lib -m /lib -M /lib64 -m /lib64 -M /usr -m /usr \
    -- /bin/sh -c "${VERIFICATION_SCRIPT}" \
    &> "$TEST_log" || fail "sandbox not set up correctly"
}

test_mounts_hermetic_netns() {
  "${LINUX_SANDBOX}" -n -W "${TEST_TMPDIR}/root/work" -h "${TEST_TMPDIR}/root" \
    -M /bin -m /bin -M /lib -m /lib -M /lib64 -m /lib64 -M /usr -m /usr \
    -- /bin/sh -c "${VERIFICATION_SCRIPT}" \
    &> "$TEST_log" || fail "sandbox not set up correctly"
}

test_hermetic_mounts_readonly() {
  local host_ro="${TEST_TMPDIR}/host_ro"
  mkdir -p "${host_ro}"

  # We expect the write to fail, so linux-sandbox should exit with non-zero.
  if "${LINUX_SANDBOX}" \
    -W "${TEST_TMPDIR}/root/work" \
    -h "${TEST_TMPDIR}/root" \
    -M /bin -m /bin -M /lib -m /lib -M /lib64 -m /lib64 -M /usr -m /usr \
    -M "${host_ro}" -m "/mnt/readonly" \
    -- /bin/sh -c "set -e; echo 'pwned' > /mnt/readonly/PWNED" &> "$TEST_log"; then
    fail "Expected write to /mnt/readonly to fail, but it succeeded"
  fi
}

test_hermetic_sandbox_root_readonly() {
  local host_src="${TEST_TMPDIR}/host_src"
  rm -rf "$host_src"
  mkdir -p "$host_src"
  local host_file="${host_src}/foo.cc"
  echo "original" > "$host_file"
  chmod 0444 "$host_file"

  local sbroot="${TEST_TMPDIR}/root"
  local sb_execroot="${sbroot}/work"

  rm -rf "$sbroot"
  mkdir -p "$sb_execroot"

  ln "$host_file" "${sb_execroot}/foo.cc"

  # We expect the write to fail. If it succeeds, we exit 1 (vulnerable).
  # If it fails, we exit 0 (correct).
  "${LINUX_SANDBOX}" -W "${sb_execroot}" -h "${sbroot}" \
    -M /bin -m /bin -M /lib -m /lib -M /lib64 -m /lib64 -M /usr -m /usr \
    -- /bin/sh -c '
      chmod u+w foo.cc 2>/dev/null
      if echo "clobbered" > foo.cc 2>/dev/null; then
        exit 1
      else
        exit 0
      fi
    ' &> "$TEST_log" || fail "Sandboxed action could write to hardlinked input"

  if ! grep -q "original" "$host_file"; then
    fail "Host file was modified!"
  fi
}

test_hermetic_writable_dir_with_writable_ancestor() {
  local sbroot="${TEST_TMPDIR}/root"
  local sb_out="${sbroot}/work/out"
  mkdir -p "$sb_out"

  # Bazel passes /tmp as writable, which contains the sandbox root when the
  # output base is under /tmp.
  "${LINUX_SANDBOX}" -W "${sbroot}/work" -h "${sbroot}" \
    -w "${TEST_TMPDIR}" -w "${sb_out}" \
    -M /bin -m /bin -M /lib -m /lib -M /lib64 -m /lib64 -M /usr -m /usr \
    -- /bin/sh -c 'echo ok > out/file' &> "$TEST_log" \
    || fail "Could not write to a writable dir under the sandbox root"

  assert_equals "ok" "$(cat "${sb_out}/file")"
}

test_leaked_fd_closed() {
  (
    exec 7>&1
    "${LINUX_SANDBOX}" -W "${TEST_TMPDIR}" -- /bin/sh -c '
      if [ -e /proc/self/fd/7 ]; then
        exit 1
      fi
      exit 0
    ' &> "$TEST_log"
  ) || fail "Leaked file descriptor 7 was not closed by linux-sandbox"
}

test_leaked_fd_closed_with_debug() {
  local debug_log="${TEST_TMPDIR}/debug.log"
  (
    exec 7>&1
    "${LINUX_SANDBOX}" -D "${debug_log}" -W "${TEST_TMPDIR}" -- /bin/sh -c '
      if [ -e /proc/self/fd/7 ]; then
        exit 1
      fi
      exit 0
    ' &> "$TEST_log"
  ) || fail "Leaked file descriptor 7 was not closed when -D debug was enabled"
  if [ ! -s "${debug_log}" ]; then
    fail "Debug log was not written"
  fi
}

test_cgroup_mount_match() {
  # test whether cgroup directories get mounted in the sandbox matching the host
  # cgroup config.

  local cgroupfs=$(stat -fc %T /sys/fs/cgroup)

  if [ "$(stat -fc %T /sys/fs/cgroup)" = "cgroup2fs" ]; then
    # check if cgroup namespaces can be made, if not cgroup mount silently fails in the sandbox.
    if unshare --user --cgroup true >/dev/null 2>&1; then
      # check the cgroup filesystem type with and without new network namespace
      # these both should be cgroupv2
      newnetnamespace="$(${LINUX_SANDBOX} -n -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"
      hostnetnamespace="$(${LINUX_SANDBOX} -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"
      
      if [ $newnetnamespace != $hostnetnamespace ]; then
        fail sandbox cgroup filesystem type does not match host cgroup filesystem type
      fi
    fi
  elif [ "$(stat -fc %T /sys/fs/cgroup)" = "tmpfs" ]; then
    # If the host uses cgroupv1
    # these both should be tmpfs
    newnetnamespace="$(${LINUX_SANDBOX} -n -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"
    hostnetnamespace="$(${LINUX_SANDBOX} -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"
    if [ $newnetnamespace != $hostnetnamespace ]; then
      fail sandbox cgroup filesystem type does not match host cgroup filesystem type
    fi
  else

  # these both should not contain any cgroup directory
  if "$(${LINUX_SANDBOX} -n -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"; then
    fail no cgroup directory should be present
  fi
  if "$(${LINUX_SANDBOX} -- /bin/sh -c 'stat -fc %T /sys/fs/cgroup')"; then
    fail no cgroup directory should be present
  fi
fi
}

run_suite "linux-sandbox mounts tests"
