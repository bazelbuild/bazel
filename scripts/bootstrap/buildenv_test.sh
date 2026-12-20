#!/usr/bin/env bash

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

# Check run in a separate shell because it exits on failure.
set -eu

export JAVA_HOME="${JAVA_HOME:-/unused}"
export TMPDIR="${TEST_TMPDIR:-${TMPDIR:-/tmp}}"
for verbose in no yes; do
  status=0
  output=$(VERBOSE="$verbose" bash -c '
    source scripts/bootstrap/buildenv.sh
    run bash -c "echo diagnostic >&2; exit 37"
    exit 2
  ' 2>&1) || status=$?
  if [[ "$status" != 37 || "$output" != *$'\ndiagnostic' ]]; then
    echo "VERBOSE=$verbose: expected status 37 and diagnostic, got $status: $output" >&2
    exit 1
  fi
done

output=$(VERBOSE=no bash -c 'source scripts/bootstrap/buildenv.sh; run echo quiet; echo done')
[[ "$output" == done ]]
