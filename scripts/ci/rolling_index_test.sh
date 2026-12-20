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

# Exercise the rolling release update without any external services.
set -eu

gcloud() {
  if [[ "$3" == gs://bazel/rolling.html ]]; then
    echo '<h1>10.0.0</h1><ul><li>previous release</li>' > "$4/rolling.html"
  elif [[ "$3" == */rolling.html ]]; then
    cp "$3" "$TEST_TMPDIR/uploaded"
  fi
}
gh() { return 1; }
debsign() { return 1; }
reprepro() { return 1; }
gpg() { return 1; }
pandoc() { return 1; }
source scripts/ci/build.sh

get_release_name() { echo 10.0.0-pre.20260101.1; }
get_release_candidate() { echo ""; }
create_index_html() { echo index; }

dir="$TEST_TMPDIR/release artifacts"
mkdir -p "$dir"
release_to_gcs "$dir"
grep -Fq '10.0.0-pre.20260101.1' "$TEST_TMPDIR/uploaded"
grep -Fq '<li>previous release</li>' "$TEST_TMPDIR/uploaded"
