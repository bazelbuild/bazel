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

# Exercise the wrapper with an execution root and a merger containing spaces.
set -eu

wrapper="$PWD/tools/test/collect_coverage.sh"
mkdir -p "$TEST_TMPDIR/exec root"
cd "$TEST_TMPDIR/exec root"
export LCOV_MERGER="$PWD/lcov merger"
export COVERAGE_DIR="coverage data"
export COVERAGE_MANIFEST="instrumented files"
export COVERAGE_OUTPUT_FILE="report file"
export COVERAGE_REPORTED_TO_ACTUAL_SOURCES_FILE="source mapping"
export TEST_SRCDIR="$PWD" TEST_WORKSPACE=runfiles
mkdir runfiles
touch "$COVERAGE_MANIFEST" "$COVERAGE_REPORTED_TO_ACTUAL_SOURCES_FILE"
cat > "$LCOV_MERGER" <<'EOF'
#!/usr/bin/env bash
set -eu
[[ $# == 8 ]]
[[ "$1" == "--coverage_dir=$PWD/coverage data" ]]
[[ "$2" == "--output_file=$PWD/report file" ]]
[[ "$7" == "--source_file_manifest=$PWD/instrumented files" ]]
[[ "$8" == "--sources_to_replace_file=$PWD/source mapping" ]]
[[ -f "report file" ]]
touch merged
EOF
chmod +x "$LCOV_MERGER"

for split in 0 1; do
  SPLIT_COVERAGE_POST_PROCESSING=$split IS_COVERAGE_SPAWN=$split bash "$wrapper" true
  [[ -f merged ]]
  rm merged "report file"
done
