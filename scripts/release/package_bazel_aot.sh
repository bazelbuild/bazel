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

set -euo pipefail
export TZ=UTC
umask 022

if [[ $# != 2 || "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo "Usage (Linux x86-64): $0 INPUT_BAZEL OUTPUT_BAZEL" >&2
  exit 1
fi
input="$(realpath -- "$1")"
output="$(realpath -- "$(dirname -- "$2")")/$(basename -- "$2")"
if [[ ! -f "$input" || ! -x "$input" || "$input" -ef "$output" ||
      -L "$output" || ( -e "$output" && ! -f "$output" ) ]]; then
  echo 'Specify an executable input and a separate output file.' >&2
  exit 1
fi
# HotSpot records the server JAR path. Repeated runs at the same output path
# should record the same training directory. mkdir also excludes concurrent runs.
work="${output}.aot-training"
mkdir -m 700 "$work"
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/workspace"
cd "$work/workspace"
unset JAVA_TOOL_OPTIONS _JAVA_OPTIONS JDK_JAVA_OPTIONS

cat > MODULE.bazel <<'MODULE'
bazel_dep(name = "platforms", version = "1.0.0")
local_path_override(module_name = "platforms", path = "../platforms")
MODULE
cat > training.bzl <<'STARLARK'
def _impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.write(out, ctx.label.name)
    return [DefaultInfo(files = depset([out], transitive = [
        dep[DefaultInfo].files for dep in ctx.attr.deps
    ]))]

node = rule(implementation = _impl, attrs = {"deps": attr.label_list()})
STARLARK
cat > BUILD <<'STARLARK'
load(":training.bzl", "node")

[node(name = "leaf%d" % i) for i in range(1000)]
node(name = "root", deps = [":leaf%d" % i for i in range(1000)])
STARLARK

startup=(--batch --ignore_all_rc_files)
train=( "${startup[@]}" "--output_user_root=$work/train" "--install_base=$work/install" )
"$input" "${train[@]}" version
if [[ ! -x "$work/install/embedded_tools/jdk/bin/java" || -e "$work/install/bazel-8.aot" ]]; then
  echo 'Input must contain the embedded JDK and must not already contain AOT caches.' >&2
  exit 1
fi
# Match the mtime assigned by BlessFiles when the packaged binary is extracted.
touch -d @4102444800 "$work/install/A-server.jar"
cp -R "$work/install/platforms" "$work/platforms"
cat > "$work/platforms/MODULE.bazel" <<'MODULE'
module(name = "platforms")
host_platform = use_extension("//host:extension.bzl", "host_platform")
use_repo(host_platform, "host_platform")
MODULE
for alignment in 8 16; do
  "$input" "${train[@]}" --host_jvm_args="-XX:ObjectAlignmentInBytes=$alignment" \
    --host_jvm_args="-XX:AOTCacheOutput=$PWD/bazel-$alignment.aot" build --nobuild //:root
done

# ExtractArchiveOrDie stops at install_base_key. Keep it last and make the
# trained executable's installation directory depend on both archives.
cat "$input" bazel-8.aot bazel-16.aot | sha256sum | cut -c1-32 | tr -d '\n' > install_base_key
chmod 0644 bazel-{8,16}.aot install_base_key
touch -t 198001010000 bazel-{8,16}.aot install_base_key
cp "$input" "$work/bazel.zip"
# Bazel outputs can be read-only; Info-ZIP must be able to update this copy.
chmod u+w "$work/bazel.zip"
zip -qd "$work/bazel.zip" install_base_key
zip -qX "$work/bazel.zip" bazel-8.aot bazel-16.aot install_base_key
mv "$work/bazel.zip" "$work/bazel"
chmod 0755 "$work/bazel"

# HotSpot may start successfully after falling back to ordinary class loading.
# Verify that each AOT cache actually loads from a fresh installation.
replay=( "${startup[@]}" "--output_user_root=$work/replay" )
for alignment in 8 16; do
  log="$PWD/replay-$alignment.log"
  "$work/bazel" "${replay[@]}" --host_jvm_args="-XX:ObjectAlignmentInBytes=$alignment" \
    --host_jvm_args="-Xlog:aot=info:file=$log" version
  grep -F "bazel-$alignment.aot" "$log"
  grep -F 'Using AOT-linked classes: true' "$log"
done
"$work/bazel" "${replay[@]}" --host_jvm_args=-XX:AOTMode=off \
  --host_jvm_args=-XX:+PrintCommandLineFlags version > disabled.log
if grep -F -- '-XX:AOTCache=' disabled.log; then
  echo 'AOT cache still configured with -XX:AOTMode=off.' >&2
  exit 1
fi
mv -T "$work/bazel" "$output"
