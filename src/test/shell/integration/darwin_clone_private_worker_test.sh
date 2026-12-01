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

set -euo pipefail

CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CURRENT_DIR}/../integration_test_setup.sh" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

function test_marked_clone_private_worker_route() {
  if ! is_darwin; then
    echo "Skipping: clone-private workers require macOS" >&2
    return 0
  fi
  # No Node toolchain is provided by this shell test. Pass --test_env=NODE_BINARY=/absolute/path/to/node.
  if [[ -z "${NODE_BINARY:-}" || ! -f "${NODE_BINARY}" || ! -x "${NODE_BINARY}" ]]; then
    echo "Skipping: set NODE_BINARY to an executable macOS Node binary" >&2
    return 0
  fi

  mkdir -p clone/tools
  cp "${NODE_BINARY}" clone/tools/node_source
  echo first >clone/data.txt
  echo host-secret >"${TEST_TMPDIR}/clone-private-secret"
  "${NODE_BINARY}" -e '
    const fs = require("fs");
    const {spawnSync} = require("child_process");
    const secret = process.argv[1];
    const content = fs.readFileSync(secret, "utf8");
    if (content !== "host-secret\n") process.exit(1);
    fs.writeFileSync(secret, content);
    const child = spawnSync("/bin/sh", ["-c", "printf child"], {encoding: "utf8"});
    const detached = spawnSync("/bin/sh", ["-c", "printf child"],
                               {encoding: "utf8", detached: true});
    if (child.error || child.status !== 0 || child.stdout !== "child"
        || detached.error || detached.status !== 0 || detached.stdout !== "child") process.exit(1);
  ' "${TEST_TMPDIR}/clone-private-secret" || fail "Unsandboxed Node control cannot access host secret or spawn a child"
  cat >clone/adapter.js <<'EOF'
const fs = require('fs');
const path = require('path');
const {spawnSync} = require('child_process');
const root = process.argv.find(a => a.startsWith('--private-input-root=')).split('=')[1];
const manifest = process.argv.find(a => a.startsWith('--manifest=')).split('=')[1];
if (!process.argv.includes('--inline-output')) process.exit(2);
function readByte() {
  const b = Buffer.alloc(1);
  return fs.readSync(0, b, 0, 1, null) ? b[0] : null;
}
function readVarint(next) {
  let n = 0, scale = 1;
  for (let i = 0; i < 5; i++) {
    const b = next();
    if (b === null) return null;
    n += (b & 127) * scale;
    if (!(b & 128)) return n;
    scale *= 128;
  }
  throw Error('oversized varint');
}
function varint(n) {
  const bytes = [];
  do { let b = n % 128; n = Math.floor(n / 128); bytes.push(b | (n ? 128 : 0)); } while (n);
  return Buffer.from(bytes);
}
while (true) {
  const length = readVarint(readByte);
  if (length === null) break;
  if (length > 65536) throw Error('oversized request');
  const frame = Buffer.alloc(length);
  for (let offset = 0; offset < length;) {
    const count = fs.readSync(0, frame, offset, length - offset, null);
    if (!count) throw Error('truncated request');
    offset += count;
  }
  let pos = 0, id = 0, args = [];
  const next = () => pos < frame.length ? frame[pos++] : null;
  while (pos < frame.length) {
    const tag = readVarint(next), field = tag >>> 3;
    if ((tag & 7) === 0) {
      const value = readVarint(next);
      if (field === 3) id = value;
    } else if ((tag & 7) === 2) {
      const size = readVarint(next);
      if (size === null || size > frame.length - pos) throw Error('truncated field');
      if (field === 1) args.push(frame.toString('utf8', pos, pos + size));
      pos += size;
    } else throw Error('unsupported wire type');
  }
  const input = args.find(a => a.startsWith('--input='))?.slice(8);
  if (!input || !args.some(a => a.startsWith('--output='))) throw Error('missing request flags');
  const secret = JSON.parse(fs.readFileSync(path.join(root, manifest), 'utf8')).secret;
  const link = path.join(root, '..', 'out', 'host-link');
  try { fs.symlinkSync(secret, link); } catch (e) { if (e.code !== 'EEXIST') throw e; }
  function denied(fn) {
    try { fn(); return false; } catch (e) {
      if (e.code !== 'EACCES' && e.code !== 'EPERM') throw e;
      return true;
    }
  }
  const blocked = denied(() => fs.readFileSync(link))
      && denied(() => fs.writeFileSync(link, 'modified'))
      && denied(() => fs.writeFileSync(secret, 'modified'))
      && denied(() => fs.writeFileSync(path.join(root, input), 'modified'))
      && denied(() => fs.writeFileSync(process.argv[1], 'modified'));
  const childMarker = path.join(root, '..', 'out', 'child-marker');
  const child = spawnSync('/bin/sh', ['-c', 'printf escaped > "$1"', 'sh', childMarker]);
  const detached = spawnSync('/bin/sh', ['-c', 'printf escaped > "$1"', 'sh', childMarker],
                             {detached: true});
  const childBlocked = ['EACCES', 'EPERM'].includes(child.error?.code)
      && ['EACCES', 'EPERM'].includes(detached.error?.code)
      && !fs.existsSync(childMarker);
  const content = fs.readFileSync(path.join(root, input), 'utf8').trim();
  const inline = Buffer.from(`${process.pid}|${content}|${blocked && childBlocked}\n`);
  const body = Buffer.concat([Buffer.from([24]), varint(id),
                              Buffer.from([42]), varint(inline.length), inline]);
  fs.writeSync(1, Buffer.concat([varint(body.length), body]));
}
EOF
  cat >clone/work.bzl <<'EOF'
def _impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    if ctx.attr.staging:
        ctx.actions.run_shell(
            inputs = [ctx.file.data],
            outputs = [out],
            arguments = [ctx.file.data.path, out.path],
            command = 'test ! -L "$1" && echo clone > "$2"',
            mnemonic = "CloneStage",
            execution_requirements = {"requires-darwin-clone-private-staging": "1"},
        )
    else:
        manifest = ctx.actions.declare_file(ctx.label.name + ".json")
        flags = ctx.actions.declare_file(ctx.label.name + ".flags")
        ctx.actions.write(manifest, '{"secret":"%s"}\n' % ctx.attr.secret)
        ctx.actions.write(flags, "--input=%s\n--output=%s\n" % (ctx.file.data.path, out.path))
        ctx.actions.run(
            executable = ctx.executable.node,
            tools = [ctx.file.adapter],
            inputs = [ctx.file.data, manifest, flags],
            outputs = [out],
            arguments = [
                "--preserve-symlinks-main", ctx.file.adapter.path, "--imports",
                "--cohort=" + str(ctx.label), "--manifest=" + manifest.path,
                "--inline-output", "--private-input-root=../../inputs", "@" + flags.path,
            ],
            env = {"BAZEL_BINDIR": ".", "TMPDIR": "/tmp"},
            mnemonic = "CloneInline",
            execution_requirements = {
                "supports-workers": "1",
                "requires-worker-protocol": "proto",
                "supports-darwin-clone-private-worker-bootstrap": ctx.attr.bootstrap_marker,
            },
        )
    return [DefaultInfo(files = depset([out]))]

work = rule(
    implementation = _impl,
    attrs = {
        "data": attr.label(allow_single_file = True, mandatory = True),
        "node": attr.label(executable = True, cfg = "exec", allow_single_file = True),
        "adapter": attr.label(allow_single_file = True),
        "secret": attr.string(),
        "staging": attr.bool(),
        "bootstrap_marker": attr.string(default = "1"),
    },
)
EOF
  cat >clone/BUILD <<'EOF'
load(":work.bzl", "work")

genrule(name = "node_tool", srcs = ["tools/node_source"], outs = ["node"], cmd = "cp $< $@ && chmod +x $@", executable = True)
genrule(name = "adapter", srcs = ["adapter.js"], outs = ["adapter_tool.js"], cmd = "cp $< $@")
genrule(name = "data", srcs = ["data.txt"], outs = ["data"], cmd = "cp $< $@")

work(name = "stage", data = ":data", staging = True)
EOF
  printf 'work(name = "run", data = ":data", node = ":node", adapter = ":adapter", secret = "%s")\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD
  printf 'work(name = "invalid", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", bootstrap_marker = "0")\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD

  local args=(--spawn_strategy=worker,darwin-sandbox --worker_max_instances=1
    --noworker_multiplex --sandbox_base="${TEST_TMPDIR}/clone-private-sandboxes")
  if bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1; then
    fail "Marked action ran with clone-private workers disabled"
  fi
  assert_contains 'CloneInline spawn cannot be executed with any of the available strategies:' \
    "${TEST_log}"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:stage >"${TEST_log}" 2>&1 || fail "Marked staging build failed"
  assert_contains '[0-9][0-9]* darwin-sandbox' "${TEST_log}"
  assert_equals clone "$(cat bazel-bin/clone/stage.txt)"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1 || fail "Marked worker build failed"
  local first pid
  first="$(cat bazel-bin/clone/run.txt)"
  [[ "${first}" =~ ^[0-9]+\|first\|true$ ]] || fail "Unexpected first worker output: ${first}"
  pid="${first%%|*}"
  echo second >clone/data.txt
  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1 || fail "Second marked worker build failed"
  assert_equals "${pid}|second|true" "$(cat bazel-bin/clone/run.txt)"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  if bazel build "${args[@]}" --noexperimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1; then
    fail "Previously marked worker output was reused after disabling the opt-in"
  fi
  assert_contains 'CloneInline spawn cannot be executed with any of the available strategies:' \
    "${TEST_log}"
  for mode in --noexperimental_darwin_sandbox_clone_private_workers \
      --experimental_darwin_sandbox_clone_private_workers; do
    if bazel build "${args[@]}" "${mode}" --strategy=CloneInline=local \
      //clone:invalid >"${TEST_log}" 2>&1; then
      fail "Malformed bootstrap marker ran with ${mode}"
    fi
    assert_contains 'CloneInline spawn cannot be executed with any of the available strategies:' \
      "${TEST_log}"
  done

  echo third >clone/data.txt
  if bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    --strategy=CloneInline=local //clone:run >"${TEST_log}" 2>&1; then
    fail "Marked action escaped through an unsafe local strategy"
  fi
  assert_contains 'CloneInline spawn cannot be executed with any of the available strategies:' \
    "${TEST_log}"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"
}

run_suite "Marked Darwin clone-private worker action route"
