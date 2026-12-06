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
const direct = process.argv.includes('--direct-outputs');
const outRoot = process.argv.find(a => a.startsWith('--private-output-root='))?.split('=')[1];
const instance = process.hrtime.bigint().toString(36);
if (!process.argv.includes('--inline-output') && !(direct && outRoot)) process.exit(2);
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
  const output = args.find(a => a.startsWith('--output='))?.slice(9);
  const sourceMap = args.find(a => a.startsWith('--map='))?.slice(6);
  const tree = args.find(a => a.startsWith('--tree='))?.slice(7);
  const metrics = args.find(a => a.startsWith('--metrics='))?.slice(10);
  if (!input || !output) throw Error('missing request flags');
  if (direct && !sourceMap) throw Error('missing declared source map');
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
  fs.unlinkSync(link);
  const content = fs.readFileSync(path.join(root, input), 'utf8').trim();
  if (tree) {
    if (!direct || !metrics || !output.startsWith(tree + '/')
        || !sourceMap.startsWith(tree + '/') || !metrics.startsWith(tree + '/')) {
      throw Error('invalid tree request');
    }
    const treeRoot = path.join(outRoot, tree);
    const js = path.join(outRoot, output);
    const map = path.join(outRoot, sourceMap);
    const report = path.join(outRoot, metrics);
    for (const file of [js, map, report]) fs.mkdirSync(path.dirname(file), {recursive: true});
    const escape = path.join(treeRoot, 'assets', 'escape');
    fs.symlinkSync(secret, escape);
    const treeBlocked = denied(() => fs.readFileSync(escape))
        && denied(() => fs.writeFileSync(escape, 'modified'));
    fs.unlinkSync(escape);
    const guarded = blocked && childBlocked && treeBlocked;
    const worker = `${process.pid}:${instance}`;
    fs.writeFileSync(js, `module.exports = '${worker}|${content}|${guarded}';\n`);
    fs.writeFileSync(map,
        JSON.stringify({version: 3, file: path.basename(js), sources: [input],
                        sourcesContent: [content], names: [], mappings: ''}) + '\n');
    fs.writeFileSync(report, JSON.stringify({input: content, worker, guarded}) + '\n');
    if (content === 'fourth') fs.writeFileSync(path.join(treeRoot, 'stale.txt'), 'stale\n');
    if (args.includes('--tree-symlink')) fs.symlinkSync(secret, path.join(treeRoot, 'secret-link'));
    const body = Buffer.concat([Buffer.from([24]), varint(id), Buffer.from([80, 1])]);
    fs.writeSync(1, Buffer.concat([varint(body.length), body]));
    continue;
  }
  if (args.includes('--disk-output')) {
    const destination = path.join(direct ? outRoot : path.join(root, '..', 'out'), output);
    fs.mkdirSync(path.dirname(destination), {recursive: true});
    fs.writeFileSync(destination,
        direct ? `module.exports = '${process.pid}:${instance}|${content}|${blocked && childBlocked}';\n`
               : content + '\n');
    if (direct && !args.includes('--skip-map')) {
      fs.writeFileSync(path.join(outRoot, sourceMap),
          JSON.stringify({version: 3, file: path.basename(output), sources: [input],
                          sourcesContent: [content], names: [], mappings: ''}) + '\n');
    }
    const body = Buffer.concat([Buffer.from([24]), varint(id),
        ...(direct ? [Buffer.from([80, 1])] : [])]);
    fs.writeSync(1, Buffer.concat([varint(body.length), body]));
    continue;
  }
  const inline = Buffer.from(`${process.pid}|${content}|${blocked && childBlocked}\n`);
  const body = Buffer.concat([Buffer.from([24]), varint(id),
                              Buffer.from([42]), varint(inline.length), inline]);
  fs.writeSync(1, Buffer.concat([varint(body.length), body]));
}
EOF
  cat >clone/work.bzl <<'EOF'
def _impl(ctx):
    out = (ctx.actions.declare_directory(ctx.label.name + ".bundle") if ctx.attr.tree_output else
           ctx.actions.declare_file(ctx.label.name + (".js" if ctx.attr.direct_output else ".txt")))
    source_map = None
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
        source_map = (ctx.actions.declare_file(ctx.label.name + ".js.map")
                      if ctx.attr.direct_output and not ctx.attr.tree_output else None)
        output_path = out.path + "/assets/main.js" if ctx.attr.tree_output else out.path
        map_path = (out.path + "/assets/main.js.map" if ctx.attr.tree_output else
                    source_map.path if source_map else None)
        metrics_path = out.path + "/reports/metrics.json" if ctx.attr.tree_output else None
        ctx.actions.write(manifest, '{"secret":"%s"}\n' % ctx.attr.secret)
        ctx.actions.write(flags, "--input=%s\n--output=%s\n%s%s%s" % (
            ctx.file.data.path, output_path,
            "--map=%s\n" % map_path if map_path else "",
            "--disk-output\n" if ctx.attr.disk_output or ctx.attr.direct_output else "",
            "--skip-map\n" if ctx.attr.skip_map else "") +
            ("--tree=%s\n--metrics=%s\n" % (out.path, metrics_path) if ctx.attr.tree_output else "") +
            ("--tree-symlink\n" if ctx.attr.tree_symlink else ""))
        requirements = {
            "supports-workers": "1",
            "requires-worker-protocol": "proto",
            "supports-darwin-clone-private-worker-bootstrap": ctx.attr.bootstrap_marker,
        }
        if ctx.attr.direct_output or ctx.attr.tree_output:
            requirements["supports-darwin-clone-private-direct-outputs"] = "1"
        ctx.actions.run(
            executable = ctx.executable.node,
            tools = [ctx.file.adapter],
            inputs = [ctx.file.data, manifest, flags],
            outputs = [out, source_map] if source_map else [out],
            arguments = [
                "--preserve-symlinks-main", ctx.file.adapter.path, "--imports",
                "--cohort=" + str(ctx.label), "--manifest=" + manifest.path,
                "--direct-outputs" if ctx.attr.direct_output or ctx.attr.tree_output else "--inline-output",
                "--private-input-root=../../inputs", "@" + flags.path,
            ],
            env = {"BAZEL_BINDIR": ".", "TMPDIR": "/tmp"},
            mnemonic = "CloneInline",
            execution_requirements = requirements,
        )
    return [DefaultInfo(files = depset([out, source_map] if source_map else [out]))]

work = rule(
    implementation = _impl,
    attrs = {
        "data": attr.label(allow_single_file = True, mandatory = True),
        "node": attr.label(executable = True, cfg = "exec", allow_single_file = True),
        "adapter": attr.label(allow_single_file = True),
        "secret": attr.string(),
        "staging": attr.bool(),
        "disk_output": attr.bool(),
        "direct_output": attr.bool(),
        "tree_output": attr.bool(),
        "tree_symlink": attr.bool(),
        "skip_map": attr.bool(),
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
  printf 'work(name = "disk_output", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", disk_output = True)\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD
  printf 'work(name = "direct_output", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", direct_output = True)\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD
  printf 'work(name = "missing_map", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", direct_output = True, skip_map = True)\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD
  printf 'work(name = "tree_output", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", tree_output = True)\n' \
    "${TEST_TMPDIR}/clone-private-secret" >>clone/BUILD
  printf 'work(name = "tree_symlink", data = ":data", node = ":node", adapter = ":adapter", secret = "%s", tree_output = True, tree_symlink = True)\n' \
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

  bazel build --experimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1 || fail "Marked worker needs a strategy override"
  assert_contains '1 worker' "${TEST_log}"
  [[ "$(cat bazel-bin/clone/run.txt)" =~ ^[0-9]+\|third\|true$ ]] \
    || fail "Default strategy did not execute the marked worker"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  if bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:disk_output >"${TEST_log}" 2>&1; then
    fail "Clone-private worker published an on-disk output without inline_output"
  fi
  assert_contains 'Unsupported clone-private worker inline response' "${TEST_log}"
  [[ ! -e bazel-bin/clone/disk_output.txt && ! -L bazel-bin/clone/disk_output.txt ]] \
    || fail "Clone-private worker published the rejected on-disk output"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:run >"${TEST_log}" 2>&1 || fail "Marked worker build failed after rejected on-disk output"
  [[ "$(cat bazel-bin/clone/run.txt)" =~ ^[0-9]+\|third\|true$ ]] \
    || fail "Marked worker did not recover after rejected on-disk output"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:direct_output >"${TEST_log}" 2>&1 || fail "Marked direct-output worker build failed"
  local direct_first direct_instance
  direct_first="$("${NODE_BINARY}" -e 'process.stdout.write(require(process.argv[1]))' \
    "$(pwd)/bazel-bin/clone/direct_output.js")"
  [[ "${direct_first}" =~ ^[0-9]+:[a-z0-9]+\|third\|true$ ]] \
    || fail "Unexpected first direct-output worker result: ${direct_first}"
  direct_instance="${direct_first%%|*}"
  cmp -s <(printf "module.exports = '%s';\n" "${direct_first}") \
    bazel-bin/clone/direct_output.js || fail "Incorrect direct-output JavaScript bytes"
  "${NODE_BINARY}" -e '
    const fs = require("fs");
    const map = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
    if (map.version !== 3 || map.file !== "direct_output.js"
        || map.sources.length !== 1
        || JSON.stringify(map.sourcesContent) !== JSON.stringify(["third"])
        || !/^bazel-out\/[^/]+\/bin\/clone\/data$/.test(map.sources[0])) process.exit(1);
  ' "$(pwd)/bazel-bin/clone/direct_output.js.map" || fail "Invalid direct-output source map"
  echo fourth >clone/data.txt
  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:direct_output >"${TEST_log}" 2>&1 || fail "Second direct-output worker build failed"
  assert_equals "${direct_instance}|fourth|true" \
    "$("${NODE_BINARY}" -e 'process.stdout.write(require(process.argv[1]))' \
      "$(pwd)/bazel-bin/clone/direct_output.js")"
  cmp -s <(printf "module.exports = '%s|fourth|true';\n" "${direct_instance}") \
    bazel-bin/clone/direct_output.js || fail "Stale direct-output JavaScript bytes"
  "${NODE_BINARY}" -e '
    const fs = require("fs");
    const map = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
    if (map.version !== 3 || map.file !== "direct_output.js"
        || map.sources.length !== 1
        || JSON.stringify(map.sourcesContent) !== JSON.stringify(["fourth"])
        || !/^bazel-out\/[^/]+\/bin\/clone\/data$/.test(map.sources[0])) process.exit(1);
  ' "$(pwd)/bazel-bin/clone/direct_output.js.map" || fail "Stale direct-output source map"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  if bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:missing_map >"${TEST_log}" 2>&1; then
    fail "Direct-output worker published incomplete JavaScript and source-map pair"
  fi
  assert_contains 'Missing clone-private direct output' "${TEST_log}"
  [[ ! -e bazel-bin/clone/missing_map.js && ! -L bazel-bin/clone/missing_map.js \
      && ! -e bazel-bin/clone/missing_map.js.map && ! -L bazel-bin/clone/missing_map.js.map ]] \
    || fail "Incomplete direct-output worker published a partial pair"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:tree_output >"${TEST_log}" 2>&1 || fail "Direct-output tree worker build failed"
  local tree_dir=bazel-bin/clone/tree_output.bundle tree_first tree_instance tree_input
  tree_input="$(sed -n 's/^--input=//p' bazel-bin/clone/tree_output.flags)"
  [[ "${tree_input}" =~ ^bazel-out/[^/]+/bin/clone/data$ ]] \
    || fail "Unexpected tree worker source path: ${tree_input}"
  [[ -d "${tree_dir}" && ! -L "${tree_dir}" ]] || fail "Tree output is not a directory"
  tree_first="$("${NODE_BINARY}" -e 'process.stdout.write(require(process.argv[1]))' \
    "$(pwd)/${tree_dir}/assets/main.js")"
  [[ "${tree_first}" =~ ^[0-9]+:[a-z0-9]+\|fourth\|true$ ]] \
    || fail "Unexpected first tree worker result: ${tree_first}"
  tree_instance="${tree_first%%|*}"
  cmp -s <(printf "module.exports = '%s';\n" "${tree_first}") \
    "${tree_dir}/assets/main.js" || fail "Incorrect tree JavaScript bytes"
  cmp -s <(printf '{"version":3,"file":"main.js","sources":["%s"],"sourcesContent":["fourth"],"names":[],"mappings":""}\n' "${tree_input}") \
    "${tree_dir}/assets/main.js.map" || fail "Incorrect tree source-map bytes"
  cmp -s <(printf '{"input":"fourth","worker":"%s","guarded":true}\n' "${tree_instance}") \
    "${tree_dir}/reports/metrics.json" || fail "Incorrect tree metrics bytes"
  cmp -s <(printf 'stale\n') "${tree_dir}/stale.txt" \
    || fail "Missing first-build tree file"
  [[ -z "$(find "${tree_dir}" -type l -print)" ]] || fail "Tree published a symlink"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  echo fifth >clone/data.txt
  bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:tree_output >"${TEST_log}" 2>&1 || fail "Second direct-output tree build failed"
  cmp -s <(printf "module.exports = '%s|fifth|true';\n" "${tree_instance}") \
    "${tree_dir}/assets/main.js" || fail "Stale tree JavaScript or changed worker identity"
  cmp -s <(printf '{"version":3,"file":"main.js","sources":["%s"],"sourcesContent":["fifth"],"names":[],"mappings":""}\n' "${tree_input}") \
    "${tree_dir}/assets/main.js.map" || fail "Stale tree source-map bytes"
  cmp -s <(printf '{"input":"fifth","worker":"%s","guarded":true}\n' "${tree_instance}") \
    "${tree_dir}/reports/metrics.json" || fail "Stale tree metrics bytes"
  [[ ! -e "${tree_dir}/stale.txt" && ! -L "${tree_dir}/stale.txt" ]] \
    || fail "Tree publication retained a file from the previous build"
  [[ -z "$(find "${tree_dir}" -type l -print)" ]] || fail "Tree published a symlink"
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"

  if bazel build "${args[@]}" --experimental_darwin_sandbox_clone_private_workers \
    //clone:tree_symlink >"${TEST_log}" 2>&1; then
    fail "Direct-output worker published a tree containing a symlink"
  fi
  assert_contains 'Unsafe clone-private direct file' "${TEST_log}"
  local rejected_tree=bazel-bin/clone/tree_symlink.bundle
  if [[ -e "${rejected_tree}" || -L "${rejected_tree}" ]]; then
    [[ -d "${rejected_tree}" && ! -L "${rejected_tree}" \
        && -z "$(find "${rejected_tree}" -mindepth 1 -print -quit)" ]] \
      || fail "Rejected tree worker published a partial directory"
  fi
  assert_equals host-secret "$(cat "${TEST_TMPDIR}/clone-private-secret")"
}

run_suite "Marked Darwin clone-private worker action route"
