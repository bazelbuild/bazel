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

"""Generates a Stage 1 offline Cargo workspace for bazel-distfile."""

load("@rules_pkg//pkg:tar.bzl", "pkg_tar")
load(
    "@rules_rust//rust:rust_common.bzl",
    "BuildInfo",
    "CrateGroupInfo",
    "CrateInfo",
    "TestCrateInfo",
)

_BOOTSTRAP_PLATFORMS = {
    "linux": Label("@llvm//platforms:linux_x86_64"),
    "darwin": Label("@llvm//platforms:macos_aarch64"),
    "windows": Label("//:windows_x86_64"),
}

_RustBootstrapInfo = provider(
    doc = "Transitive first-party Rust crates collected for Stage 1 bootstrap.",
    fields = {
        "crate": "Optional[struct]: Descriptor for this crate target (local or external leaf).",
        "crates": "depset[struct]: Postorder transitive first-party crate descriptors.",
        "umbrella_crates": "depset[struct]: Target first-party crates linked into the Stage 1 cdylib.",
        "group_crates": "list[struct]: Expanded crate descriptors for CrateGroupInfo targets.",
    },
)

def _toml_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'

def _external_pkg_name(crate_info, version):
    if "CARGO_PKG_NAME" in crate_info.rustc_env:
        return crate_info.rustc_env["CARGO_PKG_NAME"]
    repo = crate_info.owner.repo_name
    suffix = "-" + version if version else ""
    if "__" in repo and suffix and repo.endswith(suffix):
        return repo.rsplit("__", 1)[1][:-len(suffix)]
    return crate_info.owner.name

def _iter_attr_targets(rule_attr, attr_names):
    targets = []
    for name in attr_names:
        val = getattr(rule_attr, name, None)
        if val == None:
            continue
        if type(val) == "list":
            targets.extend(val)
        elif type(val) == "Target":
            targets.append(val)
    return targets

def _rust_bootstrap_aspect_impl(target, ctx):
    if BuildInfo in target:
        if target.label.repo_name:
            return []
        fail("Stage 1 Rust bootstrap does not support first-party cargo_build_script: {}".format(target.label))

    if CrateGroupInfo in target:
        group_crates = []
        crates = []
        umbrella_crates = []
        for dep in getattr(ctx.rule.attr, "deps", []):
            if _RustBootstrapInfo not in dep:
                continue
            info = dep[_RustBootstrapInfo]
            crates.append(info.crates)
            umbrella_crates.append(info.umbrella_crates)
            if info.crate:
                group_crates.append(info.crate)
            group_crates.extend(info.group_crates)
        return [_RustBootstrapInfo(
            crate = None,
            crates = depset(transitive = crates, order = "postorder"),
            umbrella_crates = depset(transitive = umbrella_crates, order = "postorder"),
            group_crates = group_crates,
        )]

    if CrateInfo in target:
        crate_info = target[CrateInfo]
    elif TestCrateInfo in target and target[TestCrateInfo].crate.type not in ("staticlib", "cdylib"):
        crate_info = target[TestCrateInfo].crate
    else:
        deps = [
            dep[_RustBootstrapInfo]
            for dep in _iter_attr_targets(ctx.rule.attr, ("deps", "runtime_deps", "resources", "src"))
            if _RustBootstrapInfo in dep
        ]
        if not deps:
            return []
        return [_RustBootstrapInfo(
            crate = None,
            crates = depset(transitive = [d.crates for d in deps], order = "postorder"),
            umbrella_crates = depset(transitive = [d.umbrella_crates for d in deps], order = "postorder"),
            group_crates = [],
        )]

    # Third-party crates are resolved by Cargo from vendored .crate archives in
    # derived/repository_cache using their upstream Cargo.toml, so stop here.
    if crate_info.owner.repo_name:
        version = getattr(ctx.rule.attr, "version", "")
        if version in ("", "0.0.0") and "CARGO_PKG_VERSION" in crate_info.rustc_env:
            version = crate_info.rustc_env["CARGO_PKG_VERSION"]
        return [_RustBootstrapInfo(
            crate = struct(
                is_external = True,
                owner = crate_info.owner,
                name = crate_info.name,
                pkg_name = _external_pkg_name(crate_info, version),
                version = version,
                is_proc_macro = crate_info.type == "proc-macro",
                features = tuple(getattr(ctx.rule.attr, "crate_features", [])),
            ),
            crates = depset(),
            umbrella_crates = depset(),
            group_crates = [],
        )]

    if not crate_info.root.is_source or not crate_info.root.short_path.startswith("src/rust/"):
        fail("Stage 1 Rust bootstrap requires checked-in first-party crates under src/rust/: {}".format(
            crate_info.root.short_path,
        ))
    for src in crate_info.srcs.to_list():
        if not src.is_source or not src.short_path.startswith("src/rust/"):
            fail("Stage 1 Rust bootstrap requires checked-in first-party sources under src/rust/: {}".format(
                src.short_path,
            ))
    if getattr(ctx.rule.attr, "rustc_flags", []):
        fail("Stage 1 Rust bootstrap does not support first-party rustc_flags: {}".format(
            crate_info.owner,
        ))

    is_proc_macro = crate_info.type == "proc-macro"
    alias_map = {}
    for aliased_target, alias_name in getattr(ctx.rule.attr, "aliases", {}).items():
        alias_map[aliased_target.label] = alias_name
        if CrateInfo in aliased_target:
            alias_map[aliased_target[CrateInfo].owner] = alias_name

    local_deps = []
    ext_deps = []
    seen_deps = {}
    dep_crates = []
    dep_umbrella_crates = []

    # rules_rs's rule wrapper macros populate both `deps` (target cfg) and
    # `proc_macro_deps` (exec cfg) with `deps + proc_macro_deps` and split them
    # back apart by crate type in `filter_deps()`. Match that filtering so
    # regular crates are not collected a second time in the exec configuration.
    for attr_name in ("deps", "proc_macro_deps"):
        for dep in getattr(ctx.rule.attr, attr_name, []):
            if _RustBootstrapInfo not in dep:
                continue
            info = dep[_RustBootstrapInfo]
            dep_is_proc_macro = bool(info.crate and info.crate.is_proc_macro)
            if attr_name == "deps" and dep_is_proc_macro:
                continue
            if attr_name == "proc_macro_deps" and not dep_is_proc_macro:
                continue
            dep_crates.append(info.crates)
            if not dep_is_proc_macro:
                dep_umbrella_crates.append(info.umbrella_crates)
            candidates = ([info.crate] if info.crate else []) + info.group_crates
            for dc in candidates:
                ext_name = alias_map.get(dep.label, alias_map.get(dc.owner, dc.name)) if dc == info.crate else dc.name
                dep_spec = (
                    dc.is_external,
                    dc.pkg_name if dc.is_external else dc.key,
                    dc.version if dc.is_external else "",
                    dc.features,
                )
                if ext_name in seen_deps:
                    if seen_deps[ext_name] != dep_spec:
                        fail("Conflicting dependency name '{}' in Stage 1 Rust bootstrap crate: {}".format(
                            ext_name,
                            crate_info.owner,
                        ))
                    continue
                seen_deps[ext_name] = dep_spec
                if dc.is_external:
                    ext_deps.append((ext_name, dc.pkg_name, dc.version, dc.features))
                else:
                    local_deps.append((ext_name, dc.key, dc.features))

    crate = struct(
        is_external = False,
        key = str(target.label),
        owner = crate_info.owner,
        name = crate_info.name,
        edition = crate_info.edition,
        root = crate_info.root.short_path,
        is_proc_macro = is_proc_macro,
        features = tuple(getattr(ctx.rule.attr, "crate_features", [])),
        env = tuple(sorted(getattr(ctx.rule.attr, "rustc_env", {}).items())),
        local_deps = tuple(local_deps),
        ext_deps = tuple(ext_deps),
    )
    return [_RustBootstrapInfo(
        crate = crate,
        crates = depset(direct = [crate], transitive = dep_crates, order = "postorder"),
        umbrella_crates = depset() if is_proc_macro else depset(
            direct = [crate],
            transitive = dep_umbrella_crates,
            order = "postorder",
        ),
        group_crates = [],
    )]

_rust_bootstrap_aspect = aspect(
    implementation = _rust_bootstrap_aspect_impl,
    attr_aspects = ["deps", "runtime_deps", "resources", "src", "proc_macro_deps"],
    apply_to_generating_rules = True,
)

def _os_split_transition_impl(settings, attr):
    _ = settings, attr
    return {
        os_name: {"//command_line_option:platforms": [platform_label]}
        for os_name, platform_label in _BOOTSTRAP_PLATFORMS.items()
    }

_os_split_transition = transition(
    implementation = _os_split_transition_impl,
    inputs = [],
    outputs = ["//command_line_option:platforms"],
)

def _format_dep(ext_name, pkg_name, features, path = None, version = None):
    parts = ["package = {}".format(_toml_str(pkg_name))]
    if path != None:
        parts.append("path = {}".format(_toml_str(path)))
    else:
        parts.append("version = {}".format(_toml_str("={}".format(version) if version else "*")))
    if "default" not in features:
        parts.append("default-features = false")
    non_default = [f for f in features if f != "default"]
    if non_default:
        parts.append("features = [{}]".format(", ".join([_toml_str(f) for f in non_default])))
    return "{} = {{ {} }}".format(_toml_str(ext_name), ", ".join(parts))

def _render_crate_toml(crate, cid, has_build_rs, cid_by_key):
    lines = [
        "# Auto-generated by Bazel (//src:bootstrap-rust). Do not edit.",
        "[package]",
        "name = {}".format(_toml_str(cid)),
        'version = "0.0.0"',
        "edition = {}".format(_toml_str(crate.edition)),
        'build = "build.rs"' if has_build_rs else "build = false",
        "",
        "[lib]",
        "name = {}".format(_toml_str(crate.name)),
        "path = {}".format(_toml_str("../../" + crate.root)),
    ]
    if crate.is_proc_macro:
        lines.append("proc-macro = true")

    if crate.features:
        lines.extend(["", "[features]"])
        for feat in sorted(crate.features):
            lines.append("{} = []".format(_toml_str(feat)))

    if crate.local_deps or crate.ext_deps:
        lines.extend(["", "[dependencies]"])
        for ext_name, dep_key, dep_features in crate.local_deps:
            dep_cid = cid_by_key[dep_key]
            lines.append(_format_dep(ext_name, dep_cid, dep_features, path = "../" + dep_cid))
        for ext_name, pkg_name, version, dep_features in crate.ext_deps:
            lines.append(_format_dep(ext_name, pkg_name, dep_features, version = version))

    return "\n".join(lines) + "\n"

def _write_file(ctx, path, content, outputs):
    out = ctx.actions.declare_file(path)
    ctx.actions.write(output = out, content = content)
    outputs.append(out)

def _generate_os_workspace(ctx, os_name, crates, umbrella_crates, outputs):
    if not umbrella_crates:
        _write_file(ctx, "{}/.empty".format(os_name), "", outputs)
        return

    unique_crates = []
    cid_by_key = {}
    seen_by_key = {}
    for crate in crates:
        if crate.key in seen_by_key:
            if seen_by_key[crate.key] != crate:
                fail("Conflicting crate in {} Stage 1 Rust bootstrap workspace: {}".format(
                    os_name,
                    crate.key,
                ))
            continue
        seen_by_key[crate.key] = crate
        cid_by_key[crate.key] = "c{}".format(len(unique_crates))
        unique_crates.append(crate)

    for crate in unique_crates:
        cid = cid_by_key[crate.key]
        has_build_rs = bool(crate.env)
        if has_build_rs:
            bs_lines = ["fn main() {"] + [
                '    println!("{{}}", {});'.format(_toml_str("cargo:rustc-env={}={}".format(k, v)))
                for k, v in crate.env
            ] + ["}"]
            _write_file(ctx, "{}/crates/{}/build.rs".format(os_name, cid), "\n".join(bs_lines) + "\n", outputs)
        _write_file(
            ctx,
            "{}/crates/{}/Cargo.toml".format(os_name, cid),
            _render_crate_toml(crate, cid, has_build_rs, cid_by_key),
            outputs,
        )

    umbrella_rs_lines = []
    umbrella_deps = []
    seen = {}
    for crate in umbrella_crates:
        if crate.key in seen:
            continue
        seen[crate.key] = True
        alias = "_crate_{}".format(len(umbrella_rs_lines))
        cid = cid_by_key[crate.key]
        umbrella_rs_lines.append("extern crate {} as _;".format(alias))
        umbrella_deps.append(_format_dep(alias, cid, crate.features, path = "crates/" + cid))

    _write_file(ctx, "{}/umbrella.rs".format(os_name), "\n".join(umbrella_rs_lines) + "\n", outputs)
    _write_file(
        ctx,
        "{}/Cargo.toml".format(os_name),
        "\n".join([
            "# Auto-generated by Bazel (//src:bootstrap-rust). Do not edit.",
            "[workspace]",
            'resolver = "2"',
            "",
            "[package]",
            'name = "rust_ffi_umbrella"',
            'version = "0.0.0"',
            'edition = "2024"',
            "",
            "[lib]",
            'name = "rust_ffi_umbrella"',
            'path = "umbrella.rs"',
            'crate-type = ["cdylib"]',
            "",
            "[profile.release]",
            "opt-level = 2",
            "",
            "[dependencies]",
        ] + umbrella_deps) + "\n",
        outputs,
    )

def _rust_bootstrap_workspaces_impl(ctx):
    outputs = []
    for os_name in sorted(_BOOTSTRAP_PLATFORMS.keys()):
        deps = [
            dep[_RustBootstrapInfo]
            for dep in ctx.split_attr.deps.get(os_name, [])
            if _RustBootstrapInfo in dep
        ]
        crates = depset(transitive = [d.crates for d in deps], order = "postorder").to_list()
        umbrella_crates = depset(transitive = [d.umbrella_crates for d in deps], order = "postorder").to_list()
        _generate_os_workspace(ctx, os_name, crates, umbrella_crates, outputs)

    return [DefaultInfo(files = depset(outputs))]

_rust_bootstrap_workspaces = rule(
    implementation = _rust_bootstrap_workspaces_impl,
    attrs = {
        "deps": attr.label_list(
            aspects = [_rust_bootstrap_aspect],
            cfg = _os_split_transition,
        ),
    },
)

def rust_bootstrap_bundle(name, deps, visibility = None):
    """Generates a tar archive of derived/rust_bootstrap/<os>/ Cargo workspaces."""
    workspaces_name = name + "_workspaces"
    _rust_bootstrap_workspaces(
        name = workspaces_name,
        deps = deps,
    )
    pkg_tar(
        name = name,
        srcs = [":" + workspaces_name],
        mode = "0644",
        package_dir = "derived/rust_bootstrap",
        strip_prefix = ".",
        visibility = visibility,
    )
