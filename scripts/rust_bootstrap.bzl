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

load("@com_google_protobuf//upb/bazel:upb_c_proto_library.bzl", "UpbWrappedCcInfo")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_cc//cc/common:cc_shared_library_hint_info.bzl", "CcSharedLibraryHintInfo")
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

_CC_SOURCE_EXTS = ("c",)
_CC_HEADER_EXTS = ("h", "hh", "hpp", "hxx", "inc")

_CcBootstrapInfo = provider(
    doc = "Transitive C sources, headers, includes, and defines collected for Stage 1 bootstrap.",
    fields = {
        "defines": "depset[str]: Transitive preprocessor defines.",
        "hdrs": "depset[File]: Transitive C headers and textual headers.",
        "includes": "depset[str]: Transitive normalized C include directories.",
        "srcs": "depset[File]: Transitive C source files.",
        "unsupported": "depset[str]: Unsupported C dep inputs encountered in transitive C deps.",
    },
)

_EMPTY_CC_INFO = _CcBootstrapInfo(
    srcs = depset(),
    hdrs = depset(),
    includes = depset(),
    defines = depset(),
    unsupported = depset(),
)

_RustBootstrapInfo = provider(
    doc = "Transitive Rust crates and C dependencies collected for Stage 1 bootstrap.",
    fields = {
        "cc": "_CcBootstrapInfo: Transitive C inputs required by collected Rust crates.",
        "crate": "Optional[struct]: Canonical descriptor for this crate target (local or external leaf).",
        "crates": "depset[struct]: Postorder transitive workspace crate descriptors.",
        "export_name": "str: Crate name exposed by this target to direct dependents.",
        "group_crates": "list[tuple[str, struct]]: Expanded (export_name, crate) entries for CrateGroupInfo targets.",
        "known_crates": "depset[struct]: All visited local and external crate descriptors.",
        "umbrella_crates": "depset[struct]: Target workspace crates linked into the Stage 1 cdylib.",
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

def _resolved_crate_version(crate_info, version = ""):
    if version not in ("", "0.0.0"):
        return version
    return crate_info.rustc_env.get("CARGO_PKG_VERSION", "")

def _is_crates_io_crate(crate_info, version = ""):
    return bool(crate_info.owner.repo_name) and _resolved_crate_version(crate_info, version) not in ("", "0.0.0")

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

def _rs_stage_rel_path(f):
    if f.short_path.startswith("../"):
        return "srcs/ext/" + f.short_path[len("../"):]
    return "srcs/gen/" + f.short_path

def _as_list(items):
    return items.to_list() if type(items) == "depset" else list(items)

def _stage_crate_sources(crate_info):
    all_files = []
    seen = {}
    for f in [crate_info.root] + _as_list(crate_info.srcs):
        if f.path not in seen:
            seen[f.path] = True
            all_files.append(f)
    if all([f.is_source and f.short_path.startswith("src/rust/") for f in all_files]):
        return (crate_info.root.short_path, ())
    return (
        _rs_stage_rel_path(crate_info.root),
        tuple([(_rs_stage_rel_path(f), f) for f in sorted(all_files, key = _rs_stage_rel_path)]),
    )

def _cc_stage_rel_path(f):
    if f.short_path.startswith("../"):
        return "external/" + f.short_path[len("../"):]
    return f.short_path

def _normalize_cc_include(ctx, inc):
    for root in (ctx.bin_dir.path, ctx.genfiles_dir.path):
        if inc == root:
            return ""
        if inc.startswith(root + "/"):
            inc = inc[len(root) + 1:]
            break
    inc = inc.rstrip("/")
    if inc == ".":
        return ""
    if inc.startswith("./"):
        inc = inc[2:]
    elif inc.startswith("../"):
        inc = "external/" + inc[len("../"):]
    return inc

def _parse_rustc_cfgs(flags, owner):
    cfgs = []
    i = 0
    for _ in range(len(flags)):
        if i >= len(flags):
            break
        flag = flags[i]
        if flag.startswith("--cfg="):
            cfgs.append(flag[len("--cfg="):])
            i += 1
        elif flag == "--cfg" and i + 1 < len(flags):
            cfgs.append(flags[i + 1])
            i += 2
        else:
            fail("Stage 1 Rust bootstrap does not support rustc_flags flag {} on {}".format(
                flag,
                owner,
            ))
    return tuple(cfgs)

def _build_alias_map(aliases_dict):
    alias_map = {}
    for aliased_target, alias_name in aliases_dict.items():
        if hasattr(aliased_target, "label"):
            alias_map[str(aliased_target.label)] = alias_name
        if type(aliased_target) == "Target" and CrateInfo in aliased_target:
            alias_map[str(aliased_target[CrateInfo].owner)] = alias_name
    return alias_map

def _make_ext_crate_from_info(crate_info, version = "", features = ()):
    resolved_version = _resolved_crate_version(crate_info, version)
    return struct(
        is_external = True,
        owner = crate_info.owner,
        pkg_name = _external_pkg_name(crate_info, resolved_version),
        version = resolved_version,
        is_proc_macro = crate_info.type == "proc-macro",
        features = tuple(features),
    )

def _append_crate_dep(ext_name, dc, owner, seen_deps, local_deps, ext_deps):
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
                owner,
            ))
        return
    seen_deps[ext_name] = dep_spec
    if dc.is_external:
        ext_deps.append((ext_name, dc.pkg_name, dc.version, dc.features))
    else:
        local_deps.append((ext_name, dc.key, dc.features))

def _iter_dep_variant_crate_infos(dvi):
    cis = []
    if dvi.crate_info:
        cis.append(dvi.crate_info)
    crate_group_info = getattr(dvi, "crate_group_info", None)
    if crate_group_info:
        for group_dvi in _as_list(crate_group_info.dep_variant_infos):
            if group_dvi.crate_info:
                cis.append(group_dvi.crate_info)
    return cis

def _get_known_by_owner(known_state):
    if known_state["by_owner"] == None:
        known_by_owner = {}
        for kc in depset(transitive = known_state["deps"], order = "postorder").to_list():
            kc_owner = str(kc.owner)
            if kc_owner not in known_by_owner:
                known_by_owner[kc_owner] = kc
        known_state["by_owner"] = known_by_owner
    return known_state["by_owner"]

def _collect_direct_crate_info_deps(
        crate_info,
        alias_map,
        covered_owners,
        known_state,
        seen_aspect_keys,
        next_frontier,
        seen_deps,
        local_deps,
        ext_deps):
    for dep_list in (_as_list(crate_info.deps), _as_list(crate_info.proc_macro_deps)):
        for dvi in dep_list:
            for dep_ci in _iter_dep_variant_crate_infos(dvi):
                dep_owner = str(dep_ci.owner)
                if dep_owner in covered_owners:
                    continue
                covered_owners[dep_owner] = True
                ext_name = alias_map.get(dep_owner, dep_ci.name)
                known = _get_known_by_owner(known_state).get(dep_owner)
                if known:
                    dc = known
                elif _is_crates_io_crate(dep_ci):
                    fail("Stage 1 Rust bootstrap cannot determine crate features for aspect-attached external crate {} (version {}, required by {})".format(
                        dep_owner,
                        _resolved_crate_version(dep_ci),
                        crate_info.owner,
                    ))
                else:
                    if dep_owner not in seen_aspect_keys:
                        seen_aspect_keys[dep_owner] = True
                        next_frontier.append(dep_ci)
                    dc = struct(
                        is_external = False,
                        key = dep_owner,
                        features = (),
                    )
                _append_crate_dep(ext_name, dc, crate_info.owner, seen_deps, local_deps, ext_deps)

def _collect_aspect_crate_deps(
        crate_info,
        alias_map,
        covered_owners,
        known_state,
        seen_deps,
        local_deps,
        ext_deps):
    seen_aspect_keys = {str(crate_info.owner): True}
    frontier = []
    _collect_direct_crate_info_deps(
        crate_info,
        alias_map,
        covered_owners,
        known_state,
        seen_aspect_keys,
        frontier,
        seen_deps,
        local_deps,
        ext_deps,
    )

    extra_crates = []
    for _ in range(1000):
        if not frontier:
            break
        next_frontier = []
        for sub_ci in frontier:
            sub_local_deps = []
            sub_ext_deps = []
            sub_seen_deps = {}
            sub_covered_owners = {}
            _collect_direct_crate_info_deps(
                sub_ci,
                _build_alias_map(sub_ci.aliases),
                sub_covered_owners,
                known_state,
                seen_aspect_keys,
                next_frontier,
                sub_seen_deps,
                sub_local_deps,
                sub_ext_deps,
            )
            root_path, staged_srcs = _stage_crate_sources(sub_ci)
            extra_crates.append(struct(
                is_external = False,
                key = str(sub_ci.owner),
                owner = sub_ci.owner,
                lib_name = sub_ci.owner.name.replace("-", "_"),
                edition = sub_ci.edition,
                root_path = root_path,
                staged_srcs = staged_srcs,
                is_proc_macro = sub_ci.type == "proc-macro",
                features = (),
                # Aspect-attached crates have no rule-declared `rustc_env`, and
                # `CrateInfo.rustc_env` includes rules_rust-synthesized
                # `CARGO_*` placeholders and C++ linker env (e.g. `LIB` or
                # `LLVM_*` for proc-macros) that must not leak into bootstrap.
                env = (),
                cfgs = (),
                has_cc_deps = False,
                local_deps = tuple(sub_local_deps),
                ext_deps = tuple(sub_ext_deps),
            ))
        frontier = next_frontier
    if frontier:
        fail("Stage 1 Rust bootstrap exceeded maximum aspect crate depth on {}".format(
            crate_info.owner,
        ))
    return extra_crates[::-1]

def _collect_cc_context_includes(ctx, cc_ctx):
    includes = []
    for attr_name in ("includes", "quote_includes", "system_includes", "external_includes"):
        if not hasattr(cc_ctx, attr_name):
            continue
        for inc in getattr(cc_ctx, attr_name).to_list():
            includes.append(_normalize_cc_include(ctx, inc))
    return includes

def _merge_cc_infos(
        cc_infos,
        direct_srcs = [],
        direct_hdrs = [],
        direct_includes = [],
        direct_defines = [],
        direct_unsupported = [],
        extra_hdr_depsets = [],
        extra_define_depsets = []):
    return _CcBootstrapInfo(
        srcs = depset(direct = direct_srcs, transitive = [d.srcs for d in cc_infos]),
        hdrs = depset(direct = direct_hdrs, transitive = extra_hdr_depsets + [d.hdrs for d in cc_infos]),
        includes = depset(direct = direct_includes, transitive = [d.includes for d in cc_infos]),
        defines = depset(direct = direct_defines, transitive = extra_define_depsets + [d.defines for d in cc_infos]),
        unsupported = depset(
            direct = direct_unsupported,
            transitive = [d.unsupported for d in cc_infos],
        ),
    )

def _collect_cc_info(target, ctx):
    direct_srcs = []
    direct_hdrs = []
    direct_includes = []
    direct_unsupported = []
    hdr_depsets = []
    define_depsets = []

    if CcInfo in target:
        cc_ctx = target[CcInfo].compilation_context
        direct_includes.extend(_collect_cc_context_includes(ctx, cc_ctx))
        hdr_depsets.append(cc_ctx.headers)
        define_depsets.append(cc_ctx.defines)

        for src_target in getattr(ctx.rule.attr, "srcs", []):
            for f in src_target.files.to_list():
                if not f.is_directory and f.extension in _CC_SOURCE_EXTS:
                    direct_srcs.append(f)
                elif not f.is_directory and f.extension in _CC_HEADER_EXTS:
                    direct_hdrs.append(f)
                else:
                    direct_unsupported.append("{} ({})".format(f.short_path, target.label))

        local_defines = getattr(ctx.rule.attr, "local_defines", [])
        if local_defines:
            direct_unsupported.append("local_defines={} ({})".format(local_defines, target.label))
        dep_attrs = ("deps", "implementation_deps")
    else:
        seen_outputs = {}
        for action in target.actions:
            for f in action.outputs.to_list():
                if f.path in seen_outputs:
                    continue
                seen_outputs[f.path] = True
                if f.is_directory:
                    if f.extension in _CC_SOURCE_EXTS or f.extension in _CC_HEADER_EXTS or f.basename.endswith(".upb_weak_minitables"):
                        direct_unsupported.append("{} ({})".format(f.short_path, target.label))
                    continue
                if f.extension in _CC_SOURCE_EXTS:
                    direct_srcs.append(f)
                elif f.extension in _CC_HEADER_EXTS:
                    direct_hdrs.append(f)

        if UpbWrappedCcInfo in target:
            cc_ctx = target[UpbWrappedCcInfo].cc_info.compilation_context
            direct_includes.extend(_collect_cc_context_includes(ctx, cc_ctx))
            hdr_depsets.append(cc_ctx.headers)
            define_depsets.append(cc_ctx.defines)
        dep_attrs = ("deps", "exports")

    cc_deps = [
        dep[_CcBootstrapInfo]
        for dep in _iter_attr_targets(ctx.rule.attr, dep_attrs)
        if _CcBootstrapInfo in dep
    ]
    if CcInfo in target and ctx.rule.kind in ("upb_c_proto_library", "upb_minitable_proto_library"):
        dep_srcs = depset(transitive = [d.srcs for d in cc_deps]).to_list()
        if not any([f.basename.endswith(".upb_minitable.c") for f in dep_srcs]):
            direct_unsupported.append("missing generated .upb_minitable.c ({})".format(target.label))

    return _merge_cc_infos(
        cc_deps,
        direct_srcs = direct_srcs,
        direct_hdrs = direct_hdrs,
        direct_includes = direct_includes,
        direct_unsupported = direct_unsupported,
        extra_hdr_depsets = hdr_depsets,
        extra_define_depsets = define_depsets,
    )

def _rust_bootstrap_aspect_impl(target, ctx):
    if BuildInfo in target:
        if target.label.repo_name:
            return []
        fail("Stage 1 Rust bootstrap does not support first-party cargo_build_script: {}".format(target.label))

    if CrateGroupInfo in target:
        group_crates = []
        crates = []
        umbrella_crates = []
        known_crates = []
        cc_infos = []
        for dep in getattr(ctx.rule.attr, "deps", []):
            if _RustBootstrapInfo not in dep:
                continue
            info = dep[_RustBootstrapInfo]
            crates.append(info.crates)
            umbrella_crates.append(info.umbrella_crates)
            known_crates.append(info.known_crates)
            cc_infos.append(info.cc)
            if info.crate:
                group_crates.append((info.export_name, info.crate))
            group_crates.extend(info.group_crates)
        return [_RustBootstrapInfo(
            crate = None,
            export_name = "",
            crates = depset(transitive = crates, order = "postorder"),
            umbrella_crates = depset(transitive = umbrella_crates, order = "postorder"),
            known_crates = depset(transitive = known_crates, order = "postorder"),
            group_crates = group_crates,
            cc = _merge_cc_infos(cc_infos),
        )]

    if CrateInfo in target:
        crate_info = target[CrateInfo]
    elif TestCrateInfo in target and target[TestCrateInfo].crate.type not in ("staticlib", "cdylib"):
        crate_info = target[TestCrateInfo].crate
    else:
        providers = []
        if TestCrateInfo not in target and (CcInfo in target or UpbWrappedCcInfo in target or CcSharedLibraryHintInfo in target):
            providers.append(_collect_cc_info(target, ctx))
        deps = [
            dep[_RustBootstrapInfo]
            for dep in _iter_attr_targets(
                ctx.rule.attr,
                ("deps", "implementation_deps", "runtime_deps", "resources", "src", "_proto_lang_toolchain", "runtime"),
            )
            if _RustBootstrapInfo in dep
        ]
        if deps:
            providers.append(_RustBootstrapInfo(
                crate = None,
                export_name = "",
                crates = depset(transitive = [d.crates for d in deps], order = "postorder"),
                umbrella_crates = depset(transitive = [d.umbrella_crates for d in deps], order = "postorder"),
                known_crates = depset(transitive = [d.known_crates for d in deps], order = "postorder"),
                group_crates = [],
                cc = _merge_cc_infos([d.cc for d in deps]),
            ))
        return providers

    version = getattr(ctx.rule.attr, "version", "")

    # Crates.io dependencies are resolved by Cargo from vendored .crate archives in
    # derived/repository_cache using their upstream Cargo.toml, so stop here.
    if _is_crates_io_crate(crate_info, version):
        leaf = _make_ext_crate_from_info(
            crate_info,
            version = version,
            features = getattr(ctx.rule.attr, "crate_features", []),
        )
        return [_RustBootstrapInfo(
            crate = leaf,
            export_name = crate_info.name,
            crates = depset(),
            umbrella_crates = depset(),
            known_crates = depset([leaf]),
            group_crates = [],
            cc = _EMPTY_CC_INFO,
        )]

    cfgs = _parse_rustc_cfgs(getattr(ctx.rule.attr, "rustc_flags", []), crate_info.owner)
    is_proc_macro = crate_info.type == "proc-macro"

    alias_map = _build_alias_map(crate_info.aliases)
    alias_map.update(_build_alias_map(getattr(ctx.rule.attr, "aliases", {})))

    local_deps = []
    ext_deps = []
    seen_deps = {}
    dep_crates = []
    dep_umbrella_crates = []
    dep_known_crates = []
    dep_cc_infos = []
    direct_cc_srcs = []
    covered_owners = {}

    # rules_rs's rule wrapper macros populate both `deps` (target cfg) and
    # `proc_macro_deps` (exec cfg) with `deps + proc_macro_deps` and split them
    # back apart by crate type in `filter_deps()`. Match that filtering so
    # regular crates are not collected a second time in the exec configuration.
    for attr_name in ("deps", "proc_macro_deps"):
        for dep in getattr(ctx.rule.attr, attr_name, []):
            if attr_name == "deps" and _CcBootstrapInfo in dep:
                cc_info = dep[_CcBootstrapInfo]
                unsupported = cc_info.unsupported.to_list()
                if unsupported:
                    fail("Stage 1 Rust bootstrap does not support C dep inputs on {}: {}".format(
                        crate_info.owner,
                        ", ".join(unsupported),
                    ))
                direct_cc_srcs.append(cc_info.srcs)
                dep_cc_infos.append(cc_info)
            if _RustBootstrapInfo not in dep:
                continue
            info = dep[_RustBootstrapInfo]
            dep_is_proc_macro = bool(info.crate and info.crate.is_proc_macro)
            if attr_name == "deps" and dep_is_proc_macro:
                continue
            if attr_name == "proc_macro_deps" and not dep_is_proc_macro:
                continue
            dep_crates.append(info.crates)
            dep_known_crates.append(info.known_crates)
            if not dep_is_proc_macro:
                dep_umbrella_crates.append(info.umbrella_crates)
                dep_cc_infos.append(info.cc)
            candidates = ([(info.export_name, info.crate)] if info.crate else []) + info.group_crates
            for dc_name, dc in candidates:
                covered_owners[str(dc.owner)] = True
                if dc == info.crate:
                    ext_name = alias_map.get(str(dep.label), alias_map.get(str(dc.owner), dc_name))
                else:
                    ext_name = dc_name
                _append_crate_dep(ext_name, dc, crate_info.owner, seen_deps, local_deps, ext_deps)

    # Forward runtime/toolchain dependencies (e.g. rust_proto_library's
    # _proto_lang_toolchain -> runtime) into known_crates and transitive graphs.
    toolchain_target = getattr(ctx.rule.attr, "_proto_lang_toolchain", None)
    if toolchain_target and _RustBootstrapInfo in toolchain_target:
        tc_info = toolchain_target[_RustBootstrapInfo]
        dep_crates.append(tc_info.crates)
        dep_known_crates.append(tc_info.known_crates)
        dep_umbrella_crates.append(tc_info.umbrella_crates)
        dep_cc_infos.append(tc_info.cc)

    # Inspect CrateInfo.{deps, proc_macro_deps} for aspect-attached dependencies
    # (such as rust_upb_proto_library's runtime, linkme, and imported proto
    # crates) that do not appear in rule attributes directly.
    known_state = {"by_owner": None, "deps": dep_known_crates}
    extra_crates = _collect_aspect_crate_deps(
        crate_info,
        alias_map,
        covered_owners,
        known_state,
        seen_deps,
        local_deps,
        ext_deps,
    )
    extra_umbrella_crates = [c for c in extra_crates if not c.is_proc_macro]

    merged_cc = _merge_cc_infos(dep_cc_infos)
    has_direct_cc_srcs = bool(depset(transitive = direct_cc_srcs).to_list())
    if is_proc_macro and (has_direct_cc_srcs or bool(merged_cc.srcs.to_list())):
        fail("Stage 1 Rust bootstrap does not support C dependencies on proc-macro crate: {}".format(
            crate_info.owner,
        ))

    root_path, staged_srcs = _stage_crate_sources(crate_info)
    lib_name = crate_info.owner.name.replace("-", "_") if crate_info.owner != target.label else crate_info.name
    crate = struct(
        is_external = False,
        key = str(crate_info.owner),
        owner = crate_info.owner,
        lib_name = lib_name,
        edition = crate_info.edition,
        root_path = root_path,
        staged_srcs = staged_srcs,
        is_proc_macro = is_proc_macro,
        features = tuple(getattr(ctx.rule.attr, "crate_features", [])),
        # Use only explicit rule-declared `rustc_env`, not `crate_info.rustc_env`.
        # rules_rust merges synthetic `CARGO_*` placeholders (`${pwd}`) and the
        # C++ toolchain's linker env (for linked crates such as proc-macros,
        # including `LIB=__hermetic_llvm_empty_lib__` from hermetic clang-cl on
        # Windows and `COMPILER_PATH`/`LLVM_*` on Linux) into
        # `CrateInfo.rustc_env`, which overrides `vcvarsall.bat`'s `LIB` during
        # Stage 1 Windows bootstrap and leaks host toolchain paths into distfile
        # workspaces.
        env = tuple(sorted(getattr(ctx.rule.attr, "rustc_env", {}).items())),
        cfgs = cfgs,
        has_cc_deps = has_direct_cc_srcs,
        local_deps = tuple(local_deps),
        ext_deps = tuple(ext_deps),
    )
    return [_RustBootstrapInfo(
        crate = crate,
        export_name = crate_info.name,
        crates = depset(direct = extra_crates + [crate], transitive = dep_crates, order = "postorder"),
        umbrella_crates = depset() if is_proc_macro else depset(
            direct = extra_umbrella_crates + [crate],
            transitive = dep_umbrella_crates,
            order = "postorder",
        ),
        known_crates = depset(direct = extra_crates + [crate], transitive = dep_known_crates, order = "postorder"),
        group_crates = [],
        cc = _EMPTY_CC_INFO if is_proc_macro else merged_cc,
    )]

_rust_bootstrap_aspect = aspect(
    implementation = _rust_bootstrap_aspect_impl,
    attr_aspects = [
        "deps",
        "exports",
        "implementation_deps",
        "runtime_deps",
        "resources",
        "src",
        "proc_macro_deps",
        "_proto_lang_toolchain",
        "runtime",
    ],
    # UpbMinitableCcInfo lives in @com_google_protobuf//upb/bazel:upb_minitable_proto_library.bzl,
    # which restricts load visibility to @com_google_protobuf, so attach via the public
    # CcSharedLibraryHintInfo that upb_minitable_proto_library_aspect also provides.
    required_aspect_providers = [
        [UpbWrappedCcInfo],
        [CcSharedLibraryHintInfo],
    ],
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
        "name = {}".format(_toml_str(crate.lib_name)),
        "path = {}".format(_toml_str("../../" + crate.root_path)),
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

def _symlink_file(ctx, path, target_file, outputs):
    out = ctx.actions.declare_directory(path) if target_file.is_directory else ctx.actions.declare_file(path)
    ctx.actions.symlink(output = out, target_file = target_file)
    outputs.append(out)

def _record_parent_dirs(rel_path, dir_set):
    parts = rel_path.split("/")
    prefix = ""
    for part in parts[:-1]:
        prefix = "{}/{}".format(prefix, part) if prefix else part
        dir_set[prefix] = True

def _stage_cc_inputs(ctx, os_name, cc, outputs):
    cc_srcs = cc.srcs.to_list()
    if not cc_srcs:
        return

    seen_files = {}
    staged_dirs = {"": True}
    staged_tree_dirs = []
    src_lines = []

    for f in sorted(cc_srcs, key = _cc_stage_rel_path):
        rel = _cc_stage_rel_path(f)
        if rel in seen_files:
            if seen_files[rel].path != f.path:
                fail("Conflicting staged C source in {} Stage 1 bootstrap: {}".format(os_name, rel))
            continue
        seen_files[rel] = f
        _record_parent_dirs(rel, staged_dirs)
        _symlink_file(ctx, "{}/cc/{}".format(os_name, rel), f, outputs)
        src_lines.append("cc/" + rel)

    for f in cc.hdrs.to_list():
        rel = _cc_stage_rel_path(f)
        if rel in seen_files:
            if seen_files[rel].path != f.path:
                fail("Conflicting staged C header in {} Stage 1 bootstrap: {}".format(os_name, rel))
            continue
        seen_files[rel] = f
        _record_parent_dirs(rel, staged_dirs)
        if f.is_directory:
            staged_dirs[rel] = True
            staged_tree_dirs.append(rel)
        _symlink_file(ctx, "{}/cc/{}".format(os_name, rel), f, outputs)

    include_lines = []
    seen_includes = {}
    for inc in cc.includes.to_list():
        if inc in seen_includes:
            continue
        if inc not in staged_dirs and not any([inc.startswith(d + "/") for d in staged_tree_dirs]):
            continue
        seen_includes[inc] = True
        include_lines.append("cc/" + inc if inc else "cc")

    define_lines = sorted({d: True for d in cc.defines.to_list()}.keys())

    _write_file(
        ctx,
        "{}/cc/srcs.txt".format(os_name),
        "\n".join(src_lines) + "\n",
        outputs,
    )
    _write_file(
        ctx,
        "{}/cc/includes.txt".format(os_name),
        "\n".join(include_lines) + ("\n" if include_lines else ""),
        outputs,
    )
    _write_file(
        ctx,
        "{}/cc/defines.txt".format(os_name),
        "\n".join(define_lines) + ("\n" if define_lines else ""),
        outputs,
    )

def _generate_os_workspace(ctx, os_name, crates, umbrella_crates, cc, outputs):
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

    seen_staged_srcs = {}
    for crate in unique_crates:
        cid = cid_by_key[crate.key]
        for stage_rel_path, src_file in crate.staged_srcs:
            if stage_rel_path in seen_staged_srcs:
                if seen_staged_srcs[stage_rel_path].path != src_file.path:
                    fail("Conflicting staged Rust source in {} Stage 1 bootstrap: {}".format(
                        os_name,
                        stage_rel_path,
                    ))
                continue
            seen_staged_srcs[stage_rel_path] = src_file
            _symlink_file(ctx, "{}/{}".format(os_name, stage_rel_path), src_file, outputs)

        has_build_rs = bool(crate.env or crate.cfgs or crate.has_cc_deps)
        if has_build_rs:
            bs_lines = ["fn main() {"]
            bs_lines.extend([
                '    println!("{{}}", {});'.format(_toml_str("cargo:rustc-env={}={}".format(k, v)))
                for k, v in crate.env
            ])
            bs_lines.extend([
                '    println!("{{}}", {});'.format(_toml_str("cargo:rustc-cfg={}".format(cfg)))
                for cfg in crate.cfgs
            ])
            if crate.has_cc_deps:
                bs_lines.extend([
                    '    if let Ok(dir) = std::env::var("BAZEL_BOOTSTRAP_CC_LIB_DIR") {',
                    '        println!("cargo:rustc-link-search=native={}", dir);',
                    '        println!("cargo:rustc-link-lib=static:-bundle=bootstrap_cc");',
                    "    }",
                ])
            bs_lines.append("}")
            _write_file(ctx, "{}/crates/{}/build.rs".format(os_name, cid), "\n".join(bs_lines) + "\n", outputs)
        _write_file(
            ctx,
            "{}/crates/{}/Cargo.toml".format(os_name, cid),
            _render_crate_toml(crate, cid, has_build_rs, cid_by_key),
            outputs,
        )

    _stage_cc_inputs(ctx, os_name, cc, outputs)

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
    for idx, lockfile in enumerate(ctx.files.cargo_lockfiles):
        _symlink_file(
            ctx,
            "lockfiles/{}_{}".format(idx, lockfile.basename),
            lockfile,
            outputs,
        )

    for os_name in sorted(_BOOTSTRAP_PLATFORMS.keys()):
        deps = [
            dep[_RustBootstrapInfo]
            for dep in ctx.split_attr.deps.get(os_name, [])
            if _RustBootstrapInfo in dep
        ]
        crates = depset(transitive = [d.crates for d in deps], order = "postorder").to_list()
        umbrella_crates = depset(transitive = [d.umbrella_crates for d in deps], order = "postorder").to_list()
        cc = _merge_cc_infos([d.cc for d in deps])
        _generate_os_workspace(
            ctx,
            os_name,
            crates,
            umbrella_crates,
            cc,
            outputs,
        )

    return [DefaultInfo(files = depset(outputs))]

_rust_bootstrap_workspaces = rule(
    implementation = _rust_bootstrap_workspaces_impl,
    attrs = {
        "cargo_lockfiles": attr.label_list(
            allow_files = [".lock"],
        ),
        "deps": attr.label_list(
            aspects = [_rust_bootstrap_aspect],
            cfg = _os_split_transition,
        ),
    },
)

def rust_bootstrap_bundle(name, deps, cargo_lockfiles = [], visibility = None):
    """Generates a tar archive of derived/rust_bootstrap/<os>/ Cargo workspaces."""
    workspaces_name = name + "_workspaces"
    _rust_bootstrap_workspaces(
        name = workspaces_name,
        cargo_lockfiles = cargo_lockfiles,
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
