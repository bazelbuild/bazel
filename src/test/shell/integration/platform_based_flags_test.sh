#!/usr/bin/env bash
#
# Copyright 2024 The Bazel Authors. All rights reserved.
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
# An end-to-end test for Bazel's Platform-based Flags API.

# --- begin runfiles.bash initialization ---
set -euo pipefail
if [[ ! -d "${RUNFILES_DIR:-/dev/null}" && ! -f "${RUNFILES_MANIFEST_FILE:-/dev/null}" ]]; then
  if [[ -f "$0.runfiles_manifest" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles_manifest"
  elif [[ -f "$0.runfiles/MANIFEST" ]]; then
    export RUNFILES_MANIFEST_FILE="$0.runfiles/MANIFEST"
  elif [[ -f "$0.runfiles/bazel_tools/tools/bash/runfiles/runfiles.bash" ]]; then
    export RUNFILES_DIR="$0.runfiles"
  fi
fi
if [[ -f "${RUNFILES_DIR:-/dev/null}/bazel_tools/tools/bash/runfiles/runfiles.bash" ]]; then
  source "${RUNFILES_DIR}/bazel_tools/tools/bash/runfiles/runfiles.bash"
elif [[ -f "${RUNFILES_MANIFEST_FILE:-/dev/null}" ]]; then
  source "$(grep -m1 "^bazel_tools/tools/bash/runfiles/runfiles.bash " \
            "$RUNFILES_MANIFEST_FILE" | cut -d ' ' -f 2-)"
else
  echo >&2 "ERROR: cannot find @bazel_tools//tools/bash/runfiles:runfiles.bash"
  exit 1
fi
# --- end runfiles.bash initialization ---

source "$(rlocation "io_bazel/src/test/shell/integration_test_setup.sh")" \
  || { echo "integration_test_setup.sh not found!" >&2; exit 1; }

function set_up() {
  # Clean the bazelrc since some tests modify it
  write_default_bazelrc
}

function write_flags() {
  local -r pkg="$1"

  # Create some flags for testing, and some rules to check the values.
  mkdir -p "${pkg}"
  cat > "${pkg}"/sample_flag.bzl <<EOF
BuildSettingInfo = provider(fields = ["value"])

def _sample_flag_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

sample_flag = rule(
    implementation = _sample_flag_impl,
    build_setting = config.string(flag = True),
)

def _show_sample_flag_impl(ctx):
    value = ctx.attr.flag[BuildSettingInfo].value
    print("%s: value = \"%s\""% (ctx.label, value))

show_sample_flag = rule(
    implementation = _show_sample_flag_impl,
    attrs = {
        "flag": attr.label(providers = [BuildSettingInfo]),
    },
)
EOF

  # Create a transition on platform.
  cat > "${pkg}"/transition.bzl <<EOF
def _platform_transition_impl(settings, attr):
    # Change the platform.
    new_platform = attr.platform
    result = {
        "//command_line_option:platforms": [new_platform],
    }

    # Possibly change the flag value, too.
    new_flag_value = attr.flag_value
    if new_flag_value:
        result["//pbf:flag"] = new_flag_value
    else:
        result["//pbf:flag"] = settings["//pbf:flag"]

    return result

_platform_transition = transition(
    implementation = _platform_transition_impl,
    inputs = [
        "//pbf:flag",
    ],
    outputs = [
        "//command_line_option:platforms",
        "//pbf:flag",
    ],
)

def _change_platform_impl(ctx):
    pass

change_platform = rule(
    implementation = _change_platform_impl,
    attrs = {
        "target": attr.label(cfg = _platform_transition),
        "flag_value": attr.string(),
        "platform": attr.label(providers = [platform_common.PlatformInfo]),
    },
)
EOF

  cat > "${pkg}"/BUILD <<EOF
load(":sample_flag.bzl", "sample_flag")

package(
    default_visibility = ["//visibility:public"],
)

exports_files([
    "sample_flag.bzl",
    "transition.bzl",
])

sample_flag(
    name = "flag",
    build_setting_default = "default_value_for_flag",
)
EOF
}

# No platform flags, just verifying the flags.
function test_sample_flag() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"default_value_for_flag\""

  bazel build --//pbf:flag=cli //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"cli\""
}

# Set the platform at the CLI, see changed flag value.
function test_platform_flag() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=platform",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//${pkg}:show: value = \"platform\""
}

# Set the platform and the flag at the CLI, see the platform value.
function test_platform_flag_and_override() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=platform",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --//pbf:flag=cli --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"platform\""
}

# Inherit the flags from a parent platform.
function test_inherit() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "parent",
    flags = [
        "--//pbf:flag=parent",
    ],
)

platform(
    name = "pbf_demo",
    parents = [":parent"],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"parent\""
}

# Inherit the flags from a parent platform but override.
function test_inherit_override() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  mkdir -p "$pkg/flag"
  cat > $pkg/flag/other_flag.bzl <<EOF
load('//pbf:sample_flag.bzl', BuildSettingInfo1 = 'BuildSettingInfo')
BuildSettingInfo2 = provider(fields = ["value"])

def _other_flag_impl(ctx):
    return BuildSettingInfo2(value = ctx.build_setting_value)

other_flag = rule(
    implementation = _other_flag_impl,
    build_setting = config.string(flag = True),
)

def _show_other_flag_impl(ctx):
    value1 = ctx.attr.flag1[BuildSettingInfo1].value
    value2 = ctx.attr.flag2[BuildSettingInfo2].value
    print("%s: value1 = \"%s\""% (ctx.label, value1))
    print("%s: value2 = \"%s\""% (ctx.label, value2))

show_other_flag = rule(
    implementation = _show_other_flag_impl,
    attrs = {
        "flag1": attr.label(providers = [BuildSettingInfo1]),
        "flag2": attr.label(providers = [BuildSettingInfo2]),
    },
)
EOF

  cat > $pkg/flag/BUILD <<EOF
load(":other_flag.bzl", "other_flag")

package(
    default_visibility = ["//visibility:public"],
)

other_flag(
    name = "other",
    build_setting_default = "default_value_for_flag2",
)
EOF

  cat > "$pkg/BUILD" <<EOF
load("//$pkg/flag:other_flag.bzl", "show_other_flag")

platform(
    name = "parent",
    flags = [
        "--//pbf:flag=parent",
        "--//${pkg}/flag:other=parent",
    ],
)

platform(
    name = "pbf_demo",
    parents = [":parent"],
    flags = [
        "--//pbf:flag=child",
    ],
)

show_other_flag(
    name = "show_other",
    flag1 = "//pbf:flag",
    flag2 = "//${pkg}/flag:other",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show_other &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show_other: value1 = \"child\""
  expect_log "//$pkg:show_other: value2 = \"parent\""
}

# Set the platform in an rcfile, see changed flag value.
function test_rcfile() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=platform",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  add_to_bazelrc "common --platforms=//$pkg:pbf_demo"

  bazel build //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"platform\""
}

# Set the platform in an rcfile, see changed flag value.
function test_rcfile_config() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=platform",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  add_to_bazelrc "common:pbf --platforms=//$pkg:pbf_demo"

  bazel build //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"default_value_for_flag\""

  bazel build --config=pbf //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"platform\""
}

# Change the platform in a transition, see changed flag value.
function test_transition() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")
load("//pbf:transition.bzl", "change_platform")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=via_transition",
    ],
)

change_platform(
    name = "with_transition",
    platform = ":pbf_demo",
    target = ":show",
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build //$pkg:with_transition &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"via_transition\""
}

# Change the platform and the flag in a transition, see direct value.
function test_transition_override() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")
load("//pbf:transition.bzl", "change_platform")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=via_transition",
    ],
)

change_platform(
    name = "with_transition",
    platform = ":pbf_demo",
    flag_value = "direct",
    target = ":show",
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build //$pkg:with_transition &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"via_transition\""
}

# Change the platform in a transition, mapping is not applied.
function test_transition_ignores_mapping() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")
load("//pbf:transition.bzl", "change_platform")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=via_transition",
    ],
)

change_platform(
    name = "with_transition",
    platform = ":pbf_demo",
    target = ":show",
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  cat > "$pkg/platform_mappings" << EOF
platforms:
    //$pkg:pbf_demo
      --//pbf:flag=from_mapping
EOF

  bazel build --platform_mappings="$pkg/platform_mappings" //$pkg:with_transition &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"via_transition\""
}

# Regression test for https://github.com/bazelbuild/bazel/issues/22995
function test_cache_invalidation() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=first",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"first\""

  # Now change the platform definition.
  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        "--//pbf:flag=second",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//$pkg:show: value = \"second\""
}

# Regression test for https://github.com/bazelbuild/bazel/issues/23147
function test_reset_starlark_flag_to_default() {
  local -r pkg="$FUNCNAME"
  write_flags "pbf"
  mkdir -p "$pkg"

  cat > "$pkg/BUILD" <<EOF
load("//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        # Reset the flag to the default value.
        "--//pbf:flag=default_value_for_flag",
    ],
)

show_sample_flag(
    name = "show",
    flag = "//pbf:flag",
)
EOF

  bazel build --//pbf:flag=cli --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"

  # Ensure the default value is seen.
  expect_not_log "//$pkg:show: value = \"platform\""
  expect_log "//$pkg:show: value = \"default_value_for_flag\""

  # Check that the now-default Starlark flag is not present in the
  # configuration.
  for config in $(bazel config | tail -n +2 | cut -d ' ' -f 1); do
    bazel config "${config}" &> $TEST_log
    expect_not_log "//pbf:flag:.*default_value_for_flag" "Found default value for //pbf:flag in config ${config}"
  done
}

function is_bazel() {
  [ $TEST_WORKSPACE == "_main" ]
}

# Regression test for https://github.com/bazelbuild/bazel/issues/23115
function test_module_label_flag() {
  # Only bazel supports modules.
  is_bazel || return 0

  local -r pkg="$FUNCNAME"
  mkdir -p "$pkg"

  # Create another module that defines a label flag.
  mkdir -p "$pkg/flags"
  cat > "$pkg/flags/MODULE.bazel" <<EOF
module(name = "flags")
EOF

  write_flags "${pkg}/flags/pbf"
  cat >>${pkg}/flags/rule.bzl <<EOF
load('//pbf:sample_flag.bzl', 'BuildSettingInfo')
def _impl(ctx):
    value = ctx.attr.value
    return BuildSettingInfo(value = value)

sample_value = rule(
    implementation = _impl,
    attrs = {
        "value": attr.string(),
    },
)
EOF
  cat >>${pkg}/flags/BUILD <<EOF
load(":rule.bzl", "sample_value")

package(default_visibility = ["//visibility:public"])

label_flag(
    name = "label_flag",
    build_setting_default = ":default",
)

sample_value(
    name = "default",
    value = "default",
)

sample_value(
    name = "alt",
    value = "alt",
)
EOF

  # Refer to the module from the base.
  cat > MODULE.bazel <<EOF
module(name = "main")

bazel_dep(name = "flags")

local_path_override(
    module_name = "flags",
    path = "${pkg}/flags",
)
EOF

  cat >> $pkg/BUILD <<EOF
load("@flags//pbf:sample_flag.bzl", "show_sample_flag")

platform(
    name = "pbf_demo",
    flags = [
        # Test setting the value to a label in the module.
        "--@flags//:label_flag=@flags//:alt",
    ],
)

show_sample_flag(
    name = "show",
    flag = "@flags//:label_flag",
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//${pkg}:show: value = \"alt\""
}

function write_platform_flags_support_rules() {
  local -r pkg="$1"
  mkdir -p "$pkg"
  mkdir -p "${pkg}_flags"

  touch ${pkg}_flags/BUILD
  cat > "${pkg}_flags"/flag_defs.bzl <<EOF
BuildSettingInfo = provider(fields = ["value"])
simple_flag = rule(
    implementation = lambda ctx: BuildSettingInfo(value = ctx.build_setting_value),
    build_setting = config.string(flag = True),
    attrs = {
        "scope": attr.string(default = "target"),
    },
)
EOF

  cat > "$pkg/rule_defs.bzl" <<EOF
def _simple_rule_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".out")
    ctx.actions.write(out, "content")
    return [DefaultInfo(files = depset([out]))]

simple_rule = rule(
    implementation = _simple_rule_impl,
    attrs = {
        "tool": attr.label(cfg = "exec"),
    },
)
EOF

  cat > "$pkg/BUILD" <<EOF
load("//${pkg}_flags:flag_defs.bzl", "simple_flag")
load("//${pkg}:rule_defs.bzl", "simple_rule")

simple_flag(
    name = "my_flag",
    build_setting_default = "default_value",
    # This must be set to ensure thet platform-set value continues to the
    # exec config.
    scope = "universal",
)
platform(
    name = "platform_with_flag",
    flags = [
        "--//${pkg}:my_flag=platform_set_value",
    ],
)
simple_rule(name = "my_tool")
simple_rule(
    name = "my_target",
    tool = ":my_tool",
)
EOF
}

function test_platform_flags_included_in_baseline_configuration() {
  local -r pkg="$FUNCNAME"
  write_platform_flags_support_rules "$pkg"

  bazel cquery "deps(//$pkg:my_target)" --platforms="//$pkg:platform_with_flag" \
    --output=files &> $TEST_log || fail "bazel failed"

  local cpu_pattern="[a-zA-Z0-9_]\+"
  expect_log "${PRODUCT_NAME}-out/${cpu_pattern}-fastbuild/bin/${pkg}/my_target.out"
  expect_log "${PRODUCT_NAME}-out/${cpu_pattern}-opt-exec/bin/${pkg}/my_tool.out"
  expect_not_log "-ST-"
}

function test_platform_flags_included_in_baseline_configuration_with_alias_platform() {
  local -r pkg="$FUNCNAME"
  write_platform_flags_support_rules "$pkg"
  cat >> "$pkg/BUILD" <<EOF
alias(
  name = "alias_platform",
  actual = ":platform_with_flag",
)
EOF

  bazel cquery "deps(//$pkg:my_target)" --platforms="//$pkg:alias_platform" \
    --output=files &> $TEST_log || fail "bazel failed"

  local cpu_pattern="[a-zA-Z0-9_]\+"
  expect_log "${PRODUCT_NAME}-out/${cpu_pattern}-fastbuild/bin/${pkg}/my_target.out"
  expect_log "${PRODUCT_NAME}-out/${cpu_pattern}-opt-exec/bin/${pkg}/my_tool.out"
  expect_not_log "-ST-"
}

function test_platform_flags_included_in_baseline_configuration_configurable_alias() {
  local -r pkg="$FUNCNAME"
  write_platform_flags_support_rules "$pkg"
  cat >> "$pkg/BUILD" <<EOF
config_setting(
  name = "optimized",
  values = {"compilation_mode": "opt"},
)
alias(
  name = "alias_platform",
  actual = select({
    ":optimized": ":platform_with_flag",
    "//conditions:default": ":platform_with_flag",
  }),
)
EOF

  bazel build --nobuild //$pkg:my_target --platforms="//$pkg:alias_platform" \
    &> $TEST_log && fail "bazel passed unexpectedly"

  expect_log "Target //${pkg}:alias_platform was referenced as a platform, but does not provide PlatformInfo"
  expect_not_log "crashed"
}

function test_platform_flags_included_in_baseline_configuration_bad_target_platform() {
  local -r pkg="$FUNCNAME"
  write_platform_flags_support_rules "$pkg"

  bazel build --nobuild //$pkg:my_target --platforms="//$pkg:my_flag" \
    &> $TEST_log && fail "bazel passed unexepectedly"

  expect_log "Target //${pkg}:my_flag was referenced as a platform, but does not provide PlatformInfo"
}

function test_platform_flags_included_in_baseline_configuration_bad_target_platform_package() {
  local -r pkg="$FUNCNAME"
  write_platform_flags_support_rules "$pkg"

  bazel build --nobuild //$pkg:my_target --platforms="//not_a_platform:foo" \
    &> $TEST_log && fail "bazel passed unexepectedly"

  expect_log "no such package 'not_a_platform'"
}

# Regression test for https://github.com/bazelbuild/bazel/issues/33056
function test_run_under_does_not_split_output_directory() {
  local -r pkg="$FUNCNAME"
  mkdir -p "$pkg"

  cat > "$pkg/runner.sh" <<'EOF'
#!/bin/sh
exec "$@"
EOF
  chmod +x "$pkg/runner.sh"

  cat > "$pkg/BUILD" <<EOF
platform(
    name = "pbf_demo",
    flags = ["--run_under=//$pkg:runner.sh"],
)

genrule(
    name = "gen",
    outs = ["gen.txt"],
    cmd = "echo generated > \$@",
    local = True,
)

genrule(
    name = "use",
    testonly = True,
    srcs = [":gen"],
    outs = ["use.txt"],
    cmd = "echo \"\$(GENDIR) \$(location :gen)\" > \$@",
    local = True,
)
EOF

  bazel build --platforms="//$pkg:pbf_demo" "//$pkg:use" &> $TEST_log || fail "bazel failed"
  local -r genfiles="$(bazel info --platforms="//$pkg:pbf_demo" "${PRODUCT_NAME}-genfiles" 2> /dev/null)"
  read -r gendir gen < "$genfiles/$pkg/use.txt"
  assert_equals "$gendir/$pkg/gen.txt" "$gen"
}

function write_non_flag_setting() {
  local -r pkg="$1"
  mkdir -p "${pkg}"
  cat > "${pkg}/setting.bzl" <<EOF
BuildSettingInfo = provider(fields = ["value"])

def _non_flag_setting_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

non_flag_setting = rule(
    implementation = _non_flag_setting_impl,
    build_setting = config.string(flag = False),
)

def _show_setting_impl(ctx):
    value = ctx.attr.setting[BuildSettingInfo].value
    print("%s: value = \\"%s\\"" % (ctx.label, value))

show_setting = rule(
    implementation = _show_setting_impl,
    attrs = {
        "setting": attr.label(providers = [BuildSettingInfo]),
    },
)
EOF
}

function test_platform_sets_non_flag_setting_with_visibility() {
  local -r pkg="$FUNCNAME"
  local -r setting_pkg="${pkg}_setting"
  write_non_flag_setting "$setting_pkg"

  cat > "${setting_pkg}/BUILD" <<EOF
load(":setting.bzl", "non_flag_setting")

non_flag_setting(
    name = "my_setting",
    build_setting_default = "default_val",
    visibility = ["//${pkg}:__pkg__"],
)
EOF

  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
load("//${setting_pkg}:setting.bzl", "show_setting")

platform(
    name = "my_platform",
    flags = [
        "--//${setting_pkg}:my_setting=platform_val",
    ],
)

show_setting(
    name = "show",
    setting = "//${setting_pkg}:my_setting",
)
EOF

  bazel build --platforms="//$pkg:my_platform" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//${pkg}:show: value = \"platform_val\""
}

function test_platform_sets_non_flag_setting_fails_without_visibility() {
  local -r pkg="$FUNCNAME"
  local -r setting_pkg="${pkg}_setting"
  write_non_flag_setting "$setting_pkg"

  cat > "${setting_pkg}/BUILD" <<EOF
load(":setting.bzl", "non_flag_setting")

non_flag_setting(
    name = "my_setting",
    build_setting_default = "default_val",
    visibility = ["//visibility:private"],
)
EOF

  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
load("//${setting_pkg}:setting.bzl", "show_setting")

platform(
    name = "my_platform",
    flags = [
        "--//${setting_pkg}:my_setting=platform_val",
    ],
)

show_setting(
    name = "show",
    setting = "//${setting_pkg}:my_setting",
)
EOF

  bazel build --platforms="//$pkg:my_platform" //$pkg:show &> $TEST_log && fail "bazel unexpectedly passed"
  expect_log "Build setting '//${setting_pkg}:my_setting' cannot be set by platform in package '${pkg}': target is not visible from this package"
}

function test_cli_sets_non_flag_setting_fails() {
  local -r pkg="$FUNCNAME"
  local -r setting_pkg="${pkg}_setting"
  write_non_flag_setting "$setting_pkg"

  cat > "${setting_pkg}/BUILD" <<EOF
load(":setting.bzl", "non_flag_setting")

non_flag_setting(
    name = "my_setting",
    build_setting_default = "default_val",
    visibility = ["//visibility:public"],
)
EOF

  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
load("//${setting_pkg}:setting.bzl", "show_setting")

show_setting(
    name = "show",
    setting = "//${setting_pkg}:my_setting",
)
EOF

  bazel build --//${setting_pkg}:my_setting=cli_val //$pkg:show &> $TEST_log && fail "bazel unexpectedly passed"
  expect_log "Unrecognized option: //${setting_pkg}:my_setting=cli_val"
}

function test_platform_sets_flag_setting_ignores_private_visibility() {
  local -r pkg="$FUNCNAME"
  local -r setting_pkg="${pkg}_setting"
  mkdir -p "$setting_pkg"
  cat > "${setting_pkg}/flag.bzl" <<EOF
BuildSettingInfo = provider(fields = ["value"])

def _flag_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

my_flag = rule(
    implementation = _flag_impl,
    build_setting = config.string(flag = True),
)

def _show_flag_impl(ctx):
    value = ctx.attr.flag[BuildSettingInfo].value
    print("%s: value = \\"%s\\"" % (ctx.label, value))

show_flag = rule(
    implementation = _show_flag_impl,
    attrs = {
        "flag": attr.label(providers = [BuildSettingInfo]),
    },
)
EOF

  cat > "${setting_pkg}/BUILD" <<EOF
load(":flag.bzl", "my_flag", "show_flag")

my_flag(
    name = "private_flag",
    build_setting_default = "default_val",
    visibility = ["//visibility:private"],
)

show_flag(
    name = "show",
    flag = ":private_flag",
)
EOF

  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
platform(
    name = "my_platform",
    flags = [
        "--//${setting_pkg}:private_flag=platform_val",
    ],
)
EOF

  bazel build --platforms="//$pkg:my_platform" //${setting_pkg}:show &> $TEST_log || fail "bazel failed"
  expect_log "//${setting_pkg}:show: value = \"platform_val\""
}

function test_platform_sets_non_flag_setting_with_package_group() {
  local -r pkg="$FUNCNAME"
  local -r setting_pkg="${pkg}_setting"
  write_non_flag_setting "$setting_pkg"

  cat > "${setting_pkg}/BUILD" <<EOF
load(":setting.bzl", "non_flag_setting")

package_group(
    name = "allowed_consumers",
    packages = ["//${pkg}"],
)

non_flag_setting(
    name = "my_setting",
    build_setting_default = "default_val",
    visibility = [":allowed_consumers"],
)
EOF

  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
load("//${setting_pkg}:setting.bzl", "show_setting")

platform(
    name = "my_platform",
    flags = [
        "--//${setting_pkg}:my_setting=platform_val",
    ],
)

show_setting(
    name = "show",
    setting = "//${setting_pkg}:my_setting",
)
EOF

  bazel build --platforms="//$pkg:my_platform" //$pkg:show &> $TEST_log || fail "bazel failed"
  expect_log "//${pkg}:show: value = \"platform_val\""
}

function test_platform_flag_disabled_exits_with_options_parse_failure() {
  local -r pkg="$FUNCNAME"
  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<EOF
platform(
    name = "pbf_demo",
    flags = [
        "--compilation_mode=opt",
    ],
)

filegroup(name = "target")
EOF

  local server_pid
  server_pid="$(bazel info server_pid)" || fail "could not get server PID"

  local exit_code=0
  bazel build --nobuild \
    --incompatible_disable_transitions_on=compilation_mode \
    --platforms="//${pkg}:pbf_demo" \
    "//${pkg}:target" &> "$TEST_log" || exit_code=$?

  assert_equals 2 "$exit_code"
  expect_log "Cannot set --compilation_mode in a platform or platform mapping."
  expect_not_log "IllegalStateException"

  local new_server_pid
  new_server_pid="$(bazel info server_pid)" || fail "could not get server PID after failed build"
  assert_equals "$server_pid" "$new_server_pid"
}

run_suite "Tests for platform based flags"
