#!/usr/bin/env bash
#
# Copyright 2017 The Bazel Authors. All rights reserved.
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
# configured_query_test.sh: integration tests for bazel configured query.
# This tests the command line ui of configured query while
# ConfiguredTargetQueryTest tests its internal functionality.

# --- begin runfiles.bash initialization ---
# Copy-pasted from Bazel's Bash runfiles library (tools/bash/runfiles/runfiles.bash).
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

add_to_bazelrc "build --package_path=%workspace%"

#### TESTS #############################################################

function test_basic_query() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='maple', deps=[':japanese'])
sh_library(name='japanese')
EOF

  bazel cquery "deps(//$pkg:maple)" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:maple" output
  assert_contains "//$pkg:japanese" output
}

function test_basic_query_output_textproto() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='maple', deps=[':japanese'])
sh_library(name='japanese')
EOF

  bazel cquery --output=textproto "deps(//$pkg:maple)" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "name: \"//$pkg:maple\"" output
  assert_contains "name: \"//$pkg:japanese\"" output
}

function test_basic_query_output_labelkind() {
  add_rules_cc "MODULE.bazel"
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

sh_library(name='maple', data=[':japanese'])
cc_binary(name='japanese', srcs = ['japanese.cc'])
EOF

  bazel cquery --output=label_kind "deps(//$pkg:maple)" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "sh_library rule //$pkg:maple" output
  assert_contains "cc_binary rule //$pkg:japanese" output
  assert_contains "source file //$pkg:japanese.cc" output
}

function test_config_checksum_determinism() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name = 'lib')
EOF

  bazel cquery "$pkg:lib" > out1 2>"$TEST_log" || fail "Expected success"
  bazel shutdown >& "$TEST_log" || fail "Failed to shutdown"
  bazel cquery "$pkg:lib" > out2 2>"$TEST_log" || fail "Expected success"

  output1="$(cat out1)"
  output2="$(cat out2)"
  if [[ "$output1" != "$output2" ]]
  then
    fail "$(cat<<EOF
Nondeterminism in cquery:
${output1}
!=
${output2}
You may have added an option without a meaningful toString() implementation
EOF
)"
  fi
}

function test_respects_selects() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(
    name = "ash",
    deps = select({
        ":excelsior": [":foo"],
        ":americana": [":bar"],
    }),
)
sh_library(name = "foo")
sh_library(name = "bar")
config_setting(
    name = "excelsior",
    values = {"define": "species=excelsior"},
)
config_setting(
    name = "americana",
    values = {"define": "species=americana"},
)
EOF

  bazel cquery "deps(//$pkg:ash)" --define species=excelsior  > output \
    2>"$TEST_log" || fail "Excepted success"
  assert_contains "//$pkg:foo" output
  assert_not_contains "//$pkg:bar" output
}

function test_empty_results_printed() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='redwood', deps=[':sequoia',':sequoiadendron'])
sh_library(name='sequoia')
sh_library(name='sequoiadendron')
EOF

  bazel cquery "somepath(//$pkg:sequoia,//$pkg:sequoiadendron)" \
    > output 2>"$TEST_log" || fail "Expected success"

  expect_log "INFO: Empty query results"
  assert_not_contains "//$pkg:sequoiadendron" output
}

function test_universe_scope_specified() {
  local -r pkg=$FUNCNAME
  write_test_targets $pkg

  # The java_library rule has a host transition on its plugins attribute.
  bazel cquery //$pkg:target+//$pkg:host --universe_scope=//$pkg:main \
    > output 2>"$TEST_log" || fail "Excepted success"

  # Find the lines of output for //$pkg:plugin and //$pkg:dep.
  PKG_HOST=$(grep "//$pkg:host" output)
  PKG_TARGET=$(grep "//$pkg:target" output)
  # Trim to just configurations.
  HOST_CONFIG=${PKG_HOST/"//$pkg:host"}
  TARGET_CONFIG=${PKG_TARGET/"//$pkg:target"}
  # Ensure they are not equal.
  assert_not_equals $HOST_CONFIG $TARGET_CONFIG
}

function test_transitions_lite() {
  local -r pkg=$FUNCNAME
  write_test_targets $pkg

  bazel cquery "deps(//$pkg:main)" --transitions=lite \
    > output 2>"$TEST_log" || fail "Excepted success"

  assert_contains "//$pkg:main" output
  assert_contains "host_dep#//$pkg:host#(exec + (TestTrimmingTransition + ConfigFeatureFlagTaggedTrimmingTransition))" output
}


function test_transitions_full() {
  local -r pkg=$FUNCNAME
  write_test_targets $pkg

  bazel cquery "deps(//$pkg:main)" --transitions=full \
    > output 2>"$TEST_log" || fail "Excepted success"

  assert_contains "//$pkg:main" output
  assert_contains "host_dep#//$pkg:host#(exec + (TestTrimmingTransition + ConfigFeatureFlagTaggedTrimmingTransition))" output
}

function test_unicode_configured_rule_input() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch "$pkg/文.csv"
  cat > $pkg/BUILD <<'EOF'
filegroup(
    name = "data",
    srcs = ["文.csv"],
)
EOF

  bazel cquery "//$pkg:data" --output=textproto --transitions=lite \
    > output 2>"$TEST_log" || fail "Expected success"
  # textproto escapes each UTF-8 byte of 文 (e6 96 87); a double-encoded label has six.
  grep -qF "label: \"//$pkg:\\346\\226\\207.csv\"" output \
    || fail "Expected the UTF-8 label in configured_rule_input: $(grep -F csv output)"
}

function test_unicode_jsonproto() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch "$pkg/文.csv"
  cat > $pkg/BUILD <<'EOF'
filegroup(
    name = "data",
    srcs = ["文.csv"],
)
EOF

  bazel cquery "//$pkg:data" --output=jsonproto \
    > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "\"//$pkg:文.csv\"" output
}

function test_unicode_starlark_file() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
filegroup(name = "文")
EOF
  cat > "$pkg/输出.star" <<'EOF'
def format(target):
    return "标签: " + str(target.label)
EOF

  bazel cquery "//$pkg:文" --output=starlark --starlark:file="$pkg/输出.star" \
    > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "^标签: .*//$pkg:文$" output
}

function test_transitions_incompatible_target() {
  local -r pkg=$FUNCNAME

  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
constraint_setting(name = "incompatible_setting")
constraint_value(
    name = "incompatible",
    constraint_setting = ":incompatible_setting",
)
genrule(
    name = "gr",
    srcs = [":input"],
    cmd = "touch $@",
    outs = ["out"],
    target_compatible_with = [":incompatible"],
)
genrule(
    name = "input",
    cmd = "echo hi > $@",
    outs = ["in"],
)
EOF

    bazel cquery "deps(//$pkg:gr)" --transitions=lite \
      > output 2>"$TEST_log" || fail "Excepted success"

    assert_contains "//$pkg:gr" output
    assert_not_contains "//$pkg:input" output
    expect_log "WARNING: Skipping dependencies of incompatible target //$pkg:gr"
}

function write_test_targets() {
  mkdir -p $pkg
  cat > $pkg/rule.bzl <<'EOF'
def _my_rule_impl(ctx):
    pass
my_rule = rule(
    implementation = _my_rule_impl,
    attrs = {
      "src_dep": attr.label(allow_single_file = True),
      "target_dep": attr.label(cfg = 'target'),
      "host_dep": attr.label(cfg = 'exec'),
    },
)
EOF
  cat > $pkg/BUILD <<'EOF'
load(':rule.bzl', 'my_rule')
filegroup(name = "target")
filegroup(name = "host")
my_rule(
    name = "main",
    src_dep = "file.txt",
    target_dep = ":target",
    host_dep = ":host",
)
EOF
  touch $pkg/file.txt
}

# TODO(gregce): --show_config_fragments and RequiredConfigFragmentsProvider
# (the native Java code that powers --show_config_fragments) were originally
# conceived as two pieces of the same functionality. But the former is just
# a provider, which means it can be consumed by other logic. Consider moving
# these tests out of cquery and into proper Java integration tests.

function test_show_transitive_config_fragments() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  add_rules_cc MODULE.bazel
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")

cc_library(
    name = "cclib",
    srcs = ["mylib.cc"],
)

cc_library(
    name = "cclib_with_py_dep",
    srcs = ["mylib2.cc"],
    data = [":pylib"],
)

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:*" --show_config_fragments=transitive > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib .*PythonConfiguration" output

  assert_contains "//$pkg:cclib_with_py_dep .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib_with_py_dep .*(?<!Google)PythonConfiguration" output

  assert_not_contains "//$pkg:pylib .*CppConfiguration" output

  assert_not_contains "//$pkg:pylib .*(?<!Google)PythonConfiguration" output

  assert_contains "//$pkg:mylib.cc (null) \[\]" output
}

function test_show_transitive_config_fragments_select() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_library(
    name = "cclib",
    srcs = ["mylib.cc"],
    deps = [":cclib_with_select"]
)

config_setting(
    name = "shell_executable_condition",
    values = {"shell_executable": "foo"})

cc_library(
    name = "cclib_with_select",
    srcs = select({
        ":shell_executable_condition": ["version1.cc"],
        "//conditions:default": ["version2.cc"],
    })
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=transitive > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib .*CppConfiguration" output
  assert_contains "//$pkg:cclib .*ShellConfiguration\$Options" output

  assert_contains "//$pkg:shell_executable_condition .*ShellConfiguration\$Options" output

  assert_contains "//$pkg:cclib_with_select .*CppConfiguration" output
  assert_contains "//$pkg:cclib_with_select .*ShellConfiguration\$Options" output
}

function test_show_transitive_config_fragments_alias() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  add_rules_cc MODULE.bazel
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")

cc_library(
    name = "cclib_with_py_dep",
    srcs = ["mylib2.cc"],
    data = [":myalias"],
)

alias(
    name = "myalias",
    actual = ":pylib"
)

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=transitive > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib_with_py_dep .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib_with_py_dep .*(?<!Google)PythonConfiguration" output
}

function test_direct_alias_requirements() {
  # Aliases delegate many read calls to their actual targets. This test
  # ensures we don't skip requirements that the alias has but its actual
  # target doesn't.
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_library(
    name = "ccrule",
    srcs = ["ccrule.cc"],
)
config_setting(
    name = "cfg",
    define_values = {"abc": "1"},
)
alias(
    name = "al",
    actual = select({
        ":cfg": ":ccrule",
    }),
)
EOF

  bazel cquery "//$pkg:al" --show_config_fragments=direct --define=abc=1 \
    > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:al .*--define:abc" output
  # CppConfiguration is a transitive, not direct, requirement.
  assert_not_contains "//$pkg:al .*CppConfiguration" output
}

function test_show_transitive_config_fragments_host_deps() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  add_rules_cc MODULE.bazel
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")

cc_library(
    name = "cclib_with_py_dep",
    srcs = ["mylib2.cc"],
    data = [":g"],
)

genrule(
    name = "g",
    srcs = [],
    outs = ["g.out"],
    cmd = "echo Hello! > $@",
    tools = [":pylib"])

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:cclib_with_py_dep" --show_config_fragments=transitive > \
    output 2>"$TEST_log" || fail "Expected success"

  assert_not_contains "//$pkg:cclib_with_py_dep .*(?<!Google)PythonConfiguration" output
}

function test_show_transitive_config_fragments_through_output_file() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  add_rules_cc MODULE.bazel
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")

cc_library(
    name = "cclib_with_py_dep",
    srcs = ["mylib2.cc"],
    data = [":g.out"],    # Output file dependency declared here.
)

genrule(
    name = "g",
    srcs = [],
    outs = ["g.out"],
    cmd = "echo Hello! > $@",
    tools = [":pylib"])

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:cclib_with_py_dep" --show_config_fragments=transitive > \
    output 2>"$TEST_log" || fail "Expected success"

  assert_not_contains "//$pkg:cclib_with_py_dep .*(?<!Google)PythonConfiguration" output
}

function test_show_direct_config_fragments() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  add_rules_cc MODULE.bazel
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_python//python:py_library.bzl", "py_library")

cc_library(
    name = "cclib",
    srcs = ["mylib.cc"],
)

cc_library(
    name = "cclib_with_py_dep",
    srcs = ["mylib2.cc"],
    data = [":pylib"],
)

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib .*PythonConfiguration" output

  assert_contains "//$pkg:cclib_with_py_dep .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib_with_py_dep .*PythonConfiguration" output
}

function test_show_direct_config_fragments_select() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_library(
    name = "cclib",
    srcs = ["mylib.cc"],
    deps = [":cclib_with_select"]
)

config_setting(
    name = "shell_executable_condition",
    values = {
      "shell_executable": "foo"
    }
)

cc_library(
    name = "cclib_with_select",
    srcs = select({
        ":shell_executable_condition": ["version1.cc"],
        "//conditions:default": ["version2.cc"],
    })
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib .*CppConfiguration" output
  assert_not_contains "//$pkg:cclib .*ShellConfiguration\$Options" output

  assert_contains "//$pkg:shell_executable_condition .*ShellConfiguration\$Options" output

  assert_contains "//$pkg:cclib_with_select .*CppConfiguration" output
  assert_contains "//$pkg:cclib_with_select .*ShellConfiguration\$Options" output
}

function test_show_config_fragments_select_on_starlark_option() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<'EOF'
def _string_flag_impl(ctx):
    pass

string_flag = rule(
    implementation = _string_flag_impl,
    build_setting = config.string()
)
EOF
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "string_flag")
string_flag(
    name = "my_flag",
    build_setting_default = "default_value"
)
config_setting(
    name = "is_my_flag_foo",
    flag_values = {":my_flag": "foo"}
)
cc_library(
    name = "cclib_with_select",
    srcs = select({
        ":is_my_flag_foo": ["version_foo.cc"],
        "//conditions:default": ["version_default.cc"],
    })
)
cc_library(
    name = "cclib_plain",
    srcs = ["version_plain.cc"]
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:my_flag .*//$pkg:my_flag" output
  assert_contains "//$pkg:is_my_flag_foo .*//$pkg:my_flag" output
  assert_contains "//$pkg:cclib_with_select .*//$pkg:my_flag" output

  assert_not_contains "//$pkg:cclib_plain .*//$pkg:my_flag" output
}

function test_show_config_fragments_starlark_rule_requires_starlark_option() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<EOF
def _string_flag_impl(ctx):
    pass

string_flag = rule(
    implementation = _string_flag_impl,
    build_setting = config.string()
)

def _rule_with_flag_dep_impl(ctx):
    pass

rule_with_flag_dep = rule(
    implementation = _rule_with_flag_dep_impl,
    attrs = {
        "_flagdep": attr.label(default = "//$pkg:my_flag")
    }
)
EOF
  cat > $pkg/BUILD <<'EOF'
load(":defs.bzl", "rule_with_flag_dep", "string_flag")
string_flag(
    name = "my_flag",
    build_setting_default = "default_value"
)
rule_with_flag_dep(
    name = "my_rule"
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:my_rule .*//$pkg:my_flag" output

  bazel cquery "//$pkg:all" --show_config_fragments=transitive > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:my_rule .*//$pkg:my_flag" output
}

function test_show_config_fragments_select_on_feature_flag_info_provider() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<'EOF'
def _feature_flag_provider_rule_impl(ctx):
    return [config_common.FeatureFlagInfo(value = "foo")]

feature_flag_provider_rule = rule(
    implementation = _feature_flag_provider_rule_impl,
)
EOF
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load(":defs.bzl", "feature_flag_provider_rule")
feature_flag_provider_rule(name = "foo_feature")

config_setting(
    name = "is_foo_feature",
    flag_values = {":foo_feature": "foo"},
)

cc_library(
    name = "cclib_select_on_foo_feature",
    srcs = ["hi.cc"],
    deps = select({
        ":is_foo_feature": [],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "cclib_no_select",
    srcs = ["heya.cc"]
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:is_foo_feature .*//$pkg:foo_feature" output
  assert_contains "//$pkg:cclib_select_on_foo_feature .*//$pkg:foo_feature" output
  assert_not_contains "//$pkg:cclib_no_select .*//$pkg:foo_feature" output

  # Starlark rules exposing FeatureFlagInfo aren't really part of the
  # configuration. You can't "set" them as part of the configuration like you
  # can Starlark flags or Android feature flags. All they do is provide a new
  # interface for rules to select() over the existing configuration.
  #
  # Nevertheless, since you can select() on them as this test illustrates, it's
  # reasonable to "pretend" for the purposes of --show_config_fragments. At best
  # they still show interesting dependencies. At worst they provide a bit more
  # conceptual clutter to wade through when analyzing a build graph.
  #
  # If we're going to support them, it conceptually makes sense to consider
  # //$pkg:foo_feature a config dependency on itself. That doesn't currently
  # work. The only reason is because the most natural place to encode this
  # is to have lib.analysis.RuleConfiguredTargetBuilder check if the rule
  # provides lib.rules.config.ConfigFeatureFlagProvider. But that adds an
  # unwanted dependency from lib.analysis onto lib.rules.
  #
  # Given this use case's unimportance, we just leave things as-is for the sake
  # of simplicity in the wider code base. We can always re-evaluate if needed.
  assert_not_contains "//$pkg:foo_feature .*//$pkg:foo_feature" output
}

function test_show_config_fragments_on_define() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
config_setting(
    name = "is_a_on",
    define_values = {"a": "on"}
)

cc_library(
    name = "cclib_with_select",
    srcs = select({
        ":is_a_on": ["version1.cc"],
        "//conditions:default": ["version2.cc"],
    })
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct --define a=on \
    --define b=on > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:cclib_with_select .*CppConfiguration" output
  assert_contains "//$pkg:cclib_with_select .*--define:a" output
  assert_not_contains "//$pkg:cclib_with_select .*--define:b" output
}

function test_show_config_fragments_on_starlark_required_fragments() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<'EOF'
def _impl(ctx):
  pass

java_requiring_rule = rule(
  implementation = _impl,
  fragments = ["java"],
  attrs = {}
)
EOF
  cat > $pkg/BUILD <<EOF
load("//$pkg:defs.bzl", "java_requiring_rule")
java_requiring_rule(
  name = "buildme"
)
EOF

  bazel cquery "//$pkg:all" --show_config_fragments=direct \
    > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:buildme .*JavaConfiguration" output
}

# Starlark aspects can't directly require configuration fragments. But they can
# have implicit label dependencies on rules that do. This test ensures that
# gets factored in.
#
# Note that cquery doesn't support queries over aspects: `deps(//foo)` won't
# list aspects or traverse their dependencies. This makes it hard to understand
# *why* a rule requires a fragment if only through an aspect. That's an argument
# for making cquery generally aspect-aware.
function test_show_config_fragments_includes_starlark_aspects() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<EOF
def _aspect_impl(target, ctx):
    return []

cc_depending_aspect = aspect(
    attrs = {
        # This creates an implicit dependency on a C++ library that
        # only comes through the aspect.
        "_extra_dep": attr.label(default = "//$pkg:cclib"),
    },
    implementation = _aspect_impl,
)

def _impl(ctx):
    pass

simple_rule = rule(
  implementation = _impl,
  attrs = {
    "deps": attr.label_list(aspects = [cc_depending_aspect])
  }
)
EOF

  cat > $pkg/BUILD <<EOF
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//$pkg:defs.bzl", "simple_rule")

simple_rule(
    name = "buildme",
    deps = [":simple_dep"],
)

simple_rule(
    name = "simple_dep",
)

cc_library(
    name = "cclib",
    srcs = ["cclib.cc"],
)
EOF

  # No direct requirement:
  bazel cquery "//$pkg:buildme" --show_config_fragments=direct \
    > output 2>"$TEST_log" || fail "Expected success"
  assert_not_contains "//$pkg:buildme .*CppConfiguration" output

  # But there is a transitive requirement through the aspect:
  bazel cquery "//$pkg:buildme" --show_config_fragments=transitive \
    > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:buildme .*CppConfiguration" output
}

function test_manual_tagged_targets_always_included_for_queries() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
genrule(
  name = "always_build",
  srcs = [],
  outs = ["always_build.out"],
  cmd = "echo hi > $@")
genrule(
  name = "only_build_explicitly",
  tags = ["manual"],
  srcs = [],
  outs = ["only_build_explicitly.out"],
  cmd = "echo hi > $@")
EOF

  bazel cquery "//$pkg:all" > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:always_build" output
  assert_contains "//$pkg:only_build_explicitly" output
}

function test_include_test_suites() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_test.bzl", "cc_test")
test_suite(
  name = "my_suite",
  tests = [":my_test"])
cc_test(
  name = "my_test",
  srcs = ["my_test.cc"])
EOF

  bazel cquery "//$pkg:all" > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:my_suite" output
  assert_contains "//$pkg:my_test" output
}

function test_build_tests_only_override() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
cc_binary(
  name = "not_a_test",
  srcs = ["not_a_test.cc"])
EOF

  bazel cquery --build_tests_only "//$pkg:all" > output 2>"$TEST_log" || \
    fail "Expected success"
  assert_contains "//$pkg:not_a_test" output
}

function test_label_output_shows_alias_labels() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
filegroup(name = "fg", srcs = [":the_alias"])
alias(name = "the_alias", actual = "some_file")
EOF

  bazel cquery "deps(//$pkg:fg)" > output 2>"$TEST_log" || fail "Expected
  success"
  assert_contains "//$pkg:the_alias" output
  assert_contains "//$pkg:some_file (null)" output
  assert_equals "$(grep some_file output | wc -l | egrep -o '[0-9]+')" "1"
}

function test_transitions_output_shows_alias_labels() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
filegroup(name = "fg", srcs = [":the_alias"])
alias(name = "the_alias", actual = "some_file")
EOF

  bazel cquery "deps(//$pkg:fg)" --transitions=lite > output 2>"$TEST_log" || fail "Expected
  success"
  assert_contains "//$pkg:the_alias" output
  assert_contains "//$pkg:some_file (null)" output
  assert_equals "$(grep some_file output | wc -l | egrep -o '[0-9]+')" "1"
}

function test_starlark_output_mode() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  cat > $pkg/BUILD <<'EOF'
load("@rules_python//python:py_library.bzl", "py_library")

py_library(
    name = "pylib",
    srcs = ["pylib.py"],
)

py_library(
    name = "pylibtwo",
    srcs = ["pylibtwo.py", "pylibtwo2.py",],
)
EOF

  bazel cquery "//$pkg:all" --output=starlark \
    --starlark:expr="str(target.label) + '%foo'" > output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "^@@\?//$pkg:pylib%foo$" output
  assert_contains "^@@\?//$pkg:pylibtwo%foo$" output

  bazel cquery "//$pkg:all" --output=starlark \
    --noincompatible_unambiguous_label_stringification \
    --starlark:expr="str(target.label) + '%foo'" > output \
    2>"$TEST_log" || fail "Expected success"

  # Verify use of the effective rather than default Starlark semantics.
  assert_contains "^//$pkg:pylib%foo$" output
  assert_contains "^//$pkg:pylibtwo%foo$" output

  # Test that the default for --starlark:expr str(target.label)
  bazel cquery "//$pkg:all" --output=starlark >output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:pylib" output
  assert_contains "//$pkg:pylibtwo" output

  bazel cquery "//$pkg:all" --output=starlark \
    --starlark:expr="str(target.label) + '%' + str(providers(target)['DefaultInfo'].files.to_list()[1].is_directory)" \
    > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:pylibtwo%False" output
  # pylib evaluation will fail, as it has only one output file.
  assert_contains "Starlark evaluation error for //$pkg:pylib" "$TEST_log"

  cat > $pkg/outfunc.bzl <<'EOF'
SUFFIX='%foo_file'

def format(t):
    return str(t.label) + SUFFIX

UNUSED_THING_AT_END=1
EOF

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:pylib%foo_file" output
  assert_contains "//$pkg:pylibtwo%foo_file" output


  cat > $pkg/outfunc_isdir.bzl <<'EOF'
def format(t):
    return str(t.label) + '%' + str(t.files.to_list()[1].is_directory)
EOF

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc_isdir.bzl" \
    >output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:pylibtwo%False" output
  # pylib evaluation will fail, as it has only one output file.
  assert_contains "Starlark evaluation error for //$pkg:pylib" "$TEST_log"
}

function test_starlark_build_options() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg

cat > tools/allowlists/function_transition_allowlist/BUILD <<EOF
package_group(
    name = "function_transition_allowlist",
    packages = [
        "//...",
    ],
)
EOF

  cat > "$pkg/rules.bzl" <<EOF
BuildSettingInfo = provider(fields = ["value"])

def _flag_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

bool_flag = rule(
    implementation = _flag_impl,
    build_setting = config.bool(flag = True),
)

def _list_flag_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

list_flag = rule(
    implementation = _list_flag_impl,
    build_setting = config.string_list(flag = True),
)

def _dep_transition_impl(settings, attr):
    return {
        "//$pkg:myflag": True,
        "//$pkg:mylistflag": ["a", "b"],
        "//command_line_option:platform_suffix": "blah"
    }

_dep_transition = transition(
    implementation = _dep_transition_impl,
    inputs = [],
    outputs = [
        "//$pkg:myflag",
        "//$pkg:mylistflag",
        "//command_line_option:platform_suffix",
    ],
)

def _root_rule_impl(ctx):
    return []

root_rule = rule(
    _root_rule_impl,
    attrs = {
        "deps": attr.label_list(cfg = _dep_transition),
    },
)
EOF

  add_rules_python "MODULE.bazel"
  cat > $pkg/BUILD <<'EOF'
load(":rules.bzl", "bool_flag", "list_flag", "root_rule")
load("@rules_python//python:py_library.bzl", "py_library")

exports_files(["rules.bzl"])

bool_flag(
    name = "myflag",
    build_setting_default = False,
)

list_flag(
    name = "mylistflag",
    build_setting_default = ["c"],
)

py_library(
    name = "bar",
    srcs = ["pylib.py"],
)

root_rule(
    name = "foo",
    deps = ["bar"],
)
EOF

  cat > $pkg/expr.star <<EOF
def format(target):
  bo = build_options(target)
  print(bo)
  if bo == None:
    return str(target.label) + '%None'
  first = str(bo['//command_line_option:platform_suffix'])
  second = str(('//$pkg:myflag' in bo) and bo['//$pkg:myflag'])
  third = str(bo['//$pkg:mylistflag'] if '//$pkg:mylistflag' in bo else None)
  return str(target.label) + '%' + first + '%' + second + '%' + third
EOF

  bazel cquery "//$pkg:bar" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:bar%None%False%None" output

  bazel cquery "//$pkg:bar" --output=starlark \
    --//$pkg:myflag=True --//$pkg:mylistflag=c,d \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:bar%None%True%\\[\"c\", \"d\"]" output

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:foo%None%False%None" output

  bazel cquery "kind(rule, deps(//$pkg:foo))" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:foo%None%False%None" output
  assert_contains "//$pkg:bar%blah%True%\\[\"a\", \"b\"]" output

  bazel cquery "//$pkg:rules.bzl" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:rules.bzl%None" output
}

function test_string_set_starlark_build_option() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg

cat > tools/allowlists/function_transition_allowlist/BUILD <<EOF
package_group(
    name = "function_transition_allowlist",
    packages = [
        "//...",
    ],
)
EOF

  cat > "$pkg/rules.bzl" <<EOF
BuildSettingInfo = provider(fields = ["value"])

def _set_flag_impl(ctx):
    return BuildSettingInfo(value = ctx.build_setting_value)

set_flag = rule(
    implementation = _set_flag_impl,
    build_setting = config.string_set(flag = True),
)

def _dep_transition_impl(settings, attr):
    return {
        "//$pkg:my_flag": ["b", "a", "b"],
    }

_dep_transition = transition(
    implementation = _dep_transition_impl,
    inputs = [],
    outputs = [
        "//$pkg:my_flag",
    ],
)

def _root_rule_impl(ctx):
    return []

root_rule = rule(
    _root_rule_impl,
    attrs = {
        "deps": attr.label_list(cfg = _dep_transition),
    },
)
EOF

  add_rules_python "MODULE.bazel"
  cat > $pkg/BUILD <<'EOF'
load(":rules.bzl", "set_flag", "root_rule")
load("@rules_python//python:py_library.bzl", "py_library")

exports_files(["rules.bzl"])

set_flag(
    name = "my_flag",
    build_setting_default = set(["c"]),
)

py_library(
    name = "bar",
    srcs = ["pylib.py"],
)

root_rule(
    name = "foo",
    deps = ["bar"],
)
EOF

  cat > $pkg/expr.star <<EOF
def format(target):
  bo = build_options(target)
  print(bo)
  if bo == None:
    return str(target.label) + '%None'
  my_flag = str(bo['//$pkg:my_flag'] if '//$pkg:my_flag' in bo else None)
  return str(target.label) + '%' + my_flag
EOF

  bazel cquery "//$pkg:bar" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:bar%None" output

  bazel cquery "//$pkg:bar" --output=starlark --//$pkg:my_flag=c,d \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:bar%set(\\[\"c\", \"d\"])" output

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:foo%None" output

  bazel cquery "kind(rule, deps(//$pkg:foo))" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:foo%None" output
  assert_contains "//$pkg:bar%set(\\[\"a\", \"b\"])" output

  bazel cquery "//$pkg:rules.bzl" --output=starlark \
    --starlark:file=$pkg/expr.star > output 2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:rules.bzl%None" output
}

function test_starlark_build_options_invalid_arg() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  add_rules_python "MODULE.bazel"
  cat > $pkg/BUILD <<'EOF'
load("@rules_python//python:py_library.bzl", "py_library")

py_library(
    name = "foo",
    srcs = ["pylib.py"],
)
EOF

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:expr="build_options(False)" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "Error in build_options: in call to build_options()" "$TEST_log"

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:expr="build_options()" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "build_options() missing 1 required positional argument: target" "$TEST_log"

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:expr="build_options(target, 'blah')" > output 2>"$TEST_log" || fail "Expected success"

  assert_contains "build_options() accepts no more than 1 positional argument but got 2" "$TEST_log"
}

function test_starlark_output_both_options() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD

  bazel cquery "//$pkg:all" --output=starlark --starlark:expr=a --starlark:file=b \
    >output 2>"$TEST_log" && fail "Expected failure"

  assert_contains ".*You must not specify both --starlark:expr and --starlark:file" \
    "$TEST_log"
}

function test_starlark_output_invalid_expression() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD

  bazel cquery "//$pkg:all" --output=starlark \
    --starlark:expr="no_symbol" \
    > output 2>"$TEST_log" && fail "Expected failure"

  assert_contains "invalid --starlark:expr: name 'no_symbol' is not defined" $TEST_log

  bazel cquery "//$pkg:all" --output=starlark \
    --starlark:expr="def foo(): return 5" \
    > output 2>"$TEST_log" && fail "Expected failure"

  assert_contains "syntax error at 'def': expected expression" $TEST_log
}

function test_starlark_output_missing_file() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" && fail "Expected failure"

  assert_contains "--starlark:file: failed to read $pkg.outfunc.bzl" $TEST_log
}

function test_starlark_output_missing_format() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD
  cat > $pkg/outfunc.bzl <<'EOF'
def foo(t):
    return str(t.label) + '%foo_file'
EOF

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" && fail "Expected failure"

  assert_contains "invalid --starlark:file:.*does not define 'format'" $TEST_log
}

function test_starlark_output_format_wrong_number_args() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD
  cat > $pkg/outfunc.bzl <<'EOF'
def format(t, not_allowed_to_have_a_second_arg):
    return str(t.label) + '%foo_file'
EOF

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" && fail "Expected failure"

  assert_contains "invalid --starlark:file:.* must take exactly 1 argument" $TEST_log
}

function test_starlark_output_format_not_function() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/BUILD
  cat > $pkg/outfunc.bzl <<'EOF'
format = 1
EOF

  bazel cquery "//$pkg:all" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" && fail "Expected failure"

  assert_contains "invalid --starlark:file:.* for 'format', want function" $TEST_log
}

function test_starlark_output_cc_library_files() {
  add_rules_cc MODULE.bazel
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_cc//cc:cc_library.bzl", "cc_library")
cc_library(
    name = "cclib",
    srcs = ["mylib.cc"],
)
EOF

  bazel cquery "//$pkg:all" --output=starlark \
    --starlark:expr="' '.join([f.basename for f in providers(target)['DefaultInfo'].files.to_list()])" \
    > output 2>"$TEST_log" || fail "Expected failure"

  if is_windows; then
    assert_contains "cclib.lib" output
  elif is_darwin; then
    assert_contains "libcclib.a" output
  else
    assert_contains "libcclib.a" output
    assert_contains "libcclib.so" output
  fi
}

function test_starlark_file_output() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
exports_files(srcs = ["foo"])
EOF

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:expr="'path=' + providers(target)['DefaultInfo'].files.to_list()[0].path" \
    > output 2>"$TEST_log" || fail "Expected failure"

  assert_contains "^path=$pkg/foo$" output
}

function test_starlark_common_libs() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
exports_files(srcs = ["foo"])
EOF

  bazel cquery "//$pkg:foo" --output=starlark \
    --starlark:expr="str(type(depset())) + ' ' + str(json.encode(struct(foo = 'bar')))" \
    > output 2>"$TEST_log" || fail "Unexpected failure"

  assert_contains "^depset {\"foo\":\"bar\"}$" output
}

function test_starlark_output_providers_function() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/defs.bzl <<'EOF'
def foo_impl(ctx):
    return [DefaultInfo()]

foo_library = rule(
    implementation = foo_impl,
)
EOF
  cat > $pkg/BUILD <<'EOF'
load(":defs.bzl", "foo_library")

foo_library(
    name = "lib",
)
exports_files(["srcfile.txt"])
EOF
  cat > $pkg/srcfile.txt <<'EOF'
hello, world
EOF
  cat > $pkg/outfunc.bzl <<'EOF'
def format(target):
    p = providers(target)
    if not p:
        return str(target.label) + ':no providers'
    ret = str(target.label) + ':providers=' + str(sorted(p.keys()))
    vis_info = p.get('VisibilityProvider')
    if vis_info:
        ret += '\n\tVisibilityProvider.label:' + str(vis_info.label)
    output_group_info = p.get('OutputGroupInfo')
    if output_group_info:
        ret += '\n\tOutputGroupInfo found'
    return ret
EOF
  bazel cquery "//$pkg:lib" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "//$pkg:lib:providers=.*OutputGroupInfo" output
  assert_contains "OutputGroupInfo found" output

  # A file
  bazel cquery "//$pkg:srcfile.txt" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" || fail "Expected success"
  assert_contains "//$pkg:srcfile.txt:providers=.*FileProvider.*FilesToRunProvider.*VisibilityProvider" \
    output
  assert_contains "VisibilityProvider.label:@@\?//$pkg:srcfile.txt" output
}

function test_starlark_output_providers_starlark_provider() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
load(":my_rule.bzl", "my_rule")
my_rule(name="myrule")
EOF
  cat > $pkg/my_rule.bzl <<'EOF'
# A no-op rule that manifests a provider
MyRuleInfo = provider(fields={"label": "a_rule_label"})

def _my_rule_impl(ctx):
    return [MyRuleInfo(label="some_value")]

my_rule = rule(
    implementation = _my_rule_impl,
    attrs = {},
)
EOF
  cat > $pkg/outfunc.bzl <<EOF
def format(target):
    p = providers(target)
    return p["//$pkg:my_rule.bzl%MyRuleInfo"].label
EOF
  bazel cquery "//$pkg:myrule" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "some_value" output
}

function test_starlark_output_providers_starlark_provider_for_alias() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
load(":my_rule.bzl", "my_rule")
my_rule(name="myrule")
alias(name="myalias", actual="myrule")
EOF
  cat > $pkg/my_rule.bzl <<'EOF'
# A no-op rule that manifests a provider
MyRuleInfo = provider(fields={"label": "a_rule_label"})

def _my_rule_impl(ctx):
    return [MyRuleInfo(label="some_value")]

my_rule = rule(
    implementation = _my_rule_impl,
    attrs = {},
)
EOF
  cat > $pkg/outfunc.bzl <<EOF
def format(target):
    p = providers(target)
    return p["//$pkg:my_rule.bzl%MyRuleInfo"].label
EOF
  bazel cquery "//$pkg:myalias" --output=starlark --starlark:file="$pkg/outfunc.bzl" >output \
    2>"$TEST_log" || fail "Expected success"

  assert_contains "some_value" output
}

function test_bazelignore_error_cquery_nocrash() {
  local -r pkg=$FUNCNAME

  mkdir -p $pkg/repo
  touch $pkg/repo/REPO.bazel
  cat > $pkg/repo/BUILD <<EOF
  toolchain_type(name = "toolchain_type")
EOF

  cat > $pkg/MODULE.bazel <<EOF
local_repository = use_repo_rule("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
local_repository(name = "repo", path = "./repo")
EOF
  bazel cquery --output=starlark --starlark:expr 'target' @repo//:toolchain_type >output \
    2>"$TEST_log" && fail "Expected failure"

  # A Bazel crash would have exit codes 3x.
  assert_equals $? 1
}

# Regression test for https://github.com/bazelbuild/bazel/issues/13301
function test_external_repo_scope() {
  if [ "${PRODUCT_NAME}" != "bazel" ]; then
    # Tests of external repositories only work under bazel.
    return 0
  fi

  local -r dir=$FUNCNAME

  mkdir -p $dir/repo
  touch $dir/repo/REPO.bazel
  cat > $dir/repo/BUILD <<EOF
filegroup(name='maple', srcs=[':japanese'])
filegroup(name='japanese')
EOF

  mkdir -p $dir/main
  setup_module_dot_bazel $dir/main/MODULE.bazel
  cat > $dir/main/MODULE.bazel <<EOF
local_repository = use_repo_rule("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
local_repository(name = "repo", path = "../repo")
EOF
  touch $dir/main/BUILD

  cd $dir/main
  bazel cquery @repo//... &>"$TEST_log" || fail "Unexpected failure"
  expect_not_log "no targets found beneath"
  expect_log "@repo//:maple"
  expect_log "@repo//:japanese"
}

function test_external_repo_scope_with_bazelignore() {
  if [ "${PRODUCT_NAME}" != "bazel" ]; then
    # Tests of external repositories only work under bazel.
    return 0
  fi

  local -r dir=$FUNCNAME

  mkdir -p $dir/repo
  touch $dir/repo/REPO.bazel
  cat > $dir/repo/BUILD <<EOF
filegroup(name='maple', srcs=[':japanese'])
filegroup(name='japanese')
EOF

  mkdir -p $dir/main
  setup_module_dot_bazel $dir/main/MODULE.bazel
  cat > $dir/main/MODULE.bazel <<EOF
local_repository = use_repo_rule("@bazel_tools//tools/build_defs/repo:local.bzl", "local_repository")
local_repository(name = "repo", path = "../repo")
EOF
  touch $dir/main/BUILD
  echo does_not_exist > $dir/main/.bazelignore

  cd $dir/main
  bazel cquery @repo//... &>"$TEST_log" || fail "Unexpected failure"
  expect_not_log "no targets found beneath"
  expect_log "@repo//:maple"
  expect_log "@repo//:japanese"
}

function test_test_arg_in_bazelrc() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg

  cat >$pkg/BUILD <<EOF
load("@rules_shell//shell:sh_test.bzl", "sh_test")
sh_test(
    name = "test",
    srcs = ["test.sh"],
)
EOF

  touch $pkg/test.sh
  chmod +x $pkg/test.sh

  output_before="$(bazel cquery "//$pkg:test")"

  add_to_bazelrc "test --test_arg=foo"

  output_after="$(bazel cquery "//$pkg:test")"

  assert_not_equals "${output_before}" "${output_after}"
}

function set_up_config_test() {
  add_rules_shell "MODULE.bazel"
  mkdir -p $pkg

  # Use a rule that has a configuration transition.
  cat > $pkg/rule.bzl <<EOF
def _impl(ctx):
    pass

demo_rule = rule(
    implementation = _impl,
    attrs = {
        "binary": attr.label(cfg = "exec"),
    },
)
EOF

  cat > $pkg/tool.sh <<EOF
echo "Hello"
exit 0
EOF
  chmod +x $pkg/tool.sh

  cat > $pkg/BUILD <<EOF
load("//$pkg:rule.bzl", "demo_rule")
load("@rules_shell//shell:sh_binary.bzl", "sh_binary")

sh_binary(name = "tool", srcs = ["tool.sh"])

demo_rule(
    name = 'demo',
    binary = ":tool",
)
EOF

  # Find out what the specific configurations are.
  bazel cquery "deps(//$pkg:demo)" &>"$TEST_log" || fail "Unexpected failure"

  # Find the target config.
  target_config="$(grep "^//$pkg:demo ([0-9a-f]\+)" $TEST_log | sed -e 's,.*(\([^)]*\)).*,\1,')"
  tool_config="$(grep "^//$pkg:tool ([0-9a-f]\+)" $TEST_log | sed -e 's,.*(\([^)]*\)).*,\1,')"

  assert_not_equals "$target_config" "$tool_config"
}

function test_config_function() {
  local -r pkg=$FUNCNAME

  set_up_config_test $pkg

  # Actually call config, verify output
  bazel cquery "config(//$pkg:demo, $target_config)" &>"$TEST_log" || fail "Unexpected failure"
  expect_log "^//$pkg:demo ($target_config)"
  bazel cquery "config(//$pkg:tool, $tool_config)" &>"$TEST_log" || fail "Unexpected failure"
  expect_log "^//$pkg:tool ($tool_config)"
}

function test_config_function_wrong_order() {
  local -r pkg=$FUNCNAME

  set_up_config_test $pkg

  # Actually call config, verify output
  bazel cquery "config($target_config, //$pkg:demo)" &>"$TEST_log" && fail "Expected to fail"
  expect_not_log "^//$pkg:demo ($target_config)"
  expect_log "couldn't determine target from filename '$target_config'"
}

function test_config_function_invalid_config() {
  local -r pkg=$FUNCNAME

  set_up_config_test $pkg

  # Actually call config, verify output
  bazel cquery "config(//$pkg:demo, notaconfighash)" &>"$TEST_log" && fail "Expected to fail"
  expect_not_log "^//$pkg:demo ($target_config)"
  expect_log "Unknown configuration ID 'notaconfighash'"
}

function test_error_keep_going() {
  add_rules_shell "MODULE.bazel"
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='maple', deps=[':japanese'])
sh_library(name='japanese')
EOF

  # This causes a failure in the cquery function, which should produce an
  # actionable error, not a stack trace.
  bazel cquery --keep_going "config(//$pkg:oak, notaconfighash)" > output 2>"$TEST_log" && fail "Expected error"
  expect_not_log "QueryException"
}

function test_does_not_fail_horribly_with_file() {
  add_rules_shell "MODULE.bazel"
  rm -rf peach
  mkdir -p peach
  cat > peach/BUILD <<EOF
load("@rules_shell//shell:sh_library.bzl", "sh_library")
sh_library(name='brighton', deps=[':harken'])
sh_library(name='harken')
EOF

  echo "deps(//peach:brighton)" > query_file
  bazel cquery --query_file=query_file > $TEST_log

  expect_log "//peach:brighton"
  expect_log "//peach:harken"
}

function test_files_include_source_files() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
filegroup(name="files", srcs=["BUILD"])
alias(name="alias", actual="single_file")
EOF
  touch $pkg/single_file

  bazel cquery --output=files //$pkg:all > output 2>"$TEST_log" || fail "Unexpected failure"
  assert_contains "$pkg/BUILD" output
  assert_contains "$pkg/single_file" output
}

# Regression test for b/381071645.
function test_invalid_select_no_crash() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<'EOF'
platform(
    name = "platform",
    constraint_values = [],
)

filegroup(
    name = "demo",
    srcs = select({
        # :platform is not valid as a select key.
        ":platform": [],
    }),
)
EOF

  bazel cquery \
    --experimental_use_validation_aspect \
    "//$pkg:demo" &>"$TEST_log" && fail "Expected failure"
  expect_not_log "crashed due to an internal error"
  expect_log "//${pkg}:platform is not a valid select.. condition"
}

function test_stale_rdeps() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/dep.txt
  touch $pkg/{1,2,3}.txt
  cat > $pkg/BUILD <<'EOF'
filegroup(
    name = "dep",
    srcs = ["dep.txt"],
)

[
    filegroup(
        name = "target_{}".format(txt),
        srcs = [
            txt,
            ":dep",
        ],
    )
    for txt in glob(["*.txt"])
]
EOF

  bazel cquery "rdeps(//$pkg:all, //$pkg:dep)" > output 2>"$TEST_log" || fail "Unexpected failure"
  expect_log "//$pkg:target_1.txt"
  expect_log "//$pkg:target_2.txt"
  expect_log "//$pkg:target_3.txt"

  rm $pkg/2.txt
  bazel cquery "rdeps(//$pkg:all, //$pkg:dep)" > output 2>"$TEST_log" || fail "Unexpected failure"

  expect_log "//$pkg:target_1.txt"
  expect_not_log "//$pkg:target_2.txt"
  expect_log "//$pkg:target_3.txt"
}

function test_rdeps_missing_target_no_npe() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  touch $pkg/dep.txt
  touch $pkg/{1,2}.txt
  cat > $pkg/BUILD <<'EOF'
filegroup(
    name = "dep",
    srcs = ["dep.txt"],
)

filegroup(
    name = "valid",
    srcs = [
        "1.txt",
        ":dep",
    ],
)

filegroup(
    name = "missing_input",
    srcs = [
        "2.txt",
        ":dep",
    ],
)
EOF

  bazel cquery "rdeps(//$pkg:all, //$pkg:dep)" > output 2>"$TEST_log" || fail "Unexpected failure"
  expect_log "//$pkg:valid"
  expect_log "//$pkg:missing_input"

  # Remove input file to leave a broken target in the reverse dependency graph
  rm $pkg/2.txt
  bazel cquery --keep_going "rdeps(//$pkg:all, //$pkg:dep, 1)" > output 2>"$TEST_log" || true

  expect_not_log "NullPointerException"
  expect_not_log "crashed due to an internal error"
  expect_log "//$pkg:valid"
}

function test_configured_rule_inputs_toolchains() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg

  cat >$pkg/BUILD <<EOF
load("//$pkg:rules.bzl", "my_toolchain", "rule_using_toolchain")

toolchain_type(
    name = "toolchain_type",
    visibility = ["//visibility:public"],
)

my_toolchain(
    name = "my_toolchain",
)

toolchain(
    name = "toolchain",
    toolchain = ":my_toolchain",
    toolchain_type = ":toolchain_type",
)

rule_using_toolchain(
    name = "rule",
)
EOF

  cat >$pkg/rules.bzl <<EOF
def _rule_using_toolchain_impl(ctx):
    pass

rule_using_toolchain = rule(
    implementation = _rule_using_toolchain_impl,
    toolchains = ["//$pkg:toolchain_type"],
)

def _toolchain_impl(ctx):
    return [platform_common.ToolchainInfo()]

my_toolchain = rule(
    implementation = _toolchain_impl,
)
EOF

  bazel cquery --output=textproto --extra_toolchains=//$pkg:toolchain //$pkg:rule > output 2>"$TEST_log" || fail "Unexpected failure"
  assert_contains "label: \"//$pkg:my_toolchain\"" output
  assert_not_contains "rule_input: \"//$pkg:my_toolchain\"" output
}

function test_generate_hashes() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  cat > $pkg/BUILD <<EOF
filegroup(name = "a", srcs = ["a.txt", ":b"])
filegroup(name = "b", srcs = ["b.txt"])
EOF
  echo a > $pkg/a.txt
  echo b > $pkg/b.txt

  bazel cquery --experimental_generate_hashes "//$pkg:a + //$pkg:b" > output \
    2> $TEST_log || fail "Expected success"
  assert_equals 2 "$(awk 'END { print NR }' output)"
  grep -Eq "^//$pkg:a \([0-9a-f]+\) [0-9a-f]{64}$" output \
    || fail "Unexpected output: $(cat output)"
  cp output before

  echo changed > $pkg/b.txt
  bazel cquery --experimental_generate_hashes "//$pkg:a + //$pkg:b" > output \
    2> $TEST_log || fail "Expected success"
  [[ "$(grep //$pkg:a before)" != "$(grep //$pkg:a output)" ]] \
    || fail "Expected the hash of //$pkg:a to change"
}

function test_generate_hashes_include_observed_analysis_repo_mappings() {
  local workspace
  workspace="$(mktemp -d "$TEST_TMPDIR/analysis_repo_mapping.XXXXXX")"
  workspaces+=("$workspace")
  cd "$workspace"
  setup_module_dot_bazel >/dev/null

  cat >> MODULE.bazel <<'EOF'
ext = use_extension("//:ext.bzl", "ext")
use_repo(ext, "stable")
EOF
  cp MODULE.bazel base.MODULE.bazel
  cat > ext.bzl <<'EOF'
def _repo_impl(ctx):
    ctx.file("BUILD.bazel", "")
    return ctx.repo_metadata(reproducible = True)

_repo = repository_rule(implementation = _repo_impl)

def _ext_impl(ctx):
    for name in ["stable", "sibling", "other"]:
        _repo(name = name)
    return ctx.extension_metadata(reproducible = True)

ext = module_extension(implementation = _ext_impl)
EOF
  cat > rules.bzl <<'EOF'
RuleToken = provider()
AspectToken = provider()

def _plain(ctx):
    return []

def _value(ctx):
    return [RuleToken(value = str(Label("@sibling//:input")))]

def _aspect(target, ctx):
    return [AspectToken(value = str(ctx.package_relative_label("@sibling//:input")))]

def _write(ctx):
    dep = ctx.attr.dep
    tokens = [dep[p].value for p in [RuleToken, AspectToken] if p in dep]
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.write(out, "\n".join(tokens))
    return [DefaultInfo(files = depset([out]))]

plain = rule(implementation = _plain)
value = rule(implementation = _value)
token_aspect = aspect(implementation = _aspect)
write = rule(
    implementation = _write,
    attrs = {"dep": attr.label(aspects = [token_aspect])},
)
EOF
  cat > BUILD.bazel <<'EOF'
load(":rules.bzl", "plain", "value", "write")

plain(name = "plain")
value(name = "value")
write(name = "aspect_only", dep = ":plain")
write(name = "both", dep = ":value")
EOF

  local -ar roots=(//:aspect_only //:both //:plain //:value)
  local -ar flags=(--experimental_generate_hashes --experimental_explicit_aspects)
  local -r query="set(${roots[*]})"
  local stage
  for stage in base changed unrelated restored; do
    cp base.MODULE.bazel MODULE.bazel
    case "$stage" in
      changed) echo 'use_repo(ext, "sibling")' >> MODULE.bazel ;;
      unrelated) echo 'use_repo(ext, "sibling", "other")' >> MODULE.bazel ;;
    esac
    # The rule and the aspect only return providers. Warm their configured values with an
    # ordinary build before asking cquery for hashes.
    bazel build "${roots[@]}" &> "$TEST_log" || fail "build failed at $stage"
    cat bazel-bin/aspect_only.txt bazel-bin/both.txt > "outputs.$stage"
    bazel cquery "${flags[@]}" "$query" > "serial.$stage" 2> "$TEST_log" \
      || fail "serial hashing failed at $stage"
    bazel cquery "${flags[@]}" --experimental_cquery_hash_workers=4 "$query" > "parallel.$stage" \
      2> "$TEST_log" || fail "parallel hashing failed at $stage"
    LC_ALL=C sort "serial.$stage" > "hashes.$stage"
    diff "hashes.$stage" <(LC_ALL=C sort "parallel.$stage") || fail "hash workers differ at $stage"
    diff <(printf '%s\n' "${roots[@]}") <(cut -d' ' -f1 "hashes.$stage") \
      || fail "missing configured roots at $stage"
  done

  grep -q "unknown repo 'sibling'" outputs.base || fail "expected an invisible repository"
  grep -q "+sibling//:input" outputs.changed || fail "expected a visible repository"
  diff outputs.base outputs.restored || fail "restoring the mapping changed the build"
  diff outputs.changed outputs.unrelated || fail "unused mapping changed the build"
  diff hashes.base hashes.restored || fail "restoring the mapping changed hashes"
  diff hashes.changed hashes.unrelated || fail "unused mapping changed hashes"
  diff <(printf '%s\n' //:aspect_only //:both //:value) \
    <(LC_ALL=C comm -23 hashes.base hashes.changed | cut -d' ' -f1) \
    || fail "expected changed hashes for exactly the mapping consumers"
}

function test_generate_hashes_tracks_inherited_action_and_test_environment() {
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  cat > "$pkg/probe.bzl" <<'STARLARK'
def _write(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    ctx.actions.run_shell(
        outputs = [out],
        arguments = [out.path],
        command = 'printf "%s" "${HASH_ACTION-absent}" > "$1"',
        use_default_shell_env = True,
    )
    return [DefaultInfo(files = depset([out]))]
write_env = rule(implementation = _write)

def _test(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(out, "#!/bin/sh\nexit 0\n", is_executable = True)
    return [DefaultInfo(executable = out)]
env_test = rule(implementation = _test, test = True)
STARLARK
  cat > "$pkg/BUILD" <<'EOF_BUILD'
load(":probe.bzl", "env_test", "write_env")
write_env(name = "action")
env_test(name = "test")
EOF_BUILD

  local -a hash_args=(cquery --experimental_generate_hashes
      --action_env=HASH_ACTION --test_env=HASH_TEST "//$pkg:all")
  local label
  (
    unset HASH_ACTION HASH_TEST HASH_OTHER
    bazel "${hash_args[@]}" > absent 2> "$TEST_log" || fail "cquery absent"
    export HASH_ACTION=
    bazel "${hash_args[@]}" > empty 2> "$TEST_log" || fail "cquery empty"
    export HASH_ACTION=alpha
    bazel "${hash_args[@]}" > before 2> "$TEST_log" || fail "cquery action"
    bazel build --action_env=HASH_ACTION "//$pkg:action" > "$TEST_log" 2>&1 || fail "build"
    assert_equals alpha "$(cat "bazel-bin/$pkg/action.txt")"
    export HASH_OTHER=unrelated
    bazel "${hash_args[@]}" > unrelated 2> "$TEST_log" || fail "cquery unrelated"
    export HASH_TEST=beta
    bazel "${hash_args[@]}" > after 2> "$TEST_log" || fail "cquery test"

    for label in action test; do
      local prefix="//$pkg:$label"
      assert_equals "$(grep -F "$prefix (" before)" "$(grep -F "$prefix (" unrelated)"
      assert_equals "$(grep -F "$prefix (" absent | cut -d' ' -f2)" \
          "$(grep -F "$prefix (" after | cut -d' ' -f2)"
    done
    assert_not_equals "$(grep -F "//$pkg:action (" absent)" "$(grep -F "//$pkg:action (" empty)"
    assert_not_equals "$(grep -F "//$pkg:action (" empty)" "$(grep -F "//$pkg:action (" before)"
    assert_equals "$(grep -F "//$pkg:action (" before)" "$(grep -F "//$pkg:action (" after)"
    assert_not_equals "$(grep -F "//$pkg:test (" before)" "$(grep -F "//$pkg:test (" after)"
  ) || fail "inherited environments must contribute to the relevant hashes"
}

function test_forward_hashes_retain_dirty_nodes_outside_requested_roots() {
  local -r pkg=$FUNCNAME
  local child
  for child in a b; do
    mkdir -p "$pkg/$child"
    echo 'filegroup(name = "item", srcs = ["input.txt"])' > "$pkg/$child/BUILD"
    echo before > "$pkg/$child/input.txt"
  done
  printf '//%s/a:item\n//%s/b:item\n' "$pkg" "$pkg" > labels
  # Isolate the post-analysis cleanup from the normal end-of-command dirty-node GC.
  local -a hash=(cquery --version_window_for_dirty_node_gc=-1 --experimental_generate_hashes
      --experimental_cquery_hash_top_level --target_pattern_file=labels)
  bazel "${hash[@]}" > both 2>"$TEST_log" || fail "could not hash both roots"
  local initial_count
  initial_count=$(bazel dump --skyframe=count 2>"$TEST_log" | awk '$1 == "QUERY_DIRECT_TARGET_HASH" {print $2}')
  [[ "$initial_count" -gt 0 ]] || fail "no direct hash nodes in the graph"

  echo after > "$pkg/b/input.txt"
  printf '//%s/a:item\n' "$pkg" > labels
  bazel "${hash[@]}" > narrow 2>"$TEST_log" || fail "could not hash the unchanged root"
  assert_equals "$(grep -F "//$pkg/a:item" both)" "$(cat narrow)"
  assert_equals "$initial_count" \
      "$(bazel dump --skyframe=count 2>"$TEST_log" | awk '$1 == "QUERY_DIRECT_TARGET_HASH" {print $2}')"

  printf '//%s/b:item\n' "$pkg" >> labels
  bazel "${hash[@]}" > after 2>"$TEST_log" || fail "could not hash the changed root"
  assert_equals "$(cat narrow)" "$(grep -F "//$pkg/a:item" after)"
  local -r edited_target="//$pkg/b:item"
  local before_hash after_hash
  before_hash=$(awk -F '\t' -v label="$edited_target" '$1 == label {print $3}' both)
  after_hash=$(awk -F '\t' -v label="$edited_target" '$1 == label {print $3}' after)
  [[ "$before_hash" =~ ^[0-9a-f]{64}$ ]] || fail "invalid initial hash for $edited_target"
  [[ "$after_hash" =~ ^[0-9a-f]{64}$ ]] || fail "invalid updated hash for $edited_target"
  assert_not_equals "$before_hash" "$after_hash"
}

function test_parallel_generate_hashes_agrees_on_mutation_and_partial_analysis() {
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  cat >"$pkg/BUILD" <<EOF
filegroup(name = "leaf", srcs = ["input"])
alias(name = "indirect", actual = ":leaf")
genquery(name = "listing", expression = "deps(//$pkg:leaf)", scope = [":leaf"])
filegroup(name = "top", srcs = [":indirect", ":leaf", ":listing"])
filegroup(name = "missing", srcs = ["//$pkg/missing_package:input"])
EOF
  local -ar common=(--experimental_generate_hashes --experimental_explicit_aspects)
  local -r query="set(//$pkg:top //$pkg:indirect //$pkg:listing)"
  local content
  for content in first second; do
    echo "$content" > "$pkg/input"
    bazel cquery "${common[@]}" "$query" > reference 2> "$TEST_log" || fail "serial hash failed"
    bazel cquery "${common[@]}" --experimental_cquery_hash_workers=4 "$query" > actual 2> "$TEST_log" \
      || fail "parallel hash failed"
    # An alias may have multiple configured instances. Check the requested labels and every
    # identity rather than assuming a single row per label.
    diff <(printf '%s\n' "//$pkg:indirect" "//$pkg:listing" "//$pkg:top") \
      <(cut -d' ' -f1 actual | LC_ALL=C sort -u) || fail "different requested labels"
    assert_equals "$(awk 'END { print NR }' actual)" \
      "$(cut -d' ' -f1,2 actual | LC_ALL=C sort -u | awk 'END { print NR }')"
    diff <(LC_ALL=C sort reference) <(LC_ALL=C sort actual) || fail "different root digests"
    grep "^//$pkg:top " actual > "top.$content" || fail "missing root"
  done
  cmp -s top.first top.second && fail "source change did not reach top"

  local -r partial="set(//$pkg:missing //$pkg:top)"
  if bazel cquery "${common[@]}" --keep_going "$partial" > reference 2> "$TEST_log"; then
    fail "serial hash accepted a missing dependency"
  fi
  if bazel cquery "${common[@]}" --experimental_cquery_hash_workers=4 --keep_going "$partial" > actual 2> "$TEST_log"; then
    fail "parallel hash accepted a missing dependency"
  fi
  assert_equals 1 "$(awk 'END { print NR }' actual)"
  grep "^//$pkg:top " actual || fail "independent healthy root is missing"
  diff reference actual || fail "different partial results"
}

function test_hashes_include_distinct_non_idempotent_transition_instances() {
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  cat > "$pkg/rules.bzl" <<EOF
Value = provider(fields = ["value"])

def _setting_impl(ctx):
    return [Value(value = ctx.build_setting_value)]

setting = rule(implementation = _setting_impl, build_setting = config.string())

def _append_impl(settings, attr):
    return {"//$pkg:s": settings["//$pkg:s"] + "-next"}

append = transition(implementation = _append_impl, inputs = ["//$pkg:s"], outputs = ["//$pkg:s"])

def _impl(ctx):
    return []

def _subject_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name)
    ctx.actions.write(out, ctx.attr._setting[Value].value)
    return [DefaultInfo(files = depset([out]))]

subject = rule(
    implementation = _subject_impl,
    cfg = append,
    attrs = {"_setting": attr.label(default = "//$pkg:s")},
)
wrapper = rule(implementation = _impl, attrs = {"dep": attr.label(cfg = append)})
EOF
  cat > "$pkg/BUILD" <<EOF
load(":rules.bzl", "setting", "subject", "wrapper")
setting(name = "s", build_setting_default = "initial")
subject(name = "subject")
wrapper(name = "caller", dep = ":subject")
EOF
  local -r expression="//$pkg:all intersect //$pkg:subject"
  bazel cquery --output=label "$expression" > normal 2> "$TEST_log" || fail "ordinary cquery"
  assert_equals 1 "$(awk 'END { print NR }' normal)"
  bazel cquery --experimental_generate_hashes "$expression" > reference 2> "$TEST_log" \
    || fail "serial hashes"
  bazel cquery --experimental_generate_hashes --experimental_cquery_hash_workers=4 \
    "$expression" > parallel 2> "$TEST_log" || fail "parallel hashes"
  assert_equals 2 "$(awk 'END { print NR }' reference)"
  assert_equals 2 "$(cut -d' ' -f2 reference | sort -u | awk 'END { print NR }')"
  assert_equals 2 "$(cut -d' ' -f3 reference | sort -u | awk 'END { print NR }')"
  diff <(LC_ALL=C sort reference) <(LC_ALL=C sort parallel) || fail "different root digests"
}

function test_generate_hashes_rejects_dependency_filters() {
  local -r pkg=$FUNCNAME
  mkdir -p $pkg
  echo 'filegroup(name = "a")' > $pkg/BUILD

  bazel cquery --experimental_generate_hashes --notool_deps "//$pkg:a" > output \
    2> $TEST_log && fail "Expected failure"
  expect_log "can't be combined with --noimplicit_deps or --notool_deps"
}

function test_parallel_rule_catalog_preserves_rows_and_order() {
  local workspace
  workspace=$(mktemp -d "$TEST_TMPDIR/catalog.XXXXXXXX")
  workspaces+=("$workspace")
  cd "$workspace"
  setup_module_dot_bazel >/dev/null

  local -r pkg=$FUNCNAME
  local i workers
  mkdir -p "$pkg"
  echo 'fixture source' > "$pkg/source.txt"
  {
    # Force a spill even though each individual row fits in memory.
    echo 'long_tag = "x" * 10000'
    for (( i = 0; i < 257; i++ )); do
      printf 'filegroup(name = "rule_%03d", srcs = ["source.txt"], tags = [long_tag])\n' "$i"
    done
  } > "$pkg/BUILD.bazel"

  local -ar common=(
    --experimental_generate_hashes --experimental_cquery_hash_top_level
    --experimental_explicit_aspects --build_manual_tests
    --noproto:rule_inputs_and_outputs --proto:output_rule_attrs=tags
  )
  for workers in 1 4; do
    bazel cquery "${common[@]}" --experimental_cquery_hash_workers="$workers" \
      --experimental_cquery_rule_catalog="catalog-$workers.jsonl" '//...' \
      > "hashes-$workers" 2> "$TEST_log" || fail "catalog with $workers workers"
    assert_equals 257 "$(awk 'END { print NR }' "catalog-$workers.jsonl")"
  done
  diff catalog-1.jsonl catalog-4.jsonl || fail "parallel catalog changed rows"
  diff hashes-1 hashes-4 || fail "parallel hashing changed rows"
}

function test_exact_hash_roots_after_target_removal() {
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  cat > "$pkg/BUILD" <<'EOF'
filegroup(name = "keep", tags = ["manual"])
filegroup(name = "remove")
EOF
  cat > "$pkg/roots.txt" <<EOF
//$pkg:remove
//$pkg:keep
EOF
  local -a args=(
    --keep_going
    --experimental_generate_hashes
    --experimental_cquery_hash_top_level
    --target_pattern_file="$pkg/roots.txt"
  )
  bazel cquery "${args[@]}" > before 2> "$TEST_log" || fail "Expected success"
  assert_contains "^//$pkg:remove[[:space:]]" before
  assert_contains "^//$pkg:keep[[:space:]]" before

  echo 'filegroup(name = "keep", tags = ["manual"])' > "$pkg/BUILD"
  if bazel cquery "${args[@]}" > after 2> "$TEST_log"; then
    fail "Expected removed exact label to fail"
  fi
  expect_log "target 'remove' not declared in package '$pkg'"
  grep -v "^//$pkg:remove[[:space:]]" before > expected
  diff -u expected after || fail "Expected the surviving explicit root and its unchanged hash"
}

function test_exact_hash_stream_receipt_with_unknown_root() {
  local -r pkg=$FUNCNAME
  mkdir -p "$pkg"
  cat > "$pkg/defs.bzl" <<'EOF'
def _fail_impl(ctx):
    fail("intentional analysis failure")

fails_analysis = rule(implementation = _fail_impl)
EOF
  cat > "$pkg/BUILD" <<'EOF'
load(":defs.bzl", "fails_analysis")

filegroup(name = "café")
fails_analysis(name = "échec")
EOF
  cat > "$pkg/roots.txt" <<EOF
//$pkg:café
//$pkg:échec
EOF
  # The receipt includes the worker RC sources.
  echo "common --color=no" >> .bazelrc
  local -a args=(
    --keep_going
    --experimental_generate_hashes
    --experimental_cquery_hash_top_level
    --experimental_cquery_hash_stream_receipt
    --noline_terminator_null
    --invocation_id=11111111-1111-1111-1111-111111111111
  )

  if bazel cquery "${args[@]}" //... > full.tsv 2> "$TEST_log"; then
    fail "Expected the analysis failure"
  fi
  expect_log "intentional analysis failure"
  assert_contains "^# complete$" full.tsv

  if bazel cquery "${args[@]}" --target_pattern_file="$pkg/roots.txt" > scoped.tsv 2> "$TEST_log"; then
    fail "Expected the explicit root's analysis failure"
  fi
  expect_log "intentional analysis failure"
  assert_contains "^# bazel-configured-root-hashes-v1" scoped.tsv
  assert_contains "$(printf '^//%s:café\t' "$pkg")" scoped.tsv
  assert_equals "$(grep -F "//$pkg:café" full.tsv)" "$(grep -F "//$pkg:café" scoped.tsv)"
  assert_contains "$(printf '^//%s:échec\tnone\t\t$' "$pkg")" scoped.tsv
  assert_equals "# complete" "$(tail -n 1 scoped.tsv)"

  echo "//$pkg:missing" >> "$pkg/roots.txt"
  if bazel cquery "${args[@]}" --target_pattern_file="$pkg/roots.txt" > missing.tsv 2> "$TEST_log"; then
    fail "Expected the missing explicit root to fail loading"
  fi
  expect_log "target 'missing' not declared"
  assert_not_contains "^# complete$" missing.tsv
}

function test_hash_receipt_preserves_order_within_worker_rc_sections() {
  local -r pkg=$FUNCNAME left="$TEST_TMPDIR/left.rc" right="$TEST_TMPDIR/right.rc"
  mkdir -p "$pkg"
  echo 'filegroup(name = "root")' > "$pkg/BUILD"
  echo "//$pkg:root" > "$pkg/roots.txt"
  local -a query=(
    cquery "--target_pattern_file=$pkg/roots.txt"
    --experimental_generate_hashes --experimental_cquery_hash_top_level
    --experimental_cquery_hash_stream_receipt --noline_terminator_null
    --invocation_id=11111111-1111-1111-1111-111111111111
  )
  # One section per file lets us choose which section the launcher sends first.
  echo 'build --define=choice=left' > "$left"
  local section
  for section in common build; do
    echo "$section --define=choice=right" > "$right"
    bazel --bazelrc="$left" --bazelrc="$right" "${query[@]}" > left-first 2> "$TEST_log" \
      || fail "Expected successful cquery"
    bazel --bazelrc="$right" --bazelrc="$left" "${query[@]}" > right-first 2> "$TEST_log" \
      || fail "Expected successful cquery"
    if [[ "$section" == common ]]; then
      diff -u left-first right-first || fail "Swapping common and build sections changed the receipt"
    else
      assert_not_equals "$(head -n 1 left-first)" "$(head -n 1 right-first)"
    fi
  done
}

function test_hash_receipt_ignores_worker_bes_headers() {
  local -r pkg=$FUNCNAME rc="$TEST_TMPDIR/$FUNCNAME.bazelrc"
  mkdir -p "$pkg"
  touch "$pkg"/{on,off}
  cat > "$pkg/BUILD" <<'EOF'
config_setting(name = "enabled", define_values = {"--bes_header": "on"})
filegroup(name = "root", srcs = select({":enabled": ["on"], "//conditions:default": ["off"]}))
EOF
  echo "//$pkg:root" > "$pkg/roots.txt"
  local -a cmd=(
    bazel "--bazelrc=$rc" cquery "--target_pattern_file=$pkg/roots.txt"
    --experimental_generate_hashes --experimental_cquery_hash_top_level
    --experimental_cquery_hash_stream_receipt --noline_terminator_null
    --invocation_id=11111111-1111-1111-1111-111111111111
  )
  cat > "$rc" <<'EOF'
common:upload_bes --bes_header=x-ci-job-id=first
build --define --bes_header=off
EOF
  "${cmd[@]}" > first.tsv 2> "$TEST_log" || fail "Expected successful cquery"
  sed -i.bak 's/job-id=first/job-id=second/' "$rc"
  "${cmd[@]}" > second.tsv 2> "$TEST_log" || fail "Expected successful cquery"
  diff -u first.tsv second.tsv || fail "BES metadata changed the receipt or root"

  sed -i.bak 's/--bes_header=off/--bes_header=on/' "$rc"
  "${cmd[@]}" > enabled.tsv 2> "$TEST_log" || fail "Expected successful cquery"
  if [[ "$(head -n 1 second.tsv)" == "$(head -n 1 enabled.tsv)" ]]; then
    fail "The receipt omitted the effective --define value"
  fi
  if [[ "$(grep "^//$pkg:root" second.tsv)" == "$(grep "^//$pkg:root" enabled.tsv)" ]]; then
    fail "Expected a different configured root"
  fi
}

run_suite "${PRODUCT_NAME} configured query tests"
