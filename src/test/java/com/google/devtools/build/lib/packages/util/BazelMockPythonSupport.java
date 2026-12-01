// Copyright 2018 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.devtools.build.lib.packages.util;

import static com.google.devtools.build.lib.rules.python.PythonTestUtils.getPyLoad;
import static java.lang.Integer.MAX_VALUE;

import com.google.devtools.build.lib.analysis.Runfiles;
import com.google.devtools.build.lib.bazel.rules.python.BazelPyBuiltins;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.IOException;

/** Mock python support in Bazel. */
public final class BazelMockPythonSupport extends MockPythonSupport {

  public static final BazelMockPythonSupport INSTANCE = new BazelMockPythonSupport();

  private BazelMockPythonSupport() {}

  private static void addTool(MockToolsConfig config, String toolRelativePath) throws IOException {
    config.create(
        TestConstants.TOOLS_REPOSITORY_SCRATCH + toolRelativePath,
        ResourceLoader.readFromResources(TestConstants.BAZEL_REPO_PATH + toolRelativePath));
  }

  @Override
  public void setup(MockToolsConfig config) throws IOException {
    addTool(config, "tools/python/python_version.bzl");
    addTool(config, "tools/python/toolchain.bzl");
    addTool(config, "tools/python/python_bootstrap_template.txt");

    config.create(
        TestConstants.TOOLS_REPOSITORY_SCRATCH + "tools/python/BUILD",
        "package(default_visibility=['//visibility:public'])",
        getPyLoad("py_runtime"),
        getPyLoad("py_runtime_pair"),
        "load(':python_version.bzl', 'define_python_version_flag')",
        "define_python_version_flag(",
        "    name = 'python_version',",
        ")",
        "config_setting(",
        "    name = 'PY2',",
        "    flag_values = {':python_version': 'PY2'},",
        ")",
        "config_setting(",
        "    name = 'PY3',",
        "    flag_values = {':python_version': 'PY3'},",
        ")",
        "toolchain_type(name = 'toolchain_type')",
        "constraint_setting(name = 'py2_interpreter_path')",
        "constraint_setting(name = 'py3_interpreter_path')",
        "py_runtime(",
        "    name = 'py3_interpreter',",
        "    interpreter_path = '/usr/bin/mockpython3',",
        "    python_version = 'PY3',",
        ")",
        "py_runtime_pair(",
        "    name = 'default_py_runtime_pair',",
        "    py3_runtime = ':py3_interpreter',",
        ")",
        "toolchain(",
        "    # The Python workspace suffix looks to register a toolchain of this name.",
        "    name = 'autodetecting_toolchain',",
        "    toolchain = ':default_py_runtime_pair',",
        "    toolchain_type = ':toolchain_type',",
        ")",
        "exports_files(['precompile.py', 'python_bootstrap_template.txt'])");

    // Copies and mock rules_python from real @rules_python
    com.google.devtools.build.runfiles.Runfiles runfiles =
        com.google.devtools.build.runfiles.Runfiles.preload().withSourceRepository("");
    PathFragment path = PathFragment.create(runfiles.rlocation("rules_python/python/defs.bzl"));
    config.copyDirectory(
        path.getParentDirectory().getParentDirectory(), "rules_python_workspace", MAX_VALUE, true);

    config.overwrite(
        "rules_python_workspace/python/BUILD",
        "alias(name = 'toolchain_type', actual = '@bazel_tools//tools/python:toolchain_type')",
        "toolchain_type(name = 'exec_tools_toolchain_type')");
    config.overwrite("rules_python_workspace/MODULE.bazel", "module(name = 'rules_python')");
    config.overwrite(
        "rules_python_workspace/python/private/BUILD",
        "load('@bazel_skylib//rules:common_settings.bzl', 'bool_setting')",
        "load('@rules_python//python:py_library.bzl', 'py_library')",
        "filegroup(name = 'stage2_bootstrap_template', srcs = ['stage2_bootstrap_template.py'])",
        "filegroup(name = 'zip_main_template', srcs = ['zip_main_template.py'])",
        "filegroup(name = 'bootstrap_template', srcs = ['python_bootstrap_template.txt'])",
        "filegroup(name = 'site_init_template', srcs = ['site_init_template.py'])",
        "alias(name = 'build_data_writer', actual = select({",
        "    '@platforms//os:windows': ':build_data_writer.ps1',",
        "    '//conditions:default': ':build_data_writer.sh',",
        "}),",
        "    visibility = ['//visibility:public'])",
        "filegroup(name = 'uncachable_version_file', srcs = ['uncachable_version_file.txt'],",
        "    visibility = ['//visibility:public'])",
        "py_library(name = 'empty', visibility = ['//visibility:public'])",
        "alias(name = 'debugger_if_target_config', actual = ':empty',",
        "    visibility = ['//visibility:public'])",
        "bool_setting(name = 'visible_for_testing', build_setting_default = False)",
        "filegroup(name = 'py_test_main_validator')");
    config.create("rules_python_workspace/python/private/uncachable_version_file.txt");
    config.overwrite(
        "rules_python_workspace/python/private/mock_executable.bzl",
        "def _mock_executable_impl(ctx):",
        "    executable = ctx.actions.declare_file(ctx.label.name)",
        "    ctx.actions.symlink(",
        "        output = executable,",
        "        target_file = ctx.file.src,",
        "        is_executable = True,",
        "    )",
        "    return [DefaultInfo(",
        "        executable = executable,",
        "        files = depset([executable]),",
        "        runfiles = ctx.runfiles(files = [executable]),",
        "    )]",
        "",
        "mock_executable = rule(",
        "    implementation = _mock_executable_impl,",
        "    executable = True,",
        "    attrs = {'src': attr.label(allow_single_file = True, mandatory = True)},",
        ")");
    config.overwrite(
        "rules_python_workspace/tools/zipapp/BUILD.bazel",
        "load('//python/private:mock_executable.bzl', 'mock_executable')",
        "mock_executable(name = 'exe_zip_maker', src = 'exe_zip_maker.sh',",
        "    visibility = ['//visibility:public'])");
    config.overwrite(
        "rules_python_workspace/tools/zipapp/exe_zip_maker.sh", "#!/bin/sh", "exit 0");
    config.overwrite("rules_python_workspace/python/private/common/BUILD");
    config.overwrite("rules_python_workspace/python/private/pypi/BUILD");
    config.overwrite(
        "rules_python_workspace/python/private/zipapp/BUILD",
        "filegroup(",
        "    name = 'zip_main_template',",
        "    srcs = ['zip_main_template.py'],",
        "    visibility = ['//visibility:public'],",
        ")");
    config.overwrite(
        "rules_python_workspace/python/config_settings/BUILD.bazel",
        "load('@bazel_skylib//rules:common_settings.bzl', 'string_flag', 'bool_flag')",
        "load('@rules_python//python/private:flags.bzl', rp_string_flag = 'string_flag')",
        "string_flag(name = 'python_version', build_setting_default = '3.11')",
        "string_flag(name = 'precompile', build_setting_default = 'auto')",
        "string_flag(name = 'py_freethreaded', build_setting_default = 'no')",
        "string_flag(name = 'add_srcs_to_runfiles', build_setting_default = 'auto')",
        "string_flag(name = 'pyc_collection', build_setting_default = 'disabled')",
        "string_flag(name = 'precompile_source_retention', build_setting_default = 'auto')",
        "rp_string_flag(name = 'bootstrap_impl', build_setting_default = 'system_python', ",
        "    values = ['system_python'])",
        "label_flag(name = 'debugger', build_setting_default = '//python/private:empty')",
        "string_flag(name = 'venvs_use_declare_symlink', build_setting_default = 'yes')",
        "string_flag(name = 'venv', build_setting_default = 'auto')",
        "string_flag(name = 'precompile_add_to_runfiles', build_setting_default = 'always')",
        "string_flag(name = 'pyi_deps_to_runfiles', build_setting_default = 'auto')",
        "string_flag(name = 'py_pbs_distribution', build_setting_default = 'auto')",
        "string_flag(name = 'validate_test_main', build_setting_default = 'auto')",
        "string_flag(name = 'exec_tools_toolchain', build_setting_default = 'yes')",
        "label_flag(name = 'pip_env_marker_config', build_setting_default ="
            + " ':_pip_env_marker_default_config')",
        "string_flag(name = 'pip_whl', build_setting_default = 'auto')",
        "string_flag(name = 'pip_whl_glibc_version', build_setting_default = '')",
        "string_flag(name = 'pip_whl_muslc_version', build_setting_default = '')",
        "string_flag(name = 'pip_whl_osx_arch', build_setting_default = '')",
        "string_flag(name = 'pip_whl_osx_version', build_setting_default = '')",
        "string_flag(name = 'py_linux_libc', build_setting_default = '')",
        "string_flag(name = 'venvs_site_packages', build_setting_default = 'no')",
        "bool_flag(name = 'experimental_python_import_all_repositories', build_setting_default ="
            + " True)",
        "bool_flag(name = 'build_python_zip', build_setting_default = False)",
        "bool_flag(name = 'incompatible_default_to_explicit_init_py', build_setting_default ="
            + " True)",
        "string_flag(name = 'python_path', build_setting_default = 'python')");
    config.overwrite("rules_python_workspace/python/private/python_bootstrap_template.txt");
    config.overwrite("rules_python_workspace/tools/build_defs/python/private/BUILD");
    config.overwrite("rules_python_workspace/tools/launcher/BUILD", "filegroup(name = 'launcher')");
    config.overwrite(
        "rules_python_workspace/python/bin/BUILD",
        "label_flag(name = 'python_src', build_setting_default = '//python:none')");

    config.create(
        "rules_python_internal_workspace/MODULE.bazel", "module(name = 'rules_python_internal')");
    config.create("rules_python_internal_workspace/BUILD");
    config.create(
        "rules_python_internal_workspace/rules_python_config.bzl",
        "config = struct(",
        "    build_python_zip_default = False,",
        "    supports_whl_extraction = True,",
        "    enable_pystar = True,",
        "    enable_deprecation_warnings = False,",
        "    extract_needs_chmod = False,",
        "    bazel_8_or_later = True,",
        "    bazel_9_or_later = True,",
        "    bazel_10_or_later = True,",
        "    BuiltinPyInfo = None,",
        "    BuiltinPyRuntimeInfo = None,",
        "    BuiltinPyCcLinkParamsProvider = None,",
        "    modules_using_explicit_initpy = {},",
        "    tool_deps_dev_only = True,",
        "    toolchain_type_in_rules_python = False,",
        ")");

    config.create(
        "rules_python_internal_workspace/py_internal.bzl",
        "load('@rules_python//tools/build_defs/python/private:py_internal_renamed.bzl',"
            + " 'py_internal_renamed')",
        "py_internal_impl = py_internal_renamed");
    config.create(
        "rules_python_internal_workspace/extra_transition_settings.bzl",
        "EXTRA_TRANSITION_SETTINGS = []");
  }

  @Override
  public Runfiles.EmptyFilesSupplier getEmptyRunfilesSupplier() {
    return BazelPyBuiltins.GET_INIT_PY_FILES;
  }
}
