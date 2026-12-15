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
"""Whether @bazel_tools//tools/python:toolchain_type is an alias of the type in rules_python."""

load("@bazel_features//:features.bzl", "bazel_features")
load("@rules_python//python:features.bzl", rules_python_features = "features")

def _rules_python_defines_toolchain_type(version):
    """Whether rules_python of the given version defines //python:toolchain_type.

    rules_python 1.9.3 and 2.5.2 define it if bazel_features.rules._toolchain_type_in_rules_python
    is enabled. Earlier versions, including 2.0.0 to 2.5.1, always alias it to the type in
    @bazel_tools.
    """
    if not version:
        # Not a release archive, e.g. a git_override.
        return True
    parts = version.split("-")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].startswith("g"):
        # An archive of a commit after a release, versioned by `git describe`.
        return True
    release = [int(s) for s in parts[0].split(".")]
    if release[0] == 1:
        return release >= [1, 9, 3]
    return release >= [2, 5, 2]

TOOLCHAIN_TYPE_IN_RULES_PYTHON = (
    bazel_features.rules._toolchain_type_in_rules_python and
    _rules_python_defines_toolchain_type(rules_python_features.version)
)
