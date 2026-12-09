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

"""Rust build rule wrappers that inject the `bazel::import!` prelude macro."""

load(
    "@rules_rust//rust:defs.bzl",
    _rust_binary = "rust_binary",
    _rust_library = "rust_library",
    _rust_test = "rust_test",
)

_PRELUDE_DEP = "//src/rust/prelude:bazel"

def _inject_prelude(kwargs):
    proc_macro_deps = kwargs.get("proc_macro_deps")
    if proc_macro_deps == None:
        kwargs["proc_macro_deps"] = [_PRELUDE_DEP]
    elif type(proc_macro_deps) == "list":
        if _PRELUDE_DEP not in proc_macro_deps:
            kwargs["proc_macro_deps"] = proc_macro_deps + [_PRELUDE_DEP]
    else:
        kwargs["proc_macro_deps"] = proc_macro_deps + [_PRELUDE_DEP]

def rust_binary(*, name, **kwargs):
    _inject_prelude(kwargs)
    _rust_binary(name = name, **kwargs)

def rust_library(*, name, **kwargs):
    _inject_prelude(kwargs)
    _rust_library(name = name, **kwargs)

def rust_test(*, name, **kwargs):
    _inject_prelude(kwargs)
    _rust_test(name = name, **kwargs)
