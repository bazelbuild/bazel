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

# WARNING:
# https://github.com/bazelbuild/bazel/issues/17713
# .bzl files in this package (tools/build_defs/repo) are evaluated
# in a Starlark environment without "@_builtins" injection, and must not refer
# to symbols associated with build/workspace .bzl files

"""Internal overlay materialization shared by the archive and Git repository rules."""

visibility("private")

def apply_overlay(ctx, root, overlay_dir):
    """Materializes and consumes an in-repository build overlay.

    Uses disjoint staging and the repository context's normal copy checks.
    Overlay files are non-executable, like ordinary Bazel configuration files.

    Args:
      ctx: The repository context.
      root: The materialized source root.
      overlay_dir: A relative directory inside root.
    """
    if not overlay_dir:
        return

    if (any([part.lower() in ("", ".", "..", ".git") for part in overlay_dir.split("/")]) or
        "\\" in overlay_dir or ":" in overlay_dir):
        fail("overlay_dir must be a relative repository directory: " + overlay_dir)
    source = root.get_child(overlay_dir)
    if not source.is_dir or source.realpath != root.realpath.get_child(overlay_dir):
        fail("overlay_dir must name an existing directory: " + overlay_dir)

    ctx._validate_overlay_tree(source)

    # Stage before consuming the source directory, which may overlap destination paths.
    names = {entry.basename.lower(): True for entry in root.readdir() + source.readdir()}
    staging_name = ".bazel_overlay"
    for _ in range(len(names) + 1):
        if staging_name not in names:
            break
        staging_name += "_"
    staging = root.get_child(staging_name)
    ctx.copy(source, staging, executable = False, watch_src = "no")
    ctx.delete(source)
    for entry in staging.readdir():
        ctx.copy(entry, root.get_child(entry.basename), executable = False, watch_src = "no")
    ctx.delete(staging)
