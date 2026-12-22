# Lint as: python3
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

import unittest

from scripts.docs import mdx_fixes


class MdxFixesAnchorTest(unittest.TestCase):

  def test_hash_prefixed_anchors_rewritten(self):
    md = (
        "---\n"
        "title: 'Example'\n"
        "---\n\n"
        "## Overview {:#overview}\n\n"
        "### Details {: #details }\n\n"
        "* [Tool](https://example.com){:#install-tool}\n\n"
        "Adjacent {:#first}{:#second}\n"
    )
    actual = mdx_fixes.apply(md)
    self.assertIn("## Overview {#overview}", actual)
    self.assertIn("### Details {#details}", actual)
    self.assertIn("* [Tool](https://example.com){#install-tool}", actual)
    self.assertIn("Adjacent {#first}{#second}", actual)

  def test_heading_anchors_missing_hash_rewritten(self):
    md = (
        "---\n"
        "title: 'Example'\n"
        "---\n\n"
        "#### `--flag` {:experimental-extra-action-top-level-only}\n\n"
        "#### `--interval=<var>n</var>` {:progress-report-interval}\n\n"
        "#### Java tests? {:qux-tests}\n\n"
        "#### `--deleted_packages` {:flag--deleted_packages}\n\n"
        "### REPO.bazel file {:repo.bazel}\n\n"
        "## Spaced {: spaced-id }\n"
    )
    actual = mdx_fixes.apply(md)
    self.assertIn(
        "#### `--flag` {#experimental-extra-action-top-level-only}", actual
    )
    self.assertIn(
        "#### `--interval=n` {#progress-report-interval}", actual
    )
    self.assertIn("#### Java tests? {#qux-tests}", actual)
    self.assertIn("#### `--deleted_packages` {#flag--deleted_packages}", actual)
    self.assertIn("### REPO.bazel file {#repo.bazel}", actual)
    self.assertIn("## Spaced {#spaced-id}", actual)

  def test_non_anchor_braces_not_rewritten_as_anchors(self):
    md = (
        "---\n"
        "title: 'Example'\n"
        "---\n\n"
        "## External {: .external}\n\n"
        "#### Using `{:d}`\n\n"
        "## Attributes {:foo=bar}\n\n"
        "```python\n"
        'print("{:d}".format(42))\n'
        'format!("{:p}", ptr)\n'
        "```\n"
    )
    actual = mdx_fixes.apply(md)
    self.assertIn("## External\n", actual)
    self.assertNotIn("{#.external}", actual)
    self.assertIn("#### Using `{:d}`", actual)
    self.assertIn("## Attributes {:foo=bar}", actual)
    self.assertIn('print("{:d}".format(42))', actual)
    self.assertIn('format!("{:p}", ptr)', actual)


if __name__ == "__main__":
  unittest.main()
