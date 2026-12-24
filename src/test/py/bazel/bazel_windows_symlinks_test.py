# Copyright 2019 The Bazel Authors. All rights reserved.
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

import os

from absl.testing import absltest
from src.test.py.bazel import test_base


class BazelWindowsSymlinksTest(test_base.TestBase):

  def createProjectFiles(self):
    self.ScratchFile(
        'foo/BUILD',
        [
            'genrule(',
            '    name = "x",',
            '    srcs = ["sample"],',
            '    outs = ["link"],',
            '    tools = ["sym.bat"],',
            '    cmd = "$(location sym.bat) $< $@",',
            ')',
            'genrule(',
            '    name = "y",',
            '    outs = ["dangling-link"],',
            '    tools = ["sym.bat"],',
            '    cmd = "$(location sym.bat) does-not-exist $@",',
            ')',
        ],
    )
    self.ScratchFile(
        'foo/sym.bat', [
            '@set IN=%1',
            '@set OUT=%2',
            r'@mklink %OUT:/=\% %cd%\%IN:/=\%',
        ],
        executable=True)
    self.ScratchFile('foo/sample', [
        'sample',
    ])

  def testWindowsSymlinkedOutput(self):
    self.createProjectFiles()
    self.RunBazel(['build', '//foo:x'])
    exit_code, _, stderr = self.RunBazel(
        ['build', '//foo:y'], allow_failure=True
    )
    self.AssertNotExitCode(exit_code, 0, stderr)

    if not any(['is a dangling symbolic link' in l for l in stderr]):
      self.fail('FAIL:\n | stderr:\n | %s' % '\n | '.join(stderr))

  def testTargetPathToExistingFile(self):
    self.ScratchFile(
        'foo/defs.bzl',
        [
            'def _link_impl(ctx):',
            '    link = ctx.actions.declare_symlink(ctx.label.name)',
            '    ctx.actions.symlink(',
            '        output = link,',
            '        target_path = ctx.attr.target_path,',
            '    )',
            '    return DefaultInfo(files = depset([link]))',
            'link = rule(',
            '    implementation = _link_impl,',
            '    attrs = {"target_path": attr.string()},',
            ')',
        ],
    )
    target = self.ScratchFile('foo/sample', ['sample'])
    self.ScratchFile(
        'foo/BUILD',
        [
            'load(":defs.bzl", "link")',
            'link(',
            '    name = "link",',
            '    target_path = "%s",' % target.replace('\\', '/'),
            ')',
        ],
    )
    # The target isn't an input of the action, so the output must be a link even
    # if the target already exists.
    self.RunBazel(['build', '//foo:link'])
    link = self.Path('bazel-bin/foo/link')
    self.AssertPathIsSymlink(link)
    self.assertTrue(os.readlink(link).endswith('\\foo\\sample'))


if __name__ == '__main__':
  absltest.main()
