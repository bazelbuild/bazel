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
import shutil
import stat
import subprocess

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

  def testRunfilesTreesShareCopiesWithoutSymlinks(self):
    self.ScratchFile('.bazelrc', ['startup --nowindows_enable_symlinks'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'local_repository = use_repo_rule('
                '"@bazel_tools//tools/build_defs/repo:local.bzl", '
                '"local_repository")'
            ),
            'local_repository(name = "ext", path = "ext")',
        ],
    )
    self.ScratchFile('ext/REPO.bazel')
    self.ScratchFile('ext/BUILD', ['exports_files(["tool.exe"])'])
    tool = self.Path('ext/tool.exe')
    shutil.copyfile(r'C:\Windows\System32\cmd.exe', tool)
    self.ScratchFile(
        'defs.bzl',
        [
            'def _tree_impl(ctx):',
            '    exe = ctx.actions.declare_file(ctx.label.name + ".bat")',
            '    ctx.actions.write(exe, "", is_executable = True)',
            '    return DefaultInfo(',
            '        executable = exe,',
            '        runfiles = ctx.runfiles(ctx.files.data),',
            '    )',
            '',
            'tree = rule(',
            '    implementation = _tree_impl,',
            '    attrs = {"data": attr.label_list(allow_files = True)},',
            '    executable = True,',
            ')',
        ],
    )
    self.ScratchFile(
        'BUILD',
        [
            'load(":defs.bzl", "tree")',
            'genrule(',
            '    name = "gen",',
            '    srcs = ["src.txt"],',
            '    outs = ["gen.txt"],',
            '    cmd_bat = "copy $< $@",',
            ')',
            '[',
            '    tree(',
            '        name = name,',
            '        data = ["src.txt", ":gen.txt", "@ext//:tool.exe"],',
            '    )',
            '    for name in ["a", "b"]',
            ']',
        ],
    )
    self.ScratchFile('src.txt', ['old'])
    build = ['build', '--enable_runfiles']
    self.RunBazel(build + ['//:a', '//:b'])

    def Runfile(tree, path):
      return self.Path('bazel-bin/%s.bat.runfiles/%s' % (tree, path))

    tool_path = '+local_repository+ext/tool.exe'
    for path, original in [
        ('_main/gen.txt', self.Path('bazel-bin/gen.txt')),
        (tool_path, tool),
    ]:
      a = Runfile('a', path)
      self.assertTrue(os.path.samefile(a, Runfile('b', path)), path)
      self.assertFalse(os.access(a, os.W_OK), path)
      # A program that changes its runfile doesn't change the original.
      self.assertFalse(os.path.samefile(a, original), path)
      self.assertEqual(os.stat(original).st_nlink, 1, path)
    self.assertTrue(os.access(tool, os.W_OK))
    # Tests may edit source files of the main repository in their runfiles.
    self.assertEqual(os.stat(Runfile('a', '_main/src.txt')).st_nlink, 1)
    self.assertTrue(os.access(Runfile('a', '_main/src.txt'), os.W_OK))

    # A tree can be updated while a program from another tree is running.
    self.ScratchFile('src.txt', ['new'])
    with open(tool, 'ab') as f:
      f.write(b'new')
    with subprocess.Popen(
        [Runfile('a', tool_path), '/d', '/q', '/k'],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
    ) as process:
      try:
        self.RunBazel(build + ['//:b'])
        self.assertIsNone(process.poll())
      finally:
        process.communicate(b'exit\r\n')
    self.AssertFileContentContains(Runfile('b', '_main/gen.txt'), 'new')
    with open(Runfile('b', tool_path), 'rb') as f:
      self.assertTrue(f.read().endswith(b'new'))

    # The update deleted links to read-only files, which must stay read-only.
    self.assertFalse(
        os.stat(Runfile('a', tool_path)).st_mode & stat.S_IWRITE
    )

    self.RunBazel(build + ['//:a'])
    self.assertTrue(
        os.path.samefile(Runfile('a', tool_path), Runfile('b', tool_path))
    )


if __name__ == '__main__':
  absltest.main()
