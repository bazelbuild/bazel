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

import glob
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

  def createJavaProject(self):
    self.ScratchFile('MODULE.bazel')
    self.AddBazelDep('rules_java')
    self.ScratchFile(
        'foo/BUILD',
        [
            'load("@rules_java//java:java_library.bzl", "java_library")',
            'java_library(',
            '    name = "a",',
            '    srcs = ["A.java"],',
            ')',
            'java_library(',
            '    name = "b",',
            '    srcs = ["B.java"],',
            '    deps = [":a"],',
            ')',
        ],
    )
    self.ScratchFile('foo/A.java', ['package foo; class A {}'])
    self.ScratchFile('foo/B.java', ['package foo; class B extends A {}'])

  def runBazelWithSymlinks(self, args):
    # A server with other startup options would delete the worker sandboxes.
    return self.RunBazel(['--windows_enable_symlinks'] + args)

  def buildInWorkerSandbox(self, target):
    # With one worker, the second action reuses the sandbox while the JVM has
    # files in it open. --worker_sandboxing doesn't apply to multiplex workers.
    _, _, stderr = self.runBazelWithSymlinks([
        'build',
        '--worker_sandboxing',
        '--noworker_multiplex',
        '--strategy=Javac=worker',
        '--worker_max_instances=Javac=1',
        target,
    ])
    return '\n'.join(stderr)

  def getJdkOfWorker(self):
    """Returns the directory that the only Javac worker's JDK is staged in."""
    _, stdout, _ = self.runBazelWithSymlinks(['info', 'output_base'])
    # Only the JDK that the worker runs from has a java.exe. The sandbox also
    # has the lib/modules of the JDK that Javac compiles against, which is an
    # ordinary input and stays a symlink.
    java_binaries = glob.glob(
        os.path.join(
            stdout[0], 'bazel-workers/*Javac*/_main/external/*/bin/java.exe'
        )
    )
    self.assertLen(java_binaries, 1)
    return os.path.dirname(os.path.dirname(java_binaries[0]))

  def testJavacWorkerStartsInWorkerSandbox(self):
    self.createJavaProject()

    self.assertIn('2 worker', self.buildInWorkerSandbox('//foo:b'))

    # On Windows Server 2022 the JVM also starts if lib/modules is a symlink, so
    # check how it was staged.
    jdk = self.getJdkOfWorker()
    modules = os.path.join(jdk, 'lib', 'modules')
    self.assertTrue(os.path.isfile(modules), modules)
    self.assertFalse(self.IsReparsePoint(modules), modules)
    # A hard link changes the change time of the source file, so other files
    # stay symlinks.
    self.AssertPathIsSymlink(os.path.join(jdk, 'bin', 'java.exe'))

  def testWorkerStartsIfSandboxOfEarlierServerCannotBeDeleted(self):
    self.createJavaProject()
    self.assertIn('1 worker', self.buildInWorkerSandbox('//foo:a'))
    modules = os.path.join(self.getJdkOfWorker(), 'lib', 'modules')
    # Python's open() doesn't let others delete the file, like a virus scanner
    # or a process that outlived the server.
    with open(modules, 'rb'):
      self.runBazelWithSymlinks(['shutdown'])
      self.assertTrue(os.path.exists(modules), modules)

      # The first worker of the next server would have the same ID.
      self.ScratchFile('foo/A.java', ['package foo; class A { int i; }'])
      stderr = self.buildInWorkerSandbox('//foo:a')
      self.assertIn('Could not delete old worker directories (1)', stderr)
      self.assertIn('1 worker', stderr)
      self.assertTrue(os.path.exists(modules), modules)


if __name__ == '__main__':
  absltest.main()
