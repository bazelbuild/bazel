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

  def testInputsOfWorkerSandboxAreHardLinksWithoutSymlinks(self):
    self.createJavaProject()
    startup = '--nowindows_enable_symlinks'

    # With one worker, the second action reuses the sandbox of the first one.
    # --worker_sandboxing doesn't apply to multiplex workers.
    _, _, stderr = self.RunBazel([
        startup,
        'build',
        '--worker_sandboxing',
        '--noworker_multiplex',
        '--strategy=Javac=worker',
        '--worker_max_instances=Javac=1',
        '//foo:b',
    ])

    self.assertIn('2 worker', '\n'.join(stderr))
    _, stdout, _ = self.RunBazel([startup, 'info', 'output_base'])
    sandboxes = glob.glob(
        os.path.join(stdout[0], 'bazel-workers/*Javac*/_main')
    )
    self.assertLen(sandboxes, 1)
    # A tool of the worker, and a source file of the second request.
    for pattern in ['external/*/bin/java.exe', 'foo/B.java']:
      staged = glob.glob(os.path.join(sandboxes[0], pattern))
      self.assertLen(staged, 1)
      self.assertGreater(os.stat(staged[0]).st_nlink, 1)
      self.assertFalse(os.access(staged[0], os.W_OK))
      # The links are to a copy, so a worker that edits its input doesn't change
      # the original.
      path = os.path.relpath(staged[0], sandboxes[0])
      original = os.path.join(stdout[0], 'execroot/_main', path)
      self.assertFalse(os.path.samefile(staged[0], original))

  def testInputOfEarlierRequestHeldOpenByAllIdleWorkers(self):
    self.AddBazelDep('rules_java')
    self.ScratchFile(
        '.bazelrc',
        [
            'startup --nowindows_enable_symlinks',
            'common --strategy=HoldInput=worker',
            'common --worker_sandboxing=HoldInput=true',
            'common --worker_max_instances=HoldInput=2',
        ],
    )
    self.ScratchFile(
        'foo/defs.bzl',
        [
            (
                'load("@rules_java//java/common:java_common.bzl",'
                ' "java_common")'
            ),
            'def _hold_input_impl(ctx):',
            '    out = ctx.actions.declare_file(ctx.label.name + ".txt")',
            '    flags = ctx.actions.declare_file(ctx.label.name + ".flags")',
            '    args = [out.path]',
            '    if ctx.file.held:',
            '        args += [ctx.file.held.path, ctx.attr.meeting_dir]',
            r'    ctx.actions.write(flags, "\n".join(args))',
            '    jdk = ctx.attr._jdk[java_common.JavaRuntimeInfo]',
            '    ctx.actions.run(',
            '        executable = jdk.java_executable_exec_path,',
            '        arguments = [',
            '            "-cp",',
            '            ctx.file._jar.path,',
            '            "foo.Worker",',
            '            "@" + flags.path,',
            '        ],',
            '        inputs = [flags] + ctx.files.held + ctx.files.deps,',
            '        tools = depset([ctx.file._jar], transitive = [jdk.files]),',
            '        outputs = [out],',
            '        mnemonic = "HoldInput",',
            '        execution_requirements = {',
            '            "requires-worker-protocol": "json",',
            '            "supports-workers": "1",',
            '        },',
            '    )',
            '    return DefaultInfo(files = depset([out]))',
            'hold_input = rule(',
            '    implementation = _hold_input_impl,',
            '    attrs = {',
            '        "deps": attr.label_list(allow_files = True),',
            '        "held": attr.label(allow_single_file = True),',
            '        "meeting_dir": attr.string(),',
            '        "_jar": attr.label(',
            '            default = "//foo:worker",',
            '            cfg = "exec",',
            '            allow_single_file = True,',
            '        ),',
            '        "_jdk": attr.label(',
            '            default = "@rules_java//toolchains:current_java_runtime",',
            '            cfg = "exec",',
            '        ),',
            '    },',
            ')',
        ],
    )
    meeting_dir = self.ScratchDir('meeting_dir').replace('\\', '/')
    self.ScratchFile(
        'foo/BUILD',
        [
            'load("@rules_java//java:java_library.bzl", "java_library")',
            'load(":defs.bzl", "hold_input")',
            'java_library(',
            '    name = "worker",',
            '    srcs = ["Worker.java"],',
            ')',
            '[hold_input(',
            '    name = name,',
            '    held = "held.txt",',
            '    meeting_dir = "%s",' % meeting_dir,
            ') for name in ["a", "b"]]',
            # Runs when both workers are idle.
            'hold_input(',
            '    name = "same_input",',
            '    held = "held.txt",',
            '    meeting_dir = "%s",' % meeting_dir,
            '    deps = [":a", ":b"],',
            ')',
            'hold_input(',
            '    name = "c",',
            '    deps = [":same_input"],',
            ')',
        ],
    )
    self.ScratchFile('foo/held.txt', ['held'])
    self.ScratchFile(
        'foo/Worker.java',
        [
            'package foo;',
            'import java.io.File;',
            'import java.io.FileInputStream;',
            'import java.nio.file.Files;',
            'import java.nio.file.Path;',
            'import java.util.Scanner;',
            'import java.util.UUID;',
            'import java.util.regex.Matcher;',
            'import java.util.regex.Pattern;',
            'public class Worker {',
            '  private static final Pattern ARGUMENTS =',
            r'      Pattern.compile("\"arguments\":\\s*\\[\\s*\"([^\\]]*)\"\\s*\\]");',
            # Windows can't delete the file while this stream is open. That
            # isn't the case for a stream from Files.newInputStream.
            '  private static FileInputStream held;',
            '  public static void main(String[] unused) throws Exception {',
            '    String id = UUID.randomUUID().toString();',
            '    Scanner requests = new Scanner(System.in);',
            '    while (requests.hasNextLine()) {',
            '      Matcher matcher = ARGUMENTS.matcher(requests.nextLine());',
            '      if (!matcher.find()) throw new Exception("no arguments");',
            r'      String[] args = matcher.group(1).split("\"\\s*,\\s*\"");',
            '      if (args.length > 1) {',
            '        held = new FileInputStream(args[1]);',
            # Wait for the other request, so that it can't reuse this worker.
            '        File meetingDir = new File(args[2]);',
            '        new File(meetingDir, id).createNewFile();',
            '        long start = System.nanoTime();',
            '        while (meetingDir.list().length < 2) {',
            '          if (System.nanoTime() - start > 120_000_000_000L) {',
            '            throw new Exception("the other request did not start");',
            '          }',
            '          Thread.sleep(10);',
            '        }',
            '      }',
            '      Files.writeString(Path.of(args[0]), id);',
            r'      System.out.println("{\"exitCode\": 0}");',
            '    }',
            '  }',
            '}',
        ],
    )

    self.RunBazel(['build', '//foo:c'])

    # An unchanged input can stay, so that ":same_input" doesn't need a new
    # worker.
    holding_workers = os.listdir(meeting_dir)
    self.assertLen(holding_workers, 2)
    with open(self.Path('bazel-bin/foo/c.txt')) as f:
      self.assertNotIn(f.read(), holding_workers)
    # The file of the earlier request is the reason, not one of the worker's
    # own files.
    _, stdout, _ = self.RunBazel(['info', 'server_log'])
    with open(stdout[0], encoding='utf-8', errors='replace') as f:
      server_log = f.read()
    self.assertEqual(server_log.count('Replacing HoldInput worker'), 1)
    self.assertIn('held.txt (Permission denied)', server_log)


if __name__ == '__main__':
  absltest.main()
