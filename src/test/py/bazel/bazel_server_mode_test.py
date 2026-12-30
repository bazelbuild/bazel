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

import os
import subprocess

from absl.testing import absltest
from src.test.py.bazel import test_base


class BazelServerModeTest(test_base.TestBase):

  def testBazelServerMode(self):
    self.ScratchFile('MODULE.bazel')

    _, stdout, _ = self.RunBazel(['info', 'server_pid'])
    pid1 = stdout[0]
    _, stdout, _ = self.RunBazel(['info', 'server_pid'])
    pid2 = stdout[0]
    self.assertEqual(pid1, pid2)

  def testBazelServerModeStressTest(self):
    self.ScratchFile('MODULE.bazel')

    last_pid = None
    for _ in range(10):
      _, stdout, _ = self.RunBazel(
          ['--ignore_all_rc_files', 'info', 'server_pid']
      )
      new_pid = stdout[0]
      if last_pid is not None:
        self.assertEqual(last_pid, new_pid)
      last_pid = new_pid

  def testNewServerReadsFileItsClientInherited(self):
    if self.IsWindows():
      self.skipTest('there is no /dev/fd on Windows')
    self.ScratchFile('MODULE.bazel')
    self.ScratchFile('BUILD.bazel', ['filegroup(name = "queried")'])
    self.RunBazel(['shutdown'])

    # What a shell does for --query_file=<(echo //:queried).
    read_fd, write_fd = os.pipe()
    try:
      os.write(write_fd, b'//:queried')
      os.close(write_fd)
      result = subprocess.run(
          [
              self.Rlocation('io_bazel/src/bazel'),
              '--bazelrc=' + self._test_bazelrc,
              'query',
              '--query_file=/dev/fd/%d' % read_fd,
          ],
          cwd=self._test_cwd,
          env=self._EnvMap(),
          pass_fds=[read_fd],
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
      )
    finally:
      os.close(read_fd)
    self.assertEqual(
        result.returncode, 0, result.stderr.decode(errors='replace')
    )
    self.assertEqual(result.stdout.decode().split(), ['//:queried'])


if __name__ == '__main__':
  absltest.main()
