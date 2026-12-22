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
#
# Empty test for platforms that don't need to run a particular test.

from absl.testing import absltest


class EmptyTest(absltest.TestCase):

  def testNothing(self):
    pass


if __name__ == '__main__':
  # Pass exit=False so Python 3.12+ unittest does not exit 5 on empty shards
  # under vendored absl-py 1.3.0.
  absltest.main(exit=False)
