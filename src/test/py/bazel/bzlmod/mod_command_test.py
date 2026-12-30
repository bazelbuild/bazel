# pylint: disable=g-backslash-continuation
# Copyright 2022 The Bazel Authors. All rights reserved.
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
"""Tests the mod command."""

import json
import os
import re
import tempfile
from typing import Dict, List, Optional, Union
from absl.testing import absltest
from src.test.py.bazel import test_base
from src.test.py.bazel.bzlmod.test_utils import BazelRegistry
from src.test.py.bazel.bzlmod.test_utils import scratchFile


class ModCommandTest(test_base.TestBase):
  """Test class for the mod command."""

  def setUp(self):
    test_base.TestBase.setUp(self)
    self.registries_work_dir = tempfile.mkdtemp(dir=self._test_cwd)
    self.main_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'main')
    )
    self.main_registry.start()
    self.main_registry.setModuleBasePath('projects')
    self.projects_dir = self.main_registry.projects
    self.maxDiff = None  # there are some long diffs in this test

    self.ScratchFile(
        '.bazelrc',
        [
            # In ipv6 only network, this has to be enabled.
            # 'startup --host_jvm_args=-Djava.net.preferIPv6Addresses=true',
            'mod --registry=' + self.main_registry.getURL(),
            # We need to have BCR here to make sure built-in modules like
            # bazel_tools can work.
            'mod --registry=https://bcr.bazel.build',
            # Disable yanked version check so we are not affected BCR changes.
            'mod --allow_yanked_versions=all',
            # Make sure Bazel CI tests pass in all environments
            'mod --charset=ascii',
        ],
    )

    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "my_project", version = "1.0")',
            '',
            'bazel_dep(name = "foo", version = "1.0", repo_name = "foo1")',
            'bazel_dep(name = "foo", version = "2.0", repo_name = "foo2")',
            'bazel_dep(name = "ext", version = "1.0")',
            'bazel_dep(name = "ext2", version = "1.0")',
            'multiple_version_override(',
            '  module_name= "foo",',
            '  versions = ["1.0", "2.0"],',
            ')',
            'ext = use_extension("@ext//:ext.bzl", "ext")',
            'use_repo(ext, myrepo="repo1")',
            'ext2 = use_extension("@ext2//:ext.bzl", "ext")',
            'ext2.dep(name="repo1")',
            'use_repo(ext2, myrepo2="repo1")',
        ],
    )
    self.main_registry.createShModule(
        'foo',
        '1.0',
        {'bar': '1.0', 'ext': '1.0'},
        {'bar': 'bar_from_foo1'},
        extra_module_file_contents=[
            'my_ext = use_extension("@ext//:ext.bzl", "ext")',
            'my_ext.dep(name="repo1")',
            'my_ext.dep(name="repo2")',
            'my_ext.dep(name="repo5")',
            'use_repo(my_ext, my_repo1="repo1")',
        ],
    )
    self.main_registry.createShModule(
        'foo',
        '2.0',
        {'bar': '2.0', 'ext': '1.0'},
        {'bar': 'bar_from_foo2', 'ext': 'ext_mod'},
        extra_module_file_contents=[
            'my_ext = use_extension("@ext_mod//:ext.bzl", "ext")',
            'my_ext.dep(name="repo4")',
            'use_repo(my_ext, my_repo3="repo3", my_repo4="repo4")',
        ],
    )
    self.main_registry.createShModule('bar', '1.0', {'ext': '1.0'})
    self.main_registry.createShModule(
        'bar',
        '2.0',
        {'ext': '1.0', 'ext2': '1.0'},
        extra_module_file_contents=[
            'my_ext = use_extension("@ext//:ext.bzl", "ext")',
            'my_ext.dep(name="repo3")',
            'use_repo(my_ext, my_repo3="repo3")',
            'my_ext2 = use_extension("@ext2//:ext.bzl", "ext")',
            'my_ext2.dep(name="repo3")',
            'use_repo(my_ext2, my_repo2="repo3")',
            (
                'http_file ='
                ' use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl",'
                ' "http_file")'
            ),
            (
                'http_file(name="file", url="https://example.com/",'
                ' integrity="sha256-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN/20=")'
            ),
        ],
    )

    ext_src = [
        'def _data_repo_impl(ctx): ctx.file("BUILD")',
        'data_repo = repository_rule(_data_repo_impl,',
        '  attrs={"data":attr.string()},',
        ')',
        'def _ext_impl(ctx):',
        '  deps = {dep.name: 1 for mod in ctx.modules for dep in mod.tags.dep}',
        '  if "fail" in deps:',
        '    fail("ext failed")',
        '  for dep in deps:',
        '    data_repo(name=dep, data="requested repo")',
        'ext=module_extension(_ext_impl,',
        '  tag_classes={"dep":tag_class(attrs={"name":attr.string()})},',
        ')',
    ]

    self.main_registry.createLocalPathModule('ext', '1.0', 'ext')
    scratchFile(self.projects_dir.joinpath('ext', 'BUILD'))
    scratchFile(self.projects_dir.joinpath('ext', 'ext.bzl'), ext_src)
    self.main_registry.createLocalPathModule('ext2', '1.0', 'ext2')
    scratchFile(self.projects_dir.joinpath('ext2', 'BUILD'))
    scratchFile(self.projects_dir.joinpath('ext2', 'ext.bzl'), ext_src)

  def tearDown(self):
    self.main_registry.stop()
    test_base.TestBase.tearDown(self)

  def testGraph(self):
    _, stdout, _ = self.RunBazel(['mod', 'graph'], rstrip=True)
    self.assertListEqual(
        stdout,
        [
            '<root> (my_project@1.0)',
            '|___ext@1.0',
            '|___ext2@1.0',
            '|___foo@1.0',
            '|   |___ext@1.0 (*)',
            '|   |___bar@2.0',
            '|       |___ext@1.0 (*)',
            '|       |___ext2@1.0 (*)',
            '|___foo@2.0',
            '    |___bar@2.0 (*)',
            '    |___ext@1.0 (*)',
            '',
        ],
        'wrong output in graph query',
    )

  def testGraphWithExtensions(self):
    _, stdout, _ = self.RunBazel(
        ['mod', 'graph', '--extension_info=all'], rstrip=True
    )
    self.assertListEqual(
        stdout,
        [
            '<root> (my_project@1.0)',
            '|___$@@ext+//:ext.bzl%ext',
            '|   |___repo1',
            '|   |...repo2',
            '|   |...repo5',
            '|___$@@ext2+//:ext.bzl%ext',
            '|   |___repo1',
            '|___ext@1.0',
            '|___ext2@1.0',
            '|___foo@1.0',
            '|   |___$@@ext+//:ext.bzl%ext ...',
            '|   |   |___repo1',
            '|   |___ext@1.0 (*)',
            '|   |___bar@2.0',
            (
                '|      '
                ' |___$@@bar+//:MODULE.bazel%@bazel_tools//tools/build_defs/repo:http.bzl'
                ' http_file'
            ),
            '|       |   |___file',
            '|       |___$@@ext+//:ext.bzl%ext ...',
            '|       |   |___repo3',
            '|       |___$@@ext2+//:ext.bzl%ext ...',
            '|       |   |___repo3',
            '|       |___ext@1.0 (*)',
            '|       |___ext2@1.0 (*)',
            '|___foo@2.0',
            '    |___$@@ext+//:ext.bzl%ext ...',
            '    |   |___repo3',
            '    |   |___repo4',
            '    |___bar@2.0 (*)',
            '    |___ext@1.0 (*)',
            '',
        ],
        'wrong output in graph with extensions query',
    )

  def testGraphWithExtensionFilter(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'graph',
            '--extension_info=repos',
            '--extension_filter=@ext//:ext.bzl%ext',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        stdout,
        [
            '<root> (my_project@1.0)',
            '|___$@@ext+//:ext.bzl%ext',
            '|   |___repo1',
            '|___foo@1.0 #',
            '|   |___$@@ext+//:ext.bzl%ext',
            '|   |   |___repo1',
            '|   |___bar@2.0 #',
            '|       |___$@@ext+//:ext.bzl%ext',
            '|           |___repo3',
            '|___foo@2.0 #',
            '    |___$@@ext+//:ext.bzl%ext',
            '    |   |___repo3',
            '    |   |___repo4',
            '    |___bar@2.0 #',
            '        |___$@@ext+//:ext.bzl%ext',
            '            |___repo3',
            '',
        ],
        'wrong output in graph query with extension filter specified',
    )

  def testGraphWithFailingExtensions(self):
    # Force ext2 to fail.
    with open(self.Path('MODULE.bazel'), 'a+') as f:
      f.write("ext2.dep(name = 'repo2')\n")
      f.write("ext2.dep(name = 'fail')\n")

    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'graph', '--extension_info=all'],
        rstrip=True,
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'ERROR: Results may be incomplete as 1 extension failed.', stderr
    )
    self.assertIn('\t\tfail("ext failed")', stderr)
    self.assertIn('Error: ext failed', stderr)
    self.assertListEqual(
        stdout,
        [
            '<root> (my_project@1.0)',
            '|___$@@ext+//:ext.bzl%ext',
            '|   |___repo1',
            '|   |...repo2',
            '|   |...repo5',
            '|___$@@ext2+//:ext.bzl%ext',
            '|   |___repo1',
            '|___ext@1.0',
            '|___ext2@1.0',
            '|___foo@1.0',
            '|   |___$@@ext+//:ext.bzl%ext ...',
            '|   |   |___repo1',
            '|   |___ext@1.0 (*)',
            '|   |___bar@2.0',
            (
                '|      '
                ' |___$@@bar+//:MODULE.bazel%@bazel_tools//tools/build_defs/repo:http.bzl'
                ' http_file'
            ),
            '|       |   |___file',
            '|       |___$@@ext+//:ext.bzl%ext ...',
            '|       |   |___repo3',
            '|       |___$@@ext2+//:ext.bzl%ext ...',
            '|       |   |___repo3',
            '|       |___ext@1.0 (*)',
            '|       |___ext2@1.0 (*)',
            '|___foo@2.0',
            '    |___$@@ext+//:ext.bzl%ext ...',
            '    |   |___repo3',
            '    |   |___repo4',
            '    |___bar@2.0 (*)',
            '    |___ext@1.0 (*)',
            '',
        ],
        'wrong output in graph with extensions query',
    )

  def testShowExtensionAllUsages(self):
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_extension', '@ext//:ext.bzl%ext'], rstrip=True
    )
    self.assertRegex(
        stdout.pop(9), r'^## Usage in <root> from .*MODULE\.bazel:11$'
    )
    self.assertRegex(
        stdout.pop(14), r'^## Usage in foo@1.0 from .*MODULE\.bazel:7$'
    )
    self.assertRegex(
        stdout.pop(22), r'^## Usage in foo@2.0 from .*MODULE\.bazel:7$'
    )
    self.assertRegex(
        stdout.pop(29), r'^## Usage in bar@2.0 from .*MODULE\.bazel:7$'
    )
    self.assertListEqual(
        stdout,
        [
            '## @@ext+//:ext.bzl%ext:',
            '',
            'Fetched repositories:',
            '  - repo1 (imported by <root>, foo@1.0)',
            '  - repo3 (imported by bar@2.0, foo@2.0)',
            '  - repo4 (imported by foo@2.0)',
            '  - repo2',
            '  - repo5',
            '',
            # pop(9)
            'use_repo(',
            '  ext,',
            '  myrepo="repo1",',
            ')',
            '',
            # pop(14)
            'ext.dep(name="repo1")',
            'ext.dep(name="repo2")',
            'ext.dep(name="repo5")',
            'use_repo(',
            '  ext,',
            '  my_repo1="repo1",',
            ')',
            '',
            # pop(22)
            'ext.dep(name="repo4")',
            'use_repo(',
            '  ext,',
            '  my_repo3="repo3",',
            '  my_repo4="repo4",',
            ')',
            '',
            # pop(29)
            'ext.dep(name="repo3")',
            'use_repo(',
            '  ext,',
            '  my_repo3="repo3",',
            ')',
            '',
        ],
        'wrong output in show_extension query with all usages',
    )

  def testShowExtensionSomeExtensionsSomeUsages(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_extension',
            '@ext//:ext.bzl%ext',
            '@ext2//:ext.bzl%ext',
            '--extension_usages=@foo2,bar@2.0',
        ],
        rstrip=True,
    )
    self.assertRegex(
        stdout.pop(9), r'^## Usage in foo@2.0 from .*MODULE\.bazel:7$'
    )
    self.assertRegex(
        stdout.pop(16), r'^## Usage in bar@2.0 from .*MODULE\.bazel:7$'
    )
    self.assertRegex(
        stdout.pop(28), r'^## Usage in bar@2.0 from .*MODULE\.bazel:10$'
    )
    self.assertListEqual(
        stdout,
        [
            '## @@ext+//:ext.bzl%ext:',
            '',
            'Fetched repositories:',
            '  - repo1 (imported by <root>, foo@1.0)',
            '  - repo3 (imported by bar@2.0, foo@2.0)',
            '  - repo4 (imported by foo@2.0)',
            '  - repo2',
            '  - repo5',
            '',
            # pop(9)
            'ext.dep(name="repo4")',
            'use_repo(',
            '  ext,',
            '  my_repo3="repo3",',
            '  my_repo4="repo4",',
            ')',
            '',
            # pop(16)
            'ext.dep(name="repo3")',
            'use_repo(',
            '  ext,',
            '  my_repo3="repo3",',
            ')',
            '',
            '## @@ext2+//:ext.bzl%ext:',
            '',
            'Fetched repositories:',
            '  - repo1 (imported by <root>)',
            '  - repo3 (imported by bar@2.0)',
            '',
            # pop(28)
            'ext.dep(name="repo3")',
            'use_repo(',
            '  ext,',
            '  my_repo2="repo3",',
            ')',
            '',
        ],
        'Wrong output in the show with some extensions and some usages query.',
    )

  def testShowExtensionWithUnknownRepo(self):
    _, _, stderr = self.RunBazel(
        [
            'mod',
            'show_extension',
            '@@unknown//foo:bar.bzl%x',
        ],
        allow_failure=True,
        rstrip=True,
    )
    self.assertIn(
        'ERROR: In extension argument @@unknown//foo:bar.bzl%x: No module with '
        'the canonical repo name @@unknown exists in the dependency graph.',
        '\n'.join(stderr),
    )

  def testShowExtensionWithUnknownExtension(self):
    _, _, stderr = self.RunBazel(
        [
            'mod',
            'show_extension',
            '@ext//foo:unknown.bzl%x',
        ],
        allow_failure=True,
        rstrip=True,
    )
    self.assertIn(
        'No extension @@ext+//foo:unknown.bzl%x exists in the dependency graph',
        '\n'.join(stderr),
    )

  def testShowExtensionUseRepoRule(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_extension',
            (
                '@@bar+//:MODULE.bazel%@bazel_tools//tools/build_defs/repo:http.bzl'
                ' http_file'
            ),
        ],
        rstrip=True,
    )
    self.assertRegex(
        stdout.pop(5),
        r'^## Usage in bar@2\.0 from .*MODULE\.bazel:14$',
    )
    self.assertListEqual(
        stdout,
        [
            (
                '## @@bar+//:MODULE.bazel%@bazel_tools//tools/build_defs/repo:http.bzl'
                ' http_file:'
            ),
            '',
            'Fetched repositories:',
            '  - file (imported by bar@2.0)',
            '',
            # pop(5)
            (
                'http_file ='
                ' use_repo_rule("@bazel_tools//tools/build_defs/repo:http.bzl",'
                ' "http_file")'
            ),
            (
                'http_file(name="file",'
                ' integrity="sha256-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN/20=",'
                ' url="https://example.com/")'
            ),
            '',
        ],
    )

  def testShowModuleAndExtensionReposFromBaseModuleJson(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_repo',
            '--base_module=foo@2.0',
            '--output=streamed_jsonproto',
            '@bar_from_foo2',
            'ext@1.0',
            '@my_repo3',
            'bar',
        ],
        rstrip=True,
    )
    repos = [json.loads(line) for line in stdout]

    _, output_base, _ = self.RunBazel(['info', 'output_base'], rstrip=True)
    self.assertListEqual(
        [repo.pop('repoRoot') for repo in repos],
        [
            output_base[0] + '/external/' + name
            for name in ['bar+', 'ext+', 'ext++ext+repo3', 'bar+']
        ],
    )

    ignored_attrs = {
        'integrity',
        'path',
        'remote_module_file_urls',
        'remote_module_file_integrity',
        'urls',
    }
    for repo in repos:
      attrs = repo.get('attribute')
      if attrs:
        repo['attribute'] = [
            attr
            for attr in attrs
            if attr.get('explicitlySpecified', False)
            and attr['name'] not in ignored_attrs
        ]

    self.assertListEqual(
        repos,
        [
            {
                'canonicalName': 'bar+',
                'repoRuleName': 'http_archive',
                'repoRuleBzlLabel': (
                    '@@bazel_tools//tools/build_defs/repo:http.bzl'
                ),
                'apparentName': '@bar_from_foo2',
                'attribute': [],
            },
            {
                'canonicalName': 'ext+',
                'repoRuleName': 'local_repository',
                'repoRuleBzlLabel': (
                    '@@bazel_tools//tools/build_defs/repo:local.bzl'
                ),
                'moduleKey': 'ext@1.0',
                'attribute': [],
            },
            {
                'canonicalName': 'ext++ext+repo3',
                'repoRuleName': 'data_repo',
                'repoRuleBzlLabel': '@@ext+//:ext.bzl',
                'apparentName': '@my_repo3',
                'originalName': 'repo3',
                'attribute': [
                    {
                        'name': 'data',
                        'type': 'STRING',
                        'stringValue': 'requested repo',
                        'nodep': False,
                        'explicitlySpecified': True,
                    },
                ],
            },
            {
                'canonicalName': 'bar+',
                'repoRuleName': 'http_archive',
                'repoRuleBzlLabel': (
                    '@@bazel_tools//tools/build_defs/repo:http.bzl'
                ),
                'moduleKey': 'bar@2.0',
                'attribute': [],
            },
        ],
        'wrong output in the show query for module and extension-generated'
        ' repos',
    )

  def testShowModuleAndExtensionReposFromBaseModule(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_repo',
            '--base_module=foo@2.0',
            '@bar_from_foo2',
            'ext@1.0',
            '@my_repo3',
            '@my_repo4',
            'bar',
        ],
        rstrip=True,
    )
    _, output_base, _ = self.RunBazel(['info', 'output_base'], rstrip=True)
    self.assertListEqual(
        [line for line in stdout if line.startswith('# Located at: ')],
        [
            '# Located at: "' + output_base[0] + '/external/' + name + '"'
            for name in [
                'bar+',
                'ext+',
                'ext++ext+repo3',
                'ext++ext+repo4',
                'bar+',
            ]
        ],
    )
    stdout = [line for line in stdout if not line.startswith('# Located at: ')]
    self.assertRegex(stdout.pop(4), r'^  urls = \[".*"\],$')
    self.assertRegex(stdout.pop(4), r'^  integrity = ".*",$')
    self.assertRegex(
        stdout.pop(4),
        r'^  remote_module_file_urls = \[".*/modules/bar/2.0/MODULE.bazel"\],$',
    )
    self.assertRegex(stdout.pop(4), r'^  remote_module_file_integrity = ".*",$')
    self.assertRegex(stdout.pop(10), r'^  path = ".*",$')
    self.assertRegex(stdout.pop(32), r'^  urls = \[".*"\],$')
    self.assertRegex(stdout.pop(32), r'^  integrity = ".*",$')
    self.assertRegex(stdout.pop(32), r'^  remote_module_file_urls = \[".*"\],$')
    self.assertRegex(
        stdout.pop(32), r'^  remote_module_file_integrity = ".*",$'
    )
    self.assertListEqual(
        stdout,
        [
            '## @bar_from_foo2:',
            (
                'load("@@bazel_tools//tools/build_defs/repo:http.bzl",'
                ' "http_archive")'
            ),
            'http_archive(',
            '  name = "bar+",',
            # pop(4) -- urls=[...]
            # pop(4) -- integrity=...
            # pop(4) -- remote_module_file_urls
            # pop(4) -- remote_module_file_integrity
            ')',
            '',
            '## ext@1.0:',
            (
                'load("@@bazel_tools//tools/build_defs/repo:local.bzl",'
                ' "local_repository")'
            ),
            'local_repository(',
            '  name = "ext+",',
            # pop(10) -- path=...
            ')',
            '',
            '## @my_repo3:',
            'load("@@ext+//:ext.bzl", "data_repo")',
            'data_repo(',
            '  name = "ext++ext+repo3",',
            '  _original_name = "repo3",',
            '  data = "requested repo",',
            ')',
            '',
            '## @my_repo4:',
            'load("@@ext+//:ext.bzl", "data_repo")',
            'data_repo(',
            '  name = "ext++ext+repo4",',
            '  _original_name = "repo4",',
            '  data = "requested repo",',
            ')',
            '',
            '## bar@2.0:',
            (
                'load("@@bazel_tools//tools/build_defs/repo:http.bzl",'
                ' "http_archive")'
            ),
            'http_archive(',
            '  name = "bar+",',
            # pop(32) -- urls=[...]
            # pop(32) -- integrity=...
            # pop(32) -- remote_module_file_urls=[...]
            # pop(32) -- remote_module_file_integrity=...
            ')',
            '',
        ],
        'wrong output in the show query for module and extension-generated'
        ' repos',
    )

  def _parseShowRepoOutput(
      self, stdout: List[str]
  ) -> Dict[str, Union[str, List[str]]]:
    key_to_repo: Dict[str, Union[str, List[str]]] = {}
    current_key: Optional[str] = None
    for line in stdout:
      if line.startswith('## '):
        current_key = line[3:-1]  # Remove '## ' prefix and ':' suffix.

      elif line.startswith('  name = "') or line.startswith(
          '# Builtin or overridden repo located at:'
      ):
        if current_key is None:
          self.fail(f'Found repo without key: {line}')

        if line.startswith('  name = "'):
          repo_name = line[
              len('  name = "') : -2
          ]  # Remove prefix and '",' suffix.
        else:
          repo_name = 'builtin or overridden repo'

        if current_key in key_to_repo:
          if isinstance(key_to_repo[current_key], str):
            key_to_repo[current_key] = [key_to_repo[current_key], repo_name]
          else:
            key_to_repo[current_key].append(repo_name)
        else:
          key_to_repo[current_key] = repo_name

    return key_to_repo

  def testShowRepoAllRepos(self):
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_repo', '--all_repos'],
        rstrip=True,
    )
    parsed = self._parseShowRepoOutput(stdout)

    # Only has canonical repo names
    for name in parsed:
      self.assertTrue(
          name.startswith('@@'),
          f'Found non-canonical {name} -> {parsed[name]} in output',
      )
      if parsed[name] != 'builtin or overridden repo':
        self.assertEqual(
            name,
            '@@' + parsed[name],
            f'Found non-canonical {name} -> {parsed[name]} in output',
        )
        self.assertIsInstance(
            parsed[name],
            str,
            f'Found duplicate name in output: {name} -> {parsed[name]}',
        )

    self.assertContainsSubset(
        [
            # Built in
            '@@bazel_tools',
            # Has both versions of direct dependencies
            '@@foo+1.0',
            '@@foo+2.0',
            # Has transitive dependencies
            '@@bar+',
            # Has module repos
            '@@ext++ext+repo1',
            '@@ext++ext+repo3',
        ],
        parsed.keys(),
    )

    self.assertNoCommonElements(
        ['@@', '@@<root>', '@@my_project'],
        parsed.keys(),
        'Found main repo in output',
    )
    self.assertNoCommonElements(
        ['@@foo1', '@@foo2', '@@myrepo2'],
        parsed.keys(),
        'Found apparent repo names in output',
    )

  def testShowRepoAllVisibleRepos(self):
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_repo', '--all_visible_repos'],
        rstrip=True,
    )
    parsed = self._parseShowRepoOutput(stdout)

    self.assertDictEqual(
        {
            '@bazel_tools': 'builtin or overridden repo',
            '@foo1': 'foo+1.0',
            '@foo2': 'foo+2.0',
            '@ext': 'ext+',
            '@ext2': 'ext2+',
            '@myrepo': 'ext++ext+repo1',
            '@myrepo2': 'ext2++ext+repo1',
        },
        parsed,
    )

  def testShowRepoAllVisibleReposFromBaseModule(self):
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_repo', '--all_visible_repos', '--base_module=foo@2.0'],
        rstrip=True,
    )
    parsed = self._parseShowRepoOutput(stdout)

    self.assertDictEqual(
        {
            '@bazel_tools': 'builtin or overridden repo',
            '@foo': 'foo+2.0',
            '@bar_from_foo2': 'bar+',
            '@ext_mod': 'ext+',
            '@my_repo3': 'ext++ext+repo3',
            '@my_repo4': 'ext++ext+repo4',
        },
        parsed,
    )

  def testShowRepoThrowsConflictingRepoSpecs(self):
    expected_msg = (
        "ERROR: the 'show_repo' command requires exactly one of --all_repos,"
        " --all_visible_repos, or a list of repo arguments. Type 'bazel help"
        " mod' for syntax and help."
    )

    exit_code, _, stderr = self.RunBazel(
        ['mod', 'show_repo', '--all_repos', '@foo1'],
        rstrip=True,
        allow_failure=True,
    )
    self.assertEqual(exit_code, 2, '--all_repos args')
    self.assertIn(expected_msg, stderr, '--all_repos args')

    exit_code, _, stderr = self.RunBazel(
        ['mod', 'show_repo', '@foo1', '--all_visible_repos'],
        rstrip=True,
        allow_failure=True,
    )
    self.assertEqual(exit_code, 2, 'args --all_visible_repos')
    self.assertIn(expected_msg, stderr, 'args --all_visible_repos')

    exit_code, _, stderr = self.RunBazel(
        ['mod', 'show_repo', '--all_visible_repos', '--all_repos'],
        rstrip=True,
        allow_failure=True,
    )
    self.assertEqual(exit_code, 2, '--all_visible_repos --all_repos')
    self.assertIn(expected_msg, stderr, '--all_visible_repos --all_repos')

  def testShowRepoThrowsUnusedModule(self):
    _, _, stderr = self.RunBazel(
        ['mod', 'show_repo', 'bar@1.0', '--base_module=@foo2'],
        allow_failure=True,
        rstrip=True,
    )
    self.assertIn(
        'ERROR: In repo argument bar@1.0: Module version bar@1.0 does not'
        ' exist, available versions: [bar@2.0]. (Note that unused modules'
        " cannot be used here). Type 'bazel help mod' for syntax and help.",
        stderr,
    )

  # fix for https://github.com/bazelbuild/bazel/issues/22587
  def testShowRepoThrowsNonexistentRepo(self):
    _, _, stderr = self.RunBazel(
        ['mod', 'show_repo', '<root>'],
        allow_failure=True,
        rstrip=True,
    )
    self.assertIn(
        "ERROR: In repo argument <root>: no such repo. Type 'bazel help mod' "
        'for syntax and help.',
        stderr,
    )

  # fix for https://github.com/bazelbuild/bazel/issues/27233
  def testShowRepoBazelTools(self):
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_repo', '@bazel_tools'],
        rstrip=True,
    )
    self.AssertExitCode(exit_code, 0, stderr)
    stdout = '\n'.join(stdout)
    self.assertIn('## @bazel_tools:', stdout)
    self.assertIn('# Builtin or overridden repo located at: ', stdout)
    self.assertIn('/embedded_tools', stdout)

  def testShowRepoBazelToolsJson(self):
    # @bazel_tools should be omitted from proto outputs
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_repo', '--output=streamed_jsonproto', '@bazel_tools'],
        rstrip=True,
    )
    self.AssertExitCode(exit_code, 0, stderr)
    stdout = '\n'.join(stdout)
    self.assertEqual('', stdout)

  def testShowRepoUnicode(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'data_repo = use_repo_rule("//:repo.bzl", "data_repo")',
            'data_repo(name = "unicode", data = "äöü€🌱")',
        ],
    )
    self.ScratchFile('BUILD')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _impl(ctx):',
            '  ctx.file("BUILD")',
            (
                'data_repo = repository_rule(_impl, attrs = {"data":'
                ' attr.string()})'
            ),
        ],
    )

    # --charset=ascii is set in the .bazelrc and only affects the tree.
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_repo', '@unicode'],
        rstrip=True,
    )
    self.AssertExitCode(exit_code, 0, stderr)
    self.assertIn('  data = "äöü€🌱",', stdout)

    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_repo', '--output=streamed_jsonproto', '@unicode'],
        rstrip=True,
    )
    self.AssertExitCode(exit_code, 0, stderr)
    self.assertIn('"äöü€🌱"', '\n'.join(stdout))

  def testDumpRepoMapping(self):
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'dump_repo_mapping',
            '',
            'foo+2.0',
        ],
    )
    root_mapping, foo_mapping = [json.loads(l) for l in stdout]

    self.assertContainsSubset(
        {
            'my_project': '',
            'foo1': 'foo+1.0',
            'foo2': 'foo+2.0',
            'myrepo2': 'ext2++ext+repo1',
            'bazel_tools': 'bazel_tools',
        }.items(),
        root_mapping.items(),
    )

    self.assertContainsSubset(
        {
            'foo': 'foo+2.0',
            'ext_mod': 'ext+',
            'my_repo3': 'ext++ext+repo3',
            'bazel_tools': 'bazel_tools',
        }.items(),
        foo_mapping.items(),
    )

  def testDumpRepoMappingThrowsNoRepos(self):
    _, _, stderr = self.RunBazel(
        ['mod', 'dump_repo_mapping'],
        allow_failure=True,
    )
    self.assertIn(
        "ERROR: No repository name(s) specified. Type 'bazel help mod' for"
        ' syntax and help.',
        stderr,
    )

  def testDumpRepoMappingThrowsInvalidRepoName(self):
    _, _, stderr = self.RunBazel(
        ['mod', 'dump_repo_mapping', '{}'],
        allow_failure=True,
    )
    self.assertIn(
        "ERROR: invalid repository name '{}': repo names may contain only A-Z,"
        " a-z, 0-9, '-', '_', '.' and '+'. Type 'bazel help mod' for syntax"
        ' and help.',
        stderr,
    )

  def testDumpRepoMappingThrowsUnknownRepoName(self):
    _, _, stderr = self.RunBazel(
        ['mod', 'dump_repo_mapping', 'does_not_exist'],
        allow_failure=True,
    )
    self.assertIn(
        "ERROR: Repositories not found: does_not_exist. Type 'bazel help mod'"
        ' for syntax and help.',
        stderr,
    )

  def assertModTidyDiff(
      self,
      changed_files,
      module_files=('MODULE.bazel',),
      flags=(),
      exit_code=None,
      lockfile_changes=None,
  ):
    original_contents = {}
    for path in module_files:
      with open(path, 'rb') as module_file:
        original_contents[path] = module_file.read()
    lockfile_path = 'MODULE.bazel.lock'
    if os.path.exists(lockfile_path):
      with open(lockfile_path, 'rb') as lockfile:
        original_contents[lockfile_path] = lockfile.read()

    actual_exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'tidy', '--diff', *flags], allow_failure=True, rstrip=True
    )
    self.AssertExitCode(
        actual_exit_code,
        exit_code
        if exit_code is not None
        else (1 if changed_files or lockfile_changes else 0),
        stderr,
    )
    self.assertEqual(
        ['--- a/' + path for path in sorted(changed_files)],
        [line for line in stdout if line.startswith('--- a/')],
    )
    self.assertEqual(
        ['+++ b/' + path for path in sorted(changed_files)],
        [line for line in stdout if line.startswith('+++ b/')],
    )
    if changed_files:
      self.assertTrue(any(line.startswith('@@ ') for line in stdout))
    else:
      self.assertEmpty(stdout)
    stderr = '\n'.join(stderr)
    self.assertNotIn('INFO: Updated use_repo calls', stderr)
    if lockfile_changes is not None:
      self.assertEqual(
          lockfile_changes, 'MODULE.bazel.lock would change.' in stderr
      )
    for path in original_contents:
      with open(path, 'rb') as module_file:
        self.assertEqual(original_contents[path], module_file.read(), path)
    if lockfile_path not in original_contents:
      self.assertFalse(os.path.exists(lockfile_path))
    return stderr

  def testModTidy(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext1 = use_extension("//:extension.bzl", "ext1")',
            'use_repo(ext1, "dep", "indirect_dep")',
            'ext1_isolated = use_extension(',
            '    "//:extension.bzl",',
            '    "ext1",',
            '    isolate = True,',
            ')',
            'use_repo(',
            '    ext1_isolated,',
            '    my_dep = "dep",',
            '    my_missing_dep = "missing_dep",',
            '    my_indirect_dep = "indirect_dep",',
            ')',
            (
                'ext2 = use_extension("//:extension.bzl", "ext2",'
                ' dev_dependency = True)'
            ),
            'use_repo(ext2, "dev_dep", "indirect_dev_dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext1_impl(ctx):',
            '    print("ext1 is being evaluated")',
            '    repo_rule(name="dep")',
            '    repo_rule(name="missing_dep")',
            '    repo_rule(name="indirect_dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep", "missing_dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext1 = module_extension(implementation=_ext1_impl)',
            '',
            'def _ext2_impl(ctx):',
            '    print("ext2 is being evaluated")',
            '    repo_rule(name="dev_dep")',
            '    repo_rule(name="missing_dev_dep")',
            '    repo_rule(name="indirect_dev_dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=[],',
            (
                '        root_module_direct_dev_deps=["dev_dep",'
                ' "missing_dev_dep"],'
            ),
            '    )',
            '',
            'ext2 = module_extension(implementation=_ext2_impl)',
        ],
    )

    # Create a lockfile and let the extension evaluations emit fixup warnings.
    _, _, stderr = self.RunBazel([
        'mod',
        'deps',
        '--lockfile_mode=update',
        '--experimental_isolated_extension_usages',
    ])
    stderr = '\n'.join(stderr)
    self.assertIn('ext1 is being evaluated', stderr)
    self.assertIn('ext2 is being evaluated', stderr)
    self.assertIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )

    self.assertModTidyDiff(
        ['MODULE.bazel'], flags=['--experimental_isolated_extension_usages']
    )

    # Run bazel mod tidy to fix the imports.
    _, stdout, stderr = self.RunBazel([
        'mod',
        'tidy',
        '--lockfile_mode=update',
        '--experimental_isolated_extension_usages',
    ])
    self.assertEqual([], stdout)
    stderr = '\n'.join(stderr)
    # The extensions should not be reevaluated by the command.
    self.assertNotIn('ext1 is being evaluated', stderr)
    self.assertNotIn('ext2 is being evaluated', stderr)
    # bazel mod tidy doesn't show fixup warnings.
    self.assertNotIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertNotIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )
    # Fixes are reported.
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext1', stderr
    )
    self.assertIn(
        "INFO: Updated use_repo calls for isolated usage 'ext1_isolated' of"
        ' @//:extension.bzl%ext1',
        stderr,
    )
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext2', stderr
    )

    # Rerun bazel mod deps to check that the fixup warnings are gone
    # and the lockfile is up-to-date.
    _, _, stderr = self.RunBazel([
        'mod',
        'deps',
        '--lockfile_mode=error',
        '--experimental_isolated_extension_usages',
    ])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ext1 is being evaluated', stderr)
    self.assertNotIn('ext2 is being evaluated', stderr)
    self.assertNotIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertNotIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )

    # Verify that use_repo statements have been updated.
    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext1 = use_extension("//:extension.bzl", "ext1")',
              'use_repo(ext1, "dep", "missing_dep")',
              '',
              'ext1_isolated = use_extension(',
              '    "//:extension.bzl",',
              '    "ext1",',
              '    isolate = True,',
              ')',
              'use_repo(',
              '    ext1_isolated,',
              '    my_dep = "dep",',
              '    my_missing_dep = "missing_dep",',
              ')',
              '',
              (
                  'ext2 = use_extension("//:extension.bzl", "ext2",'
                  ' dev_dependency = True)'
              ),
              'use_repo(ext2, "dev_dep", "missing_dev_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )

    self.assertModTidyDiff(
        [], flags=['--experimental_isolated_extension_usages']
    )

  def createTransitiveTidyExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "dep", version = "1.0")',
            'local_path_override(module_name = "dep", path = "dep")',
        ],
    )
    self.ScratchFile(
        'dep/MODULE.bazel',
        [
            'module(name = "dep", version = "1.0")',
            'use_extension("//:ext.bzl", "ext")',
        ],
    )
    self.ScratchFile('dep/BUILD.bazel')
    self.ScratchFile(
        'dep/ext.bzl',
        [
            'def _impl(ctx):',
            '    return ctx.extension_metadata(facts = {"key": "value"})',
            'ext = module_extension(implementation = _impl, facts_version = 1)',
        ],
    )
    return '@@dep+//:ext.bzl%ext'

  def testModTidyLocksTransitiveExtensions(self):
    extension_id = self.createTransitiveTidyExtension()
    self.assertModTidyDiff(['MODULE.bazel'], lockfile_changes=True)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], lockfile_changes=False)
    with open('MODULE.bazel.lock', 'r') as lockfile:
      original = json.load(lockfile)
    self.assertIn(extension_id, original['moduleExtensions'])
    self.assertEqual({'key': 'value'}, original['facts'][extension_id])
    self.assertEqual(1, original['factsVersions'][extension_id])

    # A dependency-only extension must also be updated when its result is stale.
    with open('dep/ext.bzl', 'a') as extension:
      extension.write('\n# Changed implementation digest.\n')
    self.assertModTidyDiff([], lockfile_changes=True)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], lockfile_changes=False)
    with open('MODULE.bazel.lock', 'r') as lockfile:
      updated = json.load(lockfile)
    self.assertNotEqual(
        original['moduleExtensions'][extension_id],
        updated['moduleExtensions'][extension_id],
    )

    # Removing the usage must prune its result, facts, and facts version.
    self.ScratchFile(
        'dep/MODULE.bazel', ['module(name = "dep", version = "1.0")']
    )
    self.assertModTidyDiff([], lockfile_changes=True)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], lockfile_changes=False)
    with open('MODULE.bazel.lock', 'r') as lockfile:
      updated = json.load(lockfile)
    for field in ['moduleExtensions', 'facts', 'factsVersions']:
      self.assertNotIn(extension_id, updated.get(field, {}))

  def testModTidyFailsOnTransitiveExtensionError(self):
    self.createTransitiveTidyExtension()
    self.ScratchFile(
        'dep/ext.bzl',
        [
            'def _impl(ctx):',
            '    fail("dependency extension failed")',
            'ext = module_extension(implementation = _impl)',
        ],
    )
    exit_code, _, stderr = self.RunBazel(['mod', 'tidy'], allow_failure=True)
    self.AssertExitCode(exit_code, 2, stderr)
    self.assertIn('dependency extension failed', '\n'.join(stderr))

  def testModTidyDiffLockfileChanges(self):
    extension_id = self.createTransitiveTidyExtension()
    self.RunBazel(['mod', 'tidy', '--lockfile_mode=refresh'])
    with open('MODULE.bazel.lock', 'rb') as lockfile:
      original = lockfile.read()

    changes = [
        'missing_file',
        'missing_hash',
        'extra_hash',
        'missing_extension',
        'extra_extension',
        'missing_facts',
        'extra_facts',
        'extra_facts_version',
        'extra_yanked_version',
        'old_lockfile_version',
    ]
    # Refresh mode shares the updater with update mode, so a few cases suffice.
    for mode, cases in [('update', changes), ('refresh', changes[:2])]:
      for change in cases:
        with self.subTest(mode=mode, change=change):
          contents = json.loads(original)
          unused_extension = '//:unused.bzl%unused'
          if change == 'missing_file':
            os.remove('MODULE.bazel.lock')
          else:
            if change == 'missing_hash':
              del contents['registryFileHashes'][
                  next(iter(contents['registryFileHashes']))
              ]
            elif change == 'extra_hash':
              contents['registryFileHashes'][
                  'https://example.invalid/unused/MODULE.bazel'
              ] = '0' * 64
            elif change == 'missing_extension':
              del contents['moduleExtensions'][extension_id]
            elif change == 'extra_extension':
              contents['moduleExtensions'][unused_extension] = contents[
                  'moduleExtensions'
              ][extension_id]
            elif change == 'missing_facts':
              del contents['facts'][extension_id]
            elif change == 'extra_facts':
              contents['facts'][unused_extension] = {'unused': 'value'}
            elif change == 'extra_facts_version':
              contents['factsVersions'][unused_extension] = 1
            elif change == 'extra_yanked_version':
              contents['selectedYankedVersions']['unused@1.0'] = 'unused'
            elif change == 'old_lockfile_version':
              contents['lockFileVersion'] = 1
            with open('MODULE.bazel.lock', 'w') as lockfile:
              json.dump(contents, lockfile)

          flags = ['--lockfile_mode=' + mode]
          # Repeated checks must keep reporting the change without writing it,
          # even after evaluation has populated the server and hidden caches.
          self.assertModTidyDiff([], flags=flags, lockfile_changes=True)
          self.assertModTidyDiff([], flags=flags, lockfile_changes=True)
          self.RunBazel(['mod', 'tidy', *flags])
          with open('MODULE.bazel.lock', 'rb') as lockfile:
            self.assertEqual(original, lockfile.read())
          self.assertModTidyDiff([], flags=flags, lockfile_changes=False)

  def testModDiffRequiresTidy(self):
    self.ScratchFile('MODULE.bazel', [])
    exit_code, _, stderr = self.RunBazel(
        ['mod', 'graph', '--diff'], rstrip=True, allow_failure=True
    )
    self.AssertExitCode(exit_code, 2, stderr)
    self.assertIn(
        "ERROR: the 'graph' command doesn't take the --diff option. Type"
        " 'bazel help mod' for syntax and help.",
        stderr,
    )

  def testModTidyDiffHonorsLockfileMode(self):
    self.ScratchFile('MODULE.bazel', [])
    self.RunBazel(['mod', 'tidy'])
    with open('MODULE.bazel.lock', 'r') as lockfile:
      contents = json.load(lockfile)
    contents['registryFileHashes'][
        'https://example.invalid/unused/MODULE.bazel'
    ] = '0' * 64
    with open('MODULE.bazel.lock', 'w') as lockfile:
      json.dump(contents, lockfile)

    for mode in ['error', 'off']:
      self.assertModTidyDiff(
          [], flags=['--lockfile_mode=' + mode], lockfile_changes=False
      )
    self.assertModTidyDiff([], lockfile_changes=True)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], lockfile_changes=False)

  def testModTidyDiffPreservesLockfileOnTransitiveExtensionError(self):
    self.createTransitiveTidyExtension()
    self.RunBazel(['mod', 'tidy'])
    with open('MODULE.bazel.lock', 'r') as lockfile:
      contents = json.load(lockfile)
    contents['registryFileHashes'][
        'https://example.invalid/unused/MODULE.bazel'
    ] = '0' * 64
    with open('MODULE.bazel.lock', 'w') as lockfile:
      json.dump(contents, lockfile)
    self.ScratchFile(
        'dep/ext.bzl',
        [
            'def _impl(ctx):',
            '    fail("dependency extension failed")',
            'ext = module_extension(implementation = _impl)',
        ],
    )
    stderr = self.assertModTidyDiff([], exit_code=2, lockfile_changes=True)
    self.assertIn('dependency extension failed', stderr)

  def testModTidyAlwaysFormatsModuleFile(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext=use_extension("//:extension.bzl",                   "ext")',
            'use_repo(ext,  "dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    repo_rule(name="dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Verify that bazel mod tidy formats the MODULE.bazel file
    # even if there are no use_repos to fix.
    self.RunBazel(['mod', 'tidy'])

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep")',
              # This newline is from ScratchFile.
              '',
          ],
          module_file.read().split('\n'),
      )

  def testModTidyNoop(self):
    with open(
        'MODULE.bazel', 'w', encoding='utf-8', newline='\n'
    ) as module_file:
      module_file.write(
          'ext = use_extension("//:extension.bzl", "ext")\n'
          'use_repo(ext, "dep")\n'
      )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    repo_rule(name="dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Only the missing lockfile needs updating; the module file is already tidy.
    self.assertModTidyDiff([], lockfile_changes=True)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([])

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep")',
              # This newline is from ScratchFile.
              '',
          ],
          module_file.read().split('\n'),
      )

  def writeMappingExtension(self, repos, direct_deps, direct_dev_deps):
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    for name in %r:' % repos,
            '        repo_rule(name=name)',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=%r,' % direct_deps,
            '        root_module_direct_dev_deps=%r,' % direct_dev_deps,
            '    )',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

  def assertNoFixupWarning(self):
    _, _, stderr = self.RunBazel(['mod', 'deps', '--lockfile_mode=error'])
    self.assertNotIn('reported incorrect imports', '\n'.join(stderr))

  def testModTidyWithRepoNameMappings(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "indirect_dep")',
            (
                'ext_dev = use_extension("//:extension.bzl", "ext",'
                ' dev_dependency = True)'
            ),
            'use_repo(ext_dev, "indirect_dev_dep")',
        ],
    )
    self.writeMappingExtension(
        repos=[
            'dep',
            'identity_dep',
            'indirect_dep',
            'dev_dep',
            'indirect_dev_dep',
        ],
        direct_deps={'my_dep': 'dep', 'identity_dep': 'identity_dep'},
        direct_dev_deps={'my_dev_dep': 'dev_dep'},
    )

    _, _, stderr = self.RunBazel(['mod', 'deps', '--lockfile_mode=update'])
    stderr = '\n'.join(stderr)
    self.assertIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\ndep, dev_dep, identity_dep',
        stderr,
    )
    self.assertIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep, indirect_dev_dep',
        stderr,
    )

    _, _, stderr = self.RunBazel(['mod', 'tidy'])
    stderr = '\n'.join(stderr)
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext', stderr
    )

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "identity_dep", my_dep = "dep")',
              '',
              (
                  'ext_dev = use_extension("//:extension.bzl", "ext",'
                  ' dev_dependency = True)'
              ),
              'use_repo(ext_dev, my_dev_dep = "dev_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )
    self.assertNoFixupWarning()

  def testModTidyWithRepoNamePlaceholders(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "root", version = "1.2+build")',
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, tool = "{name}_tool", existing = "root_other")',
            (
                'ext_dev = use_extension("//:extension.bzl", "ext",'
                ' dev_dependency = True)'
            ),
        ],
    )
    self.writeMappingExtension(
        repos=['root_1.2_lib', 'root_tool', 'root_other'],
        direct_deps={'lib': '{name}_{version}_lib', 'other': '{name}_other'},
        direct_dev_deps={'tool': '{name}_tool'},
    )

    # Populate the lockfile before asking tidy to move tool and add lib.
    _, _, stderr = self.RunBazel(['mod', 'deps', '--lockfile_mode=update'])
    self.assertIn('root_1.2_lib', '\n'.join(stderr))
    self.RunBazel(['mod', 'tidy'])
    with open('MODULE.bazel', 'r') as module_file:
      contents = module_file.read()
    self.assertIn('lib = "{name}_{version}_lib"', contents)
    self.assertIn('existing = "root_other"', contents)
    self.assertNotIn('other = "{name}_other"', contents)
    self.assertIn('use_repo(ext_dev, tool = "{name}_tool")', contents)
    self.assertNoFixupWarning()

  def testModTidyRemovesImportWithPlaceholder(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "root", version = "1.0")',
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, stale = "{name}_stale", lib = "{name}_lib")',
        ],
    )
    self.writeMappingExtension(
        repos=['root_lib', 'root_stale'],
        direct_deps=['root_lib'],
        direct_dev_deps=[],
    )
    self.RunBazel(['mod', 'tidy'])
    with open('MODULE.bazel', 'r') as module_file:
      contents = module_file.read()
    self.assertNotIn('stale', contents)
    self.assertIn('lib = "{name}_lib"', contents)
    self.assertNoFixupWarning()

  def testModTidyRemapsLocalNameBoundToOtherRepo(self):
    # my_dep currently refers to old_dep, which the extension now reports as an
    # indirect dependency, while my_dep is expected to refer to new_dep. The
    # stale import has to be removed before the new one can be added under the
    # same local name.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, my_dep = "old_dep")',
        ],
    )
    self.writeMappingExtension(
        repos=['old_dep', 'new_dep'],
        direct_deps={'my_dep': 'new_dep'},
        direct_dev_deps=[],
    )

    _, _, stderr = self.RunBazel(['mod', 'tidy'])
    stderr = '\n'.join(stderr)
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext', stderr
    )

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, my_dep = "new_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )
    self.assertNoFixupWarning()

  def testModTidyNoopWithRepoNameMappings(self):
    # Repos are matched by the name exported by the extension, so imports under
    # a different local name than the one suggested by the extension are kept.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "dep", other_name = "other_dep")',
        ],
    )
    self.writeMappingExtension(
        repos=['dep', 'other_dep'],
        direct_deps={'my_dep': 'dep', 'my_other_dep': 'other_dep'},
        direct_dev_deps={},
    )

    self.RunBazel(['mod', 'tidy'])

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep", other_name = "other_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )
    self.assertNoFixupWarning()

  def testModTidyMovesMappedReposBetweenRegularAndDevDeps(self):
    # The extension now reports dep as a dev dependency and dev_dep as a regular
    # one. Since local names are shared between all use_repo calls, each import
    # has to be removed from its old proxy before it can be added to the other.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, my_dep = "dep")',
            (
                'ext_dev = use_extension("//:extension.bzl", "ext",'
                ' dev_dependency = True)'
            ),
            'use_repo(ext_dev, my_dev_dep = "dev_dep")',
        ],
    )
    self.writeMappingExtension(
        repos=['dep', 'dev_dep'],
        direct_deps={'my_dev_dep': 'dev_dep'},
        direct_dev_deps={'my_dep': 'dep'},
    )

    _, _, stderr = self.RunBazel(['mod', 'deps', '--lockfile_mode=update'])
    stderr = '\n'.join(stderr)
    # Warnings refer to repos by the names exported by the extension.
    self.assertIn(
        'Imported as a regular dependency, but reported as a dev dependency by'
        ' the extension (may cause the build to fail when used by other'
        ' modules):\ndep',
        stderr,
    )
    self.assertIn(
        'Imported as a dev dependency, but reported as a regular dependency by'
        ' the extension (may cause the build to fail when used by other'
        ' modules):\ndev_dep',
        stderr,
    )

    _, _, stderr = self.RunBazel(['mod', 'tidy'])
    stderr = '\n'.join(stderr)
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext', stderr
    )

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, my_dev_dep = "dev_dep")',
              '',
              (
                  'ext_dev = use_extension("//:extension.bzl", "ext",'
                  ' dev_dependency = True)'
              ),
              'use_repo(ext_dev, my_dep = "dep")',
              '',
          ],
          module_file.read().split('\n'),
      )
    self.assertNoFixupWarning()

  def testModTidyDiffLineEndings(self):
    for contents in [
        b'module(name = "foo")',
        b'module(name = "foo")\r\n',
        b'\n',
    ]:
      with self.subTest(contents=contents):
        with open('MODULE.bazel', 'wb') as module_file:
          module_file.write(contents)
        self.assertModTidyDiff(['MODULE.bazel'])
        _, stdout, _ = self.RunBazel(
            ['mod', 'tidy', '--diff'], allow_failure=True, rstrip=True
        )
        if contents == b'module(name = "foo")':
          self.assertEqual(
              [
                  '--- a/MODULE.bazel',
                  '+++ b/MODULE.bazel',
                  '@@ -1,1 +1,1 @@',
                  '-module(name = "foo")',
                  '\\ No newline at end of file',
                  '+module(name = "foo")',
              ],
              stdout,
          )
        self.RunBazel(['mod', 'tidy'])
        self.assertModTidyDiff([])
        with open('MODULE.bazel', 'rb') as module_file:
          self.assertEqual(
              b'' if contents == b'\n' else b'module(name = "foo")\n',
              module_file.read(),
          )

  def applyUnifiedDiff(self, files, diff_lines):
    """Applies a diff to a dict from path to lines, checking all positions."""
    result = dict(files)
    i = 0
    while i < len(diff_lines):
      self.assertStartsWith(diff_lines[i], '--- a/')
      path = diff_lines[i].removeprefix('--- a/')
      self.assertEqual('+++ b/' + path, diff_lines[i + 1])
      i += 2
      old = files[path]
      new = []
      old_pos = 0
      while i < len(diff_lines) and diff_lines[i].startswith('@@ '):
        match = re.fullmatch(
            r'@@ -(\d+),(\d+) \+(\d+),(\d+) @@', diff_lines[i]
        )
        self.assertIsNotNone(match, diff_lines[i])
        old_start, old_count, new_start, new_count = map(int, match.groups())
        i += 1
        old_begin = old_start - 1
        new_begin = new_start - 1
        new += old[old_pos:old_begin]
        old_pos = old_begin
        self.assertLen(new, new_begin)
        while (
            old_pos < old_begin + old_count or len(new) < new_begin + new_count
        ):
          # RunBazel strips the only space of an empty context line.
          diff_line = diff_lines[i] or ' '
          kind, line = diff_line[0], diff_line[1:]
          i += 1
          if kind in ' -':
            self.assertEqual(old[old_pos], line)
            old_pos += 1
          if kind in ' +':
            new.append(line)
      result[path] = new + old[old_pos:]
    return result

  def testModTidyDiffCanBeApplied(self):
    blocks = ['# Block %d\n' % i + '# text\n' * 8 for i in range(3)]
    files = {
        # Changes in several places, one of them at the end of the file.
        'MODULE.bazel': (
            'include("//deps:a.MODULE.bazel")\n'
            + 'include("//deps:empty.MODULE.bazel")\n\n'
            + '\nprint(  "x")\n\n'.join(blocks)
            + '\n\n\n'
        ),
        'deps/a.MODULE.bazel': 'print(  "a", "b")\n\n\n\nprint("c")\n',
        # All lines are removed.
        'deps/empty.MODULE.bazel': '\n',
    }
    self.ScratchFile('deps/BUILD.bazel')
    for path, contents in files.items():
      with open(path, 'w', encoding='utf-8', newline='\n') as module_file:
        module_file.write(contents)

    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'tidy', '--diff'], allow_failure=True, rstrip=True
    )
    self.AssertExitCode(exit_code, 1, stderr)
    patched = self.applyUnifiedDiff(
        {path: contents.splitlines() for path, contents in files.items()},
        stdout,
    )

    self.RunBazel(['mod', 'tidy'])
    for path, contents in files.items():
      with open(path, 'r', encoding='utf-8') as module_file:
        tidy = module_file.read()
      self.assertNotEqual(contents, tidy)
      self.assertEqual(tidy.splitlines(), patched[path], path)

  def testModTidyFormatsIncludedFile(self):
    with open(
        'MODULE.bazel', 'w', encoding='utf-8', newline='\n'
    ) as module_file:
      module_file.write('include("//:deps.MODULE.bazel")\n')
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile('deps.MODULE.bazel', ['# ü🌱', 'print(  "hello")'])
    module_files = ['MODULE.bazel', 'deps.MODULE.bazel']

    self.assertModTidyDiff(['deps.MODULE.bazel'], module_files)
    self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], module_files)
    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual('include("//:deps.MODULE.bazel")\n', module_file.read())
    with open('deps.MODULE.bazel', 'r', encoding='utf-8') as module_file:
      self.assertEqual('# ü🌱\nprint("hello")\n', module_file.read())

  def testModTidyWithNonRegistryOverride(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "foo", version = "1.2.3")',
            'local_path_override(module_name = "foo", path = "foo")',
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def _ext_impl(ctx):',
            '    pass',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )
    self.ScratchFile(
        'foo/MODULE.bazel', ['module(name = "foo", version = "1.2.3")']
    )

    # Verify that bazel mod tidy doesn't fail without the lockfile.
    self.RunBazel(['mod', 'tidy'])

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'bazel_dep(name = "foo", version = "1.2.3")',
              'local_path_override(',
              '    module_name = "foo",',
              '    path = "foo",',
              ')',
              '',
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep")',
              # This newline is from ScratchFile.
              '',
          ],
          module_file.read().split('\n'),
      )

    # Verify that bazel mod tidy doesn't fail with the lockfile.
    self.RunBazel(['mod', 'tidy'])

  def testModTidyWithoutUsages(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(  name = "foo", version = "1.2.3")',
        ],
    )

    self.RunBazel(['mod', 'tidy'])

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'module(',
              '    name = "foo",',
              '    version = "1.2.3",',
              ')',
              # This newline is from ScratchFile.
              '',
          ],
          module_file.read().split('\n'),
      )

  def testModTidyFailsOnExtensionFailure(self):
    with open(
        'MODULE.bazel', 'w', encoding='utf-8', newline='\n'
    ) as module_file:
      module_file.write(
          'ext = use_extension("//:extension.bzl", "ext")\n'
          'use_repo(ext, "dep")\n'
      )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def _ext_impl(ctx):',
            '    "foo"[3]',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Verify that bazel mod tidy fails if an extension fails to execute.
    stderr = self.assertModTidyDiff([], exit_code=2)
    self.assertIn('Error: index out of range', stderr)
    exit_code, _, stderr = self.RunBazel(['mod', 'tidy'], allow_failure=True)

    self.AssertNotExitCode(exit_code, 0, stderr)
    stderr = '\n'.join(stderr)
    self.assertIn('//:extension.bzl', stderr)
    self.assertIn('Error: index out of range', stderr)
    self.assertNotIn('buildozer', stderr)

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep")',
              '',
          ],
          module_file.read().split('\n'),
      )

  def testModTidyKeepGoing(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext1 = use_extension("//:extension.bzl", "ext1")',
            'use_repo(ext1, "dep", "indirect_dep")',
            'ext2 = use_extension("//:extension.bzl", "ext2")',
            'use_repo(ext2, "other_dep", "other_indirect_dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext1_impl(ctx):',
            '    print("ext1 is being evaluated")',
            '    repo_rule(name="dep")',
            '    repo_rule(name="missing_dep")',
            '    repo_rule(name="indirect_dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep", "missing_dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext1 = module_extension(implementation=_ext1_impl)',
            '',
            'def _ext2_impl(ctx):',
            '    print("ext2 is being evaluated")',
            '    fail("ext2 failed")',
            '',
            'ext2 = module_extension(implementation=_ext2_impl)',
        ],
    )

    # Create a lockfile and let the extension evaluations emit fixup warnings.
    exit_code, _, stderr = self.RunBazel(
        [
            'mod',
            'deps',
            '--lockfile_mode=update',
        ],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    stderr = '\n'.join(stderr)
    self.assertIn('ext1 is being evaluated', stderr)
    self.assertIn('ext2 is being evaluated', stderr)
    self.assertIn('Error: ext2 failed', stderr)
    self.assertIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )

    stderr = self.assertModTidyDiff(['MODULE.bazel'], exit_code=2)
    self.assertIn('Failed to process 1 extension due to errors.', stderr)

    # Run bazel mod tidy to fix the imports.
    exit_code, stdout, stderr = self.RunBazel(
        [
            'mod',
            'tidy',
            '--lockfile_mode=update',
        ],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertEqual([], stdout)
    self.assertIn('ERROR: Failed to process 1 extension due to errors.', stderr)
    stderr = '\n'.join(stderr)
    # Only the failed extension is reevaluated after --diff.
    self.assertNotIn('ext1 is being evaluated', stderr)
    self.assertIn('ext2 is being evaluated', stderr)
    # baze mod tidy doesn't show fixup warnings.
    self.assertNotIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertNotIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )
    # Fixes are reported.
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext1', stderr
    )
    self.assertNotIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext2', stderr
    )

    # Rerun bazel mod deps to check that the fixup warnings are gone
    # and the lockfile is up-to-date.
    exit_code, _, stderr = self.RunBazel(
        [
            'mod',
            'deps',
            '--lockfile_mode=error',
        ],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    # The exit code if the build fails due to a lockfile that is not up-to-date.
    self.AssertNotExitCode(exit_code, 48, stderr)
    stderr = '\n'.join(stderr)
    self.assertNotIn('ext1 is being evaluated', stderr)
    self.assertIn('ext2 is being evaluated', stderr)
    self.assertNotIn(
        'Not imported, but reported as direct dependencies by the extension'
        ' (may cause the build to fail):\nmissing_dep',
        stderr,
    )
    self.assertNotIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )

    # Verify that use_repo statements have been updated.
    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext1 = use_extension("//:extension.bzl", "ext1")',
              'use_repo(ext1, "dep", "missing_dep")',
              '',
              'ext2 = use_extension("//:extension.bzl", "ext2")',
              'use_repo(ext2, "other_dep", "other_indirect_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )

    self.assertModTidyDiff([], exit_code=2)

  def testModTidyFixesInvalidImport(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "invalid_dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    repo_rule(name="dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Verify that bazel mod tidy fixes the MODULE.bazel file even though the
    # extension fails after evaluation.
    self.assertModTidyDiff(['MODULE.bazel'])
    _, _, stderr = self.RunBazel(['mod', 'tidy'])
    stderr = '\n'.join(stderr)
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext', stderr
    )

    with open('MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep")',
              '',
          ],
          module_file.read().split('\n'),
      )

  def testModTidyWithIncludes(self):
    with open(
        'MODULE.bazel', 'w', encoding='utf-8', newline='\n'
    ) as module_file:
      module_file.write(
          'include("//:firstProd.MODULE.bazel")\n'
          'include("//:secondäöüÄÖÜß🌱.MODULE.bazel")\n'
      )
    self.ScratchFile(
        'firstProd.MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "dep2", "bad_dep")',
            'include("//:firstDev.MODULE.bazel")',
        ],
    )
    self.ScratchFile(
        'firstDev.MODULE.bazel',
        [
            (
                'ext_dev = use_extension("//:extension.bzl", "ext",'
                ' dev_dependency = True)'
            ),
            'use_repo(ext_dev, "dev2", "bad_dev")',
        ],
    )
    self.ScratchFile(
        'secondäöüÄÖÜß🌱.MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "blad_dep")',
            (
                'ext_dev = use_extension("//:extension.bzl", "ext",'
                ' dev_dependency = True)'
            ),
            'use_repo(ext_dev, "blad_dev")',
            'ext2 = use_extension("//:extension.bzl", "ext2")',
            'use_repo(ext2, "blaad_dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("WORKSPACE")',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    repo_rule(name="dep")',
            '    repo_rule(name="dep2")',
            '    repo_rule(name="dev")',
            '    repo_rule(name="dev2")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep", "dep2"],',
            '        root_module_direct_dev_deps=["dev", "dev2"],',
            '    )',
            '',
            'ext = module_extension(implementation=_ext_impl)',
            '',
            'def _ext2_impl(ctx):',
            '    repo_rule(name="ext2_dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["ext2_dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'ext2 = module_extension(implementation=_ext2_impl)',
        ],
    )

    module_files = [
        'MODULE.bazel',
        'firstProd.MODULE.bazel',
        'firstDev.MODULE.bazel',
        'secondäöüÄÖÜß🌱.MODULE.bazel',
    ]
    self.assertModTidyDiff(module_files[1:], module_files)
    _, _, stderr = self.RunBazel(['mod', 'tidy'])
    self.assertModTidyDiff([], module_files)
    stderr = '\n'.join(stderr)
    self.assertIn(
        'INFO: Updated use_repo calls for @//:extension.bzl%ext', stderr
    )

    with open('MODULE.bazel', 'r', encoding='utf-8') as module_file:
      self.assertEqual(
          [
              'include("//:firstProd.MODULE.bazel")',
              'include("//:secondäöüÄÖÜß🌱.MODULE.bazel")',
              '',
          ],
          module_file.read().split('\n'),
      )
    with open('firstProd.MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              'use_repo(ext, "dep", "dep2")',
              '',
              'include("//:firstDev.MODULE.bazel")',
              '',
          ],
          module_file.read().split('\n'),
      )
    with open('firstDev.MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              (
                  'ext_dev = use_extension("//:extension.bzl", "ext",'
                  ' dev_dependency = True)'
              ),
              'use_repo(ext_dev, "dev", "dev2")',
              '',
          ],
          module_file.read().split('\n'),
      )
    with open('secondäöüÄÖÜß🌱.MODULE.bazel', 'r') as module_file:
      self.assertEqual(
          [
              'ext = use_extension("//:extension.bzl", "ext")',
              '',
              (
                  'ext_dev = use_extension("//:extension.bzl", "ext",'
                  ' dev_dependency = True)'
              ),
              '',
              'ext2 = use_extension("//:extension.bzl", "ext2")',
              'use_repo(ext2, "ext2_dep")',
              '',
          ],
          module_file.read().split('\n'),
      )

  def setUpRegistrations(self, extra_foo_registrations=()):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "my_project")',
            'bazel_dep(name = "foo")',
            'local_path_override(module_name = "foo", path = "foo")',
            'bazel_dep(name = "bar")',
            'local_path_override(module_name = "bar", path = "bar")',
            'register_toolchains("//:root_tc")',
            'register_execution_platforms("//:root_platform")',
        ],
    )
    self.ScratchFile(
        'BUILD',
        [
            'toolchain(',
            '  name = "root_tc",',
            '  toolchain_type = "@bar//:type",',
            '  toolchain = ":impl",',
            ')',
            'filegroup(name = "impl")',
            'platform(name = "root_platform")',
        ],
    )
    self.ScratchFile(
        'foo/MODULE.bazel',
        [
            'module(name = "foo")',
            'bazel_dep(name = "bar")',
            'ext = use_extension("//:ext.bzl", "ext")',
            'use_repo(ext, "hub")',
            'register_toolchains("//:all", "@hub//:all", "//:alias_tc")',
            'register_toolchains("//dev:all", dev_dependency = True)',
            'register_execution_platforms("//:platform")',
        ]
        + list(extra_foo_registrations),
    )
    self.ScratchFile(
        'foo/BUILD',
        [
            'toolchain_type(name = "type")',
            'alias(name = "type_alias", actual = ":type")',
            'toolchain(',
            '  name = "own",',
            '  toolchain_type = ":type_alias",',
            '  toolchain = ":impl",',
            ')',
            'toolchain(',
            '  name = "foreign",',
            '  toolchain_type = "@bar//:type",',
            '  toolchain = ":impl",',
            ')',
            'alias(name = "alias_tc", actual = ":foreign")',
            (
                'config_setting(name = "opt", values = {"compilation_mode":'
                ' "opt"})'
            ),
            'alias(',
            '  name = "configurable_type",',
            (
                '  actual = select({":opt": ":type", "//conditions:default":'
                ' ":type"}),'
            ),
            ')',
            'filegroup(name = "impl")',
            'platform(name = "platform")',
        ],
    )
    self.ScratchFile(
        'foo/configurable/BUILD',
        [
            'toolchain(',
            '  name = "configurable",',
            '  toolchain_type = "//:configurable_type",',
            '  toolchain = "//:impl",',
            ')',
        ],
    )
    self.ScratchFile(
        'foo/dev/BUILD',
        [
            'toolchain(',
            '  name = "dev",',
            '  toolchain_type = "@bar//:type",',
            '  toolchain = "//:impl",',
            ')',
        ],
    )
    self.ScratchFile(
        'foo/ext.bzl',
        [
            'def _hub_impl(rctx):',
            '  rctx.file("BUILD", """',
            (
                'toolchain(name = "own", toolchain_type = "@foo//:type",'
                ' toolchain = ":impl")'
            ),
            (
                'toolchain(name = "foreign", toolchain_type = "@bar//:type",'
                ' toolchain = ":impl")'
            ),
            'toolchain_type(name = "type")',
            (
                'toolchain(name = "local", toolchain_type = ":type", toolchain'
                ' = ":impl")'
            ),
            'filegroup(name = "impl")',
            '""")',
            'hub = repository_rule(_hub_impl)',
            'ext = module_extension(lambda mctx: hub(name = "hub"))',
        ],
    )
    self.ScratchFile(
        'bar/MODULE.bazel',
        ['module(name = "bar")', 'register_toolchains("//:all")'],
    )
    self.ScratchFile(
        'bar/BUILD',
        [
            'package(default_visibility = ["//visibility:public"])',
            'toolchain_type(name = "type")',
            (
                'toolchain(name = "bar_tc", toolchain_type = ":type", toolchain'
                ' = ":impl")'
            ),
            'filegroup(name = "impl")',
        ],
    )

  def testShowToolchains(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_toolchains', 'foo', 'bar'], rstrip=True
    )
    self.assertListEqual(
        [
            '## foo@_:',
            '//:all',
            '  @@foo+//:foreign (type @@bar+//:type from bar@_)',
            '  @@foo+//:own (type @@foo+//:type)',
            '@hub//:all',
            '  @@foo++ext+hub//:foreign (type @@bar+//:type from bar@_)',
            '  @@foo++ext+hub//:local (type @@foo++ext+hub//:type)',
            '  @@foo++ext+hub//:own (type @@foo+//:type)',
            '//:alias_tc',
            '  @@foo+//:alias_tc (type @@bar+//:type from bar@_)',
            '',
            '## bar@_:',
            '//:all',
            '  @@bar+//:bar_tc (type @@bar+//:type)',
            '',
        ],
        stdout,
    )

  def testShowToolchainsJson(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_toolchains', 'my_project', 'foo', '--output=json']
    )
    self.assertListEqual(
        [
            {
                'module': '<root>',
                'registrations': [{
                    'pattern': '//:root_tc',
                    'targets': [{
                        'label': '@@//:root_tc',
                        'toolchain_type': '@@bar+//:type',
                        'toolchain_type_owner': 'bar@_',
                    }],
                }],
            },
            {
                'module': 'foo@_',
                'registrations': [
                    {
                        'pattern': '//:all',
                        'targets': [
                            {
                                'label': '@@foo+//:foreign',
                                'toolchain_type': '@@bar+//:type',
                                'toolchain_type_owner': 'bar@_',
                            },
                            {
                                'label': '@@foo+//:own',
                                'toolchain_type': '@@foo+//:type',
                                'toolchain_type_owner': 'foo@_',
                            },
                        ],
                    },
                    {
                        'pattern': '@hub//:all',
                        'targets': [
                            {
                                'label': '@@foo++ext+hub//:foreign',
                                'toolchain_type': '@@bar+//:type',
                                'toolchain_type_owner': 'bar@_',
                            },
                            {
                                'label': '@@foo++ext+hub//:local',
                                'toolchain_type': '@@foo++ext+hub//:type',
                                'toolchain_type_owner': 'foo@_',
                            },
                            {
                                'label': '@@foo++ext+hub//:own',
                                'toolchain_type': '@@foo+//:type',
                                'toolchain_type_owner': 'foo@_',
                            },
                        ],
                    },
                    {
                        'pattern': '//:alias_tc',
                        'targets': [{
                            'label': '@@foo+//:alias_tc',
                            'toolchain_type': '@@bar+//:type',
                            'toolchain_type_owner': 'bar@_',
                        }],
                    },
                ],
            },
        ],
        [json.loads(line) for line in stdout],
    )

  def testShowToolchainsFilteredByType(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_toolchains',
            '--toolchain_type=@foo//:type_alias',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        [
            '## foo@_:',
            '//:all',
            '  @@foo+//:own (type @@foo+//:type)',
            '@hub//:all',
            '  @@foo++ext+hub//:own (type @@foo+//:type)',
            '',
        ],
        stdout,
    )

    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_toolchains',
            'bar',
            '--base_module=foo',
            '--toolchain_type=//:type',
        ],
        rstrip=True,
    )
    self.assertListEqual(['## bar@_:', ''], stdout)

    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_toolchains',
            '<root>',
            '--base_module=my_project',
            '--toolchain_type=@bar//:type',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:root_tc',
            '  @@//:root_tc (type @@bar+//:type from bar@_)',
            '',
        ],
        stdout,
    )

  def testShowToolchainsInvalidType(self):
    self.setUpRegistrations()
    exit_code, _, stderr = self.RunBazel(
        ['mod', 'show_toolchains', '--toolchain_type=@foo//:own'],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'ERROR: In --toolchain_type @foo//:own option: @@foo+//:own is a'
        " toolchain rule, not a toolchain_type rule. Type 'bazel help mod' for"
        ' syntax and help.',
        stderr,
    )

  def testShowToolchainsUnicode(self):
    self.ScratchFile('MODULE.bazel', ['register_toolchains("//:tc_äöü€🌱")'])
    self.ScratchFile(
        'BUILD',
        [
            'toolchain_type(name = "type_äöü€🌱")',
            'toolchain(',
            '  name = "tc_äöü€🌱",',
            '  toolchain_type = ":type_äöü€🌱",',
            '  toolchain = ":impl",',
            ')',
            'filegroup(name = "impl")',
        ],
    )

    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_toolchains',
            '<root>',
            '--toolchain_type=//:type_äöü€🌱',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:tc_äöü€🌱',
            '  @@//:tc_äöü€🌱 (type @@//:type_äöü€🌱)',
            '',
        ],
        stdout,
    )

    _, stdout, _ = self.RunBazel(
        ['mod', 'show_toolchains', '<root>', '--output=json']
    )
    self.assertListEqual(
        [{
            'module': '<root>',
            'registrations': [{
                'pattern': '//:tc_äöü€🌱',
                'targets': [{
                    'label': '@@//:tc_äöü€🌱',
                    'toolchain_type': '@@//:type_äöü€🌱',
                    'toolchain_type_owner': '<root>',
                }],
            }],
        }],
        [json.loads(line) for line in stdout],
    )

  def testShowToolchainsIgnoresUnrelatedExtensions(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:ext.bzl", "ext")',
            'use_repo(ext, "broken")',
            'register_toolchains("//:tc")',
        ],
    )
    self.ScratchFile(
        'BUILD',
        [
            'toolchain_type(name = "type")',
            (
                'toolchain(name = "tc", toolchain_type = ":type", toolchain ='
                ' ":impl")'
            ),
            'filegroup(name = "impl")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        ['ext = module_extension(lambda mctx: fail("broken extension"))'],
    )
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_toolchains', '<root>'], rstrip=True
    )
    self.assertListEqual(
        ['## <root>:', '//:tc', '  @@//:tc (type @@//:type)', ''],
        stdout,
    )

  def testShowToolchainsReportsErrors(self):
    self.setUpRegistrations(
        extra_foo_registrations=[
            'register_toolchains("//:missing", "//configurable:all",'
            ' "//broken:all", "//broken_type_user:all")'
        ]
    )
    self.ScratchFile('foo/broken_type/BUILD', ['alias(name = "type")'])
    self.ScratchFile(
        'foo/broken_type_user/BUILD',
        [
            'toolchain(',
            '  name = "broken_type_user",',
            '  toolchain_type = "//broken_type:type",',
            '  toolchain = "//:impl",',
            ')',
        ],
    )
    self.ScratchFile(
        'foo/broken/BUILD',
        [
            'toolchain(',
            '  name = "present",',
            '  toolchain_type = "@bar//:type",',
            '  toolchain = "//:impl",',
            ')',
            'fail("incomplete toolchain package")',
        ],
    )
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_toolchains', 'foo', '--output=json'],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'ERROR: Results are incomplete as 4 registered patterns or targets'
        " couldn't be analyzed.",
        stderr,
    )
    registrations = json.loads(stdout[0])['registrations']
    self.assertEqual('//:missing', registrations[3]['pattern'])
    self.assertNotIn('targets', registrations[3])
    self.assertIn(
        "no such target '@@foo+//:missing'", registrations[3]['error']
    )
    self.assertEqual(
        {
            'pattern': '//configurable:all',
            'targets': [{
                'label': '@@foo+//configurable:configurable',
                'error': (
                    '@@foo+//:configurable_type selects its actual target'
                    ' based on the configuration'
                ),
            }],
        },
        registrations[4],
    )
    self.assertEqual(
        {
            'pattern': '//broken:all',
            'error': 'target pattern matched a package containing errors',
        },
        registrations[5],
    )
    self.assertEqual(
        {
            'pattern': '//broken_type_user:all',
            'targets': [{
                'label': '@@foo+//broken_type_user:broken_type_user',
                'error': 'package @@foo+//broken_type contains errors',
            }],
        },
        registrations[6],
    )

  def testShowToolchainsReportsRepoErrors(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repos = use_extension("//:ext.bzl", "repos")',
            'use_repo(repos, "broken_repo")',
            'broken_ext = use_extension("//:ext.bzl", "broken_ext")',
            'use_repo(broken_ext, "broken_ext_repo")',
            'register_toolchains(',
            '    "@no_such_repo//:all",',
            '    "@broken_repo//:all",',
            '    "@broken_ext_repo//:all",',
            '    "//:all",',
            ')',
        ],
    )
    self.ScratchFile(
        'BUILD',
        [
            'toolchain_type(name = "type")',
            (
                'toolchain(name = "tc", toolchain_type = ":type", toolchain ='
                ' ":impl")'
            ),
            'toolchain(',
            '    name = "broken_type_tc",',
            '    toolchain_type = "@broken_ext_repo//:type",',
            '    toolchain = ":impl",',
            ')',
            'filegroup(name = "impl")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _broken_repo_impl(rctx):',
            '    fail("broken repo")',
            'broken_repo = repository_rule(_broken_repo_impl)',
            'repos = module_extension(',
            '    lambda mctx: broken_repo(name = "broken_repo"),',
            ')',
            (
                'broken_ext = module_extension(lambda mctx: fail("broken'
                ' extension"))'
            ),
        ],
    )
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_toolchains', '<root>'], rstrip=True, allow_failure=True
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'ERROR: Results are incomplete as 4 registered patterns or targets'
        " couldn't be analyzed.",
        stderr,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '@no_such_repo//:all',
            (
                "  error: No repository visible as '@no_such_repo' from main"
                ' repository'
            ),
            '@broken_repo//:all',
            '  error: broken repo',
            '@broken_ext_repo//:all',
            (
                '  error: error evaluating module extension'
                ' @@//:ext.bzl%broken_ext'
            ),
            '//:all',
            (
                '  @@//:broken_type_tc (error: error evaluating module'
                ' extension @@//:ext.bzl%broken_ext)'
            ),
            '  @@//:tc (type @@//:type)',
            '',
        ],
        stdout,
    )

  def testShowToolchainsRestrictNonRootRegistrations(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_toolchains',
            'my_project',
            'foo',
            'bar',
            '--incompatible_restrict_non_root_registrations',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:root_tc',
            '  @@//:root_tc (type @@bar+//:type from bar@_)',
            '',
            '## foo@_:',
            '//:all',
            '  @@foo+//:foreign (type @@bar+//:type from bar@_, ignored)',
            '  @@foo+//:own (type @@foo+//:type)',
            '@hub//:all',
            (
                '  @@foo++ext+hub//:foreign (type @@bar+//:type from bar@_,'
                ' ignored)'
            ),
            '  @@foo++ext+hub//:local (type @@foo++ext+hub//:type)',
            '  @@foo++ext+hub//:own (type @@foo+//:type)',
            '//:alias_tc',
            '  @@foo+//:alias_tc (type @@bar+//:type from bar@_, ignored)',
            '',
            '## bar@_:',
            '//:all',
            '  @@bar+//:bar_tc (type @@bar+//:type)',
            '',
        ],
        stdout,
    )

  def testShowToolchainsRestrictNonRootRegistrationsJson(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel([
        'mod',
        'show_toolchains',
        '--incompatible_restrict_non_root_registrations',
        '--toolchain_type=@bar//:type',
        '--output=json',
    ])
    self.assertListEqual(
        [
            {
                'module': '<root>',
                'registrations': [{
                    'pattern': '//:root_tc',
                    'targets': [{
                        'label': '@@//:root_tc',
                        'toolchain_type': '@@bar+//:type',
                        'toolchain_type_owner': 'bar@_',
                    }],
                }],
            },
            {
                'module': 'foo@_',
                'registrations': [
                    {
                        'pattern': '//:all',
                        'targets': [{
                            'label': '@@foo+//:foreign',
                            'toolchain_type': '@@bar+//:type',
                            'toolchain_type_owner': 'bar@_',
                            'ignored': True,
                        }],
                    },
                    {
                        'pattern': '@hub//:all',
                        'targets': [{
                            'label': '@@foo++ext+hub//:foreign',
                            'toolchain_type': '@@bar+//:type',
                            'toolchain_type_owner': 'bar@_',
                            'ignored': True,
                        }],
                    },
                    {
                        'pattern': '//:alias_tc',
                        'targets': [{
                            'label': '@@foo+//:alias_tc',
                            'toolchain_type': '@@bar+//:type',
                            'toolchain_type_owner': 'bar@_',
                            'ignored': True,
                        }],
                    },
                ],
            },
            {
                'module': 'bar@_',
                'registrations': [{
                    'pattern': '//:all',
                    'targets': [{
                        'label': '@@bar+//:bar_tc',
                        'toolchain_type': '@@bar+//:type',
                        'toolchain_type_owner': 'bar@_',
                    }],
                }],
            },
        ],
        [json.loads(line) for line in stdout],
    )

  def testShowExecutionPlatforms(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        ['mod', 'show_execution_platforms'], rstrip=True
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:root_platform',
            '  @@//:root_platform',
            '',
            '## foo@_:',
            '//:platform',
            '  @@foo+//:platform',
            '',
        ],
        stdout,
    )

  def testShowExecutionPlatformsRestrictNonRootRegistrations(self):
    self.setUpRegistrations()
    _, stdout, _ = self.RunBazel(
        [
            'mod',
            'show_execution_platforms',
            '--incompatible_restrict_non_root_registrations',
        ],
        rstrip=True,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:root_platform',
            '  @@//:root_platform',
            '',
            '## foo@_:',
            '//:platform',
            '  @@foo+//:platform (ignored)',
            '',
        ],
        stdout,
    )

  def testShowExecutionPlatformsReportsErrors(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'register_execution_platforms("//:all", "//:impl",'
            ' "//:platform_select")'
        ],
    )
    self.ScratchFile(
        'BUILD',
        [
            'platform(name = "platform")',
            'alias(name = "platform_alias", actual = ":platform")',
            (
                'config_setting(name = "opt", values = {"compilation_mode":'
                ' "opt"})'
            ),
            'alias(',
            '  name = "platform_select",',
            (
                '  actual = select({":opt": ":platform",'
                ' "//conditions:default": ":platform"}),'
            ),
            ')',
            'alias(name = "impl_alias", actual = ":impl")',
            'filegroup(name = "impl")',
        ],
    )
    exit_code, stdout, stderr = self.RunBazel(
        ['mod', 'show_execution_platforms'], rstrip=True, allow_failure=True
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'ERROR: Results are incomplete as 3 registered patterns or targets'
        " couldn't be analyzed.",
        stderr,
    )
    self.assertListEqual(
        [
            '## <root>:',
            '//:all',
            (
                '  @@//:impl_alias (error: @@//:impl is a filegroup rule, not a'
                ' platform)'
            ),
            '  @@//:platform',
            '  @@//:platform_alias',
            '//:impl',
            (
                '  @@//:impl (error: @@//:impl is a filegroup rule, not a'
                ' platform)'
            ),
            '//:platform_select',
            (
                '  @@//:platform_select (error: @@//:platform_select selects'
                ' its actual target based on the configuration)'
            ),
            '',
        ],
        stdout,
    )

  def testModCommandWithCycleDoesNotCrash(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "cycle_test")',
            'cycle_ext = use_extension("//:cycle_def.bzl", "cycle_ext")',
            'use_repo(cycle_ext, "cycle_repo")',
        ],
    )
    self.ScratchFile(
        'cycle_def.bzl',
        [
            'load("@cycle_repo//:defs.bzl", "dummy")',
            'def _cycle_impl(ctx):',
            '    pass',
            'cycle_ext = module_extension(implementation=_cycle_impl)',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    exit_code, _, stderr = self.RunBazel(
        ['mod', 'graph'],
        rstrip=True,
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    stderr_str = '\n'.join(stderr)
    self.assertNotIn(
        'FATAL: bazel crashed due to an internal error', stderr_str
    )
    self.assertNotIn('UnsupportedOperationException', stderr_str)
    self.assertIn('Circular definition of repositories', stderr_str)


if __name__ == '__main__':
  absltest.main()
