# pylint: disable=g-backslash-continuation
# Copyright 2025 The Bazel Authors. All rights reserved.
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
# pylint: disable=g-long-ternary
# pylint: disable=g-bad-todo

import os
import shutil
import tempfile
from absl.testing import absltest
from src.test.py.bazel.bzlmod import remote_repo_contents_cache_test_base

# Whether repos containing symlinks that point out of the repo can be added to
# the remote repo contents cache. If False, such repos are refetched instead of
# being restored from the cache.
# TODO(#30160): Flip to True once the overlay file system supports resolving
# symlinks across its backing file systems.
CROSS_REPO_SYMLINKS_CACHEABLE = False


class RemoteRepoContentsCacheTest(
    remote_repo_contents_cache_test_base.RemoteRepoContentsCacheTestBase
):

  def testCachedAfterCleanExpunge(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.file("._.", "cached contents")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging, without using repo contents cache: not cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel([
        '--noexperimental_remote_repo_contents_cache',
        'build',
        '@my_repo//:haha',
    ])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testNonUtf8RepositoryPathsAreRefetched(self):
    if not self.IsLinux():
      self.skipTest('requires arbitrary POSIX filename bytes')
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'MODULE.bazel',
        ['repo = use_repo_rule("//:repo.bzl", "repo")']
        + [
            f'repo(name = "{kind}", kind = "{kind}")'
            for kind in ('names', 'target', 'valid')
        ],
    )
    self.ScratchFile(
        'make.sh',
        [
            r'replacement=$(printf "\357\277\275")',
            'case "$1" in',
            (
                r'  names) echo original > "$(printf "\377")"; echo other >'
                r' "$replacement";;'
            ),
            r'  target) ln -s "$(printf "\376")" link;;',
            '  valid) echo valid > "$replacement";;',
            'esac',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _impl(ctx):',
            (
                '  result = ctx.execute(["sh", ctx.path(Label("//:make.sh")),'
                ' ctx.attr.kind])'
            ),
            '  if result.return_code: fail(result.stderr)',
            '  ctx.file("BUILD.bazel", "filegroup(name=\'ok\')")',
            '  print("FETCHED " + ctx.attr.kind)',
            '  return ctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_impl, attrs={"kind": attr.string()})',
        ],
    )

    args = ['query', 'set(@names//:ok @target//:ok @valid//:ok)']
    self.RunBazel(args)
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(args)
    log = '\n'.join(stderr)
    self.assertIn('FETCHED names', log)
    self.assertIn('FETCHED target', log)
    self.assertNotIn('FETCHED valid', log)
    names = os.fsencode(self.RepoDir('names'))
    with open(os.path.join(names, b'\xff'), 'rb') as f:
      self.assertEqual(f.read(), b'original\n')
    with open(os.path.join(names, '\ufffd'.encode()), 'rb') as f:
      self.assertEqual(f.read(), b'other\n')
    link = os.path.join(os.fsencode(self.RepoDir('target')), b'link')
    self.assertEqual(os.readlink(link), b'\xfe')

  def testMaterializationPreservesExecutableBits(self):
    if self.IsWindows():
      self.skipTest('POSIX executable permissions')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'source = use_repo_rule("//:repos.bzl", "source")',
            'source(name = "source")',
            'copy = use_repo_rule("//:repos.bzl", "copy")',
            'copy(name = "copy", data = "@source//:plain.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repos.bzl',
        [
            'def _source(rctx):',
            (
                '  rctx.file("BUILD.bazel",'
                " \"exports_files(['plain.txt'])\\n"
                "filegroup(name='metadata_only')\")"
            ),
            '  rctx.file("plain.txt", "contents", executable=False)',
            '  rctx.file("run.sh", "contents", executable=True)',
            '  rctx.file("helper.bzl", "VALUE = 1", executable=False)',
            '  print("FETCHED SOURCE")',
            '  return rctx.repo_metadata(reproducible=True)',
            'source = repository_rule(_source)',
            'def _copy(rctx):',
            '  directory = rctx.path(rctx.attr.data).dirname',
            (
                '  result = rctx.execute(["cp", "-Rp", str(directory) + "/.",'
                ' "."])'
            ),
            '  if result.return_code:',
            '    fail(result.stderr)',
            '  return rctx.repo_metadata()',
            'copy = repository_rule(_copy, attrs={"data": attr.label()})',
        ],
    )
    source_dir = self.RepoDir('source')
    copy_dir = self.RepoDir('copy')

    def assert_modes():
      for directory in (source_dir, copy_dir):
        for name, executable in (
            ('plain.txt', False),
            ('run.sh', True),
            ('helper.bzl', False),
        ):
          with self.subTest(directory=directory, name=name):
            path = os.path.join(directory, name)
            self.assertEqual(bool(os.stat(path).st_mode & 0o111), executable)

    _, _, stderr = self.RunBazel(['build', '@copy//:metadata_only'])
    self.assertIn('FETCHED SOURCE', '\n'.join(stderr))
    assert_modes()

    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@source//:metadata_only'])
    self.assertNotIn('FETCHED SOURCE', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(source_dir, 'plain.txt')))
    self.assertFalse(
        os.stat(os.path.join(source_dir, 'helper.bzl')).st_mode & 0o111
    )

    _, _, stderr = self.RunBazel(['build', '@copy//:metadata_only'])
    self.assertNotIn('FETCHED SOURCE', '\n'.join(stderr))
    assert_modes()

    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@copy//:metadata_only'])
    self.assertNotIn('FETCHED SOURCE', '\n'.join(stderr))
    assert_modes()

  def testLocalRepoContentsCacheInteraction(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    repo_contents_cache = tempfile.mkdtemp(dir=os.environ['TEST_TMPDIR'])
    _, _, stderr = self.RunBazel([
        'build',
        '@my_repo//:haha',
        '--repo_contents_cache=' + repo_contents_cache,
    ])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: cached, hits the local repo contents cache
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel([
        'build',
        '@my_repo//:haha',
        '--repo_contents_cache=' + repo_contents_cache,
    ])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After cleaning out local repo contents cache: cached, hits the remote
    # cache
    self.RunBazel(['clean', '--expunge'])
    # Deleting the cache fails on Windows, so we just use a different directory.
    _, _, stderr = self.RunBazel([
        'build',
        '@my_repo//:haha',
        '--repo_contents_cache=' + repo_contents_cache + '2',
    ])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging, without using any repo contents cache: not cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel([
        '--noexperimental_remote_repo_contents_cache',
        'build',
        '@my_repo//:haha',
    ])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testNotCachedWhenPredeclaredInputsChange(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo", data = 1)',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl, attrs={"data":attr.int()})',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change predeclared inputs: not cached
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo", data = 2)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change back to previous predeclared inputs: cached (even after expunging)
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo", data = 1)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testNotCachedWhenRecordedInputsChange_dynamicDep(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.watch(Label("@//:data file.txt"))',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    self.ScratchFile('data file.txt', ['one'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change recorded inputs: not cached
    self.ScratchFile('data file.txt', ['two'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change back to previous recorded inputs: cached (even after expunging)
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('data file.txt', ['one'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testNotCachedWhenRecordedInputsChange_staticDep(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.os.environ.get("LOLOL")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl, environ = ["LOLOL"])',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], env_add={'LOLOL': 'lol'}
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change recorded inputs: not cached
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], env_add={'LOLOL': 'kek'}
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Change back to previous recorded inputs: cached (even after expunging)
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], env_add={'LOLOL': 'lol'}
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testRecordedInputs_differentValues(self):
    platform_file = self.ScratchFile('platform.txt')

    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'platform_dependent_repo ='
                ' use_repo_rule("//:platform_dependent_repo.bzl",'
                ' "platform_dependent_repo")'
            ),
            'platform_dependent_repo(name = "platform_dependent_repo")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'genrule(',
            '  name = "show_platform",',
            '  outs = ["platform.txt"],',
            '  cmd = "cat $(location @my_repo//:data.txt) > $@",',
            '  srcs = ["@my_repo//:data.txt"],',
            ')',
        ],
    )
    self.ScratchFile(
        'platform_dependent_repo.bzl',
        [
            'def _platform_dependent_repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  print("DETERMINING PLATFORM")',
            '  platform = rctx.read(rctx.path("%s"))'
            % platform_file.replace('\\', '\\\\'),
            '  rctx.file("data.txt", platform)',
            (
                'platform_dependent_repo ='
                ' repository_rule(_platform_dependent_repo_impl)'
            ),
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            (
                '  platform ='
                ' rctx.read(Label("@platform_dependent_repo//:data.txt"))'
            ),
            '  print("JUST FETCHED ON " + platform)',
            '  rctx.file("data.txt", platform)',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch on Linux: not cached
    self.ScratchFile('platform.txt', ['Linux'])
    _, _, stderr = self.RunBazel(['build', '//:show_platform'])
    self.assertIn('DETERMINING PLATFORM', '\n'.join(stderr))
    self.assertIn('JUST FETCHED ON Linux', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/platform.txt')) as f:
      self.assertEqual(f.read().strip(), 'Linux')

    # First fetch on macOS: not cached
    self.ScratchFile('platform.txt', ['macOS'])
    _, _, stderr = self.RunBazel(['build', '//:show_platform'])
    self.assertIn('DETERMINING PLATFORM', '\n'.join(stderr))
    self.assertIn('JUST FETCHED ON macOS', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/platform.txt')) as f:
      self.assertEqual(f.read().strip(), 'macOS')

    # Second fetch on Linux: cached
    self.ScratchFile('platform.txt', ['Linux'])
    _, _, stderr = self.RunBazel(['build', '//:show_platform'])
    self.assertIn('DETERMINING PLATFORM', '\n'.join(stderr))
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/platform.txt')) as f:
      self.assertEqual(f.read().strip(), 'Linux')

    # Second fetch on macOS: cached
    self.ScratchFile('platform.txt', ['macOS'])
    _, _, stderr = self.RunBazel(['build', '//:show_platform'])
    self.assertIn('DETERMINING PLATFORM', '\n'.join(stderr))
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/platform.txt')) as f:
      self.assertEqual(f.read().strip(), 'macOS')

  def testRecordedInputs_labelWithSpace(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel', ['exports_files(["input with space.txt"])'])
    self.ScratchFile('input with space.txt', ['input'])
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            (
                '  rctx.file("data.txt", rctx.read(Label("//:input with'
                ' space.txt")))'
            ),
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # The recorded input with a space in its name is found in the cache.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

  def testRecordedInputs_lostBatch(self):
    # An intermediate cache entry stores its batches of recorded inputs as
    # stdout. A cache that doesn't check stdout when serving an action result
    # can return the entry after evicting that blob, which must not keep the
    # entry from being rewritten.
    self.StopRemoteWorker()
    self._worker_port = self.StartRemoteWorker(
        ['--noaction_cache_integrity_check']
    )
    self.ScratchFile('.bazelrc', self.BazelrcLines())
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel', ['exports_files(["input.txt"])'])
    self.ScratchFile('input.txt', ['input'])
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", rctx.read(Label("//:input.txt")))',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # The repo is refetched after its batch of recorded inputs is lost.
    self.DeleteCasEntry(b'FILE:@@//input.txt\n')
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # The refetch rewrote the entry, so it is found after expunging.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

  def testRecordedInputs_missingRepoMapping(self):
    # Constructing a Label with an apparent repo name that isn't mapped records
    # the missing mapping, which must validate as missing when the repo is
    # looked up again.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  unused = Label("@optional_missing//:unused")',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "data")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # The marker file is still valid after a restart of the server.
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

    # The cache entry is found after expunging.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

  def testRecordedInputs_differentInputs(self):
    platform_file = self.ScratchFile('platform.txt')

    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'platform_dependent_binary ='
                ' use_repo_rule("//:platform_dependent_binary.bzl",'
                ' "platform_dependent_binary")'
            ),
            'platform_dependent_binary(name = "platform_dependent_binary")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'genrule(',
            '  name = "show_data",',
            '  outs = ["data.txt"],',
            '  cmd = "cat $(location @my_repo//:data.txt) > $@",',
            '  srcs = ["@my_repo//:data.txt"],',
            ')',
        ],
    )
    self.ScratchFile(
        'platform_dependent_binary.bzl',
        [
            'def _platform_dependent_binary_impl(rctx):',
            '  rctx.file("BUILD")',
            '  platform = rctx.read(rctx.path("%s")).strip()'
            % platform_file.replace('\\', '\\\\'),
            '  print("DETERMINED PLATFORM (%s)" % platform)',
            '  if platform == "Windows":',
            '    rctx.file("binary.exe", "PE")',
            '  else:',
            '    rctx.file("binary.sh", "ELF")',
            (
                'platform_dependent_binary ='
                ' repository_rule(_platform_dependent_binary_impl)'
            ),
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            # Simulate a uname -s by reading from a file instead of using
            # rctx.execute (more complex to mock) or rctx.os.name (which may be
            # tracked as an input in the future, making this test vacuous).
            '  platform = rctx.read(rctx.path("%s"), watch = "no").strip()'
            % platform_file.replace('\\', '\\\\'),
            '  ext = ".exe" if platform == "Windows" else ".sh"',
            # Simulate rctx.execute with a watched binary.
            (
                '  out = rctx.read(Label("@platform_dependent_binary//:binary"'
                ' + ext))'
            ),
            '  rctx.file("data.txt", out)',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch on Linux: not cached
    self.ScratchFile('platform.txt', ['Linux'])
    _, _, stderr = self.RunBazel(['build', '//:show_data'])
    self.assertIn('DETERMINED PLATFORM (Linux)', '\n'.join(stderr))
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/data.txt')) as f:
      self.assertEqual(f.read().strip(), 'ELF')

    # First fetch on Windows: not cached
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('platform.txt', ['Windows'])
    _, _, stderr = self.RunBazel(['build', '//:show_data'])
    self.assertIn('DETERMINED PLATFORM (Windows)', '\n'.join(stderr))
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/data.txt')) as f:
      self.assertEqual(f.read().strip(), 'PE')

    # Second fetch on Linux: cached
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('platform.txt', ['Linux'])
    _, _, stderr = self.RunBazel(['build', '//:show_data'])
    self.assertIn('DETERMINED PLATFORM (Linux)', '\n'.join(stderr))
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/data.txt')) as f:
      self.assertEqual(f.read().strip(), 'ELF')

    # Second fetch on Windows: cached
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('platform.txt', ['Windows'])
    _, _, stderr = self.RunBazel(['build', '//:show_data'])
    self.assertIn('DETERMINED PLATFORM (Windows)', '\n'.join(stderr))
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(self.Path('bazel-bin/data.txt')) as f:
      self.assertEqual(f.read().strip(), 'PE')

  def testNoThrashingBetweenWorkspaces(self):
    module_bazel_lines = [
        'repo = use_repo_rule("//:repo.bzl", "repo")',
        'repo(name = "my_repo")',
    ]
    repo_bzl_lines = [
        'def _repo_impl(rctx):',
        '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
        '  rctx.os.environ.get("LOLOL")',
        '  print("JUST FETCHED")',
        '  return rctx.repo_metadata(reproducible=True)',
        'repo = repository_rule(_repo_impl, environ = ["LOLOL"])',
    ]
    # Set up two workspaces with exactly the same repo definition (same
    # predeclared inputs)
    dir_a = self.ScratchDir('a')
    dir_b = self.ScratchDir('b')
    self.ScratchFile('a/MODULE.bazel', module_bazel_lines)
    self.ScratchFile('b/MODULE.bazel', module_bazel_lines)
    self.ScratchFile('a/BUILD.bazel')
    self.ScratchFile('b/BUILD.bazel')
    self.ScratchFile('a/repo.bzl', repo_bzl_lines)
    self.ScratchFile('b/repo.bzl', repo_bzl_lines)
    self.CopyFile(self.Path('.bazelrc'), 'a/.bazelrc')
    self.CopyFile(self.Path('.bazelrc'), 'b/.bazelrc')

    repo_dir_a = self.RepoDir('my_repo', cwd=dir_a)
    repo_dir_b = self.RepoDir('my_repo', cwd=dir_b)

    # First fetch in A: not cached
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], cwd=dir_a, env_add={'LOLOL': 'lol'}
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir_a, 'BUILD')))

    # Fetch in B (with same env variable): cached
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], cwd=dir_b, env_add={'LOLOL': 'lol'}
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir_b, 'BUILD')))

    # Change env variable: not cached
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], cwd=dir_b, env_add={'LOLOL': 'rofl'}
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir_b, 'BUILD')))

    # Building A again even after expunging: cached
    self.RunBazel(['clean', '--expunge'], cwd=dir_a)
    _, _, stderr = self.RunBazel(
        ['build', '@my_repo//:haha'], cwd=dir_a, env_add={'LOLOL': 'rofl'}
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir_a, 'BUILD')))

  def testAccessFromOtherRepo_read(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            # Verify that directories are materialized correctly.
            '  rctx.file("subdir/file.txt", "hello")',
            '  rctx.file("subdir/empty_dir/.keep")',
            '  rctx.delete("subdir/empty_dir/.keep")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    other_repo_dir = self.RepoDir('other')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: fetch my_repo only, not materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'subdir')))

    # Fetch other: my_repo materialized
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(other_repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'subdir/file.txt')))
    with open(os.path.join(repo_dir, 'subdir/file.txt')) as f:
      self.assertEqual(f.read(), 'hello')
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'subdir/empty_dir')))

    # Materialized repo is not refetched after a shutdown
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(other_repo_dir, 'BUILD')))

  def testAccessFromOtherRepo_withoutRemoteCache(self):
    # Regression test for a crash when a command that doesn't configure a remote
    # cache accesses a repo that a previous cached build injected into the
    # in-memory overlay file system but didn't materialize to disk: the
    # in-memory contents can't be served, so such repos must be re-fetched
    # from scratch.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # Populate the cache: my_repo is materialized as a side effect of fetching
    # other, which reads my_repo's BUILD file.
    self.RunBazel(['build', '@other//:haha'])

    # After expunging, fetch my_repo only: it is injected from the cache but not
    # materialized to disk and kept in memory for subsequent commands.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Access my_repo from a command without a remote cache (same server). Its
    # in-memory contents can't be served, so it must be re-fetched from scratch.
    _, _, stderr = self.RunBazel(['build', '@other//:haha', '--remote_cache='])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testActionInput_withoutRemoteCache(self):
    # Like testAccessFromOtherRepo_withoutRemoteCache, but the in-memory repo is
    # accessed as a source file consumed by an action (which goes through the
    # file system's getInputStream) rather than via ctx.path()/materialization.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'genrule(',
            '    name = "gen",',
            '    srcs = ["@my_repo//:data.txt"],',
            '    outs = ["out.txt"],',
            '    cmd = "cp $< $@",',
            ')',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("data.txt", "from my_repo")',
            (
                '  rctx.file("BUILD", "exports_files([\'data.txt\'])\\n'
                "filegroup(name='haha')\")"
            ),
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # Populate the cache by building the genrule, which reads my_repo's
    # data.txt.
    self.RunBazel(['build', '//:gen'])

    # After expunging, fetch my_repo without reading data.txt: it is injected
    # from the cache but not materialized to disk and kept in memory.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'data.txt')))

    # Build the genrule from a command without a remote cache (same server). The
    # action input lives only in memory and can't be served, so my_repo must be
    # re-fetched from scratch.
    _, _, stderr = self.RunBazel(['build', '//:gen', '--remote_cache='])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))

  def testAccessFromOtherRepo_symlink(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            '  rctx.symlink(rctx.path(rctx.attr.build_file), "BUILD")',
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    other_repo_dir = self.RepoDir('other')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: fetch my_repo only, not materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Fetch other: my_repo materialized
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(other_repo_dir, 'BUILD')))

    # Materialized repo is not refetched after a shutdown
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(other_repo_dir, 'BUILD')))

  def testAccessFromOtherRepo_symlinkInNonCachedRepo(self):
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'link_repo = use_repo_rule("//:link_repo.bzl", "link_repo")',
            'link_repo(name = "link")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", build_file = "@link//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'link_repo.bzl',
        [
            'def _link_repo_impl(rctx):',
            '  rctx.symlink("../+repo+my_repo/BUILD", "BUILD")',
            '  return rctx.repo_metadata()',
            'link_repo = repository_rule(_link_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    other_repo_dir = self.RepoDir('other')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha', '@other//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: fetch my_repo only, not materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Fetch other, which accesses link, which has a relative symlink into
    # my_repo: my_repo must be materialized.
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(other_repo_dir, 'BUILD')))

  def testGlobThroughSymlinkIntoCachedRepo_coldServer(self):
    # A repo that isn't cached symlinks a directory of a cached repo into its
    # tree and globs through it. A server that hasn't looked up the cached repo
    # yet serves nothing for it, so the glob depends on the native repo's
    # marker file making the cached repo a dependency.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'native_repo = use_repo_rule("//:repos.bzl", "native_repo")',
            'cached_repo = use_repo_rule("//:repos.bzl", "cached_repo")',
            'native_repo(name = "a")',
            'cached_repo(name = "b")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repos.bzl',
        [
            'def _cached_repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files(glob([\'tree/**\']))")',
            '  rctx.file("tree/sub/data.txt", "b")',
            '  return rctx.repo_metadata(reproducible = True)',
            'cached_repo = repository_rule(_cached_repo_impl)',
            'def _native_repo_impl(rctx):',
            '  rctx.symlink(Label("@b//:tree"), "aggregate/linked")',
            '  rctx.file("aggregate/native.txt", "a")',
            '  rctx.file(',
            '      "BUILD",',
            '      "filegroup(name = \'globbed\', srcs = glob([\'aggregate/**/*.txt\']))",',
            '  )',
            'native_repo = repository_rule(_native_repo_impl)',
        ],
    )
    query = ['query', 'deps(@a//:globbed)', '--output=label']

    _, stdout, _ = self.RunBazel(query)
    self.assertIn('//:aggregate/linked/sub/data.txt', '\n'.join(stdout))

    # The cached repo's materialized copy and marker are gone, e.g. after an
    # eviction, so a restarted server only learns about it from the cache.
    cached_repo_dir = self.RepoDir('b')
    shutil.rmtree(cached_repo_dir)
    os.remove(
        os.path.join(
            os.path.dirname(cached_repo_dir),
            '@' + os.path.basename(cached_repo_dir) + '.marker',
        )
    )
    self.RunBazel(['shutdown'])

    _, stdout, _ = self.RunBazel(query)
    stdout = '\n'.join(stdout)
    self.assertIn('//:aggregate/native.txt', stdout)
    self.assertIn('//:aggregate/linked/sub/data.txt', stdout)

  def testUseRepoFileInBuildRule_actionUsesCache(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(self.Path('bazel-bin/main/out.txt')))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging: repo and build action cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(self.Path('bazel-bin/main/out.txt')))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

  def do_testUseRepoFileInBuildRule_actionDoesNotUseCache(
      self, extra_flags=None
  ):
    if extra_flags is None:
      extra_flags = []
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:use_data'] + extra_flags)
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    self.assertTrue(os.path.exists(self.Path('bazel-bin/main/out.txt')))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging: repo and build action cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_data'] + extra_flags)
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    self.assertTrue(os.path.exists(self.Path('bazel-bin/main/out.txt')))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

  def testUseRepoFileInBuildRule_actionDoesNotUseCache(self):
    self.do_testUseRepoFileInBuildRule_actionDoesNotUseCache()

  def testUseRepoFileInBuildRule_actionDoesNotUseCache_withExplicitSandboxBase(
      self,
  ):
    tmpdir = self.ScratchDir('sandbox_base')
    self.do_testUseRepoFileInBuildRule_actionDoesNotUseCache(
        extra_flags=['--sandbox_base=' + tmpdir]
    )

  def testUseSourceDirectoryInBuildRule_actionDoesNotUseCache(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/30217.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'sysroot_dir\','
                " srcs=['sysroot'], visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("sysroot/include/data.txt", "source-directory-data")',
            # Verify that empty directories are materialized correctly.
            '  rctx.file("sysroot/empty_dir/.keep")',
            '  rctx.delete("sysroot/empty_dir/.keep")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "read_source_directory",',
            '  srcs = ["@my_repo//:sysroot_dir"],',
            '  outs = ["out.txt"],',
            (
                '  cmd = "cat $(location @my_repo//:sysroot_dir)/include/'
                'data.txt > $@",'
            ),
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    out = self.Path('bazel-bin/main/out.txt')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:read_source_directory'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(out) as f:
      self.assertEqual(f.read(), 'source-directory-data')

    # After expunging: the repo is a remote cache hit and is not fully
    # materialized, but the no-cache action still runs locally and must be able
    # to read the files below the source directory it depends on.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:read_source_directory'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'sysroot/include/data.txt'))
    )
    self.assertTrue(os.path.isdir(os.path.join(repo_dir, 'sysroot/empty_dir')))
    with open(out) as f:
      self.assertEqual(f.read(), 'source-directory-data')

  def testUseCachedRepositorySourceDirectoryInRemoteAction(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'sysroot\','
                " srcs=['.'], visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("include/data.txt", "source-directory-data")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "read_source_directory",',
            '  srcs = ["@my_repo//:sysroot"],',
            '  outs = ["out.txt"],',
            (
                '  cmd = "cat $(location @my_repo//:sysroot)/include/data.txt >'
                ' $@",'
            ),
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    # Populate the repository cache without caching the action.
    _, _, stderr = self.RunBazel(['query', '@my_repo//:sysroot'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.RunBazel(['clean', '--expunge'])

    _, _, stderr = self.RunBazel([
        'build',
        '//main:read_source_directory',
        '--spawn_strategy=remote',
        '--remote_executor=grpc://localhost:' + str(self._worker_port),
    ])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'include/data.txt')))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'source-directory-data')

  def testUseSourceDirectoryWithSymlinksInBuildRule_actionDoesNotUseCache(
      self,
  ):
    # Regression test for https://github.com/bazelbuild/bazel/issues/30217 with
    # symlinks below the source directory that point out of it, at a file and a
    # directory that are not themselves inputs of the action.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'sysroot_dir\','
                " srcs=['sysroot'], visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("shared/data.txt", "shared-data\\n")',
            '  rctx.file("shared/dir/nested.txt", "nested-data\\n")',
            '  rctx.symlink("shared/data.txt", "sysroot/link_to_file.txt")',
            '  rctx.symlink("shared/dir", "sysroot/link_to_dir")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "read_source_directory",',
            '  srcs = ["@my_repo//:sysroot_dir"],',
            '  outs = ["out.txt"],',
            (
                '  cmd = "cat $(location @my_repo//:sysroot_dir)/'
                'link_to_file.txt $(location @my_repo//:sysroot_dir)/'
                'link_to_dir/nested.txt > $@",'
            ),
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    out = self.Path('bazel-bin/main/out.txt')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:read_source_directory'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(out) as f:
      self.assertEqual(f.read(), 'shared-data\nnested-data\n')

    # After expunging: the repo is a remote cache hit and is not fully
    # materialized, but the no-cache action still runs locally and must be able
    # to read all files reachable through the source directory it depends on,
    # including via symlinks that point out of it.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:read_source_directory'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(
        os.path.islink(os.path.join(repo_dir, 'sysroot/link_to_file.txt'))
    )
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'shared/data.txt')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'shared/dir/nested.txt'))
    )
    with open(out) as f:
      self.assertEqual(f.read(), 'shared-data\nnested-data\n')

  def testUseSourceDirectoryAndFileInputsInBuildRule_actionsDoNotUseCache(
      self,
  ):
    # A source directory input can overlap with regular source file inputs of
    # other actions (e.g. via glob). Both are materialized out of the remote
    # repo contents cache in the same build, through subtree materialization
    # and per-file prefetching respectively, and must not conflict.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'sysroot_dir\','
                " srcs=['sysroot'], visibility=['//visibility:public'])\\n"
                "exports_files(glob(['sysroot/**']))\")"
            ),
            (
                '  rctx.file("sysroot/include/data.txt",'
                ' "source-directory-data\\n")'
            ),
            '  rctx.file("sysroot/include/other.txt", "file-input-data\\n")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "read_source_directory",',
            '  srcs = ["@my_repo//:sysroot_dir"],',
            '  outs = ["dir_out.txt"],',
            (
                '  cmd = "cat $(location @my_repo//:sysroot_dir)/include/'
                'data.txt $(location @my_repo//:sysroot_dir)/include/'
                'other.txt > $@",'
            ),
            '  tags = ["no-cache"],',
            ')',
            'genrule(',
            '  name = "read_files",',
            (
                '  srcs = ["@my_repo//:sysroot/include/data.txt",'
                ' "@my_repo//:sysroot/include/other.txt"],'
            ),
            '  outs = ["files_out.txt"],',
            (
                '  cmd = "cat $(location @my_repo//:sysroot/include/data.txt)'
                ' $(location @my_repo//:sysroot/include/other.txt) > $@",'
            ),
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    dir_out = self.Path('bazel-bin/main/dir_out.txt')
    files_out = self.Path('bazel-bin/main/files_out.txt')
    expected = 'source-directory-data\nfile-input-data\n'

    # First fetch: not cached
    _, _, stderr = self.RunBazel(
        ['build', '//main:read_source_directory', '//main:read_files']
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(dir_out) as f:
      self.assertEqual(f.read(), expected)
    with open(files_out) as f:
      self.assertEqual(f.read(), expected)

    # After expunging: the repo is a remote cache hit and both no-cache actions
    # run locally in the same build, materializing the same files through the
    # source directory subtree walk and per-file prefetching respectively.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(
        ['build', '//main:read_source_directory', '//main:read_files']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'sysroot/include/data.txt'))
    )
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'sysroot/include/other.txt'))
    )
    with open(dir_out) as f:
      self.assertEqual(f.read(), expected)
    with open(files_out) as f:
      self.assertEqual(f.read(), expected)

  def testUseRepoSymlinkInBuildRule_actionDoesNotUseCache(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/29656.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'link2.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            # A chain of symlinks ending at a regular file. Only link2.txt is a
            # declared input of the consuming action; link1.txt and data.txt are
            # reached purely by resolving it.
            '  rctx.symlink("data.txt", "link1.txt")',
            '  rctx.symlink("link1.txt", "link2.txt")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_link",',
            '  srcs = ["@my_repo//:link2.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    link2 = os.path.join(repo_dir, 'link2.txt')
    out = self.Path('bazel-bin/main/out.txt')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.islink(link2))
    self.assertTrue(os.path.exists(link2))
    with open(out) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging: the repo is a remote cache hit and is not fully
    # materialized, but the no-cache action still runs locally and must be able
    # to read the symlink it depends on.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.islink(link2))
    self.assertTrue(os.path.exists(link2))
    self.assertTrue(os.path.exists(out))
    with open(out) as f:
      self.assertEqual(f.read(), 'hello')

  def testTopLevelSymlinkToRepoFile(self):
    # A symlink action doesn't read its input, so it creates its output before
    # the file it points to has been downloaded. On Windows, the output is a
    # copy of that file unless symlinks are enabled, which can only be made once
    # the file is available.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/symlink.bzl',
        [
            'def _symlink_impl(ctx):',
            '  out = ctx.actions.declare_file(ctx.label.name + ".txt")',
            '  ctx.actions.symlink(output = out, target_file = ctx.file.src)',
            '  return [DefaultInfo(files = depset([out]))]',
            'symlink = rule(',
            '  implementation = _symlink_impl,',
            '  attrs = {"src": attr.label(allow_single_file = True)},',
            ')',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'load("//main:symlink.bzl", "symlink")',
            'symlink(name = "link", src = "@my_repo//:data.txt")',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    out = self.Path('bazel-bin/main/link.txt')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '//main:link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(out) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging: cached, with data.txt only being downloaded since the
    # top-level output points to it.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:link'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    with open(out) as f:
      self.assertEqual(f.read(), 'hello')

  def testSourceDirectoryWithSymlinkToDirectory_expandedExecutionLog(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/30264:
    # the expanded execution log walks directory inputs on the overlay file
    # system and used to crash Bazel on a symlink that resolves to a directory.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'dir\','
                " srcs=['pkg'], visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("pkg/sub/data.txt", "hello")',
            # A symlink pointing at a sibling directory.
            '  rctx.symlink("pkg/sub", "pkg/sub_link")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_dir",',
            '  srcs = ["@my_repo//:dir"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $(location @my_repo//:dir)/sub/data.txt > $@",',
            ')',
        ],
    )

    # First build: the repo is fetched to disk and the action executes locally,
    # seeding the remote cache.
    _, _, stderr = self.RunBazel(['build', '//main:use_dir'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging, the repo is served from the in-memory overlay file
    # system and the action is a remote cache hit, so its inputs are never
    # staged locally. Logging the expanded execution log still walks the source
    # directory input on the overlay file system and encounters the symlink
    # that resolves to a directory.
    self.RunBazel(['clean', '--expunge'])
    exec_log = self.Path('exec_log.json')
    _, _, stderr = self.RunBazel([
        'build',
        '//main:use_dir',
        '--remote_download_outputs=minimal',
        '--execution_log_json_file=' + exec_log,
    ])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(exec_log) as f:
      log = f.read()
    self.assertIn('pkg/sub/data.txt', log)
    self.assertIn('main/out.txt', log)

  def testRepoSymlinkChainMaterializationIsConsistent(self):
    # Full repo materialization (triggered by another repo accessing my_repo)
    # and lazy action-input materialization (triggered by a local action
    # consuming a single symlink from my_repo) must produce the same on-disk
    # representation for the symlink chain, rather than e.g. collapsing the
    # chain to its resolved target in one case but not the other.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            (
                'other_repo_rule ='
                ' use_repo_rule("//:other_repo.bzl", "other_repo_rule")'
            ),
            'other_repo_rule(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'haha\')\\n'
                "exports_files(['link2.txt'])\")"
            ),
            '  rctx.file("data.txt", "hello")',
            # A chain of symlinks ending at a regular file.
            '  rctx.symlink("data.txt", "link1.txt")',
            '  rctx.symlink("link1.txt", "link2.txt")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Reading my_repo's BUILD through rctx.path, unlike reading it by
            # label, forces full materialization of my_repo.
            '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
            # other is not reproducible, so it is always fetched and re-triggers
            # materialization of my_repo from the cache.
            '  return rctx.repo_metadata()',
            (
                'other_repo_rule = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_link",',
            '  srcs = ["@my_repo//:link2.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    chain = ['link2.txt', 'link1.txt', 'data.txt']

    def snapshot():
      # Record a platform-independent structural layout: whether each path is a
      # symlink/file/absent and the contents it ultimately resolves to. The raw
      # symlink target string is intentionally not compared, as its
      # representation differs across platforms.
      layout = {}
      for name in chain:
        p = os.path.join(repo_dir, name)
        kind = (
            'symlink'
            if os.path.islink(p)
            else 'file'
            if os.path.isfile(p)
            else 'absent'
        )
        content = None
        if os.path.exists(p):
          with open(p) as f:
            content = f.read()
        layout[name] = (kind, content)
      return layout

    # Cold build: my_repo is fetched and uploaded to the remote repo contents
    # cache.
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # Full materialization: my_repo is restored from the cache into the overlay
    # and then fully materialized because other accesses it.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    full_layout = snapshot()
    self.assertEqual(full_layout['data.txt'], ('file', 'hello'))

    # Lazy action-input materialization: my_repo is restored from the cache into
    # the overlay and only the symlink consumed by the local action (and its
    # resolved target) is materialized.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    print('\n'.join(stderr))
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    action_layout = snapshot()

    # The symlink chain must be reproduced identically, not collapsed to its
    # resolved target: link2.txt and link1.txt must both remain symlinks (a
    # collapsed chain would drop the intermediate link1.txt) that resolve to the
    # file's contents.
    self.assertEqual(action_layout, full_layout)
    self.assertEqual(action_layout['link2.txt'], ('symlink', 'hello'))
    self.assertEqual(action_layout['link1.txt'], ('symlink', 'hello'))
    self.assertEqual(action_layout['data.txt'], ('file', 'hello'))
    if not self.IsWindows():
      # The exact relative symlink targets are reproduced (POSIX only, as the
      # representation is platform-dependent).
      self.assertEqual(
          os.readlink(os.path.join(repo_dir, 'link2.txt')), 'link1.txt'
      )
      self.assertEqual(
          os.readlink(os.path.join(repo_dir, 'link1.txt')), 'data.txt'
      )

  def doTestInputBelowSymlinkedDirectories(self, name):
    # The symlinks at the directories above an input of a local action must be
    # reproduced on disk rather than created as regular directories, which
    # would no longer match the contents of the repo and make its full
    # materialization fail.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            (
                'other_repo_rule ='
                ' use_repo_rule("//:other_repo.bzl", "other_repo_rule")'
            ),
            'other_repo_rule(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "exports_files('
                "['alias/inner_link/nested.txt'])\\n"
                "filegroup(name='inner_dir', srcs=['alias/inner_link'],"
                " visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("real/file.txt", "file")',
            '  rctx.file("real/subdir/nested.txt", "nested")',
            # A chain of directory symlinks with another directory symlink below
            # its target.
            '  rctx.symlink("real", "alias2")',
            '  rctx.symlink("alias2", "alias")',
            '  rctx.symlink("real/subdir", "real/inner_link")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Reading my_repo's BUILD forces full materialization of my_repo.
            '  rctx.read(rctx.path(rctx.attr.build_file))',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  return rctx.repo_metadata()',
            (
                'other_repo_rule = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_file",',
            '  srcs = ["@my_repo//:alias/inner_link/nested.txt"],',
            '  outs = ["use_file.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
            'genrule(',
            '  name = "use_source_directory",',
            '  srcs = ["@my_repo//:inner_dir"],',
            '  outs = ["use_source_directory.txt"],',
            '  cmd = "cat $</nested.txt > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    target = '//main:' + name
    out = self.Path('bazel-bin/main/%s.txt' % name)

    def assert_symlinks_reproduced():
      for link, link_target, resolved in [
          ('alias', 'alias2', 'real'),
          ('alias2', 'real', 'real'),
          ('real/inner_link', '../real/subdir', 'real/subdir'),
      ]:
        self.assertTrue(
            os.path.samefile(
                os.path.join(repo_dir, link), os.path.join(repo_dir, resolved)
            ),
            link,
        )
        if not self.IsWindows():
          # The exact relative symlink targets are reproduced (POSIX only, as
          # the representation is platform-dependent).
          self.assertEqual(
              os.readlink(os.path.join(repo_dir, link)), link_target
          )

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', target])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    # The symlinks replanted before uploading the repo must still resolve.
    assert_symlinks_reproduced()

    # After expunging: the repo is a remote cache hit and is not fully
    # materialized, but the no-cache action still runs locally and must be able
    # to read its input through the symlinks.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', target])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'real/file.txt')))
    assert_symlinks_reproduced()
    with open(out) as f:
      self.assertEqual(f.read(), 'nested')

    # Fetch other: my_repo is fully materialized, which plants the symlinks
    # again.
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    assert_symlinks_reproduced()
    with open(os.path.join(repo_dir, 'alias/file.txt')) as f:
      self.assertEqual(f.read(), 'file')

  def testUseRepoFileBelowSymlinkedDirectories_actionDoesNotUseCache(self):
    self.doTestInputBelowSymlinkedDirectories('use_file')

  def testUseSourceDirectoryBelowSymlinkedDirectories_actionDoesNotUseCache(
      self,
  ):
    self.doTestInputBelowSymlinkedDirectories('use_source_directory')

  def testMaterializationReproducesSymlinkLoops(self):
    # Symlinks that form a loop are reproduced verbatim when the repo is
    # materialized, just like dangling symlinks.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            (
                'other_repo_rule ='
                ' use_repo_rule("//:other_repo.bzl", "other_repo_rule")'
            ),
            'other_repo_rule(name = "other", build_file = "@my_repo//:BUILD")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.file("real/file.txt", "file")',
            '  rctx.symlink("loop_b", "loop_a")',
            '  rctx.symlink("loop_a", "loop_b")',
            '  rctx.symlink("loop/subdir", "loop")',
            '  rctx.symlink("self", "self")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Resolving my_repo's BUILD to a path forces full materialization of
            # my_repo.
            '  rctx.read(rctx.path(rctx.attr.build_file))',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  return rctx.repo_metadata()',
            (
                'other_repo_rule = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label()})'
            ),
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: my_repo is a remote cache hit and fully materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    with open(os.path.join(repo_dir, 'real/file.txt')) as f:
      self.assertEqual(f.read(), 'file')
    for link, link_target in [
        ('loop_a', 'loop_b'),
        ('loop_b', 'loop_a'),
        ('loop', 'loop/subdir'),
        ('self', 'self'),
    ]:
      self.assertTrue(os.path.islink(os.path.join(repo_dir, link)), link)
      if not self.IsWindows():
        self.assertEqual(os.readlink(os.path.join(repo_dir, link)), link_target)

  def testRepoWithSymlinkChainIntoMainRepoIsNotCached(self):
    # A repo containing a symlink chain that ends with a symlink pointing at a
    # file in the main repo must not be added to the remote repo contents
    # cache: when restored from the cache, the chain would only exist in the
    # in-memory overlay file system, which can't resolve symlinks that cross
    # over into the native file system.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo", main_file = "//:main_data.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile('main_data.txt', ['main_hello'])
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'link2.txt\'])")',
            # A chain of symlinks whose last link points (via an absolute path)
            # at a source file in the main repo.
            '  rctx.symlink(rctx.attr.main_file, "main_link.txt")',
            '  rctx.symlink("main_link.txt", "link1.txt")',
            '  rctx.symlink("link1.txt", "link2.txt")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            (
                'repo = repository_rule(_repo_impl,'
                ' attrs={"main_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_link",',
            '  srcs = ["@my_repo//:link2.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    out = self.Path('bazel-bin/main/out.txt')

    def assert_chain_on_disk():
      for name in ['link2.txt', 'link1.txt', 'main_link.txt']:
        self.assertTrue(os.path.islink(os.path.join(repo_dir, name)))
        with open(os.path.join(repo_dir, name)) as f:
          self.assertEqual(f.read(), 'main_hello\n')
      if not self.IsWindows():
        # The exact symlink targets are preserved (POSIX only, as the
        # representation is platform-dependent). The absolute symlink into the
        # main repo is not replanted to a relative path.
        self.assertEqual(
            os.readlink(os.path.join(repo_dir, 'link2.txt')), 'link1.txt'
        )
        self.assertEqual(
            os.readlink(os.path.join(repo_dir, 'link1.txt')), 'main_link.txt'
        )
        self.assertTrue(
            os.path.isabs(os.readlink(os.path.join(repo_dir, 'main_link.txt')))
        )

    # Cold build: my_repo is fetched, but not uploaded to the remote repo
    # contents cache due to the symlink pointing into the main repo.
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    assert_chain_on_disk()
    with open(out) as f:
      self.assertEqual(f.read(), 'main_hello\n')

    # After expunging, the repo is fetched again rather than restored from the
    # cache and the symlink chain keeps working.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    assert_chain_on_disk()
    with open(out) as f:
      self.assertEqual(f.read(), 'main_hello\n')

  def testRepoExternalSymlinkMaterializationIsConsistent(self):
    # A repo source symlink whose target lives in *another* repo (an absolute
    # symlink into that repo) must be reproduced identically by full repo
    # materialization and by lazy action-input materialization.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'dep_repo_rule = use_repo_rule("//:dep_repo.bzl", "dep_repo_rule")',
            'dep_repo_rule(name = "dep_repo")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            (
                'repo(name = "my_repo", external_file ='
                ' "@dep_repo//:dep_data.txt")'
            ),
            (
                'other_repo_rule ='
                ' use_repo_rule("//:other_repo.bzl", "other_repo_rule")'
            ),
            (
                'other_repo_rule(name = "other", build_file ='
                ' "@my_repo//:BUILD", dep_file = "@dep_repo//:dep_data.txt")'
            ),
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'dep_repo.bzl',
        [
            'def _dep_repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'dep_data.txt\'])")',
            '  rctx.file("dep_data.txt", "dep_hello")',
            '  return rctx.repo_metadata(reproducible=True)',
            'dep_repo_rule = repository_rule(_dep_repo_impl)',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'haha\')\\n'
                "exports_files(['external_link.txt'])\")"
            ),
            # An absolute symlink pointing at a file in another repo.
            '  rctx.symlink(rctx.attr.external_file, "external_link.txt")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            (
                'repo = repository_rule(_repo_impl,'
                ' attrs={"external_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Materialize dep_repo before my_repo so that the external symlink
            # target exists when my_repo is materialized.
            '  rctx.watch(rctx.attr.dep_file)',
            '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
            '  return rctx.repo_metadata()',
            (
                'other_repo_rule = repository_rule(_other_repo_impl,'
                ' attrs={"build_file": attr.label(), "dep_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_link",',
            '  srcs = ["@my_repo//:external_link.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    repo_dir = self.RepoDir('my_repo')
    external_link = os.path.join(repo_dir, 'external_link.txt')

    def snapshot():
      # The raw (absolute) symlink target string is intentionally not compared,
      # as its representation differs across platforms; comparing whether it is
      # a symlink and what it resolves to is sufficient and portable.
      layout = {}
      layout['type'] = (
          'symlink'
          if os.path.islink(external_link)
          else 'file'
          if os.path.isfile(external_link)
          else 'absent'
      )
      # The resolved content (follows the cross-repo symlink on disk).
      layout['resolves_to'] = (
          open(external_link).read() if os.path.exists(external_link) else None
      )
      return layout

    # Cold build: my_repo and dep_repo are fetched and uploaded to the cache.
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # Full materialization: my_repo is restored from the cache into the overlay
    # and fully materialized (along with dep_repo) because other accesses it.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    else:
      self.assertIn('JUST FETCHED', '\n'.join(stderr))
    full_layout = snapshot()

    # Lazy action-input materialization: only external_link.txt and its resolved
    # target in dep_repo are materialized.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_link'])
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    else:
      self.assertIn('JUST FETCHED', '\n'.join(stderr))
    action_layout = snapshot()

    # The cross-repo symlink must be reproduced (as an absolute symlink into the
    # other repo) and resolve to the other repo's file contents in both cases.
    self.assertEqual(action_layout, full_layout)
    self.assertEqual(action_layout['type'], 'symlink')
    self.assertEqual(action_layout['resolves_to'], 'dep_hello')

  def setUpExternalSymlinkWithNativeTargetRepo(self):
    """Creates a repo with a symlink pointing to another, remotely cached repo.

    The target repo is materialized on disk, while the repo containing the
    symlink is restored into the in-memory overlay if
    CROSS_REPO_SYMLINKS_CACHEABLE, and refetched otherwise.

    Returns:
      A tuple of the path of the repo containing the symlink, the path of the
      repo containing its target, and the path of the symlink.
    """
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'dep_repo_rule = use_repo_rule("//:dep_repo.bzl", "dep_repo_rule")',
            'dep_repo_rule(name = "dep_repo")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            (
                'repo(name = "my_repo", external_file ='
                ' "@dep_repo//:dep_data.txt")'
            ),
            (
                'materializer_rule ='
                ' use_repo_rule("//:materializer.bzl", "materializer_rule")'
            ),
            (
                'materializer_rule(name = "materializer", dep_file ='
                ' "@dep_repo//:dep_data.txt")'
            ),
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'dep_repo.bzl',
        [
            'def _dep_repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'dep_data.txt\'])")',
            '  rctx.file("dep_data.txt", "dep_hello")',
            '  print("JUST FETCHED DEP_REPO")',
            '  return rctx.repo_metadata(reproducible=True)',
            'dep_repo_rule = repository_rule(_dep_repo_impl)',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'haha\')\\n'
                "exports_files(['external_link.txt'])\")"
            ),
            '  rctx.symlink(rctx.attr.external_file, "external_link.txt")',
            '  print("JUST FETCHED MY_REPO")',
            '  return rctx.repo_metadata(reproducible=True)',
            (
                'repo = repository_rule(_repo_impl,'
                ' attrs={"external_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'materializer.bzl',
        [
            'def _materializer_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.read(rctx.path(rctx.attr.dep_file))',
            '  return rctx.repo_metadata()',
            (
                'materializer_rule = repository_rule(_materializer_impl,'
                ' attrs={"dep_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "remote",',
            '  srcs = ["@my_repo//:external_link.txt"],',
            '  outs = ["remote.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
            'genrule(',
            '  name = "local",',
            '  srcs = ["@my_repo//:external_link.txt"],',
            '  outs = ["local.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    # Populate the remote repo contents cache without creating an action-cache
    # entry for either genrule.
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    stderr_text = '\n'.join(stderr)
    self.assertIn('JUST FETCHED DEP_REPO', stderr_text)
    self.assertIn('JUST FETCHED MY_REPO', stderr_text)

    my_repo_dir = self.RepoDir('my_repo')
    dep_repo_dir = self.RepoDir('dep_repo')
    external_link = os.path.join(my_repo_dir, 'external_link.txt')

    # Materialize only dep_repo in a fresh output base.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@materializer//:haha'])
    self.assertNotIn('JUST FETCHED DEP_REPO', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(dep_repo_dir, 'dep_data.txt')))
    self.assertFalse(os.path.lexists(external_link))

    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      # Restore my_repo into the in-memory overlay while leaving dep_repo on
      # the native file system.
      self.assertNotIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
      self.assertFalse(os.path.exists(os.path.join(my_repo_dir, 'BUILD')))
      self.assertFalse(os.path.lexists(external_link))
    else:
      # my_repo is refetched rather than restored from the cache as its symlink
      # points out of the repo.
      self.assertIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
      self.assertTrue(os.path.exists(os.path.join(my_repo_dir, 'BUILD')))
      self.assertTrue(os.path.islink(external_link))

    return my_repo_dir, dep_repo_dir, external_link

  def testRepoExternalSymlinkWithNativeTargetRepo(self):
    my_repo_dir, _, external_link = (
        self.setUpExternalSymlinkWithNativeTargetRepo()
    )

    # A remote action must be able to consume the symlink as an action input
    # without materializing or refetching its repo.
    _, _, stderr = self.RunBazel([
        'build',
        '//main:remote',
        '--spawn_strategy=remote',
        '--remote_executor=grpc://localhost:' + str(self._worker_port),
    ])
    self.assertNotIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/remote.txt')) as f:
      self.assertEqual(f.read(), 'dep_hello')
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertFalse(os.path.exists(os.path.join(my_repo_dir, 'BUILD')))
      self.assertFalse(os.path.lexists(external_link))

  def testRepoExternalSymlinkWithNativeTargetRepoUpload(self):
    my_repo_dir, _, external_link = (
        self.setUpExternalSymlinkWithNativeTargetRepo()
    )

    # Remove the target contents from the CAS so remote input upload has to
    # read through the symlink instead of reusing the repository blob.
    dep_blob = self.DeleteCasEntry(b'dep_hello')

    # A remote action must be able to upload the native target through the
    # symlink path.
    _, _, stderr = self.RunBazel([
        'build',
        '//main:remote',
        '--spawn_strategy=remote',
        '--remote_executor=grpc://localhost:' + str(self._worker_port),
    ])
    self.assertNotIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
    self.assertTrue(os.path.exists(dep_blob))
    with open(self.Path('bazel-bin/main/remote.txt')) as f:
      self.assertEqual(f.read(), 'dep_hello')
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertFalse(os.path.exists(os.path.join(my_repo_dir, 'BUILD')))
      self.assertFalse(os.path.lexists(external_link))

  def testRepoExternalSymlinkWithNativeTargetRepoLocalAction(self):
    my_repo_dir, _, external_link = (
        self.setUpExternalSymlinkWithNativeTargetRepo()
    )

    # A local action needs the symlink on the host file system.
    self.RunBazel([
        'build',
        '//main:local',
        '--spawn_strategy=local',
    ])
    with open(self.Path('bazel-bin/main/local.txt')) as f:
      self.assertEqual(f.read(), 'dep_hello')
    self.assertTrue(os.path.islink(external_link))
    with open(external_link) as f:
      self.assertEqual(f.read(), 'dep_hello')
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertFalse(os.path.exists(os.path.join(my_repo_dir, 'BUILD')))

  def testMemoryPressureRestartDuringCachedFetch(self):
    # Regression test for a cached repo fetch that is interrupted by memory
    # pressure (Skyframe drops the fetch's WorkerSkyKeyComputeState, which
    # cancels the worker thread) and restarted within the same command. The
    # restarted fetch must not lose the native copies of prefetched files
    # (REPO.bazel and .bzl files) downloaded by the interrupted attempt.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'churn = use_repo_rule("//:churn.bzl", "churn")',
            'churn(name = "churn_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    # The many sizable .bzl files make the prefetching phase of the cached
    # fetch long enough that a memory-pressure state drop reliably lands while
    # some prefetched files have been downloaded and others haven't.
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("REPO.bazel", "# repo boundary\\n")',
            '  rctx.file("defs.bzl", "x = 1\\n")',
            '  for i in range(400):',
            (
                '  '
                '  rctx.file("bulk_%d.bzl" % i,'
                ' "s = \'%d %s\'\\n" % (i, "a" * 1000000))'
            ),
            (
                '  rctx.file("BUILD",'
                " \"load(':defs.bzl', 'x')\\nfilegroup(name='target')\")"
            ),
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    # An uncacheable repo whose fetch allocates lots of garbage to trigger
    # minor GC events. Together with --skyframe_high_water_mark_threshold=0,
    # each such event drops all SkyKeyComputeStates, cancelling and restarting
    # the concurrent cached fetch of my_repo.
    self.ScratchFile(
        'churn.bzl',
        [
            'def _churn_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'churn\')")',
            '  total = 0',
            '  for i in range(300):',
            '    total += len([str(j) for j in range(200000)])',
            '  print("CHURNED %d" % total)',
            'churn = repository_rule(_churn_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # Populate the remote repo contents cache and verify that the repo is
    # served from it afterwards. addToCache uploads the repo contents
    # synchronously as part of the fetch, so a single build suffices.
    _, _, stderr = self.RunBazel(['build', '@my_repo//:target'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:target'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

    # Fetch from the cache while the concurrent fetch of churn_repo triggers
    # memory-pressure state drops. The drop budget is bounded: with an
    # unlimited budget, every fetch attempt of churn_repo would be cancelled
    # by the GC events it itself causes and the build would never finish, and
    # a fetch attempt whose remote cache lookup is cancelled mid-flight may
    # legitimately fall back to a full fetch. Since the timing of GC events is
    # inherently nondeterministic, retry a few times until a run in which the
    # cached fetch of my_repo was interrupted and still served from the cache.
    # A restart is only reported as a transient fetch progress update, which
    # the UI renders into the progress bar. The bar only lists ongoing fetches
    # in its long form, which requires cursor control, and only emits every
    # update without a rate limit. A wide terminal keeps the message on a
    # single line and thus greppable.
    restart_message = (
        'Fetching repository @@%s; fetch interrupted due to memory pressure'
        % os.path.basename(repo_dir)
    )

    def assert_repo_file(name, expected):
      path = os.path.join(repo_dir, name)
      self.assertTrue(os.path.exists(path), '%s is missing' % name)
      with open(path, 'r') as f:
        actual = f.read()
      if actual != expected:
        # Don't include the full contents in the message, they can be large.
        self.fail(
            '%s is corrupt: expected %d bytes, got %d bytes starting with %r'
            % (name, len(expected), len(actual), actual[:100])
        )

    for attempt in range(5):
      self.RunBazel(['clean', '--expunge'])
      # The drop budget is shared by all fetches in the build below and is used
      # up by whichever of them allocates first, so an unrelated repo can
      # exhaust it before my_repo is even fetched. On Windows, test_base
      # registers a Python toolchain from rules_python, whose fetch reliably
      # does so. Fetching it without a remote cache materializes it on disk, so
      # that the build below finds it up to date instead of having to inject it
      # from the remote repo contents cache into the memory of its own server.
      self.RunBazel(['fetch', '--repo=@@rules_python+', '--remote_cache='])
      exit_code, _, stderr = self.RunBazel(
          [
              # A small heap makes minor GC events frequent under allocation
              # pressure.
              '--host_jvm_args=-Xmx512m',
              'build',
              '--skyframe_high_water_mark_threshold=0',
              '--skyframe_high_water_mark_minor_gc_drops_per_invocation=8',
              '--skyframe_high_water_mark_full_gc_drops_per_invocation=8',
              '--curses=yes',
              '--color=no',
              '--show_progress_rate_limit=0',
              '--terminal_columns=500',
              '@my_repo//:target',
              '@churn_repo//:churn',
          ],
          allow_failure=True,
      )
      stderr = '\n'.join(stderr)
      # An interrupted fetch must never corrupt the repo, in particular not
      # lose or truncate the native copies of prefetched files.
      self.assertEqual(exit_code, 0, stderr)
      assert_repo_file('REPO.bazel', '# repo boundary\n')
      assert_repo_file('defs.bzl', 'x = 1\n')
      for i in (0, 399):
        assert_repo_file(
            'bulk_%d.bzl' % i, "s = '%d %s'\n" % (i, 'a' * 1000000)
        )
      interrupted = restart_message in stderr
      refetched = 'JUST FETCHED' in stderr
      print(
          'poison attempt %d: interrupted=%s refetched=%s'
          % (attempt, interrupted, refetched)
      )
      if interrupted and not refetched:
        break
    else:
      self.fail(
          'the cached fetch of my_repo was never both interrupted by a'
          ' memory-pressure compute state drop and served from the cache'
      )

  def doTestMaterializationWithInternalAndExternalSymlinks(
      self, *, expect_symlinks, watch_dep_file=True
  ):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'dep_repo_rule = use_repo_rule("//:dep_repo.bzl", "dep_repo_rule")',
            'dep_repo_rule(name = "dep_repo")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            (
                'repo(name = "my_repo",'
                ' external_file = "@dep_repo//:dep_data.txt")'
            ),
            (
                'other_repo_rule ='
                ' use_repo_rule("//:other_repo.bzl", "other_repo_rule")'
            ),
            (
                'other_repo_rule(name = "other",'
                ' build_file = "@my_repo//:BUILD",'
                ' dep_file = "@dep_repo//:dep_data.txt")'
            ),
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'dep_repo.bzl',
        [
            'def _dep_repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'dep_data.txt\'])")',
            '  rctx.file("dep_data.txt", "dep_hello")',
            '  print("JUST FETCHED DEP_REPO")',
            '  return rctx.repo_metadata(reproducible=True)',
            'dep_repo_rule = repository_rule(_dep_repo_impl)',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            '  rctx.file("data.txt", "hello")',
            '  rctx.symlink("data.txt", "internal_link.txt")',
            '  rctx.symlink(rctx.attr.external_file, "external_link.txt")',
            '  print("JUST FETCHED MY_REPO")',
            '  return rctx.repo_metadata(reproducible=True)',
            (
                'repo = repository_rule(_repo_impl,'
                ' attrs={"external_file": attr.label()})'
            ),
        ],
    )
    other_repo_lines = [
        'def _other_repo_impl(rctx):',
    ]
    if watch_dep_file:
      # Materialize dep_repo before my_repo so that the external
      # symlink target exists when my_repo is materialized.
      other_repo_lines.append('  rctx.watch(rctx.attr.dep_file)')
    other_repo_lines.extend([
        '  rctx.file("BUILD", rctx.read(rctx.path(rctx.attr.build_file)))',
        # other_repo is not reproducible, so it is always fetched
        # and triggers materialization of my_repo.
        '  return rctx.repo_metadata()',
        (
            'other_repo_rule = repository_rule(_other_repo_impl,'
            ' attrs={"build_file": attr.label(),'
            ' "dep_file": attr.label()})'
        ),
    ])
    self.ScratchFile('other_repo.bzl', other_repo_lines)

    repo_dir = self.RepoDir('my_repo')
    internal_link = os.path.join(repo_dir, 'internal_link.txt')
    external_link = os.path.join(repo_dir, 'external_link.txt')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    stderr_text = '\n'.join(stderr)
    self.assertIn('JUST FETCHED MY_REPO', stderr_text)
    self.assertIn('JUST FETCHED DEP_REPO', stderr_text)
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    if expect_symlinks:
      self.assertTrue(os.path.islink(internal_link))
      self.assertTrue(os.path.islink(external_link))
    with open(internal_link) as f:
      self.assertEqual(f.read(), 'hello')
    with open(external_link) as f:
      self.assertEqual(f.read(), 'dep_hello')

    # After expunging: my_repo cached, not materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    if CROSS_REPO_SYMLINKS_CACHEABLE or not expect_symlinks:
      # Without symlink support, rctx.symlink falls back to copying the target
      # file, so the repo doesn't contain any symlinks pointing out of it and
      # is cached even when repos with cross-repo symlinks aren't.
      self.assertNotIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
      self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    else:
      # my_repo is refetched, which also materializes dep_repo as its file is
      # referenced by label.
      self.assertIn('JUST FETCHED MY_REPO', '\n'.join(stderr))
      self.assertNotIn('JUST FETCHED DEP_REPO', '\n'.join(stderr))
      self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # Fetch other: my_repo materialized; dep_repo only if watch_dep_file.
    _, _, stderr = self.RunBazel(['build', '@other//:haha'])
    stderr_text = '\n'.join(stderr)
    self.assertNotIn('JUST FETCHED MY_REPO', stderr_text)
    self.assertNotIn('JUST FETCHED DEP_REPO', stderr_text)
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'data.txt')))
    if expect_symlinks:
      self.assertTrue(os.path.islink(internal_link))
      self.assertTrue(os.path.islink(external_link))
    with open(internal_link) as f:
      self.assertEqual(f.read(), 'hello')
    if watch_dep_file or not CROSS_REPO_SYMLINKS_CACHEABLE:
      with open(external_link) as f:
        self.assertEqual(f.read(), 'dep_hello')
    else:
      # dep_repo was not materialized, so the external symlink is dangling.
      self.assertFalse(os.path.exists(external_link))

  def testMaterializationWithInternalAndExternalSymlinks(self):
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          [
              'startup --windows_enable_symlinks',
          ],
          mode='a',
      )
    self.doTestMaterializationWithInternalAndExternalSymlinks(
        expect_symlinks=True
    )

  def testMaterializationWithInternalAndExternalSymlinks_withoutSymlinksOnWindows(
      self,
  ):
    if not self.IsWindows():
      self.skipTest('This test is only relevant on Windows')
    self.doTestMaterializationWithInternalAndExternalSymlinks(
        expect_symlinks=False
    )

  def testMaterializationWithDanglingExternalSymlink(self):
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          [
              'startup --windows_enable_symlinks',
          ],
          mode='a',
      )
    self.doTestMaterializationWithInternalAndExternalSymlinks(
        expect_symlinks=True, watch_dep_file=False
    )

  def testBzlFilePrefetching(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", """',
            'load(":nested.bzl", "nested_fg")',
            'nested_fg(name = "haha")',
            '""")',
            '  rctx.file("nested.bzl", """',
            'load("//subdir:more_nested.bzl", "more_nested_fg")',
            'def nested_fg(name):',
            '  more_nested_fg(name = name)',
            '""")',
            '  rctx.file("subdir/BUILD")',
            '  rctx.file("subdir/more_nested.bzl", """',
            'def more_nested_fg(name):',
            '  native.filegroup(name = name)',
            '""")',
            '  rctx.file("file.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'file.txt')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'subdir/BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'nested.bzl')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'subdir/more_nested.bzl'))
    )

    # After expunging: cached, .bzl files materialized
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'file.txt')))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'subdir/BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'nested.bzl')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'subdir/more_nested.bzl'))
    )

    # After expunging, without using repo contents cache: not cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel([
        '--noexperimental_remote_repo_contents_cache',
        'build',
        '@my_repo//:haha',
    ])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'file.txt')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'subdir/BUILD')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'nested.bzl')))
    self.assertTrue(
        os.path.exists(os.path.join(repo_dir, 'subdir/more_nested.bzl'))
    )

  def testBzlSymlinkLoadedByBuildFile(self):
    # Regression test for
    # https://github.com/bazelbuild/bazel/issues/29656#issuecomment-4808145049.
    #
    # A repo's BUILD file loads a .bzl file that is a symlink. On a remote repo
    # contents cache hit, the repo is injected into the overlay file system but
    # not materialized on disk. Reads of .bzl (and REPO.bazel) files are
    # redirected to the native file system on the assumption that they were
    # prefetched during injection, but symlinks are never prefetched
    # themselves, only the regular file they resolve to.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", """',
            'load(":helper.bzl", "the_name")',
            'filegroup(name = the_name)',
            '""")',
            '  rctx.file("real_helper.bzl", \'the_name = "haha"\')',
            '  rctx.symlink("real_helper.bzl", "helper.bzl")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.islink(os.path.join(repo_dir, 'helper.bzl')))

    # After expunging: cached. The repo is injected but not materialized; the
    # symlinked .bzl file loaded by the BUILD file must still be readable.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'helper.bzl')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'real_helper.bzl')))

  def testBzlSymlinkToNonBzlFileLoadedByBuildFile(self):
    # Like testBzlSymlinkLoadedByBuildFile, but the symlink target's own name
    # does not mark it for prefetching. Whether a read is served from the
    # native file system is decided by the path it is made through, so the
    # target has to be prefetched anyway.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", """',
            'load(":helper.bzl", "the_name")',
            'filegroup(name = the_name)',
            '""")',
            '  rctx.file("real_helper.txt", \'the_name = "haha"\')',
            '  rctx.symlink("real_helper.txt", "helper.bzl")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.islink(os.path.join(repo_dir, 'helper.bzl')))

    # After expunging: cached. The repo is injected but not materialized; the
    # symlink target must have been prefetched even though it isn't named like
    # a file that is loaded.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'helper.bzl')))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'real_helper.txt')))

  def testBzlSymlinkToOtherRepoLoadedByBuildFile(self):
    # Regression test for
    # https://github.com/bazelbuild/bazel/issues/29656#issuecomment-4808145049.
    #
    # Cross-repo variant of testBzlSymlinkLoadedByBuildFile.
    if self.IsWindows():
      self.ScratchFile(
          '.bazelrc',
          ['startup --windows_enable_symlinks'],
          mode='a',
      )
    self.ScratchFile(
        'MODULE.bazel',
        [
            'helper_repo = use_repo_rule("//:helper_repo.bzl", "helper_repo")',
            'helper_repo(name = "helper_repo")',
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'helper_repo.bzl',
        [
            'def _helper_repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'helper.bzl\'])")',
            '  rctx.file("helper.bzl", \'the_name = "haha"\')',
            '  print("JUST FETCHED HELPER")',
            '  return rctx.repo_metadata(reproducible=True)',
            'helper_repo = repository_rule(_helper_repo_impl)',
        ],
    )
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", """',
            'load(":helper.bzl", "the_name")',
            'filegroup(name = the_name)',
            '""")',
            '  rctx.symlink(Label("@helper_repo//:helper.bzl"), "helper.bzl")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertTrue(os.path.islink(os.path.join(repo_dir, 'helper.bzl')))

    # After expunging: cached. my_repo is injected but not materialized; the
    # cross-repo symlinked .bzl loaded by the BUILD file must still be readable.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@my_repo//:haha'])
    if CROSS_REPO_SYMLINKS_CACHEABLE:
      self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
      self.assertFalse(os.path.exists(os.path.join(repo_dir, 'helper.bzl')))
    else:
      # my_repo is refetched, which also materializes helper_repo as its file
      # is referenced by label.
      self.assertIn('JUST FETCHED', '\n'.join(stderr))
      self.assertNotIn('JUST FETCHED HELPER', '\n'.join(stderr))
      self.assertTrue(os.path.islink(os.path.join(repo_dir, 'helper.bzl')))

  def testRun(self):
    ext = '.bat' if self.IsWindows() else '.sh'
    script_content = (
        '@echo hello from my_bin'
        if self.IsWindows()
        else '#!/bin/sh\necho hello from my_bin'
    )
    declare_exe = f'  exe = ctx.actions.declare_file(ctx.label.name + "{ext}")'
    write_exe = f"  ctx.actions.write(exe, '''{script_content}"

    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("my_binary.bzl", """',
            'def _my_binary_impl(ctx):',
            declare_exe,
            write_exe,
            "''', is_executable=True)",
            '  return [DefaultInfo(executable = exe)]',
            'my_binary = rule(',
            '  implementation = _my_binary_impl,',
            '  executable = True,',
            ')',
            '""")',
            '  rctx.file("BUILD", """',
            'load(":my_binary.bzl", "my_binary")',
            'my_binary(name = "my_bin")',
            '""")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )

    repo_dir = self.RepoDir('my_repo')

    # First fetch: not cached
    _, stdout, stderr = self.RunBazel(['run', '@my_repo//:my_bin'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from my_bin', '\n'.join(stdout))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'BUILD')))

    # After expunging: cached
    self.RunBazel(['clean', '--expunge'])
    _, stdout, stderr = self.RunBazel(['run', '@my_repo//:my_bin'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from my_bin', '\n'.join(stdout))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'BUILD')))

  def testRunWithSourceDirectoryInRunfiles(self):
    if self.IsWindows():
      self.skipTest('requires a shell script')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'dir\'])")',
            '  rctx.file("dir/data.txt", "hello from a source directory")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/launcher.bzl',
        [
            'def _launcher_impl(ctx):',
            '  exe = ctx.actions.declare_file(ctx.label.name + ".sh")',
            '  ctx.actions.write(',
            '    exe,',
            '    "#!/bin/sh\\ncat \\"$0.runfiles/data/data.txt\\"\\n",',
            '    is_executable = True,',
            '  )',
            '  return [DefaultInfo(',
            '    executable = exe,',
            (
                '    runfiles = ctx.runfiles(root_symlinks = {"data":'
                ' ctx.file.src}),'
            ),
            '  )]',
            'launcher = rule(',
            '  implementation = _launcher_impl,',
            '  attrs = {"src": attr.label(allow_single_file = True)},',
            '  executable = True,',
            ')',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'load("//main:launcher.bzl", "launcher")',
            'launcher(name = "launcher", src = "@my_repo//:dir")',
        ],
    )

    # First fetch: not cached
    _, stdout, stderr = self.RunBazel(['run', '//main:launcher'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from a source directory', '\n'.join(stdout))

    # After expunging: cached. Building the binary without downloading its
    # outputs doesn't download the contents of the source directory.
    repo_dir = self.RepoDir('my_repo')
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(
        ['build', '--remote_download_minimal', '//main:launcher']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'dir/data.txt')))

    # Running the binary downloads them since it has the source directory in
    # its runfiles.
    _, stdout, stderr = self.RunBazel(['run', '//main:launcher'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from a source directory', '\n'.join(stdout))
    self.assertTrue(os.path.exists(os.path.join(repo_dir, 'dir/data.txt')))

  def testReverseDependencyDirection(self):
    # Set up two repos that retain their predeclared input hashes across two
    # builds but still reverse their dependency direction. Depending on how repo
    # cache candidates are checked, this could lead to a Skyframe cycle.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(',
            '  name = "foo",',
            '  deps_file = "//:foo_deps.txt",',
            ')',
            'repo(',
            '  name = "bar",',
            '  deps_file = "//:bar_deps.txt",',
            ')',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  deps = rctx.read(rctx.attr.deps_file).splitlines()',
            '  output = ""',
            '  for dep in deps:',
            '    if dep:',
            '      output += "{}: {}\\n".format(dep, rctx.read(Label(dep)))',
            '  rctx.file("output.txt", output)',
            '  rctx.file("BUILD", "exports_files([\'output.txt\'])")',
            '  print("JUST FETCHED: %s" % rctx.original_name)',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(',
            '  implementation = _repo_impl,',
            '  attrs = {',
            '    "deps_file": attr.label(),  }',
            ')',
        ],
    )

    self.ScratchFile('foo_deps.txt', ['@bar//:output.txt'])
    self.ScratchFile('bar_deps.txt', [''])

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@foo//:output.txt'])
    stderr = '\n'.join(stderr)
    self.assertIn('JUST FETCHED: bar', stderr)
    self.assertIn('JUST FETCHED: foo', stderr)

    # After expunging and reversing the dependency direction: not cached
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('foo_deps.txt', [''])
    self.ScratchFile('bar_deps.txt', ['@foo//:output.txt'])
    _, _, stderr = self.RunBazel(['build', '@foo//:output.txt'])
    stderr = '\n'.join(stderr)
    self.assertIn('JUST FETCHED: foo', stderr)
    self.assertNotIn('JUST FETCHED: bar', stderr)

    # After expunging and reversing the dependency direction: both cached
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('foo_deps.txt', ['@bar//:output.txt'])
    self.ScratchFile('bar_deps.txt', [''])
    _, _, stderr = self.RunBazel(['build', '@foo//:output.txt'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('JUST FETCHED', stderr)

  def testMaterializedRepoIsNotRefetchedWhenEvictedFromCache(self):
    # A repo restored from the remote repo contents cache is injected into an
    # in-memory overlay file system. When a file is later materialized on disk,
    # a contents proxy is recorded on its injected metadata. The proxy lets the
    # next build recognize the materialized file (which has no fast digest on
    # the local file system) as unchanged; without it, the file is compared by
    # contents proxy rather than digest, is considered modified, and the repo
    # is spuriously invalidated. To make such an invalidation observable,
    # the remote cache is evicted first, so a refetch can no longer be served
    # silently from the cache and must visibly re-run the repo rule.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", data_file = "@my_repo//:data.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Reading my_repo's data.txt forces full materialization of
            # my_repo, recording a contents proxy on each materialized file.
            # other is not reproducible, so it is always refetched
            # and re-triggers materialization.
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            (
                '  rctx.file("data_copy.txt",'
                ' rctx.read(rctx.path(rctx.attr.data_file)))'
            ),
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"data_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            '  tags = ["no-cache"],',
            ')',
        ],
    )

    # Cold build: fetch my_repo and upload it to the remote repo contents cache.
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # Restore my_repo from the cache into the overlay; the genrule reads
    # data.txt while it is still
    # overlay-resident, so its metadata is the injected remote metadata.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

    # Fully materialize my_repo onto the local disk (other reads its files),
    # which records a contents
    # proxy on the injected metadata and evicts the repo from the overlay.
    self.RunBazel(['build', '@other//:haha'])

    # Evict everything from the remote cache. After this, my_repo can no longer
    # be silently restored
    # from the cache: any refetch must visibly re-run its repo rule.
    self.ClearRemoteCache()

    # Incremental build: the materialized repo file is recognized as unchanged
    # via its contents proxy, so my_repo is neither invalidated nor refetched.
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

  def testChangePruningAfterFreshFetchAndCachedRestore(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  version = rctx.read(Label("@//:version")).strip()',
            '  rctx.file("BUILD", "")',
            '  rctx.file("stable.bzl", "NAME = \'stable\'")',
            '  rctx.file("changing.bzl", "NAME = " + repr(version))',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    for package in ('stable', 'changing'):
      self.ScratchFile(
          f'{package}/BUILD.bazel',
          [
              f'load("@my_repo//:{package}.bzl", "NAME")',
              'filegroup(name = NAME)',
          ],
      )

    def build(version):
      _, _, stderr = self.RunBazel(
          ['build', '--nobuild', '//stable:stable', f'//changing:{version}']
      )
      return '\n'.join(stderr)

    self.ScratchFile('version', ['one'])
    self.assertIn('JUST FETCHED', build('one'))
    # Let the MODULE.bazel.lock update settle before measuring package loads.
    build('one')

    # Only //changing should reload when the repository rule runs again.
    self.ScratchFile('version', ['two'])
    stderr = build('two')
    self.assertIn('JUST FETCHED', stderr)
    analyzed = 'Analyzed 2 targets (1 packages loaded, 1 target configured).'
    self.assertIn(analyzed, stderr)

    # Restoring the first version from the cache should also preserve //stable.
    self.ScratchFile('version', ['one'])
    stderr = build('one')
    self.assertNotIn('JUST FETCHED', stderr)
    self.assertIn(analyzed, stderr)

  def testMaterializedFileIsNotTreatedAsDirtied(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/31006.
    # Materializing a repo restored from the remote repo contents cache makes
    # Bazel serve its files from disk instead of from memory, but this
    # difference in representation should not result in Skyframe invalidation.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'other_repo = use_repo_rule("//:other_repo.bzl", "other_repo")',
            'other_repo(name = "other", data_file = "@my_repo//:data.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("defs.bzl", "DATA = \'data\'")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'other_repo.bzl',
        [
            'def _other_repo_impl(rctx):',
            # Reading my_repo's data.txt forces full materialization of my_repo.
            '  rctx.file("BUILD", "filegroup(name=\'haha\')")',
            (
                '  rctx.file("data_copy.txt",'
                ' rctx.read(rctx.path(rctx.attr.data_file)))'
            ),
            '  return rctx.repo_metadata()',
            (
                'other_repo = repository_rule(_other_repo_impl,'
                ' attrs={"data_file": attr.label()})'
            ),
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'load("@my_repo//:defs.bzl", "DATA")',
            'genrule(',
            '  name = "use_" + DATA,',
            '  srcs = ["@my_repo//:data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            ')',
        ],
    )

    data_file = os.path.join(self.RepoDir('my_repo'), 'data.txt')

    # Cold build: fetch my_repo and upload it to the remote repo contents cache.
    _, _, stderr = self.RunBazel(['build', '--nobuild', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # Restore my_repo from the cache into the overlay. Its package and .bzl
    # file are loaded from memory.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '--nobuild', '//main:use_data'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    # The lockfile is updated at the end of the first command after an expunge,
    # which invalidates the repo definitions in the next command. Let that
    # settle in a command that verifies all of the target's nodes so that the
    # following commands only observe the effect of materialization.
    _, _, stderr = self.RunBazel(['build', '--nobuild', '//main:use_data'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('JUST FETCHED', stderr)
    self.assertIn(
        'Analyzed target //main:use_data (0 packages loaded, 0 targets'
        ' configured).',
        stderr,
    )

    # Fully materialize my_repo onto the local disk by fetching @other, which
    # reads one of its files.
    self.assertFalse(os.path.exists(data_file))
    self.RunBazel(['build', '--nobuild', '@other//:haha'])
    self.assertTrue(os.path.isfile(data_file))

    # Nothing has changed for //main:use_data, so nothing is reloaded or
    # analyzed again.
    _, _, stderr = self.RunBazel(['build', '--nobuild', '//main:use_data'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('JUST FETCHED', stderr)
    self.assertNotIn('will be fetched again', stderr)
    self.assertIn(
        'Analyzed target //main:use_data (0 packages loaded, 0 targets'
        ' configured).',
        stderr,
    )

  def testRunSourceExecutableWithoutMergedAnalysisAndExecution(self):
    if self.IsWindows():
      self.skipTest('requires a shell script')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'tool.sh\'])")',
            '  rctx.file(',
            '    "tool.sh",',
            '    "#!/bin/sh\\necho hello from a source executable\\n",',
            '    executable = True,',
            '  )',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    args = [
        'run',
        '--noexperimental_merged_skyframe_analysis_execution',
        '@my_repo//:tool.sh',
    ]

    _, stdout, stderr = self.RunBazel(args)
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from a source executable', '\n'.join(stdout))

    # After expunging: cached. The executable has to be downloaded to be run.
    self.RunBazel(['clean', '--expunge'])
    _, stdout, stderr = self.RunBazel(args)
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertIn('hello from a source executable', '\n'.join(stdout))

  def _setupRepoToVendor(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    repo_dir = self.RepoDir('my_repo')
    return repo_dir[repo_dir.rfind('/') + 1 :]

  def _assertVendored(self, canonical_repo_name):
    with open(self.Path('vendor/%s/data.txt' % canonical_repo_name)) as f:
      self.assertEqual(f.read(), 'hello')
    _, _, stderr = self.RunBazel(
        ['build', '--vendor_dir=vendor', '@my_repo//:data.txt']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

  def testVendor_fetchedRepo(self):
    canonical_repo_name = self._setupRepoToVendor()

    _, _, stderr = self.RunBazel(
        ['vendor', '--vendor_dir=vendor', '--repo=@@' + canonical_repo_name]
    )
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    self._assertVendored(canonical_repo_name)

  def testVendor_cachedRepo(self):
    canonical_repo_name = self._setupRepoToVendor()

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(
        ['vendor', '--vendor_dir=vendor', '--repo=@@' + canonical_repo_name]
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self._assertVendored(canonical_repo_name)

  def testVendor_cachedRepoInUse(self):
    canonical_repo_name = self._setupRepoToVendor()

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: cached, with the contents of data.txt staying remote
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '--nobuild', '@my_repo//:data.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))

    _, _, stderr = self.RunBazel(
        ['vendor', '--vendor_dir=vendor', '--repo=@@' + canonical_repo_name]
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self._assertVendored(canonical_repo_name)

  def testModTidy_cachedBuildozer(self):
    module_file = ['module(  name = "foo", version = "1.2.3")']
    self.ScratchFile('MODULE.bazel', module_file)

    # First run: buildozer is fetched and added to the cache
    self.RunBazel(['mod', 'tidy'])

    # After expunging: buildozer is cached, but it is run from disk
    self.RunBazel(['clean', '--expunge'])
    self.ScratchFile('MODULE.bazel', module_file)
    self.RunBazel(['mod', 'tidy'])

    with open(self.Path('MODULE.bazel'), 'r') as f:
      self.assertEqual(
          [
              'module(',
              '    name = "foo",',
              '    version = "1.2.3",',
              ')',
              # This newline is from ScratchFile.
              '',
          ],
          f.read().split('\n'),
      )

  def testReadOrTemplateOfLabelDoesNotMaterializeRepo(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'reader = use_repo_rule("//:repo.bzl", "reader")',
            'reader(name = "reader", data = "@my_repo//:data.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  rctx.file("other.txt", "other")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
            'def _reader_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'copy.txt\'])")',
            '  rctx.file("copy.txt", rctx.read(rctx.attr.data))',
            (
                '  rctx.template("expanded.txt", rctx.attr.data,'
                ' {"hello": "goodbye"})'
            ),
            'reader = repository_rule(',
            '  _reader_impl,',
            '  attrs = {"data": attr.label()},',
            ')',
        ],
    )
    repo_dir = self.RepoDir('my_repo')
    reader_dir = self.RepoDir('reader')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: cached. Reading a file of the repo through its label,
    # also as a template, doesn't require the other files of the repo.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@reader//:copy.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(os.path.join(reader_dir, 'copy.txt')) as f:
      self.assertEqual(f.read(), 'hello')
    with open(os.path.join(reader_dir, 'expanded.txt')) as f:
      self.assertEqual(f.read(), 'goodbye')
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'other.txt')))

  def testSymlinkTargetSpelledWithDifferentCase(self):
    # On a case-insensitive file system, a symlink resolves even if its target
    # is spelled with different case than the directory it points to.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    if not os.path.exists(self.Path('module.BAZEL')):
      self.skipTest('requires a case-insensitive file system')
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'link/data.txt\'])")',
            '  rctx.file("real/data.txt", "hello")',
            '  rctx.symlink("REAL", "link")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:link/data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

    # After expunging: not cached. The contents of a cached repo are served
    # from memory, where names only match exactly and the symlink wouldn't
    # resolve.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

  def testDanglingSymlinkTargetSpelledWithDifferentCase(self):
    # A symlink that doesn't resolve on disk doesn't keep a repo out of the
    # cache, even if the part of its target that exists is spelled with
    # different case than the directory it refers to.
    if self.IsWindows():
      self.skipTest('whether symlinks are cached depends on user privileges')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'real/data.txt\'])")',
            '  rctx.file("real/data.txt", "hello")',
            '  rctx.symlink("REAL/missing", "dangling")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:real/data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: cached
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '//main:use_data'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'hello')

  def testUnusedSymlinkLoop(self):
    self.doTestUnusedSymlinks(['  rctx.symlink("loop", "loop")'])

  def testUnusedSymlinkThroughParentOfSymlinkedDirectory(self):
    # The target of "through_parent" resolves on disk, where ".." refers to the
    # parent of the directory that "jump" points to, but not after it has been
    # normalized to "real".
    self.doTestUnusedSymlinks([
        '  rctx.file("actual/sub/file", "")',
        '  rctx.file("actual/real/file", "")',
        '  rctx.symlink("actual/sub", "jump")',
        '  rctx.execute(["ln", "-s", "jump/../real", "through_parent"])',
        '  rctx.symlink("through_parent/file", "link")',
    ])

  def doTestUnusedSymlinks(self, symlink_lines):
    if self.IsWindows():
      self.skipTest('requires Unix symlinks')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
        ]
        + symlink_lines
        + [
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "use_data",',
            '  srcs = ["@my_repo//:data.txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $< > $@",',
            ')',
        ],
    )

    # The repo can be used both when it has just been fetched and after
    # expunging, whether it is cached or not.
    for _ in range(2):
      self.RunBazel(['build', '//main:use_data'])
      with open(self.Path('bazel-bin/main/out.txt')) as f:
        self.assertEqual(f.read(), 'hello')
      self.RunBazel(['clean', '--expunge'])


  def testSymlinkWithUplevelReferenceAfterDirectorySymlinkStaysNative(self):
    if self.IsWindows():
      self.skipTest('needs a symlink target that Bazel normalizes differently')
    # a/foo -> dirlink/../wanted resolves to a/native/wanted natively (dirlink
    # points to native/sub), but its normalized target a/wanted is a symlink
    # into b. Reading a/foo while b is served from the cache must stay native.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'b = use_repo_rule("//:repo.bzl", "b")',
            'b(name = "b")',
            'a = use_repo_rule("//:repo.bzl", "a")',
            'a(name = "a")',
            'reader = use_repo_rule("//:repo.bzl", "reader")',
            'reader(name = "reader")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _b_impl(rctx):',
            '  mode = rctx.getenv("MODE")',
            '  rctx.file("BUILD", "exports_files([\'wanted\'])")',
            '  rctx.file("wanted", "WRONG " + mode)',
            '  print("JUST FETCHED b " + mode)',
            '  return rctx.repo_metadata(reproducible=True)',
            'b = repository_rule(_b_impl)',
            'def _a_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'foo\'])")',
            '  rctx.file("native/sub/.keep", "")',
            '  rctx.file("native/wanted", "CORRECT")',
            '  rctx.symlink("native/sub", "dirlink")',
            '  rctx.symlink(Label("@b//:wanted"), "wanted")',
            '  rctx.execute(["ln", "-s", "dirlink/../wanted", "foo"])',
            '  print("JUST FETCHED a")',
            'a = repository_rule(_a_impl)',
            'def _reader_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'copy.txt\'])")',
            '  rctx.file("copy.txt", rctx.read(Label("@a//:foo")))',
            'reader = repository_rule(_reader_impl)',
        ],
    )

    # Fetch a and b, then b for another value of MODE, so that the first
    # value's b is served from the cache when the reader reads a/foo.
    _, _, stderr = self.RunBazel(['fetch', '--repo=@a', '--repo_env=MODE=a'])
    stderr = '\n'.join(stderr)
    self.assertIn('JUST FETCHED b a', stderr)
    self.assertIn('JUST FETCHED a', stderr)
    _, _, stderr = self.RunBazel(['fetch', '--repo=@b', '--repo_env=MODE=b'])
    self.assertIn('JUST FETCHED b b', '\n'.join(stderr))

    _, _, stderr = self.RunBazel(
        ['build', '@reader//:copy.txt', '--repo_env=MODE=a']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(os.path.join(self.RepoDir('reader'), 'copy.txt')) as f:
      self.assertEqual(f.read(), 'CORRECT')

  def testGlobThroughSymlinkIntoCachedRepo(self):
    # A repo that isn't cached (its symlink into another repo excludes it)
    # globs files behind a symlink into a repo that is served from the cache.
    # The glob runs when the package is loaded for the first time, which is
    # after the other repo has been retrieved from the cache.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'tree_repo = use_repo_rule("//:repo.bzl", "tree_repo")',
            'tree_repo(name = "tree_repo")',
            'agg_repo = use_repo_rule("//:repo.bzl", "agg_repo")',
            'agg_repo(name = "agg_repo")',
            'reader = use_repo_rule("//:repo.bzl", "reader")',
            'reader(name = "reader")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _tree_repo_impl(rctx):',
            '  mode = rctx.getenv("MODE")',
            '  rctx.file("BUILD", "")',
            # The .bzl file is prefetched when the repo is retrieved from the
            # cache, so the directory exists natively, but incompletely.
            '  rctx.file("tree/sub/helper.bzl", "")',
            '  rctx.file("tree/sub/data.txt", "data for " + mode + "\\n")',
            '  print("JUST FETCHED tree_repo " + mode)',
            '  return rctx.repo_metadata(reproducible=True)',
            'tree_repo = repository_rule(_tree_repo_impl)',
            'def _agg_repo_impl(rctx):',
            (
                '  rctx.file("BUILD", "filegroup(name=\'all_txt\','
                " srcs=glob(['aggregate/**/*.txt']),"
                " visibility=['//visibility:public'])\")"
            ),
            '  rctx.file("aggregate/native.txt", "native\\n")',
            '  rctx.symlink(Label("@tree_repo//:tree"), "aggregate/linked")',
            '  print("JUST FETCHED agg_repo")',
            'agg_repo = repository_rule(_agg_repo_impl)',
            'def _reader_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'copy.txt\'])")',
            # Resolving a label in agg_repo would materialize the repos that
            # its symlinks point to.
            (
                '  rctx.file("copy.txt", rctx.read('
                '"../+agg_repo+agg_repo/aggregate/linked/sub/data.txt"))'
            ),
            'reader = repository_rule(_reader_impl)',
        ],
    )
    self.ScratchFile(
        'main/BUILD.bazel',
        [
            'genrule(',
            '  name = "cat_all",',
            '  srcs = ["@agg_repo//:all_txt"],',
            '  outs = ["out.txt"],',
            '  cmd = "cat $(SRCS) > $@",',
            ')',
        ],
    )

    # Fetch both repos without loading agg_repo's package, then tree_repo for
    # another value of MODE, so that the first value's tree_repo is served from
    # the cache when the package is loaded.
    _, _, stderr = self.RunBazel(
        ['fetch', '--repo=@agg_repo', '--repo_env=MODE=a']
    )
    stderr = '\n'.join(stderr)
    self.assertIn('JUST FETCHED tree_repo a', stderr)
    self.assertIn('JUST FETCHED agg_repo', stderr)
    _, _, stderr = self.RunBazel(
        ['fetch', '--repo=@tree_repo', '--repo_env=MODE=b']
    )
    stderr = '\n'.join(stderr)
    self.assertIn('JUST FETCHED tree_repo b', stderr)
    self.assertNotIn('JUST FETCHED agg_repo', stderr)

    # The package is loaded for the first time while tree_repo is served from
    # the cache, so the glob follows the symlink into memory.
    _, stdout, stderr = self.RunBazel(
        ['query', 'labels(srcs, @agg_repo//:all_txt)', '--repo_env=MODE=a']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    self.assertEqual(
        [
            '@agg_repo//:aggregate/linked/sub/data.txt',
            '@agg_repo//:aggregate/native.txt',
        ],
        sorted(stdout),
    )
    tree_repo_dir = self.RepoDir('tree_repo')
    self.assertTrue(
        os.path.exists(os.path.join(tree_repo_dir, 'tree', 'sub', 'helper.bzl'))
    )
    self.assertFalse(
        os.path.exists(os.path.join(tree_repo_dir, 'tree', 'sub', 'data.txt'))
    )
    # A repo rule reads through the symlink without materializing anything.
    _, _, stderr = self.RunBazel(
        ['build', '@reader//:copy.txt', '--repo_env=MODE=a']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(os.path.join(self.RepoDir('reader'), 'copy.txt')) as f:
      self.assertEqual(f.read(), 'data for a\n')
    self.assertFalse(
        os.path.exists(os.path.join(tree_repo_dir, 'tree', 'sub', 'data.txt'))
    )
    _, _, stderr = self.RunBazel(
        ['build', '//main:cat_all', '--repo_env=MODE=a']
    )
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(self.Path('bazel-bin/main/out.txt')) as f:
      self.assertEqual(f.read(), 'data for a\nnative\n')


  def testReadOfLabelDoesNotMaterializeRepo(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'repo = use_repo_rule("//:repo.bzl", "repo")',
            'repo(name = "my_repo")',
            'reader = use_repo_rule("//:repo.bzl", "reader")',
            'reader(name = "reader", data = "@my_repo//:data.txt")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'repo.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'data.txt\'])")',
            '  rctx.file("data.txt", "hello")',
            '  rctx.file("other.txt", "other")',
            '  print("JUST FETCHED")',
            '  return rctx.repo_metadata(reproducible=True)',
            'repo = repository_rule(_repo_impl)',
            'def _reader_impl(rctx):',
            '  rctx.file("BUILD", "exports_files([\'copy.txt\'])")',
            '  rctx.file("copy.txt", rctx.read(rctx.attr.data))',
            'reader = repository_rule(',
            '  _reader_impl,',
            '  attrs = {"data": attr.label()},',
            ')',
        ],
    )
    repo_dir = self.RepoDir('my_repo')
    reader_dir = self.RepoDir('reader')

    # First fetch: not cached
    _, _, stderr = self.RunBazel(['build', '@my_repo//:data.txt'])
    self.assertIn('JUST FETCHED', '\n'.join(stderr))

    # After expunging: cached. Reading a file of the repo through its label
    # doesn't require the other files of the repo.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@reader//:copy.txt'])
    self.assertNotIn('JUST FETCHED', '\n'.join(stderr))
    with open(os.path.join(reader_dir, 'copy.txt')) as f:
      self.assertEqual(f.read(), 'hello')
    self.assertFalse(os.path.exists(os.path.join(repo_dir, 'other.txt')))


if __name__ == '__main__':
  absltest.main()
