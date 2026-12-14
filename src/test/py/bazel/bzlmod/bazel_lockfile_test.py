# pylint: disable=g-backslash-continuation
# Copyright 2023 The Bazel Authors. All rights reserved.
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

import json
import os
import pathlib
import re
import tempfile

from absl.testing import absltest

from src.test.py.bazel import test_base
from src.test.py.bazel.bzlmod.test_utils import BazelRegistry
from src.test.py.bazel.bzlmod.test_utils import scratchFile


class BazelLockfileTest(test_base.TestBase):

  def setUp(self):
    test_base.TestBase.setUp(self)
    self.registries_work_dir = tempfile.mkdtemp(dir=self._test_cwd)
    self.main_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'main')
    )
    self.main_registry.start()
    self.main_registry.createShModule('aaa', '1.0').createShModule(
        'aaa', '1.1'
    ).createShModule('bbb', '1.0', {'aaa': '1.0'}).createShModule(
        'bbb', '1.1', {'aaa': '1.1'}
    )
    self.ScratchFile(
        '.bazelrc',
        [
            # In ipv6 only network, this has to be enabled.
            # 'startup --host_jvm_args=-Djava.net.preferIPv6Addresses=true',
            'build --experimental_isolated_extension_usages',
            'build --registry=' + self.main_registry.getURL(),
            # We need to have BCR here to make sure built-in modules like
            # bazel_tools can work.
            'build --registry=https://bcr.bazel.build',
            'build --verbose_failures',
            # Set an explicit Java language version
            'build --java_language_version=8',
            'build --tool_java_language_version=8',
            'build --lockfile_mode=update',
        ],
    )
    # TODO(pcloudy): investigate why this is needed, MODULE.bazel.lock is not
    # deterministic?
    os.remove(self.Path('MODULE.bazel.lock'))
    _, stdout, _ = self.RunBazel(['info', 'output_base'])
    output_base = pathlib.Path(stdout[0].strip())
    self.hidden_lockfile = output_base.joinpath('MODULE.bazel.lock')
    try:
      os.remove(self.hidden_lockfile)
    except FileNotFoundError:
      pass

  def tearDown(self):
    self.main_registry.stop()
    test_base.TestBase.tearDown(self)

  def testInvalidLockfile(self):
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '//:all'])

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      lockfile['registryFileHashes'] = 'I am a string'

    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      f.write(json.dumps(lockfile))

    exit_code, _, stderr = self.RunBazel(
        ['build', '//:all'], allow_failure=True
    )
    stderr = '\n'.join(stderr)
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: Failed to read'
            ' and parse the MODULE.bazel.lock file with error:'
            ' java.lang.IllegalStateException: Expected BEGIN_OBJECT but'
            ' was STRING'
        ),
        stderr,
    )

  def testInvalidChecksumInLockfile(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "aaa", version = "1.0")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    module_file_url = (
        self.main_registry.getURL() + '/modules/aaa/1.0/MODULE.bazel'
    )
    self.assertIn(module_file_url, lockfile['registryFileHashes'])
    lockfile['registryFileHashes'][module_file_url] = 'not a checksum'
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      f.write(json.dumps(lockfile))

    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '//:all'], allow_failure=True
    )
    stderr = '\n'.join(stderr)
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: Failed to read'
            ' and parse the MODULE.bazel.lock file with error:'
            ' Invalid checksum: not a checksum.'
        ),
        stderr,
    )

  def testShutdownKeepsExternallyChangedLockfile(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/30347.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "aaa", version = "1.0")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    # This build updates the lockfile on disk at the end of the command, so the
    # lockfile state tracked by the server's Skyframe graph predates the write.
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Simulate an update to the lockfile by another server running on a
    # different output base (or by the user, e.g. via git).
    external_content = '{"lockFileVersion": 99}\n'
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      f.write(external_content)

    # The shutdown command (which the client also uses to replace a server
    # whose startup options changed) runs no Skyframe evaluation and thus must
    # not write the stale lockfile state tracked by the server.
    self.RunBazel(['shutdown'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(f.read(), external_content)

  def _dirtiedSkyFunctions(self, bep_file):
    with open(bep_file, 'r') as f:
      for line in f:
        event = json.loads(line)
        if 'buildMetrics' in event:
          graph_metrics = event['buildMetrics'].get('buildGraphMetrics', {})
          return {
              stat['skyfunctionName']
              for stat in graph_metrics.get('dirtiedValues', [])
          }
    self.fail('no build metrics in ' + bep_file)

  def _setUpLockfileExtensions(self):
    """Sets up three extensions and returns targets that evaluate all of them.

    ext1 and ext3 are not reproducible and thus recorded in the workspace
    lockfile, ext2 is reproducible and recorded in the hidden lockfile. ext3
    prints a message whenever it's evaluated.
    """
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext1 = use_extension("extension.bzl", "ext1")',
            'use_repo(ext1, "hello1")',
            'ext2 = use_extension("extension.bzl", "ext2")',
            'use_repo(ext2, "hello2")',
            'ext3 = use_extension("extension.bzl", "ext3")',
            'use_repo(ext3, "hello3")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext1_impl(ctx):',
            '    repo_rule(name="hello1")',
            '',
            'ext1 = module_extension(implementation=_ext1_impl)',
            '',
            'def _ext2_impl(ctx):',
            '    repo_rule(name="hello2")',
            '    return ctx.extension_metadata(reproducible = True)',
            '',
            'ext2 = module_extension(implementation=_ext2_impl)',
            '',
            'def _ext3_impl(ctx):',
            '    print("evaluating ext3")',
            '    repo_rule(name="hello3")',
            '',
            'ext3 = module_extension(implementation=_ext3_impl)',
        ],
    )
    return ['@hello1//:all', '@hello2//:all', '@hello3//:all']

  def _readLockfile(self):
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      return json.loads(f.read())

  def testOwnLockfileWritesDoNotInvalidateSkyframe(self):
    targets = self._setUpLockfileExtensions()
    self.RunBazel(['build', '@hello1//:all'])
    # Evaluate more extensions, which makes Bazel write the lockfile at the end
    # of the command.
    self.RunBazel(['build'] + targets)
    self.assertIn(
        '//:extension.bzl%ext3', self._readLockfile()['moduleExtensions']
    )
    lockfile_mtime = os.stat(self.Path('MODULE.bazel.lock')).st_mtime_ns

    # Bazel's own write must not be mistaken for a change: it would invalidate
    # every module extension and everything that depends on them.
    bep_file = self.Path('bep.json')
    self.RunBazel(['build', '--build_event_json_file=' + bep_file] + targets)
    self.assertNotIn('BAZEL_LOCK_FILE', self._dirtiedSkyFunctions(bep_file))
    # The lockfile is up to date and thus not written again.
    self.assertEqual(
        os.stat(self.Path('MODULE.bazel.lock')).st_mtime_ns, lockfile_mtime
    )

  def testEditingLockfileAfterOwnWriteInvalidates(self):
    targets = self._setUpLockfileExtensions()
    self.RunBazel(['build', '@hello1//:all'])
    self.RunBazel(['build'] + targets)
    lockfile = self._readLockfile()
    self.assertIn('//:extension.bzl%ext3', lockfile['moduleExtensions'])

    del lockfile['moduleExtensions']['//:extension.bzl%ext3']
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      f.write(json.dumps(lockfile, indent=2) + '\n')
    bep_file = self.Path('bep.json')
    _, _, stderr = self.RunBazel(
        ['build', '--build_event_json_file=' + bep_file] + targets
    )
    self.assertIn('BAZEL_LOCK_FILE', self._dirtiedSkyFunctions(bep_file))
    self.assertIn('evaluating ext3', ''.join(stderr))
    self.assertIn(
        '//:extension.bzl%ext3', self._readLockfile()['moduleExtensions']
    )

  def testDeletingLockfileAfterOwnWriteInvalidates(self):
    targets = self._setUpLockfileExtensions()
    # The lockfile doesn't exist before Bazel writes it.
    self.assertFalse(os.path.exists(self.Path('MODULE.bazel.lock')))

    for _ in range(2):
      self.RunBazel(['build'] + targets)
      self.assertIn(
          '//:extension.bzl%ext3', self._readLockfile()['moduleExtensions']
      )
      # Changing the mode re-evaluates the extensions, which now read the
      # results Bazel wrote to the lockfile.
      _, _, stderr = self.RunBazel(
          ['build', '--lockfile_mode=error'] + targets
      )
      self.assertNotIn('evaluating ext3', ''.join(stderr))

      # Deleting the lockfile takes it back to the state it had before Bazel
      # wrote it, but its readers must not keep using the written contents. As
      # with a fresh server, either the registry hashes or the extension results
      # are reported as missing, depending on which is checked first.
      os.remove(self.Path('MODULE.bazel.lock'))
      exit_code, _, stderr = self.RunBazel(
          ['build', '--lockfile_mode=error'] + targets, allow_failure=True
      )
      self.AssertNotExitCode(exit_code, 0, stderr)
      self.assertRegex(
          ''.join(stderr),
          'Missing checksum for registry file|does not exist in the lockfile',
      )

  def testLockfileModeOffIgnoresOwnLockfileWrite(self):
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "aaa", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    # Records the hash of aaa's source.json, which update mode takes as proof
    # that aaa@1.0 isn't yanked.
    self.RunBazel(['build', '--nobuild', '//:all'])
    self.assertIn(
        self.main_registry.getURL() + '/modules/aaa/1.0/source.json',
        self._readLockfile()['registryFileHashes'],
    )

    self.main_registry.addMetadata('aaa', yanked_versions={'1.0': 'dodgy'})
    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '--lockfile_mode=off', '//:all'],
        allow_failure=True,
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'Yanked version detected in your resolved dependency graph: aaa@1.0',
        '\n'.join(stderr),
    )

  def testChangeModuleInRegistryWithoutLockfile(self):
    # Add module 'sss' to the registry with dep on 'aaa'
    self.main_registry.createShModule('sss', '1.3', {'aaa': '1.1'})
    # Create a project with deps on 'sss'
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(
        [
            'build',
            '--nobuild',
            '--lockfile_mode=off',
            '//:all',
        ],
    )

    # Change registry -> update 'sss' module file (corrupt it)
    module_dir = self.main_registry.root.joinpath('modules', 'sss', '1.3')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running again will try to get 'sss' which should produce an error
    exit_code, _, stderr = self.RunBazel(
        [
            'build',
            '--nobuild',
            '--lockfile_mode=off',
            '//:all',
        ],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: in module '
            'dependency chain <root> -> sss@1.3: error parsing MODULE.bazel '
            'file for sss@1.3'
        ),
        stderr,
    )

  def testChangedRegistryFileHashIgnoredWithoutLockfile(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/31101:
    # --lockfile_mode=off must not consult the registry file hashes recorded
    # in the lockfile.
    self.main_registry.createShModule('sss', '1.3', {'aaa': '1.1'})
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '--lockfile_mode=update', '//:all'])

    # Change registry -> update 'sss' module file (corrupt it)
    module_dir = self.main_registry.root.joinpath('modules', 'sss', '1.3')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running again with --lockfile_mode=off must fetch the changed module
    # file instead of failing on the hash recorded in the lockfile, which
    # shows up as an error parsing the corrupted content.
    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '--lockfile_mode=off', '//:all'],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertNotIn('Checksum was', '\n'.join(stderr))
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: in module '
            'dependency chain <root> -> sss@1.3: error parsing MODULE.bazel '
            'file for sss@1.3'
        ),
        stderr,
    )

  def testChangeModuleFileInWatchedLocalRegistryIsPickedUpWithoutShutdown(
      self,
  ):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.createShModule('lll', '1.0')
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "lll", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    registry_url = local_registry.getLocalURL()
    registry_flags = [
        '--registry=' + registry_url,
        '--watch_registry=' + registry_url,
    ]
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])

    module_dir = local_registry.root.joinpath('modules', 'lll', '1.0')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', *registry_flags, '//:all'], allow_failure=True
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        'error parsing MODULE.bazel file for lll@1.0', '\n'.join(stderr)
    )

    scratchFile(
        module_dir.joinpath('MODULE.bazel'),
        ['module(name = "lll", version = "1.0")'],
    )
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])

  def testChangeSourceJsonInWatchedLocalRegistryIsPickedUpWithoutShutdown(
      self,
  ):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.setModuleBasePath('projects')
    local_registry.createLocalPathModule('mmm', '1.0', 'mmm_v1')
    scratchFile(
        local_registry.projects.joinpath('mmm_v1', 'BUILD'),
        ['filegroup(name = "v1")'],
    )
    scratchFile(
        local_registry.projects.joinpath('mmm_v2', 'MODULE.bazel'),
        ['module(name = "mmm", version = "1.0")'],
    )
    scratchFile(
        local_registry.projects.joinpath('mmm_v2', 'BUILD'),
        ['filegroup(name = "v2")'],
    )
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "mmm", version = "1.0")']
    )
    self.ScratchFile('BUILD')
    registry_url = local_registry.getLocalURL()
    registry_flags = [
        '--registry=' + registry_url,
        '--watch_registry=' + registry_url,
    ]
    self.RunBazel(['build', *registry_flags, '@mmm//:v1'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', *registry_flags, '@mmm//:v1'])

    source_json = local_registry.root.joinpath(
        'modules', 'mmm', '1.0', 'source.json'
    )
    with source_json.open('w') as f:
      json.dump({'type': 'local_path', 'path': 'mmm_v2'}, f)

    self.RunBazel(['build', *registry_flags, '@mmm//:v2'])

  def testYankVersionInWatchedLocalRegistryIsPickedUpWithoutShutdown(self):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.createShModule('ooo', '1.0')
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "ooo", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    registry_url = local_registry.getLocalURL()
    registry_flags = [
        '--registry=' + registry_url,
        '--watch_registry=' + registry_url,
    ]
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])

    local_registry.addMetadata('ooo', yanked_versions={'1.0': 'dodgy'})

    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', *registry_flags, '//:all'], allow_failure=True
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        'Yanked version detected in your resolved dependency graph: ooo@1.0',
        '\n'.join(stderr),
    )

  def testChangeModuleBasePathInWatchedLocalRegistryIsPickedUpWithoutShutdown(
      self,
  ):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.setModuleBasePath('projects_v1')
    local_registry.createLocalPathModule('ppp', '1.0', 'ppp')
    for version in ['v1', 'v2']:
      project_dir = local_registry.root.joinpath('projects_' + version, 'ppp')
      scratchFile(
          project_dir.joinpath('MODULE.bazel'),
          ['module(name = "ppp", version = "1.0")'],
      )
      scratchFile(
          project_dir.joinpath('BUILD'), ['filegroup(name = "%s")' % version]
      )
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "ppp", version = "1.0")']
    )
    self.ScratchFile('BUILD')
    registry_url = local_registry.getLocalURL()
    registry_flags = [
        '--registry=' + registry_url,
        '--watch_registry=' + registry_url,
    ]
    self.RunBazel(['build', *registry_flags, '@ppp//:v1'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', *registry_flags, '@ppp//:v1'])

    local_registry.setModuleBasePath('projects_v2')

    self.RunBazel(['build', *registry_flags, '@ppp//:v2'])

  def testChangeModuleFileInWatchedWorkspaceRegistryIsPickedUpWithoutShutdown(
      self,
  ):
    local_registry = BazelRegistry(os.path.join(self._test_cwd, 'registry'))
    local_registry.createShModule('qqq', '1.0')
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "qqq", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    # On Windows, %workspace% is C:/..., so file:///%workspace% is
    # file:///C:/...
    registry_flags = [
        '--registry=file:///%workspace%/registry',
        '--watch_registry=file:///%workspace%/registry',
    ]
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', '--nobuild', *registry_flags, '//:all'])

    module_dir = local_registry.root.joinpath('modules', 'qqq', '1.0')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', *registry_flags, '//:all'], allow_failure=True
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        'error parsing MODULE.bazel file for qqq@1.0', '\n'.join(stderr)
    )

  def testInvalidWatchedRegistryUrlFailsWithoutCrashingServer(self):
    self.ScratchFile('MODULE.bazel')
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    _, stdout, _ = self.RunBazel(['info', 'server_pid'])
    server_pid = stdout[0]

    for url in [
        'file:relative/registry',
        'file://',
        'https://bcr.bazel.build',
    ]:
      exit_code, _, stderr = self.RunBazel(
          [
              'build',
              '--nobuild',
              '--registry=' + url,
              '--watch_registry=' + url,
              '//:all',
          ],
          allow_failure=True,
      )
      self.AssertExitCode(exit_code, 2, stderr)
      self.assertIn('Invalid --watch_registry=' + url, '\n'.join(stderr))

    exit_code, _, stderr = self.RunBazel(
        [
            'build',
            '--nobuild',
            '--registry=https://bcr.bazel.build',
            '--watch_registry=file:///path/to/registry',
            '//:all',
        ],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 2, stderr)
    self.assertIn(
        'Invalid --watch_registry=file:///path/to/registry: it must also be'
        ' passed with --registry',
        '\n'.join(stderr),
    )

    _, stdout, _ = self.RunBazel(['info', 'server_pid'])
    self.assertEqual(stdout[0], server_pid)

  def testWatchRegistryChecksRegistriesSetByInvocationPolicy(self):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.createShModule('rrr', '1.0')
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "rrr", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    registry_url = local_registry.getLocalURL()
    policy = (
        'flag_policies { flag_name: "registry" set_value { %s'
        ' behavior: FINAL_VALUE_IGNORE_OVERRIDES } }'
        % ' '.join(
            'flag_value: "%s"' % url
            for url in [registry_url, 'https://bcr.bazel.build']
        )
    )
    # The policy replaces the --registry below, so the watched registry is
    # only known to Bazel through the policy.
    command = [
        '--invocation_policy=' + policy,
        'build',
        '--nobuild',
        '--registry=https://bcr.bazel.build',
        '--watch_registry=' + registry_url,
        '//:all',
    ]
    self.RunBazel(command)
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(command)

    module_dir = local_registry.root.joinpath('modules', 'rrr', '1.0')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    exit_code, _, stderr = self.RunBazel(command, allow_failure=True)
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        'error parsing MODULE.bazel file for rrr@1.0', '\n'.join(stderr)
    )

  def testChangeModuleFileInUnwatchedLocalRegistryIsIgnoredUntilShutdown(self):
    local_registry = BazelRegistry(
        os.path.join(self.registries_work_dir, 'local')
    )
    local_registry.createShModule('nnn', '1.0')
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name = "nnn", version = "1.0")']
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    registry_flag = '--registry=' + local_registry.getLocalURL()
    self.RunBazel(['build', '--nobuild', registry_flag, '//:all'])
    # Run again so that the lockfile is unchanged by the next invocation, which
    # would otherwise invalidate the registry on its own.
    self.RunBazel(['build', '--nobuild', registry_flag, '//:all'])

    module_dir = local_registry.root.joinpath('modules', 'nnn', '1.0')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    self.RunBazel(['build', '--nobuild', registry_flag, '//:all'])

    self.RunBazel(['shutdown'])
    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', registry_flag, '//:all'], allow_failure=True
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        'error parsing MODULE.bazel file for nnn@1.0', '\n'.join(stderr)
    )

  def testChangeModuleInRegistryWithLockfile(self):
    # Add module 'sss' to the registry with dep on 'aaa'
    self.main_registry.createShModule('sss', '1.3', {'aaa': '1.1'})
    # Create a project with deps on 'sss'
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Change registry -> update 'sss' module file (corrupt it)
    module_dir = self.main_registry.root.joinpath('modules', 'sss', '1.3')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running with the lockfile, should not recognize the registry changes
    # hence find no errors
    self.RunBazel(['build', '--nobuild', '//:all'])

    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
            'bazel_dep(name = "bbb", version = "1.1")',
        ],
    )
    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Even adding a new dependency should not fail due to the registry change
    self.RunBazel(['build', '--nobuild', '//:all'])

  def testChangeModuleInRegistryWithLockfileInRefreshMode(self):
    # Add module 'sss' to the registry with dep on 'aaa'
    self.main_registry.createShModule('sss', '1.3', {'aaa': '1.1'})
    # Create a project with deps on 'sss'
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Change registry -> update 'sss' module file (corrupt it)
    module_dir = self.main_registry.root.joinpath('modules', 'sss', '1.3')
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running with the lockfile, should not recognize the registry changes
    # hence find no errors
    self.RunBazel(['build', '--nobuild', '--lockfile_mode=refresh', '//:all'])

    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "sss", version = "1.3")',
            'bazel_dep(name = "bbb", version = "1.1")',
        ],
    )
    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Even adding a new dependency should not fail due to the registry change
    self.RunBazel(['build', '--nobuild', '--lockfile_mode=refresh', '//:all'])

  def testAddModuleToRegistryWithLockfile(self):
    # Create a project with deps on the BCR's 'platforms' module
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "platforms", version = "0.0.9")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Add a broken 'platforms' module to the first registry
    module_dir = self.main_registry.root.joinpath(
        'modules', 'platforms', '0.0.9'
    )
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running with the lockfile, should not recognize the registry changes
    # hence find no errors
    self.RunBazel(['build', '--nobuild', '//:all'])

    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "platforms", version = "0.0.9")',
            'bazel_dep(name = "bbb", version = "1.1")',
        ],
    )
    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Even adding a new dependency should not fail due to the registry change
    self.RunBazel(['build', '--nobuild', '//:all'])

  def testAddModuleToRegistryWithLockfileInRefreshMode(self):
    # Create a project with deps on the BCR's 'platforms' module
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "platforms", version = "0.0.9")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Add a broken 'platforms' module to the first registry
    module_dir = self.main_registry.root.joinpath(
        'modules', 'platforms', '0.0.9'
    )
    scratchFile(module_dir.joinpath('MODULE.bazel'), ['whatever!'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running with the lockfile in refresh mode should recognize the addition
    # to the first registry
    exit_code, _, stderr = self.RunBazel(
        [
            'build',
            '--nobuild',
            '--lockfile_mode=refresh',
            '//:all',
        ],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: in module '
            'dependency chain <root> -> platforms@0.0.9: error parsing '
            'MODULE.bazel file for platforms@0.0.9'
        ),
        stderr,
    )

  def testChangeFlagWithLockfile(self):
    # Create a project with an outdated direct dep on aaa
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "aaa", version = "1.0")',
            'bazel_dep(name = "bbb", version = "1.1")',
        ],
    )
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Shutdown bazel to empty any cache of the deps tree
    self.RunBazel(['shutdown'])
    # Running with the lockfile, but the changed flag value should be honored
    exit_code, _, stderr = self.RunBazel(
        [
            'build',
            '--nobuild',
            '--check_direct_dependencies=error',
            '//:all',
        ],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        "ERROR: For repository 'aaa', the root module requires module version"
        ' aaa@1.0, but got aaa@1.1',
        '\n'.join(stderr),
    )

  def testLockfileErrorMode(self):
    self.ScratchFile('MODULE.bazel', [])
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(
        [
            'build',
            '--nobuild',
            '//:all',
        ],
    )

    # Run with updated module
    self.ScratchFile(
        'MODULE.bazel', ['bazel_dep(name="does_not_exist",version="0")']
    )
    exit_code, _, stderr = self.RunBazel(
        [
            'build',
            '--nobuild',
            '--lockfile_mode=error',
            '//:all',
        ],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping:'
            ' Missing checksum for registry file {}'.format(
                self.main_registry.getURL()
            )
            + '/modules/does_not_exist/0/MODULE.bazel not permitted with'
            ' --lockfile_mode=error. Please run'
            ' `bazel mod deps --lockfile_mode=update` to update your lockfile.'
        ),
        stderr,
    )

  def testModuleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'lockfile_ext.dep(name = "bmbm", versions = ["v1", "v2"])',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name="hello")',
            '    for mod in ctx.modules:',
            '        for dep in mod.tags.dep:',
            '            print("Name:", dep.name, ", Versions:", dep.versions)',
            '',
            '_dep = tag_class(attrs={"name": attr.string(), "versions":',
            ' attr.string_list()})',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            '    tag_classes={"dep": _dep},',
            '    environ=["GREEN_TREES", "NOT_SET"],',
            '    os_dependent=True,',
            '    arch_dependent=True,',
            ')',
        ],
    )

    # Only set one env var, to make sure null variables don't crash
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'GREEN_TREES': 'In the city'}
    )
    self.assertIn('Hello from the other side!', ''.join(stderr))
    self.assertIn('Name: bmbm , Versions: ["v1", "v2"]', ''.join(stderr))

    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'GREEN_TREES': 'In the city'}
    )
    self.assertNotIn('Hello from the other side!', ''.join(stderr))

  def testReproducibleModuleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'lockfile_ext.dep(name = "bmbm", versions = ["v1", "v2"])',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name="hello")',
            '    for mod in ctx.modules:',
            '        for dep in mod.tags.dep:',
            '            print("Name:", dep.name, ", Versions:", dep.versions)',
            '    return ctx.extension_metadata(reproducible = True)',
            '',
            '_dep = tag_class(attrs={"name": attr.string(), "versions":',
            ' attr.string_list()})',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            '    tag_classes={"dep": _dep},',
            '    environ=["GREEN_TREES", "NOT_SET"],',
            '    os_dependent=True,',
            '    arch_dependent=True,',
            ')',
        ],
    )

    # Only set one env var, to make sure null variables don't crash
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'GREEN_TREES': 'In the city'}
    )
    self.assertIn('Hello from the other side!', ''.join(stderr))
    self.assertIn('Name: bmbm , Versions: ["v1", "v2"]', ''.join(stderr))

    self.RunBazel(['clean'])
    self.RunBazel(['shutdown'])
    # Verify that the lockfile entry is not stored in the regular lockfile.
    os.remove(self.Path('MODULE.bazel.lock'))
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'GREEN_TREES': 'In the city'}
    )
    self.assertNotIn('Hello from the other side!', ''.join(stderr))

    self.RunBazel(['clean', '--expunge'])

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'GREEN_TREES': 'In the city'}
    )
    self.assertIn('Hello from the other side!', ''.join(stderr))

  def testIsolatedAndNonIsolatedModuleExtensions(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'lockfile_ext_1 = use_extension("extension.bzl",'
                ' "lockfile_ext", isolate = True)'
            ),
            'use_repo(lockfile_ext_1, hello_1 = "hello")',
            'lockfile_ext_2 = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext_2, hello_2 = "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side, %s!" % ctx.is_isolated)',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello_1//:all', '@hello_2//:all'])
    self.assertIn('Hello from the other side, True!', ''.join(stderr))
    self.assertIn('Hello from the other side, False!', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertIn(
          '//:extension.bzl%lockfile_ext%<root>+lockfile_ext_1',
          lockfile['moduleExtensions'],
      )
      self.assertIn(
          '//:extension.bzl%lockfile_ext', lockfile['moduleExtensions']
      )

    # Verify that the build succeeds using the lockfile.
    self.RunBazel(['shutdown'])
    self.RunBazel(['build', '@hello_1//:all', '@hello_2//:all'])

  def testUpdateIsolatedModuleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'lockfile_ext = use_extension("extension.bzl", "lockfile_ext",'
                ' isolate = True)'
            ),
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side, %s!" % ctx.is_isolated)',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other side, True!', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertIn(
          '//:extension.bzl%lockfile_ext%<root>+lockfile_ext',
          lockfile['moduleExtensions'],
      )
      self.assertNotIn(
          '//:extension.bzl%lockfile_ext', lockfile['moduleExtensions']
      )

    # Verify that the build succeeds using the lockfile.
    self.RunBazel(['shutdown'])
    self.RunBazel(['build', '@hello//:all'])

    # Update extension usage to be non-isolated.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other side, False!', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertNotIn(
          '//:extension.bzl%lockfile_ext%<root>+lockfile_ext',
          lockfile['moduleExtensions'],
      )
      self.assertIn(
          '//:extension.bzl%lockfile_ext', lockfile['moduleExtensions']
      )

    # Verify that the build succeeds using the lockfile.
    self.RunBazel(['shutdown'])
    self.RunBazel(['build', '@hello//:all'])

  def testModuleExtensionsInDifferentBuilds(self):
    # Test that the module extension stays in the lockfile (as long as it's
    # used in the module) even if it is not in the current build
    self.ScratchFile(
        'MODULE.bazel',
        [
            'extA = use_extension("extension.bzl", "extA")',
            'extB = use_extension("extension.bzl", "extB")',
            'use_repo(extA, "hello_ext_A")',
            'use_repo(extB, "hello_ext_B")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            'def _ext_a_impl(ctx):',
            '    repo_rule(name="hello_ext_A")',
            'def _ext_b_impl(ctx):',
            '    repo_rule(name="hello_ext_B")',
            'extA = module_extension(implementation=_ext_a_impl)',
            'extB = module_extension(implementation=_ext_b_impl)',
        ],
    )

    self.RunBazel(['build', '@hello_ext_A//:all'])
    self.RunBazel(['build', '@hello_ext_B//:all'])

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      ext_keys = list(lockfile['moduleExtensions'])
      self.assertIn('//:extension.bzl%extA', ext_keys)
      self.assertIn('//:extension.bzl%extB', ext_keys)

  def testUpdateModuleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other side!', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      old_impl = lockfile['moduleExtensions']['//:extension.bzl%lockfile_ext'][
          'general'
      ]['bzlTransitiveDigest']

    # Run again to make sure the resolution value is cached. So even if module
    # resolution doesn't rerun (its event is null), the lockfile is still
    # updated with the newest extension eval results
    self.RunBazel(['build', '@hello//:all'])

    # Update extension. Make sure that it is executed and updated in the
    # lockfile without errors (since it's already in the lockfile)
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other town!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other town!', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      new_impl = lockfile['moduleExtensions']['//:extension.bzl%lockfile_ext'][
          'general'
      ]['bzlTransitiveDigest']
      self.assertNotEqual(new_impl, old_impl)

  def testUpdateModuleExtensionErrorMode(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other side!', ''.join(stderr))
    self.RunBazel(['shutdown'])

    # Update extension.
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lalo\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other town!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )

    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '--lockfile_mode=error', '@hello//:all'],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: MODULE.bazel.lock is no longer up-to-date because the'
            " implementation of the extension '@@//:extension.bzl%lockfile_ext'"
            ' or one of its transitive .bzl files has changed. Please run'
            ' `bazel mod deps --lockfile_mode=update` to update your lockfile.'
        ),
        stderr,
    )

  def testRemoveModuleExtensionsNotUsed(self):
    # Test that the module extension is removed from the lockfile if it is not
    # used anymore
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            'def _ext_impl(ctx):',
            '    repo_rule(name="hello")',
            '    return ctx.extension_metadata(',
            '        facts = {"Hi": "there!"},',
            '    )',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    self.RunBazel(['build', '@hello//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      ext_keys = list(lockfile['moduleExtensions'])
      self.assertIn('//:extension.bzl%ext', ext_keys)
      facts_keys = list(lockfile['facts'])
      self.assertIn('//:extension.bzl%ext', facts_keys)

    self.ScratchFile('MODULE.bazel', [])
    self.RunBazel(['build', '//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      ext_keys = list(lockfile['moduleExtensions'])
      self.assertNotIn('//:extension.bzl%ext', ext_keys)
      facts_keys = list(lockfile['facts'])
      self.assertNotIn('//:extension.bzl%ext', facts_keys)

  def testNoAbsoluteRootModuleFilePath(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'ext.dep(generate = True)',
            'use_repo(ext, ext_hello = "hello")',
            'other_ext = use_extension("extension.bzl", "other_ext")',
            'other_ext.dep(generate = False)',
            'use_repo(other_ext, other_ext_hello = "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    for mod in ctx.modules:',
            '        for dep in mod.tags.dep:',
            '            if dep.generate:',
            '                repo_rule(name="hello")',
            '',
            '_dep = tag_class(attrs={"generate": attr.bool()})',
            'ext = module_extension(',
            '    implementation=_module_ext_impl,',
            '    tag_classes={"dep": _dep},',
            ')',
            'other_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            '    tag_classes={"dep": _dep},',
            ')',
        ],
    )

    # Paths to module files in error message always use forward slashes as
    # separators, even on Windows.
    module_file_path = self.Path('MODULE.bazel').replace('\\', '/')

    self.RunBazel(['build', '--nobuild', '@ext_hello//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertNotIn(module_file_path, f.read())

    self.RunBazel(['shutdown'])
    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '@other_ext_hello//:all'], allow_failure=True
    )
    self.AssertNotExitCode(exit_code, 0, stderr)
    self.assertIn(
        (
            'ERROR: module extension @@//:extension.bzl%other_ext does '
            'not generate repository "hello", yet it is imported as '
            '"other_ext_hello" in the usage at '
            + module_file_path
            + ':4:26'
        ),
        stderr,
    )

  def testModuleExtensionEnvVariable(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(',
            '    implementation = _module_ext_impl,',
            '    environ = ["SET_ME"]',
            ')',
        ],
    )
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'SET_ME': 'High in sky'}
    )
    self.assertIn('Hello from the other side!', ''.join(stderr))
    # Run with same value, no evaluated
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'SET_ME': 'High in sky'}
    )
    self.assertNotIn('Hello from the other side!', ''.join(stderr))
    # Run with different value, will be re-evaluated
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'SET_ME': 'Down to earth'}
    )
    self.assertIn('Hello from the other side!', ''.join(stderr))

  def testChangeEnvVariableInErrorMode(self):
    # If environ is set up in module extension, it should be re-evaluated if its
    # value changed
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name= "hello")',
            'lockfile_ext = module_extension(',
            '    implementation = _module_ext_impl,',
            '    environ = ["SET_ME"]',
            ')',
        ],
    )
    self.RunBazel(['build', '@hello//:all'], env_add={'SET_ME': 'High in sky'})
    exit_code, _, stderr = self.RunBazel(
        ['build', '--lockfile_mode=error', '@hello//:all'],
        env_add={'SET_ME': 'Down to earth'},
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: MODULE.bazel.lock is no longer up-to-date because an input'
            " to the extension '@@//:extension.bzl%lockfile_ext' changed:"
            " environment variable SET_ME changed: 'High in sky' -> 'Down to"
            " earth'. Please run `bazel mod deps --lockfile_mode=update` to"
            ' update your lockfile.'
        ),
        stderr,
    )

  def testModuleExtensionWithFile(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("I am running the extension")',
            '    print(ctx.read(Label("//:hello.txt")))',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    self.ScratchFile('hello.txt', ['I will not stay the same.'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I will not stay the same.', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension', stderr)
    self.assertNotIn('I will not stay the same.', stderr)

    # Update file and rerun
    self.ScratchFile('hello.txt', ['I have changed now!'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I have changed now!', stderr)

  def testModuleExtensionWatchesMultiplePaths(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'local ='
                ' use_repo_rule("@bazel_tools//tools/build_defs/repo:local.bzl",'
                ' "local_repository")'
            ),
            'local(name = "other", path = "other")',
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "watched")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile('present.txt', ['initial'])
    self.ScratchFile('other/MODULE.bazel', ['module(name = "other")'])
    self.ScratchFile('other/BUILD.bazel')
    self.ScratchFile('other/watched.txt', ['initial'])
    self.ScratchFile(
        'extension.bzl',
        [
            'def _repo_impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'target\')")',
            '_repo = repository_rule(implementation=_repo_impl)',
            'def _ext_impl(ctx):',
            '    root = ctx.path(Label("//:BUILD.bazel")).dirname',
            '    present = root.get_child("present.txt")',
            '    ctx.watch()',
            '    missing = str(root.get_child("missing.txt"))',
            '    ctx.watch(present, missing, Label("@other//:watched.txt"))',
            '    print("batch watch executed")',
            '    _repo(name="watched")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )
    query = ['query', '@watched//:target']
    _, _, stderr = self.RunBazel(query)
    self.assertIn('batch watch executed', ''.join(stderr))

    self.ScratchFile('unrelated.txt')
    _, _, stderr = self.RunBazel(query)
    self.assertNotIn('batch watch executed', ''.join(stderr))

    for path in ('present.txt', 'missing.txt', 'other/watched.txt'):
      self.ScratchFile(path, ['updated'])
      _, _, stderr = self.RunBazel(query)
      self.assertIn('batch watch executed', ''.join(stderr))

  def testModuleExtensionWithCopiedFile(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("I am running the extension")',
            '    ctx.copy(Label("//:hello.txt"), "copy/hello.txt")',
            '    print(ctx.read("copy/hello.txt"))',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    self.ScratchFile('hello.txt', ['I will not stay the same.'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I will not stay the same.', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension', stderr)
    self.assertNotIn('I will not stay the same.', stderr)

    # Update file and rerun
    self.ScratchFile('hello.txt', ['I have changed now!'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I have changed now!', stderr)

  def testModuleExtensionWithCopiedDirectory(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("I am running the extension")',
            (
                '    src ='
                ' ctx.path(Label("//:BUILD.bazel")).dirname.get_child("dir")'
            ),
            '    ctx.copy(src, "copy")',
            '    print(ctx.read("copy/sub/hello.txt"))',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    self.ScratchFile('dir/sub/hello.txt', ['I will not stay the same.'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I will not stay the same.', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension', stderr)
    self.assertNotIn('I will not stay the same.', stderr)

    # Update a file in the directory and rerun
    self.ScratchFile('dir/sub/hello.txt', ['I have changed now!'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)
    self.assertIn('I have changed now!', stderr)

    # Add a file to the directory and rerun after a shutdown
    self.RunBazel(['shutdown'])
    self.ScratchFile('dir/sub/new.txt')
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension', stderr)

  def testModuleExtensionModifyingWatchedFile(self):
    # Regression test for https://github.com/bazelbuild/bazel/issues/29114: an
    # extension that reads a file, modifies it and then reads it again must not
    # crash Bazel. The recorded digest of the file is the one observed before
    # the modification, so the extension is re-evaluated exactly once more.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    if self.IsWindows():
      write_cmd = '["cmd.exe", "/c", "echo modified> " + path]'
    else:
      write_cmd = '["/bin/sh", "-c", "echo modified > " + path]'
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'repo\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    print("before: " + ctx.read(Label("//:data.txt")).strip())',
            '    path = str(ctx.path(Label("//:data.txt")))',
            '    result = ctx.execute(%s)' % write_cmd,
            '    if result.return_code != 0:',
            '        fail(result.stderr)',
            '    print("after: " + ctx.read(Label("//:data.txt")).strip())',
            '    repo_rule(name="repo")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    self.ScratchFile('data.txt', ['original'])
    _, _, stderr = self.RunBazel(['build', '@repo'])
    stderr = '\n'.join(stderr)
    self.assertIn('before: original', stderr)
    self.assertIn('after: modified', stderr)

    # The recorded digest no longer matches the file on disk, so the lockfile
    # is out of date and --lockfile_mode=error rejects it instead of
    # re-evaluating the extension.
    exit_code, _, stderr = self.RunBazel(
        ['build', '--lockfile_mode=error', '@repo'], allow_failure=True
    )
    self.AssertExitCode(exit_code, 48, stderr)
    stderr = '\n'.join(stderr)
    self.assertIn(
        'ERROR: MODULE.bazel.lock is no longer up-to-date because an input to'
        " the extension '@@//:extension.bzl%ext' changed: file info or contents"
        ' of @@//data.txt changed. Please run `bazel mod deps'
        ' --lockfile_mode=update` to update your lockfile.',
        stderr,
    )
    self.assertNotIn('before:', stderr)

    # The file was modified by the extension itself, which invalidates the
    # recorded digest and thus results in a re-evaluation. This time, the
    # extension doesn't change the file's contents.
    _, _, stderr = self.RunBazel(['build', '@repo'])
    stderr = '\n'.join(stderr)
    self.assertIn('before: modified', stderr)
    self.assertIn('after: modified', stderr)

    # The re-evaluation left the file unchanged, so the extension is now stable
    # and the lockfile is up to date.
    _, _, stderr = self.RunBazel(['build', '--lockfile_mode=error', '@repo'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('before:', stderr)
    self.assertNotIn('after:', stderr)

  def testOldVersion(self):
    self.ScratchFile('MODULE.bazel')
    self.ScratchFile('BUILD', ['filegroup(name = "hello")'])
    self.RunBazel(['build', '--nobuild', '//:all'])

    # Set version to old
    with open('MODULE.bazel.lock', 'r') as json_file:
      data = json.load(json_file)
      version = data['lockFileVersion']
    with open('MODULE.bazel.lock', 'w') as json_file:
      data['lockFileVersion'] = version - 1
      json.dump(data, json_file, indent=4)

    # Run in error mode
    exit_code, _, stderr = self.RunBazel(
        ['build', '--nobuild', '--lockfile_mode=error', '//:all'],
        allow_failure=True,
    )
    self.AssertExitCode(exit_code, 48, stderr)
    self.assertIn(
        (
            'ERROR: Error computing the main repository mapping: The version'
            ' of MODULE.bazel.lock is not supported by this version of Bazel.'
            ' Please run `bazel mod deps --lockfile_mode=update` to update your'
            ' lockfile.'
        ),
        stderr,
    )

    # Run again with update
    self.RunBazel(['build', '--nobuild', '//:all'])
    with open('MODULE.bazel.lock', 'r') as json_file:
      data = json.load(json_file)
    self.assertEqual(data['lockFileVersion'], version)

  def testExtensionEvaluationDoesNotRerunOnChangedImports(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "dep", "indirect_dep", "invalid_dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("I am being evaluated")',
            '    repo_rule(name="dep")',
            '    repo_rule(name="missing_dep")',
            '    repo_rule(name="indirect_dep")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=["dep", "missing_dep"],',
            '        root_module_direct_dev_deps=[],',
            '    )',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    # The build fails due to the "invalid_dep" import, which is not
    # generated by the extension.
    # Warnings should still be shown.
    _, _, stderr = self.RunBazel(['build', '@dep//:all'], allow_failure=True)
    stderr = '\n'.join(stderr)
    self.assertIn('I am being evaluated', stderr)
    self.assertIn(
        'Imported, but not created by the extension (will cause the build to'
        ' fail):\ninvalid_dep',
        stderr,
    )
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
    self.assertIn(
        'ERROR: module extension @@//:extension.bzl%lockfile_ext does'
        ' not generate repository "invalid_dep"',
        stderr,
    )

    # Shut down bazel to empty cache and run with no changes to verify
    # that the warnings are still shown.
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@dep//:all'], allow_failure=True)
    stderr = '\n'.join(stderr)
    self.assertNotIn('I am being evaluated', stderr)
    self.assertIn(
        'Imported, but not created by the extension (will cause the build to'
        ' fail):\ninvalid_dep',
        stderr,
    )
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
    self.assertIn(
        'ERROR: module extension @@//:extension.bzl%lockfile_ext does'
        ' not generate repository "invalid_dep"',
        stderr,
    )

    # Fix the imports, which should not trigger a rerun of the extension
    # even though imports and locations changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            '# This is a comment that changes the location of the usage below.',
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "dep", "missing_dep")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@dep//:all'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('I am being evaluated', stderr)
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
    self.assertNotIn(
        'Imported, but reported as indirect dependencies by the'
        ' extension:\nindirect_dep',
        stderr,
    )
    self.assertNotIn(
        'ERROR: module extension @@//:extension.bzl%lockfile_ext does'
        ' not generate repository "invalid_dep"',
        stderr,
    )

  def testLockfileRecreatedAfterDeletion(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            ')',
        ],
    )

    self.RunBazel(['build', '@hello//:all'])

    # Return the lockfile to the state it had before the
    # previous build: it didn't exist.
    with open('MODULE.bazel.lock', 'r') as lock_file:
      old_data = lock_file.read()
    os.remove('MODULE.bazel.lock')

    self.RunBazel(['build', '@hello//:all'])

    with open('MODULE.bazel.lock', 'r') as lock_file:
      new_data = lock_file.read()

    self.assertEqual(old_data, new_data)

  def testLockfileRecreationUsesPreviousBuildResults(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext1 = use_extension("extension.bzl", "lockfile_ext1")',
            'use_repo(lockfile_ext1, "hello1")',
            'lockfile_ext2 = use_extension("extension.bzl", "lockfile_ext2")',
            'use_repo(lockfile_ext2, "hello2")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext1_impl(ctx):',
            '    repo_rule(name="hello1")',
            '',
            'lockfile_ext1 = module_extension(',
            '    implementation=_module_ext1_impl,',
            ')',
            '',
            'def _module_ext2_impl(ctx):',
            '    repo_rule(name="hello2")',
            '',
            'lockfile_ext2 = module_extension(',
            '    implementation=_module_ext2_impl,',
            ')',
        ],
    )

    self.RunBazel(['build', '@hello1//:all'])
    # Return the lockfile to the state it had before the build: it didn't exist.
    os.remove('MODULE.bazel.lock')

    # Perform an intermediate build that evaluates more extensions.
    self.RunBazel(['build', '@hello1//:all', '@hello2//:all'])
    with open('MODULE.bazel.lock', 'r') as lock_file:
      old_data = lock_file.read()
    # Return the lockfile to the state it had before the build: it didn't exist.
    os.remove('MODULE.bazel.lock')

    # Rerun the original build with just ext1 and verify that extension results
    # from intermediate builds are reused.
    self.RunBazel(['build', '@hello1//:all'])
    with open('MODULE.bazel.lock', 'r') as lock_file:
      new_data = lock_file.read()

    self.assertEqual(old_data, new_data)

  def testLockfileRecreationOnlyUsesUpToDateBuildResults(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext1 = use_extension("extension.bzl", "lockfile_ext1")',
            'use_repo(lockfile_ext1, "hello1")',
            'lockfile_ext2 = use_extension("extension.bzl", "lockfile_ext2")',
            'use_repo(lockfile_ext2, "hello2")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext1_impl(ctx):',
            '    repo_rule(name="hello1")',
            '',
            'lockfile_ext1 = module_extension(',
            '    implementation=_module_ext1_impl,',
            ')',
            '',
            'def _module_ext2_impl(ctx):',
            '    repo_rule(name="hello2")',
            '',
            'lockfile_ext2 = module_extension(',
            '    environ = ["FOO"],    implementation=_module_ext2_impl,',
            ')',
        ],
    )

    self.RunBazel(['build', '@hello1//:all'])
    with open('MODULE.bazel.lock', 'r') as lock_file:
      old_data = lock_file.read()
    # Return the lockfile to the state it had before the build: it didn't exist.
    os.remove('MODULE.bazel.lock')

    # Perform an intermediate build that evaluates more extensions.
    self.RunBazel(['build', '@hello1//:all', '@hello2//:all'])
    # Return the lockfile to the state it had before the build: it didn't exist.
    os.remove('MODULE.bazel.lock')

    # Rerun the original build with just ext1, but invalidate ext2. The
    # intermediate build result should not be reused.
    self.RunBazel(['build', '--repo_env=FOO=invalidate_ext2', '@hello1//:all'])
    with open('MODULE.bazel.lock', 'r') as lock_file:
      new_data = lock_file.read()

    self.assertEqual(old_data, new_data)

  def testLockfileExtensionsUpdatedIncrementally(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext1 = use_extension("extension.bzl", "lockfile_ext1")',
            'use_repo(lockfile_ext1, "hello1")',
            'lockfile_ext2 = use_extension("extension.bzl", "lockfile_ext2")',
            'use_repo(lockfile_ext2, "hello2")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext1_impl(ctx):',
            '    print("Hello from ext1!")',
            '    repo_rule(name="hello1")',
            '',
            'lockfile_ext1 = module_extension(',
            '    implementation=_module_ext1_impl,',
            ')',
            '',
            'def _module_ext2_impl(ctx):',
            '    print("Hello from ext2!")',
            '    repo_rule(name="hello2")',
            '',
            'lockfile_ext2 = module_extension(',
            '    implementation=_module_ext2_impl,',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello1//:all'])
    stderr = '\n'.join(stderr)
    self.assertIn('Hello from ext1!', stderr)
    self.assertNotIn('Hello from ext2!', stderr)

    self.RunBazel(['shutdown'])

    _, _, stderr = self.RunBazel(['build', '@hello1//:all', '@hello2//:all'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('Hello from ext1!', stderr)
    self.assertIn('Hello from ext2!', stderr)

    self.RunBazel(['shutdown'])

    _, _, stderr = self.RunBazel(['build', '@hello1//:all', '@hello2//:all'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('Hello from ext1!', stderr)
    self.assertNotIn('Hello from ext2!', stderr)

  def testExtensionOsAndArch(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    repo_rule(name="hello")',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    # build to generate lockfile with this extension
    self.RunBazel(['build', '@hello//:all'])

    # validate an extension named 'general' is created
    general_key = 'general'
    ext_key = '//:extension.bzl%lockfile_ext'
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
      self.assertIn(ext_key, lockfile['moduleExtensions'])
      extension_map = lockfile['moduleExtensions'][ext_key]
      self.assertIn(general_key, extension_map)

    # replace general extension with one depend on os and arch
    win_key = 'os:WinWin,arch:arch32'
    with open('MODULE.bazel.lock', 'w') as json_file:
      extension_map[win_key] = extension_map.pop(general_key)
      json.dump(lockfile, json_file, indent=4)

    # update extension to depend on OS and arch.
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    repo_rule(name="hello")',
            'lockfile_ext = module_extension(',
            (
                'implementation=_module_ext_impl, os_dependent=True, '
                'arch_dependent=True'
            ),
            ')',
        ],
    )

    # build again to update the file
    self.RunBazel(['build', '@hello//:all'])
    # assert win_key still exists and another one was added
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
      extension_map = lockfile['moduleExtensions'][ext_key]
      self.assertIn(win_key, extension_map)
      self.assertEqual(len(extension_map), 2)
      added_key = ''
      for key in extension_map:
        if key != win_key:
          added_key = key

    # update extension to only depend on os only
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    repo_rule(name="hello")',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl, os_dependent=True',
            ')',
        ],
    )

    # build again to update the file
    self.RunBazel(['build', '@hello//:all'])
    # assert both win_key and the added_key before are deleted,
    # and a new one without arch exists
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
      extension_map = lockfile['moduleExtensions'][ext_key]
      self.assertNotIn(win_key, extension_map)
      self.assertNotIn(added_key, extension_map)
      self.assertEqual(len(extension_map), 1)

  def testExtensionEvaluationOnlyRerunOnRelevantUsagesChanges(self):
    self.main_registry.createShModule('aaa', '1.0')

    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext_1 = use_extension("extension.bzl", "ext_1")',
            'ext_1.tag()',
            'use_repo(ext_1, ext_1_dep = "dep")',
            'ext_2 = use_extension("extension.bzl", "ext_2")',
            'ext_2.tag()',
            'use_repo(ext_2, ext_2_dep = "dep")',
            'ext_3 = use_extension("extension.bzl", "ext_3")',
            'use_repo(ext_3, ext_3_dep = "dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "exports_files([\\"data.txt\\"])")',
            '    ctx.file("data.txt", ctx.attr.value)',
            '    print(ctx.attr.value)',
            '',
            'repo_rule = repository_rule(',
            '    implementation=impl,',
            '    attrs = {"value": attr.string()},)',
            '',
            'def _ext_1_impl(ctx):',
            '    print("Ext 1 is being evaluated")',
            (
                '    num_tags = len([tag for mod in ctx.modules for tag in'
                ' mod.tags.tag])'
            ),
            '    repo_rule(name="dep", value="Ext 1 saw %s tags" % num_tags)',
            '',
            'ext_1 = module_extension(',
            '    implementation=_ext_1_impl,',
            '    tag_classes={"tag": tag_class()}',
            ')',
            '',
            'def _ext_2_impl(ctx):',
            '    print("Ext 2 is being evaluated")',
            (
                '    num_tags = len([tag for mod in ctx.modules for tag in'
                ' mod.tags.tag])'
            ),
            '    repo_rule(name="dep", value="Ext 2 saw %s tags" % num_tags)',
            '',
            'ext_2 = module_extension(',
            '    implementation=_ext_2_impl,',
            '    tag_classes={"tag": tag_class()}',
            ')',
            '',
            'def _ext_3_impl(ctx):',
            '    print("Ext 3 is being evaluated")',
            (
                '    num_tags = len([tag for mod in ctx.modules for tag in'
                ' mod.tags.tag])'
            ),
            '    repo_rule(name="dep", value="Ext 3 saw %s tags" % num_tags)',
            '',
            'ext_3 = module_extension(',
            '    implementation=_ext_3_impl,',
            '    tag_classes={"tag": tag_class()}',
            ')',
        ],
    )

    # Trigger evaluation of all extensions.
    _, _, stderr = self.RunBazel(
        ['build', '@ext_1_dep//:all', '@ext_2_dep//:all', '@ext_3_dep//:all']
    )
    stderr = '\n'.join(stderr)

    self.assertIn('Ext 1 is being evaluated', stderr)
    self.assertIn('Ext 1 saw 1 tags', stderr)
    self.assertIn('Ext 2 is being evaluated', stderr)
    self.assertIn('Ext 2 saw 1 tags', stderr)
    self.assertIn('Ext 3 is being evaluated', stderr)
    self.assertIn('Ext 3 saw 0 tags', stderr)
    ext_1_key = '//:extension.bzl%ext_1'
    ext_2_key = '//:extension.bzl%ext_2'
    ext_3_key = '//:extension.bzl%ext_3'
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
    self.assertIn(ext_1_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 1 saw 1 tags',
        lockfile['moduleExtensions'][ext_1_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )
    self.assertIn(ext_2_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 2 saw 1 tags',
        lockfile['moduleExtensions'][ext_2_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )
    self.assertIn(ext_3_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 3 saw 0 tags',
        lockfile['moduleExtensions'][ext_3_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )

    # Shut down bazel to empty the cache, modify the MODULE.bazel
    # file in a way that does not affect the resolution of ext_1,
    # but requires rerunning module resolution and removes ext_3, then
    # trigger module resolution without evaluating any of the extensions.
    self.RunBazel(['shutdown'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            '# Added a dep to force rerunning module resolution.',
            'bazel_dep(name = "aaa", version = "1.0")',
            (
                '# The usage of ext_1 is unchanged except for locations and'
                ' imports.'
            ),
            'ext_1 = use_extension("extension.bzl", "ext_1")',
            'ext_1.tag()',
            'use_repo(ext_1, ext_1_dep_new_name = "dep")',
            '# The usage of ext_2 has a new tag.',
            'ext_2 = use_extension("extension.bzl", "ext_2")',
            'ext_2.tag()',
            'ext_2.tag()',
            'use_repo(ext_2, ext_2_dep = "dep")',
            '# The usage of ext_3 has been removed.',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '//:all'])
    stderr = '\n'.join(stderr)

    self.assertNotIn('Ext 1 is being evaluated', stderr)
    self.assertNotIn('Ext 2 is being evaluated', stderr)
    self.assertNotIn('Ext 3 is being evaluated', stderr)
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
    # The usages of ext_1 did not change.
    self.assertIn(ext_1_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 1 saw 1 tags',
        lockfile['moduleExtensions'][ext_1_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )
    # The only usage of ext_3 was removed.
    self.assertNotIn(ext_3_key, lockfile['moduleExtensions'])

    # Trigger evaluation of all remaining extensions.
    _, _, stderr = self.RunBazel(
        ['build', '@ext_1_dep_new_name//:all', '@ext_2_dep//:all']
    )
    stderr = '\n'.join(stderr)

    self.assertNotIn('Ext 1 is being evaluated', stderr)
    self.assertIn('Ext 2 is being evaluated', stderr)
    self.assertIn('Ext 2 saw 2 tags', stderr)
    ext_1_key = '//:extension.bzl%ext_1'
    ext_2_key = '//:extension.bzl%ext_2'
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
    self.assertIn(ext_1_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 1 saw 1 tags',
        lockfile['moduleExtensions'][ext_1_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )
    self.assertIn(ext_2_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext 2 saw 2 tags',
        lockfile['moduleExtensions'][ext_2_key]['general'][
            'generatedRepoSpecs'
        ]['dep']['attributes']['value'],
    )
    self.assertNotIn(ext_3_key, lockfile['moduleExtensions'])

  def testLockfileWithNoUserSpecificPath(self):
    self.my_registry = BazelRegistry(os.path.join(self._test_cwd, 'registry'))
    self.my_registry.setModuleBasePath('projects')
    patch_file = self.ScratchFile(
        'ss.patch',
        [
            '--- a/aaa.cc',
            '+++ b/aaa.cc',
            '@@ -1,6 +1,6 @@',
            ' #include <stdio.h>',
            ' #include "aaa.h"',
            ' void hello_aaa(const std::string& caller) {',
            '-    std::string lib_name = "aaa@1.1-1";',
            '+    std::string lib_name = "aaa@1.1-1 (remotely patched)";',
            '     printf("%s => %s\\n", caller.c_str(), lib_name.c_str());',
            ' }',
        ],
    )
    overlay_file = self.ScratchFile(
        'ss.overlay',
        [
            'def _repo_impl(ctx): ctx.file("BUILD")',
            'repo = repository_rule(_repo_impl)',
            'def _ext_impl(ctx): repo(name=justRepo)',
            'ext=module_extension(_ext_impl)',
        ],
    )
    # Module with a local patch, overlay & extension
    self.my_registry.createShModule(
        'ss',
        '1.3-1',
        {'ext': '1.0'},
        patches=[patch_file],
        patch_strip=1,
        overlay={
            'ext.bzl': overlay_file,
        },
        extra_module_file_contents=[
            'my_ext = use_extension("@ext//:ext.bzl", "ext")',
            'use_repo(my_ext, "justRepo")',
        ],
    )
    self.my_registry.createLocalPathModule('ext', '1.0', 'ext')
    scratchFile(self.my_registry.projects.joinpath('ext', 'BUILD'))

    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name = "ss", version = "1.3-1")',
        ],
    )
    self.ScratchFile('BUILD.bazel', ['filegroup(name = "lala")'])
    self.RunBazel(
        ['build', '--registry=' + self.my_registry.getLocalURL(), '//:lala']
    )

    with open('MODULE.bazel.lock', 'r') as f:
      module_file = f.read()
      # Ensure no user-specific path is in the lockfile, but only check the last
      # two segments to avoid false negatives caused by minor differences in the
      # absolute path segment (e.g. casing or symbolic links).
      workspace_basename = pathlib.Path(self._test_cwd).name
      forbidden_path = pathlib.Path(workspace_basename, 'registry')
      self.assertNotIn(str(forbidden_path), module_file)

  def testExtensionEvaluationRerunsIfDepGraphOrderChanges(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "root", version = "1.0")',
            'bazel_dep(name = "aaa", version = "1.0")',
            'bazel_dep(name = "bbb", version = "1.0")',
            'ext = use_extension("extension.bzl", "ext")',
            'ext.tag(value = "root")',
            'use_repo(ext, "dep")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "exports_files([\\"data.txt\\"])")',
            '    ctx.file("data.txt", ctx.attr.value)',
            '    print(ctx.attr.value)',
            '',
            'repo_rule = repository_rule(',
            '    implementation=impl,',
            '    attrs = {"value": attr.string()},)',
            '',
            'def _ext_impl(ctx):',
            '    print("Ext is being evaluated")',
            (
                '    values = ",".join([tag.value for mod in ctx.modules for'
                ' tag in mod.tags.tag])'
            ),
            '    repo_rule(name="dep", value="Ext saw values: " + values)',
            '',
            'ext = module_extension(',
            '    implementation=_ext_impl,',
            (
                '    tag_classes={"tag": tag_class(attrs={"value":'
                ' attr.string()})}'
            ),
            ')',
        ],
    )
    self.main_registry.createShModule(
        'aaa',
        '1.0',
        extra_module_file_contents=[
            'bazel_dep(name = "root", version = "1.0")',
            'ext = use_extension("@root//:extension.bzl", "ext")',
            'ext.tag(value = "aaa")',
        ],
    )
    self.main_registry.createShModule(
        'bbb',
        '1.0',
        extra_module_file_contents=[
            'bazel_dep(name = "root", version = "1.0")',
            'ext = use_extension("@root//:extension.bzl", "ext")',
            'ext.tag(value = "bbb")',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@dep//:all'])
    stderr = '\n'.join(stderr)

    self.assertIn('Ext is being evaluated', stderr)
    self.assertIn('Ext saw values: root,aaa,bbb', stderr)
    ext_key = '//:extension.bzl%ext'
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
    self.assertIn(ext_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext saw values: root,aaa,bbb',
        lockfile['moduleExtensions'][ext_key]['general']['generatedRepoSpecs'][
            'dep'
        ]['attributes']['value'],
    )

    # Shut down bazel to empty the cache, modify the MODULE.bazel
    # file in a way that only changes the order of the bazel_deps
    # on aaa and bbb, which results in their usages being ordered
    # differently in module_ctx.modules, which is visible to the
    # extension. Rerun a build that does not trigger evaluation
    # of the extension.
    self.RunBazel(['shutdown'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "root", version = "1.0")',
            'bazel_dep(name = "bbb", version = "1.0")',
            'bazel_dep(name = "aaa", version = "1.0")',
            'ext = use_extension("extension.bzl", "ext")',
            'ext.tag(value = "root")',
            'use_repo(ext, "dep")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '//:all'])
    self.assertNotIn('Ext is being evaluated', '\n'.join(stderr))

    # Trigger evaluation of the extension.
    _, _, stderr = self.RunBazel(['build', '@dep//:all'])
    stderr = '\n'.join(stderr)

    self.assertIn('Ext is being evaluated', stderr)
    self.assertIn('Ext saw values: root,bbb,aaa', stderr)
    ext_key = '//:extension.bzl%ext'
    with open('MODULE.bazel.lock', 'r') as json_file:
      lockfile = json.load(json_file)
    self.assertIn(ext_key, lockfile['moduleExtensions'])
    self.assertIn(
        'Ext saw values: root,bbb,aaa',
        lockfile['moduleExtensions'][ext_key]['general']['generatedRepoSpecs'][
            'dep'
        ]['attributes']['value'],
    )

  def testExtensionRepoMappingChange(self):
    # Regression test for #20721
    self.main_registry.createShModule('foo', '1.0')
    self.main_registry.createShModule('bar', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'bazel_dep(name="bar",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = Label("@repo_name//:lib_foo"))',
            'ext = module_extension(_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: let repo_name point to bar and change nothing
    # else. The extension should rerun despite the lockfile being present, and
    # no usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # More spicy! change the repo_name of foo, but nothing else.
    # The extension should NOT rerun, since it never used the @other_name repo
    # mapping.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="other_name")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

  def testExtensionRepoMappingChange_BzlInit(self):
    # Regression test for #20721; same test as above, except that the call to
    # Label() in ext.bzl is now done at bzl load time.
    self.main_registry.createShModule('foo', '1.0')
    self.main_registry.createShModule('bar', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'bazel_dep(name="bar",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'constant = Label("@repo_name//:lib_foo")',
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = constant)',
            'ext = module_extension(_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: let repo_name point to bar and change nothing
    # else. The extension should rerun despite the lockfile being present, and
    # no usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # More spicy! change the repo_name of foo, but nothing else.
    # The extension should NOT rerun, since it never used the @other_name repo
    # mapping.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="other_name")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

  def testExtensionRepoMappingChange_tag(self):
    # Regression test for #20721
    self.main_registry.createShModule('foo', '1.0')
    self.main_registry.createShModule('bar', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'bazel_dep(name="bar",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag(label = "@repo_name//:lib_foo")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = mctx.modules[0].tags.tag[0].label)',
            'tag = tag_class(',
            '  attrs = {',
            '    "label": attr.label(),',
            '  },',
            ')',
            'ext = module_extension(_ext_impl, tag_classes={"tag": tag})',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: let repo_name point to bar and change nothing
    # else. The extension should rerun despite the lockfile being present, and
    # no usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag(label = "@repo_name//:lib_foo")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # More spicy! change the repo_name of foo, but nothing else.
    # The extension should NOT rerun, since it never used the @other_name repo
    # mapping.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="other_name")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag(label = "@repo_name//:lib_foo")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

  def testExtensionRepoMappingChange_tagDefault(self):
    # Same as above, except that the label is the default of the tag attribute.
    self.main_registry.createShModule('foo', '1.0')
    self.main_registry.createShModule('bar', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'bazel_dep(name="bar",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag()',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = mctx.modules[0].tags.tag[0].label)',
            'tag = tag_class(',
            '  attrs = {',
            '    "label": attr.label(default = "@repo_name//:lib_foo"),',
            '  },',
            ')',
            'ext = module_extension(_ext_impl, tag_classes={"tag": tag})',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: let repo_name point to bar and change nothing
    # else. The extension should rerun despite the lockfile being present, and
    # no usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag()',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # More spicy! change the repo_name of foo, but nothing else.
    # The extension should NOT rerun, since it never used the @other_name repo
    # mapping.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="other_name")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'ext.tag()',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

  def testExtensionRepoMappingChange_repoRuleStringAttr(self):
    # Same as above, except that the label is passed to the repo rule as a
    # string. Labels of other repos generated by the extension don't use the
    # repo mapping of the .bzl file.
    self.main_registry.createShModule('foo', '1.0')
    self.main_registry.createShModule('bar', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'bazel_dep(name="bar",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = "@repo_name//:lib_foo")',
            '  repo(name = "other", value = "@other//:lib_foo")',
            'ext = module_extension(_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: let repo_name point to bar and change nothing
    # else. The extension should rerun despite the lockfile being present, and
    # no usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # More spicy! change the repo_name of foo, but nothing else.
    # The extension should NOT rerun, since it never used the @other_name repo
    # mapping.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="other_name")',
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertNotIn('ran the extension!', stderr)
    self.assertIn('STR=@@bar+//:lib_foo', stderr)

  def testExtensionRepoMappingChange_loadsAndRepoRelativeLabels(self):
    # Regression test for #20721; same test as above, except that the call to
    # Label() in ext.bzl is now moved to @{foo,bar}//:defs.bzl and doesn't
    # itself use repo mapping (ie. is a repo-relative label).
    self.main_registry.setModuleBasePath('projects')
    projects_dir = self.main_registry.projects

    self.main_registry.createLocalPathModule('foo', '1.0', 'foo')
    scratchFile(projects_dir.joinpath('foo', 'BUILD'))
    scratchFile(
        projects_dir.joinpath('foo', 'defs.bzl'),
        ['constant=Label("//:BUILD")'],
    )
    self.main_registry.createLocalPathModule('bar', '1.0', 'bar')
    scratchFile(projects_dir.joinpath('bar', 'BUILD'))
    # Exactly the same as foo!
    scratchFile(
        projects_dir.joinpath('bar', 'defs.bzl'),
        ['constant=Label("//:BUILD")'],
    )

    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'load("@repo_name//:defs.bzl", "constant")',
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = constant)',
            'ext = module_extension(_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:BUILD', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: change repo_name to point to bar.
    # The extension should rerun despite the lockfile being present, and no
    # usages or .bzl files having changed.
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="bar",version="1.0",repo_name="repo_name")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@bar+//:BUILD', '\n'.join(stderr))

  def testExtensionRepoMappingChange_sourceRepoNoLongerExistent(self):
    # Regression test for #20721; verify that an old recorded repo mapping entry
    # with a source repo that doesn't exist anymore doesn't cause a crash.
    self.main_registry.createShModule('foo', '1.0')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'bazel_dep(name="foo",version="1.0")',
            'ext = use_extension(":ext.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile(
        'BUILD.bazel',
        [
            'load("@repo//:defs.bzl", "STR")',
            'print("STR="+STR)',
            'filegroup(name="lol")',
        ],
    )
    self.ScratchFile(
        'ext.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD")',
            '  rctx.file("defs.bzl", "STR = " + repr(str(rctx.attr.value)))',
            'repo = repository_rule(_repo_impl,attrs={"value":attr.label()})',
            'def _ext_impl(mctx):',
            '  print("ran the extension!")',
            '  repo(name = "repo", value = Label("@foo//:lib_foo"))',
            'ext = module_extension(_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertIn('STR=@@foo+//:lib_foo', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', ':lol'])
    self.assertNotIn('ran the extension!', '\n'.join(stderr))

    # Shutdown bazel to make sure we rely on the lockfile and not skyframe
    self.RunBazel(['shutdown'])
    # Now, for something spicy: edit the lockfile to add a recorded repo mapping
    # with a source repo that doesn't exist. Editing the lockfile is much easier
    # than setting up this situation with an actual dep graph.
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertIn('//:ext.bzl%ext', lockfile['moduleExtensions'])
      extension = lockfile['moduleExtensions']['//:ext.bzl%ext']['general']
      self.assertIn('recordedInputs', extension)
      extension['recordedInputs'].append(
          'REPO_MAPPING:_unknown_source_repo,other_name bar+'
      )

    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      json.dump(lockfile, f, indent=2)

    # Verify that the extension is reevaluated without a crash.
    _, _, stderr = self.RunBazel(['build', ':lol'])
    stderr = '\n'.join(stderr)
    self.assertIn('ran the extension!', stderr)
    self.assertIn('STR=@@foo+//:lib_foo', stderr)

  def testReproducibleExtensionsIgnoredInLockfile(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext1 = use_extension("extension.bzl", "ext1")',
            'ext2 = use_extension("extension.bzl", "ext2")',
            'use_repo(ext1, "repo1")',
            'use_repo(ext2, "repo2")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _should_lock_impl(ctx): repo_rule(name="repo1")',
            'def _no_lock_impl(ctx):',
            '    repo_rule(name="repo2")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=[],',
            '        root_module_direct_dev_deps=[],',
            '        reproducible=True',
            '    )',
            'ext1 = module_extension(implementation=_should_lock_impl)',
            'ext2 = module_extension(implementation=_no_lock_impl)',
        ],
    )

    self.RunBazel(['build', '@repo1//:all', '@repo2//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertIn('//:extension.bzl%ext1', lockfile['moduleExtensions'])
      self.assertNotIn('//:extension.bzl%ext2', lockfile['moduleExtensions'])

    # Update extensions implementations to the opposite
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _should_lock_impl(ctx): repo_rule(name="repo2")',
            'def _no_lock_impl(ctx):',
            '    repo_rule(name="repo1")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=[],',
            '        root_module_direct_dev_deps=[],',
            '        reproducible=True',
            '    )',
            'ext1 = module_extension(implementation=_no_lock_impl)',
            'ext2 = module_extension(implementation=_should_lock_impl)',
        ],
    )

    # Assert updates in the lockfile
    self.RunBazel(['build', '@repo1//:all', '@repo2//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
      self.assertNotIn('//:extension.bzl%ext1', lockfile['moduleExtensions'])
      self.assertIn('//:extension.bzl%ext2', lockfile['moduleExtensions'])

  def testReproducibleExtensionInLockfileErrorMode(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    print("evaluating reproducible extension")',
            '    repo_rule(name="repo")',
            '    return ctx.extension_metadata(',
            '        root_module_direct_deps=[],',
            '        root_module_direct_dev_deps=[],',
            '        reproducible=True',
            '    )',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Populate the workspace lockfile without evaluating the extension.
    self.RunBazel(['build', '//:all'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile_contents = f.read()
      lockfile = json.loads(lockfile_contents)
      self.assertNotIn('//:extension.bzl%ext', lockfile['moduleExtensions'])

    # Error mode may populate the hidden cache without changing the workspace
    # lockfile. The cached result must survive a warm build and a server
    # restart.
    args = [
        'build',
        '@repo//:all',
        '--lockfile_mode=error',
        '--experimental_check_output_files=false',
    ]
    _, _, stderr = self.RunBazel(args)
    self.assertIn('evaluating reproducible extension', ''.join(stderr))

    # A warm build must read the new cache rather than rewrite the same data.
    # Set a distinguishable timestamp even on file systems with coarse mtimes.
    os.utime(self.hidden_lockfile, (100, 200))
    before = self.hidden_lockfile.stat().st_mtime_ns
    _, _, stderr = self.RunBazel(args)
    self.assertNotIn('evaluating reproducible extension', ''.join(stderr))
    self.assertEqual(self.hidden_lockfile.stat().st_mtime_ns, before)

    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(args)
    self.assertNotIn('evaluating reproducible extension', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(lockfile_contents, f.read())

    # Update extension to not be reproducible
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx): repo_rule(name="repo")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    # Assert ext does FAIL in error mode
    _, _, stderr = self.RunBazel(
        ['build', '@repo//:all', '--lockfile_mode=error'], allow_failure=True
    )
    self.assertIn(
        "ERROR: The module extension '@@//:extension.bzl%ext' does "
        'not exist in the lockfile',
        stderr,
    )

  def testWatchingFileUnderWorkingDirectoryFails(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    ctx.file("hello", "repo")',
            '    repo_rule(name=ctx.read("hello", watch="yes"))',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo'], allow_failure=True)
    self.assertIn(
        'attempted to watch path under working directory', '\n'.join(stderr)
    )

  def testWatchingFileOutsideWorkspaceFails(self):
    outside_file = pathlib.Path(tempfile.mkdtemp(dir=self._temp)).joinpath(
        'hello'
    )
    scratchFile(outside_file, ['repo'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    repo_rule(name=ctx.read(%s, watch="yes"))'
            % repr(str(outside_file)),
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo'], allow_failure=True)
    self.assertIn(
        'attempted to watch path outside workspace', '\n'.join(stderr)
    )

  def testPathReaddirWatchesDirents(self):
    self.ScratchFile('some_dir/foo')
    self.ScratchFile('some_dir/bar')
    self.ScratchFile('some_dir/baz')
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'repo\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    print("I see: " + ",".join(sorted([e.basename for e in'
            ' ctx.path(%s).readdir()])))'
            % repr(self.Path('some_dir')),
            '    repo_rule(name="repo")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo'])
    self.assertIn('I see: bar,baz,foo', '\n'.join(stderr))

    # adding and removing entries should cause a reevaluation.
    os.remove(self.Path('some_dir/baz'))
    self.ScratchFile('some_dir/quux')
    _, _, stderr = self.RunBazel(['build', '@repo'])
    self.assertIn('I see: bar,foo,quux', '\n'.join(stderr))

    # but changing file contents shouldn't.
    self.ScratchFile('some_dir/bar', ['hulloooo'])
    _, _, stderr = self.RunBazel(['build', '@repo'])
    self.assertNotIn('I see:', '\n'.join(stderr))

  def testPathReaddirOutsideWorkspaceDoesNotWatchDirents(self):
    outside_dir = pathlib.Path(tempfile.mkdtemp(dir=self._temp))
    scratchFile(outside_dir.joinpath('whatever'), ['repo'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'repo\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    print("I see: " + ",".join(sorted([e.basename for e in'
            ' ctx.path(%s).readdir()])))'
            % repr(str(outside_dir)),
            '    repo_rule(name="repo")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo'])
    self.assertIn('I see: whatever', '\n'.join(stderr))

    # since the directory in question is outside the workspace, adding and
    # removing entries shouldn't cause a reevaluation.
    os.remove(outside_dir.joinpath('whatever'))
    scratchFile(outside_dir.joinpath('anything'), ['kek'])
    _, _, stderr = self.RunBazel(['build', '@repo'])
    self.assertNotIn('I see:', '\n'.join(stderr))

  def testForceWatchingDirentsOutsideWorkspaceFails(self):
    outside_dir = pathlib.Path(tempfile.mkdtemp(dir=self._temp))
    scratchFile(outside_dir.joinpath('whatever'), ['repo'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'repo\')")',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _ext_impl(ctx):',
            '    print("I see: " + ",".join(sorted([e.basename for e in'
            ' ctx.path(%s).readdir(watch="yes")])))'
            % repr(str(outside_dir)),
            '    repo_rule(name="repo")',
            'ext = module_extension(implementation=_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo'], allow_failure=True)
    self.assertIn(
        'attempted to watch path outside workspace', '\n'.join(stderr)
    )

  def testModuleExtensionRerunsOnNameChange(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'module(name = "old_name", version = "1.2.3", repo_name ='
                ' "fixed_name")'
            ),
            'lockfile_ext = use_extension("//:extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            '    print("I am running the extension: " + ctx.modules[0].name)',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: old_name', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension: old_name', stderr)

    # Update module name and rerun
    self.RunBazel(['shutdown'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'module(name = "new_name", version = "1.2.3", repo_name ='
                ' "fixed_name")'
            ),
            'lockfile_ext = use_extension("//:extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: new_name', stderr)

  def testModuleExtensionRerunsOnVersionChange(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "old_name", version = "1.2.3")',
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            (
                '    print("I am running the extension: " +'
                ' ctx.modules[0].version)'
            ),
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: 1.2.3', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension: 1.2.3', stderr)

    # Update module name and rerun
    self.RunBazel(['shutdown'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "old_name", version = "4.5.6")',
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: 4.5.6', stderr)

  def testModuleExtensionRerunsOnDevDependencyChange(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            (
                'lockfile_ext = use_extension("//:extension.bzl",'
                ' "lockfile_ext", dev_dependency = True)'
            ),
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            (
                '    print("I am running the extension: " +'
                ' str(ctx.root_module_has_non_dev_dependency))'
            ),
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: False', stderr)

    # Shutdown bazel to empty cache and run with no changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertNotIn('I am running the extension:', stderr)

    # Turn the usage into a non-dev dependency and rerun
    self.RunBazel(['shutdown'])
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("//:extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('I am running the extension: True', stderr)

  def testModuleExtensionRerunsOnGetenvChanges(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'module(name = "old_name", version = "1.2.3")',
            'lockfile_ext = use_extension("//:extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\'lala\')")',
            '',
            'repo_rule = repository_rule(implementation=impl)',
            '',
            'def _module_ext_impl(ctx):',
            (
                '    print("UNDECLARED_KEY=%s" %'
                ' ctx.os.environ.get("UNDECLARED_KEY"))'
            ),
            (
                '    print("PREDECLARED_KEY=%s" %'
                ' ctx.os.environ.get("PREDECLARED_KEY"))'
            ),
            '    print("LAZYEVAL_KEY=%s" % ctx.getenv("LAZYEVAL_KEY"))',
            '    repo_rule(name="hello")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            '    environ = ["PREDECLARED_KEY"],',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'UNDECLARED_KEY': 'val1'}
    )
    stderr = '\n'.join(stderr)
    self.assertIn('UNDECLARED_KEY=val1', stderr)

    # No reevaluation if undeclared env var changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'UNDECLARED_KEY': 'val2'}
    )
    stderr = '\n'.join(stderr)
    self.assertNotIn('UNDECLARED_KEY', stderr)

    # Reevaluation if predeclared env var is first set
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'PREDECLARED_KEY': 'val1'}
    )
    stderr = '\n'.join(stderr)
    self.assertIn('PREDECLARED_KEY=val1', stderr)

    # No reevaluation if predeclared env var does not change
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'PREDECLARED_KEY': 'val1'}
    )
    stderr = '\n'.join(stderr)
    self.assertNotIn('PREDECLARED_KEY', stderr)

    # Reevaluation if predeclared env var changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'PREDECLARED_KEY': 'val2'}
    )
    stderr = '\n'.join(stderr)
    self.assertIn('PREDECLARED_KEY=val2', stderr)

    # Reevaluation if predeclared env var becomes unset
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = '\n'.join(stderr)
    self.assertIn('PREDECLARED_KEY=None', stderr)

    # Reevaluation if lazily declared env var is first set
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'LAZYEVAL_KEY': 'val1'}
    )
    stderr = '\n'.join(stderr)
    self.assertIn('LAZYEVAL_KEY=val1', stderr)

    # No reevaluation if lazily declared env var does not change
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'LAZYEVAL_KEY': 'val1'}
    )
    stderr = '\n'.join(stderr)
    self.assertNotIn('LAZYEVAL_KEY', stderr)

    # Reevaluation if lazily declared env var changes
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], env_add={'LAZYEVAL_KEY': 'val2'}
    )
    stderr = '\n'.join(stderr)
    self.assertIn('LAZYEVAL_KEY=val2', stderr)

    # Reevaluation if lazily declared env var changes due to --repo_env.
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--repo_env=LAZYEVAL_KEY=val3'],
        env_add={'LAZYEVAL_KEY': 'val2'},
    )
    stderr = '\n'.join(stderr)
    self.assertIn('LAZYEVAL_KEY=val3', stderr)

    # Reevaluation if lazily declared env var becomes unset
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = '\n'.join(stderr)
    self.assertIn('LAZYEVAL_KEY=None', stderr)

  def testModuleExtensionRerunsOnUniqueNameChange(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'my_ext_1 = use_extension("//:ext1.bzl","my_ext")',
            'use_repo(my_ext_1, "foo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'ext1.bzl',
        [
            'def _my_repo_impl(ctx):',
            '  ctx.file("REPO.bazel")',
            '  ctx.file("BUILD")',
            '  ctx.file("hi.txt", "hi")',
            '  if ctx.attr.label:',
            '    print("label: {}".format(ctx.attr.label))',
            'my_repo = repository_rule(',
            '  implementation=_my_repo_impl,',
            '  attrs={"label": attr.label()}',
            ')',
            'def _my_ext_impl(ctx):',
            '  my_repo(name="foo",label="@bar")',
            '  my_repo(name="bar")',
            'my_ext = module_extension(implementation=_my_ext_impl)',
        ],
    )
    self.ScratchFile(
        'ext2.bzl',
        [
            'load(":ext1.bzl", "my_repo")',
            'def _my_ext_impl(ctx):',
            '  my_repo(name="foo")',
            'my_ext = module_extension(implementation=_my_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@foo//:all'])
    stderr = '\n'.join(stderr)
    self.assertIn('label: @@+my_ext+bar//:bar\n', stderr)

    self.ScratchFile(
        'MODULE.bazel',
        [
            'my_ext_2 = use_extension("//:ext2.bzl","my_ext")',
            'use_repo(my_ext_2, other_foo = "foo")',
            'my_ext_1 = use_extension("//:ext1.bzl","my_ext")',
            'use_repo(my_ext_1, "foo")',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@foo//:all'])
    stderr = '\n'.join(stderr)
    self.assertIn('label: @@+my_ext2+bar//:bar\n', stderr)

  def testUnicode(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            (
                '    ctx.file("BUILD",'
                " \"filegroup(name='lala')\\nprint('Unicode test:"
                ' {}\')".format(ctx.attr.str))'
            ),
            '',
            'repo_rule = repository_rule(',
            '    implementation=impl,',
            '    attrs = {',
            '        "str": attr.string(),',
            '    },',
            ')',
            '',
            'def _module_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    repo_rule(name="hello", str="äöüÄÖÜß🌱")',
            '',
            'lockfile_ext = module_extension(',
            '    implementation=_module_ext_impl,',
            ')',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Hello from the other side!', ''.join(stderr))
    self.assertIn('Unicode test: äöüÄÖÜß🌱', ''.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r', encoding='utf-8') as f:
      lockfile = f.read()
      self.assertIn('äöüÄÖÜß🌱', lockfile)

    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertNotIn('Hello from the other side!', ''.join(stderr))
    self.assertIn('Unicode test: äöüÄÖÜß🌱', ''.join(stderr))

  def testUnicodeFacts(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _mod_ext_impl(ctx):',
            '    if "äöü€🌱" in ctx.facts:',
            '        print("Fact: " + ctx.facts["äöü€🌱"])',
            '    else:',
            '        print("Fetching facts")',
            '    repo_rule(name = "hello")',
            '    return ctx.extension_metadata(',
            '        reproducible = True,',
            '        facts = {"äöü€🌱": "ÄÖÜ€🌱"},',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Fetching facts', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r', encoding='utf-8') as f:
      lockfile = f.read()
    self.assertIn('"äöü€🌱": "ÄÖÜ€🌱"', lockfile)

    # Clean out the hidden lockfile to ensure that the extension is evaluated
    # again with the facts from the lockfile.
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error']
    )
    self.assertIn('Fact: ÄÖÜ€🌱', ''.join(stderr))

    # Facts written with JSON escapes, e.g. by a merge tool, are read
    # correctly.
    with open(self.Path('MODULE.bazel.lock'), 'w', encoding='utf-8') as f:
      f.write(
          lockfile.replace(
              '"ÄÖÜ€🌱"', '"\\u00c4\\u00d6\\u00dc\\u20ac\\ud83c\\udf31"'
          )
      )
    self.RunBazel(['clean', '--expunge'])
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Fact: ÄÖÜ€🌱', ''.join(stderr))

  def testFactsInReproducibleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _fetch_metadata(ctx, resource_name):',
            (
                '    # Fake function to simulate fetching metadata from the'
                ' internet.'
            ),
            (
                '    # Also verify that the methods on the facts object behave'
                ' consistently.'
            ),
            (
                '    if (ctx.facts.get(resource_name) != None) !='
                ' (resource_name in ctx.facts):'
            ),
            (
                '        fail("ctx.facts.get() and ctx.facts disagree on'
                ' whether the key exists")'
            ),
            (
                '    if ctx.facts.get(resource_name) != None and'
                ' ctx.facts.get(resource_name) != ctx.facts[resource_name]:'
            ),
            (
                '        fail("ctx.facts.get() and ctx.facts disagree on the'
                ' value of the key")'
            ),
            '    if resource_name in ctx.facts:',
            '        return ctx.facts[resource_name]',
            '    print("Fetching metadata for {}...".format(resource_name))',
            '    return {"hash": resource_name[::-1]}',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    metadata = {}',
            '    for repo in ["hello", "world"]:',
            '        metadata[repo] = _fetch_metadata(ctx, repo)',
            '        print("{}: hash={}".format(repo, metadata[repo]["hash"]))',
            '        repo_rule(',
            '            name = repo,',
            '            hash = metadata[repo]["hash"],',
            '        )',
            '    return ctx.extension_metadata(',
            '        reproducible = True,',
            '        facts = metadata,',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('Hello from the other side!', stderr)
    self.assertIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olleh', stderr)
    self.assertIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=dlrow', stderr)
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile_contents = f.read()

    # Delete the lockfile and verify that it is regenerated identically due to
    # the hidden lockfile without reevaluation.
    os.remove(self.Path('MODULE.bazel.lock'))
    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=update']
    )
    stderr = ''.join(stderr)
    self.assertNotIn('Hello from this side!', stderr)
    self.assertNotIn('Fetching metadata for hello...', stderr)
    self.assertNotIn('hello: hash=olleh', stderr)
    self.assertNotIn('Fetching metadata for world...', stderr)
    self.assertNotIn('world: hash=dlrow', stderr)
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(lockfile_contents, f.read())

    # Verify that the facts remain after a bazel shutdown followed by a build
    # that doesn't trigger the extension evaluation.
    # Regression test for https://github.com/bazelbuild/bazel/issues/27730
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(['info'])
    stderr = ''.join(stderr)
    self.assertNotIn('Hello from this side!', stderr)
    self.assertNotIn('Fetching metadata for hello...', stderr)
    self.assertNotIn('hello: hash=olleh', stderr)
    self.assertNotIn('Fetching metadata for world...', stderr)
    self.assertNotIn('world: hash=dlrow', stderr)
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(lockfile_contents, f.read())

    # Clean out the hidden lockfile to ensure that the extension is
    # evaluated again and verify that the reevaluation reuses the facts.
    _, _, stderr = self.RunBazel(['clean', '--expunge'])

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error']
    )
    stderr = ''.join(stderr)
    self.assertIn('Hello from the other side!', stderr)
    self.assertNotIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olleh', stderr)
    self.assertNotIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=dlrow', stderr)

    # Update extension in a way that does *not* change the facts.
    with open(self.Path('extension.bzl'), 'r') as f:
      lines = [
          l.replace('Hello from the other side!', 'Hello from this side!')
          for l in f.readlines()
      ]
    self.ScratchFile('extension.bzl', lines)

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error']
    )
    stderr = ''.join(stderr)
    self.assertIn('Hello from this side!', stderr)
    self.assertNotIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olleh', stderr)
    self.assertNotIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=dlrow', stderr)

    # Update extension in a way that *does* change the facts.
    with open(self.Path('extension.bzl'), 'r') as f:
      lines = [
          (
              l.replace('resource_name[::-1]', 'resource_name[::-2]').replace(
                  'if resource_name in ctx.facts:', 'if False:'
              )
          )
          for l in f.readlines()
      ]
    self.ScratchFile('extension.bzl', lines)

    exit_code, stdout, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error'], allow_failure=True
    )
    self.AssertExitCode(exit_code, 48, stderr, stdout)
    stderr = ''.join(stderr)
    self.assertIn('Hello from this side!', stderr)
    self.assertIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olh', stderr)
    self.assertIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=drw', stderr)
    self.assertIn(
        'ERROR: MODULE.bazel.lock is no longer up-to-date because the'
        " extension '@@//:extension.bzl%lockfile_ext' has changed its facts:"
        ' {"hello": {"hash": "olh"}, "world": {"hash": "drw"}} != {"hello":'
        ' {"hash": "olleh"}, "world": {"hash": "dlrow"}}',
        stderr,
    )

  def testFactsInNonReproducibleExtension(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _fetch_metadata(ctx, resource_name):',
            (
                '    # Fake function to simulate fetching metadata from the'
                ' internet.'
            ),
            (
                '    # Also verify that the methods on the facts object behave'
                ' consistently.'
            ),
            (
                '    if (ctx.facts.get(resource_name) != None) !='
                ' (resource_name in ctx.facts):'
            ),
            (
                '        fail("ctx.facts.get() and ctx.facts disagree on'
                ' whether the key exists")'
            ),
            (
                '    if ctx.facts.get(resource_name) != None and'
                ' ctx.facts.get(resource_name) != ctx.facts[resource_name]:'
            ),
            (
                '        fail("ctx.facts.get() and ctx.facts disagree on the'
                ' value of the key")'
            ),
            '    if resource_name in ctx.facts:',
            '        return ctx.facts[resource_name]',
            '    print("Fetching metadata for {}...".format(resource_name))',
            '    return {"hash": resource_name[::-1]}',
            'def _mod_ext_impl(ctx):',
            '    print("Hello from the other side!")',
            '    metadata = {}',
            '    for repo in ["hello", "world"]:',
            '        metadata[repo] = _fetch_metadata(ctx, repo)',
            '        print("{}: hash={}".format(repo, metadata[repo]["hash"]))',
            '        repo_rule(',
            '            name = repo,',
            '            hash = metadata[repo]["hash"],',
            '        )',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = metadata,',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('Hello from the other side!', stderr)
    self.assertIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olleh', stderr)
    self.assertIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=dlrow', stderr)

    # Update extension in a way that does *not* change the facts and simulate
    # non-reproducibility by changing the fake remote information.
    with open(self.Path('extension.bzl'), 'r') as f:
      lines = [
          l.replace(
              'Hello from the other side!', 'Hello from this side!'
          ).replace('resource_name[::-1]', 'resource_name[::-2]')
          for l in f.readlines()
      ]
    self.ScratchFile('extension.bzl', lines)

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('Hello from this side!', stderr)
    self.assertNotIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olleh', stderr)
    self.assertNotIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=dlrow', stderr)

    # Update extension in a way that *does* change the facts.
    with open(self.Path('extension.bzl'), 'r') as f:
      lines = [
          (l.replace('if resource_name in ctx.facts:', 'if False:'))
          for l in f.readlines()
      ]
    self.ScratchFile('extension.bzl', lines)

    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    stderr = ''.join(stderr)
    self.assertIn('Hello from this side!', stderr)
    self.assertIn('Fetching metadata for hello...', stderr)
    self.assertIn('hello: hash=olh', stderr)
    self.assertIn('Fetching metadata for world...', stderr)
    self.assertIn('world: hash=drw', stderr)

  def testMultipleExtensionsWithFacts(self):
    """Test that multiple extensions with facts don't cause ClassCastException.

    Regression test for the bug where ImmutableSortedMap.copyOf() was called
    without a comparator on ModuleExtensionId keys. This would cause a
    ClassCastException when there were multiple extensions with facts, as
    ModuleExtensionId does not implement Comparable.
    """
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext_a = use_extension("extension_a.bzl", "ext_a")',
            'use_repo(ext_a, "repo_a")',
            'ext_b = use_extension("extension_b.bzl", "ext_b")',
            'use_repo(ext_b, "repo_b")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension_a.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _ext_a_impl(ctx):',
            '    repo_rule(name = "repo_a")',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = {"ext_a_fact": "value_a"},',
            '    )',
            'ext_a = module_extension(implementation = _ext_a_impl)',
        ],
    )
    self.ScratchFile(
        'extension_b.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(implementation = impl)',
            'def _ext_b_impl(ctx):',
            '    repo_rule(name = "repo_b")',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = {"ext_b_fact": "value_b"},',
            '    )',
            'ext_b = module_extension(implementation = _ext_b_impl)',
        ],
    )

    _, _, stderr = self.RunBazel(['build', '@repo_a//:all', '@repo_b//:all'])
    stderr = ''.join(stderr)

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())

    self.assertIn('facts', lockfile)
    facts = lockfile['facts']
    self.assertEqual(len(facts), 2)

  def testFactsVersionDiscardedOnMismatch(self):
    """facts_version is persisted in the lockfile and discards stale facts."""
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    if "hello" in ctx.facts:',
            '        print("Reusing facts")',
            '    else:',
            '        print("No facts")',
            '    repo_rule(name = "hello", hash = "h")',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = {"hello": "h"},',
            '    )',
            'lockfile_ext = module_extension(',
            '    implementation = _mod_ext_impl,',
            '    facts_version = 1,',
            ')',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('No facts', ''.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read())
    ext_id = '//:extension.bzl%lockfile_ext'
    self.assertIn(ext_id, lockfile['facts'])
    self.assertIn('factsVersions', lockfile)
    self.assertEqual(lockfile['factsVersions'].get(ext_id), 1)

    # Reevaluation at the same facts_version reuses the facts.
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    if "hello" in ctx.facts:',
            '        print("Reusing facts")',
            '    else:',
            '        print("No facts")',
            '    repo_rule(name = "hello", hash = "h2")',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = {"hello": "h"},',
            '    )',
            'lockfile_ext = module_extension(',
            '    implementation = _mod_ext_impl,',
            '    facts_version = 1,',
            ')',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('Reusing facts', ''.join(stderr))

    # Bumping facts_version discards the previously persisted facts.
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    if "hello" in ctx.facts:',
            '        print("Reusing facts")',
            '    else:',
            '        print("No facts")',
            '    repo_rule(name = "hello", hash = "h3")',
            '    return ctx.extension_metadata(',
            '        reproducible = False,',
            '        facts = {"hello": {"hash": "h"}},',
            '    )',
            'lockfile_ext = module_extension(',
            '    implementation = _mod_ext_impl,',
            '    facts_version = 2,',
            ')',
        ],
    )
    _, _, stderr = self.RunBazel(['build', '@hello//:all'])
    self.assertIn('No facts', ''.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read())
    self.assertEqual(lockfile['factsVersions'].get(ext_id), 2)

  def testFactsVersionRejectsNegative(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def _mod_ext_impl(ctx):',
            '    pass',
            'lockfile_ext = module_extension(',
            '    implementation = _mod_ext_impl,',
            '    facts_version = -1,',
            ')',
        ],
    )
    exit_code, _, stderr = self.RunBazel(
        ['build', '@hello//:all'], allow_failure=True
    )
    self.assertNotEqual(exit_code, 0)
    self.assertIn('facts_version must be non-negative', ''.join(stderr))

  def testFactsWithLockfileModeErrorAfterRollback(self):
    """Test that ERROR mode doesn't fail when rolling back to a version without facts.

    Regression test for https://github.com/bazelbuild/bazel/issues/28717

    Simulates the scenario:
    1. Build with extension that produces facts (e.g., rules_go 0.60.0)
    2. Rollback to older version without facts (e.g., rules_go 0.50.1)
    3. Build with --lockfile_mode=error should succeed, not fail with
       "extension has changed its facts" error
    """
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    print("Extension with facts")',
            '    metadata = {"hello": {"hash": "olleh"}}',
            '    repo_rule(',
            '        name = "hello",',
            '        hash = metadata["hello"]["hash"],',
            '    )',
            '    return ctx.extension_metadata(',
            '        reproducible = True,',
            '        facts = metadata,',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )

    # Initial build with facts - creates both workspace and hidden lockfiles
    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=update'])

    # Verify facts are in the lockfile
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertIn('facts', lockfile)
    extension_id = '//:extension.bzl%lockfile_ext'
    self.assertIn(extension_id, lockfile['facts'])

    # Verify ERROR mode works with facts present
    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=error'])

    # Simulate rollback: change extension to not produce facts
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    print("Extension without facts")',
            '    repo_rule(',
            '        name = "hello",',
            '        hash = "olleh",',
            '    )',
            '    return ctx.extension_metadata(',
            '        reproducible = True,',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )

    # Simulate rollback: manually remove facts from workspace lockfile
    # (as would happen when checking out an older commit)
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    if extension_id in lockfile['facts']:
      del lockfile['facts'][extension_id]
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      json.dump(lockfile, f, indent=2)

    # This should succeed without "has changed its facts" error
    # Before the fix, this would fail because the hidden lockfile still has
    # facts from the previous build, causing a false-positive validation error
    exit_code, stdout, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error'], allow_failure=True
    )
    stderr = ''.join(stderr)
    # Should succeed (exit code 0)
    self.AssertExitCode(exit_code, 0, stderr, stdout)
    # Should not have "has changed its facts" error
    self.assertNotIn('has changed its facts', stderr)

  def _setUpExtensionWithFacts(self, reproducible):
    """Sets up a workspace with an extension producing two facts entries."""
    self.ScratchFile(
        'MODULE.bazel',
        [
            'lockfile_ext = use_extension("extension.bzl", "lockfile_ext")',
            'use_repo(lockfile_ext, "hello")',
        ],
    )
    self.ScratchFile('BUILD.bazel', ['filegroup(name = "unrelated")'])
    self.ScratchFile(
        'extension.bzl',
        [
            'def impl(ctx):',
            '    ctx.file("BUILD", "filegroup(name=\\"lala\\")")',
            'repo_rule = repository_rule(',
            '    implementation = impl,',
            '    attrs = {"hash": attr.string()},',
            ')',
            'def _mod_ext_impl(ctx):',
            '    print("lockfile_ext is being evaluated")',
            '    metadata = {',
            '        "1.25.0": {"hash": "olleh"},',
            '        "1.26.1": {"hash": "hello"},',
            '    }',
            '    repo_rule(',
            '        name = "hello",',
            '        hash = metadata["1.26.1"]["hash"],',
            '    )',
            '    return ctx.extension_metadata(',
            '        reproducible = %s,' % repr(reproducible),
            '        facts = metadata,',
            '    )',
            'lockfile_ext = module_extension(implementation = _mod_ext_impl)',
        ],
    )

    # Initial build to generate the lockfile with facts.
    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=update'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    extension_id = '//:extension.bzl%lockfile_ext'
    self.assertEqual(
        lockfile['facts'][extension_id],
        {'1.25.0': {'hash': 'olleh'}, '1.26.1': {'hash': 'hello'}},
    )
    return extension_id

  def _dropFactsFromLockfile(self, extension_id, fact_key=None):
    """Deletes facts from the workspace lockfile, entirely or a single key."""
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    if fact_key is None:
      del lockfile['facts'][extension_id]
    else:
      del lockfile['facts'][extension_id][fact_key]
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      json.dump(lockfile, f, indent=2)

  def _addFactToLockfile(self, extension_id, fact_key, fact_value):
    """Adds a facts entry to the workspace lockfile."""
    # Simulates the workspace lockfile changing underneath a warm output base,
    # e.g. due to a branch switch or pull that brings in facts produced by an
    # evaluation of the extension on a different machine.
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    lockfile['facts'][extension_id][fact_key] = fact_value
    with open(self.Path('MODULE.bazel.lock'), 'w') as f:
      json.dump(lockfile, f, indent=2)

  def testDeletedFactsRegeneratedByUpdateMode(self):
    """Facts deleted from the workspace lockfile are restored by UPDATE mode.

    Regression test for https://github.com/bazelbuild/bazel/issues/29161. For a
    non-reproducible extension, the deleted facts are restored from the hidden
    lockfile's copy without rerunning the extension: its cached result is
    locked in the workspace lockfile, so a cold machine would not rerun it
    either.
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=False)
    self._dropFactsFromLockfile(extension_id)

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=update']
    )
    self.assertNotIn('lockfile_ext is being evaluated', '\n'.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertEqual(
        lockfile['facts'][extension_id],
        {'1.25.0': {'hash': 'olleh'}, '1.26.1': {'hash': 'hello'}},
    )

  def testPartiallyDeletedFactsRegeneratedByUpdateMode(self):
    """Individual facts entries deleted from the lockfile are regenerated.

    Regression test for https://github.com/bazelbuild/bazel/issues/29161: the
    original report deleted a single entry (e.g. "1.25.0") from an extension's
    facts while keeping the others, so the extension's facts key itself is
    still present in the lockfile.
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=True)
    self._dropFactsFromLockfile(extension_id, fact_key='1.25.0')

    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=update'])

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertEqual(
        lockfile['facts'][extension_id],
        {'1.25.0': {'hash': 'olleh'}, '1.26.1': {'hash': 'hello'}},
    )

  def testDeletedFactsRegeneratedByUpdateModeAfterUnrelatedBuild(self):
    """Facts are regenerated even if an unrelated build runs after the edit.

    The unrelated build must not overwrite the hidden lockfile's record of the
    facts produced by the extension's most recent evaluation with the manually
    edited workspace facts, as that record is what allows a later build to
    detect that the extension has to be rerun.
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=True)
    self._dropFactsFromLockfile(extension_id, fact_key='1.25.0')

    # This build does not evaluate the extension.
    self.RunBazel(['build', '//:unrelated', '--lockfile_mode=update'])

    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=update'])

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertEqual(
        lockfile['facts'][extension_id],
        {'1.25.0': {'hash': 'olleh'}, '1.26.1': {'hash': 'hello'}},
    )

  def testExternallyUpdatedFactsKeptByUpdateModeForNonReproducibleExtension(
      self,
  ):
    """UPDATE mode keeps updated facts of a non-reproducible extension.

    The hidden lockfile records the facts produced by the most recent local
    evaluation of the extension. If the workspace lockfile's facts for a
    non-reproducible extension change without any of its inputs changing (e.g.
    a branch switch or pull brings in a re-pin performed on another machine),
    the cached result must be reused with the new facts as is: a cold machine
    would not rerun the extension either and a rerun could require network
    access or credentials that are only available to the person updating the
    pins.
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=False)
    self._addFactToLockfile(extension_id, '1.27.0', {'hash': 'hola'})

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=update']
    )
    self.assertNotIn('lockfile_ext is being evaluated', '\n'.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertEqual(
        lockfile['facts'][extension_id],
        {
            '1.25.0': {'hash': 'olleh'},
            '1.26.1': {'hash': 'hello'},
            '1.27.0': {'hash': 'hola'},
        },
    )

  def testExternallyUpdatedFactsRegenerateReproducibleExtension(self):
    """UPDATE mode reruns a reproducible extension on changed facts.

    A reproducible extension's facts can only legitimately change together
    with its inputs, so facts that differ from the record of its most recent
    evaluation despite unchanged inputs indicate an edited workspace lockfile
    and the extension is rerun to regenerate them. This is safe: a reproducible
    extension's result is only ever cached in the machine-local hidden
    lockfile, so a cold machine would rerun it anyway.
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=True)
    self._addFactToLockfile(extension_id, '1.27.0', {'hash': 'hola'})

    _, _, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=update']
    )
    self.assertIn('lockfile_ext is being evaluated', '\n'.join(stderr))

    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = json.loads(f.read().strip())
    self.assertEqual(
        lockfile['facts'][extension_id],
        {'1.25.0': {'hash': 'olleh'}, '1.26.1': {'hash': 'hello'}},
    )

  def testDeletedFactsDetectedByErrorModeForReproducibleExtension(self):
    """ERROR mode reruns a reproducible extension on edited facts and fails.

    Regression test for https://github.com/bazelbuild/bazel/issues/29161
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=True)
    self._dropFactsFromLockfile(extension_id, fact_key='1.25.0')

    exit_code, stdout, stderr = self.RunBazel(
        ['build', '@hello//:all', '--lockfile_mode=error'], allow_failure=True
    )
    stderr = ''.join(stderr)
    self.AssertExitCode(exit_code, 48, stderr, stdout)
    self.assertIn('has changed its facts', stderr)

  def testDeletedFactsIgnoredByErrorModeForNonReproducibleExtension(self):
    """ERROR mode does not fail on edited facts of a non-reproducible extension.

    A non-reproducible extension must not be rerun in ERROR mode and failing
    based on the hidden lockfile's purely machine-local record could produce
    false positives after a rollback of the extension together with the
    workspace lockfile (https://github.com/bazelbuild/bazel/issues/28717).
    """
    extension_id = self._setUpExtensionWithFacts(reproducible=False)
    self._dropFactsFromLockfile(extension_id)

    self.RunBazel(['build', '@hello//:all', '--lockfile_mode=error'])

  def testNarrowBuildAfterLockfileUpdateKeepsUnrelatedPackages(self):
    """Regression test for https://github.com/bazelbuild/bazel/issues/33075."""
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext_a = use_extension("//:extension.bzl", "ext_a")',
            'use_repo(ext_a, "a")',
            'ext_b = use_extension("//:extension.bzl", "ext_b")',
            'use_repo(ext_b, "b")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD.bazel")',
            '  rctx.file("defs.bzl", "VALUE = 1")',
            '_repo = repository_rule(implementation = _repo_impl)',
            'def _ext_a_impl(mctx):',
            '  _repo(name = "a")',
            '  mctx.read(mctx.path(Label("//:input_a.txt")))',
            'def _ext_b_impl(mctx):',
            '  _repo(name = "b")',
            '  return mctx.extension_metadata(reproducible = True)',
            'ext_a = module_extension(implementation = _ext_a_impl)',
            'ext_b = module_extension(implementation = _ext_b_impl)',
        ],
    )
    self.ScratchFile('input_a.txt', ['1'])
    self.ScratchFile(
        'pa/BUILD.bazel',
        ['load("@a//:defs.bzl", "VALUE")', 'filegroup(name = "t")'],
    )
    for i in range(3):
      self.ScratchFile(
          'p%d/BUILD.bazel' % i,
          ['load("@b//:defs.bzl", "VALUE")', 'filegroup(name = "t")'],
      )
    all_targets = ['//pa:t', '//p0:t', '//p1:t', '//p2:t']
    self.RunBazel(['build', '--nobuild'] + all_targets)

    def assert_reloaded_packages(input_a, flags, expected):
      # Rerunning ext_a updates the lockfile.
      self.ScratchFile('input_a.txt', [input_a])
      self.RunBazel(['build', '--nobuild'] + flags + all_targets)
      # Bazel's own write doesn't invalidate anything, so write the lockfile
      # again as a checkout would. The next command then sees every node that
      # depends on the lockfile as dirty.
      with open(self.Path('MODULE.bazel.lock'), 'r') as f:
        lockfile = f.read()
      with open(self.Path('MODULE.bazel.lock'), 'w') as f:
        f.write(lockfile)
      # The narrow build only verifies the dirty nodes of p0, which change
      # prune.
      self.RunBazel(['build', '--nobuild'] + flags + ['//p0:t'])
      _, _, stderr = self.RunBazel(['build', '--nobuild'] + flags + all_targets)
      stderr = '\n'.join(stderr)
      match = re.search(r'Analyzed \d+ targets \((\d+) packages loaded', stderr)
      self.assertIsNotNone(match, stderr)
      self.assertEqual(match.group(1), expected, stderr)

    # Without the flag, the dirty-node GC deletes the nodes of p1 and p2 even
    # though they would change prune.
    assert_reloaded_packages(
        '2', ['--noexperimental_keep_change_prunable_nodes_during_gc'], '3'
    )
    # Only pa is reloaded since the narrow build didn't rerun ext_a.
    assert_reloaded_packages('3', [], '1')

  def _dirtiedSkyFunctions(self, bep_file):
    with open(bep_file, 'r') as f:
      for line in f:
        event = json.loads(line)
        if 'buildMetrics' in event:
          graph_metrics = event['buildMetrics'].get('buildGraphMetrics', {})
          return {
              stat['skyfunctionName']
              for stat in graph_metrics.get('dirtiedValues', [])
          }
    self.fail('no build metrics in ' + bep_file)

  def _setUpReproducibleExtensionWithInput(self):
    self.ScratchFile(
        'MODULE.bazel',
        [
            'ext = use_extension("//:extension.bzl", "ext")',
            'use_repo(ext, "repo")',
        ],
    )
    self.ScratchFile('BUILD.bazel')
    self.ScratchFile(
        'extension.bzl',
        [
            'def _repo_impl(rctx):',
            '  rctx.file("BUILD.bazel", "filegroup(name = \'t\')")',
            '_repo = repository_rule(implementation = _repo_impl)',
            'def _ext_impl(mctx):',
            '  print("evaluating ext")',
            '  _repo(name = "repo")',
            '  value = mctx.read(mctx.path(Label("//:input.txt"))).strip()',
            '  return mctx.extension_metadata(',
            '    reproducible = True,',
            '    facts = {"input": {"value": value}},',
            '  )',
            'ext = module_extension(implementation = _ext_impl)',
        ],
    )

  def testHiddenLockfileUpdateDoesNotDirtyNextCommand(self):
    """Regression test for https://github.com/bazelbuild/bazel/issues/33075."""
    self._setUpReproducibleExtensionWithInput()
    self.ScratchFile('input.txt', ['1'])
    self.RunBazel(['build', '@repo//:t'])
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      lockfile = f.read()
    with open(self.hidden_lockfile, 'r') as f:
      hidden_lockfile = f.read()

    # Changing the input but not the facts reruns the extension and only
    # rewrites the hidden lockfile.
    self.ScratchFile('input.txt', ['1', ''])
    _, _, stderr = self.RunBazel(['build', '@repo//:t'])
    self.assertIn('evaluating ext', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(f.read(), lockfile)
    with open(self.hidden_lockfile, 'r') as f:
      self.assertNotEqual(f.read(), hidden_lockfile)

    bep_file = self.Path('bep.json')
    _, _, stderr = self.RunBazel(
        ['build', '@repo//:t', '--build_event_json_file=' + bep_file]
    )
    self.assertNotIn('evaluating ext', ''.join(stderr))
    self.assertEqual(
        self._dirtiedSkyFunctions(bep_file)
        & {'BAZEL_LOCK_FILE', 'SINGLE_EXTENSION_EVAL'},
        set(),
    )

  def testHiddenLockfileFactsStayCurrent(self):
    self._setUpReproducibleExtensionWithInput()
    # Bazel must not rely on checking the hidden lockfile on disk.
    flags = ['--experimental_check_output_files=false']
    self.ScratchFile('input.txt', ['1'])
    self.RunBazel(['build', '@repo//:t'] + flags)

    # The workspace lockfile changes along with the facts, so the next command
    # compares them to the hidden lockfile's.
    self.ScratchFile('input.txt', ['2'])
    _, _, stderr = self.RunBazel(['build', '@repo//:t'] + flags)
    self.assertIn('evaluating ext', ''.join(stderr))
    with open(self.Path('MODULE.bazel.lock'), 'r') as f:
      self.assertEqual(
          json.loads(f.read())['facts']['//:extension.bzl%ext'],
          {'input': {'value': '2'}},
      )

    # The hidden lockfile is still current after a clean, a lockfile mode
    # change and a server restart.
    self.RunBazel(['clean'])
    _, _, stderr = self.RunBazel(['build', '@repo//:t'] + flags)
    self.assertNotIn('evaluating ext', ''.join(stderr))
    _, _, stderr = self.RunBazel(
        ['build', '@repo//:t', '--lockfile_mode=off'] + flags
    )
    self.assertIn('evaluating ext', ''.join(stderr))
    _, _, stderr = self.RunBazel(
        ['build', '@repo//:t', '--lockfile_mode=error'] + flags
    )
    self.assertNotIn('evaluating ext', ''.join(stderr))
    self.RunBazel(['shutdown'])
    _, _, stderr = self.RunBazel(
        ['build', '@repo//:t', '--lockfile_mode=error'] + flags
    )
    self.assertNotIn('evaluating ext', ''.join(stderr))

  def testFailedHiddenLockfileWriteIsRetried(self):
    self._setUpReproducibleExtensionWithInput()
    self.ScratchFile('input.txt', ['1'])
    self.RunBazel(['build', '@repo//:t'])

    # Changing the facts updates the hidden lockfile, but writing it fails
    # since a directory is in the way, even for root and on Windows.
    os.remove(self.hidden_lockfile)
    os.mkdir(self.hidden_lockfile)
    self.addCleanup(
        lambda: os.path.isdir(self.hidden_lockfile)
        and os.rmdir(self.hidden_lockfile)
    )
    self.ScratchFile('input.txt', ['2'])
    self.RunBazel(['build', '@repo//:t'])
    self.assertTrue(os.path.isdir(self.hidden_lockfile))

    # The next command writes it once that is possible again.
    os.rmdir(self.hidden_lockfile)
    self.RunBazel(['build', '@repo//:t'])
    self.assertTrue(
        os.path.isfile(self.hidden_lockfile), 'hidden lockfile not rewritten'
    )
    with open(self.hidden_lockfile, 'r') as f:
      self.assertEqual(
          json.loads(f.read())['facts']['//:extension.bzl%ext'],
          {'input': {'value': '2'}},
      )


if __name__ == '__main__':
  absltest.main()
