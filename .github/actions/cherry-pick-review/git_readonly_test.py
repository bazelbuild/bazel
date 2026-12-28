#!/usr/bin/env python3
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
"""Unit tests for .github/actions/cherry-pick-review/git_readonly.py."""

import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import git_readonly as gr  # noqa: E402


class BuildGitCommandTest(unittest.TestCase):

  def test_allows_safe_read_only_commands(self):
    cases = [
        ["log", "--oneline", "-n", "10", "origin/master", "--", "src/foo.java"],
        ["log", "-20", "--grep=PiperOrigin-RevId: 12345", "origin/master"],
        ["log", "abc1234..origin/master", "--oneline", "--", "src/main/"],
        ["show", "--stat", "-p", "abc1234567"],
        ["show", "abc1234567:src/main/Foo.java"],
        ["diff", "-U5", "abc1234", "def5678", "--", "BUILD"],
        ["merge-base", "--is-ancestor", "abc1234", "origin/master"],
        [
            "merge-tree",
            "--write-tree",
            "--merge-base=abc1234^",
            "1111111",
            "abc1234",
        ],
        ["rev-list", "--count", "abc1234..def5678"],
        ["rev-parse", "--verify", "origin/master^{commit}"],
        ["rev-parse", "--short=10", "abc1234567890"],
        ["range-diff", "a..b", "c..d"],
        ["ls-tree", "--name-only", "-r", "abc1234", "--", "src"],
    ]
    for argv in cases:
      with self.subTest(argv=argv):
        cmd = gr.build_git_command(argv, cwd="/tmp/repo")
        self.assertEqual(cmd[0], "git")
        self.assertIn("--no-pager", cmd)
        self.assertIn("--literal-pathspecs", cmd)
        self.assertIn("core.hooksPath=/dev/null", cmd)
        self.assertIn("diff.external=", cmd)
        self.assertIn(argv[0], cmd)

  def test_injects_default_log_max_count_and_no_ext_diff(self):
    cmd = gr.build_git_command(["log", "--oneline", "origin/master"])
    self.assertIn(f"--max-count={gr.DEFAULT_LOG_MAX_COUNT}", cmd)
    self.assertIn("--no-ext-diff", cmd)
    self.assertIn("--no-textconv", cmd)

    cmd_explicit = gr.build_git_command(["log", "-n5", "origin/master"])
    self.assertNotIn(f"--max-count={gr.DEFAULT_LOG_MAX_COUNT}", cmd_explicit)
    self.assertIn("-n5", cmd_explicit)

    # Patch/stat log commands get a tighter default and cap for partial clones.
    cmd_patch = gr.build_git_command(["log", "-p", "origin/master"])
    self.assertIn(f"--max-count={gr.DEFAULT_LOG_BLOB_MAX_COUNT}", cmd_patch)

    cmd_patch_ok = gr.build_git_command(
        ["log", "--stat", "-n", "20", "origin/master"]
    )
    self.assertIn("-n20", cmd_patch_ok)

    for too_broad in (
        ["log", "-p", "-n", "50", "origin/master"],
        ["log", "-n50", "--stat", "origin/master"],
        ["log", "-U3", "-30", "origin/master"],
    ):
      with self.subTest(too_broad=too_broad):
        with self.assertRaises(gr.ValidationError):
          gr.build_git_command(too_broad)

  def test_normalizes_attached_int_flags(self):
    for argv, expected in (
        (["diff", "-U5", "abc1234", "def5678"], "-U5"),
        (["diff", "-U", "5", "abc1234", "def5678"], "-U5"),
        (["diff", "--unified=5", "abc1234", "def5678"], "--unified=5"),
        (["diff", "--unified", "5", "abc1234", "def5678"], "--unified=5"),
        (["rev-parse", "--short=10", "abc1234567890"], "--short=10"),
        (["log", "--max-count", "12", "origin/master"], "--max-count=12"),
    ):
      with self.subTest(argv=argv):
        cmd = gr.build_git_command(argv)
        self.assertIn(expected, cmd)

  def test_rejects_disallowed_subcommands(self):
    for subcmd in (
        "push",
        "commit",
        "checkout",
        "reset",
        "config",
        "fetch",
        "gc",
        "grep",
        "archive",
        "cat-file",
        "status",
    ):
      with self.subTest(subcmd=subcmd):
        with self.assertRaises(gr.ValidationError):
          gr.build_git_command([subcmd])

  def test_rejects_dangerous_flags(self):
    bad_cases = [
        ["-c", "core.pager=sh", "log"],
        ["diff", "--no-index", "/etc/passwd", "/etc/hosts"],
        ["diff", "--output=/tmp/out", "abc1234", "def5678"],
        ["diff", "--ext-diff", "abc1234", "def5678"],
        ["diff", "--textconv", "abc1234", "def5678"],
        ["show", "--output=/tmp/out", "abc1234"],
        ["rev-parse", "--git-dir"],
        ["rev-parse", "--show-toplevel"],
        ["log", "-S", "secret", "origin/master"],
        ["log", "-G", "secret", "origin/master"],
        ["log", "-n", "99999", "origin/master"],
        ["log", "--exec-path=/tmp", "origin/master"],
        ["diff"],  # requires at least 1 rev
        ["merge-tree", "--merge-base=../bad", "a", "b"],
    ]
    for argv in bad_cases:
      with self.subTest(argv=argv):
        with self.assertRaises(gr.ValidationError):
          gr.build_git_command(argv)

  def test_rejects_unsafe_paths_and_revs(self):
    bad_cases = [
        ["show", "HEAD:../secret.txt"],
        ["show", "HEAD:.git/config"],
        ["show", ":0:src/foo.java"],
        ["show", "HEAD@{0}"],
        ["log", "origin/master", "--", "../outside"],
        ["log", "origin/master", "--", "/etc/passwd"],
        ["log", "origin/master", "--", ".git/config"],
        ["log", "origin/master", "--", ":(glob)*"],
        ["diff", "a..b..c"],
        ["merge-base", "a..b", "c"],
        ["show", "a..b"],
        ["rev-parse", "origin/master", "--", "src/foo.java"],
    ]
    for argv in bad_cases:
      with self.subTest(argv=argv):
        with self.assertRaises(gr.ValidationError):
          gr.build_git_command(argv)

  def test_scrubs_secrets_from_child_env(self):
    env = gr.build_clean_env({
        "PATH": "/usr/local/bin:/usr/bin",
        "GEMINI_API_KEY": "super-secret-key",
        "GITHUB_TOKEN": "ghp_secret",
        "GIT_SSH_COMMAND": "evil",
        "GIT_CONFIG_PARAMETERS": "'core.pager=evil'",
        "HOME": "/home/runner",
        "TZ": "UTC",
    })
    self.assertNotIn("GEMINI_API_KEY", env)
    self.assertNotIn("GITHUB_TOKEN", env)
    self.assertNotIn("GIT_SSH_COMMAND", env)
    self.assertNotIn("GIT_CONFIG_PARAMETERS", env)
    self.assertEqual(env["HOME"], "/nonexistent")
    self.assertEqual(env["GIT_CONFIG_NOSYSTEM"], "1")
    self.assertEqual(env["GIT_CONFIG_GLOBAL"], "/dev/null")
    self.assertEqual(env["GIT_ALLOW_PROTOCOL"], "https")
    self.assertEqual(env["TZ"], "UTC")

  def test_validation_errors_do_not_echo_rejected_tokens(self):
    sentinel = "AIzaSentinelSecretValue12345"
    cases = [
        [sentinel],
        ["rev-parse", f"HEAD@{sentinel}"],
        ["log", f"--{sentinel}", "origin/master"],
        ["log", f"--{sentinel}=1", "origin/master"],
        ["merge-tree", f"--merge-base=../{sentinel}", "a", "b"],
        ["merge-tree", "--merge-base", f"../{sentinel}", "a", "b"],
        ["log", "origin/master", "--", f"../{sentinel}"],
    ]
    for argv in cases:
      with self.subTest(argv=argv):
        with self.assertRaises(gr.ValidationError) as ctx:
          gr.build_git_command(argv)
        self.assertNotIn(sentinel, str(ctx.exception))

  def test_truncate_output(self):
    self.assertEqual(gr.truncate_output("abc", 10), "abc")
    out = gr.truncate_output("a" * 50, 10, "stdout")
    self.assertTrue(out.startswith("a" * 10))
    self.assertIn("truncated at 10 chars", out)


class EndToEndGitReadonlyTest(unittest.TestCase):

  def setUp(self):
    self._tmpdir = tempfile.TemporaryDirectory()
    self.repo = pathlib.Path(self._tmpdir.name)
    self._git("init", "-b", "master")
    self._git("config", "user.name", "Test")
    self._git("config", "user.email", "test@example.com")
    (self.repo / "hello.txt").write_text("line1\nline2\n", encoding="utf-8")
    self._git("add", "hello.txt")
    self._git("commit", "-m", "Initial commit")
    self.first_sha = self._git("rev-parse", "HEAD").stdout.strip()
    (self.repo / "hello.txt").write_text(
        "line1\nline2 updated\n", encoding="utf-8"
    )
    self._git("commit", "-am", "Second commit (#123)")
    self.second_sha = self._git("rev-parse", "HEAD").stdout.strip()

  def tearDown(self):
    self._tmpdir.cleanup()

  def _git(self, *args):
    return subprocess.run(
        ["git", *args],
        cwd=self.repo,
        capture_output=True,
        text=True,
        check=True,
    )

  def test_runs_log_show_merge_tree_and_rejects_bad_cmd(self):
    orig_cwd = os.getcwd()
    try:
      os.chdir(self.repo)
      out = io.StringIO()
      err = io.StringIO()
      with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = gr.main(["log", "--oneline", "-n", "5", "master"])
      self.assertEqual(rc, 0)
      self.assertIn("Second commit (#123)", out.getvalue())

      out = io.StringIO()
      with contextlib.redirect_stdout(out):
        rc = gr.main(["show", f"{self.first_sha}:hello.txt"])
      self.assertEqual(rc, 0)
      self.assertEqual(out.getvalue(), "line1\nline2\n")

      out = io.StringIO()
      with contextlib.redirect_stdout(out):
        rc = gr.main([
            "merge-tree",
            "--write-tree",
            f"--merge-base={self.first_sha}",
            self.first_sha,
            self.second_sha,
        ])
      self.assertEqual(rc, 0)
      self.assertRegex(out.getvalue().strip(), r"^[0-9a-f]{40}$")

      for diff_argv in (
          ["diff", "-U5", self.first_sha, self.second_sha],
          ["diff", "-U", "5", self.first_sha, self.second_sha],
          ["diff", "--unified=5", self.first_sha, self.second_sha],
          ["diff", "--unified", "5", self.first_sha, self.second_sha],
      ):
        with self.subTest(diff_argv=diff_argv):
          out = io.StringIO()
          err = io.StringIO()
          with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gr.main(diff_argv)
          self.assertEqual(rc, 0, err.getvalue())
          self.assertIn("+line2 updated", out.getvalue())

      out = io.StringIO()
      with contextlib.redirect_stdout(out):
        rc = gr.main(["rev-parse", "--short=10", self.second_sha])
      self.assertEqual(rc, 0)
      self.assertEqual(out.getvalue().strip(), self.second_sha[:10])

      err = io.StringIO()
      with contextlib.redirect_stderr(err):
        rc = gr.main(["push", "origin", "master"])
      self.assertEqual(rc, 2)
      self.assertIn("Disallowed git subcommand", err.getvalue())
    finally:
      os.chdir(orig_cwd)


if __name__ == "__main__":
  unittest.main()
