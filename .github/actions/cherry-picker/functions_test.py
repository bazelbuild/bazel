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

import importlib
import os
import subprocess
import sys
import types
import unittest
from unittest import mock

ACTION_DIR = os.path.dirname(os.path.abspath(__file__))
if ACTION_DIR not in sys.path:
  sys.path.insert(0, ACTION_DIR)

if "requests" not in sys.modules:
  stub = types.ModuleType("requests")
  stub.get = None
  stub.post = None
  sys.modules["requests"] = stub


def _load_modules(extra_env=None):
  env = {
      "CHERRY_PICKER_TOKEN": "skybot-token",
      "LABELER_TOKEN": "bazel-io-token",
      "INPUT_IS_PROD": "true",
  }
  if extra_env:
    env.update(extra_env)
  with mock.patch.dict(os.environ, env, clear=True):
    sys.modules.pop("functions", None)
    sys.modules.pop("vars", None)
    vars_mod = importlib.import_module("vars")
    functions_mod = importlib.import_module("functions")
    return vars_mod, functions_mod


class CherryPickerTokenSplitTest(unittest.TestCase):

  def test_vars_prod_identity_and_auth_header(self):
    vars_mod, _ = _load_modules()
    self.assertEqual(vars_mod.input_data["user_name"], "bazel-skybot")
    self.assertEqual(vars_mod.input_data["email"], "bazel-sky-bot@google.com")
    self.assertEqual(vars_mod.cherry_picker_token, "skybot-token")
    self.assertEqual(vars_mod.labeler_token, "bazel-io-token")
    self.assertEqual(vars_mod.headers["Authorization"], "Bearer bazel-io-token")

  def test_vars_rejects_empty_token(self):
    with self.assertRaises(RuntimeError):
      _load_modules({"CHERRY_PICKER_TOKEN": ""})
    with self.assertRaises(RuntimeError):
      _load_modules({"LABELER_TOKEN": ""})

  def test_create_pr_uses_skybot_to_open_and_bazel_io_to_label_and_assign(self):
    _, fn = _load_modules()
    created = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout="https://github.com/bazelbuild/bazel/pull/4242\n",
        stderr="",
    )
    ok = subprocess.CompletedProcess(args=["gh"], returncode=0)
    with mock.patch.object(
        fn.subprocess, "run", side_effect=[created, ok, ok]
    ) as run_mock:
      pr_num = fn.create_pr(
          reviewers=["alice", "bazelbuild/triage"],
          release_number="10.0.0",
          labels=["team-Core", "awaiting-review"],
          pr_title="Fix bug",
          pr_body="Details",
          release_branch_name="release-10.0.0",
          target_branch_name="cp1-10.0.0-120000",
          user_name="bazel-skybot",
      )

    self.assertEqual(pr_num, 4242)
    create_call, labels_call, reviewers_call = run_mock.call_args_list
    self.assertEqual(create_call.args[0][:3], ["gh", "pr", "create"])
    self.assertNotIn("--label", create_call.args[0])
    self.assertNotIn("--reviewer", create_call.args[0])
    self.assertEqual(create_call.kwargs["env"]["GH_TOKEN"], "skybot-token")

    self.assertEqual(
        labels_call.args[0],
        [
            "gh",
            "pr",
            "edit",
            "4242",
            "--repo",
            "bazelbuild/bazel",
            "--add-label",
            "team-Core,awaiting-review",
        ],
    )
    self.assertEqual(labels_call.kwargs["env"]["GH_TOKEN"], "bazel-io-token")

    self.assertEqual(
        reviewers_call.args[0],
        [
            "gh",
            "pr",
            "edit",
            "4242",
            "--repo",
            "bazelbuild/bazel",
            "--add-reviewer",
            "alice,bazelbuild/triage",
        ],
    )
    self.assertEqual(reviewers_call.kwargs["env"]["GH_TOKEN"], "bazel-io-token")

  def test_create_pr_falls_back_to_api_when_stdout_has_no_url(self):
    _, fn = _load_modules()
    completed = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="", stderr=""
    )
    get_resp = mock.Mock()
    get_resp.json.return_value = [{"number": 99}]
    with (
        mock.patch.object(
            fn.subprocess, "run", return_value=completed
        ) as run_mock,
        mock.patch.object(
            fn.requests, "get", return_value=get_resp
        ) as get_mock,
    ):
      pr_num = fn.create_pr(
          [],
          "10.0.0",
          [],
          "[10.0.0] Fix",
          "Body",
          "release-10.0.0",
          "cp1",
          "bazel-skybot",
      )

    self.assertEqual(pr_num, 99)
    self.assertEqual(run_mock.call_count, 1)
    self.assertEqual(
        get_mock.call_args.kwargs["headers"]["Authorization"],
        "Bearer bazel-io-token",
    )

  def test_create_pr_reports_url_when_reviewer_request_fails(self):
    _, fn = _load_modules()
    created = subprocess.CompletedProcess(
        args=["gh"],
        returncode=0,
        stdout="https://github.com/bazelbuild/bazel/pull/777\n",
        stderr="",
    )
    ok = subprocess.CompletedProcess(args=["gh"], returncode=0)
    failed = subprocess.CompletedProcess(args=["gh"], returncode=1)
    with mock.patch.object(
        fn.subprocess, "run", side_effect=[created, ok, failed]
    ) as run_mock:
      with self.assertRaises(Exception) as ctx:
        fn.create_pr(
            ["external"],
            "10.0.0",
            ["awaiting-review"],
            "Fix",
            "Body",
            "release-10.0.0",
            "cp1",
            "bazel-skybot",
        )

    self.assertEqual(run_mock.call_count, 3)
    self.assertIn(
        "https://github.com/bazelbuild/bazel/pull/777", str(ctx.exception)
    )
    self.assertIn("reviewers", str(ctx.exception))

  def test_issue_comment_uses_labeler_token_and_explicit_repo(self):
    _, fn = _load_modules()
    with mock.patch.object(fn.subprocess, "run") as run_mock:
      fn.issue_comment(123, "hello", "bazelbuild/bazel", True)
    self.assertEqual(
        run_mock.call_args.args[0],
        [
            "gh",
            "issue",
            "comment",
            "123",
            "--repo",
            "bazelbuild/bazel",
            "--body",
            "hello",
        ],
    )
    self.assertEqual(
        run_mock.call_args.kwargs["env"]["GH_TOKEN"], "bazel-io-token"
    )

  def test_get_pr_title_body_sends_auth_header(self):
    _, fn = _load_modules()
    resp = mock.Mock()
    resp.json.return_value = {"commit": {"message": "Title\n\nBody text"}}
    with mock.patch.object(fn.requests, "get", return_value=resp) as get_mock:
      result = fn.get_pr_title_body("abcdef1", "bazelbuild/bazel")
    self.assertEqual(
        get_mock.call_args.kwargs["headers"]["Authorization"],
        "Bearer bazel-io-token",
    )
    self.assertEqual(result["title"], "Title")
    self.assertIn("Body text", result["body"])

  def test_cherry_pick_syncs_and_clones_with_skybot_token(self):
    vars_mod, fn = _load_modules()
    popen_mock = mock.Mock()
    popen_mock.communicate.side_effect = [(b"src/foo.java\n", b""), (b"", b"")]
    ok = subprocess.CompletedProcess(args=[], returncode=0)
    with (
        mock.patch.object(fn.subprocess, "run", return_value=ok) as run_mock,
        mock.patch.object(fn.subprocess, "Popen", return_value=popen_mock),
        mock.patch.object(fn.os, "chdir") as chdir_mock,
    ):
      fn.cherry_pick(
          "abcdef1", "release-10.0.0", "cp1", True, True, vars_mod.input_data
      )

    calls = run_mock.call_args_list
    self.assertEqual(
        calls[0].args[0],
        ["gh", "auth", "setup-git", "--hostname", "github.com", "--force"],
    )
    self.assertEqual(calls[0].kwargs["env"]["GH_TOKEN"], "skybot-token")
    self.assertNotIn("LABELER_TOKEN", calls[0].kwargs["env"])
    self.assertEqual(
        calls[1].args[0],
        ["gh", "repo", "sync", "bazel-skybot/bazel", "-b", "master"],
    )
    self.assertEqual(calls[1].kwargs["env"]["GH_TOKEN"], "skybot-token")
    self.assertEqual(
        calls[2].args[0],
        ["gh", "repo", "sync", "bazel-skybot/bazel", "-b", "release-10.0.0"],
    )
    self.assertEqual(calls[2].kwargs["env"]["GH_TOKEN"], "skybot-token")
    self.assertEqual(
        calls[3].args[0],
        ["git", "clone", "https://github.com/bazel-skybot/bazel.git"],
    )
    self.assertEqual(calls[3].kwargs["env"]["GH_TOKEN"], "skybot-token")
    self.assertEqual(
        calls[4].args[0],
        ["git", "config", "--global", "user.name", "bazel-skybot"],
    )
    self.assertEqual(
        calls[5].args[0],
        ["git", "config", "--global", "user.email", "bazel-sky-bot@google.com"],
    )
    chdir_mock.assert_called_once_with("bazel")

  def test_push_to_branch_uses_skybot_token(self):
    _, fn = _load_modules()
    ok = subprocess.CompletedProcess(args=[], returncode=0)
    with mock.patch.object(fn.subprocess, "run", return_value=ok) as run_mock:
      fn.push_to_branch("cp1")
    self.assertEqual(
        run_mock.call_args.args[0],
        ["git", "push", "--set-upstream", "origin", "cp1"],
    )
    self.assertEqual(
        run_mock.call_args.kwargs["env"]["GH_TOKEN"], "skybot-token"
    )
    self.assertNotIn("LABELER_TOKEN", run_mock.call_args.kwargs["env"])

  def test_update_lockfile_strips_tokens_from_bazelisk_env(self):
    _, fn = _load_modules()
    popen_mock = mock.Mock()
    popen_mock.communicate.return_value = (b"bazel 8.0.0\n", b"")
    ok = subprocess.CompletedProcess(args=[], returncode=0)
    env = {
        "PATH": "/usr/bin",
        "CHERRY_PICKER_TOKEN": "skybot-token",
        "LABELER_TOKEN": "bazel-io-token",
        "GH_TOKEN": "ambient-token",
        "GITHUB_TOKEN": "actions-token",
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(
            fn.subprocess, "Popen", return_value=popen_mock
        ) as popen_cls,
        mock.patch.object(fn.subprocess, "run", return_value=ok) as run_mock,
    ):
      fn.update_lockfile({"src/test/tools/bzlmod/MODULE.bazel.lock"}, False)

    bazelisk_envs = [popen_cls.call_args.kwargs["env"]]
    for call in run_mock.call_args_list:
      if call.args[0][0] == "../bazelisk-linux-amd64":
        bazelisk_envs.append(call.kwargs["env"])
    self.assertEqual(len(bazelisk_envs), 3)
    for bazelisk_env in bazelisk_envs:
      for secret_var in (
          "CHERRY_PICKER_TOKEN",
          "LABELER_TOKEN",
          "GH_TOKEN",
          "GITHUB_TOKEN",
      ):
        self.assertNotIn(secret_var, bazelisk_env)
      self.assertEqual(bazelisk_env["PATH"], "/usr/bin")


if __name__ == "__main__":
  unittest.main()
