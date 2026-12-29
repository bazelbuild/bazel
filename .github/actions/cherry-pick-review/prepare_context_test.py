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
"""Unit tests for prepare_context.py."""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prepare_context


class PrepareContextTest(unittest.TestCase):

  def setUp(self):
    self.tmp_dir = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp_dir.name)
    self.old_cwd = os.getcwd()
    os.chdir(self.root)
    self._init_git_repo()

  def tearDown(self):
    os.chdir(self.old_cwd)
    self.tmp_dir.cleanup()

  def _git(self, *args):
    subprocess.run(
        ["git", *args],
        cwd=self.root,
        check=True,
        capture_output=True,
        text=True,
    )

  def _git_out(self, *args):
    return subprocess.run(
        ["git", *args],
        cwd=self.root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

  def _init_git_repo(self):
    self._git("init", "-b", "master")
    self._git("config", "user.name", "Test User")
    self._git("config", "user.email", "test@example.com")
    self._git("config", "commit.gpgsign", "false")
    (self.root / "src").mkdir()
    (self.root / "src" / "Foo.java").write_text(
        "class Foo {\n  int a() { return 1; }\n  int b() { return 2; }\n}\n",
        encoding="utf-8",
    )
    self._git("add", ".")
    self._git("commit", "-m", "Initial commit")
    self._git("branch", "release-8.9.0")
    self.base_sha = self._git_out("rev-parse", "release-8.9.0")

  def test_skips_non_release_branch_pr(self):
    def fake_gh_api(endpoint, *, paginate=False, optional=False):
      return {
          "state": "open",
          "draft": False,
          "base": {"ref": "master", "sha": self.base_sha},
          "head": {"ref": "feat", "sha": "a" * 40},
      }

    out_file = self.root / "output.txt"
    env = {
        "REPOSITORY": "bazelbuild/bazel",
        "EVENT_NAME": "issue_comment",
        "EVENT_SENDER": "wyv",
        "COMMENT_AUTHOR_ASSOCIATION": "MEMBER",
        "PR_NUMBER": "100",
        "GITHUB_OUTPUT": str(out_file),
    }
    with patch.dict(os.environ, env, clear=False), patch.object(
        prepare_context, "gh_api", side_effect=fake_gh_api
    ) as mock_gh_api:
      self.assertEqual(prepare_context.main(), 0)
      self.assertIn("should_run=false", out_file.read_text(encoding="utf-8"))
      mock_gh_api.assert_called_once_with("repos/bazelbuild/bazel/pulls/100")

  def test_stages_context_diff_and_renders_prompt_with_git_readonly_bin(self):
    (self.root / "src" / "Foo.java").write_text(
        "class Foo {\n  int a() { return 10; }\n  int b() { return 2; }\n}\n",
        encoding="utf-8",
    )
    self._git("add", ".")
    self._git("commit", "-m", "Fix Foo.a return value (#500)")
    mainline_sha = self._git_out("rev-parse", "master")

    self._git("checkout", "-b", "cp-clean", "release-8.9.0")
    self._git("cherry-pick", "-x", mainline_sha)
    (self.root / "MODULE.bazel.lock").write_text(
        '{"lockFileVersion": 1}\n', encoding="utf-8"
    )
    self._git("add", "MODULE.bazel.lock")
    self._git("commit", "-m", "Update lockfile")
    head_sha = self._git_out("rev-parse", "cp-clean")
    self._git("checkout", "master")

    def fake_gh_api(endpoint, *, paginate=False, optional=False):
      if endpoint == "repos/bazelbuild/bazel/pulls/101":
        return {
            "state": "open",
            "draft": False,
            "title": "[8.9.0] Fix Foo.a return value",
            "body": f"Fixes Foo.a\n(cherry picked from commit {mainline_sha})",
            "user": {"login": "wyv"},
            "author_association": "MEMBER",
            "base": {"ref": "release-8.9.0", "sha": self.base_sha},
            "head": {"ref": "cp-clean", "sha": head_sha},
        }
      if any(
          p in endpoint
          for p in (
              "issues/101/comments",
              "pulls/101/reviews",
              "pulls/101/comments",
          )
      ):
        return []
      raise AssertionError(f"Unexpected endpoint: {endpoint}")

    out_file = self.root / "output.txt"
    expected_git_bin = os.path.realpath(
        str(
            pathlib.Path(prepare_context.__file__).resolve().parent
            / "git_readonly.py"
        )
    )
    env = {
        "REPOSITORY": "bazelbuild/bazel",
        "EVENT_NAME": "pull_request_target",
        "EVENT_ACTION": "opened",
        "PR_NUMBER": "101",
        "GITHUB_OUTPUT": str(out_file),
        "GIT_READONLY_BIN": expected_git_bin,
    }
    with patch.dict(os.environ, env, clear=False), patch.object(
        prepare_context, "gh_api", side_effect=fake_gh_api
    ):
      self.assertEqual(prepare_context.main(), 0)

    ctx = json.loads(
        (self.root / ".gemini" / "context.json").read_text(encoding="utf-8")
    )
    self.assertEqual(ctx["mainline_ref"], "master")
    self.assertEqual(ctx["git_readonly_bin"], expected_git_bin)
    self.assertEqual(ctx["release_version"], "8.9.0")
    self.assertFalse(ctx["is_patch_release"])
    self.assertFalse(ctx["files_truncated"])
    self.assertTrue(ctx["has_lockfile_changes"])
    self.assertEqual(ctx["non_lockfile_line_changes"], 2)
    self.assertFalse(ctx["has_existing_gemini_review"])
    self.assertEqual(len(ctx["pr_commits"]), 2)
    diff_text = pathlib.Path(ctx["pr_diff_path"]).read_text(encoding="utf-8")
    self.assertIn("return 10;", diff_text)
    self.assertIn("MODULE.bazel.lock", diff_text)

    rendered_prompt = (self.root / ".gemini" / "prompt.md").read_text(
        encoding="utf-8"
    )
    self.assertNotIn("@{.gemini/context.json}", rendered_prompt)
    self.assertNotIn("@{GIT_READONLY_BIN}", rendered_prompt)
    self.assertIn(expected_git_bin, rendered_prompt)
    self.assertIn(head_sha, rendered_prompt)

  def test_validators_unsafe_paths_long_at_paths_truncation_and_mainline_ref(
      self,
  ):
    for bad in (
        "",
        "/etc/passwd",
        "../secret.txt",
        "src/../../secret.txt",
        "src/./Foo.java",
        ".git/config",
        "src/.git/hooks/pre-commit",
        "-flag-injection",
        ":(top)src/Foo.java",
        "src\\Foo.java",
        "src/Foo\x00.java",
        "src/dir/",
    ):
      self.assertFalse(
          prepare_context.is_safe_repo_rel_path(bad), f"Should reject {bad!r}"
      )

    self.assertIsNone(
        prepare_context.is_valid_release_branch("release-1.0..2.0")
    )
    self.assertIsNone(
        prepare_context.is_valid_release_branch("release-.hidden")
    )
    self.assertIsNone(
        prepare_context.is_valid_release_branch("release-8.9.0.lock")
    )
    self.assertEqual(
        prepare_context.is_valid_release_branch("release-8.9.0"), "8.9.0"
    )
    self.assertFalse(prepare_context.is_patch_release_version("8.9.0"))
    self.assertTrue(prepare_context.is_patch_release_version("8.5.1"))
    self.assertTrue(prepare_context.is_patch_release_version("7.7.2"))

    # Unsafe filename (leading `-`) and long `@`-containing path
    long_rel_path = (
        "src/test/java/com/google/devtools/build/lib/analysis/testdata/bzlmod/pkg@1.2.3/"
        + "deep_nested_package_directory/" * 5
        + "VeryLongCherryPickTest.java"
    )
    self._git("checkout", "-b", "pr-special-paths", "release-8.9.0")
    (self.root / "-sneaky.sh").write_text("echo pwn\n", encoding="utf-8")
    full_long = self.root / long_rel_path
    full_long.parent.mkdir(parents=True, exist_ok=True)
    full_long.write_text("class VeryLongCherryPickTest {}\n", encoding="utf-8")
    self._git("add", "--", "-sneaky.sh", long_rel_path)
    self._git("commit", "-m", "Add special paths")
    head_sha = self._git_out("rev-parse", "HEAD")
    self._git("checkout", "master")

    diff_path, changed, truncated, has_lock, non_lock_lines = (
        prepare_context.stage_pr_diff(
            base_sha=self.base_sha,
            head_sha=head_sha,
            stage_dir=self.root / "stage_special",
        )
    )
    self.assertFalse(truncated)
    self.assertFalse(has_lock)
    self.assertEqual(non_lock_lines, 1)
    by_path = {f["path"]: f for f in changed}
    self.assertTrue(by_path["-sneaky.sh"].get("unsafe_path"))
    self.assertIn(long_rel_path, by_path)
    self.assertNotIn("\u200b", long_rel_path)
    diff_text = pathlib.Path(diff_path).read_text(encoding="utf-8")
    self.assertIn("Unsafe path omitted from diff.patch: -sneaky.sh", diff_text)
    self.assertIn("VeryLongCherryPickTest", diff_text)

    # Truncation when > MAX_DIFF_FILES files are modified
    with patch.object(prepare_context, "MAX_DIFF_FILES", 1):
      diff_trunc, changed_trunc, is_trunc, _, _ = prepare_context.stage_pr_diff(
          base_sha=self.base_sha,
          head_sha=head_sha,
          stage_dir=self.root / "stage_trunc",
      )
    self.assertTrue(is_trunc)
    self.assertEqual(len(changed_trunc), 1)
    self.assertIn(
        "truncated to first 1 files",
        pathlib.Path(diff_trunc).read_text(encoding="utf-8"),
    )

    # detect_mainline_ref must raise RuntimeError rather than falling back to HEAD
    self._git("checkout", "release-8.9.0")
    self._git("branch", "-D", "master")
    with self.assertRaises(RuntimeError):
      prepare_context.detect_mainline_ref()

  def test_prior_review_delta_and_review_authenticity(self):
    self._git("checkout", "-b", "pr-branch", "release-8.9.0")
    (self.root / "src" / "Foo.java").write_text(
        "class Foo {\n  int a() { return 10; }\n  int b() { return 2; }\n}\n",
        encoding="utf-8",
    )
    self._git("add", ".")
    self._git("commit", "-m", "PR commit 1")
    rev1_sha = self._git_out("rev-parse", "HEAD")

    # Advance release-8.9.0 on an unrelated file and rebase pr-branch onto the new base
    self._git("checkout", "release-8.9.0")
    (self.root / "src" / "ReleaseNote.md").write_text(
        "8.9.0\n", encoding="utf-8"
    )
    self._git("add", "src/ReleaseNote.md")
    self._git("commit", "-m", "Advance release-8.9.0")
    new_base_sha = self._git_out("rev-parse", "release-8.9.0")

    self._git("checkout", "pr-branch")
    self._git("rebase", "release-8.9.0")
    rev1_rebased_sha = self._git_out("rev-parse", "HEAD")

    reviews = [{
        "id": 1,
        "user": {"login": "bazel-io"},
        "state": "CHANGES_REQUESTED",
        "commit_id": rev1_sha,
        "submitted_at": "2026-11-12T20:00:00Z",
        "body": (
            "## 📋 Gemini Cherry-Pick Review Summary\n\n**Verdict:** ❌ Changes"
            " Requested"
        ),
    }]
    inline_comments = [{
        "id": 10,
        "user": {"login": "bazel-io"},
        "path": "src/Foo.java",
        "line": 2,
        "created_at": "2026-11-12T20:00:00Z",
        "body": "🔴 Some issue",
    }]

    has_existing, last_review, unchanged, since_path, comments_out = (
        prepare_context.analyze_prior_review_delta(
            pr_reviews=reviews,
            pr_inline_comments=inline_comments,
            base_ref="release-8.9.0",
            base_sha=new_base_sha,
            head_sha=rev1_rebased_sha,
            stage_dir=self.root / "gemini-artifacts" / "pr",
        )
    )
    self.assertTrue(has_existing)
    self.assertEqual(last_review["commit_id"], rev1_sha)
    self.assertTrue(unchanged)
    self.assertIsNotNone(since_path)
    self.assertEqual(len(comments_out), 1)

    # Follow-up commit modifies the PR patch
    (self.root / "src" / "Foo.java").write_text(
        "class Foo {\n  int a() { return 20; }\n  int b() { return 2; }\n}\n",
        encoding="utf-8",
    )
    self._git("add", "src/Foo.java")
    self._git("commit", "-m", "PR commit 2")
    rev2_sha = self._git_out("rev-parse", "HEAD")

    _, _, unchanged2, since_path2, _ = (
        prepare_context.analyze_prior_review_delta(
            pr_reviews=reviews,
            pr_inline_comments=inline_comments,
            base_ref="release-8.9.0",
            base_sha=new_base_sha,
            head_sha=rev2_sha,
            stage_dir=self.root / "gemini-artifacts" / "pr",
        )
    )
    self.assertFalse(unchanged2)
    self.assertIn(
        "return 20;", pathlib.Path(since_path2).read_text(encoding="utf-8")
    )

    # Binary payload swap between pushes must report unchanged=False
    self._git("checkout", "-b", "pr-bin-delta", "release-8.9.0")
    (self.root / "src" / "asset.bin").write_bytes(b"\x00\x01\x02")
    self._git("add", "src/asset.bin")
    self._git("commit", "-m", "bin v1")
    bin_v1 = self._git_out("rev-parse", "HEAD")
    (self.root / "src" / "asset.bin").write_bytes(b"\x00\x09\x09")
    self._git("add", "src/asset.bin")
    self._git("commit", "-m", "bin v2")
    bin_v2 = self._git_out("rev-parse", "HEAD")
    self._git("checkout", "master")

    _, _, bin_unchanged, _, _ = prepare_context.analyze_prior_review_delta(
        pr_reviews=[{
            "id": 50,
            "user": {"login": "bazel-skybot"},
            "state": "APPROVED",
            "commit_id": bin_v1,
            "submitted_at": "2026-11-18T00:00:00Z",
            "body": (
                "## 📋 Gemini Cherry-Pick Review Summary\n\n**Verdict:** ✅"
                " Approved"
            ),
        }],
        pr_inline_comments=[],
        base_ref="release-8.9.0",
        base_sha=new_base_sha,
        head_sha=bin_v2,
        stage_dir=self.root / "stage_bin_delta",
    )
    self.assertFalse(bin_unchanged)

    # Spoofed / quoted / dismissed / null-user reviews are rejected
    for bogus in (
        {
            "state": "DISMISSED",
            "user": {"login": "bazel-io"},
            "body": "## 📋 Gemini Cherry-Pick Review Summary",
        },
        {
            "state": "COMMENTED",
            "user": {"login": "random-user"},
            "author_association": "",
            "body": "## 📋 Gemini Cherry-Pick Review Summary",
        },
        {
            "state": "COMMENTED",
            "user": {"login": "bazel-maintainer"},
            "author_association": "MEMBER",
            "body": (
                "Quoting previous review:\n> ## 📋 Gemini Cherry-Pick Review"
                " Summary"
            ),
        },
        {
            "state": "COMMENTED",
            "user": None,
            "author_association": "NONE",
            "body": "## 📋 Gemini Cherry-Pick Review Summary",
        },
    ):
      self.assertFalse(
          prepare_context.is_authentic_gemini_review(bogus, pr_author="other")
      )

    self.assertTrue(
        prepare_context.is_authentic_gemini_review(
            {
                "state": "COMMENTED",
                "user": {"login": "maintainer-user"},
                "author_association": "MEMBER",
                "body": "## 📋 Gemini Cherry-Pick Review Summary",
            },
            pr_author="other-user",
        )
    )

  def test_collaborator_permission_gates_for_private_org_members(self):
    self._git("checkout", "release-8.9.0")
    self._git("checkout", "-b", "cp-priv-member")
    (self.root / "src" / "Foo.java").write_text(
        "class Foo {\n  int a() { return 2; }\n}\n", encoding="utf-8"
    )
    self._git("add", "src/Foo.java")
    self._git("commit", "-m", "Update Foo.a")
    head_sha = self._git_out("rev-parse", "HEAD")
    self._git("checkout", "master")

    perms = {
        "private-maint": "write",
        "private-admin": "admin",
        "outsider": "none",
    }

    def run_main(env_overrides, pr_user, pr_assoc):
      fetched_pr = False

      def fake_gh_api(endpoint, *, paginate=False, optional=False):
        nonlocal fetched_pr
        if endpoint.startswith("repos/bazelbuild/bazel/collaborators/"):
          login = endpoint.split("/")[4]
          return {"permission": perms[login]} if login in perms else {}
        if endpoint == "repos/bazelbuild/bazel/pulls/103":
          fetched_pr = True
          return {
              "state": "open",
              "draft": False,
              "title": "[8.9.0] Update Foo.a",
              "body": "",
              "user": {"login": pr_user},
              "author_association": pr_assoc,
              "base": {"ref": "release-8.9.0", "sha": self.base_sha},
              "head": {"ref": "cp-priv-member", "sha": head_sha},
          }
        return []

      out_file = self.root / "out_auth.txt"
      if out_file.exists():
        out_file.unlink()
      env = {
          "REPOSITORY": "bazelbuild/bazel",
          "EVENT_NAME": "pull_request_target",
          "EVENT_ACTION": "ready_for_review",
          "EVENT_SENDER": pr_user,
          "COMMENT_AUTHOR_ASSOCIATION": "",
          "PR_NUMBER": "103",
          "GITHUB_OUTPUT": str(out_file),
          **env_overrides,
      }
      with patch.dict(os.environ, env, clear=False), patch.object(
          prepare_context, "gh_api", side_effect=fake_gh_api
      ):
        rc = prepare_context.main()
      self.assertEqual(rc, 0)
      return out_file.read_text(encoding="utf-8"), fetched_pr

    # 1) Private org maintainer with author_association=NONE runs automatically.
    out, _ = run_main({}, "private-maint", "NONE")
    self.assertIn("should_run=true", out)
    ctx = json.loads(
        (self.root / ".gemini" / "context.json").read_text(encoding="utf-8")
    )
    self.assertEqual(ctx["pr_author_repo_permission"], "write")

    # 2) Unassociated outsider is skipped on automatic pull_request_target.
    out, _ = run_main({}, "outsider", "NONE")
    self.assertIn("should_run=false", out)

    # 3) Private org admin with COMMENT_AUTHOR_ASSOCIATION=NONE can run /review.
    out, fetched = run_main(
        {
            "EVENT_NAME": "issue_comment",
            "EVENT_ACTION": "created",
            "EVENT_SENDER": "private-admin",
            "COMMENT_AUTHOR_ASSOCIATION": "NONE",
            "COMMENT_BODY": "@gemini-cli /review",
        },
        "outsider",
        "NONE",
    )
    self.assertTrue(fetched)
    self.assertIn("should_run=true", out)

    # 4) Non-maintainer contributor cannot trigger /review via comment.
    out, fetched = run_main(
        {
            "EVENT_NAME": "issue_comment",
            "EVENT_ACTION": "created",
            "EVENT_SENDER": "outsider",
            "COMMENT_AUTHOR_ASSOCIATION": "CONTRIBUTOR",
            "COMMENT_BODY": "@gemini-cli /review",
        },
        "outsider",
        "CONTRIBUTOR",
    )
    self.assertFalse(fetched)
    self.assertIn("should_run=false", out)

    # 5) Failed permission lookup (e.g. HTTP 403/404 -> {}) for a comment sender fails closed.
    out, fetched = run_main(
        {
            "EVENT_NAME": "issue_comment",
            "EVENT_ACTION": "created",
            "EVENT_SENDER": "lookup-error",
            "COMMENT_AUTHOR_ASSOCIATION": "NONE",
            "COMMENT_BODY": "@gemini-cli /review",
        },
        "outsider",
        "NONE",
    )
    self.assertFalse(fetched)
    self.assertIn("should_run=false", out)

    # 6) Automated cherry-pick bot (bazel-skybot) runs automatically even with author_association=NONE.
    out, _ = run_main({}, "bazel-skybot", "NONE")
    self.assertIn("should_run=true", out)

    # 7) Manual workflow_dispatch still records repo permission for private admin authors.
    out, _ = run_main(
        {"EVENT_NAME": "workflow_dispatch", "EVENT_ACTION": ""},
        "private-admin",
        "CONTRIBUTOR",
    )
    self.assertIn("should_run=true", out)
    ctx = json.loads(
        (self.root / ".gemini" / "context.json").read_text(encoding="utf-8")
    )
    self.assertEqual(ctx["pr_author_repo_permission"], "admin")


if __name__ == "__main__":
  unittest.main()
