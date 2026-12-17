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

"""Unit tests for rc_notify.py."""

import contextlib
import io
import os
import sys
import unittest

# Ensure the scripts/release directory is in sys.path when executed directly.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
  sys.path.insert(0, _SCRIPT_DIR)

import rc_notify  # pylint: disable=g-import-not-at-top

REPO = "bazelbuild/bazel"


def commit(sha, message):
  return {"sha": sha, "title": message.split("\n", 1)[0], "message": message}


def make_range(commits, prs=None, in_tag=None, rolled_back=()):
  prs = prs or {}
  in_tag = in_tag or {}
  return rc_notify.RcRange(
      REPO, "9.3.3", "9.4.0rc1", commits, prs.get, in_tag.get, rolled_back
  )


def issue(
    number,
    title="Some bug",
    body="",
    state="closed",
    reason="completed",
    login="someone",
    user_type="User",
):
  return {
      "number": number,
      "title": title,
      "body": body,
      "state": state,
      "state_reason": reason,
      "user": {"login": login, "type": user_type},
  }


class ParsingTest(unittest.TestCase):

  def test_issue_refs_ignores_dash_and_word_prefixes(self):
    text = "See #12, other-repo#34, foo-#56 and https://github.com/%s/issues/78"
    self.assertEqual(rc_notify.issue_refs(text % REPO, REPO), {12, 78})

  def test_closing_refs(self):
    text = "Fixes #10\nresolves bazelbuild/bazel#11\n<!-- Fixes #12 -->"
    self.assertEqual(rc_notify.closing_refs(text, REPO), {10, 11})

  def test_closing_refs_ignores_placeholder(self):
    self.assertEqual(rc_notify.closing_refs("Fixes #1234", REPO), set())

  def test_bare_sha_skips_uuid_parts(self):
    text = (
        "Cherry-picked in abcdef1234 see "
        "https://buildkite.com/x/019b1234-5678-9abc-def0-123456789abc"
    )
    self.assertEqual(rc_notify.BARE_SHA_RE.findall(text), ["abcdef1234"])

  def test_titles_match_allows_truncation(self):
    a = rc_notify.normalize_title("[9.4.0] Stream remote test output for…")
    b = rc_notify.normalize_title(
        "[9.4.0] Stream remote test output for `--test_output=streamed` (#1)"
    )
    self.assertTrue(rc_notify.titles_match(a, b))
    self.assertFalse(rc_notify.titles_match("short", "short title"))

  def test_is_tracker(self):
    self.assertTrue(rc_notify.is_tracker(issue(1, title="[9.4.0] Fix it")))
    self.assertTrue(rc_notify.is_tracker(issue(1, body="Forked from #5")))
    self.assertTrue(
        rc_notify.is_tracker(issue(1, body="### Commit IDs\n\nabc1234"))
    )
    self.assertFalse(rc_notify.is_tracker(issue(1, body="Related to #5")))

  def test_find_originals(self):
    self.assertEqual(
        rc_notify.find_originals(issue(9, body="Forked from #5"), [], REPO),
        ({5}, "forked-from"),
    )
    cp = [{"body": "Cherry-picked in #7"}]
    self.assertEqual(
        rc_notify.find_originals(
            issue(9, body="Regression from #6, see #7, #9"), cp, REPO
        ),
        ({6}, "body-reference"),
    )

  def test_parse_git_log(self):
    out = "aaa\x00Title one\n\nFixes #1\n\x1e\nbbb\x00Title two\n\x1e\n"
    commits = rc_notify.parse_git_log(out)
    self.assertEqual([c["sha"] for c in commits], ["aaa", "bbb"])
    self.assertEqual(commits[0]["title"], "Title one")
    self.assertIn("Fixes #1", commits[0]["message"])


class RollbackTest(unittest.TestCase):

  def test_drops_automated_rollback_and_original(self):
    commits = [
        commit(
            "r1",
            "Automated rollback of commit 1234567abc.\n\n*** Reason for"
            " rollback ***\n\nBroke things\n\n*** Original change description"
            " ***\n\nFix the widget\n\nFixes #42",
        ),
        commit("c2", "Unrelated change (#5)"),
        commit("1234567abcdef", "Fix the widget\n\nFixes #42"),
    ]
    kept, dropped = rc_notify.drop_rollbacks(commits)
    self.assertEqual([c["sha"] for c in kept], ["c2"])
    self.assertEqual(len(dropped), 2)

  def test_drops_cherry_picked_original_by_title(self):
    commits = [
        commit(
            "r1",
            "[9.4.0] Automated rollback of commit ffffffff.\n\n*** Original"
            " change description ***\n\nFix the widget (#40)\n\nFixes #42",
        ),
        commit("c1", "[9.4.0] Fix the widget (#40) (#41)\n\nFixes #42"),
    ]
    kept, _ = rc_notify.drop_rollbacks(commits)
    self.assertEqual(kept, [])

  def test_drops_github_revert(self):
    commits = [
        commit("r1", 'Revert "Add feature X"\n\nThis reverts commit abcdef1.'),
        commit("abcdef12", "Add feature X"),
        commit("c3", "Keep me"),
    ]
    kept, _ = rc_notify.drop_rollbacks(commits)
    self.assertEqual([c["sha"] for c in kept], ["c3"])

  def test_drops_cherry_picked_revert_with_pr_suffix(self):
    # "This reverts commit" points to the master SHA, so only the title
    # identifies the reverted release-branch cherry-pick.
    commits = [
        commit(
            "r1",
            '[9.4.0] Revert "Add feature X (#31000)" (#32456)\n\n'
            "This reverts commit 0123456789abcdef.",
        ),
        commit("c2", "[9.4.0] Add feature X (#31000) (#31500)"),
        commit("c3", "Keep me"),
    ]
    kept, dropped = rc_notify.drop_rollbacks(commits)
    self.assertEqual([c["sha"] for c in kept], ["c3"])
    self.assertEqual([c["sha"] for c in dropped], ["r1", "c2"])


class ExistingCommentTest(unittest.TestCase):

  def test_matches_notification_and_marker(self):
    comments = [
        {"body": "A fix for this issue has been included in [Bazel 9.4.0 RC1]"},
        {"body": "text\n<!-- rc-notify:9.4.0rc2 -->"},
    ]
    self.assertEqual(rc_notify.existing_rc_numbers(comments, "9.4.0"), {1, 2})

  def test_ignores_user_discussion(self):
    comments = [
        {"body": "Will this be in Bazel 9.4.0 RC1?"},
        {"body": "Still broken in Bazel 9.4.0 RC1"},
        {"body": "Included in Bazel 9.3.0 RC1"},
    ]
    self.assertEqual(rc_notify.existing_rc_numbers(comments, "9.4.0"), set())


class DetectBaseTest(unittest.TestCase):

  def test_rc1_uses_newest_earlier_final(self):
    tags = ["9.3.2", "9.3.3", "9.4.0rc1", "8.6.0", "10.0.0rc1"]
    self.assertEqual(rc_notify.detect_base("9.4.0", 1, tags), ("9.3.3", None))

  def test_rc2_uses_previous_rc(self):
    tags = ["9.3.3", "9.4.0rc1", "9.4.0rc2"]
    self.assertEqual(
        rc_notify.detect_base("9.4.0", 2, tags), ("9.4.0rc1", None)
    )

  def test_missing_previous_rc_fails(self):
    base, err = rc_notify.detect_base("9.4.0", 3, ["9.3.3", "9.4.0rc1"])
    self.assertIsNone(base)
    self.assertIn("9.4.0rc2", err)


class RcInclusionTest(unittest.TestCase):

  def test_cherry_pick_sha_in_range(self):
    r = make_range([commit("abcdef1234567", "[9.4.0] Fix (#1)")])
    cp = [{"body": "Cherry-picked in abcdef1234"}]
    status, _ = rc_notify.rc_inclusion(issue(10), cp, r)
    self.assertEqual(status, "in_rc")

  def test_merged_cherry_pick_pr(self):
    r = make_range(
        [commit("abcdef1234567", "x")],
        prs={77: {"merged_at": "t", "merge_commit_sha": "abcdef1234567"}},
    )
    cp = [{"body": "Cherry-picked in #77"}]
    self.assertEqual(rc_notify.rc_inclusion(issue(10), cp, r)[0], "in_rc")

  def test_commit_fixes_tracker(self):
    r = make_range([commit("abc", "Something\n\nFixes #10")])
    self.assertEqual(rc_notify.rc_inclusion(issue(10), [], r)[0], "in_rc")

  def test_title_match(self):
    r = make_range([commit("abc", "[9.4.0] Make the widget faster (#5)")])
    tracker = issue(10, title="[9.4.0] Make the widget faster")
    self.assertEqual(rc_notify.rc_inclusion(tracker, [], r)[0], "in_rc")

  def test_earlier_and_not_in_rc(self):
    cp = [{"body": "Cherry-picked in abcdef1234"}]
    r = make_range([], in_tag={"abcdef1234": True})
    self.assertEqual(rc_notify.rc_inclusion(issue(10), cp, r)[0], "earlier")
    r = make_range([], in_tag={"abcdef1234": False})
    self.assertEqual(rc_notify.rc_inclusion(issue(10), cp, r)[0], "not_in_rc")

  def test_rolled_back_cherry_pick(self):
    cp = [{"body": "Cherry-picked in abcdef1234"}]
    r = make_range(
        [],
        in_tag={"abcdef1234": True},
        rolled_back=[commit("abcdef1234567", "[9.4.0] Fix (#1)")],
    )
    status, detail = rc_notify.rc_inclusion(issue(10), cp, r)
    self.assertEqual(status, "rolled_back")
    self.assertIn("rolled back", detail)

  def test_unknown_sha_does_not_hide_resolved_one(self):
    cp = [{"body": "Cherry-picked in abcdef1234 and deadbeef99"}]
    r = make_range([], in_tag={"abcdef1234": False})
    self.assertEqual(rc_notify.rc_inclusion(issue(10), cp, r)[0], "not_in_rc")

  def test_unconfirmed(self):
    cp = [{"body": "Cherry-picked in #77"}]
    r = make_range([], prs={77: {"merged_at": None}})
    status, detail = rc_notify.rc_inclusion(issue(10), cp, r)
    self.assertIsNone(status)
    self.assertIn("#77 not merged", detail)


class ClassifyTargetTest(unittest.TestCase):

  def classify(self, i, comments=(), exclude=(), review=None):
    return rc_notify.classify_target(
        i, lambda: list(comments), "9.4.0", 1, set(exclude), review
    )

  def test_would_comment(self):
    self.assertEqual(self.classify(issue(5)), rc_notify.WOULD_COMMENT)

  def test_googler_issues_are_not_skipped(self):
    self.assertEqual(
        self.classify(issue(5, login="a-googler")), rc_notify.WOULD_COMMENT
    )

  def test_skips(self):
    self.assertEqual(
        self.classify(issue(5), exclude=[5]), "SKIP: excluded by input"
    )
    self.assertTrue(
        self.classify(issue(5, user_type="Bot")).startswith("SKIP: opened by")
    )
    self.assertEqual(
        self.classify(issue(5, reason="not_planned")),
        "SKIP: target closed as not_planned",
    )

  def test_existing_comment_same_and_earlier_rc(self):
    same = [{"body": "<!-- rc-notify:9.4.0rc1 -->"}]
    self.assertTrue(self.classify(issue(5), same).startswith("SKIP: already"))
    i = issue(5)
    earlier = rc_notify.classify_target(
        i, lambda: same, "9.4.0", 2, set(), None
    )
    self.assertTrue(earlier.startswith("REVIEW: already has 9.4.0 RC1"))

  def test_review_cases(self):
    self.assertTrue(
        self.classify(issue(5, state="open", reason=None)).startswith(
            "REVIEW: target issue is still open"
        )
    )
    self.assertEqual(
        self.classify(issue(5), review="only mentioned in the tracker body"),
        "REVIEW: only mentioned in the tracker body",
    )

  def test_comment_read_error_is_review(self):
    def boom():
      raise RuntimeError("HTTP 422")

    action = rc_notify.classify_target(issue(5), boom, "9.4.0", 1, set())
    self.assertEqual(action, "REVIEW: could not read comments (HTTP 422)")

  def test_target_kind(self):
    self.assertEqual(rc_notify.target_kind({"pull_request": {}}), "PR")
    self.assertEqual(
        rc_notify.target_kind(issue(1, title="[9.4.0] x")), "release tracker"
    )
    self.assertIsNone(rc_notify.target_kind(issue(1)))


class OutputTest(unittest.TestCase):

  def test_md_cell_escapes_backticks_and_pipes(self):
    self.assertEqual(rc_notify.md_cell("a `b` | c"), "a 'b' \\| c")

  def test_md_link(self):
    self.assertEqual(
        rc_notify.md_link("PR #5", REPO),
        "[PR #5](https://github.com/bazelbuild/bazel/pull/5)",
    )
    self.assertEqual(rc_notify.md_link("-", REPO), "-")


class ParseArgsTest(unittest.TestCase):

  def test_sets(self):
    a = rc_notify.parse_args([
        "--version",
        "9.4.0",
        "--rc",
        "1",
        "--milestone",
        "111",
        "--exclude",
        "32048, #1",
        "--only",
        "22070",
    ])
    self.assertEqual(a.exclude_set, {32048, 1})
    self.assertEqual(a.only_set, {22070})

  def test_rejects_bad_version(self):
    with self.assertRaises(SystemExit), contextlib.redirect_stderr(
        io.StringIO()
    ):
      rc_notify.parse_args(
          ["--version", "9.4", "--rc", "1", "--milestone", "1"]
      )


if __name__ == "__main__":
  unittest.main()
