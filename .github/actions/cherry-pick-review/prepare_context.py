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
"""Prepares .gemini/context.json and .gemini/prompt.md for Bazel cherry-pick PR reviews."""

import json
import os
import pathlib
import re
import subprocess
import sys

from review_common import (
    AUTOMATED_DECISION_PREFIX,
    GEMINI_REVIEW_MARKER,
    GUARDRAIL_BANNER_PREFIX,
    LOCKFILE_PATHS,
    PR_NUMBER_RE,
    REPO_RE,
    SHA_RE,
    SHORT_SHA_RE,
    TRUSTED_AUTHOR_ASSOCIATIONS,
    TRUSTED_BOT_LOGINS,
    TRUSTED_REPO_PERMISSIONS,
    append_step_summary,
    is_safe_repo_rel_path,
    sanitize_untrusted_multiline,
    sanitize_untrusted_str,
)

RELEASE_BRANCH_RE = re.compile(r"^release-([A-Za-z0-9._-]+)$")
GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\[bot\])?$")
MAX_DIFF_FILES = 500
MAX_LOCKFILE_DIFF_LINES = 2000
REVIEWER_BOT_LOGINS = TRUSTED_BOT_LOGINS | frozenset(
    {"github-actions[bot]", "gemini-code-assist[bot]"}
)


def is_valid_release_branch(base_ref):
  """Returns the release version string if base_ref is a safe release-* branch name, else None."""
  if not isinstance(base_ref, str):
    return None
  m = RELEASE_BRANCH_RE.fullmatch(base_ref)
  if not m:
    return None
  ver = m.group(1)
  if (
      ".." in ver
      or "@{" in ver
      or ver.startswith(".")
      or ver.endswith(".")
      or ver.endswith(".lock")
  ):
    return None
  return ver


def is_patch_release_version(release_version):
  """Returns True if release_version is a maintenance patch release (X.Y.Z with Z > 0)."""
  if not isinstance(release_version, str):
    return False
  m = re.match(r"^(\d+)\.(\d+)\.(\d+)", release_version)
  return bool(m and int(m.group(3)) > 0)


def gh_api(endpoint, *, paginate=False, optional=False):
  """Calls `gh api` (streaming NDJSON via `--paginate --jq .[]` when `paginate=True`)."""
  cmd = [
      "gh",
      "api",
      *(["--paginate", "--jq", ".[]"] if paginate else []),
      endpoint,
  ]
  res = subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      encoding="utf-8",
      errors="replace",
      check=False,
  )
  if res.returncode != 0:
    if optional:
      return [] if paginate else {}
    raise RuntimeError(
        f"gh api {endpoint} failed (exit {res.returncode}):"
        f" {res.stderr.strip()}"
    )
  if paginate:
    return [
        json.loads(line) for line in res.stdout.splitlines() if line.strip()
    ]
  return json.loads(res.stdout)


def get_repo_permission(repo, login):
  """Returns the user's lowercase repo permission ('admin', 'write', 'read', 'none'), or '' if unavailable."""
  login = str(login or "").strip()
  if not login or not GITHUB_LOGIN_RE.fullmatch(login):
    return ""
  data = gh_api(
      f"repos/{repo}/collaborators/{login}/permission",
      optional=True,
  )
  if not isinstance(data, dict) or not data:
    safe_login = sanitize_untrusted_str(login, max_len=80)
    print(f"Warning: could not fetch repository permission for {safe_login!r}.")
    return ""
  return str(data.get("permission") or "").strip().lower()


def run_git(args, cwd=None, check=False):
  cmd = ["git", "-c", "core.quotePath=false", *args]
  return subprocess.run(
      cmd,
      cwd=cwd,
      capture_output=True,
      text=True,
      encoding="utf-8",
      errors="replace",
      check=check,
  )


def run_git_bytes(args, cwd=None, check=False):
  return subprocess.run(
      ["git", "-c", "core.quotePath=false", *args],
      cwd=cwd,
      capture_output=True,
      check=check,
  )


def iter_diff_tree_records(from_sha, to_sha, *, detect_renames=False):
  """Parses `git diff-tree -r -z` records between two tree-ish SHAs.

  Returns a list of `(path, prev_path, old_mode, new_mode, old_sha, new_sha,
  status_letter)` tuples, or None if `diff-tree` fails.
  """
  if not (isinstance(from_sha, str) and SHA_RE.fullmatch(from_sha)):
    return None
  if not (isinstance(to_sha, str) and SHA_RE.fullmatch(to_sha)):
    return None
  flag = "-M" if detect_renames else "--no-renames"
  res = run_git(["diff-tree", "-r", flag, "-z", from_sha, to_sha])
  if res.returncode != 0:
    return None
  tokens = res.stdout.split("\0")
  records = []
  idx = 0
  while idx + 1 < len(tokens):
    meta = tokens[idx]
    if not meta.startswith(":"):
      idx += 1
      continue
    parts = meta[1:].split()
    if len(parts) < 5:
      idx += 2
      continue
    st_letter = parts[4][0]
    if st_letter in ("R", "C") and idx + 2 < len(tokens):
      prev_path, path = tokens[idx + 1], tokens[idx + 2]
      idx += 3
    else:
      prev_path, path = "", tokens[idx + 1]
      idx += 2
    if path:
      records.append(
          (path, prev_path, parts[0], parts[1], parts[2], parts[3], st_letter)
      )
  return records


def get_diff_tree_entries(from_sha, to_sha):
  """Returns `{path: (old_mode, new_mode, old_sha, new_sha, status_letter)}` with `--no-renames`."""
  records = iter_diff_tree_records(from_sha, to_sha, detect_renames=False)
  if records is None:
    return None
  return {
      path: (om, nm, os_, ns, st) for path, _, om, nm, os_, ns, st in records
  }


def get_numstat_map(base_sha, head_sha):
  """Returns `{path: (additions, deletions)}` from `git diff --numstat -M -z`."""
  res = run_git(["diff", "--numstat", "-M", "-z", base_sha, head_sha])
  if res.returncode != 0 or not res.stdout:
    return {}
  tokens = res.stdout.split("\0")
  stats = {}
  idx = 0
  while idx < len(tokens) and tokens[idx]:
    parts = tokens[idx].split("\t", 2)
    if len(parts) != 3:
      idx += 1
      continue
    adds = int(parts[0]) if parts[0].isdigit() else 0
    dels = int(parts[1]) if parts[1].isdigit() else 0
    if parts[2] == "" and idx + 2 < len(tokens):
      path = tokens[idx + 2]
      idx += 3
    else:
      path = parts[2]
      idx += 1
    if path:
      stats[path] = (adds, dels)
  return stats


def detect_mainline_ref():
  """Finds the local git ref representing master/mainline (never falling back to HEAD)."""
  for candidate in ("origin/master", "master", "origin/main", "main"):
    if (
        run_git(["rev-parse", "--verify", f"{candidate}^{{commit}}"]).returncode
        == 0
    ):
      return candidate
  raise RuntimeError(
      "Could not resolve mainline ref (origin/master or master) in local git"
      " repository"
  )


def resolve_commit_sha(sha_prefix):
  if not isinstance(sha_prefix, str) or not SHORT_SHA_RE.fullmatch(
      sha_prefix.strip()
  ):
    return None
  res = run_git(["rev-parse", "--verify", f"{sha_prefix.strip()}^{{commit}}"])
  full = res.stdout.strip() if res.returncode == 0 else ""
  return full if SHA_RE.fullmatch(full) else None


def list_git_commits(base_sha, head_sha):
  """Returns `[{"sha": ..., "author": ..., "message": ...}]` for commits in `base_sha..head_sha`."""
  res = run_git([
      "log",
      "--reverse",
      "--format=%H%x00%an%x00%B%x1e",
      f"{base_sha}..{head_sha}",
  ])
  if res.returncode != 0 or not res.stdout:
    return []
  commits = []
  for rec in res.stdout.split("\x1e"):
    parts = rec.lstrip("\n").split("\0", 2)
    if len(parts) == 3 and SHA_RE.fullmatch(parts[0].strip()):
      commits.append({
          "sha": parts[0].strip(),
          "author": parts[1].strip(),
          "message": parts[2].strip(),
      })
  return commits


def stage_pr_diff(
    base_sha, head_sha, stage_dir=pathlib.Path("gemini-artifacts/pr")
):
  """Stages the PR unified diff and returns `(diff_path, changed_files, files_truncated, has_lockfile_changes, non_lockfile_line_changes)`."""
  stage_dir.mkdir(parents=True, exist_ok=True)
  diff_path = stage_dir / "diff.patch"

  records = (
      iter_diff_tree_records(base_sha, head_sha, detect_renames=True) or []
  )
  numstat = get_numstat_map(base_sha, head_sha)
  status_map = {"A": "added", "D": "removed", "R": "renamed"}

  files_truncated = len(records) > MAX_DIFF_FILES
  has_lockfile_changes = False
  non_lockfile_line_changes = 0
  changed_files_info = []
  diff_pathspecs = []
  omitted_notes = []

  for idx, (raw_fn, raw_prev, _, _, _, _, st_letter) in enumerate(records):
    status = status_map.get(st_letter, "modified")
    is_safe = is_safe_repo_rel_path(raw_fn) and (
        not raw_prev or is_safe_repo_rel_path(raw_prev)
    )
    record_path = (
        raw_fn
        if is_safe_repo_rel_path(raw_fn)
        else sanitize_untrusted_str(raw_fn, max_len=200)
    )
    adds, dels = numstat.get(raw_fn, (0, 0)) if is_safe else (0, 0)

    if is_safe:
      if raw_fn in LOCKFILE_PATHS:
        has_lockfile_changes = True
      else:
        non_lockfile_line_changes += adds + dels

    if idx >= MAX_DIFF_FILES:
      continue

    entry = {
        "path": record_path,
        "status": status,
        "additions": adds,
        "deletions": dels,
    }
    if not is_safe:
      entry["unsafe_path"] = True
      omitted_notes.append(
          f"# Unsafe path omitted from diff.patch: {record_path}"
      )
    elif raw_fn in LOCKFILE_PATHS and (adds + dels) > MAX_LOCKFILE_DIFF_LINES:
      omitted_notes.append(
          f"# Large lockfile diff omitted from diff.patch: {raw_fn}"
          f" (+{adds}/-{dels})"
      )
    else:
      diff_pathspecs.append(raw_fn)
      if raw_prev and raw_prev != raw_fn:
        diff_pathspecs.append(raw_prev)
    changed_files_info.append(entry)

  if files_truncated:
    omitted_notes.append(
        f"# PR touches {len(records)} files; diff.patch and changed_files"
        f" truncated to first {MAX_DIFF_FILES} files"
    )

  diff_body = ""
  if diff_pathspecs:
    unique_specs = list(dict.fromkeys(diff_pathspecs))
    diff_body = run_git([
        "--literal-pathspecs",
        "diff",
        "-M",
        base_sha,
        head_sha,
        "--",
        *unique_specs,
    ]).stdout
  if omitted_notes:
    diff_body = (
        (diff_body.rstrip("\n") + "\n\n" if diff_body else "")
        + "\n".join(omitted_notes)
        + "\n"
    )
  diff_path.write_text(diff_body, encoding="utf-8")

  return (
      str(diff_path.resolve()),
      changed_files_info,
      files_truncated,
      has_lockfile_changes,
      non_lockfile_line_changes,
  )


def is_authentic_gemini_review(review_obj, pr_author=""):
  """Returns True if `review_obj` is a genuine automated Gemini review rather than a quote or spoof."""
  if not isinstance(review_obj, dict):
    return False
  state = str(review_obj.get("state") or "").upper()
  if state not in ("APPROVED", "CHANGES_REQUESTED", "COMMENTED"):
    return False
  body = str(review_obj.get("body") or "").lstrip()
  if not body.startswith((
      f"## 📋 {GEMINI_REVIEW_MARKER}",
      f"## {GEMINI_REVIEW_MARKER}",
      GUARDRAIL_BANNER_PREFIX,
      AUTOMATED_DECISION_PREFIX,
  )):
    return False

  user_info = review_obj.get("user")
  login = (
      str((user_info or {}).get("login") or "").strip().lower()
      if isinstance(user_info, dict)
      else ""
  )
  if not login:
    return False
  if login in REVIEWER_BOT_LOGINS:
    return True
  if pr_author and login == pr_author.strip().lower() and state == "COMMENTED":
    return False
  return (
      str(review_obj.get("author_association") or "").strip().upper()
      in TRUSTED_AUTHOR_ASSOCIATIONS
  )


def has_active_gemini_approval(pr_reviews, pr_author=""):
  """Returns True if an authentic Gemini approval has not been superseded by CHANGES_REQUESTED."""
  active = False
  for r in pr_reviews:
    if not is_authentic_gemini_review(r, pr_author=pr_author):
      continue
    st = str(r.get("state") or "").strip().upper()
    if st in ("APPROVED", "CHANGES_REQUESTED"):
      active = st == "APPROVED"
  return active


def _git_patch_id(from_sha, to_sha):
  diff_res = run_git_bytes(["diff", "--binary", from_sha, to_sha])
  if diff_res.returncode != 0:
    return None
  if not diff_res.stdout:
    return "empty"
  pid_res = subprocess.run(
      ["git", "patch-id", "--stable"],
      input=diff_res.stdout,
      capture_output=True,
      check=False,
  )
  return (
      pid_res.stdout.decode("utf-8", errors="replace").split()[0]
      if pid_res.returncode == 0 and pid_res.stdout
      else None
  )


def _compute_since_last_review_delta(
    prev_head_sha, base_ref, base_sha, head_sha, stage_dir
):
  """Computes `(pr_patch_unchanged, since_last_review_diff_path)` via `git merge-tree`, `diff`, and `range-diff`."""
  if not SHA_RE.fullmatch(prev_head_sha):
    return None, None
  stage_dir.mkdir(parents=True, exist_ok=True)
  since_path = stage_dir / "since_last_review.diff"
  if prev_head_sha == head_sha:
    since_path.write_text(
        f"No changes since last review: commit {head_sha} was already"
        " reviewed.\n",
        encoding="utf-8",
    )
    return True, str(since_path.resolve())

  if not resolve_commit_sha(prev_head_sha):
    run_git(
        ["fetch", "--filter=blob:none", "--no-tags", "origin", prev_head_sha]
    )
  if not (
      resolve_commit_sha(prev_head_sha)
      and SHA_RE.fullmatch(base_sha)
      and resolve_commit_sha(head_sha)
  ):
    return None, None

  base_branch_ref = f"origin/{base_ref}"
  if (
      run_git(
          ["rev-parse", "--verify", f"{base_branch_ref}^{{commit}}"]
      ).returncode
      != 0
  ):
    base_branch_ref = base_sha
  mb_res = run_git(["merge-base", base_branch_ref, prev_head_sha])
  prev_base_sha = mb_res.stdout.strip() if mb_res.returncode == 0 else base_sha
  if not SHA_RE.fullmatch(prev_base_sha):
    return None, None

  if prev_base_sha == base_sha:
    baseline_tree = prev_head_sha
  else:
    mt = run_git([
        "merge-tree",
        "--write-tree",
        f"--merge-base={prev_base_sha}",
        base_sha,
        prev_head_sha,
    ])
    cand = mt.stdout.splitlines()[0].strip() if mt.stdout else ""
    baseline_tree = (
        cand if (mt.returncode == 0 and SHA_RE.fullmatch(cand)) else None
    )

  if baseline_tree is not None:
    tree_delta = get_diff_tree_entries(baseline_tree, head_sha) or {}
    if not tree_delta:
      since_path.write_text(
          "No effective PR patch changes between last reviewed commit"
          f" {prev_head_sha} and current head {head_sha} (pure rebase or"
          " identical diff).\n",
          encoding="utf-8",
      )
      return True, str(since_path.resolve())
    diff_out = run_git(["diff", "-M", baseline_tree, head_sha]).stdout
    since_path.write_text(
        diff_out
        or f"Binary or metadata changes in: {', '.join(sorted(tree_delta))}\n",
        encoding="utf-8",
    )
    return False, str(since_path.resolve())

  old_pid = _git_patch_id(prev_base_sha, prev_head_sha)
  new_pid = _git_patch_id(base_sha, head_sha)
  unchanged = bool(old_pid and old_pid == new_pid)
  range_diff = run_git([
      "range-diff",
      f"{prev_base_sha}..{prev_head_sha}",
      f"{base_sha}..{head_sha}",
  ]).stdout
  since_path.write_text(
      range_diff or "Rebased across conflicting upstream changes.\n",
      encoding="utf-8",
  )
  return unchanged, str(since_path.resolve())


def analyze_prior_review_delta(
    pr_reviews,
    pr_inline_comments,
    base_ref,
    base_sha,
    head_sha,
    pr_author="",
    stage_dir=pathlib.Path("gemini-artifacts/pr"),
):
  """Summarizes prior Gemini reviews/inline comments and computes delta since the last reviewed commit."""
  gemini_reviews = [
      {
          "id": r.get("id"),
          "state": sanitize_untrusted_str(
              str(r.get("state") or "").upper(), max_len=40
          ),
          "commit_id": sanitize_untrusted_str(
              r.get("commit_id") or "", max_len=40
          ),
          "submitted_at": sanitize_untrusted_str(
              r.get("submitted_at") or "", max_len=40
          ),
          "body": sanitize_untrusted_multiline(
              r.get("body") or "", max_len=2000
          ),
      }
      for r in pr_reviews
      if is_authentic_gemini_review(r, pr_author=pr_author)
  ]

  serialized_inline_comments = []
  for c in pr_inline_comments[-30:]:
    if not isinstance(c, dict):
      continue
    raw_c_path = str(c.get("path") or "")
    serialized_inline_comments.append({
        "id": c.get("id"),
        "author": sanitize_untrusted_str(
            (c.get("user") or {}).get("login") or "", max_len=80
        ),
        "path": (
            raw_c_path
            if is_safe_repo_rel_path(raw_c_path)
            else sanitize_untrusted_str(raw_c_path, 200)
        ),
        "line": c.get("line") or c.get("original_line"),
        "in_reply_to_id": c.get("in_reply_to_id"),
        "created_at": sanitize_untrusted_str(
            c.get("created_at") or "", max_len=40
        ),
        "body": sanitize_untrusted_multiline(c.get("body") or "", max_len=1000),
    })

  last_review = gemini_reviews[-1] if gemini_reviews else None
  pr_patch_unchanged, since_path = (
      _compute_since_last_review_delta(
          str(last_review.get("commit_id") or "").strip(),
          base_ref,
          base_sha,
          head_sha,
          stage_dir,
      )
      if last_review is not None
      else (None, None)
  )
  return (
      bool(gemini_reviews),
      last_review,
      pr_patch_unchanged,
      since_path,
      serialized_inline_comments,
  )


def resolve_git_readonly_bin():
  raw = os.environ.get("GIT_READONLY_BIN", "").strip()
  if raw:
    return os.path.realpath(raw)
  return os.path.realpath(
      str(pathlib.Path(__file__).resolve().parent / "git_readonly.py")
  )


def render_review_prompt(
    context_json_str,
    git_readonly_bin="",
    template_path=pathlib.Path(
        ".github/actions/cherry-pick-review/prompt_template.md"
    ),
    out_path=pathlib.Path(".gemini/prompt.md"),
):
  """Renders .gemini/prompt.md by expanding context.json and git_readonly_bin into prompt_template.md."""
  if not template_path.is_file():
    fallback_tpl = (
        pathlib.Path(__file__).resolve().parent / "prompt_template.md"
    )
    if fallback_tpl.is_file():
      template_path = fallback_tpl
  if not template_path.is_file():
    return False
  git_bin = git_readonly_bin or resolve_git_readonly_bin()
  rendered = (
      template_path.read_text(encoding="utf-8")
      .replace("@{.gemini/context.json}", context_json_str.strip())
      .replace("@{GIT_READONLY_BIN}", git_bin)
  )
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(rendered, encoding="utf-8")
  return True


def main():
  repo = os.environ["REPOSITORY"].strip()
  event_name = os.environ["EVENT_NAME"].strip()
  event_action = os.environ.get("EVENT_ACTION", "").strip()
  event_sender = os.environ.get("EVENT_SENDER", "").strip()
  comment_author_assoc = (
      os.environ.get("COMMENT_AUTHOR_ASSOCIATION", "").strip().upper()
  )
  pr_number = str(os.environ["PR_NUMBER"]).strip()
  comment_body = os.environ.get("COMMENT_BODY", "").strip()
  input_context = os.environ.get("INPUT_CONTEXT", "").strip()
  github_output = os.environ.get("GITHUB_OUTPUT", "/dev/null")

  if not REPO_RE.fullmatch(repo):
    raise ValueError(f"Invalid repository identifier: {repo!r}")
  if not PR_NUMBER_RE.fullmatch(pr_number):
    raise ValueError(f"Invalid pull request number: {pr_number!r}")

  def skip_run(log_msg, summary_msg):
    print(log_msg)
    append_step_summary([f"- **Outcome:** ⏭️ {summary_msg}"])
    with open(github_output, "a", encoding="utf-8") as out:
      out.write("should_run=false\n")
    return 0

  if event_name == "issue_comment":
    sender_perm = (
        ""
        if comment_author_assoc in TRUSTED_AUTHOR_ASSOCIATIONS
        else get_repo_permission(repo, event_sender)
    )
    if (
        comment_author_assoc not in TRUSTED_AUTHOR_ASSOCIATIONS
        and sender_perm not in TRUSTED_REPO_PERMISSIONS
    ):
      safe_sender = sanitize_untrusted_str(event_sender, max_len=80)
      return skip_run(
          f"Skipping PR #{pr_number}: commenter {safe_sender!r} is not"
          f" authorized (association={comment_author_assoc!r},"
          f" permission={sender_perm!r}).",
          f"Skipped PR #{pr_number} (commenter `{safe_sender}` is not"
          " authorized to trigger `/review`)",
      )

  pr_info = gh_api(f"repos/{repo}/pulls/{pr_number}")
  pr_state = pr_info.get("state")
  is_draft = bool(pr_info.get("draft"))
  base_ref = str((pr_info.get("base") or {}).get("ref") or "").strip()
  base_sha = str((pr_info.get("base") or {}).get("sha") or "").strip()
  head_sha = str((pr_info.get("head") or {}).get("sha") or "").strip()

  is_manual = event_name in ("workflow_dispatch", "issue_comment") or (
      event_name == "pull_request_target" and event_action == "labeled"
  )
  trigger_type = "manual" if is_manual else "automatic"

  release_version = is_valid_release_branch(base_ref)
  if not release_version:
    safe_base_ref = sanitize_untrusted_str(base_ref, max_len=80)
    return skip_run(
        f"Skipping PR #{pr_number}: base branch {safe_base_ref!r} is not a"
        " valid release-* branch.",
        f"Skipped PR #{pr_number} (base branch `{safe_base_ref}` is not a"
        " `release-*` branch)",
    )
  if pr_state != "open" or (is_draft and not is_manual):
    return skip_run(
        f"Skipping PR #{pr_number} (state={pr_state}, draft={is_draft},"
        f" trigger={trigger_type})",
        f"Skipped PR #{pr_number} (`state={pr_state}`, `draft={is_draft}`,"
        f" `trigger={trigger_type}`)",
    )

  raw_pr_author = str((pr_info.get("user") or {}).get("login") or "")
  pr_author_assoc = sanitize_untrusted_str(
      pr_info.get("author_association") or "", max_len=40
  ).upper()
  is_trusted_pr_author = (
      raw_pr_author.strip().lower() in TRUSTED_BOT_LOGINS
      or pr_author_assoc in TRUSTED_AUTHOR_ASSOCIATIONS
  )
  pr_author_perm = (
      "" if is_trusted_pr_author else get_repo_permission(repo, raw_pr_author)
  )
  if (
      not is_manual
      and not is_trusted_pr_author
      and pr_author_assoc != "CONTRIBUTOR"
      and pr_author_perm not in TRUSTED_REPO_PERMISSIONS
  ):
    safe_author = sanitize_untrusted_str(raw_pr_author, max_len=80)
    return skip_run(
        f"Skipping PR #{pr_number}: author {safe_author!r} is not eligible for"
        f" automatic review (association={pr_author_assoc!r},"
        f" permission={pr_author_perm!r}).",
        f"Skipped PR #{pr_number} (author `{safe_author}` is not eligible for"
        " automatic review; add `gemini-review` or comment"
        " `@gemini-cli /review`)",
    )

  if not SHA_RE.fullmatch(head_sha):
    raise ValueError(f"Invalid head SHA from GitHub PR API: {head_sha!r}")
  if not SHA_RE.fullmatch(base_sha):
    raise ValueError(f"Invalid base SHA from GitHub PR API: {base_sha!r}")

  raw_context = (
      input_context
      or re.sub(r"^@gemini-cli\s+/review\b\s*", "", comment_body).strip()
  )
  additional_context = sanitize_untrusted_str(raw_context, max_len=500)

  raw_pr_body = str(pr_info.get("body") or "")
  pr_comments = gh_api(
      f"repos/{repo}/issues/{pr_number}/comments?per_page=100",
      paginate=True,
      optional=True,
  )
  pr_reviews = gh_api(
      f"repos/{repo}/pulls/{pr_number}/reviews?per_page=100",
      paginate=True,
      optional=True,
  )
  pr_inline_comments = gh_api(
      f"repos/{repo}/pulls/{pr_number}/comments?per_page=100",
      paginate=True,
      optional=True,
  )

  if run_git(["remote", "get-url", "origin"]).returncode == 0:
    master_fetch = run_git([
        "fetch",
        "--filter=blob:none",
        "--no-tags",
        "origin",
        "+refs/heads/master:refs/remotes/origin/master",
    ])
    if master_fetch.returncode != 0:
      run_git(
          [
              "fetch",
              "--filter=blob:none",
              "--no-tags",
              "origin",
              "+refs/heads/main:refs/remotes/origin/main",
          ],
          check=True,
      )
    run_git(
        [
            "fetch",
            "--filter=blob:none",
            "--no-tags",
            "origin",
            f"+refs/heads/{base_ref}:refs/remotes/origin/{base_ref}",
        ],
        check=True,
    )
    run_git(
        [
            "fetch",
            "--filter=blob:none",
            "--no-tags",
            "origin",
            f"refs/pull/{pr_number}/head",
        ],
        check=True,
    )

  mainline_ref = detect_mainline_ref()
  if not resolve_commit_sha(head_sha):
    raise RuntimeError(
        f"Could not resolve PR head commit {head_sha} in local git repository"
    )
  mb_res = run_git(["merge-base", base_sha, head_sha])
  effective_base_sha = (
      mb_res.stdout.strip()
      if mb_res.returncode == 0 and SHA_RE.fullmatch(mb_res.stdout.strip())
      else base_sha
  )
  pr_commits = list_git_commits(effective_base_sha, head_sha)

  (
      pr_diff_path,
      changed_files_info,
      files_truncated,
      has_lockfile_changes,
      non_lockfile_line_changes,
  ) = stage_pr_diff(
      base_sha=effective_base_sha,
      head_sha=head_sha,
  )
  (
      has_existing_gemini_review,
      last_gemini_review,
      pr_patch_unchanged_since_last_review,
      since_last_review_diff_path,
      existing_inline_comments,
  ) = analyze_prior_review_delta(
      pr_reviews=pr_reviews,
      pr_inline_comments=pr_inline_comments,
      base_ref=base_ref,
      base_sha=effective_base_sha,
      head_sha=head_sha,
      pr_author=raw_pr_author,
  )

  serialized_pr_commits = [
      {
          "sha": c["sha"][:40],
          "author": sanitize_untrusted_str(c.get("author") or "", max_len=80),
          "message": sanitize_untrusted_multiline(
              c.get("message") or "", max_len=1000
          ),
      }
      for c in pr_commits[:20]
  ]
  serialized_pr_comments = [
      {
          "author": sanitize_untrusted_str(
              (c.get("user") or {}).get("login") or "", max_len=80
          ),
          "created_at": sanitize_untrusted_str(
              c.get("created_at") or "", max_len=40
          ),
          "body": sanitize_untrusted_multiline(
              c.get("body") or "", max_len=1000
          ),
      }
      for c in pr_comments[-10:]
  ]

  git_readonly_bin = resolve_git_readonly_bin()
  context_data = {
      "repository": repo,
      "workspace_root": str(pathlib.Path.cwd().resolve()),
      "git_readonly_bin": git_readonly_bin,
      "mainline_ref": mainline_ref,
      "pull_request_number": int(pr_number),
      "base_ref": base_ref,
      "release_version": release_version,
      "is_patch_release": is_patch_release_version(release_version),
      "base_sha": effective_base_sha,
      "head_sha": head_sha,
      "pr_title": sanitize_untrusted_str(
          pr_info.get("title") or "", max_len=250
      ),
      "pr_body": sanitize_untrusted_multiline(raw_pr_body, max_len=3000),
      "pr_author": sanitize_untrusted_str(raw_pr_author, max_len=80),
      "pr_author_association": pr_author_assoc,
      "pr_author_repo_permission": pr_author_perm,
      "trigger_type": trigger_type,
      "additional_context": additional_context,
      "files_truncated": files_truncated,
      "has_lockfile_changes": has_lockfile_changes,
      "non_lockfile_line_changes": non_lockfile_line_changes,
      "has_existing_gemini_review": has_existing_gemini_review,
      "has_prior_active_approval": has_active_gemini_approval(
          pr_reviews, pr_author=raw_pr_author
      ),
      "last_gemini_review": last_gemini_review,
      "pr_patch_unchanged_since_last_review": (
          pr_patch_unchanged_since_last_review
      ),
      "since_last_review_diff_path": since_last_review_diff_path,
      "existing_inline_comments": existing_inline_comments,
      "pr_commits": serialized_pr_commits,
      "pr_comments": serialized_pr_comments,
      "pr_diff_path": pr_diff_path,
      "changed_files": changed_files_info,
  }

  os.makedirs(".gemini", exist_ok=True)
  context_json_str = json.dumps(context_data, indent=2)
  pathlib.Path(".gemini/context.json").write_text(
      context_json_str, encoding="utf-8"
  )
  if not render_review_prompt(
      context_json_str, git_readonly_bin=git_readonly_bin
  ):
    raise FileNotFoundError(
        "Could not locate prompt_template.md to render .gemini/prompt.md"
    )

  print("Generated .gemini/context.json:")
  print(context_json_str)
  with open(github_output, "a", encoding="utf-8") as out:
    out.write(f"should_run=true\npr_number={pr_number}\n")
  return 0


if __name__ == "__main__":
  sys.exit(main())
