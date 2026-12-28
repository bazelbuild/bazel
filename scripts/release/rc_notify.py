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

r"""Find (and optionally post) the "test the RC" comment on Bazel issues.

Run it from a clone of the repository that has the release tags (the workflow
checks out the full history with `--filter=blob:none`).

DEFAULT IS READ-ONLY: without --post this script only reads (git and GitHub
GET requests). With --post it creates ONE comment on each "WOULD COMMENT"
target issue (POST /repos/{repo}/issues/{n}/comments). It never edits, closes,
labels or deletes.

Targets are collected from two sources and then merged:

  A. The release blockers milestone (open and closed-as-completed issues)
     - Release trackers ("[X.Y.Z] ...", "Forked from #N" or "### Commit IDs"):
       the fix is confirmed to be in the RC by, in order:
         1. SHAs / merged PRs in "Cherry-picked in ..." comments,
         2. an RC commit that says "Fixes #<tracker>",
         3. an RC commit whose title matches the tracker title
            (catches cherry-picks that were re-done in a replacement PR).
       The tracker is then followed to the original issue/PR ("Forked from
       #N"): an original issue is a target, an original PR gives the issues it
       closes. Issues only mentioned elsewhere in the tracker body are REVIEW.
       Open trackers whose fix is already in the RC are reported as
       "CLOSE TRACKER" so they can be closed by hand.
     - Other issues added directly to the milestone are targets themselves.

  B. Commits in the RC range <base>..<version>rc<N>, read with `git log`
     (base = previous RC for RC2+, previous final release for RC1; override
     with --base). Rolled-back commits and the rollbacks are ignored.
     - Issues closed by the commit message itself ("Fixes #N"),
     - Issues closed by the PRs in the commit title ("(#NNNN)").

Each target is then checked:
  - PRs, release trackers, placeholder numbers -> skipped
  - issues listed in --exclude, issues opened by bots -> skipped
  - issues closed as not_planned / duplicate -> skipped
  - issues that already have the comment for this RC -> skipped
  - issues with the comment for an earlier RC of this version -> REVIEW
  - still open, only mentioned in a tracker body, or unreadable -> REVIEW
  - everything else -> WOULD COMMENT (posted only with --post; --only limits
    which issues)

Token (GH_TOKEN): the preview works with the workflow's read-only
GITHUB_TOKEN; --post needs a token that can write issue comments.

Usage (from a clone of the repository):
  python3 rc_notify.py --version 9.4.0 --rc 1 --milestone 111 --base 9.3.3
  python3 rc_notify.py --version 9.4.0 --rc 1 --milestone 111 --base 9.3.3 \
      --exclude 32048 --only 22070 --post
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

GH_BIN = "gh"
GIT_BIN = "git"
PER_PAGE = 100
# Pause between comments to avoid GitHub's secondary rate limits.
POST_DELAY_SECONDS = 3
# Safety stop so a non-paginated endpoint can never loop forever.
MAX_PAGES = 50

CHERRY_PICK_RE = re.compile(r"cherry[\s-]?picked\s+in", re.IGNORECASE)
FORKED_FROM_RE = re.compile(r"forked\s+from\s+#(\d+)", re.IGNORECASE)
COMMIT_IDS_RE = re.compile(r"^#+\s*commit\s+ids", re.IGNORECASE | re.MULTILINE)
CLOSING_KW = r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)"
PLACEHOLDER_ISSUES = {1234}  # PR-template example number, never a real target
COMMIT_URL_RE = re.compile(r"/commit/([0-9a-f]{7,40})\b")
# Hex words next to "-" are parts of UUIDs (e.g. Buildkite job IDs), not SHAs.
BARE_SHA_RE = re.compile(r"(?<![\w/#-])([0-9a-f]{7,40})(?![\w-])")
TITLE_PR_RE = re.compile(r"\(#(\d+)\)")
TRACKER_TITLE_RE = re.compile(r"^\s*\[\d+\.\d+\.\d+\]")
FINAL_TAG_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
RELEASE_PREFIX = r"(?:\[\d+\.\d+\.\d+\]\s*)?"
ROLLBACK_RE = re.compile(
    rf"^{RELEASE_PREFIX}Automated rollback of commit ([0-9a-fA-F]{{7,40}})",
    re.MULTILINE,
)
REVERTS_RE = re.compile(
    r"^This reverts commit ([0-9a-fA-F]{7,40})", re.MULTILINE
)
# Squash-merged revert PRs end with "(#N)" suffixes after the closing quote.
REVERT_TITLE_RE = re.compile(
    rf'^{RELEASE_PREFIX}Revert "(.+)"(?:\s*\(#\d+\))*\s*$'
)
ORIGINAL_DESC_RE = re.compile(
    r"\*\*\*\s*Original change description\s*\*\*\*\s*\n+\s*(\S.*)"
)

COMMENT_TEMPLATE = (
    "A fix for this issue has been included in [Bazel {version}"
    " RC{rc}](https://github.com/{repo}/releases/tag/{version}rc{rc}). Please"
    " test out the release candidate and report any issues as soon as"
    " possible.\nIf you're using Bazelisk, you can point to the latest RC by"
    " setting `USE_BAZEL_VERSION={version}rc{rc}`. Thanks!"
)
# Hidden marker added to posted comments so re-runs never post twice.
MARKER_TEMPLATE = "<!-- rc-notify:{version}rc{rc} -->"

WOULD_COMMENT = "WOULD COMMENT"


# --------------------------------------------------------------------------- #
# GitHub access
# --------------------------------------------------------------------------- #
def gh_get(path):
  """Runs a read-only `gh api` GET request and returns the parsed JSON."""
  cmd = [GH_BIN, "api", "--method", "GET", path]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
  if proc.returncode != 0:
    raise RuntimeError(
        f"GitHub request failed for {path}: {proc.stderr.strip()}"
    )
  return json.loads(proc.stdout or "null")


def gh_get_all(path):
  """GETs every page of a list endpoint."""
  sep = "&" if "?" in path else "?"
  items, page = [], 1
  while True:
    batch = gh_get(f"{path}{sep}per_page={PER_PAGE}&page={page}")
    if not batch:
      break
    items.extend(batch)
    if len(batch) < PER_PAGE or page >= MAX_PAGES:
      break
    page += 1
  return items


def gh_post_comment(repo, number, body):
  """Creates one issue comment. Only called with --post.

  Args:
    repo: Repository as owner/name.
    number: Issue number to comment on.
    body: Comment text.

  Returns:
    The URL of the new comment.

  Raises:
    RuntimeError: If the GitHub request fails.
  """
  cmd = [
      GH_BIN,
      "api",
      "--method",
      "POST",
      f"repos/{repo}/issues/{number}/comments",
      "-f",
      f"body={body}",
  ]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
  if proc.returncode != 0:
    raise RuntimeError(proc.stderr.strip() or "unknown error")
  return (json.loads(proc.stdout or "{}") or {}).get("html_url", "")


# --------------------------------------------------------------------------- #
# Local git access
# --------------------------------------------------------------------------- #
def git(*args):
  """Runs git and returns the completed process (never raises on failure)."""
  return subprocess.run(
      [GIT_BIN, *args], capture_output=True, text=True, check=False
  )


def ensure_tag(tag):
  """Returns True if the tag exists locally, fetching it from origin if not."""
  if git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode:
    git("fetch", "--quiet", "origin", "tag", tag)
  ref = f"refs/tags/{tag}^{{commit}}"
  return git("rev-parse", "--verify", "--quiet", ref).returncode == 0


def local_tags():
  """Returns the names of all local tags."""
  proc = git("tag", "--list")
  return proc.stdout.split() if proc.returncode == 0 else []


def parse_git_log(output):
  """Parses `git log --format=%H%x00%B%x1e` output into commit dicts."""
  commits = []
  for record in output.split("\x1e"):
    record = record.strip("\n")
    if "\x00" not in record:
      continue
    sha, msg = record.split("\x00", 1)
    msg = msg.strip()
    commits.append({
        "sha": sha.strip(),
        "title": msg.split("\n", 1)[0],
        "message": msg,
    })
  return commits


def load_rc_commits(base_tag, rc_tag):
  """Returns the commits in base_tag..rc_tag, newest first."""
  proc = git("log", "--format=%H%x00%B%x1e", f"{base_tag}..{rc_tag}")
  if proc.returncode != 0:
    raise RuntimeError(f"git log failed: {proc.stderr.strip()}")
  return parse_git_log(proc.stdout)


def commit_in_tag(sha, tag):
  """True/False if sha is/isn't an ancestor of tag; None if sha is unknown."""
  resolved = git("rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}")
  if resolved.returncode != 0:
    return None
  full = resolved.stdout.strip()
  res = git("merge-base", "--is-ancestor", full, tag).returncode
  if res == 0:
    return True
  if res == 1:
    return False
  return None


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def issue_refs(text, repo):
  """Returns issue/PR numbers referenced in text (#123 or full URLs)."""
  text = text or ""
  nums = set(int(n) for n in re.findall(r"(?<![\w/-])#(\d+)\b", text))
  url_re = rf"https://github\.com/{re.escape(repo)}/(?:issues|pull)/(\d+)"
  nums |= set(int(n) for n in re.findall(url_re, text))
  return nums


def closing_refs(text, repo):
  """Returns issue numbers that a PR body or commit message closes."""
  text = re.sub(r"<!--.*?-->", "", text or "", flags=re.DOTALL)
  short = rf"\b{CLOSING_KW}:?\s+#(\d+)"
  cross = rf"\b{CLOSING_KW}:?\s+{re.escape(repo)}#(\d+)"
  full = (
      rf"\b{CLOSING_KW}:?\s+https://github\.com/{re.escape(repo)}/issues/(\d+)"
  )
  nums = set()
  for pattern in (short, cross, full):
    nums |= set(int(n) for n in re.findall(pattern, text, re.IGNORECASE))
  return nums - PLACEHOLDER_ISSUES


def normalize_title(title):
  """Normalizes a tracker or commit title for fuzzy matching."""
  t = title or ""
  t = re.sub(r"^\s*\[\d+\.\d+\.\d+\]\s*", "", t)
  t = re.sub(r"\s*\((?:#\d+|https?://[^)]*)\)", "", t)
  t = re.sub(r"https?://\S+", "", t)
  t = t.replace("…", "").replace("`", "")
  return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def titles_match(a, b, min_len=25):
  """True if two normalized titles are the same change (allows truncation)."""
  if not a or not b:
    return False
  if a == b:
    return True
  short, long_ = (a, b) if len(a) <= len(b) else (b, a)
  return len(short) >= min_len and long_.startswith(short)


def is_tracker(issue):
  """True if the issue is a release tracker created for a cherry-pick."""
  body = issue.get("body") or ""
  return bool(
      TRACKER_TITLE_RE.match(issue.get("title") or "")
      or FORKED_FROM_RE.search(body)
      or COMMIT_IDS_RE.search(body)
  )


def find_originals(issue, cp_comments, repo):
  """Returns (numbers, via) for the original issue/PR a tracker follows."""
  body = issue.get("body") or ""
  forked = [int(n) for n in FORKED_FROM_RE.findall(body)]
  if forked:
    return set(forked), "forked-from"
  cp_prs = set()
  for c in cp_comments:
    cp_prs |= issue_refs(c.get("body"), repo)
  refs = issue_refs(body, repo) - {issue["number"]} - cp_prs
  return refs, ("body-reference" if refs else "none")


def version_tuple(v):
  m = FINAL_TAG_RE.match(v or "")
  return tuple(int(x) for x in m.groups()) if m else None


def number_set(text):
  return {int(x) for x in re.findall(r"\d+", text or "")}


def drop_rollbacks(commits):
  """Removes rolled-back commits and the rollback commits themselves.

  Args:
    commits: Commit dicts, newest first (as returned by `git log`).

  Returns:
    (kept, dropped) lists of commit dicts.
  """
  rolled_shas, rolled_titles = set(), set()
  kept, dropped = [], []
  for c in commits:
    sha = c["sha"].lower()
    title = normalize_title(c["title"])
    if any(sha.startswith(s) for s in rolled_shas) or (
        title and title in rolled_titles
    ):
      dropped.append(c)
      continue
    msg = c["message"]
    m = ROLLBACK_RE.search(msg) or REVERTS_RE.search(msg)
    revert_title = REVERT_TITLE_RE.match(c["title"])
    if m or revert_title:
      if m:
        rolled_shas.add(m.group(1).lower())
      orig = ORIGINAL_DESC_RE.search(msg)
      for t in (orig and orig.group(1), revert_title and revert_title.group(1)):
        if t and normalize_title(t):
          rolled_titles.add(normalize_title(t))
      dropped.append(c)
      continue
    kept.append(c)
  return kept, dropped


def existing_rc_numbers(comments, version):
  """Returns the RC numbers of this version that already have our comment."""
  v = re.escape(version)
  pattern = re.compile(
      rf"(?:rc-notify:{v}rc(\d+)|included\s+in\s+\[?bazel\s+{v}\s+rc\s*(\d+))",
      re.IGNORECASE,
  )
  found = set()
  for c in comments:
    for m in pattern.finditer(c.get("body") or ""):
      found.add(int(m.group(1) or m.group(2)))
  return found


def detect_base(version, rc, tags):
  """Returns (base_tag, error) for the RC range.

  Args:
    version: Release version, e.g. 9.4.0.
    rc: RC number.
    tags: All tag names in the repository.

  Returns:
    The previous RC for RC2+, else the newest earlier final release, and an
    error message (or None).
  """
  if rc > 1:
    prev = f"{version}rc{rc - 1}"
    if prev in tags:
      return prev, None
    return None, f"previous RC tag {prev} does not exist; pass --base"
  target = version_tuple(version)
  finals = [
      (version_tuple(t), t)
      for t in tags
      if version_tuple(t) and version_tuple(t) < target
  ]
  if not finals:
    return None, "no earlier final release tag found; pass --base"
  return max(finals)[1], None


# --------------------------------------------------------------------------- #
# Decisions
# --------------------------------------------------------------------------- #
class RcRange:
  """The commits of an RC plus lookups used to decide what is in the RC."""

  def __init__(
      self, repo, base_tag, rc_tag, commits, get_pr, in_tag, rolled_back=()
  ):
    self.repo = repo
    self.base_tag = base_tag
    self.rc_tag = rc_tag
    self.commits = commits
    self.get_pr = get_pr  # PR number -> PR JSON or None
    self.in_tag = in_tag  # sha -> True / False / None (unknown sha)
    self.shas = [c["sha"] for c in commits if c["sha"]]
    # Commits in the range dropped by drop_rollbacks().
    self.rolled_back_shas = [c["sha"] for c in rolled_back if c["sha"]]
    self.titles = [(normalize_title(c["title"]), c) for c in commits]
    self.closing = {}
    for c in commits:
      for n in closing_refs(c["message"], repo):
        self.closing.setdefault(n, c)

  def has_sha(self, sha):
    return any(s.startswith(sha) or sha.startswith(s) for s in self.shas)

  def is_rolled_back(self, sha):
    return any(
        s.startswith(sha) or sha.startswith(s) for s in self.rolled_back_shas
    )


def cherry_pick_shas(cp_comments, tracker_num, rc_range):
  """Returns (shas, notes) referenced by "Cherry-picked in" comments."""
  shas, notes = set(), []
  for c in cp_comments:
    body = c.get("body") or ""
    shas |= set(COMMIT_URL_RE.findall(body))
    shas |= {s for s in BARE_SHA_RE.findall(body) if re.search("[a-f]", s)}
    for pr in sorted(issue_refs(body, rc_range.repo) - {tracker_num}):
      p = rc_range.get_pr(pr)
      if not p:
        continue
      if p.get("merged_at") and p.get("merge_commit_sha"):
        shas.add(p["merge_commit_sha"])
      else:
        notes.append(f"cherry-pick PR #{pr} not merged")
  return shas, notes


def rc_inclusion(issue, cp_comments, rc_range):
  """Returns (status, detail).

  Args:
    issue: Tracker or milestone issue JSON.
    cp_comments: Its "Cherry-picked in" comments.
    rc_range: The RcRange of this RC.

  Returns:
    status is in_rc / rolled_back / earlier / not_in_rc / None.
  """
  num = issue["number"]
  shas, notes = cherry_pick_shas(cp_comments, num, rc_range)
  for s in sorted(shas):
    if rc_range.has_sha(s):
      return "in_rc", f"commit {s[:10]}"
  if num in rc_range.closing:
    c = rc_range.closing[num]
    return "in_rc", f"commit {c['sha'][:10]} says Fixes #{num}"
  nt = normalize_title(issue.get("title"))
  for norm, c in rc_range.titles:
    if titles_match(nt, norm):
      return "in_rc", f"title match {c['sha'][:10]} ({c['title'][:70]})"
  rolled = sorted(s for s in shas if rc_range.is_rolled_back(s))
  if rolled:
    return "rolled_back", f"commit {rolled[0][:10]} was rolled back"
  if shas:
    results = [rc_range.in_tag(s) for s in sorted(shas)]
    # in_tag returns True / False, or None for SHAs it can't resolve.
    if any(results):
      return "earlier", f"already in {rc_range.base_tag} or an earlier RC"
    if any(r is not None for r in results):
      return "not_in_rc", f"not in {rc_range.rc_tag} (merged after RC cut)"
  return None, "; ".join(notes) or "no cherry-pick commit found"


def target_kind(issue):
  """Returns why an issue can never be a target ("PR", ...), else None."""
  if "pull_request" in issue:
    return "PR"
  if is_tracker(issue):
    return "release tracker"
  return None


def classify_target(issue, get_comments, version, rc, exclude, review=None):
  """Returns the action for one target issue.

  Args:
    issue: Issue JSON.
    get_comments: Callable returning the issue's comments (may raise).
    version: Release version, e.g. 9.4.0.
    rc: RC number.
    exclude: Issue numbers to never comment on.
    review: If set, a reason to downgrade WOULD COMMENT to REVIEW.

  Returns:
    "WOULD COMMENT", or a string starting with "SKIP:" or "REVIEW:".
  """
  user = issue.get("user") or {}
  author = user.get("login", "")
  if issue["number"] in exclude:
    return "SKIP: excluded by input"
  if user.get("type") == "Bot" or author.endswith("[bot]"):
    return f"SKIP: opened by bot (@{author})"
  reason = issue.get("state_reason")
  if issue.get("state") == "closed" and reason in ("not_planned", "duplicate"):
    return f"SKIP: target closed as {reason}"
  try:
    comments = get_comments()
  except RuntimeError as err:
    return f"REVIEW: could not read comments ({err})"
  found = existing_rc_numbers(comments, version)
  if rc in found:
    return f"SKIP: already has {version} RC{rc} comment"
  if found:
    earlier = ", ".join(f"RC{x}" for x in sorted(found))
    return f"REVIEW: already has {version} {earlier} comment (follow-up fix?)"
  if issue.get("state") == "open":
    return "REVIEW: target issue is still open (fix may be partial)"
  if review:
    return f"REVIEW: {review}"
  return WOULD_COMMENT


# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
  """Parses and validates the command-line arguments."""
  p = argparse.ArgumentParser(
      description="Preview (default) or post RC test comments."
  )
  p.add_argument("--version", required=True, help="e.g. 9.4.0")
  p.add_argument("--rc", required=True, type=int, help="RC number, e.g. 1")
  p.add_argument("--milestone", required=True, type=int, help="e.g. 111")
  p.add_argument("--repo", default="bazelbuild/bazel")
  p.add_argument(
      "--base",
      default="",
      help=(
          "Tag to compare the RC against (default: previous RC for RC2+, "
          "latest earlier final release for RC1, e.g. 9.3.3)"
      ),
  )
  p.add_argument(
      "--exclude",
      default="",
      help="Comma-separated issue numbers to never comment on, e.g. 32048",
  )
  p.add_argument(
      "--only",
      default="",
      help="Comma-separated issue numbers: post ONLY on these, e.g. 22070",
  )
  p.add_argument(
      "--post",
      action="store_true",
      help="Actually post the comments (default: preview only)",
  )
  p.add_argument(
      "--max-comments",
      type=int,
      default=80,
      help="Safety limit: refuse to post more comments than this (default 80)",
  )
  a = p.parse_args(argv)
  if not re.fullmatch(r"\d+\.\d+\.\d+", a.version):
    p.error("--version must look like 9.4.0")
  if a.rc < 1 or a.milestone < 1:
    p.error("--rc and --milestone must be positive numbers")
  if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", a.repo):
    p.error("--repo must look like owner/name")
  if a.base and not re.fullmatch(r"[A-Za-z0-9_.-]+", a.base):
    p.error("--base must be a tag name like 9.3.3 or 9.4.0rc1")
  for name in ("exclude", "only"):
    val = getattr(a, name)
    if val and not re.fullmatch(r"[\d,\s#]+", val):
      p.error(
          f"--{name} must be comma-separated issue numbers, e.g. 22070,32048"
      )
  a.exclude_set = number_set(a.exclude)
  a.only_set = number_set(a.only)
  return a


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def md_cell(text):
  """Escapes text for a Markdown table cell / inline code span."""
  return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")


def md_link(x, repo):
  """Turns "#N", "N", "PR #N" and "commit SHA" into Markdown links."""
  s = str(x)
  if s.startswith("#") and s[1:].isdigit():
    return f"[{s}](https://github.com/{repo}/issues/{s[1:]})"
  if s.isdigit():
    return f"[#{s}](https://github.com/{repo}/issues/{s})"
  if s.startswith("PR #") and s[4:].isdigit():
    return f"[{s}](https://github.com/{repo}/pull/{s[4:]})"
  if s.startswith("commit "):
    return f"[{s}](https://github.com/{repo}/commit/{s[7:]})"
  return md_cell(s)


def write_summary(lines):
  """Appends Markdown lines to the GitHub Actions run summary, if any."""
  path = os.environ.get("GITHUB_STEP_SUMMARY")
  if path:
    with open(path, "a", encoding="utf-8") as f:
      f.write("\n".join(lines) + "\n")


def action_order(row):
  action = row[4]
  if action == WOULD_COMMENT:
    return 0
  if action.startswith("CLOSE"):
    return 1
  if action.startswith("REVIEW"):
    return 2
  return 3


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
  args = parse_args()
  for tool in (GH_BIN, GIT_BIN):
    if not shutil.which(tool):
      sys.exit(f"The `{tool}` CLI is not installed.")

  repo = args.repo
  comment = COMMENT_TEMPLATE.format(version=args.version, rc=args.rc, repo=repo)
  marker = MARKER_TEMPLATE.format(version=args.version, rc=args.rc)
  rc_tag = f"{args.version}rc{args.rc}"
  print(
      f"Milestone {args.milestone} in {repo} -> Bazel {args.version}"
      f" RC{args.rc}"
  )
  if args.post:
    print("Mode: POST (comments WILL be created)\n")
  else:
    print("Mode: READ-ONLY preview (nothing will be posted)\n")

  if not ensure_tag(rc_tag):
    sys.exit(f"Release tag '{rc_tag}' not found. Is the RC released yet?")
  if args.base:
    base_tag = args.base
  else:
    base_tag, err = detect_base(args.version, args.rc, local_tags())
    if err:
      sys.exit(f"Could not determine the base tag: {err}")
  if not ensure_tag(base_tag):
    sys.exit(f"Base tag '{base_tag}' not found. Pass --base, e.g. 9.3.3")

  try:
    all_commits = load_rc_commits(base_tag, rc_tag)
  except RuntimeError as err:
    sys.exit(str(err))
  rc_commits, rolled_back = drop_rollbacks(all_commits)
  print(
      f"RC range {base_tag}..{rc_tag}: {len(all_commits)} commit(s),"
      f" {len(rolled_back)} rolled back / rollbacks ignored"
  )

  issue_cache, pr_cache = {}, {}

  def get_issue(num):
    if num not in issue_cache:
      issue_cache[num] = gh_get(f"repos/{repo}/issues/{num}")
    return issue_cache[num]

  def get_pr(num):
    if num not in pr_cache:
      try:
        pr_cache[num] = gh_get(f"repos/{repo}/pulls/{num}")
      except RuntimeError:
        pr_cache[num] = None
    return pr_cache[num]

  rc_range = RcRange(
      repo,
      base_tag,
      rc_tag,
      rc_commits,
      get_pr,
      lambda sha: commit_in_tag(sha, rc_tag),
      rolled_back,
  )
  rows, targets, close_trackers = [], {}, []

  def add_target(t, src, via, orig, quiet=False, review=None):
    if t in PLACEHOLDER_ISSUES:
      return
    if t in targets:
      if not quiet:
        rows.append(
            (src, via, orig, t, f"SKIP: duplicate (already from {targets[t]})")
        )
      return
    try:
      ti = get_issue(t)
    except RuntimeError as err:
      rows.append((src, via, orig, t, f"REVIEW: could not read ({err})"))
      return
    kind = target_kind(ti)
    if kind:
      if not quiet:
        rows.append((src, via, orig, t, f"SKIP: target is a {kind}"))
      return
    targets[t] = src
    action = classify_target(
        ti,
        lambda: gh_get_all(f"repos/{repo}/issues/{t}/comments"),
        args.version,
        args.rc,
        args.exclude_set,
        review,
    )
    rows.append((src, via, orig, t, action))

  def targets_from_original(orig):
    o = get_issue(orig)
    if "pull_request" in o:
      return f"PR #{orig}", sorted(closing_refs(o.get("body"), repo))
    return f"#{orig}", [orig]

  # ---- Source A: the release blockers milestone ------------------------- #
  issues = [
      i
      for i in gh_get_all(
          f"repos/{repo}/issues?milestone={args.milestone}&state=all"
      )
      if "pull_request" not in i
  ]
  open_count = sum(1 for i in issues if i.get("state") == "open")
  completed_count = sum(
      1
      for i in issues
      if i.get("state") == "closed" and i.get("state_reason") == "completed"
  )
  skipped_reason_count = len(issues) - open_count - completed_count
  print(
      f"Milestone: {len(issues)} issues ({open_count} open, {completed_count}"
      f" closed as completed, {skipped_reason_count} not_planned/duplicate).\n"
  )

  for idx, issue in enumerate(issues, 1):
    n = issue["number"]
    src = f"#{n}"
    state, reason = issue.get("state"), issue.get("state_reason")
    print(
        f"\r  [A] checking milestone issue {idx}/{len(issues)} (#{n})...",
        end="",
        file=sys.stderr,
        flush=True,
    )
    if state == "closed" and reason != "completed":
      safe = (
          re.sub(r"[^a-z0-9_-]", "", str(reason or "").lower())
          or "non_completed"
      )
      rows.append((src, "-", "-", "-", f"SKIP: closed as {safe}"))
      continue
    try:
      cp = [
          c
          for c in gh_get_all(f"repos/{repo}/issues/{n}/comments")
          if CHERRY_PICK_RE.search(c.get("body") or "")
      ]
    except RuntimeError as err:
      rows.append((src, "-", "-", "-", f"REVIEW: could not read ({err})"))
      continue
    status, detail = rc_inclusion(issue, cp, rc_range)
    if state == "open":
      if status != "in_rc" or not is_tracker(issue):
        continue
      close_trackers.append((n, detail))
      rows.append(
          (src, "-", "-", "-", f"CLOSE TRACKER: fix is in {rc_tag} ({detail})")
      )
    elif status in ("rolled_back", "earlier", "not_in_rc"):
      rows.append((src, "-", "-", "-", f"SKIP: {detail}"))
      continue
    elif not is_tracker(issue):
      review = None
      if status != "in_rc":
        review = f"milestone issue, can't confirm the fix is in {rc_tag}"
      add_target(n, src, "milestone", "-", review=review)
      continue
    elif status is None:
      rows.append((
          src,
          "-",
          "-",
          "-",
          f"REVIEW: can't confirm it's in {rc_tag} ({detail})",
      ))
      continue
    originals, via = find_originals(issue, cp, repo)
    if not originals:
      rows.append((src, via, "-", "-", "REVIEW: no original issue/PR found"))
      continue
    review = (
        "only mentioned in the tracker body"
        if via == "body-reference"
        else None
    )
    for orig in sorted(originals):
      try:
        orig_label, cands = targets_from_original(orig)
      except RuntimeError as err:
        rows.append(
            (src, via, orig, "-", f"REVIEW: could not read #{orig} ({err})")
        )
        continue
      if not cands:
        rows.append((src, via, orig_label, "-", "SKIP: PR links no issue"))
        continue
      for t in cands:
        add_target(t, src, via, orig_label, review=review)

  # ---- Source B: commits in the RC range -------------------------------- #
  print("", file=sys.stderr)
  for idx, c in enumerate(rc_commits, 1):
    print(
        f"\r  [B] checking commit {idx}/{len(rc_commits)} ({c['sha'][:10]})...",
        end="",
        file=sys.stderr,
        flush=True,
    )
    src = f"commit {c['sha'][:10]}"
    cands = {}
    for t in closing_refs(c["message"], repo):
      cands.setdefault(t, ("commit-message", "-"))
    for pr in dict.fromkeys(TITLE_PR_RE.findall(c["title"])):
      p = get_pr(int(pr))
      if p:
        for t in closing_refs(p.get("body"), repo):
          cands.setdefault(t, ("pr-body", f"PR #{pr}"))
    for t, (via, orig_label) in sorted(cands.items()):
      if t not in targets:
        add_target(t, src, via, orig_label, quiet=True)
  print("\n", file=sys.stderr)

  # ---- Results ----------------------------------------------------------- #
  rows.sort(key=action_order)
  would = [r for r in rows if r[4] == WOULD_COMMENT]
  review_rows = [r for r in rows if r[4].startswith("REVIEW")]
  excluded = [r for r in rows if r[4] == "SKIP: excluded by input"]
  to_post = [r for r in would if not args.only_set or r[3] in args.only_set]
  missing_only = sorted(args.only_set - {r[3] for r in would})

  header = ("Source", "Found via", "Original", "Target issue", "Action")
  table = [header] + [tuple(str(x) for x in r) for r in rows]
  widths = [max(len(r[i]) for r in table) for i in range(len(header))]
  for i, r in enumerate(table):
    print("  ".join(r[j].ljust(widths[j]) for j in range(len(header))))
    if i == 0:
      print("  ".join("-" * w for w in widths))
  print(
      f"\nWould comment on {len(would)} issue(s); {len(review_rows)} need"
      f" manual review; {len(excluded)} excluded; {len(close_trackers)} open"
      " tracker(s) can be closed."
  )
  if args.only_set:
    print(
        f"--only: would post on {len(to_post)} issue(s)"
        f" {sorted(r[3] for r in to_post)}"
        + (
            f"; not in WOULD COMMENT (skipped): {missing_only}"
            if missing_only
            else ""
        )
    )
  if to_post:
    print(
        "Targets:",
        ", ".join(f"https://github.com/{repo}/issues/{r[3]}" for r in to_post),
    )
  if close_trackers:
    print(
        "Trackers to close:",
        ", ".join(f"#{n} ({d})" for n, d in close_trackers),
    )
  print("\nComment text:\n" + "-" * 60 + "\n" + comment + "\n" + "-" * 60)

  md = [
      (
          f"## Bazel {args.version} RC{args.rc} "
          f"{'Comments' if args.post else 'Notification Preview'}\n"
      ),
      f"- **Mode**: {'**POST**' if args.post else 'read-only preview'}",
      f"- **Milestone**: `{args.milestone}`",
      f"- **Repository**: `{repo}`",
      (
          f"- **RC Range**: `{base_tag}..{rc_tag}` ({len(all_commits)} commits,"
          f" {len(rolled_back)} rolled back / rollbacks ignored)"
      ),
      f"- **Closed-as-Completed Issues Checked**: `{completed_count}`",
      f"- **Open Milestone Issues Checked**: `{open_count}`",
      f"- **Skipped (`not_planned` / `duplicate`)**: `{skipped_reason_count}`",
      f"- **Excluded by input**: `{len(excluded)}`",
      f"- **Would Comment**: `{len(would)}`",
  ]
  if args.only_set:
    md.append(
        f"- **Only**: `{', '.join(map(str, sorted(args.only_set)))}` ->"
        f" `{len(to_post)}` issue(s)"
    )
  md += [
      f"- **Open Trackers To Close**: `{len(close_trackers)}`",
      f"- **Needs Manual Review**: `{len(review_rows)}`\n",
      "### Decision Table\n",
      "| Source | Found via | Original | Target Issue | Action |",
      "| :--- | :--- | :--- | :--- | :--- |",
  ]
  for r in rows:
    badge = f"`{md_cell(r[4])}`"
    if r[4] == WOULD_COMMENT:
      badge = f"**{badge}**"
    md.append(
        f"| {md_link(r[0], repo)} | {md_cell(r[1])} | {md_link(r[2], repo)} |"
        f" {md_link(r[3], repo)} | {badge} |"
    )
  if to_post:
    md.append("\n### Target Issues to Notify\n")
    md += [f"- https://github.com/{repo}/issues/{r[3]}" for r in to_post]
  if close_trackers:
    md.append("\n### Open Trackers To Close (fix already in this RC)\n")
    md += [
        f"- https://github.com/{repo}/issues/{n} — {md_cell(d)}"
        for n, d in close_trackers
    ]
  md.append("\n### Comment Text\n")
  md.append("```markdown\n" + comment + "\n```")
  write_summary(md)

  if not args.post:
    print("Nothing was posted (read-only preview).")
    return

  # ---- Post (only with --post) ------------------------------------------ #
  if len(to_post) > args.max_comments:
    msg = (
        f"Refusing to post {len(to_post)} comments (limit"
        f" --max-comments={args.max_comments}). Nothing was posted."
    )
    write_summary([f"\n**{msg}**"])
    sys.exit(msg)
  body = comment + "\n\n" + marker
  print(f"Posting {len(to_post)} comment(s), {POST_DELAY_SECONDS}s apart...")
  posted, failed = [], []
  for i, r in enumerate(to_post, 1):
    t = r[3]
    try:
      url = gh_post_comment(repo, t, body)
      posted.append((t, url))
      print(f"  [{i}/{len(to_post)}] posted on #{t}: {url}")
    except RuntimeError as err:
      failed.append((t, str(err)))
      print(f"  [{i}/{len(to_post)}] FAILED on #{t}: {err}")
    if i < len(to_post):
      time.sleep(POST_DELAY_SECONDS)
  print(f"POSTED {len(posted)} comment(s); {len(failed)} failed.")
  md = [
      "\n### Posted Comments\n",
      f"- **Posted**: `{len(posted)}`  ·  **Failed**: `{len(failed)}`",
  ]
  md += [f"- #{t}: {url}" for t, url in posted]
  md += [f"- FAILED #{t}: {md_cell(err)}" for t, err in failed]
  write_summary(md)
  if failed:
    sys.exit(1)


if __name__ == "__main__":
  main()
