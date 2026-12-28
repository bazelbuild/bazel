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

import datetime, os, re
from functions import PushCpException, cherry_pick, create_pr, get_middle_text, get_pr_title_body, issue_comment, push_to_branch
from vars import cherrypick_with_commits_infos, input_data, upstream_repo

milestone_title = os.environ["INPUT_MILESTONE_TITLE"]
milestoned_issue_number = os.environ["INPUT_MILESTONED_ISSUE_NUMBER"]
issue_title = os.environ["INPUT_ISSUE_TITLE"]
issue_body = os.environ["INPUT_ISSUE_BODY"]
commits_text = cherrypick_with_commits_infos["commits"]
team_labels_text = cherrypick_with_commits_infos["team_labels"]
reviewers_text = cherrypick_with_commits_infos["reviewers"]
issue_body_dict = {}
issue_body_dict["commits"] = (
    get_middle_text(issue_body, commits_text["left"], commits_text["right"])
    .replace(" ", "")
    .split(",")
)

for commit_index in range(len(issue_body_dict["commits"])):
  issue_body_dict["commits"][commit_index] = re.sub(
      r"https://.*/commit/", "", issue_body_dict["commits"][commit_index]
  )

# The commit IDs are parsed out of the issue body, which any GitHub user can
# author or edit. Accept only values that look like git object names, so that a
# value such as "--output=..." is rejected here instead of reaching git, which
# would otherwise interpret it as a command-line option rather than a revision.
COMMIT_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{6,40}$")

issue_body_dict["commits"] = [
    commit.strip() for commit in issue_body_dict["commits"] if commit.strip()
]

if not issue_body_dict["commits"]:
  issue_comment(
      milestoned_issue_number,
      "No commit ID(s) provided in the issue body. Please provide commit hashes"
      " to cherry-pick.\ncc: @bazelbuild/triage",
      input_data["api_repo_name"],
      input_data["is_prod"],
  )
  raise SystemExit(0)

invalid_commits = [
    commit
    for commit in issue_body_dict["commits"]
    if not COMMIT_ID_PATTERN.match(commit)
]
if invalid_commits:
  invalid_commits_str = ", ".join(f"`{commit}`" for commit in invalid_commits)
  issue_comment(
      milestoned_issue_number,
      "The following commit ID(s) are not valid git commit hashes:"
      f" {invalid_commits_str}\nPlease provide 6-40 character hexadecimal"
      " commit hashes.\ncc: @bazelbuild/triage",
      input_data["api_repo_name"],
      input_data["is_prod"],
  )
  raise SystemExit(0)

issue_body_dict["labels"] = (
    get_middle_text(
        issue_body, team_labels_text["left"], team_labels_text["right"]
    )
    .replace(" ", "")
    .replace("@", "")
    .split(",")
)
issue_body_dict["reviewers"] = (
    get_middle_text(issue_body, reviewers_text["left"], reviewers_text["right"])
    .replace(" ", "")
    .replace("@", "")
    .split(",")
)

release_number = milestone_title.split(" release blockers")[0]
release_branch_name = (
    f"{input_data['release_branch_name_initials']}{release_number}"
)
target_branch_name = f"cp_ondemand_{milestoned_issue_number}-{release_number}-{datetime.datetime.now().strftime('%H%M%S')}"
head_branch_name = f"{input_data['user_name']}:{target_branch_name}"
reviewers = issue_body_dict["reviewers"]
labels = issue_body_dict["labels"]
requires_clone = True
requires_checkout = True
successful_commits = []
failed_commits = []

for idx, commit_id in enumerate(issue_body_dict["commits"]):
  try:
    cherry_pick(
        commit_id,
        release_branch_name,
        target_branch_name,
        requires_clone,
        requires_checkout,
        input_data,
    )
    msg_body = get_pr_title_body(commit_id, input_data["api_repo_name"])["body"]
    success_msg = {"commit_id": commit_id, "msg": msg_body}
    successful_commits.append(success_msg)
  except PushCpException as pe:
    issue_comment(
        milestoned_issue_number,
        str(pe),
        input_data["api_repo_name"],
        input_data["is_prod"],
    )
    raise SystemExit(0)
  except Exception as e:
    failed_commits.append(commit_id)
  requires_clone = False
  requires_checkout = False

try:
  push_to_branch(target_branch_name)
except Exception as e:
  issue_comment(
      milestoned_issue_number,
      str(e),
      input_data["api_repo_name"],
      input_data["is_prod"],
  )
  raise SystemExit(0)

issue_comment_body = ""
if len(successful_commits):
  if len(successful_commits) >= 2:
    pr_body = f"This PR contains {len(successful_commits)} commit(s).\n\n"
    for idx, commit in enumerate(successful_commits):
      pr_body += str((idx + 1)) + ")" + commit["msg"] + "\n\n"
  elif len(successful_commits) == 1:
    pr_body = f"{successful_commits[0]['msg']}"
  if "awaiting-review" not in labels:
    labels.append("awaiting-review")
  try:
    cherry_picked_pr_number = create_pr(
        reviewers,
        release_number,
        labels,
        issue_title,
        pr_body,
        release_branch_name,
        target_branch_name,
        input_data["user_name"],
    )
    issue_comment_body = (
        "The following commits were cherry-picked in"
        f" https://github.com/{upstream_repo}/pull/{cherry_picked_pr_number}: "
    )
    for success_commit in successful_commits:
      issue_comment_body += (
          f"https://github.com/{input_data['api_repo_name']}/commit/{success_commit['commit_id']}, "
      )
    issue_comment_body = issue_comment_body[::-1].replace(" ,", ".", 1)[::-1]
  except Exception as e:
    issue_comment_body = str(e)

  if len(failed_commits):
    failure_commits_str = f"\nFailed commits (likely due to merge conflicts): "
    for fail_commit in failed_commits:
      failure_commits_str += (
          f"https://github.com/{input_data['api_repo_name']}/commit/{fail_commit}, "
      )
    failure_commits_str = failure_commits_str[::-1].replace(" ,", "", 1)[::-1]
    failure_commits_str += (
        "\n\nThe failed commits are NOT included in the PR. Please resolve"
        " manually.\ncc: @bazelbuild/triage"
    )
    issue_comment_body += failure_commits_str
elif len(failed_commits):
  issue_comment_body = "Failed commits (likely due to merge conflicts): "
  for fail_commit in failed_commits:
    issue_comment_body += (
        f"https://github.com/{input_data['api_repo_name']}/commit/{fail_commit}, "
    )
  issue_comment_body = (
      issue_comment_body[::-1].replace(" ,", ".", 1)[::-1]
      + "\nPlease resolve manually.\ncc: @bazelbuild/triage"
  )
issue_comment(
    milestoned_issue_number,
    issue_comment_body,
    input_data["api_repo_name"],
    input_data["is_prod"],
)
