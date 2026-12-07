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

import os

cherry_picker_token = os.environ["CHERRY_PICKER_TOKEN"]
labeler_token = os.environ["LABELER_TOKEN"]
if not cherry_picker_token:
    raise RuntimeError("CHERRY_PICKER_TOKEN environment variable is empty.")
if not labeler_token:
    raise RuntimeError("LABELER_TOKEN environment variable is empty.")

headers = {
    'X-GitHub-Api-Version': '2022-11-28',
    'Authorization': f'Bearer {labeler_token}',
}
upstream_url = "https://github.com/bazelbuild/bazel.git"
upstream_repo = upstream_url.replace("https://github.com/", "").replace(".git", "")

cherrypick_with_commits_infos = {
    "commits": {
        "left": "### Commit IDs\n\n\n",
        "right": "\n\n### Category",
    },
    "team_labels": {
        "left": "Category\n\n\n",
        "right": "\n\n### Reviewers"
    },
    "reviewers": {
        "left": "Reviewers\n\n\n",
        "right": None
    }
}

is_prod = os.environ.get("INPUT_IS_PROD", "false").strip().lower() == "true"

if not is_prod:
    input_data = {
        "is_prod": False,
        "api_repo_name": "iancha1992/bazel",
        "master_branch": "release_test",
        "release_branch_name_initials": "fake-release-",
        "user_name": "iancha1992",
        "action_event": "merged",
        "actor_name": {
            "iancha1992",
            "Pavank1992",
            "chaheein123",
        },
        "email": "heec@google.com"
    }

else:
    input_data = {
        "is_prod": True,
        "api_repo_name": "bazelbuild/bazel",
        "master_branch": "master",
        "release_branch_name_initials": "release-",
        "user_name": "bazel-skybot",
        "action_event": "closed",
        "actor_name": {
            "copybara-service[bot]"
        },
        "email": "bazel-sky-bot@google.com"
    }
