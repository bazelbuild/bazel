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
"""Restricted Git wrapper for headless Bazel cherry-pick PR reviews.

Never modifies refs, index, or working tree (`merge-tree --write-tree` and
partial-clone blob fetches may write loose objects into `.git/objects` on the
ephemeral runner).
"""

import os
import re
import subprocess
import sys

from review_common import is_safe_repo_rel_path

MAX_ARGS = 64
MAX_ARG_LEN = 1024
MAX_VALUE_LEN = 256
MAX_STDOUT_CHARS = 120_000
MAX_STDERR_CHARS = 8_000
GIT_TIMEOUT_SECONDS = 60
DEFAULT_LOG_MAX_COUNT = 200
MAX_LOG_COUNT = 500
DEFAULT_LOG_BLOB_MAX_COUNT = 10
MAX_LOG_BLOB_COUNT = 25
MAX_UNIFIED_CONTEXT = 200
LOG_BLOB_FETCH_FLAGS = frozenset(
    {"-p", "--patch", "--stat", "--numstat", "--shortstat"}
)

SINGLE_REV_RE = re.compile(
    r"^[A-Za-z0-9_./+-]+(?:[~^][0-9]*)*(?:\^\{(?:commit|tree|parent)\})?$"
)
SHORT_COUNT_RE = re.compile(r"^-([1-9]\d{0,2})$")
SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR")

# Subcommand allowlists:
#   bool_flags: flags that take no value
#   int_flags: {flag: (min_val, max_val)} for integer value flags
#   str_flags: flags taking a bounded control-char-free string value
#   rev_flags: flags taking a single safe revision value
#   allow_paths: whether `-- <paths...>` is permitted
#   allow_rev_path: whether `<rev>:<path>` is permitted in positional args
#   allow_ranges: whether `A..B` / `A...B` is permitted in positional args
#   min_revs / max_revs: bounds on positional revision arguments (max_revs=None for unbounded)
#   inject_flags: safety flags always appended before positional args
SUBCOMMAND_SPECS = {
    "log": {
        "bool_flags": frozenset({
            "--oneline",
            "--stat",
            "--name-only",
            "--name-status",
            "--numstat",
            "--shortstat",
            "-p",
            "--patch",
            "--no-patch",
            "-s",
            "--reverse",
            "--first-parent",
            "--no-merges",
            "--merges",
            "--topo-order",
            "--ancestry-path",
            "--follow",
            "--all-match",
            "-i",
            "--regexp-ignore-case",
            "-F",
            "--fixed-strings",
            "-E",
            "--extended-regexp",
            "--cherry-pick",
            "--cherry-mark",
            "--left-right",
            "--no-renames",
            "-M",
            "--find-renames",
            "--abbrev-commit",
            "--decorate",
            "--no-decorate",
            "--parents",
            "-m",
        }),
        "int_flags": {
            "-n": (1, MAX_LOG_COUNT),
            "--max-count": (1, MAX_LOG_COUNT),
            "-U": (0, MAX_UNIFIED_CONTEXT),
            "--unified": (0, MAX_UNIFIED_CONTEXT),
        },
        "str_flags": frozenset({
            "--grep",
            "--author",
            "--format",
            "--pretty",
            "--since",
            "--after",
            "--until",
            "--before",
        }),
        "rev_flags": frozenset(),
        "allow_paths": True,
        "allow_rev_path": False,
        "allow_ranges": True,
        "min_revs": 0,
        "max_revs": 4,
        "inject_flags": ("--no-ext-diff", "--no-textconv"),
    },
    "show": {
        "bool_flags": frozenset({
            "--stat",
            "--name-only",
            "--name-status",
            "--numstat",
            "--shortstat",
            "-p",
            "--patch",
            "--no-patch",
            "-s",
            "--oneline",
            "-m",
            "--first-parent",
            "--no-renames",
            "-M",
            "--find-renames",
            "--abbrev-commit",
            "--raw",
        }),
        "int_flags": {
            "-U": (0, MAX_UNIFIED_CONTEXT),
            "--unified": (0, MAX_UNIFIED_CONTEXT),
        },
        "str_flags": frozenset({"--format", "--pretty"}),
        "rev_flags": frozenset(),
        "allow_paths": True,
        "allow_rev_path": True,
        "allow_ranges": False,
        "min_revs": 1,
        "max_revs": 4,
        "inject_flags": ("--no-ext-diff", "--no-textconv"),
    },
    "diff": {
        "bool_flags": frozenset({
            "--stat",
            "--name-only",
            "--name-status",
            "--numstat",
            "--shortstat",
            "--summary",
            "--no-renames",
            "-M",
            "--find-renames",
            "-w",
            "--ignore-all-space",
            "-b",
            "--ignore-space-change",
            "--ignore-blank-lines",
            "--raw",
            "--check",
            "-p",
            "--patch",
        }),
        "int_flags": {
            "-U": (0, MAX_UNIFIED_CONTEXT),
            "--unified": (0, MAX_UNIFIED_CONTEXT),
        },
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": True,
        "allow_rev_path": True,
        "allow_ranges": True,
        "min_revs": 1,
        "max_revs": 2,
        "inject_flags": ("--no-ext-diff", "--no-textconv"),
    },
    "merge-base": {
        "bool_flags": frozenset(
            {"--is-ancestor", "--all", "--fork-point", "--octopus"}
        ),
        "int_flags": {},
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": False,
        "allow_rev_path": False,
        "allow_ranges": False,
        "min_revs": 2,
        "max_revs": 8,
        "inject_flags": (),
    },
    "merge-tree": {
        "bool_flags": frozenset({
            "--write-tree",
            "--name-only",
            "--messages",
            "--no-messages",
            "--allow-unrelated-histories",
        }),
        "int_flags": {},
        "str_flags": frozenset(),
        "rev_flags": frozenset({"--merge-base"}),
        "allow_paths": False,
        "allow_rev_path": False,
        "allow_ranges": False,
        "min_revs": 2,
        "max_revs": 2,
        "inject_flags": ("--write-tree",),
    },
    "rev-list": {
        "bool_flags": frozenset({
            "--count",
            "--reverse",
            "--topo-order",
            "--first-parent",
            "--no-merges",
            "--merges",
            "--parents",
            "--ancestry-path",
            "--left-right",
            "--cherry-pick",
            "--cherry-mark",
        }),
        "int_flags": {
            "-n": (1, MAX_LOG_COUNT),
            "--max-count": (1, MAX_LOG_COUNT),
        },
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": True,
        "allow_rev_path": False,
        "allow_ranges": True,
        "min_revs": 1,
        "max_revs": 4,
        "inject_flags": (),
    },
    "rev-parse": {
        "bool_flags": frozenset({"--verify", "--short", "--abbrev-ref"}),
        "int_flags": {"--short": (4, 40)},
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": False,
        "allow_rev_path": True,
        "allow_ranges": False,
        "min_revs": 1,
        "max_revs": 8,
        "inject_flags": (),
    },
    "range-diff": {
        "bool_flags": frozenset({
            "--no-dual-color",
            "--no-color",
            "--left-only",
            "--right-only",
            "--stat",
        }),
        "int_flags": {"--creation-factor": (0, 100)},
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": False,
        "allow_rev_path": False,
        "allow_ranges": True,
        "min_revs": 2,
        "max_revs": 3,
        "inject_flags": ("--no-ext-diff", "--no-textconv", "--no-color"),
    },
    "ls-tree": {
        "bool_flags": frozenset({
            "--name-only",
            "-r",
            "-d",
            "-l",
            "--long",
            "--full-tree",
            "--full-name",
        }),
        "int_flags": {},
        "str_flags": frozenset(),
        "rev_flags": frozenset(),
        "allow_paths": True,
        "allow_rev_path": True,
        "allow_ranges": False,
        "min_revs": 1,
        "max_revs": 1,
        "inject_flags": (),
    },
}


class ValidationError(ValueError):
  """Raised when git_readonly.py rejects an invocation."""


def _has_control_chars(text):
  return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _is_safe_single_rev(rev):
  if not isinstance(rev, str) or not rev or len(rev) > MAX_VALUE_LEN:
    return False
  if _has_control_chars(rev) or ".." in rev or "@{" in rev:
    return False
  if rev.startswith(("-", "/", ".")) or rev.endswith(("/", ".")):
    return False
  if ".git" in rev.split("/"):
    return False
  return bool(SINGLE_REV_RE.fullmatch(rev))


def _is_safe_rev_arg(arg, *, allow_ranges, allow_rev_path):
  if not isinstance(arg, str) or not arg or len(arg) > MAX_ARG_LEN:
    return False
  if _has_control_chars(arg) or arg.startswith("-") or "@{" in arg:
    return False
  if ":" in arg:
    if not allow_rev_path or arg.startswith(":"):
      return False
    rev_part, path_part = arg.split(":", 1)
    return _is_safe_single_rev(rev_part) and is_safe_repo_rel_path(path_part)
  if "..." in arg:
    if not allow_ranges:
      return False
    parts = arg.split("...")
    return len(parts) == 2 and all(_is_safe_single_rev(p) for p in parts)
  if ".." in arg:
    if not allow_ranges:
      return False
    parts = arg.split("..")
    return len(parts) == 2 and all(_is_safe_single_rev(p) for p in parts)
  return _is_safe_single_rev(arg)


def _validate_int_value(flag, raw_val, bounds):
  min_v, max_v = bounds
  if not re.fullmatch(r"\d+", raw_val):
    raise ValidationError(
        f"Flag {flag!r} requires a non-negative integer value."
    )
  val = int(raw_val)
  if val < min_v or val > max_v:
    raise ValidationError(
        f"Flag {flag!r} value {val} out of allowed range [{min_v}, {max_v}]."
    )
  return str(val)


def _format_int_flag(flag, clean_val):
  """Formats integer flags in attached form required by Git (e.g.

  `-U5`, `--unified=5`).
  """
  return (
      f"{flag}={clean_val}" if flag.startswith("--") else f"{flag}{clean_val}"
  )


def _validate_str_value(flag, raw_val):
  if len(raw_val) > MAX_VALUE_LEN or _has_control_chars(raw_val):
    raise ValidationError(
        f"Flag {flag!r} value is too long or contains control characters."
    )
  return raw_val


def build_git_command(argv, cwd=None):
  """Validates `argv` (excluding program name) and returns the full safe git command list."""
  if not argv:
    allowed = ", ".join(sorted(SUBCOMMAND_SPECS))
    raise ValidationError(f"Missing git subcommand. Allowed: {allowed}")
  if len(argv) > MAX_ARGS:
    raise ValidationError(f"Too many arguments (max {MAX_ARGS}).")
  for arg in argv:
    if (
        not isinstance(arg, str)
        or len(arg) > MAX_ARG_LEN
        or _has_control_chars(arg)
    ):
      raise ValidationError(
          "Argument is too long or contains control characters."
      )

  subcmd = argv[0]
  spec = SUBCOMMAND_SPECS.get(subcmd)
  if spec is None:
    allowed = ", ".join(sorted(SUBCOMMAND_SPECS))
    raise ValidationError(f"Disallowed git subcommand. Allowed: {allowed}")

  rest = argv[1:]
  if "--" in rest:
    sep_idx = rest.index("--")
    before_sep = rest[:sep_idx]
    path_args = rest[sep_idx + 1 :]
    if not spec["allow_paths"]:
      raise ValidationError(
          f"Subcommand {subcmd!r} does not allow `-- <paths>`."
      )
  else:
    before_sep = rest
    path_args = []

  bool_flags = spec["bool_flags"]
  int_flags = spec["int_flags"]
  str_flags = spec["str_flags"]
  rev_flags = spec["rev_flags"]

  parsed_flags = []
  rev_args = []
  explicit_log_counts = []
  idx = 0
  while idx < len(before_sep):
    tok = before_sep[idx]
    if not tok.startswith("-"):
      if not _is_safe_rev_arg(
          tok,
          allow_ranges=spec["allow_ranges"],
          allow_rev_path=spec["allow_rev_path"],
      ):
        raise ValidationError(
            f"Invalid revision or range argument for {subcmd!r}."
        )
      rev_args.append(tok)
      idx += 1
      continue

    if subcmd in ("log", "rev-list"):
      m_short = SHORT_COUNT_RE.fullmatch(tok)
      if m_short:
        val = _validate_int_value("-n", m_short.group(1), int_flags["-n"])
        parsed_flags.append(_format_int_flag("-n", val))
        explicit_log_counts.append(int(val))
        idx += 1
        continue

    if "=" in tok:
      flag, val = tok.split("=", 1)
      if flag in int_flags:
        clean_val = _validate_int_value(flag, val, int_flags[flag])
        parsed_flags.append(_format_int_flag(flag, clean_val))
        if flag in ("-n", "--max-count"):
          explicit_log_counts.append(int(clean_val))
      elif flag in str_flags:
        clean_val = _validate_str_value(flag, val)
        parsed_flags.append(f"{flag}={clean_val}")
      elif flag in rev_flags:
        if not _is_safe_single_rev(val):
          raise ValidationError(f"Invalid revision argument for flag {flag!r}.")
        parsed_flags.append(f"{flag}={val}")
      else:
        raise ValidationError(f"Disallowed flag for {subcmd!r}.")
      idx += 1
      continue

    # Compact short integer flags like -n20 or -U5.
    if len(tok) > 2 and tok[:2] in int_flags and tok[2:].isdigit():
      flag, val = tok[:2], tok[2:]
      clean_val = _validate_int_value(flag, val, int_flags[flag])
      parsed_flags.append(_format_int_flag(flag, clean_val))
      if flag == "-n":
        explicit_log_counts.append(int(clean_val))
      idx += 1
      continue

    if tok in bool_flags:
      parsed_flags.append(tok)
      idx += 1
      continue

    if tok in int_flags or tok in str_flags or tok in rev_flags:
      if idx + 1 >= len(before_sep):
        raise ValidationError(f"Flag {tok!r} requires a value.")
      val = before_sep[idx + 1]
      if tok in int_flags:
        clean_val = _validate_int_value(tok, val, int_flags[tok])
        parsed_flags.append(_format_int_flag(tok, clean_val))
        if tok in ("-n", "--max-count"):
          explicit_log_counts.append(int(clean_val))
      elif tok in str_flags:
        clean_val = _validate_str_value(tok, val)
        parsed_flags.append(f"{tok}={clean_val}")
      else:
        if not _is_safe_single_rev(val):
          raise ValidationError(f"Invalid revision argument for flag {tok!r}.")
        parsed_flags.append(f"{tok}={val}")
      idx += 2
      continue

    raise ValidationError(f"Disallowed flag for {subcmd!r}.")

  if len(rev_args) < spec["min_revs"]:
    raise ValidationError(
        f"Subcommand {subcmd!r} requires at least {spec['min_revs']} revision"
        " argument(s)."
    )
  if spec["max_revs"] is not None and len(rev_args) > spec["max_revs"]:
    raise ValidationError(
        f"Subcommand {subcmd!r} accepts at most {spec['max_revs']} revision"
        " argument(s)."
    )

  validated_paths = []
  for raw_p in path_args:
    norm_p = raw_p.rstrip("/") if raw_p != "/" else ""
    if not is_safe_repo_rel_path(norm_p):
      raise ValidationError("Disallowed path argument.")
    validated_paths.append(norm_p)

  injected = [f for f in spec["inject_flags"] if f not in parsed_flags]
  if subcmd == "log":
    fetches_blobs = any(
        f in LOG_BLOB_FETCH_FLAGS or f.startswith(("-U", "--unified="))
        for f in parsed_flags
    )
    if fetches_blobs and any(
        c > MAX_LOG_BLOB_COUNT for c in explicit_log_counts
    ):
      raise ValidationError(
          "Patch/stat `git log` is capped at"
          f" {MAX_LOG_BLOB_COUNT} commits on partial clones; narrow with -n"
          " or use `show <sha>`."
      )
    if not explicit_log_counts:
      default_limit = (
          DEFAULT_LOG_BLOB_MAX_COUNT if fetches_blobs else DEFAULT_LOG_MAX_COUNT
      )
      injected.append(f"--max-count={default_limit}")

  safe_dir = os.path.realpath(cwd or os.getcwd())
  cmd = [
      "git",
      "--no-pager",
      "--literal-pathspecs",
      "-c",
      "core.fsmonitor=false",
      "-c",
      "core.hooksPath=/dev/null",
      "-c",
      "diff.external=",
      "-c",
      "core.pager=cat",
      "-c",
      "core.quotePath=false",
      "-c",
      f"safe.directory={safe_dir}",
      subcmd,
      *injected,
      *parsed_flags,
      *rev_args,
  ]
  if validated_paths:
    cmd.extend(["--", *validated_paths])
  return cmd


def build_clean_env(base_env=None):
  """Constructs a scrubbed environment without secrets or git override variables."""
  src = os.environ if base_env is None else base_env
  clean = {k: src[k] for k in SAFE_ENV_KEYS if k in src}
  clean.setdefault("PATH", "/usr/bin:/bin")
  clean["HOME"] = "/nonexistent"
  clean["GIT_CONFIG_NOSYSTEM"] = "1"
  clean["GIT_CONFIG_GLOBAL"] = "/dev/null"
  clean["GIT_PAGER"] = "cat"
  clean["GIT_TERMINAL_PROMPT"] = "0"
  clean["GIT_ALLOW_PROTOCOL"] = "https"
  return clean


def truncate_output(text, max_chars, stream_name="output"):
  if len(text) <= max_chars:
    return text
  return (
      text[:max_chars]
      + f"\n... [git_readonly.py: {stream_name} truncated at {max_chars}"
      " chars; narrow with pathspecs, --stat, or -n]\n"
  )


def main(argv=None):
  args = sys.argv[1:] if argv is None else list(argv)
  try:
    cmd = build_git_command(args)
  except ValidationError as exc:
    sys.stderr.write(f"git_readonly.py: {exc}\n")
    return 2

  try:
    res = subprocess.run(
        cmd,
        env=build_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=GIT_TIMEOUT_SECONDS,
        check=False,
    )
  except subprocess.TimeoutExpired:
    sys.stderr.write(
        f"git_readonly.py: git {args[0]!r} timed out after"
        f" {GIT_TIMEOUT_SECONDS}s.\n"
    )
    return 124

  if res.stdout:
    sys.stdout.write(truncate_output(res.stdout, MAX_STDOUT_CHARS, "stdout"))
  if res.stderr:
    sys.stderr.write(truncate_output(res.stderr, MAX_STDERR_CHARS, "stderr"))
  return res.returncode


if __name__ == "__main__":
  sys.exit(main())
