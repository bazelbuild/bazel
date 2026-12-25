#!/usr/bin/env bash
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

# Native LLVM coverage collection and aggregation. All paths in the object lists
# are exec-root-relative artifacts supplied by the configured test rules.

function llvm_coverage_error() {
  echo "LLVM coverage: $*" >&2
  return 1
}

function llvm_read_object_list() {
  local list="$1" object
  [[ -f "$list" ]] || { llvm_coverage_error "missing object list: $list"; return 1; }
  while IFS= read -r object || [[ -n "$object" ]]; do
    [[ -n "$object" ]] || continue
    [[ -f "$object" ]] || { llvm_coverage_error "missing coverage object: $object"; return 1; }
    printf '%s\n' "$object"
  done < "$list"
}

function llvm_read_manifest() {
  local manifest="$1" entry
  [[ -f "$manifest" ]] || { llvm_coverage_error "missing manifest: $manifest"; return 1; }
  while IFS= read -r entry || [[ -n "$entry" ]]; do
    if [[ "$entry" == *runtime_objects_list.txt ]]; then
      llvm_read_object_list "$entry" || return 1
    fi
  done < "$manifest"
}

# LLVM's raw reader can concatenate records, while `show --binary-ids` prints
# their union. In the initial native mode, accept only an unambiguous single
# raw record. Reject additional magic signatures even inside the payload rather
# than guessing whether they delimit another record. These are the 32-bit and
# 64-bit raw magic values from LLVM's InstrProfData.inc, in both byte orders.
function llvm_require_single_raw_record() (
  set -o pipefail
  local profile="$1" magic count
  magic=$(LC_ALL=C od -An -N8 -tx1 "$profile" | tr -d '[:space:]') || return 1
  case "$magic" in
    ff6c70726f667281|8172666f72706cff|ff6c70726f665281|8152666f72706cff) ;;
    *) llvm_coverage_error "invalid raw profile header: $profile"; return 1 ;;
  esac
  count=$(LC_ALL=C grep -aFo \
      -e "$(printf '\377lprofr\201')" -e "$(printf '\201rforpl\377')" \
      -e "$(printf '\377lprofR\201')" -e "$(printf '\201Rforpl\377')" \
      "$profile" | wc -l) || return 1
  if [[ "$count" -ne 1 ]]; then
    llvm_coverage_error "multiple raw profile records or ambiguous raw magic: $profile"
    return 1
  fi
)

function llvm_profile_build_ids() {
  local profdata="$1" profile="$2" information
  information=$("$profdata" show --binary-ids "$profile") || return 1
  if ! printf '%s\n' "$information" | awk '
    /^Binary IDs:/ { in_ids = 1; next }
    in_ids && NF == 1 && $1 ~ /^[[:xdigit:]]+$/ { print tolower($1); found = 1 }
    END { exit !found }
  '; then
    llvm_coverage_error "profile requires Build IDs: $profile"
    return 1
  fi
}

function llvm_export_coverage() {
  local cov="$1" profile="$2" debug_dir="$3"; shift 3
  local summary="$1"; shift
  local object
  [[ $# -gt 0 ]] || { llvm_coverage_error "no declared coverage objects"; return 1; }
  local -a args=(export --check-binary-ids --debuginfod=false
                  "--debug-file-directory=$debug_dir" "-instr-profile=$profile" "$1")
  shift
  for object in "$@"; do
    args+=(-object "$object")
  done
  if [[ "$summary" == "summary" ]]; then
    args+=(--summary-only)
  fi
  "$cov" "${args[@]}"
}

# llvm-cov only reads indexed profiles. Check raw IDs against the ELF notes
# before even the single-input merge LLVM uses to produce an indexed profile.
function llvm_object_build_ids() {
  local cov="$1" readelf
  shift
  # Use the same installation as llvm-cov, including versioned LLVM packages.
  readelf="${LLVM_READELF:-$(dirname "$cov")/llvm-readelf}"
  if [[ -z "${LLVM_READELF:-}" && "$cov" == */llvm-cov-[0-9]* ]]; then
    readelf+="${cov##*/llvm-cov}"
  fi
  [[ -x "$readelf" ]] || { llvm_coverage_error "missing llvm-readelf: $readelf"; return 1; }
  LC_ALL=C "$readelf" --notes "$@" | awk '
    $1 == "Build" && $2 == "ID:" && $3 ~ /^[[:xdigit:]]+$/ { print tolower($3) }
  '
}

function llvm_collect_native_coverage() (
  local profdata="$1" cov="$2" manifest="$3" dir="$4" output="$5"
  set -o pipefail
  local object_text work profile indexed raw_text other object_ids profile_ids id i=0
  local -a objects raw indexed_profiles
  [[ -n "$profdata" && -n "$cov" ]] || { llvm_coverage_error "LLVM tools are required"; return 1; }
  object_text=$(llvm_read_manifest "$manifest") || return 1
  [[ -n "$object_text" ]] || { llvm_coverage_error "no runtime coverage objects in $manifest"; return 1; }
  objects=()
  local object
  while IFS= read -r object; do
    objects+=("$object")
  done < <(printf '%s\n' "$object_text" | sort -u)
  # GCOV preserves the directory structure beneath GCOV_PREFIX. Scan the
  # entire directory, including custom LLVM profile filename subdirectories.
  other=$(find "$dir" \( -type f -o -type l \) -size +0c \
      \( -name '*.gcda' -o -name '*.gcov' -o -name '*.dat' \) -print -quit) || return 1
  if [[ -n "$other" ]]; then
    llvm_coverage_error "mixed coverage formats are unsupported: $other"
    return 1
  fi
  raw_text=$(find "$dir" \( -type f -o -type l \) -name '*.profraw' -print | LC_ALL=C sort) || return 1
  [[ -n "$raw_text" ]] || { llvm_coverage_error "no LLVM raw profiles in $dir"; return 1; }
  raw=()
  while IFS= read -r profile; do
    raw+=("$profile")
  done <<< "$raw_text"
  work=$(mktemp -d "$dir/llvm-native.XXXXXX") || return 1
  trap 'rm -rf -- "$work"' EXIT
  mkdir "$work/debug" || return 1
  object_ids=$(llvm_object_build_ids "$cov" "${objects[@]}") || return 1
  indexed_profiles=()
  for profile in "${raw[@]}"; do
    llvm_require_single_raw_record "$profile" || return 1
    profile_ids=$(llvm_profile_build_ids "$profdata" "$profile") || return 1
    while IFS= read -r id; do
      if ! grep -Fxq "$id" <<< "$object_ids"; then
        llvm_coverage_error "Missing binary ID: $id for $profile in $manifest"
        return 1
      fi
    done <<< "$profile_ids"
    indexed="$work/$i.profdata"
    "$profdata" merge --failure-mode=any -o "$indexed" "$profile" || return 1
    llvm_export_coverage "$cov" "$indexed" "$work/debug" summary "${objects[@]}" > /dev/null || return 1
    indexed_profiles+=("$indexed")
    i=$((i + 1))
  done
  "$profdata" merge --failure-mode=any -o "$work/combined.profdata" "${indexed_profiles[@]}" || return 1
  llvm_profile_build_ids "$profdata" "$work/combined.profdata" > /dev/null || return 1
  llvm_export_coverage "$cov" "$work/combined.profdata" "$work/debug" summary "${objects[@]}" > /dev/null || return 1
  mv "$work/combined.profdata" "$output"
)

# The report action receives the profile and manifest of every test execution as
# a pair. Validate every pair before the profiles lose that association in a merge.
function llvm_combined_report() (
  local profdata="$1" cov="$2" output_json="$3" output_profile="$4"; shift 4
  local work object_text object profile manifest
  local -a objects=() record_objects=() profiles=() unique_objects=()
  work=$(mktemp -d) || return 1
  trap 'rm -rf -- "$work"' EXIT
  mkdir "$work/debug" || return 1
  if [[ "${1:-}" == "--arguments-file" ]]; then
    [[ $# -eq 2 && -f "$2" ]] || return 1
    local -a file_args=()
    local line
    while IFS= read -r line || [[ -n "$line" ]]; do
      file_args+=("$line")
    done < "$2"
    set -- "${file_args[@]}"
  fi
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --record)
        [[ $# -ge 3 ]] || { llvm_coverage_error "incomplete profile record"; return 1; }
        profile="$2"; manifest="$3"; shift 3
        object_text=$(llvm_read_manifest "$manifest") || return 1
        [[ -n "$object_text" ]] || { llvm_coverage_error "no objects for $profile"; return 1; }
        record_objects=()
        while IFS= read -r object; do
          record_objects+=("$object")
        done < <(printf '%s\n' "$object_text" | sort -u)
        llvm_profile_build_ids "$profdata" "$profile" > /dev/null || return 1
        llvm_export_coverage "$cov" "$profile" "$work/debug" summary "${record_objects[@]}" > /dev/null || return 1
        profiles+=("$profile")
        ;;
      --manifest)
        [[ $# -ge 2 ]] || return 1
        object_text=$(llvm_read_manifest "$2") || return 1
        shift 2
        ;;
      --object-list)
        [[ $# -ge 2 ]] || return 1
        object_text=$(llvm_read_object_list "$2") || return 1
        shift 2
        ;;
      *) llvm_coverage_error "unknown report argument: $1"; return 1 ;;
    esac
    if [[ -n "$object_text" ]]; then
      while IFS= read -r object; do
        objects+=("$object")
      done <<< "$object_text"
    fi
  done
  [[ ${#objects[@]} -gt 0 ]] || { llvm_coverage_error "no declared coverage objects"; return 1; }
  while IFS= read -r object; do
    unique_objects+=("$object")
  done < <(printf '%s\n' "${objects[@]}" | sort -u)
  if [[ "$output_profile" == "-" ]]; then
    # An explicitly empty frontend profile is the native zero-coverage baseline.
    # No execution profile is involved in this action.
    printf ':fe\n' > "$work/baseline.txt"
    "$profdata" merge --instr -o "$work/report.profdata" "$work/baseline.txt" || return 1
  else
    [[ ${#profiles[@]} -gt 0 ]] || { llvm_coverage_error "no LLVM profiles to combine"; return 1; }
    if [[ -n "$(printf '%s\n' "${profiles[@]}" | sort | uniq -d)" ]]; then
      llvm_coverage_error "duplicate profile in combined report"
      return 1
    fi
    "$profdata" merge --failure-mode=any -o "$work/report.profdata" "${profiles[@]}" || return 1
    llvm_profile_build_ids "$profdata" "$work/report.profdata" > /dev/null || return 1
  fi
  llvm_export_coverage "$cov" "$work/report.profdata" "$work/debug" full "${unique_objects[@]}" > "$work/report.json" || return 1
  if [[ "$output_profile" != "-" ]]; then
    mv "$work/report.profdata" "$output_profile" || return 1
  fi
  mv "$work/report.json" "$output_json"
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  llvm_combined_report "$@"
fi
