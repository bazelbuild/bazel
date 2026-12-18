// Copyright 2016 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "src/main/native/windows/util.h"

#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cwctype>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "src/main/native/windows/file.h"

namespace bazel {
namespace windows {

using std::wstring;
using std::wstringstream;

wstring MakeErrorMessage(const wchar_t* file, int line,
                         const wchar_t* failed_func, const wstring& func_arg,
                         const wstring& message) {
  wstringstream result;
  result << L"ERROR: " << file << L"(" << line << L"): " << failed_func << L"("
         << func_arg << L"): " << message;
  return result.str();
}

wstring MakeErrorMessage(const wchar_t* file, int line,
                         const wchar_t* failed_func, const wstring& func_arg,
                         DWORD error_code) {
  return MakeErrorMessage(file, line, failed_func, func_arg,
                          GetLastErrorString(error_code));
}

wstring GetLastErrorString(DWORD error_code) {
  if (error_code == 0) {
    return L"";
  }

  LPWSTR message = nullptr;
  DWORD size = FormatMessageW(
      FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS |
          FORMAT_MESSAGE_ALLOCATE_BUFFER,
      nullptr, error_code, LANG_USER_DEFAULT, (LPWSTR)&message, 0, nullptr);

  if (size == 0) {
    wstringstream err;
    DWORD format_message_error = GetLastError();
    err << L"Error code " << error_code
        << L"; cannot format message due to error code "
        << format_message_error;
    return err.str();
  }

  wstring result(message);
  HeapFree(GetProcessHeap(), LMEM_FIXED, message);
  return result;
}

bool AutoAttributeList::Create(HANDLE stdin_h, HANDLE stdout_h, HANDLE stderr_h,
                               std::unique_ptr<AutoAttributeList>* result,
                               wstring* error_msg) {
  if (stdin_h == INVALID_HANDLE_VALUE && stdout_h == INVALID_HANDLE_VALUE &&
      stderr_h == INVALID_HANDLE_VALUE) {
    result->reset(new AutoAttributeList());
    return true;
  }

  static constexpr DWORD kAttributeCount = 1;

  SIZE_T size = 0;
  // According to MSDN, the first call to InitializeProcThreadAttributeList is
  // expected to fail.
  InitializeProcThreadAttributeList(nullptr, kAttributeCount, 0, &size);
  SetLastError(ERROR_SUCCESS);

  std::unique_ptr<uint8_t[]> data(new uint8_t[size]);
  LPPROC_THREAD_ATTRIBUTE_LIST attrs =
      reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(data.get());
  if (!InitializeProcThreadAttributeList(attrs, kAttributeCount, 0, &size)) {
    if (error_msg) {
      DWORD err = GetLastError();
      *error_msg =
          MakeErrorMessage(WSTR(__FILE__), __LINE__,
                           L"InitializeProcThreadAttributeList", L"", err);
    }
    return false;
  }

  std::unique_ptr<AutoAttributeList> attr_list(
      new AutoAttributeList(std::move(data), stdin_h, stdout_h, stderr_h));
  if (!UpdateProcThreadAttribute(
          attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
          attr_list->handles_.ValidHandles(),
          attr_list->handles_.ValidHandlesCount() * sizeof(HANDLE), nullptr,
          nullptr)) {
    if (error_msg) {
      DWORD err = GetLastError();
      *error_msg = MakeErrorMessage(WSTR(__FILE__), __LINE__,
                                    L"UpdateProcThreadAttribute", L"", err);
    }
    return false;
  }
  *result = std::move(attr_list);
  return true;
}

AutoAttributeList::StdHandles::StdHandles()
    : valid_handles_(0),
      stdin_h_(INVALID_HANDLE_VALUE),
      stdout_h_(INVALID_HANDLE_VALUE),
      stderr_h_(INVALID_HANDLE_VALUE) {
  valid_handle_array_[0] = INVALID_HANDLE_VALUE;
  valid_handle_array_[1] = INVALID_HANDLE_VALUE;
  valid_handle_array_[2] = INVALID_HANDLE_VALUE;
}

AutoAttributeList::StdHandles::StdHandles(HANDLE stdin_h, HANDLE stdout_h,
                                          HANDLE stderr_h)
    : valid_handles_(0),
      stdin_h_(stdin_h),
      stdout_h_(stdout_h),
      stderr_h_(stderr_h) {
  valid_handle_array_[0] = INVALID_HANDLE_VALUE;
  valid_handle_array_[1] = INVALID_HANDLE_VALUE;
  valid_handle_array_[2] = INVALID_HANDLE_VALUE;
  if (stdin_h != INVALID_HANDLE_VALUE) {
    valid_handle_array_[valid_handles_++] = stdin_h;
  }
  if (stdout_h != INVALID_HANDLE_VALUE) {
    valid_handle_array_[valid_handles_++] = stdout_h;
  }
  if (stderr_h != INVALID_HANDLE_VALUE) {
    valid_handle_array_[valid_handles_++] = stderr_h;
  }
}

AutoAttributeList::AutoAttributeList(std::unique_ptr<uint8_t[]>&& data,
                                     HANDLE stdin_h, HANDLE stdout_h,
                                     HANDLE stderr_h)
    : data_(std::move(data)), handles_(stdin_h, stdout_h, stderr_h) {}

AutoAttributeList::~AutoAttributeList() {
  DeleteProcThreadAttributeList(*this);
}

AutoAttributeList::operator LPPROC_THREAD_ATTRIBUTE_LIST() const {
  return reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(data_.get());
}

void AutoAttributeList::InitStartupInfoExW(STARTUPINFOEXW* startup_info) const {
  ZeroMemory(startup_info, sizeof(STARTUPINFOEXW));
  startup_info->StartupInfo.cb = sizeof(STARTUPINFOEXW);
  if (InheritAnyHandles()) {
    startup_info->StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup_info->StartupInfo.hStdInput = handles_.StdIn();
    startup_info->StartupInfo.hStdOutput = handles_.StdOut();
    startup_info->StartupInfo.hStdError = handles_.StdErr();
    startup_info->lpAttributeList = *this;
  }
}

static void QuotePath(const wstring& path, wstring* result) {
  *result = wstring(L"\"") + path + L"\"";
}

static bool IsSeparator(WCHAR c) { return c == L'/' || c == L'\\'; }

static bool HasSeparator(const wstring& s) {
  return s.find_first_of(L'/') != wstring::npos ||
         s.find_first_of(L'\\') != wstring::npos;
}

static bool Contains(const wstring& s, const WCHAR* substr) {
  return s.find(substr) != wstring::npos;
}

bool IsBatchFile(const wstring& path) {
  size_t len = path.size();
  while (len > 0 && (path[len - 1] == L' ' || path[len - 1] == L'.')) {
    --len;
  }
  if (len < 4) {
    return false;
  }
  const wchar_t* ext = path.c_str() + (len - 4);
  return CompareStringOrdinal(ext, 4, L".bat", 4, TRUE) == CSTR_EQUAL ||
         CompareStringOrdinal(ext, 4, L".cmd", 4, TRUE) == CSTR_EQUAL ||
         CompareStringOrdinal(ext, 4, L".btm", 4, TRUE) == CSTR_EQUAL;
}

wstring AsShortPath(wstring path, wstring* result) {
  // Using `MAX_PATH` - 4 (256) instead of `MAX_PATH` to fix
  // https://github.com/bazelbuild/bazel/issues/12310
  static const size_t kMaxPath = MAX_PATH - 4;

  if (path.empty()) {
    result->clear();
    return L"";
  }
  if (path[0] == '"') {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"AsShortPath", path,
                            L"path should not be quoted");
  }
  if (IsSeparator(path[0])) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"AsShortPath", path,
                            L"path is absolute without a drive letter");
  }
  if (Contains(path, L"/./") || Contains(path, L"\\.\\") ||
      Contains(path, L"/..") || Contains(path, L"\\..")) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"AsShortPath", path,
                            L"path is not normalized");
  }
  if (path.size() >= kMaxPath && !HasSeparator(path)) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"AsShortPath", path,
                            L"path is just a file name but too long");
  }
  if (HasSeparator(path) && !HasDriveSpecifierPrefix(path.c_str())) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"AsShortPath", path,
                            L"path is not absolute");
  }
  // At this point we know the path is either just a file name (shorter than
  // `kMaxPath`), or an absolute, normalized, Windows-style path (of any
  // length).

  std::replace(path.begin(), path.end(), '/', '\\');
  // Fast-track: the path is already short.
  if (path.size() < kMaxPath) {
    *result = path;
    return L"";
  }
  // At this point we know that the path is at least `kMaxPath` long and that
  // it's absolute, normalized, and Windows-style.

  wstring wlong = wstring(L"\\\\?\\") + path;

  // Experience shows that:
  // - GetShortPathNameW's result has a "\\?\" prefix if and only if the input
  //   did too (though this behavior is not documented on MSDN)
  // - CreateProcess{A,W} only accept an executable of `MAX_PATH` - 1 length
  // Therefore for our purposes the acceptable shortened length is
  // `kMaxPath` + 4 (null-terminated). That is, `kMaxPath` - 1 for the shortened
  // path, plus a potential "\\?\" prefix that's only there if `wlong` also had
  // it and which we'll omit from `result`, plus a null terminator.
  static const size_t kMaxShortPath = kMaxPath + 4;

  WCHAR wshort[kMaxShortPath];
  DWORD wshort_size = ::GetShortPathNameW(wlong.c_str(), nullptr, 0);
  if (wshort_size == 0) {
    DWORD err_code = GetLastError();
    wstring res = MakeErrorMessage(WSTR(__FILE__), __LINE__,
                                   L"GetShortPathNameW", wlong, err_code);
    return res;
  }

  if (wshort_size >= kMaxShortPath) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__, L"GetShortPathNameW",
                            wlong, L"cannot shorten the path enough");
  }
  GetShortPathNameW(wlong.c_str(), wshort, kMaxShortPath);
  result->assign(wshort + 4);
  return L"";
}

wstring AsExecutablePathForCreateProcess(wstring path, wstring* quoted_path,
                                         wstring* extended_path) {
  if (path.empty()) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"AsExecutablePathForCreateProcess", path,
                            L"path should not be empty");
  }
  if (IsSeparator(path[0])) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"AsExecutablePathForCreateProcess", path,
                            L"path is absolute without a drive letter");
  }
  if (HasSeparator(path) && !HasDriveSpecifierPrefix(path.c_str())) {
    wstring cwd;
    DWORD err;
    if (!GetCwd(&cwd, &err)) {
      return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                              L"AsExecutablePathForCreateProcess", path, err);
    }
    path = cwd + L"\\" + path;
  }
  wstring error = AsShortPath(path, quoted_path);
  if (error.empty()) {
    // Quote the path in case it's something like "c:\foo\app name.exe".
    // Do this unconditionally, there's no harm in quoting. Quotes are not
    // allowed inside paths so we don't need to escape quotes.
    QuotePath(*quoted_path, quoted_path);
    extended_path->clear();
    return L"";
  }
  // Shortening might fail (https://github.com/bazelbuild/bazel/issues/19710),
  // typically when 8.3 aliases are disabled on the volume, which is common in
  // containers (https://github.com/microsoft/Windows-Containers/issues/507).
  // As a fallback, set `quoted_path` as above and `extended_path` to the
  // extended-length form of `path`, suitable for CreateProcessW's
  // lpApplicationName: it is not subject to MAX_PATH, and providing it lifts
  // that limit from the executable part of CreateProcessW's lpCommandLine too.
  // This works only for an absolute, normalized path to a plain executable or
  // a batch file. Batch files are not prefixed with \\?\ because cmd.exe does
  // not support the long-path prefix.
  wstring native_path = path;
  std::replace(native_path.begin(), native_path.end(), L'/', L'\\');
  if (IsAbsoluteNormalizedWindowsPath(native_path)) {
    QuotePath(native_path, quoted_path);
    if (IsBatchFile(path)) {
      // cmd.exe does NOT allow for the longpath prefix, so simply return the
      // path without it.
      *extended_path = native_path;
    } else {
      *extended_path = wstring(L"\\\\?\\") + native_path;
    }
    return L"";
  }
  return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                          L"AsExecutablePathForCreateProcess", path, error);
}

namespace {

static constexpr size_t kMaxJunctionBaseLen = 140;

bool DirectoryExistsW(const wstring& path) {
  DWORD attrs = ::GetFileAttributesW(AddUncPrefixMaybe(path).c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool ToAbsoluteNormalizedWindowsPath(wstring path, wstring* out,
                                     wstring* error) {
  if (path.empty()) {
    if (error) {
      *error = L"path should not be empty";
    }
    return false;
  }
  path = RemoveUncPrefixMaybe(path);
  if (path == L".") {
    DWORD err = 0;
    if (!GetCwd(&path, &err)) {
      if (error) {
        *error = GetLastErrorString(err);
      }
      return false;
    }
    path = RemoveUncPrefixMaybe(path);
  } else if (!HasDriveSpecifierPrefix(path.c_str())) {
    if (IsSeparator(path[0])) {
      if (error) {
        *error = L"path is absolute without a drive letter";
      }
      return false;
    }
    wstring cwd;
    DWORD err = 0;
    if (!GetCwd(&cwd, &err)) {
      if (error) {
        *error = GetLastErrorString(err);
      }
      return false;
    }
    path = RemoveUncPrefixMaybe(cwd) + L"\\" + path;
  }
  wstring norm = Normalize(path);
  if (!IsAbsoluteNormalizedWindowsPath(norm)) {
    if (error) {
      *error = L"path is not an absolute normalized Windows path";
    }
    return false;
  }
  *out = std::move(norm);
  return true;
}

bool IsPathPrefixCI(const wstring& prefix, const wstring& path) {
  if (path.size() < prefix.size() ||
      _wcsnicmp(path.c_str(), prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  return path.size() == prefix.size() || path[prefix.size()] == L'\\' ||
         (!prefix.empty() && prefix.back() == L'\\');
}

}  // namespace

void JunctionShortener::Configure(const wstring& junction_base_dir,
                                  const std::vector<wstring>& anchor_dirs) {
  configured_base_dir_.clear();
  if (!junction_base_dir.empty()) {
    ToAbsoluteNormalizedWindowsPath(junction_base_dir, &configured_base_dir_,
                                    nullptr);
  }
  configured_anchors_.clear();
  for (const wstring& dir : anchor_dirs) {
    wstring norm_target;
    if (!dir.empty() &&
        ToAbsoluteNormalizedWindowsPath(dir, &norm_target, nullptr)) {
      configured_anchors_.push_back(std::move(norm_target));
    }
  }
}

wstring JunctionShortener::ShortenDirectory(const wstring& dir, wstring* result,
                                            size_t max_len) {
  if (dir.empty()) {
    result->clear();
    return L"";
  }
  if (RewriteIfMapped(dir, result, max_len)) {
    return L"";
  }

  wstring norm_dir;
  wstring norm_err;
  if (!ToAbsoluteNormalizedWindowsPath(dir, &norm_dir, &norm_err)) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenDirectory", dir,
                            norm_err);
  }
  if (RewriteIfMapped(norm_dir, result, max_len)) {
    return L"";
  }
  if (norm_dir.size() < max_len) {
    *result = std::move(norm_dir);
    return L"";
  }

  wstring jerr;
  if (!EnsureJunctionRoot(&jerr)) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenDirectory", norm_dir,
                            jerr);
  }

  auto try_anchor = [&](const wstring& target_dir,
                        wstring* out_rewritten) -> bool {
    if (!IsPathPrefixCI(target_dir, norm_dir)) {
      return false;
    }
    const wstring tail = norm_dir.substr(target_dir.size());
    size_t link_len = 0;
    for (const auto& entry : dir_to_junction_) {
      if (entry.first.size() == target_dir.size() &&
          _wcsnicmp(entry.first.c_str(), target_dir.c_str(),
                    entry.first.size()) == 0) {
        link_len = entry.second.size();
        break;
      }
    }
    if (link_len == 0) {
      link_len = junction_root_.size() + 2 +
                 std::to_wstring(created_junctions_.size()).size();
    }
    if (link_len + tail.size() >= max_len || !DirectoryExistsW(target_dir)) {
      return false;
    }
    wstring junction;
    if (!CreateOrReuseJunction(target_dir, &junction, &jerr)) {
      return false;
    }
    wstring rewritten = junction + tail;
    if (rewritten.size() >= max_len) {
      return false;
    }
    *out_rewritten = std::move(rewritten);
    return true;
  };

  for (const wstring& cand : configured_anchors_) {
    if (try_anchor(cand, result)) {
      return L"";
    }
    if (!jerr.empty()) {
      return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                              L"JunctionShortener::ShortenDirectory", norm_dir,
                              jerr);
    }
  }

  // Final fallback for paths outside configured anchors (or when every anchor
  // still overflows `max_len`): junction `norm_dir` itself.
  if (try_anchor(norm_dir, result)) {
    return L"";
  }
  return MakeErrorMessage(
      WSTR(__FILE__), __LINE__, L"JunctionShortener::ShortenDirectory",
      norm_dir,
      jerr.empty() ? wstring(L"junction path still exceeds max_len") : jerr);
}

wstring JunctionShortener::ShortenFilePath(const wstring& file_path,
                                           wstring* result, size_t max_len) {
  if (file_path.empty()) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenFilePath", file_path,
                            L"path should not be empty");
  }
  if (!HasSeparator(file_path)) {
    if (file_path.size() < max_len) {
      *result = file_path;
      return L"";
    }
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenFilePath", file_path,
                            L"file name alone exceeds max_len");
  }

  wstring norm_file;
  wstring norm_err;
  if (!ToAbsoluteNormalizedWindowsPath(file_path, &norm_file, &norm_err)) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenFilePath", file_path,
                            norm_err);
  }
  if (RewriteIfMapped(norm_file, result, max_len)) {
    return L"";
  }
  if (norm_file.size() < max_len) {
    *result = std::move(norm_file);
    return L"";
  }

  size_t sep = norm_file.find_last_of(L'\\');
  if (sep == wstring::npos || sep + 1 >= norm_file.size()) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenFilePath", norm_file,
                            L"missing parent directory or base name");
  }
  wstring parent_dir = norm_file.substr(0, sep);
  if (parent_dir.size() == 2 && parent_dir[1] == L':') {
    parent_dir.push_back(L'\\');
  }
  const wstring base_name = norm_file.substr(sep + 1);
  if (base_name.size() + 2 >= max_len) {
    return MakeErrorMessage(WSTR(__FILE__), __LINE__,
                            L"JunctionShortener::ShortenFilePath", norm_file,
                            L"base name alone exceeds max_len");
  }

  wstring short_parent;
  wstring err =
      ShortenDirectory(parent_dir, &short_parent, max_len - base_name.size() - 1);
  if (!err.empty()) {
    return err;
  }
  if (!short_parent.empty() && short_parent.back() != L'\\') {
    short_parent.push_back(L'\\');
  }
  *result = short_parent + base_name;
  return L"";
}

bool JunctionShortener::RewriteIfMapped(const wstring& path, wstring* result,
                                        size_t max_len) const {
  if (dir_to_junction_.empty() || path.empty() || !HasSeparator(path)) {
    return false;
  }
  wstring norm_path;
  if (!ToAbsoluteNormalizedWindowsPath(path, &norm_path, nullptr)) {
    return false;
  }
  const std::pair<wstring, wstring>* best = nullptr;
  for (const auto& entry : dir_to_junction_) {
    if (IsPathPrefixCI(entry.first, norm_path)) {
      if (best == nullptr || entry.first.size() > best->first.size()) {
        best = &entry;
      }
    }
  }
  if (best == nullptr) {
    return false;
  }
  wstring candidate = best->second + norm_path.substr(best->first.size());
  if (candidate.size() >= max_len || candidate.size() >= norm_path.size()) {
    return false;
  }
  *result = std::move(candidate);
  return true;
}

void JunctionShortener::Cleanup() {
  if (junction_root_.empty()) {
    return;
  }
  for (auto it = created_junctions_.rbegin(); it != created_junctions_.rend();
       ++it) {
    (void)DeletePath(*it, nullptr);
  }
  created_junctions_.clear();
  dir_to_junction_.clear();
  (void)DeletePath(junction_root_, nullptr);
  junction_root_.clear();
}

bool JunctionShortener::EnsureJunctionRoot(wstring* error) {
  if (!junction_root_.empty()) {
    return true;
  }
  if (configured_base_dir_.empty()) {
    if (error) {
      *error = L"junction base directory is not configured";
    }
    return false;
  }

  wstring base = configured_base_dir_;
  const size_t sep = base.find_last_of(L'\\');
  if (sep != wstring::npos && sep > 2) {
    wstring short_parent;
    if (AsShortPath(base.substr(0, sep), &short_parent).empty() &&
        DirectoryExistsW(short_parent)) {
      base = short_parent + base.substr(sep);
    }
  }
  if (base.size() > kMaxJunctionBaseLen) {
    if (error) {
      *error = L"junction base directory exceeds max length";
    }
    return false;
  }
  if (!::CreateDirectoryW(AddUncPrefixMaybe(base).c_str(), nullptr)) {
    const DWORD err = ::GetLastError();
    if (err != ERROR_ALREADY_EXISTS) {
      if (error) {
        *error = GetLastErrorString(err);
      }
      return false;
    }
  }

  static std::atomic<uint32_t> seq{0};
  const DWORD pid = ::GetCurrentProcessId();
  DWORD last_err = ERROR_PATH_NOT_FOUND;

  for (uint32_t attempt = 0; attempt < 64; ++attempt) {
    const uint32_t id = seq.fetch_add(1, std::memory_order_relaxed);
    wstringstream ss;
    ss << base;
    if (base.back() != L'\\') {
      ss << L'\\';
    }
    ss << L"p" << std::hex << pid << L"_" << id;
    wstring candidate = ss.str();
    if (::CreateDirectoryW(AddUncPrefixMaybe(candidate).c_str(), nullptr)) {
      junction_root_ = std::move(candidate);
      return true;
    }
    last_err = ::GetLastError();
    if (last_err != ERROR_ALREADY_EXISTS) {
      break;
    }
  }

  if (error) {
    *error = GetLastErrorString(last_err);
  }
  return false;
}

bool JunctionShortener::CreateOrReuseJunction(const wstring& normalized_dir,
                                              wstring* junction_out,
                                              wstring* error) {
  for (const auto& entry : dir_to_junction_) {
    if (entry.first.size() == normalized_dir.size() &&
        _wcsnicmp(entry.first.c_str(), normalized_dir.c_str(),
                  entry.first.size()) == 0) {
      *junction_out = entry.second;
      return true;
    }
  }

  wstringstream ss;
  ss << junction_root_ << L"\\j" << created_junctions_.size();
  wstring junction_path = ss.str();
  int res = CreateJunction(junction_path, normalized_dir, error);
  if (res != CreateJunctionResult::kSuccess) {
    return false;
  }
  created_junctions_.push_back(junction_path);
  dir_to_junction_.emplace_back(normalized_dir, junction_path);
  *junction_out = std::move(junction_path);
  return true;
}

}  // namespace windows
}  // namespace bazel
