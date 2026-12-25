// Copyright 2017 The Bazel Authors. All rights reserved.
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

#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include <algorithm>   // replace
#include <functional>  // function
#include <memory>      // unique_ptr
#include <string>

#include "gtest/gtest.h"

#if !defined(_WIN32) && !defined(__CYGWIN__)
#error("This test should only be run on Windows")
#endif  // !defined(_WIN32) && !defined(__CYGWIN__)

namespace bazel {
namespace windows {

using std::unique_ptr;
using std::wstring;

static const wstring kUncPrefix = wstring(L"\\\\?\\");
// Using `MAX_PATH` - 4 instead of `MAX_PATH` to fix
// https://github.com/bazelbuild/bazel/issues/12310
constexpr size_t kMaxPath = MAX_PATH - 4;

// Retrieves TEST_TMPDIR as a shortened path. Result won't have a "\\?\" prefix.
static void GetShortTempDir(wstring* result) {
  unique_ptr<WCHAR[]> buf;
  DWORD size = ::GetEnvironmentVariableW(L"TEST_TMPDIR", nullptr, 0);
  ASSERT_GT(size, (DWORD)0);
  // `size` accounts for the null-terminator
  buf.reset(new WCHAR[size]);
  ::GetEnvironmentVariableW(L"TEST_TMPDIR", buf.get(), size);

  // Add "\\?\" prefix.
  wstring tmpdir = kUncPrefix + wstring(buf.get());

  // Remove trailing '/' or '\' and replace all '/' with '\'.
  if (tmpdir.back() == '/' || tmpdir.back() == '\\') {
    tmpdir.pop_back();
  }
  std::replace(tmpdir.begin(), tmpdir.end(), '/', '\\');

  // Convert to 8dot3 style short path.
  size = ::GetShortPathNameW(tmpdir.c_str(), nullptr, 0);
  ASSERT_GT(size, (DWORD)0);
  // `size` accounts for the null-terminator
  buf.reset(new WCHAR[size]);
  ::GetShortPathNameW(tmpdir.c_str(), buf.get(), size);

  // Set the result, omit the "\\?\" prefix.
  // Ensure that the result is shorter than `kMaxPath` and also has room for a
  // backslash (1 wchar) and a single-letter executable name with .bat
  // extension (5 wchars).
  *result = wstring(buf.get() + 4);
  ASSERT_LT(result->size(), kMaxPath - 6);
}

// If `success` is true, returns an empty string, otherwise an error message.
// The error message will have the format "Failed: operation(arg)" using the
// specified `operation` and `arg` strings.
static wstring ReturnEmptyOrError(bool success, const wstring& operation,
                                  const wstring& arg) {
  return success ? L"" : (wstring(L"Failed: ") + operation + L"(" + arg + L")");
}

// Creates a dummy file under `path`. `path` should NOT have a "\\?\" prefix.
static wstring CreateDummyFile(wstring path) {
  path = kUncPrefix + path;
  HANDLE handle = ::CreateFileW(
      /* lpFileName */ path.c_str(),
      /* dwDesiredAccess */ GENERIC_WRITE,
      /* dwShareMode */ FILE_SHARE_READ,
      /* lpSecurityAttributes */ nullptr,
      /* dwCreationDisposition */ CREATE_ALWAYS,
      /* dwFlagsAndAttributes */ FILE_ATTRIBUTE_NORMAL,
      /* hTemplateFile */ nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    return ReturnEmptyOrError(false, L"CreateFileW", path);
  }
  DWORD actually_written = 0;
  WriteFile(handle, "hello", 5, &actually_written, nullptr);
  if (actually_written == 0) {
    return ReturnEmptyOrError(false, L"WriteFile", path);
  }
  CloseHandle(handle);
  return L"";
}

// Asserts that a dummy file under `path` can be created.
// This is a macro so the assertions will have the correct line number.
#define CREATE_FILE(/* const wstring& */ path) \
  { ASSERT_EQ(CreateDummyFile(path), L""); }

// Deletes a file under `path`. `path` should NOT have a "\\?\" prefix.
static wstring DeleteDummyFile(wstring path) {
  path = kUncPrefix + path;
  return ReturnEmptyOrError(::DeleteFileW(path.c_str()), L"DeleteFileW", path);
}

// Asserts that a file under `path` can be deleted.
// This is a macro so the assertions will have the correct line number.
#define DELETE_FILE(/* const wstring& */ path) \
  { ASSERT_EQ(DeleteDummyFile(path), L""); }

// Creates a directory under `path`. `path` should NOT have a "\\?\" prefix.
static wstring CreateDir(wstring path) {
  path = kUncPrefix + path;
  return ReturnEmptyOrError(::CreateDirectoryW(path.c_str(), nullptr),
                            L"CreateDirectoryW", path);
}

// Asserts that a directory under `path` can be created.
// This is a macro so the assertions will have the correct line number.
#define CREATE_DIR(/* const wstring& */ path) \
  { ASSERT_EQ(CreateDir(path), L""); }

// Deletes an empty directory under `path`.
// `path` should NOT have a "\\?\" prefix.
static wstring DeleteDir(wstring path) {
  path = kUncPrefix + path;
  return ReturnEmptyOrError(::RemoveDirectoryW(path.c_str()),
                            L"RemoveDirectoryW", path);
}

// Asserts that the empty directory under `path` can be deleted.
// This is a macro so the assertions will have the correct line number.
#define DELETE_DIR(/* const wstring& */ path) \
  { ASSERT_EQ(DeleteDir(path), L""); }

// Appends a file name segment with ".bat" extension to `result`.
// `length` specifies how long the segment may be, and it includes the "\" at
// the beginning. `length` must be in [6..13], so the shortest segment is
// "\a.bat", the longest is "\abcdefgh.bat".
// For example APPEND_FILE_SEGMENT(8, result) will append "\abc.bat" to
// `result`.
// This is a macro so the assertions will have the correct line number.
#define APPEND_FILE_SEGMENT(/* size_t */ length, /* wstring* */ result) \
  {                                                                     \
    ASSERT_GE(length, 6);                                               \
    ASSERT_LE(length, 13);                                              \
    *result += wstring(L"\\abcdefgh", length - 4) + L".bat";            \
  }

// Creates subdirectories under `basedir` and sets `result_path` to the deepest.
//
// `basedir` should be a shortened path, without "\\?\" prefix.
// `result_path` will be also a short path under `basedir`.
//
// Every directory in `result_path` will be created. The entire length of this
// path will be exactly `kMaxPath` - 7 (not including null-terminator).
// Just by appending a file name segment between 6 and 8 characters long (i.e.
// "\a.bat", "\ab.bat", or "\abc.bat") the caller can obtain a path that is
// `kMaxPath` - 1 long, or `kMaxPath` long, or `kMaxPath` + 1 long,
// respectively, and cannot be shortened further.
static void CreateShortDirsUnder(wstring basedir, wstring* result_path) {
  ASSERT_LT(basedir.size(), kMaxPath);
  size_t remaining_len = kMaxPath - 1 - basedir.size();
  ASSERT_GE(remaining_len, 6);  // has room for suffix "\a.bat"

  // If `remaining_len` is odd, make it even.
  if (remaining_len % 2) {
    remaining_len -= 3;
    basedir += wstring(L"\\ab");
    CREATE_DIR(basedir);
  }

  // Keep adding 2 chars long segments until we only have 6 chars left.
  while (remaining_len >= 8) {
    remaining_len -= 2;
    basedir += wstring(L"\\a");
    CREATE_DIR(basedir);
  }
  ASSERT_EQ(basedir.size(), kMaxPath - 1 - 6);
  *result_path = basedir;
}

// Deletes `deepest_subdir` and all of its parents below `basedir`.
// `basedir` must be a prefix (ancestor) of `deepest_subdir`. Neither of them
// should have a "\\?\" prefix.
// Every subdirectory connecting `basedir` and `deepest_subdir` must be empty
// except for the single directory child connecting these two nodes. In other
// words it should be possible to remove all directories starting at
// `deepest_subdir` and walking up the tree until `basedir` is reached.
// `basedir` is NOT deleted and it doesn't need to be empty either.
static void DeleteDirsUnder(const wstring& basedir,
                            const wstring& deepest_subdir) {
  // Assert that `deepest_subdir` starts with `basedir`.
  ASSERT_EQ(deepest_subdir.find(basedir), 0);

  // Make a mutable copy of `deepest_subdir`.
  unique_ptr<WCHAR[]> mutable_path(new WCHAR[deepest_subdir.size() + 1]);
  memcpy(mutable_path.get(), deepest_subdir.c_str(),
         deepest_subdir.size() * sizeof(WCHAR));
  mutable_path.get()[deepest_subdir.size()] = 0;

  // Mark the end of the path. We'll keep setting the last directory separator
  // to the null-terminator, thus walking up the directory tree.
  WCHAR* p_end = mutable_path.get() + deepest_subdir.size();

  while (p_end > mutable_path.get() + basedir.size()) {
    DELETE_DIR(mutable_path.get());
    // Walk up one level in the path.
    while (*p_end != '\\') {
      --p_end;
    }
    *p_end = '\0';
  }
}

// Asserts that `str` contains substring `substr`.
// This is a macro so the assertions will have the correct line number.
#define ASSERT_CONTAINS(/* const wstring& */ str, /* const WCHAR* */ substr) \
  {                                                                          \
    ASSERT_NE(str, L"");                                                     \
    ASSERT_NE(str.find(substr), wstring::npos);                              \
  }

// This is a macro so the assertions will have the correct line number.
#define ASSERT_SHORTENING_FAILS(/* const WCHAR* */ input,                  \
                                /* const WCHAR* */ error_msg)              \
  {                                                                        \
    wstring actual;                                                        \
    wstring extended_path;                                                 \
    wstring result(                                                        \
        AsExecutablePathForCreateProcess(input, &actual, &extended_path)); \
    ASSERT_CONTAINS(result, error_msg);                                    \
    ASSERT_EQ(extended_path, L"");                                         \
  }

// This is a macro so the assertions will have the correct line number.
#define ASSERT_SHORTENING_SUCCEEDS(/* const WCHAR* */ input,              \
                                   /* const wstring& */ expected_result)  \
  {                                                                       \
    wstring actual;                                                       \
    wstring extended_path = L"stale";                                     \
    ASSERT_EQ(                                                            \
        AsExecutablePathForCreateProcess(input, &actual, &extended_path), \
        L"");                                                             \
    ASSERT_EQ(actual, expected_result);                                   \
    ASSERT_EQ(extended_path, L"");                                        \
  }

// This is a macro so the assertions will have the correct line number.
#define ASSERT_FALLBACK_SUCCEEDS(/* const WCHAR* */ input)                \
  {                                                                       \
    wstring actual;                                                       \
    wstring extended_path;                                                \
    ASSERT_EQ(                                                            \
        AsExecutablePathForCreateProcess(input, &actual, &extended_path), \
        L"");                                                             \
    ASSERT_EQ(extended_path, wstring(L"\\\\?\\") + input);                \
    ASSERT_EQ(actual, wstring(L"\"") + input + L"\"");                    \
  }

// This is a macro so the assertions will have the correct line number.
#define ASSERT_BATCH_FALLBACK_SUCCEEDS(/* const WCHAR* */ input)          \
  {                                                                       \
    wstring actual;                                                       \
    wstring extended_path;                                                \
    ASSERT_EQ(                                                            \
        AsExecutablePathForCreateProcess(input, &actual, &extended_path), \
        L"");                                                             \
    ASSERT_EQ(extended_path, wstring(input));                             \
    ASSERT_EQ(actual, wstring(L"\"") + input + L"\"");                    \
  }

TEST(WindowsUtilTest, TestAsExecutablePathForCreateProcessBadInputs) {
  ASSERT_SHORTENING_FAILS(L"", L"should not be empty");
  ASSERT_SHORTENING_FAILS(L"\"cmd.exe\"", L"path should not be quoted");
  ASSERT_SHORTENING_FAILS(L"/dev/null", L"path is absolute without a drive");
  ASSERT_SHORTENING_FAILS(L"/usr/bin/bash", L"path is absolute without a");
  ASSERT_SHORTENING_FAILS(L"foo\\..\\bar.exe", L"path is not normalized");
  ASSERT_SHORTENING_FAILS(L"\\bar.exe", L"path is absolute");

  wstring dummy = L"hello";
  while (dummy.size() < kMaxPath) {
    dummy += dummy;
  }
  dummy += L".exe";
  ASSERT_SHORTENING_FAILS(dummy.c_str(), L"a file name but too long");

  // Relative paths are fine, they are absolutized.
  std::wstring rel(L"foo\\bar.exe");
  std::wstring actual;
  std::wstring extended_path;
  EXPECT_EQ(AsExecutablePathForCreateProcess(rel, &actual, &extended_path),
            L"");
  EXPECT_GT(actual.size(), rel.size());
  EXPECT_EQ(actual.rfind(rel), actual.size() - rel.size() - 1);
}

TEST(WindowsUtilTest, TestAsExecutablePathForCreateProcessConversions) {
  wstring tmpdir;
  GetShortTempDir(&tmpdir);
  wstring short_root;
  CreateShortDirsUnder(tmpdir, &short_root);

  // Assert that we have enough room to append a file name that is just short
  // enough to fit into `kMaxPath` - 1, or one that's just long enough to make
  // the whole path `kMaxPath` long or longer.
  ASSERT_EQ(short_root.size(), kMaxPath - 1 - 6);

  wstring actual;
  wstring error;
  for (size_t i = 0; i < 3; ++i) {
    wstring wfilename = short_root;

    APPEND_FILE_SEGMENT(6 + i, &wfilename);
    ASSERT_EQ(wfilename.size(), kMaxPath - 1 + i);

    // When i=0 then `wfilename` is `kMaxPath` - 1 long, so
    // `AsExecutablePathForCreateProcess` will not attempt to shorten it, and
    // so it also won't notice that the file doesn't exist. If however we pass
    // a non-existent path to CreateProcessW, then it'll fail, so we'll find out
    // about this error in production code.
    // When i>0 then `wfilename` is at least `kMaxPath` long, so
    // `AsExecutablePathForCreateProcess` will attempt to shorten it, but
    // because the file doesn't yet exist, the shortening attempt will fail.
    // For batch files, the fallback returns the native path (without the
    // "\\?\" prefix) because cmd.exe cannot handle extended-length paths.
    if (i > 0) {
      ASSERT_EQ(::GetFileAttributesW(wfilename.c_str()),
                INVALID_FILE_ATTRIBUTES);
      ASSERT_BATCH_FALLBACK_SUCCEEDS(wfilename.c_str());
    }

    // Create the file, now we should be able to shorten it when i=0, but not
    // otherwise.
    CREATE_FILE(wfilename);
    if (i == 0) {
      // The wfilename was short enough.
      ASSERT_SHORTENING_SUCCEEDS(wfilename.c_str(),
                                 wstring(L"\"") + wfilename + L"\"");
    } else {
      // The wfilename was too long to begin with, and it was impossible to
      // shorten any of the segments (since we deliberately created them that
      // way), so shortening failed. Batch files still succeed via the fallback
      // which returns the native path without the "\\?\" prefix.
      ASSERT_BATCH_FALLBACK_SUCCEEDS(wfilename.c_str());
    }
    DELETE_FILE(wfilename);
  }

  // Finally construct a path that can and will be shortened. Just walk up a few
  // levels in `short_root` and create a long file name that can be shortened.
  wstring wshortenable_root = short_root;
  while (wshortenable_root.size() > kMaxPath - 1 - 13) {
    wshortenable_root =
        wshortenable_root.substr(0, wshortenable_root.find_last_of(L'\\'));
  }
  wstring wshortenable = wshortenable_root + wstring(L"\\") +
                         wstring(kMaxPath - wshortenable_root.size(), L'a') +
                         wstring(L".bat");
  ASSERT_GT(wshortenable.size(), kMaxPath);

  // Attempt to shorten. It will fail because the file doesn't exist yet, but
  // batch files still succeed via the fallback (native path, no "\\?\" prefix).
  ASSERT_BATCH_FALLBACK_SUCCEEDS(wshortenable);

  // Create the file so shortening will succeed on volumes with 8.3 short names
  // enabled, or take the batch fallback on volumes without 8.3 short names
  // (such as ReFS Dev Drives and Windows containers).
  CREATE_FILE(wshortenable);
  wstring wshort_probe;
  if (AsShortPath(wshortenable, &wshort_probe).empty()) {
    ASSERT_SHORTENING_SUCCEEDS(
        wshortenable, wstring(L"\"") + wshortenable_root + L"\\AAAAAA~1.BAT\"");
  } else {
    ASSERT_BATCH_FALLBACK_SUCCEEDS(wshortenable);
  }
  DELETE_FILE(wshortenable);

  DeleteDirsUnder(tmpdir, short_root);
}

static void EnsureDeepDirsW(const wstring& root, const wstring& full_dir) {
  ASSERT_EQ(full_dir.find(root), 0);
  size_t pos = root.size();
  while (pos < full_dir.size()) {
    size_t next = full_dir.find(L'\\', pos + 1);
    if (next == wstring::npos) {
      next = full_dir.size();
    }
    wstring unc = wstring(L"\\\\?\\") + full_dir.substr(0, next);
    ASSERT_TRUE(::CreateDirectoryW(unc.c_str(), nullptr) ||
                ::GetLastError() == ERROR_ALREADY_EXISTS);
    pos = next;
  }
}

TEST(WindowsUtilTest, TestJunctionShortenerExplicitBaseAndTieredAnchors) {
  wstring tmpdir;
  GetShortTempDir(&tmpdir);
  const wstring base_j = tmpdir + L"\\js_ob\\_j";
  const wstring bin_dir =
      tmpdir + L"\\js_ob\\execroot\\_main\\bazel-out\\x64_windows-fastbuild\\bin";

  wstring pkg_rel = L"pkg";
  int idx = 0;
  while (bin_dir.size() + 1 + pkg_rel.size() + 24 < MAX_PATH + 4) {
    wchar_t seg[16];
    swprintf(seg, 16, L"\\s%06d", ++idx);
    pkg_rel += seg;
  }
  const wstring pkg_dir = bin_dir + L"\\" + pkg_rel;
  const wstring sibling_dir = bin_dir + L"\\sibling_pkg";
  const wstring bat_file = pkg_dir + L"\\app.bat";
  const wstring rf_dir = bat_file + L".runfiles";
  const wstring rf_main_dir = rf_dir + L"\\_main";

  EnsureDeepDirsW(tmpdir, tmpdir + L"\\js_ob");
  EnsureDeepDirsW(tmpdir, rf_main_dir);
  EnsureDeepDirsW(tmpdir, sibling_dir);
  CREATE_FILE(bat_file);
  CREATE_FILE(rf_dir + L"\\MANIFEST");
  CREATE_FILE(sibling_dir + L"\\dep.js");

  const std::vector<wstring> anchors = {bin_dir, pkg_dir};

  {
    JunctionShortener unconfigured;
    wstring unused;
    EXPECT_NE(unconfigured.ShortenDirectory(rf_main_dir, &unused), L"");
  }

  wstring saved_short_cwd;
  {
    JunctionShortener shortener;
    shortener.Configure(base_j, anchors);

    wstring short_cwd;
    ASSERT_EQ(shortener.ShortenDirectory(rf_main_dir, &short_cwd), L"");
    EXPECT_LT(short_cwd.size(), static_cast<size_t>(MAX_PATH - 4));
    // Placed under explicit `base_j` on the same volume and anchored at Tier 1
    // (`bin_dir`), preserving sibling package access.
    EXPECT_EQ(short_cwd.find(base_j + L"\\p"), 0u);
    const wstring expected_tail = L"\\" + pkg_rel + L"\\app.bat.runfiles\\_main";
    ASSERT_GT(short_cwd.size(), expected_tail.size());
    const wstring j0 =
        short_cwd.substr(0, short_cwd.size() - expected_tail.size());
    EXPECT_NE(::GetFileAttributesW((j0 + L"\\sibling_pkg\\dep.js").c_str()),
              INVALID_FILE_ATTRIBUTES);

    // `ShortenFilePath` and `RewriteIfMapped` reuse `j0`.
    wstring short_bat;
    ASSERT_EQ(shortener.ShortenFilePath(bat_file, &short_bat), L"");
    EXPECT_EQ(short_bat, j0 + L"\\" + pkg_rel + L"\\app.bat");

    wstring rewritten_rf;
    EXPECT_TRUE(shortener.RewriteIfMapped(rf_dir, &rewritten_rf));
    EXPECT_EQ(rewritten_rf, j0 + L"\\" + pkg_rel + L"\\app.bat.runfiles");

    saved_short_cwd = short_cwd;
  }
  // Cleanup unlinked the junction without deleting target files.
  EXPECT_EQ(::GetFileAttributesW(saved_short_cwd.c_str()),
            INVALID_FILE_ATTRIBUTES);
  EXPECT_NE(::GetFileAttributesW((L"\\\\?\\" + bat_file).c_str()),
            INVALID_FILE_ATTRIBUTES);

  // Tighter `max_len` steps cleanly down to Tier 2 (`pkg_dir`) and then the
  // direct-directory fallback (`rf_main_dir`).
  {
    JunctionShortener tier2;
    tier2.Configure(base_j, anchors);
    wstring out2;
    const size_t budget2 = base_j.size() + 20 +
                           wstring(L"\\app.bat.runfiles\\_main").size() + 4;
    ASSERT_EQ(tier2.ShortenDirectory(rf_main_dir, &out2, budget2), L"");
    const wstring tail2 = L"\\app.bat.runfiles\\_main";
    EXPECT_EQ(out2.substr(out2.size() - tail2.size()), tail2);
  }
  {
    JunctionShortener direct_fallback;
    direct_fallback.Configure(base_j, anchors);
    wstring out3;
    const size_t budget3 = base_j.size() + 24;
    ASSERT_EQ(direct_fallback.ShortenDirectory(rf_main_dir, &out3, budget3),
              L"");
    EXPECT_NE(::GetFileAttributesW(out3.c_str()), INVALID_FILE_ATTRIBUTES);
  }

  DELETE_FILE(sibling_dir + L"\\dep.js");
  DELETE_FILE(rf_dir + L"\\MANIFEST");
  DELETE_FILE(bat_file);
  DELETE_DIR(base_j);
  DELETE_DIR(sibling_dir);
  DeleteDirsUnder(tmpdir, rf_main_dir);
}

TEST(WindowsUtilTest, TestAsExecutablePathForCreateProcessFallback) {
  wstring dir = L"c:\\" + wstring(kMaxPath, L'a');

  // A deep, absolute, normalized executable path that can't be shortened (here
  // because it doesn't exist) takes the fallback: `extended_path` gets the
  // extended-length form and `quoted_path` the quoted path.
  ASSERT_FALLBACK_SUCCEEDS(dir + L"\\foo.exe");

  // Batch files (.bat, .cmd) get the fallback with the native path (no "\\?\"
  // prefix) because cmd.exe cannot handle extended-length paths.
  ASSERT_BATCH_FALLBACK_SUCCEEDS(dir + L"\\foo.bat");
  ASSERT_BATCH_FALLBACK_SUCCEEDS(dir + L"\\foo.cmd");
  ASSERT_BATCH_FALLBACK_SUCCEEDS(dir + L"\\foo.BAT");
  ASSERT_BATCH_FALLBACK_SUCCEEDS(dir + L"\\foo.Cmd");

  // A non-normalized path is denied the fallback because the "\\?\" prefix
  // disables path normalization, so "." and ".." would reach the filesystem
  // verbatim instead of being resolved.
  ASSERT_SHORTENING_FAILS(dir + L"\\..\\foo.exe", L"path is not normalized");
}

TEST(WindowsUtilTest, TestIsBatchFile) {
  for (const wchar_t* path :
       {L"foo.bat", L"foo.cmd", L"foo.btm", L"FOO.BAT", L"FOO.CMD", L"FOO.BTM",
        L"c:\\path\\to\\foo.bat", L"c:\\path\\to\\foo.btm", L"foo.bat.",
        L"foo.bat ", L"foo.cmd . "}) {
    EXPECT_TRUE(IsBatchFile(path)) << path;
  }

  for (const wchar_t* path :
       {L"", L"...", L"c:\\foo.bat\\.", L"foo.exe", L"foo.sh", L"bat",
        L"foo.bat.exe", L"cmd.exe", L"cmd"}) {
    EXPECT_FALSE(IsBatchFile(path)) << path;
  }
}

}  // namespace windows
}  // namespace bazel
