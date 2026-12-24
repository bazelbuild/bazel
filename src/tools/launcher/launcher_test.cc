// Copyright 2026 The Bazel Authors. All rights reserved.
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
#include "src/tools/launcher/launcher.h"

#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "src/main/cpp/util/file.h"
#include "src/main/cpp/util/file_platform.h"
#include "src/main/cpp/util/path.h"
#include "src/main/cpp/util/strings.h"
#include "src/tools/launcher/util/data_parser.h"
#include "src/tools/launcher/util/launcher_util.h"

namespace bazel {
namespace launcher {
namespace {

using std::string;
using std::vector;
using std::wstring;

class TestLauncher : public BinaryLauncherBase {
 public:
  TestLauncher(const LaunchDataParser::LaunchInfo& info,
               const wstring& launcher_path, int argc, wchar_t* argv[])
      : BinaryLauncherBase(info, launcher_path, argc, argv) {}

  ExitCode Launch() override { return 0; }
};

wstring GetSelfExePath() {
  wstring buf(0x8000, L'\0');
  DWORD len = ::GetModuleFileNameW(nullptr, &buf[0], buf.size());
  buf.resize(len);
  return buf;
}

string MakeDeepDir(const string& root, const string& leaf) {
  string dir = root;
  // Use 36 short (<= 8 char) segments so GetShortPathNameW cannot shrink the
  // path below MAX_PATH even on NTFS volumes with 8.3 names enabled.
  for (int i = 0; i < 36; ++i) {
    dir = blaze_util::JoinPath(dir, "seg" + std::to_string(100 + i));
  }
  return blaze_util::JoinPath(dir, leaf);
}

LaunchDataParser::LaunchInfo DefaultLaunchInfo() {
  LaunchDataParser::LaunchInfo info;
  info.emplace(WORKSPACE_NAME, L"_main");
  info.emplace(SYMLINK_RUNFILES_ENABLED, L"0");
  return info;
}

TEST(LauncherLongPathTest, LaunchesLongExePathAndPreservesCase) {
  const char* tmp_env = std::getenv("TEST_TMPDIR");
  ASSERT_NE(tmp_env, nullptr);
  const string base = blaze_util::JoinPath(tmp_env, "launcher_long_exe");
  const string deep_exe_dir = MakeDeepDir(base, "MixedCaseBin");
  ASSERT_GT(deep_exe_dir.size(), static_cast<size_t>(MAX_PATH + 40));
  ASSERT_TRUE(blaze_util::MakeDirectories(deep_exe_dir, 0777));

  const wstring self_exe = GetSelfExePath();
  const wstring long_exe = blaze_util::CstringToWstring(
      blaze_util::JoinPath(deep_exe_dir, "HelperTool.exe"));
  ASSERT_TRUE(::CopyFileW(AsAbsoluteWindowsPath(self_exe.c_str()).c_str(),
                          AsAbsoluteWindowsPath(long_exe.c_str()).c_str(),
                          FALSE))
      << ::GetLastError();

  const string probe_file = blaze_util::JoinPath(base, "exe_probe.txt");
  auto info = DefaultLaunchInfo();
  wchar_t arg0[] = L"launcher.exe";
  wchar_t* argv[] = {arg0};
  TestLauncher launcher(info, self_exe, 1, argv);
  ExitCode rc = launcher.LaunchProcess(
      long_exe, {L"--launcher_test_child_probe",
                 blaze_util::CstringToWstring(probe_file)});

  EXPECT_EQ(rc, 37);
  string probe_out;
  ASSERT_TRUE(blaze_util::ReadFile(probe_file, &probe_out));
  EXPECT_NE(probe_out.find("child_ok"), string::npos);
  EXPECT_NE(probe_out.find("MixedCaseBin\\HelperTool.exe"), string::npos)
      << probe_out;

  blaze_util::RemoveRecursively(blaze_util::Path(base));
}

TEST(LauncherLongPathTest, PreservesShortExePathCase) {
  const char* tmp_env = std::getenv("TEST_TMPDIR");
  ASSERT_NE(tmp_env, nullptr);
  const string short_dir = blaze_util::JoinPath(tmp_env, "MixedShortDir");
  ASSERT_TRUE(blaze_util::MakeDirectories(short_dir, 0777));

  const wstring self_exe = GetSelfExePath();
  string forward_slash_exe = blaze_util::JoinPath(short_dir, "ShortTool.exe");
  std::replace(forward_slash_exe.begin(), forward_slash_exe.end(), '\\', '/');
  const wstring short_exe = blaze_util::CstringToWstring(forward_slash_exe);
  ASSERT_TRUE(::CopyFileW(AsAbsoluteWindowsPath(self_exe.c_str()).c_str(),
                          AsAbsoluteWindowsPath(short_exe.c_str()).c_str(),
                          FALSE))
      << ::GetLastError();

  const string probe_file = blaze_util::JoinPath(short_dir, "short_probe.txt");
  auto info = DefaultLaunchInfo();
  wchar_t arg0[] = L"launcher.exe";
  wchar_t* argv[] = {arg0};
  TestLauncher launcher(info, self_exe, 1, argv);
  ExitCode rc = launcher.LaunchProcess(
      short_exe, {L"--launcher_test_child_probe",
                  blaze_util::CstringToWstring(probe_file)});

  EXPECT_EQ(rc, 37);
  string probe_out;
  ASSERT_TRUE(blaze_util::ReadFile(probe_file, &probe_out));
  EXPECT_NE(probe_out.find("MixedShortDir\\ShortTool.exe"), string::npos)
      << probe_out;

  blaze_util::RemoveRecursively(blaze_util::Path(short_dir));
}

TEST(LauncherLongPathTest, LaunchesBareExeFromPath) {
  const wstring self_exe = GetSelfExePath();
  auto info = DefaultLaunchInfo();
  wchar_t arg0[] = L"launcher.exe";
  wchar_t* argv[] = {arg0};
  TestLauncher launcher(info, self_exe, 1, argv);
  ExitCode rc = launcher.LaunchProcess(L"cmd.exe", {L"/c", L"exit /b 19"});
  EXPECT_EQ(rc, 19);
}

// A manifest that sets the code page, like that of Bazel's own java.exe.
const char kUtf8Manifest[] = R"(<?xml version="1.0" encoding="UTF-8"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0"
          xmlns:asmv3="urn:schemas-microsoft-com:asm.v3">
  <assemblyIdentity name="java.exe" version="21.0.1.0"
                    processorArchitecture="X86" type="win32"/>
  <asmv3:application>
    <asmv3:windowsSettings
        xmlns:dpi1="http://schemas.microsoft.com/SMI/2005/WindowsSettings">
      <dpi1:dpiAware>true/PM</dpi1:dpiAware>
      <activeCodePage
          xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings"
          >UTF-8</activeCodePage>
    </asmv3:windowsSettings>
  </asmv3:application>
</assembly>
)";

class LauncherCodePageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* tmp_env = std::getenv("TEST_TMPDIR");
    ASSERT_NE(tmp_env, nullptr);
    base_ = blaze_util::JoinPath(tmp_env, "launcher_code_page");
    ASSERT_TRUE(blaze_util::MakeDirectories(base_, 0777));
  }

  void TearDown() override {
    blaze_util::RemoveRecursively(blaze_util::Path(base_));
  }

  // Copies this test. Its own manifest is in English and sets no code page.
  void CreateExecutable(const wstring& path) {
    const wstring self_exe = GetSelfExePath();
    const wstring copy = AsAbsoluteWindowsPath(path.c_str());
    ASSERT_TRUE(::CopyFileW(AsAbsoluteWindowsPath(self_exe.c_str()).c_str(),
                            copy.c_str(), FALSE))
        << ::GetLastError();
    // Bazel makes its outputs read-only, and CopyFileW keeps that.
    ASSERT_TRUE(::SetFileAttributesW(copy.c_str(), FILE_ATTRIBUTE_NORMAL))
        << ::GetLastError();
  }

  // Sets the manifest for a language, or removes it if `manifest` is null.
  void SetManifest(const wstring& path, LANGID language, const char* manifest) {
    HANDLE update = ::BeginUpdateResourceW(
        AsAbsoluteWindowsPath(path.c_str()).c_str(), FALSE);
    ASSERT_NE(update, nullptr) << ::GetLastError();
    ASSERT_TRUE(::UpdateResourceW(
        update, MAKEINTRESOURCEW(24) /* RT_MANIFEST */, MAKEINTRESOURCEW(1),
        language, const_cast<char*>(manifest),
        manifest == nullptr ? 0 : static_cast<DWORD>(strlen(manifest))))
        << ::GetLastError();
    ASSERT_TRUE(::EndUpdateResourceW(update, FALSE)) << ::GetLastError();
  }

  // Returns the code page that Windows gives to a process of the executable.
  static unsigned int GetProcessCodePage(const wstring& path) {
    wchar_t arg0[] = L"launcher.exe";
    wchar_t* argv[] = {arg0};
    TestLauncher launcher(DefaultLaunchInfo(), GetSelfExePath(), 1, argv);
    return static_cast<unsigned int>(
        launcher.LaunchProcess(path, {L"--launcher_test_ansi_code_page"}));
  }

  static constexpr LANGID kNeutral = MAKELANGID(LANG_NEUTRAL, SUBLANG_NEUTRAL);
  static constexpr LANGID kEnglish =
      MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US);
  static constexpr unsigned int kUtf8 = CP_UTF8;

  string base_;
};

TEST_F(LauncherCodePageTest, UsesSystemCodePageByDefault) {
  const wstring exe = blaze_util::CstringToWstring(base_ + "/system.exe");
  ASSERT_NO_FATAL_FAILURE(CreateExecutable(exe));

  EXPECT_EQ(GetProcessCodePage(exe), ::GetACP());
  EXPECT_EQ(GetAnsiCodePageOf(exe), ::GetACP());
  EXPECT_EQ(GetAnsiCodePageOf(exe + L".missing"), ::GetACP());
}

TEST_F(LauncherCodePageTest, PrefersManifestWithoutLanguage) {
  const wstring exe = blaze_util::CstringToWstring(base_ + "/neutral.exe");
  ASSERT_NO_FATAL_FAILURE(CreateExecutable(exe));
  // The English manifest, which sets no code page, stays.
  ASSERT_NO_FATAL_FAILURE(SetManifest(exe, kNeutral, kUtf8Manifest));

  EXPECT_EQ(GetProcessCodePage(exe), kUtf8);
  EXPECT_EQ(GetAnsiCodePageOf(exe), kUtf8);
}

TEST_F(LauncherCodePageTest, FindsManifestInEnglishOnly) {
  const wstring exe = blaze_util::CstringToWstring(base_ + "/english.exe");
  ASSERT_NO_FATAL_FAILURE(CreateExecutable(exe));
  ASSERT_NO_FATAL_FAILURE(SetManifest(exe, kEnglish, kUtf8Manifest));

  EXPECT_EQ(GetProcessCodePage(exe), kUtf8);
  EXPECT_EQ(GetAnsiCodePageOf(exe), kUtf8);
}

TEST_F(LauncherCodePageTest, TreatsManifestInOtherLanguageLikeWindows) {
  const wstring exe = blaze_util::CstringToWstring(base_ + "/other.exe");
  ASSERT_NO_FATAL_FAILURE(CreateExecutable(exe));
  ASSERT_NO_FATAL_FAILURE(SetManifest(exe, kEnglish, nullptr));
  // Most likely not a language of the user or the system, which are the ones
  // that CreateActCtxW is documented to try.
  ASSERT_NO_FATAL_FAILURE(
      SetManifest(exe, MAKELANGID(LANG_WELSH, SUBLANG_DEFAULT), kUtf8Manifest));

  EXPECT_EQ(GetAnsiCodePageOf(exe), GetProcessCodePage(exe));
}

TEST_F(LauncherCodePageTest, ReadsManifestOfLongExePath) {
  const string dir = MakeDeepDir(base_, "bin");
  ASSERT_GT(dir.size(), static_cast<size_t>(MAX_PATH));
  ASSERT_TRUE(blaze_util::MakeDirectories(dir, 0777));
  // The paths in a runfiles manifest have forward slashes.
  string path = blaze_util::JoinPath(dir, "java.exe");
  std::replace(path.begin(), path.end(), '\\', '/');
  const wstring exe = blaze_util::CstringToWstring(path);
  // BeginUpdateResourceW isn't documented to support long paths.
  const wstring short_exe = blaze_util::CstringToWstring(base_ + "/short.exe");
  ASSERT_NO_FATAL_FAILURE(CreateExecutable(short_exe));
  ASSERT_NO_FATAL_FAILURE(SetManifest(short_exe, kNeutral, kUtf8Manifest));
  ASSERT_TRUE(::CopyFileW(AsAbsoluteWindowsPath(short_exe.c_str()).c_str(),
                          AsAbsoluteWindowsPath(exe.c_str()).c_str(), FALSE))
      << ::GetLastError();

  EXPECT_EQ(GetProcessCodePage(exe), kUtf8);
  EXPECT_EQ(GetAnsiCodePageOf(exe), kUtf8);
}

}  // namespace
}  // namespace launcher
}  // namespace bazel

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--launcher_test_ansi_code_page") {
      return ::GetACP();
    }
    if (std::string(argv[i]) == "--launcher_test_child_probe") {
      const char* out_path = (i + 1 < argc) ? argv[i + 1] : "probe.txt";
      std::ofstream out(out_path, std::ios::out | std::ios::trunc);
      out << "child_ok\n" << argv[0] << "\n";
      out.close();
      return out.good() ? 37 : 99;
    }
  }
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
