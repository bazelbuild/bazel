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

TEST(LauncherManifestTest, ResolvesNonAsciiAndEscapedKeys) {
  const char* tmp_env = std::getenv("TEST_TMPDIR");
  ASSERT_NE(tmp_env, nullptr);
  const string manifest = blaze_util::JoinPath(tmp_env, "MANIFEST");
  ASSERT_TRUE(
      blaze_util::WriteFile("_main/caf\xc3\xa9.jar C:/out dir/caf\xc3\xa9.jar\n"
                            " _main/a\\sb\\bc.jar C:/out dir/a b\\bc.jar\n"
                            "_main/plain.jar C:/out dir/plain.jar\n",
                            manifest, 0644));

  wstring old_manifest;
  const bool had_manifest = GetEnv(L"RUNFILES_MANIFEST_FILE", &old_manifest);
  ASSERT_TRUE(SetEnv(L"RUNFILES_MANIFEST_FILE",
                     blaze_util::CstringToWstring(manifest)));
  auto info = DefaultLaunchInfo();
  wchar_t arg0[] = L"launcher.exe";
  wchar_t* argv[] = {arg0};
  TestLauncher launcher(info, GetSelfExePath(), 1, argv);
  ::SetEnvironmentVariableW(L"RUNFILES_MANIFEST_FILE",
                            had_manifest ? old_manifest.c_str() : nullptr);

  EXPECT_EQ(launcher.Rlocation(L"_main/caf\u00e9.jar", true),
            L"C:/out dir/caf\u00e9.jar");
  EXPECT_EQ(launcher.Rlocation(L"_main/a b\\c.jar", true),
            L"C:/out dir/a b\\c.jar");
  EXPECT_EQ(launcher.Rlocation(L"_main/plain.jar", true),
            L"C:/out dir/plain.jar");
}

}  // namespace
}  // namespace launcher
}  // namespace bazel

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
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
