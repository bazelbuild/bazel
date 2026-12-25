// Copyright 2018 The Bazel Authors. All rights reserved.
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

// Tests for the Windows implementation of the test wrapper.

#include <windows.h>

#include <algorithm>
#include <vector>

#include "gtest/gtest.h"
#include "src/main/cpp/util/path_platform.h"
#include "src/main/native/windows/file.h"
#include "src/main/native/windows/util.h"
#include "src/test/cpp/util/windows_test_util.h"
#include "third_party/ijar/common.h"
#include "third_party/ijar/zip.h"
#include "tools/test/windows/tw.h"

#if !defined(_WIN32) && !defined(__CYGWIN__)
#error("This test should only be run on Windows")
#endif  // !defined(_WIN32) && !defined(__CYGWIN__)

namespace {

using bazel::tools::test_wrapper::FileInfo;
using bazel::tools::test_wrapper::IFStream;
using bazel::tools::test_wrapper::ZipEntryPaths;
using bazel::tools::test_wrapper::testing::TestOnly_AsMixedPath;
using bazel::tools::test_wrapper::testing::TestOnly_CdataEncode;
using bazel::tools::test_wrapper::testing::TestOnly_CreateIFStream;
using bazel::tools::test_wrapper::testing::TestOnly_CreateTee;
using bazel::tools::test_wrapper::testing::
    TestOnly_CreateUndeclaredOutputsAnnotations;
using bazel::tools::test_wrapper::testing::
    TestOnly_CreateUndeclaredOutputsManifest;
using bazel::tools::test_wrapper::testing::TestOnly_CreateZip;
using bazel::tools::test_wrapper::testing::TestOnly_GetEnv;
using bazel::tools::test_wrapper::testing::TestOnly_GetFileListRelativeTo;
using bazel::tools::test_wrapper::testing::TestOnly_GetMimeType;
using bazel::tools::test_wrapper::testing::TestOnly_ToZipEntryPaths;

class TestWrapperWindowsTest : public ::testing::Test {
 public:
  void SetUp() override {
    SetEnvironmentVariableW(L"BAZEL_TEST_STATUS", nullptr);
  }

  void TearDown() override {
    SetEnvironmentVariableW(L"BAZEL_TEST_STATUS", nullptr);
    blaze_util::DeleteAllUnder(blaze_util::GetTestTmpDirW());
  }
};

void GetTestTmpdir(std::wstring* result, int line) {
  EXPECT_TRUE(TestOnly_GetEnv(L"TEST_TMPDIR", result))
      << __FILE__ << "(" << line << "): assertion failed here";
  ASSERT_GT(result->size(), 0)
      << __FILE__ << "(" << line << "): assertion failed here";
  std::replace(result->begin(), result->end(), L'/', L'\\');
  if (!bazel::windows::HasUncPrefix(result->c_str())) {
    *result = L"\\\\?\\" + *result;
  }
}

void CreateJunction(const std::wstring& name, const std::wstring& target,
                    int line) {
  std::wstring wname;
  std::wstring wtarget;
  EXPECT_TRUE(blaze_util::AsWindowsPath(name, &wname, nullptr))
      << __FILE__ << "(" << line << "): assertion failed here";
  EXPECT_TRUE(blaze_util::AsWindowsPath(target, &wtarget, nullptr))
      << __FILE__ << "(" << line << "): assertion failed here";
  EXPECT_EQ(bazel::windows::CreateJunction(wname, wtarget, nullptr),
            bazel::windows::CreateJunctionResult::kSuccess)
      << __FILE__ << "(" << line << "): assertion failed here";
}

void CompareFileInfos(std::vector<FileInfo> actual,
                      std::vector<FileInfo> expected, int line) {
  ASSERT_EQ(actual.size(), expected.size())
      << __FILE__ << "(" << line << "): assertion failed here";
  std::sort(actual.begin(), actual.end(),
            [](const FileInfo& a, const FileInfo& b) {
              return a.RelativePath() > b.RelativePath();
            });
  std::sort(expected.begin(), expected.end(),
            [](const FileInfo& a, const FileInfo& b) {
              return a.RelativePath() > b.RelativePath();
            });
  for (std::vector<FileInfo>::size_type i = 0; i < actual.size(); ++i) {
    ASSERT_EQ(actual[i].RelativePath(), expected[i].RelativePath())
        << __FILE__ << "(" << line << "): assertion failed here; index: " << i;
    ASSERT_EQ(actual[i].Size(), expected[i].Size())
        << __FILE__ << "(" << line << "): assertion failed here; index: " << i;
    ASSERT_EQ(actual[i].IsDirectory(), expected[i].IsDirectory())
        << __FILE__ << "(" << line << "): assertion failed here; index: " << i;
  }
}

// According to this StackOverflow post [1] `const` modifies what's on its
// *left*, and "const char" is equivalent to "char const".
// `ZipBuilder::EstimateSize`'s argument type is "char const* const*" meaning a
// mutable array (right *) of const pointers (left *) to const data (char).
//
// [1] https://stackoverflow.com/a/8091846/7778502
void CompareZipEntryPaths(char const* const* actual,
                          std::vector<const char*> expected, int line) {
  for (int i = 0; i < expected.size(); ++i) {
    EXPECT_NE(actual[i], nullptr)
        << __FILE__ << "(" << line << "): assertion failed here";
    EXPECT_EQ(std::string(actual[i]), std::string(expected[i]))
        << __FILE__ << "(" << line << "): assertion failed here";
  }
  EXPECT_EQ(actual[expected.size()], nullptr)
      << __FILE__ << "(" << line << "): assertion failed here; value was ("
      << actual[expected.size()] << ")";
}

#define GET_TEST_TMPDIR(result) GetTestTmpdir(result, __LINE__)
#define CREATE_JUNCTION(name, target) CreateJunction(name, target, __LINE__)
#define COMPARE_FILE_INFOS(actual, expected) \
  CompareFileInfos(actual, expected, __LINE__)
#define COMPARE_ZIP_ENTRY_PATHS(actual, expected) \
  CompareZipEntryPaths(actual, expected, __LINE__)

#define TOSTRING1(x) #x
#define TOSTRING(x) TOSTRING1(x)
#define TOWSTRING1(x) L##x
#define TOWSTRING(x) TOWSTRING1(x)
#define WLINE TOWSTRING(TOSTRING(__LINE__))

HANDLE FopenRead(const std::wstring& unc_path) {
  return CreateFileW(unc_path.c_str(), GENERIC_READ,
                     FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

HANDLE FopenContents(const wchar_t* wline, const char* contents, DWORD size) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);
  std::wstring filename = tmpdir + L"\\tmp" + wline;
  EXPECT_TRUE(blaze_util::CreateDummyFile(filename, contents, size));
  return FopenRead(filename);
}

HANDLE FopenContents(const wchar_t* wline, const char* contents) {
  return FopenContents(wline, contents, strlen(contents));
}

TEST_F(TestWrapperWindowsTest, TestGetFileListRelativeTo) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);

  // Create a directory structure to parse.
  std::wstring root = tmpdir + L"\\tmp" + WLINE;
  EXPECT_TRUE(CreateDirectoryW(root.c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\foo").c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\foo\\sub").c_str(), nullptr));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\sub\\file1", ""));
  EXPECT_TRUE(
      blaze_util::CreateDummyFile(root + L"\\foo\\sub\\file2", "hello"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\file1", "foo"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\file2", "foobar"));
  CREATE_JUNCTION(root + L"\\foo\\junc", root + L"\\foo\\sub");

  // Assert traversal of "root" -- should include all files, and also traverse
  // the junction.
  std::vector<FileInfo> actual;
  ASSERT_TRUE(TestOnly_GetFileListRelativeTo(root, &actual));

  std::vector<FileInfo> expected = {FileInfo(L"foo"),
                                    FileInfo(L"foo\\sub"),
                                    FileInfo(L"foo\\sub\\file1", 0),
                                    FileInfo(L"foo\\sub\\file2", 5),
                                    FileInfo(L"foo\\file1", 3),
                                    FileInfo(L"foo\\file2", 6),
                                    FileInfo(L"foo\\junc"),
                                    FileInfo(L"foo\\junc\\file1", 0),
                                    FileInfo(L"foo\\junc\\file2", 5)};
  COMPARE_FILE_INFOS(actual, expected);

  // Assert traversal of "foo" -- should include all files, but now with paths
  // relative to "foo".
  actual.clear();
  ASSERT_TRUE(
      TestOnly_GetFileListRelativeTo((root + L"\\foo").c_str(), &actual));

  expected = {FileInfo(L"sub"),
              FileInfo(L"sub\\file1", 0),
              FileInfo(L"sub\\file2", 5),
              FileInfo(L"file1", 3),
              FileInfo(L"file2", 6),
              FileInfo(L"junc"),
              FileInfo(L"junc\\file1", 0),
              FileInfo(L"junc\\file2", 5)};
  COMPARE_FILE_INFOS(actual, expected);

  // Assert traversal limited to the current directory (depth of 0).
  actual.clear();
  ASSERT_TRUE(TestOnly_GetFileListRelativeTo(root, &actual, 0));
  expected = {FileInfo(L"foo")};
  COMPARE_FILE_INFOS(actual, expected);

  // Assert traversal limited to depth of 1.
  actual.clear();
  ASSERT_TRUE(TestOnly_GetFileListRelativeTo(root, &actual, 1));
  expected = {FileInfo(L"foo"), FileInfo(L"foo\\sub"),
              FileInfo(L"foo\\file1", 3), FileInfo(L"foo\\file2", 6),
              FileInfo(L"foo\\junc")};
  COMPARE_FILE_INFOS(actual, expected);
}

TEST_F(TestWrapperWindowsTest, TestToZipEntryPaths) {
  // Pretend we already acquired a file list. The files don't have to exist.
  std::wstring root = L"c:\\nul\\root";
  std::vector<FileInfo> files = {FileInfo(L"foo"),
                                 FileInfo(L"foo\\sub"),
                                 FileInfo(L"foo\\sub\\file1", 0),
                                 FileInfo(L"foo\\sub\\file2", 5),
                                 FileInfo(L"foo\\file1", 3),
                                 FileInfo(L"foo\\file2", 6),
                                 FileInfo(L"foo\\junc"),
                                 FileInfo(L"foo\\junc\\file1", 0),
                                 FileInfo(L"foo\\junc\\file2", 5)};

  ZipEntryPaths actual;
  ASSERT_TRUE(TestOnly_ToZipEntryPaths(root, files, &actual));
  ASSERT_EQ(actual.Size(), 9);

  std::vector<const char*> expected_abs_paths = {
      "c:/nul/root/foo/",          "c:/nul/root/foo/sub/",
      "c:/nul/root/foo/sub/file1", "c:/nul/root/foo/sub/file2",
      "c:/nul/root/foo/file1",     "c:/nul/root/foo/file2",
      "c:/nul/root/foo/junc/",     "c:/nul/root/foo/junc/file1",
      "c:/nul/root/foo/junc/file2"};
  COMPARE_ZIP_ENTRY_PATHS(actual.AbsPathPtrs(), expected_abs_paths);

  std::vector<const char*> expected_entry_paths = {
      "foo/",      "foo/sub/",  "foo/sub/file1",  "foo/sub/file2", "foo/file1",
      "foo/file2", "foo/junc/", "foo/junc/file1", "foo/junc/file2"};
  COMPARE_ZIP_ENTRY_PATHS(actual.EntryPathPtrs(), expected_entry_paths);
}

TEST_F(TestWrapperWindowsTest, TestToZipEntryPathsLongPathRoot) {
  // Pretend we already acquired a file list. The files don't have to exist.
  // Assert that the root is allowed to have the `\\?\` prefix, but the zip
  // entry paths won't have it.
  std::wstring root = L"\\\\?\\c:\\nul\\unc";
  std::vector<FileInfo> files = {FileInfo(L"foo"),
                                 FileInfo(L"foo\\sub"),
                                 FileInfo(L"foo\\sub\\file1", 0),
                                 FileInfo(L"foo\\sub\\file2", 5),
                                 FileInfo(L"foo\\file1", 3),
                                 FileInfo(L"foo\\file2", 6),
                                 FileInfo(L"foo\\junc"),
                                 FileInfo(L"foo\\junc\\file1", 0),
                                 FileInfo(L"foo\\junc\\file2", 5)};

  ZipEntryPaths actual;
  ASSERT_TRUE(TestOnly_ToZipEntryPaths(root, files, &actual));
  ASSERT_EQ(actual.Size(), 9);

  std::vector<const char*> expected_abs_paths = {
      "c:/nul/unc/foo/",          "c:/nul/unc/foo/sub/",
      "c:/nul/unc/foo/sub/file1", "c:/nul/unc/foo/sub/file2",
      "c:/nul/unc/foo/file1",     "c:/nul/unc/foo/file2",
      "c:/nul/unc/foo/junc/",     "c:/nul/unc/foo/junc/file1",
      "c:/nul/unc/foo/junc/file2"};
  COMPARE_ZIP_ENTRY_PATHS(actual.AbsPathPtrs(), expected_abs_paths);

  std::vector<const char*> expected_entry_paths = {
      "foo/",      "foo/sub/",  "foo/sub/file1",  "foo/sub/file2", "foo/file1",
      "foo/file2", "foo/junc/", "foo/junc/file1", "foo/junc/file2"};
  COMPARE_ZIP_ENTRY_PATHS(actual.EntryPathPtrs(), expected_entry_paths);
}

class InMemoryExtractor : public devtools_ijar::ZipExtractorProcessor {
 public:
  struct ExtractedFile {
    std::string path;
    std::unique_ptr<devtools_ijar::u1[]> data;
    size_t size;
  };

  InMemoryExtractor(std::vector<ExtractedFile>* extracted)
      : extracted_(extracted) {}

  bool Accept(const char* filename, const devtools_ijar::u4 attr) override {
    return true;
  }

  void Process(const char* filename, const devtools_ijar::u4 attr,
               const devtools_ijar::u1* data, const size_t size) override {
    extracted_->push_back({});
    extracted_->back().path = filename;
    if (size > 0) {
      extracted_->back().data.reset(new devtools_ijar::u1[size]);
      memcpy(extracted_->back().data.get(), data, size);
    }
    extracted_->back().size = size;
  }

 private:
  std::vector<ExtractedFile>* extracted_;
};

TEST_F(TestWrapperWindowsTest, TestCreateZip) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);

  // Create a directory structure to archive.
  std::wstring root = tmpdir + L"\\tmp" + WLINE;
  EXPECT_TRUE(CreateDirectoryW(root.c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\foo").c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\foo\\sub").c_str(), nullptr));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\sub\\file1", ""));
  EXPECT_TRUE(
      blaze_util::CreateDummyFile(root + L"\\foo\\sub\\file2", "hello"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\file1", "foo"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\file2", "foobar"));
  CREATE_JUNCTION(root + L"\\foo\\junc", root + L"\\foo\\sub");

  std::vector<FileInfo> file_list = {FileInfo(L"foo"),
                                     FileInfo(L"foo\\sub"),
                                     FileInfo(L"foo\\sub\\file1", 0),
                                     FileInfo(L"foo\\sub\\file2", 5),
                                     FileInfo(L"foo\\file1", 3),
                                     FileInfo(L"foo\\file2", 6),
                                     FileInfo(L"foo\\junc"),
                                     FileInfo(L"foo\\junc\\file1", 0),
                                     FileInfo(L"foo\\junc\\file2", 5)};

  ASSERT_TRUE(TestOnly_CreateZip(root, file_list, root + L"\\x.zip"));

  std::string zip_path;
  EXPECT_TRUE(TestOnly_AsMixedPath(root + L"\\x.zip", &zip_path));

  // Extract the zip file into memory to verify its contents.
  std::vector<InMemoryExtractor::ExtractedFile> extracted;
  InMemoryExtractor extractor(&extracted);
  std::unique_ptr<devtools_ijar::ZipExtractor> zip(
      devtools_ijar::ZipExtractor::Create(zip_path.c_str(), &extractor));
  EXPECT_NE(zip.get(), nullptr);
  EXPECT_EQ(zip->ProcessAll(), 0);

  EXPECT_EQ(extracted.size(), 9);

  EXPECT_EQ(extracted[0].path, std::string("foo/"));
  EXPECT_EQ(extracted[1].path, std::string("foo/sub/"));
  EXPECT_EQ(extracted[2].path, std::string("foo/sub/file1"));
  EXPECT_EQ(extracted[3].path, std::string("foo/sub/file2"));
  EXPECT_EQ(extracted[4].path, std::string("foo/file1"));
  EXPECT_EQ(extracted[5].path, std::string("foo/file2"));
  EXPECT_EQ(extracted[6].path, std::string("foo/junc/"));
  EXPECT_EQ(extracted[7].path, std::string("foo/junc/file1"));
  EXPECT_EQ(extracted[8].path, std::string("foo/junc/file2"));

  EXPECT_EQ(extracted[0].size, 0);
  EXPECT_EQ(extracted[1].size, 0);
  EXPECT_EQ(extracted[2].size, 0);
  EXPECT_EQ(extracted[3].size, 5);
  EXPECT_EQ(extracted[4].size, 3);
  EXPECT_EQ(extracted[5].size, 6);
  EXPECT_EQ(extracted[6].size, 0);
  EXPECT_EQ(extracted[7].size, 0);
  EXPECT_EQ(extracted[8].size, 5);

  EXPECT_EQ(memcmp(extracted[3].data.get(), "hello", 5), 0);
  EXPECT_EQ(memcmp(extracted[4].data.get(), "foo", 3), 0);
  EXPECT_EQ(memcmp(extracted[5].data.get(), "foobar", 6), 0);
  EXPECT_EQ(memcmp(extracted[8].data.get(), "hello", 5), 0);
}

TEST_F(TestWrapperWindowsTest, TestGetMimeType) {
  // As of 2018-11-08, TestOnly_GetMimeType looks up the MIME type from the
  // registry under `HKCR\<extension>\Content Type`, e.g.
  // 'HKCR\.bmp\Content Type`.
  // Bazel's CI machines run Windows Server 2016 Core, whose registry contains
  // the Content Type for .ico and .bmp but not for common types such as .txt,
  // hence the file types we choose to test for.
  EXPECT_EQ(TestOnly_GetMimeType("foo.ico"), std::string("image/x-icon"));
  EXPECT_EQ(TestOnly_GetMimeType("foo.bmp"), std::string("image/bmp"));
  EXPECT_EQ(TestOnly_GetMimeType("foo"),
            std::string("application/octet-stream"));
}

TEST_F(TestWrapperWindowsTest, TestUndeclaredOutputsManifest) {
  // Pretend we already acquired a file list. The files don't have to exist.
  // Assert that the root is allowed to have the `\\?\` prefix, but the zip
  // entry paths won't have it.
  std::vector<FileInfo> files = {FileInfo(L"foo"),
                                 FileInfo(L"foo\\sub"),
                                 FileInfo(L"foo\\sub\\file1.ico", 0),
                                 FileInfo(L"foo\\sub\\file2.bmp", 5),
                                 FileInfo(L"foo\\file2", 6)};

  std::string content;
  ASSERT_TRUE(TestOnly_CreateUndeclaredOutputsManifest(files, &content));
  ASSERT_EQ(content, std::string("foo/sub/file1.ico\t0\timage/x-icon\n"
                                 "foo/sub/file2.bmp\t5\timage/bmp\n"
                                 "foo/file2\t6\tapplication/octet-stream\n"));
}

TEST_F(TestWrapperWindowsTest, TestCreateUndeclaredOutputsAnnotations) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);

  // Create a directory structure to parse.
  std::wstring root = tmpdir + L"\\tmp" + WLINE;
  EXPECT_TRUE(CreateDirectoryW(root.c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\foo").c_str(), nullptr));
  EXPECT_TRUE(CreateDirectoryW((root + L"\\bar.part").c_str(), nullptr));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\a.part", "Hello a"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\a.pb", "Proto a"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\b.txt", "Hello b"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\c.part", "Hello c"));
  EXPECT_TRUE(blaze_util::CreateDummyFile(root + L"\\foo\\d.part", "Hello d"));
  EXPECT_TRUE(
      blaze_util::CreateDummyFile(root + L"\\bar.part\\e.part", "Hello e"));

  std::wstring annot = root + L"\\x.annot";
  ASSERT_TRUE(TestOnly_CreateUndeclaredOutputsAnnotations(root, annot));

  HANDLE h = FopenRead(annot);
  ASSERT_NE(h, INVALID_HANDLE_VALUE);
  char content[100];
  DWORD read;
  bool success = ReadFile(h, content, 100, &read, nullptr) != FALSE;
  CloseHandle(h);
  EXPECT_TRUE(success);
  ASSERT_EQ(std::string(content, read), std::string("Hello aHello c"));
}

TEST_F(TestWrapperWindowsTest, TestTee) {
  HANDLE read1_h, write1_h;
  EXPECT_TRUE(CreatePipe(&read1_h, &write1_h, nullptr, 0));
  bazel::windows::AutoHandle read1(read1_h), write1(write1_h);
  HANDLE read2_h, write2_h;
  EXPECT_TRUE(CreatePipe(&read2_h, &write2_h, nullptr, 0));
  bazel::windows::AutoHandle read2(read2_h), write2(write2_h);
  HANDLE read3_h, write3_h;
  EXPECT_TRUE(CreatePipe(&read3_h, &write3_h, nullptr, 0));
  bazel::windows::AutoHandle read3(read3_h), write3(write3_h);

  std::unique_ptr<bazel::tools::test_wrapper::Tee> tee;
  EXPECT_TRUE(TestOnly_CreateTee(&read1, &write2, &write3, &tee));

  DWORD written, read;
  char content[100];

  EXPECT_TRUE(WriteFile(write1, "hello", 5, &written, nullptr));
  EXPECT_EQ(written, 5);
  EXPECT_TRUE(ReadFile(read2, content, 100, &read, nullptr));
  EXPECT_EQ(read, 5);
  EXPECT_EQ(std::string(content, read), "hello");
  EXPECT_TRUE(ReadFile(read3, content, 100, &read, nullptr));
  EXPECT_EQ(read, 5);
  EXPECT_EQ(std::string(content, read), "hello");

  EXPECT_TRUE(WriteFile(write1, "foo", 3, &written, nullptr));
  EXPECT_EQ(written, 3);
  EXPECT_TRUE(ReadFile(read2, content, 100, &read, nullptr));
  EXPECT_EQ(read, 3);
  EXPECT_EQ(std::string(content, read), "foo");
  EXPECT_TRUE(ReadFile(read3, content, 100, &read, nullptr));
  EXPECT_EQ(read, 3);
  EXPECT_EQ(std::string(content, read), "foo");

  write1 = INVALID_HANDLE_VALUE;  // closes handle so the Tee thread can exit
}

TEST_F(TestWrapperWindowsTest, TestTeeStreamsRemainingDataOnDestruction) {
  HANDLE read1_h, write1_h;
  EXPECT_TRUE(CreatePipe(&read1_h, &write1_h, nullptr, 0));
  bazel::windows::AutoHandle read1(read1_h), write1(write1_h);
  HANDLE read2_h, write2_h;
  EXPECT_TRUE(CreatePipe(&read2_h, &write2_h, nullptr, 0));
  bazel::windows::AutoHandle read2(read2_h), write2(write2_h);
  HANDLE read3_h, write3_h;
  EXPECT_TRUE(CreatePipe(&read3_h, &write3_h, nullptr, 0));
  bazel::windows::AutoHandle read3(read3_h), write3(write3_h);

  std::unique_ptr<bazel::tools::test_wrapper::Tee> tee;
  EXPECT_TRUE(TestOnly_CreateTee(&read1, &write2, &write3, &tee));

  DWORD written, read;
  char content[100];

  EXPECT_TRUE(WriteFile(write1, "hello", 5, &written, nullptr));
  EXPECT_EQ(written, 5);
  write1 = INVALID_HANDLE_VALUE;
  tee.reset();

  EXPECT_TRUE(ReadFile(read2, content, 100, &read, nullptr));
  EXPECT_EQ(std::string(content, read), "hello");
  EXPECT_TRUE(ReadFile(read3, content, 100, &read, nullptr));
  EXPECT_EQ(std::string(content, read), "hello");
}

TEST_F(TestWrapperWindowsTest, TestTeeStopsReadingOnDestructionAfterTimeout) {
  HANDLE read1_h, write1_h;
  EXPECT_TRUE(CreatePipe(&read1_h, &write1_h, nullptr, 0));
  bazel::windows::AutoHandle read1(read1_h), write1(write1_h);
  HANDLE read2_h, write2_h;
  EXPECT_TRUE(CreatePipe(&read2_h, &write2_h, nullptr, 0));
  bazel::windows::AutoHandle read2(read2_h), write2(write2_h);
  HANDLE read3_h, write3_h;
  EXPECT_TRUE(CreatePipe(&read3_h, &write3_h, nullptr, 0));
  bazel::windows::AutoHandle read3(read3_h), write3(write3_h);

  std::unique_ptr<bazel::tools::test_wrapper::Tee> tee;
  EXPECT_TRUE(TestOnly_CreateTee(&read1, &write2, &write3, &tee));

  // write1 stays open, so the Tee thread blocks in ReadFile until canceled.
  ULONGLONG start = GetTickCount64();
  tee.reset();
  ULONGLONG elapsed_msec = GetTickCount64() - start;
  EXPECT_GE(elapsed_msec, 4500u);
  EXPECT_LT(elapsed_msec, 8000u);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterTestcaseHasClassname) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);
  std::wstring test_log = tmpdir + L"\\test.log";
  std::wstring test_xml = tmpdir + L"\\test.xml";
  ASSERT_TRUE(blaze_util::CreateDummyFile(test_log, ""));

  wchar_t program[] = L"xml_writer";
  wchar_t duration[] = L"1";
  wchar_t exit_code[] = L"0";
  wchar_t* argv[] = {program, &test_log[0], &test_xml[0], duration, exit_code};
  ASSERT_EQ(bazel::tools::test_wrapper::XmlWriterMain(5, argv), 0);

  HANDLE h = FopenRead(test_xml);
  ASSERT_NE(h, INVALID_HANDLE_VALUE);
  char content[4096];
  DWORD read;
  ASSERT_TRUE(ReadFile(h, content, sizeof(content), &read, nullptr));
  CloseHandle(h);
  std::string xml(content, read);
  const auto testcase = xml.find("<testcase ");
  ASSERT_NE(testcase, std::string::npos);
  EXPECT_LT(xml.find(" classname=\"\"", testcase), xml.find('>', testcase));
}

void RunXmlWriterAndRead(const wchar_t* duration_str,
                         const wchar_t* exit_code_str,
                         const wchar_t* status_env, std::string* xml_out) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);
  std::wstring test_log = tmpdir + L"\\test.log";
  std::wstring test_xml = tmpdir + L"\\test.xml";
  ASSERT_TRUE(blaze_util::CreateDummyFile(test_log, ""));
  if (status_env != nullptr) {
    ASSERT_NE(SetEnvironmentVariableW(L"BAZEL_TEST_STATUS", status_env), 0);
  } else {
    SetEnvironmentVariableW(L"BAZEL_TEST_STATUS", nullptr);
  }

  wchar_t program[] = L"xml_writer";
  std::wstring duration(duration_str);
  std::wstring exit_code(exit_code_str);
  wchar_t* argv[] = {program, &test_log[0], &test_xml[0], &duration[0],
                     &exit_code[0]};
  ASSERT_EQ(bazel::tools::test_wrapper::XmlWriterMain(5, argv), 0);

  HANDLE h = FopenRead(test_xml);
  ASSERT_NE(h, INVALID_HANDLE_VALUE);
  char content[4096];
  DWORD read;
  ASSERT_TRUE(ReadFile(h, content, sizeof(content), &read, nullptr));
  CloseHandle(h);
  *xml_out = std::string(content, read);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterFallbackDefaultPassed) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(RunXmlWriterAndRead(L"1", L"0", nullptr, &xml));
  const auto properties = xml.find("<properties>");
  const auto testcase = xml.find("<testcase ");
  ASSERT_NE(properties, std::string::npos);
  ASSERT_NE(testcase, std::string::npos);
  EXPECT_LT(properties, testcase);
  EXPECT_NE(xml.find("errors=\"0\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.xml.generator\""
                     " value=\"fallback\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\" value=\"PASSED\"/>"),
            std::string::npos);
  EXPECT_EQ(xml.find("<error "), std::string::npos);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterFallbackDefaultFailed) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(RunXmlWriterAndRead(L"1", L"1", nullptr, &xml));
  EXPECT_NE(xml.find("errors=\"1\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.xml.generator\""
                     " value=\"fallback\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\" value=\"FAILED\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<error message=\"exited with error code 1\"></error>"),
            std::string::npos);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterFallbackTimeoutMetadata) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(RunXmlWriterAndRead(L"60", L"142", L"TIMEOUT", &xml));
  EXPECT_NE(xml.find("errors=\"1\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.xml.generator\""
                     " value=\"fallback\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\""
                     " value=\"TIMEOUT\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<error message=\"exited with error code 142\""
                     " type=\"timeout\"></error>"),
            std::string::npos);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterFallbackTimeoutZeroExitCode) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(RunXmlWriterAndRead(L"60", L"0", L"TIMEOUT", &xml));
  EXPECT_NE(xml.find("errors=\"1\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\""
                     " value=\"TIMEOUT\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<error message=\"timed out\" type=\"timeout\"></error>"),
            std::string::npos);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterFallbackFailedZeroExitCode) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(RunXmlWriterAndRead(L"1", L"0", L"FAILED", &xml));
  EXPECT_NE(xml.find("errors=\"1\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\" value=\"FAILED\"/>"),
            std::string::npos);
  EXPECT_NE(xml.find("<error message=\"test failed (FAILED)\"></error>"),
            std::string::npos);
}

TEST_F(TestWrapperWindowsTest, TestXmlWriterInvalidStatusFallsBackToExitCode) {
  std::string xml;
  ASSERT_NO_FATAL_FAILURE(
      RunXmlWriterAndRead(L"1", L"2", L"bad\"status", &xml));
  EXPECT_NE(xml.find("errors=\"1\""), std::string::npos);
  EXPECT_NE(xml.find("<property name=\"bazel.test.status\" value=\"FAILED\"/>"),
            std::string::npos);
  EXPECT_EQ(xml.find("bad\"status"), std::string::npos);
}

void AssertCdataEncodeBuffer(const wchar_t* wline, const char* input,
                             DWORD size, const char* expected_output) {
  bazel::windows::AutoHandle h(FopenContents(wline, input, size));
  std::unique_ptr<IFStream> istm(TestOnly_CreateIFStream(h, /* page_size */ 4));
  std::stringstream out_stm;
  ASSERT_TRUE(TestOnly_CdataEncode(istm.get(), &out_stm));
  ASSERT_EQ(expected_output, out_stm.str());
}

void AssertCdataEncodeBuffer(const wchar_t* wline, const char* input,
                             const char* expected_output) {
  AssertCdataEncodeBuffer(wline, input, strlen(input), expected_output);
}

TEST_F(TestWrapperWindowsTest, TestCdataEscapeNullTerminator) {
  AssertCdataEncodeBuffer(WLINE, "x\0y", 3, "x?y");
}

TEST_F(TestWrapperWindowsTest, TestCdataEscapeCdataEndings) {
  AssertCdataEncodeBuffer(
      WLINE,
      // === Input ===
      // CDATA end sequence, followed by some arbitrary octet.
      "]]>x"
      // CDATA end sequence twice.
      "]]>]]>x"
      // CDATA end sequence at the end of the string.
      "]]>",

      // === Expected output ===
      "]]>]]<![CDATA[>x"
      "]]>]]<![CDATA[>]]>]]<![CDATA[>x"
      "]]>]]<![CDATA[>");
}

TEST_F(TestWrapperWindowsTest, TestCdataEscapeSingleOctets) {
  AssertCdataEncodeBuffer(WLINE,
                          // === Input ===
                          // Legal single-octets.
                          "AB\x9\xA\xD\x20\x7F"
                          // Illegal single-octets.
                          "\x8\xB\xC\x1F\x80\xFF"
                          "x",

                          // === Expected output ===
                          // Legal single-octets.
                          "AB\x9\xA\xD\x20\x7F"
                          // Illegal single-octets.
                          "??????"
                          "x");
}

TEST_F(TestWrapperWindowsTest, TestCdataEscapeDoubleOctets) {
  // Legal range: [\xc0-\xdf][\x80-\xbf]
  AssertCdataEncodeBuffer(
      WLINE,
      "x"
      // Legal double-octet sequences.
      "\xC0\x80"
      "\xDE\xB0"
      "\xDF\xBF"
      // Illegal double-octet sequences, first octet is bad, second is good.
      "\xBF\x80"  // each are matched as single bad octets
      "\xE0\x80"
      // Illegal double-octet sequences, first octet is good, second is bad.
      "\xC0\x7F"  // 0x7F is legal as a single-octet, retained
      "\xDF\xC0"  // 0xC0 starts a legal two-octet sequence...
      // Illegal double-octet sequences, both octets bad.
      "\xBF\xFF"  // ...and 0xBF finishes that sequence
      "x",

      // === Expected output ===
      "x"
      // Legal double-octet sequences.
      "\xC0\x80"
      "\xDE\xB0"
      "\xDF\xBF"
      // Illegal double-octet sequences, first octet is bad, second is good.
      "??"
      "??"
      // Illegal double-octet sequences, first octet is good, second is bad.
      "?\x7F"  // 0x7F is legal as a single-octet, retained
      "?\xC0"  // 0xC0 starts a legal two-octet sequence...
      // Illegal double-octet sequences, both octets bad.
      "\xBF?"  // ...and 0xBF finishes that sequence
      "x");
}

TEST_F(TestWrapperWindowsTest, TestCdataEscapeAndAppend) {
  std::wstring tmpdir;
  GET_TEST_TMPDIR(&tmpdir);

  AssertCdataEncodeBuffer(WLINE,
                          // === Input ===
                          "AB\xA\xC\xD"
                          "]]>"
                          "]]]>"
                          "\xC0\x80"
                          "a"
                          "\xED\x9F\xBF"
                          "b"
                          "\xEF\xBF\xB0"
                          "c"
                          "\xF7\xB0\x80\x81"
                          "d"
                          "]]>",

                          // === Output ===
                          "AB\xA?\xD"
                          "]]>]]<![CDATA[>"
                          "]]]>]]<![CDATA[>"
                          "\xC0\x80"
                          "a"
                          "\xED\x9F\xBF"
                          "b"
                          "\xEF\xBF\xB0"
                          "c"
                          "\xF7\xB0\x80\x81"
                          "d"
                          "]]>]]<![CDATA[>");
}

TEST_F(TestWrapperWindowsTest, TestIFStreamNoData) {
  bazel::windows::AutoHandle h(FopenContents(WLINE, ""));
  std::unique_ptr<IFStream> s(TestOnly_CreateIFStream(h, 6));
  uint8_t buf[3] = {0, 0, 0};

  ASSERT_EQ(s->Get(), IFStream::kIFStreamErrorEOF);
  ASSERT_EQ(s->Peek(0, buf), 0);
  ASSERT_EQ(s->Peek(1, buf), 0);
  ASSERT_EQ(s->Peek(2, buf), 0);
  ASSERT_EQ(s->Peek(100, buf), 0);
}

TEST_F(TestWrapperWindowsTest, TestIFStreamLessDataThanPageSize) {
  // The data is "abc" (3 bytes), page size is 6 bytes.
  bazel::windows::AutoHandle h(FopenContents(WLINE, "abc"));
  std::unique_ptr<IFStream> s(TestOnly_CreateIFStream(h, 6));
  uint8_t buf[3] = {0, 0, 0};

  // Read position is at "a".
  ASSERT_EQ(s->Get(), 'a');
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'b');
  ASSERT_EQ(s->Peek(2, buf), 2);
  ASSERT_EQ(buf[0], 'b');
  ASSERT_EQ(buf[1], 'c');
  ASSERT_EQ(s->Peek(100, buf), 2);
  ASSERT_EQ(buf[0], 'b');
  ASSERT_EQ(buf[1], 'c');

  // Read position is at "b".
  ASSERT_EQ(s->Get(), 'b');
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'c');
  ASSERT_EQ(s->Peek(2, buf), 1);
  ASSERT_EQ(buf[0], 'c');
  ASSERT_EQ(s->Peek(100, buf), 1);
  ASSERT_EQ(buf[0], 'c');

  // Read position is at "c".
  ASSERT_EQ(s->Get(), 'c');
  ASSERT_EQ(s->Peek(1, buf), 0);
  ASSERT_EQ(s->Peek(2, buf), 0);
  ASSERT_EQ(s->Peek(100, buf), 0);
}

TEST_F(TestWrapperWindowsTest, TestIFStreamExactlySinglePageSize) {
  // The data is "abcdef" (6 bytes), page size is 6 bytes.
  bazel::windows::AutoHandle h(FopenContents(WLINE, "abcdef"));
  std::unique_ptr<IFStream> s(TestOnly_CreateIFStream(h, 6));
  uint8_t buf[6] = {0, 0, 0};

  // Read position is at "a".
  ASSERT_EQ(s->Get(), 'a');
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'b');
  ASSERT_EQ(s->Peek(5, buf), 5);
  ASSERT_EQ(buf[0], 'b');
  ASSERT_EQ(buf[1], 'c');
  ASSERT_EQ(buf[2], 'd');
  ASSERT_EQ(buf[3], 'e');
  ASSERT_EQ(buf[4], 'f');

  ASSERT_EQ(s->Get(), 'b');
  ASSERT_EQ(s->Get(), 'c');
  ASSERT_EQ(s->Get(), 'd');
  ASSERT_EQ(s->Get(), 'e');
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'f');
  ASSERT_EQ(s->Peek(5, buf), 1);

  // Read position is at "f". No more peeking or moving.
  ASSERT_EQ(s->Get(), 'f');
  ASSERT_EQ(s->Peek(1, buf), 0);
}

TEST_F(TestWrapperWindowsTest, TestIFStreamLessDataThanDoublePageSize) {
  bazel::windows::AutoHandle h(FopenContents(WLINE, "abcdefghi"));
  std::unique_ptr<IFStream> s(TestOnly_CreateIFStream(h, 6));
  uint8_t buf[3] = {0, 0, 0};

  // Move near the page boundary.
  for (int c = s->Get(); c != 'e'; c = s->Get()) {
  }

  // Read position is at "e". Peek2 and Peek3 will need to read from next page.
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'f');
  ASSERT_EQ(s->Peek(2, buf), 2);
  ASSERT_EQ(buf[0], 'f');
  ASSERT_EQ(buf[1], 'g');
  ASSERT_EQ(s->Peek(3, buf), 3);
  ASSERT_EQ(buf[0], 'f');
  ASSERT_EQ(buf[1], 'g');
  ASSERT_EQ(buf[2], 'h');

  for (int c = s->Get(); c != 'h'; c = s->Get()) {
  }
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'i');
  ASSERT_EQ(s->Peek(5, buf), 1);
  ASSERT_EQ(buf[0], 'i');
}

TEST_F(TestWrapperWindowsTest, TestIFStreamLessDataThanTriplePageSize) {
  // Data is 15 bytes, page size is 6 bytes, we'll cross 2 page boundaries.
  bazel::windows::AutoHandle h(FopenContents(WLINE, "abcdefghijklmno"));
  std::unique_ptr<IFStream> s(TestOnly_CreateIFStream(h, 6));
  uint8_t buf[12];

  // Move near the first page boundary.
  for (int c = s->Get(); c != 'e'; c = s->Get()) {
  }
  ASSERT_EQ(s->Peek(100, buf), 7);
  ASSERT_EQ(buf[0], 'f');
  ASSERT_EQ(buf[1], 'g');
  ASSERT_EQ(buf[2], 'h');
  ASSERT_EQ(buf[3], 'i');
  ASSERT_EQ(buf[4], 'j');
  ASSERT_EQ(buf[5], 'k');
  ASSERT_EQ(buf[6], 'l');

  // Last read character is "k".
  // Peek(2) and Peek(3) will need to read from last page.
  for (int c = s->Get(); c != 'k'; c = s->Get()) {
  }
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'l');
  ASSERT_EQ(s->Peek(100, buf), 4);
  ASSERT_EQ(buf[0], 'l');
  ASSERT_EQ(buf[1], 'm');
  ASSERT_EQ(buf[2], 'n');
  ASSERT_EQ(buf[3], 'o');

  // Move near the end of the last page.
  for (int c = s->Get(); c != 'm'; c = s->Get()) {
  }
  ASSERT_EQ(s->Peek(1, buf), 1);
  ASSERT_EQ(buf[0], 'n');
  ASSERT_EQ(s->Peek(100, buf), 2);
  ASSERT_EQ(buf[0], 'n');
  ASSERT_EQ(buf[1], 'o');
}

class AutoUnsetEnv {
 public:
  explicit AutoUnsetEnv(const wchar_t* name) : name_(name) {}
  ~AutoUnsetEnv() { ::SetEnvironmentVariableW(name_, nullptr); }

 private:
  const wchar_t* name_;
};

TEST_F(TestWrapperWindowsTest, TestGetEnv) {
  // Test non-empty variable
  std::wstring result;
  ASSERT_TRUE(TestOnly_GetEnv(L"TEST_TMPDIR", &result));
  ASSERT_FALSE(result.empty());

  // Test unset / non-existent variable
  ASSERT_TRUE(
      TestOnly_GetEnv(L"THIS_VARIABLE_SHOULD_NOT_EXIST_12345", &result));
  ASSERT_TRUE(result.empty());

  // Test empty variable
  {
    AutoUnsetEnv auto_unset(L"BAZEL_TEST_EMPTY_ENV");
    ASSERT_TRUE(::SetEnvironmentVariableW(L"BAZEL_TEST_EMPTY_ENV", L""));

    // Case 1: Normal retrieval of empty variable
    ASSERT_TRUE(TestOnly_GetEnv(L"BAZEL_TEST_EMPTY_ENV", &result));
    ASSERT_TRUE(result.empty());

    // Case 2: Retrieval when thread error code is pre-set to non-zero
    ::SetLastError(ERROR_ACCESS_DENIED);
    ASSERT_TRUE(TestOnly_GetEnv(L"BAZEL_TEST_EMPTY_ENV", &result));
    ASSERT_TRUE(result.empty());
  }
}

class ScopedEnvAndCwdGuard {
 public:
  explicit ScopedEnvAndCwdGuard(const std::vector<const wchar_t*>& names) {
    DWORD n = ::GetCurrentDirectoryW(0, nullptr);
    if (n > 0) {
      std::vector<wchar_t> buf(n);
      if (::GetCurrentDirectoryW(n, buf.data()) > 0) {
        orig_cwd_ = buf.data();
      }
    }
    for (const wchar_t* name : names) {
      SavedVar v;
      v.name = name;
      ::SetLastError(0);
      DWORD len = ::GetEnvironmentVariableW(name, nullptr, 0);
      if (len == 0 && ::GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        v.defined = false;
      } else {
        v.defined = true;
        if (len > 0) {
          std::vector<wchar_t> buf(len);
          ::GetEnvironmentVariableW(name, buf.data(), len);
          v.value = buf.data();
        }
      }
      saved_.push_back(std::move(v));
    }
  }

  ~ScopedEnvAndCwdGuard() {
    if (!orig_cwd_.empty()) {
      (void)::SetCurrentDirectoryW(
          bazel::windows::AddUncPrefixMaybe(orig_cwd_).c_str());
    }
    for (const auto& v : saved_) {
      ::SetEnvironmentVariableW(v.name.c_str(),
                                v.defined ? v.value.c_str() : nullptr);
    }
  }

 private:
  struct SavedVar {
    std::wstring name;
    std::wstring value;
    bool defined = false;
  };
  std::wstring orig_cwd_;
  std::vector<SavedVar> saved_;
};

bool MakeDirsW(const std::wstring& path) {
  std::wstring p = path;
  std::replace(p.begin(), p.end(), L'/', L'\\');
  if (bazel::windows::HasUncPrefix(p.c_str())) {
    p = p.substr(4);
  }
  size_t pos = 0;
  if (p.size() >= 3 && p[1] == L':' && p[2] == L'\\') {
    pos = 3;
  }
  while (pos <= p.size()) {
    size_t next = p.find(L'\\', pos);
    std::wstring prefix =
        (next == std::wstring::npos) ? p : p.substr(0, next);
    if (!prefix.empty()) {
      std::wstring unc = bazel::windows::AddUncPrefixMaybe(prefix);
      if (!::CreateDirectoryW(unc.c_str(), nullptr)) {
        DWORD err = ::GetLastError();
        if (err != ERROR_ALREADY_EXISTS) {
          return false;
        }
      }
    }
    if (next == std::wstring::npos) {
      break;
    }
    pos = next + 1;
  }
  return true;
}

int CountDirsMatching(const std::wstring& dir, const std::wstring& pattern_leaf) {
  std::wstring pattern = bazel::windows::AddUncPrefixMaybe(dir);
  if (!pattern.empty() && pattern.back() != L'\\') {
    pattern.push_back(L'\\');
  }
  pattern += pattern_leaf;
  WIN32_FIND_DATAW fd;
  HANDLE h = ::FindFirstFileW(pattern.c_str(), &fd);
  if (h == INVALID_HANDLE_VALUE) {
    return 0;
  }
  int count = 0;
  do {
    if (wcscmp(fd.cFileName, L".") != 0 && wcscmp(fd.cFileName, L"..") != 0) {
      ++count;
    }
  } while (::FindNextFileW(h, &fd));
  ::FindClose(h);
  return count;
}

TEST_F(TestWrapperWindowsTest, TestWrapperMainRunsLongPathBatchTestEndToEnd) {
  ScopedEnvAndCwdGuard guard(
      {L"PATH", L"USER", L"HOME", L"BAZEL_TEST", L"TEST_WORKSPACE",
       L"TEST_TARGET", L"TEST_BINARY", L"TEST_SRCDIR", L"TEST_TMPDIR",
       L"RUNFILES_DIR", L"JAVA_RUNFILES", L"PYTHON_RUNFILES",
       L"RUNFILES_MANIFEST_ONLY", L"RUNFILES_MANIFEST_FILE", L"XML_OUTPUT_FILE",
       L"GUNIT_OUTPUT", L"GTEST_TMP_DIR", L"COVERAGE_DIR",
       L"RUNTEST_PRESERVE_CWD", L"TEST_SHARD_STATUS_FILE", L"TEST_TOTAL_SHARDS",
       L"TEST_SHARD_INDEX", L"TEST_UNDECLARED_OUTPUTS_DIR",
       L"TEST_UNDECLARED_OUTPUTS_ZIP", L"TEST_UNDECLARED_OUTPUTS_MANIFEST",
       L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS",
       L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS_DIR"});

  std::wstring unc_tmpdir;
  GET_TEST_TMPDIR(&unc_tmpdir);
  std::wstring plain_tmpdir = bazel::windows::RemoveUncPrefixMaybe(unc_tmpdir);

  std::wstring fake_ob = plain_tmpdir + L"\\tw_ob";
  std::wstring exec_root = fake_ob + L"\\execroot\\_main";
  // Use short (<= 8 char) segments so GetShortPathNameW cannot shrink the path
  // below MAX_PATH even on NTFS CI volumes with 8.3 names enabled.
  std::wstring rel_pkg = L"s100";
  for (int i = 1; i < 32; ++i) {
    rel_pkg += L"\\s" + std::to_wstring(100 + i);
  }
  std::wstring rel_bin = rel_pkg + L"\\batch_long_test.bat";
  std::wstring rel_srcdir =
      L"bazel-out\\x64_windows-fastbuild\\bin\\" + rel_bin + L".runfiles";
  std::wstring abs_bin_bat =
      exec_root + L"\\bazel-out\\x64_windows-fastbuild\\bin\\" + rel_bin;
  std::wstring abs_sibling_dep =
      exec_root +
      L"\\bazel-out\\x64_windows-fastbuild\\bin\\sibling_pkg\\dep.txt";
  std::wstring abs_srcdir = exec_root + L"\\" + rel_srcdir;
  std::wstring abs_ws_pkg = abs_srcdir + L"\\_main\\" + rel_pkg;
  std::wstring abs_bat = abs_ws_pkg + L"\\batch_long_test.bat";
  std::wstring abs_tw =
      exec_root + L"\\bazel-out\\x64_windows-opt-exec\\bin\\" + rel_pkg +
      L"\\tw.exe";

  std::wstring rel_testlogs =
      L"bazel-out\\x64_windows-fastbuild\\testlogs\\" + rel_pkg +
      L"\\batch_long_test";
  std::wstring abs_testlogs = exec_root + L"\\" + rel_testlogs;
  std::wstring abs_xml = abs_testlogs + L"\\test.xml";
  std::wstring abs_undecl_zip = abs_testlogs + L"\\test.outputs\\outputs.zip";
  std::wstring abs_undecl_annot =
      abs_testlogs + L"\\test.outputs_manifest\\ANNOTATIONS";

  // Runfiles batch path, tw.exe argv[0], and testlogs output paths all > 260.
  ASSERT_GT(abs_bat.size(), static_cast<size_t>(MAX_PATH) + 40);
  ASSERT_GT(abs_tw.size(), static_cast<size_t>(MAX_PATH));
  ASSERT_GT(abs_xml.size(), static_cast<size_t>(MAX_PATH) + 20);

  ASSERT_TRUE(MakeDirsW(abs_ws_pkg));
  ASSERT_TRUE(MakeDirsW(abs_sibling_dep.substr(0, abs_sibling_dep.rfind(L'\\'))));
  ASSERT_TRUE(MakeDirsW(abs_testlogs + L"\\test.outputs"));
  ASSERT_TRUE(
      MakeDirsW(abs_testlogs + L"\\test.outputs_manifest\\ANNOTATIONS.dir"));
  ASSERT_TRUE(MakeDirsW(abs_tw.substr(0, abs_tw.rfind(L'\\'))));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_tw), "tw"));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_tw + L".runfiles_manifest"),
      "_repo_mapping \n"));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_srcdir + L"\\MANIFEST"),
      "_repo_mapping \n"));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_srcdir + L"\\_repo_mapping"), ""));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(
          abs_testlogs + L"\\test.outputs\\undecl_payload.txt"),
      "undecl_payload"));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(
          abs_testlogs + L"\\test.outputs_manifest\\ANNOTATIONS.dir\\a.part"),
      "annot_ok"));

  const char* bat_body =
      "@echo off\r\n"
      "echo scratch>\"%TEST_TMPDIR%\\scratch.txt\" || exit /b 12\r\n"
      "if not exist \"%TEST_SRCDIR%\\_main\" exit /b 13\r\n"
      "if not exist \"..\\_repo_mapping\" exit /b 14\r\n"
      "exit /b 0\r\n";
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_bat), bat_body));

  ASSERT_TRUE(::SetCurrentDirectoryW(exec_root.c_str()));

  auto to_mixed = [](std::wstring s) {
    std::replace(s.begin(), s.end(), L'\\', L'/');
    return s;
  };
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_WORKSPACE", L"_main"));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"TEST_TARGET", L"//long:batch_long_test"));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"TEST_BINARY", to_mixed(rel_bin).c_str()));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"TEST_SRCDIR", to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"RUNFILES_DIR", to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"JAVA_RUNFILES",
                                        to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"PYTHON_RUNFILES",
                                        to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_TMPDIR", L"_tmp/abcd1234"));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"HOME", L"_tmp/abcd1234"));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"XML_OUTPUT_FILE", to_mixed(rel_testlogs + L"\\test.xml").c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_DIR",
      to_mixed(rel_testlogs + L"\\test.outputs").c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_ZIP",
      to_mixed(rel_testlogs + L"\\test.outputs\\outputs.zip").c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_MANIFEST",
      to_mixed(rel_testlogs + L"\\test.outputs_manifest\\MANIFEST").c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS",
      to_mixed(rel_testlogs + L"\\test.outputs_manifest\\ANNOTATIONS")
          .c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS_DIR",
      to_mixed(rel_testlogs + L"\\test.outputs_manifest\\ANNOTATIONS.dir")
          .c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"COVERAGE_DIR", nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"RUNTEST_PRESERVE_CWD", nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"RUNFILES_MANIFEST_ONLY", nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"RUNFILES_MANIFEST_FILE", nullptr));

  std::wstring arg0 = abs_tw;
  std::wstring arg1 = to_mixed(rel_bin);
  wchar_t* argv[] = {&arg0[0], &arg1[0]};
  ASSERT_EQ(bazel::tools::test_wrapper::TestWrapperMain(2, argv), 0);
  // Junctions were placed in `<output_base>\_j` and cleaned up on exit.
  EXPECT_NE(::GetFileAttributesW(
                bazel::windows::AddUncPrefixMaybe(fake_ob + L"\\_j").c_str()),
            INVALID_FILE_ATTRIBUTES);
  EXPECT_EQ(CountDirsMatching(fake_ob + L"\\_j", L"p*"), 0);

  EXPECT_NE(::GetFileAttributesW(
                bazel::windows::AddUncPrefixMaybe(abs_undecl_zip).c_str()),
            INVALID_FILE_ATTRIBUTES);
  EXPECT_NE(::GetFileAttributesW(
                bazel::windows::AddUncPrefixMaybe(abs_undecl_annot).c_str()),
            INVALID_FILE_ATTRIBUTES);

  // Also verify Windows default `--noenable_runfiles` mode
  // (`RUNFILES_MANIFEST_ONLY=1` + `RUNTEST_PRESERVE_CWD=1`), including
  // `//?/D:/...` extended paths returned from `Runfiles::Rlocation`.
  auto to_utf8 = [](const std::wstring& ws) {
    if (ws.empty()) {
      return std::string();
    }
    int len = ::WideCharToMultiByte(CP_UTF8, 0, ws.c_str(),
                                    static_cast<int>(ws.size()), nullptr, 0,
                                    nullptr, nullptr);
    std::string out(len, '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), static_cast<int>(ws.size()),
                          &out[0], len, nullptr, nullptr);
    return out;
  };
  std::string mf_content =
      "_repo_mapping \n" + to_utf8(L"_main/" + to_mixed(rel_bin)) + " " +
      to_utf8(L"//?/" + to_mixed(abs_bin_bat)) + "\n";
  // Remove `<srcdir>/MANIFEST` and pass an explicit >MAX_PATH
  // `RUNFILES_MANIFEST_FILE` (`<srcdir>_manifest`) so ExportRunfiles exercises
  // shortening an external manifest path.
  (void)::DeleteFileW(
      bazel::windows::AddUncPrefixMaybe(abs_srcdir + L"\\MANIFEST").c_str());
  const std::wstring abs_explicit_mf = abs_srcdir + L"_manifest";
  ASSERT_GT(abs_explicit_mf.size(), static_cast<size_t>(MAX_PATH) + 20);
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_explicit_mf), mf_content));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_tw + L".runfiles_manifest"),
      mf_content));

  ASSERT_TRUE(::SetCurrentDirectoryW(exec_root.c_str()));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"TEST_SRCDIR", to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(
      ::SetEnvironmentVariableW(L"RUNFILES_DIR", nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"JAVA_RUNFILES",
                                        to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"PYTHON_RUNFILES",
                                        to_mixed(rel_srcdir).c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"RUNFILES_MANIFEST_FILE",
      to_mixed(rel_srcdir + L"_manifest").c_str()));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"RUNFILES_MANIFEST_ONLY", L"1"));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"RUNTEST_PRESERVE_CWD", L"1"));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_TMPDIR", L"_tmp/efgh5678"));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"HOME", L"_tmp/efgh5678"));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_UNDECLARED_OUTPUTS_DIR",
                                        nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_UNDECLARED_OUTPUTS_ZIP",
                                        nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_UNDECLARED_OUTPUTS_MANIFEST",
                                        nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS",
                                        nullptr));
  ASSERT_TRUE(::SetEnvironmentVariableW(
      L"TEST_UNDECLARED_OUTPUTS_ANNOTATIONS_DIR", nullptr));

  const char* bat_mf_body =
      "@echo off\r\n"
      "if not exist \"%RUNFILES_MANIFEST_FILE%\" exit /b 22\r\n"
      "if /I not \"%CD%\"==\"%EXPECTED_EXEC_ROOT%\" exit /b 23\r\n"
      "exit /b 0\r\n";
  ASSERT_TRUE(::SetEnvironmentVariableW(L"EXPECTED_EXEC_ROOT",
                                        exec_root.c_str()));
  ASSERT_TRUE(blaze_util::CreateDummyFile(
      bazel::windows::AddUncPrefixMaybe(abs_bin_bat), bat_mf_body));

  ASSERT_EQ(bazel::tools::test_wrapper::TestWrapperMain(2, argv), 0);
  ::SetEnvironmentVariableW(L"EXPECTED_EXEC_ROOT", nullptr);
  EXPECT_EQ(CountDirsMatching(fake_ob + L"\\_j", L"p*"), 0);
}

}  // namespace
