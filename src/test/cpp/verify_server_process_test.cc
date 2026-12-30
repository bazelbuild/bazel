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

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "src/main/cpp/blaze_util_platform.h"
#include "src/main/cpp/util/file.h"
#include "src/main/cpp/util/file_platform.h"
#include "src/main/cpp/util/path.h"
#include "googletest/include/gtest/gtest.h"

namespace blaze {

class VerifyServerProcessTest : public ::testing::Test {
 protected:
  void SetUp() override {
    output_base_ = blaze_util::Path(std::getenv("TEST_TMPDIR"))
                       .GetRelative(::testing::UnitTest::GetInstance()
                                        ->current_test_info()
                                        ->name());
    ASSERT_TRUE(
        blaze_util::MakeDirectories(output_base_.GetRelative("server"), 0755));
  }

  void WriteStartTime(const std::string& start_time) {
    ASSERT_TRUE(blaze_util::WriteFile(
        start_time, output_base_.GetRelative("server/server.starttime")));
  }

  static std::string OwnStartTime() {
    std::string statline;
    std::string start_time;
    EXPECT_TRUE(blaze_util::ReadFile("/proc/self/stat", &statline));
    EXPECT_TRUE(ParseProcStat(statline, &start_time));
    return start_time;
  }

  // Returns the pid of a child that has already exited and been reaped.
  static pid_t ReapedPid() {
    pid_t pid = fork();
    if (pid == 0) {
      _exit(0);
    }
    EXPECT_GT(pid, 0);
    int status;
    EXPECT_EQ(waitpid(pid, &status, 0), pid);
    return pid;
  }

  blaze_util::Path output_base_;
};

TEST_F(VerifyServerProcessTest, AcceptsLiveProcessWithoutStartTimeFile) {
  EXPECT_TRUE(VerifyServerProcess(getpid(), output_base_));
}

TEST_F(VerifyServerProcessTest, AcceptsLiveProcessWithMatchingStartTime) {
  WriteStartTime(OwnStartTime());
  EXPECT_TRUE(VerifyServerProcess(getpid(), output_base_));
}

TEST_F(VerifyServerProcessTest, RejectsLiveProcessWithMismatchingStartTime) {
  WriteStartTime(OwnStartTime() + "0");
  EXPECT_FALSE(VerifyServerProcess(getpid(), output_base_));
}

TEST_F(VerifyServerProcessTest, RejectsMissingProcessWithoutStartTimeFile) {
  EXPECT_FALSE(VerifyServerProcess(ReapedPid(), output_base_));
}

TEST_F(VerifyServerProcessTest, RejectsMissingProcessWithStartTimeFile) {
  WriteStartTime(OwnStartTime());
  EXPECT_FALSE(VerifyServerProcess(ReapedPid(), output_base_));
}

}  // namespace blaze
