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

#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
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
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace {

std::string MakeStatLineWithState(absl::string_view comm, char state) {
  return absl::StrCat(
      "12345 (", comm, ") ", std::string(1, state),
      " 1 12345 12345 34816 12345 4194560 111 0 222 0 333 444 0 0 20 0 1 0 "
      "424242 10000 500\n");
}

std::string MakeStatLine(absl::string_view comm) {
  return MakeStatLineWithState(comm, 'S');
}

TEST(ProcStatParse, ValidStatLine) {
  std::string start_time;
  for (const auto* comm : {"java", "blaze(a b)", ") 7 6 5 4 3 2 1", "a  b"}) {
    EXPECT_TRUE(blaze::ParseProcStat(MakeStatLine(comm), &start_time));
    EXPECT_EQ(start_time, "424242");
  }
}

TEST(ProcStatParse, ExtractsState) {
  std::string start_time;
  char state = '\0';
  for (char expected_state : {'S', 'R', 'D', 'T', 'Z', 'X', 'x'}) {
    EXPECT_TRUE(blaze::ParseProcStat(
        MakeStatLineWithState("java", expected_state), &start_time, &state));
    EXPECT_EQ(start_time, "424242");
    EXPECT_EQ(state, expected_state);
  }
}

TEST(ProcStatParse, InvalidStatLine) {
  std::string start_time;
  EXPECT_FALSE(blaze::ParseProcStat("12345 java S 1 12345", &start_time));
  EXPECT_FALSE(blaze::ParseProcStat("12345 (java) S 1 2 3", &start_time));
}

TEST(ProcStatParse, ZombieDiagnosis) {
  std::string statline =
      "12345 (blaze) Z 1 12345 12345 34816 12345 4194560 111 0 222 0 333 444 0 "
      "0 20 0 1 0 424242 10000 500\n";
  std::string diagnosis = blaze::ParseProcStatDiagnosis(statline, 12345);
  EXPECT_NE(diagnosis.find("is a zombie process (state 'Z')"),
            std::string::npos);
  EXPECT_NE(diagnosis.find("parent process (pid=1)"), std::string::npos);
}

TEST(ProcStatParse, ZombieMainThreadDiagnosis) {
  std::string statline =
      "12345 (blaze) Z 1 12345 12345 34816 12345 4194560 111 0 222 0 333 444 0 "
      "0 20 0 3 0 424242 10000 500\n";
  std::string diagnosis = blaze::ParseProcStatDiagnosis(statline, 12345);
  EXPECT_NE(diagnosis.find("other threads have not (2 left)"),
            std::string::npos);
  EXPECT_EQ(diagnosis.find("is a zombie process"), std::string::npos);
}

TEST(ProcStatParse, UninterruptibleSleepDiagnosis) {
  std::string statline =
      "259127 (blaze) D 5360 259127 259127 0 -1 4194368 1690 657 0 0 45 1 0 0 "
      "20 0 2 0 8509179 15511289856 196892\n";
  std::string diagnosis = blaze::ParseProcStatDiagnosis(statline, 259127);
  EXPECT_NE(
      diagnosis.find("is in uninterruptible disk/kernel sleep (state 'D')"),
      std::string::npos);
}

TEST(ProcStatParse, OtherStateDiagnosis) {
  std::string statline =
      "12345 (blaze) S 1 12345 12345 34816 12345 4194560 111 0 222 0 333 444 0 "
      "0 20 0 1 0 424242 10000 500\n";
  std::string diagnosis = blaze::ParseProcStatDiagnosis(statline, 12345);
  EXPECT_EQ(diagnosis, "Process state: S (parent pid=1).");
}

void* ExitAtEndOfFile(void* fd) {
  char c;
  (void)!read(*static_cast<int*>(fd), &c, 1);
  _exit(0);
}

// A process whose main thread has exited keeps running until its other threads
// have exited too. After that it isn't running, even if nobody has reaped it.
TEST(VerifyServerProcess, MainThreadExitsFirst) {
  const blaze_util::Path output_base(std::getenv("TEST_TMPDIR"));
  const blaze_util::Path server_dir = output_base.GetRelative("server");
  ASSERT_TRUE(blaze_util::MakeDirectories(server_dir, 0755));

  int fds[2];
  ASSERT_EQ(pipe(fds), 0);
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    close(fds[1]);
    pthread_t thread;
    if (pthread_create(&thread, nullptr, ExitAtEndOfFile, &fds[0]) != 0) {
      _exit(1);
    }
    // Ends only this thread. pthread_exit would unwind the stack into the
    // exception handlers of googletest.
    syscall(SYS_exit, 0);
  }
  close(fds[0]);

  std::string start_time;
  char state = '\0';
  while (state != 'Z') {
    std::string statline;
    ASSERT_TRUE(blaze_util::ReadFile(absl::StrCat("/proc/", pid, "/stat"),
                                     &statline));
    ASSERT_TRUE(blaze::ParseProcStat(statline, &start_time, &state));
  }
  ASSERT_TRUE(blaze_util::WriteFile(
      start_time, server_dir.GetRelative("server.starttime")));
  EXPECT_TRUE(blaze::VerifyServerProcess(pid, output_base));

  // Let the second thread exit, and wait for that without reaping the process.
  close(fds[1]);
  siginfo_t info;
  ASSERT_EQ(waitid(P_PID, pid, &info, WEXITED | WNOWAIT), 0);
  EXPECT_FALSE(blaze::VerifyServerProcess(pid, output_base));

  ASSERT_EQ(waitpid(pid, nullptr, 0), pid);
}

}  // namespace
