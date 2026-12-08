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

#include "src/main/tools/process-wrapper-legacy.h"

#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/prctl.h>
#elif defined(__APPLE__)
#include <libproc.h>
#include <sys/proc_info.h>
#endif

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "src/main/tools/logging.h"
#include "src/main/tools/process-tools.h"
#include "src/main/tools/process-wrapper-options.h"
#include "src/main/tools/process-wrapper.h"

static bool child_subreaper_enabled = false;

#if defined(__APPLE__)
// macOS has no closefrom(2). Enumerate open descriptors instead of scanning the
// (potentially large) descriptor limit for every action.
static void CloseChildFds() {
  struct proc_fdinfo fds[64];
  constexpr int fd_info_size = sizeof(fds[0]);
  constexpr int buffer_size = sizeof(fds);
  int bytes;
  do {
    bytes = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, fds, buffer_size);
    if (bytes <= 0 || bytes % fd_info_size != 0) {
      DIE("proc_pidinfo(PROC_PIDLISTFDS)");
    }
    for (int i = 0; i < bytes / fd_info_size; ++i) {
      if (fds[i].proc_fd > STDERR_FILENO && close(fds[i].proc_fd) < 0) {
        DIE("close");
      }
    }
  } while (bytes == buffer_size);

  int flags = fcntl(STDIN_FILENO, F_GETFL);
  if (flags < 0 && errno != EBADF) {
    DIE("fcntl(stdin, F_GETFL)");
  }
  if (flags >= 0 && (flags & O_ACCMODE) != O_RDONLY) {
    int null_fd = open("/dev/null", O_RDONLY);
    if (null_fd < 0) {
      DIE("open(/dev/null)");
    }
    if (dup2(null_fd, STDIN_FILENO) != STDIN_FILENO) {
      DIE("dup2(/dev/null, stdin)");
    }
    if (close(null_fd) < 0) {
      DIE("close(/dev/null)");
    }
  }
}
#endif

pid_t LegacyProcessWrapper::child_pid = 0;
volatile sig_atomic_t LegacyProcessWrapper::last_signal = 0;

void LegacyProcessWrapper::RunCommand() {
  SpawnChild();
  WaitForChild();
}

void LegacyProcessWrapper::SpawnChild() {
#if defined(__linux__)
  if (prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0) {
    child_subreaper_enabled = true;
  } else {
    if (errno != EINVAL) {
      DIE("prctl");
    }
  }
#endif

  int pid_fd = -1;
  if (!opt.child_pid_path.empty()) {
    // The caller owns the private parent. O_EXCL rejects a stale or worker-supplied PID file.
    pid_fd = open(opt.child_pid_path.c_str(),
                  O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (pid_fd < 0) {
      DIE("open child PID file");
    }
  }
  child_pid = fork();
  if (child_pid < 0) {
    if (pid_fd >= 0) {
      close(pid_fd);
      unlink(opt.child_pid_path.c_str());
    }
    DIE("fork");
  } else if (child_pid == 0) {
    // In child.
    if (setsid() < 0) {
      DIE("setsid");
    }
    ClearSignalMask();

    // Force umask to include read and execute for everyone, to make output
    // permissions predictable.
    umask(022);

#if defined(__APPLE__)
    CloseChildFds();
#endif

    // Does not return unless something went wrong.
    if (execvp(opt.args[0], opt.args.data()) < 0) {
      DIE("execvp(%s, ...)", opt.args[0]);
    }
  } else if (pid_fd >= 0) {
    char text[32];
    int length = snprintf(text, sizeof(text), "%ld\n", static_cast<long>(child_pid));
    int written = 0;
    while (written < length) {
      ssize_t count = write(pid_fd, text + written, length - written);
      if (count < 0 && errno == EINTR) {
        continue;
      }
      if (count <= 0) {
        kill(child_pid, SIGKILL);
        DIE("write child PID file");
      }
      written += count;
    }
    if (close(pid_fd) < 0) {
      kill(child_pid, SIGKILL);
      DIE("close child PID file");
    }
  }
}

// Sets up signal handlers to kill all subprocesses when the given signal is
// triggered. Whether subprocesses are abruptly terminated or not depends on
// the signal type and the user configuration.
void LegacyProcessWrapper::SetupSignalHandlers() {
  // SIGALRM represents a timeout so we should give the process a bit of time
  // to die gracefully if it needs it.
  InstallSignalHandler(SIGALRM, OnGracefulSignal);

  // Termination signals should kill the process quickly, as it's typically
  // blocking the return of the prompt after a user hits "Ctrl-C". But we allow
  // customizing the behavior of SIGTERM because it's used by the dynamic
  // scheduler to terminate process trees in a controlled manner.
  if (opt.graceful_sigterm) {
    InstallSignalHandler(SIGTERM, OnGracefulSignal);
  } else {
    InstallSignalHandler(SIGTERM, OnAbruptSignal);
  }
  InstallSignalHandler(SIGINT, OnAbruptSignal);
}

void LegacyProcessWrapper::WaitForChild() {
  SetupSignalHandlers();
  if (opt.timeout_secs > 0) {
    SetTimeout(opt.timeout_secs);
  }

  // On macOS, we have to ensure the whole process group is terminated before
  // collecting the status of the PID we are interested in. (Otherwise other
  // processes could race us and grab the PGID.)
#if defined(__APPLE__)
  if (WaitForProcessToTerminate(child_pid) == -1) {
    DIE("WaitForProcessToTerminate");
  }

  // The child is done for, but may have grandchildren that we still have to
  // kill.
  kill(-child_pid, SIGKILL);

  if (WaitForProcessGroupToTerminate(child_pid) == -1) {
    DIE("WaitForProcessGroupToTerminate");
  }
#endif

  int status;
  if (!opt.stats_path.empty()) {
    struct rusage child_rusage;
    status = WaitChildWithRusage(child_pid, &child_rusage,
                                 child_subreaper_enabled);
    WriteStatsToFile(&child_rusage, opt.stats_path);
  } else {
    status = WaitChild(child_pid, child_subreaper_enabled);
  }

#if !defined(__APPLE__) && !defined(__OpenBSD__)
  if (child_subreaper_enabled) {
    // If we enabled the child subreaper feature (on Linux), now that we have
    // collected the status of the PID we were interested in, terminate the
    // rest of the process group and wait until all the children are gone.
    //
    // If you are wondering why we don't use a PID namespace instead, it's
    // because those can have subtle effects on the processes we spawn (like
    // them assuming that the PIDs that they get are unique). The linux-sandbox
    // offers this functionality.
    if (TerminateAndWaitForAll(child_pid) == -1) {
      DIE("TerminateAndWaitForAll");
    }
  } else {
    // The child is done for, but may have grandchildren that we still have to
    // kill.
    kill(-child_pid, SIGKILL);
  }
#endif

  if (last_signal > 0) {
    // Don't trust the exit code if we got a timeout or signal.
    InstallDefaultSignalHandler(last_signal);
    raise(last_signal);
  } else if (WIFEXITED(status)) {
    exit(WEXITSTATUS(status));
  } else {
    int sig = WTERMSIG(status);
    InstallDefaultSignalHandler(sig);
    raise(sig);
  }
}

// Called when timeout or signal occurs.
void LegacyProcessWrapper::OnAbruptSignal(int sig) {
  last_signal = sig;
  KillEverything(child_pid, false, opt.kill_delay_secs);
}

// Called when timeout or signal occurs.
void LegacyProcessWrapper::OnGracefulSignal(int sig) {
  last_signal = sig;
  KillEverything(child_pid, true, opt.kill_delay_secs);
}
