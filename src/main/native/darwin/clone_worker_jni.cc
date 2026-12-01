// Copyright 2014 The Bazel Authors. All rights reserved.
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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <jni.h>
#include <libproc.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/acl.h>
#include <sys/clonefile.h>
#include <sys/mount.h>
#include <sys/proc.h>
#include <sys/proc_info.h>
#include <sys/stat.h>
#include <sys/stdio.h>
#include <sys/sysctl.h>
#include <sys/syslimits.h>
#include <sys/types.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/main/native/darwin/clone_worker_paths.h"
#include "src/main/native/latin1_jni_path.h"
#include "src/main/native/unix_jni.h"

namespace blaze_jni {

static void PostQuiescenceError(JNIEnv* env, const std::string& message) {
  jclass exception = env->FindClass("java/io/IOException");
  if (exception != nullptr) env->ThrowNew(exception, message.c_str());
}

static bool ReadWorkerInfo(pid_t pid, proc_bsdinfo* info) {
  errno = 0;
  if (::proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, info, sizeof(*info)) != sizeof(*info)) {
    if (errno == 0) errno = ESRCH;
    return false;
  }
  if (info->pbi_pid != static_cast<uint32_t>(pid) || info->pbi_start_tvsec == 0 ||
      info->pbi_start_tvusec >= 1000000 || info->pbi_uid != ::geteuid() ||
      info->pbi_status == SZOMB) {
    errno = ESTALE;
    return false;
  }
  return true;
}

static bool VerifyWorker(pid_t child, pid_t wrapper, const jlong* stamps,
                         proc_bsdinfo* info) {
  proc_bsdinfo parent;
  if (child <= 0 || wrapper <= 0 || child == wrapper ||
      !ReadWorkerInfo(wrapper, &parent) ||
      parent.pbi_start_tvsec != static_cast<uint64_t>(stamps[2]) ||
      parent.pbi_start_tvusec != static_cast<uint64_t>(stamps[3])) {
    errno = ESTALE;
    return false;
  }
  if (!ReadWorkerInfo(child, info)) return false;
  if (info->pbi_ppid != static_cast<uint32_t>(wrapper) ||
      info->pbi_start_tvsec != static_cast<uint64_t>(stamps[0]) ||
      info->pbi_start_tvusec != static_cast<uint64_t>(stamps[1])) {
    errno = ESTALE;
    return false;
  }
  return true;
}

static bool ContinueVerifiedWorker(pid_t child, pid_t wrapper, const jlong* stamps,
                                   bool require_stopped) {
  proc_bsdinfo info;
  if (!VerifyWorker(child, wrapper, stamps, &info)) return false;
  if (require_stopped && info.pbi_status != SSTOP) {
    errno = ESTALE;
    return false;
  }
  return ::kill(child, SIGCONT) == 0;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerQuiescence_readIdentity(
    JNIEnv* env, jclass, jint child, jint wrapper) {
  proc_bsdinfo parent, info;
  if (child <= 0 || wrapper <= 0 || child == wrapper ||
      !ReadWorkerInfo(wrapper, &parent) || !ReadWorkerInfo(child, &info) ||
      info.pbi_ppid != static_cast<uint32_t>(wrapper)) {
    PostQuiescenceError(env, "Cannot capture direct clone-private worker child and wrapper");
    return nullptr;
  }
  jlong stamps[] = {static_cast<jlong>(info.pbi_start_tvsec),
                    static_cast<jlong>(info.pbi_start_tvusec),
                    static_cast<jlong>(parent.pbi_start_tvsec),
                    static_cast<jlong>(parent.pbi_start_tvusec)};
  jlongArray result = env->NewLongArray(4);
  if (result != nullptr) env->SetLongArrayRegion(result, 0, 4, stamps);
  return result;
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerQuiescence_stopAndConfirm(
    JNIEnv* env, jclass, jint child, jint wrapper, jlongArray stamp_array) {
  if (stamp_array == nullptr || env->GetArrayLength(stamp_array) != 4) {
    PostQuiescenceError(env, "Missing clone-private worker start stamps");
    return;
  }
  jlong stamps[4];
  env->GetLongArrayRegion(stamp_array, 0, 4, stamps);
  if (env->ExceptionCheck()) return;
  proc_bsdinfo info;
  if (!VerifyWorker(child, wrapper, stamps, &info) || info.pbi_status == SSTOP) {
    PostQuiescenceError(env, "Clone-private worker identity changed or was already stopped");
    return;
  }
  if (::kill(child, SIGSTOP) != 0) {
    PostQuiescenceError(env, "Cannot stop clone-private worker child");
    return;
  }
  // A successful kill only queues SIGSTOP. Never let the caller mutate inputs
  // until proc_pidinfo confirms the exact child has actually stopped.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  bool stopped = false;
  do {
    if (!VerifyWorker(child, wrapper, stamps, &info)) break;
    if (info.pbi_status == SSTOP) {
      stopped = true;
      break;
    }
    timespec delay = {0, 1000000};
    ::nanosleep(&delay, nullptr);
  } while (std::chrono::steady_clock::now() < deadline);
  if (stopped) return;

  // Cancel even a pending SIGSTOP if the exact child is still alive. Never
  // continue a replacement at the same PID if identity verification failed.
  const bool continued = ContinueVerifiedWorker(child, wrapper, stamps, false);
  PostQuiescenceError(env,
      continued ? "Clone-private worker did not stop in time (resumed)"
                : "Clone-private worker did not stop in time; safe resume unavailable");
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerQuiescence_resume(
    JNIEnv* env, jclass, jint child, jint wrapper, jlongArray stamp_array) {
  if (stamp_array == nullptr || env->GetArrayLength(stamp_array) != 4) {
    PostQuiescenceError(env, "Missing clone-private worker start stamps on resume");
    return;
  }
  jlong stamps[4];
  env->GetLongArrayRegion(stamp_array, 0, 4, stamps);
  if (env->ExceptionCheck()) return;
  if (!ContinueVerifiedWorker(child, wrapper, stamps, true)) {
    PostQuiescenceError(env, "Cannot safely resume clone-private worker child");
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerQuiescence_killStopped(
    JNIEnv* env, jclass, jint child, jint wrapper, jlongArray stamp_array) {
  if (stamp_array == nullptr || env->GetArrayLength(stamp_array) != 4) {
    PostQuiescenceError(env, "Missing clone-private worker start stamps on kill");
    return;
  }
  jlong stamps[4];
  env->GetLongArrayRegion(stamp_array, 0, 4, stamps);
  if (env->ExceptionCheck()) return;
  proc_bsdinfo info;
  if (!VerifyWorker(child, wrapper, stamps, &info) || info.pbi_status != SSTOP ||
      ::kill(child, SIGKILL) != 0) {
    PostQuiescenceError(env, "Cannot safely kill stopped clone-private worker child");
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerQuiescence_waitForTerminationNative(
    JNIEnv* env, jclass, jint child, jint wrapper, jlongArray stamp_array,
    jint timeout_millis) {
  if (child <= 0 || wrapper <= 0 || child == wrapper || stamp_array == nullptr ||
      env->GetArrayLength(stamp_array) != 4 || timeout_millis <= 0 ||
      timeout_millis > 5000) {
    PostQuiescenceError(env, "Invalid clone-private worker termination wait");
    return;
  }
  jlong stamps[4];
  env->GetLongArrayRegion(stamp_array, 0, 4, stamps);
  if (env->ExceptionCheck()) return;
  if (stamps[0] <= 0 || stamps[1] < 0 || stamps[1] >= 1000000 ||
      stamps[2] <= 0 || stamps[3] < 0 || stamps[3] >= 1000000) {
    PostQuiescenceError(env, "Invalid clone-private worker start stamps on termination wait");
    return;
  }

  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(timeout_millis);
  while (true) {
    proc_bsdinfo info;
    errno = 0;
    const int bytes = ::proc_pidinfo(child, PROC_PIDTBSDINFO, 0, &info, sizeof(info));
    const int inspect_error = errno;
    if (bytes == sizeof(info)) {
      if (info.pbi_pid != static_cast<uint32_t>(child) ||
          info.pbi_start_tvsec != static_cast<uint64_t>(stamps[0]) ||
          info.pbi_start_tvusec != static_cast<uint64_t>(stamps[1]) ||
          info.pbi_uid != ::geteuid()) {
        PostQuiescenceError(
            env, "Clone-private worker PID reused or identity changed; quarantine tree");
        return;
      }
      if (info.pbi_status == SZOMB) return;
      if (info.pbi_ppid != static_cast<uint32_t>(wrapper)) {
        PostQuiescenceError(env, "Clone-private worker reparented while alive; quarantine tree");
        return;
      }
    } else if (bytes == 0 && (inspect_error == 0 || inspect_error == ESRCH)) {
      // A child exiting while its parent reaps it can briefly be invisible to
      // proc_pidinfo while kill(pid, 0) still succeeds. Only ESRCH confirms
      // absence; otherwise retry until the deadline, verifying any visible PID.
      if (::kill(child, 0) == -1 && errno == ESRCH) return;
    } else {
      PostQuiescenceError(
          env, "Cannot inspect clone-private worker termination; quarantine tree");
      return;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      PostQuiescenceError(env, "Timed out waiting for clone-private worker death; quarantine tree");
      return;
    }
    timespec delay = {0, 1000000};
    if (::nanosleep(&delay, nullptr) == -1 && errno != EINTR) {
      PostQuiescenceError(env, "Cannot wait for clone-private worker death; quarantine tree");
      return;
    }
  }
}

int OpenSandboxParent(const char* root, const char* relative,
                      std::string* basename, bool create_missing,
                      bool* missing_parent) {
  if (missing_parent != nullptr) *missing_parent = false;
  int fd = ::open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return -1;
  char physical_root[PATH_MAX];
  if (::fcntl(fd, F_GETPATH, physical_root) == -1) {
    const int error = errno;
    ::close(fd);
    errno = error;
    return -1;
  }
  if (strcmp(physical_root, root) != 0) {
    ::close(fd);
    errno = ESTALE;
    return -1;
  }
  const std::string path(relative);
  if (path.empty() || path.front() == '/') {
    ::close(fd);
    errno = EINVAL;
    return -1;
  }
  for (size_t start = 0; start <= path.size();) {
    const size_t end = path.find('/', start);
    const std::string component = path.substr(start, end - start);
    if (component.empty() || component == "." || component == "..") {
      ::close(fd);
      errno = EINVAL;
      return -1;
    }
    if (end == std::string::npos) break;
    start = end + 1;
  }
  size_t begin = 0;
  size_t separator;
  while ((separator = path.find('/', begin)) != std::string::npos) {
    const std::string component = path.substr(begin, separator - begin);
    int next = ::openat(fd, component.c_str(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (next < 0 && errno == ENOENT && create_missing) {
      if (::mkdirat(fd, component.c_str(), 0777) == 0 || errno == EEXIST) {
        next = ::openat(fd, component.c_str(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      }
    }
    if (next < 0) {
      const int error = errno;
      if (missing_parent != nullptr && !create_missing && error == ENOENT) {
        *missing_parent = true;
      }
      ::close(fd);
      errno = error;
      return -1;
    }
    ::close(fd);
    fd = next;
    begin = separator + 1;
  }
  *basename = path.substr(begin);
  return fd;
}

int DeleteSandboxEntry(int parent_fd, const char* name) {
  struct stat stat;
  if (::fstatat(parent_fd, name, &stat, AT_SYMLINK_NOFOLLOW) == -1) {
    return errno == ENOENT ? 0 : -1;
  }
  if (!S_ISDIR(stat.st_mode)) return ::unlinkat(parent_fd, name, 0);

  int child_fd = ::openat(parent_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (child_fd < 0 && errno == EACCES) {
    // The name is resolved relative to the already opened parent and the chmod
    // must never follow a symlink substituted after fstatat.
    if (::fchmodat(parent_fd, name, (stat.st_mode & 07777) | S_IRWXU,
                   AT_SYMLINK_NOFOLLOW) == -1) {
      return -1;
    }
    child_fd = ::openat(parent_fd, name,
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  }
  if (child_fd < 0) return -1;
  // Inputs may preserve a read-only directory mode; only the private clone is changed.
  if (::fchmod(child_fd, (stat.st_mode & 07777) | S_IRWXU) == -1) {
    const int error = errno;
    ::close(child_fd);
    errno = error;
    return -1;
  }
  DIR* dir = ::fdopendir(child_fd);
  if (dir == nullptr) {
    const int error = errno;
    ::close(child_fd);
    errno = error;
    return -1;
  }
  std::vector<std::string> entries;
  errno = 0;
  while (struct dirent* entry = ::readdir(dir)) {
    if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
      entries.emplace_back(entry->d_name);
    }
    errno = 0;
  }
  int error = errno;
  if (error == 0) {
    for (const auto& entry : entries) {
      if (DeleteSandboxEntry(::dirfd(dir), entry.c_str()) == -1) {
        error = errno;
        break;
      }
    }
  }
  ::closedir(dir);
  if (error != 0) {
    errno = error;
    return -1;
  }
  return ::unlinkat(parent_fd, name, AT_REMOVEDIR);
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_ContainedCopyingSandboxedSpawn_deleteClonedPath(
    JNIEnv* env, jclass, jstring sandbox_root, jstring target_relative) {
  JStringLatin1Holder root_chars(env, sandbox_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return;
  std::string basename;
  const int parent_fd = OpenSandboxParent(root_chars, target_chars, &basename);
  if (parent_fd < 0) {
    PostNativePosixFilesException(env, errno, "open cloned sandbox cleanup parent");
    return;
  }
  const int result = DeleteSandboxEntry(parent_fd, basename.c_str());
  const int error = errno;
  ::close(parent_fd);
  if (result == -1) {
    PostNativePosixFilesException(env, error, "delete cloned sandbox path");
  }
}

// Reuse the descriptor-relative, nofollow sandbox removal for stale private inputs.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerIncrementalInputs_deleteEntry(
    JNIEnv* env, jclass, jstring stage_root, jstring target_relative) {
  JStringLatin1Holder root_chars(env, stage_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return;
  std::string basename;
  const int parent = OpenSandboxParent(root_chars, target_chars, &basename);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open private input parent");
    return;
  }
  const int result = DeleteSandboxEntry(parent, basename.c_str());
  const int error = errno;
  ::close(parent);
  if (result == -1) PostNativePosixFilesException(env, error, "delete stale private input");
}

// Both leaves are resolved through pinned, nofollow parents beneath the same
// physical APFS base. Never replace an existing target, including a symlink.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerIncrementalInputs_moveEntry(
    JNIEnv* env, jclass, jstring worker_base, jstring donor_relative,
    jstring stage_relative, jlongArray root_identities) {
  const jsize identity_count =
      root_identities == nullptr ? 0 : env->GetArrayLength(root_identities);
  if (identity_count != 4 && identity_count != 6) {
    PostNativePosixFilesException(env, EINVAL, "missing private input root identities");
    return;
  }
  const bool nested_stage = identity_count == 6;
  jlong identities[6];
  env->GetLongArrayRegion(root_identities, 0, identity_count, identities);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder base_chars(env, worker_base);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder donor_chars(env, donor_relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_chars(env, stage_relative);
  if (env->ExceptionCheck()) return;

  const std::string donor_path(static_cast<const char*>(donor_chars));
  const std::string stage_path(static_cast<const char*>(stage_chars));
  const size_t donor_slash = donor_path.find('/');
  const size_t stage_slash = stage_path.find('/');
  constexpr char kNestedStagePrefix[] = "worker/inputs/";
  if (donor_slash == std::string::npos || stage_slash == std::string::npos ||
      donor_path.substr(0, donor_slash) == stage_path.substr(0, stage_slash) ||
      (nested_stage &&
       (stage_path.compare(0, sizeof(kNestedStagePrefix) - 1, kNestedStagePrefix) != 0 ||
        stage_path.size() == sizeof(kNestedStagePrefix) - 1))) {
    PostNativePosixFilesException(env, EINVAL, "invalid private input move roots");
    return;
  }

  std::string donor_name, stage_name, donor_root, stage_root;
  int donor_base = OpenSandboxParent(
      base_chars, donor_path.substr(0, donor_slash).c_str(), &donor_root);
  if (donor_base < 0) {
    PostNativePosixFilesException(env, errno, "open private input donor base");
    return;
  }
  int stage_base = OpenSandboxParent(
      base_chars, stage_path.substr(0, stage_slash).c_str(), &stage_root);
  int donor_parent = -1, stage_parent = -1, donor_fd = -1;
  int stage_worker_fd = -1, stage_inputs_fd = -1;
  std::vector<std::pair<int, std::string>> stage_ancestors;
  auto finish = [&](int error, const char* operation) {
    if (donor_fd >= 0) ::close(donor_fd);
    if (stage_parent >= 0) ::close(stage_parent);
    for (const auto& ancestor : stage_ancestors) {
      if (ancestor.first != stage_inputs_fd) ::close(ancestor.first);
    }
    if (stage_inputs_fd >= 0) ::close(stage_inputs_fd);
    if (stage_worker_fd >= 0) ::close(stage_worker_fd);
    if (donor_parent >= 0) ::close(donor_parent);
    if (stage_base >= 0) ::close(stage_base);
    ::close(donor_base);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
  };
  if (stage_base < 0) {
    finish(errno, "open private input stage base");
    return;
  }

  struct stat base, other_base, donor_dir, stage_dir, donor_parent_stat, stage_parent_stat;
  struct statfs fs;
  auto rootsMatch = [&]() {
    return ::fstatat(donor_base, donor_root.c_str(), &donor_dir,
                     AT_SYMLINK_NOFOLLOW) == 0 &&
           ::fstatat(stage_base, stage_root.c_str(), &stage_dir,
                     AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISDIR(donor_dir.st_mode) && S_ISDIR(stage_dir.st_mode) &&
           donor_dir.st_dev == base.st_dev && stage_dir.st_dev == base.st_dev &&
           static_cast<jlong>(donor_dir.st_dev) == identities[0] &&
           static_cast<jlong>(donor_dir.st_ino) == identities[1] &&
           static_cast<jlong>(stage_dir.st_dev) == identities[2] &&
           static_cast<jlong>(stage_dir.st_ino) == identities[3];
  };
  auto nestedStageMatches = [&]() {
    struct stat worker_named, worker_opened, inputs_named, inputs_opened;
    return stage_worker_fd >= 0 && stage_inputs_fd >= 0 &&
           ::fstatat(stage_base, stage_root.c_str(), &worker_named,
                     AT_SYMLINK_NOFOLLOW) == 0 &&
           ::fstat(stage_worker_fd, &worker_opened) == 0 &&
           ::fstatat(stage_worker_fd, "inputs", &inputs_named,
                     AT_SYMLINK_NOFOLLOW) == 0 &&
           ::fstat(stage_inputs_fd, &inputs_opened) == 0 &&
           S_ISDIR(worker_named.st_mode) && S_ISDIR(worker_opened.st_mode) &&
           S_ISDIR(inputs_named.st_mode) && S_ISDIR(inputs_opened.st_mode) &&
           worker_named.st_dev == base.st_dev && inputs_named.st_dev == base.st_dev &&
           worker_named.st_dev == worker_opened.st_dev &&
           worker_named.st_ino == worker_opened.st_ino &&
           inputs_named.st_dev == inputs_opened.st_dev &&
           inputs_named.st_ino == inputs_opened.st_ino &&
           static_cast<jlong>(worker_opened.st_dev) == identities[2] &&
           static_cast<jlong>(worker_opened.st_ino) == identities[3] &&
           static_cast<jlong>(inputs_opened.st_dev) == identities[4] &&
           static_cast<jlong>(inputs_opened.st_ino) == identities[5];
  };
  auto stageAncestryMatches = [&]() {
    if (!nestedStageMatches()) return false;
    for (size_t i = 0; i < stage_ancestors.size(); ++i) {
      struct stat named, opened;
      const int child = i + 1 == stage_ancestors.size()
                            ? stage_parent : stage_ancestors[i + 1].first;
      if (::fstatat(stage_ancestors[i].first, stage_ancestors[i].second.c_str(),
                    &named, AT_SYMLINK_NOFOLLOW) == -1 ||
          ::fstat(child, &opened) == -1 || !S_ISDIR(named.st_mode) ||
          named.st_dev != base.st_dev || named.st_dev != opened.st_dev ||
          named.st_ino != opened.st_ino) return false;
    }
    return true;
  };
  if (::fstat(donor_base, &base) == -1 ||
      ::fstat(stage_base, &other_base) == -1 ||
      other_base.st_dev != base.st_dev || other_base.st_ino != base.st_ino ||
      ::fstatfs(donor_base, &fs) == -1 ||
      strcmp(fs.f_fstypename, "apfs") != 0 || !rootsMatch()) {
    finish(ESTALE, "private input move roots changed or are not APFS directories");
    return;
  }
  donor_parent = OpenSandboxParent(base_chars, donor_chars, &donor_name);
  if (donor_parent < 0) {
    finish(errno, "open private input donor parent without following links");
    return;
  }
  if (nested_stage) {
    stage_worker_fd = ::openat(stage_base, stage_root.c_str(),
                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (stage_worker_fd < 0) {
      finish(errno, "pin private worker directory without following links");
      return;
    }
    stage_inputs_fd = ::openat(stage_worker_fd, "inputs",
                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (stage_inputs_fd < 0 || !nestedStageMatches() || !rootsMatch()) {
      finish(ESTALE, "private worker inputs changed before opening target parent");
      return;
    }
    const std::string suffix = stage_path.substr(sizeof(kNestedStagePrefix) - 1);
    for (size_t begin = 0; begin <= suffix.size();) {
      const size_t slash = suffix.find('/', begin);
      const std::string component = suffix.substr(begin, slash - begin);
      if (component.empty() || component == "." || component == "..") {
        finish(EINVAL, "invalid private worker input target");
        return;
      }
      if (slash == std::string::npos) break;
      begin = slash + 1;
    }
    // Retain each parent fd to recheck the named chain around publication.
    int current = stage_inputs_fd;
    size_t begin = 0, slash;
    while ((slash = suffix.find('/', begin)) != std::string::npos) {
      const std::string component = suffix.substr(begin, slash - begin);
      int next = ::openat(current, component.c_str(),
                          O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (next < 0) {
        const int error = errno;
        if (current != stage_inputs_fd) ::close(current);
        finish(error, "open private worker input target parent without following links");
        return;
      }
      stage_ancestors.emplace_back(current, component);
      current = next;
      begin = slash + 1;
    }
    stage_name = suffix.substr(begin);
    stage_parent = current == stage_inputs_fd ? ::dup(current) : current;
  } else {
    stage_parent = OpenSandboxParent(base_chars, stage_chars, &stage_name);
  }
  if (stage_parent < 0) {
    finish(errno, "open private input stage parent without following links");
    return;
  }
  if (::fstat(donor_parent, &donor_parent_stat) == -1 ||
      ::fstat(stage_parent, &stage_parent_stat) == -1 ||
      donor_parent_stat.st_dev != base.st_dev || stage_parent_stat.st_dev != base.st_dev ||
      !rootsMatch() || (nested_stage && !stageAncestryMatches())) {
    finish(ESTALE, "private input move parents changed");
    return;
  }
  struct stat donor, opened, moved;
  if (::fstatat(donor_parent, donor_name.c_str(), &donor,
                AT_SYMLINK_NOFOLLOW) == -1 || !S_ISREG(donor.st_mode) ||
      donor.st_nlink != 1 || donor.st_dev != base.st_dev) {
    finish(ESTALE, "private input donor is not a single-link APFS file");
    return;
  }
  donor_fd = ::openat(donor_parent, donor_name.c_str(),
                      O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (donor_fd < 0 || ::fstat(donor_fd, &opened) == -1 ||
      opened.st_dev != donor.st_dev || opened.st_ino != donor.st_ino ||
      opened.st_mode != donor.st_mode || opened.st_size != donor.st_size ||
      opened.st_mtimespec.tv_sec != donor.st_mtimespec.tv_sec ||
      opened.st_mtimespec.tv_nsec != donor.st_mtimespec.tv_nsec ||
      opened.st_ctimespec.tv_sec != donor.st_ctimespec.tv_sec ||
      opened.st_ctimespec.tv_nsec != donor.st_ctimespec.tv_nsec) {
    finish(ESTALE, "private input donor changed before move");
    return;
  }
  if (nested_stage && (!rootsMatch() || !stageAncestryMatches())) {
    finish(ESTALE, "private worker inputs changed before move");
    return;
  }
  if (::renameatx_np(donor_parent, donor_name.c_str(), stage_parent,
                     stage_name.c_str(), RENAME_EXCL) == -1) {
    finish(errno, "move private input without replacing a stage entry");
    return;
  }
  if (nested_stage && (!rootsMatch() || !stageAncestryMatches())) {
    finish(ESTALE, "private worker inputs changed during move");
    return;
  }
  int reopened_donor = OpenSandboxParent(base_chars, donor_chars, &donor_name);
  int reopened_stage = OpenSandboxParent(base_chars, stage_chars, &stage_name);
  struct stat donor_now, stage_now;
  bool parents_unchanged =
      reopened_donor >= 0 && reopened_stage >= 0 &&
      ::fstat(reopened_donor, &donor_now) == 0 &&
      ::fstat(reopened_stage, &stage_now) == 0 &&
      donor_now.st_dev == donor_parent_stat.st_dev &&
      donor_now.st_ino == donor_parent_stat.st_ino &&
      stage_now.st_dev == stage_parent_stat.st_dev &&
      stage_now.st_ino == stage_parent_stat.st_ino;
  if (reopened_donor >= 0) ::close(reopened_donor);
  if (reopened_stage >= 0) ::close(reopened_stage);
  if (!parents_unchanged || !rootsMatch() ||
      (nested_stage && !stageAncestryMatches()) ||
      ::fstatat(stage_parent, stage_name.c_str(), &moved,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      !S_ISREG(moved.st_mode) || moved.st_nlink != 1 ||
      moved.st_dev != opened.st_dev || moved.st_ino != opened.st_ino) {
    finish(ESTALE, "private input move changed during publication");
    return;
  }
  finish(0, "");
}

// Snapshot only the opened private directory, never a host path or a followed
// worker/inputs symlink. The caller owns the base and validates both trees.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInputs_clonePrivateInputs(
    JNIEnv* env, jclass, jstring worker_base, jstring worker_name,
    jstring stage_name) {
  JStringLatin1Holder base_chars(env, worker_base);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder worker_chars(env, worker_name);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_chars(env, stage_name);
  if (env->ExceptionCheck()) return;
  const std::string source_relative =
      std::string(static_cast<const char*>(worker_chars)) + "/inputs";
  std::string source_name, target_name;
  int source_parent = OpenSandboxParent(base_chars, source_relative.c_str(), &source_name);
  if (source_parent < 0) {
    PostNativePosixFilesException(env, errno, "open private worker input parent");
    return;
  }
  int target_parent = OpenSandboxParent(base_chars, stage_chars, &target_name);
  if (target_parent < 0) {
    const int error = errno;
    ::close(source_parent);
    PostNativePosixFilesException(env, error, "open private worker snapshot parent");
    return;
  }
  int source_fd = -1;
  bool cloned = false;
  auto finish = [&](int error, const char* operation) {
    if (error != 0 && cloned &&
        DeleteSandboxEntry(target_parent, target_name.c_str()) == -1) {
      // The Java caller cannot safely use a failed snapshot. Report both errors.
      operation = "clean up failed private worker input snapshot";
      error = errno;
    }
    if (source_fd >= 0) ::close(source_fd);
    ::close(target_parent);
    ::close(source_parent);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
  };
  struct stat source, before, after, target;
  if (::fstatat(source_parent, source_name.c_str(), &before,
                AT_SYMLINK_NOFOLLOW) == -1) {
    finish(errno, "stat private worker inputs");
    return;
  }
  if (!S_ISDIR(before.st_mode)) {
    finish(EINVAL, "reject non-directory private worker inputs");
    return;
  }
  source_fd = ::openat(source_parent, source_name.c_str(),
                       O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (source_fd < 0) {
    finish(errno, "open private worker inputs");
    return;
  }
  if (::fstat(source_fd, &source) == -1) {
    finish(errno, "stat opened private worker inputs");
    return;
  }
  if (source.st_dev != before.st_dev || source.st_ino != before.st_ino) {
    finish(ESTALE, "private worker inputs changed before snapshot");
    return;
  }
  if (::fstatat(target_parent, target_name.c_str(), &target,
                AT_SYMLINK_NOFOLLOW) == 0) {
    finish(EEXIST, "reserve private worker snapshot name");
    return;
  }
  if (errno != ENOENT) {
    finish(errno, "reserve private worker snapshot name");
    return;
  }
  if (::fclonefileat(source_fd, target_parent, target_name.c_str(),
                     CLONE_NOFOLLOW_ANY | CLONE_RESOLVE_BENEATH) == -1) {
    const int error = errno;
    // Only this newly chosen, previously absent name may be removed on failure.
    if (error != EEXIST &&
        ::fstatat(target_parent, target_name.c_str(), &target,
                  AT_SYMLINK_NOFOLLOW) == 0) {
      cloned = true;
    }
    finish(error, "clone private worker inputs");
    return;
  }
  cloned = true;
  if (::fstat(source_fd, &after) == -1 ||
      ::fstatat(source_parent, source_name.c_str(), &before,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      ::fstatat(target_parent, target_name.c_str(), &target,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      !S_ISDIR(after.st_mode) || !S_ISDIR(before.st_mode) ||
      !S_ISDIR(target.st_mode) || source.st_dev != after.st_dev ||
      source.st_ino != after.st_ino || source.st_dev != before.st_dev ||
      source.st_ino != before.st_ino ||
      (source.st_dev == target.st_dev && source.st_ino == target.st_ino)) {
    finish(ESTALE, "verify private worker input snapshot roots");
    return;
  }
  finish(0, "");
}

// Pin the entire named path, including the absolute root path: open(root)
// alone would still follow symlinks in its host-side ancestors.
struct DeclaredClonePath {
  std::vector<int> dirs;
  std::vector<std::string> names;
  size_t root_index = 0;
  std::string leaf;

  ~DeclaredClonePath() {
    for (int fd : dirs) ::close(fd);
  }
};
static bool ExactDeclaredCloneString(JNIEnv* env, jstring original,
                                     std::string_view converted) {
  const jsize length = env->GetStringLength(original);
  if (length <= 0 || length >= PATH_MAX ||
      converted.size() != static_cast<size_t>(length)) return false;
  const jchar* characters = env->GetStringChars(original, nullptr);
  if (characters == nullptr) return false;
  bool exact = true;
  for (jsize i = 0; i < length; ++i) {
    if (characters[i] != static_cast<unsigned char>(converted[i])) {
      exact = false;
      break;
    }
  }
  env->ReleaseStringChars(original, characters);
  return exact;
}

static bool AppendDeclaredCloneComponents(std::string_view path, bool absolute,
                                          bool has_leaf, DeclaredClonePath* opened) {
  if (path.empty() || path.size() >= PATH_MAX ||
      (path.front() == '/') != absolute || path.find('\0') != path.npos) {
    errno = EINVAL;
    return false;
  }
  size_t begin = absolute ? 1 : 0;
  if (begin == path.size()) {
    errno = EINVAL;
    return false;
  }
  while (begin < path.size()) {
    const size_t end = path.find('/', begin);
    const size_t length = (end == path.npos ? path.size() : end) - begin;
    if (length == 0 || length > NAME_MAX ||
        path.substr(begin, length) == "." || path.substr(begin, length) == ".." ||
        opened->dirs.size() >= 128) {
      errno = EINVAL;
      return false;
    }
    std::string component(path.substr(begin, length));
    if (end == path.npos && has_leaf) {
      opened->leaf = std::move(component);
      return true;
    }
    const int child = ::openat(opened->dirs.back(), component.c_str(),
                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (child < 0) return false;
    opened->names.push_back(std::move(component));
    opened->dirs.push_back(child);
    if (end == path.npos) return true;
    begin = end + 1;
  }
  errno = EINVAL;
  return false;
}

static bool OpenDeclaredClonePath(std::string_view root, std::string_view relative,
                                  DeclaredClonePath* opened) {
  const int slash = ::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (slash < 0) return false;
  opened->dirs.push_back(slash);
  if (!AppendDeclaredCloneComponents(root, /*absolute=*/true, /*has_leaf=*/false,
                                     opened)) return false;
  opened->root_index = opened->dirs.size() - 1;
  return AppendDeclaredCloneComponents(relative, /*absolute=*/false,
                                       /*has_leaf=*/true, opened);
}

static bool DeclaredClonePathMatches(const DeclaredClonePath& path,
                                     jlong root_dev, jlong root_ino) {
  struct stat named, opened, root;
  if (::lstat("/", &named) == -1 || ::fstat(path.dirs.front(), &opened) == -1 ||
      !S_ISDIR(named.st_mode) || named.st_dev != opened.st_dev ||
      named.st_ino != opened.st_ino ||
      ::fstat(path.dirs[path.root_index], &root) == -1 ||
      !S_ISDIR(root.st_mode) || static_cast<jlong>(root.st_dev) != root_dev ||
      static_cast<jlong>(root.st_ino) != root_ino) return false;
  for (size_t i = 1; i < path.dirs.size(); ++i) {
    if (::fstatat(path.dirs[i - 1], path.names[i - 1].c_str(), &named,
                  AT_SYMLINK_NOFOLLOW) == -1 ||
        ::fstat(path.dirs[i], &opened) == -1 || !S_ISDIR(named.st_mode) ||
        !S_ISDIR(opened.st_mode) || named.st_dev != opened.st_dev ||
        named.st_ino != opened.st_ino ||
        (i > path.root_index && named.st_dev != root.st_dev)) return false;
  }
  return true;
}

static bool SameDeclaredCloneSource(const struct stat& expected,
                                    const struct stat& actual) {
  return S_ISREG(actual.st_mode) && actual.st_nlink == 1 &&
         actual.st_dev == expected.st_dev && actual.st_ino == expected.st_ino &&
         actual.st_mode == expected.st_mode && actual.st_size == expected.st_size &&
         actual.st_mtimespec.tv_sec == expected.st_mtimespec.tv_sec &&
         actual.st_mtimespec.tv_nsec == expected.st_mtimespec.tv_nsec &&
         actual.st_ctimespec.tv_sec == expected.st_ctimespec.tv_sec &&
         actual.st_ctimespec.tv_nsec == expected.st_ctimespec.tv_nsec &&
         actual.st_nlink == expected.st_nlink;
}
// Only a declared single-link workspace file may enter the private worker
// stage. Never resolve a host symlink or replace an existing stage entry.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInputs_cloneDeclaredWorkspaceSource(
    JNIEnv* env, jclass, jstring source_root, jstring source_relative,
    jstring stage_root, jstring stage_relative, jlongArray root_identities) {
  if (source_root == nullptr || source_relative == nullptr ||
      stage_root == nullptr || stage_relative == nullptr ||
      root_identities == nullptr || env->GetArrayLength(root_identities) != 4) {
    PostNativePosixFilesException(env, EINVAL, "invalid declared worker clone arguments");
    return;
  }
  jlong identities[4];
  env->GetLongArrayRegion(root_identities, 0, 4, identities);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder source_root_chars(env, source_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder source_chars(env, source_relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_root_chars(env, stage_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_chars(env, stage_relative);
  if (env->ExceptionCheck()) return;

  const std::string_view source_root_path = static_cast<std::string_view>(source_root_chars);
  const std::string_view source_relative_path = static_cast<std::string_view>(source_chars);
  const std::string_view stage_root_path = static_cast<std::string_view>(stage_root_chars);
  const std::string_view stage_relative_path = static_cast<std::string_view>(stage_chars);
  if (!ExactDeclaredCloneString(env, source_root, source_root_path) ||
      !ExactDeclaredCloneString(env, source_relative, source_relative_path) ||
      !ExactDeclaredCloneString(env, stage_root, stage_root_path) ||
      !ExactDeclaredCloneString(env, stage_relative, stage_relative_path)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid declared worker clone path encoding");
    }
    return;
  }
  DeclaredClonePath source_path, stage_path;
  if (!OpenDeclaredClonePath(source_root_path, source_relative_path, &source_path) ||
      !OpenDeclaredClonePath(stage_root_path, stage_relative_path, &stage_path)) {
    PostNativePosixFilesException(env, errno, "open declared worker clone parents");
    return;
  }
  auto pathsMatch = [&]() {
    return DeclaredClonePathMatches(source_path, identities[0], identities[1]) &&
           DeclaredClonePathMatches(stage_path, identities[2], identities[3]);
  };
  if (!pathsMatch()) {
    PostNativePosixFilesException(env, ESTALE, "declared worker clone roots changed");
    return;
  }

  const int source_parent = source_path.dirs.back();
  const int stage_parent = stage_path.dirs.back();
  struct stat before, opened, after, named, target;
  if (::fstatat(source_parent, source_path.leaf.c_str(), &before,
                AT_SYMLINK_NOFOLLOW) == -1) {
    PostNativePosixFilesException(env, errno, "stat declared workspace source");
    return;
  }
  if (!S_ISREG(before.st_mode) || before.st_nlink != 1 ||
      static_cast<jlong>(before.st_dev) != identities[0] ||
      identities[0] != identities[2]) {
    PostNativePosixFilesException(env, ESTALE, "unsafe declared workspace source");
    return;
  }
  const int source_fd = ::openat(source_parent, source_path.leaf.c_str(),
                                 O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (source_fd < 0) {
    PostNativePosixFilesException(env, errno, "open declared workspace source");
    return;
  }
  auto finish = [&](int error, const char* operation) {
    ::close(source_fd);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
  };
  if (::fstat(source_fd, &opened) == -1 ||
      ::fstatat(source_parent, source_path.leaf.c_str(), &named,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      !SameDeclaredCloneSource(before, opened) ||
      !SameDeclaredCloneSource(before, named) || !pathsMatch()) {
    finish(ESTALE, "declared workspace source changed before clone");
    return;
  }
  if (::fstatat(stage_parent, stage_path.leaf.c_str(), &target,
                AT_SYMLINK_NOFOLLOW) == 0) {
    finish(EEXIST, "declared worker clone destination already exists");
    return;
  }
  if (errno != ENOENT) {
    finish(errno, "inspect declared worker clone destination");
    return;
  }
  if (!pathsMatch() ||
      ::fstatat(source_parent, source_path.leaf.c_str(), &named,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      !SameDeclaredCloneSource(before, named)) {
    finish(ESTALE, "declared worker clone parents or source changed");
    return;
  }
  if (::fclonefileat(source_fd, stage_parent, stage_path.leaf.c_str(),
                     CLONE_NOFOLLOW_ANY | CLONE_RESOLVE_BENEATH) == -1) {
    finish(errno, "clone declared workspace source into worker stage");
    return;
  }
  const int target_fd = ::openat(stage_parent, stage_path.leaf.c_str(),
                                 O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (target_fd < 0) {
    finish(errno, "open declared worker clone destination");
    return;
  }
  const bool verified = pathsMatch() && ::fstat(source_fd, &after) == 0 &&
      ::fstatat(source_parent, source_path.leaf.c_str(), &named,
                AT_SYMLINK_NOFOLLOW) == 0 &&
      SameDeclaredCloneSource(before, after) && SameDeclaredCloneSource(before, named) &&
      ::fstat(target_fd, &target) == 0 && S_ISREG(target.st_mode) &&
      target.st_nlink == 1 && static_cast<jlong>(target.st_dev) == identities[2] &&
      (target.st_dev != before.st_dev || target.st_ino != before.st_ino) &&
      ::fstatat(stage_parent, stage_path.leaf.c_str(), &named,
                AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(named.st_mode) &&
      named.st_nlink == 1 && named.st_dev == target.st_dev &&
      named.st_ino == target.st_ino && named.st_mode == target.st_mode &&
      named.st_size == target.st_size && pathsMatch();
  ::close(target_fd);
  finish(verified ? 0 : ESTALE, "declared worker clone changed during publication");
}

// Exchange a worker's read-only input directory with a fully prepared sibling.
// Both parents are pinned beneath one physical base, and neither leaf may be a link.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInputSwap_swapDirectories(
    JNIEnv* env, jclass, jstring worker_base, jstring active_relative,
    jstring staged_relative) {
  JStringLatin1Holder base_chars(env, worker_base);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder active_chars(env, active_relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder staged_chars(env, staged_relative);
  if (env->ExceptionCheck()) return;

  std::string active_name;
  const int active_parent = OpenSandboxParent(base_chars, active_chars, &active_name);
  if (active_parent < 0) {
    PostNativePosixFilesException(env, errno, "open worker input parent");
    return;
  }
  std::string staged_name;
  const int staged_parent = OpenSandboxParent(base_chars, staged_chars, &staged_name);
  if (staged_parent < 0) {
    const int error = errno;
    ::close(active_parent);
    PostNativePosixFilesException(env, error, "open staged worker input parent");
    return;
  }
  struct stat active, staged;
  int error = 0;
  if (::fstatat(active_parent, active_name.c_str(), &active,
                AT_SYMLINK_NOFOLLOW) == -1 ||
      ::fstatat(staged_parent, staged_name.c_str(), &staged,
                AT_SYMLINK_NOFOLLOW) == -1) {
    error = errno;
  } else if (!S_ISDIR(active.st_mode) || !S_ISDIR(staged.st_mode) ||
             (active.st_dev == staged.st_dev && active.st_ino == staged.st_ino)) {
    error = EINVAL;
  } else if (::renameatx_np(active_parent, active_name.c_str(), staged_parent,
                             staged_name.c_str(), RENAME_SWAP) == -1) {
    error = errno;
  } else {
    struct stat new_active, old_active;
    if (::fstatat(active_parent, active_name.c_str(), &new_active,
                  AT_SYMLINK_NOFOLLOW) == -1 ||
        ::fstatat(staged_parent, staged_name.c_str(), &old_active,
                  AT_SYMLINK_NOFOLLOW) == -1 ||
        new_active.st_dev != staged.st_dev || new_active.st_ino != staged.st_ino ||
        old_active.st_dev != active.st_dev || old_active.st_ino != active.st_ino) {
      error = ESTALE;
    }
  }
  ::close(staged_parent);
  ::close(active_parent);
  if (error != 0) {
    PostNativePosixFilesException(env, error, "swap clone-private worker inputs");
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInputSwap_deleteStagedDirectory(
    JNIEnv* env, jclass, jstring worker_base, jstring staged_relative) {
  JStringLatin1Holder base_chars(env, worker_base);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder staged_chars(env, staged_relative);
  if (env->ExceptionCheck()) return;
  std::string staged_name;
  const int parent = OpenSandboxParent(base_chars, staged_chars, &staged_name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open old worker input parent");
    return;
  }
  const int result = DeleteSandboxEntry(parent, staged_name.c_str());
  const int error = errno;
  ::close(parent);
  if (result == -1) {
    PostNativePosixFilesException(env, error, "delete old worker inputs");
  }
}

static bool InlineOutputInterrupted(JNIEnv* env) {
  jclass thread = env->FindClass("java/lang/Thread");
  if (thread == nullptr) return true;
  jmethodID current = env->GetStaticMethodID(thread, "currentThread", "()Ljava/lang/Thread;");
  jmethodID interrupted = env->GetMethodID(thread, "isInterrupted", "()Z");
  if (current == nullptr || interrupted == nullptr) return true;
  jobject instance = env->CallStaticObjectMethod(thread, current);
  if (instance == nullptr || env->ExceptionCheck()) return true;
  jboolean result = env->CallBooleanMethod(instance, interrupted);
  env->DeleteLocalRef(instance);
  return result == JNI_TRUE || env->ExceptionCheck();
}

static void PostInlineInterrupted(JNIEnv* env) {
  if (env->ExceptionCheck()) return;
  jclass exception = env->FindClass("java/lang/InterruptedException");
  if (exception != nullptr) env->ThrowNew(exception, "Interrupted before inline publication");
}

static bool InlineNoAcl(int fd) {
  errno = 0;
  acl_t acl = ::acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
  if (acl == nullptr) return errno == ENOENT;
  ::acl_free(acl);
  errno = EACCES;
  return false;
}

static constexpr char kInlineStageLeaf[] = "output";

static bool InlineTrustedParent(int fd, const struct stat& expected) {
  struct stat current;
  if (::fstat(fd, &current) == -1) return false;
  if (S_ISDIR(current.st_mode) && current.st_dev == expected.st_dev &&
      current.st_ino == expected.st_ino && current.st_uid == ::geteuid() &&
      (current.st_mode & 0022) == 0 && InlineNoAcl(fd)) return true;
  errno = ESTALE;
  return false;
}

static bool InlineStageDirectory(int parent, const char* name, int fd,
                                 const struct stat& expected) {
  struct stat opened, named;
  if (::fstat(fd, &opened) == -1 ||
      ::fstatat(parent, name, &named, AT_SYMLINK_NOFOLLOW) == -1) return false;
  if (S_ISDIR(opened.st_mode) && S_ISDIR(named.st_mode) &&
      opened.st_dev == expected.st_dev && opened.st_ino == expected.st_ino &&
      named.st_dev == expected.st_dev && named.st_ino == expected.st_ino &&
      opened.st_uid == ::geteuid() && (opened.st_mode & 07777) == 0700 &&
      InlineNoAcl(fd)) return true;
  errno = ESTALE;
  return false;
}

// The response bytes, not a path under worker out/, are the only input to this operation.
extern "C" JNIEXPORT jobject JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_publishBytes(
    JNIEnv* env, jclass, jstring host_root, jstring relative, jbyteArray bytes,
    jboolean interrupt_for_testing) {
  JStringLatin1Holder root_chars(env, host_root);
  if (env->ExceptionCheck()) return nullptr;
  JStringLatin1Holder relative_chars(env, relative);
  if (env->ExceptionCheck()) return nullptr;
  if (bytes == nullptr || env->GetArrayLength(bytes) > 1024 * 1024) {
    PostNativePosixFilesException(env, EINVAL, "invalid inline output bytes");
    return nullptr;
  }
  std::string name;
  const int parent = OpenSandboxParent(root_chars, relative_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open inline host output parent");
    return nullptr;
  }
  std::string stage;
  int stage_dir = -1;
  int staged_fd = -1;
  int old_fd = -1;
  bool directory_created = false;
  bool staged = false;
  struct stat dir_stat = {}, stage_stat = {};
  auto cleanup = [&]() {
    if (staged_fd >= 0) ::close(staged_fd);
    if (directory_created && stage_dir >= 0 &&
        InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat)) {
      struct stat named;
      if (staged && ::fstatat(stage_dir, kInlineStageLeaf, &named,
                             AT_SYMLINK_NOFOLLOW) == 0 &&
          S_ISREG(named.st_mode) && named.st_dev == stage_stat.st_dev &&
          named.st_ino == stage_stat.st_ino) {
        ::unlinkat(stage_dir, kInlineStageLeaf, 0);
      }
      ::unlinkat(parent, stage.c_str(), AT_REMOVEDIR);
    }
    if (stage_dir >= 0) ::close(stage_dir);
    if (old_fd >= 0) ::close(old_fd);
    ::close(parent);
  };
  auto finish = [&](int error, const char* operation) -> jobject {
    cleanup();
    if (!env->ExceptionCheck()) PostNativePosixFilesException(env, error, operation);
    return nullptr;
  };
  struct stat parent_stat, existing;
  struct statfs fs;
  if (::fstat(parent, &parent_stat) == -1 || ::fstatfs(parent, &fs) == -1) {
    return finish(errno, "stat inline host output parent");
  }
  if (!S_ISDIR(parent_stat.st_mode) || strcmp(fs.f_fstypename, "apfs") != 0) {
    return finish(EINVAL, "inline host parent must be an APFS directory");
  }
  // An inherited ACL on the new directory could grant a reader a persistent
  // descriptor before we can remove it. Refuse such parents before mkdirat.
  if (!InlineTrustedParent(parent, parent_stat)) {
    return finish(EACCES, "inline host parent must be owned and ACL-free");
  }
  bool has_previous = ::fstatat(parent, name.c_str(), &existing, AT_SYMLINK_NOFOLLOW) == 0;
  if (!has_previous && errno != ENOENT) return finish(errno, "stat inline host output");
  if (has_previous && !S_ISREG(existing.st_mode)) {
    return finish(EINVAL, "inline host output is not a regular file");
  }
  if (has_previous) {
    old_fd = ::openat(parent, name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (old_fd < 0) return finish(errno, "open existing inline output for ACL check");
    struct stat opened;
    if (::fstat(old_fd, &opened) == -1 || !S_ISREG(opened.st_mode) ||
        opened.st_dev != existing.st_dev || opened.st_ino != existing.st_ino ||
        !InlineNoAcl(old_fd)) {
      return finish(EACCES, "existing inline output has an ACL or changed");
    }
  }
  for (int attempt = 0; attempt < 16; ++attempt) {
    stage = ".bazel-inline-output-" + std::to_string(::getpid()) + "-" +
            std::to_string(::arc4random());
    if (::mkdirat(parent, stage.c_str(), 0700) == 0) {
      directory_created = true;
      break;
    }
    if (errno != EEXIST) return finish(errno, "create private inline stage directory");
  }
  if (!directory_created) return finish(EEXIST, "reserve inline stage directory");
  stage_dir = ::openat(parent, stage.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (stage_dir < 0 || ::fstat(stage_dir, &dir_stat) == -1) {
    return finish(errno, "open private inline stage directory");
  }
  if (!InlineNoAcl(stage_dir) || ::fchmod(stage_dir, 0700) == -1 ||
      !InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat)) {
    return finish(errno, "protect private inline stage directory");
  }
  staged_fd = ::openat(stage_dir, kInlineStageLeaf,
                       O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666);
  if (staged_fd < 0) return finish(errno, "create exclusive inline output stage");
  staged = true;
  if (::fstat(staged_fd, &stage_stat) == -1) return finish(errno, "stat inline output stage");
  if (!S_ISREG(stage_stat.st_mode) || !InlineNoAcl(staged_fd)) {
    return finish(EACCES, "inline output stage is not an ACL-free regular file");
  }
  const mode_t intended_mode =
      (has_previous ? existing.st_mode : stage_stat.st_mode) & 07777;
  // The empty stage records the kernel's 0666 & umask result. Its enclosing
  // directory remains private even after the final mode is restored.
  if (::fchmod(staged_fd, 0600) == -1) return finish(errno, "protect inline output stage");
  const jsize size = env->GetArrayLength(bytes);
  char buffer[65536];
  for (jsize offset = 0; offset < size;) {
    if (InlineOutputInterrupted(env)) break;
    const jsize count = std::min(static_cast<jsize>(sizeof(buffer)), size - offset);
    env->GetByteArrayRegion(bytes, offset, count, reinterpret_cast<jbyte*>(buffer));
    if (env->ExceptionCheck()) break;
    jsize written = 0;
    while (written < count) {
      ssize_t n = ::write(staged_fd, buffer + written, count - written);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return finish(n == 0 ? EIO : errno, "write inline output stage");
      written += n;
    }
    offset += count;
  }
  if (env->ExceptionCheck()) return finish(EIO, "read inline output bytes");
  if (InlineOutputInterrupted(env)) {
    cleanup();
    PostInlineInterrupted(env);
    return nullptr;
  }
  if (env->ExceptionCheck()) return finish(EIO, "check inline output interruption");

  struct stat current, staged_now;
  if (!InlineTrustedParent(parent, parent_stat) ||
      !InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat) ||
      !InlineNoAcl(staged_fd) || (has_previous && !InlineNoAcl(old_fd))) {
    return finish(ESTALE, "inline output parent changed before publication");
  }
  bool still_present = ::fstatat(parent, name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0;
  if (!still_present && errno != ENOENT) return finish(errno, "recheck inline host output");
  if (still_present != has_previous ||
      (still_present && (!S_ISREG(current.st_mode) || current.st_dev != existing.st_dev ||
                         current.st_ino != existing.st_ino ||
                         (current.st_mode & 07777) != (existing.st_mode & 07777))) ||
      ::fstatat(stage_dir, kInlineStageLeaf, &staged_now, AT_SYMLINK_NOFOLLOW) == -1 ||
      !S_ISREG(staged_now.st_mode) || staged_now.st_dev != stage_stat.st_dev ||
      staged_now.st_ino != stage_stat.st_ino || (staged_now.st_mode & 07777) != 0600) {
    return finish(ESTALE, "inline output changed before publication");
  }
  // Allocate the opaque result before the atomic operation. No fallible action follows rename.
  jstring stage_name = env->NewStringUTF(stage.c_str());
  if (stage_name == nullptr) return finish(ENOMEM, "allocate inline stage name");
  jclass publication_class = env->FindClass(
      "com/google/devtools/build/lib/sandbox/DarwinCloneWorkerInlineOutputs$Publication");
  if (publication_class == nullptr) return finish(ENOMEM, "find inline publication class");
  jmethodID constructor = env->GetMethodID(publication_class, "<init>",
      "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;JJJJJJJJZ)V");
  if (constructor == nullptr) return finish(ENOMEM, "find inline publication constructor");
  jobject publication = env->NewObject(publication_class, constructor, host_root, relative,
      stage_name, static_cast<jlong>(parent_stat.st_dev), static_cast<jlong>(parent_stat.st_ino),
      static_cast<jlong>(dir_stat.st_dev), static_cast<jlong>(dir_stat.st_ino),
      static_cast<jlong>(stage_stat.st_dev), static_cast<jlong>(stage_stat.st_ino),
      has_previous ? static_cast<jlong>(existing.st_dev) : 0,
      has_previous ? static_cast<jlong>(existing.st_ino) : 0,
      has_previous ? JNI_TRUE : JNI_FALSE);
  if (publication == nullptr || env->ExceptionCheck()) {
    return finish(ENOMEM, "allocate inline publication");
  }
  if (interrupt_for_testing) {
    jclass thread = env->FindClass("java/lang/Thread");
    if (thread == nullptr) return finish(EIO, "find interrupt test thread");
    jmethodID current_thread = env->GetStaticMethodID(thread, "currentThread",
                                                    "()Ljava/lang/Thread;");
    jmethodID interrupt = env->GetMethodID(thread, "interrupt", "()V");
    if (current_thread == nullptr || interrupt == nullptr) {
      return finish(EIO, "find interrupt test methods");
    }
    jobject instance = env->CallStaticObjectMethod(thread, current_thread);
    if (instance == nullptr || env->ExceptionCheck()) {
      return finish(EIO, "find interrupt test instance");
    }
    env->CallVoidMethod(instance, interrupt);
    env->DeleteLocalRef(instance);
    if (env->ExceptionCheck()) return finish(EIO, "interrupt test thread");
  }
  if (InlineOutputInterrupted(env)) {
    cleanup();
    PostInlineInterrupted(env);
    return nullptr;
  }
  if (env->ExceptionCheck()) return finish(EIO, "check inline output interruption");
  if (::fchmod(staged_fd, intended_mode) == -1) {
    return finish(errno, "restore inline output mode before publication");
  }
  int result = ::renameatx_np(stage_dir, kInlineStageLeaf, parent, name.c_str(),
                               has_previous ? RENAME_SWAP : RENAME_EXCL);
  if (result == -1) return finish(errno, "publish inline output atomically");
  staged = false;  // With a prior file, the private directory holds it for recovery.
  ::close(staged_fd);
  ::close(stage_dir);
  if (old_fd >= 0) ::close(old_fd);
  ::close(parent);
  return publication;
}

static bool InlineEntryMatches(int parent, const char* name, jlong dev, jlong ino) {
  struct stat entry;
  if (::fstatat(parent, name, &entry, AT_SYMLINK_NOFOLLOW) == -1) return false;
  if (S_ISREG(entry.st_mode) && entry.st_dev == dev && entry.st_ino == ino) return true;
  errno = ESTALE;
  return false;
}

static bool InlineEntryAbsent(int parent, const char* name) {
  struct stat entry;
  if (::fstatat(parent, name, &entry, AT_SYMLINK_NOFOLLOW) == -1) {
    return errno == ENOENT;
  }
  errno = ESTALE;
  return false;
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_finishNative(
    JNIEnv* env, jclass, jobject publication, jint operation) {
  jclass cls = env->GetObjectClass(publication);
  if (cls == nullptr) return;
  auto text = [&](const char* name) -> jstring {
    jfieldID field = env->GetFieldID(cls, name, "Ljava/lang/String;");
    return field == nullptr ? nullptr : static_cast<jstring>(env->GetObjectField(publication, field));
  };
  auto number = [&](const char* name) -> jlong {
    jfieldID field = env->GetFieldID(cls, name, "J");
    return field == nullptr ? 0 : env->GetLongField(publication, field);
  };
  jstring root = text("hostRoot");
  jstring relative = text("relative");
  jstring stage = text("stage");
  jlong parent_dev = number("parentDev"), parent_ino = number("parentIno");
  jlong stage_dev = number("stageDev"), stage_ino = number("stageIno");
  jlong published_dev = number("publishedDev"), published_ino = number("publishedIno");
  jlong previous_dev = number("previousDev"), previous_ino = number("previousIno");
  jfieldID previous_field = env->GetFieldID(cls, "hadPrevious", "Z");
  jfieldID removal_field = env->GetFieldID(cls, "removalStarted", "Z");
  if (env->ExceptionCheck() || previous_field == nullptr || removal_field == nullptr) return;
  bool had_previous = env->GetBooleanField(publication, previous_field) == JNI_TRUE;
  bool removal_started = env->GetBooleanField(publication, removal_field) == JNI_TRUE;
  JStringLatin1Holder root_chars(env, root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder relative_chars(env, relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_chars(env, stage);
  if (env->ExceptionCheck()) return;
  const char* stage_name = stage_chars;
  std::string name;
  int parent = OpenSandboxParent(root_chars, relative_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open inline publication parent");
    return;
  }
  int stage_dir = ::openat(parent, stage_name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (stage_dir < 0) {
    int error = errno;
    ::close(parent);
    PostNativePosixFilesException(env, error, "open private inline publication directory");
    return;
  }
  int error = 0;
  struct stat parent_stat;
  struct stat expected_stage = {};
  expected_stage.st_dev = stage_dev;
  expected_stage.st_ino = stage_ino;
  if (operation < 0 || operation > 2 ||
      ::fstat(parent, &parent_stat) == -1 ||
      !InlineTrustedParent(parent, parent_stat) ||
      parent_stat.st_dev != parent_dev || parent_stat.st_ino != parent_ino ||
      !InlineStageDirectory(parent, stage_name, stage_dir, expected_stage)) {
    error = ESTALE;
  } else if (operation == 2) {
    if (!(had_previous ? InlineEntryMatches(parent, name.c_str(), previous_dev, previous_ino)
                       : InlineEntryAbsent(parent, name.c_str())) ||
        !(removal_started ? InlineEntryAbsent(stage_dir, kInlineStageLeaf)
                          : InlineEntryMatches(stage_dir, kInlineStageLeaf,
                                               published_dev, published_ino))) {
      error = ESTALE;
    } else if (!removal_started) {
      if (::unlinkat(stage_dir, kInlineStageLeaf, 0) == -1) {
        error = errno;
      } else {
        env->SetBooleanField(publication, removal_field, JNI_TRUE);
      }
    }
  } else if (!InlineEntryMatches(parent, name.c_str(), published_dev, published_ino) ||
             !(had_previous ? (operation == 0 && removal_started
                                    ? InlineEntryAbsent(stage_dir, kInlineStageLeaf)
                                    : InlineEntryMatches(stage_dir, kInlineStageLeaf,
                                                         previous_dev, previous_ino))
                            : InlineEntryAbsent(stage_dir, kInlineStageLeaf))) {
    error = ESTALE;
  } else if (operation == 0 && had_previous) {
    if (!removal_started) {
      if (::unlinkat(stage_dir, kInlineStageLeaf, 0) == -1) {
        error = errno;
      } else {
        env->SetBooleanField(publication, removal_field, JNI_TRUE);
      }
    }
  } else if (operation == 1) {
    if (::renameatx_np(parent, name.c_str(), stage_dir, kInlineStageLeaf,
                       had_previous ? RENAME_SWAP : RENAME_EXCL) == -1) {
      error = errno;
    }
  }
  if (error == 0 && (operation == 0 || operation == 2) &&
      ::unlinkat(parent, stage_name, AT_REMOVEDIR) == -1) error = errno;
  ::close(stage_dir);
  ::close(parent);
  if (error != 0) PostNativePosixFilesException(env, error, "finish inline publication");
}

}  // namespace blaze_jni
