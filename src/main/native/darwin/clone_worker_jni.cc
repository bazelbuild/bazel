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

#include <CommonCrypto/CommonDigest.h>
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
#include <sys/resource.h>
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

// A stopped worker may drop many files under the same physical directory. Keep
// its nofollow parent descriptor open instead of reopening every ancestor per leaf.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerIncrementalInputs_deleteEntries(
    JNIEnv* env, jclass, jstring stage_root, jobjectArray relatives) {
  if (relatives == nullptr) {
    PostNativePosixFilesException(env, EINVAL, "missing private input deletions");
    return;
  }
  JStringLatin1Holder root_chars(env, stage_root);
  if (env->ExceptionCheck()) return;
  int parent_fd = -1;
  int error = 0;
  std::string previous_parent;
  const jsize count = env->GetArrayLength(relatives);
  for (jsize i = 0; i < count && error == 0; ++i) {
    jstring relative = static_cast<jstring>(env->GetObjectArrayElement(relatives, i));
    if (env->ExceptionCheck()) break;
    if (relative == nullptr) {
      error = EINVAL;
      break;
    }
    {
      JStringLatin1Holder chars(env, relative);
      if (!env->ExceptionCheck()) {
        const std::string path(static_cast<const char*>(chars));
        const size_t slash = path.rfind('/');
        const std::string group = slash == std::string::npos ? "" : path.substr(0, slash);
        const std::string name = path.substr(slash == std::string::npos ? 0 : slash + 1);
        if (path.empty() || path.front() == '/' || name.empty() || name == "." || name == "..") {
          error = EINVAL;
        } else {
          if (parent_fd == -1 || group != previous_parent) {
            if (parent_fd != -1) ::close(parent_fd);
            std::string checked_name;
            parent_fd = OpenSandboxParent(root_chars, path.c_str(), &checked_name);
            if (parent_fd < 0) {
              error = errno;
            } else if (checked_name != name) {
              error = EINVAL;
            }
            previous_parent = group;
          }
          if (error == 0 && DeleteSandboxEntry(parent_fd, name.c_str()) == -1) {
            error = errno;
          }
        }
      }
    }
    env->DeleteLocalRef(relative);
    if (env->ExceptionCheck()) break;
  }
  if (parent_fd != -1) ::close(parent_fd);
  if (!env->ExceptionCheck() && error != 0) {
    PostNativePosixFilesException(env, error, "delete stale private inputs");
  }
}

// Only ancestors of dropped inputs are candidates. Pin the root and compare every
// opened directory with the prior manifest before attempting an empty rmdir.
extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerIncrementalInputs_pruneStoppedDirectories(
    JNIEnv* env, jclass, jstring stage_root, jobjectArray relatives, jlongArray identities) {
  if (relatives == nullptr || identities == nullptr) {
    PostNativePosixFilesException(env, EINVAL, "missing stopped input directory provenance");
    return;
  }
  const jsize count = env->GetArrayLength(relatives);
  if (count > (INT32_MAX - 2) / 3 || env->GetArrayLength(identities) != 2 + 3 * count) {
    PostNativePosixFilesException(env, EINVAL, "invalid stopped input directory provenance");
    return;
  }
  std::vector<jlong> stamps(2 + 3 * count);
  env->GetLongArrayRegion(identities, 0, stamps.size(), stamps.data());
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder root_chars(env, stage_root);
  if (env->ExceptionCheck()) return;
  int root_fd = ::open(root_chars, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (root_fd < 0) {
    PostNativePosixFilesException(env, errno, "open stopped input root");
    return;
  }
  int error = 0;
  char physical_root[PATH_MAX];
  struct stat root_stat;
  if (::fcntl(root_fd, F_GETPATH, physical_root) == -1 ||
      strcmp(physical_root, root_chars) != 0 || ::fstat(root_fd, &root_stat) == -1 ||
      static_cast<jlong>(root_stat.st_dev) != stamps[0] ||
      static_cast<jlong>(root_stat.st_ino) != stamps[1]) {
    error = ESTALE;
  }
  std::vector<std::string> paths;
  std::map<std::string, jsize> indices;
  for (jsize i = 0; i < count && error == 0; ++i) {
    jstring relative = static_cast<jstring>(env->GetObjectArrayElement(relatives, i));
    if (env->ExceptionCheck()) break;
    if (relative == nullptr) {
      error = EINVAL;
      break;
    }
    {
      JStringLatin1Holder chars(env, relative);
      if (!env->ExceptionCheck()) {
        std::string path(static_cast<const char*>(chars));
        if (path.empty() || path.front() == '/' ||
            static_cast<size_t>(env->GetStringLength(relative)) != path.size()) {
          error = EINVAL;
        } else {
          for (size_t start = 0; start <= path.size();) {
            const size_t end = path.find('/', start);
            const std::string component = path.substr(start, end - start);
            if (component.empty() || component == "." || component == "..") {
              error = EINVAL;
              break;
            }
            if (end == std::string::npos) break;
            start = end + 1;
          }
          if (error == 0 && !indices.emplace(path, i).second) error = EINVAL;
          if (error == 0) paths.push_back(std::move(path));
        }
      }
    }
    env->DeleteLocalRef(relative);
    if (env->ExceptionCheck()) break;
  }
  auto matches = [&](const struct stat& st, jsize index) {
    return S_ISDIR(st.st_mode) &&
           static_cast<jlong>(st.st_dev) == stamps[2 + 3 * index] &&
           static_cast<jlong>(st.st_ino) == stamps[3 + 3 * index] &&
           static_cast<jlong>(st.st_mode) == stamps[4 + 3 * index];
  };
  for (jsize i = 0; i < count && error == 0 && !env->ExceptionCheck(); ++i) {
    int parent = ::fcntl(root_fd, F_DUPFD_CLOEXEC, 0);
    if (parent < 0) {
      error = errno;
      break;
    }
    const std::string& path = paths[i];
    size_t start = 0;
    size_t slash;
    while ((slash = path.find('/', start)) != std::string::npos) {
      const std::string component = path.substr(start, slash - start);
      const auto prior = indices.find(path.substr(0, slash));
      if (prior == indices.end()) {
        error = EINVAL;
        break;
      }
      int next = ::openat(parent, component.c_str(),
                          O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (next < 0) {
        error = errno;
        break;
      }
      struct stat opened;
      if (::fstat(next, &opened) == -1 || !matches(opened, prior->second)) {
        error = ESTALE;
        ::close(next);
        break;
      }
      ::close(parent);
      parent = next;
      start = slash + 1;
    }
    if (error == 0) {
      const char* leaf = path.c_str() + start;
      struct stat before;
      if (::fstatat(parent, leaf, &before, AT_SYMLINK_NOFOLLOW) == -1 ||
          !matches(before, i)) {
        error = ESTALE;
      } else if (::unlinkat(parent, leaf, AT_REMOVEDIR) == -1) {
        if (errno != ENOTEMPTY) {
          error = errno;
        } else {
          struct stat remaining;
          if (::fstatat(parent, leaf, &remaining, AT_SYMLINK_NOFOLLOW) == -1 ||
              !matches(remaining, i)) error = ESTALE;
        }
      }
    }
    ::close(parent);
  }
  if (error == 0 && !env->ExceptionCheck() &&
      (::fstat(root_fd, &root_stat) == -1 ||
       static_cast<jlong>(root_stat.st_dev) != stamps[0] ||
       static_cast<jlong>(root_stat.st_ino) != stamps[1])) error = ESTALE;
  ::close(root_fd);
  if (!env->ExceptionCheck() && error != 0) {
    PostNativePosixFilesException(env, error, "prune stopped input directories");
  }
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

static bool OpenDeclaredCloneRoot(std::string_view root, DeclaredClonePath* opened) {
  const int slash = ::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (slash < 0) return false;
  opened->dirs.push_back(slash);
  if (root != "/" &&
      !AppendDeclaredCloneComponents(root, /*absolute=*/true, /*has_leaf=*/false,
                                     opened)) return false;
  opened->root_index = opened->dirs.size() - 1;
  return true;
}

static bool OpenDeclaredClonePath(std::string_view root, std::string_view relative,
                                  DeclaredClonePath* opened) {
  if (!OpenDeclaredCloneRoot(root, opened)) return false;
  return AppendDeclaredCloneComponents(relative, /*absolute=*/false,
                                       /*has_leaf=*/true, opened);
}

static bool DeclaredClonePathMatches(const DeclaredClonePath& path,
                                     jlong root_dev, jlong root_ino) {
  if (path.root_index >= path.dirs.size()) return false;
  struct stat named, opened, root;
  if (::lstat("/", &named) == -1 || ::fstat(path.dirs.front(), &opened) == -1 ||
      !S_ISDIR(named.st_mode) || named.st_dev != opened.st_dev ||
      named.st_ino != opened.st_ino ||
      ::fstat(path.dirs[path.root_index], &root) == -1 ||
      !S_ISDIR(root.st_mode) || static_cast<jlong>(root.st_dev) != root_dev ||
      static_cast<jlong>(root.st_ino) != root_ino) return false;
  for (size_t i = 1; i < path.dirs.size(); ++i) {
    if (::fstatat(path.dirs[i - 1], path.names[i - 1].c_str(), &named,
                  AT_SYMLINK_NOFOLLOW) == -1) return false;
    if (i == path.root_index) {
      opened = root;
    } else if (::fstat(path.dirs[i], &opened) == -1) {
      return false;
    }
    if (!S_ISDIR(named.st_mode) || !S_ISDIR(opened.st_mode) ||
        named.st_dev != opened.st_dev || named.st_ino != opened.st_ino ||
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

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_google_devtools_build_lib_worker_DarwinCloneWorkerMappedInputs_readFlagNofollowNative(
    JNIEnv* env, jclass, jstring source, jint limit) {
  constexpr int kMaxFlagRead = (1 << 20) + 1;
  if (source == nullptr || limit <= 0 || limit > kMaxFlagRead) {
    PostQuiescenceError(env, "Invalid clone-private flag read");
    return nullptr;
  }
  JStringLatin1Holder chars(env, source);
  if (env->ExceptionCheck()) return nullptr;
  const std::string_view name = static_cast<std::string_view>(chars);
  if (!ExactDeclaredCloneString(env, source, name) || name.empty() || name.front() != '/') {
    if (!env->ExceptionCheck()) PostQuiescenceError(env, "Invalid clone-private flag path");
    return nullptr;
  }
  DeclaredClonePath path;
  if (!OpenDeclaredClonePath("/", name.substr(1), &path)) {
    PostQuiescenceError(env, "Unsafe clone-private flag parent or path");
    return nullptr;
  }
  struct stat root, opened, named, after;
  const int parent = path.dirs.back();
  if (::fstat(path.dirs.front(), &root) == -1 ||
      !DeclaredClonePathMatches(path, root.st_dev, root.st_ino)) {
    PostQuiescenceError(env, "Unsafe clone-private flag source");
    return nullptr;
  }
  // The Java preflight can see a regular file before a FIFO is substituted at this leaf.
  const int fd = ::openat(parent, path.leaf.c_str(),
                          O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    PostQuiescenceError(env, "Cannot open clone-private flag source");
    return nullptr;
  }
  auto fail = [&](const char* message) -> jbyteArray {
    ::close(fd);
    PostQuiescenceError(env, message);
    return nullptr;
  };
  if (::fstat(fd, &opened) == -1 ||
      ::fstatat(parent, path.leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) == -1 ||
      !SameDeclaredCloneSource(opened, named) ||
      !DeclaredClonePathMatches(path, root.st_dev, root.st_ino)) {
    return fail("Clone-private flag source changed while opening");
  }
  std::vector<jbyte> bytes;
  bytes.reserve(std::min(static_cast<int64_t>(limit), static_cast<int64_t>(opened.st_size)));
  char buffer[64 * 1024];
  while (bytes.size() < static_cast<size_t>(limit)) {
    const size_t remaining = static_cast<size_t>(limit) - bytes.size();
    const ssize_t count = ::read(fd, buffer, std::min(remaining, sizeof(buffer)));
    if (count == -1 && errno == EINTR) continue;
    if (count == -1) return fail("Cannot read clone-private flag source");
    if (count == 0) break;
    bytes.insert(bytes.end(), buffer, buffer + count);
  }
  if (::fstat(fd, &after) == -1 ||
      ::fstatat(parent, path.leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) == -1 ||
      !SameDeclaredCloneSource(opened, after) ||
      !SameDeclaredCloneSource(opened, named) ||
      !DeclaredClonePathMatches(path, root.st_dev, root.st_ino)) {
    return fail("Clone-private flag source changed while reading");
  }
  ::close(fd);
  jbyteArray result = env->NewByteArray(static_cast<jsize>(bytes.size()));
  if (result != nullptr && !bytes.empty()) {
    env->SetByteArrayRegion(result, 0, static_cast<jsize>(bytes.size()), bytes.data());
  }
  return result;
}

// A clone holds open every source and stage ancestor until its last named-path check.
// Fall back to serial staging when the process lacks headroom for concurrent clones.
extern "C" JNIEXPORT jint JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInputs_declaredCloneConcurrency(
    JNIEnv*, jclass, jint descriptors_per_clone) {
  struct rlimit limit;
  if (descriptors_per_clone <= 0 || ::getrlimit(RLIMIT_NOFILE, &limit) != 0) return 1;
  if (limit.rlim_cur == RLIM_INFINITY) return 1;
  int in_use = 0;
  if (limit.rlim_cur > 32768) {
    bool counted = false;
    for (size_t count = 8192; count <= 65536; count *= 2) {
      std::vector<proc_fdinfo> fds(count);
      const int capacity = static_cast<int>(fds.size() * sizeof(proc_fdinfo));
      const int bytes = ::proc_pidinfo(::getpid(), PROC_PIDLISTFDS, 0, fds.data(), capacity);
      if (bytes <= 0 || bytes % sizeof(proc_fdinfo) != 0) return 1;
      if (bytes < capacity) {
        in_use = bytes / sizeof(proc_fdinfo);
        counted = true;
        break;
      }
    }
    if (!counted) return 1;
  } else {
    for (int fd = 0; fd < static_cast<int>(limit.rlim_cur); ++fd) {
      if (::fcntl(fd, F_GETFD) != -1 || errno != EBADF) ++in_use;
    }
  }
  const int64_t available = static_cast<int64_t>(limit.rlim_cur) - in_use - 64;
  if (available <= 0) return 1;
  if (available >= 8LL * descriptors_per_clone) return 8;
  return std::max(1, static_cast<int>(available / descriptors_per_clone));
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

static bool ProtectedCacheAncestorMode(uid_t owner, uid_t effective_uid, mode_t mode) {
  if (owner != 0 && owner != effective_uid) return false;
  if ((mode & (S_IWGRP | S_IWOTH)) == 0) return true;
  // A root-owned sticky directory protects another user's child from rename.
  return owner == 0 && (mode & S_ISVTX) != 0;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneExecutableCache_protectedAncestorModeForTesting(
    JNIEnv*, jclass, jlong owner, jlong effective_uid, jlong mode) {
  return owner >= 0 && effective_uid >= 0 &&
                 ProtectedCacheAncestorMode(owner, effective_uid, mode)
             ? JNI_TRUE
             : JNI_FALSE;
}

// Deny-only entries (including the standard home-directory deny-delete ACL) cannot
// grant a rename. Refuse allow entries that can change a directory or its children.
static bool CacheAncestorAclSafe(int fd) {
  errno = 0;
  acl_t acl = ::acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
  if (acl == nullptr) return errno == ENOENT;
  acl_entry_t entry;
  int result = ::acl_get_entry(acl, ACL_FIRST_ENTRY, &entry);
  if (result != 0) {
    ::acl_free(acl);
    errno = EACCES;
    return false;
  }
  do {
    acl_tag_t tag;
    acl_permset_t permissions;
    if (::acl_get_tag_type(entry, &tag) == -1 ||
        (tag != ACL_EXTENDED_ALLOW && tag != ACL_EXTENDED_DENY) ||
        ::acl_get_permset(entry, &permissions) == -1) {
      ::acl_free(acl);
      errno = EACCES;
      return false;
    }
    if (tag == ACL_EXTENDED_ALLOW) {
      for (acl_perm_t permission : {ACL_WRITE_DATA, ACL_APPEND_DATA, ACL_DELETE_CHILD,
                                    ACL_DELETE, ACL_WRITE_ATTRIBUTES, ACL_WRITE_EXTATTRIBUTES,
                                    ACL_WRITE_SECURITY, ACL_CHANGE_OWNER}) {
        int granted = ::acl_get_perm_np(permissions, permission);
        if (granted != 0) {
          ::acl_free(acl);
          errno = EACCES;
          return false;
        }
      }
    }
    result = ::acl_get_entry(acl, ACL_NEXT_ENTRY, &entry);
  } while (result == 0);
  const int error = errno;
  ::acl_free(acl);
  return result == -1 && error == EINVAL;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneExecutableCache_protectedAncestorAclForTesting(
    JNIEnv* env, jclass, jstring absolute_path) {
  JStringLatin1Holder chars(env, absolute_path);
  if (env->ExceptionCheck()) return JNI_FALSE;
  const std::string_view path = static_cast<std::string_view>(chars);
  if (!ExactDeclaredCloneString(env, absolute_path, path) || path.front() != '/') {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid executable cache test ancestor path");
    }
    return JNI_FALSE;
  }
  int fd = ::open(static_cast<const char*>(chars), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) {
    PostNativePosixFilesException(env, errno, "open executable cache test ancestor");
    return JNI_FALSE;
  }
  bool safe = CacheAncestorAclSafe(fd);
  ::close(fd);
  return safe ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneExecutableCache_checkProtectedAncestors(
    JNIEnv* env, jclass, jstring absolute_path, jlong dev, jlong ino) {
  JStringLatin1Holder chars(env, absolute_path);
  if (env->ExceptionCheck()) return;
  const std::string_view path = static_cast<std::string_view>(chars);
  if (!ExactDeclaredCloneString(env, absolute_path, path)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid executable cache output base path");
    }
    return;
  }
  DeclaredClonePath opened;
  int slash = ::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (slash < 0) {
    PostNativePosixFilesException(env, errno, "open executable cache filesystem root");
    return;
  }
  opened.dirs.push_back(slash);
  if (!AppendDeclaredCloneComponents(path, /*absolute=*/true, /*has_leaf=*/true, &opened)) {
    PostNativePosixFilesException(env, errno, "open executable cache output base ancestors");
    return;
  }
  int error = 0;
  for (int fd : opened.dirs) {
    struct stat stat;
    if (::fstat(fd, &stat) == -1) {
      error = errno;
      break;
    }
    if (!S_ISDIR(stat.st_mode) ||
        !ProtectedCacheAncestorMode(stat.st_uid, ::geteuid(), stat.st_mode) ||
        !CacheAncestorAclSafe(fd)) {
      error = EACCES;
      break;
    }
  }
  struct stat named, pinned;
  if (error == 0 && (::lstat("/", &named) == -1 ||
                     ::fstat(opened.dirs.front(), &pinned) == -1 ||
                     named.st_dev != pinned.st_dev || named.st_ino != pinned.st_ino)) {
    error = ESTALE;
  }
  for (size_t i = 1; error == 0 && i < opened.dirs.size(); ++i) {
    if (::fstatat(opened.dirs[i - 1], opened.names[i - 1].c_str(), &named,
                  AT_SYMLINK_NOFOLLOW) == -1 ||
        ::fstat(opened.dirs[i], &pinned) == -1 || !S_ISDIR(named.st_mode) ||
        named.st_dev != pinned.st_dev || named.st_ino != pinned.st_ino) {
      error = ESTALE;
    }
  }
  if (error == 0 &&
      (::fstatat(opened.dirs.back(), opened.leaf.c_str(), &named,
                 AT_SYMLINK_NOFOLLOW) == -1 ||
       !S_ISDIR(named.st_mode) || named.st_dev != dev || named.st_ino != ino ||
       named.st_uid != ::geteuid())) {
    error = ESTALE;
  }
  if (error != 0) {
    PostNativePosixFilesException(env, error, "executable cache ancestor is unsafe or changed");
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneExecutableCache_checkNoAcl(
    JNIEnv* env, jclass, jstring absolute_path, jlong dev, jlong ino) {
  JStringLatin1Holder chars(env, absolute_path);
  if (env->ExceptionCheck()) return;
  const char* path = chars;
  if (path[0] != '/' || path[1] == '\0') {
    PostNativePosixFilesException(env, EINVAL, "check executable cache ACL path");
    return;
  }
  std::string name;
  const int parent = OpenSandboxParent("/", path + 1, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open executable cache ACL parent");
    return;
  }
  const int fd = ::openat(parent, name.c_str(),
                          O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    const int error = errno;
    ::close(parent);
    PostNativePosixFilesException(env, error, "open executable cache ACL entry");
    return;
  }
  struct stat opened;
  int error = 0;
  if (::fstat(fd, &opened) == -1) {
    error = errno;
  } else if ((!S_ISDIR(opened.st_mode) && !S_ISREG(opened.st_mode)) ||
             opened.st_dev != dev || opened.st_ino != ino ||
             opened.st_uid != ::geteuid() || !InlineNoAcl(fd)) {
    error = EACCES;
  }
  ::close(fd);
  ::close(parent);
  if (error != 0) {
    PostNativePosixFilesException(env, error, "executable cache ACL or identity changed");
  }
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

extern "C" JNIEXPORT jint JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_checkedOldMode(
    JNIEnv* env, jclass, jstring host_root, jstring relative) {
  JStringLatin1Holder root_chars(env, host_root);
  if (env->ExceptionCheck()) return -1;
  JStringLatin1Holder relative_chars(env, relative);
  if (env->ExceptionCheck()) return -1;
  std::string name;
  const int parent = OpenSandboxParent(root_chars, relative_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open existing inline output parent");
    return -1;
  }
  const int fd = ::openat(parent, name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  const int open_error = errno;
  ::close(parent);
  if (fd < 0) {
    PostNativePosixFilesException(env, open_error, "open existing inline output");
    return -1;
  }
  struct stat status;
  const bool valid = ::fstat(fd, &status) == 0 && S_ISREG(status.st_mode) &&
                     status.st_uid == ::geteuid() && status.st_nlink == 1 && InlineNoAcl(fd);
  const int error = errno;
  ::close(fd);
  if (!valid) {
    PostNativePosixFilesException(env, error == 0 ? EACCES : error,
                                  "existing inline output has an ACL or changed");
    return -1;
  }
  return status.st_mode & 07777;
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_checkPrivateStage(
    JNIEnv* env, jclass, jstring stage_base, jstring stage_name) {
  JStringLatin1Holder base_chars(env, stage_base);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder name_chars(env, stage_name);
  if (env->ExceptionCheck()) return;
  std::string name;
  const int parent = OpenSandboxParent(base_chars, name_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open inline multi-file stage parent");
    return;
  }
  struct stat parent_stat, stage_stat;
  const bool parent_valid = ::fstat(parent, &parent_stat) == 0 &&
                            InlineTrustedParent(parent, parent_stat);
  if (!parent_valid) {
    const int error = errno;
    ::close(parent);
    PostNativePosixFilesException(env, error == 0 ? EACCES : error,
                                  "unsafe inline multi-file stage parent");
    return;
  }
  const int stage = ::openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  const bool stage_valid = stage >= 0 && ::fstat(stage, &stage_stat) == 0 &&
                           InlineStageDirectory(parent, name.c_str(), stage, stage_stat);
  const int error = errno;
  if (stage >= 0) ::close(stage);
  ::close(parent);
  if (!stage_valid) {
    PostNativePosixFilesException(env, error == 0 ? EACCES : error,
                                  "unsafe inline multi-file stage directory");
  }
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

static constexpr const char* kPairStageLeaves[2] = {"output", "output.map"};

static bool InlinePairIdentity(int fd, const struct stat& expected) {
  struct stat current;
  if (::fstat(fd, &current) == 0 && S_ISREG(current.st_mode) &&
      current.st_dev == expected.st_dev && current.st_ino == expected.st_ino &&
      current.st_uid == ::geteuid() && current.st_nlink == 1 && InlineNoAcl(fd)) return true;
  errno = ESTALE;
  return false;
}

static bool InlinePairNamed(int parent, const char* name, jlong dev, jlong ino,
                            int expected_mode = -1) {
  int fd = ::openat(parent, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat current, named;
  const bool trusted = ::fstat(fd, &current) == 0 &&
      ::fstatat(parent, name, &named, AT_SYMLINK_NOFOLLOW) == 0 &&
      S_ISREG(current.st_mode) && S_ISREG(named.st_mode) &&
      current.st_dev == dev && current.st_ino == ino &&
      named.st_dev == dev && named.st_ino == ino &&
      current.st_uid == ::geteuid() && current.st_nlink == 1 && InlineNoAcl(fd) &&
      (expected_mode < 0 || (current.st_mode & 07777) == expected_mode);
  ::close(fd);
  if (trusted) return true;
  errno = ESTALE;
  return false;
}

static bool InlinePairInterruptTest(JNIEnv* env) {
  jclass cls = env->FindClass("java/lang/Thread");
  if (cls == nullptr) return false;
  jmethodID current = env->GetStaticMethodID(cls, "currentThread", "()Ljava/lang/Thread;");
  jmethodID interrupt = env->GetMethodID(cls, "interrupt", "()V");
  if (current == nullptr || interrupt == nullptr) return false;
  jobject thread = env->CallStaticObjectMethod(cls, current);
  if (thread == nullptr || env->ExceptionCheck()) return false;
  env->CallVoidMethod(thread, interrupt);
  env->DeleteLocalRef(thread);
  return !env->ExceptionCheck();
}

extern "C" JNIEXPORT jobject JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_publishPairBytes(
    JNIEnv* env, jclass, jstring host_root, jstring relative, jbyteArray css,
    jbyteArray map, jint fault) {
  JStringLatin1Holder root_chars(env, host_root);
  if (env->ExceptionCheck()) return nullptr;
  JStringLatin1Holder relative_chars(env, relative);
  if (env->ExceptionCheck()) return nullptr;
  if (css == nullptr || map == nullptr || env->GetArrayLength(css) > 1024 * 1024 ||
      env->GetArrayLength(map) > 1024 * 1024 - env->GetArrayLength(css) ||
      fault < 0 || fault > 6) {
    PostNativePosixFilesException(env, EINVAL, "invalid inline output pair");
    return nullptr;
  }
  std::string name;
  int parent = OpenSandboxParent(root_chars, relative_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open inline pair parent");
    return nullptr;
  }
  const std::string names[2] = {name, name + ".map"};
  std::string stage;
  int stage_dir = -1;
  int staged_fd[2] = {-1, -1};
  int old_fd[2] = {-1, -1};
  bool created = false;
  struct stat parent_stat = {}, dir_stat = {}, previous[2] = {}, staged[2] = {};
  bool had_previous[2] = {false, false};
  bool staged_present[2] = {false, false};
  jbooleanArray removal_marks = nullptr;
  auto close_all = [&]() {
    for (int i = 0; i < 2; ++i) {
      if (staged_fd[i] >= 0) ::close(staged_fd[i]);
      if (old_fd[i] >= 0) ::close(old_fd[i]);
    }
    if (stage_dir >= 0) ::close(stage_dir);
    ::close(parent);
  };
  // Only called when both host leaves are in their original state.
  auto dispose = [&]() -> bool {
    if (!created) return true;
    if (stage_dir < 0) {
      struct stat named;
      // mkdir succeeded but open failed (e.g. EMFILE); remove only the exact empty private dir.
      return InlineTrustedParent(parent, parent_stat) &&
             ::fstatat(parent, stage.c_str(), &named, AT_SYMLINK_NOFOLLOW) == 0 &&
             S_ISDIR(named.st_mode) && named.st_uid == ::geteuid() &&
             (named.st_mode & 07777) == 0700 &&
             ::unlinkat(parent, stage.c_str(), AT_REMOVEDIR) == 0;
    }
    if (dir_stat.st_ino == 0 && ::fstat(stage_dir, &dir_stat) == -1) return false;
    if (!InlineTrustedParent(parent, parent_stat) ||
        !InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat)) return false;
    for (int i = 0; i < 2; ++i) {
      if (!staged_present[i]) continue;
      if (!InlinePairNamed(stage_dir, kPairStageLeaves[i], staged[i].st_dev, staged[i].st_ino) ||
          ::unlinkat(stage_dir, kPairStageLeaves[i], 0) == -1) return false;
      staged_present[i] = false;
      if (removal_marks != nullptr) {
        jboolean yes = JNI_TRUE;
        env->SetBooleanArrayRegion(removal_marks, i, 1, &yes);
      }
    }
    return ::unlinkat(parent, stage.c_str(), AT_REMOVEDIR) == 0;
  };
  auto fail = [&](int error, const char* operation) -> jobject {
    // Before the first rename, a failed disposal has no fully verified recovery handle.
    // Never remove an unverified stage or change either host leaf just to hide an orphan.
    const bool disposed = dispose();
    close_all();
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, disposed ? error : ESTALE,
                                    disposed ? operation : "dispose unpublished inline pair");
    }
    return nullptr;
  };
  struct statfs fs;
  if (names[1].size() > NAME_MAX ||
      ::fstat(parent, &parent_stat) == -1 || ::fstatfs(parent, &fs) == -1 ||
      !S_ISDIR(parent_stat.st_mode) || strcmp(fs.f_fstypename, "apfs") != 0 ||
      !InlineTrustedParent(parent, parent_stat)) {
    return fail(EINVAL, "inline pair parent must be owned ACL-free APFS");
  }
  for (int i = 0; i < 2; ++i) {
    had_previous[i] = ::fstatat(parent, names[i].c_str(), &previous[i],
                                AT_SYMLINK_NOFOLLOW) == 0;
    if (!had_previous[i] && errno != ENOENT) return fail(errno, "stat inline pair old leaf");
    if (!had_previous[i]) continue;
    if (!S_ISREG(previous[i].st_mode) || previous[i].st_uid != ::geteuid() ||
        previous[i].st_nlink != 1) return fail(ESTALE, "untrusted inline pair old leaf");
    old_fd[i] = ::openat(parent, names[i].c_str(),
                         O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (old_fd[i] < 0 || !InlinePairIdentity(old_fd[i], previous[i])) {
      return fail(ESTALE, "inline pair old leaf changed or has ACL");
    }
  }
  for (int attempt = 0; attempt < 16; ++attempt) {
    stage = ".bazel-inline-output-" + std::to_string(::getpid()) + "-" +
            std::to_string(::arc4random());
    if (::mkdirat(parent, stage.c_str(), 0700) == 0) {
      created = true;
      break;
    }
    if (errno != EEXIST) return fail(errno, "create inline pair stage");
  }
  if (!created) return fail(EEXIST, "reserve inline pair stage");
  stage_dir = ::openat(parent, stage.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (stage_dir < 0 || ::fstat(stage_dir, &dir_stat) == -1 ||
      !InlineNoAcl(stage_dir) || ::fchmod(stage_dir, 0700) == -1 ||
      !InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat)) {
    return fail(ESTALE, "protect inline pair stage");
  }
  const jbyteArray bytes[2] = {css, map};
  mode_t modes[2];
  char buffer[65536];
  for (int i = 0; i < 2; ++i) {
    staged_fd[i] = ::openat(stage_dir, kPairStageLeaves[i],
                             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666);
    if (staged_fd[i] < 0 || ::fstat(staged_fd[i], &staged[i]) == -1) {
      return fail(ESTALE, "create protected inline pair stage leaf");
    }
    staged_present[i] = true;
    if (!InlinePairIdentity(staged_fd[i], staged[i])) {
      return fail(ESTALE, "verify inline pair stage leaf");
    }
    modes[i] = (had_previous[i] ? previous[i].st_mode : staged[i].st_mode) & 07777;
    if (::fchmod(staged_fd[i], 0600) == -1) return fail(errno, "protect inline pair stage leaf");
    const jsize size = env->GetArrayLength(bytes[i]);
    for (jsize offset = 0; offset < size;) {
      if (InlineOutputInterrupted(env)) break;
      const jsize count = std::min(static_cast<jsize>(sizeof(buffer)), size - offset);
      env->GetByteArrayRegion(bytes[i], offset, count, reinterpret_cast<jbyte*>(buffer));
      if (env->ExceptionCheck()) break;
      jsize written = 0;
      while (written < count) {
        ssize_t n = ::write(staged_fd[i], buffer + written, count - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return fail(n == 0 ? EIO : errno, "write inline pair stage leaf");
        written += n;
      }
      offset += count;
    }
    if (env->ExceptionCheck()) return fail(EIO, "read inline pair bytes");
    if (InlineOutputInterrupted(env)) {
      const bool disposed = dispose();
      close_all();
      if (disposed) PostInlineInterrupted(env);
      else PostNativePosixFilesException(env, ESTALE, "dispose interrupted inline pair stage");
      return nullptr;
    }
  }
  if (!InlineTrustedParent(parent, parent_stat) ||
      !InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat)) {
    return fail(ESTALE, "inline pair parent or stage changed");
  }
  for (int i = 0; i < 2; ++i) {
    struct stat current;
    const bool exists = ::fstatat(parent, names[i].c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0;
    if ((!exists && errno != ENOENT) || exists != had_previous[i] ||
        (exists && (!InlinePairIdentity(old_fd[i], previous[i]) ||
                    current.st_dev != previous[i].st_dev ||
                    current.st_ino != previous[i].st_ino ||
                    (current.st_mode & 07777) != (previous[i].st_mode & 07777))) ||
        !InlinePairIdentity(staged_fd[i], staged[i]) ||
        !InlinePairNamed(stage_dir, kPairStageLeaves[i], staged[i].st_dev, staged[i].st_ino) ||
        ::fchmod(staged_fd[i], modes[i]) == -1) {
      return fail(ESTALE, "inline pair changed before publication");
    }
  }
  // Allocate both the handle and a recoverable error before the first rename.
  jlong ids[14] = {static_cast<jlong>(parent_stat.st_dev), static_cast<jlong>(parent_stat.st_ino),
                   static_cast<jlong>(dir_stat.st_dev), static_cast<jlong>(dir_stat.st_ino),
                   static_cast<jlong>(staged[0].st_dev), static_cast<jlong>(staged[0].st_ino),
                   static_cast<jlong>(staged[1].st_dev), static_cast<jlong>(staged[1].st_ino),
                   had_previous[0] ? static_cast<jlong>(previous[0].st_dev) : 0,
                   had_previous[0] ? static_cast<jlong>(previous[0].st_ino) : 0,
                   had_previous[1] ? static_cast<jlong>(previous[1].st_dev) : 0,
                   had_previous[1] ? static_cast<jlong>(previous[1].st_ino) : 0,
                   static_cast<jlong>(modes[0]), static_cast<jlong>(modes[1])};
  jlongArray identities = env->NewLongArray(14);
  jbooleanArray previous_flags = env->NewBooleanArray(2);
  if (identities == nullptr || previous_flags == nullptr || env->ExceptionCheck()) {
    return fail(ENOMEM, "allocate inline pair identities");
  }
  jboolean flags[2] = {
      static_cast<jboolean>(had_previous[0] ? JNI_TRUE : JNI_FALSE),
      static_cast<jboolean>(had_previous[1] ? JNI_TRUE : JNI_FALSE)};
  env->SetLongArrayRegion(identities, 0, 14, ids);
  env->SetBooleanArrayRegion(previous_flags, 0, 2, flags);
  jstring stage_name = env->NewStringUTF(stage.c_str());
  jclass cls = env->FindClass(
      "com/google/devtools/build/lib/sandbox/DarwinCloneWorkerInlineOutputs$PairPublication");
  if (env->ExceptionCheck() || stage_name == nullptr || cls == nullptr) {
    return fail(ENOMEM, "allocate inline pair handle");
  }
  jmethodID constructor = env->GetMethodID(cls, "<init>",
      "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;[J[Z)V");
  jfieldID mask = env->GetFieldID(cls, "publishedMask", "I");
  jfieldID rolled_back = env->GetFieldID(cls, "rolledBack", "Z");
  jfieldID removal_field = env->GetFieldID(cls, "removalStarted", "[Z");
  if (env->ExceptionCheck() || constructor == nullptr || mask == nullptr ||
      rolled_back == nullptr || removal_field == nullptr) {
    return fail(ENOMEM, "find inline pair fields");
  }
  jobject handle = env->NewObject(cls, constructor, host_root, relative, stage_name,
                                  identities, previous_flags);
  jclass recovery_class = env->FindClass(
      "com/google/devtools/build/lib/sandbox/"
      "DarwinCloneWorkerInlineOutputs$PairPublication$RecoveryException");
  if (env->ExceptionCheck() || handle == nullptr || recovery_class == nullptr) {
    return fail(ENOMEM, "allocate inline pair recovery class");
  }
  jmethodID recovery_constructor = env->GetMethodID(recovery_class, "<init>",
      "(Lcom/google/devtools/build/lib/sandbox/"
      "DarwinCloneWorkerInlineOutputs$PairPublication;)V");
  if (env->ExceptionCheck() || recovery_constructor == nullptr) {
    return fail(ENOMEM, "find inline pair recovery constructor");
  }
  jobject recovery = env->NewObject(recovery_class, recovery_constructor, handle);
  if (env->ExceptionCheck() || recovery == nullptr) {
    return fail(ENOMEM, "allocate inline pair recovery exception");
  }
  removal_marks = static_cast<jbooleanArray>(env->GetObjectField(handle, removal_field));
  if (env->ExceptionCheck() || removal_marks == nullptr) {
    return fail(ENOMEM, "find inline pair cleanup markers");
  }
  if (fault == 1 && !InlinePairInterruptTest(env)) return fail(EIO, "interrupt inline pair test");
  if (InlineOutputInterrupted(env)) {
    const bool disposed = dispose();
    close_all();
    if (disposed) PostInlineInterrupted(env);
    else PostNativePosixFilesException(env, ESTALE, "dispose interrupted inline pair stage");
    return nullptr;
  }
  if (fault == 5 || fault == 6) {
    if (::mkdirat(stage_dir, "obstruction", 0700) == -1) {
      return fail(errno, "inject inline pair disposal obstruction");
    }
    if (fault == 6) return fail(EIO, "inject prepublication inline pair failure");
  }
  if (::renameatx_np(stage_dir, kPairStageLeaves[0], parent, names[0].c_str(),
                     had_previous[0] ? RENAME_SWAP : RENAME_EXCL) == -1) {
    return fail(errno, "publish first inline pair leaf");
  }
  env->SetIntField(handle, mask, 1);
  staged_present[0] = false;
  if (fault == 2) InlinePairInterruptTest(env);
  const bool interrupted = InlineOutputInterrupted(env);
  int error = interrupted ? EINTR : ((fault == 3 || fault == 4 || fault == 5) ? EIO : 0);
  if (error == 0 && ::renameatx_np(stage_dir, kPairStageLeaves[1], parent,
                                    names[1].c_str(), had_previous[1] ? RENAME_SWAP : RENAME_EXCL)
                        == -1) error = errno;
  if (error == 0) {
    env->SetIntField(handle, mask, 3);
    close_all();
    return handle;
  }
  // Restore the first leaf before either saved old leaf can ever be removed.
  if (fault != 4 && InlineTrustedParent(parent, parent_stat) &&
      InlineStageDirectory(parent, stage.c_str(), stage_dir, dir_stat) &&
      InlinePairNamed(parent, names[0].c_str(), staged[0].st_dev, staged[0].st_ino,
                      modes[0]) &&
      (had_previous[0] ? InlinePairNamed(stage_dir, kPairStageLeaves[0],
                                         previous[0].st_dev, previous[0].st_ino, modes[0])
                       : InlineEntryAbsent(stage_dir, kPairStageLeaves[0])) &&
      ::renameatx_np(parent, names[0].c_str(), stage_dir, kPairStageLeaves[0],
                     had_previous[0] ? RENAME_SWAP : RENAME_EXCL) == 0) {
    env->SetIntField(handle, mask, 0);
    env->SetBooleanField(handle, rolled_back, JNI_TRUE);
    staged_present[0] = true;
    if (dispose()) {
      close_all();
      if (interrupted) PostInlineInterrupted(env);
      else PostNativePosixFilesException(env, error, "publish second inline pair leaf");
      return nullptr;
    }
  }
  close_all();
  // The preallocated exception retains the only recovery handle on partial failure.
  if (env->ExceptionCheck()) env->ExceptionClear();
  env->Throw(static_cast<jthrowable>(recovery));
  return nullptr;
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerInlineOutputs_finishPairNative(
    JNIEnv* env, jclass, jobject handle, jint operation) {
  if (handle == nullptr || operation < 0 || operation > 2) {
    PostNativePosixFilesException(env, EINVAL, "invalid inline pair recovery operation");
    return;
  }
  jclass cls = env->GetObjectClass(handle);
  if (cls == nullptr) return;
  jfieldID root_field = env->GetFieldID(cls, "hostRoot", "Ljava/lang/String;");
  jfieldID relative_field = env->GetFieldID(cls, "relative", "Ljava/lang/String;");
  jfieldID stage_field = env->GetFieldID(cls, "stage", "Ljava/lang/String;");
  jfieldID ids_field = env->GetFieldID(cls, "identities", "[J");
  jfieldID previous_field = env->GetFieldID(cls, "hadPrevious", "[Z");
  jfieldID removal_field = env->GetFieldID(cls, "removalStarted", "[Z");
  jfieldID cleanup_field = env->GetFieldID(cls, "commitCleanupStarted", "Z");
  jfieldID mask_field = env->GetFieldID(cls, "publishedMask", "I");
  if (env->ExceptionCheck()) return;
  auto root = static_cast<jstring>(env->GetObjectField(handle, root_field));
  auto relative = static_cast<jstring>(env->GetObjectField(handle, relative_field));
  auto stage = static_cast<jstring>(env->GetObjectField(handle, stage_field));
  auto identities = static_cast<jlongArray>(env->GetObjectField(handle, ids_field));
  auto previous = static_cast<jbooleanArray>(env->GetObjectField(handle, previous_field));
  auto removed = static_cast<jbooleanArray>(env->GetObjectField(handle, removal_field));
  if (root == nullptr || relative == nullptr || stage == nullptr || identities == nullptr ||
      previous == nullptr || removed == nullptr || env->GetArrayLength(identities) != 14 ||
      env->GetArrayLength(previous) != 2 || env->GetArrayLength(removed) != 2) {
    PostNativePosixFilesException(env, EINVAL, "invalid inline pair recovery stamps");
    return;
  }
  jlong ids[14];
  jboolean had[2], started[2];
  env->GetLongArrayRegion(identities, 0, 14, ids);
  env->GetBooleanArrayRegion(previous, 0, 2, had);
  env->GetBooleanArrayRegion(removed, 0, 2, started);
  if (env->ExceptionCheck()) return;
  int mask = env->GetIntField(handle, mask_field);
  if ((operation == 0 && mask != 3) || (operation == 1 && (mask == 0 ||
      env->GetBooleanField(handle, cleanup_field) || started[0] || started[1])) ||
      (operation == 2 && mask != 0)) {
    PostNativePosixFilesException(env, EINVAL, "invalid inline pair recovery state");
    return;
  }
  JStringLatin1Holder root_chars(env, root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder relative_chars(env, relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder stage_chars(env, stage);
  if (env->ExceptionCheck()) return;
  std::string name;
  const int parent = OpenSandboxParent(root_chars, relative_chars, &name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open inline pair recovery parent");
    return;
  }
  const std::string names[2] = {name, name + ".map"};
  int dir = ::openat(parent, static_cast<const char*>(stage_chars),
                     O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  int error = 0;
  struct stat parent_stat, expected_stage = {};
  expected_stage.st_dev = ids[2];
  expected_stage.st_ino = ids[3];
  if (dir < 0 || ::fstat(parent, &parent_stat) == -1 ||
      !InlineTrustedParent(parent, parent_stat) ||
      parent_stat.st_dev != ids[0] || parent_stat.st_ino != ids[1] ||
      !InlineStageDirectory(parent, stage_chars, dir, expected_stage)) {
    error = ESTALE;
  }
  // Verify BOTH host leaves and BOTH stage leaves before the first destructive syscall.
  for (int i = 0; error == 0 && i < 2; ++i) {
    const bool published = (mask & (1 << i)) != 0;
    const bool host_new = operation == 0 || (operation == 1 && published);
    const bool stage_new = operation == 2 || (operation == 1 && !published);
    const bool host_exists = host_new || had[i];
    const bool stage_exists = (stage_new || had[i]) && !started[i];
    const jlong host_dev = host_new ? ids[4 + 2 * i] : ids[8 + 2 * i];
    const jlong host_ino = host_new ? ids[5 + 2 * i] : ids[9 + 2 * i];
    const jlong stage_dev = stage_new ? ids[4 + 2 * i] : ids[8 + 2 * i];
    const jlong stage_ino = stage_new ? ids[5 + 2 * i] : ids[9 + 2 * i];
    if (!(host_exists ? InlinePairNamed(parent, names[i].c_str(), host_dev, host_ino,
                                       static_cast<int>(ids[12 + i]))
                      : InlineEntryAbsent(parent, names[i].c_str())) ||
        !(stage_exists ? InlinePairNamed(dir, kPairStageLeaves[i], stage_dev, stage_ino,
                                        static_cast<int>(ids[12 + i]))
                       : InlineEntryAbsent(dir, kPairStageLeaves[i]))) error = ESTALE;
  }
  if (error == 0 && operation == 1) {
    // Reverse publication order. On failure the per-leaf mask preserves retry state.
    for (int i = 1; i >= 0; --i) {
      if (!(mask & (1 << i))) continue;
      if (::renameatx_np(parent, names[i].c_str(), dir, kPairStageLeaves[i],
                         had[i] ? RENAME_SWAP : RENAME_EXCL) == -1) {
        error = errno;
        break;
      }
      mask &= ~(1 << i);
      env->SetIntField(handle, mask_field, mask);
    }
  } else if (error == 0) {
    if (operation == 0) env->SetBooleanField(handle, cleanup_field, JNI_TRUE);
    for (int i = 0; i < 2; ++i) {
      const bool exists = operation == 2 || had[i];
      if (exists && !started[i]) {
        if (::unlinkat(dir, kPairStageLeaves[i], 0) == -1) {
          error = errno;
          break;
        }
        jboolean yes = JNI_TRUE;
        env->SetBooleanArrayRegion(removed, i, 1, &yes);
      }
    }
    if (error == 0 && ::unlinkat(parent, stage_chars, AT_REMOVEDIR) == -1) error = errno;
  }
  if (dir >= 0) ::close(dir);
  ::close(parent);
  if (error != 0) PostNativePosixFilesException(env, error, "finish inline pair publication");
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerTreeScan_scanNative(
    JNIEnv* env, jclass, jstring root, jint max_entries) {
  constexpr uint32_t kMaxEntries = 2 * 131072 + 1;
  if (root == nullptr || max_entries < 1 || max_entries > kMaxEntries) {
    PostQuiescenceError(env, "Invalid clone-private worker scan arguments");
    return nullptr;
  }
  JStringLatin1Holder root_chars(env, root);
  if (env->ExceptionCheck()) return nullptr;
  const std::string_view root_path = static_cast<std::string_view>(root_chars);
  if (!ExactDeclaredCloneString(env, root, root_path)) {
    if (!env->ExceptionCheck()) PostQuiescenceError(env, "Invalid clone-private worker scan root");
    return nullptr;
  }
  if (root_path.back() == '/' && root_path != "/") {
    PostQuiescenceError(env, "Scan root must not have a trailing slash");
    return nullptr;
  }

  constexpr size_t kMaxBytes = 64 * 1024 * 1024;
  constexpr size_t kMaxDirectoryDepth = 128;
  constexpr size_t kRecordOverhead = 4 + 7 * 8 + 4;
  constexpr size_t kMaxLinkBytes = 4096;
  std::vector<jbyte> bytes(4, 0);
  uint32_t count = 0;
  auto put32 = [&](uint32_t value) {
    for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<jbyte>(value >> (8 * i)));
  };
  auto put64 = [&](uint64_t value) {
    for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<jbyte>(value >> (8 * i)));
  };
  auto same = [](const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_mode == b.st_mode &&
           a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec &&
           a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
           a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec &&
           a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec &&
           a.st_size == b.st_size && a.st_nlink == b.st_nlink;
  };
  auto utf8 = [](const char* name) {
    const auto* p = reinterpret_cast<const unsigned char*>(name);
    while (*p != 0) {
      const unsigned char first = *p++;
      if (first < 0x80) continue;
      int trailing = 0;
      uint32_t codepoint = 0;
      if (first >= 0xc2 && first <= 0xdf) {
        trailing = 1;
        codepoint = first & 0x1f;
      } else if (first >= 0xe0 && first <= 0xef) {
        trailing = 2;
        codepoint = first & 0x0f;
      } else if (first >= 0xf0 && first <= 0xf4) {
        trailing = 3;
        codepoint = first & 0x07;
      } else {
        return false;
      }
      const uint32_t minimum = trailing == 1 ? 0x80 : trailing == 2 ? 0x800 : 0x10000;
      for (int i = 0; i < trailing; ++i) {
        if (*p == 0 || (*p & 0xc0) != 0x80) return false;
        codepoint = (codepoint << 6) | (*p++ & 0x3f);
      }
      if (codepoint < minimum || codepoint > 0x10ffff ||
          (codepoint >= 0xd800 && codepoint <= 0xdfff)) return false;
    }
    return true;
  };
  auto append = [&](std::string_view path, const struct stat& st,
                    std::string_view target = {}) {
    if (count == static_cast<uint32_t>(max_entries) ||
        path.size() > kMaxBytes - kRecordOverhead ||
        target.size() > kMaxBytes - kRecordOverhead - path.size() ||
        bytes.size() > kMaxBytes - kRecordOverhead - path.size() - target.size()) return false;
    auto nanos = [](const timespec& time) {
      const __int128 value = static_cast<__int128>(time.tv_sec) * INT64_C(1000000000) +
                             time.tv_nsec;
      if (value > INT64_MAX) return INT64_MAX;
      if (value < INT64_MIN) return INT64_MIN;
      return static_cast<int64_t>(value);
    };
    put32(static_cast<uint32_t>(path.size()));
    for (char c : path) bytes.push_back(static_cast<jbyte>(c));
    put64(static_cast<uint64_t>(st.st_dev));
    put64(static_cast<uint64_t>(st.st_ino));
    put64(static_cast<uint64_t>(st.st_mode));
    put64(static_cast<uint64_t>(nanos(st.st_mtimespec)));
    put64(static_cast<uint64_t>(nanos(st.st_ctimespec)));
    put64(static_cast<uint64_t>(st.st_size));
    put64(static_cast<uint64_t>(st.st_nlink));
    put32(S_ISLNK(st.st_mode) ? static_cast<uint32_t>(target.size()) : UINT32_MAX);
    for (char c : target) bytes.push_back(static_cast<jbyte>(c));
    ++count;
    return true;
  };

  DeclaredClonePath root_chain;
  if (!OpenDeclaredCloneRoot(root_path, &root_chain)) {
    PostQuiescenceError(env, std::string("Open clone-private worker scan root: ") +
                                 ::strerror(errno));
    return nullptr;
  }
  const int root_fd = root_chain.dirs.back();
  struct stat root_opened, root_named;
  if (::fstat(root_fd, &root_opened) == -1 ||
      (root_chain.root_index == 0
           ? ::lstat("/", &root_named)
           : ::fstatat(root_chain.dirs[root_chain.root_index - 1],
                       root_chain.names[root_chain.root_index - 1].c_str(), &root_named,
                       AT_SYMLINK_NOFOLLOW)) == -1) {
    const int error = errno;
    PostQuiescenceError(env, std::string("Stat clone-private worker scan root: ") +
                                 ::strerror(error));
    return nullptr;
  }
  if (!S_ISDIR(root_named.st_mode) || !same(root_opened, root_named) ||
      !DeclaredClonePathMatches(root_chain, root_opened.st_dev, root_opened.st_ino)) {
    PostQuiescenceError(env, "Clone-private worker scan root changed while opening");
    return nullptr;
  }
  const int scan_fd = ::dup(root_fd);
  if (scan_fd < 0) {
    PostQuiescenceError(env, "Cannot duplicate clone-private worker scan root");
    return nullptr;
  }
  DIR* root_dir = ::fdopendir(scan_fd);
  if (root_dir == nullptr) {
    const int error = errno;
    ::close(scan_fd);
    PostQuiescenceError(env, std::string("Read clone-private worker scan root: ") +
                                 ::strerror(error));
    return nullptr;
  }
  struct Frame {
    DIR* dir;
    std::string name;
    struct stat expected;
    size_t parent_path_size;
  };
  std::vector<Frame> stack;
  stack.push_back({root_dir, "", root_opened, 0});
  std::string path;
  int error = 0;
  const char* failure = "Scan clone-private worker tree";
  if (!append(path, root_opened)) {
    error = EOVERFLOW;
    failure = "Clone-private worker scan exceeds limits or timestamp range";
  }
  while (error == 0 && !stack.empty()) {
    Frame& frame = stack.back();
    errno = 0;
    struct dirent* entry = ::readdir(frame.dir);
    if (entry == nullptr) {
      if (errno != 0) {
        error = errno;
        failure = "Read clone-private worker directory";
        break;
      }
      struct stat opened, named;
      const bool matched = ::fstat(::dirfd(frame.dir), &opened) == 0 &&
          (stack.size() == 1
               ? (root_chain.root_index == 0
                      ? ::lstat("/", &named) == 0
                      : ::fstatat(root_chain.dirs[root_chain.root_index - 1],
                                  root_chain.names[root_chain.root_index - 1].c_str(),
                                  &named, AT_SYMLINK_NOFOLLOW) == 0)
               : ::fstatat(::dirfd(stack[stack.size() - 2].dir), frame.name.c_str(),
                           &named, AT_SYMLINK_NOFOLLOW) == 0) &&
          same(frame.expected, opened) && same(frame.expected, named);
      if (!matched) {
        error = ESTALE;
        failure = "Clone-private worker directory changed during scan";
        break;
      }
      const size_t parent_path_size = frame.parent_path_size;
      if (::closedir(frame.dir) == -1) {
        error = errno;
        failure = "Close clone-private worker directory";
        stack.pop_back();
        break;
      }
      stack.pop_back();
      path.resize(parent_path_size);
      continue;
    }
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
    if (!utf8(entry->d_name)) {
      error = EILSEQ;
      failure = "Non-UTF-8 name in clone-private worker tree";
      break;
    }
    const size_t parent_path_size = path.size();
    const size_t name_size = strlen(entry->d_name);
    if (parent_path_size > kMaxBytes - name_size - 1) {
      error = EOVERFLOW;
      failure = "Clone-private worker scan path exceeds limit";
      break;
    }
    if (!path.empty()) path.push_back('/');
    path.append(entry->d_name, name_size);
    struct stat named;
    if (::fstatat(::dirfd(frame.dir), entry->d_name, &named, AT_SYMLINK_NOFOLLOW) == -1) {
      error = errno;
      failure = "Stat clone-private worker entry";
      break;
    }
    if (S_ISDIR(named.st_mode)) {
      if (stack.size() >= kMaxDirectoryDepth) {
        error = EOVERFLOW;
        failure = "Clone-private worker scan exceeds directory depth limit";
        break;
      }
      const int child = ::openat(::dirfd(frame.dir), entry->d_name,
                                 O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (child < 0) {
        error = errno;
        failure = "Open clone-private worker directory";
        break;
      }
      struct stat opened;
      const bool matched = ::fstat(child, &opened) == 0 && same(named, opened);
      if (!matched) {
        ::close(child);
        error = ESTALE;
        failure = "Clone-private worker directory changed while opening";
        break;
      }
      DIR* dir = ::fdopendir(child);
      if (dir == nullptr) {
        error = errno;
        ::close(child);
        failure = "Read clone-private worker directory";
        break;
      }
      if (!append(path, named)) {
        ::closedir(dir);
        error = EOVERFLOW;
        failure = "Clone-private worker scan exceeds limits or timestamp range";
        break;
      }
      stack.push_back({dir, entry->d_name, named, parent_path_size});
    } else {
      std::string target;
      if (S_ISLNK(named.st_mode)) {
        if (named.st_size < 0 || static_cast<uint64_t>(named.st_size) > kMaxLinkBytes) {
          error = EOVERFLOW;
          failure = "Clone-private worker link text exceeds scan limit";
          break;
        }
        target.resize(static_cast<size_t>(named.st_size) + 1);
        const ssize_t length = ::readlinkat(::dirfd(frame.dir), entry->d_name,
                                            target.data(), target.size());
        struct stat after;
        if (length != named.st_size ||
            ::fstatat(::dirfd(frame.dir), entry->d_name, &after, AT_SYMLINK_NOFOLLOW) == -1 ||
            !same(named, after)) {
          error = ESTALE;
          failure = "Clone-private worker link changed during scan";
          break;
        }
        target.resize(static_cast<size_t>(length));
      }
      if (!append(path, named, target)) {
        error = EOVERFLOW;
        failure = "Clone-private worker scan exceeds limits or timestamp range";
        break;
      }
      path.resize(parent_path_size);
    }
  }
  for (auto it = stack.rbegin(); it != stack.rend(); ++it) ::closedir(it->dir);
  if (error != 0) {
    PostQuiescenceError(env, std::string(failure) + ": " + ::strerror(error));
    return nullptr;
  }
  if (::fstat(root_fd, &root_named) == -1 || !same(root_opened, root_named) ||
      !DeclaredClonePathMatches(root_chain, root_opened.st_dev, root_opened.st_ino)) {
    PostQuiescenceError(env, "Clone-private worker scan root ancestors changed");
    return nullptr;
  }
  for (int i = 0; i < 4; ++i) bytes[i] = static_cast<jbyte>(count >> (8 * i));
  jbyteArray result = env->NewByteArray(static_cast<jsize>(bytes.size()));
  if (result != nullptr) {
    env->SetByteArrayRegion(result, 0, static_cast<jsize>(bytes.size()), bytes.data());
  }
  return result;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_google_devtools_build_lib_sandbox_DarwinCloneWorkerTreeScan_digestNative(
    JNIEnv* env, jclass, jstring root, jstring name, jlongArray expected_root,
    jlongArray expected_file) {
  if (root == nullptr || name == nullptr || expected_root == nullptr ||
      expected_file == nullptr || env->GetArrayLength(expected_root) != 2 ||
      env->GetArrayLength(expected_file) != 7) {
    PostQuiescenceError(env, "Invalid clone-private worker digest arguments");
    return nullptr;
  }
  jlong root_id[2], file_stamp[7];
  env->GetLongArrayRegion(expected_root, 0, 2, root_id);
  env->GetLongArrayRegion(expected_file, 0, 7, file_stamp);
  if (env->ExceptionCheck()) return nullptr;
  JStringLatin1Holder root_chars(env, root);
  if (env->ExceptionCheck()) return nullptr;
  JStringLatin1Holder name_chars(env, name);
  if (env->ExceptionCheck()) return nullptr;
  const std::string_view root_path = static_cast<std::string_view>(root_chars);
  const std::string_view relative = static_cast<std::string_view>(name_chars);
  if (!ExactDeclaredCloneString(env, root, root_path) ||
      !ExactDeclaredCloneString(env, name, relative)) {
    if (!env->ExceptionCheck()) PostQuiescenceError(env, "Invalid clone-private digest path encoding");
    return nullptr;
  }
  DeclaredClonePath path;
  if (!OpenDeclaredClonePath(root_path, relative, &path)) {
    PostQuiescenceError(env, std::string("Open clone-private digest parent: ") +
                                 ::strerror(errno));
    return nullptr;
  }
  auto matches_path = [&]() {
    return DeclaredClonePathMatches(path, root_id[0], root_id[1]);
  };
  auto matches_file = [&](const struct stat& st) {
    const __int128 mtime = static_cast<__int128>(st.st_mtimespec.tv_sec) * 1000000000 +
                           st.st_mtimespec.tv_nsec;
    const __int128 ctime = static_cast<__int128>(st.st_ctimespec.tv_sec) * 1000000000 +
                           st.st_ctimespec.tv_nsec;
    return S_ISREG(st.st_mode) && st.st_nlink == 1 &&
           mtime >= INT64_MIN && mtime <= INT64_MAX &&
           ctime >= INT64_MIN && ctime <= INT64_MAX &&
           static_cast<jlong>(st.st_dev) == file_stamp[0] &&
           static_cast<jlong>(st.st_ino) == file_stamp[1] &&
           static_cast<jlong>(st.st_mode) == file_stamp[2] &&
           static_cast<jlong>(mtime) == file_stamp[3] &&
           static_cast<jlong>(ctime) == file_stamp[4] &&
           static_cast<jlong>(st.st_size) == file_stamp[5] &&
           static_cast<jlong>(st.st_nlink) == file_stamp[6];
  };
  const int parent = path.dirs.back();
  struct stat before, opened, named, after;
  if (!matches_path() ||
      ::fstatat(parent, path.leaf.c_str(), &before, AT_SYMLINK_NOFOLLOW) == -1 ||
      !matches_file(before)) {
    PostQuiescenceError(env, "Clone-private digest path or file changed before hashing");
    return nullptr;
  }
  const int fd = ::openat(parent, path.leaf.c_str(),
                          O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    PostQuiescenceError(env, std::string("Open clone-private digest file: ") +
                                 ::strerror(errno));
    return nullptr;
  }
  auto fail = [&](const char* message) -> jstring {
    ::close(fd);
    PostQuiescenceError(env, message);
    return nullptr;
  };
  if (::fstat(fd, &opened) == -1 ||
      ::fstatat(parent, path.leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) == -1 ||
      !matches_file(opened) || !matches_file(named) || !matches_path()) {
    return fail("Clone-private digest file changed while opening");
  }
  CC_SHA256_CTX context;
  if (CC_SHA256_Init(&context) != 1) return fail("Cannot initialize clone-private SHA-256");
  unsigned char buffer[64 * 1024];
  uint64_t hashed = 0;
  const uint64_t expected_size = static_cast<uint64_t>(file_stamp[5]);
  while (true) {
    const ssize_t length = ::read(fd, buffer, sizeof(buffer));
    if (length < 0 && errno == EINTR) continue;
    if (length < 0) return fail("Cannot read clone-private digest file");
    if (length == 0) break;
    if (static_cast<uint64_t>(length) > expected_size - hashed) {
      return fail("Clone-private digest file grew while hashing");
    }
    hashed += static_cast<uint64_t>(length);
    if (CC_SHA256_Update(&context, buffer, static_cast<CC_LONG>(length)) != 1) {
      return fail("Cannot update clone-private SHA-256");
    }
  }
  unsigned char hash[CC_SHA256_DIGEST_LENGTH];
  if (hashed != expected_size || CC_SHA256_Final(hash, &context) != 1 ||
      ::fstat(fd, &after) == -1 ||
      ::fstatat(parent, path.leaf.c_str(), &named, AT_SYMLINK_NOFOLLOW) == -1 ||
      !matches_file(after) || !matches_file(named) || !matches_path()) {
    return fail("Clone-private digest file or ancestors changed while hashing");
  }
  ::close(fd);
  constexpr char kHex[] = "0123456789abcdef";
  char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
  for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    hex[2 * i] = kHex[hash[i] >> 4];
    hex[2 * i + 1] = kHex[hash[i] & 15];
  }
  hex[sizeof(hex) - 1] = '\0';
  return env->NewStringUTF(hex);
}

}  // namespace blaze_jni
